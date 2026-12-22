//! Gated DeltaNet layers (Qwen3.5): the linear-attention mixer that replaces attention in three
//! of every four layers. Port of llama.cpp's `qwen35.cpp` + `delta-net-base.cpp` and the CPU ops
//! `ssm_conv` and `gated_delta_net`.
//!
//! Per token, with `xn` the attention-normed input:
//! 1. `qkv = W_qkv xn`, `z = W_z xn`, `a = W_alpha xn`, `b = W_beta xn`;
//! 2. a causal depthwise convolution over the last `conv_k` values of `qkv`, then SiLU;
//! 3. `q`, `k` L2-normalized per head; `beta = sigmoid(b)`, `decay = exp(softplus(a + dt) * A)`;
//! 4. per value head (key head `h % n_k`): `S *= decay`, `S += k (beta (v - S^T k))^T`,
//!    `o = S^T q / sqrt(d)`;
//! 5. `o = rmsnorm(o) * silu(z)` per head, then `W_out o`.
//!
//! The recurrent state (the last `conv_k - 1` conv inputs and `S`) lives in the `KvCache`.
//! Prefill runs the projections as batched GEMMs (same bits as the per-token GEMVs) and the
//! recurrence token by token with the decode code, so decode and prefill agree bit for bit.

use crate::gguf::GgufFile;
use crate::simd::{
    dot_f32, quantize_f32_to_q8_0, quantize_f32_to_q8k, rmsnorm_inplace, silu, transpose_q8k_subblocks, Q8KBlock,
    Q8_0SuperBlock, TiledMatrix,
};
use crate::threadpool::SubCorePool;
use std::fs::File;
use std::io;

/// Shapes of the Gated DeltaNet layers of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnDims {
    /// Convolution width (`ssm.conv_kernel`).
    pub conv_k: usize,
    /// Head size of keys and values (`ssm.state_size`).
    pub d: usize,
    /// Key heads (`ssm.group_count`).
    pub n_k: usize,
    /// Value heads (`ssm.time_step_rank`).
    pub n_v: usize,
}

impl GdnDims {
    pub fn key_dim(&self) -> usize {
        self.d * self.n_k
    }
    pub fn value_dim(&self) -> usize {
        self.d * self.n_v
    }
    /// Channels of `qkv` and of the convolution.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    pub fn conv_state_len(&self) -> usize {
        (self.conv_k - 1) * self.conv_dim()
    }
    /// Floats of recurrent state per layer: conv history, then `n_v` matrices of `d x d`.
    pub fn state_len(&self) -> usize {
        self.conv_state_len() + self.n_v * self.d * self.d
    }
}

/// Weights of one Gated DeltaNet layer.
pub struct GdnLayer {
    w_qkv: TiledMatrix,
    w_z: TiledMatrix,
    w_alpha: TiledMatrix,
    w_beta: TiledMatrix,
    w_out: TiledMatrix,
    /// `conv_dim x conv_k`, oldest tap first.
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    /// `-exp(A_log)`.
    a: Vec<f32>,
    /// Per-head output norm (`d`).
    norm: Vec<f32>,
}

/// Activations quantized for one matrix kind.
#[derive(Default)]
struct Acts {
    q8k: Vec<Q8KBlock>,
    q8k_t: Vec<Q8KBlock>,
    q8_0: Vec<Q8_0SuperBlock>,
}

/// Scratch of the Gated DeltaNet path, reused across tokens and layers.
#[derive(Default)]
pub struct GdnScratch {
    acts: Acts,
    acts_o: Acts,
    qkv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    o: Vec<f32>,
    conv: Vec<f32>,
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

fn read_f32(gguf: &GgufFile, file: &mut File, name: &str, len: usize) -> io::Result<Vec<f32>> {
    let v = gguf.read_tensor_f32(file, name)?;
    if v.len() != len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: {} values, expected {len}", v.len()),
        ));
    }
    Ok(v)
}

fn load_matrix(gguf: &GgufFile, file: &mut File, name: &str, rows: usize, cols: usize) -> io::Result<TiledMatrix> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
    if info.rows() != rows || info.cols() != cols {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: shape {}x{}, expected {rows}x{cols}", info.rows(), info.cols()),
        ));
    }
    let raw = gguf.read_tensor_bytes(file, name)?;
    Ok(TiledMatrix::from_gguf_raw(&raw, info.ggml_type, rows, cols, false))
}

/// Quantizes `b` rows of `x` (`cols` each) for the matrices in `mats`: per-token blocks for
/// `b == 1`, block-major `[blk * b + bi]` otherwise.
fn quantize_acts(acts: &mut Acts, x: &[f32], b: usize, cols: usize, mats: &[&TiledMatrix]) {
    let bpr = cols.div_ceil(256);
    let q8_0 = mats.iter().any(|m| m.uses_q8_0_act());
    let q8k = mats.iter().any(|m| !m.uses_q8_0_act());
    let need_t = mats.iter().any(|m| !m.uses_q8_0_act() && m.needs_transposed_q8k());
    if q8k {
        acts.q8k.resize(bpr * b, Q8KBlock::default());
        if need_t {
            acts.q8k_t.resize(bpr * b, Q8KBlock::default());
        }
    }
    if q8_0 {
        acts.q8_0.resize(bpr * b, Q8_0SuperBlock::default());
    }
    let mut row_k = vec![Q8KBlock::default(); if b > 1 && q8k { bpr } else { 0 }];
    let mut row_0 = vec![Q8_0SuperBlock::default(); if b > 1 && q8_0 { bpr } else { 0 }];
    for bi in 0..b {
        let src = &x[bi * cols..(bi + 1) * cols];
        if q8k {
            if b == 1 {
                quantize_f32_to_q8k(src, &mut acts.q8k[..bpr]);
            } else {
                quantize_f32_to_q8k(src, &mut row_k);
                for (blk, q) in row_k.iter().enumerate() {
                    acts.q8k[blk * b + bi] = *q;
                    if need_t {
                        transpose_q8k_subblocks(q, &mut acts.q8k_t[blk * b + bi]);
                    }
                }
            }
        }
        if q8_0 {
            if b == 1 {
                quantize_f32_to_q8_0(src, &mut acts.q8_0[..bpr]);
            } else {
                quantize_f32_to_q8_0(src, &mut row_0);
                for (blk, q) in row_0.iter().enumerate() {
                    acts.q8_0[blk * b + bi] = *q;
                }
            }
        }
    }
}

/// `out[bi * stride + r] = (mat x_bi)[r]` for every token `bi` (GEMV for one token, the batched
/// GEMM otherwise; both give the same bits).
fn matmul(mat: &TiledMatrix, acts: &Acts, b: usize, out: &mut [f32], stride: usize, pool: &SubCorePool) {
    let groups = mat.rows() / 4;
    let step = if b == 1 { 16 } else { 4 };
    let out_ptr = SyncPtr(out.as_mut_ptr());
    let q8_0 = mat.uses_q8_0_act();
    pool.parallel_for(groups.div_ceil(step), |_tid, t| {
        let g0 = t * step;
        let n = step.min(groups - g0);
        if b == 1 {
            for g in g0..g0 + n {
                let v = if q8_0 { mat.gemv_row_group_q8_0(g, &acts.q8_0) } else { mat.gemv_row_group(g, &acts.q8k) };
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out_ptr.get().add(g * 4), 4) };
            }
            return;
        }
        let mut tmp = vec![[0.0f32; 4]; n * b];
        if q8_0 {
            mat.gemm_row_groups_batch_flat_q8_0(g0, n, b, &acts.q8_0, &mut tmp);
        } else {
            let t_acts: &[Q8KBlock] = if acts.q8k_t.is_empty() { &acts.q8k } else { &acts.q8k_t };
            mat.gemm_row_groups_batch_flat(g0, n, b, &acts.q8k, t_acts, &mut tmp);
        }
        for j in 0..n {
            for bi in 0..b {
                unsafe {
                    std::ptr::copy_nonoverlapping(tmp[j * b + bi].as_ptr(), out_ptr.get().add(bi * stride + (g0 + j) * 4), 4);
                }
            }
        }
    });
}

/// ggml's `softplus`.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// ggml's `rms_norm(x, eps / n) / sqrt(n)`: `x / sqrt(sum(x^2) + eps)`.
#[inline]
fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let sum: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let mean = (sum / x.len() as f64) as f32;
    let s = 1.0 / (mean + eps / n).sqrt() * (1.0 / n.sqrt());
    for v in x.iter_mut() {
        *v *= s;
    }
}

impl GdnLayer {
    pub fn load(gguf: &GgufFile, file: &mut File, l: usize, hidden: usize, dims: &GdnDims) -> io::Result<Self> {
        let n = |s: &str| format!("blk.{l}.{s}");
        let (cd, vd, nv) = (dims.conv_dim(), dims.value_dim(), dims.n_v);
        if !gguf.tensors.contains_key(&n("attn_qkv.weight")) || !gguf.tensors.contains_key(&n("ssm_alpha.weight")) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("layer {l}: fused Gated DeltaNet tensors are not supported; use a GGUF with attn_qkv, attn_gate, ssm_alpha and ssm_beta"),
            ));
        }
        if nv % 4 != 0 || cd % 4 != 0 || vd % 256 != 0 || hidden % 256 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("layer {l}: unsupported Gated DeltaNet sizes (value heads {nv}, value dim {vd})"),
            ));
        }
        Ok(Self {
            w_qkv: load_matrix(gguf, file, &n("attn_qkv.weight"), cd, hidden)?,
            w_z: load_matrix(gguf, file, &n("attn_gate.weight"), vd, hidden)?,
            w_alpha: load_matrix(gguf, file, &n("ssm_alpha.weight"), nv, hidden)?,
            w_beta: load_matrix(gguf, file, &n("ssm_beta.weight"), nv, hidden)?,
            w_out: load_matrix(gguf, file, &n("ssm_out.weight"), hidden, vd)?,
            conv_w: read_f32(gguf, file, &n("ssm_conv1d.weight"), cd * dims.conv_k)?,
            dt_bias: read_f32(gguf, file, &n("ssm_dt.bias"), nv)?,
            a: read_f32(gguf, file, &n("ssm_a"), nv)?,
            norm: read_f32(gguf, file, &n("ssm_norm.weight"), dims.d)?,
        })
    }

    pub fn byte_len(&self) -> usize {
        4 * (self.conv_w.len() + self.dt_bias.len() + self.a.len() + self.norm.len())
            + [&self.w_qkv, &self.w_z, &self.w_alpha, &self.w_beta, &self.w_out]
                .iter()
                .map(|m| m.rows() * m.cols() / 2)
                .sum::<usize>()
    }

    /// Mixer output of `b` consecutive tokens: `xn` holds `b` normed inputs (`hidden` each),
    /// `out[bi * out_stride ..][..hidden]` receives `W_out o`. `state` is this layer's
    /// recurrent state, advanced by `b` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dims: &GdnDims,
        xn: &[f32],
        b: usize,
        hidden: usize,
        state: &mut [f32],
        eps: f32,
        out: &mut [f32],
        out_stride: usize,
        scr: &mut GdnScratch,
        pool: &SubCorePool,
    ) {
        let (cd, vd, nv) = (dims.conv_dim(), dims.value_dim(), dims.n_v);
        scr.qkv.resize(b * cd, 0.0);
        scr.z.resize(b * vd, 0.0);
        scr.alpha.resize(b * nv, 0.0);
        scr.beta.resize(b * nv, 0.0);
        scr.o.resize(b * vd, 0.0);
        quantize_acts(&mut scr.acts, xn, b, hidden, &[&self.w_qkv, &self.w_z, &self.w_alpha, &self.w_beta]);
        matmul(&self.w_qkv, &scr.acts, b, &mut scr.qkv, cd, pool);
        matmul(&self.w_z, &scr.acts, b, &mut scr.z, vd, pool);
        matmul(&self.w_alpha, &scr.acts, b, &mut scr.alpha, nv, pool);
        matmul(&self.w_beta, &scr.acts, b, &mut scr.beta, nv, pool);
        for bi in 0..b {
            self.step(
                dims,
                state,
                eps,
                &scr.qkv[bi * cd..(bi + 1) * cd],
                &scr.z[bi * vd..(bi + 1) * vd],
                &scr.alpha[bi * nv..(bi + 1) * nv],
                &scr.beta[bi * nv..(bi + 1) * nv],
                &mut scr.conv,
                SyncPtr(scr.o[bi * vd..(bi + 1) * vd].as_mut_ptr()),
                pool,
            );
        }
        quantize_acts(&mut scr.acts_o, &scr.o, b, vd, &[&self.w_out]);
        matmul(&self.w_out, &scr.acts_o, b, out, out_stride, pool);
    }

    /// One token of the recurrence; writes the gated, normed head outputs to `o` (`value_dim`).
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        dims: &GdnDims,
        state: &mut [f32],
        eps: f32,
        qkv: &[f32],
        z: &[f32],
        alpha: &[f32],
        beta: &[f32],
        conv: &mut Vec<f32>,
        o: SyncPtr,
        pool: &SubCorePool,
    ) {
        let (d, k_w, cd, kd) = (dims.d, dims.conv_k, dims.conv_dim(), dims.key_dim());
        let hist = k_w - 1;
        let (conv_state, ssm) = state.split_at_mut(dims.conv_state_len());
        // Causal convolution over [history, current] per channel (llama.cpp's summation order),
        // then shift the history.
        conv.resize(cd, 0.0);
        for c in 0..cd {
            let w = &self.conv_w[c * k_w..(c + 1) * k_w];
            let h = &mut conv_state[c * hist..(c + 1) * hist];
            let mut s = 0.0f32;
            for i in 0..hist {
                s += h[i] * w[i];
            }
            s += qkv[c] * w[hist];
            if hist > 0 {
                h.copy_within(1.., 0);
                h[hist - 1] = qkv[c];
            }
            conv[c] = silu(s);
        }
        for hk in 0..2 * dims.n_k {
            l2_norm(&mut conv[hk * d..(hk + 1) * d], eps);
        }
        let (q, rest) = conv.split_at(kd);
        let (k, v) = rest.split_at(kd);
        let scale = 1.0 / (d as f32).sqrt();
        let ssm_ptr = SyncPtr(ssm.as_mut_ptr());
        pool.parallel_for(dims.n_v, |_tid, h| {
            let hk = h % dims.n_k;
            let (qh, kh, vh) = (&q[hk * d..(hk + 1) * d], &k[hk * d..(hk + 1) * d], &v[h * d..(h + 1) * d]);
            let b = 1.0 / (1.0 + (-beta[h]).exp());
            let decay = (softplus(alpha[h] + self.dt_bias[h]) * self.a[h]).exp();
            // Row j of `m` is column j of S: m[j * d + i] = S[i][j].
            let m = unsafe { std::slice::from_raw_parts_mut(ssm_ptr.get().add(h * d * d), d * d) };
            let oh = unsafe { std::slice::from_raw_parts_mut(o.get().add(h * d), d) };
            for v in m.iter_mut() {
                *v *= decay;
            }
            for j in 0..d {
                let row = &mut m[j * d..(j + 1) * d];
                let delta = (vh[j] - dot_f32(row, kh)) * b;
                for (r, &ki) in row.iter_mut().zip(kh) {
                    *r += ki * delta;
                }
                oh[j] = dot_f32(row, qh) * scale;
            }
            rmsnorm_inplace(oh, &self.norm, eps);
            for (x, &g) in oh.iter_mut().zip(&z[h * d..(h + 1) * d]) {
                *x *= silu(g);
            }
        });
    }
}
