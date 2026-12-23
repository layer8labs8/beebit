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
//! Prefill runs the projections as batched GEMMs (same bits as the per-token GEMVs). Channels and heads
//! do not depend on each other, so a core runs all tokens of one head before the next head: its matrix
//! stays in the cache. Every value is computed as in decode, so both agree bit for bit.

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
    /// `conv_k x conv_dim`, oldest tap first.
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

/// One token of a value head. Row `j` of `m` is column `j` of S: `S *= decay`, `S += k (beta (v - S^T k))^T`,
/// `out = S^T q * scale`.
struct HeadStep<'a> {
    decay: f32,
    beta: f32,
    scale: f32,
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
}

impl HeadStep<'_> {
    fn run(&self, m: &mut [f32], out: &mut [f32]) {
        let d = out.len();
        assert!(m.len() == d * d && [self.q, self.k, self.v].iter().all(|x| x.len() == d));
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2_fma() && d % 16 == 0 {
            return unsafe { self.run_avx2(m, out) };
        }
        self.run_plain(m, out)
    }

    fn run_plain(&self, m: &mut [f32], out: &mut [f32]) {
        for ((row, o), &v) in m.chunks_exact_mut(out.len()).zip(out.iter_mut()).zip(self.v) {
            for r in row.iter_mut() {
                *r *= self.decay;
            }
            let delta = (v - dot_f32(row, self.k)) * self.beta;
            for (r, &k) in row.iter_mut().zip(self.k) {
                *r += k * delta;
            }
            *o = dot_f32(row, self.q) * self.scale;
        }
    }

    /// [`Self::run_plain`] in two passes over a row, with its bits (the update is no FMA, `dot_f32` is).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_avx2(&self, m: &mut [f32], out: &mut [f32]) {
        use core::arch::x86_64::*;
        let d = out.len();
        let (k, q, decay) = (self.k.as_ptr(), self.q.as_ptr(), _mm256_set1_ps(self.decay));
        for j in 0..d {
            let row = m.as_mut_ptr().add(j * d);
            let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for i in (0..d).step_by(16) {
                a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(row.add(i)), decay), _mm256_loadu_ps(k.add(i)), a0);
                a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(row.add(i + 8)), decay), _mm256_loadu_ps(k.add(i + 8)), a1);
            }
            let delta = _mm256_set1_ps((self.v[j] - crate::simd::hsum_ps_avx2(_mm256_add_ps(a0, a1))) * self.beta);
            (a0, a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for i in (0..d).step_by(16) {
                let r0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(i)), decay);
                let r1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(i + 8)), decay);
                let r0 = _mm256_add_ps(r0, _mm256_mul_ps(_mm256_loadu_ps(k.add(i)), delta));
                let r1 = _mm256_add_ps(r1, _mm256_mul_ps(_mm256_loadu_ps(k.add(i + 8)), delta));
                _mm256_storeu_ps(row.add(i), r0);
                _mm256_storeu_ps(row.add(i + 8), r1);
                a0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(q.add(i)), a0);
                a1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(q.add(i + 8)), a1);
            }
            out[j] = crate::simd::hsum_ps_avx2(_mm256_add_ps(a0, a1)) * self.scale;
        }
    }
}

/// Causal depthwise convolution, then SiLU, of `x.len()` channels: `x` is one token's input and becomes
/// its output, `hist` holds the last inputs with the oldest in row `oldest`, `w(i)` is tap `i`.
#[inline]
fn conv_token<'a>(x: &mut [f32], hist: &mut [f32], oldest: usize, w: impl Fn(usize) -> &'a [f32], sum: &mut [f32]) {
    let (n, k) = (x.len(), hist.len() / x.len());
    sum.fill(0.0);
    for i in 0..k {
        let h = &hist[(oldest + i) % k * n..][..n];
        for ((s, &h), &w) in sum.iter_mut().zip(h).zip(w(i)) {
            *s += h * w;
        }
    }
    for ((s, &x), &w) in sum.iter_mut().zip(&*x).zip(w(k)) {
        *s += x * w;
    }
    if k > 0 {
        hist[oldest * n..][..n].copy_from_slice(x);
    }
    for (x, &s) in x.iter_mut().zip(&*sum) {
        *x = silu(s);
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
            conv_w: {
                let w = read_f32(gguf, file, &n("ssm_conv1d.weight"), cd * dims.conv_k)?;
                (0..w.len()).map(|i| w[i % cd * dims.conv_k + i / cd]).collect()
            },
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
        self.mix(dims, state, eps, b, &mut scr.qkv, &scr.z, &scr.alpha, &scr.beta, &mut scr.o, pool);
        quantize_acts(&mut scr.acts_o, &scr.o, b, vd, &[&self.w_out]);
        matmul(&self.w_out, &scr.acts_o, b, out, out_stride, pool);
    }

    /// Steps 2 to 5 without `W_out` for `b` tokens: writes the gated, normed head outputs to `o`
    /// (`value_dim` each). `qkv` is overwritten.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        dims: &GdnDims,
        state: &mut [f32],
        eps: f32,
        b: usize,
        qkv: &mut [f32],
        z: &[f32],
        alpha: &[f32],
        beta: &[f32],
        o: &mut [f32],
        pool: &SubCorePool,
    ) {
        let (d, cd, vd, kd, nv) = (dims.d, dims.conv_dim(), dims.value_dim(), dims.key_dim(), dims.n_v);
        let hist = dims.conv_k - 1;
        assert!(state.len() == dims.state_len() && qkv.len() == b * cd && z.len() == b * vd && o.len() == b * vd);
        assert!(alpha.len() == b * nv && beta.len() == b * nv);
        let (conv_state, ssm) = state.split_at_mut(dims.conv_state_len());
        let (conv_ptr, ssm_ptr) = (SyncPtr(conv_state.as_mut_ptr()), SyncPtr(ssm.as_mut_ptr()));
        let (qkv_ptr, o_ptr) = (SyncPtr(qkv.as_mut_ptr()), SyncPtr(o.as_mut_ptr()));
        // The `d` channels of one query, key or value head per task.
        pool.parallel_for(cd / d, |_tid, g| {
            let c0 = g * d;
            // The state keeps the history of a channel together, oldest first.
            let saved = unsafe { std::slice::from_raw_parts_mut(conv_ptr.get().add(c0 * hist), d * hist) };
            let mut rows: Vec<f32> = (0..d * hist).map(|i| saved[i % d * hist + i / d]).collect();
            let mut sum = vec![0.0f32; d];
            for bi in 0..b {
                let x = unsafe { std::slice::from_raw_parts_mut(qkv_ptr.get().add(bi * cd + c0), d) };
                conv_token(x, &mut rows, bi % hist.max(1), |i| &self.conv_w[i * cd + c0..][..d], &mut sum);
                if g < 2 * dims.n_k {
                    l2_norm(x, eps);
                }
            }
            for (i, s) in saved.iter_mut().enumerate() {
                *s = rows[(b + i % hist) % hist * d + i / hist];
            }
        });
        let qkv = &*qkv;
        let scale = 1.0 / (d as f32).sqrt();
        pool.parallel_for(nv, |_tid, h| {
            let hk = h % dims.n_k;
            let m = unsafe { std::slice::from_raw_parts_mut(ssm_ptr.get().add(h * d * d), d * d) };
            for bi in 0..b {
                let head = |first: usize, h: usize| &qkv[bi * cd + first + h * d..][..d];
                let i = bi * nv + h;
                let step = HeadStep {
                    decay: (softplus(alpha[i] + self.dt_bias[h]) * self.a[h]).exp(),
                    beta: 1.0 / (1.0 + (-beta[i]).exp()),
                    scale,
                    q: head(0, hk),
                    k: head(kd, hk),
                    v: head(2 * kd, h),
                };
                let oh = unsafe { std::slice::from_raw_parts_mut(o_ptr.get().add(bi * vd + h * d), d) };
                step.run(m, oh);
                rmsnorm_inplace(oh, &self.norm, eps);
                for (x, &g) in oh.iter_mut().zip(&z[bi * vd + h * d..]) {
                    *x *= silu(g);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formulas of the module, one token and one channel at a time.
    #[allow(clippy::too_many_arguments)]
    fn step_reference(l: &GdnLayer, dims: &GdnDims, state: &mut [f32], qkv: &[f32], z: &[f32], al: &[f32], be: &[f32]) -> Vec<f32> {
        let (d, cd, kd, hist) = (dims.d, dims.conv_dim(), dims.key_dim(), dims.conv_k - 1);
        let (conv_state, ssm) = state.split_at_mut(dims.conv_state_len());
        let mut conv = vec![0.0f32; cd];
        for c in 0..cd {
            let h = &mut conv_state[c * hist..(c + 1) * hist];
            let mut s = 0.0f32;
            for i in 0..hist {
                s += h[i] * l.conv_w[i * cd + c];
            }
            s += qkv[c] * l.conv_w[hist * cd + c];
            h.rotate_left(1.min(hist));
            if hist > 0 {
                h[hist - 1] = qkv[c];
            }
            conv[c] = silu(s);
        }
        conv[..2 * kd].chunks_exact_mut(d).for_each(|h| l2_norm(h, 1e-6));
        let mut out = vec![0.0f32; dims.value_dim()];
        for h in 0..dims.n_v {
            let hk = h % dims.n_k;
            let b = 1.0 / (1.0 + (-be[h]).exp());
            let decay = (softplus(al[h] + l.dt_bias[h]) * l.a[h]).exp();
            let (k, q) = (&conv[kd + hk * d..][..d], &conv[hk * d..][..d]);
            let oh = &mut out[h * d..(h + 1) * d];
            for j in 0..d {
                let row = &mut ssm[(h * d + j) * d..][..d];
                row.iter_mut().for_each(|r| *r *= decay);
                let delta = (conv[2 * kd + h * d + j] - dot_f32(row, k)) * b;
                row.iter_mut().zip(k).for_each(|(r, &k)| *r += k * delta);
                oh[j] = dot_f32(row, q) * (1.0 / (d as f32).sqrt());
            }
            rmsnorm_inplace(oh, &l.norm, 1e-6);
            oh.iter_mut().zip(&z[h * d..]).for_each(|(x, &g)| *x *= silu(g));
        }
        out
    }

    #[test]
    fn batched_heads_have_the_bits_of_single_steps() {
        let pool = SubCorePool::new(3);
        let mut seed = 1u64;
        let mut rnd = |n: usize, s: f32| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * s
            };
            (0..n).map(|_| next()).collect()
        };
        for (d, conv_k) in [(32, 4), (24, 4), (16, 1), (128, 3)] {
            let dims = GdnDims { conv_k, d, n_k: 2, n_v: 4 };
            let (cd, vd, nv) = (dims.conv_dim(), dims.value_dim(), dims.n_v);
            let mat = || TiledMatrix::from_gguf_raw(&vec![0u8; 4 * 18], crate::gguf::GgmlType::Q4_0, 4, 32, false);
            let l = GdnLayer {
                w_qkv: mat(),
                w_z: mat(),
                w_alpha: mat(),
                w_beta: mat(),
                w_out: mat(),
                conv_w: rnd(cd * conv_k, 1.0),
                dt_bias: rnd(nv, 1.0),
                a: rnd(nv, 0.5).iter().map(|v| -v.abs()).collect(),
                norm: rnd(d, 1.0),
            };
            let mut state = rnd(dims.state_len(), 0.3);
            let mut want_state = state.clone();
            // Seven tokens in calls of 1, 5 and 1.
            for b in [1, 5, 1] {
                let (mut qkv, z) = (rnd(b * cd, 2.0), rnd(b * vd, 2.0));
                let (al, be) = (rnd(b * nv, 2.0), rnd(b * nv, 2.0));
                let want: Vec<f32> = (0..b)
                    .flat_map(|t| {
                        let (qkv, z) = (&qkv[t * cd..][..cd], &z[t * vd..][..vd]);
                        step_reference(&l, &dims, &mut want_state, qkv, z, &al[t * nv..], &be[t * nv..])
                    })
                    .collect();
                let mut o = vec![0.0f32; b * vd];
                l.mix(&dims, &mut state, 1e-6, b, &mut qkv, &z, &al, &be, &mut o, &pool);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&o), bits(&want), "output, d {d}, conv {conv_k}, {b} tokens");
                assert_eq!(bits(&state), bits(&want_state), "state, d {d}, conv {conv_k}, {b} tokens");
            }
        }
    }
}
