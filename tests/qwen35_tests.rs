//! Qwen3.5 on a small synthetic model: Gated DeltaNet layers (convolution, L2-normed q/k, gated
//! delta rule with more value heads than key heads, gated output norm) between attention layers
//! with an output gate and partial RoPE. The engine is checked against a plain f32 reference
//! written from llama.cpp's `qwen35.cpp` / `qwen35moe.cpp` and its CPU ops, and decode against prefill.

use beebit::engine::{Engine, EngineMode};
use beebit::gguf::GgufFile;
use beebit::simd::{axpy_f16_to_f32, f32_slice_to_f16};
use beebit::threadpool::SubCorePool;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

fn det_rand(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA5A5_5A5A_F0F0_0F0Fu64;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

const D: usize = 256;
const N_LAYERS: usize = 4;
const INTERVAL: usize = 2; // layers 1 and 3 attend, 0 and 2 are Gated DeltaNet
const FFN: usize = 256;
const N_HEADS: usize = 4;
const N_KV: usize = 2;
const HD: usize = 64;
const N_ROT: usize = 32;
const THETA: f64 = 10_000.0;
const CONV_K: usize = 4;
const DS: usize = 64; // state size: key and value head size
const NK: usize = 2;
const NV: usize = 4;
const VOCAB: usize = 300;
const EPS: f32 = 1e-6;
thread_local! {
    /// Smallest router-logit gap between the last used and the first unused expert since it was reset.
    static MARGIN: std::cell::Cell<f32> = const { std::cell::Cell::new(f32::INFINITY) };
}
/// MoE variant: routed experts, used per token (each `FFN` wide, as the shared one).
const N_EXP: usize = 8;
const N_USED: usize = 2;

const KEY_DIM: usize = DS * NK;
const VALUE_DIM: usize = DS * NV;
const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;

fn recurrent(l: usize) -> bool {
    (l + 1) % INTERVAL != 0
}

struct Model {
    t: Vec<(String, Vec<u64>, Vec<f32>)>,
    moe: bool,
    /// Tensors stored in another type than F32: GGUF type and bytes. `t` keeps their exact values.
    packed: HashMap<String, (u32, Vec<u8>)>,
}

const Q8_0: u32 = 8;
const IQ4_NL: u32 = 20;
const IQ4_XS: u32 = 23;

/// Simple encoders (no search for the best scale): the bytes and the values they stand for.
fn pack(kind: u32, x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    const NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
    let (mut bytes, mut vals) = (Vec::new(), Vec::new());
    let block = if kind == IQ4_XS { 256 } else { 32 };
    for c in x.chunks_exact(block) {
        let top = c.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let mut h = [0u16; 1];
        f32_slice_to_f16(&[top / if kind == Q8_0 { 127.0 } else { 113.0 }], &mut h);
        let mut d = [0.0f32; 1];
        axpy_f16_to_f32(1.0, &h, &mut d);
        bytes.extend(h[0].to_le_bytes());
        if kind == Q8_0 {
            let q: Vec<i8> = c.iter().map(|v| (v / d[0]).round().clamp(-127.0, 127.0) as i8).collect();
            bytes.extend(q.iter().map(|&q| q as u8));
            vals.extend(q.iter().map(|&q| q as f32 * d[0]));
            continue;
        }
        if kind == IQ4_XS {
            // Every 6-bit scale is 33, which stands for 33 - 32 = 1.
            bytes.extend([0xAA, 0xAA, 0x11, 0x11, 0x11, 0x11]);
        }
        for s in c.chunks_exact(32) {
            let near = |v: f32| (0..16).min_by(|&a, &b| (NL[a] * d[0] - v).abs().total_cmp(&(NL[b] * d[0] - v).abs())).unwrap();
            let q: Vec<usize> = s.iter().map(|&v| near(v)).collect();
            bytes.extend((0..16).map(|j| (q[j] | q[j + 16] << 4) as u8));
            vals.extend(q.iter().map(|&q| NL[q] * d[0]));
        }
    }
    (bytes, vals)
}

impl Model {
    fn new(moe: bool) -> Self {
        let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut seed = 1u64;
        let mut rnd = |n: usize, s: f32| {
            seed += 1;
            det_rand(seed, n, s)
        };
        let norm = |n: usize, seed: u64| det_rand(seed, n, 0.3).into_iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        t.push(("token_embd.weight".into(), vec![D as u64, VOCAB as u64], rnd(VOCAB * D, 0.5)));
        t.push(("output_norm.weight".into(), vec![D as u64], norm(D, 900)));
        for l in 0..N_LAYERS {
            let b = |s: &str| format!("blk.{l}.{s}");
            t.push((b("attn_norm.weight"), vec![D as u64], norm(D, 100 + l as u64)));
            t.push((b("post_attention_norm.weight"), vec![D as u64], norm(D, 200 + l as u64)));
            if recurrent(l) {
                t.push((b("attn_qkv.weight"), vec![D as u64, CONV_DIM as u64], rnd(CONV_DIM * D, 0.1)));
                t.push((b("attn_gate.weight"), vec![D as u64, VALUE_DIM as u64], rnd(VALUE_DIM * D, 0.1)));
                t.push((b("ssm_alpha.weight"), vec![D as u64, NV as u64], rnd(NV * D, 0.1)));
                t.push((b("ssm_beta.weight"), vec![D as u64, NV as u64], rnd(NV * D, 0.1)));
                t.push((b("ssm_conv1d.weight"), vec![CONV_K as u64, CONV_DIM as u64], rnd(CONV_DIM * CONV_K, 0.5)));
                t.push((b("ssm_dt.bias"), vec![NV as u64], rnd(NV, 1.0)));
                let a: Vec<f32> = rnd(NV, 1.0).into_iter().map(|v| -(v.exp())).collect();
                t.push((b("ssm_a"), vec![NV as u64], a));
                t.push((b("ssm_norm.weight"), vec![DS as u64], norm(DS, 300 + l as u64)));
                t.push((b("ssm_out.weight"), vec![VALUE_DIM as u64, D as u64], rnd(D * VALUE_DIM, 0.1)));
            } else {
                t.push((b("attn_q.weight"), vec![D as u64, (2 * N_HEADS * HD) as u64], rnd(2 * N_HEADS * HD * D, 0.1)));
                t.push((b("attn_k.weight"), vec![D as u64, (N_KV * HD) as u64], rnd(N_KV * HD * D, 0.1)));
                t.push((b("attn_v.weight"), vec![D as u64, (N_KV * HD) as u64], rnd(N_KV * HD * D, 0.1)));
                t.push((b("attn_q_norm.weight"), vec![HD as u64], norm(HD, 400 + l as u64)));
                t.push((b("attn_k_norm.weight"), vec![HD as u64], norm(HD, 500 + l as u64)));
                t.push((b("attn_output.weight"), vec![(N_HEADS * HD) as u64, D as u64], rnd(D * N_HEADS * HD, 0.1)));
            }
            if moe {
                let (d, f, e) = (D as u64, FFN as u64, N_EXP as u64);
                t.push((b("ffn_gate_inp.weight"), vec![d, e], rnd(N_EXP * D, 0.25)));
                t.push((b("ffn_gate_exps.weight"), vec![d, f, e], rnd(N_EXP * FFN * D, 0.1)));
                t.push((b("ffn_up_exps.weight"), vec![d, f, e], rnd(N_EXP * FFN * D, 0.1)));
                t.push((b("ffn_down_exps.weight"), vec![f, d, e], rnd(N_EXP * D * FFN, 0.1)));
                t.push((b("ffn_gate_inp_shexp.weight"), vec![d], rnd(D, 0.1)));
                t.push((b("ffn_gate_shexp.weight"), vec![d, f], rnd(FFN * D, 0.1)));
                t.push((b("ffn_up_shexp.weight"), vec![d, f], rnd(FFN * D, 0.1)));
                t.push((b("ffn_down_shexp.weight"), vec![f, d], rnd(D * FFN, 0.1)));
                continue;
            }
            t.push((b("ffn_gate.weight"), vec![D as u64, FFN as u64], rnd(FFN * D, 0.1)));
            t.push((b("ffn_up.weight"), vec![D as u64, FFN as u64], rnd(FFN * D, 0.1)));
            t.push((b("ffn_down.weight"), vec![FFN as u64, D as u64], rnd(D * FFN, 0.1)));
        }
        Self { t, moe, packed: HashMap::new() }
    }

    /// Stores tensor `name` as `kind`.
    fn pack(&mut self, name: &str, kind: u32) {
        let v = &mut self.t.iter_mut().find(|(n, _, _)| n == name).unwrap_or_else(|| panic!("no {name}")).2;
        let (bytes, vals) = pack(kind, v);
        *v = vals;
        self.packed.insert(name.to_string(), (kind, bytes));
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.t.iter().find(|(n, _, _)| n == name).unwrap_or_else(|| panic!("no {name}")).2
    }

    fn matvec(&self, name: &str, x: &[f32], rows: usize) -> Vec<f32> {
        Self::mul(self.get(name), name, x, rows)
    }

    /// `x` times expert `e` of a stacked tensor.
    fn matvec_exp(&self, name: &str, e: usize, x: &[f32], rows: usize) -> Vec<f32> {
        let n = rows * x.len();
        Self::mul(&self.get(name)[e * n..(e + 1) * n], name, x, rows)
    }

    /// SwiGLU FFN with tensors `ffn_{gate,up,down}{suffix}`, of one expert when `e` is set.
    fn swiglu(&self, l: usize, suffix: &str, e: Option<usize>, x: &[f32]) -> Vec<f32> {
        let m = |p: &str, x: &[f32], rows: usize| self.matvec_exp(&format!("blk.{l}.ffn_{p}{suffix}.weight"), e.unwrap_or(0), x, rows);
        let (g, u) = (m("gate", x, FFN), m("up", x, FFN));
        let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| (silu(g as f64) * u as f64) as f32).collect();
        m("down", &a, D)
    }

    /// Softmax router, top `N_USED` renormalized, plus the shared expert times its sigmoid gate.
    fn moe_ffn(&self, l: usize, x: &[f32]) -> Vec<f32> {
        let lg = self.matvec(&format!("blk.{l}.ffn_gate_inp.weight"), x, N_EXP);
        let p: Vec<f64> = lg.iter().map(|&v| (v as f64).exp()).collect();
        let mut order: Vec<usize> = (0..N_EXP).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        MARGIN.with(|m| m.set(m.get().min(lg[order[N_USED - 1]] - lg[order[N_USED]])));
        let sum: f64 = order[..N_USED].iter().map(|&e| p[e]).sum();
        let gate = sigmoid(self.matvec(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), x, 1)[0] as f64);
        let mut y: Vec<f64> = self.swiglu(l, "_shexp", None, x).iter().map(|&v| v as f64 * gate).collect();
        for &e in &order[..N_USED] {
            for (y, v) in y.iter_mut().zip(self.swiglu(l, "_exps", Some(e), x)) {
                *y += p[e] / sum * v as f64;
            }
        }
        y.iter().map(|&v| v as f32).collect()
    }

    fn mul(w: &[f32], name: &str, x: &[f32], rows: usize) -> Vec<f32> {
        let cols = x.len();
        assert_eq!(w.len(), rows * cols, "{name}");
        (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c] as f64).sum::<f64>() as f32).collect()
    }

    fn write(&self, path: &Path) {
        fn u32_(b: &mut Vec<u8>, v: u32) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn u64_(b: &mut Vec<u8>, v: u64) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn s_(b: &mut Vec<u8>, s: &str) {
            u64_(b, s.len() as u64);
            b.extend_from_slice(s.as_bytes());
        }
        let arch = if self.moe { "qwen35moe" } else { "qwen35" };
        let mut u32s = vec![
            ("embedding_length", D as u32),
            ("block_count", N_LAYERS as u32),
            ("attention.head_count", N_HEADS as u32),
            ("attention.head_count_kv", N_KV as u32),
            ("attention.key_length", HD as u32),
            ("attention.value_length", HD as u32),
            ("rope.dimension_count", N_ROT as u32),
            ("ssm.conv_kernel", CONV_K as u32),
            ("ssm.state_size", DS as u32),
            ("ssm.group_count", NK as u32),
            ("ssm.time_step_rank", NV as u32),
            ("ssm.inner_size", VALUE_DIM as u32),
            ("full_attention_interval", INTERVAL as u32),
        ];
        if self.moe {
            // As in the real files: no `feed_forward_length`.
            u32s.extend([
                ("expert_count", N_EXP as u32),
                ("expert_used_count", N_USED as u32),
                ("expert_feed_forward_length", FFN as u32),
                ("expert_shared_feed_forward_length", FFN as u32),
            ]);
        } else {
            u32s.push(("feed_forward_length", FFN as u32));
        }
        let f32s: [(&str, f32); 2] = [("rope.freq_base", THETA as f32), ("attention.layer_norm_rms_epsilon", EPS)];
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        u32_(&mut buf, 3);
        u64_(&mut buf, self.t.len() as u64);
        u64_(&mut buf, (1 + u32s.len() + f32s.len()) as u64);
        s_(&mut buf, "general.architecture");
        u32_(&mut buf, 8);
        s_(&mut buf, arch);
        for (k, v) in u32s {
            s_(&mut buf, &format!("{arch}.{k}"));
            u32_(&mut buf, 4);
            u32_(&mut buf, v);
        }
        for (k, v) in f32s {
            s_(&mut buf, &format!("{arch}.{k}"));
            u32_(&mut buf, 6);
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut off = 0u64;
        for (name, dims, v) in &self.t {
            s_(&mut buf, name);
            u32_(&mut buf, dims.len() as u32);
            for &d in dims {
                u64_(&mut buf, d);
            }
            let (kind, len) = self.packed.get(name).map_or((0, v.len() * 4), |(k, b)| (*k, b.len()));
            u32_(&mut buf, kind);
            u64_(&mut buf, off);
            off += (len as u64 + 31) & !31;
        }
        buf.resize(buf.len() + (32 - buf.len() % 32) % 32, 0);
        for (name, _, v) in &self.t {
            match self.packed.get(name) {
                Some((_, bytes)) => buf.extend_from_slice(bytes),
                None => v.iter().for_each(|x| buf.extend_from_slice(&x.to_le_bytes())),
            }
            buf.resize(buf.len() + (32 - buf.len() % 32) % 32, 0);
        }
        File::create(path).unwrap().write_all(&buf).unwrap();
    }
}

fn rmsnorm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps as f64).sqrt();
    x.iter().enumerate().map(|(i, &v)| (v as f64 * inv) as f32 * w.map_or(1.0, |w| w[i])).collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// NEOX RoPE over the first `N_ROT` dims of a head.
fn rope(h: &mut [f32], pos: usize) {
    let half = N_ROT / 2;
    for i in 0..half {
        let a = pos as f64 * THETA.powf(-2.0 * i as f64 / N_ROT as f64);
        let (s, c) = a.sin_cos();
        let (x0, x1) = (h[i] as f64, h[i + half] as f64);
        h[i] = (x0 * c - x1 * s) as f32;
        h[i + half] = (x0 * s + x1 * c) as f32;
    }
}

fn l2norm(x: &[f32], eps: f32) -> Vec<f64> {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    x.iter().map(|&v| v as f64 / (ss + eps as f64).sqrt()).collect()
}

/// Logits of every position of `tokens`.
fn reference_logits(m: &Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut kc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); N_LAYERS];
    let mut vc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); N_LAYERS];
    let mut conv_hist: Vec<Vec<Vec<f32>>> = vec![vec![vec![0.0; CONV_DIM]; CONV_K - 1]; N_LAYERS];
    // S[layer][head][i][j], i over keys, j over values.
    let mut ssm: Vec<Vec<f64>> = vec![vec![0.0; NV * DS * DS]; N_LAYERS];
    let emb = m.get("token_embd.weight");
    let mut all = Vec::new();
    for (p, &tok) in tokens.iter().enumerate() {
        let mut x: Vec<f32> = emb[tok as usize * D..(tok as usize + 1) * D].to_vec();
        for l in 0..N_LAYERS {
            let b = |s: &str| format!("blk.{l}.{s}");
            let xn = rmsnorm(&x, Some(m.get(&b("attn_norm.weight"))), EPS);
            let mix: Vec<f32> = if recurrent(l) {
                let qkv = m.matvec(&b("attn_qkv.weight"), &xn, CONV_DIM);
                let z = m.matvec(&b("attn_gate.weight"), &xn, VALUE_DIM);
                let al = m.matvec(&b("ssm_alpha.weight"), &xn, NV);
                let be = m.matvec(&b("ssm_beta.weight"), &xn, NV);
                let w = m.get(&b("ssm_conv1d.weight"));
                let conv: Vec<f32> = (0..CONV_DIM)
                    .map(|c| {
                        let mut s = 0.0f64;
                        for k in 0..CONV_K - 1 {
                            s += conv_hist[l][k][c] as f64 * w[c * CONV_K + k] as f64;
                        }
                        s += qkv[c] as f64 * w[c * CONV_K + CONV_K - 1] as f64;
                        silu(s) as f32
                    })
                    .collect();
                conv_hist[l].remove(0);
                conv_hist[l].push(qkv.clone());
                let (dt, a, nw) = (m.get(&b("ssm_dt.bias")), m.get(&b("ssm_a")), m.get(&b("ssm_norm.weight")));
                let mut o = vec![0.0f32; VALUE_DIM];
                for h in 0..NV {
                    let hk = h % NK;
                    let q = l2norm(&conv[hk * DS..(hk + 1) * DS], EPS);
                    let k = l2norm(&conv[KEY_DIM + hk * DS..KEY_DIM + (hk + 1) * DS], EPS);
                    let v = &conv[2 * KEY_DIM + h * DS..2 * KEY_DIM + (h + 1) * DS];
                    let beta = sigmoid(be[h] as f64);
                    let sp = {
                        let t = (al[h] + dt[h]) as f64;
                        if t > 20.0 {
                            t
                        } else {
                            (1.0 + t.exp()).ln()
                        }
                    };
                    let decay = (sp * a[h] as f64).exp();
                    let s = &mut ssm[l][h * DS * DS..(h + 1) * DS * DS];
                    for e in s.iter_mut() {
                        *e *= decay;
                    }
                    for j in 0..DS {
                        let kv: f64 = (0..DS).map(|i| s[i * DS + j] * k[i]).sum();
                        let delta = (v[j] as f64 - kv) * beta;
                        for i in 0..DS {
                            s[i * DS + j] += k[i] * delta;
                        }
                    }
                    let oh: Vec<f32> = (0..DS)
                        .map(|j| ((0..DS).map(|i| s[i * DS + j] * q[i]).sum::<f64>() / (DS as f64).sqrt()) as f32)
                        .collect();
                    let on = rmsnorm(&oh, Some(nw), EPS);
                    for j in 0..DS {
                        o[h * DS + j] = (on[j] as f64 * silu(z[h * DS + j] as f64)) as f32;
                    }
                }
                m.matvec(&b("ssm_out.weight"), &o, D)
            } else {
                let qg = m.matvec(&b("attn_q.weight"), &xn, 2 * N_HEADS * HD);
                let k = m.matvec(&b("attn_k.weight"), &xn, N_KV * HD);
                let v = m.matvec(&b("attn_v.weight"), &xn, N_KV * HD);
                let mut kk = Vec::new();
                for g in 0..N_KV {
                    let mut kh = rmsnorm(&k[g * HD..(g + 1) * HD], Some(m.get(&b("attn_k_norm.weight"))), EPS);
                    rope(&mut kh, p);
                    kk.extend(kh);
                }
                kc[l].push(kk);
                vc[l].push(v);
                let mut att = vec![0.0f32; N_HEADS * HD];
                for h in 0..N_HEADS {
                    let mut q = rmsnorm(&qg[2 * h * HD..(2 * h + 1) * HD], Some(m.get(&b("attn_q_norm.weight"))), EPS);
                    rope(&mut q, p);
                    let gate = &qg[(2 * h + 1) * HD..(2 * h + 2) * HD];
                    let g = h / (N_HEADS / N_KV);
                    let sc: Vec<f64> = (0..=p)
                        .map(|t| (0..HD).map(|i| q[i] as f64 * kc[l][t][g * HD + i] as f64).sum::<f64>() / (HD as f64).sqrt())
                        .collect();
                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let zs: f64 = e.iter().sum();
                    for i in 0..HD {
                        let o: f64 = (0..=p).map(|t| e[t] / zs * vc[l][t][g * HD + i] as f64).sum();
                        att[h * HD + i] = (o * sigmoid(gate[i] as f64)) as f32;
                    }
                }
                m.matvec(&b("attn_output.weight"), &att, D)
            };
            for i in 0..D {
                x[i] += mix[i];
            }
            let f = rmsnorm(&x, Some(m.get(&b("post_attention_norm.weight"))), EPS);
            let y = if m.moe { m.moe_ffn(l, &f) } else { m.swiglu(l, "", None, &f) };
            for i in 0..D {
                x[i] += y[i];
            }
        }
        let xn = rmsnorm(&x, Some(m.get("output_norm.weight")), EPS);
        all.push(m.matvec("token_embd.weight", &xn, VOCAB));
    }
    all
}

/// `n` tokens for which every layer routes clearly: with a near-tie, rounding alone can change the
/// chosen expert, which no engine can match. (A dense model takes the first `n` candidates.)
fn clear_tokens(m: &Model, n: usize) -> Vec<u32> {
    let mut toks: Vec<u32> = Vec::new();
    for i in 0..VOCAB as u32 {
        toks.push((i * 37 + 5) % VOCAB as u32);
        MARGIN.with(|g| g.set(f32::INFINITY));
        reference_logits(m, &toks);
        if MARGIN.with(|g| g.get()) < 0.35 {
            toks.pop();
        }
        if toks.len() == n {
            return toks;
        }
    }
    panic!("no clearly routed token sequence");
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    dot / (na * nb)
}

#[test]
fn qwen35_synthetic_matches_reference() {
    check_synthetic(Model::new(false), "beebit_test_qwen35_synth.gguf");
}

#[test]
fn qwen35_moe_synthetic_matches_reference() {
    check_synthetic(Model::new(true), "beebit_test_qwen35moe_synth.gguf");
}

/// "UD" files mix formats inside one layer, also ones that need their input prepared differently
/// (IQ4_NL and Q8_0 against IQ4_XS). Qwen3.8-27B-UD-Q4_K_M crashed on this.
#[test]
fn qwen35_mixed_formats_in_one_layer() {
    let mut m = Model::new(false);
    for (l, gate, up, down) in [(0, IQ4_NL, IQ4_XS, IQ4_NL), (1, IQ4_XS, IQ4_NL, IQ4_XS), (2, Q8_0, IQ4_XS, Q8_0), (3, IQ4_NL, IQ4_NL, IQ4_XS)] {
        m.pack(&format!("blk.{l}.ffn_gate.weight"), gate);
        m.pack(&format!("blk.{l}.ffn_up.weight"), up);
        m.pack(&format!("blk.{l}.ffn_down.weight"), down);
        let mix: &[(&str, u32)] = match l {
            0 => &[("attn_qkv", IQ4_NL), ("attn_gate", IQ4_XS)],
            1 => &[("attn_q", IQ4_XS), ("attn_k", Q8_0), ("attn_v", Q8_0), ("attn_output", IQ4_NL)],
            2 => &[("attn_qkv", IQ4_XS), ("attn_gate", Q8_0)],
            _ => &[("attn_q", IQ4_NL), ("attn_k", IQ4_XS), ("attn_v", Q8_0), ("attn_output", IQ4_XS)],
        };
        for (n, kind) in mix {
            m.pack(&format!("blk.{l}.{n}.weight"), *kind);
        }
    }
    check_synthetic(m, "beebit_test_qwen35_mixed.gguf");
}

fn check_synthetic(m: Model, file: &str) {
    let path = std::env::temp_dir().join(file);
    m.write(&path);
    let gguf = GgufFile::open(&path).expect("open synthetic qwen35");
    let pool = SubCorePool::new(4);
    let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 64, None).expect("load synthetic qwen35");
    assert_eq!(eng.cfg.layer_dims.iter().map(|ld| ld.recurrent).collect::<Vec<_>>(), vec![true, false, true, false]);
    assert_eq!(eng.cfg.kv_values_per_token(), 2 * N_KV * HD);
    assert_eq!(eng.moe_experts, m.moe.then_some((N_EXP, N_USED)));

    let tokens = clear_tokens(&m, 12);
    let want = reference_logits(&m, &tokens);

    let (mut kv_d, mut sc_d) = (eng.new_kv_cache(), eng.new_scratch(&pool));
    let mut logits = Vec::new();
    let mut decode = Vec::new();
    for (p, &t) in tokens.iter().enumerate() {
        eng.forward_token_logits(t, p, &mut kv_d, &mut sc_d, &pool, EngineMode::Exact, &mut logits);
        let c = cosine(&logits, &want[p]);
        eprintln!("decode pos {p}: cosine {c:.5}");
        // Q8 weights and activations: 0.995-0.999 (a wrong key head per value head gives 0.1-0.9).
        assert!(c > 0.99, "decode pos {p}: cosine {c} to the reference");
        decode.push(logits.clone());
    }

    // Prefill of every prefix: the same bits as decode (the recurrent state restarts at 0).
    for n in [1usize, 5, 12] {
        let (mut kv_b, mut sc_b) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        let mut lb = Vec::new();
        eng.prefill_tokens_logits(&tokens[..n], 0, &mut kv_b, &mut sc_b, &pool, EngineMode::Exact, &mut lb);
        assert!(lb == decode[n - 1], "prefill of {n} tokens differs from decode");
    }
    // Prefill in two chunks continues the state.
    let (mut kv_c, mut sc_c) = (eng.new_kv_cache(), eng.new_scratch(&pool));
    let mut lc = Vec::new();
    eng.prefill_tokens_logits(&tokens[..7], 0, &mut kv_c, &mut sc_c, &pool, EngineMode::Exact, &mut lc);
    eng.prefill_tokens_logits(&tokens[7..], 7, &mut kv_c, &mut sc_c, &pool, EngineMode::Exact, &mut lc);
    assert!(lc == decode[11], "chunked prefill differs from decode");
    // A reused cache starts over at position 0.
    eng.prefill_tokens_logits(&tokens[..5], 0, &mut kv_c, &mut sc_c, &pool, EngineMode::Exact, &mut lc);
    assert!(lc == decode[4], "state not reset at position 0");

    let _ = std::fs::remove_file(&path);
}

/// Chat turns of a recurrent model continue from the state saved at the shared prefix: same next
/// token and logits as running the whole prompt, for a longer prompt and for a retry; a prompt that
/// differs, or a restart at position 0, must not use it.
#[test]
fn qwen35_resumes_from_saved_state() {
    let path = std::env::temp_dir().join("beebit_test_qwen35_resume.gguf");
    Model::new(false).write(&path);
    let gguf = GgufFile::open(&path).unwrap();
    let pool = SubCorePool::new(4);
    let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 64, None).unwrap();
    let ids = |r: std::ops::Range<u32>| r.map(|i| (i * 37 + 5) % VOCAB as u32).collect::<Vec<u32>>();
    let decode = |kv: &mut beebit::engine::KvCache, toks: &[u32], start: usize| {
        let mut sc = eng.new_scratch(&pool);
        let mut logits = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            eng.forward_token_logits(t, start + i, kv, &mut sc, &pool, EngineMode::Exact, &mut logits);
        }
        logits
    };
    let mut kv = eng.new_kv_cache();
    let first = ids(0..14);
    assert_eq!(kv.resume_recurrent(&first), 0);
    decode(&mut kv, &first[..10], 0);
    kv.save_recurrent(&first[..10]);
    decode(&mut kv, &first[10..], 10); // rest of the prompt and a "reply"
    decode(&mut kv, &[3, 4, 5], 14);

    // Next turn: same 10 tokens, then a different rendering of the reply and a new message.
    let mut next = first[..10].to_vec();
    next.extend(ids(40..52));
    for _ in 0..2 {
        assert_eq!(kv.resume_recurrent(&next), 10);
        let got = decode(&mut kv, &next[10..], 10);
        let want = decode(&mut eng.new_kv_cache(), &next, 0);
        assert!(got == want, "resumed logits differ from a full run");
    }
    // Saved after the reply too: a prompt that repeats the reply goes on from there, a retry of the
    // question from the earlier place, and after that the later one is gone (overwritten).
    kv.save_recurrent(&next);
    let mut third = next.clone();
    third.extend(ids(60..66));
    for _ in 0..2 {
        assert_eq!(kv.resume_recurrent(&third), next.len());
        let got = decode(&mut kv, &third[next.len()..], next.len());
        assert!(got == decode(&mut eng.new_kv_cache(), &third, 0), "resumed after the reply: other logits");
    }
    assert_eq!(kv.resume_recurrent(&next), 10);
    assert_eq!(kv.resume_recurrent(&third), 10, "the later state must go when the earlier one is used");
    let mut other = next.clone();
    other[4] ^= 1;
    assert_eq!(kv.resume_recurrent(&other), 0);
    assert_eq!(kv.resume_recurrent(&next[..10]), 0, "nothing left to run");
    decode(&mut kv, &other, 0);
    assert_eq!(kv.resume_recurrent(&next), 0, "a restart at position 0 drops the saved state");
    let _ = std::fs::remove_file(&path);
}
