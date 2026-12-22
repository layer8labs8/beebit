//! Gemma 4 on a small synthetic model: per-layer head sizes and FFN widths, shared K/V layers,
//! a full-attention layer without `attn_v` (V = K), per-layer embeddings, output scales and
//! logit softcapping. The engine is checked against a plain f32 reference written from
//! llama.cpp's `gemma4.cpp`, and decode against prefill.

use beebit::engine::{Engine, EngineMode, KvCache};
use beebit::fast_head::LmHeadStrategy;
use beebit::gguf::GgufFile;
use beebit::threadpool::SubCorePool;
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
const N_HEADS: usize = 4;
const SWA: [bool; N_LAYERS] = [true, false, true, false];
const KV_HEADS: [usize; N_LAYERS] = [2, 1, 2, 1];
const FFN: [usize; N_LAYERS] = [256, 512, 256, 512];
const HD_SWA: usize = 64;
const HD_FULL: usize = 128;
const SHARED: usize = 2;
const PLE: usize = 32;
const VOCAB: usize = 320;
const WINDOW: usize = 6;
const EPS: f32 = 1e-6;
thread_local! {
    /// Smallest router-logit gap between the last used and the first unused expert since it was reset.
    static MARGIN: std::cell::Cell<f32> = const { std::cell::Cell::new(f32::INFINITY) };
}
const SOFTCAP: f32 = 30.0;
/// MoE variant (26B-A4B): routed experts next to the normal FFN, used per token, expert width.
const N_EXP: usize = 8;
const N_USED: usize = 2;
const EXP_FF: usize = 320;

fn hd(l: usize) -> usize {
    if SWA[l] {
        HD_SWA
    } else {
        HD_FULL
    }
}

/// Layer whose K/V layer `l` reads.
fn kv_src(l: usize) -> usize {
    let from = N_LAYERS - SHARED;
    if l < from {
        l
    } else {
        from - if SWA[l] { 2 } else { 1 }
    }
}

/// Weights by name: `(gguf dims, values)`.
struct Model {
    t: Vec<(String, Vec<u64>, Vec<f32>)>,
    moe: bool,
}

impl Model {
    fn new(moe: bool) -> Self {
        let mut t = Vec::new();
        let mut seed = 1u64;
        let add = |t: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: String, dims: Vec<u64>, v: Vec<f32>| {
            t.push((name, dims, v));
        };
        let mut rnd = |n: usize, s: f32| {
            seed += 1;
            det_rand(seed, n, s)
        };
        let norm = |n: usize, seed: u64| det_rand(seed, n, 0.3).into_iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        add(&mut t, "token_embd.weight".into(), vec![D as u64, VOCAB as u64], rnd(VOCAB * D, 0.05));
        add(&mut t, "output_norm.weight".into(), vec![D as u64], norm(D, 900));
        // Proportional RoPE of the full layers: the second half of the pairs does not rotate.
        let ff: Vec<f32> = (0..HD_FULL / 2).map(|i| if i < HD_FULL / 4 { 1.0 } else { 1e30 }).collect();
        add(&mut t, "rope_freqs.weight".into(), vec![(HD_FULL / 2) as u64], ff);
        add(
            &mut t,
            "per_layer_token_embd.weight".into(),
            vec![(PLE * N_LAYERS) as u64, VOCAB as u64],
            rnd(VOCAB * PLE * N_LAYERS, 0.5),
        );
        add(&mut t, "per_layer_model_proj.weight".into(), vec![D as u64, (PLE * N_LAYERS) as u64], rnd(PLE * N_LAYERS * D, 0.1));
        add(&mut t, "per_layer_proj_norm.weight".into(), vec![PLE as u64], norm(PLE, 901));
        for l in 0..N_LAYERS {
            let (h, nkv, m) = (hd(l), KV_HEADS[l], FFN[l]);
            let (q, kv) = (N_HEADS * h, nkv * h);
            let b = |s: &str| format!("blk.{l}.{s}");
            add(&mut t, b("attn_norm.weight"), vec![D as u64], norm(D, 100 + l as u64));
            add(&mut t, b("attn_q.weight"), vec![D as u64, q as u64], rnd(q * D, 0.08));
            // Attention has no 1/sqrt(d) scale: small q/k norms keep the scores near 1, as in trained
            // models, so the softmax is not an argmax that Q8 noise can flip.
            let small = |n: usize, seed: u64| norm(n, seed).into_iter().map(|v| v * 0.3).collect::<Vec<f32>>();
            add(&mut t, b("attn_q_norm.weight"), vec![h as u64], small(h, 200 + l as u64));
            if kv_src(l) == l {
                add(&mut t, b("attn_k.weight"), vec![D as u64, kv as u64], rnd(kv * D, 0.08));
                add(&mut t, b("attn_k_norm.weight"), vec![h as u64], small(h, 300 + l as u64));
                if l != 1 {
                    add(&mut t, b("attn_v.weight"), vec![D as u64, kv as u64], rnd(kv * D, 0.08));
                }
            }
            add(&mut t, b("attn_output.weight"), vec![q as u64, D as u64], rnd(D * q, 0.08));
            add(&mut t, b("post_attention_norm.weight"), vec![D as u64], norm(D, 400 + l as u64));
            add(&mut t, b("ffn_norm.weight"), vec![D as u64], norm(D, 500 + l as u64));
            add(&mut t, b("ffn_gate.weight"), vec![D as u64, m as u64], rnd(m * D, 0.08));
            add(&mut t, b("ffn_up.weight"), vec![D as u64, m as u64], rnd(m * D, 0.08));
            add(&mut t, b("ffn_down.weight"), vec![m as u64, D as u64], rnd(D * m, 0.08));
            add(&mut t, b("post_ffw_norm.weight"), vec![D as u64], norm(D, 600 + l as u64));
            if moe {
                let (d, f, e) = (D as u64, EXP_FF as u64, N_EXP as u64);
                add(&mut t, b("ffn_gate_inp.weight"), vec![d, e], rnd(N_EXP * D, 4.0));
                add(&mut t, b("ffn_gate_inp.scale"), vec![d], norm(D, 1000 + l as u64));
                add(&mut t, b("ffn_down_exps.weight"), vec![f, d, e], rnd(N_EXP * D * EXP_FF, 0.08));
                add(&mut t, b("ffn_down_exps.scale"), vec![e], norm(N_EXP, 1100 + l as u64));
                add(&mut t, b("pre_ffw_norm_2.weight"), vec![d], norm(D, 1200 + l as u64));
                add(&mut t, b("post_ffw_norm_1.weight"), vec![d], norm(D, 1300 + l as u64));
                add(&mut t, b("post_ffw_norm_2.weight"), vec![d], norm(D, 1400 + l as u64));
                // Both layouts found in files: gate and up fused per expert, or two tensors.
                let gate_up = rnd(N_EXP * 2 * EXP_FF * D, 0.08);
                if l % 2 == 0 {
                    add(&mut t, b("ffn_gate_up_exps.weight"), vec![d, 2 * f, e], gate_up);
                } else {
                    let (gate, up) = gate_up.split_at(N_EXP * EXP_FF * D);
                    add(&mut t, b("ffn_gate_exps.weight"), vec![d, f, e], gate.to_vec());
                    add(&mut t, b("ffn_up_exps.weight"), vec![d, f, e], up.to_vec());
                }
            }
            add(&mut t, b("inp_gate.weight"), vec![D as u64, PLE as u64], rnd(PLE * D, 0.1));
            add(&mut t, b("proj.weight"), vec![PLE as u64, D as u64], rnd(D * PLE, 0.1));
            add(&mut t, b("post_norm.weight"), vec![D as u64], norm(D, 700 + l as u64));
            add(&mut t, b("layer_output_scale.weight"), vec![1], vec![0.5 + 0.2 * l as f32]);
        }
        Self { t, moe }
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.t.iter().find(|(n, _, _)| n == name).unwrap_or_else(|| panic!("no {name}")).2
    }

    fn has(&self, name: &str) -> bool {
        self.t.iter().any(|(n, _, _)| n == name)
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
        let mut kvs: Vec<Box<dyn Fn(&mut Vec<u8>)>> = Vec::new();
        let kv_u32 = |k: &'static str, v: u32| -> Box<dyn Fn(&mut Vec<u8>)> {
            Box::new(move |b| {
                s_(b, &format!("gemma4.{k}"));
                u32_(b, 4);
                u32_(b, v);
            })
        };
        let kv_f32 = |k: &'static str, v: f32| -> Box<dyn Fn(&mut Vec<u8>)> {
            Box::new(move |b| {
                s_(b, &format!("gemma4.{k}"));
                u32_(b, 6);
                b.extend_from_slice(&v.to_le_bytes());
            })
        };
        let kv_i32s = |k: &'static str, v: Vec<i32>| -> Box<dyn Fn(&mut Vec<u8>)> {
            Box::new(move |b| {
                s_(b, &format!("gemma4.{k}"));
                u32_(b, 9);
                u32_(b, 5);
                u64_(b, v.len() as u64);
                for &x in &v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            })
        };
        kvs.push(Box::new(|b| {
            s_(b, "general.architecture");
            u32_(b, 8);
            s_(b, "gemma4");
        }));
        kvs.push(kv_u32("embedding_length", D as u32));
        kvs.push(kv_i32s("feed_forward_length", FFN.iter().map(|&x| x as i32).collect()));
        kvs.push(kv_u32("block_count", N_LAYERS as u32));
        kvs.push(kv_u32("attention.head_count", N_HEADS as u32));
        kvs.push(kv_i32s("attention.head_count_kv", KV_HEADS.iter().map(|&x| x as i32).collect()));
        kvs.push(kv_u32("attention.key_length", HD_FULL as u32));
        kvs.push(kv_u32("attention.key_length_swa", HD_SWA as u32));
        kvs.push(kv_u32("rope.dimension_count", HD_FULL as u32));
        kvs.push(kv_u32("rope.dimension_count_swa", HD_SWA as u32));
        kvs.push(kv_f32("rope.freq_base", 1_000_000.0));
        kvs.push(kv_f32("rope.freq_base_swa", 10_000.0));
        kvs.push(kv_f32("attention.layer_norm_rms_epsilon", EPS));
        kvs.push(kv_u32("attention.sliding_window", WINDOW as u32));
        kvs.push(kv_u32("attention.shared_kv_layers", SHARED as u32));
        kvs.push(kv_u32("embedding_length_per_layer_input", PLE as u32));
        kvs.push(kv_f32("final_logit_softcapping", SOFTCAP));
        kvs.push(kv_u32("context_length", 4096));
        if self.moe {
            kvs.push(kv_u32("expert_count", N_EXP as u32));
            kvs.push(kv_u32("expert_used_count", N_USED as u32));
            kvs.push(kv_u32("expert_feed_forward_length", EXP_FF as u32));
        }
        kvs.push(Box::new(|b| {
            s_(b, "gemma4.attention.sliding_window_pattern");
            u32_(b, 9);
            u32_(b, 7);
            u64_(b, N_LAYERS as u64);
            b.extend(SWA.iter().map(|&x| x as u8));
        }));

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        u32_(&mut buf, 3);
        u64_(&mut buf, self.t.len() as u64);
        u64_(&mut buf, kvs.len() as u64);
        for kv in &kvs {
            kv(&mut buf);
        }
        let mut off = 0u64;
        for (name, dims, v) in &self.t {
            s_(&mut buf, name);
            u32_(&mut buf, dims.len() as u32);
            for &d in dims {
                u64_(&mut buf, d);
            }
            u32_(&mut buf, 0); // F32
            u64_(&mut buf, off);
            off += ((v.len() * 4) as u64 + 31) & !31;
        }
        buf.resize(buf.len() + (32 - buf.len() % 32) % 32, 0);
        for (_, _, v) in &self.t {
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            buf.resize(buf.len() + (32 - buf.len() % 32) % 32, 0);
        }
        File::create(path).unwrap().write_all(&buf).unwrap();
    }

    // ---- f32 reference ----

    fn matvec(&self, name: &str, x: &[f32], rows: usize) -> Vec<f32> {
        Self::mul(self.get(name), name, x, rows)
    }

    /// Routed experts of layer `l`: `h` is the hidden state before any FFN norm.
    fn experts(&self, l: usize, h: &[f32]) -> Vec<f32> {
        let b = |s: &str| format!("blk.{l}.{s}");
        let r: Vec<f32> = rmsnorm(h, Some(self.get(&b("ffn_gate_inp.scale"))), EPS).iter().map(|v| v / (D as f32).sqrt()).collect();
        let lg = self.matvec(&b("ffn_gate_inp.weight"), &r, N_EXP);
        let p: Vec<f64> = lg.iter().map(|&v| (v as f64).exp()).collect();
        let mut order: Vec<usize> = (0..N_EXP).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        MARGIN.with(|m| m.set(m.get().min(lg[order[N_USED - 1]] - lg[order[N_USED]])));
        let sum: f64 = order[..N_USED].iter().map(|&e| p[e]).sum();
        let x = rmsnorm(h, Some(self.get(&b("pre_ffw_norm_2.weight"))), EPS);
        let n = EXP_FF * D;
        let mut y = vec![0.0f32; D];
        for &e in &order[..N_USED] {
            let (gw, uw) = if self.has(&b("ffn_gate_up_exps.weight")) {
                let w = &self.get(&b("ffn_gate_up_exps.weight"))[2 * e * n..2 * (e + 1) * n];
                w.split_at(n)
            } else {
                (&self.get(&b("ffn_gate_exps.weight"))[e * n..(e + 1) * n], &self.get(&b("ffn_up_exps.weight"))[e * n..(e + 1) * n])
            };
            let (g, u) = (Self::mul(gw, "gate", &x, EXP_FF), Self::mul(uw, "up", &x, EXP_FF));
            let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| gelu(g) * u).collect();
            let o = Self::mul(&self.get(&b("ffn_down_exps.weight"))[e * n..(e + 1) * n], "down", &a, D);
            let w = (p[e] / sum) as f32 * self.get(&b("ffn_down_exps.scale"))[e];
            y.iter_mut().zip(&o).for_each(|(y, o)| *y += w * o);
        }
        rmsnorm(&y, Some(self.get(&b("post_ffw_norm_2.weight"))), EPS)
    }

    fn mul(w: &[f32], name: &str, x: &[f32], rows: usize) -> Vec<f32> {
        let cols = x.len();
        assert_eq!(w.len(), rows * cols, "{name}");
        (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c] as f64).sum::<f64>() as f32).collect()
    }
}

fn rmsnorm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps as f64).sqrt();
    x.iter().enumerate().map(|(i, &v)| (v as f64 * inv) as f32 * w.map_or(1.0, |w| w[i])).collect()
}

fn gelu(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())) as f32
}

/// NEOX RoPE over a whole head.
fn rope(h: &mut [f32], pos: usize, theta: f64, ff: Option<&[f32]>) {
    let n = h.len();
    let half = n / 2;
    for i in 0..half {
        let f = ff.map_or(1.0, |f| f[i] as f64);
        let a = pos as f64 * theta.powf(-2.0 * i as f64 / n as f64) / f;
        let (s, c) = a.sin_cos();
        let (x0, x1) = (h[i] as f64, h[i + half] as f64);
        h[i] = (x0 * c - x1 * s) as f32;
        h[i + half] = (x0 * s + x1 * c) as f32;
    }
}

/// Logits of every position of `tokens` (llama.cpp `gemma4.cpp` semantics, f32/f64 math).
fn reference_logits(m: &Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut cache_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); N_LAYERS];
    let mut cache_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); N_LAYERS];
    let emb = m.get("token_embd.weight");
    let mut all = Vec::new();
    for (p, &tok) in tokens.iter().enumerate() {
        let mut x: Vec<f32> = emb[tok as usize * D..(tok as usize + 1) * D].iter().map(|v| v * (D as f32).sqrt()).collect();
        // Per-layer inputs.
        let proj = m.matvec("per_layer_model_proj.weight", &x, PLE * N_LAYERS);
        let tab = &m.get("per_layer_token_embd.weight")[tok as usize * PLE * N_LAYERS..(tok as usize + 1) * PLE * N_LAYERS];
        let pn = m.get("per_layer_proj_norm.weight");
        let ple: Vec<Vec<f32>> = (0..N_LAYERS)
            .map(|l| {
                let s: Vec<f32> = proj[l * PLE..(l + 1) * PLE].iter().map(|v| v / (D as f32).sqrt()).collect();
                let n = rmsnorm(&s, Some(pn), EPS);
                (0..PLE).map(|j| (n[j] + tab[l * PLE + j] * (PLE as f32).sqrt()) / 2f32.sqrt()).collect()
            })
            .collect();
        for l in 0..N_LAYERS {
            let b = |s: &str| format!("blk.{l}.{s}");
            let (h, nkv) = (hd(l), KV_HEADS[l]);
            let (theta, ff) = if SWA[l] { (10_000.0, None) } else { (1_000_000.0, Some(m.get("rope_freqs.weight"))) };
            let xn = rmsnorm(&x, Some(m.get(&b("attn_norm.weight"))), EPS);
            let q = m.matvec(&b("attn_q.weight"), &xn, N_HEADS * h);
            let qs: Vec<Vec<f32>> = (0..N_HEADS)
                .map(|hh| {
                    let mut v = rmsnorm(&q[hh * h..(hh + 1) * h], Some(m.get(&b("attn_q_norm.weight"))), EPS);
                    rope(&mut v, p, theta, ff);
                    v
                })
                .collect();
            if kv_src(l) == l {
                let k = m.matvec(&b("attn_k.weight"), &xn, nkv * h);
                let v = if m.has(&b("attn_v.weight")) { m.matvec(&b("attn_v.weight"), &xn, nkv * h) } else { k.clone() };
                let mut kk = Vec::new();
                let mut vv = Vec::new();
                for g in 0..nkv {
                    let mut kh = rmsnorm(&k[g * h..(g + 1) * h], Some(m.get(&b("attn_k_norm.weight"))), EPS);
                    rope(&mut kh, p, theta, ff);
                    kk.extend(kh);
                    vv.extend(rmsnorm(&v[g * h..(g + 1) * h], None, EPS));
                }
                cache_k[l].push(kk);
                cache_v[l].push(vv);
            }
            let src = kv_src(l);
            let w0 = if SWA[l] { (p + 1).saturating_sub(WINDOW) } else { 0 };
            let mut att = vec![0.0f32; N_HEADS * h];
            for hh in 0..N_HEADS {
                let g = hh / (N_HEADS / nkv);
                let scores: Vec<f64> = (w0..=p)
                    .map(|t| (0..h).map(|i| qs[hh][i] as f64 * cache_k[src][t][g * h + i] as f64).sum::<f64>())
                    .collect();
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for (j, t) in (w0..=p).enumerate() {
                    for i in 0..h {
                        att[hh * h + i] += (e[j] / z * cache_v[src][t][g * h + i] as f64) as f32;
                    }
                }
            }
            let o = m.matvec(&b("attn_output.weight"), &att, D);
            let o = rmsnorm(&o, Some(m.get(&b("post_attention_norm.weight"))), EPS);
            for i in 0..D {
                x[i] += o[i];
            }
            let f = rmsnorm(&x, Some(m.get(&b("ffn_norm.weight"))), EPS);
            let g = m.matvec(&b("ffn_gate.weight"), &f, FFN[l]);
            let u = m.matvec(&b("ffn_up.weight"), &f, FFN[l]);
            let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| gelu(g) * u).collect();
            let mut y = m.matvec(&b("ffn_down.weight"), &a, D);
            if m.moe {
                y = rmsnorm(&y, Some(m.get(&b("post_ffw_norm_1.weight"))), EPS);
                y.iter_mut().zip(m.experts(l, &x)).for_each(|(y, e)| *y += e);
            }
            let y = rmsnorm(&y, Some(m.get(&b("post_ffw_norm.weight"))), EPS);
            for i in 0..D {
                x[i] += y[i];
            }
            let gt = m.matvec(&b("inp_gate.weight"), &x, PLE);
            let gt: Vec<f32> = gt.iter().zip(&ple[l]).map(|(&g, &e)| gelu(g) * e).collect();
            let y = m.matvec(&b("proj.weight"), &gt, D);
            let y = rmsnorm(&y, Some(m.get(&b("post_norm.weight"))), EPS);
            let sc = m.get(&b("layer_output_scale.weight"))[0];
            for i in 0..D {
                x[i] = (x[i] + y[i]) * sc;
            }
        }
        let xn = rmsnorm(&x, Some(m.get("output_norm.weight")), EPS);
        let logits = m.matvec("token_embd.weight", &xn, VOCAB);
        all.push(logits.iter().map(|&z| (z / SOFTCAP).tanh() * SOFTCAP).collect());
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
fn gemma4_synthetic_matches_reference() {
    check_synthetic(Model::new(false), "beebit_test_gemma4_synth.gguf");
}

#[test]
fn gemma4_moe_synthetic_matches_reference() {
    check_synthetic(Model::new(true), "beebit_test_gemma4_moe_synth.gguf");
}

fn check_synthetic(m: Model, file: &str) {
    let path = std::env::temp_dir().join(file);
    m.write(&path);
    let gguf = GgufFile::open(&path).expect("open synthetic gemma4");
    let pool = SubCorePool::new(4);
    let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 64, None).expect("load synthetic gemma4");

    // Shape: per-layer dims and K/V sources.
    let dims: Vec<(usize, usize, usize, usize)> =
        eng.cfg.layer_dims.iter().map(|ld| (ld.head_dim, ld.num_kv_heads, ld.ffn, ld.kv_src)).collect();
    assert_eq!(dims, vec![(64, 2, 256, 0), (128, 1, 512, 1), (64, 2, 256, 0), (128, 1, 512, 1)]);
    let kv: KvCache = eng.new_kv_cache();
    assert_eq!(kv.own_layers().map(|(l, _)| l).collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(kv.offset(2, 1, 3), kv.offset(0, 1, 3));
    assert_eq!(eng.cfg.kv_values_per_token(), 128 + 128);

    // 12 tokens: longer than the sliding window.
    let tokens = clear_tokens(&m, 12);
    let want = reference_logits(&m, &tokens);

    // Decode, token by token.
    let (mut kv_d, mut sc_d) = (eng.new_kv_cache(), eng.new_scratch(&pool));
    let mut logits = Vec::new();
    let mut decode_last = Vec::new();
    for (p, &t) in tokens.iter().enumerate() {
        eng.forward_token_logits(t, p, &mut kv_d, &mut sc_d, &pool, EngineMode::Exact, &mut logits);
        let c = cosine(&logits, &want[p]);
        eprintln!("decode pos {p}: cosine {c:.5}");
        // Q8 weights and activations: about 0.999 (without RoPE in the reference it drops to ~0.8).
        assert!(c > 0.997, "decode pos {p}: cosine {c} to the reference");
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let (w, sd) = (&want[p], (want[p].iter().map(|z| z * z).sum::<f32>() / VOCAB as f32).sqrt());
        // The best token of the reference, or one it scores the same within the rounding noise.
        assert!(w[am(w)] - w[am(&logits)] < 0.1 * sd, "decode pos {p}: argmax differs from the reference");
        assert!(logits.iter().all(|z| z.abs() <= SOFTCAP), "softcap not applied");
        decode_last = logits.clone();
    }

    // Prefill of the whole prompt: the same bits as decode.
    let (mut kv_b, mut sc_b) = (eng.new_kv_cache(), eng.new_scratch(&pool));
    let mut logits_b = Vec::new();
    eng.prefill_tokens_logits(&tokens, 0, &mut kv_b, &mut sc_b, &pool, EngineMode::Exact, &mut logits_b);
    assert!(logits_b == decode_last, "prefill logits differ from decode");

    // Prefill for generation runs only the last token of a batch through the layers without their own
    // K/V. In any split of the prompt it must leave the state of decode: the next token has the same bits.
    let last = tokens.len() - 1;
    for cut in [0usize, 5, 9] {
        let (mut kv_h, mut sc_h) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        eng.prefill_hidden_only(&tokens[..cut], 0, &mut kv_h, &mut sc_h, &pool, EngineMode::Exact);
        eng.prefill_hidden_only(&tokens[cut..last], cut, &mut kv_h, &mut sc_h, &pool, EngineMode::Exact);
        let mut next = Vec::new();
        eng.forward_token_logits(tokens[last], last, &mut kv_h, &mut sc_h, &pool, EngineMode::Exact, &mut next);
        assert!(next == decode_last, "cut {cut}: decode after prefill differs");
        let full = LmHeadStrategy::FullDense;
        let (mut kv_g, mut sc_g) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        eng.prefill_hidden_only(&tokens[..cut], 0, &mut kv_g, &mut sc_g, &pool, EngineMode::Exact);
        let got = eng.prefill_tokens_greedy(&tokens[cut..], cut, &mut kv_g, &mut sc_g, &pool, EngineMode::Exact, full);
        let (mut kv_1, mut sc_1) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        let mut one = (0, 0.0);
        for (p, &t) in tokens.iter().enumerate() {
            one = eng.forward_token_greedy(t, p, &mut kv_1, &mut sc_1, &pool, EngineMode::Exact, full);
        }
        // Prefill attention sums in another float order than decode, so the score may differ in the last bits.
        assert_eq!(got.0, one.0, "cut {cut}: greedy token after prefill");
        assert!((got.1 - one.1).abs() <= 1e-5 * one.1.abs(), "cut {cut}: score {} vs {}", got.1, one.1);
    }

    let _ = std::fs::remove_file(&path);
}

/// Gemma 4 tokenizer: `▁` for spaces, BPE merges by rank inside runs of text and of newlines,
/// `<0xXX>` bytes for unknown text, chat tokens split out; decoding maps the thinking channel
/// to `<think>`.
#[test]
fn gemma4_tokenizer_bpe() {
    use beebit::tokenizer::BpeTokenizer;
    let mut toks: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|channel>", "<channel|>"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut types = vec![3i32, 1, 3, 3, 3, 3, 3, 4, 4];
    for b in 0..256 {
        toks.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    let words = ["▁", "h", "e", "l", "o", "he", "ll", "hell", "hello", "▁hello", "\n", "\n\n", "w", "r", "d", "wo", "▁w"];
    for w in words {
        toks.push(w.to_string());
        types.push(1);
    }
    // Rank order: "l l" first, then "h e", "he ll", "hell o", "▁ hello", "\n \n", "w o", "▁ w".
    let merges = ["l l", "h e", "he ll", "hell o", "▁ hello", "\n \n", "w o", "▁ w"];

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
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    u32_(&mut buf, 3);
    u64_(&mut buf, 0);
    u64_(&mut buf, 7);
    s_(&mut buf, "general.architecture");
    u32_(&mut buf, 8);
    s_(&mut buf, "gemma4");
    s_(&mut buf, "tokenizer.ggml.model");
    u32_(&mut buf, 8);
    s_(&mut buf, "gemma4");
    s_(&mut buf, "tokenizer.ggml.tokens");
    u32_(&mut buf, 9);
    u32_(&mut buf, 8);
    u64_(&mut buf, toks.len() as u64);
    for t in &toks {
        s_(&mut buf, t);
    }
    s_(&mut buf, "tokenizer.ggml.token_type");
    u32_(&mut buf, 9);
    u32_(&mut buf, 5);
    u64_(&mut buf, types.len() as u64);
    for t in &types {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    s_(&mut buf, "tokenizer.ggml.merges");
    u32_(&mut buf, 9);
    u32_(&mut buf, 8);
    u64_(&mut buf, merges.len() as u64);
    for m in merges {
        s_(&mut buf, m);
    }
    s_(&mut buf, "tokenizer.ggml.bos_token_id");
    u32_(&mut buf, 4);
    u32_(&mut buf, 2);
    s_(&mut buf, "tokenizer.ggml.eos_token_id");
    u32_(&mut buf, 4);
    u32_(&mut buf, 6);
    buf.resize(buf.len() + (32 - buf.len() % 32) % 32, 0);
    let path = std::env::temp_dir().join("beebit_test_gemma4_tok.gguf");
    File::create(&path).unwrap().write_all(&buf).unwrap();
    let g = GgufFile::open(&path).expect("open tokenizer gguf");
    let tk = BpeTokenizer::from_gguf(&g).expect("gemma4 tokenizer");
    let id = |s: &str| toks.iter().position(|t| t == s).unwrap() as u32;

    // "hello hello": the first word has no leading space; "▁hello" merges whole.
    assert_eq!(tk.encode("hello hello"), vec![id("hello"), id("▁hello")]);
    // A newline run that is a token stays whole; text after it is a new word.
    assert_eq!(tk.encode("hello\n\nwo"), vec![id("hello"), id("\n\n"), id("wo")]);
    // Three newlines are not a token: BPE gives "\n\n" + "\n".
    assert_eq!(tk.encode("\n\n\n"), vec![id("\n\n"), id("\n")]);
    // Unknown characters fall back to UTF-8 bytes; chat tokens are split out.
    assert_eq!(
        tk.encode("<|turn>é<turn|>"),
        vec![id("<|turn>"), id("<0xC3>"), id("<0xA9>"), id("<turn|>")]
    );
    assert_eq!(tk.eos_token_id, 6);
    assert!(tk.is_stop_token(id("<turn|>")));
    // Decoding: spaces back, the thinking channel as <think>.
    let text = tk.decode(&[id("<|channel>"), id("hello"), id("<channel|>"), id("▁hello"), id("<0xC3>"), id("<0xA9>")]);
    assert_eq!(text, "<think>hello</think> helloé");

    // Chat format: system in its own turn, earlier thinking dropped from history.
    let msgs = vec![
        ("system".to_string(), " Be brief. ".to_string()),
        ("user".to_string(), "Hi".to_string()),
        ("assistant".to_string(), "<think>thought\nplan</think>Hello!".to_string()),
        ("user".to_string(), "Bye".to_string()),
    ];
    assert_eq!(
        tk.format_chat_messages("gemma4", &msgs),
        "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n"
    );
    assert_eq!(
        tk.format_chat_messages("gemma4", &msgs[1..2]),
        "<bos><|turn>user\nHi<turn|>\n<|turn>model\n"
    );
    let _ = std::fs::remove_file(&path);
}
