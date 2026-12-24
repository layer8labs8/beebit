//! Mixture-of-experts tests on small synthetic `qwen3moe` models written in Rust.
//!
//! * The engine is checked against a plain f32 reference forward pass (same weights).
//! * Batched prefill must agree with token-by-token decode.
//! * Output must not depend on the thread count.
//!
//! `write_moe_fixtures` (ignored) writes larger fixtures with a real tokenizer for comparing
//! against llama.cpp (`llama-perplexity`, `llama-completion`):
//! `BEEBIT_TOKENIZER_GGUF=<Qwen3 GGUF> BEEBIT_MOE_FIXTURE_DIR=<dir> cargo test --release --test moe_tests -- --ignored`

use beebit::gguf::{f16_to_f32, f32_to_f16, GgmlType, GgufFile, GgufWriter, MetadataValue};
use beebit::engine::{EngineMode, Engine};
use beebit::simd::quantize_row_q8_0;
use beebit::threadpool::SubCorePool;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq)]
enum ExpertType {
    F16,
    Q8_0,
    Q4_0,
    /// Random valid blocks: `(gate and up, down)`.
    Low(GgmlType, GgmlType),
}

#[derive(Clone)]
struct Synth {
    d: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_layer: usize,
    n_expert: usize,
    k: usize,
    n_ff: usize,
    vocab: usize,
    /// Written as `qwen3moe.expert_weights_norm` when set (BeeBit reads it; llama.cpp does not).
    norm_meta: Option<bool>,
    experts: ExpertType,
    /// Router logit spread; small values make the top-k weights sum far below 1.
    router_std: f32,
    /// Embedding spread (tied output head): larger values give sharper next-token logits.
    emb_std: f32,
    seed: u64,
}

impl Synth {
    fn small() -> Self {
        Self {
            d: 256,
            n_head: 4,
            n_kv: 2,
            hd: 64,
            n_layer: 2,
            n_expert: 8,
            k: 2,
            n_ff: 256,
            vocab: 512,
            norm_meta: None,
            experts: ExpertType::F16,
            router_std: 1.5,
            emb_std: 0.15,
            seed: 7,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let u = (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u32 << 24) as f32;
        u * 2.0 - 1.0
    }
    /// Uniform values with standard deviation `std`, rounded through f16 so the reference uses
    /// exactly what the file stores.
    fn vec(&mut self, n: usize, std: f32) -> Vec<f32> {
        let a = std * 3f32.sqrt();
        (0..n).map(|_| f16_to_f32(f32_to_f16(self.next_f32() * a))).collect()
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Weights {
    emb: Vec<f32>,
    out_norm: Vec<f32>,
    layers: Vec<Layer>,
}

fn make_weights(c: &Synth) -> Weights {
    let mut r = Rng(c.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let (d, qd, kvd) = (c.d, c.n_head * c.hd, c.n_kv * c.hd);
    let norm = |r: &mut Rng, n: usize| -> Vec<f32> { r.vec(n, 0.1).iter().map(|v| 1.0 + v).collect() };
    let emb = r.vec(c.vocab * d, c.emb_std);
    let out_norm = norm(&mut r, d);
    let layers = (0..c.n_layer)
        .map(|_| Layer {
            attn_norm: norm(&mut r, d),
            q_norm: norm(&mut r, c.hd),
            k_norm: norm(&mut r, c.hd),
            wq: r.vec(qd * d, 1.0 / (d as f32).sqrt()),
            wk: r.vec(kvd * d, 1.0 / (d as f32).sqrt()),
            wv: r.vec(kvd * d, 1.0 / (d as f32).sqrt()),
            wo: r.vec(d * qd, 1.0 / (qd as f32).sqrt()),
            ffn_norm: norm(&mut r, d),
            router: r.vec(c.n_expert * d, c.router_std / (d as f32).sqrt()),
            gate: r.vec(c.n_expert * c.n_ff * d, 1.0 / (d as f32).sqrt()),
            up: r.vec(c.n_expert * c.n_ff * d, 1.0 / (d as f32).sqrt()),
            down: r.vec(c.n_expert * d * c.n_ff, 3.0 / (c.n_ff as f32).sqrt()),
        })
        .collect();
    Weights { emb, out_norm, layers }
}

/// llama.cpp reference `Q4_0` quantization (and the values it decodes to).
fn quantize_q4_0(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(x.len() / 32 * 18);
    let mut deq = Vec::with_capacity(x.len());
    for blk in x.chunks_exact(32) {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = f32_to_f16(d);
        bytes.extend_from_slice(&dh.to_le_bytes());
        let mut q = [0u8; 32];
        for (j, &v) in blk.iter().enumerate() {
            q[j] = ((v * id + 8.5) as i32).clamp(0, 15) as u8;
        }
        for j in 0..16 {
            bytes.push(q[j] | (q[j + 16] << 4));
        }
        let df = f16_to_f32(dh);
        deq.extend(q.iter().map(|&v| (v as f32 - 8.0) * df));
    }
    (bytes, deq)
}

fn quantize_q8_0(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = vec![0u8; x.len() / 32 * 34];
    quantize_row_q8_0(x, &mut bytes);
    let mut deq = vec![0.0f32; x.len()];
    beebit::gguf::try_dequantize_row_slice(&bytes, GgmlType::Q8_0, &mut deq).unwrap();
    (bytes, deq)
}

/// Rows of `t` with random bits, scaled to a standard deviation of about `std` (and what they decode to).
fn random_blocks(t: GgmlType, n: usize, std: f32, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let (elems, bs) = t.block_geometry();
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut raw: Vec<u8> = (0..n / elems * bs).map(|_| ((r.next_f32() + 1.0) * 127.99) as u8).collect();
    let set = |raw: &mut [u8], d: f32| {
        for blk in raw.chunks_exact_mut(bs) {
            let put = |b: &mut [u8], v: f32| b.copy_from_slice(&f32_to_f16(v).to_le_bytes());
            match t {
                GgmlType::Q2K => {
                    put(&mut blk[80..82], d);
                    put(&mut blk[82..84], d * 1.4);
                }
                GgmlType::Q3K => put(&mut blk[108..110], d),
                GgmlType::Q4K => {
                    put(&mut blk[0..2], d);
                    put(&mut blk[2..4], d * 7.5);
                }
                GgmlType::Q5_1 => {
                    put(&mut blk[0..2], d);
                    put(&mut blk[2..4], d * -15.0);
                }
                GgmlType::IQ1M => {
                    let d = f32_to_f16(d);
                    (0..4).for_each(|k| blk[49 + 2 * k] = blk[49 + 2 * k] & 15 | (d >> (4 * k) & 15) as u8 * 16);
                }
                _ => put(&mut blk[0..2], d),
            }
        }
    };
    let mut deq = vec![0.0f32; n];
    set(&mut raw, 0.01);
    beebit::gguf::try_dequantize_row_slice(&raw, t, &mut deq).unwrap();
    let rms = (deq.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    set(&mut raw, 0.01 * std / rms);
    beebit::gguf::try_dequantize_row_slice(&raw, t, &mut deq).unwrap();
    (raw, deq)
}

/// Writes the model; expert tensors in `c.experts` format (the reference weights are replaced by
/// their dequantized values so both sides see the same numbers).
fn write_model(c: &Synth, w: &mut Weights, path: &Path, tokenizer: Option<&GgufFile>) {
    let (d, qd, kvd) = (c.d as u64, (c.n_head * c.hd) as u64, (c.n_kv * c.hd) as u64);
    let mut g = GgufWriter::new();
    let a = "qwen3moe";
    let u32v = |v: usize| MetadataValue::U32(v as u32);
    g.add_kv("general.architecture", MetadataValue::String(a.into()));
    g.add_kv("general.name", MetadataValue::String("beebit-synthetic-moe".into()));
    g.add_kv(&format!("{a}.block_count"), u32v(c.n_layer));
    g.add_kv(&format!("{a}.context_length"), u32v(4096));
    g.add_kv(&format!("{a}.embedding_length"), u32v(c.d));
    g.add_kv(&format!("{a}.feed_forward_length"), u32v(c.n_ff * 2));
    g.add_kv(&format!("{a}.attention.head_count"), u32v(c.n_head));
    g.add_kv(&format!("{a}.attention.head_count_kv"), u32v(c.n_kv));
    g.add_kv(&format!("{a}.attention.key_length"), u32v(c.hd));
    g.add_kv(&format!("{a}.attention.value_length"), u32v(c.hd));
    g.add_kv(&format!("{a}.rope.freq_base"), MetadataValue::F32(1_000_000.0));
    g.add_kv(&format!("{a}.attention.layer_norm_rms_epsilon"), MetadataValue::F32(1e-6));
    g.add_kv(&format!("{a}.expert_count"), u32v(c.n_expert));
    g.add_kv(&format!("{a}.expert_used_count"), u32v(c.k));
    g.add_kv(&format!("{a}.expert_feed_forward_length"), u32v(c.n_ff));
    if let Some(n) = c.norm_meta {
        g.add_kv(&format!("{a}.expert_weights_norm"), MetadataValue::Bool(n));
    }
    if let Some(t) = tokenizer {
        let mut keys: Vec<&String> = t.metadata.keys().filter(|k| k.starts_with("tokenizer.")).collect();
        keys.sort();
        for k in keys {
            g.add_kv(k, t.metadata[k].clone());
        }
    }

    g.add_tensor_f16("token_embd.weight", &[d, c.vocab as u64], &w.emb).unwrap();
    g.add_tensor_f32("output_norm.weight", &[d], &w.out_norm).unwrap();
    let (ne, nff) = (c.n_expert as u64, c.n_ff as u64);
    for (l, ly) in w.layers.iter_mut().enumerate() {
        let n = |s: &str| format!("blk.{l}.{s}");
        g.add_tensor_f32(&n("attn_norm.weight"), &[d], &ly.attn_norm).unwrap();
        g.add_tensor_f32(&n("attn_q_norm.weight"), &[c.hd as u64], &ly.q_norm).unwrap();
        g.add_tensor_f32(&n("attn_k_norm.weight"), &[c.hd as u64], &ly.k_norm).unwrap();
        g.add_tensor_f16(&n("attn_q.weight"), &[d, qd], &ly.wq).unwrap();
        g.add_tensor_f16(&n("attn_k.weight"), &[d, kvd], &ly.wk).unwrap();
        g.add_tensor_f16(&n("attn_v.weight"), &[d, kvd], &ly.wv).unwrap();
        g.add_tensor_f16(&n("attn_output.weight"), &[qd, d], &ly.wo).unwrap();
        g.add_tensor_f32(&n("ffn_norm.weight"), &[d], &ly.ffn_norm).unwrap();
        g.add_tensor_f32(&n("ffn_gate_inp.weight"), &[d, ne], &ly.router).unwrap();
        for (name, dims, vals) in [
            ("ffn_gate_exps.weight", [d, nff, ne], &mut ly.gate),
            ("ffn_up_exps.weight", [d, nff, ne], &mut ly.up),
            ("ffn_down_exps.weight", [nff, d, ne], &mut ly.down),
        ] {
            match c.experts {
                ExpertType::F16 => g.add_tensor_f16(&n(name), &dims, vals).unwrap(),
                ExpertType::Q8_0 => {
                    let (bytes, deq) = quantize_q8_0(vals);
                    *vals = deq;
                    g.add_tensor(&n(name), &dims, GgmlType::Q8_0, bytes).unwrap();
                }
                ExpertType::Q4_0 => {
                    let (bytes, deq) = quantize_q4_0(vals);
                    *vals = deq;
                    g.add_tensor(&n(name), &dims, GgmlType::Q4_0, bytes).unwrap();
                }
                ExpertType::Low(gate_up, down) => {
                    let is_down = name.starts_with("ffn_down");
                    let t = if is_down { down } else { gate_up };
                    let std = if is_down { 3.0 / (c.n_ff as f32).sqrt() } else { 1.0 / (c.d as f32).sqrt() };
                    let seed = c.seed * 1000 + l as u64 * 10 + name.len() as u64;
                    let (bytes, deq) = random_blocks(t, vals.len(), std, seed);
                    *vals = deq;
                    g.add_tensor(&n(name), &dims, t, bytes).unwrap();
                }
            }
        }
    }
    g.write_to(path).unwrap();
}

fn matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    (0..rows)
        .map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + 1e-6).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
}

fn rope_neox(h: &mut [f32], pos: usize) {
    let half = h.len() / 2;
    for i in 0..half {
        let inv = 1.0 / 1_000_000f32.powf((2 * i) as f32 / h.len() as f32);
        let (s, c) = (pos as f32 * inv).sin_cos();
        let (a, b) = (h[i], h[i + half]);
        h[i] = a * c - b * s;
        h[i + half] = a * s + b * c;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Plain f32 forward pass; returns the logits after every token.
fn reference_logits(c: &Synth, w: &Weights, tokens: &[u32], norm_topk: bool) -> Vec<Vec<f32>> {
    reference_logits_margin(c, w, tokens, norm_topk).0
}

/// Also returns the smallest router-logit gap between the k-th and (k+1)-th expert seen
/// (small gaps let activation rounding flip the choice, which no engine can match exactly).
fn reference_logits_margin(c: &Synth, w: &Weights, tokens: &[u32], norm_topk: bool) -> (Vec<Vec<f32>>, f32) {
    let mut margin = f32::INFINITY;
    let (d, hd) = (c.d, c.hd);
    let (qd, kvd) = (c.n_head * hd, c.n_kv * hd);
    let mut kc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); c.n_layer];
    let mut vc: Vec<Vec<Vec<f32>>> = vec![Vec::new(); c.n_layer];
    let mut all = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        let mut x = w.emb[t as usize * d..(t as usize + 1) * d].to_vec();
        for (l, ly) in w.layers.iter().enumerate() {
            let xn = rms(&x, &ly.attn_norm);
            let mut q = matvec(&ly.wq, &xn, qd);
            let mut k = matvec(&ly.wk, &xn, kvd);
            let v = matvec(&ly.wv, &xn, kvd);
            for h in 0..c.n_head {
                let qh = rms(&q[h * hd..(h + 1) * hd], &ly.q_norm);
                q[h * hd..(h + 1) * hd].copy_from_slice(&qh);
                rope_neox(&mut q[h * hd..(h + 1) * hd], pos);
            }
            for h in 0..c.n_kv {
                let kh = rms(&k[h * hd..(h + 1) * hd], &ly.k_norm);
                k[h * hd..(h + 1) * hd].copy_from_slice(&kh);
                rope_neox(&mut k[h * hd..(h + 1) * hd], pos);
            }
            kc[l].push(k);
            vc[l].push(v);
            let mut att = vec![0.0f32; qd];
            for h in 0..c.n_head {
                let kvh = h / (c.n_head / c.n_kv);
                let qh = &q[h * hd..(h + 1) * hd];
                let scores: Vec<f32> = (0..=pos)
                    .map(|p| {
                        let kk = &kc[l][p][kvh * hd..(kvh + 1) * hd];
                        qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = ex.iter().sum();
                for p in 0..=pos {
                    let vv = &vc[l][p][kvh * hd..(kvh + 1) * hd];
                    for j in 0..hd {
                        att[h * hd + j] += ex[p] / sum * vv[j];
                    }
                }
            }
            let o = matvec(&ly.wo, &att, d);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            let xn = rms(&x, &ly.ffn_norm);
            let logits = matvec(&ly.router, &xn, c.n_expert);
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = ex.iter().sum();
            let probs: Vec<f32> = ex.iter().map(|v| v / sum).collect();
            let mut order: Vec<usize> = (0..c.n_expert).collect();
            order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
            margin = margin.min(logits[order[c.k - 1]] - logits[order[c.k]]);
            let sel = &order[..c.k];
            let wsum: f32 = sel.iter().map(|&e| probs[e]).sum();
            let mut out = vec![0.0f32; d];
            for &e in sel {
                let we = if norm_topk { probs[e] / wsum } else { probs[e] };
                let gw = &ly.gate[e * c.n_ff * d..(e + 1) * c.n_ff * d];
                let uw = &ly.up[e * c.n_ff * d..(e + 1) * c.n_ff * d];
                let dw = &ly.down[e * d * c.n_ff..(e + 1) * d * c.n_ff];
                let gg = matvec(gw, &xn, c.n_ff);
                let uu = matvec(uw, &xn, c.n_ff);
                let h: Vec<f32> = gg.iter().zip(&uu).map(|(a, b)| silu(*a) * b).collect();
                let y = matvec(dw, &h, d);
                out.iter_mut().zip(&y).for_each(|(a, b)| *a += we * b);
            }
            x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
        }
        let xn = rms(&x, &w.out_norm);
        all.push(matvec(&w.emb, &xn, c.vocab));
    }
    (all, margin)
}

fn tmp_model_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("beebit_moe_{tag}_{}.gguf", std::process::id()))
}

fn test_tokens(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 2_654_435_761usize) >> 7) as u32 % vocab as u32).collect()
}

fn engine_decode_logits(path: &Path, tokens: &[u32], threads: usize) -> Vec<Vec<f32>> {
    let gguf = GgufFile::open(path).unwrap();
    let pool = SubCorePool::new(threads);
    let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 256, None).unwrap();
    assert_eq!(eng.moe_experts.map(|m| m.0), gguf.metadata.get("qwen3moe.expert_count").and_then(|v| v.as_usize()));
    let mut kv = eng.new_kv_cache();
    let mut sc = eng.new_scratch(&pool);
    let mut out = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        let mut lg = Vec::new();
        eng.forward_token_logits(t, pos, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg);
        out.push(lg);
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += *x as f64 * *y as f64;
        aa += *x as f64 * *x as f64;
        bb += *y as f64 * *y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt() + 1e-30)
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |m, (i, x)| if *x > v[m] { i } else { m })
}

fn check_against_reference(c: &Synth, tag: &str) {
    let mut w = make_weights(c);
    let path = tmp_model_path(tag);
    // Quantized experts: also replaces the reference weights by what the file decodes to.
    write_model(c, &mut w, &path, None);
    // Tokens for which every layer routes clearly: with a near-tie, activation rounding alone can
    // change the chosen expert.
    let (mut tokens, mut want) = (Vec::new(), Vec::new());
    for t in test_tokens(c.vocab, c.vocab) {
        tokens.push(t);
        let (logits, margin) = reference_logits_margin(c, &w, &tokens, c.norm_meta.unwrap_or(true));
        if margin > 0.15 * c.router_std {
            want = logits;
        } else {
            tokens.pop();
        }
        if tokens.len() == 24 {
            break;
        }
    }
    assert_eq!(tokens.len(), 24, "{tag}: no clearly routed token sequence");
    let got = engine_decode_logits(&path, &tokens, 4);
    let _ = std::fs::remove_file(&path);
    let mut worst = 1.0f64;
    let mut top1 = 0usize;
    for (i, (g, r)) in got.iter().zip(&want).enumerate() {
        if std::env::var("MOE_DEBUG").is_ok() {
            eprintln!("  pos {i}: cosine {:.6}", cosine(g, r));
        }
        worst = worst.min(cosine(g, r));
        let (a, b) = (argmax(g), argmax(r));
        top1 += usize::from(a == b);
        // The words of a random model are often nearly tied, and the 8-bit activations may swap those: over 48
        // models every swap had a lead under 0.1 rms. A clear lead must hold for every token.
        let rms = (r.iter().map(|v| v * v).sum::<f32>() / r.len() as f32).sqrt();
        assert!(r[b] - r[a] < 0.15 * rms, "{tag}: token {i}: word {a} instead of {b}");
    }
    eprintln!("{tag}: worst cosine {worst:.5}, top-1 agreement {top1}/{}", tokens.len());
    // The 8-bit activations alone give 0.9995 after one layer; every further layer amplifies that.
    let limit = if c.n_layer == 1 { 0.998 } else { 0.997 };
    assert!(worst > limit, "{tag}: logits differ from the f32 reference (cosine {worst})");
}

#[test]
fn moe_f16_matches_f32_reference() {
    check_against_reference(&Synth::small(), "f16");
}

#[test]
fn moe_q8_0_experts_match_f32_reference() {
    let c = Synth { experts: ExpertType::Q8_0, seed: 11, ..Synth::small() };
    check_against_reference(&c, "q8_0");
}

#[test]
fn moe_q4_0_experts_match_f32_reference() {
    let c = Synth { experts: ExpertType::Q4_0, seed: 13, ..Synth::small() };
    check_against_reference(&c, "q4_0");
}

/// Flatter router: the chosen weights sum well below 1, so skipping or applying the
/// renormalization changes the output a lot.
fn flat_router() -> Synth {
    Synth { n_expert: 8, k: 2, router_std: 1.0, seed: 17, ..Synth::small() }
}

#[test]
fn moe_without_renormalization_matches_reference() {
    let c = Synth { norm_meta: Some(false), ..flat_router() };
    check_against_reference(&c, "nonorm");
}

#[test]
fn moe_renormalization_changes_output() {
    // Guards the test above: with and without renormalization the outputs must differ far
    // more than the engine-vs-reference tolerance.
    let c = flat_router();
    let w = make_weights(&c);
    let tokens = test_tokens(8, c.vocab);
    let a = reference_logits(&c, &w, &tokens, true);
    let b = reference_logits(&c, &w, &tokens, false);
    let worst = a.iter().zip(&b).map(|(x, y)| cosine(x, y)).fold(1.0, f64::min);
    eprintln!("with vs without renormalization: worst cosine {worst:.4}");
    assert!(worst < 0.98, "renormalization barely matters here (cosine {worst})");
}

#[test]
fn moe_output_does_not_depend_on_threads() {
    let c = Synth { seed: 19, ..Synth::small() };
    let mut w = make_weights(&c);
    let path = tmp_model_path("threads");
    write_model(&c, &mut w, &path, None);
    let tokens = test_tokens(12, c.vocab);
    let one = engine_decode_logits(&path, &tokens, 1);
    let four = engine_decode_logits(&path, &tokens, 4);
    let _ = std::fs::remove_file(&path);
    assert_eq!(one, four, "logits changed with the thread count");
}

#[test]
fn moe_batch_prefill_matches_decode() {
    for (experts, tag) in [(ExpertType::F16, "batch_f16"), (ExpertType::Q4_0, "batch_q4_0")] {
        let c = Synth { experts, seed: 23, n_expert: 16, k: 4, ..Synth::small() };
        let mut w = make_weights(&c);
        let path = tmp_model_path(tag);
        write_model(&c, &mut w, &path, None);
        let tokens = test_tokens(40, c.vocab);

        let decode = engine_decode_logits(&path, &tokens, 4);

        let gguf = GgufFile::open(&path).unwrap();
        let pool = SubCorePool::new(4);
        let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 256, None).unwrap();
        // Batched path: NLLs for every position from one chunk.
        let mut kv = eng.new_kv_cache();
        let mut sc = eng.new_scratch(&pool);
        let mut lg = Vec::new();
        let mut nlls = Vec::new();
        eng.eval_chunk_nlls(&tokens, None, 0, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg, &mut nlls);
        drop(gguf);
        let _ = std::fs::remove_file(&path);

        assert_eq!(nlls.len(), tokens.len() - 1);
        let mut max_diff = 0.0f64;
        for (i, nll) in nlls.iter().enumerate() {
            let l = &decode[i];
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + l.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln();
            let want = lse - l[tokens[i + 1] as usize] as f64;
            max_diff = max_diff.max((want - nll).abs());
        }
        eprintln!("{tag}: max |NLL(batch) - NLL(decode)| = {max_diff:.5}");
        assert!(max_diff < 0.02, "{tag}: batched NLL differs from decode by {max_diff}");
    }
}

/// A budget that keeps a test model in RAM. Without one the plan looks at the free RAM, and streams
/// the experts when other programs have used it up.
const IN_RAM_MB: usize = 4096;

/// Decode logits and batched NLLs, with routed experts in RAM ([`IN_RAM_MB`]) or streamed.
fn engine_run(path: &Path, tokens: &[u32], budget_mb: Option<usize>) -> (Vec<Vec<f32>>, Vec<f64>, bool) {
    let gguf = GgufFile::open(path).unwrap();
    let pool = SubCorePool::new(4);
    let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 256, budget_mb).unwrap();
    let streamed = eng.moe_store.is_some();
    let mut kv = eng.new_kv_cache();
    let mut sc = eng.new_scratch(&pool);
    let mut logits = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        let mut lg = Vec::new();
        eng.forward_token_logits(t, pos, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg);
        logits.push(lg);
    }
    let mut kv = eng.new_kv_cache();
    let mut lg = Vec::new();
    let mut nlls = Vec::new();
    eng.eval_chunk_nlls(tokens, None, 0, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg, &mut nlls);
    if let Some(ref st) = eng.moe_store {
        let (hits, misses) = st.stats();
        eprintln!("streamed: {hits} cache hits, {misses} misses, cache {} bytes", st.budget_bytes());
        assert!(misses > 0);
    }
    (logits, nlls, streamed)
}

#[test]
fn moe_streamed_experts_match_resident_bit_for_bit() {
    for (experts, tag) in [
        (ExpertType::F16, "stream_f16"),
        (ExpertType::Q8_0, "stream_q8_0"),
        (ExpertType::Q4_0, "stream_q4_0"),
    ] {
        let c = Synth { experts, seed: 31, n_expert: 16, k: 4, n_layer: 3, ..Synth::small() };
        let mut w = make_weights(&c);
        let path = tmp_model_path(tag);
        write_model(&c, &mut w, &path, None);
        let tokens = test_tokens(40, c.vocab);

        let (dec_ram, nll_ram, s0) = engine_run(&path, &tokens, Some(IN_RAM_MB));
        // A 1 MB budget cannot hold the model: experts are streamed through the smallest
        // cache (a few experts), so the batch path also exercises eviction.
        let (dec_disk, nll_disk, s1) = engine_run(&path, &tokens, Some(1));
        let _ = std::fs::remove_file(&path);

        assert!(!s0, "{tag}: a small model must stay in RAM");
        assert!(s1, "{tag}: a 1 MB budget must stream the experts");
        assert_eq!(dec_ram, dec_disk, "{tag}: streamed decode logits differ");
        assert_eq!(nll_ram, nll_disk, "{tag}: streamed batch NLLs differ");
    }
}

/// The expert formats of 2-3 bit files (Qwen3 30B, Qwen3.5 35B, Gemma 4 26B): equal to the f32
/// reference, prefill equal to decode and streamed equal to resident, bit for bit.
#[test]
fn moe_low_bit_experts() {
    use GgmlType::*;
    let cases = [
        (IQ2XXS, IQ3XXS, 256),
        (IQ2XS, IQ4XS, 256),
        (IQ2S, IQ2S, 256),
        (IQ3XXS, IQ3S, 256),
        (IQ3S, Q3K, 256),
        (Q2K, Q3K, 256),
        (Q3K, Q2K, 256),
        // Experts whose width is not a multiple of 256 (Gemma 4: 704) have 32-value blocks below.
        (IQ2XXS, IQ4NL, 320),
        (Q4K, Q5_1, 320),
        (IQ1S, IQ1M, 256),
        (IQ1M, IQ1S, 256),
    ];
    for (i, (gate_up, down, n_ff)) in cases.into_iter().enumerate() {
        let tag = format!("low_{gate_up:?}_{down:?}");
        let c = Synth { experts: ExpertType::Low(gate_up, down), n_ff, n_layer: 1, seed: 41 + i as u64, ..Synth::small() };
        check_against_reference(&c, &tag);

        let c = Synth { n_expert: 16, k: 4, n_layer: 3, ..c };
        let mut w = make_weights(&c);
        let path = tmp_model_path(&tag);
        write_model(&c, &mut w, &path, None);
        let tokens = test_tokens(24, c.vocab);
        let (dec_ram, nll_ram, s0) = engine_run(&path, &tokens, Some(IN_RAM_MB));
        let (dec_disk, nll_disk, s1) = engine_run(&path, &tokens, Some(1));
        let gguf = GgufFile::open(&path).unwrap();
        let pool = SubCorePool::new(4);
        let eng = Engine::load(&gguf, &pool, EngineMode::Exact, 256, None).unwrap();
        for n in [2usize, 7, 24] {
            let (mut kv, mut sc, mut lg) = (eng.new_kv_cache(), eng.new_scratch(&pool), Vec::new());
            eng.prefill_tokens_logits(&tokens[..n], 0, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg);
            assert!(lg == dec_ram[n - 1], "{tag}: prefill of {n} tokens differs from decode");
        }
        drop(gguf);
        let _ = std::fs::remove_file(&path);
        assert!(!s0 && s1, "{tag}: resident {s0}, streamed {s1}");
        assert!(dec_ram == dec_disk && nll_ram == nll_disk, "{tag}: streamed experts give other bits");
    }
}

#[test]
fn moe_streamed_cache_keeps_experts_across_prefill_passes() {
    // Cache of about half the experts. Repeated prefill passes walk every layer's experts in a
    // cycle; plain LRU would get no hits here.
    let c = Synth { experts: ExpertType::F16, seed: 37, n_expert: 16, k: 4, n_layer: 4, ..Synth::small() };
    let mut w = make_weights(&c);
    let path = tmp_model_path("cache_cycle");
    write_model(&c, &mut w, &path, None);
    let tokens = test_tokens(64, c.vocab);

    let gguf = GgufFile::open(&path).unwrap();
    let pool = SubCorePool::new(4);
    let ram = Engine::load(&gguf, &pool, EngineMode::Exact, 256, None).unwrap();
    let mut sc = ram.new_scratch(&pool);
    let mut lg = Vec::new();
    let mut want = Vec::new();
    ram.eval_chunk_nlls(&tokens, None, 0, &mut ram.new_kv_cache(), &mut sc, &pool, EngineMode::Exact, &mut lg, &mut want);
    drop(ram);

    let eng = Engine::load_with_moe_cache(&gguf, &pool, EngineMode::Exact, 256, 0.5).unwrap();
    let st = eng.moe_store.clone().expect("streamed");
    let mut sc = eng.new_scratch(&pool);
    let mut passes = Vec::new();
    for _ in 0..4 {
        let (h0, m0) = st.stats();
        let mut nlls = Vec::new();
        eng.eval_chunk_nlls(&tokens, None, 0, &mut eng.new_kv_cache(), &mut sc, &pool, EngineMode::Exact, &mut lg, &mut nlls);
        assert_eq!(nlls, want, "streamed NLLs differ from the in-RAM engine");
        let (h1, m1) = st.stats();
        passes.push((h1 - h0) as f64 / ((h1 - h0) + (m1 - m0)).max(1) as f64);
    }
    eprintln!("hit rate per pass: {passes:?}; {}", st.summary());
    drop(eng);
    drop(gguf);
    let _ = std::fs::remove_file(&path);
    let last = *passes.last().unwrap();
    assert!(last > 0.3, "expert cache hit rate after warm-up is {last:.2}");
}

/// Experts that earlier questions needed are read before the next first question, which then gives the
/// same bits with fewer reads; a damaged list is ignored.
#[test]
fn moe_experts_of_earlier_questions_are_read_before_the_first() {
    let c = Synth { experts: ExpertType::F16, seed: 53, n_expert: 16, k: 2, n_layer: 4, ..Synth::small() };
    let mut w = make_weights(&c);
    let path = tmp_model_path("preload");
    write_model(&c, &mut w, &path, None);
    let dir = path.with_extension("lists");
    let tokens = test_tokens(100, c.vocab);
    let gguf = GgufFile::open(&path).unwrap();
    let pool = SubCorePool::new(4);
    // Returns (experts read for the question, bytes read before it, its logits, those of the next word).
    let ask = |preload: bool| {
        let eng = Engine::load_with_moe_cache(&gguf, &pool, EngineMode::Exact, 256, 0.5).unwrap();
        let st = eng.moe_store.clone().expect("streamed");
        if preload {
            eng.preload_experts(&path, Some(&dir));
            let (mut last, mut same) = (0, 0);
            while same < 20 {
                std::thread::sleep(std::time::Duration::from_millis(10));
                same = if st.early_bytes() == last { same + 1 } else { 0 };
                last = st.early_bytes();
            }
        }
        let (mut kv, mut sc, mut a, mut b) = (eng.new_kv_cache(), eng.new_scratch(&pool), Vec::new(), Vec::new());
        let m0 = st.stats().1;
        eng.prefill_tokens_logits(&tokens, 0, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut a);
        let m1 = st.stats().1;
        eng.prefill_tokens_logits(&tokens[..1], 100, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut b);
        (m1 - m0, st.early_bytes(), a, b)
    };
    let plain = ask(false);
    assert_eq!(plain.1, 0);
    let first = ask(true);
    let list = std::fs::read_dir(&dir).unwrap().next().expect("a list").unwrap().path();
    assert!(std::fs::read(&list).unwrap()[8..].iter().any(|&c| c == 1), "the question was not noted");
    let second = ask(true);
    std::fs::write(&list, b"BEEXPRT1 cut").unwrap();
    let damaged = ask(true);
    drop(gguf);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("experts read for the question: {} without, {} first time, {} with a list", plain.0, first.0, second.0);
    for r in [&first, &second, &damaged] {
        assert!(r.1 > 0 && r.0 < plain.0, "read {} experts, {} without", r.0, plain.0);
        assert!(r.2 == plain.2 && r.3 == plain.3, "other bits");
    }
}

#[test]
fn moe_streamed_cache_serves_decode_after_prefill() {
    // A prefill fills the cache with experts on probation; decode must still be able to bring
    // its own experts in and keep them (a regression once evicted each new expert right away).
    let c = Synth { experts: ExpertType::F16, seed: 41, n_expert: 16, k: 2, n_layer: 4, ..Synth::small() };
    let mut w = make_weights(&c);
    let path = tmp_model_path("cache_decode");
    write_model(&c, &mut w, &path, None);
    let prompt = test_tokens(64, c.vocab);

    let gguf = GgufFile::open(&path).unwrap();
    let pool = SubCorePool::new(4);
    let eng = Engine::load_with_moe_cache(&gguf, &pool, EngineMode::Exact, 256, 0.15).unwrap();
    let st = eng.moe_store.clone().expect("streamed");
    let mut sc = eng.new_scratch(&pool);
    let mut lg = Vec::new();
    let mut nlls = Vec::new();
    let mut kv = eng.new_kv_cache();
    eng.eval_chunk_nlls(&prompt, None, 0, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg, &mut nlls);
    // Decode a skewed token stream: mostly a few hot tokens, sometimes a random one. The hot
    // tokens' experts must stay cached while the random ones come and go.
    let (h0, m0) = st.stats();
    let mut kv = eng.new_kv_cache();
    let mut r = 0x9e37_79b9_7f4a_7c15u64;
    for pos in 0..200 {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        let t = if r % 10 < 7 { [7u32, 11, 13][(r >> 8) as usize % 3] } else { (r >> 16) as u32 % c.vocab as u32 };
        eng.forward_token_logits(t, pos, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg);
    }
    let (h1, m1) = st.stats();
    let rate = (h1 - h0) as f64 / ((h1 - h0) + (m1 - m0)).max(1) as f64;
    eprintln!("decode hit rate after prefill: {rate:.3}; {}", st.summary());
    drop(eng);
    drop(gguf);
    let _ = std::fs::remove_file(&path);
    // ~0.56 here (same as plain LRU); the regression gave ~0.26.
    assert!(rate > 0.4, "decode hit rate after prefill is {rate:.3}");
}

/// Writes llama.cpp comparison fixtures (needs a Qwen3 GGUF for the tokenizer).
#[test]
#[ignore]
fn write_moe_fixtures() {
    let tok_path = std::env::var("BEEBIT_TOKENIZER_GGUF").expect("set BEEBIT_TOKENIZER_GGUF");
    let dir = PathBuf::from(std::env::var("BEEBIT_MOE_FIXTURE_DIR").expect("set BEEBIT_MOE_FIXTURE_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let tok = GgufFile::open(&tok_path).unwrap();
    let vocab = match tok.metadata.get("tokenizer.ggml.tokens") {
        Some(MetadataValue::ArrayString(t)) => t.len(),
        _ => panic!("no tokenizer.ggml.tokens in {tok_path}"),
    };
    let base = Synth {
        d: 256,
        n_head: 4,
        n_kv: 2,
        hd: 64,
        n_layer: 4,
        n_expert: 16,
        k: 4,
        n_ff: 256,
        vocab,
        norm_meta: None,
        experts: ExpertType::F16,
        router_std: 1.5,
        emb_std: 0.6,
        seed: 29,
    };
    for (name, c) in [
        ("moe-synth-f16.gguf", base.clone()),
        ("moe-synth-nonorm-f16.gguf", Synth { norm_meta: Some(false), ..base.clone() }),
    ] {
        let mut w = make_weights(&c);
        write_model(&c, &mut w, &dir.join(name), Some(&tok));
        eprintln!("wrote {}", dir.join(name).display());
    }
}

#[test]
fn moe_flat_router_matches_reference() {
    check_against_reference(&flat_router(), "flatnorm");
}

/// The MoE memory plan counts the KV cache: a model whose weights fit, but not together with a long
/// context, is streamed; the expert cache shrinks by the KV size; a short context changes nothing.
#[test]
fn moe_memory_plan_counts_the_kv_cache() {
    use beebit::engine::moe_cache_plan;
    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;
    // Qwen3-30B-A3B-like: 17.5 GB experts, 1 GB rest, 96 KiB KV per token, 16 GB budget.
    let (experts, rest, budget, min) = (17 * GB + GB / 2, GB, 16 * GB, 64 * MB);
    let kv = |tokens: u64| tokens * 96 * 1024;
    let short = moe_cache_plan(experts, rest, kv(2048), budget, min, 0, false).unwrap();
    let long = moe_cache_plan(experts, rest, kv(32768), budget, min, 0, false).unwrap();
    assert_eq!(short - long, kv(32768) - kv(2048), "the cache gives up exactly the extra KV");
    assert!(short + rest + kv(2048) + 256 * MB < budget + rest / 20 + 1);
    assert!(long + rest + kv(32768) <= budget, "cache + weights + KV stay inside the budget");

    // 12 GB of experts fits in 16 GB with a short context, not with a 40K one.
    assert_eq!(moe_cache_plan(12 * GB, rest, kv(2048), budget, min, 0, false), None);
    assert!(moe_cache_plan(12 * GB, rest, kv(40960), budget, min, 0, false).is_some());

    // Never below the minimum cache, even when the KV alone is bigger than the budget.
    assert_eq!(moe_cache_plan(experts, rest, 20 * GB, budget, min, 0, false), Some(min));
    // Forced streaming streams even when everything fits.
    assert!(moe_cache_plan(GB, rest, kv(2048), budget, min, 0, true).is_some());
}
