//! One-token GEMV vs batched GEMM on real model tensors: the same Q8K activations must give the
//! same outputs, or prefill/speculative verification and decode drift apart.
//!
//! ```text
//! BEEBIT_MODELS_DIR=D:\models  cargo test --release --test kernel_exact_tests -- --ignored --nocapture
//! ```

use beebit::gguf::GgufFile;
use beebit::simd::{quantize_f32_to_q8_0, quantize_f32_to_q8k, transpose_q8k_subblocks, Q8KBlock, Q8_0SuperBlock, TiledMatrix};
use std::fs::File;

#[test]
#[ignore]
fn gemm_matches_gemv_on_real_tensors() {
    let dir = std::env::var("BEEBIT_MODELS_DIR").unwrap_or_else(|_| r"D:\models".to_string());
    let mut entries: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    entries.sort();
    let mut bad = Vec::new();
    for path in entries.iter().filter(|p| p.extension().is_some_and(|e| e == "gguf")) {
        let g = GgufFile::open(path).unwrap();
        let mut f = File::open(path).unwrap();
        for t in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
            let name = format!("blk.1.{t}.weight");
            let Some(info) = g.tensors.get(&name) else { continue };
            let (rows, cols) = (info.rows(), info.cols());
            let raw = g.read_tensor_bytes(&mut f, &name).unwrap();
            let m = TiledMatrix::from_gguf_raw(&raw, info.ggml_type, rows, cols, false);
            let bpr = cols.div_ceil(256);
            let b = 6usize;
            // Deterministic activations with some outliers, one row per token.
            let mut acts: Vec<Vec<Q8KBlock>> = Vec::new();
            let mut acts0: Vec<Vec<Q8_0SuperBlock>> = Vec::new();
            for bi in 0..b {
                let x: Vec<f32> = (0..bpr * 256)
                    .map(|i| {
                        let v = (((i * 7919 + bi * 104729) % 1000) as f32 / 500.0) - 1.0;
                        if i % 97 == bi { v * 20.0 } else { v }
                    })
                    .collect();
                let mut q = vec![Q8KBlock::default(); bpr];
                quantize_f32_to_q8k(&x[..bpr * 256], &mut q);
                acts.push(q);
                let mut q0 = vec![Q8_0SuperBlock::default(); bpr];
                quantize_f32_to_q8_0(&x[..bpr * 256], &mut q0);
                acts0.push(q0);
            }
            let q80 = m.uses_q8_0_act();
            let mut flat0 = vec![Q8_0SuperBlock::default(); bpr * b];
            for bi in 0..b {
                for blk in 0..bpr {
                    flat0[blk * b + bi] = acts0[bi][blk];
                }
            }
            let mut flat = vec![Q8KBlock::default(); bpr * b];
            let mut flat_t = vec![Q8KBlock::default(); bpr * b];
            for bi in 0..b {
                for blk in 0..bpr {
                    flat[blk * b + bi] = acts[bi][blk];
                    transpose_q8k_subblocks(&acts[bi][blk], &mut flat_t[blk * b + bi]);
                }
            }
            let n_rg = rows / 4;
            let mut out = vec![[0.0f32; 4]; n_rg * b];
            if q80 {
                m.gemm_row_groups_batch_flat_q8_0(0, n_rg, b, &flat0, &mut out);
            } else {
                m.gemm_row_groups_batch_flat(0, n_rg, b, &flat, &flat_t, &mut out);
            }
            let (mut max_rel, mut exact, mut total) = (0.0f32, 0usize, 0usize);
            for rg in 0..n_rg {
                for bi in 0..b {
                    let v = if q80 { m.gemv_row_group_q8_0(rg, &acts0[bi]) } else { m.gemv_row_group(rg, &acts[bi]) };
                    let w = out[rg * b + bi];
                    for k in 0..4 {
                        total += 1;
                        if v[k].to_bits() == w[k].to_bits() {
                            exact += 1;
                        }
                        max_rel = max_rel.max((v[k] - w[k]).abs() / v[k].abs().max(1e-3));
                    }
                }
            }
            let line = format!(
                "{:<42} {name:<22} {:?}{} {rows}x{cols}: bit-identical {exact}/{total}, max rel diff {max_rel:.2e}",
                path.file_name().unwrap().to_string_lossy(),
                info.ggml_type,
                if q80 { " (q8_0 act)" } else { "" }
            );
            eprintln!("{line}");
            if exact != total {
                bad.push(line);
            }
        }
    }
    // Speculative verify and batched PPL rely on GEMM == GEMV bit for bit.
    assert!(bad.is_empty(), "GEMM differs from GEMV:\n{}", bad.join("\n"));
}
