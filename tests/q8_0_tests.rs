//! `Q8_0` weights keep their GGUF scales and int8 values and take `Q8_0` activations (one scale per
//! 32 values), as llama.cpp does. Checked against an f64 reference, and batch against decode.

use beebit::gguf::{dequantize_row_slice, f32_to_f16, GgmlType};
use beebit::simd::{dot_q8_0_q8_0, quantize_f32_to_q8_0, Q8_0SuperBlock, RowMatrixQ8, TiledMatrix};

/// GGUF `Q8_0` rows (34 bytes per 32 values) from a deterministic pattern.
fn q8_0_rows(rows: usize, cols: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rows * cols / 32 * 34);
    for r in 0..rows {
        for g in 0..cols / 32 {
            let d = 0.001 + ((r * 31 + g * 7) % 50) as f32 * 0.0007;
            raw.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for j in 0..32 {
                raw.push((((r * 131 + g * 17 + j * 29) % 255) as i32 - 127) as i8 as u8);
            }
        }
    }
    raw
}

fn activations(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7919 + seed * 104729) % 1000) as f32 / 500.0 - 1.0).collect()
}

/// f64 dot of dequantized weights with dequantized `Q8_0` activations: the exact integer result.
fn reference(raw_row: &[u8], act: &[Q8_0SuperBlock], cols: usize) -> f64 {
    let mut w = vec![0f32; cols];
    dequantize_row_slice(raw_row, GgmlType::Q8_0, &mut w);
    (0..cols).map(|i| w[i] as f64 * (act[i / 256].d[(i % 256) / 32] as f64 * act[i / 256].qs[i % 256] as f64)).sum()
}

#[test]
fn q8_0_tiles_match_reference_and_batch_matches_decode() {
    // 896 = 3.5 super-blocks: covers the zero-padded tail.
    let (rows, cols, b) = (12usize, 896usize, 5usize);
    let raw = q8_0_rows(rows, cols);
    let m = TiledMatrix::from_gguf_raw(&raw, GgmlType::Q8_0, rows, cols, false);
    assert!(m.uses_q8_0_act(), "Q8_0 weights must take Q8_0 activations");
    let bpr = cols.div_ceil(256);
    let row_bytes = cols / 32 * 34;
    let acts: Vec<Vec<Q8_0SuperBlock>> = (0..b)
        .map(|bi| {
            let mut x = activations(bpr * 256, bi);
            x[cols..].fill(0.0);
            let mut q = vec![Q8_0SuperBlock::default(); bpr];
            quantize_f32_to_q8_0(&x, &mut q);
            q
        })
        .collect();
    let mut flat = vec![Q8_0SuperBlock::default(); bpr * b];
    for bi in 0..b {
        for blk in 0..bpr {
            flat[blk * b + bi] = acts[bi][blk];
        }
    }
    let n_rg = rows / 4;
    let mut out = vec![[0.0f32; 4]; n_rg * b];
    m.gemm_row_groups_batch_flat_q8_0(0, n_rg, b, &flat, &mut out);
    for rg in 0..n_rg {
        for bi in 0..b {
            let v = m.gemv_row_group_q8_0(rg, &acts[bi]);
            for k in 0..4 {
                let r = rg * 4 + k;
                let want = reference(&raw[r * row_bytes..(r + 1) * row_bytes], &acts[bi], cols);
                assert!((v[k] as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "row {r}: {} vs {want}", v[k]);
                assert_eq!(v[k].to_bits(), out[rg * b + bi][k].to_bits(), "batch differs from decode at row {r}");
            }
        }
    }
}

#[test]
fn q8_0_head_uses_q8_0_activations() {
    let (rows, cols) = (8usize, 896usize);
    let raw = q8_0_rows(rows, cols);
    let head = RowMatrixQ8::from_gguf_raw(&raw, GgmlType::Q8_0, rows, cols);
    let h = activations(cols, 3);
    let z = head.head_act_q8_0(&h);
    assert_eq!(z.len(), cols.div_ceil(256));
    let row_bytes = cols / 32 * 34;
    for r in 0..rows {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        let want = reference(row, &z, cols);
        let got = head.dot_row_exact(r, &[], &z);
        assert!((got as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "row {r}: {got} vs {want}");
        assert_eq!(got.to_bits(), dot_q8_0_q8_0(row, &z).to_bits());
    }
}
