//! `IQ4_NL` weights keep their GGUF scales and grid indices and take `Q8_0` activations (one scale
//! per 32 values), as llama.cpp does. Checked against an f64 reference, and batch against decode.

use beebit::gguf::{dequantize_row_slice, f32_to_f16, GgmlType};
use beebit::simd::{quantize_f32_to_q8_0, Q8_0SuperBlock, TiledMatrix};

/// GGUF `IQ4_NL` rows (18 bytes per 32 values) from a deterministic pattern.
fn iq4nl_rows(rows: usize, cols: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rows * cols / 32 * 18);
    for r in 0..rows {
        for g in 0..cols / 32 {
            let d = 0.0005 + ((r * 31 + g * 7) % 50) as f32 * 0.0001;
            raw.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for j in 0..16 {
                raw.push(((r * 131 + g * 17 + j * 29) % 256) as u8);
            }
        }
    }
    raw
}

fn reference(raw_row: &[u8], act: &[Q8_0SuperBlock], cols: usize) -> f64 {
    let mut w = vec![0f32; cols];
    dequantize_row_slice(raw_row, GgmlType::IQ4NL, &mut w);
    (0..cols).map(|i| w[i] as f64 * (act[i / 256].d[(i % 256) / 32] as f64 * act[i / 256].qs[i % 256] as f64)).sum()
}

#[test]
fn iq4_nl_tiles_match_reference_and_batch_matches_decode() {
    // 896 = 3.5 super-blocks: covers the zero-padded tail.
    let (rows, cols, b) = (12usize, 896usize, 5usize);
    let raw = iq4nl_rows(rows, cols);
    let m = TiledMatrix::from_gguf_raw(&raw, GgmlType::IQ4NL, rows, cols, false);
    assert!(m.uses_q8_0_act(), "IQ4_NL weights must take Q8_0 activations");
    let bpr = cols.div_ceil(256);
    let row_bytes = cols / 32 * 18;
    let acts: Vec<Vec<Q8_0SuperBlock>> = (0..b)
        .map(|bi| {
            let mut x: Vec<f32> = (0..bpr * 256).map(|i| ((i * 7919 + bi * 104729) % 1000) as f32 / 500.0 - 1.0).collect();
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

/// `Q5_1` loads by dequantization: `w = d * (nibble | high_bit << 4) + m`.
#[test]
fn q5_1_dequant_follows_ggml_layout() {
    let (d, m) = (0.5f32, -3.0f32);
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    blk.extend_from_slice(&f32_to_f16(m).to_le_bytes());
    let qh: u32 = 0x8000_0001; // high bit of value 0 and value 31
    blk.extend_from_slice(&qh.to_le_bytes());
    for j in 0..16u8 {
        blk.push(j | ((15 - j) << 4));
    }
    let mut w = [0f32; 32];
    dequantize_row_slice(&blk, GgmlType::Q5_1, &mut w);
    for j in 0..16 {
        let q0 = j as u32 | if j == 0 { 16 } else { 0 };
        let q1 = (15 - j) as u32 | if j == 15 { 16 } else { 0 };
        assert_eq!(w[j], d * q0 as f32 + m, "value {j}");
        assert_eq!(w[j + 16], d * q1 as f32 + m, "value {}", j + 16);
    }
}
