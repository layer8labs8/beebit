//! `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S` and the `IQ2` weights keep their GGUF bits and scales and take `Q8_K` activations, as
//! llama.cpp does. Checked against an f64 reference, scalar against SIMD, and batch against decode.

use beebit::gguf::{dequantize_row_slice, f32_to_f16, GgmlType};
use beebit::simd::{iq_unpacked_tile_bytes, quantize_f32_to_q8k, Q8KBlock, TiledMatrix};

/// Deterministic pseudo-random bytes.
fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// GGUF rows of `dtype` (`d` first for the `IQ` types, last for the K-quants) with random bits and sane
/// FP16 scales.
fn rows_raw(dtype: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let bs = dtype.block_geometry().1;
    let mut raw = bytes(rows * cols / 256 * bs, 7 + bs as u64);
    for (i, blk) in raw.chunks_exact_mut(bs).enumerate() {
        let d = f32_to_f16(0.002 + (i % 13) as f32 * 0.0005).to_le_bytes();
        if matches!(
            dtype,
            GgmlType::IQ4XS | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S
        ) {
            blk[0..2].copy_from_slice(&d);
        } else if dtype == GgmlType::Q3K {
            blk[108..110].copy_from_slice(&d);
        } else {
            blk[80..82].copy_from_slice(&d);
            blk[82..84].copy_from_slice(&f32_to_f16(0.001 + (i % 7) as f32 * 0.0003).to_le_bytes());
        }
    }
    raw
}

fn reference(raw_row: &[u8], dtype: GgmlType, act: &[Q8KBlock], cols: usize) -> f64 {
    let mut w = vec![0f32; cols];
    dequantize_row_slice(raw_row, dtype, &mut w);
    (0..cols).map(|i| w[i] as f64 * act[i / 256].d as f64 * act[i / 256].qs[i % 256] as f64).sum()
}

fn check(dtype: GgmlType) {
    let (rows, cols) = (8usize, 768usize);
    let raw = rows_raw(dtype, rows, cols);
    let packed = match dtype {
        GgmlType::IQ2XXS => TiledMatrix::pack_iq2_tiles_from_raw::<0, 64>(&raw, rows, cols),
        GgmlType::IQ2XS => TiledMatrix::pack_iq2_tiles_from_raw::<1, 72>(&raw, rows, cols),
        GgmlType::IQ2S => TiledMatrix::pack_iq2_tiles_from_raw::<2, 80>(&raw, rows, cols),
        GgmlType::IQ3XXS => TiledMatrix::pack_iq3_tiles_from_raw::<false>(&raw, rows, cols),
        GgmlType::IQ3S => TiledMatrix::pack_iq3_tiles_from_raw::<true>(&raw, rows, cols),
        _ => TiledMatrix::from_gguf_raw(&raw, dtype, rows, cols, false),
    };
    let want = check_matrix(&packed, dtype, &raw);
    // The unpacked `IQ2`/`IQ3` layout must give the same output bits.
    let unpacked = match dtype {
        GgmlType::IQ2XXS => TiledMatrix::unpack_iq2_from_raw::<0>(&raw, rows, cols),
        GgmlType::IQ2XS => TiledMatrix::unpack_iq2_from_raw::<1>(&raw, rows, cols),
        GgmlType::IQ2S => TiledMatrix::unpack_iq2_from_raw::<2>(&raw, rows, cols),
        GgmlType::IQ3XXS => TiledMatrix::unpack_iq3_from_raw::<false>(&raw, rows, cols),
        GgmlType::IQ3S => TiledMatrix::unpack_iq3_from_raw::<true>(&raw, rows, cols),
        _ => return,
    };
    assert!(iq_unpacked_tile_bytes(dtype) > 0);
    assert_eq!(check_matrix(&unpacked, dtype, &raw), want, "{dtype:?}: unpacked layout changed the output bits");
}

/// Checks `m` (8 x 768) against the reference and returns the decode output bits.
fn check_matrix(m: &TiledMatrix, dtype: GgmlType, raw: &[u8]) -> Vec<u32> {
    let (rows, cols, b) = (8usize, 768usize, 5usize);
    let mut bits = Vec::new();
    let bpr = cols / 256;
    let row_bytes = raw.len() / rows;
    let acts: Vec<Vec<Q8KBlock>> = (0..b)
        .map(|bi| {
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 7919 + bi * 104729) % 1000) as f32 / 500.0 - 1.0) * if i % 97 == bi { 8.0 } else { 1.0 })
                .collect();
            let mut q = vec![Q8KBlock::default(); bpr];
            quantize_f32_to_q8k(&x, &mut q);
            q
        })
        .collect();
    let mut flat = vec![Q8KBlock::default(); bpr * b];
    for bi in 0..b {
        for blk in 0..bpr {
            flat[blk * b + bi] = acts[bi][blk];
        }
    }
    let n_rg = rows / 4;
    let mut out = vec![[0.0f32; 4]; n_rg * b];
    m.gemm_row_groups_batch_flat(0, n_rg, b, &flat, &flat, &mut out);
    for rg in 0..n_rg {
        for bi in 0..b {
            let v = m.gemv_row_group(rg, &acts[bi]);
            let sc = m.gemv_row_group_scalar(rg, &acts[bi]).expect("scalar reference");
            for k in 0..4 {
                let r = rg * 4 + k;
                let want = reference(&raw[r * row_bytes..(r + 1) * row_bytes], dtype, &acts[bi], cols);
                assert!((v[k] as f64 - want).abs() <= 1e-4 * want.abs().max(1.0), "{dtype:?} row {r}: {} vs {want}", v[k]);
                assert_eq!(v[k].to_bits(), sc[k].to_bits(), "{dtype:?} row {r}: SIMD differs from scalar");
                assert_eq!(v[k].to_bits(), out[rg * b + bi][k].to_bits(), "{dtype:?} row {r}: batch differs from decode");
                bits.push(v[k].to_bits());
            }
        }
    }
    bits
}

#[test]
fn q3_k_exact() {
    check(GgmlType::Q3K);
}

#[test]
fn q2_k_exact() {
    check(GgmlType::Q2K);
}

#[test]
fn iq4_xs_exact() {
    check(GgmlType::IQ4XS);
}

#[test]
fn iq3_xxs_exact() {
    check(GgmlType::IQ3XXS);
}

#[test]
fn iq3_s_exact() {
    check(GgmlType::IQ3S);
}

#[test]
fn iq2_xxs_exact() {
    check(GgmlType::IQ2XXS);
}

#[test]
fn iq2_xs_exact() {
    check(GgmlType::IQ2XS);
}

#[test]
fn iq2_s_exact() {
    check(GgmlType::IQ2S);
}

/// The SIMD rearranging of a file's rows gives the same tiles as the plain one.
#[test]
fn packing_is_the_same_without_simd() {
    for dtype in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S] {
        let raw = rows_raw(dtype, 12, 1024);
        let fast = TiledMatrix::from_gguf_raw(&raw, dtype, 12, 1024, false);
        beebit::simd::set_force_scalar(true);
        let plain = TiledMatrix::from_gguf_raw(&raw, dtype, 12, 1024, false);
        beebit::simd::set_force_scalar(false);
        let bytes = |m: &TiledMatrix| match m {
            TiledMatrix::Q2K { data, .. } | TiledMatrix::Q3K { data, .. } | TiledMatrix::IQ2U { data, .. } => data.as_slice().to_vec(),
            _ => panic!("{dtype:?}: another layout"),
        };
        assert!(bytes(&fast) == bytes(&plain), "{dtype:?}");
    }
}
