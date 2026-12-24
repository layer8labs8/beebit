//! `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, the `IQ2` and the `IQ1` weights keep their GGUF bits and scales and take `Q8_K` activations, as
//! llama.cpp does. Checked against an f64 reference, scalar against SIMD, and batch against decode.

use beebit::gguf::{dequantize_row_slice, f16_to_f32, f32_to_f16, GgmlType};
use beebit::simd::{
    gemm_tile4_q4_batch_flat, gemm_tile4_q5k_batch_flat, gemm_tile4_q6_batch_flat, gemm_tile4_q8_0_batch_flat, gemv_tile4_q4, gemv_tile4_q5k, gemv_tile4_q6, gemv_tile4_q8_0, gemv_tile4_q8_0_scalar,
    iq_unpacked_tile_bytes, quantize_f32_to_q8_0, quantize_f32_to_q8k, tiles_from_bytes, Q8KBlock, Q8_0SuperBlock, Tile4x256Q4,
    Tile4x256Q5K, Tile4x256Q6, Tile4x256Q8_0, TiledMatrix,
};

/// One test switches SIMD off for the whole program: it takes `write`, the others `read`.
static SIMD: std::sync::RwLock<()> = std::sync::RwLock::new(());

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
            GgmlType::IQ4XS | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
        ) {
            blk[0..2].copy_from_slice(&d);
        } else if dtype == GgmlType::IQ1M {
            // Four bits of `d` at the top of each scale word.
            for k in 0..4 {
                blk[49 + 2 * k] = blk[49 + 2 * k] & 15 | (u16::from_le_bytes(d) >> (4 * k) & 15) as u8 * 16;
            }
        } else if dtype == GgmlType::Q3K {
            blk[108..110].copy_from_slice(&d);
        } else if dtype == GgmlType::Q6K {
            blk[208..210].copy_from_slice(&d);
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
        GgmlType::IQ1S => TiledMatrix::pack_iq2_tiles_from_raw::<3, 48>(&raw, rows, cols),
        GgmlType::IQ1M => TiledMatrix::pack_iq2_tiles_from_raw::<4, 56>(&raw, rows, cols),
        GgmlType::IQ2XXS => TiledMatrix::pack_iq2_tiles_from_raw::<0, 64>(&raw, rows, cols),
        GgmlType::IQ2XS => TiledMatrix::pack_iq2_tiles_from_raw::<1, 72>(&raw, rows, cols),
        GgmlType::IQ2S => TiledMatrix::pack_iq2_tiles_from_raw::<2, 80>(&raw, rows, cols),
        GgmlType::IQ3XXS => TiledMatrix::pack_iq3_tiles_from_raw::<false>(&raw, rows, cols),
        GgmlType::IQ3S => TiledMatrix::pack_iq3_tiles_from_raw::<true>(&raw, rows, cols),
        _ => TiledMatrix::from_gguf_raw(&raw, dtype, rows, cols, false),
    };
    let want = check_matrix(&packed, dtype, &raw);
    // The unpacked `IQ1`/`IQ2`/`IQ3` layout must give the same output bits.
    let unpacked = match dtype {
        GgmlType::IQ1S => TiledMatrix::unpack_iq1_from_raw::<false>(&raw, rows, cols),
        GgmlType::IQ1M => TiledMatrix::unpack_iq1_from_raw::<true>(&raw, rows, cols),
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
    let (rows, cols, b) = (8usize, 768usize, 70usize);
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
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::Q3K);
}

#[test]
fn q2_k_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::Q2K);
}

#[test]
fn iq4_xs_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ4XS);
}

#[test]
fn iq3_xxs_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ3XXS);
}

#[test]
fn iq3_s_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ3S);
}

#[test]
fn iq2_xxs_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ2XXS);
}

#[test]
fn iq2_xs_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ2XS);
}

#[test]
fn iq2_s_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ2S);
}

#[test]
fn iq1_s_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ1S);
}

#[test]
fn iq1_m_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    check(GgmlType::IQ1M);
}

/// Number, values and bytes per block of every format, as in llama.cpp (package `gguf`, `GGML_QUANT_SIZES`).
#[test]
fn format_numbers_are_those_of_llama_cpp() {
    let table = [
        (0, 1, 4), (1, 1, 2), (2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34), (10, 256, 84), (11, 256, 110),
        (12, 256, 144), (13, 256, 176), (14, 256, 210), (15, 256, 292), (16, 256, 66), (17, 256, 74), (18, 256, 98), (19, 256, 50),
        (20, 32, 18), (21, 256, 110), (22, 256, 82), (23, 256, 136), (29, 256, 56), (30, 1, 2),
    ];
    for (id, values, size) in table {
        assert_eq!(GgmlType::from_u32(id).unwrap().block_geometry(), (values, size), "format {id}");
    }
    for (name, id) in [(GgmlType::IQ1S, 19), (GgmlType::IQ4NL, 20), (GgmlType::IQ1M, 29)] {
        assert_eq!(name as u32, id);
    }
    assert!(GgmlType::from_u32(24).is_err(), "24 is a plain integer type");
}

/// All 2048 grid entries: the weights have the bits that llama.cpp's Python package `gguf` gives for the same blocks.
#[test]
fn iq1_reads_as_llama_cpp() {
    for (dtype, want) in [(GgmlType::IQ1S, 0xd06f_2fee_36fb_11e5u64), (GgmlType::IQ1M, 0x121e_e5e4_ce2e_7dc5)] {
        let bs = dtype.block_geometry().1;
        let mut raw = bytes(64 * bs, 7 + bs as u64);
        for (i, b) in raw.chunks_exact_mut(bs).enumerate() {
            let d = 0x1234 + 37 * i as u16;
            let m = dtype == GgmlType::IQ1M;
            if m {
                (0..4).for_each(|k| b[49 + 2 * k] = b[49 + 2 * k] & 15 | (d >> (4 * k) & 15) as u8 * 16);
            } else {
                b[..2].copy_from_slice(&d.to_le_bytes());
            }
            for k in 0..32 {
                let n = i * 32 + k;
                let (at, shift) = if m { (32 + k / 2, 4 * (k % 2)) } else { (34 + k / 4 * 2, 3 * (k % 4)) };
                b[if m { k } else { 2 + k }] = n as u8;
                if m {
                    b[at] = b[at] & !(7 << shift) | ((n >> 8) << shift) as u8;
                } else {
                    let v = u16::from_le_bytes([b[at], b[at + 1]]) & !(7 << shift) | ((n >> 8) << shift) as u16;
                    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut w = vec![0f32; 64 * 256];
        dequantize_row_slice(&raw, dtype, &mut w);
        let hash = w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        assert_eq!(hash, want, "{dtype:?}");
    }
}

/// The SIMD rearranging of a file's rows gives the same tiles as the plain one.
#[test]
fn packing_is_the_same_without_simd() {
    let _simd = SIMD.write().unwrap_or_else(|e| e.into_inner());
    for dtype in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::IQ4XS, GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S] {
        let raw = rows_raw(dtype, 12, 1024);
        let fast = TiledMatrix::from_gguf_raw(&raw, dtype, 12, 1024, false);
        beebit::simd::set_force_scalar(true);
        let plain = TiledMatrix::from_gguf_raw(&raw, dtype, 12, 1024, false);
        beebit::simd::set_force_scalar(std::env::var_os("BEEBIT_SCALAR").is_some());
        let bytes = |m: &TiledMatrix| match m {
            TiledMatrix::Q2K { data, .. } | TiledMatrix::Q3K { data, .. } | TiledMatrix::Q5K { data, .. } | TiledMatrix::Q6 { data, .. } | TiledMatrix::IQ4XS { data, .. } | TiledMatrix::IQ1U { data, .. } | TiledMatrix::IQ2U { data, .. } | TiledMatrix::IQ3XXSU { data, .. } | TiledMatrix::IQ3SU { data, .. } => data.as_slice().to_vec(),
            _ => panic!("{dtype:?}: another layout"),
        };
        assert!(bytes(&fast) == bytes(&plain), "{dtype:?}");
    }
}

/// `Q6_K` decode and batch against exact integer sums, also at the largest sums the
/// 16-bit lanes can hold; and the copy for the GPU has the order its kernels read.
#[test]
fn q6_k_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    let (rows, cols, bpr, b) = (8usize, 1024usize, 4usize, 70usize);
    let mut raw = rows_raw(GgmlType::Q6K, rows, cols);
    for (i, blk) in raw.chunks_exact_mut(210).enumerate() {
        // Smallest and largest weights, scales of -128 and 127.
        match i % 8 {
            0 => blk[..192].fill(0),
            1 => blk[..192].fill(0xFF),
            _ => {}
        }
        if i % 4 < 2 {
            blk[192..200].fill(0x80);
            blk[200..208].fill(0x7F);
        }
    }
    let m = TiledMatrix::from_gguf_raw(&raw, GgmlType::Q6K, rows, cols, false);
    let TiledMatrix::Q6 { data, .. } = &m else { panic!("expected Q6 tiles") };
    let tiles = tiles_from_bytes::<Tile4x256Q6>(data);

    let mut flat = vec![Q8KBlock::default(); bpr * b];
    for (i, a) in flat.iter_mut().enumerate() {
        a.d = 0.01 + i as f32 * 1e-4;
        for (e, q) in a.qs.iter_mut().enumerate() {
            *q = match i % b {
                0 => 127,
                1 => -127,
                t => ((e * 7919 + i * 104729 + t) % 255) as i32 as u8 as i8,
            }
            .max(-127);
        }
        for s in 0..8 {
            a.bsums[s] = a.qs[32 * s..32 * s + 32].iter().map(|&v| v as i16).sum();
        }
    }
    let mut out = vec![[0.0f32; 4]; rows / 4 * b];
    gemm_tile4_q6_batch_flat(tiles, bpr, b, &flat, &mut out);
    for rg in 0..rows / 4 {
        for t in 0..b {
            let act: Vec<Q8KBlock> = (0..bpr).map(|k| flat[k * b + t]).collect();
            let row = &tiles[rg * bpr..(rg + 1) * bpr];
            let got = gemv_tile4_q6(row, &act);
            for r in 0..4 {
                let mut want = 0.0f64;
                for (tile, a) in row.iter().zip(&act) {
                    let dot = |i: usize| tile.scale(i / 16, r) as i32 * (tile.q(i / 16, r, i % 16) as i32 - 32) * a.qs[i] as i32;
                    let isum = (0..256).map(dot).sum::<i32>();
                    // One tile with both scales 1 shows the integer sum itself.
                    let (mut tile1, mut a1) = (*tile, *a);
                    tile1.d_f16 = [f32_to_f16(1.0); 4];
                    a1.d = 1.0;
                    assert_eq!(gemv_tile4_q6(&[tile1], &[a1])[r], isum as f32, "{rg} {t} {r}");
                    want += f16_to_f32(tile.d_f16[r]) as f64 * a.d as f64 * isum as f64;
                }
                assert_eq!(out[rg * b + t][r].to_bits(), got[r].to_bits(), "batch differs from decode: {rg} {t} {r}");
                assert!((got[r] as f64 - want).abs() <= want.abs().max(1.0) * 1e-4, "{rg} {t} {r}: {} vs {want}", got[r]);
            }
        }
    }
    for tile in tiles {
        let g = tile.for_gpu();
        for r in 0..4 {
            for e in 0..256 {
                let (c, j) = (e / 32, e % 32);
                let q = (g.ql[c / 2][r][j] >> (4 * (c % 2))) & 15 | ((g.qh[c / 4][r][j] >> (2 * (c % 4))) & 3) << 4;
                assert_eq!((q, g.sc[e / 16][r]), (tile.q(e / 16, r, e % 16), tile.scale(e / 16, r)));
            }
        }
    }
}

/// `Q8_0`: the tiles keep the file's weights, SIMD gives the bits of the scalar code, batch those of decode.
/// Also a width that does not fill the last block, weights of -128 and a silent sub-block.
#[test]
fn q8_0_exact() {
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    for cols in [1024usize, 1056] {
        let (rows, bpr, b) = (7usize, cols.div_ceil(256), 19usize);
        let mut raw = bytes(rows * cols / 32 * 34, 11);
        for (i, blk) in raw.chunks_exact_mut(34).enumerate() {
            blk[0..2].copy_from_slice(&f32_to_f16(0.002 + (i % 13) as f32 * 0.0005).to_le_bytes());
            if i % 5 == 0 {
                blk[2..34].fill(0x80);
            }
        }
        let m = TiledMatrix::from_gguf_raw(&raw, GgmlType::Q8_0, rows, cols, false);
        let TiledMatrix::Q8_0 { data, .. } = &m else { panic!("expected Q8_0 tiles") };
        let tiles = tiles_from_bytes::<Tile4x256Q8_0>(data);
        for row in 0..rows {
            for i in 0..cols {
                let q = tiles[row / 4 * bpr + i / 256].q(i % 256 / 32, row % 4, i % 32);
                assert_eq!(q, raw[(row * cols / 32 + i / 32) * 34 + 2 + i % 32] as i8, "row {row} value {i}");
            }
        }
        let acts: Vec<Vec<Q8_0SuperBlock>> = (0..b)
            .map(|t| {
                let x: Vec<f32> = (0..cols)
                    .map(|i| match (t, i / 32) {
                        (0, _) => 1.0,
                        (1, _) => -1.0,
                        (_, 3) => 0.0,
                        _ => ((i * 7919 + t * 104729) % 1000) as f32 / 500.0 - 1.0,
                    })
                    .collect();
                let mut q = vec![Q8_0SuperBlock::default(); bpr];
                quantize_f32_to_q8_0(&x, &mut q);
                q
            })
            .collect();
        let flat: Vec<Q8_0SuperBlock> = (0..bpr).flat_map(|k| acts.iter().map(move |a| a[k])).collect();
        let n_rg = rows.div_ceil(4);
        let mut out = vec![[0.0f32; 4]; n_rg * b];
        gemm_tile4_q8_0_batch_flat(tiles, bpr, b, &flat, &mut out);
        let bits = |v: [f32; 4]| v.map(f32::to_bits);
        for rg in 0..n_rg {
            let row = &tiles[rg * bpr..(rg + 1) * bpr];
            for (t, a) in acts.iter().enumerate() {
                let v = gemv_tile4_q8_0(row, a);
                assert_eq!(bits(v), bits(gemv_tile4_q8_0_scalar(row, a)), "cols {cols} rows {rg} token {t}: SIMD differs");
                assert_eq!(bits(v), bits(out[rg * b + t]), "cols {cols} rows {rg} token {t}: batch differs");
            }
        }
    }
}

/// `Q4_K` and `Q5_K`: the tiles keep the file's values, decode gives the exact integer sums (also the largest ones),
/// batch the bits of decode; and the copy for the GPU has the order its kernels read.
macro_rules! nibble_exact {
    ($name:ident, $kind:ident, $matrix:ident, $tile:ty, $gemv:ident, $gemm:ident, $low:expr, |$g:ident, $s:ident, $r:ident, $e:ident| $gpu_high:expr) => {
#[test]
fn $name() {
    // Bytes of a block, and where its low 4 bits start; in between are the high bits of `Q5_K`.
    const BYTES: usize = $low + 128;
    let _simd = SIMD.read().unwrap_or_else(|e| e.into_inner());
    let (rows, cols, bpr, b) = (7usize, 1024usize, 4usize, 70usize);
    let mut raw = bytes(rows * bpr * BYTES, 21);
    for (i, blk) in raw.chunks_exact_mut(BYTES).enumerate() {
        blk[0..2].copy_from_slice(&f32_to_f16(0.002 + (i % 13) as f32 * 0.0005).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(0.001 + (i % 7) as f32 * 0.0005).to_le_bytes());
        match i % 5 {
            0 => blk[4..].fill(0xFF),
            1 => blk[16..].fill(0),
            _ => {}
        }
    }
    let m = TiledMatrix::from_gguf_raw(&raw, GgmlType::$kind, rows, cols, false);
    let TiledMatrix::$matrix { data, .. } = &m else { panic!("wrong tiles") };
    let tiles = tiles_from_bytes::<$tile>(data);
    // Value `i` (0..256) of a block of the file.
    let value = |blk: &[u8], i: usize| {
        let (s, e) = (i / 32, i % 32);
        let high = if $low == 48 { (blk[16 + e] >> s) & 1 } else { 0 };
        (blk[$low + s / 2 * 32 + e] >> (4 * (s % 2))) & 15 | high << 4
    };
    for row in 0..rows {
        for k in 0..bpr {
            let (tile, blk) = (&tiles[row / 4 * bpr + k], &raw[(row * bpr + k) * BYTES..][..BYTES]);
            let gpu = tile.for_gpu();
            for i in 0..256 {
                let (s, e) = (i / 32, i % 32);
                assert_eq!(tile.q(s, row % 4, e), value(blk, i), "row {row} block {k} value {i}");
                let high = { let ($g, $s, $r, $e) = (&gpu, s, row % 4, e); $gpu_high };
                let g = (gpu.qs[s / 2][row % 4][e] >> (4 * (s % 2))) & 15 | high << 4;
                assert_eq!(g, value(blk, i), "GPU order: row {row} block {k} value {i}");
            }
        }
    }

    let mut flat = vec![Q8KBlock::default(); bpr * b];
    for (i, a) in flat.iter_mut().enumerate() {
        a.d = if i % b == 5 { 0.0 } else { 0.01 + i as f32 * 1e-4 };
        for (e, q) in a.qs.iter_mut().enumerate() {
            *q = match i % b {
                0 => 127,
                1 => -127,
                5 => 0,
                t => (((e * 7919 + i * 104729 + t) % 255) as i32 - 127) as i8,
            };
        }
        for s in 0..8 {
            a.bsums[s] = a.qs[32 * s..32 * s + 32].iter().map(|&v| v as i16).sum();
        }
    }
    let n_rg = rows.div_ceil(4);
    let mut out = vec![[0.0f32; 4]; n_rg * b];
    $gemm(tiles, bpr, b, &flat, &mut out);
    for rg in 0..n_rg {
        let row = &tiles[rg * bpr..(rg + 1) * bpr];
        for t in 0..b {
            let act: Vec<Q8KBlock> = (0..bpr).map(|k| flat[k * b + t]).collect();
            let got = $gemv(row, &act);
            for r in 0..4 {
                for (tile, a) in row.iter().zip(&act) {
                    let dot = |s: usize| (0..32).map(|e| tile.q(s, r, e) as i32 * a.qs[32 * s + e] as i32).sum::<i32>();
                    let isum: i32 = (0..8).map(|s| dot(s) * tile.sc[s][r] as i32).sum();
                    let bias: i32 = (0..8).map(|s| a.bsums[s] as i32 * tile.mn[r][s] as i32).sum();
                    // One tile with one of the scales 1 and the other 0 shows each integer sum itself.
                    let (mut one, mut a1) = (*tile, *a);
                    a1.d = 1.0;
                    (one.d_f16, one.dmin_f16) = ([f32_to_f16(1.0); 4], [0; 4]);
                    assert_eq!($gemv(&[one], &[a1])[r], isum as f32, "sum {rg} {t} {r}");
                    (one.d_f16, one.dmin_f16) = ([0; 4], [f32_to_f16(1.0); 4]);
                    assert_eq!($gemv(&[one], &[a1])[r], -bias as f32, "minimums {rg} {t} {r}");
                }
                assert_eq!(out[rg * b + t][r].to_bits(), got[r].to_bits(), "batch differs from decode: {rg} {t} {r}");
            }
        }
    }
}
    };
}
nibble_exact!(q4_k_exact, Q4K, Q4, Tile4x256Q4, gemv_tile4_q4, gemm_tile4_q4_batch_flat, 16, |_g, _s, _r, _e| 0);
nibble_exact!(q5_k_exact, Q5K, Q5K, Tile4x256Q5K, gemv_tile4_q5k, gemm_tile4_q5k_batch_flat, 48, |g, s, r, e| (g.qh[r][e] >> s) & 1);
