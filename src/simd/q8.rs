//! `Q8_0` kernels, with one scale per 32 activations or per 256.

use super::*;

pub fn quantize_f32_256_into_q8_tile_row(src: &[f32], tile: &mut Tile4x256Q8, r_local: usize) {
    let mut sub_d = [0.0f32; 16];
    for is in 0..16 {
        let sub = &src[is * 16..is * 16 + 16];
        let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        sub_d[is] = amax / 127.0;
    }
    let max_d = sub_d.iter().copied().fold(0.0f32, f32::max);
    let super_d = if max_d > 0.0 { max_d / 127.0 } else { 0.0 };
    let d_h = f32_to_f16(super_d);
    let eff_d = f16_to_f32(d_h);
    tile.d_f16[r_local] = d_h;

    for is in 0..16 {
        let sc_i8 = if sub_d[is] > 0.0 && eff_d > 0.0 {
            (sub_d[is] / eff_d).round().clamp(1.0, 127.0) as i8
        } else {
            0
        };
        tile.sc[is][r_local] = sc_i8;
        let step = eff_d * (sc_i8 as f32);
        let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
        let chunk = is / 2;
        let base = (is % 2) * 16;
        let sub = &src[is * 16..is * 16 + 16];
        for j in 0..16 {
            tile.qs[chunk][r_local][base + j] =
                (sub[j] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[inline]
pub fn gemv_tile4_q8(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q8_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q8_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return gemv_q8k_arm(tiles, act);
        }
    }
    gemv_tile4_q8_scalar(tiles, act)
}

pub fn gemv_tile4_q8_scalar(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let mut isum = 0i32;
            for chunk in 0..8 {
                let mut s_lo = 0i32;
                let mut s_hi = 0i32;
                for j in 0..16 {
                    s_lo += (tile.qs[chunk][r][j] as i32) * (a.qs[chunk * 32 + j] as i32);
                    s_hi += (tile.qs[chunk][r][16 + j] as i32) * (a.qs[chunk * 32 + 16 + j] as i32);
                }
                isum += s_lo * (tile.sc[2 * chunk][r] as i32)
                    + s_hi * (tile.sc[2 * chunk + 1][r] as i32);
            }
            sum[r] += d * (isum as f32);
        }
    }
    sum
}

/// Batched Q8 GEMM (`4 rows x B tokens`): each `Tile4x256Q8` is prepared once (raw weights,
/// `|w|`, per-chunk scale vectors) and reused for every token. Produces exactly the same
/// result as calling [`gemv_tile4_q8`] per token (same integer math, same float op order).
#[inline]
pub fn gemm_tile4_q8_batch(
    tiles: &[Tile4x256Q8],
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    gemm_tile4_q8_batch_multi(tiles, tiles.len(), batch_acts, out_batch);
}

/// Multi-row-group variant of [`gemm_tile4_q8_batch`] (layout as in
/// [`gemm_tile4_q4_batch_multi`]: `out_batch[j * B + bi]`).
#[inline]
pub fn gemm_tile4_q8_batch_multi(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let b_cnt = batch_acts.len();
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q8_batch_avx2(tiles, bpr, batch_acts, out_batch) };
            return;
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for (bi, act) in batch_acts.iter().enumerate() {
            out_batch[j * b_cnt + bi] = gemv_tile4_q8(rt, &act[..bpr]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q8_batch_avx2(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let b_cnt = batch_acts.len();
    let n_rg = tiles.len() / bpr;
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    // Per-tile cache, index `chunk * 4 + row`.
    let mut w = [_mm256_setzero_si256(); 32];
    let mut wabs = [_mm256_setzero_si256(); 32];
    let mut sc = [_mm256_setzero_si256(); 32];

    for b in 0..bpr {
      for j in 0..n_rg {
        let next = if j + 1 < n_rg { Some((j + 1) * bpr + b) } else if b + 1 < bpr { Some(b + 1) } else { None };
        if let Some(nx) = next {
            let next_ptr = tiles.as_ptr().add(nx) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
        }
        let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        let tile = &tiles[j * bpr + b];
        for chunk in 0..8 {
            for r in 0..4 {
                let i = chunk * 4 + r;
                let wr = _mm256_loadu_si256(tile.qs[chunk][r].as_ptr() as *const __m256i);
                w[i] = wr;
                wabs[i] = _mm256_abs_epi8(wr);
                sc[i] = _mm256_set_m128i(
                    _mm_set1_epi16(tile.sc[2 * chunk + 1][r] as i16),
                    _mm_set1_epi16(tile.sc[2 * chunk][r] as i16),
                );
            }
        }
        let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

        for bi in 0..b_cnt {
            let a = &batch_acts[bi][b];
            if a.d == 0.0 {
                continue;
            }
            let mut iacc = [_mm256_setzero_si256(); 4];
            for chunk in 0..8 {
                let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
                for r in 0..4 {
                    let i = chunk * 4 + r;
                    let p = _mm256_maddubs_epi16(wabs[i], _mm256_sign_epi8(x_q, w[i]));
                    iacc[r] = _mm256_add_epi32(iacc[r], _mm256_madd_epi16(p, sc[i]));
                }
            }
            let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);
            let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
            let o = out_rg[bi].as_mut_ptr();
            _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
        }
      }
    }
}

/// Block-major contiguous Q8 batched GEMM (`acts_flat[b * b_cnt + bi]`).
#[inline]
pub fn gemm_tile4_q8_batch_flat(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q8_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8KBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q8(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q8_batch_flat_avx2(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    let mut w = [_mm256_setzero_si256(); 32];
    let mut wabs = [_mm256_setzero_si256(); 32];
    let mut sc = [_mm256_setzero_si256(); 32];

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        for j in 0..n_rg {
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            for chunk in 0..8 {
                for r in 0..4 {
                    let i = chunk * 4 + r;
                    let wr = _mm256_loadu_si256(tile.qs[chunk][r].as_ptr() as *const __m256i);
                    w[i] = wr;
                    wabs[i] = _mm256_abs_epi8(wr);
                    sc[i] = _mm256_set_m128i(
                        _mm_set1_epi16(tile.sc[2 * chunk + 1][r] as i16),
                        _mm_set1_epi16(tile.sc[2 * chunk][r] as i16),
                    );
                }
            }
            let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

            for bi in 0..b_cnt {
                let a = &act_blk[bi];
                if a.d == 0.0 {
                    continue;
                }
                let mut iacc = [_mm256_setzero_si256(); 4];
                for chunk in 0..8 {
                    let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
                    for r in 0..4 {
                        let i = chunk * 4 + r;
                        let p = _mm256_maddubs_epi16(wabs[i], _mm256_sign_epi8(x_q, w[i]));
                        iacc[r] = _mm256_add_epi32(iacc[r], _mm256_madd_epi16(p, sc[i]));
                    }
                }
                let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);
                let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
                let o = out_rg[bi].as_mut_ptr();
                _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q8_avx2(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
        }

        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];

        let mut iacc0 = _mm256_setzero_si256();
        let mut iacc1 = _mm256_setzero_si256();
        let mut iacc2 = _mm256_setzero_si256();
        let mut iacc3 = _mm256_setzero_si256();

        for chunk in 0..8 {
            let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
            let is0 = 2 * chunk;
            let is1 = is0 + 1;

            // Row 0
            let w0 = _mm256_loadu_si256(tile.qs[chunk][0].as_ptr() as *const __m256i);
            let p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x_q, w0));
            let sc0 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][0] as i16),
                _mm_set1_epi16(tile.sc[is0][0] as i16),
            );
            iacc0 = _mm256_add_epi32(iacc0, _mm256_madd_epi16(p0, sc0));

            // Row 1
            let w1 = _mm256_loadu_si256(tile.qs[chunk][1].as_ptr() as *const __m256i);
            let p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x_q, w1));
            let sc1 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][1] as i16),
                _mm_set1_epi16(tile.sc[is0][1] as i16),
            );
            iacc1 = _mm256_add_epi32(iacc1, _mm256_madd_epi16(p1, sc1));

            // Row 2
            let w2 = _mm256_loadu_si256(tile.qs[chunk][2].as_ptr() as *const __m256i);
            let p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x_q, w2));
            let sc2 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][2] as i16),
                _mm_set1_epi16(tile.sc[is0][2] as i16),
            );
            iacc2 = _mm256_add_epi32(iacc2, _mm256_madd_epi16(p2, sc2));

            // Row 3
            let w3 = _mm256_loadu_si256(tile.qs[chunk][3].as_ptr() as *const __m256i);
            let p3 = _mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x_q, w3));
            let sc3 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][3] as i16),
                _mm_set1_epi16(tile.sc[is0][3] as i16),
            );
            iacc3 = _mm256_add_epi32(iacc3, _mm256_madd_epi16(p3, sc3));
        }

        let dot4_i32 = hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3);
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Scalar reference for [`gemv_tile4_q8_0`] (same integer math, same float order).
pub fn gemv_tile4_q8_0_scalar(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let mut v = [[0.0f32; 4]; 8];
        for s in 0..8 {
            if a.d[s] == 0.0 {
                continue;
            }
            for r in 0..4 {
                let mut dot = 0i32;
                for j in 0..32 {
                    dot += tile.q(s, r, j) as i32 * a.qs[s * 32 + j] as i32;
                }
                v[s][r] = (f16_to_f32(tile.d_f16[s][r]) * a.d[s]) * dot as f32;
            }
        }
        for r in 0..4 {
            sum[r] += ((v[0][r] + v[4][r]) + (v[2][r] + v[6][r])) + ((v[1][r] + v[5][r]) + (v[3][r] + v[7][r]));
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8_0` over native `Tile4x256Q8_0`.
#[inline(always)]
pub fn gemv_tile4_q8_0(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            assert!(act.len() >= tiles.len());
            if has_avx512_vnni() {
                return unsafe { gemv_tile4_q8_0_vnni(tiles, act) };
            }
            return unsafe { gemv_tile4_q8_0_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q80_arm(tiles, act);
    }
    gemv_tile4_q8_0_scalar(tiles, act)
}

/// `sum + products` by 32-bit lanes; `|w| * (x with the sign of w)` holds for every weight, -128 too.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_0_add_avx2(sum: __m256i, w: __m256i, wabs: __m256i, x: __m256i) -> __m256i {
    let p = _mm256_maddubs_epi16(wabs, _mm256_sign_epi8(x, w));
    _mm256_add_epi32(sum, _mm256_madd_epi16(p, _mm256_set1_epi16(1)))
}

/// Scales of two sub-blocks times those of the activations, by lanes of rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_0_scales_avx2(tile: &Tile4x256Q8_0, pair: usize, d: &[f32; 8]) -> __m256 {
    let dw = _mm256_cvtph_ps(_mm_loadu_si128(tile.d_f16[2 * pair].as_ptr() as *const __m128i));
    let da = _mm256_set_m128(_mm_set1_ps(d[2 * pair + 1]), _mm_set1_ps(d[2 * pair]));
    _mm256_mul_ps(dw, da)
}

/// Adds the pairs of sub-blocks in the order of `tree8_ps`: `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_0_tree_avx2(v: &[__m256; 4]) -> __m128 {
    let c = _mm256_add_ps(_mm256_add_ps(v[0], v[2]), _mm256_add_ps(v[1], v[3]));
    _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps::<1>(c))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q8_0_avx2(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let mut v = [_mm256_setzero_ps(); 4];
        for pair in 0..4 {
            let p = a.qs.as_ptr().add(64 * pair) as *const __m256i;
            let (x0, x1) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
            let x = [_mm256_permute2x128_si256::<0x20>(x0, x1), _mm256_permute2x128_si256::<0x31>(x0, x1)];
            let w = (tile.qs.as_ptr() as *const i8).add(512 * (pair / 2) + 32 * (pair % 2));
            let mut sum = _mm256_setzero_si256();
            for (i, x) in x.into_iter().enumerate() {
                let w = |k: usize| _mm256_loadu_si256(w.add(64 * (4 * i + k)) as *const __m256i);
                let w = [w(0), w(1), w(2), w(3)];
                sum = q8_0_add_avx2(sum, w[0], _mm256_abs_epi8(w[0]), _mm256_shuffle_epi32::<0x00>(x));
                sum = q8_0_add_avx2(sum, w[1], _mm256_abs_epi8(w[1]), _mm256_shuffle_epi32::<0x55>(x));
                sum = q8_0_add_avx2(sum, w[2], _mm256_abs_epi8(w[2]), _mm256_shuffle_epi32::<0xAA>(x));
                sum = q8_0_add_avx2(sum, w[3], _mm256_abs_epi8(w[3]), _mm256_shuffle_epi32::<0xFF>(x));
            }
            v[pair] = _mm256_mul_ps(q8_0_scales_avx2(tile, pair, &a.d), _mm256_cvtepi32_ps(sum));
        }
        acc = _mm_add_ps(acc, q8_0_tree_avx2(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Scaled sums of four sub-blocks each, added in the order of `tree8_ps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q8_0_value_vnni(tile: &Tile4x256Q8_0, d: &[f32; 8], sums: &[__m512i; 2]) -> __m128 {
    let v = |q: usize| {
        let dw = _mm512_cvtph_ps(_mm256_loadu_si256(tile.d_f16[4 * q].as_ptr() as *const __m256i));
        let idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let da = _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_loadu_ps(d.as_ptr().add(4 * q))));
        _mm512_mul_ps(_mm512_mul_ps(dw, da), _mm512_cvtepi32_ps(sums[q]))
    };
    let c = _mm512_add_ps(v(0), v(1));
    let c = _mm256_add_ps(_mm512_castps512_ps256(c), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(c))));
    _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps::<1>(c))
}

/// Values `16i .. 16i + 16` of the sub-blocks `4q .. 4q + 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q8_0_x_vnni(a: &Q8_0SuperBlock, q: usize) -> [__m512i; 2] {
    let p = a.qs.as_ptr().add(128 * q) as *const __m512i;
    let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
    // 128-bit parts 0 2 | 0 2 and 1 3 | 1 3.
    [_mm512_shuffle_i64x2::<0x88>(a, b), _mm512_shuffle_i64x2::<0xDD>(a, b)]
}

/// `-128` x the sums of the sub-blocks `4q .. 4q + 4`, for every row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q8_0_neg_vnni(x: &[__m512i; 2]) -> __m512i {
    let ones = _mm512_set1_epi8(1);
    let s = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, x[0]), ones, x[1]);
    let s = _mm512_add_epi32(s, _mm512_shuffle_epi32::<0b10_11_00_01>(s));
    let s = _mm512_add_epi32(s, _mm512_shuffle_epi32::<0b01_00_11_10>(s));
    _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32::<7>(s))
}

/// `sum + (w + 128) * x` of the eight vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q8_0_dot_vnni(mut s: __m512i, u: &[__m512i; 8], x: &[__m512i; 8]) -> __m512i {
    s = _mm512_dpbusd_epi32(s, u[0], x[0]);
    s = _mm512_dpbusd_epi32(s, u[1], x[1]);
    s = _mm512_dpbusd_epi32(s, u[2], x[2]);
    s = _mm512_dpbusd_epi32(s, u[3], x[3]);
    s = _mm512_dpbusd_epi32(s, u[4], x[4]);
    s = _mm512_dpbusd_epi32(s, u[5], x[5]);
    s = _mm512_dpbusd_epi32(s, u[6], x[6]);
    _mm512_dpbusd_epi32(s, u[7], x[7])
}

/// `w + 128` of the sub-blocks `4q .. 4q + 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q8_0_weights_vnni(tile: &Tile4x256Q8_0, q: usize) -> [__m512i; 8] {
    let p = (tile.qs.as_ptr() as *const __m512i).add(8 * q);
    let u = |k: usize| _mm512_xor_si512(_mm512_loadu_si512(p.add(k)), _mm512_set1_epi8(-128));
    [u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7)]
}

/// Every 4 neighbour values of `x` for all four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q8_0_spread_vnni(x: &[__m512i; 2]) -> [__m512i; 8] {
    let (a, b) = (x[0], x[1]);
    [
        _mm512_shuffle_epi32::<0x00>(a),
        _mm512_shuffle_epi32::<0x55>(a),
        _mm512_shuffle_epi32::<0xAA>(a),
        _mm512_shuffle_epi32::<0xFF>(a),
        _mm512_shuffle_epi32::<0x00>(b),
        _mm512_shuffle_epi32::<0x55>(b),
        _mm512_shuffle_epi32::<0xAA>(b),
        _mm512_shuffle_epi32::<0xFF>(b),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q8_0_vnni(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let mut sums = [_mm512_setzero_si512(); 2];
        for q in 0..2 {
            let x = q8_0_x_vnni(a, q);
            sums[q] = q8_0_dot_vnni(q8_0_neg_vnni(&x), &q8_0_weights_vnni(tile, q), &q8_0_spread_vnni(&x));
        }
        acc = _mm_add_ps(acc, q8_0_value_vnni(tile, &a.d, &sums));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Block-major batched GEMM over `Tile4x256Q8_0`, with the integer sums and float order of
/// [`gemv_tile4_q8_0`], so every token gets exactly the decode bits.
pub fn gemm_tile4_q8_0_batch_flat(
    tiles: &[Tile4x256Q8_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q80_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            if has_avx512_vnni() {
                return unsafe { gemm_tile4_q8_0_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
            }
            return unsafe { gemm_tile4_q8_0_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
        }
    }
    let mut tok = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
    for bi in 0..b_cnt {
        for b in 0..bpr {
            tok[bi * bpr + b] = acts_flat[b * b_cnt + bi];
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            out_batch[j * b_cnt + bi] = gemv_tile4_q8_0(rt, &tok[bi * bpr..(bi + 1) * bpr]);
        }
    }
}

/// Activations of one block with every 4 neighbour values repeated for the four rows.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct RowActs {
    /// `[s / 4][e / 4]`, each 4 sub-blocks x 4 rows x 4 values, as the weights.
    x: [[[i8; 64]; 8]; 2],
    /// See [`q8_0_neg_vnni`].
    neg: [[i32; 16]; 2],
    d: [f32; 8],
}

#[cfg(target_arch = "x86_64")]
impl RowActs {
    const ZERO: Self = Self { x: [[[0; 64]; 8]; 2], neg: [[0; 16]; 2], d: [0.0; 8] };

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn set(&mut self, a: &Q8_0SuperBlock) {
        for pair in 0..4 {
            let p = a.qs.as_ptr().add(64 * pair) as *const __m256i;
            let (x0, x1) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
            let x = [_mm256_permute2x128_si256::<0x20>(x0, x1), _mm256_permute2x128_si256::<0x31>(x0, x1)];
            for (i, x) in x.into_iter().enumerate() {
                let o = (self.x[pair / 2][4 * i].as_mut_ptr() as *mut __m256i).add(pair % 2);
                _mm256_store_si256(o, _mm256_shuffle_epi32::<0x00>(x));
                _mm256_store_si256(o.add(2), _mm256_shuffle_epi32::<0x55>(x));
                _mm256_store_si256(o.add(4), _mm256_shuffle_epi32::<0xAA>(x));
                _mm256_store_si256(o.add(6), _mm256_shuffle_epi32::<0xFF>(x));
            }
        }
        self.d = a.d;
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
    #[inline]
    unsafe fn set_vnni(&mut self, a: &Q8_0SuperBlock) {
        for q in 0..2 {
            let x = q8_0_x_vnni(a, q);
            for (o, v) in self.x[q].iter_mut().zip(q8_0_spread_vnni(&x)) {
                _mm512_store_si512(o.as_mut_ptr() as *mut __m512i, v);
            }
            _mm512_store_si512(self.neg[q].as_mut_ptr() as *mut __m512i, q8_0_neg_vnni(&x));
        }
        self.d = a.d;
    }
}

/// Tokens that share one tile; a [`RowActs`] has 1.2 KB. With AVX-512 they must stay in the half of the L1 cache
/// that one of two threads has: 16 or 32 made whole models up to 30% slower on AMD, also where one thread alone was
/// faster. The AVX2 kernel is slower than the L2 cache, there 32 are 4-6% faster than 8.
#[cfg(target_arch = "x86_64")]
const ROW_TOKENS_AVX2: usize = 32;
#[cfg(target_arch = "x86_64")]
const ROW_TOKENS_VNNI: usize = 8;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q8_0_batch_flat_avx2(
    tiles: &[Tile4x256Q8_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let z = _mm256_setzero_si256();
    out_batch[..n_rg * b_cnt].fill([0.0; 4]);
    // Clears only what is used: most batches of a MoE expert have a few tokens.
    let mut acts = [const { std::mem::MaybeUninit::<RowActs>::uninit() }; ROW_TOKENS_AVX2];
    let used = ROW_TOKENS_AVX2.min(b_cnt);
    for a in &mut acts[..used] {
        a.write(RowActs::ZERO);
    }
    // SAFETY: the first `used` were written above.
    let acts = std::slice::from_raw_parts_mut(acts.as_mut_ptr() as *mut RowActs, used);
    let mut wabs = [z; 32];
    for first in (0..b_cnt).step_by(ROW_TOKENS_AVX2) {
        let n = ROW_TOKENS_AVX2.min(b_cnt - first);
        for b in 0..bpr {
            for (x, a) in acts.iter_mut().zip(&acts_flat[b * b_cnt + first..][..n]) {
                x.set(a);
            }
            for j in 0..n_rg {
                let tile = &tiles[j * bpr + b];
                prefetch_tile(tiles.as_ptr().wrapping_add(if j + 1 < n_rg { (j + 1) * bpr + b } else { b + 1 }));
                let w = tile.qs.as_ptr() as *const __m256i;
                for (i, o) in wabs.iter_mut().enumerate() {
                    *o = _mm256_abs_epi8(_mm256_loadu_si256(w.add(i)));
                }
                for (a, o) in acts[..n].iter().zip(&mut out_batch[j * b_cnt + first..]) {
                    let x = a.x.as_ptr() as *const __m256i;
                    let mut v = [_mm256_setzero_ps(); 4];
                    for pair in 0..4 {
                        let at = 16 * (pair / 2) + pair % 2;
                        let mut sum = z;
                        for k in 0..8 {
                            let i = at + 2 * k;
                            sum = q8_0_add_avx2(sum, _mm256_loadu_si256(w.add(i)), wabs[i], _mm256_load_si256(x.add(i)));
                        }
                        v[pair] = _mm256_mul_ps(q8_0_scales_avx2(tile, pair, &a.d), _mm256_cvtepi32_ps(sum));
                    }
                    _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), q8_0_tree_avx2(&v)));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q8_0_batch_flat_vnni(
    tiles: &[Tile4x256Q8_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    out_batch[..n_rg * b_cnt].fill([0.0; 4]);
    // Clears only what is used: most batches of a MoE expert have a few tokens.
    let mut acts = [const { std::mem::MaybeUninit::<RowActs>::uninit() }; ROW_TOKENS_VNNI];
    let used = ROW_TOKENS_VNNI.min(b_cnt);
    for a in &mut acts[..used] {
        a.write(RowActs::ZERO);
    }
    // SAFETY: the first `used` were written above.
    let acts = std::slice::from_raw_parts_mut(acts.as_mut_ptr() as *mut RowActs, used);
    for first in (0..b_cnt).step_by(ROW_TOKENS_VNNI) {
        let n = ROW_TOKENS_VNNI.min(b_cnt - first);
        for b in 0..bpr {
            for (x, a) in acts.iter_mut().zip(&acts_flat[b * b_cnt + first..][..n]) {
                x.set_vnni(a);
            }
            for j in 0..n_rg {
                let tile = &tiles[j * bpr + b];
                prefetch_tile(tiles.as_ptr().wrapping_add(if j + 1 < n_rg { (j + 1) * bpr + b } else { b + 1 }));
                let u = [q8_0_weights_vnni(tile, 0), q8_0_weights_vnni(tile, 1)];
                for (a, o) in acts[..n].iter().zip(&mut out_batch[j * b_cnt + first..]) {
                    let mut sums = [_mm512_setzero_si512(); 2];
                    for q in 0..2 {
                        let x = |k: usize| _mm512_load_si512(a.x[q][k].as_ptr() as *const __m512i);
                        let neg = _mm512_load_si512(a.neg[q].as_ptr() as *const __m512i);
                        sums[q] = q8_0_dot_vnni(neg, &u[q], &[x(0), x(1), x(2), x(3), x(4), x(5), x(6), x(7)]);
                    }
                    let v = q8_0_value_vnni(tile, &a.d, &sums);
                    _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q8_vnni(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let mut iacc = [z; 4];
        for chunk in 0..8 {
            let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
            let (is0, is1) = (2 * chunk, 2 * chunk + 1);
            for (r, acc) in iacc.iter_mut().enumerate() {
                let w = _mm256_loadu_si256(tile.qs[chunk][r].as_ptr() as *const __m256i);
                let d = _mm256_dpbusd_epi32(z, _mm256_abs_epi8(w), _mm256_sign_epi8(x_q, w));
                let sc32 = _mm256_set_m128i(
                    _mm_set1_epi32(tile.sc[is1][r] as i32),
                    _mm_set1_epi32(tile.sc[is0][r] as i32),
                );
                *acc = _mm256_add_epi32(*acc, _mm256_mullo_epi32(d, sc32));
            }
        }
        let dot4 = hsum4_epi32_vnni(iacc[0], iacc[1], iacc[2], iacc[3]);
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4), acc_f32);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}
