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
            return unsafe { gemv_tile4_q8_neon(tiles, act) };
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

/// Same for a `Q8_0` tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_0_tile_weights(tile: &Tile4x256Q8_0, w: &mut [[__m256i; 4]; 8], d: &mut [__m128; 8]) {
    for s in 0..8 {
        for r in 0..4 {
            w[s][r] = _mm256_loadu_si256(tile.qs[s][r].as_ptr() as *const __m256i);
        }
        d[s] = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s].as_ptr() as *const __m128i));
    }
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
                    dot += tile.qs[s][r][j] as i32 * a.qs[s * 32 + j] as i32;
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
            return unsafe { gemv_tile4_q8_0_avx2(tiles, act) };
        }
    }
    gemv_tile4_q8_0_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q8_0_avx2(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            let mut o = 0;
            while o < 1088 {
                _mm_prefetch(next_ptr.add(o), _MM_HINT_T0);
                o += 128;
            }
        }
        let tile = &tiles[b];
        let a = &act[b];
        let mut v = [_mm_setzero_ps(); 8];
        for s in 0..8 {
            let da = a.d[s];
            if da == 0.0 {
                continue;
            }
            let x = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
            let mut p = [_mm256_setzero_si256(); 4];
            for r in 0..4 {
                let w = _mm256_loadu_si256(tile.qs[s][r].as_ptr() as *const __m256i);
                p[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), ones16);
            }
            let dot4 = hsum4_epi32_avx2(p[0], p[1], p[2], p[3]);
            let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s].as_ptr() as *const __m128i));
            v[s] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da)), _mm_cvtepi32_ps(dot4));
        }
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major batched GEMM over `Tile4x256Q8_0`: one [`gemv_tile4_q8_0`] per token, so every
/// token gets exactly the decode bits.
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
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q8_0_act_batch_avx2(tiles, bpr, b_cnt, acts_flat, out_batch, q8_0_tile_weights) };
            return;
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

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn gemv_tile4_q8_neon(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let mut isum = [0i32; 4];
        for chunk in 0..8 {
            let xa = vld1q_s8(a.qs.as_ptr().add(chunk * 32));
            let xb = vld1q_s8(a.qs.as_ptr().add(chunk * 32 + 16));
            for r in 0..4 {
                let wp = tile.qs[chunk][r].as_ptr();
                let s_lo = neon_dot_i8_i8_16(vld1q_s8(wp), xa);
                let s_hi = neon_dot_i8_i8_16(vld1q_s8(wp.add(16)), xb);
                isum[r] += s_lo * (tile.sc[2 * chunk][r] as i32)
                    + s_hi * (tile.sc[2 * chunk + 1][r] as i32);
            }
        }
        for r in 0..4 {
            sum[r] += f16_to_f32(tile.d_f16[r]) * a.d * (isum[r] as f32);
        }
    }
    sum
}
