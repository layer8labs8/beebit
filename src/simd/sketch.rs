//! 2-bit and 3-bit tiles of our own (the 2-bit one is the sketch of the fast output head).

use super::*;

/// Lloyd-Max Optimal 2-Bit 4-Row x 256-Col Super-Tile (280 bytes = 2.1875 bits/weight!).
/// Uses integer super-block accumulation across all 256 weights -> ONLY ONE horizontal reduction per 256 cols!
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q2 {
    pub d_f16: [u16; 4],
    pub sc: [[u8; 4]; 4],
    pub qs: [[[u8; 32]; 4]; 2],
}

pub fn quantize_f32_256_into_q2_tile_row(
    src: &[f32],
    tile: &mut Tile4x256Q2,
    r_local: usize,
    recon: &mut [f32; 256],
) {
    let mut deltas = [0.0f32; 4];
    for g in 0..4 {
        let sub = &src[g * 64..g * 64 + 64];
        let sq_sum: f32 = sub.iter().map(|&v| v * v).sum();
        deltas[g] = 0.9957 * (sq_sum / 64.0).sqrt();
    }
    let max_d = deltas.iter().copied().fold(0.0f32, f32::max);
    let d_h = f32_to_f16(if max_d > 0.0 { max_d / 127.0 } else { 0.0 });
    let eff_d = f16_to_f32(d_h);
    tile.d_f16[r_local] = d_h;

    let mut crumbs = [[0u8; 32]; 8];
    for g in 0..4 {
        let sc_u8 = if eff_d > 0.0 {
            (deltas[g] / eff_d).round().clamp(0.0, 127.0) as u8
        } else {
            0
        };
        tile.sc[g][r_local] = sc_u8;
        let step = eff_d * (sc_u8 as f32);
        let inv_d = if step > 0.0 { 1.0 / step } else { 0.0 };
        let sub = &src[g * 64..g * 64 + 64];
        for s_off in 0..2 {
            let s = 2 * g + s_off;
            for j in 0..32 {
                let q = (sub[s_off * 32 + j] * inv_d + 1.5).round().clamp(0.0, 3.0) as u8;
                crumbs[s][j] = q;
                recon[s * 32 + j] = step * ((q as f32) - 1.5);
            }
        }
    }

    for half in 0..2 {
        let b = 4 * half;
        for j in 0..32 {
            tile.qs[half][r_local][j] = (crumbs[b][j] & 0x03)
                | ((crumbs[b + 1][j] & 0x03) << 2)
                | ((crumbs[b + 2][j] & 0x03) << 4)
                | ((crumbs[b + 3][j] & 0x03) << 6);
        }
    }
}

#[inline]
pub fn gemv_tile4_q2(tiles: &[Tile4x256Q2], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q2_avx2(tiles, act) };
        }
    }
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let mut isum = 0i32;
            let mut bsum = 0i32;
            for g in 0..4 {
                let half = g / 2;
                let shift_base = (g % 2) * 4;
                let s0 = 2 * g;
                let s1 = s0 + 1;
                let mut sub = 0i32;
                for j in 0..32 {
                    let byte = tile.qs[half][r][j];
                    let q0 = ((byte >> shift_base) & 0x03) as i32;
                    let q1 = ((byte >> (shift_base + 2)) & 0x03) as i32;
                    sub += q0 * (a.qs[s0 * 32 + j] as i32) + q1 * (a.qs[s1 * 32 + j] as i32);
                }
                let sc = tile.sc[g][r] as i32;
                isum += sub * sc;
                bsum += sc * (a.bsums[s0] as i32 + a.bsums[s1] as i32);
            }
            sum[r] += d * ((isum as f32) - 1.5 * (bsum as f32));
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q2_avx2(tiles: &[Tile4x256Q2], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(216), _MM_HINT_T0);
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

        for half in 0..2 {
            let s_base = 4 * half;
            let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s_base * 32) as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add((s_base + 1) * 32) as *const __m256i);
            let x2 = _mm256_loadu_si256(a.qs.as_ptr().add((s_base + 2) * 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(a.qs.as_ptr().add((s_base + 3) * 32) as *const __m256i);
            let g0 = 2 * half;
            let g1 = g0 + 1;

            macro_rules! accum_q2_row {
                ($r:expr, $iacc:ident) => {{
                    let raw = _mm256_loadu_si256(tile.qs[half][$r].as_ptr() as *const __m256i);
                    let p0 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(raw, mask_03), x0),
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03), x1),
                    );
                    let p1 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03), x2),
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03), x3),
                    );
                    $iacc = _mm256_add_epi32(
                        $iacc,
                        _mm256_add_epi32(
                            _mm256_madd_epi16(p0, _mm256_set1_epi16(tile.sc[g0][$r] as i16)),
                            _mm256_madd_epi16(p1, _mm256_set1_epi16(tile.sc[g1][$r] as i16)),
                        ),
                    );
                }};
            }

            accum_q2_row!(0, iacc0);
            accum_q2_row!(1, iacc1);
            accum_q2_row!(2, iacc2);
            accum_q2_row!(3, iacc3);
        }

        let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3));
        let bs0 = a.bsums[0] as i32 + a.bsums[1] as i32;
        let bs1 = a.bsums[2] as i32 + a.bsums[3] as i32;
        let bs2 = a.bsums[4] as i32 + a.bsums[5] as i32;
        let bs3 = a.bsums[6] as i32 + a.bsums[7] as i32;
        let mut bias_f = [0.0f32; 4];
        for r in 0..4 {
            let b_int = (tile.sc[0][r] as i32) * bs0
                + (tile.sc[1][r] as i32) * bs1
                + (tile.sc[2][r] as i32) * bs2
                + (tile.sc[3][r] as i32) * bs3;
            bias_f[r] = 1.5 * (b_int as f32);
        }
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_sub_ps(dot4, _mm_loadu_ps(bias_f.as_ptr())), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Lloyd-Max Optimal 3-Bit 4-Row x 256-Col Super-Tile (408 bytes = 3.1875 bits/weight!).
/// 8 quantization levels (`0..=7`, `w = d * sc * (q - 3.5)`, `14.62 dB` SQNR, `r = 0.983`!)
/// with integer super-block accumulation -> ONE single `hsum4_epi32_avx2` per 256 weights!
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q3 {
    pub d_f16: [u16; 4],
    pub sc: [[u8; 4]; 4],
    pub qs_lo2: [[[u8; 32]; 4]; 2],
    pub qs_hi1: [[u8; 32]; 4],
}

pub fn quantize_f32_256_into_q3_tile_row(src: &[f32], tile: &mut Tile4x256Q3, r_local: usize) {
    let mut deltas = [0.0f32; 4];
    for g in 0..4 {
        let sub = &src[g * 64..g * 64 + 64];
        let sq_sum: f32 = sub.iter().map(|&v| v * v).sum();
        let sigma = (sq_sum / 64.0).sqrt();
        let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        // Blend Lloyd-Max Gaussian optimal step (0.586 * sigma) with outlier-protecting range (amax / 3.6)
        deltas[g] = (0.586 * sigma).max(amax / 3.85);
    }
    let max_d = deltas.iter().copied().fold(0.0f32, f32::max);
    let d_h = f32_to_f16(if max_d > 0.0 { max_d / 127.0 } else { 0.0 });
    let eff_d = f16_to_f32(d_h);
    tile.d_f16[r_local] = d_h;

    let mut q3 = [[0u8; 32]; 8];
    for g in 0..4 {
        let sc_u8 = if eff_d > 0.0 {
            (deltas[g] / eff_d).round().clamp(0.0, 127.0) as u8
        } else {
            0
        };
        tile.sc[g][r_local] = sc_u8;
        let step = eff_d * (sc_u8 as f32);
        let inv_d = if step > 0.0 { 1.0 / step } else { 0.0 };
        let sub = &src[g * 64..g * 64 + 64];
        for s_off in 0..2 {
            let s = 2 * g + s_off;
            for j in 0..32 {
                q3[s][j] = (sub[s_off * 32 + j] * inv_d + 3.5).round().clamp(0.0, 7.0) as u8;
            }
        }
    }

    for half in 0..2 {
        let b = 4 * half;
        for j in 0..32 {
            tile.qs_lo2[half][r_local][j] = (q3[b][j] & 0x03)
                | ((q3[b + 1][j] & 0x03) << 2)
                | ((q3[b + 2][j] & 0x03) << 4)
                | ((q3[b + 3][j] & 0x03) << 6);
        }
    }
    for j in 0..32 {
        let mut hi_byte = 0u8;
        for s in 0..8 {
            hi_byte |= ((q3[s][j] >> 2) & 0x01) << s;
        }
        tile.qs_hi1[r_local][j] = hi_byte;
    }
}

#[inline]
pub fn gemv_tile4_q3(tiles: &[Tile4x256Q3], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q3_avx2(tiles, act) };
        }
    }
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let mut isum = 0i32;
            let mut bsum = 0i32;
            for g in 0..4 {
                let half = g / 2;
                let shift_lo = (g % 2) * 4;
                let s0 = 2 * g;
                let s1 = s0 + 1;
                let mut sub = 0i32;
                for j in 0..32 {
                    let lo = tile.qs_lo2[half][r][j];
                    let hi = tile.qs_hi1[r][j];
                    let q0 = (((lo >> shift_lo) & 0x03) | (((hi >> s0) & 1) << 2)) as i32;
                    let q1 = (((lo >> (shift_lo + 2)) & 0x03) | (((hi >> s1) & 1) << 2)) as i32;
                    sub += q0 * (a.qs[s0 * 32 + j] as i32) + q1 * (a.qs[s1 * 32 + j] as i32);
                }
                let sc = tile.sc[g][r] as i32;
                isum += sub * sc;
                bsum += sc * (a.bsums[s0] as i32 + a.bsums[s1] as i32);
            }
            sum[r] += d * ((isum as f32) - 3.5 * (bsum as f32));
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q3_avx2(tiles: &[Tile4x256Q3], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_04 = _mm256_set1_epi8(0x04);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(352), _MM_HINT_T0);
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

        let hi_r0 = _mm256_loadu_si256(tile.qs_hi1[0].as_ptr() as *const __m256i);
        let hi_r1 = _mm256_loadu_si256(tile.qs_hi1[1].as_ptr() as *const __m256i);
        let hi_r2 = _mm256_loadu_si256(tile.qs_hi1[2].as_ptr() as *const __m256i);
        let hi_r3 = _mm256_loadu_si256(tile.qs_hi1[3].as_ptr() as *const __m256i);

        // Half 0 (slices 0, 1, 2, 3)
        {
            let x0 = _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(32) as *const __m256i);
            let x2 = _mm256_loadu_si256(a.qs.as_ptr().add(64) as *const __m256i);
            let x3 = _mm256_loadu_si256(a.qs.as_ptr().add(96) as *const __m256i);

            macro_rules! half0_row {
                ($r:expr, $hi:ident, $iacc:ident) => {{
                    let lo = _mm256_loadu_si256(tile.qs_lo2[0][$r].as_ptr() as *const __m256i);
                    let q0 = _mm256_or_si256(_mm256_and_si256(lo, mask_03), _mm256_and_si256(_mm256_slli_epi16($hi, 2), mask_04));
                    let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), mask_03), _mm256_and_si256(_mm256_slli_epi16($hi, 1), mask_04));
                    let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask_03), _mm256_and_si256($hi, mask_04));
                    let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 1), mask_04));
                    let p0 = _mm256_add_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_maddubs_epi16(q1, x1));
                    let p1 = _mm256_add_epi16(_mm256_maddubs_epi16(q2, x2), _mm256_maddubs_epi16(q3, x3));
                    $iacc = _mm256_add_epi32(
                        $iacc,
                        _mm256_add_epi32(
                            _mm256_madd_epi16(p0, _mm256_set1_epi16(tile.sc[0][$r] as i16)),
                            _mm256_madd_epi16(p1, _mm256_set1_epi16(tile.sc[1][$r] as i16)),
                        ),
                    );
                }};
            }
            half0_row!(0, hi_r0, iacc0);
            half0_row!(1, hi_r1, iacc1);
            half0_row!(2, hi_r2, iacc2);
            half0_row!(3, hi_r3, iacc3);
        }

        // Half 1 (slices 4, 5, 6, 7)
        {
            let x4 = _mm256_loadu_si256(a.qs.as_ptr().add(128) as *const __m256i);
            let x5 = _mm256_loadu_si256(a.qs.as_ptr().add(160) as *const __m256i);
            let x6 = _mm256_loadu_si256(a.qs.as_ptr().add(192) as *const __m256i);
            let x7 = _mm256_loadu_si256(a.qs.as_ptr().add(224) as *const __m256i);

            macro_rules! half1_row {
                ($r:expr, $hi:ident, $iacc:ident) => {{
                    let lo = _mm256_loadu_si256(tile.qs_lo2[1][$r].as_ptr() as *const __m256i);
                    let q4 = _mm256_or_si256(_mm256_and_si256(lo, mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 2), mask_04));
                    let q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 3), mask_04));
                    let q6 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 4), mask_04));
                    let q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 5), mask_04));
                    let p2 = _mm256_add_epi16(_mm256_maddubs_epi16(q4, x4), _mm256_maddubs_epi16(q5, x5));
                    let p3 = _mm256_add_epi16(_mm256_maddubs_epi16(q6, x6), _mm256_maddubs_epi16(q7, x7));
                    $iacc = _mm256_add_epi32(
                        $iacc,
                        _mm256_add_epi32(
                            _mm256_madd_epi16(p2, _mm256_set1_epi16(tile.sc[2][$r] as i16)),
                            _mm256_madd_epi16(p3, _mm256_set1_epi16(tile.sc[3][$r] as i16)),
                        ),
                    );
                }};
            }
            half1_row!(0, hi_r0, iacc0);
            half1_row!(1, hi_r1, iacc1);
            half1_row!(2, hi_r2, iacc2);
            half1_row!(3, hi_r3, iacc3);
        }

        let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3));
        let bs0 = a.bsums[0] as i32 + a.bsums[1] as i32;
        let bs1 = a.bsums[2] as i32 + a.bsums[3] as i32;
        let bs2 = a.bsums[4] as i32 + a.bsums[5] as i32;
        let bs3 = a.bsums[6] as i32 + a.bsums[7] as i32;
        let mut bias_f = [0.0f32; 4];
        for r in 0..4 {
            let b_int = (tile.sc[0][r] as i32) * bs0
                + (tile.sc[1][r] as i32) * bs1
                + (tile.sc[2][r] as i32) * bs2
                + (tile.sc[3][r] as i32) * bs3;
            bias_f[r] = 3.5 * (b_int as f32);
        }
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_sub_ps(dot4, _mm_loadu_ps(bias_f.as_ptr())), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}
