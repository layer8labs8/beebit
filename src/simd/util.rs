//! Horizontal sums, transposes and other helpers shared by the kernels.

use super::*;

/// 8x8 transpose of 32-bit elements: output `k` = `[r0[k], r1[k], ..., r7[k]]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn transpose8x8_epi32(r: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);
    [
        _mm256_permute2x128_si256(u0, u4, 0x20),
        _mm256_permute2x128_si256(u1, u5, 0x20),
        _mm256_permute2x128_si256(u2, u6, 0x20),
        _mm256_permute2x128_si256(u3, u7, 0x20),
        _mm256_permute2x128_si256(u0, u4, 0x31),
        _mm256_permute2x128_si256(u1, u5, 0x31),
        _mm256_permute2x128_si256(u2, u6, 0x31),
        _mm256_permute2x128_si256(u3, u7, 0x31),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum4_epi32_128_fast(s0: __m128i, s1: __m128i, s2: __m128i, s3: __m128i) -> __m128i {
    let t0 = _mm_unpacklo_epi32(s0, s1);
    let t1 = _mm_unpackhi_epi32(s0, s1);
    let t2 = _mm_unpacklo_epi32(s2, s3);
    let t3 = _mm_unpackhi_epi32(s2, s3);
    let u01 = _mm_add_epi32(t0, t1);
    let u23 = _mm_add_epi32(t2, t3);
    _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum2_epi32_pairs(a0: __m256i, a1: __m256i) -> __m128i {
    // Returns [s0.0+s0.2, s1.0+s1.2, s0.1+s0.3, s1.1+s1.3] without slow phaddd.
    let s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    let s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    _mm_add_epi32(_mm_unpacklo_epi32(s0, s1), _mm_unpackhi_epi32(s0, s1))
}

/// Shuffles that turn a broadcast of the 4 row scales `[r0 r1 r2 r3]` (u8) into i16 lanes of one row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn row_scale_shuffles() -> [__m256i; 4] {
    let f = |r: i16| _mm256_set1_epi16(i16::MIN | r);
    [f(0), f(1), f(2), f(3)]
}

/// The 4 row scales of one sub-block in every 32-bit lane (see [`row_scale_shuffles`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn row_scales(sc: &[u8; 4]) -> __m256i {
    _mm256_set1_epi32(i32::from_le_bytes(*sc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum4_epi32_avx2(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    let s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    let s2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    let s3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
    _mm_hadd_epi32(_mm_hadd_epi32(s0, s1), _mm_hadd_epi32(s2, s3))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum4_ps_avx2(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> __m128 {
    let a0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    let a1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
    let a2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    let a3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
    let t0 = _mm_unpacklo_ps(a0, a1);
    let t1 = _mm_unpackhi_ps(a0, a1);
    let t2 = _mm_unpacklo_ps(a2, a3);
    let t3 = _mm_unpackhi_ps(a2, a3);
    let s01 = _mm_add_ps(t0, t1);
    let s23 = _mm_add_ps(t2, t3);
    _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01))
}

/// Sums 8 per-sub-block values (4 rows per lane) in the order the batched Q8_0 GEMMs use:
/// `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`, so GEMV and GEMM give the same bits.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn tree8_ps(v: &[__m128; 8]) -> __m128 {
    _mm_add_ps(
        _mm_add_ps(_mm_add_ps(v[0], v[4]), _mm_add_ps(v[2], v[6])),
        _mm_add_ps(_mm_add_ps(v[1], v[5]), _mm_add_ps(v[3], v[7])),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum1_ps_avx2(v: __m256) -> f32 {
    // Same order as one lane of `hsum4_ps_avx2`: (a0 + a2) + (a1 + a3), so a token in the tail
    // gets the bits it would get inside a 4-token group (and the bits of the GEMV kernels).
    let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(a, _mm_movehl_ps(a, a));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q5_hi_bit_at_4_avx2<const S: usize>(hb: __m256i, mask_10: __m256i) -> __m256i {
    let shifted = match S {
        0 => _mm256_slli_epi16(hb, 4),
        1 => _mm256_slli_epi16(hb, 3),
        2 => _mm256_slli_epi16(hb, 2),
        3 => _mm256_slli_epi16(hb, 1),
        4 => hb,
        5 => _mm256_srli_epi16(hb, 1),
        6 => _mm256_srli_epi16(hb, 2),
        7 => _mm256_srli_epi16(hb, 3),
        _ => unreachable!(),
    };
    _mm256_and_si256(shifted, mask_10)
}

/// Block-major batched GEMM for tiles of 8 x 32-value sub-blocks with one f16 scale each and
/// `Q8_0` activations (`IQ4_NL`, `Q8_0`): the weights of a tile are unpacked once for all tokens,
/// and each token gets the integer sums and float order of the matching GEMV (decode bits).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q8_0_act_batch_avx2<T>(
    tiles: &[T],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
    unpack: unsafe fn(&T, &mut [[__m256i; 4]; 8], &mut [__m128; 8]),
) {
    let n_rg = tiles.len() / bpr;
    let ones16 = _mm256_set1_epi16(1);
    let mut w = [[_mm256_setzero_si256(); 4]; 8];
    let mut wabs = [[_mm256_setzero_si256(); 4]; 8];
    let mut dw = [_mm_setzero_ps(); 8];
    let mut dw2 = [_mm256_setzero_ps(); 4];
    // `da` of sub-blocks `2k` (lanes 0..4) and `2k + 1` (lanes 4..8).
    let da_idx: [__m256i; 4] = std::array::from_fn(|k| {
        let (s0, s1) = (2 * k as i32, 2 * k as i32 + 1);
        _mm256_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1)
    });
    for j in 0..n_rg {
        let out = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        out.fill([0.0; 4]);
        for b in 0..bpr {
            unpack(&tiles[j * bpr + b], &mut w, &mut dw);
            for s in 0..8 {
                for r in 0..4 {
                    wabs[s][r] = _mm256_abs_epi8(w[s][r]);
                }
            }
            for k in 0..4 {
                dw2[k] = _mm256_set_m128(dw[2 * k + 1], dw[2 * k]);
            }
            for (bi, a) in acts_flat[b * b_cnt..(b + 1) * b_cnt].iter().enumerate() {
                let da_all = _mm256_loadu_ps(a.d.as_ptr());
                // v[k] = [v(2k) rows 0..4 | v(2k+1) rows 0..4], v(s) = (dw * da) * dot as in the GEMV;
                // a sub-block with da == 0 gives 0 (the GEMV skips it).
                let mut v = [_mm256_setzero_ps(); 4];
                for (k, vk) in v.iter_mut().enumerate() {
                    let mut p = [_mm256_setzero_si256(); 8];
                    for h in 0..2 {
                        let s = 2 * k + h;
                        let x = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
                        for r in 0..4 {
                            p[h * 4 + r] =
                                _mm256_madd_epi16(_mm256_maddubs_epi16(wabs[s][r], _mm256_sign_epi8(x, w[s][r])), ones16);
                        }
                    }
                    let dots = hsum8_epi32_avx2(&p);
                    let da2 = _mm256_permutevar8x32_ps(da_all, da_idx[k]);
                    let val = _mm256_mul_ps(_mm256_mul_ps(dw2[k], da2), _mm256_cvtepi32_ps(dots));
                    *vk = _mm256_and_ps(val, _mm256_cmp_ps::<_CMP_NEQ_OQ>(da2, _mm256_setzero_ps()));
                }
                // tree8 order: ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)).
                let c = _mm256_add_ps(_mm256_add_ps(v[0], v[2]), _mm256_add_ps(v[1], v[3]));
                let t = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
                let o = out.as_mut_ptr().add(bi) as *mut f32;
                _mm_storeu_ps(o, _mm_add_ps(_mm_loadu_ps(o), t));
            }
        }
    }
}

/// Sums of eight `i32x8` vectors, as lanes `0..8` of one vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum8_epi32_avx2(p: &[__m256i; 8]) -> __m256i {
    let t0 = _mm256_hadd_epi32(p[0], p[1]);
    let t1 = _mm256_hadd_epi32(p[2], p[3]);
    let t2 = _mm256_hadd_epi32(p[4], p[5]);
    let t3 = _mm256_hadd_epi32(p[6], p[7]);
    let u0 = _mm256_hadd_epi32(t0, t1); // [s0 s1 s2 s3 | s0' s1' s2' s3'] halves of p0..p3
    let u1 = _mm256_hadd_epi32(t2, t3);
    _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31))
}

/// Block-major batched GEMM for `Q8_K`-activation tiles by one `gemv` per token: every token
/// gets exactly the decode bits. Activations are reordered token-major once per call.
pub fn gemm_tile4_q8k_by_gemv<T: Copy>(
    tiles: &[T],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
    gemv: fn(&[T], &[Q8KBlock]) -> [f32; 4],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_flat.len() >= bpr * b_cnt);
    let mut tok = vec![Q8KBlock::default(); bpr * b_cnt];
    for bi in 0..b_cnt {
        for b in 0..bpr {
            tok[bi * bpr + b] = acts_flat[b * b_cnt + bi];
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            out_batch[j * b_cnt + bi] = gemv(rt, &tok[bi * bpr..(bi + 1) * bpr]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum4_epi32_vnni(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
    let u01 = hsum2_epi32_pairs(v0, v1);
    let u23 = hsum2_epi32_pairs(v2, v3);
    _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn neon_dot_u8_i8_16(u: uint8x16_t, x: int8x16_t) -> i32 {
    let a = vreinterpretq_s8_u8(u);
    let p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(x));
    let p_hi = vmull_high_s8(a, x);
    let acc = vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p_lo), p_hi);
    vaddvq_s32(acc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn neon_dot_u8_i8_32(u0: uint8x16_t, u1: uint8x16_t, x0: int8x16_t, x1: int8x16_t) -> i32 {
    // Callers guarantee `u0, u1 in 0..=63` and `x0, x1 in -127..=127`, so two sums <= 16002 < 32767.
    let a0 = vreinterpretq_s8_u8(u0);
    let a1 = vreinterpretq_s8_u8(u1);
    let p_lo = vmlal_s8(vmull_s8(vget_low_s8(a0), vget_low_s8(x0)), vget_low_s8(a1), vget_low_s8(x1));
    let p_hi = vmlal_high_s8(vmull_high_s8(a0, x0), a1, x1);
    let acc = vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p_lo), p_hi);
    vaddvq_s32(acc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn neon_dot_i8_i8_16(w: int8x16_t, x: int8x16_t) -> i32 {
    let p_lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    let p_hi = vmull_high_s8(w, x);
    let acc = vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p_lo), p_hi);
    vaddvq_s32(acc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn q5_hi_bit_at_4_neon<const S: usize>(hb: uint8x16_t, mask_10: uint8x16_t) -> uint8x16_t {
    let shifted = match S {
        0 => vshlq_n_u8::<4>(hb),
        1 => vshlq_n_u8::<3>(hb),
        2 => vshlq_n_u8::<2>(hb),
        3 => vshlq_n_u8::<1>(hb),
        4 => hb,
        5 => vshrq_n_u8::<1>(hb),
        6 => vshrq_n_u8::<2>(hb),
        7 => vshrq_n_u8::<3>(hb),
        _ => unreachable!(),
    };
    vandq_u8(shifted, mask_10)
}
