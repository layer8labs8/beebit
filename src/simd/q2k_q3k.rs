//! `Q2_K` and `Q3_K` kernels.

use super::*;

/// 2-bit low part of value `e` (`0..32`) of 32-value chunk `c` (`0..8`) of a `Q3_K`/`Q2_K` row.
#[inline(always)]
pub(super) fn kq_chunk_q(qs: &[u8; 64], c: usize, e: usize) -> i32 {
    let (n, j) = (c / 4, c % 4);
    ((qs[n * 32 + e] >> (2 * j)) & 3) as i32
}

/// Scalar reference for [`gemv_tile4_q3k`] (same integer math, same float order).
pub fn gemv_tile4_q3k_scalar(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for r in 0..4 {
            let mut isum = 0i32;
            for c in 0..8 {
                for h in 0..2 {
                    let mut dot = 0i32;
                    for l in 0..16 {
                        let e = h * 16 + l;
                        let hi = ((tile.hm[r][e] >> c) & 1) as i32;
                        let q = kq_chunk_q(&tile.qs[r], c, e) | (hi << 2);
                        dot += (q - 4) * a.qs[c * 32 + e] as i32;
                    }
                    isum += tile.sc[r][c * 2 + h] as i32 * dot;
                }
            }
            sum[r] += (f16_to_f32(tile.d_f16[r]) * a.d) * isum as f32;
        }
    }
    sum
}

/// Scalar reference for [`gemv_tile4_q2k`] (same integer math, same float order).
pub fn gemv_tile4_q2k_scalar(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for r in 0..4 {
            let (mut isum, mut msum) = (0i32, 0i32);
            for c in 0..8 {
                for h in 0..2 {
                    let (mut dot, mut bs) = (0i32, 0i32);
                    for l in 0..16 {
                        let e = h * 16 + l;
                        let x = a.qs[c * 32 + e] as i32;
                        dot += kq_chunk_q(&tile.qs[r], c, e) * x;
                        bs += x;
                    }
                    let s = tile.sc[r][c * 2 + h];
                    isum += (s & 0x0F) as i32 * dot;
                    msum += (s >> 4) as i32 * bs;
                }
            }
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let m = f16_to_f32(tile.dmin_f16[r]) * a.d;
            sum[r] += d * isum as f32 - m * msum as f32;
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8k` over native `Tile4x256Q3K`.
#[inline(always)]
pub fn gemv_tile4_q3k(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q3k_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_q3k_scalar(tiles, act)
}

/// 4 dot products `W[4 rows, :] * x_q8k` over native `Tile4x256Q2K`.
#[inline(always)]
pub fn gemv_tile4_q2k(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q2k_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_q2k_scalar(tiles, act)
}

/// i16 vector holding sub-block scale `lo` in the low 128 bits and `hi` in the high 128 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn scale_pair_epi16(lo: i16, hi: i16) -> __m256i {
    _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(lo))
}

/// The 16 sub-block scales of a row as two vectors of i32 lanes `(s, s)` (two i16 each):
/// `.0` holds `s0..s7`, `.1` holds `s8..s15`. [`kq_scale_for_chunk`] then picks chunk `c`'s pair.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn kq_scales_dup(sc16: __m128i, signed: bool) -> (__m256i, __m256i) {
    let (a, b) = if signed {
        (_mm256_cvtepi8_epi32(sc16), _mm256_cvtepi8_epi32(_mm_srli_si128(sc16, 8)))
    } else {
        (_mm256_cvtepu8_epi32(sc16), _mm256_cvtepu8_epi32(_mm_srli_si128(sc16, 8)))
    };
    let lo = _mm256_set1_epi32(0xFFFF);
    (
        _mm256_or_si256(_mm256_and_si256(a, lo), _mm256_slli_epi32(a, 16)),
        _mm256_or_si256(_mm256_and_si256(b, lo), _mm256_slli_epi32(b, 16)),
    )
}

/// i16 scales of chunk `c` (`0..8`): sub-block `2c` in the low 128 bits, `2c + 1` in the high.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn kq_scale_for_chunk(dup: &(__m256i, __m256i), c: usize) -> __m256i {
    let k = (2 * (c % 4)) as i32;
    let idx = _mm256_setr_epi32(k, k, k, k, k + 1, k + 1, k + 1, k + 1);
    _mm256_permutevar8x32_epi32(if c < 4 { dup.0 } else { dup.1 }, idx)
}

/// Sums of each 16-value sub-block of a `Q8_K` block from the 8 per-chunk pair sums
/// (`maddubs(1, x)`), as i32 lanes `[S0 S2 S4 S6 | S1 S3 S5 S7]` and `[S8 .. S14 | S9 .. S15]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn kq_sub16_sums(xs: &[__m256i; 8]) -> (__m256i, __m256i) {
    let ones16 = _mm256_set1_epi16(1);
    let q = |c: usize| _mm256_madd_epi16(xs[c], ones16);
    let a = _mm256_hadd_epi32(_mm256_hadd_epi32(q(0), q(1)), _mm256_hadd_epi32(q(2), q(3)));
    let b = _mm256_hadd_epi32(_mm256_hadd_epi32(q(4), q(5)), _mm256_hadd_epi32(q(6), q(7)));
    (a, b)
}

/// `Q2_K` mins (`scale >> 4`) of one row in the lane order of [`kq_sub16_sums`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q2k_mins_even_odd(sc: &[u8; 16]) -> (__m256i, __m256i) {
    let raw = _mm_loadu_si128(sc.as_ptr() as *const __m128i);
    let m = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
    let m = _mm_shuffle_epi8(m, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
    (_mm256_cvtepu8_epi32(m), _mm256_cvtepu8_epi32(_mm_srli_si128(m, 8)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q3k_avx2(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
    let m3 = _mm256_set1_epi8(3);
    let m4 = _mm256_set1_epi8(4);
    let ones8 = _mm256_set1_epi8(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            for o in (0..std::mem::size_of::<Tile4x256Q3K>()).step_by(64) {
                _mm_prefetch(next_ptr.add(o), _MM_HINT_T0);
            }
        }
        let tile = &tiles[b];
        let a = &act[b];
        let mut isum = [_mm256_setzero_si256(); 4];
        let mut hm = [_mm256_setzero_si256(); 4];
        let mut dup = [(_mm256_setzero_si256(), _mm256_setzero_si256()); 4];
        for r in 0..4 {
            hm[r] = _mm256_loadu_si256(tile.hm[r].as_ptr() as *const __m256i);
            dup[r] = kq_scales_dup(_mm_loadu_si128(tile.sc[r].as_ptr() as *const __m128i), true);
        }
        for h in 0..2 {
            let mut x = [_mm256_setzero_si256(); 4];
            let mut x4 = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                x[j] = _mm256_loadu_si256(a.qs.as_ptr().add((h * 4 + j) * 32) as *const __m256i);
                // 4 * (pair sums of x): q = qu - 4, so dot(q) = dot(qu) - 4 * sum(x).
                x4[j] = _mm256_slli_epi16::<2>(_mm256_maddubs_epi16(ones8, x[j]));
            }
            for r in 0..4 {
                let raw = _mm256_loadu_si256(tile.qs[r].as_ptr().add(h * 32) as *const __m256i);
                // High bit of chunk `4h + j` moved straight to bit 2 with constant shifts.
                let hb = if h == 0 { hm[r] } else { _mm256_srli_epi16::<4>(hm[r]) };
                let f = |lo: __m256i, hi: __m256i| _mm256_or_si256(_mm256_and_si256(lo, m3), _mm256_and_si256(hi, m4));
                let qu = [
                    f(raw, _mm256_slli_epi16::<2>(hb)),
                    f(_mm256_srli_epi16::<2>(raw), _mm256_slli_epi16::<1>(hb)),
                    f(_mm256_srli_epi16::<4>(raw), hb),
                    f(_mm256_srli_epi16::<6>(raw), _mm256_srli_epi16::<1>(hb)),
                ];
                for j in 0..4 {
                    let p = _mm256_sub_epi16(_mm256_maddubs_epi16(qu[j], x[j]), x4[j]);
                    isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, kq_scale_for_chunk(&dup[r], h * 4 + j)));
                }
            }
        }
        let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
        let d = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), _mm_set1_ps(a.d));
        acc_f32 = _mm_add_ps(acc_f32, _mm_mul_ps(d, _mm_cvtepi32_ps(i4)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q2k_avx2(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    let m3 = _mm256_set1_epi8(3);
    let ones8 = _mm256_set1_epi8(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            for o in (0..std::mem::size_of::<Tile4x256Q2K>()).step_by(64) {
                _mm_prefetch(next_ptr.add(o), _MM_HINT_T0);
            }
        }
        let tile = &tiles[b];
        let a = &act[b];
        let mut isum = [_mm256_setzero_si256(); 4];
        let mut msum = [_mm256_setzero_si256(); 4];
        let mut dup = [(_mm256_setzero_si256(), _mm256_setzero_si256()); 4];
        let m0f = _mm_set1_epi8(0x0F);
        for r in 0..4 {
            let raw = _mm_loadu_si128(tile.sc[r].as_ptr() as *const __m128i);
            dup[r] = kq_scales_dup(_mm_and_si128(raw, m0f), false);
        }
        let mut xs = [_mm256_setzero_si256(); 8];
        for h in 0..2 {
            let mut x = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                x[j] = _mm256_loadu_si256(a.qs.as_ptr().add((h * 4 + j) * 32) as *const __m256i);
                xs[h * 4 + j] = _mm256_maddubs_epi16(ones8, x[j]);
            }
            for r in 0..4 {
                let raw = _mm256_loadu_si256(tile.qs[r].as_ptr().add(h * 32) as *const __m256i);
                let q = [raw, _mm256_srli_epi16::<2>(raw), _mm256_srli_epi16::<4>(raw), _mm256_srli_epi16::<6>(raw)];
                for j in 0..4 {
                    let p = _mm256_maddubs_epi16(_mm256_and_si256(q[j], m3), x[j]);
                    isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, kq_scale_for_chunk(&dup[r], h * 4 + j)));
                }
            }
        }
        // 16-value sums fit i16 (at most 16 * 128); lanes: even sub-blocks, then odd ones.
        let (sa, sb) = kq_sub16_sums(&xs);
        let sums = _mm256_packs_epi32(sa, sb);
        let order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        for r in 0..4 {
            let raw = _mm_loadu_si128(tile.sc[r].as_ptr() as *const __m128i);
            let mins = _mm_shuffle_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), order);
            msum[r] = _mm256_madd_epi16(sums, _mm256_cvtepu8_epi16(mins));
        }
        let i4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]));
        let m4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(msum[0], msum[1], msum[2], msum[3]));
        let ad = _mm_set1_ps(a.d);
        let d = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), ad);
        let m = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)), ad);
        acc_f32 = _mm_add_ps(acc_f32, _mm_sub_ps(_mm_mul_ps(d, i4), _mm_mul_ps(m, m4)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major batched GEMM over `Tile4x256Q3K`: each tile is unpacked once for all tokens.
/// Same integer sums and float order as [`gemv_tile4_q3k`], so every token gets the decode bits.
pub fn gemm_tile4_q3k_batch_flat(
    tiles: &[Tile4x256Q3K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            let n_rg = tiles.len() / bpr;
            assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
            assert!(acts_flat.len() >= bpr * b_cnt);
            unsafe { gemm_tile4_q3k_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q3k);
}

/// Block-major batched GEMM over `Tile4x256Q2K` (see [`gemm_tile4_q3k_batch_flat`]).
pub fn gemm_tile4_q2k_batch_flat(
    tiles: &[Tile4x256Q2K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            let n_rg = tiles.len() / bpr;
            assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
            assert!(acts_flat.len() >= bpr * b_cnt);
            unsafe { gemm_tile4_q2k_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q2k);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q3k_batch_flat_avx2(
    tiles: &[Tile4x256Q3K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let m3 = _mm256_set1_epi8(3);
    let m1 = _mm256_set1_epi8(1);
    let ones8 = _mm256_set1_epi8(1);
    let mut w = [[_mm256_setzero_si256(); 8]; 4];
    let mut sc = [[_mm256_setzero_si256(); 8]; 4];
    for j in 0..n_rg {
        let out = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        out.fill([0.0; 4]);
        for b in 0..bpr {
            let tile = &tiles[j * bpr + b];
            for r in 0..4 {
                let hm = _mm256_loadu_si256(tile.hm[r].as_ptr() as *const __m256i);
                for c in 0..8 {
                    let (nh, jj) = (c / 4, c % 4);
                    let raw = _mm256_loadu_si256(tile.qs[r].as_ptr().add(nh * 32) as *const __m256i);
                    let lo = _mm256_and_si256(_mm256_srl_epi16(raw, _mm_cvtsi32_si128((2 * jj) as i32)), m3);
                    let hi = _mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128(c as i32)), m1);
                    w[r][c] = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 2));
                    sc[r][c] = scale_pair_epi16(tile.sc[r][2 * c] as i16, tile.sc[r][2 * c + 1] as i16);
                }
            }
            let d4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let acts = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
            for (bi, a) in acts.iter().enumerate() {
                let mut isum = [_mm256_setzero_si256(); 4];
                for c in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                    let x4 = _mm256_slli_epi16(_mm256_maddubs_epi16(ones8, x), 2);
                    for r in 0..4 {
                        let p = _mm256_sub_epi16(_mm256_maddubs_epi16(w[r][c], x), x4);
                        isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, sc[r][c]));
                    }
                }
                let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
                let d = _mm_mul_ps(d4, _mm_set1_ps(a.d));
                let o = out.as_mut_ptr().add(bi) as *mut f32;
                _mm_storeu_ps(o, _mm_add_ps(_mm_loadu_ps(o), _mm_mul_ps(d, _mm_cvtepi32_ps(i4))));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q2k_batch_flat_avx2(
    tiles: &[Tile4x256Q2K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let m3 = _mm256_set1_epi8(3);
    let ones8 = _mm256_set1_epi8(1);
    let mut w = [[_mm256_setzero_si256(); 8]; 4];
    let mut sc = [[_mm256_setzero_si256(); 8]; 4];
    let mut mn = [(_mm256_setzero_si256(), _mm256_setzero_si256()); 4];
    for j in 0..n_rg {
        let out = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        out.fill([0.0; 4]);
        for b in 0..bpr {
            let tile = &tiles[j * bpr + b];
            for r in 0..4 {
                for c in 0..8 {
                    let (nh, jj) = (c / 4, c % 4);
                    let raw = _mm256_loadu_si256(tile.qs[r].as_ptr().add(nh * 32) as *const __m256i);
                    w[r][c] = _mm256_and_si256(_mm256_srl_epi16(raw, _mm_cvtsi32_si128((2 * jj) as i32)), m3);
                    let (s0, s1) = (tile.sc[r][2 * c], tile.sc[r][2 * c + 1]);
                    sc[r][c] = scale_pair_epi16((s0 & 0x0F) as i16, (s1 & 0x0F) as i16);
                }
                mn[r] = q2k_mins_even_odd(&tile.sc[r]);
            }
            let d4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let dm4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));
            let acts = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
            for (bi, a) in acts.iter().enumerate() {
                let mut isum = [_mm256_setzero_si256(); 4];
                let mut msum = [_mm256_setzero_si256(); 4];
                let mut xs = [_mm256_setzero_si256(); 8];
                for c in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                    xs[c] = _mm256_maddubs_epi16(ones8, x);
                    for r in 0..4 {
                        isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w[r][c], x), sc[r][c]));
                    }
                }
                let (sa, sb) = kq_sub16_sums(&xs);
                for r in 0..4 {
                    msum[r] = _mm256_add_epi32(_mm256_mullo_epi32(sa, mn[r].0), _mm256_mullo_epi32(sb, mn[r].1));
                }
                let i4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]));
                let m4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(msum[0], msum[1], msum[2], msum[3]));
                let ad = _mm_set1_ps(a.d);
                let d = _mm_mul_ps(d4, ad);
                let m = _mm_mul_ps(dm4, ad);
                let o = out.as_mut_ptr().add(bi) as *mut f32;
                _mm_storeu_ps(o, _mm_add_ps(_mm_loadu_ps(o), _mm_sub_ps(_mm_mul_ps(d, i4), _mm_mul_ps(m, m4))));
            }
        }
    }
}
