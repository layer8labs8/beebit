//! `Q2_K` and `Q3_K` kernels.

use super::*;

/// 2-bit low part of value `e` (`0..32`) of 32-value chunk `c` (`0..8`) of a `Q3_K`/`Q2_K` row.
#[inline(always)]
pub(super) fn kq_chunk_q(qs: &[u8; 64], c: usize, e: usize) -> i32 {
    let (n, j) = (c / 4, c % 4);
    ((qs[n * 32 + e] >> (2 * j)) & 3) as i32
}

/// Copies the high bits, values and scales of one GGUF `Q3_K` block into row `r` of `tile`.
pub(super) fn q3k_pack_row(blk: &[u8], tile: &mut Tile4x256Q3K, r: usize) {
    let sc = crate::gguf::unpack_q3k_scales(&blk[96..108]);
    let (hm, qs) = blk[..96].split_at(32);
    if !BY_LANE {
        tile.hm[r].copy_from_slice(hm);
        tile.qs[r].copy_from_slice(qs);
        tile.sc[r] = sc;
        return;
    }
    for s in 0..16 {
        tile.sc[r][lane_scale(s)] = sc[s];
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 checked, the lengths are checked inside.
        return unsafe { q3k_codes_by_lane_avx2(hm, qs, &mut tile.qs[r], &mut tile.hm[r]) };
    }
    let word = |v: &[u8], i: usize| u32::from_le_bytes([v[i], v[i + 1], v[i + 2], v[i + 3]]);
    let code = |s: usize, j: usize| {
        let (c, i) = (s / 2, 16 * (s % 2) + 4 * j);
        (word(qs, c / 4 * 32 + i) >> (2 * (c % 4))) & 0x0303_0303 | ((word(hm, i) >> c) & 0x0101_0101) << 2
    };
    codes3_by_lane(code, &mut tile.qs[r], &mut tile.hm[r]);
}

/// Scale and value `e` (`0..16`) of sub-block `s` (`0..16`) of row `r`.
#[inline(always)]
fn q3k_at(tile: &Tile4x256Q3K, r: usize, s: usize, e: usize) -> (i32, i32) {
    if BY_LANE {
        (tile.sc[r][lane_scale(s)] as i32, code3_at(&tile.qs[r], &tile.hm[r], s, e) as i32 - 4)
    } else {
        let i = 16 * (s % 2) + e;
        let high = (tile.hm[r][i] >> (s / 2)) & 1;
        (tile.sc[r][s] as i32, kq_chunk_q(&tile.qs[r], s / 2, i) + 4 * high as i32 - 4)
    }
}

/// Copies the scales and values of one GGUF `Q2_K` block into row `r` of `tile`.
pub(super) fn q2k_pack_row(blk: &[u8], tile: &mut Tile4x256Q2K, r: usize) {
    let (sc, qs) = blk[..80].split_at(16);
    if !BY_LANE {
        tile.sc[r].copy_from_slice(sc);
        tile.qs[r].copy_from_slice(qs);
        return;
    }
    for s in 0..16 {
        tile.sc[r][lane_scale(s)] = sc[s];
    }
    pairs_by_lane(qs, &mut tile.qs[r]);
}

/// Scale byte and value `e` (`0..16`) of sub-block `s` (`0..16`) of row `r`.
#[inline(always)]
fn q2k_at(tile: &Tile4x256Q2K, r: usize, s: usize, e: usize) -> (u8, i32) {
    if BY_LANE {
        let byte = tile.qs[r][32 * (s / 8) + lane_byte(s, e)];
        (tile.sc[r][lane_scale(s)], ((byte >> (2 * (e / 4))) & 3) as i32)
    } else {
        (tile.sc[r][s], kq_chunk_q(&tile.qs[r], s / 2, 16 * (s % 2) + e))
    }
}

/// Scalar reference for [`gemv_tile4_q3k`] (same integer math, same float order).
pub fn gemv_tile4_q3k_scalar(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for r in 0..4 {
            let mut isum = 0i32;
            for s in 0..16 {
                let dot: i32 = (0..16).map(|e| q3k_at(tile, r, s, e).1 * a.qs[s * 16 + e] as i32).sum();
                isum += q3k_at(tile, r, s, 0).0 * dot;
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
            for s in 0..16 {
                let (mut dot, mut bs) = (0i32, 0i32);
                for e in 0..16 {
                    let x = a.qs[s * 16 + e] as i32;
                    dot += q2k_at(tile, r, s, e).1 * x;
                    bs += x;
                }
                let sc = q2k_at(tile, r, s, 0).0;
                isum += (sc & 0x0F) as i32 * dot;
                msum += (sc >> 4) as i32 * bs;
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
        if has_avx512_vnni() {
            assert!(act.len() >= tiles.len());
            return unsafe { gemv_tile4_q3k_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            assert!(act.len() >= tiles.len());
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
        if has_avx512_vnni() {
            assert!(act.len() >= tiles.len());
            return unsafe { gemv_tile4_q2k_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            assert!(act.len() >= tiles.len());
            return unsafe { gemv_tile4_q2k_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_q2k_scalar(tiles, act)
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
            if has_avx512_vnni() {
                unsafe { gemm_tile4_q3k_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
            } else {
                unsafe { gemm_tile4_q3k_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            }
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
            if has_avx512_vnni() {
                unsafe { gemm_tile4_q2k_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
            } else {
                unsafe { gemm_tile4_q2k_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q2k);
}

/// Minimums of one row as i16, in the order of the sub-block sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2k_mins(sc: &[u8; 16]) -> __m256i {
    let sc = _mm_loadu_si128(sc.as_ptr() as *const __m128i);
    _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(sc), _mm_set1_epi8(0x0F)))
}

/// Scales of one row for both halves, see [`lane_scales_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2k_scales_avx2(sc: &[u8; 16]) -> [__m256i; 2] {
    let sc = _mm_loadu_si128(sc.as_ptr() as *const __m128i);
    lane_scales_avx2(_mm_and_si128(sc, _mm_set1_epi8(0x0F)))
}

/// Scaled sums of one half row: 4 products of at most `2 * 3 * 127` fit i16 before the scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2k_dot_avx2(q: &[__m256i; 4], x: &[__m256i; 4], scale: __m256i) -> __m256i {
    let p01 = _mm256_add_epi16(_mm256_maddubs_epi16(q[0], x[0]), _mm256_maddubs_epi16(q[1], x[1]));
    let p23 = _mm256_add_epi16(_mm256_maddubs_epi16(q[2], x[2]), _mm256_maddubs_epi16(q[3], x[3]));
    _mm256_madd_epi16(_mm256_add_epi16(p01, p23), scale)
}

/// `(d * a) * isum - (dmin * a) * msum` of the four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q2k_value4(d4: __m128, dm4: __m128, ad: f32, isum: __m128i, msum: __m128i) -> __m128 {
    let ad = _mm_set1_ps(ad);
    let v = _mm_mul_ps(_mm_mul_ps(d4, ad), _mm_cvtepi32_ps(isum));
    _mm_sub_ps(v, _mm_mul_ps(_mm_mul_ps(dm4, ad), _mm_cvtepi32_ps(msum)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q2k_d4(tile: &Tile4x256Q2K) -> (__m128, __m128) {
    (
        _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
        _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q2k_avx2(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, pairs) = lane_acts_avx2(a);
        let one = _mm256_set1_epi16(1);
        let lanes = |h: usize| _mm256_madd_epi16(_mm256_add_epi16(pairs[h][0], pairs[h][1]), one);
        // At most 16 * 127, so the pack does not saturate.
        let sums = _mm256_packs_epi32(lanes(0), lanes(1));
        let mut isum = [_mm256_setzero_si256(); 4];
        let mut msum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let raw = tile.qs[r].as_ptr() as *const __m256i;
            let scale = q2k_scales_avx2(&tile.sc[r]);
            let lo = q2k_dot_avx2(&split2_avx2(_mm256_loadu_si256(raw)), &x[0], scale[0]);
            let hi = q2k_dot_avx2(&split2_avx2(_mm256_loadu_si256(raw.add(1))), &x[1], scale[1]);
            isum[r] = _mm256_add_epi32(lo, hi);
            msum[r] = _mm256_madd_epi16(sums, q2k_mins(&tile.sc[r]));
        }
        let (d4, dm4) = q2k_d4(tile);
        let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
        let m4 = hsum4_epi32_avx2(msum[0], msum[1], msum[2], msum[3]);
        acc = _mm_add_ps(acc, q2k_value4(d4, dm4, a.d, i4, m4));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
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
    let z = _mm256_setzero_si256();
    lane_batch!(0, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut q, mut scale, mut mins) = ([[[z; 4]; 2]; 4], [[z; 2]; 4], [z; 4]);
        for r in 0..4 {
            let raw = tile.qs[r].as_ptr() as *const __m256i;
            q[r] = [split2_avx2(_mm256_loadu_si256(raw)), split2_avx2(_mm256_loadu_si256(raw.add(1)))];
            scale[r] = q2k_scales_avx2(&tile.sc[r]);
            mins[r] = q2k_mins(&tile.sc[r]);
        }
        let (d4, dm4) = q2k_d4(tile);
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], q2k_dot_avx2(&q[r][h], &x, scale[r][h]));
                }
            }
            let sums = _mm256_load_si256(a.sums.as_ptr() as *const __m256i);
            let m = |r: usize| _mm256_madd_epi16(sums, mins[r]);
            let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
            let m4 = hsum4_epi32_avx2(m(0), m(1), m(2), m(3));
            let v = q2k_value4(d4, dm4, a.d, i4, m4);
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

/// The four 2-bit values of every byte of a row times their scale (at most `3 * 15`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q2k_scaled_weights_vnni(tile: &Tile4x256Q2K, r: usize) -> [__m512i; 4] {
    let raw = _mm512_loadu_si512(tile.qs[r].as_ptr() as *const __m512i);
    let s = q2k_scales_avx2(&tile.sc[r]);
    let s = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s[0]), s[1]);
    let m3 = _mm512_set1_epi8(3);
    // Two bytes share a 16-bit product; the low one stays below 256, so nothing carries over.
    [
        _mm512_mullo_epi16(_mm512_and_si512(raw, m3), s),
        _mm512_mullo_epi16(_mm512_and_si512(_mm512_srli_epi16::<2>(raw), m3), s),
        _mm512_mullo_epi16(_mm512_and_si512(_mm512_srli_epi16::<4>(raw), m3), s),
        _mm512_mullo_epi16(_mm512_and_si512(_mm512_srli_epi16::<6>(raw), m3), s),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q2k_vnni(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    let z = _mm512_setzero_si512();
    let m3 = _mm512_set1_epi8(3);
    let m0f = _mm512_set1_epi8(0x0F);
    let idx = lane_index_vnni();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, sums) = lane_acts_vnni(a);
        let (mut isum, mut msum) = ([z; 4], [z; 4]);
        for r in 0..4 {
            let raw = _mm512_loadu_si512(tile.qs[r].as_ptr() as *const __m512i);
            let mut s = _mm512_dpbusd_epi32(z, _mm512_and_si512(raw, m3), x[0]);
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(_mm512_srli_epi16::<2>(raw), m3), x[1]);
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(_mm512_srli_epi16::<4>(raw), m3), x[2]);
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(_mm512_srli_epi16::<6>(raw), m3), x[3]);
            // Both factors fit i16 and the scale's upper half is 0, so `madd` multiplies the lanes.
            let sc = _mm512_broadcast_i32x4(_mm_loadu_si128(tile.sc[r].as_ptr() as *const __m128i));
            isum[r] = _mm512_madd_epi16(s, _mm512_shuffle_epi8(_mm512_and_si512(sc, m0f), idx));
            let mins = _mm512_and_si512(_mm512_srli_epi16::<4>(sc), m0f);
            msum[r] = _mm512_madd_epi16(sums, _mm512_shuffle_epi8(mins, idx));
        }
        let (d4, dm4) = q2k_d4(tile);
        acc = _mm_add_ps(acc, q2k_value4(d4, dm4, a.d, hsum4_epi32_avx512(&isum), hsum4_epi32_avx512(&msum)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q2k_batch_flat_vnni(
    tiles: &[Tile4x256Q2K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm512_setzero_si512();
    lane_batch!(0, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut w, mut mins) = ([[z; 4]; 4], [_mm256_setzero_si256(); 4]);
        for r in 0..4 {
            w[r] = q2k_scaled_weights_vnni(tile, r);
            mins[r] = q2k_mins(&tile.sc[r]);
        }
        let (d4, dm4) = q2k_d4(tile);
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for j in 0..4 {
                let x = _mm512_load_si512(a.x[j].as_ptr() as *const __m512i);
                for r in 0..4 {
                    isum[r] = _mm512_dpbusd_epi32(isum[r], w[r][j], x);
                }
            }
            let sums = _mm256_load_si256(a.sums.as_ptr() as *const __m256i);
            let m = |r: usize| _mm256_madd_epi16(sums, mins[r]);
            let m4 = hsum4_epi32_avx2(m(0), m(1), m(2), m(3));
            let v = q2k_value4(d4, dm4, a.d, hsum4_epi32_avx512(&isum), m4);
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

/// Added to the `Q3_K` values (`-4..4`) to make them unsigned; the tile stores them this way.
#[cfg(target_arch = "x86_64")]
const Q3K_OFF: i16 = 4;

/// Signed scales of one row for both halves, twice as i16 in the lane of their sub-block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q3k_scales_avx2(sc: &[i8; 16]) -> [__m256i; 2] {
    let sc = _mm256_broadcastsi128_si256(_mm_loadu_si128(sc.as_ptr() as *const __m128i));
    let idx = _mm256_setr_epi8(
        -1, 0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1, 8, -1, 8, -1, 9, -1, 9, -1, 10, -1, 10, -1, 11, -1, 11,
    );
    let hi = _mm256_add_epi8(idx, _mm256_set1_epi16(4 << 8));
    [_mm256_srai_epi16::<8>(_mm256_shuffle_epi8(sc, idx)), _mm256_srai_epi16::<8>(_mm256_shuffle_epi8(sc, hi))]
}

/// Scaled sums of one half row. The 4 products of at most `2 * 7 * 127` and `x4` fit i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q3k_dot_avx2(q: &[__m256i; 4], x: &[__m256i; 4], x4: __m256i, scale: __m256i) -> __m256i {
    let p01 = _mm256_add_epi16(_mm256_maddubs_epi16(q[0], x[0]), _mm256_maddubs_epi16(q[1], x[1]));
    let p23 = _mm256_add_epi16(_mm256_maddubs_epi16(q[2], x[2]), _mm256_maddubs_epi16(q[3], x[3]));
    _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(p01, p23), x4), scale)
}

/// `(d * a) * isum` of the four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q3k_value4(tile: &Tile4x256Q3K, ad: f32, isum: __m128i) -> __m128 {
    let d4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
    _mm_mul_ps(_mm_mul_ps(d4, _mm_set1_ps(ad)), _mm_cvtepi32_ps(isum))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q3k_avx2(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, pairs) = lane_acts_avx2(a);
        let off = |h: usize| _mm256_slli_epi16::<2>(_mm256_add_epi16(pairs[h][0], pairs[h][1]));
        let x4 = [off(0), off(1)];
        let mut isum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let scale = q3k_scales_avx2(&tile.sc[r]);
            let q = split3_avx2(&tile.qs[r], &tile.hm[r]);
            let lo = q3k_dot_avx2(&q[0], &x[0], x4[0], scale[0]);
            let hi = q3k_dot_avx2(&q[1], &x[1], x4[1], scale[1]);
            isum[r] = _mm256_add_epi32(lo, hi);
        }
        acc = _mm_add_ps(acc, q3k_value4(tile, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3])));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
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
    let z = _mm256_setzero_si256();
    lane_batch!(Q3K_OFF, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut q, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            q[r] = split3_avx2(&tile.qs[r], &tile.hm[r]);
            scale[r] = q3k_scales_avx2(&tile.sc[r]);
        }
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                let x4 = _mm256_load_si256((a.off4.as_ptr() as *const __m256i).add(h));
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], q3k_dot_avx2(&q[r][h], &x, x4, scale[r][h]));
                }
            }
            let v = q3k_value4(tile, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

/// `q + 4` of a whole `Q3_K` row and its scales as `(scale, 0)` i16 pairs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q3k_row_vnni(tile: &Tile4x256Q3K, r: usize, idx: __m512i) -> ([__m512i; 4], __m512i) {
    let q = split3_vnni(&tile.qs[r], &tile.hm[r]);
    let sc = _mm512_broadcast_i32x4(_mm_loadu_si128(tile.sc[r].as_ptr() as *const __m128i));
    // The scale goes to byte 1 of the lane, then the shift extends its sign.
    let sc = _mm512_slli_epi32::<8>(_mm512_shuffle_epi8(sc, idx));
    (q, _mm512_srai_epi16::<8>(sc))
}

/// Scaled sums of one row; `neg4` is -4 x the sums of the lanes. A lane is at most `16 * 4 * 127`, so its
/// low i16 holds the whole value.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q3k_dot_vnni(q: &[__m512i; 4], x: &[__m512i; 4], neg4: __m512i, scale: __m512i) -> __m512i {
    let mut s = _mm512_dpbusd_epi32(neg4, q[0], x[0]);
    s = _mm512_dpbusd_epi32(s, q[1], x[1]);
    s = _mm512_dpbusd_epi32(s, q[2], x[2]);
    s = _mm512_dpbusd_epi32(s, q[3], x[3]);
    _mm512_madd_epi16(s, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q3k_vnni(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
    let idx = lane_index_vnni();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, sums) = lane_acts_vnni(a);
        let neg4 = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32::<2>(sums));
        let mut isum = [neg4; 4];
        for r in 0..4 {
            let (q, scale) = q3k_row_vnni(tile, r, idx);
            isum[r] = q3k_dot_vnni(&q, &x, neg4, scale);
        }
        acc = _mm_add_ps(acc, q3k_value4(tile, a.d, hsum4_epi32_avx512(&isum)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q3k_batch_flat_vnni(
    tiles: &[Tile4x256Q3K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (z, idx) = (_mm512_setzero_si512(), lane_index_vnni());
    lane_batch!(Q3K_OFF, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let mut rows = [([z; 4], z); 4];
        for r in 0..4 {
            rows[r] = q3k_row_vnni(tile, r, idx);
        }
        for (a, o) in acts.iter().zip(out) {
            let x = a.both();
            let neg4 = _mm512_load_si512(a.neg.as_ptr() as *const __m512i);
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = q3k_dot_vnni(&rows[r].0, &x, neg4, rows[r].1);
            }
            let v = q3k_value4(tile, a.d, hsum4_epi32_avx512(&isum));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}
