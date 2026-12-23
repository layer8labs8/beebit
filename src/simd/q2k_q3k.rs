//! `Q2_K` and `Q3_K` kernels.

use super::*;

/// 2-bit low part of value `e` (`0..32`) of 32-value chunk `c` (`0..8`) of a `Q3_K`/`Q2_K` row.
#[inline(always)]
pub(super) fn kq_chunk_q(qs: &[u8; 64], c: usize, e: usize) -> i32 {
    let (n, j) = (c / 4, c % 4);
    ((qs[n * 32 + e] >> (2 * j)) & 3) as i32
}

/// On x86 the `Q2_K` and `Q3_K` tiles are rearranged so that the values of one 16-value sub-block stay in
/// one 32-bit lane: value `4j + b` of sub-block `s` is bit pair `j` of byte
/// `32 (s / 8) + 16 (s % 2) + 4 (s % 8 / 2) + b`, and the scales are stored even sub-blocks first. So a lane
/// sums 16 products before its one multiplication by the scale. The `Q3_K` high bit is bit
/// `4 (s / 8) + j` of byte `16 (s % 2) + 4 (s % 8 / 2) + b`. ARM keeps the file's order.
const KQ_BY_LANE: bool = cfg!(target_arch = "x86_64");

/// Moves the bit pairs of a row to their lanes: a 4 x 4 transpose in every 16 bytes, byte `4j + b`,
/// pair `c` goes to byte `4c + b`, pair `j`.
fn kq_pairs_by_lane(qs: &[u8], out: &mut [u8; 64]) {
    for (src, dst) in qs.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
        let mut o = [0u32; 4];
        for (j, w) in src.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            for (c, o) in o.iter_mut().enumerate() {
                *o |= ((w >> (2 * c)) & 0x0303_0303) << (2 * j);
            }
        }
        for (d, o) in dst.chunks_exact_mut(4).zip(o) {
            d.copy_from_slice(&o.to_le_bytes());
        }
    }
}

/// Copies the high bits, values and scales of one GGUF `Q3_K` block into row `r` of `tile`.
pub(super) fn q3k_pack_row(blk: &[u8], tile: &mut Tile4x256Q3K, r: usize) {
    let sc = crate::gguf::unpack_q3k_scales(&blk[96..108]);
    if !KQ_BY_LANE {
        tile.hm[r].copy_from_slice(&blk[..32]);
        tile.qs[r].copy_from_slice(&blk[32..96]);
        tile.sc[r] = sc;
        return;
    }
    for s in 0..16 {
        tile.sc[r][s / 2 + 8 * (s % 2)] = sc[s];
    }
    kq_pairs_by_lane(&blk[32..96], &mut tile.qs[r]);
    for (src, dst) in blk[..32].chunks_exact(16).zip(tile.hm[r].chunks_exact_mut(16)) {
        // The same transpose for single bits, in both halves of every byte.
        let mut o = [0u32; 4];
        for (j, w) in src.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            for (c, o) in o.iter_mut().enumerate() {
                *o |= ((w >> c) & 0x1111_1111) << j;
            }
        }
        for (d, o) in dst.chunks_exact_mut(4).zip(o) {
            d.copy_from_slice(&o.to_le_bytes());
        }
    }
}

/// Scale and value `e` (`0..16`) of sub-block `s` (`0..16`) of row `r`.
#[inline(always)]
fn q3k_at(tile: &Tile4x256Q3K, r: usize, s: usize, e: usize) -> (i32, i32) {
    let (sc, lo, hi) = if KQ_BY_LANE {
        let i = 16 * (s % 2) + 4 * (s % 8 / 2) + e % 4;
        let lo = tile.qs[r][32 * (s / 8) + i] >> (2 * (e / 4));
        (tile.sc[r][s / 2 + 8 * (s % 2)], (lo & 3) as i32, tile.hm[r][i] >> (4 * (s / 8) + e / 4))
    } else {
        let i = 16 * (s % 2) + e;
        (tile.sc[r][s], kq_chunk_q(&tile.qs[r], s / 2, i), tile.hm[r][i] >> (s / 2))
    };
    (sc as i32, lo + 4 * (hi & 1) as i32 - 4)
}

/// Copies the scales and values of one GGUF `Q2_K` block into row `r` of `tile`.
pub(super) fn q2k_pack_row(blk: &[u8], tile: &mut Tile4x256Q2K, r: usize) {
    let (sc, qs) = blk[..80].split_at(16);
    if !KQ_BY_LANE {
        tile.sc[r].copy_from_slice(sc);
        tile.qs[r].copy_from_slice(qs);
        return;
    }
    for s in 0..16 {
        tile.sc[r][s / 2 + 8 * (s % 2)] = sc[s];
    }
    kq_pairs_by_lane(qs, &mut tile.qs[r]);
}

/// Scale byte and value `e` (`0..16`) of sub-block `s` (`0..16`) of row `r`.
#[inline(always)]
fn q2k_at(tile: &Tile4x256Q2K, r: usize, s: usize, e: usize) -> (u8, i32) {
    if KQ_BY_LANE {
        let byte = tile.qs[r][32 * (s / 8) + 16 * (s % 2) + 4 * (s % 8 / 2) + e % 4];
        (tile.sc[r][s / 2 + 8 * (s % 2)], ((byte >> (2 * (e / 4))) & 3) as i32)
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

/// i16 vector holding sub-block scale `lo` in the low 128 bits and `hi` in the high 128 bits.
/// The 16 sub-block scales of a row as two vectors of i32 lanes `(s, s)` (two i16 each):
/// `.0` holds `s0..s7`, `.1` holds `s8..s15`. [`kq_scale_for_chunk`] then picks chunk `c`'s pair.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn kq_scales_dup(sc16: __m128i) -> (__m256i, __m256i) {
    let (a, b) = (_mm256_cvtepu8_epi32(sc16), _mm256_cvtepu8_epi32(_mm_srli_si128(sc16, 8)));
    (_mm256_or_si256(a, _mm256_slli_epi32(a, 16)), _mm256_or_si256(b, _mm256_slli_epi32(b, 16)))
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

/// Activations of one block in the lane order of the x86 `Q2_K` and `Q3_K` tiles.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct KqActs {
    /// `[elements 4j .. 4j + 4 of every sub-block][blocks 0..128, 128..256]`.
    x: [[i8; 64]; 4],
    /// 4 x the sums of `x` over `j` and pairs of neighbours, and -4 x the sums of whole lanes.
    x4: [i16; 32],
    neg4: [i32; 16],
    /// Sums of the 16-value sub-blocks in the order of the scales.
    sums: [i16; 16],
    d: f32,
}

#[cfg(target_arch = "x86_64")]
impl KqActs {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn half(&self, h: usize) -> [__m256i; 4] {
        [
            _mm256_load_si256((self.x[0].as_ptr() as *const __m256i).add(h)),
            _mm256_load_si256((self.x[1].as_ptr() as *const __m256i).add(h)),
            _mm256_load_si256((self.x[2].as_ptr() as *const __m256i).add(h)),
            _mm256_load_si256((self.x[3].as_ptr() as *const __m256i).add(h)),
        ]
    }
}

/// Tokens that share one unpacked tile.
#[cfg(target_arch = "x86_64")]
const KQ_TOKENS: usize = 16;

/// Rearranges `a` into `[half][j]` vectors and returns them with the sums of neighbour pairs over `j`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kq_acts_avx2(a: &Q8KBlock) -> ([[__m256i; 4]; 2], [__m256i; 2]) {
    let mut x = [[_mm256_setzero_si256(); 4]; 2];
    let mut pairs = [_mm256_setzero_si256(); 2];
    let ones8 = _mm256_set1_epi8(1);
    for h in 0..2 {
        let p = a.qs.as_ptr().add(128 * h) as *const __m256i;
        let (a0, a1) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
        let (a2, a3) = (_mm256_loadu_si256(p.add(2)), _mm256_loadu_si256(p.add(3)));
        let (l0, l1) = (_mm256_unpacklo_epi32(a0, a1), _mm256_unpacklo_epi32(a2, a3));
        let (h0, h1) = (_mm256_unpackhi_epi32(a0, a1), _mm256_unpackhi_epi32(a2, a3));
        x[h][0] = _mm256_unpacklo_epi64(l0, l1);
        x[h][1] = _mm256_unpackhi_epi64(l0, l1);
        x[h][2] = _mm256_unpacklo_epi64(h0, h1);
        x[h][3] = _mm256_unpackhi_epi64(h0, h1);
        let s01 = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, x[h][0]), _mm256_maddubs_epi16(ones8, x[h][1]));
        let s23 = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, x[h][2]), _mm256_maddubs_epi16(ones8, x[h][3]));
        pairs[h] = _mm256_add_epi16(s01, s23);
    }
    (x, pairs)
}

/// Sub-block sums in the order of the scales.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kq_sums_avx2(pairs: &[__m256i; 2]) -> __m256i {
    let one = _mm256_set1_epi16(1);
    // At most 16 * 127, so the pack does not saturate.
    _mm256_packs_epi32(_mm256_madd_epi16(pairs[0], one), _mm256_madd_epi16(pairs[1], one))
}

/// Minimums of one row as i16, in the order of the sub-block sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2k_mins(sc: &[u8; 16]) -> __m256i {
    let sc = _mm_loadu_si128(sc.as_ptr() as *const __m128i);
    _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(sc), _mm_set1_epi8(0x0F)))
}

/// Scales of one row for both halves; every 32-bit lane holds its sub-block's scale twice as i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q2k_scales_avx2(sc: &[u8; 16]) -> [__m256i; 2] {
    let sc = _mm256_broadcastsi128_si256(_mm_loadu_si128(sc.as_ptr() as *const __m128i));
    let sc = _mm256_and_si256(sc, _mm256_set1_epi8(0x0F));
    let idx = _mm256_setr_epi8(
        0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1, 8, -1, 8, -1, 9, -1, 9, -1, 10, -1, 10, -1, 11, -1, 11, -1,
    );
    let four = _mm256_set1_epi16(4);
    [_mm256_shuffle_epi8(sc, idx), _mm256_shuffle_epi8(sc, _mm256_add_epi8(idx, four))]
}

/// The four 2-bit values of every byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kq_split_avx2(raw: __m256i) -> [__m256i; 4] {
    let m3 = _mm256_set1_epi8(3);
    [
        _mm256_and_si256(raw, m3),
        _mm256_and_si256(_mm256_srli_epi16::<2>(raw), m3),
        _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m3),
        _mm256_and_si256(_mm256_srli_epi16::<6>(raw), m3),
    ]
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

/// Fetches the tile after `t` while this one is computed.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_next_tile<T>(t: *const T) {
    let next = t.wrapping_add(1) as *const i8;
    for o in (0..std::mem::size_of::<T>()).step_by(64) {
        _mm_prefetch(next.wrapping_add(o), _MM_HINT_T0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q2k_avx2(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, pairs) = kq_acts_avx2(a);
        let sums = kq_sums_avx2(&pairs);
        let mut isum = [_mm256_setzero_si256(); 4];
        let mut msum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let raw = tile.qs[r].as_ptr() as *const __m256i;
            let scale = q2k_scales_avx2(&tile.sc[r]);
            let lo = q2k_dot_avx2(&kq_split_avx2(_mm256_loadu_si256(raw)), &x[0], scale[0]);
            let hi = q2k_dot_avx2(&kq_split_avx2(_mm256_loadu_si256(raw.add(1))), &x[1], scale[1]);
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

/// Runs `$tile(tile, d4, dm4, acts, out)` for every tile and every group of up to [`KQ_TOKENS`] tokens;
/// the activations of a group are rearranged once per block. Blocks are added in decode order.
#[cfg(target_arch = "x86_64")]
macro_rules! kq_batch {
    ($tiles:ident, $bpr:ident, $b_cnt:ident, $acts:ident, $out:ident, |$t:ident, $x:ident, $o:ident| $body:block) => {
        let n_rg = $tiles.len() / $bpr;
        $out[..n_rg * $b_cnt].fill([0.0; 4]);
        let mut x = [KqActs { x: [[0; 64]; 4], x4: [0; 32], neg4: [0; 16], sums: [0; 16], d: 0.0 }; KQ_TOKENS];
        for first in (0..$b_cnt).step_by(KQ_TOKENS) {
            let n = KQ_TOKENS.min($b_cnt - first);
            for b in 0..$bpr {
                for (a, x) in $acts[b * $b_cnt + first..][..n].iter().zip(x.iter_mut()) {
                    let (v, pairs) = kq_acts_avx2(a);
                    for j in 0..4 {
                        let p = x.x[j].as_mut_ptr() as *mut __m256i;
                        _mm256_store_si256(p, v[0][j]);
                        _mm256_store_si256(p.add(1), v[1][j]);
                    }
                    for h in 0..2 {
                        let x4 = _mm256_slli_epi16::<2>(pairs[h]);
                        _mm256_store_si256((x.x4.as_mut_ptr() as *mut __m256i).add(h), x4);
                        let neg4 = _mm256_madd_epi16(x4, _mm256_set1_epi16(-1));
                        _mm256_store_si256((x.neg4.as_mut_ptr() as *mut __m256i).add(h), neg4);
                    }
                    _mm256_store_si256(x.sums.as_mut_ptr() as *mut __m256i, kq_sums_avx2(&pairs));
                    x.d = a.d;
                }
                for j in 0..n_rg {
                    let $t = &$tiles[j * $bpr + b];
                    let $o = &mut $out[j * $b_cnt + first..][..n];
                    let $x = &x[..n];
                    $body
                }
            }
        }
    };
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
    kq_batch!(tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut q, mut scale, mut mins) = ([[[z; 4]; 2]; 4], [[z; 2]; 4], [z; 4]);
        for r in 0..4 {
            let raw = tile.qs[r].as_ptr() as *const __m256i;
            q[r] = [kq_split_avx2(_mm256_loadu_si256(raw)), kq_split_avx2(_mm256_loadu_si256(raw.add(1)))];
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

/// Sums of all lanes of four vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn hsum4_epi32_avx512(v: &[__m512i; 4]) -> __m128i {
    let a = _mm512_add_epi32(_mm512_unpacklo_epi32(v[0], v[1]), _mm512_unpackhi_epi32(v[0], v[1]));
    let b = _mm512_add_epi32(_mm512_unpacklo_epi32(v[2], v[3]), _mm512_unpackhi_epi32(v[2], v[3]));
    let s = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    let s = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s));
    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

/// Shuffle that puts the scale of every lane's sub-block into byte 0 of the lane and clears the rest.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn kq_lane_index_vnni() -> __m512i {
    let first = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1));
    // 128-bit parts: sub-blocks 0 2 4 6, 1 3 5 7, 8 10 12 14, 9 11 13 15.
    _mm512_add_epi32(first, _mm512_setr_epi32(0, 0, 0, 0, 8, 8, 8, 8, 4, 4, 4, 4, 12, 12, 12, 12))
}

/// Rearranges `a` into one vector per `j` and returns them with the sums of the lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn kq_acts_vnni(a: &Q8KBlock) -> ([__m512i; 4], __m512i) {
    let p = a.qs.as_ptr();
    let v = |c: usize| {
        let lo = _mm256_loadu_si256(p.add(32 * c) as *const __m256i);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), _mm256_loadu_si256(p.add(32 * c + 128) as *const __m256i))
    };
    let (a0, a1, a2, a3) = (v(0), v(1), v(2), v(3));
    let (l0, l1) = (_mm512_unpacklo_epi32(a0, a1), _mm512_unpacklo_epi32(a2, a3));
    let (h0, h1) = (_mm512_unpackhi_epi32(a0, a1), _mm512_unpackhi_epi32(a2, a3));
    let x = [
        _mm512_unpacklo_epi64(l0, l1),
        _mm512_unpackhi_epi64(l0, l1),
        _mm512_unpacklo_epi64(h0, h1),
        _mm512_unpackhi_epi64(h0, h1),
    ];
    let mut sums = _mm512_setzero_si512();
    for x in x {
        sums = _mm512_dpbusd_epi32(sums, _mm512_set1_epi8(1), x);
    }
    (x, sums)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q2k_vnni(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
    let z = _mm512_setzero_si512();
    let m3 = _mm512_set1_epi8(3);
    let m0f = _mm512_set1_epi8(0x0F);
    let idx = kq_lane_index_vnni();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, sums) = kq_acts_vnni(a);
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
    kq_batch!(tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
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

/// `q + 4` (`0..8`) of half `h` of a `Q3_K` row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q3k_split_avx2(tile: &Tile4x256Q3K, r: usize, h: usize) -> [__m256i; 4] {
    let lo = kq_split_avx2(_mm256_loadu_si256((tile.qs[r].as_ptr() as *const __m256i).add(h)));
    let hm = _mm256_loadu_si256(tile.hm[r].as_ptr() as *const __m256i);
    let hm = if h == 0 { hm } else { _mm256_srli_epi16::<4>(hm) };
    let m4 = _mm256_set1_epi8(4);
    [
        _mm256_or_si256(lo[0], _mm256_and_si256(_mm256_slli_epi16::<2>(hm), m4)),
        _mm256_or_si256(lo[1], _mm256_and_si256(_mm256_slli_epi16::<1>(hm), m4)),
        _mm256_or_si256(lo[2], _mm256_and_si256(hm, m4)),
        _mm256_or_si256(lo[3], _mm256_and_si256(_mm256_srli_epi16::<1>(hm), m4)),
    ]
}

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
        let (x, pairs) = kq_acts_avx2(a);
        let x4 = [_mm256_slli_epi16::<2>(pairs[0]), _mm256_slli_epi16::<2>(pairs[1])];
        let mut isum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let scale = q3k_scales_avx2(&tile.sc[r]);
            let lo = q3k_dot_avx2(&q3k_split_avx2(tile, r, 0), &x[0], x4[0], scale[0]);
            let hi = q3k_dot_avx2(&q3k_split_avx2(tile, r, 1), &x[1], x4[1], scale[1]);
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
    kq_batch!(tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut q, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            q[r] = [q3k_split_avx2(tile, r, 0), q3k_split_avx2(tile, r, 1)];
            scale[r] = q3k_scales_avx2(&tile.sc[r]);
        }
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                let x4 = _mm256_load_si256((a.x4.as_ptr() as *const __m256i).add(h));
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
    let raw = _mm512_loadu_si512(tile.qs[r].as_ptr() as *const __m512i);
    let hm = _mm256_loadu_si256(tile.hm[r].as_ptr() as *const __m256i);
    let hm = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(hm), _mm256_srli_epi16::<4>(hm));
    let (m3, m4) = (_mm512_set1_epi8(3), _mm512_set1_epi8(4));
    // (a & 3) | (b & 4), with both masks in one step.
    let or4 = |a: __m512i, b: __m512i| _mm512_ternarylogic_epi32::<0xF8>(_mm512_and_si512(a, m3), b, m4);
    let q = [
        or4(raw, _mm512_slli_epi16::<2>(hm)),
        or4(_mm512_srli_epi16::<2>(raw), _mm512_slli_epi16::<1>(hm)),
        or4(_mm512_srli_epi16::<4>(raw), hm),
        or4(_mm512_srli_epi16::<6>(raw), _mm512_srli_epi16::<1>(hm)),
    ];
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
    let idx = kq_lane_index_vnni();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, sums) = kq_acts_vnni(a);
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
    let (z, idx) = (_mm512_setzero_si512(), kq_lane_index_vnni());
    kq_batch!(tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let mut rows = [([z; 4], z); 4];
        for r in 0..4 {
            rows[r] = q3k_row_vnni(tile, r, idx);
        }
        for (a, o) in acts.iter().zip(out) {
            let v = |j: usize| _mm512_load_si512(a.x[j].as_ptr() as *const __m512i);
            let x = [v(0), v(1), v(2), v(3)];
            let neg4 = _mm512_load_si512(a.neg4.as_ptr() as *const __m512i);
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = q3k_dot_vnni(&rows[r].0, &x, neg4, rows[r].1);
            }
            let v = q3k_value4(tile, a.d, hsum4_epi32_avx512(&isum));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}
