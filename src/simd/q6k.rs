//! `Q6_K` kernels.

use super::*;

// ------------------------------------------------------------------------------------------
// Native Q6_K kernels (`Tile4x256Q6`): w = d * sc * (q - 32), q in 0..64.
// On x86 the weights are in the lane order of `lanes`. (q - 32) * x is computed as q * x - 32 * x; the
// second term is shared by all rows. A sum of 8 products may wrap in i16, less its offset it is at most
// 8 * 32 * 127 and fits.
// ------------------------------------------------------------------------------------------

/// Scalar reference for [`gemv_tile4_q6`].
pub fn gemv_tile4_q6_scalar(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act) {
        if a.d == 0.0 {
            continue;
        }
        for (r, o) in out.iter_mut().enumerate() {
            let mut isum = 0i32;
            for sb in 0..16 {
                let s: i32 = (0..16).map(|e| (tile.q(sb, r, e) as i32 - 32) * a.qs[sb * 16 + e] as i32).sum();
                isum += s * tile.scale(sb, r) as i32;
            }
            *o += f16_to_f32(tile.d_f16[r]) * a.d * isum as f32;
        }
    }
    out
}

/// 4 dot products `W[4 rows, :] * x` over one row group of `Tile4x256Q6`.
#[inline]
pub fn gemv_tile4_q6(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q6_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q6_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return gemv_q8k_arm(tiles, act);
        }
    }
    gemv_tile4_q6_scalar(tiles, act)
}

/// The values of half `h` of row `r` by lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_values_avx2(tile: &Tile4x256Q6, r: usize, h: usize) -> [__m256i; 4] {
    let (m0f, m30) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x30));
    let (lo, hi) = (tile.ql[r].as_ptr() as *const __m256i, tile.qh.as_ptr() as *const __m256i);
    let (a, b) = (_mm256_loadu_si256(lo.add(h)), _mm256_loadu_si256(lo.add(2 + h)));
    let c = _mm256_loadu_si256(hi.add(2 * r + h));
    let f = |lo: __m256i, hi: __m256i| _mm256_or_si256(_mm256_and_si256(lo, m0f), _mm256_and_si256(hi, m30));
    [
        f(a, _mm256_slli_epi16::<4>(c)),
        f(_mm256_srli_epi16::<4>(a), _mm256_slli_epi16::<2>(c)),
        f(b, c),
        f(_mm256_srli_epi16::<4>(b), _mm256_srli_epi16::<2>(c)),
    ]
}

/// The scales of half `h` of row `r`; every 32-bit lane holds its sub-block's scale twice as i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_scales_avx2(tile: &Tile4x256Q6, r: usize, h: usize) -> __m256i {
    let sc = _mm256_loadu_si256((tile.sc.as_ptr() as *const __m256i).add(h));
    // Byte `r` of each lane to the top of both of its i16.
    let lanes = _mm256_setr_epi32(0, 0x0404_0404, 0x0808_0808, 0x0C0C_0C0C, 0, 0x0404_0404, 0x0808_0808, 0x0C0C_0C0C);
    let idx = _mm256_add_epi8(lanes, _mm256_set1_epi8(r as i8));
    _mm256_srai_epi16::<8>(_mm256_shuffle_epi8(sc, idx))
}

/// Scaled sums of one half row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_dot_avx2(q: &[__m256i; 4], x: &[__m256i; 4], off: __m256i, scale: __m256i) -> __m256i {
    let a = _mm256_add_epi16(_mm256_maddubs_epi16(q[0], x[0]), _mm256_maddubs_epi16(q[1], x[1]));
    let b = _mm256_add_epi16(_mm256_maddubs_epi16(q[2], x[2]), _mm256_maddubs_epi16(q[3], x[3]));
    _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(a, b), off), scale)
}

/// `acc + (d * a) * isum` of the four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q6_add4(tile: &Tile4x256Q6, ad: f32, isum: __m128i, acc: __m128) -> __m128 {
    let d4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
    _mm_fmadd_ps(_mm_mul_ps(d4, _mm_set1_ps(ad)), _mm_cvtepi32_ps(isum), acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q6_avx2(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, pairs) = lane_acts_avx2(a);
        let off = |h: usize| _mm256_slli_epi16::<5>(_mm256_add_epi16(pairs[h][0], pairs[h][1]));
        let off = [off(0), off(1)];
        let mut isum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let lo = q6_dot_avx2(&q6_values_avx2(tile, r, 0), &x[0], off[0], q6_scales_avx2(tile, r, 0));
            let hi = q6_dot_avx2(&q6_values_avx2(tile, r, 1), &x[1], off[1], q6_scales_avx2(tile, r, 1));
            isum[r] = _mm256_add_epi32(lo, hi);
        }
        acc = q6_add4(tile, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]), acc);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// The values of one row by lanes, and its scales as i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q6_row_vnni(tile: &Tile4x256Q6, r: usize) -> ([__m512i; 4], __m512i) {
    let (m0f, m30) = (_mm512_set1_epi8(0x0F), _mm512_set1_epi8(0x30));
    let lo = tile.ql[r].as_ptr() as *const __m512i;
    let (a, b) = (_mm512_loadu_si512(lo), _mm512_loadu_si512(lo.add(1)));
    let c = _mm512_loadu_si512((tile.qh.as_ptr() as *const __m512i).add(r));
    // (lo & 0x0F) | (hi & 0x30)
    let f = |lo: __m512i, hi: __m512i| _mm512_ternarylogic_epi32::<0xF8>(_mm512_and_si512(lo, m0f), hi, m30);
    let q = [
        f(a, _mm512_slli_epi16::<4>(c)),
        f(_mm512_srli_epi16::<4>(a), _mm512_slli_epi16::<2>(c)),
        f(b, c),
        f(_mm512_srli_epi16::<4>(b), _mm512_srli_epi16::<2>(c)),
    ];
    let sc = _mm512_loadu_si512(tile.sc.as_ptr() as *const __m512i);
    let top = _mm512_sll_epi32(sc, _mm_cvtsi32_si128(24 - 8 * r as i32));
    (q, _mm512_srai_epi32::<24>(top))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q6_vnni(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, sums) = lane_acts_vnni(a);
        let neg = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32::<5>(sums));
        let mut isum = [neg; 4];
        for r in 0..4 {
            let (q, scale) = q6_row_vnni(tile, r);
            isum[r] = lane_dot_vnni(&q, &x, neg, scale);
        }
        acc = q6_add4(tile, a.d, hsum4_epi32_avx512(&isum), acc);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// As [`gemm_tile4_q6_batch_flat`], with the activations of every token in a slice of their own.
pub fn gemm_tile4_q6_batch_multi(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let flat: Vec<Q8KBlock> = (0..bpr).flat_map(|b| batch_acts.iter().map(move |a| a[b])).collect();
    gemm_tile4_q6_batch_flat(tiles, bpr, batch_acts.len(), &flat, out_batch);
}

/// Block-major batched GEMM (`acts_flat[b * b_cnt + bi]`, `out_batch[j * b_cnt + bi]`): each tile is unpacked
/// once for all tokens. Same integer sums and float order as [`gemv_tile4_q6`], so every token gets the
/// decode bits.
pub fn gemm_tile4_q6_batch_flat(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        let n_rg = tiles.len() / bpr;
        assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt && acts_flat.len() >= bpr * b_cnt);
        if has_avx512_vnni() {
            return unsafe { gemm_tile4_q6_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
        }
        return unsafe { gemm_tile4_q6_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q6);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q6_batch_flat_avx2(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm256_setzero_si256();
    lane_batch!(32, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut q, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            q[r] = [q6_values_avx2(tile, r, 0), q6_values_avx2(tile, r, 1)];
            scale[r] = [q6_scales_avx2(tile, r, 0), q6_scales_avx2(tile, r, 1)];
        }
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                let off = _mm256_load_si256((a.off4.as_ptr() as *const __m256i).add(h));
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], q6_dot_avx2(&q[r][h], &x, off, scale[r][h]));
                }
            }
            let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
            _mm_storeu_ps(o.as_mut_ptr(), q6_add4(tile, a.d, i4, _mm_loadu_ps(o.as_ptr())));
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q6_batch_flat_vnni(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm512_setzero_si512();
    lane_batch!(32, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let mut rows = [([z; 4], z); 4];
        for r in 0..4 {
            rows[r] = q6_row_vnni(tile, r);
        }
        for (a, o) in acts.iter().zip(out) {
            let (x, neg) = (a.both(), _mm512_load_si512(a.neg.as_ptr() as *const __m512i));
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = lane_dot_vnni(&rows[r].0, &x, neg, rows[r].1);
            }
            let i4 = hsum4_epi32_avx512(&isum);
            _mm_storeu_ps(o.as_mut_ptr(), q6_add4(tile, a.d, i4, _mm_loadu_ps(o.as_ptr())));
        }
    });
}

/// Packs one GGUF block into row `r` of `tile`.
pub(super) fn q6k_pack_row(blk: &[u8], tile: &mut Tile4x256Q6, r: usize) {
    let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
    tile.d_f16[r] = u16::from_le_bytes([blk[208], blk[209]]);
    for (s, &v) in sc.iter().enumerate() {
        tile.sc[Tile4x256Q6::scale_place(s)][r] = v as i8;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 checked, the lengths are those of the slices above.
        return unsafe { q6k_pack_row_avx2(ql, qh, tile, r) };
    }
    let mut q = [0u8; 256];
    for half in 0..2 {
        let (qlp, qhp) = (&ql[half * 64..], &qh[half * 32..]);
        for l in 0..32 {
            let base = half * 128 + l;
            q[base] = (qlp[l] & 0x0F) | ((qhp[l] & 0x03) << 4);
            q[base + 32] = (qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 0x03) << 4);
            q[base + 64] = (qlp[l] >> 4) | (((qhp[l] >> 4) & 0x03) << 4);
            q[base + 96] = (qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 0x03) << 4);
        }
    }
    for (i, q) in q.iter().enumerate() {
        let ([a, b, j, lo], [c, d, hi]) = Tile4x256Q6::place(i / 16, r, i % 16);
        tile.ql[a][b][j] = tile.ql[a][b][j] & !(0x0F << lo) | (q & 0x0F) << lo;
        tile.qh[c][d][j] = tile.qh[c][d][j] & !(0x03 << hi) | (q >> 4) << hi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q6k_pack_row_avx2(ql: &[u8], qh: &[u8], tile: &mut Tile4x256Q6, r: usize) {
    assert!(ql.len() == 128 && qh.len() == 64);
    let (m0f, m3) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(3));
    let (lo, hi) = (tile.ql[r].as_mut_ptr() as *mut __m256i, tile.qh.as_mut_ptr() as *mut __m256i);
    for h in 0..2 {
        let p = ql.as_ptr().add(64 * h) as *const __m256i;
        let (a, b) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
        let c = _mm256_loadu_si256(qh.as_ptr().add(32 * h) as *const __m256i);
        let up = |v: __m256i| _mm256_and_si256(_mm256_srli_epi16::<4>(v), m0f);
        // The low bits of the four chunks of this half, and their high bits.
        let l = transpose4_avx2([_mm256_and_si256(a, m0f), _mm256_and_si256(b, m0f), up(a), up(b)]);
        let t = transpose4_avx2([
            _mm256_and_si256(c, m3),
            _mm256_and_si256(_mm256_srli_epi16::<2>(c), m3),
            _mm256_and_si256(_mm256_srli_epi16::<4>(c), m3),
            _mm256_and_si256(_mm256_srli_epi16::<6>(c), m3),
        ]);
        let or = |a, b| _mm256_or_si256(a, b);
        _mm256_storeu_si256(lo.add(h), or(l[0], _mm256_slli_epi16::<4>(l[1])));
        _mm256_storeu_si256(lo.add(2 + h), or(l[2], _mm256_slli_epi16::<4>(l[3])));
        let t = or(or(t[0], _mm256_slli_epi16::<2>(t[1])), or(_mm256_slli_epi16::<4>(t[2]), _mm256_slli_epi16::<6>(t[3])));
        _mm256_storeu_si256(hi.add(2 * r + h), t);
    }
}
