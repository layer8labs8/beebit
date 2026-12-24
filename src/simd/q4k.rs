//! `Q4_K` kernels. Those of x86 are generic over [`NibbleTile`] and also run `Q5_K`.

use super::*;

/// 4 dot products `W[4 rows, :] * x_q8k`.
#[inline(always)]
pub fn gemv_tile4_q4(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_nib_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_nib_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_q4_scalar(tiles, act)
}

pub fn gemv_tile4_q4_scalar(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let dmin = f16_to_f32(tile.dmin_f16[r]) * a.d;
            let mut isum = 0i32;
            let mut bsum = 0i32;
            for s in 0..8 {
                let dot: i32 = (0..32).map(|e| tile.q(s, r, e) as i32 * a.qs[32 * s + e] as i32).sum();
                isum += dot * tile.sc[s][r] as i32;
                bsum += tile.mn[r][s] as i32 * a.bsums[s] as i32;
            }
            sum[r] += d * (isum as f32) - dmin * (bsum as f32);
        }
    }
    sum
}

/// Block-major batched GEMM (`acts_flat[b * b_cnt + bi]`, `out_batch[j * b_cnt + bi]` = row group `j`, token
/// `bi`): each tile is unpacked once for a group of tokens and gives the bits of [`gemv_tile4_q4`].
pub fn gemm_tile4_q4_batch_flat(
    tiles: &[Tile4x256Q4],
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
            return unsafe { gemm_nib_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
        }
        return unsafe { gemm_nib_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q4);
}

/// Raw slice helper for streaming mini-chunks without owning `AlignedBytes`.
#[inline]
pub fn gemv_raw_q4_bytes(raw_bytes: &[u8], blocks_per_row: usize, rg: usize, act: &[Q8KBlock]) -> [f32; 4] {
    let tile_sz = std::mem::size_of::<Tile4x256Q4>();
    let start = rg * blocks_per_row * tile_sz;
    let slice = unsafe {
        std::slice::from_raw_parts(
            raw_bytes[start..].as_ptr() as *const Tile4x256Q4,
            blocks_per_row,
        )
    };
    gemv_tile4_q4(slice, &act[..blocks_per_row])
}

/// Quantizes `f32[256]` into row `r_local` of a `Tile4x256Q4` using optimal asymmetric bounds.
pub fn quantize_f32_256_into_tile_row(src: &[f32], tile: &mut Tile4x256Q4, r_local: usize) {
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    let mut nibbles = [[0u8; 32]; 8];

    for s in 0..8 {
        let sub = &src[s * 32..s * 32 + 32];
        let mut vmin = sub[0];
        let mut vmax = sub[0];
        for &v in &sub[1..] {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        // Asymmetric `w = d_s * q - m_s` with `m_s >= 0` (`vmin <= 0` clamped)
        let m_s = (-vmin).max(0.0);
        let top = vmax + m_s;
        let d_s = if top > 0.0 { top / 15.0 } else { 0.0 };
        scales[s] = d_s;
        mins[s] = m_s;
    }

    let max_d = scales.iter().copied().fold(0.0f32, f32::max);
    let max_m = mins.iter().copied().fold(0.0f32, f32::max);
    let super_d = if max_d > 0.0 { max_d / 127.0 } else { 0.0 };
    let super_m = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };

    let d_h = f32_to_f16(super_d);
    let m_h = f32_to_f16(super_m);
    let eff_d = f16_to_f32(d_h);
    let eff_m = f16_to_f32(m_h);

    tile.d_f16[r_local] = d_h;
    tile.dmin_f16[r_local] = m_h;

    for s in 0..8 {
        let sc_u8 = if eff_d > 0.0 {
            (scales[s] / eff_d).round().clamp(0.0, 127.0) as u8
        } else {
            0
        };
        let mn_u8 = if eff_m > 0.0 {
            (mins[s] / eff_m).round().clamp(0.0, 127.0) as u8
        } else {
            0
        };
        tile.sc[s][r_local] = sc_u8;
        tile.mn[r_local][s] = mn_u8;

        let d_sub = eff_d * (sc_u8 as f32);
        let m_sub = eff_m * (mn_u8 as f32);
        let inv_d = if d_sub > 0.0 { 1.0 / d_sub } else { 0.0 };
        let sub = &src[s * 32..s * 32 + 32];
        for j in 0..32 {
            let q = ((sub[j] + m_sub) * inv_d).round().clamp(0.0, 15.0) as u8;
            nibbles[s][j] = q;
        }
    }

    tile.set_codes(r_local, &nibbles);
}

/// Evaluates `Tile4x256Q4` (e.g. `Q4_1` tensors inside a `Q4_0` model) against 32-element `Q8_0SuperBlock`.
#[inline]
pub fn gemv_tile4_q4_q8_0(tiles: &[Tile4x256Q4], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { gemv_tile4_q4_q8_0_avx2(tiles, act) };
    }
    gemv_tile4_q4_q8_0_scalar(tiles, act)
}

pub fn gemv_tile4_q4_q8_0_scalar(tiles: &[Tile4x256Q4], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let d_r = [
            f16_to_f32(tile.d_f16[0]),
            f16_to_f32(tile.d_f16[1]),
            f16_to_f32(tile.d_f16[2]),
            f16_to_f32(tile.d_f16[3]),
        ];
        let dm_r = [
            f16_to_f32(tile.dmin_f16[0]),
            f16_to_f32(tile.dmin_f16[1]),
            f16_to_f32(tile.dmin_f16[2]),
            f16_to_f32(tile.dmin_f16[3]),
        ];
        for s in 0..8 {
            if a.d[s] != 0.0 {
                for r in 0..4 {
                    let dot: i32 = (0..32).map(|e| tile.q(s, r, e) as i32 * a.qs[32 * s + e] as i32).sum();
                    let (sc, mn) = (tile.sc[s][r] as f32, tile.mn[r][s] as f32);
                    sum[r] += a.d[s] * (d_r[r] * sc * (dot as f32) - dm_r[r] * mn * a.bsums[s] as f32);
                }
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q4_q8_0_avx2(tiles: &[Tile4x256Q4], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
        let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));
        for h in 0..2 {
            // `[row][k]` = the values of sub-block `4h + k`: the lane transpose undoes itself.
            let row = |r: usize| transpose4_avx2(nib_values_avx2(tile, r, h));
            let w = [row(0), row(1), row(2), row(3)];
            for k in 0..4 {
                let s = 4 * h + k;
                if a.d[s] == 0.0 {
                    continue;
                }
                let x = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
                let p = |r: usize| _mm256_madd_epi16(_mm256_maddubs_epi16(w[r][k], x), ones16);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(p(0), p(1), p(2), p(3)));
                let sc4 = _mm_set_ps(tile.sc[s][3] as f32, tile.sc[s][2] as f32, tile.sc[s][1] as f32, tile.sc[s][0] as f32);
                let mn4 = _mm_set_ps(tile.mn[3][s] as f32, tile.mn[2][s] as f32, tile.mn[1][s] as f32, tile.mn[0][s] as f32);
                let da = _mm_set1_ps(a.d[s]);
                let bs = _mm_set1_ps(a.bsums[s] as f32);
                acc = _mm_fmadd_ps(_mm_mul_ps(_mm_mul_ps(d_base, sc4), da), dot4, acc);
                acc = _mm_fnmadd_ps(_mm_mul_ps(_mm_mul_ps(dm_base, mn4), da), bs, acc);
            }
        }
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Batched `Tile4x256Q4 x Q8_0SuperBlock` GEMM (for mixed `Q4_1` tensors in `Q4_0` models).
#[inline]
pub fn gemm_tile4_q4_q8_0_batch_flat(
    tiles: &[Tile4x256Q4],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    let mut tmp = vec![Q8_0SuperBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q4_q8_0(rt, &tmp);
        }
    }
}

/// What `Q4_K` and `Q5_K` tiles share on x86: 32 values with one scale and one minimum, low 4 bits in the
/// order of `lanes::nibble_at`.
#[cfg(target_arch = "x86_64")]
pub(super) trait NibbleTile: Copy {
    /// Low 4 bits, 128 bytes per row.
    fn qs(&self) -> &[[[u8; 32]; 4]; 4];
    /// Bit 4 of the values: bit `h + 2j` of row `r` belongs to the vector `[h][j]`.
    fn high(&self) -> Option<&[[u8; 32]; 4]>;
    /// Scales `[sub-block][row]`.
    fn sc(&self) -> &[[u8; 4]; 8];
    /// Float scales, float scales of the minimums, and the minimums `[row][sub-block]`.
    fn floats(&self) -> (&[u16; 4], &[u16; 4], &[[u8; 8]; 4]);
}

#[cfg(target_arch = "x86_64")]
macro_rules! nibble_tile {
    ($t:ty, |$s:ident| $high:expr) => {
        impl NibbleTile for $t {
            #[inline(always)]
            fn qs(&self) -> &[[[u8; 32]; 4]; 4] {
                &self.qs
            }
            #[inline(always)]
            fn high(&self) -> Option<&[[u8; 32]; 4]> {
                let $s = self;
                $high
            }
            #[inline(always)]
            fn sc(&self) -> &[[u8; 4]; 8] {
                &self.sc
            }
            #[inline(always)]
            fn floats(&self) -> (&[u16; 4], &[u16; 4], &[[u8; 8]; 4]) {
                (&self.d_f16, &self.dmin_f16, &self.mn)
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
nibble_tile!(Tile4x256Q4, |_t| None);
#[cfg(target_arch = "x86_64")]
nibble_tile!(Tile4x256Q5K, |t| Some(&t.qh));

/// Puts the low 4 bits of a GGUF `Q4_K` or `Q5_K` row (32 bytes per two sub-blocks, the first one in the low
/// nibbles) where `lanes::nibble_at` says.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn nib_pack_avx2(qs: &[u8], out: &mut [u8; 128]) {
    assert_eq!(qs.len(), 128);
    let m0f = _mm256_set1_epi8(0x0F);
    let mut v = [[_mm256_setzero_si256(); 4]; 2];
    for (h, v) in v.iter_mut().enumerate() {
        let raw = |k: usize| _mm256_loadu_si256(qs.as_ptr().add(64 * h + 32 * k) as *const __m256i);
        let (a, b) = (raw(0), raw(1));
        *v = transpose4_avx2([
            _mm256_and_si256(a, m0f),
            _mm256_and_si256(_mm256_srli_epi16::<4>(a), m0f),
            _mm256_and_si256(b, m0f),
            _mm256_and_si256(_mm256_srli_epi16::<4>(b), m0f),
        ]);
    }
    store4_avx2(&v, out);
}

/// The values of half `h` of row `r` by lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nib_values_avx2<T: NibbleTile>(tile: &T, r: usize, h: usize) -> [__m256i; 4] {
    let (m0f, m10) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x10));
    let p = (tile.qs().as_ptr() as *const u8).add(128 * r + 32 * h);
    let (a, b) = (_mm256_loadu_si256(p as *const __m256i), _mm256_loadu_si256(p.add(64) as *const __m256i));
    let low = [
        _mm256_and_si256(a, m0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(a), m0f),
        _mm256_and_si256(b, m0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b), m0f),
    ];
    let Some(qh) = tile.high() else { return low };
    let c = _mm256_loadu_si256(qh[r].as_ptr() as *const __m256i);
    let c = if h == 0 { c } else { _mm256_srli_epi16::<1>(c) };
    let f = |lo: __m256i, hi: __m256i| _mm256_or_si256(lo, _mm256_and_si256(hi, m10));
    [
        f(low[0], _mm256_slli_epi16::<4>(c)),
        f(low[1], _mm256_slli_epi16::<2>(c)),
        f(low[2], c),
        f(low[3], _mm256_srli_epi16::<2>(c)),
    ]
}

/// The scales of half `h` of row `r`; every 32-bit lane holds its sub-block's scale twice as i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nib_scales_avx2<T: NibbleTile>(tile: &T, r: usize, h: usize) -> __m256i {
    let sc = _mm256_broadcastsi128_si256(_mm_loadu_si128(tile.sc()[4 * h].as_ptr() as *const __m128i));
    let first = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -1, 0, -1, 4, -1, 4, -1, 8, -1, 8, -1, 12, -1, 12, -1));
    _mm256_shuffle_epi8(sc, _mm256_add_epi16(first, _mm256_set1_epi16(r as i16)))
}

/// Scaled sums of one half row. 8 products are at most `8 * 31 * 127` and fit in i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nib_dot_avx2(q: &[__m256i; 4], x: &[__m256i; 4], scale: __m256i) -> __m256i {
    let a = _mm256_add_epi16(_mm256_maddubs_epi16(q[0], x[0]), _mm256_maddubs_epi16(q[1], x[1]));
    let b = _mm256_add_epi16(_mm256_maddubs_epi16(q[2], x[2]), _mm256_maddubs_epi16(q[3], x[3]));
    _mm256_madd_epi16(_mm256_add_epi16(a, b), scale)
}

/// Scaled sums of two rows (`[h][j]` values, `[h]` scales) for the four tokens `x`: `[row a, row b]` as two
/// pairs of partial sums per token. Every loaded vector is used more than once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nib_dot_2x4_avx2(
    qa: *const __m256i,
    qb: *const __m256i,
    sa: *const __m256i,
    sb: *const __m256i,
    x: [*const __m256i; 4],
) -> [__m128i; 4] {
    macro_rules! half {
        ($h:expr) => {{
            let (mut a0, mut a1, mut a2, mut a3);
            let (mut b0, mut b1, mut b2, mut b3);
            {
                let (wa, wb) = (*qa.add(4 * $h), *qb.add(4 * $h));
                let (x0, x1, x2, x3) = (*x[0].add($h), *x[1].add($h), *x[2].add($h), *x[3].add($h));
                a0 = _mm256_maddubs_epi16(wa, x0);
                a1 = _mm256_maddubs_epi16(wa, x1);
                a2 = _mm256_maddubs_epi16(wa, x2);
                a3 = _mm256_maddubs_epi16(wa, x3);
                b0 = _mm256_maddubs_epi16(wb, x0);
                b1 = _mm256_maddubs_epi16(wb, x1);
                b2 = _mm256_maddubs_epi16(wb, x2);
                b3 = _mm256_maddubs_epi16(wb, x3);
            }
            for j in 1..4 {
                let (wa, wb) = (*qa.add(4 * $h + j), *qb.add(4 * $h + j));
                let k = 2 * j + $h;
                let (x0, x1, x2, x3) = (*x[0].add(k), *x[1].add(k), *x[2].add(k), *x[3].add(k));
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(wa, x0));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(wa, x1));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(wa, x2));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(wa, x3));
                b0 = _mm256_add_epi16(b0, _mm256_maddubs_epi16(wb, x0));
                b1 = _mm256_add_epi16(b1, _mm256_maddubs_epi16(wb, x1));
                b2 = _mm256_add_epi16(b2, _mm256_maddubs_epi16(wb, x2));
                b3 = _mm256_add_epi16(b3, _mm256_maddubs_epi16(wb, x3));
            }
            let (sa, sb) = (*sa.add($h), *sb.add($h));
            (
                _mm256_madd_epi16(a0, sa), _mm256_madd_epi16(a1, sa),
                _mm256_madd_epi16(a2, sa), _mm256_madd_epi16(a3, sa),
                _mm256_madd_epi16(b0, sb), _mm256_madd_epi16(b1, sb),
                _mm256_madd_epi16(b2, sb), _mm256_madd_epi16(b3, sb),
            )
        }};
    }
    let u = half!(0);
    let v = half!(1);
    [
        hsum2_epi32_pairs(_mm256_add_epi32(u.0, v.0), _mm256_add_epi32(u.4, v.4)),
        hsum2_epi32_pairs(_mm256_add_epi32(u.1, v.1), _mm256_add_epi32(u.5, v.5)),
        hsum2_epi32_pairs(_mm256_add_epi32(u.2, v.2), _mm256_add_epi32(u.6, v.6)),
        hsum2_epi32_pairs(_mm256_add_epi32(u.3, v.3), _mm256_add_epi32(u.7, v.7)),
    ]
}

/// The float scales of a tile and its minimums as i16.
#[cfg(target_arch = "x86_64")]
struct NibMins {
    d: __m128,
    dmin: __m128,
    mn: [__m128i; 4],
}

#[cfg(target_arch = "x86_64")]
impl NibMins {
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn of<T: NibbleTile>(tile: &T) -> Self {
        let (d, dmin, mn) = tile.floats();
        let mn = |r: usize| _mm_cvtepu8_epi16(_mm_loadl_epi64(mn[r].as_ptr() as *const __m128i));
        Self {
            d: _mm_cvtph_ps(_mm_loadl_epi64(d.as_ptr() as *const __m128i)),
            dmin: _mm_cvtph_ps(_mm_loadl_epi64(dmin.as_ptr() as *const __m128i)),
            mn: [mn(0), mn(1), mn(2), mn(3)],
        }
    }

    /// `acc + (d * a) * isum - (dmin * a) * (mn . bsums)` of the four rows.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn add4(&self, ad: f32, bsums: __m128i, isum: __m128i, acc: __m128) -> __m128 {
        let m = |r: usize| _mm_madd_epi16(self.mn[r], bsums);
        let bias = hsum4_epi32_128_fast(m(0), m(1), m(2), m(3));
        let ad = _mm_set1_ps(ad);
        let acc = _mm_fmadd_ps(_mm_mul_ps(self.d, ad), _mm_cvtepi32_ps(isum), acc);
        _mm_fnmadd_ps(_mm_mul_ps(self.dmin, ad), _mm_cvtepi32_ps(bias), acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_nib_avx2<T: NibbleTile>(tiles: &[T], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let mut isum = [_mm256_setzero_si256(); 4];
        for h in 0..2 {
            let p = a.qs.as_ptr().add(128 * h) as *const __m256i;
            let x = |c: usize| _mm256_loadu_si256(p.add(c));
            let x = transpose4_avx2([x(0), x(1), x(2), x(3)]);
            for r in 0..4 {
                let v = nib_dot_avx2(&nib_values_avx2(tile, r, h), &x, nib_scales_avx2(tile, r, h));
                isum[r] = _mm256_add_epi32(isum[r], v);
            }
        }
        let bsums = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        acc = NibMins::of(tile).add4(a.d, bsums, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]), acc);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// The values of the four rows by lanes, and their scales as i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn nib_rows_vnni<T: NibbleTile>(tile: &T) -> [([__m512i; 4], __m512i); 4] {
    let (m0f, m10) = (_mm512_set1_epi8(0x0F), _mm512_set1_epi8(0x10));
    let sc = _mm512_castsi256_si512(_mm256_loadu_si256(tile.sc().as_ptr() as *const __m256i));
    // Sub-blocks 0..4 twice, then 4..8 twice.
    let sc = _mm512_shuffle_i64x2::<0b01_01_00_00>(sc, sc);
    let mut rows = [([m0f; 4], m0f); 4];
    for (r, row) in rows.iter_mut().enumerate() {
        let p = (tile.qs().as_ptr() as *const __m512i).add(2 * r);
        let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
        let mut q = [
            _mm512_and_si512(a, m0f),
            _mm512_and_si512(_mm512_srli_epi16::<4>(a), m0f),
            _mm512_and_si512(b, m0f),
            _mm512_and_si512(_mm512_srli_epi16::<4>(b), m0f),
        ];
        if let Some(qh) = tile.high() {
            let c = _mm512_broadcast_i64x4(_mm256_loadu_si256(qh[r].as_ptr() as *const __m256i));
            let c = _mm512_srlv_epi64(c, _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1));
            // lo | (hi & 0x10)
            let f = |lo: __m512i, hi: __m512i| _mm512_ternarylogic_epi32::<0xF8>(lo, hi, m10);
            q = [
                f(q[0], _mm512_slli_epi16::<4>(c)),
                f(q[1], _mm512_slli_epi16::<2>(c)),
                f(q[2], c),
                f(q[3], _mm512_srli_epi16::<2>(c)),
            ];
        }
        let scale = _mm512_and_si512(_mm512_srl_epi32(sc, _mm_cvtsi32_si128(8 * r as i32)), _mm512_set1_epi32(0xFF));
        *row = (q, scale);
    }
    rows
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_nib_vnni<T: NibbleTile>(tiles: &[T], act: &[Q8KBlock]) -> [f32; 4] {
    let z = _mm512_setzero_si512();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, _) = lane_acts_vnni(a);
        let rows = nib_rows_vnni(tile);
        let mut isum = [z; 4];
        for r in 0..4 {
            isum[r] = lane_dot_vnni(&rows[r].0, &x, z, rows[r].1);
        }
        let bsums = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        acc = NibMins::of(tile).add4(a.d, bsums, hsum4_epi32_avx512(&isum), acc);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Tokens that one pair of rows takes at a time.
#[cfg(target_arch = "x86_64")]
const PAIR_TOKENS: usize = 16;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_nib_avx2<T: NibbleTile>(
    tiles: &[T],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm256_setzero_si256();
    lane_batch!(plain, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let mins = NibMins::of(tile);
        // By row, then by half.
        let (mut q, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            for h in 0..2 {
                q[r][h] = nib_values_avx2(tile, r, h);
                scale[r][h] = nib_scales_avx2(tile, r, h);
            }
        }
        // Two rows and four tokens at a time: every loaded vector is used more than once. Each pair of rows has its
        // own loop over the tokens (in one loop the compiler keeps the activations for both pairs and spills
        // everything), with plain pointers (iterators stayed real calls).
        let n = acts.len();
        let (acts, out) = (acts.as_ptr(), out.as_mut_ptr() as *mut [f32; 4]);
        let whole = n / 4 * 4;
        let mut part = std::mem::MaybeUninit::<[[__m128i; 2]; LANE_TOKENS]>::uninit();
        let part = part.as_mut_ptr() as *mut [__m128i; 2];
        // Both pairs take the same few tokens before the next ones: with all of them per pair the activations were
        // read twice from L2, because two threads share the L1 cache.
        for k in 0..2 * whole.div_ceil(PAIR_TOKENS) {
            let (p, first) = (k % 2, k / 2 * PAIR_TOKENS);
            let (qa, qb) = (q[2 * p].as_ptr() as *const __m256i, q[2 * p + 1].as_ptr() as *const __m256i);
            let (sa, sb) = (scale[2 * p].as_ptr(), scale[2 * p + 1].as_ptr());
            let mut i = first;
            while i < whole.min(first + PAIR_TOKENS) {
                let x = |t: usize| acts.add(i + t) as *const __m256i;
                let s = nib_dot_2x4_avx2(qa, qb, sa, sb, [x(0), x(1), x(2), x(3)]);
                (*part.add(i))[p] = s[0];
                (*part.add(i + 1))[p] = s[1];
                (*part.add(i + 2))[p] = s[2];
                (*part.add(i + 3))[p] = s[3];
                i += 4;
            }
        }
        let mut i = 0;
        while i < whole {
            let [ab, cd] = *part.add(i); // written above for every i < whole
            let i4 = _mm_add_epi32(_mm_unpacklo_epi64(ab, cd), _mm_unpackhi_epi64(ab, cd));
            let (a, o) = (&*acts.add(i), out.add(i) as *mut f32);
            _mm_storeu_ps(o, mins.add4(a.d, _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i), i4, _mm_loadu_ps(o)));
            i += 1;
        }
        while i < n {
            let (a, o) = (&*acts.add(i), out.add(i) as *mut f32);
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], nib_dot_avx2(&q[r][h], &x, scale[r][h]));
                }
            }
            let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
            _mm_storeu_ps(o, mins.add4(a.d, _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i), i4, _mm_loadu_ps(o)));
            i += 1;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemm_nib_vnni<T: NibbleTile>(
    tiles: &[T],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm512_setzero_si512();
    lane_batch!(plain, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mins, rows) = (NibMins::of(tile), nib_rows_vnni(tile));
        for (a, o) in acts.iter().zip(out) {
            let x = a.both();
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = lane_dot_vnni(&rows[r].0, &x, z, rows[r].1);
            }
            let i4 = hsum4_epi32_avx512(&isum);
            _mm_storeu_ps(o.as_mut_ptr(), mins.add4(a.d, _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i), i4, _mm_loadu_ps(o.as_ptr())));
        }
    });
}
