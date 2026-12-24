//! `IQ1`, `IQ2`, `IQ3` and `IQ4` kernels.

use super::*;
use crate::gguf::{iq1_index, iq1_scales};

/// Scalar reference for [`gemv_tile4_iq4nl`] (same integer math, same float order).
pub fn gemv_tile4_iq4nl_scalar(tiles: &[Tile4x256IQ4NL], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    use crate::gguf::KVALUES_IQ4NL;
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
                    let q = KVALUES_IQ4NL[((tile.qs[s / 2][r][j] >> (4 * (s % 2))) & 0x0F) as usize];
                    dot += q as i32 * a.qs[s * 32 + j] as i32;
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

/// 4 dot products `W[4 rows, :] * x_q8_0` over native `Tile4x256IQ4NL`.
#[inline(always)]
pub fn gemv_tile4_iq4nl(tiles: &[Tile4x256IQ4NL], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_iq4nl_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q80_arm(tiles, act);
    }
    gemv_tile4_iq4nl_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_iq4nl_avx2(tiles: &[Tile4x256IQ4NL], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let ones16 = _mm256_set1_epi16(1);
    let table = iq4_table();
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            let mut o = 0;
            while o < std::mem::size_of::<Tile4x256IQ4NL>() {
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
            let ax = _mm256_abs_epi8(x);
            let mut p = [_mm256_setzero_si256(); 4];
            for r in 0..4 {
                let raw = _mm256_loadu_si256(tile.qs[s / 2][r].as_ptr() as *const __m256i);
                let raw = if s % 2 == 0 { raw } else { _mm256_srli_epi16::<4>(raw) };
                let w = _mm256_shuffle_epi8(table, _mm256_and_si256(raw, m4));
                p[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(w, x)), ones16);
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

/// Block-major batched GEMM over `Tile4x256IQ4NL`: one [`gemv_tile4_iq4nl`] per token, so every
/// token gets exactly the decode bits.
pub fn gemm_tile4_iq4nl_batch_flat(
    tiles: &[Tile4x256IQ4NL],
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
            unsafe { gemm_tile4_q8_0_act_batch_avx2(tiles, bpr, b_cnt, acts_flat, out_batch, iq4nl_tile_weights) };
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
            out_batch[j * b_cnt + bi] = gemv_tile4_iq4nl(rt, &tok[bi * bpr..(bi + 1) * bpr]);
        }
    }
}

/// Signed int8 weights `[sub-block][row]` and their f16 scales of one `IQ4_NL` tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq4nl_tile_weights(tile: &Tile4x256IQ4NL, w: &mut [[__m256i; 4]; 8], d: &mut [__m128; 8]) {
    let table = iq4_table();
    let m4 = _mm256_set1_epi8(0x0F);
    for s in 0..8 {
        for r in 0..4 {
            let raw = _mm256_loadu_si256(tile.qs[s / 2][r].as_ptr() as *const __m256i);
            let raw = if s % 2 == 0 { raw } else { _mm256_srli_epi16::<4>(raw) };
            w[s][r] = _mm256_shuffle_epi8(table, _mm256_and_si256(raw, m4));
        }
        d[s] = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s].as_ptr() as *const __m128i));
    }
}

/// Grid entries (8 magnitudes each), 32-bit sign mask (bit `v` = value `v` negative) and the odd
/// scales of the two 16-value halves of sub-block `ib` of row `r`.
#[inline(always)]
pub(super) fn iq2_parts<const F: u8, const N: usize>(t: &Tile4x256IQ2<F, N>, r: usize, ib: usize) -> ([u64; 4], u32, [u8; 2]) {
    use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
    let b = &t.body[r];
    let mut g = [0u64; 4];
    let mut mask = 0u32;
    let sc;
    match F {
        0 => {
            let aux = u32::from_le_bytes([b[ib * 8 + 4], b[ib * 8 + 5], b[ib * 8 + 6], b[ib * 8 + 7]]);
            for l in 0..4 {
                // SAFETY: u8 index into a 256-entry table; 7-bit index into a 128-entry table.
                unsafe {
                    g[l] = *IQ2XXS_GRID.get_unchecked(b[ib * 8 + l] as usize);
                    mask |= (*KSIGNS_IQ2XS.get_unchecked(((aux >> (7 * l)) & 127) as usize) as u32) << (8 * l);
                }
            }
            let s = (2 * (aux >> 28) + 1) as u8;
            sc = [s, s];
        }
        1 => {
            for l in 0..4 {
                let v = u16::from_le_bytes([b[ib * 8 + 2 * l], b[ib * 8 + 2 * l + 1]]);
                // SAFETY: 9-bit index into a 512-entry table; 7-bit index into a 128-entry table.
                unsafe {
                    g[l] = *IQ2XS_GRID.get_unchecked((v & 511) as usize);
                    mask |= (*KSIGNS_IQ2XS.get_unchecked((v >> 9) as usize) as u32) << (8 * l);
                }
            }
            sc = [2 * (b[64 + ib] & 15) + 1, 2 * (b[64 + ib] >> 4) + 1];
        }
        3 | 4 => {
            const ONES: u64 = 0x0101_0101_0101_0101;
            // One byte 0 or 1 per bit.
            let spread = |m: u8| (((ONES * m as u64) & 0x8040_2010_0804_0201) + 0x7f * ONES) >> 7 & ONES;
            for l in 0..4 {
                let (plus, minus, down) = iq1_bits::<F>(b, ib, l);
                // 9/8 or 7/8 away from zero, 1/8 at zero.
                let (far, near) = if down { (minus, plus) } else { (plus, minus) };
                g[l] = ONES + 8 * spread(far) + 6 * spread(near);
                mask |= (if down { !plus } else { minus } as u32) << (8 * l);
            }
            sc = iq1_odd_scales::<F>(b, ib);
        }
        _ => {
            for l in 0..4 {
                let idx = b[ib * 4 + l] as usize | ((((b[64 + ib] >> (2 * l)) & 3) as usize) << 8);
                // SAFETY: 10-bit index into a 1024-entry table.
                g[l] = unsafe { *IQ2S_GRID.get_unchecked(idx) };
            }
            mask = u32::from_le_bytes([b[32 + ib * 4], b[33 + ib * 4], b[34 + ib * 4], b[35 + ib * 4]]);
            sc = [2 * (b[72 + ib] & 15) + 1, 2 * (b[72 + ib] >> 4) + 1];
        }
    }
    (g, mask, sc)
}

/// Values `8l .. 8l + 8` of sub-block `ib` of an `IQ1_S` (`F = 3`) or `IQ1_M` (`F = 4`) row: which are 1, which
/// are -1, and whether 1/8 is subtracted from all of them instead of added.
#[inline(always)]
fn iq1_bits<const F: u8>(b: &[u8], ib: usize, l: usize) -> (u8, u8, bool) {
    let i = if F == 4 { iq1_index::<true>(b, ib, l) } else { iq1_index::<false>(b, ib, l) };
    let [plus, minus] = crate::iq_tables::IQ1_BITS[i & 2047];
    (plus, minus, i >> 11 != 0)
}

#[inline(always)]
fn iq1_odd_scales<const F: u8>(b: &[u8], ib: usize) -> [u8; 2] {
    let s = if F == 4 { iq1_scales::<true>(b, ib) } else { iq1_scales::<false>(b, ib) };
    [2 * s[0] + 1, 2 * s[1] + 1]
}

/// Scalar reference for [`gemv_tile4_iq2`] (same integer math, same float order).
pub fn gemv_tile4_iq2_scalar<const F: u8, const N: usize>(tiles: &[Tile4x256IQ2<F, N>], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for r in 0..4 {
            let mut isum = 0i32;
            for ib in 0..8 {
                let (g, mask, sc) = iq2_parts(tile, r, ib);
                for h in 0..2 {
                    let mut dot = 0i32;
                    for v in h * 16..h * 16 + 16 {
                        let p = g[v / 8].to_le_bytes()[v % 8] as i32 * a.qs[ib * 32 + v] as i32;
                        dot += if mask >> v & 1 != 0 { -p } else { p };
                    }
                    isum += sc[h] as i32 * dot;
                }
            }
            sum[r] += (f16_to_f32(tile.d_f16[r]) * 0.125 * a.d) * isum as f32;
        }
    }
    sum
}

/// `IQ2_XXS` scalar reference (test hook).
pub fn gemv_tile4_iq2xxs_scalar(tiles: &[Tile4x256IQ2XXS], act: &[Q8KBlock]) -> [f32; 4] {
    gemv_tile4_iq2_scalar(tiles, act)
}

/// `IQ2_XS` scalar reference (test hook).
pub fn gemv_tile4_iq2xs_scalar(tiles: &[Tile4x256IQ2XS], act: &[Q8KBlock]) -> [f32; 4] {
    gemv_tile4_iq2_scalar(tiles, act)
}

/// `IQ2_S` scalar reference (test hook).
pub fn gemv_tile4_iq2s_scalar(tiles: &[Tile4x256IQ2S], act: &[Q8KBlock]) -> [f32; 4] {
    gemv_tile4_iq2_scalar(tiles, act)
}

/// 4 dot products `W[4 rows, :] * x_q8k` over native `Tile4x256IQ2<F, N>`.
#[inline(always)]
pub fn gemv_tile4_iq2<const F: u8, const N: usize>(tiles: &[Tile4x256IQ2<F, N>], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_iq2_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_iq2_scalar(tiles, act)
}

/// The 16 sub-block scales of a row as two vectors of i32 lanes `(s, s)` (two i16 each):
/// `.0` holds `s0..s7`, `.1` holds `s8..s15`. [`kq_scale_for_chunk`] then picks chunk `c`'s pair.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kq_scales_dup(sc16: __m128i) -> (__m256i, __m256i) {
    let (a, b) = (_mm256_cvtepu8_epi32(sc16), _mm256_cvtepu8_epi32(_mm_srli_si128(sc16, 8)));
    (_mm256_or_si256(a, _mm256_slli_epi32(a, 16)), _mm256_or_si256(b, _mm256_slli_epi32(b, 16)))
}

/// i16 scales of chunk `c` (`0..8`): sub-block `2c` in the low 128 bits, `2c + 1` in the high.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kq_scale_for_chunk(dup: &(__m256i, __m256i), c: usize) -> __m256i {
    let k = (2 * (c % 4)) as i32;
    let idx = _mm256_setr_epi32(k, k, k, k, k + 1, k + 1, k + 1, k + 1);
    _mm256_permutevar8x32_epi32(if c < 4 { dup.0 } else { dup.1 }, idx)
}

/// i16 scales of row `r` of an `IQ2_XS`/`IQ2_S` tile as in [`kq_scales_dup`] (value `2s + 1`
/// for each 16-value half, in order). Unused for `IQ2_XXS` (one scale per 32 values) and `IQ1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn iq2_scales_dup<const F: u8, const N: usize>(t: &Tile4x256IQ2<F, N>, r: usize) -> (__m256i, __m256i) {
    if matches!(F, 0 | 3 | 4) {
        return (_mm256_setzero_si256(), _mm256_setzero_si256());
    }
    let off = if F == 1 { 64 } else { 72 };
    let raw = _mm_loadl_epi64(t.body[r].as_ptr().add(off) as *const __m128i);
    let m = _mm_set1_epi8(0x0F);
    let v = _mm_unpacklo_epi8(_mm_and_si128(raw, m), _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    kq_scales_dup(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
}

/// Unsigned grid magnitudes, `+-1` signs and i16 scales of sub-block `ib` of row `r`
/// (`dup` from [`iq2_scales_dup`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn iq2_decode<const F: u8, const N: usize>(
    t: &Tile4x256IQ2<F, N>,
    r: usize,
    ib: usize,
    dup: &(__m256i, __m256i),
) -> (__m256i, __m256i, __m256i) {
    use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS64};
    let p = t.body[r].as_ptr();
    let one = _mm256_set1_epi8(1);
    match F {
        0 => {
            let aux = (p.add(ib * 8 + 4) as *const u32).read_unaligned();
            let g = |l: usize| *IQ2XXS_GRID.get_unchecked(*p.add(ib * 8 + l) as usize) as i64;
            let gv = _mm256_setr_epi64x(g(0), g(1), g(2), g(3));
            let k = |l: u32| *KSIGNS64.get_unchecked(((aux >> (7 * l)) & 127) as usize) as i64;
            let neg = _mm256_setr_epi64x(k(0), k(1), k(2), k(3));
            (gv, _mm256_or_si256(neg, one), _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16))
        }
        1 => {
            let v = |l: usize| (p.add(ib * 8 + 2 * l) as *const u16).read_unaligned() as usize;
            let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
            let g = |x: usize| *IQ2XS_GRID.get_unchecked(x & 511) as i64;
            let k = |x: usize| *KSIGNS64.get_unchecked(x >> 9) as i64;
            let gv = _mm256_setr_epi64x(g(v0), g(v1), g(v2), g(v3));
            let neg = _mm256_setr_epi64x(k(v0), k(v1), k(v2), k(v3));
            (gv, _mm256_or_si256(neg, one), kq_scale_for_chunk(dup, ib))
        }
        3 | 4 => {
            // The fields of `iq1_index` and `iq1_scales`, read at once.
            let q = (p.add(4 * ib) as *const u32).read_unaligned() as usize;
            let h = (p.add(32 + 2 * ib) as *const u16).read_unaligned();
            let step = if F == 4 { 4 } else { 3 };
            let g = |l: usize| {
                let i = (q >> (8 * l)) & 255 | (h as usize >> (step * l) & 7) << 8;
                *crate::iq_tables::IQ1_EIGHTHS.get_unchecked(i) as i64
            };
            let up = _mm256_setr_epi64x(g(0), g(1), g(2), g(3));
            let odd = |s: u16| _mm_set1_epi16((2 * (s & 7) + 1) as i16);
            // Where 1/8 is subtracted, not added: 2 eighths less.
            let (down, sc) = if F == 4 {
                let bit = _mm256_setr_epi64x(0x0008_0008_0008_0008, 0x0080_0080_0080_0080, 0x0800_0800_0800_0800, 0x8000_8000_8000_8000u64 as i64);
                let set = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(h as i16), bit), bit);
                let s = (p.add(48 + ib / 2 * 2) as *const u16).read_unaligned() >> (6 * (ib % 2));
                (_mm256_and_si256(set, _mm256_set1_epi8(2)), _mm256_set_m128i(odd(s >> 3), odd(s)))
            } else {
                (_mm256_set1_epi8((h >> 15 << 1) as i8), _mm256_broadcastsi128_si256(odd(h >> 12)))
            };
            // No value is 0, so each is its own sign for `sign_epi8`.
            let w = _mm256_sub_epi8(up, down);
            (_mm256_abs_epi8(w), w, sc)
        }
        _ => {
            let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((p.add(ib * 4) as *const i32).read_unaligned()));
            let hb = _mm_srlv_epi32(_mm_set1_epi32(*p.add(64 + ib) as i32), _mm_setr_epi32(0, 2, 4, 6));
            let idx = _mm_or_si128(lo, _mm_slli_epi32(_mm_and_si128(hb, _mm_set1_epi32(3)), 8));
            let gv = _mm256_i32gather_epi64::<8>(IQ2S_GRID.as_ptr() as *const i64, idx);
            let mask = (p.add(32 + ib * 4) as *const u32).read_unaligned();
            (gv, iq_sign_pm1(mask), kq_scale_for_chunk(dup, ib))
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_iq2_avx2<const F: u8, const N: usize>(tiles: &[Tile4x256IQ2<F, N>], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc_f32 = _mm_setzero_ps();
    let dmul = _mm_set1_ps(0.125);
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            for o in (0..std::mem::size_of::<Tile4x256IQ2<F, N>>()).step_by(64) {
                _mm_prefetch(next_ptr.add(o), _MM_HINT_T0);
            }
        }
        let tile = &tiles[b];
        let a = &act[b];
        let mut isum = [_mm256_setzero_si256(); 4];
        let dup = [iq2_scales_dup(tile, 0), iq2_scales_dup(tile, 1), iq2_scales_dup(tile, 2), iq2_scales_dup(tile, 3)];
        for ib in 0..8 {
            let x = _mm256_loadu_si256(a.qs.as_ptr().add(ib * 32) as *const __m256i);
            for r in 0..4 {
                let (g, sgn, sc) = iq2_decode(tile, r, ib, &dup[r]);
                let p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sgn));
                isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, sc));
            }
        }
        let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
        let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), dmul);
        let d = _mm_mul_ps(d4, _mm_set1_ps(a.d));
        acc_f32 = _mm_add_ps(acc_f32, _mm_mul_ps(d, _mm_cvtepi32_ps(i4)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major batched GEMM over `Tile4x256IQ2<F, N>`: each tile is decoded once for all tokens,
/// with the integer sums and float order of [`gemv_tile4_iq2`] (decode bits for every token).
pub fn gemm_tile4_iq2_batch_flat<const F: u8, const N: usize>(
    tiles: &[Tile4x256IQ2<F, N>],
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
            unsafe { gemm_tile4_iq2_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_iq2::<F, N>);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_iq2_batch_flat_avx2<const F: u8, const N: usize>(
    tiles: &[Tile4x256IQ2<F, N>],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let dmul = _mm_set1_ps(0.125);
    let mut g = [[_mm256_setzero_si256(); 8]; 4];
    let mut sg = [[_mm256_setzero_si256(); 8]; 4];
    let mut sc = [[_mm256_setzero_si256(); 8]; 4];
    for j in 0..n_rg {
        let out = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        out.fill([0.0; 4]);
        for b in 0..bpr {
            let tile = &tiles[j * bpr + b];
            for r in 0..4 {
                let dup = iq2_scales_dup(tile, r);
                for ib in 0..8 {
                    (g[r][ib], sg[r][ib], sc[r][ib]) = iq2_decode(tile, r, ib, &dup);
                }
            }
            let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), dmul);
            let acts = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
            for (bi, a) in acts.iter().enumerate() {
                let mut isum = [_mm256_setzero_si256(); 4];
                for ib in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(ib * 32) as *const __m256i);
                    for r in 0..4 {
                        let p = _mm256_maddubs_epi16(g[r][ib], _mm256_sign_epi8(x, sg[r][ib]));
                        isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, sc[r][ib]));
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

/// Grid index `k` (`0..8`) of sub-block `ib` of row `r`.
#[inline(always)]
pub(super) fn iq3_grid<const S: bool>(t: &Tile4x256IQ3<S>, r: usize, ib: usize, k: usize) -> u32 {
    let q = t.qs[r][ib * 8 + k] as usize;
    // SAFETY: `q < 256` and the high bit adds at most 256, inside the 256/512-entry tables.
    unsafe {
        if S {
            *crate::iq_tables::IQ3S_GRID.get_unchecked(q | ((((t.qh[r][ib] >> k) & 1) as usize) << 8))
        } else {
            *crate::iq_tables::IQ3XXS_GRID.get_unchecked(q)
        }
    }
}

/// `IQ3_XXS` folds the `1/4` of its scale into `d` (exact: a power of two).
#[inline(always)]
pub(super) const fn iq3_d_mul<const S: bool>() -> f32 {
    if S { 1.0 } else { 0.25 }
}

/// Scalar reference for [`gemv_tile4_iq3`] (same integer math, same float order).
pub fn gemv_tile4_iq3_scalar<const S: bool>(tiles: &[Tile4x256IQ3<S>], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for r in 0..4 {
            let mut isum = 0i32;
            for ib in 0..8 {
                let mut dot = 0i32;
                for k in 0..8 {
                    let g = iq3_grid(tile, r, ib, k).to_le_bytes();
                    for j in 0..4 {
                        let v = k * 4 + j;
                        let x = a.qs[ib * 32 + v] as i32;
                        let p = g[j] as i32 * x;
                        dot += if tile.signs[r][ib] >> v & 1 != 0 { -p } else { p };
                    }
                }
                isum += tile.sc[r][ib] as i32 * dot;
            }
            sum[r] += (f16_to_f32(tile.d_f16[r]) * iq3_d_mul::<S>() * a.d) * isum as f32;
        }
    }
    sum
}

/// `IQ3_XXS` scalar reference (test hook).
pub fn gemv_tile4_iq3xxs_scalar(tiles: &[Tile4x256IQ3XXS], act: &[Q8KBlock]) -> [f32; 4] {
    gemv_tile4_iq3_scalar::<false>(tiles, act)
}

/// `IQ3_S` scalar reference (test hook).
pub fn gemv_tile4_iq3s_scalar(tiles: &[Tile4x256IQ3S], act: &[Q8KBlock]) -> [f32; 4] {
    gemv_tile4_iq3_scalar::<true>(tiles, act)
}

/// 4 dot products `W[4 rows, :] * x_q8k` over native `Tile4x256IQ3<S>`.
#[inline(always)]
pub fn gemv_tile4_iq3<const S: bool>(tiles: &[Tile4x256IQ3<S>], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_iq3_avx2::<S>(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_iq3_scalar::<S>(tiles, act)
}

/// Unsigned grid magnitudes, `+-1` signs and broadcast i16 scale of sub-block `ib` of row `r`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn iq3_decode<const S: bool>(t: &Tile4x256IQ3<S>, r: usize, ib: usize) -> (__m256i, __m256i, __m256i) {
    let mut idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(t.qs[r].as_ptr().add(ib * 8) as *const __m128i));
    let g = if S {
        let hb = _mm256_srlv_epi32(_mm256_set1_epi32(t.qh[r][ib] as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        idx = _mm256_or_si256(idx, _mm256_slli_epi32(_mm256_and_si256(hb, _mm256_set1_epi32(1)), 8));
        _mm256_i32gather_epi32::<4>(crate::iq_tables::IQ3S_GRID.as_ptr() as *const i32, idx)
    } else {
        _mm256_i32gather_epi32::<4>(crate::iq_tables::IQ3XXS_GRID.as_ptr() as *const i32, idx)
    };
    (g, iq_sign_pm1(t.signs[r][ib]), _mm256_set1_epi16(t.sc[r][ib] as i16))
}

/// i8 lanes `-1` where bit `v` of `mask` is set, 0 elsewhere.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn iq_mask32(mask: u32) -> __m256i {
    let m = _mm256_set1_epi32(mask as i32);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(m, shuf), bits), bits)
}

/// i8 lanes `-1` where bit `v` of `mask` is set, `+1` elsewhere.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn iq_sign_pm1(mask: u32) -> __m256i {
    _mm256_or_si256(iq_mask32(mask), _mm256_set1_epi8(1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_iq3_avx2<const S: bool>(tiles: &[Tile4x256IQ3<S>], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc_f32 = _mm_setzero_ps();
    let dmul = _mm_set1_ps(iq3_d_mul::<S>());
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            for o in (0..std::mem::size_of::<Tile4x256IQ3<S>>()).step_by(64) {
                _mm_prefetch(next_ptr.add(o), _MM_HINT_T0);
            }
        }
        let tile = &tiles[b];
        let a = &act[b];
        let mut isum = [_mm256_setzero_si256(); 4];
        for ib in 0..8 {
            let x = _mm256_loadu_si256(a.qs.as_ptr().add(ib * 32) as *const __m256i);
            for r in 0..4 {
                let (g, sgn, sc) = iq3_decode(tile, r, ib);
                let p = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sgn));
                isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, sc));
            }
        }
        let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
        let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), dmul);
        let d = _mm_mul_ps(d4, _mm_set1_ps(a.d));
        acc_f32 = _mm_add_ps(acc_f32, _mm_mul_ps(d, _mm_cvtepi32_ps(i4)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major batched GEMM over `Tile4x256IQ3<S>`: each tile is decoded once for all tokens,
/// with the integer sums and float order of [`gemv_tile4_iq3`] (decode bits for every token).
pub fn gemm_tile4_iq3_batch_flat<const S: bool>(
    tiles: &[Tile4x256IQ3<S>],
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
            unsafe { gemm_tile4_iq3_batch_flat_avx2::<S>(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_iq3::<S>);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_iq3_batch_flat_avx2<const S: bool>(
    tiles: &[Tile4x256IQ3<S>],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let dmul = _mm_set1_ps(iq3_d_mul::<S>());
    let mut g = [[_mm256_setzero_si256(); 8]; 4];
    let mut sg = [[_mm256_setzero_si256(); 8]; 4];
    let mut sc = [[_mm256_setzero_si256(); 8]; 4];
    for j in 0..n_rg {
        let out = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        out.fill([0.0; 4]);
        for b in 0..bpr {
            let tile = &tiles[j * bpr + b];
            for r in 0..4 {
                for ib in 0..8 {
                    (g[r][ib], sg[r][ib], sc[r][ib]) = iq3_decode(tile, r, ib);
                }
            }
            let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), dmul);
            let acts = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
            for (bi, a) in acts.iter().enumerate() {
                let mut isum = [_mm256_setzero_si256(); 4];
                for ib in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(ib * 32) as *const __m256i);
                    for r in 0..4 {
                        let p = _mm256_maddubs_epi16(g[r][ib], _mm256_sign_epi8(x, sg[r][ib]));
                        isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, sc[r][ib]));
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

/// Scalar reference for [`gemv_tile4_iq4xs`] (same integer math, same float order).
pub fn gemv_tile4_iq4xs_scalar(tiles: &[Tile4x256IQ4XS], act: &[Q8KBlock]) -> [f32; 4] {
    let kv = &crate::gguf::KVALUES_IQ4NL;
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for r in 0..4 {
            let mut isum = 0i32;
            for ib in 0..8 {
                let mut dot = 0i32;
                for j in 0..32 {
                    let (at, shift) = if BY_LANE { nibble_at(2 * ib + j / 16, j % 16) } else { (ib / 2 * 32 + j, 4 * (ib % 2)) };
                    dot += kv[((tile.qs[r][at] >> shift) & 0x0F) as usize] as i32 * a.qs[ib * 32 + j] as i32;
                }
                isum += tile.sc[r][ib] as i32 * dot;
            }
            sum[r] += (f16_to_f32(tile.d_f16[r]) * a.d) * isum as f32;
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8k` over native `Tile4x256IQ4XS`.
#[inline(always)]
pub fn gemv_tile4_iq4xs(tiles: &[Tile4x256IQ4XS], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            assert!(act.len() >= tiles.len());
            if has_avx512_vnni() {
                return unsafe { gemv_tile4_iq4xs_vnni(tiles, act) };
            }
            return unsafe { gemv_tile4_iq4xs_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_iq4xs_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn iq4_table() -> __m256i {
    let t = _mm_loadu_si128(crate::gguf::KVALUES_IQ4NL.as_ptr() as *const __m128i);
    _mm256_set_m128i(t, t)
}

/// Packs the 256 nibbles of a GGUF `IQ4_XS` row.
pub(super) fn iq4xs_pack_row(src: &[u8], out: &mut [u8; 128]) {
    if !BY_LANE {
        for (c, src) in src.chunks_exact(16).enumerate() {
            iq4_pack_sub_block(src, &mut out[c / 2 * 32..c / 2 * 32 + 32], c % 2);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 checked, the length is checked inside.
        return unsafe { iq4_by_lane_avx2(src, out) };
    }
    out.fill(0);
    for (i, b) in src.iter().enumerate() {
        for hi in 0..2 {
            let (at, shift) = nibble_at(i / 16 * 2 + hi, i % 16);
            out[at] |= ((b >> (4 * hi)) & 0x0F) << shift;
        }
    }
}

/// The grid values of half `h` of one row by lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq4xs_values_avx2(qs: &[u8; 128], h: usize, table: __m256i) -> [__m256i; 4] {
    let m = _mm256_set1_epi8(0x0F);
    let p = qs.as_ptr().add(32 * h);
    let (a, b) = (_mm256_loadu_si256(p as *const __m256i), _mm256_loadu_si256(p.add(64) as *const __m256i));
    let v = |n: __m256i| _mm256_shuffle_epi8(table, _mm256_and_si256(n, m));
    [v(a), v(_mm256_srli_epi16::<4>(a)), v(b), v(_mm256_srli_epi16::<4>(b))]
}

/// The scales of half `h` of one row, twice as i16 in every 32-bit lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq4xs_scales_avx2(sc: &[i8; 8], h: usize) -> __m256i {
    // Lanes 0..4 and 4..8 belong to the two halves of the same four sub-blocks.
    let s = _mm_cvtepi8_epi16(_mm_loadl_epi64(sc.as_ptr() as *const __m128i));
    let s = if h == 0 { _mm_unpacklo_epi16(s, s) } else { _mm_unpackhi_epi16(s, s) };
    _mm256_broadcastsi128_si256(s)
}

/// `isum + scaled products` of one vector, `aabs = |a|`. The grid and the activations are within +-127,
/// so `a * b = |a| * (b with the sign of a)` without overflow, whichever of them is `a`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq4xs_add_avx2(isum: __m256i, b: __m256i, a: __m256i, aabs: __m256i, scale: __m256i) -> __m256i {
    _mm256_add_epi32(isum, _mm256_madd_epi16(_mm256_maddubs_epi16(aabs, _mm256_sign_epi8(b, a)), scale))
}

/// `(d * a) * isum` of the four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq4xs_value4(tile: &Tile4x256IQ4XS, ad: f32, isum: __m128i) -> __m128 {
    let d4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
    _mm_mul_ps(_mm_mul_ps(d4, _mm_set1_ps(ad)), _mm_cvtepi32_ps(isum))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_iq4xs_avx2(tiles: &[Tile4x256IQ4XS], act: &[Q8KBlock]) -> [f32; 4] {
    let table = iq4_table();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let mut isum = [_mm256_setzero_si256(); 4];
        for h in 0..2 {
            let p = a.qs.as_ptr().add(128 * h) as *const __m256i;
            let x = |c: usize| _mm256_loadu_si256(p.add(c));
            let x = transpose4_avx2([x(0), x(1), x(2), x(3)]);
            let ax = [_mm256_abs_epi8(x[0]), _mm256_abs_epi8(x[1]), _mm256_abs_epi8(x[2]), _mm256_abs_epi8(x[3])];
            for r in 0..4 {
                let w = iq4xs_values_avx2(&tile.qs[r], h, table);
                let scale = iq4xs_scales_avx2(&tile.sc[r], h);
                for j in 0..4 {
                    isum[r] = iq4xs_add_avx2(isum[r], w[j], x[j], ax[j], scale);
                }
            }
        }
        acc = _mm_add_ps(acc, iq4xs_value4(tile, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3])));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// What the `IQ4_XS` VNNI kernels add to the grid values to make them unsigned.
#[cfg(target_arch = "x86_64")]
const IQ4_OFF: i16 = 127;

/// `value + IQ4_OFF` of one row by lanes, and its scales as i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn iq4xs_row_vnni(tile: &Tile4x256IQ4XS, r: usize, table: __m512i) -> ([__m512i; 4], __m512i) {
    let m = _mm512_set1_epi8(0x0F);
    let p = tile.qs[r].as_ptr() as *const __m512i;
    let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
    let v = |n: __m512i| _mm512_shuffle_epi8(table, _mm512_and_si512(n, m));
    let u = [v(a), v(_mm512_srli_epi16::<4>(a)), v(b), v(_mm512_srli_epi16::<4>(b))];
    let sc = _mm_loadl_epi64(tile.sc[r].as_ptr() as *const __m128i);
    (u, _mm512_cvtepi8_epi32(_mm_shuffle_epi32::<0b01_01_00_00>(sc)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn iq4_table_vnni() -> __m512i {
    _mm512_add_epi8(_mm512_broadcast_i64x4(iq4_table()), _mm512_set1_epi8(IQ4_OFF as i8))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_iq4xs_vnni(tiles: &[Tile4x256IQ4XS], act: &[Q8KBlock]) -> [f32; 4] {
    let table = iq4_table_vnni();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, sums) = lane_acts_vnni(a);
        let neg = _mm512_mullo_epi32(sums, _mm512_set1_epi32(-(IQ4_OFF as i32)));
        let mut isum = [neg; 4];
        for r in 0..4 {
            let (u, scale) = iq4xs_row_vnni(tile, r, table);
            isum[r] = lane_dot_vnni(&u, &x, neg, scale);
        }
        acc = _mm_add_ps(acc, iq4xs_value4(tile, a.d, hsum4_epi32_avx512(&isum)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Block-major batched GEMM over `Tile4x256IQ4XS`: each tile is unpacked once for all tokens,
/// with the integer sums and float order of [`gemv_tile4_iq4xs`] (decode bits for every token).
pub fn gemm_tile4_iq4xs_batch_flat(
    tiles: &[Tile4x256IQ4XS],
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
                return unsafe { gemm_tile4_iq4xs_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
            }
            return unsafe { gemm_tile4_iq4xs_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_iq4xs);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_iq4xs_batch_flat_avx2(
    tiles: &[Tile4x256IQ4XS],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (table, z) = (iq4_table(), _mm256_setzero_si256());
    lane_batch!(0, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mut w, mut wabs, mut scale) = ([[[z; 4]; 4]; 2], [[[z; 4]; 4]; 2], [[z; 4]; 2]);
        for h in 0..2 {
            for r in 0..4 {
                w[h][r] = iq4xs_values_avx2(&tile.qs[r], h, table);
                scale[h][r] = iq4xs_scales_avx2(&tile.sc[r], h);
                for j in 0..4 {
                    wabs[h][r][j] = _mm256_abs_epi8(w[h][r][j]);
                }
            }
        }
        for (a, o) in acts.iter().zip(out) {
            let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
            for h in 0..2 {
                let x = a.half(h);
                let (w, wabs, sc) = (&w[h], &wabs[h], &scale[h]);
                for j in 0..4 {
                    let x = x[j];
                    s0 = iq4xs_add_avx2(s0, x, w[0][j], wabs[0][j], sc[0]);
                    s1 = iq4xs_add_avx2(s1, x, w[1][j], wabs[1][j], sc[1]);
                    s2 = iq4xs_add_avx2(s2, x, w[2][j], wabs[2][j], sc[2]);
                    s3 = iq4xs_add_avx2(s3, x, w[3][j], wabs[3][j], sc[3]);
                }
            }
            let v = iq4xs_value4(tile, a.d, hsum4_epi32_avx2(s0, s1, s2, s3));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_iq4xs_batch_flat_vnni(
    tiles: &[Tile4x256IQ4XS],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (table, z) = (iq4_table_vnni(), _mm512_setzero_si512());
    lane_batch!(IQ4_OFF, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let mut rows = [([z; 4], z); 4];
        for r in 0..4 {
            rows[r] = iq4xs_row_vnni(tile, r, table);
        }
        for (a, o) in acts.iter().zip(out) {
            let (x, neg) = (a.both(), _mm512_load_si512(a.neg.as_ptr() as *const __m512i));
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = lane_dot_vnni(&rows[r].0, &x, neg, rows[r].1);
            }
            let v = iq4xs_value4(tile, a.d, hsum4_epi32_avx512(&isum));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}
