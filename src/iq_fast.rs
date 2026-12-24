//! Unpacked tiles for the GGUF `IQ1`, `IQ2` and `IQ3` formats.
//!
//! The files store codebook indices, so the packed tiles need a table lookup for every 4 or 8
//! weights and decode is limited by compute long before memory bandwidth. The grids hold only 3
//! (`IQ1`, `IQ2`) or 8 (`IQ3`) magnitudes, so each signed weight also fits a 3-bit or 4-bit code that one
//! byte shuffle turns into its value. The weights, the integer sums and the float order are those
//! of the packed kernels, so the output bits are the same; the tiles take 13-56% more RAM (`IQ1`: 86-108%).

use crate::gguf::{f16_to_f32, iq1_index, iq1_scales, iq1m_d};
use crate::iq_tables::{IQ1_BITS, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
use crate::simd::{code3_at, codes3_by_lane, gemm_tile4_q8k_by_gemv, nibble_at, Q8KBlock, TileFormat, BY_LANE};
#[cfg(target_arch = "aarch64")]
use crate::simd::{gemm_q8k_arm, gemv_q8k_arm, has_neon};
#[cfg(target_arch = "x86_64")]
use crate::simd::{
    has_avx2_fma_f16c, has_avx512_vnni, hsum4_epi32_avx2, hsum4_epi32_avx512, lane_acts_avx2, lane_acts_vnni, lane_batch,
    lane_dot_vnni, lane_index_vnni, lane_scales_avx2, prefetch_next_tile, prefetch_tile, split3_avx2, split3_vnni, LaneActs, LANE_TOKENS,
};
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 4 rows x 256 columns of any `IQ2` or (`ONE`) `IQ1` format. Every weight has a magnitude code (2 bits) and a sign bit.
/// On x86 they are one 3-bit code stored by `codes3_by_lane` in `qs` and `neg`; on ARM weight `e` of
/// 32-value chunk `c` has the code `(qs[c / 4 * 32 + e] >> 2 * (c % 4)) & 3` and the sign `(neg[e] >> c) & 1`.
/// `w = d * (2s + 1) / 8 * value`, `s` = nibble `e / 16` of `sc[c]`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Tile4x256U3<const ONE: bool> {
    pub qs: [[u8; 64]; 4],
    pub neg: [[u8; 32]; 4],
    pub sc: [[u8; 8]; 4],
    pub d_f16: [u16; 4],
}

/// Unpacked `IQ2_XXS`, `IQ2_XS` or `IQ2_S`.
pub type Tile4x256IQ2U = Tile4x256U3<false>;

/// Unpacked `IQ1_S` or `IQ1_M`.
pub type Tile4x256IQ1U = Tile4x256U3<true>;

/// 4 rows x 256 columns of `IQ3_XXS` (`S = false`) or `IQ3_S` (`S = true`). A weight is a 4-bit index into
/// the 16 signed values in ascending order. On x86 the vectors `[h][j]` of `simd::lanes` are nibble `j % 2`
/// of `qs[64 * (j / 2) + 32 * h..]`; on ARM weight `e` of chunk `c` is nibble `c % 2` of `qs[c / 2 * 32 + e]`.
/// `w = d * (2s + 1) * value` (and `/ 4` for `IQ3_XXS`), `s` = nibble `c % 2` of `sc[c / 2]`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ3U<const S: bool> {
    pub qs: [[u8; 128]; 4],
    pub sc: [[u8; 4]; 4],
    pub d_f16: [u16; 4],
}

const IQ2_MAG: [i32; 3] = [8, 25, 43];
/// An `IQ1` value is -1, 0 or 1 plus or minus 1/8, in eighths.
const IQ1_MAG: [i32; 3] = [1, 7, 9];

const fn mag3<const ONE: bool>() -> [i32; 3] {
    if ONE { IQ1_MAG } else { IQ2_MAG }
}

/// Added to every value so that it becomes unsigned for `maddubs`.
#[cfg(target_arch = "x86_64")]
const fn off3<const ONE: bool>() -> i16 {
    mag3::<ONE>()[2] as i16
}

const IQ3XXS_MAG: [i32; 8] = [4, 12, 20, 28, 36, 44, 52, 62];

/// The x86 kernels compute with `value + 15` (`IQ3_S`) or `(value + 62) / 2` (`IQ3_XXS`, whose values are all
/// even): 8 products of such values less their offset fit i16 (`8 * 31 * 128`).
#[cfg(target_arch = "x86_64")]
const fn iq3_off<const S: bool>() -> i16 {
    if S { 15 } else { 31 }
}

/// Signed grid value of 4-bit code `n`.
const fn iq3_value<const S: bool>(n: usize) -> i32 {
    if S {
        2 * n as i32 - 15
    } else if n < 8 {
        -IQ3XXS_MAG[7 - n]
    } else {
        IQ3XXS_MAG[n - 8]
    }
}

const fn iq3_d_mul<const S: bool>() -> f32 {
    if S { 1.0 } else { 0.25 }
}

/// Signed `IQ1` or `IQ2` value by `magnitude code | sign << 2`.
#[cfg(target_arch = "aarch64")]
const fn values3<const ONE: bool>() -> [i8; 16] {
    let mut t = [0; 16];
    let mut m = 0;
    while m < 3 {
        t[m] = mag3::<ONE>()[m] as i8;
        t[m | 4] = -mag3::<ONE>()[m] as i8;
        m += 1;
    }
    t
}
#[cfg(target_arch = "aarch64")]
pub(crate) const IQ1_VALUES: [i8; 16] = values3::<true>();
#[cfg(target_arch = "aarch64")]
pub(crate) const IQ2_VALUES: [i8; 16] = values3::<false>();

/// Signed `IQ3` value by 4-bit code.
#[cfg(target_arch = "aarch64")]
const fn iq3_values<const S: bool>() -> [i8; 16] {
    let mut t = [0; 16];
    let mut n = 0;
    while n < 16 {
        t[n] = iq3_value::<S>(n) as i8;
        n += 1;
    }
    t
}
#[cfg(target_arch = "aarch64")]
pub(crate) const IQ3XXS_VALUES: [i8; 16] = iq3_values::<false>();
#[cfg(target_arch = "aarch64")]
pub(crate) const IQ3S_VALUES: [i8; 16] = iq3_values::<true>();

/// Grid entries as code bytes (`iq1`: with the signs, by `iq1_index`), and sign bytes spread to 8 bytes of 0/1.
struct Codes {
    iq1: Vec<u64>,
    iq2xxs: Vec<u64>,
    iq2xs: Vec<u64>,
    iq2s: Vec<u64>,
    iq3xxs: Vec<u32>,
    iq3s: Vec<u32>,
    spread: Vec<u64>,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let two = |g: &[u64]| -> Vec<u64> {
            let code = |m: u8| IQ2_MAG.iter().position(|&v| v == m as i32).expect("IQ2 grid value") as u8;
            g.iter().map(|v| u64::from_le_bytes(v.to_le_bytes().map(code))).collect()
        };
        // Code of the positive value; the negative one is its bitwise complement in 4 bits.
        let three = |g: &[u32], mag: &dyn Fn(usize) -> i32| -> Vec<u32> {
            let code = |m: u8| 8 + (0..8).position(|k| mag(k) == m as i32).expect("IQ3 grid value") as u8;
            g.iter().map(|v| u32::from_le_bytes(v.to_le_bytes().map(code))).collect()
        };
        let spread: Vec<u64> = (0..256u64).map(|s| (0..8).fold(0, |a, j| a | ((s >> j) & 1) << (8 * j))).collect();
        // 0 is the code of 1/8, 1 of 7/8 and 2 of 9/8; the sign is bit 2.
        let one = |i: usize| {
            let [plus, minus] = IQ1_BITS[i & 2047].map(|m| spread[m as usize]);
            if i >> 11 == 0 { 2 * plus | 5 * minus } else { plus | 6 * minus | 4 * (spread[255] ^ plus ^ minus) }
        };
        Codes {
            iq1: (0..4096).map(one).collect(),
            iq2xxs: two(&IQ2XXS_GRID),
            iq2xs: two(&IQ2XS_GRID),
            iq2s: two(&IQ2S_GRID),
            iq3xxs: three(&IQ3XXS_GRID, &|k| IQ3XXS_MAG[k]),
            iq3s: three(&IQ3S_GRID, &|k| 2 * k as i32 + 1),
            spread,
        }
    })
}

/// Stores the 3-bit codes of one row, given as bytes in the order of the file.
fn put_codes<const ONE: bool>(codes: &[u64; 32], t: &mut Tile4x256U3<ONE>, r: usize) {
    if BY_LANE {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2() {
            // SAFETY: AVX2 checked.
            return unsafe { crate::simd::bytes_by_lane_avx2(codes, &mut t.qs[r], &mut t.neg[r]) };
        }
        let code = |s: usize, j: usize| (codes[2 * s + j / 2] >> (32 * (j % 2))) as u32;
        return codes3_by_lane(code, &mut t.qs[r], &mut t.neg[r]);
    }
    let (mut qs, mut neg) = ([0u64; 8], [0u64; 4]);
    for (i, c) in codes.iter().enumerate() {
        let (ib, l) = (i / 4, i % 4);
        qs[ib / 4 * 4 + l] |= (c & 0x0303_0303_0303_0303) << (2 * (ib % 4));
        neg[l] |= ((c >> 2) & 0x0101_0101_0101_0101) << ib;
    }
    for (o, v) in t.qs[r].chunks_exact_mut(8).zip(qs) {
        o.copy_from_slice(&v.to_le_bytes());
    }
    for (o, v) in t.neg[r].chunks_exact_mut(8).zip(neg) {
        o.copy_from_slice(&v.to_le_bytes());
    }
}

/// Unpacks one GGUF block (`F` = 0 `IQ2_XXS`, 1 `IQ2_XS`, 2 `IQ2_S`) into row `r` of `t`.
pub fn unpack_iq2_block<const F: u8>(blk: &[u8], t: &mut Tile4x256IQ2U, r: usize) {
    let cd = codes();
    t.d_f16[r] = u16::from_le_bytes([blk[0], blk[1]]);
    let b = &blk[2..];
    let mut row = [0u64; 32];
    for ib in 0..8 {
        let aux = if F == 0 { u32::from_le_bytes([b[ib * 8 + 4], b[ib * 8 + 5], b[ib * 8 + 6], b[ib * 8 + 7]]) } else { 0 };
        for l in 0..4 {
            let (g, s) = match F {
                0 => (cd.iq2xxs[b[ib * 8 + l] as usize], KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize]),
                1 => {
                    let v = u16::from_le_bytes([b[ib * 8 + 2 * l], b[ib * 8 + 2 * l + 1]]) as usize;
                    (cd.iq2xs[v & 511], KSIGNS_IQ2XS[v >> 9])
                }
                _ => {
                    let hi = ((b[64 + ib] >> (2 * l)) & 3) as usize;
                    (cd.iq2s[b[ib * 4 + l] as usize | hi << 8], b[32 + ib * 4 + l])
                }
            };
            row[ib * 4 + l] = g | cd.spread[s as usize] << 2;
        }
        t.sc[r][ib] = match F {
            0 => (aux >> 28) as u8 * 0x11,
            1 => b[64 + ib],
            _ => b[72 + ib],
        };
    }
    put_codes(&row, t, r);
}

/// Unpacks one GGUF `IQ1_S` or `IQ1_M` (`M`) block into row `r` of `t`.
pub fn unpack_iq1_block<const M: bool>(blk: &[u8], t: &mut Tile4x256IQ1U, r: usize) {
    let cd = codes();
    t.d_f16[r] = if M { iq1m_d(blk) } else { u16::from_le_bytes([blk[0], blk[1]]) };
    let b = if M { blk } else { &blk[2..] };
    let mut row = [0u64; 32];
    for ib in 0..8 {
        for l in 0..4 {
            row[ib * 4 + l] = cd.iq1[iq1_index::<M>(b, ib, l)];
        }
        let [lo, hi] = iq1_scales::<M>(b, ib);
        t.sc[r][ib] = lo | hi << 4;
    }
    put_codes(&row, t, r);
}

/// Unpacks one GGUF `IQ3_XXS` / `IQ3_S` block into row `r` of `t`.
pub fn unpack_iq3_block<const S: bool>(blk: &[u8], t: &mut Tile4x256IQ3U<S>, r: usize) {
    let cd = codes();
    t.d_f16[r] = u16::from_le_bytes([blk[0], blk[1]]);
    let b = &blk[2..];
    let mut qs = [0u64; 16];
    let mut lanes = [0u64; 32];
    t.sc[r] = [0; 4];
    for ib in 0..8 {
        let o = if S { 72 } else { 64 } + 4 * ib;
        let aux = u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        for l in 0..4 {
            let g = |k: usize| {
                let q = b[ib * 8 + k] as usize;
                if S { cd.iq3s[q | (((b[64 + ib] >> k) & 1) as usize) << 8] } else { cd.iq3xxs[q] }
            };
            let s = if S { (aux >> (8 * l)) as u8 } else { KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] };
            let n = (g(2 * l) as u64 | (g(2 * l + 1) as u64) << 32) ^ (cd.spread[s as usize] * 15);
            if BY_LANE {
                lanes[ib * 4 + l] = n;
            } else {
                qs[ib / 2 * 4 + l] |= n << (4 * (ib % 2));
            }
        }
        let s = if S { (b[104 + ib / 2] >> (4 * (ib % 2))) & 15 } else { (aux >> 28) as u8 };
        t.sc[r][ib / 2] |= s << (4 * (ib % 2));
    }
    if BY_LANE {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::has_avx2() {
            // SAFETY: AVX2 checked.
            return unsafe { crate::simd::nibbles_by_lane_avx2(&lanes, &mut t.qs[r]) };
        }
        t.qs[r] = [0; 128];
        for (i, n) in lanes.iter().flat_map(|v| v.to_le_bytes()).enumerate() {
            let (at, shift) = nibble_at(i / 16, i % 16);
            t.qs[r][at] |= n << shift;
        }
        return;
    }
    for (o, v) in t.qs[r].chunks_exact_mut(8).zip(qs) {
        o.copy_from_slice(&v.to_le_bytes());
    }
}

/// Scalar reference for [`gemv_iq2u`] (same integer math, same float order).
pub fn gemv_iq2u_scalar<const ONE: bool>(tiles: &[Tile4x256U3<ONE>], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (t, a) in tiles.iter().zip(act) {
        for r in 0..4 {
            let mut isum = 0i32;
            for c in 0..8 {
                for e in 0..32 {
                    let code = if BY_LANE {
                        code3_at(&t.qs[r], &t.neg[r], 2 * c + e / 16, e % 16)
                    } else {
                        (t.qs[r][c / 4 * 32 + e] >> (2 * (c % 4))) & 3 | ((t.neg[r][e] >> c) & 1) << 2
                    };
                    let m = mag3::<ONE>()[(code & 3) as usize];
                    let w = if code & 4 != 0 { -m } else { m };
                    let sc = 2 * ((t.sc[r][c] >> (e / 16 * 4)) & 15) as i32 + 1;
                    isum += sc * w * a.qs[c * 32 + e] as i32;
                }
            }
            sum[r] += (f16_to_f32(t.d_f16[r]) * 0.125 * a.d) * isum as f32;
        }
    }
    sum
}

/// Scalar reference for [`gemv_iq3u`] (same integer math, same float order).
pub fn gemv_iq3u_scalar<const S: bool>(tiles: &[Tile4x256IQ3U<S>], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (t, a) in tiles.iter().zip(act) {
        for r in 0..4 {
            let mut isum = 0i32;
            for c in 0..8 {
                let sc = 2 * ((t.sc[r][c / 2] >> (4 * (c % 2))) & 15) as i32 + 1;
                for e in 0..32 {
                    let (at, shift) = if BY_LANE { nibble_at(2 * c + e / 16, e % 16) } else { (c / 2 * 32 + e, 4 * (c % 2)) };
                    let n = (t.qs[r][at] >> shift) & 15;
                    isum += sc * iq3_value::<S>(n as usize) * a.qs[c * 32 + e] as i32;
                }
            }
            sum[r] += (f16_to_f32(t.d_f16[r]) * iq3_d_mul::<S>() * a.d) * isum as f32;
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8k` over unpacked `IQ1` or `IQ2` tiles.
#[inline(always)]
pub fn gemv_iq2u<const ONE: bool>(tiles: &[Tile4x256U3<ONE>], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        assert!(act.len() >= tiles.len());
        if has_avx512_vnni() {
            return unsafe { gemv_iq2u_vnni(tiles, act) };
        }
        return unsafe { gemv_iq2u_avx2(tiles, act) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_iq2u_scalar(tiles, act)
}

/// 4 dot products `W[4 rows, :] * x_q8k` over unpacked `IQ3` tiles.
#[inline(always)]
pub fn gemv_iq3u<const S: bool>(tiles: &[Tile4x256IQ3U<S>], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        assert!(act.len() >= tiles.len());
        if has_avx512_vnni() {
            return unsafe { gemv_iq3u_vnni(tiles, act) };
        }
        return unsafe { gemv_iq3u_avx2(tiles, act) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemv_q8k_arm(tiles, act);
    }
    gemv_iq3u_scalar(tiles, act)
}

/// `value + off3` by `magnitude code | sign << 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_table<const ONE: bool>() -> __m256i {
    let mut t = [0u8; 16];
    for m in 0..3 {
        t[m] = (off3::<ONE>() as i32 + mag3::<ONE>()[m]) as u8;
        t[m | 4] = (off3::<ONE>() as i32 - mag3::<ONE>()[m]) as u8;
    }
    _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr() as *const __m128i))
}

/// What `iq3_off` describes, by 4-bit code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq3_table<const S: bool>() -> __m256i {
    let mut t = [0u8; 16];
    for (n, v) in t.iter_mut().enumerate() {
        *v = if S { iq3_value::<S>(n) + 15 } else { (iq3_value::<S>(n) + 62) / 2 } as u8;
    }
    _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr() as *const __m128i))
}

/// The 16 scales `2s + 1` of each row as bytes, even sub-blocks first.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_scales<const ONE: bool>(t: &Tile4x256U3<ONE>) -> [__m128i; 4] {
    let m = _mm256_set1_epi8(0x0F);
    let raw = _mm256_loadu_si256(t.sc.as_ptr() as *const __m256i);
    let (lo, hi) = (_mm256_and_si256(raw, m), _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m));
    let odd = |v: __m256i| _mm256_add_epi8(_mm256_add_epi8(v, v), _mm256_set1_epi8(1));
    let (a, b) = (odd(_mm256_unpacklo_epi64(lo, hi)), odd(_mm256_unpackhi_epi64(lo, hi)));
    [
        _mm256_castsi256_si128(a),
        _mm256_castsi256_si128(b),
        _mm256_extracti128_si256::<1>(a),
        _mm256_extracti128_si256::<1>(b),
    ]
}

/// The scales `2s + 1` of each row as bytes, doubled for `IQ3_XXS`. A chunk is two sub-blocks of the lanes,
/// so the 8 scales stand twice.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq3_scales<const S: bool>(t: &Tile4x256IQ3U<S>) -> [__m128i; 4] {
    let m = _mm_set1_epi8(0x0F);
    let raw = _mm_loadu_si128(t.sc.as_ptr() as *const __m128i);
    let (lo, hi) = (_mm_and_si128(raw, m), _mm_and_si128(_mm_srli_epi16::<4>(raw), m));
    let odd = |v: __m128i| {
        let v = _mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1));
        if S { v } else { _mm_add_epi8(v, v) }
    };
    let (a, b) = (odd(_mm_unpacklo_epi8(lo, hi)), odd(_mm_unpackhi_epi8(lo, hi)));
    [_mm_unpacklo_epi64(a, a), _mm_unpackhi_epi64(a, a), _mm_unpacklo_epi64(b, b), _mm_unpackhi_epi64(b, b)]
}

/// `value + off3` of one row by lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_values_avx2<const ONE: bool>(t: &Tile4x256U3<ONE>, r: usize, tbl: __m256i) -> [[__m256i; 4]; 2] {
    let c = split3_avx2(&t.qs[r], &t.neg[r]);
    let v = |h: usize, j: usize| _mm256_shuffle_epi8(tbl, c[h][j]);
    [[v(0, 0), v(0, 1), v(0, 2), v(0, 3)], [v(1, 0), v(1, 1), v(1, 2), v(1, 3)]]
}

/// Scaled sums of one half row. Two `IQ2` products less their offset fit i16 (`4 * 43 * 127`), four do not.
/// `IQ1` has room for all four (`8 * 18 * 128`); `off[0]` is then the offset of all.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_dot_avx2<const ONE: bool>(u: &[__m256i; 4], x: &[__m256i; 4], off: &[__m256i; 2], scale: __m256i) -> __m256i {
    let p = _mm256_add_epi16(_mm256_maddubs_epi16(u[0], x[0]), _mm256_maddubs_epi16(u[1], x[1]));
    let q = _mm256_add_epi16(_mm256_maddubs_epi16(u[2], x[2]), _mm256_maddubs_epi16(u[3], x[3]));
    if ONE {
        return _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(p, q), off[0]), scale);
    }
    let p = _mm256_madd_epi16(_mm256_sub_epi16(p, off[0]), scale);
    _mm256_add_epi32(p, _mm256_madd_epi16(_mm256_sub_epi16(q, off[1]), scale))
}

/// `(d / 8 * a) * isum` of the four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq2_value4<const ONE: bool>(t: &Tile4x256U3<ONE>, ad: f32, isum: __m128i) -> __m128 {
    let d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(t.d_f16.as_ptr() as *const __m128i)), _mm_set1_ps(0.125));
    _mm_mul_ps(_mm_mul_ps(d4, _mm_set1_ps(ad)), _mm_cvtepi32_ps(isum))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_iq2u_avx2<const ONE: bool>(tiles: &[Tile4x256U3<ONE>], act: &[Q8KBlock]) -> [f32; 4] {
    let tbl = iq2_table::<ONE>();
    let k = _mm256_set1_epi16(off3::<ONE>());
    let mut acc = _mm_setzero_ps();
    for (t, a) in tiles.iter().zip(act) {
        prefetch_next_tile(t);
        let (x, pairs) = lane_acts_avx2(a);
        // No `map` here: it stays a call, and vectors would pass through memory.
        let off = |h: usize| {
            let first = if ONE { _mm256_add_epi16(pairs[h][0], pairs[h][1]) } else { pairs[h][0] };
            [_mm256_mullo_epi16(first, k), _mm256_mullo_epi16(pairs[h][1], k)]
        };
        let off = [off(0), off(1)];
        let scales = iq2_scales(t);
        let mut isum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let u = iq2_values_avx2(t, r, tbl);
            let scale = lane_scales_avx2(scales[r]);
            let lo = iq2_dot_avx2::<ONE>(&u[0], &x[0], &off[0], scale[0]);
            isum[r] = _mm256_add_epi32(lo, iq2_dot_avx2::<ONE>(&u[1], &x[1], &off[1], scale[1]));
        }
        acc = _mm_add_ps(acc, iq2_value4(t, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3])));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// `value + off3` of one row by lanes, and its scales as i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn iq2_row_vnni<const ONE: bool>(t: &Tile4x256U3<ONE>, r: usize, tbl: __m512i, idx: __m512i, scales: &[__m128i; 4]) -> ([__m512i; 4], __m512i) {
    let c = split3_vnni(&t.qs[r], &t.neg[r]);
    let v = |j: usize| _mm512_shuffle_epi8(tbl, c[j]);
    ([v(0), v(1), v(2), v(3)], _mm512_shuffle_epi8(_mm512_broadcast_i32x4(scales[r]), idx))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_iq2u_vnni<const ONE: bool>(tiles: &[Tile4x256U3<ONE>], act: &[Q8KBlock]) -> [f32; 4] {
    let (tbl, idx) = (_mm512_broadcast_i64x4(iq2_table::<ONE>()), lane_index_vnni());
    let mut acc = _mm_setzero_ps();
    for (t, a) in tiles.iter().zip(act) {
        prefetch_next_tile(t);
        let (x, sums) = lane_acts_vnni(a);
        let neg = _mm512_mullo_epi32(sums, _mm512_set1_epi32(-(off3::<ONE>() as i32)));
        let scales = iq2_scales(t);
        let mut isum = [neg; 4];
        for r in 0..4 {
            let (u, scale) = iq2_row_vnni(t, r, tbl, idx, &scales);
            isum[r] = lane_dot_vnni(&u, &x, neg, scale);
        }
        acc = _mm_add_ps(acc, iq2_value4(t, a.d, hsum4_epi32_avx512(&isum)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// The unsigned values of half `h` of one row by lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq3_values_avx2<const S: bool>(t: &Tile4x256IQ3U<S>, r: usize, h: usize, tbl: __m256i) -> [__m256i; 4] {
    let m = _mm256_set1_epi8(0x0F);
    let p = t.qs[r].as_ptr().add(32 * h);
    let (a, b) = (_mm256_loadu_si256(p as *const __m256i), _mm256_loadu_si256(p.add(64) as *const __m256i));
    let v = |n: __m256i| _mm256_shuffle_epi8(tbl, _mm256_and_si256(n, m));
    [v(a), v(_mm256_srli_epi16::<4>(a)), v(b), v(_mm256_srli_epi16::<4>(b))]
}

/// Scaled sums of one half row. The sum may wrap in i16, less its offset it fits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq3_dot_avx2(u: &[__m256i; 4], x: &[__m256i; 4], off: __m256i, scale: __m256i) -> __m256i {
    let p = _mm256_add_epi16(_mm256_maddubs_epi16(u[0], x[0]), _mm256_maddubs_epi16(u[1], x[1]));
    let q = _mm256_add_epi16(_mm256_maddubs_epi16(u[2], x[2]), _mm256_maddubs_epi16(u[3], x[3]));
    _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(p, q), off), scale)
}

/// `(d * a) * isum` of the four rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq3_value4<const S: bool>(t: &Tile4x256IQ3U<S>, ad: f32, isum: __m128i) -> __m128 {
    let d4 = _mm_cvtph_ps(_mm_loadl_epi64(t.d_f16.as_ptr() as *const __m128i));
    let d4 = _mm_mul_ps(d4, _mm_set1_ps(iq3_d_mul::<S>()));
    _mm_mul_ps(_mm_mul_ps(d4, _mm_set1_ps(ad)), _mm_cvtepi32_ps(isum))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_iq3u_avx2<const S: bool>(tiles: &[Tile4x256IQ3U<S>], act: &[Q8KBlock]) -> [f32; 4] {
    let tbl = iq3_table::<S>();
    let k = _mm256_set1_epi16(iq3_off::<S>());
    let mut acc = _mm_setzero_ps();
    for (t, a) in tiles.iter().zip(act) {
        prefetch_next_tile(t);
        let (x, pairs) = lane_acts_avx2(a);
        let off = |h: usize| _mm256_mullo_epi16(_mm256_add_epi16(pairs[h][0], pairs[h][1]), k);
        let off = [off(0), off(1)];
        let scales = iq3_scales(t);
        let mut isum = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            let scale = lane_scales_avx2(scales[r]);
            let lo = iq3_dot_avx2(&iq3_values_avx2(t, r, 0, tbl), &x[0], off[0], scale[0]);
            let hi = iq3_dot_avx2(&iq3_values_avx2(t, r, 1, tbl), &x[1], off[1], scale[1]);
            isum[r] = _mm256_add_epi32(lo, hi);
        }
        acc = _mm_add_ps(acc, iq3_value4(t, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3])));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// The unsigned values of one row by lanes, and its scales as i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn iq3_row_vnni<const S: bool>(
    t: &Tile4x256IQ3U<S>,
    r: usize,
    tbl: __m512i,
    idx: __m512i,
    scales: &[__m128i; 4],
) -> ([__m512i; 4], __m512i) {
    let m = _mm512_set1_epi8(0x0F);
    let p = t.qs[r].as_ptr();
    let (a, b) = (_mm512_loadu_si512(p as *const __m512i), _mm512_loadu_si512(p.add(64) as *const __m512i));
    let v = |n: __m512i| _mm512_shuffle_epi8(tbl, _mm512_and_si512(n, m));
    let u = [v(a), v(_mm512_srli_epi16::<4>(a)), v(b), v(_mm512_srli_epi16::<4>(b))];
    (u, _mm512_shuffle_epi8(_mm512_broadcast_i32x4(scales[r]), idx))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_iq3u_vnni<const S: bool>(tiles: &[Tile4x256IQ3U<S>], act: &[Q8KBlock]) -> [f32; 4] {
    let (tbl, idx) = (_mm512_broadcast_i64x4(iq3_table::<S>()), lane_index_vnni());
    let mut acc = _mm_setzero_ps();
    for (t, a) in tiles.iter().zip(act) {
        prefetch_next_tile(t);
        let (x, sums) = lane_acts_vnni(a);
        let neg = _mm512_mullo_epi32(sums, _mm512_set1_epi32(-(iq3_off::<S>() as i32)));
        let scales = iq3_scales(t);
        let mut isum = [neg; 4];
        for r in 0..4 {
            let (u, scale) = iq3_row_vnni(t, r, tbl, idx, &scales);
            isum[r] = lane_dot_vnni(&u, &x, neg, scale);
        }
        acc = _mm_add_ps(acc, iq3_value4(t, a.d, hsum4_epi32_avx512(&isum)));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Block-major batched GEMM: each tile is decoded once for all tokens, with the integer sums and
/// float order of [`gemv_iq2u`] (decode bits for every token).
pub fn gemm_iq2u_batch_flat<const ONE: bool>(
    tiles: &[Tile4x256U3<ONE>],
    bpr: usize,
    b_cnt: usize,
    acts: &[Q8KBlock],
    out: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        let n_rg = tiles.len() / bpr;
        assert!(n_rg * bpr == tiles.len() && out.len() >= n_rg * b_cnt && acts.len() >= bpr * b_cnt);
        if has_avx512_vnni() {
            return unsafe { gemm_iq2u_batch_flat_vnni(tiles, bpr, b_cnt, acts, out) };
        }
        return unsafe { gemm_iq2u_batch_flat_avx2(tiles, bpr, b_cnt, acts, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts, out);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts, out, gemv_iq2u::<ONE>);
}

/// As [`gemm_iq2u_batch_flat`], over unpacked `IQ3` tiles.
pub fn gemm_iq3u_batch_flat<const S: bool>(
    tiles: &[Tile4x256IQ3U<S>],
    bpr: usize,
    b_cnt: usize,
    acts: &[Q8KBlock],
    out: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        let n_rg = tiles.len() / bpr;
        assert!(n_rg * bpr == tiles.len() && out.len() >= n_rg * b_cnt && acts.len() >= bpr * b_cnt);
        if has_avx512_vnni() {
            return unsafe { gemm_iq3u_batch_flat_vnni(tiles, bpr, b_cnt, acts, out) };
        }
        return unsafe { gemm_iq3u_batch_flat_avx2(tiles, bpr, b_cnt, acts, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts, out);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts, out, gemv_iq3u::<S>);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_iq2u_batch_flat_avx2<const ONE: bool>(
    tiles: &[Tile4x256U3<ONE>],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (tbl, z) = (iq2_table::<ONE>(), _mm256_setzero_si256());
    lane_batch!(off3::<ONE>(), tiles, bpr, b_cnt, acts_flat, out_batch, |t, acts, out| {
        let scales = iq2_scales(t);
        let (mut u, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            u[r] = iq2_values_avx2(t, r, tbl);
            scale[r] = lane_scales_avx2(scales[r]);
        }
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                let at = |v: &[i16; 32]| _mm256_load_si256((v.as_ptr() as *const __m256i).add(h));
                let off = if ONE { [at(&a.off4), z] } else { [at(&a.off2[0]), at(&a.off2[1])] };
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], iq2_dot_avx2::<ONE>(&u[r][h], &x, &off, scale[r][h]));
                }
            }
            let v = iq2_value4(t, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_iq2u_batch_flat_vnni<const ONE: bool>(
    tiles: &[Tile4x256U3<ONE>],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (tbl, idx, z) = (_mm512_broadcast_i64x4(iq2_table::<ONE>()), lane_index_vnni(), _mm512_setzero_si512());
    lane_batch!(off3::<ONE>(), tiles, bpr, b_cnt, acts_flat, out_batch, |t, acts, out| {
        let scales = iq2_scales(t);
        let mut rows = [([z; 4], z); 4];
        for r in 0..4 {
            rows[r] = iq2_row_vnni(t, r, tbl, idx, &scales);
        }
        for (a, o) in acts.iter().zip(out) {
            let (x, neg) = (a.both(), _mm512_load_si512(a.neg.as_ptr() as *const __m512i));
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = lane_dot_vnni(&rows[r].0, &x, neg, rows[r].1);
            }
            let v = iq2_value4(t, a.d, hsum4_epi32_avx512(&isum));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_iq3u_batch_flat_avx2<const S: bool>(
    tiles: &[Tile4x256IQ3U<S>],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (tbl, z) = (iq3_table::<S>(), _mm256_setzero_si256());
    lane_batch!(iq3_off::<S>(), tiles, bpr, b_cnt, acts_flat, out_batch, |t, acts, out| {
        let scales = iq3_scales(t);
        let (mut u, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            u[r] = [iq3_values_avx2(t, r, 0, tbl), iq3_values_avx2(t, r, 1, tbl)];
            scale[r] = lane_scales_avx2(scales[r]);
        }
        for (a, o) in acts.iter().zip(out) {
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                let off = _mm256_load_si256((a.off4.as_ptr() as *const __m256i).add(h));
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], iq3_dot_avx2(&u[r][h], &x, off, scale[r][h]));
                }
            }
            let v = iq3_value4(t, a.d, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_iq3u_batch_flat_vnni<const S: bool>(
    tiles: &[Tile4x256IQ3U<S>],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let (tbl, idx, z) = (_mm512_broadcast_i64x4(iq3_table::<S>()), lane_index_vnni(), _mm512_setzero_si512());
    lane_batch!(iq3_off::<S>(), tiles, bpr, b_cnt, acts_flat, out_batch, |t, acts, out| {
        let scales = iq3_scales(t);
        let mut rows = [([z; 4], z); 4];
        for r in 0..4 {
            rows[r] = iq3_row_vnni(t, r, tbl, idx, &scales);
        }
        for (a, o) in acts.iter().zip(out) {
            let (x, neg) = (a.both(), _mm512_load_si512(a.neg.as_ptr() as *const __m512i));
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = lane_dot_vnni(&rows[r].0, &x, neg, rows[r].1);
            }
            let v = iq3_value4(t, a.d, hsum4_epi32_avx512(&isum));
            _mm_storeu_ps(o.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(o.as_ptr()), v));
        }
    });
}

impl<const ONE: bool> TileFormat for Tile4x256U3<ONE> {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_iq2u(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8k(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8KBlock],
        _acts_t_flat: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_iq2u_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl<const S: bool> TileFormat for Tile4x256IQ3U<S> {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_iq3u::<S>(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8k(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8KBlock],
        _acts_t_flat: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_iq3u_batch_flat::<S>(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}
