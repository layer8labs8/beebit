//! The weight order of the x86 `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and unpacked `IQ2` and `IQ3` kernels.
//!
//! These formats have one scale per 16 values (`Q4_K`, `Q5_K`, `IQ3`, `IQ4_XS`: 32, two neighbours with the same one). Their tiles are rearranged so that a sub-block stays in
//! one 32-bit lane: values `4j .. 4j + 4` of sub-block `s` are the lane `4 (s % 2) + s % 8 / 2` of vector
//! `[s / 8][j]`, and the activations are put in the same order. A lane sums 16 products before its one
//! multiplication by the scale. The scales are stored even sub-blocks first (`Q6_K`: lane by lane). ARM keeps the file's order.

#[cfg(target_arch = "x86_64")]
use super::*;

pub(crate) const BY_LANE: bool = cfg!(target_arch = "x86_64");

/// Byte (`0..32`) of value `e` (`0..16`) of sub-block `s` in the vector `[s / 8][e / 4]`.
#[inline(always)]
pub(crate) fn lane_byte(s: usize, e: usize) -> usize {
    16 * (s % 2) + 4 * (s % 8 / 2) + e % 4
}

/// Place of the scale of sub-block `s`.
#[inline(always)]
pub(crate) fn lane_scale(s: usize) -> usize {
    s / 2 + 8 * (s % 2)
}

/// Moves the bit pairs of a row to their lanes: a 4 x 4 transpose in every 16 bytes, byte `4j + b`,
/// pair `c` goes to byte `4c + b`, pair `j`.
pub(crate) fn pairs_by_lane(qs: &[u8], out: &mut [u8; 64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 checked, the length is checked inside.
        return unsafe { pairs_by_lane_avx2(qs, out) };
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pairs_by_lane_avx2(qs: &[u8], out: &mut [u8; 64]) {
    assert_eq!(qs.len(), 64);
    let shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let low = _mm256_set1_epi8(3);
    for h in 0..2 {
        let q = _mm256_loadu_si256(qs.as_ptr().add(32 * h) as *const __m256i);
        let part = |v: __m256i| _mm256_and_si256(_mm256_srlv_epi32(v, shift), low);
        let a = part(_mm256_shuffle_epi32::<0x00>(q));
        let b = _mm256_slli_epi32::<2>(part(_mm256_shuffle_epi32::<0x55>(q)));
        let c = _mm256_slli_epi32::<4>(part(_mm256_shuffle_epi32::<0xAA>(q)));
        let d = _mm256_slli_epi32::<6>(part(_mm256_shuffle_epi32::<0xFF>(q)));
        let v = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
        _mm256_storeu_si256(out.as_mut_ptr().add(32 * h) as *mut __m256i, v);
    }
}

/// [`codes3_by_lane`] of the codes of a GGUF `Q3_K` row: high bits `hm`, bit pairs `qs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn q3k_codes_by_lane_avx2(hm: &[u8], qs: &[u8], out: &mut [u8; 64], hi: &mut [u8; 32]) {
    assert!(hm.len() == 32 && qs.len() == 64);
    let m = _mm256_loadu_si256(hm.as_ptr() as *const __m256i);
    let pair = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let bit = _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3);
    let (low, one) = (_mm256_set1_epi8(3), _mm256_set1_epi8(1));
    let mut v = [[_mm256_setzero_si256(); 4]; 2];
    for (h, v) in v.iter_mut().enumerate() {
        let q = _mm256_loadu_si256(qs.as_ptr().add(32 * h) as *const __m256i);
        let bit = _mm256_add_epi32(bit, _mm256_set1_epi32(4 * h as i32));
        let code = |q: __m256i, m: __m256i| {
            let two = _mm256_and_si256(_mm256_srlv_epi32(q, pair), low);
            let top = _mm256_and_si256(_mm256_srlv_epi32(m, bit), one);
            _mm256_or_si256(two, _mm256_slli_epi32::<2>(top))
        };
        *v = [
            code(_mm256_shuffle_epi32::<0x00>(q), _mm256_shuffle_epi32::<0x00>(m)),
            code(_mm256_shuffle_epi32::<0x55>(q), _mm256_shuffle_epi32::<0x55>(m)),
            code(_mm256_shuffle_epi32::<0xAA>(q), _mm256_shuffle_epi32::<0xAA>(m)),
            code(_mm256_shuffle_epi32::<0xFF>(q), _mm256_shuffle_epi32::<0xFF>(m)),
        ];
    }
    store3_avx2(&v, out, hi);
}

/// Byte and shift of the 4-bit code `e` of sub-block `s`: vector `[h][j]` is nibble `j % 2` of the 32 bytes
/// at `64 * (j / 2) + 32 * h`.
#[inline(always)]
pub(crate) fn nibble_at(s: usize, e: usize) -> (usize, usize) {
    (64 * (e / 8) + 32 * (s / 8) + lane_byte(s, e), 4 * (e / 4 % 2))
}

/// Stores 4-bit codes, given as bytes, 16 per sub-block, where [`nibble_at`] says.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn nibbles_by_lane_avx2(codes: &[u64; 32], out: &mut [u8; 128]) {
    store4_avx2(&codes_by_lane_avx2(codes), out);
}

/// The nibbles of a GGUF `IQ4_XS` row (16 bytes per 32 values, low nibbles first) where [`nibble_at`] says.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn iq4_by_lane_avx2(src: &[u8], out: &mut [u8; 128]) {
    assert_eq!(src.len(), 128);
    let m = _mm_set1_epi8(0x0F);
    let at = |c: usize| {
        let b = _mm_loadu_si128(src.as_ptr().add(16 * c) as *const __m128i);
        _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(b), m), _mm_and_si128(b, m))
    };
    let v = [
        transpose4_avx2([at(0), at(1), at(2), at(3)]),
        transpose4_avx2([at(4), at(5), at(6), at(7)]),
    ];
    store4_avx2(&v, out);
}

/// Stores the vectors `[h][j]` of 4-bit codes where [`nibble_at`] says.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn store4_avx2(v: &[[__m256i; 4]; 2], out: &mut [u8; 128]) {
    for (h, v) in v.iter().enumerate() {
        for k in 0..2 {
            let w = _mm256_or_si256(v[2 * k], _mm256_slli_epi32::<4>(v[2 * k + 1]));
            _mm256_storeu_si256(out.as_mut_ptr().add(64 * k + 32 * h) as *mut __m256i, w);
        }
    }
}

/// [`codes3_by_lane`] of codes given as bytes, 16 per sub-block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bytes_by_lane_avx2(codes: &[u64; 32], out: &mut [u8; 64], hi: &mut [u8; 32]) {
    store3_avx2(&codes_by_lane_avx2(codes), out, hi);
}

/// The vectors `[h][j]` of codes given as bytes, 16 per sub-block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn codes_by_lane_avx2(codes: &[u64; 32]) -> [[__m256i; 4]; 2] {
    let mut v = [[_mm256_setzero_si256(); 4]; 2];
    for (h, v) in v.iter_mut().enumerate() {
        // Sub-blocks `8h + 2k` and `8h + 2k + 1` side by side: a 4 x 4 transpose in each half.
        let at = |k: usize| _mm256_loadu_si256(codes.as_ptr().add(16 * h + 4 * k) as *const __m256i);
        *v = transpose4_avx2([at(0), at(1), at(2), at(3)]);
    }
    v
}

/// A 4 x 4 transpose of 32-bit lanes in each half.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn transpose4_avx2(v: [__m256i; 4]) -> [__m256i; 4] {
    let (ab, cd) = (_mm256_unpacklo_epi32(v[0], v[1]), _mm256_unpacklo_epi32(v[2], v[3]));
    let (ab2, cd2) = (_mm256_unpackhi_epi32(v[0], v[1]), _mm256_unpackhi_epi32(v[2], v[3]));
    [
        _mm256_unpacklo_epi64(ab, cd),
        _mm256_unpackhi_epi64(ab, cd),
        _mm256_unpacklo_epi64(ab2, cd2),
        _mm256_unpackhi_epi64(ab2, cd2),
    ]
}

/// Packs the vectors `[h][j]` of codes the way [`codes3_by_lane`] does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store3_avx2(v: &[[__m256i; 4]; 2], out: &mut [u8; 64], hi: &mut [u8; 32]) {
    let low = _mm256_set1_epi8(3);
    let or = |a, b| _mm256_or_si256(a, b);
    for (h, v) in v.iter().enumerate() {
        let w = or(or(v[0], _mm256_slli_epi32::<3>(v[1])), _mm256_slli_epi32::<6>(_mm256_and_si256(v[3], low)));
        _mm256_storeu_si256(out.as_mut_ptr().add(32 * h) as *mut __m256i, w);
    }
    let top = |v: __m256i| _mm256_andnot_si256(low, v);
    let w = or(
        or(v[0][2], _mm256_slli_epi32::<3>(v[1][2])),
        or(_mm256_slli_epi32::<4>(top(v[0][3])), _mm256_slli_epi32::<5>(top(v[1][3]))),
    );
    _mm256_storeu_si256(hi.as_mut_ptr() as *mut __m256i, w);
}

/// Stores 256 codes of 3 bits by lanes in 96 bytes: `code(s, j)` gives the codes `4j .. 4j + 4` of sub-block
/// `s` as bytes. Vectors `[0][0] | [0][1] << 3` and `[1][0] | [1][1] << 3` go to the halves of `qs`,
/// `[0][2] | [1][2] << 3` to `hi`; the vectors `[h][3]` fill the free top bits. So most codes need only
/// a shift and a mask.
pub(crate) fn codes3_by_lane(code: impl Fn(usize, usize) -> u32, qs: &mut [u8; 64], hi: &mut [u8; 32]) {
    for p in 0..8 {
        let v = |h: usize, j: usize| code(8 * h + 2 * (p % 4) + p / 4, j);
        let (a, b) = (v(0, 3), v(1, 3));
        let low = 0x0303_0303;
        let w0 = v(0, 0) | v(0, 1) << 3 | (a & low) << 6;
        let w1 = v(1, 0) | v(1, 1) << 3 | (b & low) << 6;
        let w2 = v(0, 2) | v(1, 2) << 3 | (a & !low) << 4 | (b & !low) << 5;
        qs[4 * p..4 * p + 4].copy_from_slice(&w0.to_le_bytes());
        qs[32 + 4 * p..36 + 4 * p].copy_from_slice(&w1.to_le_bytes());
        hi[4 * p..4 * p + 4].copy_from_slice(&w2.to_le_bytes());
    }
}

/// Code `e` of sub-block `s` stored by [`codes3_by_lane`].
#[inline(always)]
pub(crate) fn code3_at(qs: &[u8; 64], hi: &[u8; 32], s: usize, e: usize) -> u8 {
    let (h, i) = (s / 8, lane_byte(s, e));
    let (q, t) = (qs[32 * h + i], hi[i]);
    match e / 4 {
        3 => q >> 6 | (t >> (4 + h)) & 4,
        2 => (t >> (3 * h)) & 7,
        j => (q >> (3 * j)) & 7,
    }
}

/// The 3-bit codes of a row as the vectors `[h][j]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn split3_avx2(qs: &[u8; 64], hi: &[u8; 32]) -> [[__m256i; 4]; 2] {
    let p = qs.as_ptr() as *const __m256i;
    let (a, b) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
    let c = _mm256_loadu_si256(hi.as_ptr() as *const __m256i);
    let (m3, m4, m7) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4), _mm256_set1_epi8(7));
    let top = |v: __m256i, t: __m256i| {
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<6>(v), m3), _mm256_and_si256(t, m4))
    };
    [
        [
            _mm256_and_si256(a, m7),
            _mm256_and_si256(_mm256_srli_epi16::<3>(a), m7),
            _mm256_and_si256(c, m7),
            top(a, _mm256_srli_epi16::<4>(c)),
        ],
        [
            _mm256_and_si256(b, m7),
            _mm256_and_si256(_mm256_srli_epi16::<3>(b), m7),
            _mm256_and_si256(_mm256_srli_epi16::<3>(c), m7),
            top(b, _mm256_srli_epi16::<5>(c)),
        ],
    ]
}

/// The 3-bit codes of a row, both halves in one vector per `j`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
pub(crate) unsafe fn split3_vnni(qs: &[u8; 64], hi: &[u8; 32]) -> [__m512i; 4] {
    let q = _mm512_loadu_si512(qs.as_ptr() as *const __m512i);
    let t = _mm512_broadcast_i64x4(_mm256_loadu_si256(hi.as_ptr() as *const __m256i));
    let (m3, m4, m7) = (_mm512_set1_epi8(3), _mm512_set1_epi8(4), _mm512_set1_epi8(7));
    let halves = |a: i64, b: i64| _mm512_setr_epi64(a, a, a, a, b, b, b, b);
    let top = _mm512_srlv_epi64(t, halves(4, 5));
    [
        _mm512_and_si512(q, m7),
        _mm512_and_si512(_mm512_srli_epi16::<3>(q), m7),
        _mm512_and_si512(_mm512_srlv_epi64(t, halves(0, 3)), m7),
        // (q >> 6 & 3) | (top & 4)
        _mm512_ternarylogic_epi32::<0xF8>(_mm512_and_si512(_mm512_srli_epi16::<6>(q), m3), top, m4),
    ]
}

/// The four 2-bit values of every byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn split2_avx2(raw: __m256i) -> [__m256i; 4] {
    let m3 = _mm256_set1_epi8(3);
    [
        _mm256_and_si256(raw, m3),
        _mm256_and_si256(_mm256_srli_epi16::<2>(raw), m3),
        _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m3),
        _mm256_and_si256(_mm256_srli_epi16::<6>(raw), m3),
    ]
}

/// Scales of one row for both halves; every 32-bit lane holds its sub-block's scale twice as i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn lane_scales_avx2(sc: __m128i) -> [__m256i; 2] {
    let sc = _mm256_broadcastsi128_si256(sc);
    let idx = _mm256_setr_epi8(
        0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1, 8, -1, 8, -1, 9, -1, 9, -1, 10, -1, 10, -1, 11, -1, 11, -1,
    );
    let four = _mm256_set1_epi16(4);
    [_mm256_shuffle_epi8(sc, idx), _mm256_shuffle_epi8(sc, _mm256_add_epi8(idx, four))]
}

/// Activations of one block by lanes. `OFF` is what the kernel adds to its values to make them unsigned.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct LaneActs {
    /// `[j][half 0, half 1]`.
    pub x: [[i8; 64]; 4],
    /// `OFF` x the sums of neighbour pairs over `j` = 0, 1 and over `j` = 2, 3, and of both.
    pub off2: [[i16; 32]; 2],
    pub off4: [i16; 32],
    /// `-OFF` x the sums of the lanes.
    pub neg: [i32; 16],
    /// Sums of the 16-value sub-blocks in the order of the scales.
    pub sums: [i16; 16],
    pub d: f32,
}

#[cfg(target_arch = "x86_64")]
impl LaneActs {
    pub const ZERO: Self = Self { x: [[0; 64]; 4], off2: [[0; 32]; 2], off4: [0; 32], neg: [0; 16], sums: [0; 16], d: 0.0 };

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn set(&mut self, a: &Q8KBlock, off: i16) {
        let (x, pairs) = lane_acts_avx2(a);
        let k = _mm256_set1_epi16(off);
        let mut lanes = [_mm256_setzero_si256(); 2];
        for h in 0..2 {
            for j in 0..4 {
                _mm256_store_si256((self.x[j].as_mut_ptr() as *mut __m256i).add(h), x[h][j]);
            }
            for g in 0..2 {
                let v = _mm256_mullo_epi16(pairs[h][g], k);
                _mm256_store_si256((self.off2[g].as_mut_ptr() as *mut __m256i).add(h), v);
            }
            let all = _mm256_add_epi16(pairs[h][0], pairs[h][1]);
            _mm256_store_si256((self.off4.as_mut_ptr() as *mut __m256i).add(h), _mm256_mullo_epi16(all, k));
            lanes[h] = _mm256_madd_epi16(all, _mm256_set1_epi16(1));
            let neg = _mm256_madd_epi16(all, _mm256_set1_epi16(-off));
            _mm256_store_si256((self.neg.as_mut_ptr() as *mut __m256i).add(h), neg);
        }
        // At most 16 * 127, so the pack does not saturate.
        _mm256_store_si256(self.sums.as_mut_ptr() as *mut __m256i, _mm256_packs_epi32(lanes[0], lanes[1]));
        self.d = a.d;
    }

    /// The vectors `[h][j]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn half(&self, h: usize) -> [__m256i; 4] {
        let v = |j: usize| _mm256_load_si256((self.x[j].as_ptr() as *const __m256i).add(h));
        [v(0), v(1), v(2), v(3)]
    }

    /// The vectors `j` with both halves.
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn both(&self) -> [__m512i; 4] {
        let v = |j: usize| _mm512_load_si512(self.x[j].as_ptr() as *const __m512i);
        [v(0), v(1), v(2), v(3)]
    }
}

/// Activations of one block by lanes for `Q4_K` and `Q5_K`, whose values are unsigned and whose minimums take the
/// sums of the block as they are. The engine calls a kernel for 16 to 32 row groups at a time and every call
/// rearranges the activations again: with [`LaneActs`] and its unused sums prompts were read 2-5% slower.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct PlainActs {
    /// `[j][half 0, half 1]`.
    pub x: [[i8; 64]; 4],
    /// Sums of the 32-value sub-blocks.
    pub bsums: [i16; 8],
    pub d: f32,
}

#[cfg(target_arch = "x86_64")]
impl PlainActs {
    pub const ZERO: Self = Self { x: [[0; 64]; 4], bsums: [0; 8], d: 0.0 };

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn set(&mut self, a: &Q8KBlock) {
        for h in 0..2 {
            let p = a.qs.as_ptr().add(128 * h) as *const __m256i;
            let v = |c: usize| _mm256_loadu_si256(p.add(c));
            let x = transpose4_avx2([v(0), v(1), v(2), v(3)]);
            for j in 0..4 {
                _mm256_store_si256((self.x[j].as_mut_ptr() as *mut __m256i).add(h), x[j]);
            }
        }
        self.bsums = a.bsums;
        self.d = a.d;
    }

    /// The vectors `[h][j]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn half(&self, h: usize) -> [__m256i; 4] {
        let v = |j: usize| _mm256_load_si256((self.x[j].as_ptr() as *const __m256i).add(h));
        [v(0), v(1), v(2), v(3)]
    }

    /// The vectors `j` with both halves.
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn both(&self) -> [__m512i; 4] {
        let v = |j: usize| _mm512_load_si512(self.x[j].as_ptr() as *const __m512i);
        [v(0), v(1), v(2), v(3)]
    }
}

/// Tokens that share one unpacked tile. With 16 the tile was fetched from memory too often: 5-12% slower.
#[cfg(target_arch = "x86_64")]
pub(crate) const LANE_TOKENS: usize = 64;

/// `$off` is the offset for [`LaneActs`], or `plain` for [`PlainActs`]. Runs `$body` for every tile `$t` and every group of up to [`LANE_TOKENS`] tokens `$x` with their outputs
/// `$o`; the activations of a group are rearranged once per block. Blocks are added in decode order.
#[cfg(target_arch = "x86_64")]
macro_rules! lane_batch {
    (plain, $($rest:tt)*) => { lane_batch!(@ PlainActs, (), $($rest)*) };
    (@ $acts_t:ident, ($($off:expr)?), $tiles:ident, $bpr:ident, $b_cnt:ident, $acts:ident, $out:ident, |$t:ident, $x:ident, $o:ident| $body:block) => {
        let n_rg = $tiles.len() / $bpr;
        $out[..n_rg * $b_cnt].fill([0.0; 4]);
        // Clears only what is used: most batches of a MoE expert have a few tokens.
        let mut x = [const { std::mem::MaybeUninit::<$acts_t>::uninit() }; LANE_TOKENS];
        let used = LANE_TOKENS.min($b_cnt);
        for x in &mut x[..used] {
            x.write($acts_t::ZERO);
        }
        // SAFETY: the first `used` were written above.
        let x = std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut $acts_t, used);
        for first in (0..$b_cnt).step_by(LANE_TOKENS) {
            let n = LANE_TOKENS.min($b_cnt - first);
            for b in 0..$bpr {
                for (a, x) in $acts[b * $b_cnt + first..][..n].iter().zip(x.iter_mut()) {
                    x.set(a $(, $off)?);
                }
                for j in 0..n_rg {
                    let $t = &$tiles[j * $bpr + b];
                    // The next tile of this block column, or the first one of the next column.
                    let next = if j + 1 < n_rg { (j + 1) * $bpr + b } else { b + 1 };
                    prefetch_tile($tiles.as_ptr().wrapping_add(next));
                    let $o = &mut $out[j * $b_cnt + first..][..n];
                    let $x = &x[..n];
                    $body
                }
            }
        }
    };
    ($off:expr, $($rest:tt)*) => { lane_batch!(@ LaneActs, ($off), $($rest)*) };
}
#[cfg(target_arch = "x86_64")]
pub(crate) use lane_batch;

/// Rearranges `a` into the vectors `[h][j]` and returns them with the sums of neighbour pairs over
/// `j` = 0, 1 and `j` = 2, 3.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn lane_acts_avx2(a: &Q8KBlock) -> ([[__m256i; 4]; 2], [[__m256i; 2]; 2]) {
    let z = _mm256_setzero_si256();
    let (mut x, mut pairs) = ([[z; 4]; 2], [[z; 2]; 2]);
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
        pairs[h][0] = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, x[h][0]), _mm256_maddubs_epi16(ones8, x[h][1]));
        pairs[h][1] = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, x[h][2]), _mm256_maddubs_epi16(ones8, x[h][3]));
    }
    (x, pairs)
}

/// Rearranges `a` into one vector per `j` and returns them with the sums of the lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
pub(crate) unsafe fn lane_acts_vnni(a: &Q8KBlock) -> ([__m512i; 4], __m512i) {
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

/// Scaled sums of one row; `neg` is minus the offset of the values x the sums of the lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
pub(crate) unsafe fn lane_dot_vnni(u: &[__m512i; 4], x: &[__m512i; 4], neg: __m512i, scale: __m512i) -> __m512i {
    let mut s = _mm512_dpbusd_epi32(neg, u[0], x[0]);
    s = _mm512_dpbusd_epi32(s, u[1], x[1]);
    s = _mm512_dpbusd_epi32(s, u[2], x[2]);
    s = _mm512_dpbusd_epi32(s, u[3], x[3]);
    _mm512_mullo_epi32(s, scale)
}

/// Sums of all lanes of four vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
pub(crate) unsafe fn hsum4_epi32_avx512(v: &[__m512i; 4]) -> __m128i {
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
pub(crate) unsafe fn lane_index_vnni() -> __m512i {
    let first = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1));
    // 128-bit parts: sub-blocks 0 2 4 6, 1 3 5 7, 8 10 12 14, 9 11 13 15.
    _mm512_add_epi32(first, _mm512_setr_epi32(0, 0, 0, 0, 8, 8, 8, 8, 4, 4, 4, 4, 12, 12, 12, 12))
}

/// Fetches the tile after `t` while this one is computed.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn prefetch_next_tile<T>(t: *const T) {
    prefetch_tile(t.wrapping_add(1));
}

/// Fetches the tile `t`; any address is fine.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn prefetch_tile<T>(t: *const T) {
    for o in (0..std::mem::size_of::<T>()).step_by(64) {
        _mm_prefetch((t as *const i8).wrapping_add(o), _MM_HINT_T0);
    }
}
