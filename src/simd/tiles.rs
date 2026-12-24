//! Tile layouts: four rows of 256 weights side by side, one type per GGUF format, and [`TileFormat`],
//! which maps each layout to its kernels.

use super::*;

/// Native exact-repack 4-row x 256-col `Q4_0` super-tile (576 bytes = 4.50 bits/weight).
/// Stores original GGUF FP16 weight scales per 32-element sub-block and 4-bit nibbles:
///   `w = f16_to_f32(d_f16[s][r]) * (q - 8)`
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q4_0 {
    /// Original GGUF `Q4_0` FP16 scales `[sub-block s in 0..8][row r in 0..4]` (64 bytes).
    pub d_f16: [[u16; 4]; 8],
    /// `[pair in 0..4][row in 0..4][byte in 0..32]` (512 bytes).
    /// Low nibble = sub-block `2*pair`, high nibble = sub-block `2*pair + 1`.
    pub qs: [[[u8; 32]; 4]; 4],
}

/// Native exact-repack 4-row x 256-col `Q4_1` super-tile (640 bytes = 5.00 bits/weight).
/// Stores original GGUF FP16 weight scales and mins per 32-element sub-block and 4-bit nibbles:
///   `w = f16_to_f32(d_f16[s][r]) * q + f16_to_f32(m_f16[s][r])`
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q4_1 {
    /// Original GGUF `Q4_1` FP16 scales `[sub-block s in 0..8][row r in 0..4]` (64 bytes).
    pub d_f16: [[u16; 4]; 8],
    /// Original GGUF `Q4_1` FP16 mins `[sub-block s in 0..8][row r in 0..4]` (64 bytes).
    pub m_f16: [[u16; 4]; 8],
    /// `[pair in 0..4][row in 0..4][byte in 0..32]` (512 bytes).
    /// Low nibble = sub-block `2*pair`, high nibble = sub-block `2*pair + 1`.
    pub qs: [[[u8; 32]; 4]; 4],
}

/// Native exact-repack 4-row x 256-col `Q5_0` super-tile (704 bytes = 5.50 bits/weight).
/// Stores original GGUF FP16 weight scales per 32-element sub-block and 5-bit unsigned weights:
///   `w = f16_to_f32(d_f16[s][r]) * (q - 16)` where `q in 0..=31`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q5_0 {
    /// Original GGUF `Q5_0` FP16 scales `[sub-block s in 0..8][row r in 0..4]` (64 bytes).
    pub d_f16: [[u16; 4]; 8],
    /// Low 4 bits `[pair in 0..4][row in 0..4][byte in 0..32]` (512 bytes).
    /// Low nibble = sub-block `2*pair`, high nibble = sub-block `2*pair + 1`.
    pub qs: [[[u8; 32]; 4]; 4],
    /// High bit (bit 4 of weight) packed per element `[row in 0..4][byte in 0..32]` (128 bytes).
    /// Bit `s` (`0..8`) belongs to sub-block `s`.
    pub qh: [[u8; 32]; 4],
}

/// Native exact-repack 4-row x 256-col GGUF `Q3_K` super-tile (456 bytes): the original 2-bit
/// low parts, high-bit masks, sub-block scales (as `scale - 32`) and FP16 `d` of 4 rows.
/// `w = d * scale * q`, `q = low2 - (high bit ? 0 : 4)`, one scale per 16 values. The order of the values,
/// high bits and scales is set by `q3k_pack_row`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q3K {
    pub qs: [[u8; 64]; 4],
    pub hm: [[u8; 32]; 4],
    pub sc: [[i8; 16]; 4],
    pub d_f16: [u16; 4],
}

/// Native exact-repack 4-row x 256-col GGUF `IQ2_XXS` (`F = 0`, `N = 64`), `IQ2_XS` (`F = 1`,
/// `N = 72`), `IQ2_S` (`F = 2`, `N = 80`), `IQ1_S` (`F = 3`, `N = 48`) or `IQ1_M` (`F = 4`, `N = 56`) super-tile:
/// per row the block bytes after `d` (`IQ1_M`: the whole block, `d` is spread over it), unchanged. `w = d * (2s + 1) / 8 * grid * sign`, one scale per 16 values.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ2<const F: u8, const N: usize> {
    pub body: [[u8; N]; 4],
    pub d_f16: [u16; 4],
}

/// Puts the 32 indices of one `IQ4` sub-block (low nibbles = values 0..16, high = 16..32) into
/// nibble `half` of the 32 bytes of `out`.
pub(super) fn iq4_pack_sub_block(src: &[u8], out: &mut [u8], half: usize) {
    for j in 0..16 {
        out[j] |= (src[j] & 0x0F) << (4 * half);
        out[16 + j] |= (src[j] >> 4) << (4 * half);
    }
}

/// Whether the type stores codebook indices.
pub(super) fn is_iq123(t: GgmlType) -> bool {
    matches!(t, GgmlType::IQ1S | GgmlType::IQ1M | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S)
}

/// Bytes of an unpacked 4 x 256 tile of an `IQ1`/`IQ2`/`IQ3` type, 0 for other types.
pub fn iq_unpacked_tile_bytes(t: GgmlType) -> usize {
    match t {
        GgmlType::IQ1S | GgmlType::IQ1M => std::mem::size_of::<Tile4x256IQ1U>(),
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => std::mem::size_of::<Tile4x256IQ2U>(),
        GgmlType::IQ3XXS | GgmlType::IQ3S => std::mem::size_of::<Tile4x256IQ3U<true>>(),
        _ => 0,
    }
}

pub(super) static IQ_UNPACK: AtomicU8 = AtomicU8::new(1);

/// Chooses the layout of `IQ1`/`IQ2`/`IQ3` matrices built from now on: unpacked (default, about twice
/// the decode speed, 13-56% more RAM, `IQ1` 86-108%) or packed as in the file. Both give the same output bits.
pub fn set_iq_unpack(on: bool) {
    IQ_UNPACK.store(on as u8, Ordering::Relaxed);
}

/// See [`set_iq_unpack`].
pub fn iq_unpack() -> bool {
    IQ_UNPACK.load(Ordering::Relaxed) != 0
}

/// `IQ2_XXS` tile.
pub type Tile4x256IQ2XXS = Tile4x256IQ2<0, 64>;

/// `IQ2_XS` tile.
pub type Tile4x256IQ2XS = Tile4x256IQ2<1, 72>;

/// `IQ2_S` tile.
pub type Tile4x256IQ2S = Tile4x256IQ2<2, 80>;

/// `IQ1_S` tile.
pub type Tile4x256IQ1S = Tile4x256IQ2<3, 48>;

/// `IQ1_M` tile.
pub type Tile4x256IQ1M = Tile4x256IQ2<4, 56>;

/// Native exact-repack 4-row x 256-col GGUF `IQ3_XXS` (`S = false`) or `IQ3_S` (`S = true`)
/// super-tile (480 bytes). Per row and 32-value sub-block `ib`: 8 grid indices (`IQ3_S` adds bit
/// `k` of `qh[ib]` as bit 8 of index `k`), a 32-bit sign mask and the odd scale `2s + 1`.
/// `IQ3_XXS`: `w = d * sc / 4 * grid * sign`; `IQ3_S`: `w = d * sc * grid * sign`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ3<const S: bool> {
    pub qs: [[u8; 64]; 4],
    pub signs: [[u32; 8]; 4],
    pub qh: [[u8; 8]; 4],
    pub sc: [[u8; 8]; 4],
    pub d_f16: [u16; 4],
    _pad: [u8; 24],
}

/// `IQ3_XXS` tile.
pub type Tile4x256IQ3XXS = Tile4x256IQ3<false>;

/// `IQ3_S` tile.
pub type Tile4x256IQ3S = Tile4x256IQ3<true>;

/// Native exact-repack 4-row x 256-col GGUF `IQ4_XS` super-tile (552 bytes): the original 4-bit
/// grid indices, sub-block scales (as `scale - 32`) and FP16 `d` of 4 rows.
/// `w = d * sc[c] * KVALUES_IQ4NL[idx]`; on ARM value `e` of 32-value sub-block `c` is nibble `c % 2` of
/// `qs[c / 2 * 32 + e]`, on x86 it is where `lanes::nibble_at` says.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ4XS {
    pub qs: [[u8; 128]; 4],
    pub sc: [[i8; 8]; 4],
    pub d_f16: [u16; 4],
}

/// Native exact-repack 4-row x 256-col GGUF `Q2_K` super-tile (336 bytes, as in the file).
/// `w = d * (scale & 15) * q - dmin * (scale >> 4)`, `q` 2-bit, one scale byte per 16 values. The order of
/// the values and scales is set by `q2k_pack_row`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q2K {
    pub qs: [[u8; 64]; 4],
    pub sc: [[u8; 16]; 4],
    pub d_f16: [u16; 4],
    pub dmin_f16: [u16; 4],
}

/// Native exact-repack 4-row x 256-col GGUF `IQ4_NL` super-tile (576 bytes): per 32-value block
/// the FP16 scale and 32 grid indices. `w = d * KVALUES_IQ4NL[idx]`; value `e` of sub-block `s` is
/// nibble `s % 2` of `qs[s / 2][row][e]`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ4NL {
    pub d_f16: [[u16; 4]; 8],
    pub qs: [[[u8; 32]; 4]; 4],
}

/// Native exact-repack 4-row x 256-col `Q8_0` super-tile (1088 bytes = 8.5 bits/weight).
/// Keeps every original GGUF FP16 scale and int8 weight: `w = f16_to_f32(d_f16[s][r]) * q`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q8_0 {
    /// Original GGUF `Q8_0` FP16 scales `[sub-block s in 0..8][row r in 0..4]` (64 bytes).
    pub d_f16: [[u16; 4]; 8],
    /// Weights (1024 bytes), `[sub-block s in 0..8][row in 0..4][32]` on ARM. On x86 every 32-bit lane belongs
    /// to one row, so no sums across a vector are needed: `[s / 4][e / 4][s % 4][row][e % 4]`.
    pub qs: [[[i8; 32]; 4]; 8],
}

impl Tile4x256Q8_0 {
    /// Place in the 1024 weights of value `e` (0..32) of sub-block `s` of row `r`.
    #[inline(always)]
    pub(super) fn place(s: usize, r: usize, e: usize) -> usize {
        if BY_LANE {
            512 * (s / 4) + 64 * (e / 4) + 16 * (s % 4) + 4 * r + e % 4
        } else {
            128 * s + 32 * r + e
        }
    }

    /// Weight `e` (0..32) of sub-block `s` of row `r`.
    #[inline(always)]
    pub fn q(&self, s: usize, r: usize, e: usize) -> i8 {
        self.qs.as_flattened().as_flattened()[Self::place(s, r, e)]
    }
}

/// Native exact-repack 4-row x 256-col `Q5_K` super-tile (720 bytes = 5.625 bits/weight).
/// Affine weight law for row `r in 0..4`, sub-block `s in 0..8`, elem `j in 0..32`:
///   `w = d[r] * sc[s][r] * q - dmin[r] * mn[r][s]` where `q in 0..=31`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q5K {
    pub d_f16: [u16; 4],
    pub dmin_f16: [u16; 4],
    pub sc: [[u8; 4]; 8],
    pub mn: [[u8; 8]; 4],
    /// Low 4 bits (512 bytes), `[pair in 0..4][row in 0..4][byte in 0..32]` on ARM. On x86 every row has 128
    /// bytes in the order of `lanes::nibble_at`.
    pub qs: [[[u8; 32]; 4]; 4],
    /// High bit `[row in 0..4][byte in 0..32]` (128 bytes); on ARM bit `s` belongs to sub-block `s`, on x86
    /// bit `h + 2j` to the vector `[h][j]` of `lanes`.
    pub qh: [[u8; 32]; 4],
}

impl Tile4x256Q5K {
    /// Where value `e` (0..32) of sub-block `s` of row `r` is: byte of `qs` with its shift, and byte of `qh[r]`
    /// with its bit.
    #[inline(always)]
    pub(super) fn place(s: usize, r: usize, e: usize) -> ([usize; 2], [usize; 2]) {
        if BY_LANE {
            let (c, e) = (2 * s + e / 16, e % 16);
            let (at, shift) = nibble_at(c, e);
            ([128 * r + at, shift], [at % 32, c / 8 + 2 * (e / 4)])
        } else {
            ([128 * (s / 2) + 32 * r + e, 4 * (s % 2)], [e, s])
        }
    }

    /// 5-bit value `e` (0..32) of sub-block `s` of row `r`.
    #[inline(always)]
    pub fn q(&self, s: usize, r: usize, e: usize) -> u8 {
        let ([at, lo], [j, hi]) = Self::place(s, r, e);
        (self.qs.as_flattened().as_flattened()[at] >> lo) & 0x0F | ((self.qh[r][j] >> hi) & 1) << 4
    }

    /// The tile in the order the GPU kernels read.
    pub fn for_gpu(&self) -> Self {
        if !BY_LANE {
            return *self;
        }
        let mut t = Self { qs: [[[0; 32]; 4]; 4], qh: [[0; 32]; 4], ..*self };
        // Values `4v .. 4v + 4` of a sub-block stay together in both orders.
        let word = |b: &[u8], j: usize| u32::from_le_bytes([b[j], b[j + 1], b[j + 2], b[j + 3]]);
        for r in 0..4 {
            for i in 0..64 {
                let (s, e) = (i / 8, i % 8 * 4);
                let ([at, lo], [j, hi]) = Self::place(s, r, e);
                let l = (word(self.qs.as_flattened().as_flattened(), at) >> lo & 0x0F0F_0F0F) << (4 * (s % 2));
                let h = (word(&self.qh[r], j) >> hi & 0x0101_0101) << s;
                for (k, (l, h)) in l.to_le_bytes().into_iter().zip(h.to_le_bytes()).enumerate() {
                    t.qs[s / 2][r][e + k] |= l;
                    t.qh[r][e + k] |= h;
                }
            }
        }
        t
    }
}

/// 4-Row x 256-Column interleaved 4-bit SIMD super-tile (592 bytes = 4.625 bits/weight).
/// Exact repack for `Q4_K`; opt-in 4-bit tile for `turbo-q4` or legacy sub-4-bit fallbacks.
///
/// Affine weight law for row `r in 0..4`, sub-block `s in 0..8`, elem `j in 0..32`:
///   `w = d[r] * sc[s][r] * q - dmin[r] * mn[r][s]`
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q4 {
    pub d_f16: [u16; 4],
    pub dmin_f16: [u16; 4],
    pub sc: [[u8; 4]; 8],
    pub mn: [[u8; 8]; 4],
    /// On ARM `[pair in 0..4][row in 0..4][byte in 0..32]`: low nibble = sub-block `2*pair`, high nibble =
    /// sub-block `2*pair + 1`. On x86 every row has 128 bytes in the order of `lanes::nibble_at`.
    pub qs: [[[u8; 32]; 4]; 4],
}

impl Tile4x256Q4 {
    /// Byte of `qs` and shift of value `e` (0..32) of sub-block `s` of row `r`.
    #[inline(always)]
    fn place(s: usize, r: usize, e: usize) -> (usize, usize) {
        if BY_LANE {
            let (at, shift) = nibble_at(2 * s + e / 16, e % 16);
            (128 * r + at, shift)
        } else {
            (128 * (s / 2) + 32 * r + e, 4 * (s % 2))
        }
    }

    /// 4-bit value `e` (0..32) of sub-block `s` of row `r`.
    #[inline(always)]
    pub fn q(&self, s: usize, r: usize, e: usize) -> u8 {
        let (at, shift) = Self::place(s, r, e);
        (self.qs.as_flattened().as_flattened()[at] >> shift) & 0x0F
    }

    /// Stores the values of row `r`, given as in a GGUF `Q4_K` block: 32 bytes per two sub-blocks, the first
    /// one in the low nibbles.
    pub fn set_row(&mut self, r: usize, raw: &[u8]) {
        assert_eq!(raw.len(), 128);
        if !BY_LANE {
            for (pair, raw) in raw.chunks_exact(32).enumerate() {
                self.qs[pair][r].copy_from_slice(raw);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let row = &mut self.qs.as_flattened_mut().as_flattened_mut()[128 * r..][..128];
            // SAFETY: AVX2 checked, the lengths are checked here and inside.
            return unsafe { nib_pack_avx2(raw, row.try_into().expect("128 bytes")) };
        }
        for i in 0..256 {
            let (s, e) = (i / 32, i % 32);
            let (at, shift) = Self::place(s, r, e);
            let n = (raw[s / 2 * 32 + e] >> (4 * (s % 2))) & 0x0F;
            let b = &mut self.qs.as_flattened_mut().as_flattened_mut()[at];
            *b = *b & !(0x0F << shift) | n << shift;
        }
    }

    /// Stores the values (0..16) of row `r`, given by sub-block.
    pub fn set_codes(&mut self, r: usize, codes: &[[u8; 32]; 8]) {
        self.set_row(r, &std::array::from_fn::<u8, 128, _>(|i| {
            let (pair, j) = (i / 32, i % 32);
            codes[2 * pair][j] & 0x0F | codes[2 * pair + 1][j] << 4
        }));
    }

    /// The tile in the order the GPU kernels read.
    pub fn for_gpu(&self) -> Self {
        if !BY_LANE {
            return *self;
        }
        let mut t = Self { qs: [[[0; 32]; 4]; 4], ..*self };
        for r in 0..4 {
            for i in 0..256 {
                let (s, e) = (i / 32, i % 32);
                t.qs[s / 2][r][e] |= self.q(s, r, e) << (4 * (s % 2));
            }
        }
        t
    }
}

/// 4-Row x 256-Column Interleaved 8-Bit SIMD Super-Tile (1096 bytes = 8.56 bits/weight).
/// Exact/near-lossless 8-bit representation for `Q8_0`, `F16`, `BF16`, `F32`, and unaligned `Q6_K`
/// (16 sub-blocks of 16 weights).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q8 {
    pub d_f16: [u16; 4],
    pub sc: [[i8; 4]; 16],
    /// `[chunk in 0..8][row in 0..4][elem in 0..32]`
    /// Low 16 bytes = sub-block `2*chunk`, high 16 bytes = sub-block `2*chunk + 1`.
    pub qs: [[[i8; 32]; 4]; 8],
}

/// 4-Row x 256-Column interleaved 6-bit tile (840 bytes = 6.5625 bits/weight, same as GGUF
/// `Q6_K`, exact repack). Weight law for row `r`, element `e`:
///   `w = d[r] * sc[e / 16][r] * (q - 32)`, `q in 0..64`.
/// The order below is that of ARM and the GPU, chunk `c` = elements `32c .. 32c + 32` (sub-blocks `2c`,
/// `2c + 1`). On x86 `place` and `scale_place` give the lane order of `lanes`: `sc[8h + lane][row]`, vectors
/// `[h][2k]` and `[h][2k + 1]` of a row in the nibbles of `ql[row][2k + h]`, and bit pair `j` of the 32 bytes
/// `2 * row + h` of `qh` for vector `[h][j]`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q6 {
    pub d_f16: [u16; 4],
    /// `[sub-block in 0..16][row in 0..4]`
    pub sc: [[i8; 4]; 16],
    /// Low 4 bits: `[pair in 0..4][row][j]`, low nibble = chunk `2*pair`, high = chunk `2*pair + 1`.
    pub ql: [[[u8; 32]; 4]; 4],
    /// High 2 bits: `[group in 0..2][row][j]`, bits `2k .. 2k+2` = chunk `4*group + k`.
    pub qh: [[[u8; 32]; 4]; 2],
}

impl Tile4x256Q6 {
    /// Where element `e` (0..16) of sub-block `s` of row `r` is: `ql[a][b][j]` with its shift, and `qh[c][d][j]`
    /// with its shift.
    #[inline(always)]
    pub(super) fn place(s: usize, r: usize, e: usize) -> ([usize; 4], [usize; 3]) {
        if BY_LANE {
            let (h, v) = (s / 8, e / 4);
            ([r, v / 2 * 2 + h, lane_byte(s, e), 4 * (v % 2)], [(2 * r + h) / 4, (2 * r + h) % 4, 2 * v])
        } else {
            let c = s / 2;
            ([c / 2, r, s % 2 * 16 + e, 4 * (c % 2)], [c / 4, r, 2 * (c % 4)])
        }
    }

    /// Index in `sc` of the scales of sub-block `s`.
    #[inline(always)]
    pub(super) fn scale_place(s: usize) -> usize {
        if BY_LANE { s / 8 * 8 + lane_byte(s, 0) / 4 } else { s }
    }

    /// 6-bit value (0..64) of element `e` (0..16) of sub-block `s` of row `r`.
    #[inline]
    pub fn q(&self, s: usize, r: usize, e: usize) -> u8 {
        let ([a, b, j, lo], [c, d, hi]) = Self::place(s, r, e);
        (self.ql[a][b][j] >> lo) & 0x0F | ((self.qh[c][d][j] >> hi) & 0x03) << 4
    }

    /// Scale of sub-block `s` of row `r`.
    #[inline]
    pub fn scale(&self, s: usize, r: usize) -> i8 {
        self.sc[Self::scale_place(s)][r]
    }

    /// The tile in the order the GPU kernels read.
    pub fn for_gpu(&self) -> Self {
        if !BY_LANE {
            return *self;
        }
        let mut t = Self { d_f16: self.d_f16, sc: [[0; 4]; 16], ql: [[[0; 32]; 4]; 4], qh: [[[0; 32]; 4]; 2] };
        for s in 0..16 {
            t.sc[s] = self.sc[Self::scale_place(s)];
        }
        // Values `4v .. 4v + 4` of a sub-block stay together in both orders.
        let word = |b: &[u8; 32], j: usize| u32::from_le_bytes([b[j], b[j + 1], b[j + 2], b[j + 3]]);
        for r in 0..4 {
            for i in 0..64 {
                let (s, v) = (i / 4, i % 4);
                let ([a, b, j, lo], [c, d, hi]) = Self::place(s, r, 4 * v);
                let l = (word(&self.ql[a][b], j) >> lo & 0x0F0F_0F0F) << (4 * (s / 2 % 2));
                let h = (word(&self.qh[c][d], j) >> hi & 0x0303_0303) << (2 * (s / 2 % 4));
                for (k, (l, h)) in l.to_le_bytes().into_iter().zip(h.to_le_bytes()).enumerate() {
                    let j = s % 2 * 16 + 4 * v + k;
                    t.ql[s / 4][r][j] |= l;
                    t.qh[s / 8][r][j] |= h;
                }
            }
        }
        t
    }
}

/// Generic super-tile adapter trait: one compute dispatch core shared across all 4x256 formats.
/// Adding a quantization format requires implementing this trait cleanly on its tile struct.
pub trait TileFormat: Copy + 'static {
    const USES_Q8_0_ACT: bool = false;
    const NEEDS_TRANSPOSED_Q8K: bool = false;

    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4];

    #[inline]
    fn gemm_batch_flat_q8k(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8KBlock],
        _acts_t_flat: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        let n_rg = tiles.len() / bpr;
        assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
        let mut row_act = vec![Q8KBlock::default(); bpr];
        for j in 0..n_rg {
            let rt = &tiles[j * bpr..(j + 1) * bpr];
            for bi in 0..b_cnt {
                for b in 0..bpr {
                    row_act[b] = acts_flat[b * b_cnt + bi];
                }
                out_batch[j * b_cnt + bi] = Self::gemv_q8k(rt, &row_act);
            }
        }
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let n_rg = tiles.len() / bpr;
        let b_cnt = batch_acts.len();
        assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
        for j in 0..n_rg {
            let rt = &tiles[j * bpr..(j + 1) * bpr];
            for (bi, act) in batch_acts.iter().enumerate() {
                out_batch[j * b_cnt + bi] = Self::gemv_q8k(rt, &act[..bpr]);
            }
        }
    }

    fn gemv_q8_0(_tiles: &[Self], _act: &[Q8_0SuperBlock]) -> [f32; 4] {
        panic!("Q8_0 activation dot product not supported for this tile format")
    }

    fn gemm_batch_flat_q8_0(
        _tiles: &[Self],
        _bpr: usize,
        _b_cnt: usize,
        _acts_flat: &[Q8_0SuperBlock],
        _out_batch: &mut [[f32; 4]],
    ) {
        panic!("Q8_0 batched GEMM not supported for this tile format")
    }
}

#[inline]
pub fn tiles_from_bytes<F: TileFormat>(data: &AlignedBytes) -> &[F] {
    unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const F,
            data.len() / std::mem::size_of::<F>(),
        )
    }
}

#[inline]
pub fn slab_gemv_q8k<F: TileFormat>(data: &AlignedBytes, bpr: usize, rg: usize, act: &[Q8KBlock]) -> [f32; 4] {
    let tiles = tiles_from_bytes::<F>(data);
    F::gemv_q8k(&tiles[rg * bpr..(rg + 1) * bpr], &act[..bpr])
}

#[inline]
pub fn slab_gemm_batch_flat_q8k<F: TileFormat>(
    data: &AlignedBytes,
    bpr: usize,
    rg0: usize,
    n_rg: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let tiles = tiles_from_bytes::<F>(data);
    F::gemm_batch_flat_q8k(
        &tiles[rg0 * bpr..(rg0 + n_rg) * bpr],
        bpr,
        b_cnt,
        acts_flat,
        acts_t_flat,
        out_batch,
    );
}

#[inline]
pub fn slab_gemm_batch_multi_q8k<F: TileFormat>(
    data: &AlignedBytes,
    bpr: usize,
    rg0: usize,
    n_rg: usize,
    batch_acts: &[&[Q8KBlock]],
    batch_acts_t: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let tiles = tiles_from_bytes::<F>(data);
    F::gemm_batch_multi_q8k(
        &tiles[rg0 * bpr..(rg0 + n_rg) * bpr],
        bpr,
        batch_acts,
        batch_acts_t,
        out_batch,
    );
}

#[inline]
pub fn slab_gemv_q8_0<F: TileFormat>(
    data: &AlignedBytes,
    bpr: usize,
    rg: usize,
    act: &[Q8_0SuperBlock],
) -> [f32; 4] {
    let tiles = tiles_from_bytes::<F>(data);
    F::gemv_q8_0(&tiles[rg * bpr..(rg + 1) * bpr], &act[..bpr])
}

#[inline]
pub fn slab_gemm_batch_flat_q8_0<F: TileFormat>(
    data: &AlignedBytes,
    bpr: usize,
    rg0: usize,
    n_rg: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let tiles = tiles_from_bytes::<F>(data);
    F::gemm_batch_flat_q8_0(
        &tiles[rg0 * bpr..(rg0 + n_rg) * bpr],
        bpr,
        b_cnt,
        acts_flat,
        out_batch,
    );
}

pub fn concat_tile_slabs<F: TileFormat>(parts: &[(&AlignedBytes, usize)], bpr: usize) -> AlignedBytes {
    let tile_sz = std::mem::size_of::<F>();
    let total_groups: usize = parts.iter().map(|(_, ng)| *ng).sum();
    let mut data = AlignedBytes::zeroed(total_groups * bpr * tile_sz);
    let mut dst_off = 0usize;
    for (src, _) in parts {
        data.as_mut_slice()[dst_off..dst_off + src.len()].copy_from_slice(src.as_slice());
        dst_off += src.len();
    }
    data
}

pub fn interleave_tile_slabs<F: TileFormat>(
    da: &AlignedBytes,
    db: &AlignedBytes,
    n_groups: usize,
    bpr: usize,
    strip_groups: usize,
) -> AlignedBytes {
    let group_bytes = bpr * std::mem::size_of::<F>();
    let mut data = AlignedBytes::zeroed(n_groups * 2 * group_bytes);
    let dst = data.as_mut_slice();
    let sa = da.as_slice();
    let sb = db.as_slice();
    let mut dst_off = 0usize;
    let mut g = 0usize;
    while g < n_groups {
        let cnt = (n_groups - g).min(strip_groups);
        let bytes = cnt * group_bytes;
        let src_off = g * group_bytes;
        dst[dst_off..dst_off + bytes].copy_from_slice(&sa[src_off..src_off + bytes]);
        dst_off += bytes;
        dst[dst_off..dst_off + bytes].copy_from_slice(&sb[src_off..src_off + bytes]);
        dst_off += bytes;
        g += cnt;
    }
    data
}

impl TileFormat for Tile4x256Q3 {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q3(tiles, act)
    }
}

impl TileFormat for Tile4x256Q4_0 {
    const USES_Q8_0_ACT: bool = true;

    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        let bpr = tiles.len();
        let mut q8_0 = [Q8_0SuperBlock::default(); 64];
        if bpr <= q8_0.len() {
            for i in 0..bpr {
                q8_0[i] = q8k_to_q8_0(&act[i]);
            }
            gemv_tile4_q4_0(tiles, &q8_0[..bpr])
        } else {
            let v: Vec<Q8_0SuperBlock> = act[..bpr].iter().map(q8k_to_q8_0).collect();
            gemv_tile4_q4_0(tiles, &v)
        }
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
        let flat: Vec<Q8_0SuperBlock> = acts_flat[..bpr * b_cnt].iter().map(q8k_to_q8_0).collect();
        gemm_tile4_q4_0_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        let mut flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                flat[b * b_cnt + bi] = q8k_to_q8_0(&batch_acts[bi][b]);
            }
        }
        gemm_tile4_q4_0_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemv_q8_0(tiles: &[Self], act: &[Q8_0SuperBlock]) -> [f32; 4] {
        gemv_tile4_q4_0(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8_0(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q4_0_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q4_1 {
    const USES_Q8_0_ACT: bool = true;

    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        let bpr = tiles.len();
        let mut q8_0 = [Q8_0SuperBlock::default(); 64];
        if bpr <= q8_0.len() {
            for i in 0..bpr {
                q8_0[i] = q8k_to_q8_0(&act[i]);
            }
            gemv_tile4_q4_1(tiles, &q8_0[..bpr])
        } else {
            let v: Vec<Q8_0SuperBlock> = act[..bpr].iter().map(q8k_to_q8_0).collect();
            gemv_tile4_q4_1(tiles, &v)
        }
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
        let flat: Vec<Q8_0SuperBlock> = acts_flat[..bpr * b_cnt].iter().map(q8k_to_q8_0).collect();
        gemm_tile4_q4_1_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        let mut flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                flat[b * b_cnt + bi] = q8k_to_q8_0(&batch_acts[bi][b]);
            }
        }
        gemm_tile4_q4_1_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemv_q8_0(tiles: &[Self], act: &[Q8_0SuperBlock]) -> [f32; 4] {
        gemv_tile4_q4_1(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8_0(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q4_1_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q4 {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q4(tiles, act)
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
        gemm_tile4_q4_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let flat: Vec<Q8KBlock> = (0..bpr).flat_map(|b| batch_acts.iter().map(move |a| a[b])).collect();
        gemm_tile4_q4_batch_flat(tiles, bpr, batch_acts.len(), &flat, out_batch);
    }

    #[inline]
    fn gemv_q8_0(tiles: &[Self], act: &[Q8_0SuperBlock]) -> [f32; 4] {
        gemv_tile4_q4_q8_0(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8_0(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q4_q8_0_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q5_0 {
    const USES_Q8_0_ACT: bool = true;

    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        let bpr = tiles.len();
        let mut q8_0 = [Q8_0SuperBlock::default(); 64];
        if bpr <= q8_0.len() {
            for i in 0..bpr {
                q8_0[i] = q8k_to_q8_0(&act[i]);
            }
            gemv_tile4_q5_0(tiles, &q8_0[..bpr])
        } else {
            let v: Vec<Q8_0SuperBlock> = act[..bpr].iter().map(q8k_to_q8_0).collect();
            gemv_tile4_q5_0(tiles, &v)
        }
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
        let flat: Vec<Q8_0SuperBlock> = acts_flat[..bpr * b_cnt].iter().map(q8k_to_q8_0).collect();
        gemm_tile4_q5_0_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        let mut flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                flat[b * b_cnt + bi] = q8k_to_q8_0(&batch_acts[bi][b]);
            }
        }
        gemm_tile4_q5_0_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemv_q8_0(tiles: &[Self], act: &[Q8_0SuperBlock]) -> [f32; 4] {
        gemv_tile4_q5_0(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8_0(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q5_0_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q3K {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q3k(tiles, act)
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
        gemm_tile4_q3k_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q2K {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q2k(tiles, act)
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
        gemm_tile4_q2k_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl<const F: u8, const N: usize> TileFormat for Tile4x256IQ2<F, N> {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_iq2::<F, N>(tiles, act)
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
        gemm_tile4_iq2_batch_flat::<F, N>(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl<const S: bool> TileFormat for Tile4x256IQ3<S> {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_iq3::<S>(tiles, act)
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
        gemm_tile4_iq3_batch_flat::<S>(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256IQ4XS {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_iq4xs(tiles, act)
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
        gemm_tile4_iq4xs_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256IQ4NL {
    const USES_Q8_0_ACT: bool = true;

    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        let v: Vec<Q8_0SuperBlock> = act[..tiles.len()].iter().map(q8k_to_q8_0).collect();
        gemv_tile4_iq4nl(tiles, &v)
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
        let flat: Vec<Q8_0SuperBlock> = acts_flat[..bpr * b_cnt].iter().map(q8k_to_q8_0).collect();
        gemm_tile4_iq4nl_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        let mut flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                flat[b * b_cnt + bi] = q8k_to_q8_0(&batch_acts[bi][b]);
            }
        }
        gemm_tile4_iq4nl_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemv_q8_0(tiles: &[Self], act: &[Q8_0SuperBlock]) -> [f32; 4] {
        gemv_tile4_iq4nl(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8_0(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_iq4nl_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q8_0 {
    const USES_Q8_0_ACT: bool = true;

    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        let v: Vec<Q8_0SuperBlock> = act[..tiles.len()].iter().map(q8k_to_q8_0).collect();
        gemv_tile4_q8_0(tiles, &v)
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
        let flat: Vec<Q8_0SuperBlock> = acts_flat[..bpr * b_cnt].iter().map(q8k_to_q8_0).collect();
        gemm_tile4_q8_0_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        let mut flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                flat[b * b_cnt + bi] = q8k_to_q8_0(&batch_acts[bi][b]);
            }
        }
        gemm_tile4_q8_0_batch_flat(tiles, bpr, b_cnt, &flat, out_batch);
    }

    #[inline]
    fn gemv_q8_0(tiles: &[Self], act: &[Q8_0SuperBlock]) -> [f32; 4] {
        gemv_tile4_q8_0(tiles, act)
    }

    #[inline]
    fn gemm_batch_flat_q8_0(
        tiles: &[Self],
        bpr: usize,
        b_cnt: usize,
        acts_flat: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q8_0_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q5K {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q5k(tiles, act)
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
        gemm_tile4_q5k_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let flat: Vec<Q8KBlock> = (0..bpr).flat_map(|b| batch_acts.iter().map(move |a| a[b])).collect();
        gemm_tile4_q5k_batch_flat(tiles, bpr, batch_acts.len(), &flat, out_batch);
    }
}

impl TileFormat for Tile4x256Q6 {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q6(tiles, act)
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
        gemm_tile4_q6_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q6_batch_multi(tiles, bpr, batch_acts, out_batch);
    }
}

impl TileFormat for Tile4x256Q8 {
    #[inline]
    fn gemv_q8k(tiles: &[Self], act: &[Q8KBlock]) -> [f32; 4] {
        gemv_tile4_q8(tiles, act)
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
        gemm_tile4_q8_batch_flat(tiles, bpr, b_cnt, acts_flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        _batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q8_batch_multi(tiles, bpr, batch_acts, out_batch);
    }
}
