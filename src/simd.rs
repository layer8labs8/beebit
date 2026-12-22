//! High-Density Pure-Rust AVX2 + FMA + F16C Micro-Kernels (`Tile4x256Q4`, `Tile4x256Q8`, `RowQ8`, `ColQ4`).
//!
//! Zero external C/C++ code. Uses `core::arch::x86_64` intrinsics to saturate dual load ports
//! and FMA/integer-SIMD units via 4-row simultaneous register blocking and integer super-block accumulation.

use crate::iq_fast::{gemv_iq2u_scalar, gemv_iq3u_scalar, Tile4x256IQ2U, Tile4x256IQ3U};
use crate::gguf::{dequantize_row_slice, f16_to_f32, f32_to_f16, unpack_q4k_scales, GgmlType};
use crate::memory::AlignedBytes;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

use std::sync::atomic::{AtomicU8, Ordering};

// 0 = uninitialized, 1 = runtime SIMD allowed, 2 = scalar-only forced (BEEBIT_SCALAR=1 or tests)
static SIMD_MODE: AtomicU8 = AtomicU8::new(0);
// 0 = uninitialized, 1 = AVX-512 VNNI allowed, 2 = disabled via BEEBIT_NO_AVX512
#[cfg(target_arch = "x86_64")]
static AVX512_MODE: AtomicU8 = AtomicU8::new(0);

/// Enables or disables runtime SIMD dispatch (used to test the portable scalar fallback).
pub fn set_force_scalar(disable_simd: bool) {
    SIMD_MODE.store(if disable_simd { 2 } else { 1 }, Ordering::Relaxed);
}

#[inline(always)]
fn simd_allowed() -> bool {
    let s = SIMD_MODE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 1;
    }
    let disabled = std::env::var_os("BEEBIT_SCALAR").is_some();
    SIMD_MODE.store(if disabled { 2 } else { 1 }, Ordering::Relaxed);
    !disabled
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn avx512_allowed() -> bool {
    let s = AVX512_MODE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 1;
    }
    let disabled = std::env::var_os("BEEBIT_NO_AVX512").is_some();
    AVX512_MODE.store(if disabled { 2 } else { 1 }, Ordering::Relaxed);
    !disabled
}

#[inline(always)]
pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_allowed()
            && avx512_allowed()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        simd_allowed()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_allowed() && is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_allowed() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_avx2_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_allowed() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_avx2_fma_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_allowed()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Quantized 256-element activation super-block (`Q8_K` layout).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Q8KBlock {
    pub qs: [i8; 256],
    pub bsums: [i16; 8],
    pub d: f32,
}

impl Default for Q8KBlock {
    fn default() -> Self {
        Self {
            qs: [0i8; 256],
            bsums: [0i16; 8],
            d: 0.0,
        }
    }
}

/// 256-element activation quantized as 8 independent 32-element `Q8_0` blocks (matching `llama.cpp`).
/// Prevents intra-256 outlier channels from collapsing precision in neighboring 32-element sub-blocks.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Q8_0SuperBlock {
    pub qs: [i8; 256],
    pub d: [f32; 8],
    pub bsums: [i32; 8],
}

impl Default for Q8_0SuperBlock {
    fn default() -> Self {
        Self {
            qs: [0i8; 256],
            d: [0.0; 8],
            bsums: [0; 8],
        }
    }
}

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

/// Native exact-repack 4-row x 256-col GGUF `Q3_K` super-tile (448 bytes): the original 2-bit
/// low parts, high-bit masks, sub-block scales (as `scale - 32`) and FP16 `d` of 4 rows.
/// `w = d * sc[e / 16] * q`, `q = low2 - (high bit ? 0 : 4)`, element order as llama.cpp.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q3K {
    pub qs: [[u8; 64]; 4],
    pub hm: [[u8; 32]; 4],
    pub sc: [[i8; 16]; 4],
    pub d_f16: [u16; 4],
    _pad: [u8; 24],
}

/// Native exact-repack 4-row x 256-col GGUF `IQ2_XXS` (`F = 0`, `N = 64`), `IQ2_XS` (`F = 1`,
/// `N = 72`) or `IQ2_S` (`F = 2`, `N = 80`) super-tile: per row the block bytes after `d`,
/// unchanged. `w = d * (2s + 1) / 8 * grid * sign`, one scale per 16 values.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ2<const F: u8, const N: usize> {
    pub body: [[u8; N]; 4],
    pub d_f16: [u16; 4],
}

/// Puts the 32 indices of one `IQ4` sub-block (low nibbles = values 0..16, high = 16..32) into
/// nibble `half` of the 32 bytes of `out`.
fn iq4_pack_sub_block(src: &[u8], out: &mut [u8], half: usize) {
    for j in 0..16 {
        out[j] |= (src[j] & 0x0F) << (4 * half);
        out[16 + j] |= (src[j] >> 4) << (4 * half);
    }
}

fn is_iq23(t: GgmlType) -> bool {
    matches!(t, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S)
}

/// Bytes of an unpacked 4 x 256 tile of an `IQ2`/`IQ3` type, 0 for other types.
pub fn iq_unpacked_tile_bytes(t: GgmlType) -> usize {
    match t {
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => std::mem::size_of::<Tile4x256IQ2U>(),
        GgmlType::IQ3XXS | GgmlType::IQ3S => std::mem::size_of::<Tile4x256IQ3U<true>>(),
        _ => 0,
    }
}

static IQ_UNPACK: AtomicU8 = AtomicU8::new(1);

/// Chooses the layout of `IQ2`/`IQ3` matrices built from now on: unpacked (default, about twice
/// the decode speed, 13-56% more RAM) or packed as in the file. Both give the same output bits.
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

/// Native exact-repack 4-row x 256-col GGUF `IQ4_XS` super-tile (576 bytes): the original 4-bit
/// grid indices, sub-block scales (as `scale - 32`) and FP16 `d` of 4 rows.
/// `w = d * sc[c] * KVALUES_IQ4NL[idx]`; value `e` of 32-value sub-block `c` is nibble `c % 2` of
/// `qs[c / 2 * 32 + e]`, so one 32-byte load covers two sub-blocks.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256IQ4XS {
    pub qs: [[u8; 128]; 4],
    pub sc: [[i8; 8]; 4],
    pub d_f16: [u16; 4],
    _pad: [u8; 24],
}

/// Native exact-repack 4-row x 256-col GGUF `Q2_K` super-tile (352 bytes).
/// `w = d * (sc[e / 16] & 15) * q - dmin * (sc[e / 16] >> 4)`, `q` 2-bit, element order as llama.cpp.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q2K {
    pub qs: [[u8; 64]; 4],
    pub sc: [[u8; 16]; 4],
    pub d_f16: [u16; 4],
    pub dmin_f16: [u16; 4],
    _pad: [u8; 16],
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
    /// Weights `[sub-block s in 0..8][row in 0..4][32]` (1024 bytes).
    pub qs: [[[i8; 32]; 4]; 8],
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
    /// Low 4 bits `[pair in 0..4][row in 0..4][byte in 0..32]` (512 bytes).
    pub qs: [[[u8; 32]; 4]; 4],
    /// High bit `[row in 0..4][byte in 0..32]` (128 bytes); bit `s` belongs to sub-block `s`.
    pub qh: [[u8; 32]; 4],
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
    /// `[pair in 0..4][row in 0..4][byte in 0..32]`
    /// Low nibble = sub-block `2*pair`, high nibble = sub-block `2*pair + 1`.
    pub qs: [[[u8; 32]; 4]; 4],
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
/// Chunk `c` = elements `32c .. 32c + 32` (sub-blocks `2c`, `2c + 1`).
#[repr(C, align(16))]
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
    /// 6-bit value `q` (0..64) of chunk `c`, row `r`, element `j` (scalar reference).
    #[inline]
    pub fn q(&self, c: usize, r: usize, j: usize) -> u8 {
        let lo = (self.ql[c / 2][r][j] >> (4 * (c % 2))) & 0x0F;
        let hi = (self.qh[c / 4][r][j] >> (2 * (c % 4))) & 0x03;
        lo | (hi << 4)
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
    const NEEDS_TRANSPOSED_Q8K: bool = true;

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
        acts_t_flat: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q4_batch_flat(tiles, bpr, b_cnt, acts_flat, acts_t_flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q4_batch_multi(tiles, bpr, batch_acts, batch_acts_t, out_batch);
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
    const NEEDS_TRANSPOSED_Q8K: bool = true;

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
        acts_t_flat: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        gemm_tile4_q5k_batch_flat(tiles, bpr, b_cnt, acts_flat, acts_t_flat, out_batch);
    }

    #[inline]
    fn gemm_batch_multi_q8k(
        tiles: &[Self],
        bpr: usize,
        batch_acts: &[&[Q8KBlock]],
        batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        let mut flat = vec![Q8KBlock::default(); bpr * b_cnt];
        let mut flat_t = vec![Q8KBlock::default(); bpr * b_cnt];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                flat[b * b_cnt + bi] = batch_acts[bi][b];
                flat_t[b * b_cnt + bi] = batch_acts_t[bi][b];
            }
        }
        gemm_tile4_q5k_batch_flat(tiles, bpr, b_cnt, &flat, &flat_t, out_batch);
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

/// Repacked 2D Matrix stored in contiguous cache-aligned `Tile4x256Q3`, `Tile4x256Q4`,
/// `Tile4x256Q6` or `Tile4x256Q8` slabs.
#[derive(Clone)]
pub enum TiledMatrix {
    I2S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        scale: f32,
        data: AlignedBytes,
    },
    Q3 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q4_0 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q4_1 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q4 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q5_0 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `Q5_1`: `w = d * q + m = d * (q - 16) + (m + 16 d)`, kept as `Q5_0` tiles plus one
    /// offset `m + 16 d` per `[tile][32-value sub-block][row]`.
    Q5_1 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
        offsets: Vec<[[f32; 4]; 8]>,
    },
    /// Exact GGUF `Q3_K` (original bits and scales), dotted with `Q8_K` activations.
    Q3K {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `Q2_K` (original bits and scales), dotted with `Q8_K` activations.
    Q2K {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ4_XS` (grid indices and scales kept), dotted with `Q8_K` activations.
    IQ4XS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ2_XXS` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ2XXS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ2_XS` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ2XS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ2_S` (raw block bytes kept), dotted with `Q8_K` activations.
    IQ2S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ3_XXS` (grid indices, signs and scales kept), dotted with `Q8_K` activations.
    IQ3XXS {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ3_S` (grid indices, signs and scales kept), dotted with `Q8_K` activations.
    IQ3S {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Any `IQ2` format with the weights unpacked to 3-bit codes (same values, faster decode).
    IQ2U {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// `IQ3_XXS` with the weights unpacked to 4-bit codes (same values, faster decode).
    IQ3XXSU {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// `IQ3_S` with the weights unpacked to 4-bit codes (same values, faster decode).
    IQ3SU {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `IQ4_NL` (grid indices and scales kept), dotted with `Q8_0` activations.
    IQ4NL {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    /// Exact GGUF `Q8_0` (scales and int8 weights kept), dotted with `Q8_0` activations.
    Q8_0 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q5K {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q6 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
    Q8 {
        rows: usize,
        cols: usize,
        padded_rows: usize,
        blocks_per_row: usize,
        data: AlignedBytes,
    },
}

impl TiledMatrix {
    #[inline]
    pub fn empty() -> Self {
        Self::Q4 {
            rows: 0,
            cols: 0,
            padded_rows: 0,
            blocks_per_row: 0,
            data: AlignedBytes::zeroed(0),
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match *self {
            Self::I2S { rows, .. }
            | Self::Q3 { rows, .. }
            | Self::Q4_0 { rows, .. }
            | Self::Q4_1 { rows, .. }
            | Self::Q4 { rows, .. }
            | Self::Q5_0 { rows, .. }
            | Self::Q5_1 { rows, .. }
            | Self::Q8_0 { rows, .. }
            | Self::IQ4NL { rows, .. }
            | Self::Q3K { rows, .. }
            | Self::Q2K { rows, .. }
            | Self::IQ4XS { rows, .. }
            | Self::IQ2XXS { rows, .. }
            | Self::IQ2XS { rows, .. }
            | Self::IQ2S { rows, .. }
            | Self::IQ3XXS { rows, .. }
            | Self::IQ3S { rows, .. }
            | Self::IQ2U { rows, .. }
            | Self::IQ3XXSU { rows, .. }
            | Self::IQ3SU { rows, .. }
            | Self::Q5K { rows, .. }
            | Self::Q6 { rows, .. }
            | Self::Q8 { rows, .. } => rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match *self {
            Self::I2S { cols, .. }
            | Self::Q3 { cols, .. }
            | Self::Q4_0 { cols, .. }
            | Self::Q4_1 { cols, .. }
            | Self::Q4 { cols, .. }
            | Self::Q5_0 { cols, .. }
            | Self::Q5_1 { cols, .. }
            | Self::Q8_0 { cols, .. }
            | Self::IQ4NL { cols, .. }
            | Self::Q3K { cols, .. }
            | Self::Q2K { cols, .. }
            | Self::IQ4XS { cols, .. }
            | Self::IQ2XXS { cols, .. }
            | Self::IQ2XS { cols, .. }
            | Self::IQ2S { cols, .. }
            | Self::IQ3XXS { cols, .. }
            | Self::IQ3S { cols, .. }
            | Self::IQ2U { cols, .. }
            | Self::IQ3XXSU { cols, .. }
            | Self::IQ3SU { cols, .. }
            | Self::Q5K { cols, .. }
            | Self::Q6 { cols, .. }
            | Self::Q8 { cols, .. } => cols,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Q5_1 { data, offsets, .. } => data.len() + std::mem::size_of_val(offsets.as_slice()),
            Self::I2S { data, .. }
            | Self::Q3 { data, .. }
            | Self::Q4_0 { data, .. }
            | Self::Q4_1 { data, .. }
            | Self::Q4 { data, .. }
            | Self::Q5_0 { data, .. }
            | Self::Q8_0 { data, .. }
            | Self::IQ4NL { data, .. }
            | Self::Q3K { data, .. }
            | Self::Q2K { data, .. }
            | Self::IQ4XS { data, .. }
            | Self::IQ2XXS { data, .. }
            | Self::IQ2XS { data, .. }
            | Self::IQ2S { data, .. }
            | Self::IQ3XXS { data, .. }
            | Self::IQ3S { data, .. }
            | Self::IQ2U { data, .. }
            | Self::IQ3XXSU { data, .. }
            | Self::IQ3SU { data, .. }
            | Self::Q5K { data, .. }
            | Self::Q6 { data, .. }
            | Self::Q8 { data, .. } => data.len(),
        }
    }

    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        match *self {
            Self::I2S { blocks_per_row, .. }
            | Self::Q3 { blocks_per_row, .. }
            | Self::Q4_0 { blocks_per_row, .. }
            | Self::Q4_1 { blocks_per_row, .. }
            | Self::Q4 { blocks_per_row, .. }
            | Self::Q5_0 { blocks_per_row, .. }
            | Self::Q5_1 { blocks_per_row, .. }
            | Self::Q8_0 { blocks_per_row, .. }
            | Self::IQ4NL { blocks_per_row, .. }
            | Self::Q3K { blocks_per_row, .. }
            | Self::Q2K { blocks_per_row, .. }
            | Self::IQ4XS { blocks_per_row, .. }
            | Self::IQ2XXS { blocks_per_row, .. }
            | Self::IQ2XS { blocks_per_row, .. }
            | Self::IQ2S { blocks_per_row, .. }
            | Self::IQ3XXS { blocks_per_row, .. }
            | Self::IQ3S { blocks_per_row, .. }
            | Self::IQ2U { blocks_per_row, .. }
            | Self::IQ3XXSU { blocks_per_row, .. }
            | Self::IQ3SU { blocks_per_row, .. }
            | Self::Q5K { blocks_per_row, .. }
            | Self::Q6 { blocks_per_row, .. }
            | Self::Q8 { blocks_per_row, .. } => blocks_per_row,
        }
    }

    #[inline]
    pub fn uses_q8_0_act(&self) -> bool {
        matches!(self, Self::Q4_0 { .. } | Self::Q4_1 { .. } | Self::Q5_0 { .. } | Self::Q5_1 { .. } | Self::Q8_0 { .. } | Self::IQ4NL { .. })
    }

    #[inline]
    pub fn supports_q8_0_act(&self) -> bool {
        matches!(
            self,
            Self::Q4_0 { .. } | Self::Q4_1 { .. } | Self::Q4 { .. } | Self::Q5_0 { .. } | Self::Q5_1 { .. } | Self::Q8_0 { .. } | Self::IQ4NL { .. }
        )
    }

    #[inline]
    pub fn needs_transposed_q8k(&self) -> bool {
        matches!(self, Self::Q4 { .. } | Self::Q5K { .. })
    }

    #[inline]
    pub fn same_tile_kind(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Self::Q4 { .. }, Self::Q4 { .. })
                | (Self::Q4_0 { .. }, Self::Q4_0 { .. })
                | (Self::Q4_1 { .. }, Self::Q4_1 { .. })
                | (Self::Q5_0 { .. }, Self::Q5_0 { .. })
                | (Self::Q8_0 { .. }, Self::Q8_0 { .. })
                | (Self::IQ4NL { .. }, Self::IQ4NL { .. })
                | (Self::Q3K { .. }, Self::Q3K { .. })
                | (Self::Q2K { .. }, Self::Q2K { .. })
                | (Self::IQ4XS { .. }, Self::IQ4XS { .. })
                | (Self::IQ2XXS { .. }, Self::IQ2XXS { .. })
                | (Self::IQ2XS { .. }, Self::IQ2XS { .. })
                | (Self::IQ2S { .. }, Self::IQ2S { .. })
                | (Self::IQ3XXS { .. }, Self::IQ3XXS { .. })
                | (Self::IQ3S { .. }, Self::IQ3S { .. })
                | (Self::IQ2U { .. }, Self::IQ2U { .. })
                | (Self::IQ3XXSU { .. }, Self::IQ3XXSU { .. })
                | (Self::IQ3SU { .. }, Self::IQ3SU { .. })
                | (Self::Q5K { .. }, Self::Q5K { .. })
                | (Self::Q3 { .. }, Self::Q3 { .. })
        )
    }

    #[inline]
    pub fn num_row_groups(&self) -> usize {
        match *self {
            Self::I2S { padded_rows, .. }
            | Self::Q3 { padded_rows, .. }
            | Self::Q4_0 { padded_rows, .. }
            | Self::Q4_1 { padded_rows, .. }
            | Self::Q4 { padded_rows, .. }
            | Self::Q5_0 { padded_rows, .. }
            | Self::Q5_1 { padded_rows, .. }
            | Self::Q8_0 { padded_rows, .. }
            | Self::IQ4NL { padded_rows, .. }
            | Self::Q3K { padded_rows, .. }
            | Self::Q2K { padded_rows, .. }
            | Self::IQ4XS { padded_rows, .. }
            | Self::IQ2XXS { padded_rows, .. }
            | Self::IQ2XS { padded_rows, .. }
            | Self::IQ2S { padded_rows, .. }
            | Self::IQ3XXS { padded_rows, .. }
            | Self::IQ3S { padded_rows, .. }
            | Self::IQ2U { padded_rows, .. }
            | Self::IQ3XXSU { padded_rows, .. }
            | Self::IQ3SU { padded_rows, .. }
            | Self::Q5K { padded_rows, .. }
            | Self::Q6 { padded_rows, .. }
            | Self::Q8 { padded_rows, .. } => padded_rows / 4,
        }
    }

    /// Packs a raw GGUF tensor into 4x256 tiles (zero-padding trailing columns when `cols % 256 != 0`,
    /// e.g. Qwen2.5-0.5B `hidden_size = 896`). Native BitNet `I2_S` (type 36) is kept in 2.0-bit
    /// `Tile4x256I2S`; native `Q4_0` / `Q4_1` are kept in exact `Tile4x256Q4_0` / `Tile4x256Q4_1`.
    pub fn from_gguf_raw(
        raw: &[u8],
        dtype: GgmlType,
        rows: usize,
        cols: usize,
        prefer_q4: bool,
    ) -> Self {
        assert_eq!(cols % 32, 0, "TiledMatrix cols ({cols}) must be divisible by 32");
        if dtype == GgmlType::I2S && cols % 256 == 0 {
            let (data, padded_rows, blocks_per_row, scale) =
                crate::tmac::pack_i2s_from_raw(raw, rows, cols);
            Self::I2S {
                rows,
                cols,
                padded_rows,
                blocks_per_row,
                scale,
                data,
            }
        } else if dtype == GgmlType::Q4_0 {
            Self::pack_q4_0_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::IQ4NL && !prefer_q4 {
            Self::pack_iq4nl_tiles_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q4_1 {
            Self::pack_q4_1_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q5_0 {
            Self::pack_q5_0_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q5_1 {
            Self::pack_q5_1_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q3K && cols % 256 == 0 {
            Self::pack_q3k_tiles_from_raw(raw, rows, cols)
        } else if cols % 256 == 0 && is_iq23(dtype) && iq_unpack() {
            match dtype {
                GgmlType::IQ2XXS => Self::unpack_iq2_from_raw::<0>(raw, rows, cols),
                GgmlType::IQ2XS => Self::unpack_iq2_from_raw::<1>(raw, rows, cols),
                GgmlType::IQ2S => Self::unpack_iq2_from_raw::<2>(raw, rows, cols),
                GgmlType::IQ3XXS => Self::unpack_iq3_from_raw::<false>(raw, rows, cols),
                _ => Self::unpack_iq3_from_raw::<true>(raw, rows, cols),
            }
        } else if dtype == GgmlType::IQ2XXS && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<0, 64>(raw, rows, cols)
        } else if dtype == GgmlType::IQ2XS && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<1, 72>(raw, rows, cols)
        } else if dtype == GgmlType::IQ2S && cols % 256 == 0 {
            Self::pack_iq2_tiles_from_raw::<2, 80>(raw, rows, cols)
        } else if dtype == GgmlType::IQ3XXS && cols % 256 == 0 {
            Self::pack_iq3_tiles_from_raw::<false>(raw, rows, cols)
        } else if dtype == GgmlType::IQ3S && cols % 256 == 0 {
            Self::pack_iq3_tiles_from_raw::<true>(raw, rows, cols)
        } else if dtype == GgmlType::IQ4XS && cols % 256 == 0 {
            Self::pack_iq4xs_tiles_from_raw(raw, rows, cols)
        } else if dtype == GgmlType::Q2K && cols % 256 == 0 {
            Self::pack_q2k_tiles_from_raw(raw, rows, cols)
        } else if !prefer_q4 && dtype == GgmlType::Q8_0 {
            Self::pack_q8_0_tiles_from_raw(raw, rows, cols)
        } else if !prefer_q4 && dtype == GgmlType::Q5K && cols % 256 == 0 {
            Self::pack_q5k_from_raw(raw, rows, cols)
        } else if !prefer_q4 && dtype == GgmlType::Q6K && cols % 256 == 0 {
            Self::pack_q6_from_raw(raw, rows, cols)
        } else if !prefer_q4
            && matches!(
                dtype,
                GgmlType::Q8_0 | GgmlType::Q6K | GgmlType::F16 | GgmlType::BF16 | GgmlType::F32
            )
        {
            Self::pack_q8_from_raw(raw, dtype, rows, cols)
        } else {
            Self::pack_q4_from_raw(raw, dtype, rows, cols)
        }
    }

    /// Exact repack of GGUF `Q4_0` rows into `Tile4x256Q4_0` (preserves every original FP16 scale
    /// and 4-bit nibble; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    pub fn pack_q4_0_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 18;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4_0>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4_0, n_tiles)
        };

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let row_base = r * row_raw_bytes;
                    for pair in 0..4 {
                        let s0 = 2 * pair;
                        let s1 = s0 + 1;
                        let g0 = b * 8 + s0;
                        let g1 = b * 8 + s1;
                        let mut n0 = [0u8; 32];
                        let mut n1 = [0u8; 32];
                        if g0 < total_sub {
                            let blk = &raw[row_base + g0 * 18..row_base + g0 * 18 + 18];
                            tile.d_f16[s0][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qs = &blk[2..18];
                            for j in 0..16 {
                                n0[j] = qs[j] & 0x0F;
                                n0[j + 16] = qs[j] >> 4;
                            }
                        }
                        if g1 < total_sub {
                            let blk = &raw[row_base + g1 * 18..row_base + g1 * 18 + 18];
                            tile.d_f16[s1][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qs = &blk[2..18];
                            for j in 0..16 {
                                n1[j] = qs[j] & 0x0F;
                                n1[j + 16] = qs[j] >> 4;
                            }
                        }
                        for j in 0..32 {
                            tile.qs[pair][r_local][j] = (n0[j] & 0x0F) | ((n1[j] & 0x0F) << 4);
                        }
                    }
                }
            }
        }
        Self::Q4_0 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q4_1` rows into `Tile4x256Q4_1` (preserves every original FP16
    /// scale, FP16 min, and 4-bit nibble; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    pub fn pack_q4_1_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 20;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4_1>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4_1, n_tiles)
        };

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let row_base = r * row_raw_bytes;
                    for pair in 0..4 {
                        let s0 = 2 * pair;
                        let s1 = s0 + 1;
                        let g0 = b * 8 + s0;
                        let g1 = b * 8 + s1;
                        let mut n0 = [0u8; 32];
                        let mut n1 = [0u8; 32];
                        if g0 < total_sub {
                            let blk = &raw[row_base + g0 * 20..row_base + g0 * 20 + 20];
                            tile.d_f16[s0][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            tile.m_f16[s0][r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                            let qs = &blk[4..20];
                            for j in 0..16 {
                                n0[j] = qs[j] & 0x0F;
                                n0[j + 16] = qs[j] >> 4;
                            }
                        }
                        if g1 < total_sub {
                            let blk = &raw[row_base + g1 * 20..row_base + g1 * 20 + 20];
                            tile.d_f16[s1][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            tile.m_f16[s1][r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                            let qs = &blk[4..20];
                            for j in 0..16 {
                                n1[j] = qs[j] & 0x0F;
                                n1[j + 16] = qs[j] >> 4;
                            }
                        }
                        for j in 0..32 {
                            tile.qs[pair][r_local][j] = (n0[j] & 0x0F) | ((n1[j] & 0x0F) << 4);
                        }
                    }
                }
            }
        }
        Self::Q4_1 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q5_0` rows into `Tile4x256Q5_0` (preserves every original FP16 scale
    /// and 5-bit unsigned weight; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    pub fn pack_q5_0_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 22;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q5_0>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q5_0, n_tiles)
        };

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let row_base = r * row_raw_bytes;
                    let mut hi_bytes = [0u8; 32];
                    for pair in 0..4 {
                        let s0 = 2 * pair;
                        let s1 = s0 + 1;
                        let g0 = b * 8 + s0;
                        let g1 = b * 8 + s1;
                        let mut n0 = [0u8; 32];
                        let mut n1 = [0u8; 32];
                        if g0 < total_sub {
                            let blk = &raw[row_base + g0 * 22..row_base + g0 * 22 + 22];
                            tile.d_f16[s0][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                            let qs = &blk[6..22];
                            for j in 0..16 {
                                n0[j] = qs[j] & 0x0F;
                                n0[j + 16] = qs[j] >> 4;
                                hi_bytes[j] |= (((qh >> j) & 1) as u8) << s0;
                                hi_bytes[j + 16] |= (((qh >> (j + 16)) & 1) as u8) << s0;
                            }
                        }
                        if g1 < total_sub {
                            let blk = &raw[row_base + g1 * 22..row_base + g1 * 22 + 22];
                            tile.d_f16[s1][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                            let qs = &blk[6..22];
                            for j in 0..16 {
                                n1[j] = qs[j] & 0x0F;
                                n1[j + 16] = qs[j] >> 4;
                                hi_bytes[j] |= (((qh >> j) & 1) as u8) << s1;
                                hi_bytes[j + 16] |= (((qh >> (j + 16)) & 1) as u8) << s1;
                            }
                        }
                        for j in 0..32 {
                            tile.qs[pair][r_local][j] = (n0[j] & 0x0F) | ((n1[j] & 0x0F) << 4);
                        }
                    }
                    tile.qh[r_local] = hi_bytes;
                }
            }
        }
        Self::Q5_0 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q5_1` rows: the 5-bit values and scales as `Q5_0` tiles, the mins as
    /// offsets (see [`TiledMatrix::Q5_1`]).
    pub fn pack_q5_1_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        // `Q5_1` blocks are `Q5_0` blocks with `m` after `d`.
        let mut q5_0 = Vec::with_capacity(raw.len() / 24 * 22);
        for blk in raw.chunks_exact(24) {
            q5_0.extend_from_slice(&blk[..2]);
            q5_0.extend_from_slice(&blk[4..]);
        }
        let Self::Q5_0 { rows, cols, padded_rows, blocks_per_row, data } = Self::pack_q5_0_from_raw(&q5_0, rows, cols) else {
            unreachable!()
        };
        let total_sub = cols / 32;
        let mut offsets = vec![[[0.0f32; 4]; 8]; padded_rows / 4 * blocks_per_row];
        for (i, blk) in raw.chunks_exact(24).take(rows * total_sub).enumerate() {
            let (r, sub) = (i / total_sub, i % total_sub);
            let d = crate::gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let m = crate::gguf::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            offsets[r / 4 * blocks_per_row + sub / 8][sub % 8][r % 4] = m + 16.0 * d;
        }
        Self::Q5_1 { rows, cols, padded_rows, blocks_per_row, data, offsets }
    }

    /// Exact repack of GGUF `Q3_K` rows (110 bytes per 256) into `Tile4x256Q3K`.
    pub fn pack_q3k_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q3K>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q3K, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * 110;
                    let blk = &raw[o..o + 110];
                    tile.hm[r_local].copy_from_slice(&blk[0..32]);
                    tile.qs[r_local].copy_from_slice(&blk[32..96]);
                    tile.sc[r_local] = crate::gguf::unpack_q3k_scales(&blk[96..108]);
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[108], blk[109]]);
                }
            }
        }
        Self::Q3K { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `IQ2_XXS` (`F = 0`), `IQ2_XS` (`F = 1`) or `IQ2_S` (`F = 2`) rows into
    /// `Tile4x256IQ2<F, N>`: each row's block bytes after `d` are kept unchanged.
    pub fn pack_iq2_tiles_from_raw<const F: u8, const N: usize>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let bs = N + 2;
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ2<F, N>>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ2<F, N>, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * bs;
                    tile.d_f16[r_local] = u16::from_le_bytes([raw[o], raw[o + 1]]);
                    tile.body[r_local].copy_from_slice(&raw[o + 2..o + bs]);
                }
            }
        }
        match F {
            0 => Self::IQ2XXS { rows, cols, padded_rows, blocks_per_row, data },
            1 => Self::IQ2XS { rows, cols, padded_rows, blocks_per_row, data },
            _ => Self::IQ2S { rows, cols, padded_rows, blocks_per_row, data },
        }
    }

    /// Exact repack of GGUF `IQ3_XXS` (`S = false`, 98 bytes per 256) or `IQ3_S` (`S = true`, 110
    /// bytes per 256) rows into `Tile4x256IQ3<S>`: grid indices kept, the sign bits of each 32-value
    /// sub-block expanded to one 32-bit mask (bit `v` = value `v` is negative), scales kept as `2s + 1`.
    pub fn pack_iq3_tiles_from_raw<const S: bool>(raw: &[u8], rows: usize, cols: usize) -> Self {
        use crate::iq_tables::KSIGNS_IQ2XS;
        assert_eq!(cols % 256, 0);
        let bs = if S { 110 } else { 98 };
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ3<S>>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ3<S>, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * bs;
                    let blk = &raw[o..o + bs];
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                    tile.qs[r_local].copy_from_slice(&blk[2..66]);
                    for ib in 0..8 {
                        if S {
                            tile.qh[r_local][ib] = blk[66 + ib];
                            let sg = &blk[74 + 4 * ib..78 + 4 * ib];
                            tile.signs[r_local][ib] = u32::from_le_bytes([sg[0], sg[1], sg[2], sg[3]]);
                            tile.sc[r_local][ib] = 2 * ((blk[106 + ib / 2] >> (4 * (ib % 2))) & 0x0F) + 1;
                        } else {
                            let a = &blk[66 + 4 * ib..70 + 4 * ib];
                            let aux = u32::from_le_bytes([a[0], a[1], a[2], a[3]]);
                            let mut m = 0u32;
                            for l in 0..4 {
                                m |= (KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32) << (8 * l);
                            }
                            tile.signs[r_local][ib] = m;
                            tile.sc[r_local][ib] = (2 * (aux >> 28) + 1) as u8;
                        }
                    }
                }
            }
        }
        if S {
            Self::IQ3S { rows, cols, padded_rows, blocks_per_row, data }
        } else {
            Self::IQ3XXS { rows, cols, padded_rows, blocks_per_row, data }
        }
    }

    /// Unpacked tiles from GGUF rows with `bs` bytes per 256 columns; `f` fills one row of a tile.
    fn iq_tiles_from_raw<T>(raw: &[u8], bs: usize, rows: usize, bpr: usize, f: impl Fn(&[u8], &mut T, usize)) -> AlignedBytes {
        let n_tiles = rows.div_ceil(4) * bpr;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<T>());
        // SAFETY: the buffer holds `n_tiles` zeroed plain-data tiles and is 64-byte aligned.
        let tiles = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut T, n_tiles) };
        for r in 0..rows {
            for b in 0..bpr {
                let o = (r * bpr + b) * bs;
                f(&raw[o..o + bs], &mut tiles[r / 4 * bpr + b], r % 4);
            }
        }
        data
    }

    /// `IQ2_XXS` (`F = 0`), `IQ2_XS` (`F = 1`) or `IQ2_S` (`F = 2`) rows as `Tile4x256IQ2U`.
    pub fn unpack_iq2_from_raw<const F: u8>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let bpr = cols / 256;
        let data = Self::iq_tiles_from_raw(raw, 66 + 8 * F as usize, rows, bpr, crate::iq_fast::unpack_iq2_block::<F>);
        Self::IQ2U { rows, cols, padded_rows: (rows + 3) & !3, blocks_per_row: bpr, data }
    }

    /// `IQ3_XXS` (`S = false`) or `IQ3_S` (`S = true`) rows as `Tile4x256IQ3U<S>`.
    pub fn unpack_iq3_from_raw<const S: bool>(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let (bpr, padded_rows) = (cols / 256, (rows + 3) & !3);
        let bs = if S { 110 } else { 98 };
        let data = Self::iq_tiles_from_raw(raw, bs, rows, bpr, crate::iq_fast::unpack_iq3_block::<S>);
        if S {
            Self::IQ3SU { rows, cols, padded_rows, blocks_per_row: bpr, data }
        } else {
            Self::IQ3XXSU { rows, cols, padded_rows, blocks_per_row: bpr, data }
        }
    }

    /// Exact repack of GGUF `IQ4_XS` rows (136 bytes per 256) into `Tile4x256IQ4XS`.
    pub fn pack_iq4xs_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ4XS>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ4XS, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * 136;
                    let blk = &raw[o..o + 136];
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                    tile.sc[r_local] = crate::gguf::unpack_iq4xs_scales(&blk[2..8]);
                    for c in 0..8 {
                        iq4_pack_sub_block(&blk[8 + c * 16..24 + c * 16], &mut tile.qs[r_local][c / 2 * 32..c / 2 * 32 + 32], c % 2);
                    }
                }
            }
        }
        Self::IQ4XS { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `Q2_K` rows (84 bytes per 256) into `Tile4x256Q2K`.
    pub fn pack_q2k_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q2K>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q2K, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let o = (r * blocks_per_row + b) * 84;
                    let blk = &raw[o..o + 84];
                    tile.sc[r_local].copy_from_slice(&blk[0..16]);
                    tile.qs[r_local].copy_from_slice(&blk[16..80]);
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[80], blk[81]]);
                    tile.dmin_f16[r_local] = u16::from_le_bytes([blk[82], blk[83]]);
                }
            }
        }
        Self::Q2K { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `Q8_0` rows into `Tile4x256Q8_0` (every FP16 scale and int8 weight
    /// kept; zero-pads trailing sub-blocks when `cols % 256 != 0`).
    /// Exact repack of GGUF `IQ4_NL` rows (18 bytes per 32) into `Tile4x256IQ4NL`.
    pub fn pack_iq4nl_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols.div_ceil(256);
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 18;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256IQ4NL>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256IQ4NL, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    for s in 0..8 {
                        let g = b * 8 + s;
                        if g >= total_sub {
                            break;
                        }
                        let o = r * row_raw_bytes + g * 18;
                        tile.d_f16[s][r_local] = u16::from_le_bytes([raw[o], raw[o + 1]]);
                        iq4_pack_sub_block(&raw[o + 2..o + 18], &mut tile.qs[s / 2][r_local], s % 2);
                    }
                }
            }
        }
        Self::IQ4NL { rows, cols, padded_rows, blocks_per_row, data }
    }

    pub fn pack_q8_0_tiles_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols.div_ceil(256);
        let total_sub = cols / 32;
        let row_raw_bytes = total_sub * 34;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q8_0>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q8_0, n_tiles)
        };
        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    for s in 0..8 {
                        let g = b * 8 + s;
                        if g >= total_sub {
                            break;
                        }
                        let o = r * row_raw_bytes + g * 34;
                        let blk = &raw[o..o + 34];
                        tile.d_f16[s][r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                        for j in 0..32 {
                            tile.qs[s][r_local][j] = blk[2 + j] as i8;
                        }
                    }
                }
            }
        }
        Self::Q8_0 { rows, cols, padded_rows, blocks_per_row, data }
    }

    /// Exact repack of GGUF `Q5_K` rows into `Tile4x256Q5K`.
    pub fn pack_q5k_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q5K>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q5K, n_tiles)
        };
        let row_raw_bytes = blocks_per_row * 176;

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    let blk_off = r * row_raw_bytes + b * 176;
                    let blk = &raw[blk_off..blk_off + 176];
                    tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                    tile.dmin_f16[r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                    let (sc, mn) = unpack_q4k_scales(&blk[4..16]);
                    for s in 0..8 {
                        tile.sc[s][r_local] = sc[s];
                        tile.mn[r_local][s] = mn[s];
                    }
                    tile.qh[r_local].copy_from_slice(&blk[16..48]);
                    let qs_src = &blk[48..176];
                    for pair in 0..4 {
                        tile.qs[pair][r_local]
                            .copy_from_slice(&qs_src[pair * 32..pair * 32 + 32]);
                    }
                }
            }
        }
        Self::Q5K {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Exact repack of GGUF `Q6_K` rows into `Tile4x256Q6`.
    pub fn pack_q6_from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = cols / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256Q6>());
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q6, n_tiles)
        };
        let row_bytes = blocks_per_row * 210;
        for r in 0..rows {
            let (rg, r_local) = (r / 4, r % 4);
            for b in 0..blocks_per_row {
                let blk = &raw[r * row_bytes + b * 210..r * row_bytes + (b + 1) * 210];
                let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
                // Decode the GGUF block into q[e] in 0..64 (see dequantize_row_slice for Q6K).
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
                let tile = &mut tiles[rg * blocks_per_row + b];
                tile.d_f16[r_local] = u16::from_le_bytes([blk[208], blk[209]]);
                for s in 0..16 {
                    tile.sc[s][r_local] = sc[s] as i8;
                }
                for p in 0..4 {
                    for j in 0..32 {
                        tile.ql[p][r_local][j] =
                            (q[64 * p + j] & 0x0F) | ((q[64 * p + 32 + j] & 0x0F) << 4);
                    }
                }
                for g in 0..2 {
                    for j in 0..32 {
                        let mut v = 0u8;
                        for k in 0..4 {
                            v |= ((q[(4 * g + k) * 32 + j] >> 4) & 0x03) << (2 * k);
                        }
                        tile.qh[g][r_local][j] = v;
                    }
                }
            }
        }
        Self::Q6 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    pub fn pack_q4_from_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4, n_tiles)
        };

        let row_raw_bytes = dtype.byte_size(cols);
        let mut f32_rows = [[0.0f32; 256]; 4];

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                if dtype == GgmlType::Q4K && cols % 256 == 0 {
                    // Exact fast repack from GGUF Q4_K
                    for r_local in 0..4 {
                        let r = rg * 4 + r_local;
                        if r >= rows {
                            continue;
                        }
                        let blk_off = r * row_raw_bytes + b * 144;
                        let blk = &raw[blk_off..blk_off + 144];
                        tile.d_f16[r_local] = u16::from_le_bytes([blk[0], blk[1]]);
                        tile.dmin_f16[r_local] = u16::from_le_bytes([blk[2], blk[3]]);
                        let (sc, mn) = unpack_q4k_scales(&blk[4..16]);
                        for s in 0..8 {
                            tile.sc[s][r_local] = sc[s];
                            tile.mn[r_local][s] = mn[s];
                        }
                        let qs_src = &blk[16..144];
                        // In Q4_K, chunk `pair` (0..4) already stores sub-block `2*pair` in low nibble
                        // and sub-block `2*pair + 1` in high nibble across 32 bytes!
                        for pair in 0..4 {
                            tile.qs[pair][r_local]
                                .copy_from_slice(&qs_src[pair * 32..pair * 32 + 32]);
                        }
                    }
                } else if dtype == GgmlType::Q4_0 {
                    // Exact sign-folded repack of up to 8 x Q4_0 blocks into Tile4x256Q4
                    // (trailing sub-blocks beyond `cols` are zero-padded with `sc = mn = 0`).
                    let total_q4_sub = cols / 32;
                    for r_local in 0..4 {
                        let r = rg * 4 + r_local;
                        if r >= rows {
                            continue;
                        }
                        let mut abs_d = [0.0f32; 8];
                        let mut m_val = [0.0f32; 8];
                        let mut nibbles = [[0u8; 32]; 8];

                        for s in 0..8 {
                            let sub_idx = b * 8 + s;
                            if sub_idx >= total_q4_sub {
                                continue;
                            }
                            let blk_off = r * row_raw_bytes + sub_idx * 18;
                            let blk = &raw[blk_off..blk_off + 18];
                            let d_orig = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                            let qs = &blk[2..18];
                            if d_orig >= 0.0 {
                                abs_d[s] = d_orig;
                                m_val[s] = 8.0 * d_orig;
                                for j in 0..16 {
                                    nibbles[s][j] = qs[j] & 0x0F;
                                    nibbles[s][j + 16] = qs[j] >> 4;
                                }
                            } else {
                                let ad = -d_orig;
                                abs_d[s] = ad;
                                m_val[s] = 7.0 * ad;
                                for j in 0..16 {
                                    nibbles[s][j] = 15 - (qs[j] & 0x0F);
                                    nibbles[s][j + 16] = 15 - (qs[j] >> 4);
                                }
                            }
                        }

                        let max_d = abs_d.iter().copied().fold(0.0f32, f32::max);
                        let max_m = m_val.iter().copied().fold(0.0f32, f32::max);
                        let super_d = if max_d > 0.0 { max_d / 127.0 } else { 0.0 };
                        let super_m = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };
                        let d_h = f32_to_f16(super_d);
                        let m_h = f32_to_f16(super_m);
                        let eff_d = f16_to_f32(d_h);
                        let eff_m = f16_to_f32(m_h);

                        tile.d_f16[r_local] = d_h;
                        tile.dmin_f16[r_local] = m_h;

                        for s in 0..8 {
                            tile.sc[s][r_local] = if eff_d > 0.0 {
                                (abs_d[s] / eff_d).round().clamp(0.0, 127.0) as u8
                            } else {
                                0
                            };
                            tile.mn[r_local][s] = if eff_m > 0.0 {
                                (m_val[s] / eff_m).round().clamp(0.0, 127.0) as u8
                            } else {
                                0
                            };
                        }
                        for pair in 0..4 {
                            let s0 = 2 * pair;
                            let s1 = 2 * pair + 1;
                            for j in 0..32 {
                                tile.qs[pair][r_local][j] =
                                    (nibbles[s0][j] & 0x0F) | ((nibbles[s1][j] & 0x0F) << 4);
                            }
                        }
                    }
                } else {
                    // General asymmetric Q4_K-style quantizer for F32/F16/BF16/Q5_K/Q6_K/Q8_0
                    let (blk_elems, blk_bytes) = dtype.block_geometry();
                    let valid_elems = (cols - b * 256).min(256);
                    let valid_raw_len = (valid_elems / blk_elems) * blk_bytes;
                    let block_raw_off = (b * 256 / blk_elems) * blk_bytes;
                    for r_local in 0..4 {
                        let r = rg * 4 + r_local;
                        if r >= rows {
                            continue;
                        }
                        if valid_elems < 256 {
                            f32_rows[r_local][valid_elems..].fill(0.0);
                        }
                        let off = r * row_raw_bytes + block_raw_off;
                        dequantize_row_slice(
                            &raw[off..off + valid_raw_len],
                            dtype,
                            &mut f32_rows[r_local][..valid_elems],
                        );
                        quantize_f32_256_into_tile_row(&f32_rows[r_local], tile, r_local);
                    }
                }
            }
        }

        Self::Q4 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    pub fn pack_q8_from_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q8>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q8, n_tiles)
        };

        let row_raw_bytes = dtype.byte_size(cols);
        let mut f32_buf = [0.0f32; 256];

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                let valid_elems = (cols - b * 256).min(256);
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r >= rows {
                        continue;
                    }
                    if dtype == GgmlType::Q6K && cols % 256 == 0 {
                        // Exact unpack of Q6_K directly into Tile4x256Q8
                        let off = r * row_raw_bytes + b * 210;
                        let blk = &raw[off..off + 210];
                        let ql = &blk[0..128];
                        let qh = &blk[128..192];
                        let sc = &blk[192..208];
                        tile.d_f16[r_local] = u16::from_le_bytes([blk[208], blk[209]]);

                        let mut q_vals = [0i8; 256];
                        for n_half in 0..2 {
                            let ql_p = &ql[n_half * 64..n_half * 64 + 64];
                            let qh_p = &qh[n_half * 32..n_half * 32 + 32];
                            let base = n_half * 128;
                            for l in 0..32 {
                                q_vals[base + l] =
                                    (((ql_p[l] & 0x0F) | ((qh_p[l] & 0x03) << 4)) as i8) - 32;
                                q_vals[base + l + 32] = (((ql_p[l + 32] & 0x0F)
                                    | (((qh_p[l] >> 2) & 0x03) << 4))
                                    as i8)
                                    - 32;
                                q_vals[base + l + 64] =
                                    (((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 0x03) << 4)) as i8) - 32;
                                q_vals[base + l + 96] = (((ql_p[l + 32] >> 4)
                                    | (((qh_p[l] >> 6) & 0x03) << 4))
                                    as i8)
                                    - 32;
                            }
                        }
                        for is in 0..16 {
                            // Clamp -128 -> -127 just in case to prevent vpabsb overflow
                            let s_i8 = (sc[is] as i8).max(-127);
                            tile.sc[is][r_local] = s_i8;
                        }
                        for chunk in 0..8 {
                            tile.qs[chunk][r_local]
                                .copy_from_slice(&q_vals[chunk * 32..chunk * 32 + 32]);
                        }
                    } else {
                        let (blk_elems, blk_bytes) = dtype.block_geometry();
                        let valid_raw_len = (valid_elems / blk_elems) * blk_bytes;
                        let off = r * row_raw_bytes + (b * 256 / blk_elems) * blk_bytes;
                        if valid_elems < 256 {
                            f32_buf[valid_elems..].fill(0.0);
                        }
                        dequantize_row_slice(
                            &raw[off..off + valid_raw_len],
                            dtype,
                            &mut f32_buf[..valid_elems],
                        );
                        quantize_f32_256_into_q8_tile_row(&f32_buf, tile, r_local);
                    }
                }
            }
        }

        Self::Q8 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    pub fn from_f32_slice(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(weights.len(), rows * cols);
        assert!(cols > 0);
        let padded_rows = (rows + 3) & !3;
        let blocks_per_row = (cols + 255) / 256;
        let n_tiles = (padded_rows / 4) * blocks_per_row;
        let tile_size = std::mem::size_of::<Tile4x256Q4>();
        let mut data = AlignedBytes::zeroed(n_tiles * tile_size);
        let tiles = unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256Q4, n_tiles)
        };
        let mut pad_buf = [0.0f32; 256];

        for rg in 0..(padded_rows / 4) {
            for b in 0..blocks_per_row {
                let tile = &mut tiles[rg * blocks_per_row + b];
                let valid = (cols - b * 256).min(256);
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    if r < rows {
                        let off = r * cols + b * 256;
                        if valid == 256 {
                            quantize_f32_256_into_tile_row(&weights[off..off + 256], tile, r_local);
                        } else {
                            pad_buf[..valid].copy_from_slice(&weights[off..off + valid]);
                            pad_buf[valid..].fill(0.0);
                            quantize_f32_256_into_tile_row(&pad_buf, tile, r_local);
                        }
                    }
                }
            }
        }

        Self::Q4 {
            rows,
            cols,
            padded_rows,
            blocks_per_row,
            data,
        }
    }

    /// Concatenates multiple equal-format `TiledMatrix` (`Q4`, `Q4_0`, or `Q4_1`) vertically (e.g. `[W_Q; W_K; W_V]`)
    /// so all rows share a single L1-cached activation vector and single spin-pool dispatch!
    pub fn concat_rows_q4(parts: &[Self]) -> Self {
        let cols = parts[0].cols();
        let blocks_per_row = parts[0].blocks_per_row();
        let mut total_rows = 0usize;
        for p in parts {
            assert_eq!(p.cols(), cols);
            assert_eq!(
                p.rows() % 4,
                0,
                "concat_rows_q4 requires part rows divisible by 4"
            );
            total_rows += p.rows();
        }
        let slab_refs: Vec<(&AlignedBytes, usize)> = parts
            .iter()
            .map(|p| {
                assert!(p.same_tile_kind(&parts[0]), "concat_rows_q4 expects uniform parts");
                let (Self::Q4_0 { data, .. }
                | Self::Q4_1 { data, .. }
                | Self::Q4 { data, .. }
                | Self::Q5_0 { data, .. }
                | Self::Q8_0 { data, .. }
                | Self::IQ4NL { data, .. }
                | Self::Q3K { data, .. }
                | Self::Q2K { data, .. }
                | Self::IQ4XS { data, .. }
                | Self::IQ2XXS { data, .. }
                | Self::IQ2XS { data, .. }
                | Self::IQ2S { data, .. }
                | Self::IQ3XXS { data, .. }
                | Self::IQ3S { data, .. }
                | Self::IQ2U { data, .. }
                | Self::IQ3XXSU { data, .. }
                | Self::IQ3SU { data, .. }
                | Self::Q5K { data, .. }
                | Self::Q3 { data, .. }) = p
                else {
                    panic!("concat_rows_q4 expects uniform Q4, Q4_0, Q4_1, Q5_0, Q5K, or Q3 parts");
                };
                (data, p.num_row_groups())
            })
            .collect();
        match parts[0] {
            Self::Q4_0 { .. } => Self::Q4_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q4_0>(&slab_refs, blocks_per_row),
            },
            Self::Q4_1 { .. } => Self::Q4_1 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q4_1>(&slab_refs, blocks_per_row),
            },
            Self::Q4 { .. } => Self::Q4 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q4>(&slab_refs, blocks_per_row),
            },
            Self::Q5_0 { .. } => Self::Q5_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q5_0>(&slab_refs, blocks_per_row),
            },
            Self::Q8_0 { .. } => Self::Q8_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q8_0>(&slab_refs, blocks_per_row),
            },
            Self::IQ4NL { .. } => Self::IQ4NL {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ4NL>(&slab_refs, blocks_per_row),
            },
            Self::Q3K { .. } => Self::Q3K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q3K>(&slab_refs, blocks_per_row),
            },
            Self::Q2K { .. } => Self::Q2K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q2K>(&slab_refs, blocks_per_row),
            },
            Self::IQ4XS { .. } => Self::IQ4XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ4XS>(&slab_refs, blocks_per_row),
            },
            Self::IQ2XXS { .. } => Self::IQ2XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2XXS>(&slab_refs, blocks_per_row),
            },
            Self::IQ2XS { .. } => Self::IQ2XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2XS>(&slab_refs, blocks_per_row),
            },
            Self::IQ2S { .. } => Self::IQ2S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2S>(&slab_refs, blocks_per_row),
            },
            Self::IQ3XXS { .. } => Self::IQ3XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3XXS>(&slab_refs, blocks_per_row),
            },
            Self::IQ3S { .. } => Self::IQ3S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3S>(&slab_refs, blocks_per_row),
            },
            Self::IQ2U { .. } => Self::IQ2U {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ2U>(&slab_refs, blocks_per_row),
            },
            Self::IQ3XXSU { .. } => Self::IQ3XXSU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3U<false>>(&slab_refs, blocks_per_row),
            },
            Self::IQ3SU { .. } => Self::IQ3SU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256IQ3U<true>>(&slab_refs, blocks_per_row),
            },
            Self::Q5K { .. } => Self::Q5K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q5K>(&slab_refs, blocks_per_row),
            },
            Self::Q3 { .. } => Self::Q3 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row,
                data: concat_tile_slabs::<Tile4x256Q3>(&slab_refs, blocks_per_row),
            },
            _ => panic!("concat_rows_q4 expects uniform Q4, Q4_0, Q4_1, Q5_0, Q5K, or Q3 parts"),
        }
    }

    /// Computes 4 output dot products `out4 = W[rg*4 .. rg*4+4, :] * x_q8k` simultaneously.
    #[inline]
    pub fn gemv_row_group(&self, rg: usize, act: &[Q8KBlock]) -> [f32; 4] {
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                crate::tmac::gemv_tile4_i2s(&tiles[rg * bpr..(rg + 1) * bpr], &act[..bpr], *scale)
            }
            Self::Q3 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q3>(data, *blocks_per_row, rg, act)
            }
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q4_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q4_1>(data, *blocks_per_row, rg, act)
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q4>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q5_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_1 { blocks_per_row, .. } => {
                let q8_0: Vec<Q8_0SuperBlock> = act[..*blocks_per_row].iter().map(q8k_to_q8_0).collect();
                self.gemv_row_group_q8_0(rg, &q8_0)
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q8_0>(data, *blocks_per_row, rg, act)
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ4NL>(data, *blocks_per_row, rg, act)
            }
            Self::Q3K { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q3K>(data, *blocks_per_row, rg, act)
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q2K>(data, *blocks_per_row, rg, act)
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ4XS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2XXS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2XS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2S>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3XXS>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3S>(data, *blocks_per_row, rg, act)
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ2U>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3U<false>>(data, *blocks_per_row, rg, act)
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256IQ3U<true>>(data, *blocks_per_row, rg, act)
            }
            Self::Q5K { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q5K>(data, *blocks_per_row, rg, act)
            }
            Self::Q6 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q6>(data, *blocks_per_row, rg, act)
            }
            Self::Q8 { blocks_per_row, data, .. } => {
                slab_gemv_q8k::<Tile4x256Q8>(data, *blocks_per_row, rg, act)
            }
        }
    }

    /// Scalar reference of [`Self::gemv_row_group`] for the formats that have one (`Q3_K`, `Q2_K`);
    /// tests check the SIMD kernels against it bit for bit.
    pub fn gemv_row_group_scalar(&self, rg: usize, act: &[Q8KBlock]) -> Option<[f32; 4]> {
        match self {
            Self::Q3K { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256Q3K>(data);
                Some(gemv_tile4_q3k_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256Q2K>(data);
                Some(gemv_tile4_q2k_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ4XS>(data);
                Some(gemv_tile4_iq4xs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2XXS>(data);
                Some(gemv_tile4_iq2xxs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2XS>(data);
                Some(gemv_tile4_iq2xs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2S>(data);
                Some(gemv_tile4_iq2s_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3XXS>(data);
                Some(gemv_tile4_iq3xxs_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3S>(data);
                Some(gemv_tile4_iq3s_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ2U>(data);
                Some(gemv_iq2u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3U<false>>(data);
                Some(gemv_iq3u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                let t = tiles_from_bytes::<Tile4x256IQ3U<true>>(data);
                Some(gemv_iq3u_scalar(&t[rg * blocks_per_row..(rg + 1) * blocks_per_row], act))
            }
            _ => None,
        }
    }

    /// Computes 4 output dot products `out4 = W[rg*4 .. rg*4+4, :] * x_q8_0` using 32-element
    /// `Q8_0SuperBlock` activations (matching `llama.cpp`'s `Q4_0 x Q8_0` and `Q4_1 x Q8_0` precision!).
    #[inline]
    pub fn gemv_row_group_q8_0(&self, rg: usize, act: &[Q8_0SuperBlock]) -> [f32; 4] {
        match self {
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q4_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q4_1>(data, *blocks_per_row, rg, act)
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q4>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q5_0>(data, *blocks_per_row, rg, act)
            }
            Self::Q5_1 { blocks_per_row, data, offsets, .. } => {
                let bpr = *blocks_per_row;
                let mut out = slab_gemv_q8_0::<Tile4x256Q5_0>(data, bpr, rg, act);
                add_q5_1_offsets(&offsets[rg * bpr..(rg + 1) * bpr], act, 1, 0, &mut out);
                out
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256Q8_0>(data, *blocks_per_row, rg, act)
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemv_q8_0::<Tile4x256IQ4NL>(data, *blocks_per_row, rg, act)
            }
            _ => panic!("gemv_row_group_q8_0 called on unsupported TiledMatrix variant"),
        }
    }

    /// Block-major contiguous batched GEMM over `n_rg` consecutive row groups using 32-element
    /// `Q8_0SuperBlock` activations (`acts_block_major[b * b_cnt + bi]`).
    #[inline]
    pub fn gemm_row_groups_batch_flat_q8_0(
        &self,
        rg0: usize,
        n_rg: usize,
        b_cnt: usize,
        acts_block_major: &[Q8_0SuperBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        match self {
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q4_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q4_1>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q4>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q5_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::Q5_1 { blocks_per_row, data, offsets, .. } => {
                let bpr = *blocks_per_row;
                slab_gemm_batch_flat_q8_0::<Tile4x256Q5_0>(data, bpr, rg0, n_rg, b_cnt, acts_block_major, out_batch);
                for j in 0..n_rg {
                    let off = &offsets[(rg0 + j) * bpr..(rg0 + j + 1) * bpr];
                    for bi in 0..b_cnt {
                        add_q5_1_offsets(off, acts_block_major, b_cnt, bi, &mut out_batch[j * b_cnt + bi]);
                    }
                }
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256Q8_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8_0::<Tile4x256IQ4NL>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, out_batch,
                );
            }
            _ => panic!("gemm_row_groups_batch_flat_q8_0 called on unsupported TiledMatrix variant"),
        }
    }

    /// Fast per-vector `W1.58A8` integer AVX2 GEMV for native BitNet `I2_S` matrices.
    #[inline]
    pub fn gemv_row_group_w158a8(&self, rg: usize, act: &crate::tmac::ActI8) -> [f32; 4] {
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                let row_tiles = &tiles[rg * bpr..(rg + 1) * bpr];
                crate::tmac::gemv_tile4_i2s_w158a8(row_tiles, act, *scale)
            }
            _ => panic!("gemv_row_group_w158a8 called on non-I2S TiledMatrix"),
        }
    }

    /// Fast per-vector `W1.58A8` batched multi-row-group GEMM for native BitNet `I2_S` matrices.
    /// `out_batch[j * acts.len() + bi]` receives row group `rg0 + j` for token `bi`.
    #[inline]
    pub fn gemm_row_groups_w158a8_batch(
        &self,
        rg0: usize,
        n_rg: usize,
        acts: &[crate::tmac::ActI8],
        out_batch: &mut [[f32; 4]],
    ) {
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                let row_tiles = &tiles[rg0 * bpr..(rg0 + n_rg) * bpr];
                crate::tmac::gemm_tile4_i2s_w158a8_batch_multi(
                    row_tiles,
                    bpr,
                    acts,
                    *scale,
                    out_batch,
                );
            }
            _ => panic!("gemm_row_groups_w158a8_batch called on non-I2S TiledMatrix"),
        }
    }

    /// Micro-batched GEMM: unpacks each weight tile ONCE in AVX2 registers and multiplies
    /// against all `batch_acts` tokens simultaneously (`up to 8x` less weight bandwidth & unpacking!).
    ///
    /// `batch_acts_t` must hold the same activations as `batch_acts`, converted with
    /// [`transpose_q8k_subblocks`] (only the Q4 kernel reads it).
    #[inline]
    pub fn gemm_row_group_batch(
        &self,
        rg: usize,
        batch_acts: &[&[Q8KBlock]],
        batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        self.gemm_row_groups_batch(rg, 1, batch_acts, batch_acts_t, out_batch);
    }

    /// Batched GEMM over `n_rg` consecutive row groups `rg0 .. rg0 + n_rg` (4 rows each).
    /// `out_batch[j * B + bi]` receives row group `rg0 + j` for token `bi` (`B = batch_acts.len()`).
    /// Results are identical to calling [`Self::gemm_row_group_batch`] once per row group.
    #[inline]
    pub fn gemm_row_groups_batch(
        &self,
        rg0: usize,
        n_rg: usize,
        batch_acts: &[&[Q8KBlock]],
        batch_acts_t: &[&[Q8KBlock]],
        out_batch: &mut [[f32; 4]],
    ) {
        let b_cnt = batch_acts.len();
        match self {
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                for j in 0..n_rg {
                    let rg = rg0 + j;
                    let row_tiles = &tiles[rg * bpr..(rg + 1) * bpr];
                    crate::tmac::gemm_tile4_i2s_batch(
                        row_tiles,
                        batch_acts,
                        *scale,
                        &mut out_batch[j * b_cnt..(j + 1) * b_cnt],
                    );
                }
            }
            Self::Q3 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q3>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q4_0>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q4_1>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q4>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q5_0>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q5_1 { blocks_per_row, .. } => {
                let flat: Vec<Q8_0SuperBlock> =
                    (0..*blocks_per_row).flat_map(|b| batch_acts.iter().map(move |a| q8k_to_q8_0(&a[b]))).collect();
                self.gemm_row_groups_batch_flat_q8_0(rg0, n_rg, batch_acts.len(), &flat, out_batch);
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q8_0>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ4NL>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q3K { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q3K>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q2K>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ4XS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2XXS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2XS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2S>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3XXS>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3S>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ2U>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3U<false>>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256IQ3U<true>>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q5K { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q5K>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q6 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q6>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
            Self::Q8 { blocks_per_row, data, .. } => {
                slab_gemm_batch_multi_q8k::<Tile4x256Q8>(
                    data, *blocks_per_row, rg0, n_rg, batch_acts, batch_acts_t, out_batch,
                );
            }
        }
    }

    /// High-throughput block-major contiguous batched GEMM over `n_rg` consecutive row groups.
    /// `acts_block_major` has layout `[b * b_cnt + bi]` (regular `Q8KBlock`);
    /// `acts_t_block_major` has layout `[b * b_cnt + bi]` (sub-block-transposed `Q8KBlock`).
    /// Eliminates pointer chasing & L1 set-associativity conflict misses across tokens!
    #[inline]
    pub fn gemm_row_groups_batch_flat(
        &self,
        rg0: usize,
        n_rg: usize,
        b_cnt: usize,
        acts_block_major: &[Q8KBlock],
        acts_t_block_major: &[Q8KBlock],
        out_batch: &mut [[f32; 4]],
    ) {
        match self {
            Self::Q4_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q4_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q4_1 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q4_1>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q4 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q4>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q5_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q5_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q5_1 { blocks_per_row, .. } => {
                let flat: Vec<Q8_0SuperBlock> =
                    acts_block_major[..*blocks_per_row * b_cnt].iter().map(q8k_to_q8_0).collect();
                self.gemm_row_groups_batch_flat_q8_0(rg0, n_rg, b_cnt, &flat, out_batch);
            }
            Self::Q8_0 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q8_0>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ4NL { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ4NL>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q3K { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q3K>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q2K { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q2K>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ4XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ4XS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2XXS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2XS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2XS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2S { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2S>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3XXS { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3XXS>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3S { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3S>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ2U { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ2U>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3XXSU { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3U<false>>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::IQ3SU { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256IQ3U<true>>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q5K { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q5K>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q6 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q6>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::Q8 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q8>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
            Self::I2S {
                blocks_per_row,
                scale,
                data,
                ..
            } => {
                let bpr = *blocks_per_row;
                let tiles = unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr() as *const crate::tmac::Tile4x256I2S,
                        data.len() / std::mem::size_of::<crate::tmac::Tile4x256I2S>(),
                    )
                };
                let mut row_act = [Q8KBlock::default(); 64];
                for j in 0..n_rg {
                    let rt = &tiles[(rg0 + j) * bpr..(rg0 + j + 1) * bpr];
                    for bi in 0..b_cnt {
                        for b in 0..bpr {
                            row_act[b] = acts_block_major[b * b_cnt + bi];
                        }
                        out_batch[j * b_cnt + bi] =
                            crate::tmac::gemv_tile4_i2s(rt, &row_act[..bpr], *scale);
                    }
                }
            }
            Self::Q3 { blocks_per_row, data, .. } => {
                slab_gemm_batch_flat_q8k::<Tile4x256Q3>(
                    data, *blocks_per_row, rg0, n_rg, b_cnt, acts_block_major, acts_t_block_major, out_batch,
                );
            }
        }
    }

    pub fn interleave_strips_same(a: &Self, b: &Self, strip_groups: usize) -> Self {
        assert_eq!(a.rows(), b.rows());
        assert_eq!(a.cols(), b.cols());
        let cols = a.cols();
        let bpr = a.blocks_per_row();
        let n_groups = a.num_row_groups();
        let total_rows = a.rows() * 2;

        match (a, b) {
            (Self::Q4_0 { data: da, .. }, Self::Q4_0 { data: db, .. }) => Self::Q4_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q4_0>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q4_1 { data: da, .. }, Self::Q4_1 { data: db, .. }) => Self::Q4_1 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q4_1>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q4 { data: da, .. }, Self::Q4 { data: db, .. }) => Self::Q4 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q4>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q5_0 { data: da, .. }, Self::Q5_0 { data: db, .. }) => Self::Q5_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q5_0>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q8_0 { data: da, .. }, Self::Q8_0 { data: db, .. }) => Self::Q8_0 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q8_0>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ4NL { data: da, .. }, Self::IQ4NL { data: db, .. }) => Self::IQ4NL {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ4NL>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q3K { data: da, .. }, Self::Q3K { data: db, .. }) => Self::Q3K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q3K>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q2K { data: da, .. }, Self::Q2K { data: db, .. }) => Self::Q2K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q2K>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ4XS { data: da, .. }, Self::IQ4XS { data: db, .. }) => Self::IQ4XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ4XS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2XXS { data: da, .. }, Self::IQ2XXS { data: db, .. }) => Self::IQ2XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2XXS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2XS { data: da, .. }, Self::IQ2XS { data: db, .. }) => Self::IQ2XS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2XS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2S { data: da, .. }, Self::IQ2S { data: db, .. }) => Self::IQ2S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2S>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3XXS { data: da, .. }, Self::IQ3XXS { data: db, .. }) => Self::IQ3XXS {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3XXS>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3S { data: da, .. }, Self::IQ3S { data: db, .. }) => Self::IQ3S {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3S>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ2U { data: da, .. }, Self::IQ2U { data: db, .. }) => Self::IQ2U {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ2U>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3XXSU { data: da, .. }, Self::IQ3XXSU { data: db, .. }) => Self::IQ3XXSU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3U<false>>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::IQ3SU { data: da, .. }, Self::IQ3SU { data: db, .. }) => Self::IQ3SU {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256IQ3U<true>>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q5K { data: da, .. }, Self::Q5K { data: db, .. }) => Self::Q5K {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q5K>(da, db, n_groups, bpr, strip_groups),
            },
            (Self::Q3 { data: da, .. }, Self::Q3 { data: db, .. }) => Self::Q3 {
                rows: total_rows,
                cols,
                padded_rows: total_rows,
                blocks_per_row: bpr,
                data: interleave_tile_slabs::<Tile4x256Q3>(da, db, n_groups, bpr, strip_groups),
            },
            _ => panic!("interleave_strips_same requires matching Q3 or Q4 matrices"),
        }
    }

    /// Interleaves two equal-shape `TiledMatrix::Q4` (`gate` and `up`) by 8-group strips (32 rows)
    /// so sequential memory prefetching streams `[gate_strip, up_strip]` linearly without DRAM page thrashing!
    pub fn interleave_strips_q4(a: &Self, b: &Self, strip_groups: usize) -> Self {
        assert_eq!(a.rows(), b.rows());
        assert_eq!(a.cols(), b.cols());
        let cols = a.cols();
        let bpr = a.blocks_per_row();
        let tile_sz = std::mem::size_of::<Tile4x256Q4>();
        let n_groups = a.num_row_groups();
        let total_rows = a.rows() * 2;
        let mut data = AlignedBytes::zeroed(n_groups * 2 * bpr * tile_sz);

        let (Self::Q4 { data: da, .. }, Self::Q4 { data: db, .. }) = (a, b) else {
            panic!("interleave_strips_q4 requires Q4 matrices");
        };

        let mut dst_off = 0usize;
        let mut g = 0usize;
        while g < n_groups {
            let cnt = (n_groups - g).min(strip_groups);
            let bytes = cnt * bpr * tile_sz;
            let src_off = g * bpr * tile_sz;
            data.as_mut_slice()[dst_off..dst_off + bytes]
                .copy_from_slice(&da.as_slice()[src_off..src_off + bytes]);
            dst_off += bytes;
            data.as_mut_slice()[dst_off..dst_off + bytes]
                .copy_from_slice(&db.as_slice()[src_off..src_off + bytes]);
            dst_off += bytes;
            g += cnt;
        }

        Self::Q4 {
            rows: total_rows,
            cols,
            padded_rows: total_rows,
            blocks_per_row: bpr,
            data,
        }
    }
}

/// Row-Indexed `Q4_0` Matrix (`18 bytes` per 32 elements = 4.5 bpw) for ultra-low-bandwidth
/// active-row evaluation in Sparse SwiGLU (`W_up` only reads rows `m` where `|SiLU(g_m)| > cutoff`!).
#[derive(Clone)]
pub struct RowMatrixQ4 {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: AlignedBytes,
}

impl RowMatrixQ4 {
    pub fn from_gguf_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let row_bytes = (cols / 32) * 18;
        if dtype == GgmlType::Q4_0 {
            return Self {
                rows,
                cols,
                row_bytes,
                data: AlignedBytes::from_slice(raw),
            };
        }
        let mut data = AlignedBytes::zeroed(rows * row_bytes);
        let src_row_bytes = dtype.byte_size(cols);
        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_slice(
                &raw[r * src_row_bytes..(r + 1) * src_row_bytes],
                dtype,
                &mut row_f32,
            );
            quantize_col_q4_0(
                &row_f32,
                &mut data.as_mut_slice()[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        Self {
            rows,
            cols,
            row_bytes,
            data,
        }
    }

    #[inline]
    pub fn dot_row_q8k(&self, row: usize, act: &[Q8KBlock]) -> f32 {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        dot_q4_0_q8k(src, act)
    }
}

#[inline]
pub fn dot_q4_0_q8k(row_q4: &[u8], act: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q4_0_q8k_avx2(row_q4, act) };
        }
    }
    let total_sub = row_q4.len() / 18;
    let mut total = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let mut acc = 0.0f32;
        for s in 0..s_end {
            let blk = &row_q4[(bi * 8 + s) * 18..(bi * 8 + s + 1) * 18];
            let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut isum = 0i32;
            for j in 0..16 {
                let b = blk[2 + j];
                isum += (b & 0x0F) as i32 * (a.qs[s * 32 + j] as i32);
                isum += (b >> 4) as i32 * (a.qs[s * 32 + 16 + j] as i32);
            }
            acc += dw * ((isum - 8 * (a.bsums[s] as i32)) as f32);
        }
        total += a.d * acc;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_0_q8k_avx2(row_q4: &[u8], act: &[Q8KBlock]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut vec_acc = _mm256_setzero_ps();
    let mut bias_acc = 0.0f32;
    let ptr = row_q4.as_ptr();
    let total_sub = row_q4.len() / 18;

    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let ad = a.d;
        let mut sub_vec = _mm256_setzero_ps();
        let mut sub_bias = 0.0f32;

        for s in 0..s_end {
            let blk = ptr.add((bi * 8 + s) * 18);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16)));

            let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let hi16 = _mm_srli_epi16(raw16, 4);
            let w_u8 = _mm256_and_si256(_mm256_set_m128i(hi16, raw16), mask_0f);
            let x_i8 = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);

            let p16 = _mm256_maddubs_epi16(w_u8, x_i8);
            let p32 = _mm256_madd_epi16(p16, ones16);
            sub_vec = _mm256_fmadd_ps(_mm256_set1_ps(dw), _mm256_cvtepi32_ps(p32), sub_vec);
            sub_bias += dw * (a.bsums[s] as f32);
        }
        vec_acc = _mm256_fmadd_ps(_mm256_set1_ps(ad), sub_vec, vec_acc);
        bias_acc += ad * sub_bias;
    }
    hsum_ps_avx2(vec_acc) - 8.0 * bias_acc
}

/// Copies a `Q8KBlock` into the "sub-block transposed" layout used by the batched Q4 GEMM.
///
/// `qs` is viewed as an 8x8 matrix of 32-bit words (`word = 4 int8`): row `s` = sub-block `s`
/// (32 elements = 8 words). The transposed block stores word `(k, s)` at `k * 8 + s`, so the
/// 32-byte register `k` holds elements `4k..4k+4` of every sub-block, and the 16-bit lanes
/// `2s, 2s+1` of a `maddubs` result belong to sub-block `s`. `bsums` and `d` are unchanged.
#[inline]
pub fn transpose_q8k_subblocks(src: &Q8KBlock, dst: &mut Q8KBlock) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { transpose_q8k_subblocks_avx2(src, dst) };
            return;
        }
    }
    for k in 0..8 {
        for s in 0..8 {
            let from = (s * 8 + k) * 4;
            let to = (k * 8 + s) * 4;
            dst.qs[to..to + 4].copy_from_slice(&src.qs[from..from + 4]);
        }
    }
    dst.bsums = src.bsums;
    dst.d = src.d;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_q8k_subblocks_avx2(src: &Q8KBlock, dst: &mut Q8KBlock) {
    let sp = src.qs.as_ptr();
    let dp = dst.qs.as_mut_ptr();
    let r = [
        _mm256_loadu_si256(sp as *const __m256i),
        _mm256_loadu_si256(sp.add(32) as *const __m256i),
        _mm256_loadu_si256(sp.add(64) as *const __m256i),
        _mm256_loadu_si256(sp.add(96) as *const __m256i),
        _mm256_loadu_si256(sp.add(128) as *const __m256i),
        _mm256_loadu_si256(sp.add(160) as *const __m256i),
        _mm256_loadu_si256(sp.add(192) as *const __m256i),
        _mm256_loadu_si256(sp.add(224) as *const __m256i),
    ];
    let t = transpose8x8_epi32(r);
    for k in 0..8 {
        _mm256_storeu_si256(dp.add(k * 32) as *mut __m256i, t[k]);
    }
    dst.bsums = src.bsums;
    dst.d = src.d;
}

/// True L1-Pinned Batched GEMM (`4 rows x B tokens` for arbitrary `B`, e.g. `B = 64`!).
/// Reads each `Tile4x256Q4` from DRAM ONCE and evaluates all `B` tokens while the tile sits in L1d!
///
/// `batch_acts` are the regular activations; `batch_acts_t` are the same activations in the
/// layout produced by [`transpose_q8k_subblocks`] (used by the AVX2 kernel).
#[inline]
pub fn gemm_tile4_q4_batch(
    tiles: &[Tile4x256Q4],
    batch_acts: &[&[Q8KBlock]],
    batch_acts_t: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    gemm_tile4_q4_batch_multi(tiles, tiles.len(), batch_acts, batch_acts_t, out_batch);
}

/// Multi-row-group variant: `tiles` holds `n_rg = tiles.len() / bpr` consecutive row groups
/// (`bpr` tiles each); `out_batch[j * B + bi]` receives row group `j`, token `bi`.
/// The block loop is outermost, so one block of activations for all `B` tokens stays
/// cache-resident while it is reused by every row group (per row group and token the
/// float operations happen in the same order as the single-row-group kernel).
#[inline]
pub fn gemm_tile4_q4_batch_multi(
    tiles: &[Tile4x256Q4],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    batch_acts_t: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let b_cnt = batch_acts.len();
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(batch_acts_t.len() == b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q4_batch_avx2(tiles, bpr, batch_acts_t, out_batch) };
            return;
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for (bi, act) in batch_acts.iter().enumerate() {
            out_batch[j * b_cnt + bi] = gemv_tile4_q4(rt, &act[..bpr]);
        }
    }
}

/// 8x8 transpose of 32-bit elements: output `k` = `[r0[k], r1[k], ..., r7[k]]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8x8_epi32(r: [__m256i; 8]) -> [__m256i; 8] {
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

/// AVX2 batched Q4 GEMM over sub-block-transposed activations.
///
/// Weights of each tile row are unpacked to bytes and transposed the same way as the
/// activations, so for one row the 8 `maddubs` results of a 256-element block can be summed
/// in 16 bits (|lane| <= 8 * 2 * 15 * 128 = 30720, no overflow) and scaled by a single
/// `madd` with the per-lane sub-block scales. This replaces 8 `madd` + 8 `add` per row and
/// block with 7 16-bit adds + 1 `madd`. All arithmetic is exact integer math, so the
/// result equals the previous kernel bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q4_batch_avx2(
    tiles: &[Tile4x256Q4],
    bpr: usize,
    batch_acts_t: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let b_cnt = batch_acts_t.len();
    let n_rg = tiles.len() / bpr;
    let mask_0f = _mm256_set1_epi8(0x0F);

    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    // Per-tile cache, built once per tile and reused for every token:
    // `wt[row * 8 + k]` = transposed unpacked weights, `scl[row]` = i16 lanes
    // `[sc0, sc0, sc1, sc1, ..., sc7, sc7]` of that row.
    let mut wt = [_mm256_setzero_si256(); 32];
    let mut scl = [_mm256_setzero_si256(); 4];

    for b in 0..bpr {
      for j in 0..n_rg {
        let next = if j + 1 < n_rg { Some((j + 1) * bpr + b) } else if b + 1 < bpr { Some(b + 1) } else { None };
        if let Some(nx) = next {
            let next_ptr = tiles.as_ptr().add(nx) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
        }
        let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];

        let tile = &tiles[j * bpr + b];
        let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
        let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));

        let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
        let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
        let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
        let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));

        for r in 0..4 {
            // Unpack row `r`: register `s` = sub-block `s` (32 weights, 0..15).
            let mut sb = [_mm256_setzero_si256(); 8];
            for pair in 0..4 {
                let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                sb[2 * pair] = _mm256_and_si256(raw, mask_0f);
                sb[2 * pair + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
            }
            let t = transpose8x8_epi32(sb);
            wt[r * 8..r * 8 + 8].copy_from_slice(&t);
            let s = |i: usize| tile.sc[i][r] as i16;
            scl[r] = _mm256_setr_epi16(
                s(0), s(0), s(1), s(1), s(2), s(2), s(3), s(3),
                s(4), s(4), s(5), s(5), s(6), s(6), s(7), s(7),
            );
        }

        for bi in 0..b_cnt {
            let a = &batch_acts_t[bi][b];
            if a.d == 0.0 {
                continue;
            }
            let qp = a.qs.as_ptr();
            let mut x = [_mm256_setzero_si256(); 8];
            for (k, xk) in x.iter_mut().enumerate() {
                *xk = _mm256_loadu_si256(qp.add(k * 32) as *const __m256i);
            }
            let mut iacc = [_mm256_setzero_si256(); 4];
            for r in 0..4 {
                let w = &wt[r * 8..r * 8 + 8];
                let mut s16 = _mm256_maddubs_epi16(w[0], x[0]);
                for k in 1..8 {
                    s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(w[k], x[k]));
                }
                iacc[r] = _mm256_madd_epi16(s16, scl[r]);
            }
            let (iacc0, iacc1, iacc2, iacc3) = (iacc[0], iacc[1], iacc[2], iacc[3]);

            let dot4_i32 = hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3);
            let bsums128 = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
            let bias4_i32 = _mm_hadd_epi32(
                _mm_hadd_epi32(_mm_madd_epi16(mn0, bsums128), _mm_madd_epi16(mn1, bsums128)),
                _mm_hadd_epi32(_mm_madd_epi16(mn2, bsums128), _mm_madd_epi16(mn3, bsums128)),
            );

            let v_ax = _mm_set1_ps(a.d);
            let mut cur = _mm_loadu_ps(out_rg[bi].as_ptr());
            cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4_i32), cur);
            cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4_i32), cur);
            _mm_storeu_ps(out_rg[bi].as_mut_ptr(), cur);
        }
      }
    }
}

/// Block-major contiguous Q4 batched GEMM (`acts_t_flat[b * b_cnt + bi]`) using a
/// register-blocked `2-row x 4-token` AVX2 micro-kernel (zero spills, 4x lower weight-reload
/// pressure and pointer chasing, matching `gemv_tile4_q4`).
#[inline]
pub fn gemm_tile4_q4_batch_flat(
    tiles: &[Tile4x256Q4],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_t_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            unsafe { gemm_tile4_q4_batch_flat_vnni(tiles, bpr, b_cnt, acts_t_flat, out_batch) };
            return;
        }
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q4_batch_flat_avx2(tiles, bpr, b_cnt, acts_t_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8KBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q4(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_epi32_128_fast(s0: __m128i, s1: __m128i, s2: __m128i, s3: __m128i) -> __m128i {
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
unsafe fn hsum2_epi32_pairs(a0: __m256i, a1: __m256i) -> __m128i {
    // Returns [s0.0+s0.2, s1.0+s1.2, s0.1+s0.3, s1.1+s1.3] without slow phaddd.
    let s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    let s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    _mm_add_epi32(_mm_unpacklo_epi32(s0, s1), _mm_unpackhi_epi32(s0, s1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q4_batch_flat_avx2(
    tiles: &[Tile4x256Q4],
    bpr: usize,
    b_cnt: usize,
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let mask_0f = _mm256_set1_epi8(0x0F);

    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    let mut wt = [_mm256_setzero_si256(); 32];
    let mut scl = [_mm256_setzero_si256(); 4];

    for b in 0..bpr {
        let act_blk = &acts_t_flat[b * b_cnt..(b + 1) * b_cnt];
        let act_ptr = act_blk.as_ptr();

        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            }

            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));

            let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
            let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
            let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
            let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));

            for r in 0..4 {
                let mut sb = [_mm256_setzero_si256(); 8];
                for pair in 0..4 {
                    let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                    sb[2 * pair] = _mm256_and_si256(raw, mask_0f);
                    sb[2 * pair + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                }
                let t = transpose8x8_epi32(sb);
                wt[r * 8..r * 8 + 8].copy_from_slice(&t);
                let s = |i: usize| tile.sc[i][r] as i16;
                scl[r] = _mm256_setr_epi16(
                    s(0), s(0), s(1), s(1), s(2), s(2), s(3), s(3),
                    s(4), s(4), s(5), s(5), s(6), s(6), s(7), s(7),
                );
            }

            let wt_ptr = wt.as_ptr();
            let mut bi = 0usize;
            while bi + 4 <= b_cnt {
                let a0 = &*act_ptr.add(bi);
                let a1 = &*act_ptr.add(bi + 1);
                let a2 = &*act_ptr.add(bi + 2);
                let a3 = &*act_ptr.add(bi + 3);
                if a0.d == 0.0 || a1.d == 0.0 || a2.d == 0.0 || a3.d == 0.0 {
                    for t_idx in bi..bi + 4 {
                        let a = &*act_ptr.add(t_idx);
                        if a.d == 0.0 {
                            continue;
                        }
                        let qp = a.qs.as_ptr();
                        let mut x = [_mm256_setzero_si256(); 8];
                        for (k, xk) in x.iter_mut().enumerate() {
                            *xk = _mm256_loadu_si256(qp.add(k * 32) as *const __m256i);
                        }
                        let mut iacc = [_mm256_setzero_si256(); 4];
                        for r in 0..4 {
                            let w = &wt[r * 8..r * 8 + 8];
                            let mut s16 = _mm256_maddubs_epi16(w[0], x[0]);
                            for k in 1..8 {
                                s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(w[k], x[k]));
                            }
                            iacc[r] = _mm256_madd_epi16(s16, scl[r]);
                        }
                        let u01 = hsum2_epi32_pairs(iacc[0], iacc[1]);
                        let u23 = hsum2_epi32_pairs(iacc[2], iacc[3]);
                        let dot4_i32 = _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23));
                        let bsums128 = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                        let bias4_i32 = hsum4_epi32_128_fast(
                            _mm_madd_epi16(mn0, bsums128),
                            _mm_madd_epi16(mn1, bsums128),
                            _mm_madd_epi16(mn2, bsums128),
                            _mm_madd_epi16(mn3, bsums128),
                        );
                        let v_ax = _mm_set1_ps(a.d);
                        let mut cur = _mm_loadu_ps(out_rg[t_idx].as_ptr());
                        cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4_i32), cur);
                        cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4_i32), cur);
                        _mm_storeu_ps(out_rg[t_idx].as_mut_ptr(), cur);
                    }
                    bi += 4;
                    continue;
                }

                let p0 = a0.qs.as_ptr();
                let p1 = a1.qs.as_ptr();
                let p2 = a2.qs.as_ptr();
                let p3 = a3.qs.as_ptr();

                // Pass 1: Rows 0 & 1 across 4 tokens
                let (mut s00, mut s01, mut s02, mut s03);
                let (mut s10, mut s11, mut s12, mut s13);
                {
                    let x0 = _mm256_loadu_si256(p0 as *const __m256i);
                    let x1 = _mm256_loadu_si256(p1 as *const __m256i);
                    let x2 = _mm256_loadu_si256(p2 as *const __m256i);
                    let x3 = _mm256_loadu_si256(p3 as *const __m256i);
                    let w0 = *wt_ptr;
                    let w1 = *wt_ptr.add(8);
                    s00 = _mm256_maddubs_epi16(w0, x0);
                    s01 = _mm256_maddubs_epi16(w0, x1);
                    s02 = _mm256_maddubs_epi16(w0, x2);
                    s03 = _mm256_maddubs_epi16(w0, x3);
                    s10 = _mm256_maddubs_epi16(w1, x0);
                    s11 = _mm256_maddubs_epi16(w1, x1);
                    s12 = _mm256_maddubs_epi16(w1, x2);
                    s13 = _mm256_maddubs_epi16(w1, x3);
                }
                for k in 1..8 {
                    let off = k * 32;
                    let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                    let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                    let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                    let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                    let w0 = *wt_ptr.add(k);
                    let w1 = *wt_ptr.add(8 + k);
                    s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, x0));
                    s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, x1));
                    s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, x2));
                    s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, x3));
                    s10 = _mm256_add_epi16(s10, _mm256_maddubs_epi16(w1, x0));
                    s11 = _mm256_add_epi16(s11, _mm256_maddubs_epi16(w1, x1));
                    s12 = _mm256_add_epi16(s12, _mm256_maddubs_epi16(w1, x2));
                    s13 = _mm256_add_epi16(s13, _mm256_maddubs_epi16(w1, x3));
                }
                let p01_0 = hsum2_epi32_pairs(_mm256_madd_epi16(s00, scl[0]), _mm256_madd_epi16(s10, scl[1]));
                let p01_1 = hsum2_epi32_pairs(_mm256_madd_epi16(s01, scl[0]), _mm256_madd_epi16(s11, scl[1]));
                let p01_2 = hsum2_epi32_pairs(_mm256_madd_epi16(s02, scl[0]), _mm256_madd_epi16(s12, scl[1]));
                let p01_3 = hsum2_epi32_pairs(_mm256_madd_epi16(s03, scl[0]), _mm256_madd_epi16(s13, scl[1]));

                // Pass 2: Rows 2 & 3 across same 4 L1d-hot tokens
                let (mut s20, mut s21, mut s22, mut s23);
                let (mut s30, mut s31, mut s32, mut s33);
                {
                    let x0 = _mm256_loadu_si256(p0 as *const __m256i);
                    let x1 = _mm256_loadu_si256(p1 as *const __m256i);
                    let x2 = _mm256_loadu_si256(p2 as *const __m256i);
                    let x3 = _mm256_loadu_si256(p3 as *const __m256i);
                    let w2 = *wt_ptr.add(16);
                    let w3 = *wt_ptr.add(24);
                    s20 = _mm256_maddubs_epi16(w2, x0);
                    s21 = _mm256_maddubs_epi16(w2, x1);
                    s22 = _mm256_maddubs_epi16(w2, x2);
                    s23 = _mm256_maddubs_epi16(w2, x3);
                    s30 = _mm256_maddubs_epi16(w3, x0);
                    s31 = _mm256_maddubs_epi16(w3, x1);
                    s32 = _mm256_maddubs_epi16(w3, x2);
                    s33 = _mm256_maddubs_epi16(w3, x3);
                }
                for k in 1..8 {
                    let off = k * 32;
                    let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                    let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                    let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                    let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                    let w2 = *wt_ptr.add(16 + k);
                    let w3 = *wt_ptr.add(24 + k);
                    s20 = _mm256_add_epi16(s20, _mm256_maddubs_epi16(w2, x0));
                    s21 = _mm256_add_epi16(s21, _mm256_maddubs_epi16(w2, x1));
                    s22 = _mm256_add_epi16(s22, _mm256_maddubs_epi16(w2, x2));
                    s23 = _mm256_add_epi16(s23, _mm256_maddubs_epi16(w2, x3));
                    s30 = _mm256_add_epi16(s30, _mm256_maddubs_epi16(w3, x0));
                    s31 = _mm256_add_epi16(s31, _mm256_maddubs_epi16(w3, x1));
                    s32 = _mm256_add_epi16(s32, _mm256_maddubs_epi16(w3, x2));
                    s33 = _mm256_add_epi16(s33, _mm256_maddubs_epi16(w3, x3));
                }
                let p23_0 = hsum2_epi32_pairs(_mm256_madd_epi16(s20, scl[2]), _mm256_madd_epi16(s30, scl[3]));
                let p23_1 = hsum2_epi32_pairs(_mm256_madd_epi16(s21, scl[2]), _mm256_madd_epi16(s31, scl[3]));
                let p23_2 = hsum2_epi32_pairs(_mm256_madd_epi16(s22, scl[2]), _mm256_madd_epi16(s32, scl[3]));
                let p23_3 = hsum2_epi32_pairs(_mm256_madd_epi16(s23, scl[2]), _mm256_madd_epi16(s33, scl[3]));

                macro_rules! finish_tok {
                    ($p01:ident, $p23:ident, $a:ident, $slot:expr) => {{
                        let dot4_i32 = _mm_add_epi32(
                            _mm_unpacklo_epi64($p01, $p23),
                            _mm_unpackhi_epi64($p01, $p23),
                        );
                        let bsums128 = _mm_loadu_si128($a.bsums.as_ptr() as *const __m128i);
                        let bias4_i32 = hsum4_epi32_128_fast(
                            _mm_madd_epi16(mn0, bsums128),
                            _mm_madd_epi16(mn1, bsums128),
                            _mm_madd_epi16(mn2, bsums128),
                            _mm_madd_epi16(mn3, bsums128),
                        );
                        let v_ax = _mm_set1_ps($a.d);
                        let o_ptr = out_rg.as_mut_ptr().add($slot) as *mut f32;
                        let mut cur = _mm_loadu_ps(o_ptr);
                        cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4_i32), cur);
                        cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4_i32), cur);
                        _mm_storeu_ps(o_ptr, cur);
                    }};
                }
                finish_tok!(p01_0, p23_0, a0, bi);
                finish_tok!(p01_1, p23_1, a1, bi + 1);
                finish_tok!(p01_2, p23_2, a2, bi + 2);
                finish_tok!(p01_3, p23_3, a3, bi + 3);
                bi += 4;
            }

            // Remainder 1..3 tokens
            while bi < b_cnt {
                let a = &*act_ptr.add(bi);
                if a.d != 0.0 {
                    let qp = a.qs.as_ptr();
                    let mut x = [_mm256_setzero_si256(); 8];
                    for (k, xk) in x.iter_mut().enumerate() {
                        *xk = _mm256_loadu_si256(qp.add(k * 32) as *const __m256i);
                    }
                    let mut iacc = [_mm256_setzero_si256(); 4];
                    for r in 0..4 {
                        let w = &wt[r * 8..r * 8 + 8];
                        let mut s16 = _mm256_maddubs_epi16(w[0], x[0]);
                        for k in 1..8 {
                            s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(w[k], x[k]));
                        }
                        iacc[r] = _mm256_madd_epi16(s16, scl[r]);
                    }
                    let u01 = hsum2_epi32_pairs(iacc[0], iacc[1]);
                    let u23 = hsum2_epi32_pairs(iacc[2], iacc[3]);
                    let dot4_i32 = _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23));
                    let bsums128 = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                    let bias4_i32 = hsum4_epi32_128_fast(
                        _mm_madd_epi16(mn0, bsums128),
                        _mm_madd_epi16(mn1, bsums128),
                        _mm_madd_epi16(mn2, bsums128),
                        _mm_madd_epi16(mn3, bsums128),
                    );
                    let v_ax = _mm_set1_ps(a.d);
                    let mut cur = _mm_loadu_ps(out_rg[bi].as_ptr());
                    cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4_i32), cur);
                    cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4_i32), cur);
                    _mm_storeu_ps(out_rg[bi].as_mut_ptr(), cur);
                }
                bi += 1;
            }
        }
    }
}

/// Lloyd-Max Optimal 2-Bit 4-Row x 256-Col Super-Tile (280 bytes = 2.1875 bits/weight!).
/// Uses integer super-block accumulation across all 256 weights -> ONLY ONE horizontal reduction per 256 cols!
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q2 {
    pub d_f16: [u16; 4],
    pub sc: [[u8; 4]; 4],
    pub qs: [[[u8; 32]; 4]; 2],
}

pub fn quantize_f32_256_into_q2_tile_row(
    src: &[f32],
    tile: &mut Tile4x256Q2,
    r_local: usize,
    recon: &mut [f32; 256],
) {
    let mut deltas = [0.0f32; 4];
    for g in 0..4 {
        let sub = &src[g * 64..g * 64 + 64];
        let sq_sum: f32 = sub.iter().map(|&v| v * v).sum();
        deltas[g] = 0.9957 * (sq_sum / 64.0).sqrt();
    }
    let max_d = deltas.iter().copied().fold(0.0f32, f32::max);
    let d_h = f32_to_f16(if max_d > 0.0 { max_d / 127.0 } else { 0.0 });
    let eff_d = f16_to_f32(d_h);
    tile.d_f16[r_local] = d_h;

    let mut crumbs = [[0u8; 32]; 8];
    for g in 0..4 {
        let sc_u8 = if eff_d > 0.0 {
            (deltas[g] / eff_d).round().clamp(0.0, 127.0) as u8
        } else {
            0
        };
        tile.sc[g][r_local] = sc_u8;
        let step = eff_d * (sc_u8 as f32);
        let inv_d = if step > 0.0 { 1.0 / step } else { 0.0 };
        let sub = &src[g * 64..g * 64 + 64];
        for s_off in 0..2 {
            let s = 2 * g + s_off;
            for j in 0..32 {
                let q = (sub[s_off * 32 + j] * inv_d + 1.5).round().clamp(0.0, 3.0) as u8;
                crumbs[s][j] = q;
                recon[s * 32 + j] = step * ((q as f32) - 1.5);
            }
        }
    }

    for half in 0..2 {
        let b = 4 * half;
        for j in 0..32 {
            tile.qs[half][r_local][j] = (crumbs[b][j] & 0x03)
                | ((crumbs[b + 1][j] & 0x03) << 2)
                | ((crumbs[b + 2][j] & 0x03) << 4)
                | ((crumbs[b + 3][j] & 0x03) << 6);
        }
    }
}

#[inline]
pub fn gemv_tile4_q2(tiles: &[Tile4x256Q2], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q2_avx2(tiles, act) };
        }
    }
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let mut isum = 0i32;
            let mut bsum = 0i32;
            for g in 0..4 {
                let half = g / 2;
                let shift_base = (g % 2) * 4;
                let s0 = 2 * g;
                let s1 = s0 + 1;
                let mut sub = 0i32;
                for j in 0..32 {
                    let byte = tile.qs[half][r][j];
                    let q0 = ((byte >> shift_base) & 0x03) as i32;
                    let q1 = ((byte >> (shift_base + 2)) & 0x03) as i32;
                    sub += q0 * (a.qs[s0 * 32 + j] as i32) + q1 * (a.qs[s1 * 32 + j] as i32);
                }
                let sc = tile.sc[g][r] as i32;
                isum += sub * sc;
                bsum += sc * (a.bsums[s0] as i32 + a.bsums[s1] as i32);
            }
            sum[r] += d * ((isum as f32) - 1.5 * (bsum as f32));
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q2_avx2(tiles: &[Tile4x256Q2], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(216), _MM_HINT_T0);
        }

        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];

        let mut iacc0 = _mm256_setzero_si256();
        let mut iacc1 = _mm256_setzero_si256();
        let mut iacc2 = _mm256_setzero_si256();
        let mut iacc3 = _mm256_setzero_si256();

        for half in 0..2 {
            let s_base = 4 * half;
            let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s_base * 32) as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add((s_base + 1) * 32) as *const __m256i);
            let x2 = _mm256_loadu_si256(a.qs.as_ptr().add((s_base + 2) * 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(a.qs.as_ptr().add((s_base + 3) * 32) as *const __m256i);
            let g0 = 2 * half;
            let g1 = g0 + 1;

            macro_rules! accum_q2_row {
                ($r:expr, $iacc:ident) => {{
                    let raw = _mm256_loadu_si256(tile.qs[half][$r].as_ptr() as *const __m256i);
                    let p0 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(raw, mask_03), x0),
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03), x1),
                    );
                    let p1 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03), x2),
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03), x3),
                    );
                    $iacc = _mm256_add_epi32(
                        $iacc,
                        _mm256_add_epi32(
                            _mm256_madd_epi16(p0, _mm256_set1_epi16(tile.sc[g0][$r] as i16)),
                            _mm256_madd_epi16(p1, _mm256_set1_epi16(tile.sc[g1][$r] as i16)),
                        ),
                    );
                }};
            }

            accum_q2_row!(0, iacc0);
            accum_q2_row!(1, iacc1);
            accum_q2_row!(2, iacc2);
            accum_q2_row!(3, iacc3);
        }

        let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3));
        let bs0 = a.bsums[0] as i32 + a.bsums[1] as i32;
        let bs1 = a.bsums[2] as i32 + a.bsums[3] as i32;
        let bs2 = a.bsums[4] as i32 + a.bsums[5] as i32;
        let bs3 = a.bsums[6] as i32 + a.bsums[7] as i32;
        let mut bias_f = [0.0f32; 4];
        for r in 0..4 {
            let b_int = (tile.sc[0][r] as i32) * bs0
                + (tile.sc[1][r] as i32) * bs1
                + (tile.sc[2][r] as i32) * bs2
                + (tile.sc[3][r] as i32) * bs3;
            bias_f[r] = 1.5 * (b_int as f32);
        }
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_sub_ps(dot4, _mm_loadu_ps(bias_f.as_ptr())), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Lloyd-Max Optimal 3-Bit 4-Row x 256-Col Super-Tile (408 bytes = 3.1875 bits/weight!).
/// 8 quantization levels (`0..=7`, `w = d * sc * (q - 3.5)`, `14.62 dB` SQNR, `r = 0.983`!)
/// with integer super-block accumulation -> ONE single `hsum4_epi32_avx2` per 256 weights!
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Tile4x256Q3 {
    pub d_f16: [u16; 4],
    pub sc: [[u8; 4]; 4],
    pub qs_lo2: [[[u8; 32]; 4]; 2],
    pub qs_hi1: [[u8; 32]; 4],
}

pub fn quantize_f32_256_into_q3_tile_row(src: &[f32], tile: &mut Tile4x256Q3, r_local: usize) {
    let mut deltas = [0.0f32; 4];
    for g in 0..4 {
        let sub = &src[g * 64..g * 64 + 64];
        let sq_sum: f32 = sub.iter().map(|&v| v * v).sum();
        let sigma = (sq_sum / 64.0).sqrt();
        let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        // Blend Lloyd-Max Gaussian optimal step (0.586 * sigma) with outlier-protecting range (amax / 3.6)
        deltas[g] = (0.586 * sigma).max(amax / 3.85);
    }
    let max_d = deltas.iter().copied().fold(0.0f32, f32::max);
    let d_h = f32_to_f16(if max_d > 0.0 { max_d / 127.0 } else { 0.0 });
    let eff_d = f16_to_f32(d_h);
    tile.d_f16[r_local] = d_h;

    let mut q3 = [[0u8; 32]; 8];
    for g in 0..4 {
        let sc_u8 = if eff_d > 0.0 {
            (deltas[g] / eff_d).round().clamp(0.0, 127.0) as u8
        } else {
            0
        };
        tile.sc[g][r_local] = sc_u8;
        let step = eff_d * (sc_u8 as f32);
        let inv_d = if step > 0.0 { 1.0 / step } else { 0.0 };
        let sub = &src[g * 64..g * 64 + 64];
        for s_off in 0..2 {
            let s = 2 * g + s_off;
            for j in 0..32 {
                q3[s][j] = (sub[s_off * 32 + j] * inv_d + 3.5).round().clamp(0.0, 7.0) as u8;
            }
        }
    }

    for half in 0..2 {
        let b = 4 * half;
        for j in 0..32 {
            tile.qs_lo2[half][r_local][j] = (q3[b][j] & 0x03)
                | ((q3[b + 1][j] & 0x03) << 2)
                | ((q3[b + 2][j] & 0x03) << 4)
                | ((q3[b + 3][j] & 0x03) << 6);
        }
    }
    for j in 0..32 {
        let mut hi_byte = 0u8;
        for s in 0..8 {
            hi_byte |= ((q3[s][j] >> 2) & 0x01) << s;
        }
        tile.qs_hi1[r_local][j] = hi_byte;
    }
}

#[inline]
pub fn gemv_tile4_q3(tiles: &[Tile4x256Q3], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q3_avx2(tiles, act) };
        }
    }
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let mut isum = 0i32;
            let mut bsum = 0i32;
            for g in 0..4 {
                let half = g / 2;
                let shift_lo = (g % 2) * 4;
                let s0 = 2 * g;
                let s1 = s0 + 1;
                let mut sub = 0i32;
                for j in 0..32 {
                    let lo = tile.qs_lo2[half][r][j];
                    let hi = tile.qs_hi1[r][j];
                    let q0 = (((lo >> shift_lo) & 0x03) | (((hi >> s0) & 1) << 2)) as i32;
                    let q1 = (((lo >> (shift_lo + 2)) & 0x03) | (((hi >> s1) & 1) << 2)) as i32;
                    sub += q0 * (a.qs[s0 * 32 + j] as i32) + q1 * (a.qs[s1 * 32 + j] as i32);
                }
                let sc = tile.sc[g][r] as i32;
                isum += sub * sc;
                bsum += sc * (a.bsums[s0] as i32 + a.bsums[s1] as i32);
            }
            sum[r] += d * ((isum as f32) - 3.5 * (bsum as f32));
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q3_avx2(tiles: &[Tile4x256Q3], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_04 = _mm256_set1_epi8(0x04);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(352), _MM_HINT_T0);
        }

        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];

        let mut iacc0 = _mm256_setzero_si256();
        let mut iacc1 = _mm256_setzero_si256();
        let mut iacc2 = _mm256_setzero_si256();
        let mut iacc3 = _mm256_setzero_si256();

        let hi_r0 = _mm256_loadu_si256(tile.qs_hi1[0].as_ptr() as *const __m256i);
        let hi_r1 = _mm256_loadu_si256(tile.qs_hi1[1].as_ptr() as *const __m256i);
        let hi_r2 = _mm256_loadu_si256(tile.qs_hi1[2].as_ptr() as *const __m256i);
        let hi_r3 = _mm256_loadu_si256(tile.qs_hi1[3].as_ptr() as *const __m256i);

        // Half 0 (slices 0, 1, 2, 3)
        {
            let x0 = _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(32) as *const __m256i);
            let x2 = _mm256_loadu_si256(a.qs.as_ptr().add(64) as *const __m256i);
            let x3 = _mm256_loadu_si256(a.qs.as_ptr().add(96) as *const __m256i);

            macro_rules! half0_row {
                ($r:expr, $hi:ident, $iacc:ident) => {{
                    let lo = _mm256_loadu_si256(tile.qs_lo2[0][$r].as_ptr() as *const __m256i);
                    let q0 = _mm256_or_si256(_mm256_and_si256(lo, mask_03), _mm256_and_si256(_mm256_slli_epi16($hi, 2), mask_04));
                    let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), mask_03), _mm256_and_si256(_mm256_slli_epi16($hi, 1), mask_04));
                    let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask_03), _mm256_and_si256($hi, mask_04));
                    let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 1), mask_04));
                    let p0 = _mm256_add_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_maddubs_epi16(q1, x1));
                    let p1 = _mm256_add_epi16(_mm256_maddubs_epi16(q2, x2), _mm256_maddubs_epi16(q3, x3));
                    $iacc = _mm256_add_epi32(
                        $iacc,
                        _mm256_add_epi32(
                            _mm256_madd_epi16(p0, _mm256_set1_epi16(tile.sc[0][$r] as i16)),
                            _mm256_madd_epi16(p1, _mm256_set1_epi16(tile.sc[1][$r] as i16)),
                        ),
                    );
                }};
            }
            half0_row!(0, hi_r0, iacc0);
            half0_row!(1, hi_r1, iacc1);
            half0_row!(2, hi_r2, iacc2);
            half0_row!(3, hi_r3, iacc3);
        }

        // Half 1 (slices 4, 5, 6, 7)
        {
            let x4 = _mm256_loadu_si256(a.qs.as_ptr().add(128) as *const __m256i);
            let x5 = _mm256_loadu_si256(a.qs.as_ptr().add(160) as *const __m256i);
            let x6 = _mm256_loadu_si256(a.qs.as_ptr().add(192) as *const __m256i);
            let x7 = _mm256_loadu_si256(a.qs.as_ptr().add(224) as *const __m256i);

            macro_rules! half1_row {
                ($r:expr, $hi:ident, $iacc:ident) => {{
                    let lo = _mm256_loadu_si256(tile.qs_lo2[1][$r].as_ptr() as *const __m256i);
                    let q4 = _mm256_or_si256(_mm256_and_si256(lo, mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 2), mask_04));
                    let q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 3), mask_04));
                    let q6 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 4), mask_04));
                    let q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask_03), _mm256_and_si256(_mm256_srli_epi16($hi, 5), mask_04));
                    let p2 = _mm256_add_epi16(_mm256_maddubs_epi16(q4, x4), _mm256_maddubs_epi16(q5, x5));
                    let p3 = _mm256_add_epi16(_mm256_maddubs_epi16(q6, x6), _mm256_maddubs_epi16(q7, x7));
                    $iacc = _mm256_add_epi32(
                        $iacc,
                        _mm256_add_epi32(
                            _mm256_madd_epi16(p2, _mm256_set1_epi16(tile.sc[2][$r] as i16)),
                            _mm256_madd_epi16(p3, _mm256_set1_epi16(tile.sc[3][$r] as i16)),
                        ),
                    );
                }};
            }
            half1_row!(0, hi_r0, iacc0);
            half1_row!(1, hi_r1, iacc1);
            half1_row!(2, hi_r2, iacc2);
            half1_row!(3, hi_r3, iacc3);
        }

        let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3));
        let bs0 = a.bsums[0] as i32 + a.bsums[1] as i32;
        let bs1 = a.bsums[2] as i32 + a.bsums[3] as i32;
        let bs2 = a.bsums[4] as i32 + a.bsums[5] as i32;
        let bs3 = a.bsums[6] as i32 + a.bsums[7] as i32;
        let mut bias_f = [0.0f32; 4];
        for r in 0..4 {
            let b_int = (tile.sc[0][r] as i32) * bs0
                + (tile.sc[1][r] as i32) * bs1
                + (tile.sc[2][r] as i32) * bs2
                + (tile.sc[3][r] as i32) * bs3;
            bias_f[r] = 3.5 * (b_int as f32);
        }
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_sub_ps(dot4, _mm_loadu_ps(bias_f.as_ptr())), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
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

    for pair in 0..4 {
        let s0 = 2 * pair;
        let s1 = 2 * pair + 1;
        for j in 0..32 {
            tile.qs[pair][r_local][j] = (nibbles[s0][j] & 0x0F) | ((nibbles[s1][j] & 0x0F) << 4);
        }
    }
}

pub fn quantize_f32_256_into_q8_tile_row(src: &[f32], tile: &mut Tile4x256Q8, r_local: usize) {
    let mut sub_d = [0.0f32; 16];
    for is in 0..16 {
        let sub = &src[is * 16..is * 16 + 16];
        let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        sub_d[is] = amax / 127.0;
    }
    let max_d = sub_d.iter().copied().fold(0.0f32, f32::max);
    let super_d = if max_d > 0.0 { max_d / 127.0 } else { 0.0 };
    let d_h = f32_to_f16(super_d);
    let eff_d = f16_to_f32(d_h);
    tile.d_f16[r_local] = d_h;

    for is in 0..16 {
        let sc_i8 = if sub_d[is] > 0.0 && eff_d > 0.0 {
            (sub_d[is] / eff_d).round().clamp(1.0, 127.0) as i8
        } else {
            0
        };
        tile.sc[is][r_local] = sc_i8;
        let step = eff_d * (sc_i8 as f32);
        let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
        let chunk = is / 2;
        let base = (is % 2) * 16;
        let sub = &src[is * 16..is * 16 + 16];
        for j in 0..16 {
            tile.qs[chunk][r_local][base + j] =
                (sub[j] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Column-Major 4-Bit Vector (`ColQ4`) for Sparse SwiGLU `W_down` column accumulation (`y += a_i * c_i`).
#[derive(Clone)]
pub struct ColumnMajorQ4 {
    pub num_cols: usize, // M = 3072 intermediate neurons
    pub col_len: usize,  // D = 1024 hidden_size
    pub blocks_per_col: usize,
    /// Packed 32-elem symmetric Q4 blocks: 2B f16 scale + 16B nibbles = 18 bytes/block
    pub data: AlignedBytes,
}

impl ColumnMajorQ4 {
    /// Transposes a row-major `[rows = D, cols = M]` GGUF matrix (`W_down`) into column-major `[M, D]` Q4!
    pub fn from_row_major_gguf(raw: &[u8], dtype: GgmlType, rows_d: usize, cols_m: usize) -> Self {
        assert_eq!(rows_d % 32, 0);
        let blocks_per_col = rows_d / 32;
        let col_bytes = blocks_per_col * 18;
        let mut data = AlignedBytes::zeroed(cols_m * col_bytes);

        let row_raw_bytes = dtype.byte_size(cols_m);
        // Strip-buffered O(D * M) cache-friendly transpose (< 2 MB scratch for any model up to 70B+)!
        let strip = 64usize.min(rows_d);
        let mut strip_buf = vec![0.0f32; strip * cols_m];
        let mut col_tmp = vec![0.0f32; strip];

        let mut r_base = 0usize;
        while r_base < rows_d {
            let cnt = (rows_d - r_base).min(strip);
            for sr in 0..cnt {
                let r = r_base + sr;
                let src = &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes];
                dequantize_row_slice(src, dtype, &mut strip_buf[sr * cols_m..(sr + 1) * cols_m]);
            }
            let blk_off = (r_base / 32) * 18;
            let blk_len = (cnt / 32) * 18;
            for m in 0..cols_m {
                for sr in 0..cnt {
                    col_tmp[sr] = strip_buf[sr * cols_m + m];
                }
                let dst_slice = &mut data.as_mut_slice()
                    [m * col_bytes + blk_off..m * col_bytes + blk_off + blk_len];
                quantize_col_q4_0(&col_tmp[..cnt], dst_slice);
            }
            r_base += cnt;
        }

        Self {
            num_cols: cols_m,
            col_len: rows_d,
            blocks_per_col,
            data,
        }
    }

    #[inline]
    pub fn axpy_column(&self, col_idx: usize, alpha: f32, y: &mut [f32]) {
        let col_bytes = self.blocks_per_col * 18;
        let src = &self.data.as_slice()[col_idx * col_bytes..(col_idx + 1) * col_bytes];
        axpy_q4_0_slice(src, alpha, &mut y[..self.col_len]);
    }

    /// Accumulates 4 active neuron columns simultaneously (`y += sum_{k=0..4} alpha[k] * col[idx[k]]`),
    /// loading and storing `y` ONCE instead of 4 times (4x reduction in L1 store-forwarding pressure!).
    #[inline]
    pub fn axpy4_columns(&self, cols: [usize; 4], alphas: [f32; 4], y: &mut [f32]) {
        let cb = self.blocks_per_col * 18;
        let sl = self.data.as_slice();
        let c0 = &sl[cols[0] * cb..(cols[0] + 1) * cb];
        let c1 = &sl[cols[1] * cb..(cols[1] + 1) * cb];
        let c2 = &sl[cols[2] * cb..(cols[2] + 1) * cb];
        let c3 = &sl[cols[3] * cb..(cols[3] + 1) * cb];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma_f16c() {
                unsafe { axpy4_q4_0_avx2([c0, c1, c2, c3], alphas, &mut y[..self.col_len]) };
                return;
            }
        }
        axpy_q4_0_slice(c0, alphas[0], &mut y[..self.col_len]);
        axpy_q4_0_slice(c1, alphas[1], &mut y[..self.col_len]);
        axpy_q4_0_slice(c2, alphas[2], &mut y[..self.col_len]);
        axpy_q4_0_slice(c3, alphas[3], &mut y[..self.col_len]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy4_q4_0_avx2(cols: [&[u8]; 4], alphas: [f32; 4], y: &mut [f32]) {
    let mask_0f = _mm_set1_epi8(0x0F);
    let eight32 = _mm256_set1_epi32(8);
    let n_blocks = y.len() / 32;
    let p0 = cols[0].as_ptr();
    let p1 = cols[1].as_ptr();
    let p2 = cols[2].as_ptr();
    let p3 = cols[3].as_ptr();
    let y_ptr = y.as_mut_ptr();

    for bi in 0..n_blocks {
        let off = bi * 18;
        let b0 = p0.add(off);
        let b1 = p1.add(off);
        let b2 = p2.add(off);
        let b3 = p3.add(off);

        let d0 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b0, *b0.add(1)]) as i16)))
                * alphas[0],
        );
        let d1 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b1, *b1.add(1)]) as i16)))
                * alphas[1],
        );
        let d2 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b2, *b2.add(1)]) as i16)))
                * alphas[2],
        );
        let d3 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b3, *b3.add(1)]) as i16)))
                * alphas[3],
        );

        let dst = y_ptr.add(bi * 32);
        let mut y0 = _mm256_loadu_ps(dst);
        let mut y1 = _mm256_loadu_ps(dst.add(8));
        let mut y2 = _mm256_loadu_ps(dst.add(16));
        let mut y3 = _mm256_loadu_ps(dst.add(24));

        macro_rules! accum_col {
            ($b:ident, $vd:ident) => {{
                let raw = _mm_loadu_si128($b.add(2) as *const __m128i);
                let lo = _mm_and_si128(raw, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                y0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight32)), $vd, y0);
                y1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight32)), $vd, y1);
                y2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight32)), $vd, y2);
                y3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight32)), $vd, y3);
            }};
        }

        accum_col!(b0, d0);
        accum_col!(b1, d1);
        accum_col!(b2, d2);
        accum_col!(b3, d3);

        _mm256_storeu_ps(dst, y0);
        _mm256_storeu_ps(dst.add(8), y1);
        _mm256_storeu_ps(dst.add(16), y2);
        _mm256_storeu_ps(dst.add(24), y3);
    }
}

fn quantize_col_q4_0(src: &[f32], dst: &mut [u8]) {
    for (bi, chunk) in src.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 7.5;
        let d_h = f32_to_f16(d);
        let eff_d = f16_to_f32(d_h);
        let inv = if eff_d > 0.0 { 1.0 / eff_d } else { 0.0 };
        let out = &mut dst[bi * 18..bi * 18 + 18];
        let db = d_h.to_le_bytes();
        out[0] = db[0];
        out[1] = db[1];
        for j in 0..16 {
            let q0 = ((chunk[j] * inv) + 8.0).round().clamp(0.0, 15.0) as u8;
            let q1 = ((chunk[j + 16] * inv) + 8.0).round().clamp(0.0, 15.0) as u8;
            out[2 + j] = q0 | (q1 << 4);
        }
    }
}

/// Storage format of a [`RowMatrixQ8`] row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFormat {
    /// GGUF `Q8_0` (34 bytes per 32 elements).
    Q8_0,
    /// GGUF `Q6_K` kept as-is (210 bytes per 256 elements, lossless).
    Q6K,
}

/// Row-indexed matrix for token embedding lookup and LM-head dot products
/// (`FastLmHead` candidates, full-vocabulary logits). Rows are `Q8_0` or native `Q6_K`.
#[derive(Clone)]
pub struct RowMatrixQ8 {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: AlignedBytes,
    pub fmt: RowFormat,
}

impl RowMatrixQ8 {
    /// `Q8_0` and `Q6_K` sources are kept bit-exact; other types are requantized to `Q8_0`.
    pub fn from_gguf_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        if dtype == GgmlType::Q6K {
            assert_eq!(cols % 256, 0);
            return Self {
                rows,
                cols,
                row_bytes: (cols / 256) * 210,
                data: AlignedBytes::from_slice(&raw[..rows * (cols / 256) * 210]),
                fmt: RowFormat::Q6K,
            };
        }
        let row_bytes = (cols / 32) * 34;
        if dtype == GgmlType::Q8_0 {
            return Self {
                rows,
                cols,
                row_bytes,
                data: AlignedBytes::from_slice(raw),
                fmt: RowFormat::Q8_0,
            };
        }
        let mut data = AlignedBytes::zeroed(rows * row_bytes);
        let src_row_bytes = dtype.byte_size(cols);
        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_slice(
                &raw[r * src_row_bytes..(r + 1) * src_row_bytes],
                dtype,
                &mut row_f32,
            );
            quantize_row_q8_0(
                &row_f32,
                &mut data.as_mut_slice()[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        Self {
            rows,
            cols,
            row_bytes,
            data,
            fmt: RowFormat::Q8_0,
        }
    }

    #[inline]
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        let dtype = match self.fmt {
            RowFormat::Q8_0 => GgmlType::Q8_0,
            RowFormat::Q6K => GgmlType::Q6K,
        };
        dequantize_row_slice(src, dtype, &mut out[..self.cols]);
    }

    #[inline]
    pub fn dot_row_q8k(&self, row: usize, act: &[Q8KBlock]) -> f32 {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        match self.fmt {
            RowFormat::Q8_0 => dot_q8_0_q8k(src, act),
            RowFormat::Q6K => dot_q6k_q8k(src, act),
        }
    }

    /// One weight `W[row][col]`, dequantized (same value as [`Self::dequantize_row`] gives).
    #[inline]
    pub fn element(&self, row: usize, col: usize) -> f32 {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        match self.fmt {
            RowFormat::Q8_0 => {
                let blk = &src[(col / 32) * 34..(col / 32) * 34 + 34];
                f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * (blk[2 + col % 32] as i8 as f32)
            }
            RowFormat::Q6K => {
                // ggml block_q6_K: ql[128], qh[64], scales[16] (i8), d (f16).
                let blk = &src[(col / 256) * 210..(col / 256) * 210 + 210];
                let i = col % 256;
                let (n, r) = (i / 128, i % 128);
                let (quarter, l) = (r / 32, r % 32);
                let ql = &blk[n * 64..n * 64 + 64];
                let qh = blk[128 + n * 32 + l];
                let lo = match quarter {
                    0 => ql[l] & 0xF,
                    1 => ql[l + 32] & 0xF,
                    2 => ql[l] >> 4,
                    _ => ql[l + 32] >> 4,
                };
                let q = (lo | (((qh >> (2 * quarter)) & 3) << 4)) as i32 - 32;
                let sc = blk[192 + n * 8 + l / 16 + 2 * quarter] as i8 as f32;
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                d * sc * q as f32
            }
        }
    }

    /// Activations for [`Self::dot_row_exact`]: `Q8_0` rows take `h` in 32-value `Q8_0` blocks,
    /// as llama.cpp does; `Q6_K` rows need none (empty).
    pub fn head_act_q8_0(&self, h: &[f32]) -> Vec<Q8_0SuperBlock> {
        if self.fmt != RowFormat::Q8_0 || h.is_empty() {
            return Vec::new();
        }
        let mut z = vec![Q8_0SuperBlock::default(); h.len().div_ceil(256)];
        quantize_f32_to_q8_0(h, &mut z);
        z
    }

    /// Head logit for `row`: `Q8_0` rows with `Q8_0` activations `z` (when given), `Q6_K` rows with
    /// `Q8_K` activations `k`, the same activation types as llama.cpp.
    #[inline]
    pub fn dot_row_exact(&self, row: usize, k: &[Q8KBlock], z: &[Q8_0SuperBlock]) -> f32 {
        if self.fmt == RowFormat::Q8_0 && !z.is_empty() {
            let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
            return dot_q8_0_q8_0(src, z);
        }
        self.dot_row_q8k(row, k)
    }
}

/// Dot product of one GGUF `Q8_0` row (34 bytes per 32) with `Q8_0` activations (one scale per
/// 32 values).
#[inline]
pub fn dot_q8_0_q8_0(row_q8: &[u8], act: &[Q8_0SuperBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q8_0_q8_0_avx2(row_q8, act) };
        }
    }
    dot_q8_0_q8_0_scalar(row_q8, act)
}

pub fn dot_q8_0_q8_0_scalar(row_q8: &[u8], act: &[Q8_0SuperBlock]) -> f32 {
    let total_sub = row_q8.len() / 34;
    let mut sum = 0.0f32;
    for i in 0..total_sub {
        let (a, s) = (&act[i / 8], i % 8);
        let blk = &row_q8[i * 34..(i + 1) * 34];
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut isum = 0i32;
        for j in 0..32 {
            isum += (blk[2 + j] as i8 as i32) * (a.qs[s * 32 + j] as i32);
        }
        sum += (dw * a.d[s]) * isum as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_q8_0_avx2(row_q8: &[u8], act: &[Q8_0SuperBlock]) -> f32 {
    let ones16 = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();
    let ptr = row_q8.as_ptr();
    let total_sub = row_q8.len() / 34;
    for i in 0..total_sub {
        let (a, s) = (act.get_unchecked(i / 8), i % 8);
        let blk = ptr.add(i * 34);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16)));
        let w_i8 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let x_i8 = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
        let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w_i8), _mm256_sign_epi8(x_i8, w_i8));
        let p32 = _mm256_madd_epi16(p16, ones16);
        total = _mm256_fmadd_ps(_mm256_set1_ps(dw * a.d[s]), _mm256_cvtepi32_ps(p32), total);
    }
    let hi = _mm256_extractf128_ps(total, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(total), hi);
    let h1 = _mm_hadd_ps(s128, s128);
    _mm_cvtss_f32(_mm_hadd_ps(h1, h1))
}

/// Dot product of one GGUF `Q6_K` row (210 bytes per 256) with `Q8KBlock` activations.
#[inline]
pub fn dot_q6k_q8k(row: &[u8], act: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q6k_q8k_avx2(row, act) };
        }
    }
    dot_q6k_q8k_scalar(row, act)
}

/// Scalar reference for [`dot_q6k_q8k`] (same integer math, same float order).
pub fn dot_q6k_q8k_scalar(row: &[u8], act: &[Q8KBlock]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let blk = &row[bi * 210..(bi + 1) * 210];
        let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let mut isum = 0i32;
        for half in 0..2 {
            let (qlp, qhp) = (&ql[half * 64..], &qh[half * 32..]);
            for k in 0..4 {
                // chunk c = 4*half + k: elements 32c .. 32c + 32
                let c = 4 * half + k;
                for sub in 0..2 {
                    let mut s = 0i32;
                    for l in sub * 16..sub * 16 + 16 {
                        let lo = match k {
                            0 => qlp[l] & 0x0F,
                            1 => qlp[l + 32] & 0x0F,
                            2 => qlp[l] >> 4,
                            _ => qlp[l + 32] >> 4,
                        };
                        let q = (lo | (((qhp[l] >> (2 * k)) & 0x03) << 4)) as i32 - 32;
                        s += q * a.qs[c * 32 + l] as i32;
                    }
                    isum += s * (sc[2 * c + sub] as i8 as i32);
                }
            }
        }
        sum += d * a.d * isum as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q6k_q8k_avx2(row: &[u8], act: &[Q8KBlock]) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let m3 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let mut sum = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let blk = row.as_ptr().add(bi * 210);
        let sc = blk.add(192) as *const i8;
        let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut acc = _mm256_setzero_si256();
        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);
            let lows = [
                _mm256_and_si256(ql0, m4),
                _mm256_and_si256(ql1, m4),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
            ];
            let highs = [
                _mm256_and_si256(qh, m3),
                _mm256_and_si256(_mm256_srli_epi16(qh, 2), m3),
                _mm256_and_si256(_mm256_srli_epi16(qh, 4), m3),
                _mm256_and_si256(_mm256_srli_epi16(qh, 6), m3),
            ];
            for k in 0..4 {
                let c = 4 * half + k;
                let q = _mm256_or_si256(lows[k], _mm256_slli_epi16(highs[k], 4));
                let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                let p = _mm256_sub_epi16(_mm256_maddubs_epi16(q, x), _mm256_maddubs_epi16(c32, x));
                let scv = _mm256_set_m128i(
                    _mm_set1_epi16(*sc.add(2 * c + 1) as i16),
                    _mm_set1_epi16(*sc.add(2 * c) as i16),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, scv));
            }
        }
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        let h = _mm_hadd_epi32(s128, s128);
        let isum = _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
        sum += d * a.d * isum as f32;
    }
    sum
}

pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    for (bi, chunk) in src.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let d_h = f32_to_f16(d);
        let eff_d = f16_to_f32(d_h);
        let inv = if eff_d > 0.0 { 1.0 / eff_d } else { 0.0 };
        let out = &mut dst[bi * 34..bi * 34 + 34];
        let db = d_h.to_le_bytes();
        out[0] = db[0];
        out[1] = db[1];
        for j in 0..32 {
            out[2 + j] = (chunk[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

// ============================================================================
// HIGH-SPEED VECTORIZED QUANTIZATION & KERNEL DISPATCHERS
// ============================================================================

#[inline]
pub fn quantize_f32_to_q8k(src: &[f32], dst: &mut [Q8KBlock]) {
    let full = src.len() / 256;
    let rem = src.len() - full * 256;
    let need = full + usize::from(rem > 0);
    assert!(dst.len() >= need, "Q8KBlock dst too small: {} < {}", dst.len(), need);

    if full > 0 {
        let src_full = &src[..full * 256];
        let dst_full = &mut dst[..full];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                unsafe { quantize_f32_to_q8k_avx2(src_full, dst_full) };
            } else {
                quantize_f32_to_q8k_scalar(src_full, dst_full);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            #[cfg(target_arch = "aarch64")]
            {
                if has_neon() {
                    unsafe { quantize_f32_to_q8k_neon(src_full, dst_full) };
                } else {
                    quantize_f32_to_q8k_scalar(src_full, dst_full);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            quantize_f32_to_q8k_scalar(src_full, dst_full);
        }
    }
    if rem > 0 {
        let mut tail = [0.0f32; 256];
        tail[..rem].copy_from_slice(&src[full * 256..]);
        let dst_tail = &mut dst[full..full + 1];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                unsafe { quantize_f32_to_q8k_avx2(&tail, dst_tail) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                unsafe { quantize_f32_to_q8k_neon(&tail, dst_tail) };
                return;
            }
        }
        quantize_f32_to_q8k_scalar(&tail, dst_tail);
    }
}

pub fn quantize_f32_to_q8k_scalar(src: &[f32], dst: &mut [Q8KBlock]) {
    for (bi, blk) in dst.iter_mut().enumerate() {
        let chunk = &src[bi * 256..bi * 256 + 256];
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let d = amax / 127.0;
        let inv = 127.0 / amax;
        blk.d = d;
        for s in 0..8 {
            let mut bsum = 0i16;
            for j in 0..32 {
                let q = (chunk[s * 32 + j] * inv).round().clamp(-127.0, 127.0) as i8;
                blk.qs[s * 32 + j] = q;
                bsum += q as i16;
            }
            blk.bsums[s] = bsum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_f32_to_q8k_avx2(src: &[f32], dst: &mut [Q8KBlock]) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let ones16 = _mm256_set1_epi16(1);
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);

    for (bi, blk) in dst.iter_mut().enumerate() {
        let ptr = src.as_ptr().add(bi * 256);
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        for k in (0..256).step_by(16) {
            let v0 = _mm256_and_ps(_mm256_loadu_ps(ptr.add(k)), abs_mask);
            let v1 = _mm256_and_ps(_mm256_loadu_ps(ptr.add(k + 8)), abs_mask);
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmax1 = _mm256_max_ps(vmax1, v1);
        }
        let vmax = _mm256_max_ps(vmax0, vmax1);
        let hi = _mm256_extractf128_ps(vmax, 1);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
        let shuf = _mm_movehdup_ps(m128);
        let m64 = _mm_max_ps(m128, shuf);
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_movehl_ps(m64, m64)));

        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }

        blk.d = amax / 127.0;
        let v_inv = _mm256_set1_ps(127.0 / amax);
        let q_ptr = blk.qs.as_mut_ptr();

        for s in 0..8 {
            let base = ptr.add(s * 32);
            let f0 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(base), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            let f1 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(base.add(8)), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            let f2 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(base.add(16)), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            let f3 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(base.add(24)), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));

            let i0 = _mm256_cvtps_epi32(f0);
            let i1 = _mm256_cvtps_epi32(f1);
            let i2 = _mm256_cvtps_epi32(f2);
            let i3 = _mm256_cvtps_epi32(f3);

            // Pack i32 -> i16 -> i8 preserving sequential lane order via permute4x64 / permutevar8x32
            let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            let b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256(q_ptr.add(s * 32) as *mut __m256i, b03);

            // Compute bsums[s] = sum of 32 i8 elements using p01 + p23 (`i16`)
            let sum16 = _mm256_add_epi16(p01, p23);
            let sum32 = _mm256_madd_epi16(sum16, ones16);
            let sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            let h1 = _mm_hadd_epi32(sum128, sum128);
            let h2 = _mm_hadd_epi32(h1, h1);
            blk.bsums[s] = _mm_cvtsi128_si32(h2) as i16;
        }
    }
}

#[inline(always)]
pub fn gemv_tile4_q4(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q4_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q4_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { gemv_tile4_q4_neon(tiles, act) };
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
            for pair in 0..4 {
                let s0 = 2 * pair;
                let s1 = 2 * pair + 1;
                let mut sub0 = 0i32;
                let mut sub1 = 0i32;
                for j in 0..32 {
                    let byte = tile.qs[pair][r][j];
                    sub0 += (byte & 0x0F) as i32 * (a.qs[s0 * 32 + j] as i32);
                    sub1 += (byte >> 4) as i32 * (a.qs[s1 * 32 + j] as i32);
                }
                isum += sub0 * (tile.sc[s0][r] as i32) + sub1 * (tile.sc[s1][r] as i32);
                bsum += (tile.mn[r][s0] as i32) * (a.bsums[s0] as i32)
                    + (tile.mn[r][s1] as i32) * (a.bsums[s1] as i32);
            }
            sum[r] += d * (isum as f32) - dmin * (bsum as f32);
        }
    }
    sum
}

/// Shuffles that turn a broadcast of the 4 row scales `[r0 r1 r2 r3]` (u8) into i16 lanes of one row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_scale_shuffles() -> [__m256i; 4] {
    let f = |r: i16| _mm256_set1_epi16(i16::MIN | r);
    [f(0), f(1), f(2), f(3)]
}

/// The 4 row scales of one sub-block in every 32-bit lane (see [`row_scale_shuffles`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_scales(sc: &[u8; 4]) -> __m256i {
    _mm256_set1_epi32(i32::from_le_bytes(*sc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q4_avx2(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let rs = row_scale_shuffles();
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(64), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
        }

        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];

        let mut iacc = [_mm256_setzero_si256(); 4];
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
            let (sc0, sc1) = (row_scales(&tile.sc[s0]), row_scales(&tile.sc[s1]));
            for r in 0..4 {
                let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                let p0 = _mm256_maddubs_epi16(_mm256_and_si256(raw, mask_0f), x0);
                let p1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), x1);
                iacc[r] = _mm256_add_epi32(
                    iacc[r],
                    _mm256_add_epi32(
                        _mm256_madd_epi16(p0, _mm256_shuffle_epi8(sc0, rs[r])),
                        _mm256_madd_epi16(p1, _mm256_shuffle_epi8(sc1, rs[r])),
                    ),
                );
            }
        }
        let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);

        // Bias dot product across 8 sub-blocks for all 4 rows
        let bsums128 = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
        let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
        let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
        let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));

        let bm0 = _mm_madd_epi16(mn0, bsums128);
        let bm1 = _mm_madd_epi16(mn1, bsums128);
        let bm2 = _mm_madd_epi16(mn2, bsums128);
        let bm3 = _mm_madd_epi16(mn3, bsums128);
        let bias4_i32 = _mm_hadd_epi32(_mm_hadd_epi32(bm0, bm1), _mm_hadd_epi32(bm2, bm3));

        // Convert f16 super-scales for all 4 rows in 1 instruction via F16C `_mm_cvtph_ps`
        let v_ax = _mm_set1_ps(a.d);
        let d_vec = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), v_ax);
        let dm_vec = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)), v_ax);

        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), acc_f32);
        acc_f32 = _mm_fnmadd_ps(dm_vec, _mm_cvtepi32_ps(bias4_i32), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[inline]
pub fn gemv_tile4_q8(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q8_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q8_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { gemv_tile4_q8_neon(tiles, act) };
        }
    }
    gemv_tile4_q8_scalar(tiles, act)
}

pub fn gemv_tile4_q8_scalar(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let mut isum = 0i32;
            for chunk in 0..8 {
                let mut s_lo = 0i32;
                let mut s_hi = 0i32;
                for j in 0..16 {
                    s_lo += (tile.qs[chunk][r][j] as i32) * (a.qs[chunk * 32 + j] as i32);
                    s_hi += (tile.qs[chunk][r][16 + j] as i32) * (a.qs[chunk * 32 + 16 + j] as i32);
                }
                isum += s_lo * (tile.sc[2 * chunk][r] as i32)
                    + s_hi * (tile.sc[2 * chunk + 1][r] as i32);
            }
            sum[r] += d * (isum as f32);
        }
    }
    sum
}

/// Batched Q8 GEMM (`4 rows x B tokens`): each `Tile4x256Q8` is prepared once (raw weights,
/// `|w|`, per-chunk scale vectors) and reused for every token. Produces exactly the same
/// result as calling [`gemv_tile4_q8`] per token (same integer math, same float op order).
#[inline]
pub fn gemm_tile4_q8_batch(
    tiles: &[Tile4x256Q8],
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    gemm_tile4_q8_batch_multi(tiles, tiles.len(), batch_acts, out_batch);
}

/// Multi-row-group variant of [`gemm_tile4_q8_batch`] (layout as in
/// [`gemm_tile4_q4_batch_multi`]: `out_batch[j * B + bi]`).
#[inline]
pub fn gemm_tile4_q8_batch_multi(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let b_cnt = batch_acts.len();
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q8_batch_avx2(tiles, bpr, batch_acts, out_batch) };
            return;
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for (bi, act) in batch_acts.iter().enumerate() {
            out_batch[j * b_cnt + bi] = gemv_tile4_q8(rt, &act[..bpr]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q8_batch_avx2(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let b_cnt = batch_acts.len();
    let n_rg = tiles.len() / bpr;
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    // Per-tile cache, index `chunk * 4 + row`.
    let mut w = [_mm256_setzero_si256(); 32];
    let mut wabs = [_mm256_setzero_si256(); 32];
    let mut sc = [_mm256_setzero_si256(); 32];

    for b in 0..bpr {
      for j in 0..n_rg {
        let next = if j + 1 < n_rg { Some((j + 1) * bpr + b) } else if b + 1 < bpr { Some(b + 1) } else { None };
        if let Some(nx) = next {
            let next_ptr = tiles.as_ptr().add(nx) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
        }
        let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        let tile = &tiles[j * bpr + b];
        for chunk in 0..8 {
            for r in 0..4 {
                let i = chunk * 4 + r;
                let wr = _mm256_loadu_si256(tile.qs[chunk][r].as_ptr() as *const __m256i);
                w[i] = wr;
                wabs[i] = _mm256_abs_epi8(wr);
                sc[i] = _mm256_set_m128i(
                    _mm_set1_epi16(tile.sc[2 * chunk + 1][r] as i16),
                    _mm_set1_epi16(tile.sc[2 * chunk][r] as i16),
                );
            }
        }
        let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

        for bi in 0..b_cnt {
            let a = &batch_acts[bi][b];
            if a.d == 0.0 {
                continue;
            }
            let mut iacc = [_mm256_setzero_si256(); 4];
            for chunk in 0..8 {
                let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
                for r in 0..4 {
                    let i = chunk * 4 + r;
                    let p = _mm256_maddubs_epi16(wabs[i], _mm256_sign_epi8(x_q, w[i]));
                    iacc[r] = _mm256_add_epi32(iacc[r], _mm256_madd_epi16(p, sc[i]));
                }
            }
            let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);
            let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
            let o = out_rg[bi].as_mut_ptr();
            _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
        }
      }
    }
}

/// Block-major contiguous Q8 batched GEMM (`acts_flat[b * b_cnt + bi]`).
#[inline]
pub fn gemm_tile4_q8_batch_flat(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q8_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8KBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q8(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q8_batch_flat_avx2(
    tiles: &[Tile4x256Q8],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    let mut w = [_mm256_setzero_si256(); 32];
    let mut wabs = [_mm256_setzero_si256(); 32];
    let mut sc = [_mm256_setzero_si256(); 32];

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        for j in 0..n_rg {
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            for chunk in 0..8 {
                for r in 0..4 {
                    let i = chunk * 4 + r;
                    let wr = _mm256_loadu_si256(tile.qs[chunk][r].as_ptr() as *const __m256i);
                    w[i] = wr;
                    wabs[i] = _mm256_abs_epi8(wr);
                    sc[i] = _mm256_set_m128i(
                        _mm_set1_epi16(tile.sc[2 * chunk + 1][r] as i16),
                        _mm_set1_epi16(tile.sc[2 * chunk][r] as i16),
                    );
                }
            }
            let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

            for bi in 0..b_cnt {
                let a = &act_blk[bi];
                if a.d == 0.0 {
                    continue;
                }
                let mut iacc = [_mm256_setzero_si256(); 4];
                for chunk in 0..8 {
                    let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
                    for r in 0..4 {
                        let i = chunk * 4 + r;
                        let p = _mm256_maddubs_epi16(wabs[i], _mm256_sign_epi8(x_q, w[i]));
                        iacc[r] = _mm256_add_epi32(iacc[r], _mm256_madd_epi16(p, sc[i]));
                    }
                }
                let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);
                let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
                let o = out_rg[bi].as_mut_ptr();
                _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q8_avx2(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
        }

        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];

        let mut iacc0 = _mm256_setzero_si256();
        let mut iacc1 = _mm256_setzero_si256();
        let mut iacc2 = _mm256_setzero_si256();
        let mut iacc3 = _mm256_setzero_si256();

        for chunk in 0..8 {
            let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
            let is0 = 2 * chunk;
            let is1 = is0 + 1;

            // Row 0
            let w0 = _mm256_loadu_si256(tile.qs[chunk][0].as_ptr() as *const __m256i);
            let p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x_q, w0));
            let sc0 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][0] as i16),
                _mm_set1_epi16(tile.sc[is0][0] as i16),
            );
            iacc0 = _mm256_add_epi32(iacc0, _mm256_madd_epi16(p0, sc0));

            // Row 1
            let w1 = _mm256_loadu_si256(tile.qs[chunk][1].as_ptr() as *const __m256i);
            let p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x_q, w1));
            let sc1 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][1] as i16),
                _mm_set1_epi16(tile.sc[is0][1] as i16),
            );
            iacc1 = _mm256_add_epi32(iacc1, _mm256_madd_epi16(p1, sc1));

            // Row 2
            let w2 = _mm256_loadu_si256(tile.qs[chunk][2].as_ptr() as *const __m256i);
            let p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x_q, w2));
            let sc2 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][2] as i16),
                _mm_set1_epi16(tile.sc[is0][2] as i16),
            );
            iacc2 = _mm256_add_epi32(iacc2, _mm256_madd_epi16(p2, sc2));

            // Row 3
            let w3 = _mm256_loadu_si256(tile.qs[chunk][3].as_ptr() as *const __m256i);
            let p3 = _mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x_q, w3));
            let sc3 = _mm256_set_m128i(
                _mm_set1_epi16(tile.sc[is1][3] as i16),
                _mm_set1_epi16(tile.sc[is0][3] as i16),
            );
            iacc3 = _mm256_add_epi32(iacc3, _mm256_madd_epi16(p3, sc3));
        }

        let dot4_i32 = hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3);
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), acc_f32);
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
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

/// Fast single-row dot product `Q8_0` weight row against `Q8KBlock` activation vector.
#[inline]
pub fn dot_q8_0_q8k(row_q8: &[u8], act: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q8_0_q8k_avx2(row_q8, act) };
        }
    }
    let total_sub = row_q8.len() / 34;
    let mut sum = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let mut sub_acc = 0.0f32;
        for s in 0..s_end {
            let blk = &row_q8[(bi * 8 + s) * 34..(bi * 8 + s + 1) * 34];
            let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut isum = 0i32;
            for j in 0..32 {
                isum += (blk[2 + j] as i8 as i32) * (a.qs[s * 32 + j] as i32);
            }
            sub_acc += dw * (isum as f32);
        }
        sum += a.d * sub_acc;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_q8k_avx2(row_q8: &[u8], act: &[Q8KBlock]) -> f32 {
    let ones16 = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();
    let ptr = row_q8.as_ptr();
    let total_sub = row_q8.len() / 34;

    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let v_ax = _mm256_set1_ps(a.d);
        for s in 0..s_end {
            let blk = ptr.add((bi * 8 + s) * 34);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16)));
            let w_i8 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let x_i8 = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w_i8), _mm256_sign_epi8(x_i8, w_i8));
            let p32 = _mm256_madd_epi16(p16, ones16);
            total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_f32), v_ax), _mm256_cvtepi32_ps(p32), total);
        }
    }

    let hi = _mm256_extractf128_ps(total, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(total), hi);
    let h1 = _mm_hadd_ps(s128, s128);
    _mm_cvtss_f32(_mm_hadd_ps(h1, h1))
}

/// Sparse Column-Major `Q4_0` AXPY (`y += alpha * col_q4`) keeping `y` hot in L1d cache!
#[inline]
pub fn axpy_q4_0_slice(col_q4: &[u8], alpha: f32, y: &mut [f32]) {
    if alpha == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { axpy_q4_0_avx2(col_q4, alpha, y) };
            return;
        }
    }
    for (bi, blk) in col_q4.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * alpha;
        let dst = &mut y[bi * 32..bi * 32 + 32];
        for j in 0..16 {
            let b = blk[2 + j];
            dst[j] += ((b & 0x0F) as i32 - 8) as f32 * d;
            dst[j + 16] += ((b >> 4) as i32 - 8) as f32 * d;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_q4_0_avx2(col_q4: &[u8], alpha: f32, y: &mut [f32]) {
    let mask_0f = _mm_set1_epi8(0x0F);
    let eight32 = _mm256_set1_epi32(8);
    let n_blocks = y.len() / 32;
    let src_ptr = col_q4.as_ptr();
    let y_ptr = y.as_mut_ptr();

    for bi in 0..n_blocks {
        let blk = src_ptr.add(bi * 18);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let d_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16))) * alpha;
        let vd = _mm256_set1_ps(d_f32);

        let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo16 = _mm_and_si128(raw16, mask_0f);
        let hi16 = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);

        // Expand 8 bytes at a time -> 8 i32 -> 8 f32
        let dst = y_ptr.add(bi * 32);
        let q0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo16), eight32);
        let q1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)), eight32);
        let q2 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi16), eight32);
        let q3 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)), eight32);

        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(q0), vd, _mm256_loadu_ps(dst)));
        _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), vd, _mm256_loadu_ps(dst.add(8))));
        _mm256_storeu_ps(dst.add(16), _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), vd, _mm256_loadu_ps(dst.add(16))));
        _mm256_storeu_ps(dst.add(24), _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), vd, _mm256_loadu_ps(dst.add(24))));
    }
}

// ============================================================================
// RMSNORM, NEOX ROPE, DOT_F32, SOFTMAX, FAST SILU AVX2 KERNELS
// ============================================================================

#[inline]
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    assert_eq!(out.len(), n);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n % 8 == 0 {
            unsafe { rmsnorm_avx2(x, weight, eps, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() && n % 4 == 0 {
            unsafe { rmsnorm_neon(x, weight, eps, out) };
            return;
        }
    }
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n % 8 == 0 {
            unsafe { rmsnorm_inplace_avx2(x, weight, eps) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() && n % 4 == 0 {
            unsafe { rmsnorm_inplace_neon(x, weight, eps) };
            return;
        }
    }
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_inplace_avx2(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let ptr = x.as_ptr();
    for i in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(ptr.add(i));
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    let ss = hsum_ps_avx2(acc) / (n as f32);
    let v_inv = _mm256_set1_ps(1.0 / (ss + eps).sqrt());
    let x_mut = x.as_mut_ptr();
    let w_ptr = weight.as_ptr();
    for i in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(x_mut.add(i));
        let w = _mm256_loadu_ps(w_ptr.add(i));
        _mm256_storeu_ps(x_mut.add(i), _mm256_mul_ps(_mm256_mul_ps(v, v_inv), w));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_avx2(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let x_ptr = x.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(x_ptr.add(i));
        let v1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        i += 16;
    }
    while i < n {
        let v0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        i += 8;
    }
    let ss = hsum_ps_avx2(_mm256_add_ps(acc0, acc1)) / (n as f32);
    let v_inv = _mm256_set1_ps(1.0 / (ss + eps).sqrt());
    let w_ptr = weight.as_ptr();
    let o_ptr = out.as_mut_ptr();
    for k in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(x_ptr.add(k));
        let w = _mm256_loadu_ps(w_ptr.add(k));
        _mm256_storeu_ps(o_ptr.add(k), _mm256_mul_ps(_mm256_mul_ps(v, v_inv), w));
    }
}

/// Applies NeoX split-half RoPE `(head[i], head[i + half])` in-place using precomputed `(cos, sin)`.
#[inline]
pub fn rope_neox_inplace(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && half % 8 == 0 {
            unsafe { rope_neox_inplace_avx2(head, cos, sin) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() && half % 4 == 0 {
            unsafe { rope_neox_inplace_neon(head, cos, sin) };
            return;
        }
    }
    for i in 0..half {
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos[i] - x1 * sin[i];
        head[i + half] = x0 * sin[i] + x1 * cos[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rope_neox_inplace_avx2(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let p_lo = head.as_mut_ptr();
    let p_hi = p_lo.add(half);
    let p_c = cos.as_ptr();
    let p_s = sin.as_ptr();
    for i in (0..half).step_by(8) {
        let x0 = _mm256_loadu_ps(p_lo.add(i));
        let x1 = _mm256_loadu_ps(p_hi.add(i));
        let c = _mm256_loadu_ps(p_c.add(i));
        let s = _mm256_loadu_ps(p_s.add(i));
        let r0 = _mm256_fnmadd_ps(x1, s, _mm256_mul_ps(x0, c));
        let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
        _mm256_storeu_ps(p_lo.add(i), r0);
        _mm256_storeu_ps(p_hi.add(i), r1);
    }
}

/// Applies Standard Llama-1/2/3 Adjacent-Pair RoPE `(head[2*i], head[2*i + 1])` in-place via AVX2 `vaddsubps`!
#[inline]
pub fn rope_norm_inplace(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && half % 4 == 0 {
            unsafe { rope_norm_inplace_avx2(head, cos, sin) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() && half % 4 == 0 {
            unsafe { rope_norm_inplace_neon(head, cos, sin) };
            return;
        }
    }
    for i in 0..half {
        let x0 = head[2 * i];
        let x1 = head[2 * i + 1];
        head[2 * i] = x0 * cos[i] - x1 * sin[i];
        head[2 * i + 1] = x0 * sin[i] + x1 * cos[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rope_norm_inplace_avx2(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let p = head.as_mut_ptr();
    let pc = cos.as_ptr();
    let ps = sin.as_ptr();
    for i in (0..half).step_by(4) {
        let v = _mm256_loadu_ps(p.add(2 * i));
        let v_swap = _mm256_permute_ps(v, 0b10_11_00_01);
        let c4 = _mm_loadu_ps(pc.add(i));
        let s4 = _mm_loadu_ps(ps.add(i));
        let c_lo = _mm_unpacklo_ps(c4, c4);
        let c_hi = _mm_unpackhi_ps(c4, c4);
        let s_lo = _mm_unpacklo_ps(s4, s4);
        let s_hi = _mm_unpackhi_ps(s4, s4);
        let c_dup = _mm256_set_m128(c_hi, c_lo);
        let s_dup = _mm256_set_m128(s_hi, s_lo);
        let out = _mm256_addsub_ps(_mm256_mul_ps(v, c_dup), _mm256_mul_ps(v_swap, s_dup));
        _mm256_storeu_ps(p.add(2 * i), out);
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let n = a.len();
        if has_avx2_fma() && n >= 16 && n % 8 == 0 {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = a.len();
        if has_neon() && n >= 8 && n % 4 == 0 {
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), acc1);
        i += 16;
    }
    while i < n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    hsum_ps_avx2(_mm256_add_ps(acc0, acc1))
}

/// `row . x[i]` for `i < k` (`k <= 4`), each with the bits of [`dot_f32`].
#[inline]
pub fn dot_f32_rows(row: &[f32], x: &[&[f32]; 4], k: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if k == 4 && has_avx2_fma() && row.len() >= 16 && row.len() % 16 == 0 {
            assert!(x.iter().all(|x| x.len() == row.len()));
            return unsafe { dot4_rows_avx2(row.len(), |i| _mm256_loadu_ps(row.as_ptr().add(i)), x) };
        }
    }
    std::array::from_fn(|i| if i < k { dot_f32(row, x[i]) } else { 0.0 })
}

/// [`dot_f32_rows`] for a BF16 row (the high halves of its f32 values).
#[inline]
pub fn dot_bf16_rows(row: &[u16], x: &[&[f32]; 4], k: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && row.len() >= 16 && row.len() % 16 == 0 {
            assert!(x.iter().all(|x| x.len() == row.len()));
            return unsafe {
                if k == 4 {
                    dot4_rows_avx2(row.len(), |i| load_bf16_avx2(row.as_ptr().add(i)), x)
                } else {
                    std::array::from_fn(|i| if i < k { dot_bf16_avx2(row, x[i]) } else { 0.0 })
                }
            };
        }
    }
    let r: Vec<f32> = row.iter().map(|&v| crate::gguf::bf16_to_f32(v)).collect();
    std::array::from_fn(|i| if i < k { dot_f32(&r, x[i]) } else { 0.0 })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_bf16_avx2(p: *const u16) -> __m256 {
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i))))
}

/// The accumulators and order of `dot_f32_avx2` over a BF16 row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_avx2(row: &[u16], x: &[f32]) -> f32 {
    let (pr, px) = (row.as_ptr(), x.as_ptr());
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    for i in (0..row.len()).step_by(16) {
        a0 = _mm256_fmadd_ps(load_bf16_avx2(pr.add(i)), _mm256_loadu_ps(px.add(i)), a0);
        a1 = _mm256_fmadd_ps(load_bf16_avx2(pr.add(i + 8)), _mm256_loadu_ps(px.add(i + 8)), a1);
    }
    hsum_ps_avx2(_mm256_add_ps(a0, a1))
}

/// Four dot products over one row (`n` a multiple of 16, `load(i)` gives values `i..i + 8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot4_rows_avx2(n: usize, load: impl Fn(usize) -> __m256, x: &[&[f32]; 4]) -> [f32; 4] {
    let mut a = [_mm256_setzero_ps(); 4];
    let mut b = [_mm256_setzero_ps(); 4];
    for i in (0..n).step_by(16) {
        let (w0, w1) = (load(i), load(i + 8));
        for t in 0..4 {
            a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[t].as_ptr().add(i)), a[t]);
            b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[t].as_ptr().add(i + 8)), b[t]);
        }
    }
    std::array::from_fn(|t| hsum_ps_avx2(_mm256_add_ps(a[t], b[t])))
}

/// Dot product of `f32` query head (`len = 128`) against `f16` KV cache key head (`u16[128]`).
#[inline]
pub fn dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let n = q.len();
        if has_avx2_fma_f16c() && n % 16 == 0 {
            return unsafe { dot_f32_f16_avx2(q, k_f16) };
        }
    }
    q.iter()
        .zip(k_f16.iter())
        .map(|(&qv, &kh)| qv * f16_to_f32(kh))
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
    let n = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let pq = q.as_ptr();
    let pk = k_f16.as_ptr();
    for i in (0..n).step_by(16) {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(pk.add(i) as *const __m128i));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(pk.add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), k0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 8)), k1, acc1);
    }
    hsum_ps_avx2(_mm256_add_ps(acc0, acc1))
}

/// Accumulates `out_f32 += weight * v_f16` using F16C + AVX2 FMA (halves KV-cache RAM & bandwidth!).
#[inline]
pub fn axpy_f16_to_f32(weight: f32, v_f16: &[u16], out: &mut [f32]) {
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() && n % 16 == 0 {
            unsafe { axpy_f16_to_f32_avx2(weight, v_f16, out) };
            return;
        }
    }
    for i in 0..n {
        out[i] += weight * f16_to_f32(v_f16[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_to_f32_avx2(weight: f32, v_f16: &[u16], out: &mut [f32]) {
    let n = out.len();
    let vw = _mm256_set1_ps(weight);
    let pv = v_f16.as_ptr();
    let po = out.as_mut_ptr();
    for i in (0..n).step_by(16) {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(pv.add(i) as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(pv.add(i + 8) as *const __m128i));
        _mm256_storeu_ps(po.add(i), _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(po.add(i))));
        _mm256_storeu_ps(po.add(i + 8), _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(po.add(i + 8))));
    }
}

/// Query sets per K/V pass in the prefill attention kernels (8 queries each).
pub const ATTN_MAX_SETS: usize = 4;
/// Keys per block: a block of K/V rows stays in L1/L2 while every query set uses it.
const ATTN_KEY_BLOCK: usize = 64;

/// Causal attention for 1 to 32 query vectors that share ONE KV head (prefill and decode).
///
/// - `q8`: the queries, contiguous (`lens.len() * hd` floats).
/// - `lens[j]`: number of visible keys for query `j` (`>= 1`).
/// - `starts[j]`: first visible key of query `j` (sliding window; 0 = all), `< lens[j]`. Hidden
///   keys get probability exactly 0.
/// - Key/value `t` live at `k[off0 + t * stride ..][..hd]` / `v[...]` (f16).
/// - `scores`: reusable scratch (grown to 8 lanes x `max(lens)` per set of 8 queries).
/// - `out8`: receives the attention outputs (`lens.len() * hd` floats).
///
/// Each block of K/V rows stays in cache for all query sets, and the softmax runs vectorized
/// across 8 queries (two-pass: scores+max, then exp/sum, then P·V). Every query gets the same
/// operations in the same order whatever the other queries are, so decoding a token alone and
/// inside a batch give the same bits.
pub fn attn_multi8_f16(
    q8: &[f32],
    lens: &[usize],
    starts: &[usize],
    k: &[u16],
    v: &[u16],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    out8: &mut [f32],
) {
    let nq = lens.len();
    assert!(nq >= 1 && nq <= 8 * ATTN_MAX_SETS);
    let n_keys = *lens.iter().max().unwrap();
    assert!(n_keys >= 1 && lens.iter().all(|&l| l >= 1));
    assert!(q8.len() >= nq * hd && out8.len() >= nq * hd && hd % 8 == 0);
    assert!(off0 + (n_keys - 1) * stride + hd <= k.len().min(v.len()));
    let n_scores = nq.next_multiple_of(8) * n_keys;
    if scores.len() < n_scores {
        scores.resize(n_scores, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { attn_multi8_f16_avx2(k.as_ptr(), v.as_ptr(), q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
            return;
        }
    }
    attn_multi8_f16_scalar(q8, lens, starts, k, v, off0, stride, hd, scale, n_keys, scores, out8);
}

#[allow(clippy::too_many_arguments)]
fn attn_multi8_f16_scalar(
    q8: &[f32],
    lens: &[usize],
    starts: &[usize],
    k: &[u16],
    v: &[u16],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    n_keys: usize,
    scores: &mut [f32],
    out8: &mut [f32],
) {
    let nq = lens.len();
    for j in 0..nq {
        let q = &q8[j * hd..(j + 1) * hd];
        let len = lens[j];
        let start = starts[j];
        let mut m = f32::NEG_INFINITY;
        for t in 0..n_keys {
            let s = if t < len && t >= start {
                let kt = &k[off0 + t * stride..off0 + t * stride + hd];
                q.iter().zip(kt).map(|(&a, &b)| a * f16_to_f32(b)).sum::<f32>() * scale
            } else {
                f32::NEG_INFINITY
            };
            scores[t * nq + j] = s;
            m = m.max(s);
        }
        let mut sum = 0.0f32;
        for t in 0..n_keys {
            let p = if t < len && t >= start { (scores[t * nq + j] - m).exp() } else { 0.0 };
            scores[t * nq + j] = p;
            sum += p;
        }
        let o = &mut out8[j * hd..(j + 1) * hd];
        o.fill(0.0);
        for t in 0..len {
            let p = scores[t * nq + j];
            let vt = &v[off0 + t * stride..off0 + t * stride + hd];
            for (oi, &vh) in o.iter_mut().zip(vt) {
                *oi += p * f16_to_f32(vh);
            }
        }
        let inv = 1.0 / sum;
        for oi in o.iter_mut() {
            *oi *= inv;
        }
    }
}

/// Cephes-style AVX2 `exp(x)` (max rel. error ~2e-7 on the clamped range).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp256_ps(x: __m256) -> __m256 {
    let x = _mm256_min_ps(_mm256_set1_ps(88.376_26), _mm256_max_ps(_mm256_set1_ps(-87.336_55), x));
    let fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E), _mm256_set1_ps(0.5)));
    let x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_4), x);
    let x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), x);
    let z = _mm256_mul_ps(x, x);
    let mut y = _mm256_set1_ps(1.987_569_1e-4);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.398_2e-3));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.333_452e-3));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.166_579_6e-2));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.666_666_5e-1));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.000_000_1e-1));
    y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, _mm256_set1_ps(1.0)));
    let pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(y, _mm256_castsi256_ps(pow2n))
}

/// Horizontal sums of 8 vectors -> one vector `[sum(a0), ..., sum(a7)]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum8_ps(a: [__m256; 8]) -> __m256 {
    let h01 = _mm256_hadd_ps(a[0], a[1]);
    let h23 = _mm256_hadd_ps(a[2], a[3]);
    let h45 = _mm256_hadd_ps(a[4], a[5]);
    let h67 = _mm256_hadd_ps(a[6], a[7]);
    let h0123 = _mm256_hadd_ps(h01, h23);
    let h4567 = _mm256_hadd_ps(h45, h67);
    _mm256_add_ps(
        _mm256_permute2f128_ps(h0123, h4567, 0x20),
        _mm256_permute2f128_ps(h0123, h4567, 0x31),
    )
}

/// The AVX2 attention kernels for one K/V format: `$kl` / `$vl` load 8 key / value floats at flat
/// offset `$o`. A set of 8 query lanes may hold `W < 8` queries; `U` keys (or output columns) are
/// then worked on side by side so the FMA units stay busy. Each query's own sums do not depend on
/// `W`, `U`, the number of sets or the block size: always t (or c) = 0, 1, 2, ... in order.
#[cfg(target_arch = "x86_64")]
macro_rules! attn_kernels {
    ($score:ident, $pv:ident, $main:ident, $feat:literal, ($($d:ident: $t:ty),*), $o:ident, $kl:expr, $vl:expr) => {
        /// Scores of keys `t0..t1` for one set, `-inf` where a query does not see the key.
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $score<const W: usize, const U: usize>(
            $($d: $t,)* off0: usize, stride: usize, hd: usize, t0: usize, t1: usize,
            qs: *const f32, ss: *mut f32, scale: __m256, lens: __m256i, starts: __m256i, vmax: &mut __m256,
        ) {
            let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut t = t0;
            while t + U <= t1 {
                let mut acc = [[_mm256_setzero_ps(); 8]; U];
                let mut c = 0;
                while c < hd {
                    for u in 0..U {
                        let $o = off0 + (t + u) * stride + c;
                        let kv = $kl;
                        for j in 0..W {
                            acc[u][j] = _mm256_fmadd_ps(_mm256_loadu_ps(qs.add(j * hd + c)), kv, acc[u][j]);
                        }
                    }
                    c += 8;
                }
                for (u, a) in acc.iter().enumerate() {
                    let s = _mm256_mul_ps(hsum8_ps(*a), scale);
                    let tv = _mm256_set1_epi32((t + u) as i32);
                    let seen = _mm256_castsi256_ps(_mm256_andnot_si256(
                        _mm256_cmpgt_epi32(starts, tv),
                        _mm256_cmpgt_epi32(lens, tv),
                    ));
                    let s = _mm256_blendv_ps(neg_inf, s, seen);
                    *vmax = _mm256_max_ps(*vmax, s);
                    _mm256_storeu_ps(ss.add((t + u) * 8), s);
                }
                t += U;
            }
            if U > 1 && t < t1 {
                $score::<W, 1>($($d,)* off0, stride, hd, t, t1, qs, ss, scale, lens, starts, vmax);
            }
        }

        /// Adds `p[t][j] * v_t` for `t0..t1` to the outputs of one set, from column `c0` on.
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $pv<const W: usize, const U: usize>(
            $($d: $t,)* off0: usize, stride: usize, hd: usize, t0: usize, t1: usize,
            ss: *const f32, os: *mut f32, c0: usize,
        ) {
            let mut c = c0;
            while c + 8 * U <= hd {
                let mut acc = [[_mm256_setzero_ps(); W]; U];
                for u in 0..U {
                    for j in 0..W {
                        acc[u][j] = _mm256_loadu_ps(os.add(j * hd + c + 8 * u));
                    }
                }
                for t in t0..t1 {
                    let mut vv = [_mm256_setzero_ps(); U];
                    for u in 0..U {
                        let $o = off0 + t * stride + c + 8 * u;
                        vv[u] = $vl;
                    }
                    let pt = ss.add(t * 8);
                    for j in 0..W {
                        let pj = _mm256_broadcast_ss(&*pt.add(j));
                        for u in 0..U {
                            acc[u][j] = _mm256_fmadd_ps(pj, vv[u], acc[u][j]);
                        }
                    }
                }
                for u in 0..U {
                    for j in 0..W {
                        _mm256_storeu_ps(os.add(j * hd + c + 8 * u), acc[u][j]);
                    }
                }
                c += 8 * U;
            }
            if U > 1 && c < hd {
                $pv::<W, 1>($($d,)* off0, stride, hd, t0, t1, ss, os, c);
            }
        }

        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $main(
            $($d: $t,)* q: &[f32], lens: &[usize], starts: &[usize], off0: usize, stride: usize,
            hd: usize, scale: f32, n_keys: usize, scores: &mut [f32], out: &mut [f32],
        ) {
            let nq = lens.len();
            let ns = nq.div_ceil(8);
            let (qp, sp, op) = (q.as_ptr(), scores.as_mut_ptr(), out.as_mut_ptr());
            let vscale = _mm256_set1_ps(scale);
            let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
            // Unused lanes of the last set see no key.
            let lanes = |v: &[usize], si: usize| {
                let mut a = [0i32; 8];
                for (x, &l) in a.iter_mut().zip(&v[si * 8..]) {
                    *x = l as i32;
                }
                _mm256_loadu_si256(a.as_ptr() as *const __m256i)
            };
            let width = |si: usize| (nq - si * 8).min(8);

            // Pass 1: scores[t][j] = scale * <q_j, k_t>. Set `si` keeps them at `sp + si * 8 * n_keys`.
            let mut vmax = [neg_inf; ATTN_MAX_SETS];
            let mut t0 = 0;
            while t0 < n_keys {
                let t1 = (t0 + ATTN_KEY_BLOCK).min(n_keys);
                for si in 0..ns {
                    let (qs, ss) = (qp.add(si * 8 * hd), sp.add(si * 8 * n_keys));
                    let (l, st, m) = (lanes(lens, si), lanes(starts, si), &mut vmax[si]);
                    match width(si) {
                        1 => $score::<1, 8>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        2 => $score::<2, 4>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        3 => $score::<3, 3>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        4 => $score::<4, 2>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        5 => $score::<5, 2>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        6 => $score::<6, 2>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        7 => $score::<7, 1>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                        _ => $score::<8, 1>($($d,)* off0, stride, hd, t0, t1, qs, ss, vscale, l, st, m),
                    }
                }
                t0 = t1;
            }

            // Pass 2: p = exp(s - max) (exactly 0 for unseen keys), per-query sums.
            let mut inv = [[0.0f32; 8]; ATTN_MAX_SETS];
            for si in 0..ns {
                let ss = sp.add(si * 8 * n_keys);
                let mut vsum = _mm256_setzero_ps();
                for t in 0..n_keys {
                    let s = _mm256_loadu_ps(ss.add(t * 8));
                    let keep = _mm256_cmp_ps(s, neg_inf, _CMP_GT_OQ);
                    let p = _mm256_and_ps(exp256_ps(_mm256_sub_ps(s, vmax[si])), keep);
                    vsum = _mm256_add_ps(vsum, p);
                    _mm256_storeu_ps(ss.add(t * 8), p);
                }
                _mm256_storeu_ps(inv[si].as_mut_ptr(), _mm256_div_ps(_mm256_set1_ps(1.0), vsum));
            }

            // Pass 3: out_j = (sum_t p[t][j] * v_t) / sum_j. Running sums park in `out` between
            // key blocks.
            out[..nq * hd].fill(0.0);
            let mut t0 = 0;
            while t0 < n_keys {
                let t1 = (t0 + ATTN_KEY_BLOCK).min(n_keys);
                for si in 0..ns {
                    let (ss, os) = (sp.add(si * 8 * n_keys) as *const f32, op.add(si * 8 * hd));
                    match width(si) {
                        1 => $pv::<1, 8>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        2 => $pv::<2, 4>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        3 => $pv::<3, 3>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        4 => $pv::<4, 2>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        5 => $pv::<5, 2>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        6 => $pv::<6, 2>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        7 => $pv::<7, 1>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                        _ => $pv::<8, 1>($($d,)* off0, stride, hd, t0, t1, ss, os, 0),
                    }
                }
                t0 = t1;
            }
            for j in 0..nq {
                let o = op.add(j * hd);
                let iv = _mm256_set1_ps(inv[j / 8][j % 8]);
                for c in (0..hd).step_by(8) {
                    _mm256_storeu_ps(o.add(c), _mm256_mul_ps(_mm256_loadu_ps(o.add(c)), iv));
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
attn_kernels!(
    attn_score_f16, attn_pv_f16, attn_multi8_f16_avx2, "avx2,fma,f16c", (k: *const u16, v: *const u16), o,
    _mm256_cvtph_ps(_mm_loadu_si128(k.add(o) as *const __m128i)),
    _mm256_cvtph_ps(_mm_loadu_si128(v.add(o) as *const __m128i))
);

#[cfg(target_arch = "x86_64")]
attn_kernels!(
    attn_score_q8, attn_pv_q8, attn_multi8_q8_avx2, "avx2,fma",
    (k: *const i8, ks: *const f32, v: *const i8, vs: *const f32), o,
    _mm256_mul_ps(load8_i8_ps(k.add(o)), _mm256_broadcast_ss(&*ks.add(o / KV_Q8_GROUP))),
    _mm256_mul_ps(load8_i8_ps(v.add(o)), _mm256_broadcast_ss(&*vs.add(o / KV_Q8_GROUP)))
);

// ---------------------------------------------------------------------------------------------
// q8 KV cache: int8 values with one f32 scale per 32 values (like GGML q8_0, f32 scale)
// ---------------------------------------------------------------------------------------------

/// Values per q8 KV scale group.
pub const KV_Q8_GROUP: usize = 32;

/// Quantizes `src` (length multiple of 32) to int8 with one scale per 32 values
/// (`x ≈ q * scale`, `scale = max|x| / 127`).
#[inline]
pub fn quantize_kv_q8(src: &[f32], dst: &mut [i8], scales: &mut [f32]) {
    debug_assert!(src.len() % KV_Q8_GROUP == 0 && dst.len() == src.len());
    for (g, chunk) in src.chunks_exact(KV_Q8_GROUP).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales[g] = scale;
        for (d, &x) in dst[g * KV_Q8_GROUP..(g + 1) * KV_Q8_GROUP].iter_mut().zip(chunk) {
            *d = (x * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// `sum(q[i] * k[i] * scale[i / 32])`.
#[inline]
pub fn dot_f32_q8(q: &[f32], k: &[i8], scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && q.len() % KV_Q8_GROUP == 0 {
            return unsafe { dot_f32_q8_avx2(q, k, scales) };
        }
    }
    let mut total = 0.0f32;
    for (g, (qc, kc)) in q.chunks(KV_Q8_GROUP).zip(k.chunks(KV_Q8_GROUP)).enumerate() {
        let acc: f32 = qc.iter().zip(kc).map(|(&a, &b)| a * b as f32).sum();
        total += acc * scales[g];
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load8_i8_ps(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_q8_avx2(q: &[f32], k: &[i8], scales: &[f32]) -> f32 {
    let pq = q.as_ptr();
    let pk = k.as_ptr();
    let mut total = _mm256_setzero_ps();
    for g in 0..q.len() / KV_Q8_GROUP {
        let b = g * KV_Q8_GROUP;
        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(pq.add(b)), load8_i8_ps(pk.add(b)));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(b + 8)), load8_i8_ps(pk.add(b + 8)), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(b + 16)), load8_i8_ps(pk.add(b + 16)), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(b + 24)), load8_i8_ps(pk.add(b + 24)), acc);
        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(*scales.get_unchecked(g)), total);
    }
    hsum_ps_avx2(total)
}

/// `out[i] += weight * v[i] * scale[i / 32]`.
#[inline]
pub fn axpy_q8_to_f32(weight: f32, v: &[i8], scales: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && out.len() % KV_Q8_GROUP == 0 {
            unsafe { axpy_q8_to_f32_avx2(weight, v, scales, out) };
            return;
        }
    }
    for (g, (oc, vc)) in out.chunks_mut(KV_Q8_GROUP).zip(v.chunks(KV_Q8_GROUP)).enumerate() {
        let ws = weight * scales[g];
        for (o, &x) in oc.iter_mut().zip(vc) {
            *o += ws * x as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_q8_to_f32_avx2(weight: f32, v: &[i8], scales: &[f32], out: &mut [f32]) {
    let pv = v.as_ptr();
    let po = out.as_mut_ptr();
    for g in 0..out.len() / KV_Q8_GROUP {
        let ws = _mm256_set1_ps(weight * *scales.get_unchecked(g));
        let b = g * KV_Q8_GROUP;
        for c in (0..KV_Q8_GROUP).step_by(8) {
            let o = po.add(b + c);
            _mm256_storeu_ps(o, _mm256_fmadd_ps(ws, load8_i8_ps(pv.add(b + c)), _mm256_loadu_ps(o)));
        }
    }
}

/// [`attn_multi8_f16`] for a q8 KV cache: `k`/`v` int8, `ks`/`vs` one scale per 32 values of
/// the same flat layout (`off0` and `stride` must be multiples of 32).
#[allow(clippy::too_many_arguments)]
pub fn attn_multi8_q8(
    q8: &[f32],
    lens: &[usize],
    starts: &[usize],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    out8: &mut [f32],
) {
    let nq = lens.len();
    assert!(nq >= 1 && nq <= 8 * ATTN_MAX_SETS);
    let n_keys = *lens.iter().max().unwrap();
    assert!(n_keys >= 1 && lens.iter().all(|&l| l >= 1));
    assert!(q8.len() >= nq * hd && out8.len() >= nq * hd && hd % KV_Q8_GROUP == 0);
    assert!(off0 % KV_Q8_GROUP == 0 && stride % KV_Q8_GROUP == 0);
    assert!((off0 + (n_keys - 1) * stride + hd).div_ceil(KV_Q8_GROUP) <= ks.len().min(vs.len()));
    assert!(off0 + (n_keys - 1) * stride + hd <= k.len().min(v.len()));
    let n_scores = nq.next_multiple_of(8) * n_keys;
    if scores.len() < n_scores {
        scores.resize(n_scores, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                attn_multi8_q8_avx2(
                    k.as_ptr(), ks.as_ptr(), v.as_ptr(), vs.as_ptr(), q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8,
                )
            };
            return;
        }
    }
    for j in 0..nq {
        let q = &q8[j * hd..(j + 1) * hd];
        let len = lens[j];
        let start = starts[j];
        let mut m = f32::NEG_INFINITY;
        for t in 0..n_keys {
            let s = if t < len && t >= start {
                let o = off0 + t * stride;
                dot_f32_q8(q, &k[o..o + hd], &ks[o / KV_Q8_GROUP..]) * scale
            } else {
                f32::NEG_INFINITY
            };
            scores[t * nq + j] = s;
            m = m.max(s);
        }
        let mut sum = 0.0f32;
        for t in 0..n_keys {
            let p = if t < len && t >= start { (scores[t * nq + j] - m).exp() } else { 0.0 };
            scores[t * nq + j] = p;
            sum += p;
        }
        let o = &mut out8[j * hd..(j + 1) * hd];
        o.fill(0.0);
        for t in 0..len {
            let vo = off0 + t * stride;
            axpy_q8_to_f32(scores[t * nq + j], &v[vo..vo + hd], &vs[vo / KV_Q8_GROUP..], o);
        }
        let inv = 1.0 / sum;
        for oi in o.iter_mut() {
            *oi *= inv;
        }
    }
}

#[inline]
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_f16c() && n % 8 == 0 {
            unsafe { f32_slice_to_f16_avx2(src, dst) };
            return;
        }
    }
    for i in 0..n {
        dst[i] = f32_to_f16(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_slice_to_f16_avx2(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    for i in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(ps.add(i));
        let h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(pd.add(i) as *mut __m128i, h);
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Vectorized in-place SwiGLU activation: `g[i] = silu(g[i]) * u[i]` (`8`-wide AVX2 `exp256_ps`
/// with scalar fallback, max relative error ~2e-7).
#[inline]
/// `g[i] = gelu(g[i]) * u[i]` with the tanh form of GELU (as llama.cpp's `geglu`):
/// `0.5 * x * (1 + tanh(y))`, `y = sqrt(2/pi) * x * (1 + 0.044715 * x^2)`, computed as the equal
/// `x / (1 + exp(-2y))` (no cancellation for negative `x`).
/// Like [`silu_mul_inplace_f32`], every element gets the same bits at any length or position.
pub fn gelu_mul_inplace_f32(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    debug_assert_eq!(n, u.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe { gelu_mul_inplace_f32_avx2(g, u) };
            return;
        }
    }
    for i in 0..n {
        let x = g[i];
        let y = 0.797_884_6 * x * (1.0 + 0.044_715 * x * x);
        g[i] = (x * u[i]) / (1.0 + (-(y + y)).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu8(vg: __m256, vu: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let x2 = _mm256_mul_ps(vg, vg);
    let inner = _mm256_mul_ps(
        _mm256_mul_ps(_mm256_set1_ps(0.797_884_6), vg),
        _mm256_fmadd_ps(_mm256_set1_ps(0.044_715), x2, one),
    );
    let e = exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_add_ps(inner, inner)));
    _mm256_div_ps(_mm256_mul_ps(vg, vu), _mm256_add_ps(one, e))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_mul_inplace_f32_avx2(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    let gp = g.as_mut_ptr();
    let up = u.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(gp.add(i), gelu8(_mm256_loadu_ps(gp.add(i)), _mm256_loadu_ps(up.add(i))));
        i += 8;
    }
    if i < n {
        let rem = n - i;
        let (mut tg, mut tu) = ([0.0f32; 8], [0.0f32; 8]);
        std::ptr::copy_nonoverlapping(gp.add(i), tg.as_mut_ptr(), rem);
        std::ptr::copy_nonoverlapping(up.add(i), tu.as_mut_ptr(), rem);
        let r = gelu8(_mm256_loadu_ps(tg.as_ptr()), _mm256_loadu_ps(tu.as_ptr()));
        _mm256_storeu_ps(tg.as_mut_ptr(), r);
        std::ptr::copy_nonoverlapping(tg.as_ptr(), gp.add(i), rem);
    }
}

pub fn silu_mul_inplace_f32(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    debug_assert_eq!(n, u.len());
    #[cfg(target_arch = "x86_64")]
    {
        // Any length: the tail goes through the same 8-wide code (padded), so every element gets
        // the same bits whether it sits in a batch row or a 4-value decode group. Decode and
        // batched prefill / speculative verification then agree exactly.
        if has_avx2_fma() {
            unsafe { silu_mul_inplace_f32_avx2(g, u) };
            return;
        }
    }
    for i in 0..n {
        g[i] = silu(g[i]) * u[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_inplace_f32_avx2(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    let gp = g.as_mut_ptr();
    let up = u.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let vg = _mm256_loadu_ps(gp.add(i));
        let vu = _mm256_loadu_ps(up.add(i));
        let neg_g = _mm256_sub_ps(zero, vg);
        let denom = _mm256_add_ps(one, exp256_ps(neg_g));
        let res = _mm256_div_ps(_mm256_mul_ps(vg, vu), denom);
        _mm256_storeu_ps(gp.add(i), res);
        i += 8;
    }
    if i < n {
        let rem = n - i;
        let (mut tg, mut tu) = ([0.0f32; 8], [0.0f32; 8]);
        std::ptr::copy_nonoverlapping(gp.add(i), tg.as_mut_ptr(), rem);
        std::ptr::copy_nonoverlapping(up.add(i), tu.as_mut_ptr(), rem);
        let vg = _mm256_loadu_ps(tg.as_ptr());
        let vu = _mm256_loadu_ps(tu.as_ptr());
        let denom = _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, vg)));
        _mm256_storeu_ps(tg.as_mut_ptr(), _mm256_div_ps(_mm256_mul_ps(vg, vu), denom));
        std::ptr::copy_nonoverlapping(tg.as_ptr(), gp.add(i), rem);
    }
}

/// Vectorized in-place ReLU^2 gated multiply: `g[i] = max(0, g[i])^2 * u[i]`.
#[inline]
pub fn relu2_mul_inplace_f32(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    debug_assert_eq!(n, u.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n >= 8 {
            unsafe { relu2_mul_inplace_f32_avx2(g, u) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() && n >= 4 {
            unsafe { relu2_mul_inplace_f32_neon(g, u) };
            return;
        }
    }
    for i in 0..n {
        let v = g[i].max(0.0);
        g[i] = v * v * u[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn relu2_mul_inplace_f32_avx2(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    let gp = g.as_mut_ptr();
    let up = u.as_ptr();
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let vg = _mm256_max_ps(_mm256_loadu_ps(gp.add(i)), zero);
        let vu = _mm256_loadu_ps(up.add(i));
        _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(_mm256_mul_ps(vg, vg), vu));
        i += 8;
    }
    while i < n {
        let v = (*gp.add(i)).max(0.0);
        *gp.add(i) = v * v * *up.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)))
}

// ------------------------------------------------------------------------------------------
// Native Q6_K kernels (`Tile4x256Q6`): w = d * sc * (q - 32), q in 0..64.
// (q - 32) * x is computed as maddubs(q, x) - maddubs(32, x); the second term is shared by
// all 4 rows of a tile. |maddubs(q, x)| <= 63 * 128 * 2 and the difference stays within
// +-32 * 128 * 2, so the 16-bit lanes never saturate.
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
            for c in 0..8 {
                for half in 0..2 {
                    let mut s = 0i32;
                    for j in half * 16..half * 16 + 16 {
                        s += (tile.q(c, r, j) as i32 - 32) * a.qs[c * 32 + j] as i32;
                    }
                    isum += s * tile.sc[2 * c + half][r] as i32;
                }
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
            return unsafe { gemv_tile4_q6_neon(tiles, act) };
        }
    }
    gemv_tile4_q6_scalar(tiles, act)
}

/// Unpacks chunk `c` (32 weights) of row `r` to bytes `q in 0..64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_unpack_chunk(tile: &Tile4x256Q6, c: usize, r: usize) -> __m256i {
    let m4 = _mm256_set1_epi8(0x0F);
    let m3 = _mm256_set1_epi8(0x03);
    let lo_raw = _mm256_loadu_si256(tile.ql[c / 2][r].as_ptr() as *const __m256i);
    let lo = if c % 2 == 0 {
        _mm256_and_si256(lo_raw, m4)
    } else {
        _mm256_and_si256(_mm256_srli_epi16(lo_raw, 4), m4)
    };
    let hb = _mm256_loadu_si256(tile.qh[c / 4][r].as_ptr() as *const __m256i);
    let hi = _mm256_and_si256(_mm256_srl_epi16(hb, _mm_cvtsi32_si128((2 * (c % 4)) as i32)), m3);
    _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4))
}

/// i16 scale lanes for chunk `c`: low 128 bits = sub-block `2c`, high = `2c + 1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_scale_vec(tile: &Tile4x256Q6, c: usize, r: usize) -> __m256i {
    q6_scale_row(q6_scale_chunk(tile, c), r)
}

/// The 8 scales of chunk `c` (`[2c][rows 0..4] [2c + 1][rows 0..4]`) in every 64-bit lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_scale_chunk(tile: &Tile4x256Q6, c: usize) -> __m256i {
    _mm256_set1_epi64x((tile.sc.as_ptr().add(2 * c) as *const i64).read_unaligned())
}

/// Row `r` of [`q6_scale_chunk`] as i16 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_scale_row(sc: __m256i, r: usize) -> __m256i {
    let idx = _mm256_setr_epi64x(0x0080_0080_0080_0080, 0x0080_0080_0080_0080, 0x0480_0480_0480_0480, 0x0480_0480_0480_0480);
    let idx = _mm256_add_epi8(idx, _mm256_set1_epi16((r as i16) << 8));
    _mm256_srai_epi16::<8>(_mm256_shuffle_epi8(sc, idx))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q6_avx2(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    let c32 = _mm256_set1_epi8(32);
    let m0f = _mm256_set1_epi8(0x0F);
    let m30 = _mm256_set1_epi8(0x30);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
        }
        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];
        let mut iacc = [_mm256_setzero_si256(); 4];
        for g in 0..2 {
            let mut x = [_mm256_setzero_si256(); 4];
            let mut m = [_mm256_setzero_si256(); 4];
            let mut sc = [_mm256_setzero_si256(); 4];
            for k in 0..4 {
                x[k] = _mm256_loadu_si256(a.qs.as_ptr().add((4 * g + k) * 32) as *const __m256i);
                m[k] = _mm256_maddubs_epi16(c32, x[k]);
                sc[k] = q6_scale_chunk(tile, 4 * g + k);
            }
            for (r, acc) in iacc.iter_mut().enumerate() {
                let l0 = _mm256_loadu_si256(tile.ql[2 * g][r].as_ptr() as *const __m256i);
                let l1 = _mm256_loadu_si256(tile.ql[2 * g + 1][r].as_ptr() as *const __m256i);
                let hb = _mm256_loadu_si256(tile.qh[g][r].as_ptr() as *const __m256i);
                let f = |lo: __m256i, hi: __m256i| _mm256_or_si256(_mm256_and_si256(lo, m0f), _mm256_and_si256(hi, m30));
                let q = [
                    f(l0, _mm256_slli_epi16::<4>(hb)),
                    f(_mm256_srli_epi16::<4>(l0), _mm256_slli_epi16::<2>(hb)),
                    f(l1, hb),
                    f(_mm256_srli_epi16::<4>(l1), _mm256_srli_epi16::<2>(hb)),
                ];
                for k in 0..4 {
                    let p = _mm256_sub_epi16(_mm256_maddubs_epi16(q[k], x[k]), m[k]);
                    *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(p, q6_scale_row(sc[k], r)));
                }
            }
        }
        let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), acc_f32);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Batched multi-row-group Q6 GEMM (layout as [`gemm_tile4_q4_batch_multi`]:
/// `out_batch[j * B + bi]`). Each tile is unpacked once and reused for all tokens; per row
/// group and token the result is bit-identical to [`gemv_tile4_q6`].
#[inline]
pub fn gemm_tile4_q6_batch_multi(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let b_cnt = batch_acts.len();
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q6_batch_avx2(tiles, bpr, batch_acts, out_batch) };
            return;
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for (bi, act) in batch_acts.iter().enumerate() {
            out_batch[j * b_cnt + bi] = gemv_tile4_q6(rt, &act[..bpr]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q6_batch_avx2(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    batch_acts: &[&[Q8KBlock]],
    out_batch: &mut [[f32; 4]],
) {
    let b_cnt = batch_acts.len();
    let n_rg = tiles.len() / bpr;
    let c32 = _mm256_set1_epi8(32);
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    // Per-tile cache, index `chunk * 4 + row`.
    let mut q = [_mm256_setzero_si256(); 32];
    let mut sc = [_mm256_setzero_si256(); 32];

    for b in 0..bpr {
        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
            }
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            for c in 0..8 {
                for r in 0..4 {
                    q[c * 4 + r] = q6_unpack_chunk(tile, c, r);
                    sc[c * 4 + r] = q6_scale_vec(tile, c, r);
                }
            }
            let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

            for bi in 0..b_cnt {
                let a = &batch_acts[bi][b];
                if a.d == 0.0 {
                    continue;
                }
                let mut iacc = [_mm256_setzero_si256(); 4];
                for c in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                    let m = _mm256_maddubs_epi16(c32, x);
                    for (r, acc) in iacc.iter_mut().enumerate() {
                        let p = _mm256_sub_epi16(_mm256_maddubs_epi16(q[c * 4 + r], x), m);
                        *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(p, sc[c * 4 + r]));
                    }
                }
                let dot4_i32 = hsum4_epi32_avx2(iacc[0], iacc[1], iacc[2], iacc[3]);
                let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
                let o = out_rg[bi].as_mut_ptr();
                _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
            }
        }
    }
}

/// Block-major contiguous Q6 batched GEMM (`acts_flat[b * b_cnt + bi]`) with 2-token register unrolling.
#[inline]
pub fn gemm_tile4_q6_batch_flat(
    tiles: &[Tile4x256Q6],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            unsafe { gemm_tile4_q6_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q6_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8KBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q6(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q8k_bsums16_avx2(a: &Q8KBlock) -> __m256i {
    let ones_u8 = _mm256_set1_epi8(1);
    let qp = a.qs.as_ptr();
    let p0 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp as *const __m256i));
    let p1 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(32) as *const __m256i));
    let p2 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(64) as *const __m256i));
    let p3 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(96) as *const __m256i));
    let s01 = _mm_hadd_epi16(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
    let s23 = _mm_hadd_epi16(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
    let s45 = _mm_hadd_epi16(_mm256_castsi256_si128(p2), _mm256_extracti128_si256(p2, 1));
    let s67 = _mm_hadd_epi16(_mm256_castsi256_si128(p3), _mm256_extracti128_si256(p3, 1));
    let lo_half = _mm_hadd_epi16(_mm_hadd_epi16(s01, s23), _mm_hadd_epi16(s45, s67));

    let p4 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(128) as *const __m256i));
    let p5 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(160) as *const __m256i));
    let p6 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(192) as *const __m256i));
    let p7 = _mm256_maddubs_epi16(ones_u8, _mm256_loadu_si256(qp.add(224) as *const __m256i));
    let s89 = _mm_hadd_epi16(_mm256_castsi256_si128(p4), _mm256_extracti128_si256(p4, 1));
    let sab = _mm_hadd_epi16(_mm256_castsi256_si128(p5), _mm256_extracti128_si256(p5, 1));
    let scd = _mm_hadd_epi16(_mm256_castsi256_si128(p6), _mm256_extracti128_si256(p6, 1));
    let sef = _mm_hadd_epi16(_mm256_castsi256_si128(p7), _mm256_extracti128_si256(p7, 1));
    let hi_half = _mm_hadd_epi16(_mm_hadd_epi16(s89, sab), _mm_hadd_epi16(scd, sef));

    _mm256_set_m128i(hi_half, lo_half)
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
    let n_rg = tiles.len() / bpr;
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    let mut q = [_mm256_setzero_si256(); 32];
    let mut sc = [_mm256_setzero_si256(); 32];
    let mut sc_row = [_mm256_setzero_si256(); 4];
    let mut bsums16_stack = [_mm256_setzero_si256(); 128];
    let mut bsums16_heap: Vec<__m256i> = if b_cnt > 128 {
        vec![_mm256_setzero_si256(); b_cnt]
    } else {
        Vec::new()
    };

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        let bsums16: &mut [__m256i] = if b_cnt <= 128 {
            &mut bsums16_stack[..b_cnt]
        } else {
            &mut bsums16_heap[..b_cnt]
        };
        for bi in 0..b_cnt {
            bsums16[bi] = if act_blk[bi].d != 0.0 {
                q8k_bsums16_avx2(&act_blk[bi])
            } else {
                _mm256_setzero_si256()
            };
        }

        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(768), _MM_HINT_T0);
            }
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            for c in 0..8 {
                for r in 0..4 {
                    q[c * 4 + r] = q6_unpack_chunk(tile, c, r);
                    sc[c * 4 + r] = q6_scale_vec(tile, c, r);
                }
            }
            for r in 0..4 {
                let mut sr = [0i8; 16];
                for k in 0..16 {
                    sr[k] = tile.sc[k][r];
                }
                sc_row[r] = _mm256_cvtepi8_epi16(_mm_loadu_si128(sr.as_ptr() as *const __m128i));
            }
            let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

            let mut bi = 0usize;
            while bi + 4 <= b_cnt {
                let a0 = &act_blk[bi];
                let a1 = &act_blk[bi + 1];
                let a2 = &act_blk[bi + 2];
                let a3 = &act_blk[bi + 3];
                if a0.d != 0.0 && a1.d != 0.0 && a2.d != 0.0 && a3.d != 0.0 {
                    let p0 = a0.qs.as_ptr();
                    let p1 = a1.qs.as_ptr();
                    let p2 = a2.qs.as_ptr();
                    let p3 = a3.qs.as_ptr();
                    let bs0 = bsums16[bi];
                    let bs1 = bsums16[bi + 1];
                    let bs2 = bsums16[bi + 2];
                    let bs3 = bsums16[bi + 3];

                    // Pass 1: Rows 0 & 1 across 4 tokens (bias factored out via precomputed `bsums16`)
                    let (mut r00, mut r01, mut r02, mut r03) = (
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                    );
                    let (mut r10, mut r11, mut r12, mut r13) = (
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                    );
                    for c in 0..8 {
                        let off = c * 32;
                        let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                        let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                        let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                        let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);

                        let q0 = q[c * 4];
                        let s0 = sc[c * 4];
                        r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), s0));
                        r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x1), s0));
                        r02 = _mm256_add_epi32(r02, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x2), s0));
                        r03 = _mm256_add_epi32(r03, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x3), s0));

                        let q1 = q[c * 4 + 1];
                        let s1 = sc[c * 4 + 1];
                        r10 = _mm256_add_epi32(r10, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x0), s1));
                        r11 = _mm256_add_epi32(r11, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), s1));
                        r12 = _mm256_add_epi32(r12, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x2), s1));
                        r13 = _mm256_add_epi32(r13, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x3), s1));
                    }
                    let sr0 = sc_row[0];
                    let sr1 = sc_row[1];
                    let p01_0 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r00, _mm256_slli_epi32(_mm256_madd_epi16(sr0, bs0), 5)),
                        _mm256_sub_epi32(r10, _mm256_slli_epi32(_mm256_madd_epi16(sr1, bs0), 5)),
                    );
                    let p01_1 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r01, _mm256_slli_epi32(_mm256_madd_epi16(sr0, bs1), 5)),
                        _mm256_sub_epi32(r11, _mm256_slli_epi32(_mm256_madd_epi16(sr1, bs1), 5)),
                    );
                    let p01_2 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r02, _mm256_slli_epi32(_mm256_madd_epi16(sr0, bs2), 5)),
                        _mm256_sub_epi32(r12, _mm256_slli_epi32(_mm256_madd_epi16(sr1, bs2), 5)),
                    );
                    let p01_3 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r03, _mm256_slli_epi32(_mm256_madd_epi16(sr0, bs3), 5)),
                        _mm256_sub_epi32(r13, _mm256_slli_epi32(_mm256_madd_epi16(sr1, bs3), 5)),
                    );

                    // Pass 2: Rows 2 & 3 across same 4 tokens
                    let (mut r20, mut r21, mut r22, mut r23) = (
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                    );
                    let (mut r30, mut r31, mut r32, mut r33) = (
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                        _mm256_setzero_si256(),
                    );
                    for c in 0..8 {
                        let off = c * 32;
                        let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                        let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                        let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                        let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);

                        let q2 = q[c * 4 + 2];
                        let s2 = sc[c * 4 + 2];
                        r20 = _mm256_add_epi32(r20, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x0), s2));
                        r21 = _mm256_add_epi32(r21, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x1), s2));
                        r22 = _mm256_add_epi32(r22, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), s2));
                        r23 = _mm256_add_epi32(r23, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x3), s2));

                        let q3 = q[c * 4 + 3];
                        let s3 = sc[c * 4 + 3];
                        r30 = _mm256_add_epi32(r30, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x0), s3));
                        r31 = _mm256_add_epi32(r31, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x1), s3));
                        r32 = _mm256_add_epi32(r32, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x2), s3));
                        r33 = _mm256_add_epi32(r33, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), s3));
                    }
                    let sr2 = sc_row[2];
                    let sr3 = sc_row[3];
                    let p23_0 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r20, _mm256_slli_epi32(_mm256_madd_epi16(sr2, bs0), 5)),
                        _mm256_sub_epi32(r30, _mm256_slli_epi32(_mm256_madd_epi16(sr3, bs0), 5)),
                    );
                    let p23_1 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r21, _mm256_slli_epi32(_mm256_madd_epi16(sr2, bs1), 5)),
                        _mm256_sub_epi32(r31, _mm256_slli_epi32(_mm256_madd_epi16(sr3, bs1), 5)),
                    );
                    let p23_2 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r22, _mm256_slli_epi32(_mm256_madd_epi16(sr2, bs2), 5)),
                        _mm256_sub_epi32(r32, _mm256_slli_epi32(_mm256_madd_epi16(sr3, bs2), 5)),
                    );
                    let p23_3 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(r23, _mm256_slli_epi32(_mm256_madd_epi16(sr2, bs3), 5)),
                        _mm256_sub_epi32(r33, _mm256_slli_epi32(_mm256_madd_epi16(sr3, bs3), 5)),
                    );

                    macro_rules! store_q6_tok {
                        ($p01:ident, $p23:ident, $a:ident, $slot:expr) => {{
                            let dot4 = _mm_add_epi32(
                                _mm_unpacklo_epi64($p01, $p23),
                                _mm_unpackhi_epi64($p01, $p23),
                            );
                            let o = out_rg[$slot].as_mut_ptr();
                            _mm_storeu_ps(
                                o,
                                _mm_fmadd_ps(
                                    _mm_mul_ps(d_tile, _mm_set1_ps($a.d)),
                                    _mm_cvtepi32_ps(dot4),
                                    _mm_loadu_ps(o),
                                ),
                            );
                        }};
                    }
                    store_q6_tok!(p01_0, p23_0, a0, bi);
                    store_q6_tok!(p01_1, p23_1, a1, bi + 1);
                    store_q6_tok!(p01_2, p23_2, a2, bi + 2);
                    store_q6_tok!(p01_3, p23_3, a3, bi + 3);
                    bi += 4;
                    continue;
                }
                for t_idx in bi..bi + 4 {
                    let a = &act_blk[t_idx];
                    if a.d == 0.0 {
                        continue;
                    }
                    let bs = bsums16[t_idx];
                    let mut iacc = [_mm256_setzero_si256(); 4];
                    for c in 0..8 {
                        let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                        for (r, acc) in iacc.iter_mut().enumerate() {
                            *acc = _mm256_add_epi32(
                                *acc,
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q[c * 4 + r], x), sc[c * 4 + r]),
                            );
                        }
                    }
                    let u01 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(iacc[0], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[0], bs), 5)),
                        _mm256_sub_epi32(iacc[1], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[1], bs), 5)),
                    );
                    let u23 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(iacc[2], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[2], bs), 5)),
                        _mm256_sub_epi32(iacc[3], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[3], bs), 5)),
                    );
                    let dot4_i32 = _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23));
                    let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
                    let o = out_rg[t_idx].as_mut_ptr();
                    _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
                }
                bi += 4;
            }
            while bi < b_cnt {
                let a = &act_blk[bi];
                if a.d != 0.0 {
                    let bs = bsums16[bi];
                    let mut iacc = [_mm256_setzero_si256(); 4];
                    for c in 0..8 {
                        let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                        for (r, acc) in iacc.iter_mut().enumerate() {
                            *acc = _mm256_add_epi32(
                                *acc,
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q[c * 4 + r], x), sc[c * 4 + r]),
                            );
                        }
                    }
                    let u01 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(iacc[0], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[0], bs), 5)),
                        _mm256_sub_epi32(iacc[1], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[1], bs), 5)),
                    );
                    let u23 = hsum2_epi32_pairs(
                        _mm256_sub_epi32(iacc[2], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[2], bs), 5)),
                        _mm256_sub_epi32(iacc[3], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[3], bs), 5)),
                    );
                    let dot4_i32 = _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23));
                    let d_vec = _mm_mul_ps(d_tile, _mm_set1_ps(a.d));
                    let o = out_rg[bi].as_mut_ptr();
                    _mm_storeu_ps(o, _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), _mm_loadu_ps(o)));
                }
                bi += 1;
            }
        }
    }
}


// ------------------------------------------------------------------------------------------
// Native Q4_0 tiles (`Tile4x256Q4_0`) + 32-element Q8_0 activations (`Q8_0SuperBlock`).
// Matches llama.cpp `ggml_vec_dot_q4_0_q8_0` mathematically: 8 independent activation scales
// per 256 elements + exact original GGUF FP16 weight scales with zero scale requantization.
// ------------------------------------------------------------------------------------------

#[inline]
pub fn q8k_to_q8_0(a: &Q8KBlock) -> Q8_0SuperBlock {
    Q8_0SuperBlock {
        qs: a.qs,
        d: [a.d; 8],
        bsums: [
            a.bsums[0] as i32,
            a.bsums[1] as i32,
            a.bsums[2] as i32,
            a.bsums[3] as i32,
            a.bsums[4] as i32,
            a.bsums[5] as i32,
            a.bsums[6] as i32,
            a.bsums[7] as i32,
        ],
    }
}

/// Quantizes `src` into 32-element `Q8_0` blocks packed 8-per-`Q8_0SuperBlock`.
/// Supports non-256-multiple lengths by zero-padding the trailing block cleanly.
#[inline]
pub fn quantize_f32_to_q8_0(src: &[f32], dst: &mut [Q8_0SuperBlock]) {
    let full = src.len() / 256;
    let rem = src.len() - full * 256;
    let need = full + usize::from(rem > 0);
    assert!(dst.len() >= need, "Q8_0SuperBlock dst too small: {} < {}", dst.len(), need);

    if full > 0 {
        let src_full = &src[..full * 256];
        let dst_full = &mut dst[..full];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                unsafe { quantize_f32_to_q8_0_avx2(src_full, dst_full) };
            } else {
                quantize_f32_to_q8_0_scalar(src_full, dst_full);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            #[cfg(target_arch = "aarch64")]
            {
                if has_neon() {
                    unsafe { quantize_f32_to_q8_0_neon(src_full, dst_full) };
                } else {
                    quantize_f32_to_q8_0_scalar(src_full, dst_full);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            quantize_f32_to_q8_0_scalar(src_full, dst_full);
        }
    }
    if rem > 0 {
        let mut tail = [0.0f32; 256];
        tail[..rem].copy_from_slice(&src[full * 256..]);
        let dst_tail = &mut dst[full..full + 1];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                unsafe { quantize_f32_to_q8_0_avx2(&tail, dst_tail) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                unsafe { quantize_f32_to_q8_0_neon(&tail, dst_tail) };
                return;
            }
        }
        quantize_f32_to_q8_0_scalar(&tail, dst_tail);
    }
}

pub fn quantize_f32_to_q8_0_scalar(src: &[f32], dst: &mut [Q8_0SuperBlock]) {
    let mut tail = [0.0f32; 256];
    for (bi, blk) in dst.iter_mut().enumerate() {
        let start = bi * 256;
        if start >= src.len() {
            *blk = Q8_0SuperBlock::default();
            continue;
        }
        let chunk: &[f32] = if start + 256 <= src.len() {
            &src[start..start + 256]
        } else {
            let rem = src.len() - start;
            tail[..rem].copy_from_slice(&src[start..]);
            tail[rem..].fill(0.0);
            &tail
        };
        for s in 0..8 {
            let sub = &chunk[s * 32..s * 32 + 32];
            let mut amax = 0.0f32;
            for &v in sub {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                blk.d[s] = 0.0;
                blk.bsums[s] = 0;
                blk.qs[s * 32..s * 32 + 32].fill(0);
                continue;
            }
            blk.d[s] = amax / 127.0;
            let inv = 127.0 / amax;
            let mut bsum = 0i32;
            for j in 0..32 {
                let q = (sub[j] * inv).round().clamp(-127.0, 127.0) as i8;
                blk.qs[s * 32 + j] = q;
                bsum += q as i32;
            }
            blk.bsums[s] = bsum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_f32_to_q8_0_avx2(src: &[f32], dst: &mut [Q8_0SuperBlock]) {
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let ones16 = _mm256_set1_epi16(1);
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);
    let zero_i = _mm256_setzero_si256();

    for (bi, blk) in dst.iter_mut().enumerate() {
        let ptr = src.as_ptr().add(bi * 256);
        let q_ptr = blk.qs.as_mut_ptr();
        for s in 0..8 {
            let base = ptr.add(s * 32);
            let x0 = _mm256_loadu_ps(base);
            let x1 = _mm256_loadu_ps(base.add(8));
            let x2 = _mm256_loadu_ps(base.add(16));
            let x3 = _mm256_loadu_ps(base.add(24));

            let m01 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
            let m23 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
            let vmax = _mm256_max_ps(m01, m23);
            let hi = _mm256_extractf128_ps(vmax, 1);
            let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
            let m64 = _mm_max_ps(m128, _mm_movehdup_ps(m128));
            let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_movehl_ps(m64, m64)));

            if amax == 0.0 {
                blk.d[s] = 0.0;
                blk.bsums[s] = 0;
                _mm256_storeu_si256(q_ptr.add(s * 32) as *mut __m256i, zero_i);
                continue;
            }

            blk.d[s] = amax / 127.0;
            let v_inv = _mm256_set1_ps(127.0 / amax);
            let f0 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(x0, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            let f1 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(x1, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            let f2 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(x2, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            let f3 = _mm256_min_ps(max_v, _mm256_max_ps(min_v, _mm256_round_ps(_mm256_mul_ps(x3, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));

            let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
            let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(f2), _mm256_cvtps_epi32(f3)), 0xD8);
            let b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256(q_ptr.add(s * 32) as *mut __m256i, b03);

            let sum32 = _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones16);
            let sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            let h1 = _mm_hadd_epi32(sum128, sum128);
            blk.bsums[s] = _mm_cvtsi128_si32(_mm_hadd_epi32(h1, h1));
        }
    }
}

/// Scalar reference for [`gemv_tile4_q4_0`].
pub fn gemv_tile4_q4_0_scalar(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            let da0 = a.d[s0];
            let da1 = a.d[s1];
            if da0 != 0.0 {
                let b0 = a.bsums[s0] * 8;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += (tile.qs[pair][r][j] & 0x0F) as i32 * (a.qs[s0 * 32 + j] as i32);
                    }
                    let dw = f16_to_f32(tile.d_f16[s0][r]);
                    sum[r] += (dw * da0) * ((dot - b0) as f32);
                }
            }
            if da1 != 0.0 {
                let b1 = a.bsums[s1] * 8;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += (tile.qs[pair][r][j] >> 4) as i32 * (a.qs[s1 * 32 + j] as i32);
                    }
                    let dw = f16_to_f32(tile.d_f16[s1][r]);
                    sum[r] += (dw * da1) * ((dot - b1) as f32);
                }
            }
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8_0` over native `Tile4x256Q4_0`.
#[inline(always)]
pub fn gemv_tile4_q4_0(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q4_0_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q4_0_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { gemv_tile4_q4_0_neon(tiles, act) };
    }
    gemv_tile4_q4_0_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q4_0_avx2(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
        }
        let tile = &tiles[b];
        let a = &act[b];

        let mut v = [_mm_setzero_ps(); 8];
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            let da0 = a.d[s0];
            let da1 = a.d[s1];
            if da0 == 0.0 && da1 == 0.0 {
                continue;
            }
            let raw0 = _mm256_loadu_si256(tile.qs[pair][0].as_ptr() as *const __m256i);
            let raw1 = _mm256_loadu_si256(tile.qs[pair][1].as_ptr() as *const __m256i);
            let raw2 = _mm256_loadu_si256(tile.qs[pair][2].as_ptr() as *const __m256i);
            let raw3 = _mm256_loadu_si256(tile.qs[pair][3].as_ptr() as *const __m256i);

            if da0 != 0.0 {
                let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw0, mask_0f), x0), ones16);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw1, mask_0f), x0), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw2, mask_0f), x0), ones16);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw3, mask_0f), x0), ones16);
                let dot4 = _mm_sub_epi32(hsum4_epi32_avx2(p0, p1, p2, p3), _mm_set1_epi32(a.bsums[s0] << 3));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s0].as_ptr() as *const __m128i));
                v[s0] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da0)), _mm_cvtepi32_ps(dot4));
            }
            if da1 != 0.0 {
                let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_0f), x1), ones16);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_0f), x1), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask_0f), x1), ones16);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask_0f), x1), ones16);
                let dot4 = _mm_sub_epi32(hsum4_epi32_avx2(p0, p1, p2, p3), _mm_set1_epi32(a.bsums[s1] << 3));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s1].as_ptr() as *const __m128i));
                v[s1] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da1)), _mm_cvtepi32_ps(dot4));
            }
        }
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major contiguous batched GEMM over native `Tile4x256Q4_0` and `Q8_0SuperBlock`.
/// Matches [`gemv_tile4_q4_0`] up to FP32 sub-block summation order.
#[inline]
pub fn gemm_tile4_q4_0_batch_flat(
    tiles: &[Tile4x256Q4_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q4_0_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8_0SuperBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q4_0(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_ps_avx2(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> __m128 {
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
unsafe fn tree8_ps(v: &[__m128; 8]) -> __m128 {
    _mm_add_ps(
        _mm_add_ps(_mm_add_ps(v[0], v[4]), _mm_add_ps(v[2], v[6])),
        _mm_add_ps(_mm_add_ps(v[1], v[5]), _mm_add_ps(v[3], v[7])),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum1_ps_avx2(v: __m256) -> f32 {
    // Same order as one lane of `hsum4_ps_avx2`: (a0 + a2) + (a1 + a3), so a token in the tail
    // gets the bits it would get inside a 4-token group (and the bits of the GEMV kernels).
    let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(a, _mm_movehl_ps(a, a));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// Register-blocked transposed `2-row x 4-token` AVX2 GEMM for native `Tile4x256Q4_0`.
/// Transposes both weight nibbles and `Q8_0SuperBlock` activations across 8 sub-blocks so all 8
/// sub-block dots accumulate in 16-bit (`max |lane| = 30720 < 32767`, no overflow) and then
/// scale all 8 sub-blocks simultaneously in a single 256-bit FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q4_0_batch_flat_avx2(
    tiles: &[Tile4x256Q4_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    let mut wt = [_mm256_setzero_si256(); 32];
    let mut dw_row = [_mm256_setzero_ps(); 4];
    let mut act_t_stack = [[_mm256_setzero_si256(); 8]; 64];
    let mut act_t_heap: Vec<[__m256i; 8]> = if b_cnt > 64 {
        vec![[_mm256_setzero_si256(); 8]; b_cnt]
    } else {
        Vec::new()
    };

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        let act_t: &mut [[__m256i; 8]] = if b_cnt <= 64 {
            &mut act_t_stack[..b_cnt]
        } else {
            &mut act_t_heap[..b_cnt]
        };
        for bi in 0..b_cnt {
            let qp = act_blk[bi].qs.as_ptr();
            let mut sb = [_mm256_setzero_si256(); 8];
            for s in 0..8 {
                sb[s] = _mm256_loadu_si256(qp.add(s * 32) as *const __m256i);
            }
            act_t[bi] = transpose8x8_epi32(sb);
        }

        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            }
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];

            for r in 0..4 {
                let mut sb = [_mm256_setzero_si256(); 8];
                let mut d_arr = [0u16; 8];
                for pair in 0..4 {
                    let s0 = 2 * pair;
                    let s1 = s0 + 1;
                    d_arr[s0] = tile.d_f16[s0][r];
                    d_arr[s1] = tile.d_f16[s1][r];
                    let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                    sb[s0] = _mm256_and_si256(raw, mask_0f);
                    sb[s1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                }
                dw_row[r] = _mm256_cvtph_ps(_mm_loadu_si128(d_arr.as_ptr() as *const __m128i));
                let t = transpose8x8_epi32(sb);
                wt[r * 8..r * 8 + 8].copy_from_slice(&t);
            }

            let wt_ptr = wt.as_ptr();
            let mut bi = 0usize;
            while bi + 4 <= b_cnt {
                let a0 = &act_blk[bi];
                let a1 = &act_blk[bi + 1];
                let a2 = &act_blk[bi + 2];
                let a3 = &act_blk[bi + 3];
                let t0 = act_t[bi].as_ptr();
                let t1 = act_t[bi + 1].as_ptr();
                let t2 = act_t[bi + 2].as_ptr();
                let t3 = act_t[bi + 3].as_ptr();

                let da0 = _mm256_loadu_ps(a0.d.as_ptr());
                let da1 = _mm256_loadu_ps(a1.d.as_ptr());
                let da2 = _mm256_loadu_ps(a2.d.as_ptr());
                let da3 = _mm256_loadu_ps(a3.d.as_ptr());
                let b8_0 = _mm256_slli_epi32(_mm256_loadu_si256(a0.bsums.as_ptr() as *const __m256i), 3);
                let b8_1 = _mm256_slli_epi32(_mm256_loadu_si256(a1.bsums.as_ptr() as *const __m256i), 3);
                let b8_2 = _mm256_slli_epi32(_mm256_loadu_si256(a2.bsums.as_ptr() as *const __m256i), 3);
                let b8_3 = _mm256_slli_epi32(_mm256_loadu_si256(a3.bsums.as_ptr() as *const __m256i), 3);

                // Pass 1: Rows 0 & 1 across 4 tokens (14 YMM live, zero spills)
                let (mut s00, mut s01, mut s02, mut s03);
                let (mut s10, mut s11, mut s12, mut s13);
                {
                    let x0 = *t0;
                    let x1 = *t1;
                    let x2 = *t2;
                    let x3 = *t3;
                    let w0 = *wt_ptr;
                    let w1 = *wt_ptr.add(8);
                    s00 = _mm256_maddubs_epi16(w0, x0);
                    s01 = _mm256_maddubs_epi16(w0, x1);
                    s02 = _mm256_maddubs_epi16(w0, x2);
                    s03 = _mm256_maddubs_epi16(w0, x3);
                    s10 = _mm256_maddubs_epi16(w1, x0);
                    s11 = _mm256_maddubs_epi16(w1, x1);
                    s12 = _mm256_maddubs_epi16(w1, x2);
                    s13 = _mm256_maddubs_epi16(w1, x3);
                }
                for k in 1..8 {
                    let x0 = *t0.add(k);
                    let x1 = *t1.add(k);
                    let x2 = *t2.add(k);
                    let x3 = *t3.add(k);
                    let w0 = *wt_ptr.add(k);
                    let w1 = *wt_ptr.add(8 + k);
                    s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, x0));
                    s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, x1));
                    s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, x2));
                    s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, x3));
                    s10 = _mm256_add_epi16(s10, _mm256_maddubs_epi16(w1, x0));
                    s11 = _mm256_add_epi16(s11, _mm256_maddubs_epi16(w1, x1));
                    s12 = _mm256_add_epi16(s12, _mm256_maddubs_epi16(w1, x2));
                    s13 = _mm256_add_epi16(s13, _mm256_maddubs_epi16(w1, x3));
                }
                let dw0 = dw_row[0];
                let dw1 = dw_row[1];
                let r0_t0123 = hsum4_ps_avx2(
                    _mm256_mul_ps(_mm256_mul_ps(dw0, da0), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s00, ones16), b8_0))),
                    _mm256_mul_ps(_mm256_mul_ps(dw0, da1), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s01, ones16), b8_1))),
                    _mm256_mul_ps(_mm256_mul_ps(dw0, da2), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s02, ones16), b8_2))),
                    _mm256_mul_ps(_mm256_mul_ps(dw0, da3), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s03, ones16), b8_3))),
                );
                let r1_t0123 = hsum4_ps_avx2(
                    _mm256_mul_ps(_mm256_mul_ps(dw1, da0), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s10, ones16), b8_0))),
                    _mm256_mul_ps(_mm256_mul_ps(dw1, da1), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s11, ones16), b8_1))),
                    _mm256_mul_ps(_mm256_mul_ps(dw1, da2), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s12, ones16), b8_2))),
                    _mm256_mul_ps(_mm256_mul_ps(dw1, da3), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s13, ones16), b8_3))),
                );

                // Pass 2: Rows 2 & 3 across 4 tokens
                let (mut s20, mut s21, mut s22, mut s23);
                let (mut s30, mut s31, mut s32, mut s33);
                {
                    let x0 = *t0;
                    let x1 = *t1;
                    let x2 = *t2;
                    let x3 = *t3;
                    let w2 = *wt_ptr.add(16);
                    let w3 = *wt_ptr.add(24);
                    s20 = _mm256_maddubs_epi16(w2, x0);
                    s21 = _mm256_maddubs_epi16(w2, x1);
                    s22 = _mm256_maddubs_epi16(w2, x2);
                    s23 = _mm256_maddubs_epi16(w2, x3);
                    s30 = _mm256_maddubs_epi16(w3, x0);
                    s31 = _mm256_maddubs_epi16(w3, x1);
                    s32 = _mm256_maddubs_epi16(w3, x2);
                    s33 = _mm256_maddubs_epi16(w3, x3);
                }
                for k in 1..8 {
                    let x0 = *t0.add(k);
                    let x1 = *t1.add(k);
                    let x2 = *t2.add(k);
                    let x3 = *t3.add(k);
                    let w2 = *wt_ptr.add(16 + k);
                    let w3 = *wt_ptr.add(24 + k);
                    s20 = _mm256_add_epi16(s20, _mm256_maddubs_epi16(w2, x0));
                    s21 = _mm256_add_epi16(s21, _mm256_maddubs_epi16(w2, x1));
                    s22 = _mm256_add_epi16(s22, _mm256_maddubs_epi16(w2, x2));
                    s23 = _mm256_add_epi16(s23, _mm256_maddubs_epi16(w2, x3));
                    s30 = _mm256_add_epi16(s30, _mm256_maddubs_epi16(w3, x0));
                    s31 = _mm256_add_epi16(s31, _mm256_maddubs_epi16(w3, x1));
                    s32 = _mm256_add_epi16(s32, _mm256_maddubs_epi16(w3, x2));
                    s33 = _mm256_add_epi16(s33, _mm256_maddubs_epi16(w3, x3));
                }
                let dw2 = dw_row[2];
                let dw3 = dw_row[3];
                let r2_t0123 = hsum4_ps_avx2(
                    _mm256_mul_ps(_mm256_mul_ps(dw2, da0), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s20, ones16), b8_0))),
                    _mm256_mul_ps(_mm256_mul_ps(dw2, da1), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s21, ones16), b8_1))),
                    _mm256_mul_ps(_mm256_mul_ps(dw2, da2), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s22, ones16), b8_2))),
                    _mm256_mul_ps(_mm256_mul_ps(dw2, da3), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s23, ones16), b8_3))),
                );
                let r3_t0123 = hsum4_ps_avx2(
                    _mm256_mul_ps(_mm256_mul_ps(dw3, da0), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s30, ones16), b8_0))),
                    _mm256_mul_ps(_mm256_mul_ps(dw3, da1), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s31, ones16), b8_1))),
                    _mm256_mul_ps(_mm256_mul_ps(dw3, da2), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s32, ones16), b8_2))),
                    _mm256_mul_ps(_mm256_mul_ps(dw3, da3), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s33, ones16), b8_3))),
                );

                // 4x4 transpose [r0..r3][t0..t3] -> [t0..t3][r0..r3] and accumulate
                let u0 = _mm_unpacklo_ps(r0_t0123, r1_t0123);
                let u1 = _mm_unpackhi_ps(r0_t0123, r1_t0123);
                let u2 = _mm_unpacklo_ps(r2_t0123, r3_t0123);
                let u3 = _mm_unpackhi_ps(r2_t0123, r3_t0123);
                let out0 = _mm_add_ps(_mm_loadu_ps(out_rg[bi].as_ptr()), _mm_movelh_ps(u0, u2));
                let out1 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 1].as_ptr()), _mm_movehl_ps(u2, u0));
                let out2 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 2].as_ptr()), _mm_movelh_ps(u1, u3));
                let out3 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 3].as_ptr()), _mm_movehl_ps(u3, u1));
                _mm_storeu_ps(out_rg[bi].as_mut_ptr(), out0);
                _mm_storeu_ps(out_rg[bi + 1].as_mut_ptr(), out1);
                _mm_storeu_ps(out_rg[bi + 2].as_mut_ptr(), out2);
                _mm_storeu_ps(out_rg[bi + 3].as_mut_ptr(), out3);
                bi += 4;
            }
            while bi < b_cnt {
                let a = &act_blk[bi];
                let tp = act_t[bi].as_ptr();
                let da = _mm256_loadu_ps(a.d.as_ptr());
                let b8 = _mm256_slli_epi32(_mm256_loadu_si256(a.bsums.as_ptr() as *const __m256i), 3);
                for r in 0..4 {
                    let wp = wt_ptr.add(r * 8);
                    let mut s16 = _mm256_maddubs_epi16(*wp, *tp);
                    for k in 1..8 {
                        s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(*wp.add(k), *tp.add(k)));
                    }
                    let v = _mm256_mul_ps(
                        _mm256_mul_ps(dw_row[r], da),
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(s16, ones16), b8)),
                    );
                    out_rg[bi][r] += hsum1_ps_avx2(v);
                }
                bi += 1;
            }
        }
    }
}

/// Scalar reference for [`gemv_tile4_q4_1`]: exact `Q4_1 x Q8_0` dot product.
pub fn gemv_tile4_q4_1_scalar(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            let da0 = a.d[s0];
            let da1 = a.d[s1];
            if da0 != 0.0 {
                let bs0 = a.bsums[s0] as f32;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += (tile.qs[pair][r][j] & 0x0F) as i32 * (a.qs[s0 * 32 + j] as i32);
                    }
                    let dw = f16_to_f32(tile.d_f16[s0][r]);
                    let mw = f16_to_f32(tile.m_f16[s0][r]);
                    sum[r] += (dw * da0) * (dot as f32) + (mw * da0) * bs0;
                }
            }
            if da1 != 0.0 {
                let bs1 = a.bsums[s1] as f32;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += (tile.qs[pair][r][j] >> 4) as i32 * (a.qs[s1 * 32 + j] as i32);
                    }
                    let dw = f16_to_f32(tile.d_f16[s1][r]);
                    let mw = f16_to_f32(tile.m_f16[s1][r]);
                    sum[r] += (dw * da1) * (dot as f32) + (mw * da1) * bs1;
                }
            }
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8_0` over native `Tile4x256Q4_1`.
#[inline(always)]
pub fn gemv_tile4_q4_1(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q4_1_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q4_1_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { gemv_tile4_q4_1_neon(tiles, act) };
    }
    gemv_tile4_q4_1_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q4_1_avx2(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
        }
        let tile = &tiles[b];
        let a = &act[b];

        let mut v = [_mm_setzero_ps(); 8];
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            let da0 = a.d[s0];
            let da1 = a.d[s1];
            if da0 == 0.0 && da1 == 0.0 {
                continue;
            }
            let raw0 = _mm256_loadu_si256(tile.qs[pair][0].as_ptr() as *const __m256i);
            let raw1 = _mm256_loadu_si256(tile.qs[pair][1].as_ptr() as *const __m256i);
            let raw2 = _mm256_loadu_si256(tile.qs[pair][2].as_ptr() as *const __m256i);
            let raw3 = _mm256_loadu_si256(tile.qs[pair][3].as_ptr() as *const __m256i);

            if da0 != 0.0 {
                let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw0, mask_0f), x0), ones16);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw1, mask_0f), x0), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw2, mask_0f), x0), ones16);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw3, mask_0f), x0), ones16);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(p0, p1, p2, p3));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s0].as_ptr() as *const __m128i));
                let mw = _mm_cvtph_ps(_mm_loadl_epi64(tile.m_f16[s0].as_ptr() as *const __m128i));
                let vda = _mm_set1_ps(da0);
                v[s0] = _mm_fmadd_ps(_mm_mul_ps(dw, vda), dot4, _mm_mul_ps(mw, _mm_mul_ps(vda, _mm_set1_ps(a.bsums[s0] as f32))));
            }
            if da1 != 0.0 {
                let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_0f), x1), ones16);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_0f), x1), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask_0f), x1), ones16);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask_0f), x1), ones16);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(p0, p1, p2, p3));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s1].as_ptr() as *const __m128i));
                let mw = _mm_cvtph_ps(_mm_loadl_epi64(tile.m_f16[s1].as_ptr() as *const __m128i));
                let vda = _mm_set1_ps(da1);
                v[s1] = _mm_fmadd_ps(_mm_mul_ps(dw, vda), dot4, _mm_mul_ps(mw, _mm_mul_ps(vda, _mm_set1_ps(a.bsums[s1] as f32))));
            }
        }
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major contiguous batched GEMM over native `Tile4x256Q4_1` and `Q8_0SuperBlock`.
#[inline]
pub fn gemm_tile4_q4_1_batch_flat(
    tiles: &[Tile4x256Q4_1],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q4_1_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8_0SuperBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q4_1(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q4_1_batch_flat_avx2(
    tiles: &[Tile4x256Q4_1],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    let mut wt = [_mm256_setzero_si256(); 32];
    let mut dw_row = [_mm256_setzero_ps(); 4];
    let mut mw_row = [_mm256_setzero_ps(); 4];
    let mut act_t_stack = [[_mm256_setzero_si256(); 8]; 64];
    let mut act_t_heap: Vec<[__m256i; 8]> = if b_cnt > 64 {
        vec![[_mm256_setzero_si256(); 8]; b_cnt]
    } else {
        Vec::new()
    };

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        let act_t: &mut [[__m256i; 8]] = if b_cnt <= 64 {
            &mut act_t_stack[..b_cnt]
        } else {
            &mut act_t_heap[..b_cnt]
        };
        for bi in 0..b_cnt {
            let qp = act_blk[bi].qs.as_ptr();
            let mut sb = [_mm256_setzero_si256(); 8];
            for s in 0..8 {
                sb[s] = _mm256_loadu_si256(qp.add(s * 32) as *const __m256i);
            }
            act_t[bi] = transpose8x8_epi32(sb);
        }

        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(512), _MM_HINT_T0);
            }
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];

            for r in 0..4 {
                let mut sb = [_mm256_setzero_si256(); 8];
                let mut d_arr = [0u16; 8];
                let mut m_arr = [0u16; 8];
                for pair in 0..4 {
                    let s0 = 2 * pair;
                    let s1 = s0 + 1;
                    d_arr[s0] = tile.d_f16[s0][r];
                    d_arr[s1] = tile.d_f16[s1][r];
                    m_arr[s0] = tile.m_f16[s0][r];
                    m_arr[s1] = tile.m_f16[s1][r];
                    let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                    sb[s0] = _mm256_and_si256(raw, mask_0f);
                    sb[s1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                }
                dw_row[r] = _mm256_cvtph_ps(_mm_loadu_si128(d_arr.as_ptr() as *const __m128i));
                mw_row[r] = _mm256_cvtph_ps(_mm_loadu_si128(m_arr.as_ptr() as *const __m128i));
                let t = transpose8x8_epi32(sb);
                wt[r * 8..r * 8 + 8].copy_from_slice(&t);
            }

            let wt_ptr = wt.as_ptr();
            let mut bi = 0usize;
            while bi + 4 <= b_cnt {
                let a0 = &act_blk[bi];
                let a1 = &act_blk[bi + 1];
                let a2 = &act_blk[bi + 2];
                let a3 = &act_blk[bi + 3];
                let t0 = act_t[bi].as_ptr();
                let t1 = act_t[bi + 1].as_ptr();
                let t2 = act_t[bi + 2].as_ptr();
                let t3 = act_t[bi + 3].as_ptr();

                let da0 = _mm256_loadu_ps(a0.d.as_ptr());
                let da1 = _mm256_loadu_ps(a1.d.as_ptr());
                let da2 = _mm256_loadu_ps(a2.d.as_ptr());
                let da3 = _mm256_loadu_ps(a3.d.as_ptr());
                let bsf0 = _mm256_mul_ps(da0, _mm256_cvtepi32_ps(_mm256_loadu_si256(a0.bsums.as_ptr() as *const __m256i)));
                let bsf1 = _mm256_mul_ps(da1, _mm256_cvtepi32_ps(_mm256_loadu_si256(a1.bsums.as_ptr() as *const __m256i)));
                let bsf2 = _mm256_mul_ps(da2, _mm256_cvtepi32_ps(_mm256_loadu_si256(a2.bsums.as_ptr() as *const __m256i)));
                let bsf3 = _mm256_mul_ps(da3, _mm256_cvtepi32_ps(_mm256_loadu_si256(a3.bsums.as_ptr() as *const __m256i)));

                // Pass 1: Rows 0 & 1 across 4 tokens
                let (mut s00, mut s01, mut s02, mut s03);
                let (mut s10, mut s11, mut s12, mut s13);
                {
                    let x0 = *t0;
                    let x1 = *t1;
                    let x2 = *t2;
                    let x3 = *t3;
                    let w0 = *wt_ptr;
                    let w1 = *wt_ptr.add(8);
                    s00 = _mm256_maddubs_epi16(w0, x0);
                    s01 = _mm256_maddubs_epi16(w0, x1);
                    s02 = _mm256_maddubs_epi16(w0, x2);
                    s03 = _mm256_maddubs_epi16(w0, x3);
                    s10 = _mm256_maddubs_epi16(w1, x0);
                    s11 = _mm256_maddubs_epi16(w1, x1);
                    s12 = _mm256_maddubs_epi16(w1, x2);
                    s13 = _mm256_maddubs_epi16(w1, x3);
                }
                for k in 1..8 {
                    let x0 = *t0.add(k);
                    let x1 = *t1.add(k);
                    let x2 = *t2.add(k);
                    let x3 = *t3.add(k);
                    let w0 = *wt_ptr.add(k);
                    let w1 = *wt_ptr.add(8 + k);
                    s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, x0));
                    s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, x1));
                    s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, x2));
                    s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, x3));
                    s10 = _mm256_add_epi16(s10, _mm256_maddubs_epi16(w1, x0));
                    s11 = _mm256_add_epi16(s11, _mm256_maddubs_epi16(w1, x1));
                    s12 = _mm256_add_epi16(s12, _mm256_maddubs_epi16(w1, x2));
                    s13 = _mm256_add_epi16(s13, _mm256_maddubs_epi16(w1, x3));
                }
                let dw0 = dw_row[0];
                let mw0 = mw_row[0];
                let dw1 = dw_row[1];
                let mw1 = mw_row[1];
                let r0_t0123 = hsum4_ps_avx2(
                    _mm256_fmadd_ps(_mm256_mul_ps(dw0, da0), _mm256_cvtepi32_ps(_mm256_madd_epi16(s00, ones16)), _mm256_mul_ps(mw0, bsf0)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw0, da1), _mm256_cvtepi32_ps(_mm256_madd_epi16(s01, ones16)), _mm256_mul_ps(mw0, bsf1)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw0, da2), _mm256_cvtepi32_ps(_mm256_madd_epi16(s02, ones16)), _mm256_mul_ps(mw0, bsf2)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw0, da3), _mm256_cvtepi32_ps(_mm256_madd_epi16(s03, ones16)), _mm256_mul_ps(mw0, bsf3)),
                );
                let r1_t0123 = hsum4_ps_avx2(
                    _mm256_fmadd_ps(_mm256_mul_ps(dw1, da0), _mm256_cvtepi32_ps(_mm256_madd_epi16(s10, ones16)), _mm256_mul_ps(mw1, bsf0)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw1, da1), _mm256_cvtepi32_ps(_mm256_madd_epi16(s11, ones16)), _mm256_mul_ps(mw1, bsf1)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw1, da2), _mm256_cvtepi32_ps(_mm256_madd_epi16(s12, ones16)), _mm256_mul_ps(mw1, bsf2)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw1, da3), _mm256_cvtepi32_ps(_mm256_madd_epi16(s13, ones16)), _mm256_mul_ps(mw1, bsf3)),
                );

                // Pass 2: Rows 2 & 3 across 4 tokens
                let (mut s20, mut s21, mut s22, mut s23);
                let (mut s30, mut s31, mut s32, mut s33);
                {
                    let x0 = *t0;
                    let x1 = *t1;
                    let x2 = *t2;
                    let x3 = *t3;
                    let w2 = *wt_ptr.add(16);
                    let w3 = *wt_ptr.add(24);
                    s20 = _mm256_maddubs_epi16(w2, x0);
                    s21 = _mm256_maddubs_epi16(w2, x1);
                    s22 = _mm256_maddubs_epi16(w2, x2);
                    s23 = _mm256_maddubs_epi16(w2, x3);
                    s30 = _mm256_maddubs_epi16(w3, x0);
                    s31 = _mm256_maddubs_epi16(w3, x1);
                    s32 = _mm256_maddubs_epi16(w3, x2);
                    s33 = _mm256_maddubs_epi16(w3, x3);
                }
                for k in 1..8 {
                    let x0 = *t0.add(k);
                    let x1 = *t1.add(k);
                    let x2 = *t2.add(k);
                    let x3 = *t3.add(k);
                    let w2 = *wt_ptr.add(16 + k);
                    let w3 = *wt_ptr.add(24 + k);
                    s20 = _mm256_add_epi16(s20, _mm256_maddubs_epi16(w2, x0));
                    s21 = _mm256_add_epi16(s21, _mm256_maddubs_epi16(w2, x1));
                    s22 = _mm256_add_epi16(s22, _mm256_maddubs_epi16(w2, x2));
                    s23 = _mm256_add_epi16(s23, _mm256_maddubs_epi16(w2, x3));
                    s30 = _mm256_add_epi16(s30, _mm256_maddubs_epi16(w3, x0));
                    s31 = _mm256_add_epi16(s31, _mm256_maddubs_epi16(w3, x1));
                    s32 = _mm256_add_epi16(s32, _mm256_maddubs_epi16(w3, x2));
                    s33 = _mm256_add_epi16(s33, _mm256_maddubs_epi16(w3, x3));
                }
                let dw2 = dw_row[2];
                let mw2 = mw_row[2];
                let dw3 = dw_row[3];
                let mw3 = mw_row[3];
                let r2_t0123 = hsum4_ps_avx2(
                    _mm256_fmadd_ps(_mm256_mul_ps(dw2, da0), _mm256_cvtepi32_ps(_mm256_madd_epi16(s20, ones16)), _mm256_mul_ps(mw2, bsf0)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw2, da1), _mm256_cvtepi32_ps(_mm256_madd_epi16(s21, ones16)), _mm256_mul_ps(mw2, bsf1)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw2, da2), _mm256_cvtepi32_ps(_mm256_madd_epi16(s22, ones16)), _mm256_mul_ps(mw2, bsf2)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw2, da3), _mm256_cvtepi32_ps(_mm256_madd_epi16(s23, ones16)), _mm256_mul_ps(mw2, bsf3)),
                );
                let r3_t0123 = hsum4_ps_avx2(
                    _mm256_fmadd_ps(_mm256_mul_ps(dw3, da0), _mm256_cvtepi32_ps(_mm256_madd_epi16(s30, ones16)), _mm256_mul_ps(mw3, bsf0)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw3, da1), _mm256_cvtepi32_ps(_mm256_madd_epi16(s31, ones16)), _mm256_mul_ps(mw3, bsf1)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw3, da2), _mm256_cvtepi32_ps(_mm256_madd_epi16(s32, ones16)), _mm256_mul_ps(mw3, bsf2)),
                    _mm256_fmadd_ps(_mm256_mul_ps(dw3, da3), _mm256_cvtepi32_ps(_mm256_madd_epi16(s33, ones16)), _mm256_mul_ps(mw3, bsf3)),
                );

                let u0 = _mm_unpacklo_ps(r0_t0123, r1_t0123);
                let u1 = _mm_unpackhi_ps(r0_t0123, r1_t0123);
                let u2 = _mm_unpacklo_ps(r2_t0123, r3_t0123);
                let u3 = _mm_unpackhi_ps(r2_t0123, r3_t0123);
                let out0 = _mm_add_ps(_mm_loadu_ps(out_rg[bi].as_ptr()), _mm_movelh_ps(u0, u2));
                let out1 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 1].as_ptr()), _mm_movehl_ps(u2, u0));
                let out2 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 2].as_ptr()), _mm_movelh_ps(u1, u3));
                let out3 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 3].as_ptr()), _mm_movehl_ps(u3, u1));
                _mm_storeu_ps(out_rg[bi].as_mut_ptr(), out0);
                _mm_storeu_ps(out_rg[bi + 1].as_mut_ptr(), out1);
                _mm_storeu_ps(out_rg[bi + 2].as_mut_ptr(), out2);
                _mm_storeu_ps(out_rg[bi + 3].as_mut_ptr(), out3);
                bi += 4;
            }
            while bi < b_cnt {
                let a = &act_blk[bi];
                let tp = act_t[bi].as_ptr();
                let da = _mm256_loadu_ps(a.d.as_ptr());
                let bsf = _mm256_mul_ps(da, _mm256_cvtepi32_ps(_mm256_loadu_si256(a.bsums.as_ptr() as *const __m256i)));
                for r in 0..4 {
                    let wp = wt_ptr.add(r * 8);
                    let mut s16 = _mm256_maddubs_epi16(*wp, *tp);
                    for k in 1..8 {
                        s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(*wp.add(k), *tp.add(k)));
                    }
                    let v = _mm256_fmadd_ps(
                        _mm256_mul_ps(dw_row[r], da),
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(s16, ones16)),
                        _mm256_mul_ps(mw_row[r], bsf),
                    );
                    out_rg[bi][r] += hsum1_ps_avx2(v);
                }
                bi += 1;
            }
        }
    }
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
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            if a.d[s0] != 0.0 {
                let da = a.d[s0];
                let bs = a.bsums[s0] as f32;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += (tile.qs[pair][r][j] & 0x0F) as i32 * (a.qs[s0 * 32 + j] as i32);
                    }
                    let sc = tile.sc[s0][r] as f32;
                    let mn = tile.mn[r][s0] as f32;
                    sum[r] += da * (d_r[r] * sc * (dot as f32) - dm_r[r] * mn * bs);
                }
            }
            if a.d[s1] != 0.0 {
                let da = a.d[s1];
                let bs = a.bsums[s1] as f32;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        dot += (tile.qs[pair][r][j] >> 4) as i32 * (a.qs[s1 * 32 + j] as i32);
                    }
                    let sc = tile.sc[s1][r] as f32;
                    let mn = tile.mn[r][s1] as f32;
                    sum[r] += da * (d_r[r] * sc * (dot as f32) - dm_r[r] * mn * bs);
                }
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q4_q8_0_avx2(tiles: &[Tile4x256Q4], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
        let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            let raw0 = _mm256_loadu_si256(tile.qs[pair][0].as_ptr() as *const __m256i);
            let raw1 = _mm256_loadu_si256(tile.qs[pair][1].as_ptr() as *const __m256i);
            let raw2 = _mm256_loadu_si256(tile.qs[pair][2].as_ptr() as *const __m256i);
            let raw3 = _mm256_loadu_si256(tile.qs[pair][3].as_ptr() as *const __m256i);

            if a.d[s0] != 0.0 {
                let x = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw0, mask_0f), x), ones16);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw1, mask_0f), x), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw2, mask_0f), x), ones16);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw3, mask_0f), x), ones16);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(p0, p1, p2, p3));
                let sc4 = _mm_set_ps(tile.sc[s0][3] as f32, tile.sc[s0][2] as f32, tile.sc[s0][1] as f32, tile.sc[s0][0] as f32);
                let mn4 = _mm_set_ps(tile.mn[3][s0] as f32, tile.mn[2][s0] as f32, tile.mn[1][s0] as f32, tile.mn[0][s0] as f32);
                let da = _mm_set1_ps(a.d[s0]);
                let bs = _mm_set1_ps(a.bsums[s0] as f32);
                acc = _mm_fmadd_ps(_mm_mul_ps(_mm_mul_ps(d_base, sc4), da), dot4, acc);
                acc = _mm_fnmadd_ps(_mm_mul_ps(_mm_mul_ps(dm_base, mn4), da), bs, acc);
            }
            if a.d[s1] != 0.0 {
                let x = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_0f), x), ones16);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_0f), x), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask_0f), x), ones16);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask_0f), x), ones16);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_avx2(p0, p1, p2, p3));
                let sc4 = _mm_set_ps(tile.sc[s1][3] as f32, tile.sc[s1][2] as f32, tile.sc[s1][1] as f32, tile.sc[s1][0] as f32);
                let mn4 = _mm_set_ps(tile.mn[3][s1] as f32, tile.mn[2][s1] as f32, tile.mn[1][s1] as f32, tile.mn[0][s1] as f32);
                let da = _mm_set1_ps(a.d[s1]);
                let bs = _mm_set1_ps(a.bsums[s1] as f32);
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

// ------------------------------------------------------------------------------------------
// Native Q5_0 (`Tile4x256Q5_0`, 704 B) & Q5_K (`Tile4x256Q5K`, 720 B) kernels.
// Unsigned 5-bit q in 0..=31 => max(maddubs(q, x)) = 31*128*2 = 7,936.
// Summing 8 k-steps in i16 would overflow (63,488 > 32,767), so batched GEMM splits k=0..4
// and k=4..8 into two i16 accumulators (<= 31,744 each), widens both via madd_epi16, and adds in i32.
// ------------------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q5_hi_bit_at_4_avx2<const S: usize>(hb: __m256i, mask_10: __m256i) -> __m256i {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q5_unpack_8_subblocks_avx2(
    qs: &[[[u8; 32]; 4]; 4],
    qh: &[[u8; 32]; 4],
    r: usize,
) -> [__m256i; 8] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let hb = _mm256_loadu_si256(qh[r].as_ptr() as *const __m256i);
    let raw0 = _mm256_loadu_si256(qs[0][r].as_ptr() as *const __m256i);
    let raw1 = _mm256_loadu_si256(qs[1][r].as_ptr() as *const __m256i);
    let raw2 = _mm256_loadu_si256(qs[2][r].as_ptr() as *const __m256i);
    let raw3 = _mm256_loadu_si256(qs[3][r].as_ptr() as *const __m256i);
    [
        _mm256_or_si256(_mm256_and_si256(raw0, mask_0f), q5_hi_bit_at_4_avx2::<0>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_0f), q5_hi_bit_at_4_avx2::<1>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(raw1, mask_0f), q5_hi_bit_at_4_avx2::<2>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_0f), q5_hi_bit_at_4_avx2::<3>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(raw2, mask_0f), q5_hi_bit_at_4_avx2::<4>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask_0f), q5_hi_bit_at_4_avx2::<5>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(raw3, mask_0f), q5_hi_bit_at_4_avx2::<6>(hb, mask_10)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask_0f), q5_hi_bit_at_4_avx2::<7>(hb, mask_10)),
    ]
}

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
    gemv_tile4_iq4nl_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_iq4nl_avx2(tiles: &[Tile4x256IQ4NL], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
unsafe fn iq4nl_tile_weights(tile: &Tile4x256IQ4NL, w: &mut [[__m256i; 4]; 8], d: &mut [__m128; 8]) {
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

/// Same for a `Q8_0` tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_0_tile_weights(tile: &Tile4x256Q8_0, w: &mut [[__m256i; 4]; 8], d: &mut [__m128; 8]) {
    for s in 0..8 {
        for r in 0..4 {
            w[s][r] = _mm256_loadu_si256(tile.qs[s][r].as_ptr() as *const __m256i);
        }
        d[s] = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s].as_ptr() as *const __m128i));
    }
}

/// Block-major batched GEMM for tiles of 8 x 32-value sub-blocks with one f16 scale each and
/// `Q8_0` activations (`IQ4_NL`, `Q8_0`): the weights of a tile are unpacked once for all tokens,
/// and each token gets the integer sums and float order of the matching GEMV (decode bits).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q8_0_act_batch_avx2<T>(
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
unsafe fn hsum8_epi32_avx2(p: &[__m256i; 8]) -> __m256i {
    let t0 = _mm256_hadd_epi32(p[0], p[1]);
    let t1 = _mm256_hadd_epi32(p[2], p[3]);
    let t2 = _mm256_hadd_epi32(p[4], p[5]);
    let t3 = _mm256_hadd_epi32(p[6], p[7]);
    let u0 = _mm256_hadd_epi32(t0, t1); // [s0 s1 s2 s3 | s0' s1' s2' s3'] halves of p0..p3
    let u1 = _mm256_hadd_epi32(t2, t3);
    _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31))
}

/// Scalar reference for [`gemv_tile4_q8_0`] (same integer math, same float order).
pub fn gemv_tile4_q8_0_scalar(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
                    dot += tile.qs[s][r][j] as i32 * a.qs[s * 32 + j] as i32;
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

/// 2-bit low part of value `e` (`0..32`) of 32-value chunk `c` (`0..8`) of a `Q3_K`/`Q2_K` row.
#[inline(always)]
fn kq_chunk_q(qs: &[u8; 64], c: usize, e: usize) -> i32 {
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
    gemv_tile4_q2k_scalar(tiles, act)
}

/// i16 vector holding sub-block scale `lo` in the low 128 bits and `hi` in the high 128 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scale_pair_epi16(lo: i16, hi: i16) -> __m256i {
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
unsafe fn kq_sub16_sums(xs: &[__m256i; 8]) -> (__m256i, __m256i) {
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
unsafe fn q2k_mins_even_odd(sc: &[u8; 16]) -> (__m256i, __m256i) {
    let raw = _mm_loadu_si128(sc.as_ptr() as *const __m128i);
    let m = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
    let m = _mm_shuffle_epi8(m, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
    (_mm256_cvtepu8_epi32(m), _mm256_cvtepu8_epi32(_mm_srli_si128(m, 8)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q3k_avx2(tiles: &[Tile4x256Q3K], act: &[Q8KBlock]) -> [f32; 4] {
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
unsafe fn gemv_tile4_q2k_avx2(tiles: &[Tile4x256Q2K], act: &[Q8KBlock]) -> [f32; 4] {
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
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q2k);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q3k_batch_flat_avx2(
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
unsafe fn gemm_tile4_q2k_batch_flat_avx2(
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

/// Grid entries (8 magnitudes each), 32-bit sign mask (bit `v` = value `v` negative) and the odd
/// scales of the two 16-value halves of sub-block `ib` of row `r`.
#[inline(always)]
fn iq2_parts<const F: u8, const N: usize>(t: &Tile4x256IQ2<F, N>, r: usize, ib: usize) -> ([u64; 4], u32, [u8; 2]) {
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
    gemv_tile4_iq2_scalar(tiles, act)
}

/// i16 scales of row `r` of an `IQ2_XS`/`IQ2_S` tile as in [`kq_scales_dup`] (value `2s + 1`
/// for each 16-value half, in order). Unused for `IQ2_XXS` (one scale per 32 values).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_scales_dup<const F: u8, const N: usize>(t: &Tile4x256IQ2<F, N>, r: usize) -> (__m256i, __m256i) {
    if F == 0 {
        return (_mm256_setzero_si256(), _mm256_setzero_si256());
    }
    let off = if F == 1 { 64 } else { 72 };
    let raw = _mm_loadl_epi64(t.body[r].as_ptr().add(off) as *const __m128i);
    let m = _mm_set1_epi8(0x0F);
    let v = _mm_unpacklo_epi8(_mm_and_si128(raw, m), _mm_and_si128(_mm_srli_epi16(raw, 4), m));
    kq_scales_dup(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)), false)
}

/// Unsigned grid magnitudes, `+-1` signs and i16 scales of sub-block `ib` of row `r`
/// (`dup` from [`iq2_scales_dup`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq2_decode<const F: u8, const N: usize>(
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
unsafe fn gemv_tile4_iq2_avx2<const F: u8, const N: usize>(tiles: &[Tile4x256IQ2<F, N>], act: &[Q8KBlock]) -> [f32; 4] {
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
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_iq2::<F, N>);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_iq2_batch_flat_avx2<const F: u8, const N: usize>(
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
fn iq3_grid<const S: bool>(t: &Tile4x256IQ3<S>, r: usize, ib: usize, k: usize) -> u32 {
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
const fn iq3_d_mul<const S: bool>() -> f32 {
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
    gemv_tile4_iq3_scalar::<S>(tiles, act)
}

/// Unsigned grid magnitudes, `+-1` signs and broadcast i16 scale of sub-block `ib` of row `r`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq3_decode<const S: bool>(t: &Tile4x256IQ3<S>, r: usize, ib: usize) -> (__m256i, __m256i, __m256i) {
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

/// i8 lanes `-1` where bit `v` of `mask` is set, `+1` elsewhere.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq_sign_pm1(mask: u32) -> __m256i {
    let m = _mm256_set1_epi32(mask as i32);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let neg = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(m, shuf), bits), bits);
    _mm256_or_si256(neg, _mm256_set1_epi8(1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_iq3_avx2<const S: bool>(tiles: &[Tile4x256IQ3<S>], act: &[Q8KBlock]) -> [f32; 4] {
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
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_iq3::<S>);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_iq3_batch_flat_avx2<const S: bool>(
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
                    let b = tile.qs[r][ib / 2 * 32 + j] >> (4 * (ib % 2));
                    dot += kv[(b & 0x0F) as usize] as i32 * a.qs[ib * 32 + j] as i32;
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
            return unsafe { gemv_tile4_iq4xs_avx2(tiles, act) };
        }
    }
    gemv_tile4_iq4xs_scalar(tiles, act)
}

/// Grid values (i8) of 32-value sub-block `ib` of one `IQ4_XS` row: low nibbles first.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq4_values(qs: &[u8; 128], ib: usize, table: __m256i) -> __m256i {
    let raw = _mm256_loadu_si256(qs.as_ptr().add(ib / 2 * 32) as *const __m256i);
    let idx = if ib % 2 == 0 { raw } else { _mm256_srli_epi16::<4>(raw) };
    _mm256_shuffle_epi8(table, _mm256_and_si256(idx, _mm256_set1_epi8(0x0F)))
}

/// The 8 `IQ4_XS` sub-block scales of a row as i32 lanes `(s, s)` (two i16 each).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq4_scales_dup(sc: &[i8; 8]) -> __m256i {
    let a = _mm256_cvtepi8_epi32(_mm_loadl_epi64(sc.as_ptr() as *const __m128i));
    _mm256_or_si256(_mm256_and_si256(a, _mm256_set1_epi32(0xFFFF)), _mm256_slli_epi32(a, 16))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq4_table() -> __m256i {
    let t = _mm_loadu_si128(crate::gguf::KVALUES_IQ4NL.as_ptr() as *const __m128i);
    _mm256_set_m128i(t, t)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_iq4xs_avx2(tiles: &[Tile4x256IQ4XS], act: &[Q8KBlock]) -> [f32; 4] {
    let table = iq4_table();
    let m0f = _mm256_set1_epi8(0x0F);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            for o in (0..std::mem::size_of::<Tile4x256IQ4XS>()).step_by(64) {
                _mm_prefetch(next_ptr.add(o), _MM_HINT_T0);
            }
        }
        let tile = &tiles[b];
        let a = &act[b];
        let mut isum = [_mm256_setzero_si256(); 4];
        let mut dup = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            dup[r] = iq4_scales_dup(&tile.sc[r]);
        }
        for h in 0..4 {
            let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(h * 64) as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(h * 64 + 32) as *const __m256i);
            // The grid is within +-127, so w * x = |x| * (w with the sign of x) without overflow.
            let (ax0, ax1) = (_mm256_abs_epi8(x0), _mm256_abs_epi8(x1));
            let k0 = _mm256_set1_epi32(2 * h as i32);
            let k1 = _mm256_set1_epi32(2 * h as i32 + 1);
            for r in 0..4 {
                let raw = _mm256_loadu_si256(tile.qs[r].as_ptr().add(h * 32) as *const __m256i);
                let w0 = _mm256_shuffle_epi8(table, _mm256_and_si256(raw, m0f));
                let w1 = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m0f));
                let p0 = _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(w0, x0));
                let p1 = _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(w1, x1));
                let p0 = _mm256_madd_epi16(p0, _mm256_permutevar8x32_epi32(dup[r], k0));
                let p1 = _mm256_madd_epi16(p1, _mm256_permutevar8x32_epi32(dup[r], k1));
                isum[r] = _mm256_add_epi32(isum[r], _mm256_add_epi32(p0, p1));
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
            unsafe { gemm_tile4_iq4xs_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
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
    let n_rg = tiles.len() / bpr;
    let table = iq4_table();
    let mut wabs = [[_mm256_setzero_si256(); 8]; 4];
    let mut wsgn = [[_mm256_setzero_si256(); 8]; 4];
    let mut sc = [[_mm256_setzero_si256(); 8]; 4];
    for j in 0..n_rg {
        let out = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
        out.fill([0.0; 4]);
        for b in 0..bpr {
            let tile = &tiles[j * bpr + b];
            for r in 0..4 {
                let dup = iq4_scales_dup(&tile.sc[r]);
                for ib in 0..8 {
                    let w = iq4_values(&tile.qs[r], ib, table);
                    wabs[r][ib] = _mm256_abs_epi8(w);
                    wsgn[r][ib] = w;
                    sc[r][ib] = _mm256_permutevar8x32_epi32(dup, _mm256_set1_epi32(ib as i32));
                }
            }
            let d4 = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let acts = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
            for (bi, a) in acts.iter().enumerate() {
                let mut isum = [_mm256_setzero_si256(); 4];
                for ib in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(ib * 32) as *const __m256i);
                    for r in 0..4 {
                        let p = _mm256_maddubs_epi16(wabs[r][ib], _mm256_sign_epi8(x, wsgn[r][ib]));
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

/// 4 dot products `W[4 rows, :] * x_q8_0` over native `Tile4x256Q8_0`.
#[inline(always)]
pub fn gemv_tile4_q8_0(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q8_0_avx2(tiles, act) };
        }
    }
    gemv_tile4_q8_0_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q8_0_avx2(tiles: &[Tile4x256Q8_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();
    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            let mut o = 0;
            while o < 1088 {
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
            let mut p = [_mm256_setzero_si256(); 4];
            for r in 0..4 {
                let w = _mm256_loadu_si256(tile.qs[s][r].as_ptr() as *const __m256i);
                p[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), ones16);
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

/// Block-major batched GEMM over `Tile4x256Q8_0`: one [`gemv_tile4_q8_0`] per token, so every
/// token gets exactly the decode bits.
pub fn gemm_tile4_q8_0_batch_flat(
    tiles: &[Tile4x256Q8_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q8_0_act_batch_avx2(tiles, bpr, b_cnt, acts_flat, out_batch, q8_0_tile_weights) };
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
            out_batch[j * b_cnt + bi] = gemv_tile4_q8_0(rt, &tok[bi * bpr..(bi + 1) * bpr]);
        }
    }
}

/// Adds the `Q5_1` part of 4 dot products that `Q5_0` tiles leave out: `offset * sum(x)` per
/// sub-block, activation `bi` of `b_cnt` in block-major order. Decode and batch share it, so both
/// give the same bits.
#[inline]
fn add_q5_1_offsets(off: &[[[f32; 4]; 8]], acts: &[Q8_0SuperBlock], b_cnt: usize, bi: usize, out: &mut [f32; 4]) {
    let mut sum = [0.0f32; 4];
    for (b, tile) in off.iter().enumerate() {
        let a = &acts[b * b_cnt + bi];
        for s in 0..8 {
            let x = a.d[s] * a.bsums[s] as f32;
            for r in 0..4 {
                sum[r] += tile[s][r] * x;
            }
        }
    }
    for r in 0..4 {
        out[r] += sum[r];
    }
}

/// Scalar reference for [`gemv_tile4_q5_0`]: exact `Q5_0 x Q8_0` dot product.
pub fn gemv_tile4_q5_0_scalar(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for pair in 0..4 {
            let s0 = 2 * pair;
            let s1 = s0 + 1;
            let da0 = a.d[s0];
            let da1 = a.d[s1];
            if da0 != 0.0 {
                let b0 = a.bsums[s0] * 16;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        let q = ((tile.qs[pair][r][j] & 0x0F)
                            | (((tile.qh[r][j] >> s0) & 1) << 4)) as i32;
                        dot += q * (a.qs[s0 * 32 + j] as i32);
                    }
                    let dw = f16_to_f32(tile.d_f16[s0][r]);
                    sum[r] += (dw * da0) * ((dot - b0) as f32);
                }
            }
            if da1 != 0.0 {
                let b1 = a.bsums[s1] * 16;
                for r in 0..4 {
                    let mut dot = 0i32;
                    for j in 0..32 {
                        let q = ((tile.qs[pair][r][j] >> 4)
                            | (((tile.qh[r][j] >> s1) & 1) << 4)) as i32;
                        dot += q * (a.qs[s1 * 32 + j] as i32);
                    }
                    let dw = f16_to_f32(tile.d_f16[s1][r]);
                    sum[r] += (dw * da1) * ((dot - b1) as f32);
                }
            }
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8_0` over native `Tile4x256Q5_0`.
#[inline(always)]
pub fn gemv_tile4_q5_0(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q5_0_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q5_0_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { gemv_tile4_q5_0_neon(tiles, act) };
    }
    gemv_tile4_q5_0_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q5_0_avx2(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(576), _MM_HINT_T0);
        }
        let tile = &tiles[b];
        let a = &act[b];

        let h0 = _mm256_loadu_si256(tile.qh[0].as_ptr() as *const __m256i);
        let h1 = _mm256_loadu_si256(tile.qh[1].as_ptr() as *const __m256i);
        let h2 = _mm256_loadu_si256(tile.qh[2].as_ptr() as *const __m256i);
        let h3 = _mm256_loadu_si256(tile.qh[3].as_ptr() as *const __m256i);

        let mut v = [_mm_setzero_ps(); 8];
        macro_rules! eval_q5_0_pair {
            ($pair:expr, $s0:expr, $s1:expr) => {{
                let da0 = a.d[$s0];
                let da1 = a.d[$s1];
                if da0 != 0.0 || da1 != 0.0 {
                    let raw0 = _mm256_loadu_si256(tile.qs[$pair][0].as_ptr() as *const __m256i);
                    let raw1 = _mm256_loadu_si256(tile.qs[$pair][1].as_ptr() as *const __m256i);
                    let raw2 = _mm256_loadu_si256(tile.qs[$pair][2].as_ptr() as *const __m256i);
                    let raw3 = _mm256_loadu_si256(tile.qs[$pair][3].as_ptr() as *const __m256i);

                    if da0 != 0.0 {
                        let x0 = _mm256_loadu_si256(a.qs.as_ptr().add($s0 * 32) as *const __m256i);
                        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(raw0, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h0, mask_10)), x0), ones16);
                        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(raw1, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h1, mask_10)), x0), ones16);
                        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(raw2, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h2, mask_10)), x0), ones16);
                        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(raw3, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h3, mask_10)), x0), ones16);
                        let dot4 = hsum4_epi32_avx2(p0, p1, p2, p3);
                        let diff4 = _mm_sub_epi32(dot4, _mm_set1_epi32(a.bsums[$s0] * 16));
                        let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[$s0].as_ptr() as *const __m128i));
                        v[$s0] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da0)), _mm_cvtepi32_ps(diff4));
                    }
                    if da1 != 0.0 {
                        let x1 = _mm256_loadu_si256(a.qs.as_ptr().add($s1 * 32) as *const __m256i);
                        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h0, mask_10)), x1), ones16);
                        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h1, mask_10)), x1), ones16);
                        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h2, mask_10)), x1), ones16);
                        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h3, mask_10)), x1), ones16);
                        let dot4 = hsum4_epi32_avx2(p0, p1, p2, p3);
                        let diff4 = _mm_sub_epi32(dot4, _mm_set1_epi32(a.bsums[$s1] * 16));
                        let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[$s1].as_ptr() as *const __m128i));
                        v[$s1] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da1)), _mm_cvtepi32_ps(diff4));
                    }
                }
            }};
        }
        eval_q5_0_pair!(0, 0, 1);
        eval_q5_0_pair!(1, 2, 3);
        eval_q5_0_pair!(2, 4, 5);
        eval_q5_0_pair!(3, 6, 7);
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major contiguous batched GEMM over native `Tile4x256Q5_0` and `Q8_0SuperBlock`.
#[inline]
pub fn gemm_tile4_q5_0_batch_flat(
    tiles: &[Tile4x256Q5_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q5_0_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8_0SuperBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q5_0(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q5_0_batch_flat_avx2(
    tiles: &[Tile4x256Q5_0],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8_0SuperBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let ones16 = _mm256_set1_epi16(1);

    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    let mut wt = [_mm256_setzero_si256(); 32];
    let mut dw_row = [_mm256_setzero_ps(); 4];
    let mut act_t_stack = [[_mm256_setzero_si256(); 8]; 64];
    let mut act_t_heap: Vec<[__m256i; 8]> = if b_cnt > 64 {
        vec![[_mm256_setzero_si256(); 8]; b_cnt]
    } else {
        Vec::new()
    };

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        let act_t: &mut [[__m256i; 8]] = if b_cnt <= 64 {
            &mut act_t_stack[..b_cnt]
        } else {
            &mut act_t_heap[..b_cnt]
        };
        for bi in 0..b_cnt {
            let qp = act_blk[bi].qs.as_ptr();
            let mut sb = [_mm256_setzero_si256(); 8];
            for s in 0..8 {
                sb[s] = _mm256_loadu_si256(qp.add(s * 32) as *const __m256i);
            }
            act_t[bi] = transpose8x8_epi32(sb);
        }

        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(576), _MM_HINT_T0);
            }
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];

            for r in 0..4 {
                let sb = q5_unpack_8_subblocks_avx2(&tile.qs, &tile.qh, r);
                let mut d_arr = [0u16; 8];
                for s in 0..8 {
                    d_arr[s] = tile.d_f16[s][r];
                }
                dw_row[r] = _mm256_cvtph_ps(_mm_loadu_si128(d_arr.as_ptr() as *const __m128i));
                let t = transpose8x8_epi32(sb);
                wt[r * 8..r * 8 + 8].copy_from_slice(&t);
            }

            let wt_ptr = wt.as_ptr();
            let mut bi = 0usize;
            while bi + 4 <= b_cnt {
                let a0 = &act_blk[bi];
                let a1 = &act_blk[bi + 1];
                let a2 = &act_blk[bi + 2];
                let a3 = &act_blk[bi + 3];
                let t0 = act_t[bi].as_ptr();
                let t1 = act_t[bi + 1].as_ptr();
                let t2 = act_t[bi + 2].as_ptr();
                let t3 = act_t[bi + 3].as_ptr();

                let da0 = _mm256_loadu_ps(a0.d.as_ptr());
                let da1 = _mm256_loadu_ps(a1.d.as_ptr());
                let da2 = _mm256_loadu_ps(a2.d.as_ptr());
                let da3 = _mm256_loadu_ps(a3.d.as_ptr());
                let b16_0 = _mm256_slli_epi32(_mm256_loadu_si256(a0.bsums.as_ptr() as *const __m256i), 4);
                let b16_1 = _mm256_slli_epi32(_mm256_loadu_si256(a1.bsums.as_ptr() as *const __m256i), 4);
                let b16_2 = _mm256_slli_epi32(_mm256_loadu_si256(a2.bsums.as_ptr() as *const __m256i), 4);
                let b16_3 = _mm256_slli_epi32(_mm256_loadu_si256(a3.bsums.as_ptr() as *const __m256i), 4);

                macro_rules! eval_2rows_q5_0 {
                    ($ra:expr, $rb:expr) => {{
                        let (mut sa0, mut sa1, mut sa2, mut sa3) = (
                            _mm256_maddubs_epi16(*wt_ptr.add($ra * 8), *t0),
                            _mm256_maddubs_epi16(*wt_ptr.add($ra * 8), *t1),
                            _mm256_maddubs_epi16(*wt_ptr.add($ra * 8), *t2),
                            _mm256_maddubs_epi16(*wt_ptr.add($ra * 8), *t3),
                        );
                        let (mut sb0, mut sb1, mut sb2, mut sb3) = (
                            _mm256_maddubs_epi16(*wt_ptr.add($rb * 8), *t0),
                            _mm256_maddubs_epi16(*wt_ptr.add($rb * 8), *t1),
                            _mm256_maddubs_epi16(*wt_ptr.add($rb * 8), *t2),
                            _mm256_maddubs_epi16(*wt_ptr.add($rb * 8), *t3),
                        );
                        for k in 1..4 {
                            let (x0, x1, x2, x3) = (*t0.add(k), *t1.add(k), *t2.add(k), *t3.add(k));
                            let (wa, wb) = (*wt_ptr.add($ra * 8 + k), *wt_ptr.add($rb * 8 + k));
                            sa0 = _mm256_add_epi16(sa0, _mm256_maddubs_epi16(wa, x0));
                            sa1 = _mm256_add_epi16(sa1, _mm256_maddubs_epi16(wa, x1));
                            sa2 = _mm256_add_epi16(sa2, _mm256_maddubs_epi16(wa, x2));
                            sa3 = _mm256_add_epi16(sa3, _mm256_maddubs_epi16(wa, x3));
                            sb0 = _mm256_add_epi16(sb0, _mm256_maddubs_epi16(wb, x0));
                            sb1 = _mm256_add_epi16(sb1, _mm256_maddubs_epi16(wb, x1));
                            sb2 = _mm256_add_epi16(sb2, _mm256_maddubs_epi16(wb, x2));
                            sb3 = _mm256_add_epi16(sb3, _mm256_maddubs_epi16(wb, x3));
                        }
                        let mut ia0 = _mm256_madd_epi16(sa0, ones16);
                        let mut ia1 = _mm256_madd_epi16(sa1, ones16);
                        let mut ia2 = _mm256_madd_epi16(sa2, ones16);
                        let mut ia3 = _mm256_madd_epi16(sa3, ones16);
                        let mut ib0 = _mm256_madd_epi16(sb0, ones16);
                        let mut ib1 = _mm256_madd_epi16(sb1, ones16);
                        let mut ib2 = _mm256_madd_epi16(sb2, ones16);
                        let mut ib3 = _mm256_madd_epi16(sb3, ones16);

                        sa0 = _mm256_maddubs_epi16(*wt_ptr.add($ra * 8 + 4), *t0.add(4));
                        sa1 = _mm256_maddubs_epi16(*wt_ptr.add($ra * 8 + 4), *t1.add(4));
                        sa2 = _mm256_maddubs_epi16(*wt_ptr.add($ra * 8 + 4), *t2.add(4));
                        sa3 = _mm256_maddubs_epi16(*wt_ptr.add($ra * 8 + 4), *t3.add(4));
                        sb0 = _mm256_maddubs_epi16(*wt_ptr.add($rb * 8 + 4), *t0.add(4));
                        sb1 = _mm256_maddubs_epi16(*wt_ptr.add($rb * 8 + 4), *t1.add(4));
                        sb2 = _mm256_maddubs_epi16(*wt_ptr.add($rb * 8 + 4), *t2.add(4));
                        sb3 = _mm256_maddubs_epi16(*wt_ptr.add($rb * 8 + 4), *t3.add(4));
                        for k in 5..8 {
                            let (x0, x1, x2, x3) = (*t0.add(k), *t1.add(k), *t2.add(k), *t3.add(k));
                            let (wa, wb) = (*wt_ptr.add($ra * 8 + k), *wt_ptr.add($rb * 8 + k));
                            sa0 = _mm256_add_epi16(sa0, _mm256_maddubs_epi16(wa, x0));
                            sa1 = _mm256_add_epi16(sa1, _mm256_maddubs_epi16(wa, x1));
                            sa2 = _mm256_add_epi16(sa2, _mm256_maddubs_epi16(wa, x2));
                            sa3 = _mm256_add_epi16(sa3, _mm256_maddubs_epi16(wa, x3));
                            sb0 = _mm256_add_epi16(sb0, _mm256_maddubs_epi16(wb, x0));
                            sb1 = _mm256_add_epi16(sb1, _mm256_maddubs_epi16(wb, x1));
                            sb2 = _mm256_add_epi16(sb2, _mm256_maddubs_epi16(wb, x2));
                            sb3 = _mm256_add_epi16(sb3, _mm256_maddubs_epi16(wb, x3));
                        }
                        ia0 = _mm256_add_epi32(ia0, _mm256_madd_epi16(sa0, ones16));
                        ia1 = _mm256_add_epi32(ia1, _mm256_madd_epi16(sa1, ones16));
                        ia2 = _mm256_add_epi32(ia2, _mm256_madd_epi16(sa2, ones16));
                        ia3 = _mm256_add_epi32(ia3, _mm256_madd_epi16(sa3, ones16));
                        ib0 = _mm256_add_epi32(ib0, _mm256_madd_epi16(sb0, ones16));
                        ib1 = _mm256_add_epi32(ib1, _mm256_madd_epi16(sb1, ones16));
                        ib2 = _mm256_add_epi32(ib2, _mm256_madd_epi16(sb2, ones16));
                        ib3 = _mm256_add_epi32(ib3, _mm256_madd_epi16(sb3, ones16));

                        let dwa = dw_row[$ra];
                        let dwb = dw_row[$rb];
                        let ra_v = hsum4_ps_avx2(
                            _mm256_mul_ps(_mm256_mul_ps(dwa, da0), _mm256_cvtepi32_ps(_mm256_sub_epi32(ia0, b16_0))),
                            _mm256_mul_ps(_mm256_mul_ps(dwa, da1), _mm256_cvtepi32_ps(_mm256_sub_epi32(ia1, b16_1))),
                            _mm256_mul_ps(_mm256_mul_ps(dwa, da2), _mm256_cvtepi32_ps(_mm256_sub_epi32(ia2, b16_2))),
                            _mm256_mul_ps(_mm256_mul_ps(dwa, da3), _mm256_cvtepi32_ps(_mm256_sub_epi32(ia3, b16_3))),
                        );
                        let rb_v = hsum4_ps_avx2(
                            _mm256_mul_ps(_mm256_mul_ps(dwb, da0), _mm256_cvtepi32_ps(_mm256_sub_epi32(ib0, b16_0))),
                            _mm256_mul_ps(_mm256_mul_ps(dwb, da1), _mm256_cvtepi32_ps(_mm256_sub_epi32(ib1, b16_1))),
                            _mm256_mul_ps(_mm256_mul_ps(dwb, da2), _mm256_cvtepi32_ps(_mm256_sub_epi32(ib2, b16_2))),
                            _mm256_mul_ps(_mm256_mul_ps(dwb, da3), _mm256_cvtepi32_ps(_mm256_sub_epi32(ib3, b16_3))),
                        );
                        (ra_v, rb_v)
                    }};
                }

                let (r0_t0123, r1_t0123) = eval_2rows_q5_0!(0, 1);
                let (r2_t0123, r3_t0123) = eval_2rows_q5_0!(2, 3);

                let u0 = _mm_unpacklo_ps(r0_t0123, r1_t0123);
                let u1 = _mm_unpackhi_ps(r0_t0123, r1_t0123);
                let u2 = _mm_unpacklo_ps(r2_t0123, r3_t0123);
                let u3 = _mm_unpackhi_ps(r2_t0123, r3_t0123);
                let out0 = _mm_add_ps(_mm_loadu_ps(out_rg[bi].as_ptr()), _mm_movelh_ps(u0, u2));
                let out1 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 1].as_ptr()), _mm_movehl_ps(u2, u0));
                let out2 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 2].as_ptr()), _mm_movelh_ps(u1, u3));
                let out3 = _mm_add_ps(_mm_loadu_ps(out_rg[bi + 3].as_ptr()), _mm_movehl_ps(u3, u1));
                _mm_storeu_ps(out_rg[bi].as_mut_ptr(), out0);
                _mm_storeu_ps(out_rg[bi + 1].as_mut_ptr(), out1);
                _mm_storeu_ps(out_rg[bi + 2].as_mut_ptr(), out2);
                _mm_storeu_ps(out_rg[bi + 3].as_mut_ptr(), out3);
                bi += 4;
            }
            while bi < b_cnt {
                let a = &act_blk[bi];
                let tp = act_t[bi].as_ptr();
                let da = _mm256_loadu_ps(a.d.as_ptr());
                let b16 = _mm256_slli_epi32(_mm256_loadu_si256(a.bsums.as_ptr() as *const __m256i), 4);
                for r in 0..4 {
                    let wp = wt_ptr.add(r * 8);
                    let mut sa = _mm256_maddubs_epi16(*wp, *tp);
                    for k in 1..4 {
                        sa = _mm256_add_epi16(sa, _mm256_maddubs_epi16(*wp.add(k), *tp.add(k)));
                    }
                    let mut sb = _mm256_maddubs_epi16(*wp.add(4), *tp.add(4));
                    for k in 5..8 {
                        sb = _mm256_add_epi16(sb, _mm256_maddubs_epi16(*wp.add(k), *tp.add(k)));
                    }
                    let dot32 = _mm256_add_epi32(
                        _mm256_madd_epi16(sa, ones16),
                        _mm256_madd_epi16(sb, ones16),
                    );
                    let v = _mm256_mul_ps(
                        _mm256_mul_ps(dw_row[r], da),
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(dot32, b16)),
                    );
                    out_rg[bi][r] += hsum1_ps_avx2(v);
                }
                bi += 1;
            }
        }
    }
}

/// Scalar reference for [`gemv_tile4_q5k`]: exact `Q5_K x Q8_K` dot product.
pub fn gemv_tile4_q5k_scalar(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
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
            for pair in 0..4 {
                let s0 = 2 * pair;
                let s1 = s0 + 1;
                let mut sub0 = 0i32;
                let mut sub1 = 0i32;
                for j in 0..32 {
                    let byte = tile.qs[pair][r][j];
                    let hb = tile.qh[r][j];
                    let q0 = ((byte & 0x0F) | (((hb >> s0) & 1) << 4)) as i32;
                    let q1 = ((byte >> 4) | (((hb >> s1) & 1) << 4)) as i32;
                    sub0 += q0 * (a.qs[s0 * 32 + j] as i32);
                    sub1 += q1 * (a.qs[s1 * 32 + j] as i32);
                }
                isum += sub0 * (tile.sc[s0][r] as i32) + sub1 * (tile.sc[s1][r] as i32);
                bsum += (tile.mn[r][s0] as i32) * (a.bsums[s0] as i32)
                    + (tile.mn[r][s1] as i32) * (a.bsums[s1] as i32);
            }
            sum[r] += d * (isum as f32) - dmin * (bsum as f32);
        }
    }
    sum
}

/// 4 dot products `W[4 rows, :] * x_q8k` over native `Tile4x256Q5K`.
#[inline(always)]
pub fn gemv_tile4_q5k(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return unsafe { gemv_tile4_q5k_vnni(tiles, act) };
        }
        if has_avx2_fma_f16c() {
            return unsafe { gemv_tile4_q5k_avx2(tiles, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { gemv_tile4_q5k_neon(tiles, act) };
    }
    gemv_tile4_q5k_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q5k_avx2(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let rs = row_scale_shuffles();
    let mut acc_f32 = _mm_setzero_ps();
    let n = tiles.len();

    for b in 0..n {
        if b + 1 < n {
            let next_ptr = tiles.as_ptr().add(b + 1) as *const i8;
            _mm_prefetch(next_ptr, _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
            _mm_prefetch(next_ptr.add(592), _MM_HINT_T0);
        }

        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let tile = &tiles[b];

        let h0 = _mm256_loadu_si256(tile.qh[0].as_ptr() as *const __m256i);
        let h1 = _mm256_loadu_si256(tile.qh[1].as_ptr() as *const __m256i);
        let h2 = _mm256_loadu_si256(tile.qh[2].as_ptr() as *const __m256i);
        let h3 = _mm256_loadu_si256(tile.qh[3].as_ptr() as *const __m256i);

        let mut iacc0 = _mm256_setzero_si256();
        let mut iacc1 = _mm256_setzero_si256();
        let mut iacc2 = _mm256_setzero_si256();
        let mut iacc3 = _mm256_setzero_si256();

        macro_rules! pair_q5k {
            ($pair:expr, $s0:expr, $s1:expr) => {{
                let x0 = _mm256_loadu_si256(a.qs.as_ptr().add($s0 * 32) as *const __m256i);
                let x1 = _mm256_loadu_si256(a.qs.as_ptr().add($s1 * 32) as *const __m256i);
                let (sc0, sc1) = (row_scales(&tile.sc[$s0]), row_scales(&tile.sc[$s1]));

                macro_rules! row_q5k {
                    ($r:expr, $hi:ident, $iacc:ident) => {{
                        let raw = _mm256_loadu_si256(tile.qs[$pair][$r].as_ptr() as *const __m256i);
                        let q0 = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), q5_hi_bit_at_4_avx2::<$s0>($hi, mask_10));
                        let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>($hi, mask_10));
                        $iacc = _mm256_add_epi32(
                            $iacc,
                            _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_shuffle_epi8(sc0, rs[$r])),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), _mm256_shuffle_epi8(sc1, rs[$r])),
                            ),
                        );
                    }};
                }
                row_q5k!(0, h0, iacc0);
                row_q5k!(1, h1, iacc1);
                row_q5k!(2, h2, iacc2);
                row_q5k!(3, h3, iacc3);
            }};
        }
        pair_q5k!(0, 0, 1);
        pair_q5k!(1, 2, 3);
        pair_q5k!(2, 4, 5);
        pair_q5k!(3, 6, 7);

        let dot4_i32 = hsum4_epi32_avx2(iacc0, iacc1, iacc2, iacc3);
        let bsums128 = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
        let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
        let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
        let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));
        let bias4_i32 = hsum4_epi32_128_fast(
            _mm_madd_epi16(mn0, bsums128),
            _mm_madd_epi16(mn1, bsums128),
            _mm_madd_epi16(mn2, bsums128),
            _mm_madd_epi16(mn3, bsums128),
        );
        let v_ax = _mm_set1_ps(a.d);
        let d_vec = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), v_ax);
        let dm_vec = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)), v_ax);
        acc_f32 = _mm_fnmadd_ps(dm_vec, _mm_cvtepi32_ps(bias4_i32), _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4_i32), acc_f32));
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

/// Block-major contiguous `Q5_K` batched GEMM (`acts_t_flat[b * b_cnt + bi]`) using overflow-safe
/// `2-row x 4-token` AVX2 micro-kernel (`k = 0..4` + `k = 4..8` split in `i16`).
#[inline]
pub fn gemm_tile4_q5k_batch_flat(
    tiles: &[Tile4x256Q5K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    assert!(n_rg * bpr == tiles.len() && out_batch.len() >= n_rg * b_cnt);
    assert!(acts_t_flat.len() >= bpr * b_cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            unsafe { gemm_tile4_q5k_batch_flat_vnni(tiles, bpr, b_cnt, acts_t_flat, out_batch) };
            return;
        }
        if has_avx2_fma_f16c() {
            unsafe { gemm_tile4_q5k_batch_flat_avx2(tiles, bpr, b_cnt, acts_t_flat, out_batch) };
            return;
        }
    }
    let mut tmp = vec![Q8KBlock::default(); bpr];
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            for b in 0..bpr {
                tmp[b] = acts_flat[b * b_cnt + bi];
            }
            out_batch[j * b_cnt + bi] = gemv_tile4_q5k_scalar(rt, &tmp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q5k_batch_flat_avx2(
    tiles: &[Tile4x256Q5K],
    bpr: usize,
    b_cnt: usize,
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }

    let mut wt = [_mm256_setzero_si256(); 32];
    let mut scl = [_mm256_setzero_si256(); 4];

    for b in 0..bpr {
        let act_blk = &acts_t_flat[b * b_cnt..(b + 1) * b_cnt];
        let act_ptr = act_blk.as_ptr();

        for j in 0..n_rg {
            let next = if j + 1 < n_rg {
                Some((j + 1) * bpr + b)
            } else if b + 1 < bpr {
                Some(b + 1)
            } else {
                None
            };
            if let Some(nx) = next {
                let next_ptr = tiles.as_ptr().add(nx) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(128), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(256), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(384), _MM_HINT_T0);
                _mm_prefetch(next_ptr.add(592), _MM_HINT_T0);
            }

            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));

            let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
            let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
            let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
            let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));

            for r in 0..4 {
                let sb = q5_unpack_8_subblocks_avx2(&tile.qs, &tile.qh, r);
                let t = transpose8x8_epi32(sb);
                wt[r * 8..r * 8 + 8].copy_from_slice(&t);
                let s = |i: usize| tile.sc[i][r] as i16;
                scl[r] = _mm256_setr_epi16(
                    s(0), s(0), s(1), s(1), s(2), s(2), s(3), s(3),
                    s(4), s(4), s(5), s(5), s(6), s(6), s(7), s(7),
                );
            }

            let wt_ptr = wt.as_ptr();
            let eval_single = |a: &Q8KBlock, slot: usize, out_rg: &mut [[f32; 4]]| {
                if a.d == 0.0 {
                    return;
                }
                let qp = a.qs.as_ptr();
                let mut x = [_mm256_setzero_si256(); 8];
                for (k, xk) in x.iter_mut().enumerate() {
                    *xk = _mm256_loadu_si256(qp.add(k * 32) as *const __m256i);
                }
                let mut iacc = [_mm256_setzero_si256(); 4];
                for r in 0..4 {
                    let w = &wt[r * 8..r * 8 + 8];
                    let mut sa = _mm256_maddubs_epi16(w[0], x[0]);
                    for k in 1..4 {
                        sa = _mm256_add_epi16(sa, _mm256_maddubs_epi16(w[k], x[k]));
                    }
                    let mut sb = _mm256_maddubs_epi16(w[4], x[4]);
                    for k in 5..8 {
                        sb = _mm256_add_epi16(sb, _mm256_maddubs_epi16(w[k], x[k]));
                    }
                    iacc[r] = _mm256_add_epi32(
                        _mm256_madd_epi16(sa, scl[r]),
                        _mm256_madd_epi16(sb, scl[r]),
                    );
                }
                let u01 = hsum2_epi32_pairs(iacc[0], iacc[1]);
                let u23 = hsum2_epi32_pairs(iacc[2], iacc[3]);
                let dot4_i32 = _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23));
                let bsums128 = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                let bias4_i32 = hsum4_epi32_128_fast(
                    _mm_madd_epi16(mn0, bsums128),
                    _mm_madd_epi16(mn1, bsums128),
                    _mm_madd_epi16(mn2, bsums128),
                    _mm_madd_epi16(mn3, bsums128),
                );
                let v_ax = _mm_set1_ps(a.d);
                let mut cur = _mm_loadu_ps(out_rg[slot].as_ptr());
                cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4_i32), cur);
                cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4_i32), cur);
                _mm_storeu_ps(out_rg[slot].as_mut_ptr(), cur);
            };

            let mut bi = 0usize;
            while bi + 4 <= b_cnt {
                let a0 = &*act_ptr.add(bi);
                let a1 = &*act_ptr.add(bi + 1);
                let a2 = &*act_ptr.add(bi + 2);
                let a3 = &*act_ptr.add(bi + 3);
                if a0.d == 0.0 || a1.d == 0.0 || a2.d == 0.0 || a3.d == 0.0 {
                    for t_idx in bi..bi + 4 {
                        eval_single(&*act_ptr.add(t_idx), t_idx, out_rg);
                    }
                    bi += 4;
                    continue;
                }

                let p0 = a0.qs.as_ptr();
                let p1 = a1.qs.as_ptr();
                let p2 = a2.qs.as_ptr();
                let p3 = a3.qs.as_ptr();

                macro_rules! pair_rows_q5k {
                    ($ra:expr, $rb:expr) => {{
                        let (mut sa0, mut sa1, mut sa2, mut sa3);
                        let (mut sb0, mut sb1, mut sb2, mut sb3);
                        {
                            let x0 = _mm256_loadu_si256(p0 as *const __m256i);
                            let x1 = _mm256_loadu_si256(p1 as *const __m256i);
                            let x2 = _mm256_loadu_si256(p2 as *const __m256i);
                            let x3 = _mm256_loadu_si256(p3 as *const __m256i);
                            let wa = *wt_ptr.add($ra * 8);
                            let wb = *wt_ptr.add($rb * 8);
                            sa0 = _mm256_maddubs_epi16(wa, x0);
                            sa1 = _mm256_maddubs_epi16(wa, x1);
                            sa2 = _mm256_maddubs_epi16(wa, x2);
                            sa3 = _mm256_maddubs_epi16(wa, x3);
                            sb0 = _mm256_maddubs_epi16(wb, x0);
                            sb1 = _mm256_maddubs_epi16(wb, x1);
                            sb2 = _mm256_maddubs_epi16(wb, x2);
                            sb3 = _mm256_maddubs_epi16(wb, x3);
                        }
                        for k in 1..4 {
                            let off = k * 32;
                            let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                            let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                            let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                            let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                            let wa = *wt_ptr.add($ra * 8 + k);
                            let wb = *wt_ptr.add($rb * 8 + k);
                            sa0 = _mm256_add_epi16(sa0, _mm256_maddubs_epi16(wa, x0));
                            sa1 = _mm256_add_epi16(sa1, _mm256_maddubs_epi16(wa, x1));
                            sa2 = _mm256_add_epi16(sa2, _mm256_maddubs_epi16(wa, x2));
                            sa3 = _mm256_add_epi16(sa3, _mm256_maddubs_epi16(wa, x3));
                            sb0 = _mm256_add_epi16(sb0, _mm256_maddubs_epi16(wb, x0));
                            sb1 = _mm256_add_epi16(sb1, _mm256_maddubs_epi16(wb, x1));
                            sb2 = _mm256_add_epi16(sb2, _mm256_maddubs_epi16(wb, x2));
                            sb3 = _mm256_add_epi16(sb3, _mm256_maddubs_epi16(wb, x3));
                        }
                        let mut ia0 = _mm256_madd_epi16(sa0, scl[$ra]);
                        let mut ia1 = _mm256_madd_epi16(sa1, scl[$ra]);
                        let mut ia2 = _mm256_madd_epi16(sa2, scl[$ra]);
                        let mut ia3 = _mm256_madd_epi16(sa3, scl[$ra]);
                        let mut ib0 = _mm256_madd_epi16(sb0, scl[$rb]);
                        let mut ib1 = _mm256_madd_epi16(sb1, scl[$rb]);
                        let mut ib2 = _mm256_madd_epi16(sb2, scl[$rb]);
                        let mut ib3 = _mm256_madd_epi16(sb3, scl[$rb]);

                        {
                            let off = 128usize;
                            let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                            let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                            let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                            let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                            let wa = *wt_ptr.add($ra * 8 + 4);
                            let wb = *wt_ptr.add($rb * 8 + 4);
                            sa0 = _mm256_maddubs_epi16(wa, x0);
                            sa1 = _mm256_maddubs_epi16(wa, x1);
                            sa2 = _mm256_maddubs_epi16(wa, x2);
                            sa3 = _mm256_maddubs_epi16(wa, x3);
                            sb0 = _mm256_maddubs_epi16(wb, x0);
                            sb1 = _mm256_maddubs_epi16(wb, x1);
                            sb2 = _mm256_maddubs_epi16(wb, x2);
                            sb3 = _mm256_maddubs_epi16(wb, x3);
                        }
                        for k in 5..8 {
                            let off = k * 32;
                            let x0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
                            let x1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
                            let x2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
                            let x3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
                            let wa = *wt_ptr.add($ra * 8 + k);
                            let wb = *wt_ptr.add($rb * 8 + k);
                            sa0 = _mm256_add_epi16(sa0, _mm256_maddubs_epi16(wa, x0));
                            sa1 = _mm256_add_epi16(sa1, _mm256_maddubs_epi16(wa, x1));
                            sa2 = _mm256_add_epi16(sa2, _mm256_maddubs_epi16(wa, x2));
                            sa3 = _mm256_add_epi16(sa3, _mm256_maddubs_epi16(wa, x3));
                            sb0 = _mm256_add_epi16(sb0, _mm256_maddubs_epi16(wb, x0));
                            sb1 = _mm256_add_epi16(sb1, _mm256_maddubs_epi16(wb, x1));
                            sb2 = _mm256_add_epi16(sb2, _mm256_maddubs_epi16(wb, x2));
                            sb3 = _mm256_add_epi16(sb3, _mm256_maddubs_epi16(wb, x3));
                        }
                        ia0 = _mm256_add_epi32(ia0, _mm256_madd_epi16(sa0, scl[$ra]));
                        ia1 = _mm256_add_epi32(ia1, _mm256_madd_epi16(sa1, scl[$ra]));
                        ia2 = _mm256_add_epi32(ia2, _mm256_madd_epi16(sa2, scl[$ra]));
                        ia3 = _mm256_add_epi32(ia3, _mm256_madd_epi16(sa3, scl[$ra]));
                        ib0 = _mm256_add_epi32(ib0, _mm256_madd_epi16(sb0, scl[$rb]));
                        ib1 = _mm256_add_epi32(ib1, _mm256_madd_epi16(sb1, scl[$rb]));
                        ib2 = _mm256_add_epi32(ib2, _mm256_madd_epi16(sb2, scl[$rb]));
                        ib3 = _mm256_add_epi32(ib3, _mm256_madd_epi16(sb3, scl[$rb]));
                        (
                            hsum2_epi32_pairs(ia0, ib0),
                            hsum2_epi32_pairs(ia1, ib1),
                            hsum2_epi32_pairs(ia2, ib2),
                            hsum2_epi32_pairs(ia3, ib3),
                        )
                    }};
                }

                let (p01_0, p01_1, p01_2, p01_3) = pair_rows_q5k!(0, 1);
                let (p23_0, p23_1, p23_2, p23_3) = pair_rows_q5k!(2, 3);

                macro_rules! finish_q5k_tok {
                    ($p01:ident, $p23:ident, $a:ident, $slot:expr) => {{
                        let dot4_i32 = _mm_add_epi32(
                            _mm_unpacklo_epi64($p01, $p23),
                            _mm_unpackhi_epi64($p01, $p23),
                        );
                        let bsums128 = _mm_loadu_si128($a.bsums.as_ptr() as *const __m128i);
                        let bias4_i32 = hsum4_epi32_128_fast(
                            _mm_madd_epi16(mn0, bsums128),
                            _mm_madd_epi16(mn1, bsums128),
                            _mm_madd_epi16(mn2, bsums128),
                            _mm_madd_epi16(mn3, bsums128),
                        );
                        let v_ax = _mm_set1_ps($a.d);
                        let o_ptr = out_rg.as_mut_ptr().add($slot) as *mut f32;
                        let mut cur = _mm_loadu_ps(o_ptr);
                        cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4_i32), cur);
                        cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4_i32), cur);
                        _mm_storeu_ps(o_ptr, cur);
                    }};
                }
                finish_q5k_tok!(p01_0, p23_0, a0, bi);
                finish_q5k_tok!(p01_1, p23_1, a1, bi + 1);
                finish_q5k_tok!(p01_2, p23_2, a2, bi + 2);
                finish_q5k_tok!(p01_3, p23_3, a3, bi + 3);
                bi += 4;
            }
            while bi < b_cnt {
                eval_single(&*act_ptr.add(bi), bi, out_rg);
                bi += 1;
            }
        }
    }
}


// ============================================================================
// AVX-512 VNNI (`vpdpbusd` via `avx512vl + avx512vnni`) KERNELS (T16)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_epi32_vnni(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
    let u01 = hsum2_epi32_pairs(v0, v1);
    let u23 = hsum2_epi32_pairs(v2, v3);
    _mm_add_epi32(_mm_unpacklo_epi64(u01, u23), _mm_unpackhi_epi64(u01, u23))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q4_vnni(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (b, tile) in tiles.iter().enumerate() {
        let a = &act[b];
        if a.d == 0.0 {
            continue;
        }
        let mut iacc = [z; 4];
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
            let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
            for (r, acc) in iacc.iter_mut().enumerate() {
                let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                let d0 = _mm256_dpbusd_epi32(z, _mm256_and_si256(raw, mask_0f), x0);
                let d1 = _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), x1);
                let p0 = _mm256_mullo_epi32(d0, _mm256_set1_epi32(tile.sc[s0][r] as i32));
                let p1 = _mm256_mullo_epi32(d1, _mm256_set1_epi32(tile.sc[s1][r] as i32));
                *acc = _mm256_add_epi32(*acc, _mm256_add_epi32(p0, p1));
            }
        }
        let dot4 = hsum4_epi32_vnni(iacc[0], iacc[1], iacc[2], iacc[3]);
        let bs = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        let bias4 = hsum4_epi32_128_fast(
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i)), bs),
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i)), bs),
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i)), bs),
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i)), bs),
        );
        let v_ax = _mm_set1_ps(a.d);
        let d_v = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), v_ax);
        let dm_v = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)), v_ax);
        acc_f32 = _mm_fnmadd_ps(dm_v, _mm_cvtepi32_ps(bias4), _mm_fmadd_ps(d_v, _mm_cvtepi32_ps(dot4), acc_f32));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q4_batch_flat_vnni(
    tiles: &[Tile4x256Q4],
    bpr: usize,
    b_cnt: usize,
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let z = _mm256_setzero_si256();
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    let mut wt = [z; 32];
    let mut scl = [z; 4];

    for b in 0..bpr {
        let act_blk = &acts_t_flat[b * b_cnt..(b + 1) * b_cnt];
        for j in 0..n_rg {
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));
            let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
            let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
            let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
            let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));

            for r in 0..4 {
                let mut sb = [z; 8];
                for pair in 0..4 {
                    let raw = _mm256_loadu_si256(tile.qs[pair][r].as_ptr() as *const __m256i);
                    sb[2 * pair] = _mm256_and_si256(raw, mask_0f);
                    sb[2 * pair + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                }
                wt[r * 8..r * 8 + 8].copy_from_slice(&transpose8x8_epi32(sb));
                scl[r] = _mm256_setr_epi32(
                    tile.sc[0][r] as i32, tile.sc[1][r] as i32, tile.sc[2][r] as i32, tile.sc[3][r] as i32,
                    tile.sc[4][r] as i32, tile.sc[5][r] as i32, tile.sc[6][r] as i32, tile.sc[7][r] as i32,
                );
            }

            let mut bi = 0usize;
            while bi + 2 <= b_cnt {
                let a0 = &act_blk[bi];
                let a1 = &act_blk[bi + 1];
                if a0.d != 0.0 && a1.d != 0.0 {
                    let mut acc0 = [z; 4];
                    let mut acc1 = [z; 4];
                    for k in 0..8 {
                        let x0 = _mm256_loadu_si256(a0.qs.as_ptr().add(k * 32) as *const __m256i);
                        let x1 = _mm256_loadu_si256(a1.qs.as_ptr().add(k * 32) as *const __m256i);
                        for r in 0..4 {
                            let w = wt[r * 8 + k];
                            acc0[r] = _mm256_dpbusd_epi32(acc0[r], w, x0);
                            acc1[r] = _mm256_dpbusd_epi32(acc1[r], w, x1);
                        }
                    }
                    for (t_off, acc) in [(0usize, acc0), (1usize, acc1)] {
                        let a = &act_blk[bi + t_off];
                        let dot4 = hsum4_epi32_vnni(
                            _mm256_mullo_epi32(acc[0], scl[0]),
                            _mm256_mullo_epi32(acc[1], scl[1]),
                            _mm256_mullo_epi32(acc[2], scl[2]),
                            _mm256_mullo_epi32(acc[3], scl[3]),
                        );
                        let bs = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                        let bias4 = hsum4_epi32_128_fast(
                            _mm_madd_epi16(mn0, bs),
                            _mm_madd_epi16(mn1, bs),
                            _mm_madd_epi16(mn2, bs),
                            _mm_madd_epi16(mn3, bs),
                        );
                        let v_ax = _mm_set1_ps(a.d);
                        let o_ptr = out_rg[bi + t_off].as_mut_ptr();
                        let mut cur = _mm_loadu_ps(o_ptr);
                        cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4), cur);
                        cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4), cur);
                        _mm_storeu_ps(o_ptr, cur);
                    }
                    bi += 2;
                    continue;
                }
                break;
            }
            while bi < b_cnt {
                let a = &act_blk[bi];
                if a.d != 0.0 {
                    let mut acc = [z; 4];
                    for k in 0..8 {
                        let x = _mm256_loadu_si256(a.qs.as_ptr().add(k * 32) as *const __m256i);
                        for r in 0..4 {
                            acc[r] = _mm256_dpbusd_epi32(acc[r], wt[r * 8 + k], x);
                        }
                    }
                    let dot4 = hsum4_epi32_vnni(
                        _mm256_mullo_epi32(acc[0], scl[0]),
                        _mm256_mullo_epi32(acc[1], scl[1]),
                        _mm256_mullo_epi32(acc[2], scl[2]),
                        _mm256_mullo_epi32(acc[3], scl[3]),
                    );
                    let bs = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                    let bias4 = hsum4_epi32_128_fast(
                        _mm_madd_epi16(mn0, bs),
                        _mm_madd_epi16(mn1, bs),
                        _mm_madd_epi16(mn2, bs),
                        _mm_madd_epi16(mn3, bs),
                    );
                    let v_ax = _mm_set1_ps(a.d);
                    let o_ptr = out_rg[bi].as_mut_ptr();
                    let mut cur = _mm_loadu_ps(o_ptr);
                    cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4), cur);
                    cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4), cur);
                    _mm_storeu_ps(o_ptr, cur);
                }
                bi += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q4_0_vnni(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let mut v = [_mm_setzero_ps(); 8];
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let (da0, da1) = (a.d[s0], a.d[s1]);
            if da0 == 0.0 && da1 == 0.0 {
                continue;
            }
            let r0 = _mm256_loadu_si256(tile.qs[pair][0].as_ptr() as *const __m256i);
            let r1 = _mm256_loadu_si256(tile.qs[pair][1].as_ptr() as *const __m256i);
            let r2 = _mm256_loadu_si256(tile.qs[pair][2].as_ptr() as *const __m256i);
            let r3 = _mm256_loadu_si256(tile.qs[pair][3].as_ptr() as *const __m256i);
            if da0 != 0.0 {
                let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
                let dot4 = hsum4_epi32_vnni(
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r0, mask_0f), x0),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r1, mask_0f), x0),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r2, mask_0f), x0),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r3, mask_0f), x0),
                );
                let diff4 = _mm_sub_epi32(dot4, _mm_set1_epi32(a.bsums[s0] << 3));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s0].as_ptr() as *const __m128i));
                v[s0] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da0)), _mm_cvtepi32_ps(diff4));
            }
            if da1 != 0.0 {
                let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
                let dot4 = hsum4_epi32_vnni(
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0f), x1),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0f), x1),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r2, 4), mask_0f), x1),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r3, 4), mask_0f), x1),
                );
                let diff4 = _mm_sub_epi32(dot4, _mm_set1_epi32(a.bsums[s1] << 3));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s1].as_ptr() as *const __m128i));
                v[s1] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da1)), _mm_cvtepi32_ps(diff4));
            }
        }
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q4_1_vnni(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let mut v = [_mm_setzero_ps(); 8];
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let (da0, da1) = (a.d[s0], a.d[s1]);
            if da0 == 0.0 && da1 == 0.0 {
                continue;
            }
            let r0 = _mm256_loadu_si256(tile.qs[pair][0].as_ptr() as *const __m256i);
            let r1 = _mm256_loadu_si256(tile.qs[pair][1].as_ptr() as *const __m256i);
            let r2 = _mm256_loadu_si256(tile.qs[pair][2].as_ptr() as *const __m256i);
            let r3 = _mm256_loadu_si256(tile.qs[pair][3].as_ptr() as *const __m256i);
            if da0 != 0.0 {
                let x0 = _mm256_loadu_si256(a.qs.as_ptr().add(s0 * 32) as *const __m256i);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_vnni(
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r0, mask_0f), x0),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r1, mask_0f), x0),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r2, mask_0f), x0),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(r3, mask_0f), x0),
                ));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s0].as_ptr() as *const __m128i));
                let mw = _mm_cvtph_ps(_mm_loadl_epi64(tile.m_f16[s0].as_ptr() as *const __m128i));
                let vda = _mm_set1_ps(da0);
                v[s0] = _mm_fmadd_ps(_mm_mul_ps(dw, vda), dot4, _mm_mul_ps(mw, _mm_mul_ps(vda, _mm_set1_ps(a.bsums[s0] as f32))));
            }
            if da1 != 0.0 {
                let x1 = _mm256_loadu_si256(a.qs.as_ptr().add(s1 * 32) as *const __m256i);
                let dot4 = _mm_cvtepi32_ps(hsum4_epi32_vnni(
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0f), x1),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0f), x1),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r2, 4), mask_0f), x1),
                    _mm256_dpbusd_epi32(z, _mm256_and_si256(_mm256_srli_epi16(r3, 4), mask_0f), x1),
                ));
                let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[s1].as_ptr() as *const __m128i));
                let mw = _mm_cvtph_ps(_mm_loadl_epi64(tile.m_f16[s1].as_ptr() as *const __m128i));
                let vda = _mm_set1_ps(da1);
                v[s1] = _mm_fmadd_ps(_mm_mul_ps(dw, vda), dot4, _mm_mul_ps(mw, _mm_mul_ps(vda, _mm_set1_ps(a.bsums[s1] as f32))));
            }
        }
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q5_0_vnni(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let h0 = _mm256_loadu_si256(tile.qh[0].as_ptr() as *const __m256i);
        let h1 = _mm256_loadu_si256(tile.qh[1].as_ptr() as *const __m256i);
        let h2 = _mm256_loadu_si256(tile.qh[2].as_ptr() as *const __m256i);
        let h3 = _mm256_loadu_si256(tile.qh[3].as_ptr() as *const __m256i);
        let mut v = [_mm_setzero_ps(); 8];
        macro_rules! pair_q5_0_vnni {
            ($pair:expr, $s0:expr, $s1:expr) => {{
                let (da0, da1) = (a.d[$s0], a.d[$s1]);
                if da0 != 0.0 || da1 != 0.0 {
                    let r0 = _mm256_loadu_si256(tile.qs[$pair][0].as_ptr() as *const __m256i);
                    let r1 = _mm256_loadu_si256(tile.qs[$pair][1].as_ptr() as *const __m256i);
                    let r2 = _mm256_loadu_si256(tile.qs[$pair][2].as_ptr() as *const __m256i);
                    let r3 = _mm256_loadu_si256(tile.qs[$pair][3].as_ptr() as *const __m256i);
                    if da0 != 0.0 {
                        let x0 = _mm256_loadu_si256(a.qs.as_ptr().add($s0 * 32) as *const __m256i);
                        let dot4 = hsum4_epi32_vnni(
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(r0, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h0, mask_10)), x0),
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(r1, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h1, mask_10)), x0),
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(r2, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h2, mask_10)), x0),
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(r3, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(h3, mask_10)), x0),
                        );
                        let diff4 = _mm_sub_epi32(dot4, _mm_set1_epi32(a.bsums[$s0] * 16));
                        let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[$s0].as_ptr() as *const __m128i));
                        v[$s0] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da0)), _mm_cvtepi32_ps(diff4));
                    }
                    if da1 != 0.0 {
                        let x1 = _mm256_loadu_si256(a.qs.as_ptr().add($s1 * 32) as *const __m256i);
                        let dot4 = hsum4_epi32_vnni(
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h0, mask_10)), x1),
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h1, mask_10)), x1),
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r2, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h2, mask_10)), x1),
                            _mm256_dpbusd_epi32(z, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r3, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(h3, mask_10)), x1),
                        );
                        let diff4 = _mm_sub_epi32(dot4, _mm_set1_epi32(a.bsums[$s1] * 16));
                        let dw = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16[$s1].as_ptr() as *const __m128i));
                        v[$s1] = _mm_mul_ps(_mm_mul_ps(dw, _mm_set1_ps(da1)), _mm_cvtepi32_ps(diff4));
                    }
                }
            }};
        }
        pair_q5_0_vnni!(0, 0, 1);
        pair_q5_0_vnni!(1, 2, 3);
        pair_q5_0_vnni!(2, 4, 5);
        pair_q5_0_vnni!(3, 6, 7);
        acc_f32 = _mm_add_ps(acc_f32, tree8_ps(&v));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q5k_vnni(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let hs = [
            _mm256_loadu_si256(tile.qh[0].as_ptr() as *const __m256i),
            _mm256_loadu_si256(tile.qh[1].as_ptr() as *const __m256i),
            _mm256_loadu_si256(tile.qh[2].as_ptr() as *const __m256i),
            _mm256_loadu_si256(tile.qh[3].as_ptr() as *const __m256i),
        ];
        let mut iacc = [z; 4];
        macro_rules! pair_q5k_vnni {
            ($pair:expr, $s0:expr, $s1:expr) => {{
                let x0 = _mm256_loadu_si256(a.qs.as_ptr().add($s0 * 32) as *const __m256i);
                let x1 = _mm256_loadu_si256(a.qs.as_ptr().add($s1 * 32) as *const __m256i);
                for r in 0..4 {
                    let raw = _mm256_loadu_si256(tile.qs[$pair][r].as_ptr() as *const __m256i);
                    let q0 = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), q5_hi_bit_at_4_avx2::<$s0>(hs[r], mask_10));
                    let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), q5_hi_bit_at_4_avx2::<$s1>(hs[r], mask_10));
                    let d0 = _mm256_mullo_epi32(_mm256_dpbusd_epi32(z, q0, x0), _mm256_set1_epi32(tile.sc[$s0][r] as i32));
                    let d1 = _mm256_mullo_epi32(_mm256_dpbusd_epi32(z, q1, x1), _mm256_set1_epi32(tile.sc[$s1][r] as i32));
                    iacc[r] = _mm256_add_epi32(iacc[r], _mm256_add_epi32(d0, d1));
                }
            }};
        }
        pair_q5k_vnni!(0, 0, 1);
        pair_q5k_vnni!(1, 2, 3);
        pair_q5k_vnni!(2, 4, 5);
        pair_q5k_vnni!(3, 6, 7);

        let dot4 = hsum4_epi32_vnni(iacc[0], iacc[1], iacc[2], iacc[3]);
        let bs = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        let bias4 = hsum4_epi32_128_fast(
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i)), bs),
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i)), bs),
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i)), bs),
            _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i)), bs),
        );
        let v_ax = _mm_set1_ps(a.d);
        let d_v = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)), v_ax);
        let dm_v = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)), v_ax);
        acc_f32 = _mm_fnmadd_ps(dm_v, _mm_cvtepi32_ps(bias4), _mm_fmadd_ps(d_v, _mm_cvtepi32_ps(dot4), acc_f32));
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q5k_batch_flat_vnni(
    tiles: &[Tile4x256Q5K],
    bpr: usize,
    b_cnt: usize,
    acts_t_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let z = _mm256_setzero_si256();
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    let mut wt = [z; 32];
    let mut scl = [z; 4];

    for b in 0..bpr {
        let act_blk = &acts_t_flat[b * b_cnt..(b + 1) * b_cnt];
        for j in 0..n_rg {
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            let d_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));
            let dm_base = _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i));
            let mn0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[0].as_ptr() as *const __m128i));
            let mn1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[1].as_ptr() as *const __m128i));
            let mn2 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[2].as_ptr() as *const __m128i));
            let mn3 = _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[3].as_ptr() as *const __m128i));

            for r in 0..4 {
                let sb = q5_unpack_8_subblocks_avx2(&tile.qs, &tile.qh, r);
                wt[r * 8..r * 8 + 8].copy_from_slice(&transpose8x8_epi32(sb));
                scl[r] = _mm256_setr_epi32(
                    tile.sc[0][r] as i32, tile.sc[1][r] as i32, tile.sc[2][r] as i32, tile.sc[3][r] as i32,
                    tile.sc[4][r] as i32, tile.sc[5][r] as i32, tile.sc[6][r] as i32, tile.sc[7][r] as i32,
                );
            }

            let mut bi = 0usize;
            while bi + 2 <= b_cnt {
                let a0 = &act_blk[bi];
                let a1 = &act_blk[bi + 1];
                if a0.d != 0.0 && a1.d != 0.0 {
                    let mut acc0 = [z; 4];
                    let mut acc1 = [z; 4];
                    for k in 0..8 {
                        let x0 = _mm256_loadu_si256(a0.qs.as_ptr().add(k * 32) as *const __m256i);
                        let x1 = _mm256_loadu_si256(a1.qs.as_ptr().add(k * 32) as *const __m256i);
                        for r in 0..4 {
                            let w = wt[r * 8 + k];
                            acc0[r] = _mm256_dpbusd_epi32(acc0[r], w, x0);
                            acc1[r] = _mm256_dpbusd_epi32(acc1[r], w, x1);
                        }
                    }
                    for (t_off, acc) in [(0usize, acc0), (1usize, acc1)] {
                        let a = &act_blk[bi + t_off];
                        let dot4 = hsum4_epi32_vnni(
                            _mm256_mullo_epi32(acc[0], scl[0]),
                            _mm256_mullo_epi32(acc[1], scl[1]),
                            _mm256_mullo_epi32(acc[2], scl[2]),
                            _mm256_mullo_epi32(acc[3], scl[3]),
                        );
                        let bs = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                        let bias4 = hsum4_epi32_128_fast(
                            _mm_madd_epi16(mn0, bs),
                            _mm_madd_epi16(mn1, bs),
                            _mm_madd_epi16(mn2, bs),
                            _mm_madd_epi16(mn3, bs),
                        );
                        let v_ax = _mm_set1_ps(a.d);
                        let o_ptr = out_rg[bi + t_off].as_mut_ptr();
                        let mut cur = _mm_loadu_ps(o_ptr);
                        cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4), cur);
                        cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4), cur);
                        _mm_storeu_ps(o_ptr, cur);
                    }
                    bi += 2;
                    continue;
                }
                break;
            }
            while bi < b_cnt {
                let a = &act_blk[bi];
                if a.d != 0.0 {
                    let mut acc = [z; 4];
                    for k in 0..8 {
                        let x = _mm256_loadu_si256(a.qs.as_ptr().add(k * 32) as *const __m256i);
                        for r in 0..4 {
                            acc[r] = _mm256_dpbusd_epi32(acc[r], wt[r * 8 + k], x);
                        }
                    }
                    let dot4 = hsum4_epi32_vnni(
                        _mm256_mullo_epi32(acc[0], scl[0]),
                        _mm256_mullo_epi32(acc[1], scl[1]),
                        _mm256_mullo_epi32(acc[2], scl[2]),
                        _mm256_mullo_epi32(acc[3], scl[3]),
                    );
                    let bs = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
                    let bias4 = hsum4_epi32_128_fast(
                        _mm_madd_epi16(mn0, bs),
                        _mm_madd_epi16(mn1, bs),
                        _mm_madd_epi16(mn2, bs),
                        _mm_madd_epi16(mn3, bs),
                    );
                    let v_ax = _mm_set1_ps(a.d);
                    let o_ptr = out_rg[bi].as_mut_ptr();
                    let mut cur = _mm_loadu_ps(o_ptr);
                    cur = _mm_fmadd_ps(_mm_mul_ps(d_base, v_ax), _mm_cvtepi32_ps(dot4), cur);
                    cur = _mm_fnmadd_ps(_mm_mul_ps(dm_base, v_ax), _mm_cvtepi32_ps(bias4), cur);
                    _mm_storeu_ps(o_ptr, cur);
                }
                bi += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_scale_vec_i32(tile: &Tile4x256Q6, c: usize, r: usize) -> __m256i {
    _mm256_set_m128i(
        _mm_set1_epi32(tile.sc[2 * c + 1][r] as i32),
        _mm_set1_epi32(tile.sc[2 * c][r] as i32),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q6_vnni(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    let c32 = _mm256_set1_epi8(32);
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        if a.d == 0.0 {
            continue;
        }
        let mut iacc = [z; 4];
        for c in 0..8 {
            let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
            let m = _mm256_dpbusd_epi32(z, c32, x);
            for (r, acc) in iacc.iter_mut().enumerate() {
                let d = _mm256_sub_epi32(_mm256_dpbusd_epi32(z, q6_unpack_chunk(tile, c, r), x), m);
                *acc = _mm256_add_epi32(*acc, _mm256_mullo_epi32(d, q6_scale_vec_i32(tile, c, r)));
            }
        }
        let dot4 = hsum4_epi32_vnni(iacc[0], iacc[1], iacc[2], iacc[3]);
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4), acc_f32);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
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
    let n_rg = tiles.len() / bpr;
    let z = _mm256_setzero_si256();
    for o in out_batch.iter_mut().take(n_rg * b_cnt) {
        *o = [0.0; 4];
    }
    let mut q = [z; 32];
    let mut sc = [z; 32];
    let mut sc_row = [z; 4];
    let mut bsums16_stack = [z; 128];
    let mut bsums16_heap: Vec<__m256i> = if b_cnt > 128 { vec![z; b_cnt] } else { Vec::new() };

    for b in 0..bpr {
        let act_blk = &acts_flat[b * b_cnt..(b + 1) * b_cnt];
        let bsums16: &mut [__m256i] = if b_cnt <= 128 {
            &mut bsums16_stack[..b_cnt]
        } else {
            &mut bsums16_heap[..b_cnt]
        };
        for bi in 0..b_cnt {
            bsums16[bi] = if act_blk[bi].d != 0.0 { q8k_bsums16_avx2(&act_blk[bi]) } else { z };
        }
        for j in 0..n_rg {
            let out_rg = &mut out_batch[j * b_cnt..(j + 1) * b_cnt];
            let tile = &tiles[j * bpr + b];
            for c in 0..8 {
                for r in 0..4 {
                    q[c * 4 + r] = q6_unpack_chunk(tile, c, r);
                    sc[c * 4 + r] = q6_scale_vec_i32(tile, c, r);
                }
            }
            for r in 0..4 {
                let mut sr = [0i8; 16];
                for k in 0..16 {
                    sr[k] = tile.sc[k][r];
                }
                sc_row[r] = _mm256_cvtepi8_epi16(_mm_loadu_si128(sr.as_ptr() as *const __m128i));
            }
            let d_tile = _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i));

            for bi in 0..b_cnt {
                let a = &act_blk[bi];
                if a.d == 0.0 {
                    continue;
                }
                let bs = bsums16[bi];
                let mut iacc = [z; 4];
                for c in 0..8 {
                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                    for (r, acc) in iacc.iter_mut().enumerate() {
                        let d = _mm256_dpbusd_epi32(z, q[c * 4 + r], x);
                        *acc = _mm256_add_epi32(*acc, _mm256_mullo_epi32(d, sc[c * 4 + r]));
                    }
                }
                let dot4 = hsum4_epi32_vnni(
                    _mm256_sub_epi32(iacc[0], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[0], bs), 5)),
                    _mm256_sub_epi32(iacc[1], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[1], bs), 5)),
                    _mm256_sub_epi32(iacc[2], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[2], bs), 5)),
                    _mm256_sub_epi32(iacc[3], _mm256_slli_epi32(_mm256_madd_epi16(sc_row[3], bs), 5)),
                );
                let o = out_rg[bi].as_mut_ptr();
                _mm_storeu_ps(o, _mm_fmadd_ps(_mm_mul_ps(d_tile, _mm_set1_ps(a.d)), _mm_cvtepi32_ps(dot4), _mm_loadu_ps(o)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q8_vnni(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let z = _mm256_setzero_si256();
    let mut acc_f32 = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let mut iacc = [z; 4];
        for chunk in 0..8 {
            let x_q = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 32) as *const __m256i);
            let (is0, is1) = (2 * chunk, 2 * chunk + 1);
            for (r, acc) in iacc.iter_mut().enumerate() {
                let w = _mm256_loadu_si256(tile.qs[chunk][r].as_ptr() as *const __m256i);
                let d = _mm256_dpbusd_epi32(z, _mm256_abs_epi8(w), _mm256_sign_epi8(x_q, w));
                let sc32 = _mm256_set_m128i(
                    _mm_set1_epi32(tile.sc[is1][r] as i32),
                    _mm_set1_epi32(tile.sc[is0][r] as i32),
                );
                *acc = _mm256_add_epi32(*acc, _mm256_mullo_epi32(d, sc32));
            }
        }
        let dot4 = hsum4_epi32_vnni(iacc[0], iacc[1], iacc[2], iacc[3]);
        let d_vec = _mm_mul_ps(
            _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            _mm_set1_ps(a.d),
        );
        acc_f32 = _mm_fmadd_ps(d_vec, _mm_cvtepi32_ps(dot4), acc_f32);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc_f32);
    out
}

// ============================================================================
// ARM64 BASELINE ARMv8.0-A NEON KERNELS (T17)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_dot_u8_i8_16(u: uint8x16_t, x: int8x16_t) -> i32 {
    let a = vreinterpretq_s8_u8(u);
    let p_lo = vmull_s8(vget_low_s8(a), vget_low_s8(x));
    let p_hi = vmull_high_s8(a, x);
    let acc = vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p_lo), p_hi);
    vaddvq_s32(acc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_dot_u8_i8_32(u0: uint8x16_t, u1: uint8x16_t, x0: int8x16_t, x1: int8x16_t) -> i32 {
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
unsafe fn neon_dot_i8_i8_16(w: int8x16_t, x: int8x16_t) -> i32 {
    let p_lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    let p_hi = vmull_high_s8(w, x);
    let acc = vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p_lo), p_hi);
    vaddvq_s32(acc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q5_hi_bit_at_4_neon<const S: usize>(hb: uint8x16_t, mask_10: uint8x16_t) -> uint8x16_t {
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

#[cfg(target_arch = "aarch64")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        i += 8;
    }
    while i < n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

#[cfg(target_arch = "aarch64")]
unsafe fn rmsnorm_neon(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let xp = x.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let v0 = vld1q_f32(xp.add(i));
        let v1 = vld1q_f32(xp.add(i + 4));
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
        i += 8;
    }
    while i < n {
        let v0 = vld1q_f32(xp.add(i));
        acc0 = vfmaq_f32(acc0, v0, v0);
        i += 4;
    }
    let ss = vaddvq_f32(vaddq_f32(acc0, acc1)) / (n as f32);
    let v_inv = vdupq_n_f32(1.0 / (ss + eps).sqrt());
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();
    for k in (0..n).step_by(4) {
        let v = vld1q_f32(xp.add(k));
        let w = vld1q_f32(wp.add(k));
        vst1q_f32(op.add(k), vmulq_f32(vmulq_f32(v, v_inv), w));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rmsnorm_inplace_neon(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let xm = x.as_mut_ptr();
    let mut acc = vdupq_n_f32(0.0);
    for i in (0..n).step_by(4) {
        let v = vld1q_f32(xm.add(i));
        acc = vfmaq_f32(acc, v, v);
    }
    let ss = vaddvq_f32(acc) / (n as f32);
    let v_inv = vdupq_n_f32(1.0 / (ss + eps).sqrt());
    let wp = weight.as_ptr();
    for i in (0..n).step_by(4) {
        let v = vld1q_f32(xm.add(i));
        let w = vld1q_f32(wp.add(i));
        vst1q_f32(xm.add(i), vmulq_f32(vmulq_f32(v, v_inv), w));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rope_neox_inplace_neon(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let p_lo = head.as_mut_ptr();
    let p_hi = p_lo.add(half);
    let pc = cos.as_ptr();
    let ps = sin.as_ptr();
    for i in (0..half).step_by(4) {
        let x0 = vld1q_f32(p_lo.add(i));
        let x1 = vld1q_f32(p_hi.add(i));
        let c = vld1q_f32(pc.add(i));
        let s = vld1q_f32(ps.add(i));
        vst1q_f32(p_lo.add(i), vfmsq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(p_hi.add(i), vfmaq_f32(vmulq_f32(x1, c), x0, s));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rope_norm_inplace_neon(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let p = head.as_mut_ptr();
    let pc = cos.as_ptr();
    let ps = sin.as_ptr();
    for i in (0..half).step_by(4) {
        let pair = vld2q_f32(p.add(2 * i));
        let c = vld1q_f32(pc.add(i));
        let s = vld1q_f32(ps.add(i));
        let r0 = vfmsq_f32(vmulq_f32(pair.0, c), pair.1, s);
        let r1 = vfmaq_f32(vmulq_f32(pair.1, c), pair.0, s);
        vst2q_f32(p.add(2 * i), float32x4x2_t(r0, r1));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn relu2_mul_inplace_f32_neon(g: &mut [f32], u: &[f32]) {
    let n = g.len();
    let gp = g.as_mut_ptr();
    let up = u.as_ptr();
    let zero = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let vg = vmaxq_f32(vld1q_f32(gp.add(i)), zero);
        let vu = vld1q_f32(up.add(i));
        vst1q_f32(gp.add(i), vmulq_f32(vmulq_f32(vg, vg), vu));
        i += 4;
    }
    while i < n {
        let v = (*gp.add(i)).max(0.0);
        *gp.add(i) = v * v * *up.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_quant_16_f32(src: *const f32, dst: *mut i8, v_inv: float32x4_t, v_min: float32x4_t, v_max: float32x4_t) -> i16 {
    let f0 = vminq_f32(v_max, vmaxq_f32(v_min, vrndnq_f32(vmulq_f32(vld1q_f32(src), v_inv))));
    let f1 = vminq_f32(v_max, vmaxq_f32(v_min, vrndnq_f32(vmulq_f32(vld1q_f32(src.add(4)), v_inv))));
    let f2 = vminq_f32(v_max, vmaxq_f32(v_min, vrndnq_f32(vmulq_f32(vld1q_f32(src.add(8)), v_inv))));
    let f3 = vminq_f32(v_max, vmaxq_f32(v_min, vrndnq_f32(vmulq_f32(vld1q_f32(src.add(12)), v_inv))));
    let p01 = vqmovn_high_s32(vqmovn_s32(vcvtq_s32_f32(f0)), vcvtq_s32_f32(f1));
    let p23 = vqmovn_high_s32(vqmovn_s32(vcvtq_s32_f32(f2)), vcvtq_s32_f32(f3));
    let b = vqmovn_high_s16(vqmovn_s16(p01), p23);
    vst1q_s8(dst, b);
    vaddlvq_s8(b)
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantize_f32_to_q8k_neon(src: &[f32], dst: &mut [Q8KBlock]) {
    let v_min = vdupq_n_f32(-127.0);
    let v_max = vdupq_n_f32(127.0);
    for (bi, blk) in dst.iter_mut().enumerate() {
        let ptr = src.as_ptr().add(bi * 256);
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        for k in (0..256).step_by(8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(ptr.add(k))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(ptr.add(k + 4))));
        }
        let amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        blk.d = amax / 127.0;
        let v_inv = vdupq_n_f32(127.0 / amax);
        let q_ptr = blk.qs.as_mut_ptr();
        for s in 0..8 {
            let base = ptr.add(s * 32);
            let qb = q_ptr.add(s * 32);
            let s0 = neon_quant_16_f32(base, qb, v_inv, v_min, v_max);
            let s1 = neon_quant_16_f32(base.add(16), qb.add(16), v_inv, v_min, v_max);
            blk.bsums[s] = s0 + s1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantize_f32_to_q8_0_neon(src: &[f32], dst: &mut [Q8_0SuperBlock]) {
    let v_min = vdupq_n_f32(-127.0);
    let v_max = vdupq_n_f32(127.0);
    for (bi, blk) in dst.iter_mut().enumerate() {
        let ptr = src.as_ptr().add(bi * 256);
        let q_ptr = blk.qs.as_mut_ptr();
        for s in 0..8 {
            let base = ptr.add(s * 32);
            let mut vmax0 = vdupq_n_f32(0.0);
            let mut vmax1 = vdupq_n_f32(0.0);
            for k in (0..32).step_by(8) {
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(base.add(k))));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(base.add(k + 4))));
            }
            let amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            if amax == 0.0 {
                blk.d[s] = 0.0;
                blk.bsums[s] = 0;
                blk.qs[s * 32..s * 32 + 32].fill(0);
                continue;
            }
            blk.d[s] = amax / 127.0;
            let v_inv = vdupq_n_f32(127.0 / amax);
            let qb = q_ptr.add(s * 32);
            let s0 = neon_quant_16_f32(base, qb, v_inv, v_min, v_max) as i32;
            let s1 = neon_quant_16_f32(base.add(16), qb.add(16), v_inv, v_min, v_max) as i32;
            blk.bsums[s] = s0 + s1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q4_neon(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
    let m0f = vdupq_n_u8(0x0F);
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let mut isum = [0i32; 4];
        let mut bsum = [0i32; 4];
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let x0_a = vld1q_s8(a.qs.as_ptr().add(s0 * 32));
            let x0_b = vld1q_s8(a.qs.as_ptr().add(s0 * 32 + 16));
            let x1_a = vld1q_s8(a.qs.as_ptr().add(s1 * 32));
            let x1_b = vld1q_s8(a.qs.as_ptr().add(s1 * 32 + 16));
            let (bs0, bs1) = (a.bsums[s0] as i32, a.bsums[s1] as i32);
            for r in 0..4 {
                let rp = tile.qs[pair][r].as_ptr();
                let raw_a = vld1q_u8(rp);
                let raw_b = vld1q_u8(rp.add(16));
                let d0 = neon_dot_u8_i8_32(vandq_u8(raw_a, m0f), vandq_u8(raw_b, m0f), x0_a, x0_b);
                let d1 = neon_dot_u8_i8_32(vshrq_n_u8::<4>(raw_a), vshrq_n_u8::<4>(raw_b), x1_a, x1_b);
                isum[r] += d0 * (tile.sc[s0][r] as i32) + d1 * (tile.sc[s1][r] as i32);
                bsum[r] += (tile.mn[r][s0] as i32) * bs0 + (tile.mn[r][s1] as i32) * bs1;
            }
        }
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let dmin = f16_to_f32(tile.dmin_f16[r]) * a.d;
            sum[r] += d * (isum[r] as f32) - dmin * (bsum[r] as f32);
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q4_0_neon(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let m0f = vdupq_n_u8(0x0F);
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let (da0, da1) = (a.d[s0], a.d[s1]);
            if da0 == 0.0 && da1 == 0.0 {
                continue;
            }
            if da0 != 0.0 {
                let x0_a = vld1q_s8(a.qs.as_ptr().add(s0 * 32));
                let x0_b = vld1q_s8(a.qs.as_ptr().add(s0 * 32 + 16));
                let b0 = a.bsums[s0] * 8;
                for r in 0..4 {
                    let rp = tile.qs[pair][r].as_ptr();
                    let dot = neon_dot_u8_i8_32(vandq_u8(vld1q_u8(rp), m0f), vandq_u8(vld1q_u8(rp.add(16)), m0f), x0_a, x0_b);
                    sum[r] += (f16_to_f32(tile.d_f16[s0][r]) * da0) * ((dot - b0) as f32);
                }
            }
            if da1 != 0.0 {
                let x1_a = vld1q_s8(a.qs.as_ptr().add(s1 * 32));
                let x1_b = vld1q_s8(a.qs.as_ptr().add(s1 * 32 + 16));
                let b1 = a.bsums[s1] * 8;
                for r in 0..4 {
                    let rp = tile.qs[pair][r].as_ptr();
                    let dot = neon_dot_u8_i8_32(vshrq_n_u8::<4>(vld1q_u8(rp)), vshrq_n_u8::<4>(vld1q_u8(rp.add(16))), x1_a, x1_b);
                    sum[r] += (f16_to_f32(tile.d_f16[s1][r]) * da1) * ((dot - b1) as f32);
                }
            }
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q4_1_neon(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let m0f = vdupq_n_u8(0x0F);
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        for pair in 0..4 {
            let (s0, s1) = (2 * pair, 2 * pair + 1);
            let (da0, da1) = (a.d[s0], a.d[s1]);
            if da0 == 0.0 && da1 == 0.0 {
                continue;
            }
            if da0 != 0.0 {
                let x0_a = vld1q_s8(a.qs.as_ptr().add(s0 * 32));
                let x0_b = vld1q_s8(a.qs.as_ptr().add(s0 * 32 + 16));
                let bs0 = a.bsums[s0] as f32;
                for r in 0..4 {
                    let rp = tile.qs[pair][r].as_ptr();
                    let dot = neon_dot_u8_i8_32(vandq_u8(vld1q_u8(rp), m0f), vandq_u8(vld1q_u8(rp.add(16)), m0f), x0_a, x0_b);
                    let dw = f16_to_f32(tile.d_f16[s0][r]);
                    let mw = f16_to_f32(tile.m_f16[s0][r]);
                    sum[r] += (dw * da0) * (dot as f32) + (mw * da0) * bs0;
                }
            }
            if da1 != 0.0 {
                let x1_a = vld1q_s8(a.qs.as_ptr().add(s1 * 32));
                let x1_b = vld1q_s8(a.qs.as_ptr().add(s1 * 32 + 16));
                let bs1 = a.bsums[s1] as f32;
                for r in 0..4 {
                    let rp = tile.qs[pair][r].as_ptr();
                    let dot = neon_dot_u8_i8_32(vshrq_n_u8::<4>(vld1q_u8(rp)), vshrq_n_u8::<4>(vld1q_u8(rp.add(16))), x1_a, x1_b);
                    let dw = f16_to_f32(tile.d_f16[s1][r]);
                    let mw = f16_to_f32(tile.m_f16[s1][r]);
                    sum[r] += (dw * da1) * (dot as f32) + (mw * da1) * bs1;
                }
            }
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q5_0_neon(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
    let m0f = vdupq_n_u8(0x0F);
    let m10 = vdupq_n_u8(0x10);
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        let ha = [
            vld1q_u8(tile.qh[0].as_ptr()),
            vld1q_u8(tile.qh[1].as_ptr()),
            vld1q_u8(tile.qh[2].as_ptr()),
            vld1q_u8(tile.qh[3].as_ptr()),
        ];
        let hb = [
            vld1q_u8(tile.qh[0].as_ptr().add(16)),
            vld1q_u8(tile.qh[1].as_ptr().add(16)),
            vld1q_u8(tile.qh[2].as_ptr().add(16)),
            vld1q_u8(tile.qh[3].as_ptr().add(16)),
        ];
        macro_rules! pair_q5_0_neon {
            ($pair:expr, $s0:expr, $s1:expr) => {{
                let (da0, da1) = (a.d[$s0], a.d[$s1]);
                if da0 != 0.0 {
                    let x0_a = vld1q_s8(a.qs.as_ptr().add($s0 * 32));
                    let x0_b = vld1q_s8(a.qs.as_ptr().add($s0 * 32 + 16));
                    let b0 = a.bsums[$s0] * 16;
                    for r in 0..4 {
                        let rp = tile.qs[$pair][r].as_ptr();
                        let q_a = vorrq_u8(vandq_u8(vld1q_u8(rp), m0f), q5_hi_bit_at_4_neon::<$s0>(ha[r], m10));
                        let q_b = vorrq_u8(vandq_u8(vld1q_u8(rp.add(16)), m0f), q5_hi_bit_at_4_neon::<$s0>(hb[r], m10));
                        let dot = neon_dot_u8_i8_32(q_a, q_b, x0_a, x0_b);
                        sum[r] += (f16_to_f32(tile.d_f16[$s0][r]) * da0) * ((dot - b0) as f32);
                    }
                }
                if da1 != 0.0 {
                    let x1_a = vld1q_s8(a.qs.as_ptr().add($s1 * 32));
                    let x1_b = vld1q_s8(a.qs.as_ptr().add($s1 * 32 + 16));
                    let b1 = a.bsums[$s1] * 16;
                    for r in 0..4 {
                        let rp = tile.qs[$pair][r].as_ptr();
                        let q_a = vorrq_u8(vshrq_n_u8::<4>(vld1q_u8(rp)), q5_hi_bit_at_4_neon::<$s1>(ha[r], m10));
                        let q_b = vorrq_u8(vshrq_n_u8::<4>(vld1q_u8(rp.add(16))), q5_hi_bit_at_4_neon::<$s1>(hb[r], m10));
                        let dot = neon_dot_u8_i8_32(q_a, q_b, x1_a, x1_b);
                        sum[r] += (f16_to_f32(tile.d_f16[$s1][r]) * da1) * ((dot - b1) as f32);
                    }
                }
            }};
        }
        pair_q5_0_neon!(0, 0, 1);
        pair_q5_0_neon!(1, 2, 3);
        pair_q5_0_neon!(2, 4, 5);
        pair_q5_0_neon!(3, 6, 7);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q5k_neon(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    let m0f = vdupq_n_u8(0x0F);
    let m10 = vdupq_n_u8(0x10);
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let ha = [
            vld1q_u8(tile.qh[0].as_ptr()),
            vld1q_u8(tile.qh[1].as_ptr()),
            vld1q_u8(tile.qh[2].as_ptr()),
            vld1q_u8(tile.qh[3].as_ptr()),
        ];
        let hb = [
            vld1q_u8(tile.qh[0].as_ptr().add(16)),
            vld1q_u8(tile.qh[1].as_ptr().add(16)),
            vld1q_u8(tile.qh[2].as_ptr().add(16)),
            vld1q_u8(tile.qh[3].as_ptr().add(16)),
        ];
        let mut isum = [0i32; 4];
        let mut bsum = [0i32; 4];
        macro_rules! pair_q5k_neon {
            ($pair:expr, $s0:expr, $s1:expr) => {{
                let x0_a = vld1q_s8(a.qs.as_ptr().add($s0 * 32));
                let x0_b = vld1q_s8(a.qs.as_ptr().add($s0 * 32 + 16));
                let x1_a = vld1q_s8(a.qs.as_ptr().add($s1 * 32));
                let x1_b = vld1q_s8(a.qs.as_ptr().add($s1 * 32 + 16));
                let (bs0, bs1) = (a.bsums[$s0] as i32, a.bsums[$s1] as i32);
                for r in 0..4 {
                    let rp = tile.qs[$pair][r].as_ptr();
                    let raw_a = vld1q_u8(rp);
                    let raw_b = vld1q_u8(rp.add(16));
                    let q0_a = vorrq_u8(vandq_u8(raw_a, m0f), q5_hi_bit_at_4_neon::<$s0>(ha[r], m10));
                    let q0_b = vorrq_u8(vandq_u8(raw_b, m0f), q5_hi_bit_at_4_neon::<$s0>(hb[r], m10));
                    let q1_a = vorrq_u8(vshrq_n_u8::<4>(raw_a), q5_hi_bit_at_4_neon::<$s1>(ha[r], m10));
                    let q1_b = vorrq_u8(vshrq_n_u8::<4>(raw_b), q5_hi_bit_at_4_neon::<$s1>(hb[r], m10));
                    let d0 = neon_dot_u8_i8_32(q0_a, q0_b, x0_a, x0_b);
                    let d1 = neon_dot_u8_i8_32(q1_a, q1_b, x1_a, x1_b);
                    isum[r] += d0 * (tile.sc[$s0][r] as i32) + d1 * (tile.sc[$s1][r] as i32);
                    bsum[r] += (tile.mn[r][$s0] as i32) * bs0 + (tile.mn[r][$s1] as i32) * bs1;
                }
            }};
        }
        pair_q5k_neon!(0, 0, 1);
        pair_q5k_neon!(1, 2, 3);
        pair_q5k_neon!(2, 4, 5);
        pair_q5k_neon!(3, 6, 7);
        for r in 0..4 {
            let d = f16_to_f32(tile.d_f16[r]) * a.d;
            let dmin = f16_to_f32(tile.dmin_f16[r]) * a.d;
            sum[r] += d * (isum[r] as f32) - dmin * (bsum[r] as f32);
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q6_hi_extract_neon<const C: usize>(hb: uint8x16_t, m03: uint8x16_t) -> uint8x16_t {
    let sh = match C % 4 {
        0 => hb,
        1 => vshrq_n_u8::<2>(hb),
        2 => vshrq_n_u8::<4>(hb),
        3 => vshrq_n_u8::<6>(hb),
        _ => unreachable!(),
    };
    vshlq_n_u8::<4>(vandq_u8(sh, m03))
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q6_neon(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
    let m0f = vdupq_n_u8(0x0F);
    let m03 = vdupq_n_u8(0x03);
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let mut isum = [0i32; 4];
        macro_rules! chunk_q6_neon {
            ($c:expr) => {{
                let xa = vld1q_s8(a.qs.as_ptr().add($c * 32));
                let xb = vld1q_s8(a.qs.as_ptr().add($c * 32 + 16));
                let b32_a = (vaddlvq_s8(xa) as i32) * 32;
                let b32_b = (vaddlvq_s8(xb) as i32) * 32;
                for r in 0..4 {
                    let qlp = tile.ql[$c / 2][r].as_ptr();
                    let qhp = tile.qh[$c / 4][r].as_ptr();
                    let lo_a = if $c % 2 == 0 { vandq_u8(vld1q_u8(qlp), m0f) } else { vshrq_n_u8::<4>(vld1q_u8(qlp)) };
                    let lo_b = if $c % 2 == 0 { vandq_u8(vld1q_u8(qlp.add(16)), m0f) } else { vshrq_n_u8::<4>(vld1q_u8(qlp.add(16))) };
                    let q_a = vorrq_u8(lo_a, q6_hi_extract_neon::<$c>(vld1q_u8(qhp), m03));
                    let q_b = vorrq_u8(lo_b, q6_hi_extract_neon::<$c>(vld1q_u8(qhp.add(16)), m03));
                    let d_a = neon_dot_u8_i8_16(q_a, xa) - b32_a;
                    let d_b = neon_dot_u8_i8_16(q_b, xb) - b32_b;
                    isum[r] += d_a * (tile.sc[2 * $c][r] as i32) + d_b * (tile.sc[2 * $c + 1][r] as i32);
                }
            }};
        }
        chunk_q6_neon!(0);
        chunk_q6_neon!(1);
        chunk_q6_neon!(2);
        chunk_q6_neon!(3);
        chunk_q6_neon!(4);
        chunk_q6_neon!(5);
        chunk_q6_neon!(6);
        chunk_q6_neon!(7);
        for r in 0..4 {
            sum[r] += f16_to_f32(tile.d_f16[r]) * a.d * (isum[r] as f32);
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_q8_neon(tiles: &[Tile4x256Q8], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let mut isum = [0i32; 4];
        for chunk in 0..8 {
            let xa = vld1q_s8(a.qs.as_ptr().add(chunk * 32));
            let xb = vld1q_s8(a.qs.as_ptr().add(chunk * 32 + 16));
            for r in 0..4 {
                let wp = tile.qs[chunk][r].as_ptr();
                let s_lo = neon_dot_i8_i8_16(vld1q_s8(wp), xa);
                let s_hi = neon_dot_i8_i8_16(vld1q_s8(wp.add(16)), xb);
                isum[r] += s_lo * (tile.sc[2 * chunk][r] as i32)
                    + s_hi * (tile.sc[2 * chunk + 1][r] as i32);
            }
        }
        for r in 0..4 {
            sum[r] += f16_to_f32(tile.d_f16[r]) * a.d * (isum[r] as f32);
        }
    }
    sum
}
