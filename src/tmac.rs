//! Native Microsoft BitNet b1.58 (`I2_S` Type-36), `W1.58A8` Per-Vector Integer AVX2,
//! exact `ReLU^2` zero-skipping (`RowMatrixI2S` + `ColumnMajorI2S`), and
//! multiplication-free `T-MAC` (`_mm256_shuffle_epi8` / `vpshufb`) LUT kernels.
//!
//! Pure Rust with runtime-dispatched AVX2+FMA and portable scalar fallback.

use crate::memory::AlignedBytes;
use crate::simd::Q8KBlock;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// 4-Row x 256-Column Native BitNet 1.58-bit Ternary Super-Tile (`256 bytes` = `2.00 bits/weight`).
/// Preserves Microsoft `I2_S` 32-stride interleaving (`half in 0..2`, `row in 0..4`, `gp in 0..32`).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Tile4x256I2S {
    pub qs: [[[u8; 32]; 4]; 2],
}

/// Microsoft BitNet `W1.58A8` Per-Vector Absmax INT8 Activation (`1` float scale for entire vector!).
/// Enables pure-integer inner loops across all 2560 / 6912 dimensions with ZERO float/hadd per block!
#[derive(Clone)]
pub struct ActI8 {
    pub qs: Vec<i8>,
    pub d: f32,
    pub sum_i32: i32,
}

impl ActI8 {
    pub fn new(len: usize) -> Self {
        Self {
            qs: vec![0i8; len],
            d: 0.0,
            sum_i32: 0,
        }
    }

    /// Quantizes `src` using Microsoft BitNet `W1.58A8` absmax scaling (`scale = amax / 127.0`).
    #[inline]
    pub fn quantize_from_f32(&mut self, src: &[f32]) {
        debug_assert_eq!(self.qs.len(), src.len());
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2() {
                unsafe { self.quantize_avx2(src) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::simd::has_neon() {
                unsafe { self.quantize_neon(src) };
                return;
            }
        }
        let mut amax = 0.0f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        if amax == 0.0 {
            self.d = 0.0;
            self.sum_i32 = 0;
            self.qs.fill(0);
            return;
        }
        let d = amax / 127.0;
        let inv = 127.0 / amax;
        let mut sum = 0i32;
        for (dst, &v) in self.qs.iter_mut().zip(src.iter()) {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
            sum += q as i32;
        }
        self.d = d;
        self.sum_i32 = sum;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn quantize_avx2(&mut self, src: &[f32]) {
        let n = src.len();
        let ptr = src.as_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(_mm256_loadu_ps(ptr.add(i)), abs_mask));
            vmax1 = _mm256_max_ps(vmax1, _mm256_and_ps(_mm256_loadu_ps(ptr.add(i + 8)), abs_mask));
            i += 16;
        }
        let vmax = _mm256_max_ps(vmax0, vmax1);
        let hi = _mm256_extractf128_ps(vmax, 1);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
        let m64 = _mm_max_ps(m128, _mm_movehdup_ps(m128));
        let mut amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_movehl_ps(m64, m64)));
        while i < n {
            amax = amax.max((*ptr.add(i)).abs());
            i += 1;
        }
        if amax == 0.0 {
            self.d = 0.0;
            self.sum_i32 = 0;
            self.qs.fill(0);
            return;
        }
        self.d = amax / 127.0;
        let v_inv = _mm256_set1_ps(127.0 / amax);
        let v_min = _mm256_set1_ps(-127.0);
        let v_max = _mm256_set1_ps(127.0);
        let ones16 = _mm256_set1_epi16(1);
        let dst = self.qs.as_mut_ptr();
        let mut sum32 = _mm256_setzero_si256();
        let mut j = 0usize;
        while j + 32 <= n {
            let f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(ptr.add(j)), v_inv), v_min), v_max);
            let f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(ptr.add(j + 8)), v_inv), v_min), v_max);
            let f2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(ptr.add(j + 16)), v_inv), v_min), v_max);
            let f3 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(ptr.add(j + 24)), v_inv), v_min), v_max);
            let i0 = _mm256_cvtps_epi32(f0);
            let i1 = _mm256_cvtps_epi32(f1);
            let i2 = _mm256_cvtps_epi32(f2);
            let i3 = _mm256_cvtps_epi32(f3);
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            // Fix lane order of packs_epi32 -> packs_epi16
            let p01 = _mm256_permute4x64_epi64(p01, 0b11_01_10_00);
            let p23 = _mm256_permute4x64_epi64(p23, 0b11_01_10_00);
            sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(p01, ones16));
            sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(p23, ones16));
            let b = _mm256_packs_epi16(p01, p23);
            let b = _mm256_permute4x64_epi64(b, 0b11_01_10_00);
            _mm256_storeu_si256(dst.add(j) as *mut __m256i, b);
            j += 32;
        }
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
        let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
        let mut total = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1)));
        let inv = 127.0 / amax;
        while j < n {
            let q = ((*ptr.add(j)) * inv).round().clamp(-127.0, 127.0) as i8;
            *dst.add(j) = q;
            total += q as i32;
            j += 1;
        }
        self.sum_i32 = total;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn quantize_neon(&mut self, src: &[f32]) {
        let n = src.len();
        let ptr = src.as_ptr();
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(ptr.add(i))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(ptr.add(i + 4))));
            i += 8;
        }
        let mut amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        while i < n {
            amax = amax.max((*ptr.add(i)).abs());
            i += 1;
        }
        if amax == 0.0 {
            self.d = 0.0;
            self.sum_i32 = 0;
            self.qs.fill(0);
            return;
        }
        self.d = amax / 127.0;
        let inv = 127.0 / amax;
        let v_inv = vdupq_n_f32(inv);
        let v_min = vdupq_n_f32(-127.0);
        let v_max = vdupq_n_f32(127.0);
        let dst = self.qs.as_mut_ptr();
        let mut sum32 = vdupq_n_s32(0);
        let mut j = 0usize;
        while j + 16 <= n {
            let f0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(ptr.add(j)), v_inv), v_min), v_max);
            let f1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(ptr.add(j + 4)), v_inv), v_min), v_max);
            let f2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(ptr.add(j + 8)), v_inv), v_min), v_max);
            let f3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(ptr.add(j + 12)), v_inv), v_min), v_max);
            let i0 = vcvtq_s32_f32(vrndnq_f32(f0));
            let i1 = vcvtq_s32_f32(vrndnq_f32(f1));
            let i2 = vcvtq_s32_f32(vrndnq_f32(f2));
            let i3 = vcvtq_s32_f32(vrndnq_f32(f3));
            let p01 = vqmovn_high_s32(vqmovn_s32(i0), i1);
            let p23 = vqmovn_high_s32(vqmovn_s32(i2), i3);
            let b = vqmovn_high_s16(vqmovn_s16(p01), p23);
            vst1q_s8(dst.add(j), b);
            sum32 = vaddq_s32(sum32, vaddl_s16(vget_low_s16(p01), vget_low_s16(p23)));
            sum32 = vaddq_s32(sum32, vaddl_high_s16(p01, p23));
            j += 16;
        }
        let mut total = vaddvq_s32(sum32);
        while j < n {
            let q = ((*ptr.add(j)) * inv).round().clamp(-127.0, 127.0) as i8;
            *dst.add(j) = q;
            total += q as i32;
            j += 1;
        }
        self.sum_i32 = total;
    }
}

/// Decodes a raw Microsoft `I2_S` tensor buffer (`n_elems / 4 + 32` bytes) into its per-tensor `f32` scale.
#[inline]
pub fn read_i2s_tensor_scale(raw: &[u8], n_elems: usize) -> f32 {
    let packed_size = n_elems / 4;
    if raw.len() >= packed_size + 4 {
        f32::from_le_bytes([
            raw[packed_size],
            raw[packed_size + 1],
            raw[packed_size + 2],
            raw[packed_size + 3],
        ])
    } else {
        1.0
    }
}

/// Exact scalar dequantization of an `I2_S` packed buffer (without trailer) into `f32`.
pub fn dequantize_i2s_slice(raw: &[u8], scale: f32, out: &mut [f32]) {
    let n = out.len();
    assert_eq!(n % 128, 0, "I2_S length {n} must be divisible by 128");
    let n_blocks = n / 128;
    for b in 0..n_blocks {
        let blk = &raw[b * 32..b * 32 + 32];
        let base = b * 128;
        for gp in 0..32 {
            let byte = blk[gp];
            let w0 = ((byte >> 6) & 3) as i32 - 1;
            let w1 = ((byte >> 4) & 3) as i32 - 1;
            let w2 = ((byte >> 2) & 3) as i32 - 1;
            let w3 = (byte & 3) as i32 - 1;
            out[base + gp] = (w0 as f32) * scale;
            out[base + 32 + gp] = (w1 as f32) * scale;
            out[base + 64 + gp] = (w2 as f32) * scale;
            out[base + 96 + gp] = (w3 as f32) * scale;
        }
    }
}

/// Packs a raw `GGML_TYPE_I2_S` tensor (`rows x cols`) directly into 4-row interleaved `Tile4x256I2S`.
pub fn pack_i2s_from_raw(raw: &[u8], rows: usize, cols: usize) -> (AlignedBytes, usize, usize, f32) {
    assert_eq!(cols % 256, 0, "Tile4x256I2S cols ({cols}) must be divisible by 256");
    let n_elems = rows * cols;
    let raw_scale = read_i2s_tensor_scale(raw, n_elems);
    let padded_rows = (rows + 3) & !3;
    let blocks_per_row = cols / 256;
    let n_tiles = (padded_rows / 4) * blocks_per_row;
    let mut data = AlignedBytes::zeroed(n_tiles * std::mem::size_of::<Tile4x256I2S>());
    let tiles = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut Tile4x256I2S, n_tiles)
    };

    let row_bytes = cols / 4;
    for rg in 0..(padded_rows / 4) {
        for b in 0..blocks_per_row {
            let tile = &mut tiles[rg * blocks_per_row + b];
            for r_local in 0..4 {
                let r = rg * 4 + r_local;
                if r < rows {
                    let off = r * row_bytes + b * 64;
                    tile.qs[0][r_local].copy_from_slice(&raw[off..off + 32]);
                    tile.qs[1][r_local].copy_from_slice(&raw[off + 32..off + 64]);
                } else {
                    tile.qs[0][r_local].fill(0x55);
                    tile.qs[1][r_local].fill(0x55);
                }
            }
        }
    }

    (data, padded_rows, blocks_per_row, raw_scale)
}

/// ULTRA-FAST `W1.58A8` 4-Row Integer AVX2 GEMV:
/// ZERO float ops, ZERO `hadd_epi32`, ZERO `bsums` inside the inner loop!
/// Flushes `i16 -> i32` only ONCE every 8 tiles (2048 elements = 2 flushes for 2560-D!),
/// then subtracts `act.sum_i32` and multiplies by `act.d * scale` ONCE at the very end!
#[inline]
pub fn gemv_tile4_i2s_w158a8(tiles: &[Tile4x256I2S], act: &ActI8, scale: f32) -> [f32; 4] {
    if act.d == 0.0 {
        return [0.0; 4];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::has_avx2() {
            return unsafe { gemv_tile4_i2s_w158a8_avx2(tiles, act, scale) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::simd::has_neon() {
            return unsafe { gemv_tile4_i2s_w158a8_neon(tiles, act, scale) };
        }
    }
    let mut iacc = [0i32; 4];
    for (bi, tile) in tiles.iter().enumerate() {
        let base_t = bi * 256;
        for half in 0..2 {
            let base = base_t + half * 128;
            for r in 0..4 {
                let blk = &tile.qs[half][r];
                for gp in 0..32 {
                    let byte = blk[gp];
                    iacc[r] += ((byte >> 6) & 3) as i32 * (act.qs[base + gp] as i32);
                    iacc[r] += ((byte >> 4) & 3) as i32 * (act.qs[base + 32 + gp] as i32);
                    iacc[r] += ((byte >> 2) & 3) as i32 * (act.qs[base + 64 + gp] as i32);
                    iacc[r] += (byte & 3) as i32 * (act.qs[base + 96 + gp] as i32);
                }
            }
        }
    }
    let s = act.d * scale;
    [
        (iacc[0] - act.sum_i32) as f32 * s,
        (iacc[1] - act.sum_i32) as f32 * s,
        (iacc[2] - act.sum_i32) as f32 * s,
        (iacc[3] - act.sum_i32) as f32 * s,
    ]
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemv_tile4_i2s_w158a8_neon(
    tiles: &[Tile4x256I2S],
    act: &ActI8,
    scale: f32,
) -> [f32; 4] {
    let m03 = vdupq_n_u8(0x03);
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    let act_ptr = act.qs.as_ptr();

    for (bi, tile) in tiles.iter().enumerate() {
        let base_t = bi * 256;
        for half in 0..2 {
            let base = base_t + half * 128;
            for chunk in 0..2 {
                let off = chunk * 16;
                let x0 = vld1q_s8(act_ptr.add(base + off));
                let x1 = vld1q_s8(act_ptr.add(base + 32 + off));
                let x2 = vld1q_s8(act_ptr.add(base + 64 + off));
                let x3 = vld1q_s8(act_ptr.add(base + 96 + off));

                macro_rules! step_row_neon {
                    ($r:expr, $acc:ident) => {{
                        let raw = vld1q_u8(tile.qs[half][$r].as_ptr().add(off));
                        let w0 = vreinterpretq_s8_u8(vshrq_n_u8::<6>(raw));
                        let w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(raw), m03));
                        let w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(raw), m03));
                        let w3 = vreinterpretq_s8_u8(vandq_u8(raw, m03));
                        let mut p_lo = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p_lo = vmlal_s8(p_lo, vget_low_s8(w1), vget_low_s8(x1));
                        p_lo = vmlal_s8(p_lo, vget_low_s8(w2), vget_low_s8(x2));
                        p_lo = vmlal_s8(p_lo, vget_low_s8(w3), vget_low_s8(x3));
                        let mut p_hi = vmull_high_s8(w0, x0);
                        p_hi = vmlal_high_s8(p_hi, w1, x1);
                        p_hi = vmlal_high_s8(p_hi, w2, x2);
                        p_hi = vmlal_high_s8(p_hi, w3, x3);
                        $acc = vpadalq_s16($acc, p_lo);
                        $acc = vpadalq_s16($acc, p_hi);
                    }};
                }
                step_row_neon!(0, acc0);
                step_row_neon!(1, acc1);
                step_row_neon!(2, acc2);
                step_row_neon!(3, acc3);
            }
        }
    }

    let s = act.d * scale;
    [
        (vaddvq_s32(acc0) - act.sum_i32) as f32 * s,
        (vaddvq_s32(acc1) - act.sum_i32) as f32 * s,
        (vaddvq_s32(acc2) - act.sum_i32) as f32 * s,
        (vaddvq_s32(acc3) - act.sum_i32) as f32 * s,
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_tile4_i2s_w158a8_avx2(tiles: &[Tile4x256I2S], act: &ActI8, scale: f32) -> [f32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum0 = _mm256_setzero_si256();
    let mut sum1 = _mm256_setzero_si256();
    let mut sum2 = _mm256_setzero_si256();
    let mut sum3 = _mm256_setzero_si256();

    let n = tiles.len();
    let t_ptr = tiles.as_ptr();
    let q_ptr = act.qs.as_ptr();

    let mut bi = 0usize;
    while bi < n {
        // Up to 8 tiles (16 x 128-elem halves = 2048 elements) fit strictly inside i16 without overflow!
        // Max |i16 lane| = 16 * 4 * 508 = 32,512 < 32,767!
        let end = (bi + 8).min(n);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        while bi < end {
            let tile = &*t_ptr.add(bi);
            if bi + 2 < n {
                _mm_prefetch(t_ptr.add(bi + 2) as *const i8, _MM_HINT_T0);
            }
            for half in 0..2 {
                let hp = q_ptr.add(bi * 256 + half * 128);
                let y0 = _mm256_loadu_si256(hp as *const __m256i);
                let y1 = _mm256_loadu_si256(hp.add(32) as *const __m256i);
                let y2 = _mm256_loadu_si256(hp.add(64) as *const __m256i);
                let y3 = _mm256_loadu_si256(hp.add(96) as *const __m256i);

                macro_rules! dot_row {
                    ($r:expr, $acc:ident) => {{
                        let raw = _mm256_loadu_si256(tile.qs[half][$r].as_ptr() as *const __m256i);
                        let p0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03), y0);
                        let p1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03), y1);
                        let p2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03), y2);
                        let p3 = _mm256_maddubs_epi16(_mm256_and_si256(raw, mask_03), y3);
                        $acc = _mm256_add_epi16($acc, _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)));
                    }};
                }
                dot_row!(0, acc0);
                dot_row!(1, acc1);
                dot_row!(2, acc2);
                dot_row!(3, acc3);
            }
            bi += 1;
        }

        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(acc0, ones16));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(acc1, ones16));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(acc2, ones16));
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(acc3, ones16));
    }

    let h01 = _mm256_hadd_epi32(sum0, sum1);
    let h23 = _mm256_hadd_epi32(sum2, sum3);
    let h0123 = _mm256_hadd_epi32(h01, h23);
    let sum4 = _mm_add_epi32(
        _mm256_castsi256_si128(h0123),
        _mm256_extracti128_si256(h0123, 1),
    );
    let signed4 = _mm_sub_epi32(sum4, _mm_set1_epi32(act.sum_i32));
    let f4 = _mm_mul_ps(_mm_cvtepi32_ps(signed4), _mm_set1_ps(act.d * scale));
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), f4);
    out
}

/// ============================================================================
/// Exact `ReLU^2` zero-skipping matrices for BitNet FFN (`w_up` & `w_down`)
/// ============================================================================
/// Because `ReLU^2(g) == 0.0` for ~75% of all 6912 neurons in BitNet b1.58 2B4T,
/// skipping exact `0.0` neurons slashes BOTH `w_up` AND `w_down` RAM reads by ~4x
/// with 0.00000% approximation or quality loss!

/// Row-major `I2_S` matrix (`640 bytes/row` for `cols = 2560`) for exact active-row `w_up` dot products.
#[derive(Clone)]
pub struct RowMatrixI2S {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub scale: f32,
    pub data: AlignedBytes,
}

impl RowMatrixI2S {
    pub fn from_raw(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 128, 0);
        let n_elems = rows * cols;
        let scale = read_i2s_tensor_scale(raw, n_elems);
        let row_bytes = cols / 4;
        let data = AlignedBytes::from_slice(&raw[..rows * row_bytes]);
        Self {
            rows,
            cols,
            row_bytes,
            scale,
            data,
        }
    }

    #[inline]
    pub fn dot_row_w158a8(&self, row: usize, act: &ActI8) -> f32 {
        if act.d == 0.0 {
            return 0.0;
        }
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2() {
                return unsafe { dot_i2s_row_w158a8_avx2(src, act, self.scale) };
            }
        }
        let n_blocks = self.cols / 128;
        let mut acc = 0i32;
        for b in 0..n_blocks {
            let blk = &src[b * 32..b * 32 + 32];
            let base = b * 128;
            for gp in 0..32 {
                let byte = blk[gp];
                acc += ((byte >> 6) & 3) as i32 * (act.qs[base + gp] as i32);
                acc += ((byte >> 4) & 3) as i32 * (act.qs[base + 32 + gp] as i32);
                acc += ((byte >> 2) & 3) as i32 * (act.qs[base + 64 + gp] as i32);
                acc += (byte & 3) as i32 * (act.qs[base + 96 + gp] as i32);
            }
        }
        (acc - act.sum_i32) as f32 * (act.d * self.scale)
    }

    /// Evaluates row `row` against ONLY the active tokens `active_toks`, reading and unpacking
    /// the 2-bit row weights ONCE per chunk of up to 8 active tokens!
    #[inline]
    pub fn dot_row_w158a8_active(
        &self,
        row: usize,
        acts: &[ActI8],
        active_toks: &[usize],
        out_vals: &mut [f32],
    ) {
        let n_act = active_toks.len();
        if n_act == 0 {
            return;
        }
        if n_act == 1 {
            out_vals[0] = self.dot_row_w158a8(row, &acts[active_toks[0]]);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2() {
                let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
                unsafe {
                    dot_i2s_row_w158a8_multi_avx2(src, acts, active_toks, self.scale, out_vals)
                };
                return;
            }
        }
        for (i, &bi) in active_toks.iter().enumerate() {
            out_vals[i] = self.dot_row_w158a8(row, &acts[bi]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i2s_row_w158a8_multi_avx2(
    row_i2s: &[u8],
    acts: &[ActI8],
    active_toks: &[usize],
    scale: f32,
    out_vals: &mut [f32],
) {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let n_blocks = acts[active_toks[0]].qs.len() / 128;
    let w_ptr = row_i2s.as_ptr();
    let n_act = active_toks.len();

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum32_i32(v: __m256i) -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
        _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1)))
    }

    // Compile-time unrolled 4-token loop: all 4 accumulators live strictly in YMM registers (zero spills!)
    let mut off = 0usize;
    while off + 4 <= n_act {
        let a0 = &acts[active_toks[off]];
        let a1 = &acts[active_toks[off + 1]];
        let a2 = &acts[active_toks[off + 2]];
        let a3 = &acts[active_toks[off + 3]];
        let q0 = a0.qs.as_ptr();
        let q1 = a1.qs.as_ptr();
        let q2 = a2.qs.as_ptr();
        let q3 = a3.qs.as_ptr();

        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();
        let mut sum2 = _mm256_setzero_si256();
        let mut sum3 = _mm256_setzero_si256();

        let mut b = 0usize;
        while b < n_blocks {
            let end = (b + 16).min(n_blocks);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();
            while b < end {
                let raw = _mm256_loadu_si256(w_ptr.add(b * 32) as *const __m256i);
                let w0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03);
                let w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03);
                let w2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03);
                let w3 = _mm256_and_si256(raw, mask_03);
                let elem_off = b * 128;

                macro_rules! step_tok {
                    ($qp:ident, $acc:ident) => {{
                        let hp = $qp.add(elem_off);
                        let p0 = _mm256_maddubs_epi16(w0, _mm256_loadu_si256(hp as *const __m256i));
                        let p1 = _mm256_maddubs_epi16(w1, _mm256_loadu_si256(hp.add(32) as *const __m256i));
                        let p2 = _mm256_maddubs_epi16(w2, _mm256_loadu_si256(hp.add(64) as *const __m256i));
                        let p3 = _mm256_maddubs_epi16(w3, _mm256_loadu_si256(hp.add(96) as *const __m256i));
                        $acc = _mm256_add_epi16($acc, _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)));
                    }};
                }
                step_tok!(q0, acc0);
                step_tok!(q1, acc1);
                step_tok!(q2, acc2);
                step_tok!(q3, acc3);
                b += 1;
            }
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(acc0, ones16));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(acc1, ones16));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(acc2, ones16));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(acc3, ones16));
        }

        out_vals[off] = if a0.d == 0.0 { 0.0 } else { (hsum32_i32(sum0) - a0.sum_i32) as f32 * (a0.d * scale) };
        out_vals[off + 1] = if a1.d == 0.0 { 0.0 } else { (hsum32_i32(sum1) - a1.sum_i32) as f32 * (a1.d * scale) };
        out_vals[off + 2] = if a2.d == 0.0 { 0.0 } else { (hsum32_i32(sum2) - a2.sum_i32) as f32 * (a2.d * scale) };
        out_vals[off + 3] = if a3.d == 0.0 { 0.0 } else { (hsum32_i32(sum3) - a3.sum_i32) as f32 * (a3.d * scale) };
        off += 4;
    }

    while off < n_act {
        let a = &acts[active_toks[off]];
        out_vals[off] = if a.d == 0.0 {
            0.0
        } else {
            dot_i2s_row_w158a8_avx2(row_i2s, a, scale)
        };
        off += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i2s_row_w158a8_avx2(row_i2s: &[u8], act: &ActI8, scale: f32) -> f32 {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let mut sum32 = _mm256_setzero_si256();
    let n_blocks = act.qs.len() / 128;
    let w_ptr = row_i2s.as_ptr();
    let q_ptr = act.qs.as_ptr();

    let mut b = 0usize;
    while b < n_blocks {
        let end = (b + 16).min(n_blocks);
        let mut acc16 = _mm256_setzero_si256();
        while b < end {
            let raw = _mm256_loadu_si256(w_ptr.add(b * 32) as *const __m256i);
            let hp = q_ptr.add(b * 128);
            let p0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03), _mm256_loadu_si256(hp as *const __m256i));
            let p1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03), _mm256_loadu_si256(hp.add(32) as *const __m256i));
            let p2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03), _mm256_loadu_si256(hp.add(64) as *const __m256i));
            let p3 = _mm256_maddubs_epi16(_mm256_and_si256(raw, mask_03), _mm256_loadu_si256(hp.add(96) as *const __m256i));
            acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)));
            b += 1;
        }
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(acc16, ones16));
    }

    let s128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
    let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
    let total = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1)));
    (total - act.sum_i32) as f32 * (act.d * scale)
}

/// Column-Major 2-Bit Ternary Matrix (`ColumnMajorI2S`) for exact `ReLU^2` zero-skipping `w_down`.
/// Each column `m in 0..num_cols` stores `col_len` (e.g. 2560) ternary codes `{0=-1, 1=0, 2=+1}`
/// packed in 32-element 8-byte SIMD groups (`col_bytes = col_len / 4 = 640 bytes/col`!):
/// For chunk `c` (`32` elements `32c..32c+32`, `8` bytes `p[0..8]`):
///   - byte `j` (`0..8`) holds `[elem 0+j (bits 7:6), elem 8+j (bits 5:4), elem 16+j (bits 3:2), elem 24+j (bits 1:0)]`
///   -> ONE `u64` load unpacks 32 weights into 4 AVX2 `f32x8` vectors cleanly!
/// Columns of the BitNet `W_down` are summed in fixed ranges of this many columns, and the
/// range sums are added in order. Decode (parallel over ranges) and the batched kernel
/// (parallel over output rows) both use these ranges, so they produce the same bits.
pub const I2S_DOWN_RANGE: usize = 256;

#[derive(Clone)]
pub struct ColumnMajorI2S {
    pub num_cols: usize,
    pub col_len: usize,
    pub col_bytes: usize,
    pub scale: f32,
    pub data: AlignedBytes,
}

impl ColumnMajorI2S {
    /// Transposes a raw row-major `I2_S` tensor (`rows_d x cols_m`, e.g. `2560 x 6912`) into `ColumnMajorI2S`.
    pub fn from_row_major_i2s(raw: &[u8], rows_d: usize, cols_m: usize) -> Self {
        assert_eq!(rows_d % 32, 0);
        assert_eq!(cols_m % 128, 0);
        let scale = read_i2s_tensor_scale(raw, rows_d * cols_m);
        let col_bytes = rows_d / 4;
        let mut data = AlignedBytes::zeroed(cols_m * col_bytes);
        let dst = data.as_mut_slice();
        let row_bytes = cols_m / 4;
        let blocks_per_row = cols_m / 128;

        // Single cache-friendly pass over `rows_d` in chunks of 32 rows (`strip_codes`: 32 x cols_m bytes ~ 220 KB, fits in L2!)
        let mut strip = vec![0u8; 32 * cols_m];
        for r_chunk in 0..(rows_d / 32) {
            for sr in 0..32 {
                let r = r_chunk * 32 + sr;
                let r_src = &raw[r * row_bytes..(r + 1) * row_bytes];
                let r_dst = &mut strip[sr * cols_m..(sr + 1) * cols_m];
                for b in 0..blocks_per_row {
                    let blk = &r_src[b * 32..b * 32 + 32];
                    let base = b * 128;
                    for gp in 0..32 {
                        let byte = blk[gp];
                        r_dst[base + gp] = (byte >> 6) & 3;
                        r_dst[base + 32 + gp] = (byte >> 4) & 3;
                        r_dst[base + 64 + gp] = (byte >> 2) & 3;
                        r_dst[base + 96 + gp] = byte & 3;
                    }
                }
            }
            let c_off = r_chunk * 8;
            for m in 0..cols_m {
                let out_chunk = &mut dst[m * col_bytes + c_off..m * col_bytes + c_off + 8];
                for j in 0..8 {
                    let c0 = strip[j * cols_m + m];
                    let c1 = strip[(8 + j) * cols_m + m];
                    let c2 = strip[(16 + j) * cols_m + m];
                    let c3 = strip[(24 + j) * cols_m + m];
                    out_chunk[j] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
        }

        Self {
            num_cols: cols_m,
            col_len: rows_d,
            col_bytes,
            scale,
            data,
        }
    }

    /// Multi-threaded cache-friendly transpose of raw row-major `I2_S` (`rows_d x cols_m`)
    /// into `ColumnMajorI2S`. Each task owns 128 contiguous columns (exact multiple of 64B cache lines!).
    pub fn from_row_major_i2s_parallel(
        raw: &[u8],
        rows_d: usize,
        cols_m: usize,
        pool: &crate::threadpool::SubCorePool,
    ) -> Self {
        assert_eq!(rows_d % 32, 0);
        assert_eq!(cols_m % 128, 0);
        let scale = read_i2s_tensor_scale(raw, rows_d * cols_m);
        let col_bytes = rows_d / 4;
        let mut data = AlignedBytes::zeroed(cols_m * col_bytes);
        let dst_addr = data.as_mut_ptr() as usize;
        let row_bytes = cols_m / 4;
        let blocks_per_row = cols_m / 128;

        pool.parallel_for(blocks_per_row, |_tid, b| {
            let mut strip = [0u8; 32 * 128];
            let dst_base = (dst_addr as *mut u8).wrapping_add(b * 128 * col_bytes);
            for r_chunk in 0..(rows_d / 32) {
                for sr in 0..32 {
                    let r = r_chunk * 32 + sr;
                    let blk = &raw[r * row_bytes + b * 32..r * row_bytes + b * 32 + 32];
                    let r_dst = &mut strip[sr * 128..(sr + 1) * 128];
                    for gp in 0..32 {
                        let byte = blk[gp];
                        r_dst[gp] = (byte >> 6) & 3;
                        r_dst[32 + gp] = (byte >> 4) & 3;
                        r_dst[64 + gp] = (byte >> 2) & 3;
                        r_dst[96 + gp] = byte & 3;
                    }
                }
                let c_off = r_chunk * 8;
                for m_loc in 0..128 {
                    let out_p = unsafe { dst_base.add(m_loc * col_bytes + c_off) };
                    for j in 0..8 {
                        let c0 = strip[j * 128 + m_loc];
                        let c1 = strip[(8 + j) * 128 + m_loc];
                        let c2 = strip[(16 + j) * 128 + m_loc];
                        let c3 = strip[(24 + j) * 128 + m_loc];
                        unsafe {
                            *out_p.add(j) = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                        }
                    }
                }
            }
        });

        Self {
            num_cols: cols_m,
            col_len: rows_d,
            col_bytes,
            scale,
            data,
        }
    }

    #[inline]
    pub fn axpy_column(&self, col_idx: usize, alpha: f32, y: &mut [f32]) {
        let a = alpha * self.scale;
        let src = &self.data.as_slice()[col_idx * self.col_bytes..(col_idx + 1) * self.col_bytes];
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() {
                unsafe { axpy1_i2s_col_avx2(src, a, &mut y[..self.col_len]) };
                return;
            }
        }
        for c in 0..(self.col_len / 32) {
            let chunk = &src[c * 8..c * 8 + 8];
            let base = c * 32;
            for j in 0..8 {
                let byte = chunk[j];
                y[base + j] += (((byte >> 6) & 3) as i32 - 1) as f32 * a;
                y[base + 8 + j] += (((byte >> 4) & 3) as i32 - 1) as f32 * a;
                y[base + 16 + j] += (((byte >> 2) & 3) as i32 - 1) as f32 * a;
                y[base + 24 + j] += ((byte & 3) as i32 - 1) as f32 * a;
            }
        }
    }

    /// Accumulates 4 active ternary columns simultaneously (`y += sum_{k=0..4} alpha[k] * scale * col[k]`),
    /// reading & writing `y` ONCE per 4 columns (4x lower L1 store-forwarding pressure!).
    #[inline]
    pub fn axpy4_columns(&self, cols: [usize; 4], alphas: [f32; 4], y: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() {
                let sl = self.data.as_slice();
                let cb = self.col_bytes;
                let sc = self.scale;
                let a = [alphas[0] * sc, alphas[1] * sc, alphas[2] * sc, alphas[3] * sc];
                let c0 = &sl[cols[0] * cb..(cols[0] + 1) * cb];
                let c1 = &sl[cols[1] * cb..(cols[1] + 1) * cb];
                let c2 = &sl[cols[2] * cb..(cols[2] + 1) * cb];
                let c3 = &sl[cols[3] * cb..(cols[3] + 1) * cb];
                unsafe { axpy4_i2s_col_avx2([c0, c1, c2, c3], a, &mut y[..self.col_len]) };
                return;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (&self.data, self.col_bytes, self.scale);
        for k in 0..4 {
            self.axpy_column(cols[k], alphas[k], y);
        }
    }

    /// Safe batched exact sparse column accumulation: `proj_batch[bi * col_len ..]` receives
    /// `sum_{m: ffn_batch[bi * num_cols + m] != 0} ffn_batch[bi * num_cols + m] * W[:, m]`.
    pub fn gemm_sparse_batch(
        &self,
        ffn_batch: &[f32],
        b_cnt: usize,
        proj_batch: &mut [f32],
    ) {
        assert_eq!(ffn_batch.len(), b_cnt * self.num_cols);
        assert_eq!(proj_batch.len(), b_cnt * self.col_len);
        unsafe {
            self.gemm_sparse_strip_raw(
                0,
                self.col_len / 32,
                ffn_batch,
                b_cnt,
                proj_batch.as_mut_ptr(),
            );
        }
    }

    /// Disjoint-output-strip exact sparse column accumulation for parallel execution across threads.
    /// Processes output rows `c_start*32 .. c_end*32` for all `b_cnt` tokens simultaneously,
    /// reading & unpacking each active column ONCE across all active tokens and skipping 100% of zeros!
    ///
    /// # Safety
    /// Caller must ensure `proj_ptr` points to a mutable buffer of at least `b_cnt * self.col_len`
    /// floats and no other thread concurrently writes to row range `c_start*32 .. c_end*32`.
    #[inline]
    pub unsafe fn gemm_sparse_strip_raw(
        &self,
        c_start: usize,
        c_end: usize,
        ffn_batch: &[f32],
        b_cnt: usize,
        proj_ptr: *mut f32,
    ) {
        let d = self.col_len;
        let row_start = c_start * 32;
        let row_cnt = (c_end - c_start) * 32;
        for bi in 0..b_cnt {
            std::ptr::write_bytes(proj_ptr.add(bi * d + row_start), 0, row_cnt);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() {
                gemm_sparse_strip_i2s_avx2(
                    self.data.as_slice(),
                    self.num_cols,
                    d,
                    self.col_bytes,
                    self.scale,
                    c_start,
                    c_end,
                    ffn_batch,
                    b_cnt,
                    proj_ptr,
                );
                return;
            }
        }

        let sl = self.data.as_slice();
        let mut local = vec![0.0f32; row_cnt];
        for bi in 0..b_cnt {
            for r0 in (0..self.num_cols).step_by(I2S_DOWN_RANGE) {
                local.fill(0.0);
                for m in r0..(r0 + I2S_DOWN_RANGE).min(self.num_cols) {
                    let v = ffn_batch[bi * self.num_cols + m];
                    if v == 0.0 {
                        continue;
                    }
                    let col = &sl[m * self.col_bytes..(m + 1) * self.col_bytes];
                    let a = v * self.scale;
                    for c in c_start..c_end {
                        let chunk = &col[c * 8..c * 8 + 8];
                        let dst = &mut local[(c - c_start) * 32..(c - c_start) * 32 + 32];
                        for j in 0..8 {
                            let byte = chunk[j];
                            dst[j] += (((byte >> 6) & 3) as i32 - 1) as f32 * a;
                            dst[8 + j] += (((byte >> 4) & 3) as i32 - 1) as f32 * a;
                            dst[16 + j] += (((byte >> 2) & 3) as i32 - 1) as f32 * a;
                            dst[24 + j] += ((byte & 3) as i32 - 1) as f32 * a;
                        }
                    }
                }
                let out = std::slice::from_raw_parts_mut(proj_ptr.add(bi * d + row_start), row_cnt);
                for (o, v) in out.iter_mut().zip(&local) {
                    *o += v;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_sparse_strip_i2s_avx2(
    data: &[u8],
    num_cols: usize,
    col_len: usize,
    col_bytes: usize,
    scale: f32,
    c_start: usize,
    c_end: usize,
    ffn_batch: &[f32],
    b_cnt: usize,
    proj_ptr: *mut f32,
) {
    let mask_03 = _mm_set1_epi8(0x03);
    let one32 = _mm256_set1_epi32(1);
    let base_ptr = data.as_ptr();
    let ffn_ptr = ffn_batch.as_ptr();
    let strip_chunks = c_end - c_start;
    let strip_rows = strip_chunks * 32;

    // L1d-resident local tile (`32 tokens x 128 rows = 16 KB` when strip_rows <= 128,
    // or `16 tokens x 256 rows = 16 KB`): processes pp32 in ONE single column sweep with zero DTLB misses!
    let tile_b = if strip_rows <= 128 { 32usize } else { 16usize };
    let mut local_y_stack = [0.0f32; 32 * 128];
    let mut local_y_heap;
    let local_y: &mut [f32] = if tile_b * strip_rows <= local_y_stack.len() {
        &mut local_y_stack[..tile_b * strip_rows]
    } else {
        local_y_heap = vec![0.0f32; tile_b * strip_rows];
        &mut local_y_heap
    };
    let ly_ptr = local_y.as_mut_ptr();

    let mut b_off = 0usize;
    while b_off < b_cnt {
        let b_chunk = (b_cnt - b_off).min(tile_b);
        local_y[..b_chunk * strip_rows].fill(0.0);
        let mut active = [(0usize, 0.0f32); 32];

        let mut dirty = false;
        for m in 0..num_cols {
            if dirty && m % I2S_DOWN_RANGE == 0 {
                flush_i2s_tile(local_y, b_chunk, strip_rows, proj_ptr, b_off, col_len, c_start * 32);
                dirty = false;
            }
            let mut n_act = 0usize;
            for k in 0..b_chunk {
                let v = *ffn_ptr.add((b_off + k) * num_cols + m);
                if v != 0.0 {
                    active[n_act] = (k, v * scale);
                    n_act += 1;
                }
            }
            if n_act == 0 {
                continue;
            }
            dirty = true;
            let cp = base_ptr.add(m * col_bytes);
            if m + 1 < num_cols {
                _mm_prefetch(
                    base_ptr.add((m + 1) * col_bytes + c_start * 8) as *const i8,
                    _MM_HINT_T0,
                );
            }
            for lc in 0..strip_chunks {
                let c = c_start + lc;
                let raw = _mm_loadl_epi64(cp.add(c * 8) as *const __m128i);
                let w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 6), mask_03)),
                    one32,
                ));
                let w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_03)),
                    one32,
                ));
                let w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 2), mask_03)),
                    one32,
                ));
                let w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_cvtepu8_epi32(_mm_and_si128(raw, mask_03)),
                    one32,
                ));

                let lc_off = lc * 32;
                let mut i = 0usize;
                while i + 4 <= n_act {
                    let (k0, a0) = *active.get_unchecked(i);
                    let (k1, a1) = *active.get_unchecked(i + 1);
                    let (k2, a2) = *active.get_unchecked(i + 2);
                    let (k3, a3) = *active.get_unchecked(i + 3);
                    let va0 = _mm256_set1_ps(a0);
                    let va1 = _mm256_set1_ps(a1);
                    let va2 = _mm256_set1_ps(a2);
                    let va3 = _mm256_set1_ps(a3);
                    let d0 = ly_ptr.add(k0 * strip_rows + lc_off);
                    let d1 = ly_ptr.add(k1 * strip_rows + lc_off);
                    let d2 = ly_ptr.add(k2 * strip_rows + lc_off);
                    let d3 = ly_ptr.add(k3 * strip_rows + lc_off);
                    _mm256_storeu_ps(d0, _mm256_fmadd_ps(w0, va0, _mm256_loadu_ps(d0)));
                    _mm256_storeu_ps(d1, _mm256_fmadd_ps(w0, va1, _mm256_loadu_ps(d1)));
                    _mm256_storeu_ps(d2, _mm256_fmadd_ps(w0, va2, _mm256_loadu_ps(d2)));
                    _mm256_storeu_ps(d3, _mm256_fmadd_ps(w0, va3, _mm256_loadu_ps(d3)));
                    _mm256_storeu_ps(d0.add(8), _mm256_fmadd_ps(w1, va0, _mm256_loadu_ps(d0.add(8))));
                    _mm256_storeu_ps(d1.add(8), _mm256_fmadd_ps(w1, va1, _mm256_loadu_ps(d1.add(8))));
                    _mm256_storeu_ps(d2.add(8), _mm256_fmadd_ps(w1, va2, _mm256_loadu_ps(d2.add(8))));
                    _mm256_storeu_ps(d3.add(8), _mm256_fmadd_ps(w1, va3, _mm256_loadu_ps(d3.add(8))));
                    _mm256_storeu_ps(d0.add(16), _mm256_fmadd_ps(w2, va0, _mm256_loadu_ps(d0.add(16))));
                    _mm256_storeu_ps(d1.add(16), _mm256_fmadd_ps(w2, va1, _mm256_loadu_ps(d1.add(16))));
                    _mm256_storeu_ps(d2.add(16), _mm256_fmadd_ps(w2, va2, _mm256_loadu_ps(d2.add(16))));
                    _mm256_storeu_ps(d3.add(16), _mm256_fmadd_ps(w2, va3, _mm256_loadu_ps(d3.add(16))));
                    _mm256_storeu_ps(d0.add(24), _mm256_fmadd_ps(w3, va0, _mm256_loadu_ps(d0.add(24))));
                    _mm256_storeu_ps(d1.add(24), _mm256_fmadd_ps(w3, va1, _mm256_loadu_ps(d1.add(24))));
                    _mm256_storeu_ps(d2.add(24), _mm256_fmadd_ps(w3, va2, _mm256_loadu_ps(d2.add(24))));
                    _mm256_storeu_ps(d3.add(24), _mm256_fmadd_ps(w3, va3, _mm256_loadu_ps(d3.add(24))));
                    i += 4;
                }
                while i < n_act {
                    let (k0, a0) = *active.get_unchecked(i);
                    let va0 = _mm256_set1_ps(a0);
                    let d0 = ly_ptr.add(k0 * strip_rows + lc_off);
                    _mm256_storeu_ps(d0, _mm256_fmadd_ps(w0, va0, _mm256_loadu_ps(d0)));
                    _mm256_storeu_ps(d0.add(8), _mm256_fmadd_ps(w1, va0, _mm256_loadu_ps(d0.add(8))));
                    _mm256_storeu_ps(d0.add(16), _mm256_fmadd_ps(w2, va0, _mm256_loadu_ps(d0.add(16))));
                    _mm256_storeu_ps(d0.add(24), _mm256_fmadd_ps(w3, va0, _mm256_loadu_ps(d0.add(24))));
                    i += 1;
                }
            }
        }

        if dirty {
            flush_i2s_tile(local_y, b_chunk, strip_rows, proj_ptr, b_off, col_len, c_start * 32);
        }
        b_off += b_chunk;
    }
}

/// Adds one range's sums (`local_y`, `b_chunk` tokens x `strip_rows`) onto `proj` and clears them.
#[inline]
unsafe fn flush_i2s_tile(
    local_y: &mut [f32],
    b_chunk: usize,
    strip_rows: usize,
    proj_ptr: *mut f32,
    b_off: usize,
    col_len: usize,
    row_start: usize,
) {
    for k in 0..b_chunk {
        let dst = std::slice::from_raw_parts_mut(proj_ptr.add((b_off + k) * col_len + row_start), strip_rows);
        let src = &mut local_y[k * strip_rows..(k + 1) * strip_rows];
        for (d, v) in dst.iter_mut().zip(src.iter_mut()) {
            *d += *v;
            *v = 0.0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy1_i2s_col_avx2(col: &[u8], alpha: f32, y: &mut [f32]) {
    let mask_03 = _mm_set1_epi8(0x03);
    let one32 = _mm256_set1_epi32(1);
    let va = _mm256_set1_ps(alpha);
    let n_chunks = y.len() / 32;
    let cp = col.as_ptr();
    let yp = y.as_mut_ptr();
    for c in 0..n_chunks {
        let raw = _mm_loadl_epi64(cp.add(c * 8) as *const __m128i);
        let w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 6), mask_03)), one32));
        let w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_03)), one32));
        let w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 2), mask_03)), one32));
        let w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(raw, mask_03)), one32));
        let dst = yp.add(c * 32);
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(w0, va, _mm256_loadu_ps(dst)));
        _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(w1, va, _mm256_loadu_ps(dst.add(8))));
        _mm256_storeu_ps(dst.add(16), _mm256_fmadd_ps(w2, va, _mm256_loadu_ps(dst.add(16))));
        _mm256_storeu_ps(dst.add(24), _mm256_fmadd_ps(w3, va, _mm256_loadu_ps(dst.add(24))));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy4_i2s_col_avx2(cols: [&[u8]; 4], alphas: [f32; 4], y: &mut [f32]) {
    let mask_03 = _mm_set1_epi8(0x03);
    let one32 = _mm256_set1_epi32(1);
    let a0 = _mm256_set1_ps(alphas[0]);
    let a1 = _mm256_set1_ps(alphas[1]);
    let a2 = _mm256_set1_ps(alphas[2]);
    let a3 = _mm256_set1_ps(alphas[3]);
    let n_chunks = y.len() / 32;
    let p0 = cols[0].as_ptr();
    let p1 = cols[1].as_ptr();
    let p2 = cols[2].as_ptr();
    let p3 = cols[3].as_ptr();
    let yp = y.as_mut_ptr();

    for c in 0..n_chunks {
        let off = c * 8;
        let dst = yp.add(c * 32);
        let mut y0 = _mm256_loadu_ps(dst);
        let mut y1 = _mm256_loadu_ps(dst.add(8));
        let mut y2 = _mm256_loadu_ps(dst.add(16));
        let mut y3 = _mm256_loadu_ps(dst.add(24));

        macro_rules! accum_i2s {
            ($p:ident, $va:ident) => {{
                let raw = _mm_loadl_epi64($p.add(off) as *const __m128i);
                let w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 6), mask_03)), one32));
                let w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_03)), one32));
                let w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 2), mask_03)), one32));
                let w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(raw, mask_03)), one32));
                y0 = _mm256_fmadd_ps(w0, $va, y0);
                y1 = _mm256_fmadd_ps(w1, $va, y1);
                y2 = _mm256_fmadd_ps(w2, $va, y2);
                y3 = _mm256_fmadd_ps(w3, $va, y3);
            }};
        }

        accum_i2s!(p0, a0);
        accum_i2s!(p1, a1);
        accum_i2s!(p2, a2);
        accum_i2s!(p3, a3);

        _mm256_storeu_ps(dst, y0);
        _mm256_storeu_ps(dst.add(8), y1);
        _mm256_storeu_ps(dst.add(16), y2);
        _mm256_storeu_ps(dst.add(24), y3);
    }
}

/// Scalar reference GEMV for `Tile4x256I2S` over `Q8KBlock` (100% exact verification oracle).
pub fn gemv_tile4_i2s_scalar(tiles: &[Tile4x256I2S], act: &[Q8KBlock], scale: f32) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        let act_sum: i32 = a.bsums.iter().map(|&v| v as i32).sum();
        for r in 0..4 {
            let mut acc = 0i32;
            for half in 0..2 {
                let base = half * 128;
                let blk = &tile.qs[half][r];
                for gp in 0..32 {
                    let byte = blk[gp];
                    acc += ((byte >> 6) & 3) as i32 * (a.qs[base + gp] as i32);
                    acc += ((byte >> 4) & 3) as i32 * (a.qs[base + 32 + gp] as i32);
                    acc += ((byte >> 2) & 3) as i32 * (a.qs[base + 64 + gp] as i32);
                    acc += (byte & 3) as i32 * (a.qs[base + 96 + gp] as i32);
                }
            }
            sum[r] += ((acc - act_sum) as f32) * a.d;
        }
    }
    for v in &mut sum {
        *v *= scale;
    }
    sum
}

/// High-speed 4-row register-blocked AVX2 BitNet `I2_S` GEMV (`Q8KBlock` interface).
#[inline]
pub fn gemv_tile4_i2s(tiles: &[Tile4x256I2S], act: &[Q8KBlock], scale: f32) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::has_avx2_fma() {
            return unsafe { gemv_tile4_i2s_avx2(tiles, act, scale) };
        }
    }
    gemv_tile4_i2s_scalar(tiles, act, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_tile4_i2s_avx2(tiles: &[Tile4x256I2S], act: &[Q8KBlock], scale: f32) -> [f32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let mut fsum = _mm_setzero_ps();

    let n = tiles.len();
    let t_ptr = tiles.as_ptr();
    let a_ptr = act.as_ptr();

    for bi in 0..n {
        let a = &*a_ptr.add(bi);
        if a.d == 0.0 {
            continue;
        }
        let tile = &*t_ptr.add(bi);
        if bi + 1 < n {
            _mm_prefetch(t_ptr.add(bi + 1) as *const i8, _MM_HINT_T0);
        }

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let q_ptr = a.qs.as_ptr();
        for half in 0..2 {
            let hp = q_ptr.add(half * 128);
            let y0 = _mm256_loadu_si256(hp as *const __m256i);
            let y1 = _mm256_loadu_si256(hp.add(32) as *const __m256i);
            let y2 = _mm256_loadu_si256(hp.add(64) as *const __m256i);
            let y3 = _mm256_loadu_si256(hp.add(96) as *const __m256i);

            macro_rules! dot_row_128 {
                ($r:expr, $acc:ident) => {{
                    let raw = _mm256_loadu_si256(tile.qs[half][$r].as_ptr() as *const __m256i);
                    let w0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03);
                    let w2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03);
                    let w3 = _mm256_and_si256(raw, mask_03);
                    let p0 = _mm256_maddubs_epi16(w0, y0);
                    let p1 = _mm256_maddubs_epi16(w1, y1);
                    let p2 = _mm256_maddubs_epi16(w2, y2);
                    let p3 = _mm256_maddubs_epi16(w3, y3);
                    $acc = _mm256_add_epi16($acc, _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)));
                }};
            }

            dot_row_128!(0, acc0);
            dot_row_128!(1, acc1);
            dot_row_128!(2, acc2);
            dot_row_128!(3, acc3);
        }

        let i0 = _mm256_madd_epi16(acc0, ones16);
        let i1 = _mm256_madd_epi16(acc1, ones16);
        let i2 = _mm256_madd_epi16(acc2, ones16);
        let i3 = _mm256_madd_epi16(acc3, ones16);

        let h01 = _mm256_hadd_epi32(i0, i1);
        let h23 = _mm256_hadd_epi32(i2, i3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let sum4 = _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256(h0123, 1),
        );

        let act_sum = (a.bsums[0] as i32)
            + (a.bsums[1] as i32)
            + (a.bsums[2] as i32)
            + (a.bsums[3] as i32)
            + (a.bsums[4] as i32)
            + (a.bsums[5] as i32)
            + (a.bsums[6] as i32)
            + (a.bsums[7] as i32);
        let signed4 = _mm_sub_epi32(sum4, _mm_set1_epi32(act_sum));
        fsum = _mm_fmadd_ps(_mm_cvtepi32_ps(signed4), _mm_set1_ps(a.d), fsum);
    }

    fsum = _mm_mul_ps(fsum, _mm_set1_ps(scale));
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), fsum);
    out
}

/// Batched GEMM for `Tile4x256I2S`: reads the ternary weights ONCE across `B` prompt/speculative tokens!
pub fn gemm_tile4_i2s_batch(
    tiles: &[Tile4x256I2S],
    acts: &[&[Q8KBlock]],
    scale: f32,
    out: &mut [[f32; 4]],
) {
    let b = acts.len();
    for item in out.iter_mut().take(b) {
        *item = [0.0; 4];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::has_avx2_fma() && b >= 2 {
            unsafe { gemm_tile4_i2s_batch_avx2(tiles, acts, scale, out) };
            return;
        }
    }
    for bi in 0..b {
        out[bi] = gemv_tile4_i2s(tiles, acts[bi], scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tile4_i2s_batch_avx2(
    tiles: &[Tile4x256I2S],
    acts: &[&[Q8KBlock]],
    scale: f32,
    out: &mut [[f32; 4]],
) {
    let b = acts.len();
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let v_scale = _mm_set1_ps(scale);

    let mut bi_off = 0usize;
    while bi_off < b {
        let chunk = (b - bi_off).min(4);
        let mut fsums = [_mm_setzero_ps(); 4];

        for (blk_idx, tile) in tiles.iter().enumerate() {
            for half in 0..2 {
                let raw0 = _mm256_loadu_si256(tile.qs[half][0].as_ptr() as *const __m256i);
                let raw1 = _mm256_loadu_si256(tile.qs[half][1].as_ptr() as *const __m256i);
                let raw2 = _mm256_loadu_si256(tile.qs[half][2].as_ptr() as *const __m256i);
                let raw3 = _mm256_loadu_si256(tile.qs[half][3].as_ptr() as *const __m256i);

                let w0 = [
                    _mm256_and_si256(_mm256_srli_epi16(raw0, 6), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw0, 2), mask_03),
                    _mm256_and_si256(raw0, mask_03),
                ];
                let w1 = [
                    _mm256_and_si256(_mm256_srli_epi16(raw1, 6), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw1, 2), mask_03),
                    _mm256_and_si256(raw1, mask_03),
                ];
                let w2 = [
                    _mm256_and_si256(_mm256_srli_epi16(raw2, 6), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw2, 2), mask_03),
                    _mm256_and_si256(raw2, mask_03),
                ];
                let w3 = [
                    _mm256_and_si256(_mm256_srli_epi16(raw3, 6), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask_03),
                    _mm256_and_si256(_mm256_srli_epi16(raw3, 2), mask_03),
                    _mm256_and_si256(raw3, mask_03),
                ];

                for k in 0..chunk {
                    let a = &acts[bi_off + k][blk_idx];
                    if a.d == 0.0 {
                        continue;
                    }
                    let hp = a.qs.as_ptr().add(half * 128);
                    let y0 = _mm256_loadu_si256(hp as *const __m256i);
                    let y1 = _mm256_loadu_si256(hp.add(32) as *const __m256i);
                    let y2 = _mm256_loadu_si256(hp.add(64) as *const __m256i);
                    let y3 = _mm256_loadu_si256(hp.add(96) as *const __m256i);

                    let a0 = _mm256_add_epi16(
                        _mm256_add_epi16(_mm256_maddubs_epi16(w0[0], y0), _mm256_maddubs_epi16(w0[1], y1)),
                        _mm256_add_epi16(_mm256_maddubs_epi16(w0[2], y2), _mm256_maddubs_epi16(w0[3], y3)),
                    );
                    let a1 = _mm256_add_epi16(
                        _mm256_add_epi16(_mm256_maddubs_epi16(w1[0], y0), _mm256_maddubs_epi16(w1[1], y1)),
                        _mm256_add_epi16(_mm256_maddubs_epi16(w1[2], y2), _mm256_maddubs_epi16(w1[3], y3)),
                    );
                    let a2 = _mm256_add_epi16(
                        _mm256_add_epi16(_mm256_maddubs_epi16(w2[0], y0), _mm256_maddubs_epi16(w2[1], y1)),
                        _mm256_add_epi16(_mm256_maddubs_epi16(w2[2], y2), _mm256_maddubs_epi16(w2[3], y3)),
                    );
                    let a3 = _mm256_add_epi16(
                        _mm256_add_epi16(_mm256_maddubs_epi16(w3[0], y0), _mm256_maddubs_epi16(w3[1], y1)),
                        _mm256_add_epi16(_mm256_maddubs_epi16(w3[2], y2), _mm256_maddubs_epi16(w3[3], y3)),
                    );

                    let i0 = _mm256_madd_epi16(a0, ones16);
                    let i1 = _mm256_madd_epi16(a1, ones16);
                    let i2 = _mm256_madd_epi16(a2, ones16);
                    let i3 = _mm256_madd_epi16(a3, ones16);
                    let h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(i0, i1), _mm256_hadd_epi32(i2, i3));
                    let sum4 = _mm_add_epi32(
                        _mm256_castsi256_si128(h0123),
                        _mm256_extracti128_si256(h0123, 1),
                    );
                    let half_bsum = if half == 0 {
                        (a.bsums[0] as i32) + (a.bsums[1] as i32) + (a.bsums[2] as i32) + (a.bsums[3] as i32)
                    } else {
                        (a.bsums[4] as i32) + (a.bsums[5] as i32) + (a.bsums[6] as i32) + (a.bsums[7] as i32)
                    };
                    let signed4 = _mm_sub_epi32(sum4, _mm_set1_epi32(half_bsum));
                    fsums[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(signed4), _mm_set1_ps(a.d), fsums[k]);
                }
            }
        }

        for k in 0..chunk {
            let scaled = _mm_mul_ps(fsums[k], v_scale);
            _mm_storeu_ps(out[bi_off + k].as_mut_ptr(), scaled);
        }
        bi_off += chunk;
    }
}

/// High-speed `W1.58A8` batched multi-row-group GEMM for native BitNet `Tile4x256I2S`.
/// Unpacks each 2-bit weight row ONCE per 8 tokens and flushes `i16 -> i32` only every 8 tiles
/// (`2048` elements) — exact match with single-token `gemv_tile4_i2s_w158a8`.
#[inline]
pub fn gemm_tile4_i2s_w158a8_batch_multi(
    tiles: &[Tile4x256I2S],
    bpr: usize,
    acts: &[ActI8],
    scale: f32,
    out: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let b_cnt = acts.len();
    debug_assert_eq!(n_rg * bpr, tiles.len());
    debug_assert!(out.len() >= n_rg * b_cnt);

    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::has_avx2() && b_cnt >= 2 {
            unsafe { gemm_tile4_i2s_w158a8_batch_avx2(tiles, bpr, acts, scale, out) };
            return;
        }
    }
    for j in 0..n_rg {
        let rt = &tiles[j * bpr..(j + 1) * bpr];
        for bi in 0..b_cnt {
            out[j * b_cnt + bi] = gemv_tile4_i2s_w158a8(rt, &acts[bi], scale);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_tile4_i2s_w158a8_batch_avx2(
    tiles: &[Tile4x256I2S],
    bpr: usize,
    acts: &[ActI8],
    scale: f32,
    out: &mut [[f32; 4]],
) {
    let n_rg = tiles.len() / bpr;
    let b_cnt = acts.len();
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum32_i32(v: __m256i) -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
        _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1)))
    }

    for j in 0..n_rg {
        let rt = tiles.as_ptr().add(j * bpr);
        let rt_slice = std::slice::from_raw_parts(rt, bpr);
        let out_rg = &mut out[j * b_cnt..(j + 1) * b_cnt];

        // Compile-time unrolled 1-row x 4-token loop:
        // 4 acc16 + 4 unpacked weights + 4 scratch = 12 YMM regs, ZERO stack spills!
        let mut bi_off = 0usize;
        while bi_off + 4 <= b_cnt {
            let a0 = &acts[bi_off];
            let a1 = &acts[bi_off + 1];
            let a2 = &acts[bi_off + 2];
            let a3 = &acts[bi_off + 3];
            let q0 = a0.qs.as_ptr();
            let q1 = a1.qs.as_ptr();
            let q2 = a2.qs.as_ptr();
            let q3 = a3.qs.as_ptr();

            for r in 0..4 {
                let mut sum0 = _mm256_setzero_si256();
                let mut sum1 = _mm256_setzero_si256();
                let mut sum2 = _mm256_setzero_si256();
                let mut sum3 = _mm256_setzero_si256();

                let mut bi = 0usize;
                while bi < bpr {
                    let end = (bi + 8).min(bpr);
                    let mut acc0 = _mm256_setzero_si256();
                    let mut acc1 = _mm256_setzero_si256();
                    let mut acc2 = _mm256_setzero_si256();
                    let mut acc3 = _mm256_setzero_si256();
                    while bi < end {
                        let tile = &*rt.add(bi);
                        if bi + 2 < bpr {
                            _mm_prefetch(rt.add(bi + 2) as *const i8, _MM_HINT_T0);
                        }
                        for half in 0..2 {
                            let raw = _mm256_loadu_si256(tile.qs[half][r].as_ptr() as *const __m256i);
                            let w0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03);
                            let w1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03);
                            let w2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03);
                            let w3 = _mm256_and_si256(raw, mask_03);
                            let elem_off = bi * 256 + half * 128;

                            macro_rules! step_tok {
                                ($qp:ident, $acc:ident) => {{
                                    let hp = $qp.add(elem_off);
                                    let p0 = _mm256_maddubs_epi16(w0, _mm256_loadu_si256(hp as *const __m256i));
                                    let p1 = _mm256_maddubs_epi16(w1, _mm256_loadu_si256(hp.add(32) as *const __m256i));
                                    let p2 = _mm256_maddubs_epi16(w2, _mm256_loadu_si256(hp.add(64) as *const __m256i));
                                    let p3 = _mm256_maddubs_epi16(w3, _mm256_loadu_si256(hp.add(96) as *const __m256i));
                                    $acc = _mm256_add_epi16($acc, _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)));
                                }};
                            }
                            step_tok!(q0, acc0);
                            step_tok!(q1, acc1);
                            step_tok!(q2, acc2);
                            step_tok!(q3, acc3);
                        }
                        bi += 1;
                    }
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(acc0, ones16));
                    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(acc1, ones16));
                    sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(acc2, ones16));
                    sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(acc3, ones16));
                }

                out_rg[bi_off][r] = if a0.d == 0.0 { 0.0 } else { (hsum32_i32(sum0) - a0.sum_i32) as f32 * (a0.d * scale) };
                out_rg[bi_off + 1][r] = if a1.d == 0.0 { 0.0 } else { (hsum32_i32(sum1) - a1.sum_i32) as f32 * (a1.d * scale) };
                out_rg[bi_off + 2][r] = if a2.d == 0.0 { 0.0 } else { (hsum32_i32(sum2) - a2.sum_i32) as f32 * (a2.d * scale) };
                out_rg[bi_off + 3][r] = if a3.d == 0.0 { 0.0 } else { (hsum32_i32(sum3) - a3.sum_i32) as f32 * (a3.d * scale) };
            }
            bi_off += 4;
        }

        while bi_off < b_cnt {
            out_rg[bi_off] = if acts[bi_off].d == 0.0 {
                [0.0; 4]
            } else {
                gemv_tile4_i2s_w158a8_avx2(rt_slice, &acts[bi_off], scale)
            };
            bi_off += 1;
        }
    }
}

/// ============================================================================
/// GENUINE AVX2 MULTIPLICATION-FREE `T-MAC` (`_mm256_shuffle_epi8`) LUT KERNEL
/// ============================================================================
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct TMacLutPair {
    pub lut_hi: [i8; 16],
    pub lut_lo: [i8; 16],
}

pub fn build_tmac_luts(act: &[Q8KBlock], out_luts: &mut Vec<TMacLutPair>) {
    out_luts.clear();
    out_luts.reserve(act.len() * 128);
    for a in act {
        for half in 0..2 {
            let base = half * 128;
            for pair_kind in 0..2 {
                let off0 = base + pair_kind * 64;
                let off1 = off0 + 32;
                for gp in 0..32 {
                    let a0 = a.qs[off0 + gp] as i16;
                    let a1 = a.qs[off1 + gp] as i16;
                    let mut lut_hi = [0i8; 16];
                    let mut lut_lo = [0i8; 16];
                    for c0 in 0..3usize {
                        let w0 = (c0 as i16) - 1;
                        for c1 in 0..3usize {
                            let w1 = (c1 as i16) - 1;
                            let val = w0 * a0 + w1 * a1;
                            let idx = (c0 << 2) | c1;
                            let hi = val >> 1;
                            let lo = val - (hi << 1);
                            lut_hi[idx] = hi as i8;
                            lut_lo[idx] = lo as i8;
                        }
                    }
                    out_luts.push(TMacLutPair { lut_hi, lut_lo });
                }
            }
        }
    }
}

/// Evaluates 4 rows of `Tile4x256I2S` using ZERO multiply instructions via AVX2 `_mm256_shuffle_epi8` (`vpshufb`)!
pub fn gemv_tile4_tmac_lut(
    tiles: &[Tile4x256I2S],
    act: &[Q8KBlock],
    luts: &[TMacLutPair],
    scale: f32,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::has_avx2() {
            return unsafe { gemv_tile4_tmac_lut_avx2(tiles, act, luts, scale) };
        }
    }
    let mut sum = [0.0f32; 4];
    for (bi, (tile, a)) in tiles.iter().zip(act.iter()).enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let lut_base = bi * 128;
        let mut iacc = [0i32; 4];
        for half in 0..2 {
            let h_lut_hi = &luts[lut_base + half * 64..lut_base + half * 64 + 32];
            let h_lut_lo = &luts[lut_base + half * 64 + 32..lut_base + half * 64 + 64];
            for r in 0..4 {
                let blk = &tile.qs[half][r];
                let mut row_acc = 0i32;
                for gp in 0..32 {
                    let byte = blk[gp];
                    let nib_hi = ((byte >> 4) & 0x0F) as usize;
                    let nib_lo = (byte & 0x0F) as usize;
                    let v0 = ((h_lut_hi[gp].lut_hi[nib_hi] as i32) << 1)
                        + (h_lut_hi[gp].lut_lo[nib_hi] as i32);
                    let v1 = ((h_lut_lo[gp].lut_hi[nib_lo] as i32) << 1)
                        + (h_lut_lo[gp].lut_lo[nib_lo] as i32);
                    row_acc += v0 + v1;
                }
                iacc[r] += row_acc;
            }
        }
        for r in 0..4 {
            sum[r] += (iacc[r] as f32) * a.d;
        }
    }
    for v in &mut sum {
        *v *= scale;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_tile4_tmac_lut_avx2(
    tiles: &[Tile4x256I2S],
    act: &[Q8KBlock],
    luts: &[TMacLutPair],
    scale: f32,
) -> [f32; 4] {
    // True hardware `_mm_shuffle_epi8` (PSHUFB) across all 4 rows simultaneously with ZERO multiply instructions!
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut sum = [0.0f32; 4];
    for (bi, (tile, a)) in tiles.iter().zip(act.iter()).enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let lut_base = bi * 128;
        let mut acc16 = _mm_setzero_si128(); // lanes 0..4 hold row 0..4 sums!
        for half in 0..2 {
            let h_hi = &luts[lut_base + half * 64..lut_base + half * 64 + 32];
            let h_lo = &luts[lut_base + half * 64 + 32..lut_base + half * 64 + 64];
            for gp in 0..32 {
                let b0 = tile.qs[half][0][gp];
                let b1 = tile.qs[half][1][gp];
                let b2 = tile.qs[half][2][gp];
                let b3 = tile.qs[half][3][gp];
                let packed = _mm_setr_epi8(
                    b0 as i8, b1 as i8, b2 as i8, b3 as i8,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                );
                let idx_hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);
                let idx_lo = _mm_and_si128(packed, mask_0f);

                // 4-row parallel PSHUFB lookup (zero MUL!) for high-nibble pair + low-nibble pair
                let l0_hi = _mm_loadu_si128(h_hi[gp].lut_hi.as_ptr() as *const __m128i);
                let l0_lo = _mm_loadu_si128(h_hi[gp].lut_lo.as_ptr() as *const __m128i);
                let r0_hi = _mm_cvtepi8_epi16(_mm_shuffle_epi8(l0_hi, idx_hi));
                let r0_lo = _mm_cvtepi8_epi16(_mm_shuffle_epi8(l0_lo, idx_hi));
                let v0 = _mm_add_epi16(_mm_slli_epi16(r0_hi, 1), r0_lo);

                let l1_hi = _mm_loadu_si128(h_lo[gp].lut_hi.as_ptr() as *const __m128i);
                let l1_lo = _mm_loadu_si128(h_lo[gp].lut_lo.as_ptr() as *const __m128i);
                let r1_hi = _mm_cvtepi8_epi16(_mm_shuffle_epi8(l1_hi, idx_lo));
                let r1_lo = _mm_cvtepi8_epi16(_mm_shuffle_epi8(l1_lo, idx_lo));
                let v1 = _mm_add_epi16(_mm_slli_epi16(r1_hi, 1), r1_lo);

                acc16 = _mm_add_epi16(acc16, _mm_add_epi16(v0, v1));
            }
        }
        let mut tmp = [0i16; 8];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, acc16);
        for r in 0..4 {
            sum[r] += (tmp[r] as f32) * a.d;
        }
    }
    for v in &mut sum {
        *v *= scale;
    }
    sum
}
