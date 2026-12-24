//! Kernels for quantized weights and float vectors: AVX2, AVX-512 VNNI, NEON and a scalar version of
//! each, picked at run time. No external code, only `core::arch` intrinsics.
//!
//! `tiles` has one weight layout per GGUF format and `matrix` the type the engine works with; `q4k`,
//! `q4_0`, `q5`, `q6k`, `q8`, `q2k_q3k` and `iq` hold the kernels of each format, all SIMD versions of
//! a kernel next to each other; `lanes` has the weight order some x86 kernels share, `arm` the ARM ones.

use crate::gguf::{dequantize_row_slice, f16_to_f32, f32_to_f16, unpack_q4k_scales, GgmlType};
use crate::iq_fast::{gemv_iq2u_scalar, gemv_iq3u_scalar, Tile4x256IQ1U, Tile4x256IQ2U, Tile4x256IQ3U};
use crate::memory::AlignedBytes;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
use std::sync::atomic::{AtomicU8, Ordering};

mod activations;
#[cfg(target_arch = "aarch64")]
mod arm;
mod attention;
mod iq;
mod lanes;
mod matrix;
mod q2k_q3k;
mod q4_0;
mod q4k;
mod q5;
mod q6k;
mod q8;
mod rows;
mod sketch;
mod tiles;
mod util;
mod vector;

pub use activations::*;
#[cfg(target_arch = "aarch64")]
pub(crate) use arm::*;
pub use attention::*;
pub use iq::*;
pub(crate) use lanes::*;
pub use matrix::*;
pub use q2k_q3k::*;
pub use q4_0::*;
pub use q4k::*;
pub use q5::*;
pub use q6k::*;
pub use q8::*;
pub use rows::*;
pub use sketch::*;
pub use tiles::*;
pub use util::*;
pub use vector::*;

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
