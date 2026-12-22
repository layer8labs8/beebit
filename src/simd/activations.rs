//! Quantization of activations to 8 bits (`Q8_K` and `Q8_0` blocks).

use super::*;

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
pub(super) unsafe fn transpose_q8k_subblocks_avx2(src: &Q8KBlock, dst: &mut Q8KBlock) {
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
pub(super) unsafe fn quantize_f32_to_q8k_avx2(src: &[f32], dst: &mut [Q8KBlock]) {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q8k_bsums16_avx2(a: &Q8KBlock) -> __m256i {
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
pub(super) unsafe fn quantize_f32_to_q8_0_avx2(src: &[f32], dst: &mut [Q8_0SuperBlock]) {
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn neon_quant_16_f32(src: *const f32, dst: *mut i8, v_inv: float32x4_t, v_min: float32x4_t, v_max: float32x4_t) -> i16 {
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
pub(super) unsafe fn quantize_f32_to_q8k_neon(src: &[f32], dst: &mut [Q8KBlock]) {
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
pub(super) unsafe fn quantize_f32_to_q8_0_neon(src: &[f32], dst: &mut [Q8_0SuperBlock]) {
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
