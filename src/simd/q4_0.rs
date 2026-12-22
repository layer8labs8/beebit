//! `Q4_0` and `Q4_1` kernels.

use super::*;

// ------------------------------------------------------------------------------------------
// Native Q4_0 tiles (`Tile4x256Q4_0`) + 32-element Q8_0 activations (`Q8_0SuperBlock`).
// Matches llama.cpp `ggml_vec_dot_q4_0_q8_0` mathematically: 8 independent activation scales
// per 256 elements + exact original GGUF FP16 weight scales with zero scale requantization.
// ------------------------------------------------------------------------------------------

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
pub(super) unsafe fn gemv_tile4_q4_0_avx2(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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

/// Register-blocked transposed `2-row x 4-token` AVX2 GEMM for native `Tile4x256Q4_0`.
/// Transposes both weight nibbles and `Q8_0SuperBlock` activations across 8 sub-blocks so all 8
/// sub-block dots accumulate in 16-bit (`max |lane| = 30720 < 32767`, no overflow) and then
/// scale all 8 sub-blocks simultaneously in a single 256-bit FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q4_0_batch_flat_avx2(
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
pub(super) unsafe fn gemv_tile4_q4_1_avx2(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemm_tile4_q4_1_batch_flat_avx2(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q4_0_vnni(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemv_tile4_q4_1_vnni(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn gemv_tile4_q4_0_neon(tiles: &[Tile4x256Q4_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemv_tile4_q4_1_neon(tiles: &[Tile4x256Q4_1], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
