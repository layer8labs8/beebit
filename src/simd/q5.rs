//! `Q5_0`, `Q5_1` and `Q5_K` kernels.

use super::*;

// ------------------------------------------------------------------------------------------
// Native Q5_0 (`Tile4x256Q5_0`, 704 B) kernels; those of Q5_K (`Tile4x256Q5K`, 720 B) are at the end and use
// the lane order of `lanes` on x86.
// Unsigned 5-bit q in 0..=31 => max(maddubs(q, x)) = 31*128*2 = 7,936.
// Summing 8 k-steps in i16 would overflow (63,488 > 32,767), so batched GEMM splits k=0..4
// and k=4..8 into two i16 accumulators (<= 31,744 each), widens both via madd_epi16, and adds in i32.
// ------------------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q5_unpack_8_subblocks_avx2(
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

/// Adds the `Q5_1` part of 4 dot products that `Q5_0` tiles leave out: `offset * sum(x)` per
/// sub-block, activation `bi` of `b_cnt` in block-major order. Decode and batch share it, so both
/// give the same bits.
#[inline]
pub(super) fn add_q5_1_offsets(off: &[[[f32; 4]; 8]], acts: &[Q8_0SuperBlock], b_cnt: usize, bi: usize, out: &mut [f32; 4]) {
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
        return gemv_q80_arm(tiles, act);
    }
    gemv_tile4_q5_0_scalar(tiles, act)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q5_0_avx2(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q80_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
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
pub(super) unsafe fn gemm_tile4_q5_0_batch_flat_avx2(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q5_0_vnni(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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

/// Scalar reference for [`gemv_tile4_q5k`]: exact `Q5_K x Q8_K` dot product.
pub fn gemv_tile4_q5k_scalar(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    for (tile, a) in tiles.iter().zip(act.iter()) {
        if a.d == 0.0 {
            continue;
        }
        for r in 0..4 {
            let (mut isum, mut bsum) = (0i32, 0i32);
            for s in 0..8 {
                let dot: i32 = (0..32).map(|e| tile.q(s, r, e) as i32 * a.qs[32 * s + e] as i32).sum();
                isum += dot * tile.sc[s][r] as i32;
                bsum += tile.mn[r][s] as i32 * a.bsums[s] as i32;
            }
            let (d, dmin) = (f16_to_f32(tile.d_f16[r]) * a.d, f16_to_f32(tile.dmin_f16[r]) * a.d);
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
        return gemv_q8k_arm(tiles, act);
    }
    gemv_tile4_q5k_scalar(tiles, act)
}

/// Packs one GGUF block into row `r` of `tile`.
pub(super) fn q5k_pack_row(blk: &[u8], tile: &mut Tile4x256Q5K, r: usize) {
    let (qh, qs) = (&blk[16..48], &blk[48..176]);
    tile.d_f16[r] = u16::from_le_bytes([blk[0], blk[1]]);
    tile.dmin_f16[r] = u16::from_le_bytes([blk[2], blk[3]]);
    let (sc, mn) = unpack_q4k_scales(&blk[4..16]);
    for s in 0..8 {
        tile.sc[s][r] = sc[s];
    }
    tile.mn[r] = mn;
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 checked, the lengths are those of the slices above.
        return unsafe { q5k_pack_row_avx2(qh, qs, tile, r) };
    }
    for s in 0..8 {
        for e in 0..32 {
            let ([at, lo], [j, hi]) = Tile4x256Q5K::place(s, r, e);
            let n = (qs[s / 2 * 32 + e] >> (4 * (s % 2))) & 0x0F;
            let b = &mut tile.qs.as_flattened_mut().as_flattened_mut()[at];
            *b = *b & !(0x0F << lo) | n << lo;
            let b = &mut tile.qh[r][j];
            *b = *b & !(1 << hi) | ((qh[e] >> s) & 1) << hi;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q5k_pack_row_avx2(qh: &[u8], qs: &[u8], tile: &mut Tile4x256Q5K, r: usize) {
    assert!(qh.len() == 32 && qs.len() == 128);
    let (m0f, one) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(1));
    let hb = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);
    let (mut low, mut high) = ([[_mm256_setzero_si256(); 4]; 2], _mm256_setzero_si256());
    for h in 0..2 {
        let (mut l, mut b) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
        for k in 0..4 {
            let s = 4 * h + k;
            let raw = _mm256_loadu_si256(qs.as_ptr().add(s / 2 * 32) as *const __m256i);
            l[k] = _mm256_and_si256(if s % 2 == 0 { raw } else { _mm256_srli_epi16::<4>(raw) }, m0f);
            b[k] = _mm256_and_si256(_mm256_srl_epi16(hb, _mm_cvtsi32_si128(s as i32)), one);
        }
        low[h] = transpose4_avx2(l);
        for (j, v) in transpose4_avx2(b).into_iter().enumerate() {
            high = _mm256_or_si256(high, _mm256_sll_epi16(v, _mm_cvtsi32_si128((h + 2 * j) as i32)));
        }
    }
    let row = &mut tile.qs.as_flattened_mut().as_flattened_mut()[128 * r..][..128];
    store4_avx2(&low, row.try_into().expect("128 bytes"));
    _mm256_storeu_si256(tile.qh[r].as_mut_ptr() as *mut __m256i, high);
}

/// The values of half `h` of row `r` by lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q5k_values_avx2(tile: &Tile4x256Q5K, r: usize, h: usize) -> [__m256i; 4] {
    let (m0f, m10) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x10));
    let p = (tile.qs.as_ptr() as *const u8).add(128 * r + 32 * h);
    let (a, b) = (_mm256_loadu_si256(p as *const __m256i), _mm256_loadu_si256(p.add(64) as *const __m256i));
    let c = _mm256_loadu_si256(tile.qh[r].as_ptr() as *const __m256i);
    let c = if h == 0 { c } else { _mm256_srli_epi16::<1>(c) };
    let f = |lo: __m256i, hi: __m256i| _mm256_or_si256(_mm256_and_si256(lo, m0f), _mm256_and_si256(hi, m10));
    [
        f(a, _mm256_slli_epi16::<4>(c)),
        f(_mm256_srli_epi16::<4>(a), _mm256_slli_epi16::<2>(c)),
        f(b, c),
        f(_mm256_srli_epi16::<4>(b), _mm256_srli_epi16::<2>(c)),
    ]
}

/// The scales of half `h` of row `r`; every 32-bit lane holds its sub-block's scale twice as i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q5k_scales_avx2(tile: &Tile4x256Q5K, r: usize, h: usize) -> __m256i {
    let sc = _mm256_broadcastsi128_si256(_mm_loadu_si128(tile.sc[4 * h].as_ptr() as *const __m128i));
    let first = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -1, 0, -1, 4, -1, 4, -1, 8, -1, 8, -1, 12, -1, 12, -1));
    _mm256_shuffle_epi8(sc, _mm256_add_epi16(first, _mm256_set1_epi16(r as i16)))
}

/// Scaled sums of one half row. 8 products are at most `8 * 31 * 127` and fit in i16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q5k_dot_avx2(q: &[__m256i; 4], x: &[__m256i; 4], scale: __m256i) -> __m256i {
    let a = _mm256_add_epi16(_mm256_maddubs_epi16(q[0], x[0]), _mm256_maddubs_epi16(q[1], x[1]));
    let b = _mm256_add_epi16(_mm256_maddubs_epi16(q[2], x[2]), _mm256_maddubs_epi16(q[3], x[3]));
    _mm256_madd_epi16(_mm256_add_epi16(a, b), scale)
}

/// Scaled sums of two rows (`[h][j]` values, `[h]` scales) for the four tokens `x`: `[row a, row b]` as two
/// pairs of partial sums per token. Every loaded vector is used more than once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q5k_dot_2x4_avx2(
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
struct Q5kMins {
    d: __m128,
    dmin: __m128,
    mn: [__m128i; 4],
}

#[cfg(target_arch = "x86_64")]
impl Q5kMins {
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn of(tile: &Tile4x256Q5K) -> Self {
        let mn = |r: usize| _mm_cvtepu8_epi16(_mm_loadl_epi64(tile.mn[r].as_ptr() as *const __m128i));
        Self {
            d: _mm_cvtph_ps(_mm_loadl_epi64(tile.d_f16.as_ptr() as *const __m128i)),
            dmin: _mm_cvtph_ps(_mm_loadl_epi64(tile.dmin_f16.as_ptr() as *const __m128i)),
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

/// Sums of the 32-value sub-blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q5k_bsums(a: &LaneActs) -> __m128i {
    // The first halves of all sub-blocks come before the second ones.
    let s = _mm256_load_si256(a.sums.as_ptr() as *const __m256i);
    _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_tile4_q5k_avx2(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let mut isum = [_mm256_setzero_si256(); 4];
        for h in 0..2 {
            let p = a.qs.as_ptr().add(128 * h) as *const __m256i;
            let x = |c: usize| _mm256_loadu_si256(p.add(c));
            let x = transpose4_avx2([x(0), x(1), x(2), x(3)]);
            for r in 0..4 {
                let v = q5k_dot_avx2(&q5k_values_avx2(tile, r, h), &x, q5k_scales_avx2(tile, r, h));
                isum[r] = _mm256_add_epi32(isum[r], v);
            }
        }
        let bsums = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        acc = Q5kMins::of(tile).add4(a.d, bsums, hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]), acc);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// The values of the four rows by lanes, and their scales as i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
#[inline]
unsafe fn q5k_rows_vnni(tile: &Tile4x256Q5K) -> [([__m512i; 4], __m512i); 4] {
    let (m0f, m10) = (_mm512_set1_epi8(0x0F), _mm512_set1_epi8(0x10));
    let sc = _mm512_castsi256_si512(_mm256_loadu_si256(tile.sc.as_ptr() as *const __m256i));
    // Sub-blocks 0..4 twice, then 4..8 twice.
    let sc = _mm512_shuffle_i64x2::<0b01_01_00_00>(sc, sc);
    let mut rows = [([m0f; 4], m0f); 4];
    for (r, row) in rows.iter_mut().enumerate() {
        let p = (tile.qs.as_ptr() as *const __m512i).add(2 * r);
        let (a, b) = (_mm512_loadu_si512(p), _mm512_loadu_si512(p.add(1)));
        let c = _mm512_broadcast_i64x4(_mm256_loadu_si256(tile.qh[r].as_ptr() as *const __m256i));
        let c = _mm512_srlv_epi64(c, _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1));
        // (lo & 0x0F) | (hi & 0x10)
        let f = |lo: __m512i, hi: __m512i| _mm512_ternarylogic_epi32::<0xF8>(_mm512_and_si512(lo, m0f), hi, m10);
        let q = [
            f(a, _mm512_slli_epi16::<4>(c)),
            f(_mm512_srli_epi16::<4>(a), _mm512_slli_epi16::<2>(c)),
            f(b, c),
            f(_mm512_srli_epi16::<4>(b), _mm512_srli_epi16::<2>(c)),
        ];
        let scale = _mm512_and_si512(_mm512_srl_epi32(sc, _mm_cvtsi32_si128(8 * r as i32)), _mm512_set1_epi32(0xFF));
        *row = (q, scale);
    }
    rows
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemv_tile4_q5k_vnni(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
    let z = _mm512_setzero_si512();
    let mut acc = _mm_setzero_ps();
    for (tile, a) in tiles.iter().zip(act) {
        prefetch_next_tile(tile);
        let (x, _) = lane_acts_vnni(a);
        let rows = q5k_rows_vnni(tile);
        let mut isum = [z; 4];
        for r in 0..4 {
            isum[r] = lane_dot_vnni(&rows[r].0, &x, z, rows[r].1);
        }
        let bsums = _mm_loadu_si128(a.bsums.as_ptr() as *const __m128i);
        acc = Q5kMins::of(tile).add4(a.d, bsums, hsum4_epi32_avx512(&isum), acc);
    }
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), acc);
    out
}

/// Block-major batched GEMM over `Tile4x256Q5K` (`acts_flat[b * b_cnt + bi]`): each tile is unpacked once
/// for a group of tokens, with the integer sums and float order of [`gemv_tile4_q5k`] (decode bits).
pub fn gemm_tile4_q5k_batch_flat(
    tiles: &[Tile4x256Q5K],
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
            return unsafe { gemm_tile4_q5k_batch_flat_vnni(tiles, bpr, b_cnt, acts_flat, out_batch) };
        }
        return unsafe { gemm_tile4_q5k_batch_flat_avx2(tiles, bpr, b_cnt, acts_flat, out_batch) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return gemm_q8k_arm(tiles, bpr, b_cnt, acts_flat, out_batch);
    }
    gemm_tile4_q8k_by_gemv(tiles, bpr, b_cnt, acts_flat, out_batch, gemv_tile4_q5k);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_tile4_q5k_batch_flat_avx2(
    tiles: &[Tile4x256Q5K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm256_setzero_si256();
    lane_batch!(0, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let mins = Q5kMins::of(tile);
        // By row, then by half.
        let (mut q, mut scale) = ([[[z; 4]; 2]; 4], [[z; 2]; 4]);
        for r in 0..4 {
            for h in 0..2 {
                q[r][h] = q5k_values_avx2(tile, r, h);
                scale[r][h] = q5k_scales_avx2(tile, r, h);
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
        for p in 0..2 {
            let (qa, qb) = (q[2 * p].as_ptr() as *const __m256i, q[2 * p + 1].as_ptr() as *const __m256i);
            let (sa, sb) = (scale[2 * p].as_ptr(), scale[2 * p + 1].as_ptr());
            let mut i = 0;
            while i < whole {
                let x = |t: usize| acts.add(i + t) as *const __m256i;
                let s = q5k_dot_2x4_avx2(qa, qb, sa, sb, [x(0), x(1), x(2), x(3)]);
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
            _mm_storeu_ps(o, mins.add4(a.d, q5k_bsums(a), i4, _mm_loadu_ps(o)));
            i += 1;
        }
        while i < n {
            let (a, o) = (&*acts.add(i), out.add(i) as *mut f32);
            let mut isum = [z; 4];
            for h in 0..2 {
                let x = a.half(h);
                for r in 0..4 {
                    isum[r] = _mm256_add_epi32(isum[r], q5k_dot_avx2(&q[r][h], &x, scale[r][h]));
                }
            }
            let i4 = hsum4_epi32_avx2(isum[0], isum[1], isum[2], isum[3]);
            _mm_storeu_ps(o, mins.add4(a.d, q5k_bsums(a), i4, _mm_loadu_ps(o)));
            i += 1;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn gemm_tile4_q5k_batch_flat_vnni(
    tiles: &[Tile4x256Q5K],
    bpr: usize,
    b_cnt: usize,
    acts_flat: &[Q8KBlock],
    out_batch: &mut [[f32; 4]],
) {
    let z = _mm512_setzero_si512();
    lane_batch!(0, tiles, bpr, b_cnt, acts_flat, out_batch, |tile, acts, out| {
        let (mins, rows) = (Q5kMins::of(tile), q5k_rows_vnni(tile));
        for (a, o) in acts.iter().zip(out) {
            let x = a.both();
            let mut isum = [z; 4];
            for r in 0..4 {
                isum[r] = lane_dot_vnni(&rows[r].0, &x, z, rows[r].1);
            }
            let i4 = hsum4_epi32_avx512(&isum);
            _mm_storeu_ps(o.as_mut_ptr(), mins.add4(a.d, q5k_bsums(a), i4, _mm_loadu_ps(o.as_ptr())));
        }
    });
}
