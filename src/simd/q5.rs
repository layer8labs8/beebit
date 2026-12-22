//! `Q5_0`, `Q5_1` and `Q5_K` kernels.

use super::*;

// ------------------------------------------------------------------------------------------
// Native Q5_0 (`Tile4x256Q5_0`, 704 B) & Q5_K (`Tile4x256Q5K`, 720 B) kernels.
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
        return unsafe { gemv_tile4_q5_0_neon(tiles, act) };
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
pub(super) unsafe fn gemv_tile4_q5k_avx2(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemm_tile4_q5k_batch_flat_avx2(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q5k_vnni(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemm_tile4_q5k_batch_flat_vnni(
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

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn gemv_tile4_q5_0_neon(tiles: &[Tile4x256Q5_0], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemv_tile4_q5k_neon(tiles: &[Tile4x256Q5K], act: &[Q8KBlock]) -> [f32; 4] {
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
