//! `Q4_K` kernels.

use super::*;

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
pub(super) unsafe fn gemm_tile4_q4_batch_avx2(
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
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q4_batch_flat_avx2(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q4_avx2(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemv_tile4_q4_q8_0_avx2(tiles: &[Tile4x256Q4], act: &[Q8_0SuperBlock]) -> [f32; 4] {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q4_vnni(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemm_tile4_q4_batch_flat_vnni(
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

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn gemv_tile4_q4_neon(tiles: &[Tile4x256Q4], act: &[Q8KBlock]) -> [f32; 4] {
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
