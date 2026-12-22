//! `Q6_K` kernels.

use super::*;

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
pub(super) unsafe fn q6_unpack_chunk(tile: &Tile4x256Q6, c: usize, r: usize) -> __m256i {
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
pub(super) unsafe fn q6_scale_vec(tile: &Tile4x256Q6, c: usize, r: usize) -> __m256i {
    q6_scale_row(q6_scale_chunk(tile, c), r)
}

/// The 8 scales of chunk `c` (`[2c][rows 0..4] [2c + 1][rows 0..4]`) in every 64-bit lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q6_scale_chunk(tile: &Tile4x256Q6, c: usize) -> __m256i {
    _mm256_set1_epi64x((tile.sc.as_ptr().add(2 * c) as *const i64).read_unaligned())
}

/// Row `r` of [`q6_scale_chunk`] as i16 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q6_scale_row(sc: __m256i, r: usize) -> __m256i {
    let idx = _mm256_setr_epi64x(0x0080_0080_0080_0080, 0x0080_0080_0080_0080, 0x0480_0480_0480_0480, 0x0480_0480_0480_0480);
    let idx = _mm256_add_epi8(idx, _mm256_set1_epi16((r as i16) << 8));
    _mm256_srai_epi16::<8>(_mm256_shuffle_epi8(sc, idx))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q6_avx2(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemm_tile4_q6_batch_avx2(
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
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn gemm_tile4_q6_batch_flat_avx2(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q6_scale_vec_i32(tile: &Tile4x256Q6, c: usize, r: usize) -> __m256i {
    _mm256_set_m128i(
        _mm_set1_epi32(tile.sc[2 * c + 1][r] as i32),
        _mm_set1_epi32(tile.sc[2 * c][r] as i32),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
pub(super) unsafe fn gemv_tile4_q6_vnni(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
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
pub(super) unsafe fn gemm_tile4_q6_batch_flat_vnni(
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn q6_hi_extract_neon<const C: usize>(hb: uint8x16_t, m03: uint8x16_t) -> uint8x16_t {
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
pub(super) unsafe fn gemv_tile4_q6_neon(tiles: &[Tile4x256Q6], act: &[Q8KBlock]) -> [f32; 4] {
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
