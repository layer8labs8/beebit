//! Attention kernels and the KV cache formats (`f16`, `q8`).

use super::*;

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
pub(super) unsafe fn dot_f32_f16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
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
pub(super) unsafe fn axpy_f16_to_f32_avx2(weight: f32, v_f16: &[u16], out: &mut [f32]) {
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
pub(super) const ATTN_KEY_BLOCK: usize = 64;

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
pub(super) fn attn_multi8_f16_scalar(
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
pub(super) unsafe fn load8_i8_ps(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_f32_q8_avx2(q: &[f32], k: &[i8], scales: &[f32]) -> f32 {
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
pub(super) unsafe fn axpy_q8_to_f32_avx2(weight: f32, v: &[i8], scales: &[f32], out: &mut [f32]) {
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
pub(super) unsafe fn f32_slice_to_f16_avx2(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    for i in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(ps.add(i));
        let h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(pd.add(i) as *mut __m128i, h);
    }
}
