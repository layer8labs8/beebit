//! Float vector operations: RMS norm, RoPE, dot products, SiLU, GELU, ReLU^2.

use super::*;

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
pub(super) unsafe fn rmsnorm_inplace_avx2(x: &mut [f32], weight: &[f32], eps: f32) {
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
pub(super) unsafe fn rmsnorm_avx2(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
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
pub(super) unsafe fn rope_neox_inplace_avx2(head: &mut [f32], cos: &[f32], sin: &[f32]) {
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
pub(super) unsafe fn rope_norm_inplace_avx2(head: &mut [f32], cos: &[f32], sin: &[f32]) {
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
pub(super) unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) unsafe fn load_bf16_avx2(p: *const u16) -> __m256 {
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i))))
}

/// The accumulators and order of `dot_f32_avx2` over a BF16 row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_bf16_avx2(row: &[u16], x: &[f32]) -> f32 {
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
pub(super) unsafe fn dot4_rows_avx2(n: usize, load: impl Fn(usize) -> __m256, x: &[&[f32]; 4]) -> [f32; 4] {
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

/// Cephes-style AVX2 `exp(x)` (max rel. error ~2e-7 on the clamped range).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn exp256_ps(x: __m256) -> __m256 {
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
pub(super) unsafe fn hsum8_ps(a: [__m256; 8]) -> __m256 {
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
pub(super) unsafe fn gelu8(vg: __m256, vu: __m256) -> __m256 {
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
pub(super) unsafe fn gelu_mul_inplace_f32_avx2(g: &mut [f32], u: &[f32]) {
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
pub(super) unsafe fn silu_mul_inplace_f32_avx2(g: &mut [f32], u: &[f32]) {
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
pub(super) unsafe fn relu2_mul_inplace_f32_avx2(g: &mut [f32], u: &[f32]) {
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
pub(crate) unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)))
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) unsafe fn rmsnorm_neon(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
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
pub(super) unsafe fn rmsnorm_inplace_neon(x: &mut [f32], weight: &[f32], eps: f32) {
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
pub(super) unsafe fn rope_neox_inplace_neon(head: &mut [f32], cos: &[f32], sin: &[f32]) {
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
pub(super) unsafe fn rope_norm_inplace_neon(head: &mut [f32], cos: &[f32], sin: &[f32]) {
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
pub(super) unsafe fn relu2_mul_inplace_f32_neon(g: &mut [f32], u: &[f32]) {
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
