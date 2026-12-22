//! Matrices stored row by row or column by column: embeddings, the output head, sparse FFN rows.

use super::*;

/// Row-Indexed `Q4_0` Matrix (`18 bytes` per 32 elements = 4.5 bpw) for ultra-low-bandwidth
/// active-row evaluation in Sparse SwiGLU (`W_up` only reads rows `m` where `|SiLU(g_m)| > cutoff`!).
#[derive(Clone)]
pub struct RowMatrixQ4 {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: AlignedBytes,
}

impl RowMatrixQ4 {
    pub fn from_gguf_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 256, 0);
        let row_bytes = (cols / 32) * 18;
        if dtype == GgmlType::Q4_0 {
            return Self {
                rows,
                cols,
                row_bytes,
                data: AlignedBytes::from_slice(raw),
            };
        }
        let mut data = AlignedBytes::zeroed(rows * row_bytes);
        let src_row_bytes = dtype.byte_size(cols);
        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_slice(
                &raw[r * src_row_bytes..(r + 1) * src_row_bytes],
                dtype,
                &mut row_f32,
            );
            quantize_col_q4_0(
                &row_f32,
                &mut data.as_mut_slice()[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        Self {
            rows,
            cols,
            row_bytes,
            data,
        }
    }

    #[inline]
    pub fn dot_row_q8k(&self, row: usize, act: &[Q8KBlock]) -> f32 {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        dot_q4_0_q8k(src, act)
    }
}

#[inline]
pub fn dot_q4_0_q8k(row_q4: &[u8], act: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q4_0_q8k_avx2(row_q4, act) };
        }
    }
    let total_sub = row_q4.len() / 18;
    let mut total = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let mut acc = 0.0f32;
        for s in 0..s_end {
            let blk = &row_q4[(bi * 8 + s) * 18..(bi * 8 + s + 1) * 18];
            let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut isum = 0i32;
            for j in 0..16 {
                let b = blk[2 + j];
                isum += (b & 0x0F) as i32 * (a.qs[s * 32 + j] as i32);
                isum += (b >> 4) as i32 * (a.qs[s * 32 + 16 + j] as i32);
            }
            acc += dw * ((isum - 8 * (a.bsums[s] as i32)) as f32);
        }
        total += a.d * acc;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q4_0_q8k_avx2(row_q4: &[u8], act: &[Q8KBlock]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut vec_acc = _mm256_setzero_ps();
    let mut bias_acc = 0.0f32;
    let ptr = row_q4.as_ptr();
    let total_sub = row_q4.len() / 18;

    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let ad = a.d;
        let mut sub_vec = _mm256_setzero_ps();
        let mut sub_bias = 0.0f32;

        for s in 0..s_end {
            let blk = ptr.add((bi * 8 + s) * 18);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16)));

            let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let hi16 = _mm_srli_epi16(raw16, 4);
            let w_u8 = _mm256_and_si256(_mm256_set_m128i(hi16, raw16), mask_0f);
            let x_i8 = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);

            let p16 = _mm256_maddubs_epi16(w_u8, x_i8);
            let p32 = _mm256_madd_epi16(p16, ones16);
            sub_vec = _mm256_fmadd_ps(_mm256_set1_ps(dw), _mm256_cvtepi32_ps(p32), sub_vec);
            sub_bias += dw * (a.bsums[s] as f32);
        }
        vec_acc = _mm256_fmadd_ps(_mm256_set1_ps(ad), sub_vec, vec_acc);
        bias_acc += ad * sub_bias;
    }
    hsum_ps_avx2(vec_acc) - 8.0 * bias_acc
}

/// Column-Major 4-Bit Vector (`ColQ4`) for Sparse SwiGLU `W_down` column accumulation (`y += a_i * c_i`).
#[derive(Clone)]
pub struct ColumnMajorQ4 {
    pub num_cols: usize, // M = 3072 intermediate neurons
    pub col_len: usize,  // D = 1024 hidden_size
    pub blocks_per_col: usize,
    /// Packed 32-elem symmetric Q4 blocks: 2B f16 scale + 16B nibbles = 18 bytes/block
    pub data: AlignedBytes,
}

impl ColumnMajorQ4 {
    /// Transposes a row-major `[rows = D, cols = M]` GGUF matrix (`W_down`) into column-major `[M, D]` Q4!
    pub fn from_row_major_gguf(raw: &[u8], dtype: GgmlType, rows_d: usize, cols_m: usize) -> Self {
        assert_eq!(rows_d % 32, 0);
        let blocks_per_col = rows_d / 32;
        let col_bytes = blocks_per_col * 18;
        let mut data = AlignedBytes::zeroed(cols_m * col_bytes);

        let row_raw_bytes = dtype.byte_size(cols_m);
        // Strip-buffered O(D * M) cache-friendly transpose (< 2 MB scratch for any model up to 70B+)!
        let strip = 64usize.min(rows_d);
        let mut strip_buf = vec![0.0f32; strip * cols_m];
        let mut col_tmp = vec![0.0f32; strip];

        let mut r_base = 0usize;
        while r_base < rows_d {
            let cnt = (rows_d - r_base).min(strip);
            for sr in 0..cnt {
                let r = r_base + sr;
                let src = &raw[r * row_raw_bytes..(r + 1) * row_raw_bytes];
                dequantize_row_slice(src, dtype, &mut strip_buf[sr * cols_m..(sr + 1) * cols_m]);
            }
            let blk_off = (r_base / 32) * 18;
            let blk_len = (cnt / 32) * 18;
            for m in 0..cols_m {
                for sr in 0..cnt {
                    col_tmp[sr] = strip_buf[sr * cols_m + m];
                }
                let dst_slice = &mut data.as_mut_slice()
                    [m * col_bytes + blk_off..m * col_bytes + blk_off + blk_len];
                quantize_col_q4_0(&col_tmp[..cnt], dst_slice);
            }
            r_base += cnt;
        }

        Self {
            num_cols: cols_m,
            col_len: rows_d,
            blocks_per_col,
            data,
        }
    }

    #[inline]
    pub fn axpy_column(&self, col_idx: usize, alpha: f32, y: &mut [f32]) {
        let col_bytes = self.blocks_per_col * 18;
        let src = &self.data.as_slice()[col_idx * col_bytes..(col_idx + 1) * col_bytes];
        axpy_q4_0_slice(src, alpha, &mut y[..self.col_len]);
    }

    /// Accumulates 4 active neuron columns simultaneously (`y += sum_{k=0..4} alpha[k] * col[idx[k]]`),
    /// loading and storing `y` ONCE instead of 4 times (4x reduction in L1 store-forwarding pressure!).
    #[inline]
    pub fn axpy4_columns(&self, cols: [usize; 4], alphas: [f32; 4], y: &mut [f32]) {
        let cb = self.blocks_per_col * 18;
        let sl = self.data.as_slice();
        let c0 = &sl[cols[0] * cb..(cols[0] + 1) * cb];
        let c1 = &sl[cols[1] * cb..(cols[1] + 1) * cb];
        let c2 = &sl[cols[2] * cb..(cols[2] + 1) * cb];
        let c3 = &sl[cols[3] * cb..(cols[3] + 1) * cb];
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma_f16c() {
                unsafe { axpy4_q4_0_avx2([c0, c1, c2, c3], alphas, &mut y[..self.col_len]) };
                return;
            }
        }
        axpy_q4_0_slice(c0, alphas[0], &mut y[..self.col_len]);
        axpy_q4_0_slice(c1, alphas[1], &mut y[..self.col_len]);
        axpy_q4_0_slice(c2, alphas[2], &mut y[..self.col_len]);
        axpy_q4_0_slice(c3, alphas[3], &mut y[..self.col_len]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy4_q4_0_avx2(cols: [&[u8]; 4], alphas: [f32; 4], y: &mut [f32]) {
    let mask_0f = _mm_set1_epi8(0x0F);
    let eight32 = _mm256_set1_epi32(8);
    let n_blocks = y.len() / 32;
    let p0 = cols[0].as_ptr();
    let p1 = cols[1].as_ptr();
    let p2 = cols[2].as_ptr();
    let p3 = cols[3].as_ptr();
    let y_ptr = y.as_mut_ptr();

    for bi in 0..n_blocks {
        let off = bi * 18;
        let b0 = p0.add(off);
        let b1 = p1.add(off);
        let b2 = p2.add(off);
        let b3 = p3.add(off);

        let d0 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b0, *b0.add(1)]) as i16)))
                * alphas[0],
        );
        let d1 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b1, *b1.add(1)]) as i16)))
                * alphas[1],
        );
        let d2 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b2, *b2.add(1)]) as i16)))
                * alphas[2],
        );
        let d3 = _mm256_set1_ps(
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(u16::from_le_bytes([*b3, *b3.add(1)]) as i16)))
                * alphas[3],
        );

        let dst = y_ptr.add(bi * 32);
        let mut y0 = _mm256_loadu_ps(dst);
        let mut y1 = _mm256_loadu_ps(dst.add(8));
        let mut y2 = _mm256_loadu_ps(dst.add(16));
        let mut y3 = _mm256_loadu_ps(dst.add(24));

        macro_rules! accum_col {
            ($b:ident, $vd:ident) => {{
                let raw = _mm_loadu_si128($b.add(2) as *const __m128i);
                let lo = _mm_and_si128(raw, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                y0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight32)), $vd, y0);
                y1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight32)), $vd, y1);
                y2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight32)), $vd, y2);
                y3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight32)), $vd, y3);
            }};
        }

        accum_col!(b0, d0);
        accum_col!(b1, d1);
        accum_col!(b2, d2);
        accum_col!(b3, d3);

        _mm256_storeu_ps(dst, y0);
        _mm256_storeu_ps(dst.add(8), y1);
        _mm256_storeu_ps(dst.add(16), y2);
        _mm256_storeu_ps(dst.add(24), y3);
    }
}

pub(super) fn quantize_col_q4_0(src: &[f32], dst: &mut [u8]) {
    for (bi, chunk) in src.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 7.5;
        let d_h = f32_to_f16(d);
        let eff_d = f16_to_f32(d_h);
        let inv = if eff_d > 0.0 { 1.0 / eff_d } else { 0.0 };
        let out = &mut dst[bi * 18..bi * 18 + 18];
        let db = d_h.to_le_bytes();
        out[0] = db[0];
        out[1] = db[1];
        for j in 0..16 {
            let q0 = ((chunk[j] * inv) + 8.0).round().clamp(0.0, 15.0) as u8;
            let q1 = ((chunk[j + 16] * inv) + 8.0).round().clamp(0.0, 15.0) as u8;
            out[2 + j] = q0 | (q1 << 4);
        }
    }
}

/// Storage format of a [`RowMatrixQ8`] row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFormat {
    /// GGUF `Q8_0` (34 bytes per 32 elements).
    Q8_0,
    /// GGUF `Q6_K` kept as-is (210 bytes per 256 elements, lossless).
    Q6K,
}

/// Row-indexed matrix for token embedding lookup and LM-head dot products
/// (`FastLmHead` candidates, full-vocabulary logits). Rows are `Q8_0` or native `Q6_K`.
#[derive(Clone)]
pub struct RowMatrixQ8 {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: AlignedBytes,
    pub fmt: RowFormat,
}

impl RowMatrixQ8 {
    /// `Q8_0` and `Q6_K` sources are kept bit-exact; other types are requantized to `Q8_0`.
    pub fn from_gguf_raw(raw: &[u8], dtype: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 32, 0);
        if dtype == GgmlType::Q6K {
            assert_eq!(cols % 256, 0);
            return Self {
                rows,
                cols,
                row_bytes: (cols / 256) * 210,
                data: AlignedBytes::from_slice(&raw[..rows * (cols / 256) * 210]),
                fmt: RowFormat::Q6K,
            };
        }
        let row_bytes = (cols / 32) * 34;
        if dtype == GgmlType::Q8_0 {
            return Self {
                rows,
                cols,
                row_bytes,
                data: AlignedBytes::from_slice(raw),
                fmt: RowFormat::Q8_0,
            };
        }
        let mut data = AlignedBytes::zeroed(rows * row_bytes);
        let src_row_bytes = dtype.byte_size(cols);
        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_slice(
                &raw[r * src_row_bytes..(r + 1) * src_row_bytes],
                dtype,
                &mut row_f32,
            );
            quantize_row_q8_0(
                &row_f32,
                &mut data.as_mut_slice()[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        Self {
            rows,
            cols,
            row_bytes,
            data,
            fmt: RowFormat::Q8_0,
        }
    }

    #[inline]
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        let dtype = match self.fmt {
            RowFormat::Q8_0 => GgmlType::Q8_0,
            RowFormat::Q6K => GgmlType::Q6K,
        };
        dequantize_row_slice(src, dtype, &mut out[..self.cols]);
    }

    #[inline]
    pub fn dot_row_q8k(&self, row: usize, act: &[Q8KBlock]) -> f32 {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        match self.fmt {
            RowFormat::Q8_0 => dot_q8_0_q8k(src, act),
            RowFormat::Q6K => dot_q6k_q8k(src, act),
        }
    }

    /// One weight `W[row][col]`, dequantized (same value as [`Self::dequantize_row`] gives).
    #[inline]
    pub fn element(&self, row: usize, col: usize) -> f32 {
        let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
        match self.fmt {
            RowFormat::Q8_0 => {
                let blk = &src[(col / 32) * 34..(col / 32) * 34 + 34];
                f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * (blk[2 + col % 32] as i8 as f32)
            }
            RowFormat::Q6K => {
                // ggml block_q6_K: ql[128], qh[64], scales[16] (i8), d (f16).
                let blk = &src[(col / 256) * 210..(col / 256) * 210 + 210];
                let i = col % 256;
                let (n, r) = (i / 128, i % 128);
                let (quarter, l) = (r / 32, r % 32);
                let ql = &blk[n * 64..n * 64 + 64];
                let qh = blk[128 + n * 32 + l];
                let lo = match quarter {
                    0 => ql[l] & 0xF,
                    1 => ql[l + 32] & 0xF,
                    2 => ql[l] >> 4,
                    _ => ql[l + 32] >> 4,
                };
                let q = (lo | (((qh >> (2 * quarter)) & 3) << 4)) as i32 - 32;
                let sc = blk[192 + n * 8 + l / 16 + 2 * quarter] as i8 as f32;
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                d * sc * q as f32
            }
        }
    }

    /// Activations for [`Self::dot_row_exact`]: `Q8_0` rows take `h` in 32-value `Q8_0` blocks,
    /// as llama.cpp does; `Q6_K` rows need none (empty).
    pub fn head_act_q8_0(&self, h: &[f32]) -> Vec<Q8_0SuperBlock> {
        if self.fmt != RowFormat::Q8_0 || h.is_empty() {
            return Vec::new();
        }
        let mut z = vec![Q8_0SuperBlock::default(); h.len().div_ceil(256)];
        quantize_f32_to_q8_0(h, &mut z);
        z
    }

    /// Head logit for `row`: `Q8_0` rows with `Q8_0` activations `z` (when given), `Q6_K` rows with
    /// `Q8_K` activations `k`, the same activation types as llama.cpp.
    #[inline]
    pub fn dot_row_exact(&self, row: usize, k: &[Q8KBlock], z: &[Q8_0SuperBlock]) -> f32 {
        if self.fmt == RowFormat::Q8_0 && !z.is_empty() {
            let src = &self.data.as_slice()[row * self.row_bytes..(row + 1) * self.row_bytes];
            return dot_q8_0_q8_0(src, z);
        }
        self.dot_row_q8k(row, k)
    }
}

/// Dot product of one GGUF `Q8_0` row (34 bytes per 32) with `Q8_0` activations (one scale per
/// 32 values).
#[inline]
pub fn dot_q8_0_q8_0(row_q8: &[u8], act: &[Q8_0SuperBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q8_0_q8_0_avx2(row_q8, act) };
        }
    }
    dot_q8_0_q8_0_scalar(row_q8, act)
}

pub fn dot_q8_0_q8_0_scalar(row_q8: &[u8], act: &[Q8_0SuperBlock]) -> f32 {
    let total_sub = row_q8.len() / 34;
    let mut sum = 0.0f32;
    for i in 0..total_sub {
        let (a, s) = (&act[i / 8], i % 8);
        let blk = &row_q8[i * 34..(i + 1) * 34];
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut isum = 0i32;
        for j in 0..32 {
            isum += (blk[2 + j] as i8 as i32) * (a.qs[s * 32 + j] as i32);
        }
        sum += (dw * a.d[s]) * isum as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q8_0_q8_0_avx2(row_q8: &[u8], act: &[Q8_0SuperBlock]) -> f32 {
    let ones16 = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();
    let ptr = row_q8.as_ptr();
    let total_sub = row_q8.len() / 34;
    for i in 0..total_sub {
        let (a, s) = (act.get_unchecked(i / 8), i % 8);
        let blk = ptr.add(i * 34);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16)));
        let w_i8 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let x_i8 = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
        let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w_i8), _mm256_sign_epi8(x_i8, w_i8));
        let p32 = _mm256_madd_epi16(p16, ones16);
        total = _mm256_fmadd_ps(_mm256_set1_ps(dw * a.d[s]), _mm256_cvtepi32_ps(p32), total);
    }
    let hi = _mm256_extractf128_ps(total, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(total), hi);
    let h1 = _mm_hadd_ps(s128, s128);
    _mm_cvtss_f32(_mm_hadd_ps(h1, h1))
}

/// Dot product of one GGUF `Q6_K` row (210 bytes per 256) with `Q8KBlock` activations.
#[inline]
pub fn dot_q6k_q8k(row: &[u8], act: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q6k_q8k_avx2(row, act) };
        }
    }
    dot_q6k_q8k_scalar(row, act)
}

/// Scalar reference for [`dot_q6k_q8k`] (same integer math, same float order).
pub fn dot_q6k_q8k_scalar(row: &[u8], act: &[Q8KBlock]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let blk = &row[bi * 210..(bi + 1) * 210];
        let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let mut isum = 0i32;
        for half in 0..2 {
            let (qlp, qhp) = (&ql[half * 64..], &qh[half * 32..]);
            for k in 0..4 {
                // chunk c = 4*half + k: elements 32c .. 32c + 32
                let c = 4 * half + k;
                for sub in 0..2 {
                    let mut s = 0i32;
                    for l in sub * 16..sub * 16 + 16 {
                        let lo = match k {
                            0 => qlp[l] & 0x0F,
                            1 => qlp[l + 32] & 0x0F,
                            2 => qlp[l] >> 4,
                            _ => qlp[l + 32] >> 4,
                        };
                        let q = (lo | (((qhp[l] >> (2 * k)) & 0x03) << 4)) as i32 - 32;
                        s += q * a.qs[c * 32 + l] as i32;
                    }
                    isum += s * (sc[2 * c + sub] as i8 as i32);
                }
            }
        }
        sum += d * a.d * isum as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q6k_q8k_avx2(row: &[u8], act: &[Q8KBlock]) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let m3 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let mut sum = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let blk = row.as_ptr().add(bi * 210);
        let sc = blk.add(192) as *const i8;
        let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut acc = _mm256_setzero_si256();
        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);
            let lows = [
                _mm256_and_si256(ql0, m4),
                _mm256_and_si256(ql1, m4),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
            ];
            let highs = [
                _mm256_and_si256(qh, m3),
                _mm256_and_si256(_mm256_srli_epi16(qh, 2), m3),
                _mm256_and_si256(_mm256_srli_epi16(qh, 4), m3),
                _mm256_and_si256(_mm256_srli_epi16(qh, 6), m3),
            ];
            for k in 0..4 {
                let c = 4 * half + k;
                let q = _mm256_or_si256(lows[k], _mm256_slli_epi16(highs[k], 4));
                let x = _mm256_loadu_si256(a.qs.as_ptr().add(c * 32) as *const __m256i);
                let p = _mm256_sub_epi16(_mm256_maddubs_epi16(q, x), _mm256_maddubs_epi16(c32, x));
                let scv = _mm256_set_m128i(
                    _mm_set1_epi16(*sc.add(2 * c + 1) as i16),
                    _mm_set1_epi16(*sc.add(2 * c) as i16),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, scv));
            }
        }
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        let h = _mm_hadd_epi32(s128, s128);
        let isum = _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
        sum += d * a.d * isum as f32;
    }
    sum
}

pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    for (bi, chunk) in src.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let d_h = f32_to_f16(d);
        let eff_d = f16_to_f32(d_h);
        let inv = if eff_d > 0.0 { 1.0 / eff_d } else { 0.0 };
        let out = &mut dst[bi * 34..bi * 34 + 34];
        let db = d_h.to_le_bytes();
        out[0] = db[0];
        out[1] = db[1];
        for j in 0..32 {
            out[2 + j] = (chunk[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// Fast single-row dot product `Q8_0` weight row against `Q8KBlock` activation vector.
#[inline]
pub fn dot_q8_0_q8k(row_q8: &[u8], act: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            return unsafe { dot_q8_0_q8k_avx2(row_q8, act) };
        }
    }
    let total_sub = row_q8.len() / 34;
    let mut sum = 0.0f32;
    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let mut sub_acc = 0.0f32;
        for s in 0..s_end {
            let blk = &row_q8[(bi * 8 + s) * 34..(bi * 8 + s + 1) * 34];
            let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut isum = 0i32;
            for j in 0..32 {
                isum += (blk[2 + j] as i8 as i32) * (a.qs[s * 32 + j] as i32);
            }
            sub_acc += dw * (isum as f32);
        }
        sum += a.d * sub_acc;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q8_0_q8k_avx2(row_q8: &[u8], act: &[Q8KBlock]) -> f32 {
    let ones16 = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();
    let ptr = row_q8.as_ptr();
    let total_sub = row_q8.len() / 34;

    for (bi, a) in act.iter().enumerate() {
        if a.d == 0.0 {
            continue;
        }
        let s_end = total_sub.saturating_sub(bi * 8).min(8);
        let v_ax = _mm256_set1_ps(a.d);
        for s in 0..s_end {
            let blk = ptr.add((bi * 8 + s) * 34);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16)));
            let w_i8 = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let x_i8 = _mm256_loadu_si256(a.qs.as_ptr().add(s * 32) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w_i8), _mm256_sign_epi8(x_i8, w_i8));
            let p32 = _mm256_madd_epi16(p16, ones16);
            total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_f32), v_ax), _mm256_cvtepi32_ps(p32), total);
        }
    }

    let hi = _mm256_extractf128_ps(total, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(total), hi);
    let h1 = _mm_hadd_ps(s128, s128);
    _mm_cvtss_f32(_mm_hadd_ps(h1, h1))
}

/// Sparse Column-Major `Q4_0` AXPY (`y += alpha * col_q4`) keeping `y` hot in L1d cache!
#[inline]
pub fn axpy_q4_0_slice(col_q4: &[u8], alpha: f32, y: &mut [f32]) {
    if alpha == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() {
            unsafe { axpy_q4_0_avx2(col_q4, alpha, y) };
            return;
        }
    }
    for (bi, blk) in col_q4.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * alpha;
        let dst = &mut y[bi * 32..bi * 32 + 32];
        for j in 0..16 {
            let b = blk[2 + j];
            dst[j] += ((b & 0x0F) as i32 - 8) as f32 * d;
            dst[j + 16] += ((b >> 4) as i32 - 8) as f32 * d;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_q4_0_avx2(col_q4: &[u8], alpha: f32, y: &mut [f32]) {
    let mask_0f = _mm_set1_epi8(0x0F);
    let eight32 = _mm256_set1_epi32(8);
    let n_blocks = y.len() / 32;
    let src_ptr = col_q4.as_ptr();
    let y_ptr = y.as_mut_ptr();

    for bi in 0..n_blocks {
        let blk = src_ptr.add(bi * 18);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let d_f32 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(d_bits as i16))) * alpha;
        let vd = _mm256_set1_ps(d_f32);

        let raw16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo16 = _mm_and_si128(raw16, mask_0f);
        let hi16 = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);

        // Expand 8 bytes at a time -> 8 i32 -> 8 f32
        let dst = y_ptr.add(bi * 32);
        let q0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo16), eight32);
        let q1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)), eight32);
        let q2 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi16), eight32);
        let q3 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)), eight32);

        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(q0), vd, _mm256_loadu_ps(dst)));
        _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), vd, _mm256_loadu_ps(dst.add(8))));
        _mm256_storeu_ps(dst.add(16), _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), vd, _mm256_loadu_ps(dst.add(16))));
        _mm256_storeu_ps(dst.add(24), _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), vd, _mm256_loadu_ps(dst.add(24))));
    }
}
