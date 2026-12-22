//! Gemma 4 per-layer embeddings (PLE, the E2B/E4B models): every layer gets a small extra
//! input per token, built from a token table and a projection of the token embedding, and adds
//! a gated projection of it to the residual stream after the FFN (llama.cpp `gemma4.cpp`).
//!
//! Decode and prefill call the same per-token functions, so both give the same bits.

use crate::gguf::{dequantize_row_slice, GgmlType, GgufFile};
use crate::simd::{dot_bf16_rows, dot_f32_rows, gelu_mul_inplace_f32, rmsnorm_inplace};
use crate::threadpool::SubCorePool;
use std::fs::File;
use std::io;

/// Rows handled together, so that a block of the matrix stays in cache for all tokens.
const ROW_BLOCK: usize = 16;

enum RowData {
    F32(Vec<f32>),
    /// High halves of f32 values whose low halves are all zero (BF16 weights): the same values in
    /// half the RAM and bandwidth.
    Bf16(Vec<u16>),
}

/// Row-major float matrix (`rows x cols`), from a GGUF tensor of shape `[cols, rows]`.
pub struct F32Rows {
    pub rows: usize,
    pub cols: usize,
    data: RowData,
}

impl F32Rows {
    pub fn load(gguf: &GgufFile, file: &mut File, name: &str, rows: usize, cols: usize) -> io::Result<Self> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor: {name}")))?;
        if info.cols() != cols || info.rows() != rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: shape [{} x {}], expected [{rows} x {cols}]", info.rows(), info.cols()),
            ));
        }
        Ok(Self::from_f32(rows, cols, gguf.read_tensor_f32(file, name)?))
    }

    pub fn from_f32(rows: usize, cols: usize, v: Vec<f32>) -> Self {
        assert_eq!(v.len(), rows * cols);
        let data = if v.iter().all(|x| x.to_bits() & 0xFFFF == 0) {
            RowData::Bf16(v.iter().map(|x| (x.to_bits() >> 16) as u16).collect())
        } else {
            RowData::F32(v)
        };
        Self { rows, cols, data }
    }

    /// `out[r] = row r . x` for `r` in `rows`.
    #[inline]
    pub fn matvec_range(&self, x: &[f32], rows: std::ops::Range<usize>, out: &mut [f32]) {
        assert!(out.len() >= rows.len());
        // SAFETY: `out` holds one value per row.
        unsafe { self.matmul_range(x, self.cols, 1, rows, out.as_mut_ptr(), 0) }
    }

    /// Row products of `n` tokens: token `t` is `xs[t * x_stride..][..cols]` and row `r` of it goes
    /// to `out[t * out_stride + (r - rows.start)]`, with the bits of [`Self::matvec_range`].
    ///
    /// # Safety
    /// Those `out` elements must be valid for writes that nothing else accesses meanwhile.
    pub unsafe fn matmul_range(
        &self,
        xs: &[f32],
        x_stride: usize,
        n: usize,
        rows: std::ops::Range<usize>,
        out: *mut f32,
        out_stride: usize,
    ) {
        assert!(rows.end <= self.rows && (n == 0 || xs.len() >= (n - 1) * x_stride + self.cols));
        let c = self.cols;
        let mut r0 = rows.start;
        while r0 < rows.end {
            let r1 = (r0 + ROW_BLOCK).min(rows.end);
            let mut t = 0;
            while t < n {
                let k = (n - t).min(4);
                let x: [&[f32]; 4] = std::array::from_fn(|i| {
                    let o = (t + i.min(k - 1)) * x_stride;
                    &xs[o..o + c]
                });
                for r in r0..r1 {
                    let d = match &self.data {
                        RowData::F32(v) => dot_f32_rows(&v[r * c..(r + 1) * c], &x, k),
                        RowData::Bf16(v) => dot_bf16_rows(&v[r * c..(r + 1) * c], &x, k),
                    };
                    for (i, &v) in d[..k].iter().enumerate() {
                        *out.add((t + i) * out_stride + r - rows.start) = v;
                    }
                }
                t += k;
            }
            r0 = r1;
        }
    }

    pub fn byte_len(&self) -> usize {
        match &self.data {
            RowData::F32(v) => v.len() * 4,
            RowData::Bf16(v) => v.len() * 2,
        }
    }
}

/// Model-level PLE data: the per-token table (read from the file on demand, like llama.cpp's
/// lazily mapped tensor) and the projection of the token embedding.
pub struct PleModel {
    /// Width per layer.
    pub dim: usize,
    pub n_layers: usize,
    file: File,
    table_off: u64,
    table_type: GgmlType,
    table_row_bytes: usize,
    /// `n_layers * dim` rows over the hidden size.
    model_proj: F32Rows,
    /// `per_layer_proj_norm` times `1/sqrt(2)`.
    proj_norm: Vec<f32>,
    /// RMSNorm epsilon of the projection: `eps * hidden_size` (folds its `1/sqrt(hidden)` scale).
    proj_eps: f32,
    /// Factor on table rows: `sqrt(dim) / sqrt(2)`.
    table_scale: f32,
}

impl PleModel {
    pub fn load(gguf: &GgufFile, file: &mut File, dim: usize, n_layers: usize, hidden: usize, eps: f32) -> io::Result<Self> {
        let total = dim * n_layers;
        let name = "per_layer_token_embd.weight";
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor: {name}")))?;
        if info.cols() != total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: rows of {} values, expected {total}", info.cols()),
            ));
        }
        let rows = info.rows().max(1);
        let model_proj = F32Rows::load(gguf, file, "per_layer_model_proj.weight", total, hidden)?;
        let norm = gguf.read_tensor_f32(file, "per_layer_proj_norm.weight")?;
        if norm.len() != dim {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "per_layer_proj_norm.weight: wrong length"));
        }
        let inv_sqrt2 = 1.0f32 / 2.0f32.sqrt();
        Ok(Self {
            dim,
            n_layers,
            file: File::open(&gguf.path)?,
            table_off: gguf.data_offset + info.rel_offset,
            table_type: info.ggml_type,
            table_row_bytes: info.byte_len / rows,
            model_proj,
            proj_norm: norm.iter().map(|&w| w * inv_sqrt2).collect(),
            proj_eps: eps / ((1.0 / (hidden as f32).sqrt()) * (1.0 / (hidden as f32).sqrt())),
            table_scale: (dim as f32).sqrt() / 2.0f32.sqrt(),
        })
    }

    /// Bytes held in RAM (the token table stays on disk).
    pub fn byte_len(&self) -> usize {
        self.model_proj.byte_len()
    }

    /// Per-layer inputs of one token (`out`: `n_layers * dim`) from its id and its scaled token
    /// embedding `x0`; `rows_par` runs the projection rows in parallel (decode).
    pub fn token_inputs(&self, token: u32, x0: &[f32], out: &mut [f32], pool: Option<&SubCorePool>) -> io::Result<()> {
        let total = self.dim * self.n_layers;
        let out = &mut out[..total];
        // Projection of the embedding.
        match pool {
            Some(pool) => {
                let ptr = out.as_mut_ptr() as usize;
                let step = 64usize;
                pool.parallel_for(total.div_ceil(step), |_tid, t| {
                    let r0 = t * step;
                    let r1 = (r0 + step).min(total);
                    let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(r0), r1 - r0) };
                    self.model_proj.matvec_range(x0, r0..r1, dst);
                });
            }
            None => self.model_proj.matvec_range(x0, 0..total, out),
        }
        self.add_table(token, out)
    }

    /// [`Self::token_inputs`] of a whole batch, only for the first `layers` layers: token `t` has its
    /// scaled embedding in `xs[t * hidden..]` and its inputs go to `out[t * n_layers * dim..]`.
    /// Every projection row is read from RAM once for all tokens.
    pub fn batch_inputs(&self, tokens: &[u32], xs: &[f32], layers: usize, out: &mut [f32], pool: &SubCorePool) -> io::Result<()> {
        let stride = self.dim * self.n_layers;
        let rows = self.dim * layers.min(self.n_layers);
        assert!(out.len() >= tokens.len() * stride);
        let ptr = out.as_mut_ptr() as usize;
        pool.parallel_for(rows.div_ceil(ROW_BLOCK), |_tid, t| {
            let r0 = t * ROW_BLOCK;
            let r1 = (r0 + ROW_BLOCK).min(rows);
            // SAFETY: each task writes its own rows of every token.
            unsafe {
                self.model_proj.matmul_range(xs, self.model_proj.cols, tokens.len(), r0..r1, (ptr as *mut f32).add(r0), stride);
            }
        });
        let err = std::sync::Mutex::new(None);
        pool.parallel_for(tokens.len(), |_tid, t| {
            // SAFETY: one token per task.
            let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(t * stride), rows) };
            if let Err(e) = self.add_table(tokens[t], dst) {
                *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
            }
        });
        match err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Normalizes the projected embedding of whole layers in `out` and adds the token's table row.
    fn add_table(&self, token: u32, out: &mut [f32]) -> io::Result<()> {
        for o in out.chunks_exact_mut(self.dim) {
            rmsnorm_inplace(o, &self.proj_norm, self.proj_eps);
        }
        let mut raw = vec![0u8; self.table_row_bytes];
        crate::moe::read_exact_at(&self.file, &mut raw, self.table_off + token as u64 * self.table_row_bytes as u64)?;
        let mut row = vec![0.0f32; self.dim * self.n_layers];
        dequantize_row_slice(&raw, self.table_type, &mut row);
        for (o, &t) in out.iter_mut().zip(row.iter()) {
            *o += t * self.table_scale;
        }
        Ok(())
    }
}

/// One layer's PLE weights.
pub struct PleLayer {
    /// `dim` rows over the hidden size.
    inp_gate: F32Rows,
    /// Hidden-size rows over `dim`.
    proj: F32Rows,
    post_norm: Vec<f32>,
}

impl PleLayer {
    pub fn load(gguf: &GgufFile, file: &mut File, l: usize, dim: usize, hidden: usize) -> io::Result<Self> {
        let post_norm = gguf.read_tensor_f32(file, &format!("blk.{l}.post_norm.weight"))?;
        if post_norm.len() != hidden {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("blk.{l}.post_norm.weight: wrong length")));
        }
        Ok(Self {
            inp_gate: F32Rows::load(gguf, file, &format!("blk.{l}.inp_gate.weight"), dim, hidden)?,
            proj: F32Rows::load(gguf, file, &format!("blk.{l}.proj.weight"), hidden, dim)?,
            post_norm,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.inp_gate.byte_len() + self.proj.byte_len() + self.post_norm.len() * 4
    }

    /// `x += RMSNorm(proj . (gelu(inp_gate . x) * inp))` for one token; `tmp` holds `dim` floats
    /// and `y` the hidden size. With `pool`, the two projections run their rows in parallel.
    pub fn apply(&self, x: &mut [f32], inp: &[f32], eps: f32, tmp: &mut [f32], y: &mut [f32], pool: Option<&SubCorePool>) {
        let dim = self.inp_gate.rows;
        let hidden = self.proj.rows;
        let (tmp, y) = (&mut tmp[..dim], &mut y[..hidden]);
        let par = |m: &F32Rows, src: &[f32], dst: &mut [f32]| match pool {
            Some(pool) => {
                let ptr = dst.as_mut_ptr() as usize;
                let n = m.rows;
                let step = 64usize;
                pool.parallel_for(n.div_ceil(step), |_tid, t| {
                    let r0 = t * step;
                    let r1 = (r0 + step).min(n);
                    let d = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(r0), r1 - r0) };
                    m.matvec_range(src, r0..r1, d);
                });
            }
            None => m.matvec_range(src, 0..m.rows, dst),
        };
        par(&self.inp_gate, x, tmp);
        gelu_mul_inplace_f32(tmp, inp);
        par(&self.proj, tmp, y);
        rmsnorm_inplace(y, &self.post_norm, eps);
        for (xi, &yi) in x.iter_mut().zip(y.iter()) {
            *xi += yi;
        }
    }

    /// [`Self::apply`] for `n` tokens on one thread: token `t` is `xs[t * hidden..]` and its layer
    /// input `inp[t * inp_stride..][..dim]`. Same bits as `n` single calls.
    pub fn apply_batch(&self, xs: &mut [f32], n: usize, inp: &[f32], inp_stride: usize, eps: f32, tmp: &mut Vec<f32>) {
        let dim = self.inp_gate.rows;
        let hidden = self.proj.rows;
        if tmp.len() < n * (dim + hidden) {
            tmp.resize(n * (dim + hidden), 0.0);
        }
        let (g, y) = tmp.split_at_mut(n * dim);
        let y = &mut y[..n * hidden];
        // SAFETY: `g` and `y` hold `n` rows of `dim` and `hidden` values.
        unsafe { self.inp_gate.matmul_range(xs, hidden, n, 0..dim, g.as_mut_ptr(), dim) };
        for (t, g) in g.chunks_exact_mut(dim).enumerate() {
            gelu_mul_inplace_f32(g, &inp[t * inp_stride..t * inp_stride + dim]);
        }
        unsafe { self.proj.matmul_range(g, dim, n, 0..hidden, y.as_mut_ptr(), hidden) };
        for (x, y) in xs.chunks_exact_mut(hidden).zip(y.chunks_exact_mut(hidden)) {
            rmsnorm_inplace(y, &self.post_norm, eps);
            for (xi, &yi) in x.iter_mut().zip(y.iter()) {
                *xi += yi;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::dot_f32;

    /// Batched products must have the bits of one dot product per row and token, for both storages.
    #[test]
    fn matmul_matches_single_dots() {
        for (cols, bf16) in [(256, true), (256, false), (40, true), (40, false), (7, true)] {
            let (rows, n) = (37usize, 11usize);
            let mut s = 1u32;
            let mut rnd = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            };
            let cut = |v: f32| if bf16 { f32::from_bits(v.to_bits() & 0xFFFF_0000) } else { v };
            let w: Vec<f32> = (0..rows * cols).map(|_| cut(rnd())).collect();
            let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
            let m = F32Rows::from_f32(rows, cols, w.clone());
            assert_eq!(m.byte_len(), rows * cols * if bf16 { 2 } else { 4 });
            let mut out = vec![0.0f32; n * rows];
            unsafe { m.matmul_range(&xs, cols, n, 0..rows, out.as_mut_ptr(), rows) };
            for t in 0..n {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut one = vec![0.0f32; rows];
                m.matvec_range(x, 0..rows, &mut one);
                for r in 0..rows {
                    let want = dot_f32(&w[r * cols..(r + 1) * cols], x);
                    assert_eq!(out[t * rows + r].to_bits(), want.to_bits(), "cols {cols} bf16 {bf16}");
                    assert_eq!(one[r].to_bits(), want.to_bits());
                }
            }
        }
    }
}
