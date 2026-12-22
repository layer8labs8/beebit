//! Block-major dynamic-energy 2-bit `FastLmHead` with optional Cauchy-Schwarz exact verification.
//!
//! Stores `Tile4x256Q2` in column-block major order (`[block b in 0..bpr][rg in 0..V/4]`).
//! At runtime (greedy mode only):
//! - Selects the highest-L2-energy 256-element blocks of hidden vector `h`,
//! - Scans those blocks to shortlist top candidate tokens,
//! - Evaluates full exact dot products (`Q6_K` or `Q8_0`) over the shortlisted candidates.

use crate::memory::AlignedBytes;
use crate::simd::{
    dot_f32, gemv_tile4_q2, quantize_f32_256_into_q2_tile_row, quantize_f32_to_q8k, Q8KBlock, RowMatrixQ8,
    Tile4x256Q2,
};
use crate::threadpool::SubCorePool;
use std::cell::UnsafeCell;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmHeadStrategy {
    FullDense,
    CertifiedExact,
    SubspaceTopK(usize),
}

pub struct FastLmHead {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub blocks_per_row: usize,
    pub padded_vocab: usize,
    /// Block-major `[b in 0..blocks_per_row][rg in 0..padded_vocab/4]` `Tile4x256Q2` slabs.
    pub block_q2_tiles: Vec<AlignedBytes>,
    pub residual_norms: Vec<f32>,
    /// Token ids that are always scored exactly (special/control tokens such as `<|im_end|>` or
    /// `</tool_call>`): their rows are rare in training, so the 2-bit sketch can miss them.
    pub always_verify: Vec<u32>,
    /// Sketch only the higher-energy half of the hidden blocks (faster; `false` scans all).
    pub half_scan: bool,
    /// Mean head row. The sketch stores `row - mean_row`: a component shared by every row adds
    /// the same score to all tokens, but 2-bit noise on it would bury the token-specific part.
    pub mean_row: Vec<f32>,
    /// Never fall back to the full head on doubtful tokens (draft models: their guesses are
    /// verified anyway).
    pub trust_sketch: bool,
    /// Tokens on which the shortlist looked doubtful and the full head ran instead.
    pub full_checks: std::sync::atomic::AtomicUsize,
    /// Dequantized head columns of the outlier dims seen so far (`(dim, column)`), so their
    /// exact scores are a contiguous read rather than one strided read per row.
    col_cache: std::sync::RwLock<Vec<(usize, std::sync::Arc<Vec<f32>>)>>,
}

struct SyncMutVec<T>(UnsafeCell<Vec<T>>);
unsafe impl<T: Send> Sync for SyncMutVec<T> {}
impl<T> SyncMutVec<T> {
    #[inline]
    fn get(&self) -> *mut Vec<T> {
        self.0.get()
    }
    #[inline]
    fn into_inner(self) -> Vec<T> {
        self.0.into_inner()
    }
}

struct SyncMutBlockVec(UnsafeCell<Vec<AlignedBytes>>);
unsafe impl Sync for SyncMutBlockVec {}
impl SyncMutBlockVec {
    #[inline]
    fn get(&self) -> *mut Vec<AlignedBytes> {
        self.0.get()
    }
    #[inline]
    fn into_inner(self) -> Vec<AlignedBytes> {
        self.0.into_inner()
    }
}

impl FastLmHead {
    /// No sketch: the LM head runs on the GPU, or every row is scored exactly whatever the strategy.
    pub fn empty() -> Self {
        Self {
            vocab_size: 0,
            hidden_size: 0,
            blocks_per_row: 0,
            padded_vocab: 0,
            block_q2_tiles: Vec::new(),
            residual_norms: Vec::new(),
            always_verify: Vec::new(),
            half_scan: true,
            col_cache: Default::default(),
            mean_row: Vec::new(),
            trust_sketch: false,
            full_checks: Default::default(),
        }
    }

    pub fn build(vocab_q8: &RowMatrixQ8, pool: &SubCorePool) -> Self {
        let vocab_size = vocab_q8.rows;
        let d = vocab_q8.cols;
        assert_eq!(d % 32, 0);
        let bpr = (d + 255) / 256;
        let padded_d = bpr * 256;
        let padded_vocab = (vocab_size + 3) & !3;
        let n_groups = padded_vocab / 4;
        let tile_sz = std::mem::size_of::<Tile4x256Q2>();

        let mut slabs = Vec::with_capacity(bpr);
        for _ in 0..bpr {
            slabs.push(AlignedBytes::zeroed(n_groups * tile_sz));
        }
        let slabs_sync = SyncMutBlockVec(UnsafeCell::new(slabs));
        let norms_sync = SyncMutVec(UnsafeCell::new(vec![0.0f32; vocab_size]));
        let slabs_ref = &slabs_sync;
        let norms_ref = &norms_sync;

        // Mean row from up to ~16k evenly spaced rows (enough for a stable mean, cheap to load).
        let mut mean_row = vec![0.0f32; d];
        {
            let stride = vocab_size.div_ceil(16384).max(1);
            let mut row = vec![0.0f32; d];
            let mut acc = vec![0.0f64; d];
            let mut n = 0usize;
            for v in (0..vocab_size).step_by(stride) {
                vocab_q8.dequantize_row(v, &mut row);
                for (a, &x) in acc.iter_mut().zip(&row) {
                    *a += x as f64;
                }
                n += 1;
            }
            for (m, a) in mean_row.iter_mut().zip(&acc) {
                *m = (*a / n.max(1) as f64) as f32;
            }
        }
        let mean_ref = &mean_row;

        let chunk_groups = 128usize;
        let n_tasks = (n_groups + chunk_groups - 1) / chunk_groups;

        pool.enter_burst();
        pool.parallel_for(n_tasks, |_tid, task_idx| {
            let rg_start = task_idx * chunk_groups;
            let rg_end = (rg_start + chunk_groups).min(n_groups);
            let mut row_f32 = vec![0.0f32; padded_d];
            let mut recon = [0.0f32; 256];

            for rg in rg_start..rg_end {
                for r_local in 0..4 {
                    let v = rg * 4 + r_local;
                    if v >= vocab_size {
                        continue;
                    }
                    vocab_q8.dequantize_row(v, &mut row_f32[..d]);
                    for (x, &m) in row_f32[..d].iter_mut().zip(mean_ref) {
                        *x -= m;
                    }
                    let mut err_sq = 0.0f32;
                    for b in 0..bpr {
                        let tile_mut = unsafe {
                            let vec_slabs = &mut *slabs_ref.get();
                            &mut *(vec_slabs[b].as_mut_ptr().add(rg * tile_sz) as *mut Tile4x256Q2)
                        };
                        let sub = &row_f32[b * 256..(b + 1) * 256];
                        quantize_f32_256_into_q2_tile_row(sub, tile_mut, r_local, &mut recon);
                        for j in 0..256 {
                            let diff = sub[j] - recon[j];
                            err_sq += diff * diff;
                        }
                    }
                    unsafe {
                        (&mut *norms_ref.get())[v] = err_sq.sqrt() * 1.02 + 1e-4;
                    }
                }
            }
        });
        pool.exit_burst();

        Self {
            vocab_size,
            hidden_size: d,
            blocks_per_row: bpr,
            padded_vocab,
            block_q2_tiles: slabs_sync.into_inner(),
            residual_norms: norms_sync.into_inner(),
            always_verify: Vec::new(),
            half_scan: true,
            col_cache: Default::default(),
            mean_row,
            trust_sketch: false,
            full_checks: Default::default(),
        }
    }

    pub fn greedy_argmax(
        &self,
        h: &[f32],
        act_h: &[Q8KBlock],
        vocab_q8: &RowMatrixQ8,
        pool: &SubCorePool,
        strategy: LmHeadStrategy,
    ) -> (u32, f32) {
        match strategy {
            _ if self.block_q2_tiles.is_empty() => self.argmax_full_dense(h, act_h, vocab_q8, pool),
            LmHeadStrategy::FullDense => self.argmax_full_dense(h, act_h, vocab_q8, pool),
            LmHeadStrategy::SubspaceTopK(k_verify) => {
                self.argmax_dynamic_q2_topk(h, act_h, vocab_q8, pool, k_verify)
            }
            LmHeadStrategy::CertifiedExact => {
                self.argmax_certified_exact(h, act_h, vocab_q8, pool)
            }
        }
    }

    pub fn top_candidates_exact(
        &self,
        h: &[f32],
        act_h: &[Q8KBlock],
        vocab_q8: &RowMatrixQ8,
        pool: &SubCorePool,
        n_verify: usize,
    ) -> Vec<(u32, f32)> {
        let bpr = self.blocks_per_row;
        // Massive activations: a few dims of `h` can be many times larger than the rest
        // (Phi-4-mini). The 2-bit sketch has four levels per weight, so such a dim alone would
        // decide the ranking. Score those dims exactly from the head rows and sketch the rest.
        let outliers = if h.is_empty() { Vec::new() } else { outlier_dims(h) };
        let h_rest: Vec<f32>;
        let act_rest: Vec<Q8KBlock>;
        let (h_sketch, act_sketch): (&[f32], &[Q8KBlock]) = if outliers.is_empty() {
            (h, act_h)
        } else {
            let mut hr = h.to_vec();
            for &(j, _) in &outliers {
                hr[j] = 0.0;
            }
            let mut ar = vec![Q8KBlock::default(); act_h.len()];
            quantize_f32_to_q8k(&hr, &mut ar);
            h_rest = hr;
            act_rest = ar;
            (&h_rest, &act_rest)
        };
        let cols = self.outlier_columns(vocab_q8, &outliers);
        let outliers: Vec<(f32, &[f32])> =
            outliers.iter().zip(&cols).map(|(&(_, hj), c)| (hj, c.as_slice())).collect();
        let outliers = &outliers;
        // Rank the 256-D blocks of `h` by runtime L2 energy and scan the top `n_active_blocks` (2 of 4 = 50%!)
        let n_active_blocks = if bpr >= 4 && self.half_scan { (bpr + 1) / 2 } else { bpr };
        let mut block_energies: Vec<(usize, f32)> = (0..bpr)
            .map(|b| {
                let e = if !h_sketch.is_empty() {
                    let start = (b * 256).min(h_sketch.len());
                    let end = (start + 256).min(h_sketch.len());
                    let sub = &h_sketch[start..end];
                    dot_f32(sub, sub)
                } else {
                    act_sketch[b].d * act_sketch[b].d
                };
                (b, e)
            })
            .collect();
        block_energies.sort_by(|a, b| b.1.total_cmp(&a.1));
        let active_blocks: Vec<usize> = block_energies
            .iter()
            .take(n_active_blocks)
            .map(|&(b, _)| b)
            .collect();

        // Exact scores are cheap next to the scan, so the shortlist grows with the vocabulary: with
        // 768 of 262k rows Gemma 4 E2B lost 5% of its greedy tokens, with 3072 none.
        let eff_verify = if self.trust_sketch {
            n_verify.max(768)
        } else {
            n_verify.max((self.vocab_size / 64).clamp(768, 4096))
        };

        // One heap per vocab chunk (not per thread): the candidate set must not depend on how
        // the pool schedules tasks, or greedy decoding stops being deterministic.
        let per_task_k = 96usize;
        let n_groups = self.padded_vocab / 4;
        let chunk_groups = 256usize;
        let n_tasks = (n_groups + chunk_groups - 1) / chunk_groups;

        let task_heaps = SyncMutVec(UnsafeCell::new(vec![Vec::<(u32, f32)>::new(); n_tasks]));
        let heaps_ref = &task_heaps;

        pool.parallel_for(n_tasks, |_tid, task_idx| {
            let rg_start = task_idx * chunk_groups;
            let rg_end = (rg_start + chunk_groups).min(n_groups);
            let cnt = rg_end - rg_start;
            let mut heap = Vec::<(u32, f32)>::with_capacity(per_task_k + 1);

            // Linear L1-resident strip buffer (`256 * 4 = 1024` floats = 4 KB!) eliminates
            // non-contiguous slab jumping across `active_blocks`!
            let mut strip = [0.0f32; 1024];
            for (bi_idx, &b) in active_blocks.iter().enumerate() {
                let slab = &self.block_slice(b)[rg_start..rg_end];
                let act_b = &act_sketch[b..b + 1];
                if bi_idx == 0 {
                    for local_rg in 0..cnt {
                        let part = gemv_tile4_q2(&slab[local_rg..local_rg + 1], act_b);
                        strip[local_rg * 4..local_rg * 4 + 4].copy_from_slice(&part);
                    }
                } else {
                    for local_rg in 0..cnt {
                        let part = gemv_tile4_q2(&slab[local_rg..local_rg + 1], act_b);
                        let base = local_rg * 4;
                        strip[base] += part[0];
                        strip[base + 1] += part[1];
                        strip[base + 2] += part[2];
                        strip[base + 3] += part[3];
                    }
                }
            }

            for local_rg in 0..cnt {
                let rg = rg_start + local_rg;
                for r_local in 0..4 {
                    let v = rg * 4 + r_local;
                    if v >= self.vocab_size {
                        break;
                    }
                    let mut score = strip[local_rg * 4 + r_local];
                    for &(hj, col) in outliers {
                        score += hj * col[v];
                    }
                    push_topk_min_heap(&mut heap, per_task_k, v as u32, score);
                }
            }
            unsafe {
                (&mut *heaps_ref.get())[task_idx] = heap;
            }
        });

        let mut merged = Vec::with_capacity(n_tasks * per_task_k);
        for heap in task_heaps.into_inner() {
            merged.extend(heap);
        }
        if merged.len() > eff_verify {
            merged.select_nth_unstable_by(eff_verify, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            merged.truncate(eff_verify);
        }
        if !self.always_verify.is_empty() {
            let have: std::collections::HashSet<u32> = merged.iter().map(|c| c.0).collect();
            for &id in &self.always_verify {
                if (id as usize) < self.vocab_size && !have.contains(&id) {
                    merged.push((id, f32::NEG_INFINITY));
                }
            }
        }

        let n_cand = merged.len();
        let sketch_scores: Vec<f32> = merged.iter().map(|c| c.1).collect();
        let z = vocab_q8.head_act_q8_0(h);
        let out_sync = SyncMutVec(UnsafeCell::new(merged));
        let out_ref = &out_sync;
        let step = 32usize;
        let cand_tasks = (n_cand + step - 1) / step;
        pool.parallel_for(cand_tasks, |_tid, c_idx| {
            let s = c_idx * step;
            let e = (s + step).min(n_cand);
            for i in s..e {
                let v = unsafe { (&*out_ref.get())[i].0 as usize };
                let exact = vocab_q8.dot_row_exact(v, act_h, &z);
                unsafe {
                    (&mut *out_ref.get())[i].1 = exact;
                }
            }
        });

        let mut verified = out_sync.into_inner();
        // The sketch normally ranks the winner near the top. A winner from deep in the shortlist
        // means its ranking is poor for this `h` and the true best may be outside: score every row.
        if !self.trust_sketch && n_cand > 0 {
            let best = (0..n_cand)
                .max_by(|&a, &b| verified[a].1.total_cmp(&verified[b].1).then(verified[b].0.cmp(&verified[a].0)))
                .unwrap_or(0);
            let rank = sketch_scores.iter().filter(|&&s| s > sketch_scores[best]).count();
            if rank > eff_verify / DOUBT_FRACTION {
                self.full_checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                verified = Self::top_dense(h, act_h, vocab_q8, pool, eff_verify);
            }
        }
        verified.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        verified
    }

    /// Head columns for `dims` (dequantized once per dim and kept; the set of outlier dims of a
    /// model is small and stable). Beyond `MAX_CACHED_COLUMNS` columns are rebuilt per call.
    fn outlier_columns(&self, vocab_q8: &RowMatrixQ8, dims: &[(usize, f32)]) -> Vec<std::sync::Arc<Vec<f32>>> {
        let build = |j: usize| std::sync::Arc::new((0..self.vocab_size).map(|v| vocab_q8.element(v, j)).collect::<Vec<f32>>());
        let mut out = Vec::with_capacity(dims.len());
        for &(j, _) in dims {
            let hit = self.col_cache.read().ok().and_then(|c| c.iter().find(|e| e.0 == j).map(|e| e.1.clone()));
            let col = match hit {
                Some(c) => c,
                None => {
                    let c = build(j);
                    if let Ok(mut cache) = self.col_cache.write() {
                        if cache.len() < MAX_CACHED_COLUMNS && !cache.iter().any(|e| e.0 == j) {
                            cache.push((j, c.clone()));
                        }
                    }
                    c
                }
            };
            out.push(col);
        }
        out
    }

    fn argmax_dynamic_q2_topk(
        &self,
        h: &[f32],
        act_h: &[Q8KBlock],
        vocab_q8: &RowMatrixQ8,
        pool: &SubCorePool,
        k_verify: usize,
    ) -> (u32, f32) {
        let verified = self.top_candidates_exact(h, act_h, vocab_q8, pool, k_verify);
        verified[0]
    }

    fn argmax_certified_exact(
        &self,
        h: &[f32],
        act_h: &[Q8KBlock],
        vocab_q8: &RowMatrixQ8,
        pool: &SubCorePool,
    ) -> (u32, f32) {
        let h_norm = dot_f32(h, h).sqrt();
        // The sketch holds centered rows; the shared part's score is the same for every token.
        let mean_dot = if self.mean_row.len() == h.len() { dot_f32(&self.mean_row, h) } else { 0.0 };
        let z = vocab_q8.head_act_q8_0(h);
        let n_groups = self.padded_vocab / 4;
        let bpr = self.blocks_per_row;
        let chunk_groups = 128usize;
        let n_tasks = (n_groups + chunk_groups - 1) / chunk_groups;
        let n_threads = pool.num_threads();

        let coarse_scores = SyncMutVec(UnsafeCell::new(vec![f32::NEG_INFINITY; self.vocab_size]));
        let seed_heaps =
            SyncMutVec(UnsafeCell::new(vec![Vec::<(u32, f32)>::with_capacity(17); n_threads]));
        let coarse_ref = &coarse_scores;
        let seeds_ref = &seed_heaps;

        pool.parallel_for(n_tasks, |tid, task_idx| {
            let rg_start = task_idx * chunk_groups;
            let rg_end = (rg_start + chunk_groups).min(n_groups);
            let heap = unsafe { &mut (&mut *seeds_ref.get())[tid] };
            for rg in rg_start..rg_end {
                let mut s4 = [0.0f32; 4];
                for b in 0..bpr {
                    let tile = &self.block_slice(b)[rg..rg + 1];
                    let part = gemv_tile4_q2(tile, &act_h[b..b + 1]);
                    s4[0] += part[0];
                    s4[1] += part[1];
                    s4[2] += part[2];
                    s4[3] += part[3];
                }
                for r_local in 0..4 {
                    let v = rg * 4 + r_local;
                    if v >= self.vocab_size {
                        break;
                    }
                    let sc = s4[r_local] + mean_dot;
                    unsafe {
                        (&mut *coarse_ref.get())[v] = sc;
                    }
                    push_topk_min_heap(heap, 16, v as u32, sc);
                }
            }
        });

        let mut best_id = 0u32;
        let mut z_best = f32::NEG_INFINITY;
        for heap in seed_heaps.into_inner() {
            for (vid, _) in heap {
                let zv = vocab_q8.dot_row_exact(vid as usize, act_h, &z);
                if zv > z_best {
                    z_best = zv;
                    best_id = vid;
                }
            }
        }

        let coarse = coarse_scores.into_inner();
        let thread_best = SyncMutVec(UnsafeCell::new(vec![(best_id, z_best); n_threads]));
        let best_ref = &thread_best;
        let v_chunk = 2048usize;
        let v_tasks = (self.vocab_size + v_chunk - 1) / v_chunk;

        pool.parallel_for(v_tasks, |tid, t_idx| {
            let s = t_idx * v_chunk;
            let e = (s + v_chunk).min(self.vocab_size);
            let mut local_best = unsafe { (&*best_ref.get())[tid] };
            for v in s..e {
                let upper = coarse[v] + self.residual_norms[v] * h_norm;
                if upper > local_best.1 {
                    let zv = vocab_q8.dot_row_exact(v, act_h, &z);
                    if zv > local_best.1 {
                        local_best = (v as u32, zv);
                    }
                }
            }
            unsafe {
                (&mut *best_ref.get())[tid] = local_best;
            }
        });

        for cand in thread_best.into_inner() {
            if cand.1 > z_best || (cand.1 == z_best && cand.0 < best_id) {
                z_best = cand.1;
                best_id = cand.0;
            }
        }
        (best_id, z_best)
    }

    /// The `n` best rows by exact score (unsorted).
    fn top_dense(h: &[f32], act_h: &[Q8KBlock], vocab_q8: &RowMatrixQ8, pool: &SubCorePool, n: usize) -> Vec<(u32, f32)> {
        let zq = vocab_q8.head_act_q8_0(h);
        let rows = vocab_q8.rows;
        let all = SyncMutVec(UnsafeCell::new(vec![(0u32, 0.0f32); rows]));
        let all_ref = &all;
        let chunk = 512usize;
        pool.parallel_for(rows.div_ceil(chunk), |_tid, t| {
            for v in t * chunk..((t + 1) * chunk).min(rows) {
                // SAFETY: each task writes its own rows.
                unsafe { (&mut *all_ref.get())[v] = (v as u32, vocab_q8.dot_row_exact(v, act_h, &zq)) };
            }
        });
        let mut all = all.into_inner();
        if all.len() > n {
            all.select_nth_unstable_by(n, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            all.truncate(n);
        }
        all
    }

    fn argmax_full_dense(
        &self,
        h: &[f32],
        act_h: &[Q8KBlock],
        vocab_q8: &RowMatrixQ8,
        pool: &SubCorePool,
    ) -> (u32, f32) {
        let n_threads = pool.num_threads();
        let thread_best = SyncMutVec(UnsafeCell::new(vec![(0u32, f32::NEG_INFINITY); n_threads]));
        let best_ref = &thread_best;
        let chunk = 512usize;
        let vocab_size = vocab_q8.rows;
        let n_tasks = vocab_size.div_ceil(chunk);
        let zq = vocab_q8.head_act_q8_0(h);

        pool.parallel_for(n_tasks, |tid, t_idx| {
            let s = t_idx * chunk;
            let e = (s + chunk).min(vocab_size);
            let mut best = unsafe { (&*best_ref.get())[tid] };
            for v in s..e {
                let z = vocab_q8.dot_row_exact(v, act_h, &zq);
                if z > best.1 {
                    best = (v as u32, z);
                }
            }
            unsafe {
                (&mut *best_ref.get())[tid] = best;
            }
        });

        let mut global = (0u32, f32::NEG_INFINITY);
        for b in thread_best.into_inner() {
            if b.1 > global.1 || (b.1 == global.1 && b.0 < global.0) {
                global = b;
            }
        }
        global
    }

    #[inline]
    fn block_slice(&self, block_idx: usize) -> &[Tile4x256Q2] {
        unsafe {
            std::slice::from_raw_parts(
                self.block_q2_tiles[block_idx].as_ptr() as *const Tile4x256Q2,
                self.padded_vocab / 4,
            )
        }
    }
}

/// The sketch is doubted when the exact winner ranks below `1 / DOUBT_FRACTION` of the shortlist.
const DOUBT_FRACTION: usize = 8;
/// Dims of `h` larger than this many times its RMS are scored exactly by the sketch head.
const OUTLIER_RATIO: f32 = 8.0;
/// At most this many dims are scored exactly (each one reads one head column).
const MAX_OUTLIERS: usize = 8;
/// Head columns kept for outlier dims (vocab x 4 bytes each: 0.8 MB at a 200k vocab).
const MAX_CACHED_COLUMNS: usize = 32;

/// The largest dims of `h` above `OUTLIER_RATIO` x RMS, as `(dim, value)`, largest first.
pub fn outlier_dims(h: &[f32]) -> Vec<(usize, f32)> {
    let rms = (dot_f32(h, h) / h.len() as f32).sqrt();
    if !(rms > 0.0) || !rms.is_finite() {
        return Vec::new();
    }
    let lim = OUTLIER_RATIO * rms;
    let mut o: Vec<(usize, f32)> =
        h.iter().enumerate().filter(|(_, v)| v.abs() > lim).map(|(j, &v)| (j, v)).collect();
    o.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
    o.truncate(MAX_OUTLIERS);
    o
}

#[inline]
fn push_topk_min_heap(heap: &mut Vec<(u32, f32)>, k: usize, id: u32, score: f32) {
    if heap.len() < k {
        heap.push((id, score));
        let last = heap.len() - 1;
        sift_up_min(heap, last);
    } else if score > heap[0].1 {
        heap[0] = (id, score);
        sift_down_min(heap, 0);
    }
}

#[inline]
fn sift_up_min(heap: &mut [(u32, f32)], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if heap[idx].1 < heap[parent].1 {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn sift_down_min(heap: &mut [(u32, f32)], mut idx: usize) {
    let n = heap.len();
    loop {
        let left = 2 * idx + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let smallest = if right < n && heap[right].1 < heap[left].1 {
            right
        } else {
            left
        };
        if heap[smallest].1 < heap[idx].1 {
            heap.swap(idx, smallest);
            idx = smallest;
        } else {
            break;
        }
    }
}
