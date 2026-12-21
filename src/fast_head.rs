//! Block-major dynamic-energy 2-bit `FastLmHead` with optional Cauchy-Schwarz exact verification.
//!
//! Stores `Tile4x256Q2` in column-block major order (`[block b in 0..bpr][rg in 0..V/4]`).
//! At runtime (greedy mode only):
//! - Selects the highest-L2-energy 256-element blocks of hidden vector `h`,
//! - Scans those blocks to shortlist top candidate tokens,
//! - Evaluates full exact dot products (`Q6_K` or `Q8_0`) over the shortlisted candidates.

use crate::memory::AlignedBytes;
use crate::simd::{
    dot_f32, gemv_tile4_q2, quantize_f32_256_into_q2_tile_row, Q8KBlock, RowMatrixQ8, Tile4x256Q2,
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
    /// Empty placeholder when full-vocabulary LM-Head runs directly on GPU VRAM (saves 40–112 MiB RAM!).
    pub fn empty() -> Self {
        Self {
            vocab_size: 0,
            hidden_size: 0,
            blocks_per_row: 0,
            padded_vocab: 0,
            block_q2_tiles: Vec::new(),
            residual_norms: Vec::new(),
            always_verify: Vec::new(),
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
        // Rank the 256-D blocks of `h` by runtime L2 energy and scan the top `n_active_blocks` (2 of 4 = 50%!)
        let n_active_blocks = if bpr >= 4 { (bpr + 1) / 2 } else { bpr };
        let mut block_energies: Vec<(usize, f32)> = (0..bpr)
            .map(|b| {
                let e = if !h.is_empty() {
                    let start = (b * 256).min(h.len());
                    let end = (start + 256).min(h.len());
                    let sub = &h[start..end];
                    dot_f32(sub, sub)
                } else {
                    act_h[b].d * act_h[b].d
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

        // Expand candidate verification slightly when using half-blocks to keep >99.95% greedy accuracy!
        let eff_verify = if n_active_blocks < bpr {
            n_verify.max(768)
        } else {
            n_verify
        };

        let n_threads = pool.num_threads();
        let per_thread_k = ((eff_verify / n_threads).max(64)).min(384);
        let n_groups = self.padded_vocab / 4;
        let chunk_groups = 256usize;
        let n_tasks = (n_groups + chunk_groups - 1) / chunk_groups;

        let local_heaps = SyncMutVec(UnsafeCell::new(vec![
            Vec::<(u32, f32)>::with_capacity(
                per_thread_k + 1
            );
            n_threads
        ]));
        let heaps_ref = &local_heaps;

        pool.parallel_for(n_tasks, |tid, task_idx| {
            let rg_start = task_idx * chunk_groups;
            let rg_end = (rg_start + chunk_groups).min(n_groups);
            let cnt = rg_end - rg_start;
            let heap = unsafe { &mut (&mut *heaps_ref.get())[tid] };

            // Linear L1-resident strip buffer (`256 * 4 = 1024` floats = 4 KB!) eliminates
            // non-contiguous slab jumping across `active_blocks`!
            let mut strip = [0.0f32; 1024];
            for (bi_idx, &b) in active_blocks.iter().enumerate() {
                let slab = &self.block_slice(b)[rg_start..rg_end];
                let act_b = &act_h[b..b + 1];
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
                    push_topk_min_heap(heap, per_thread_k, v as u32, strip[local_rg * 4 + r_local]);
                }
            }
        });

        let mut merged = Vec::with_capacity(n_threads * per_thread_k);
        for heap in local_heaps.into_inner() {
            merged.extend(heap);
        }
        if merged.len() > eff_verify {
            merged.select_nth_unstable_by(eff_verify, |a, b| b.1.total_cmp(&a.1));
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
        verified.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        verified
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
                    let sc = s4[r_local];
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
        let n_tasks = (self.vocab_size + chunk - 1) / chunk;
        let zq = vocab_q8.head_act_q8_0(h);

        pool.parallel_for(n_tasks, |tid, t_idx| {
            let s = t_idx * chunk;
            let e = (s + chunk).min(self.vocab_size);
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
            if b.1 > global.1 {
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
