//! Mixture-of-experts FFN for GGUF models that store experts as stacked `*_exps` tensors
//! (`qwen3moe`, `qwen2moe`, Mixtral-style `llama`, `olmoe`, ...).
//!
//! Routing follows llama.cpp `build_moe_ffn`: `probs = softmax(W_router * x)` (or sigmoid),
//! pick the `k` largest, take their probabilities as weights, optionally renormalize them to
//! sum to 1 and scale them, then `out = sum_j w_j * expert_j(x)` in descending-probability order.
//! An optional shared expert (`*_shexp`) runs on every token, gated by `sigmoid(w_gate * x)` when
//! `ffn_gate_inp_shexp` exists.
//!
//! One code path serves decode (`b = 1`) and batched prefill: tokens are grouped by expert
//! (counting sort), every token is quantized once and copied into its experts' groups, and each
//! expert's weights are read once per batch. Results do not depend on thread count.

use crate::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::simd::{
    dot_f32, quantize_f32_to_q8_0, quantize_f32_to_q8k, rmsnorm, rmsnorm_inplace, gelu_mul_inplace_f32, silu_mul_inplace_f32,
    transpose_q8k_subblocks, Q8KBlock, Q8_0SuperBlock, TiledMatrix,
};
use crate::threadpool::SubCorePool;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};

/// Gate and up rows are interleaved in strips of this many 4-row groups (as the dense FFN does).
const STRIP_GROUPS: usize = 8;
/// Output row groups per down-projection task.
const DOWN_GROUPS: usize = 16;
/// Batches with at least this many (token, expert) slots read the next layer's experts ahead.
const PREFETCH_MIN_SLOTS: usize = 128;
/// Router logits are split across threads by expert when a batch has at most this many tokens.
const ROUTER_SPLIT_MAX_B: usize = 2;
/// Experts per router task in that split.
const ROUTER_SPLIT_EXPERTS: usize = 8;

/// `BEEBIT_MOE_ROUTER_SPLIT=0` turns the decode router split off (for A/B speed checks).
fn router_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BEEBIT_MOE_ROUTER_SPLIT").map_or(true, |v| v != "0"))
}

/// Concurrent expert reads when many experts are missing (`BEEBIT_MOE_IO_THREADS`, default 16).
fn io_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("BEEBIT_MOE_IO_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16).max(1)
    })
}

thread_local! {
    static OUT_TMP: RefCell<Vec<[f32; 4]>> = const { RefCell::new(Vec::new()) };
    static ROUTER_TMP: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static Q8K_TMP: RefCell<Vec<Q8KBlock>> = const { RefCell::new(Vec::new()) };
    static Q8_0_TMP: RefCell<Vec<Q8_0SuperBlock>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeGating {
    Softmax,
    Sigmoid,
}

/// Model-wide MoE hyperparameters from GGUF metadata.
#[derive(Debug, Clone)]
pub struct MoeParams {
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff: usize,
    pub n_ff_shared: usize,
    pub norm_topk: bool,
    pub gating: MoeGating,
    /// Multiplier on the routing weights (1.0 = none).
    pub scale: f32,
    /// Gemma 4 layers: GELU experts next to the normal FFN, with extra norms.
    pub gemma4: bool,
}

impl MoeParams {
    /// Returns `None` for dense models (no `blk.N.ffn_gate_inp.weight` in any layer).
    pub fn from_gguf(gguf: &GgufFile, arch: &str, num_layers: usize) -> io::Result<Option<Self>> {
        let any_moe = (0..num_layers)
            .any(|l| gguf.tensors.contains_key(&format!("blk.{l}.ffn_gate_inp.weight")));
        if !any_moe {
            return Ok(None);
        }
        let meta = |k: &str| gguf.metadata.get(&format!("{arch}.{k}"));
        let n_expert = meta("expert_count").and_then(MetadataValue::as_usize).unwrap_or(0);
        let n_used = meta("expert_used_count").and_then(MetadataValue::as_usize).unwrap_or(0);
        if n_expert == 0 || n_used == 0 || n_used > n_expert {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid MoE metadata: {arch}.expert_count={n_expert}, expert_used_count={n_used}"),
            ));
        }
        let n_ff = meta("expert_feed_forward_length")
            .and_then(MetadataValue::as_usize)
            .unwrap_or(0);
        let n_ff_shared = meta("expert_shared_feed_forward_length")
            .and_then(MetadataValue::as_usize)
            .unwrap_or(0);
        // llama.cpp hard-codes the renormalization per architecture; newer GGUFs may state it.
        let norm_topk = meta("expert_weights_norm")
            .and_then(MetadataValue::as_bool)
            .unwrap_or(matches!(arch, "qwen3moe" | "qwen35moe" | "gemma4" | "llama" | "mixtral" | "qwen3vlmoe"));
        let gating = match meta("expert_gating_func").and_then(MetadataValue::as_u32) {
            Some(2) => MoeGating::Sigmoid,
            _ => MoeGating::Softmax,
        };
        let scale = meta("expert_weights_scale")
            .and_then(MetadataValue::as_f32)
            .filter(|s| *s != 0.0)
            .unwrap_or(1.0);
        Ok(Some(Self {
            n_expert,
            n_used,
            n_ff,
            n_ff_shared,
            norm_topk,
            gating,
            scale,
            gemma4: arch == "gemma4",
        }))
    }
}

/// Weights of one or more experts stacked back to back: expert `i` owns gate/up row groups
/// `i*g_ff ..` (or `i*2*g_ff ..` when interleaved) and down row groups `i*g_d ..`, exactly how
/// GGUF stacks `[d, n_ff, n_expert]` tensors.
pub struct ExpertTiles {
    /// Gate and up interleaved per expert in strips of `STRIP_GROUPS` row groups.
    gate_up: Option<TiledMatrix>,
    gate: TiledMatrix,
    up: TiledMatrix,
    down: TiledMatrix,
}

impl ExpertTiles {
    fn pack(gate: TiledMatrix, up: TiledMatrix, down: TiledMatrix, n_ff: usize) -> Self {
        if gate.same_tile_kind(&up) && (n_ff / 4) % STRIP_GROUPS == 0 {
            let gu = TiledMatrix::interleave_strips_same(&gate, &up, STRIP_GROUPS);
            Self { gate_up: Some(gu), gate: TiledMatrix::empty(), up: TiledMatrix::empty(), down }
        } else {
            Self { gate_up: None, gate, up, down }
        }
    }

    pub fn byte_len(&self) -> usize {
        self.gate_up.as_ref().map_or(0, TiledMatrix::byte_len)
            + self.gate.byte_len()
            + self.up.byte_len()
            + self.down.byte_len()
    }

    fn need_in(&self) -> ActNeed {
        match self.gate_up {
            Some(ref gu) => ActNeed::of(gu),
            None => ActNeed::of(&self.gate).union(ActNeed::of(&self.up)),
        }
    }

    fn need_mid(&self) -> ActNeed {
        ActNeed::of(&self.down)
    }
}

/// Where one expert's slice of a stacked `*_exps` tensor lives in the GGUF file.
#[derive(Clone, Copy)]
struct ExpertSlice {
    /// Absolute file offset of expert 0.
    offset: u64,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    /// Bytes per expert (`rows` rows).
    bytes: usize,
    /// Bytes from one expert to the next (more than `bytes` in a fused gate|up tensor).
    stride: usize,
}

impl ExpertSlice {
    fn of(gguf: &GgufFile, name: &str, n_expert: usize) -> io::Result<Self> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
        if info.cols() % 32 != 0 || info.rows() % n_expert != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: [{} x {}] cannot be split into {n_expert} experts", info.rows(), info.cols()),
            ));
        }
        let rows = info.rows() / n_expert;
        Ok(Self {
            offset: gguf.data_offset + info.rel_offset,
            ggml_type: info.ggml_type,
            rows,
            cols: info.cols(),
            bytes: info.byte_len / n_expert,
            stride: info.byte_len / n_expert,
        })
    }

    /// Gate and up slices of layer `l`: two tensors, or one with each expert's gate rows followed
    /// by its up rows (`ffn_gate_up_exps`, Gemma 4).
    fn gate_up(gguf: &GgufFile, l: usize, n_expert: usize) -> io::Result<(Self, Self)> {
        let fused = format!("blk.{l}.ffn_gate_up_exps.weight");
        if !gguf.tensors.contains_key(&fused) {
            return Ok((
                Self::of(gguf, &format!("blk.{l}.ffn_gate_exps.weight"), n_expert)?,
                Self::of(gguf, &format!("blk.{l}.ffn_up_exps.weight"), n_expert)?,
            ));
        }
        let both = Self::of(gguf, &fused, n_expert)?;
        if both.rows % 2 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{fused}: odd number of rows per expert")));
        }
        let gate = Self { rows: both.rows / 2, bytes: both.bytes / 2, ..both };
        Ok((gate, Self { offset: gate.offset + gate.bytes as u64, ..gate }))
    }

    fn read(&self, file: &File, e: usize, prefer_q4: bool) -> io::Result<TiledMatrix> {
        let mut raw = vec![0u8; self.bytes];
        read_exact_at(file, &mut raw, self.offset + (e * self.stride) as u64)?;
        Ok(TiledMatrix::from_gguf_raw(&raw, self.ggml_type, self.rows, self.cols, prefer_q4))
    }
}

pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read in GGUF"));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

/// Experts read from the GGUF on demand and kept in RAM up to a byte budget. Shared by all MoE
/// layers of one engine.
///
/// Eviction: experts brought in by a large batch enter on probation and go first, newest first:
/// a prefill walks every layer's experts in a cycle, where plain LRU would evict exactly what
/// the next pass needs, so this keeps a stable part of the model cached across passes. A hit
/// promotes an expert; promoted experts (and those decode brings in) are evicted least recently
/// used first, which suits decode best. Counts are halved every `AGE_EVERY` fetches, which can
/// demote a promoted expert that is no longer used.
///
/// Optionally (`BEEBIT_MOE_PREFETCH=1`) the next streamed layer's experts are read ahead on a
/// background thread into a one-layer staging area (outside the cache budget) during large batches.
///
/// Missing experts are read by up to `BEEBIT_MOE_IO_THREADS` (default 16) short-lived threads:
/// reading is disk-bound, and more requests in flight read faster than the compute pool alone.
pub struct ExpertStore {
    file: File,
    budget: usize,
    inner: Mutex<StoreInner>,
    ready: Condvar,
    sources: Mutex<Vec<(u32, Arc<StreamSource>)>>,
    prefetch_tx: Mutex<Option<mpsc::Sender<u32>>>,
    hits: AtomicU64,
    staged_hits: AtomicU64,
    misses: AtomicU64,
    bytes_read: AtomicU64,
    /// Bytes read by [`ExpertStore::preload`] before the first question.
    early: AtomicU64,
    asked: Mutex<Option<Asked>>,
}

/// Which experts earlier questions needed, kept in a small file across restarts: short questions share
/// about 80% of their experts, so these are worth reading before the next first question arrives.
struct Asked {
    path: PathBuf,
    n_expert: usize,
    /// Questions that needed expert `e` of layer `l`, at `l * n_expert + e`.
    counts: Vec<u8>,
    /// Experts of the question being read now.
    now: HashSet<usize>,
}

impl Asked {
    const MAGIC: &'static [u8; 8] = b"BEEXPRT1";
    /// All counts are halved when one passes this, so that the list follows what is asked lately.
    const MAX: u8 = 32;

    fn open(path: PathBuf, n_layers: usize, n_expert: usize) -> Self {
        let mut counts = vec![0u8; n_layers * n_expert];
        if let Ok(b) = std::fs::read(&path) {
            // Another shape or a half-written file: start a new list.
            if b.len() == 8 + counts.len() && b.starts_with(Self::MAGIC) {
                counts.copy_from_slice(&b[8..]);
            }
        }
        Self { path, n_expert, counts, now: HashSet::new() }
    }

    /// Notes the experts of one pass over a question; the first pass that writes ends the question.
    fn note(&mut self, layer: u32, wanted: &[u32], question: bool) {
        if question {
            self.now.extend(wanted.iter().map(|&e| layer as usize * self.n_expert + e as usize));
            return;
        }
        if self.now.is_empty() {
            return;
        }
        for i in self.now.drain() {
            self.counts[i] = self.counts[i].saturating_add(1);
        }
        if self.counts.iter().any(|&c| c > Self::MAX) {
            self.counts.iter_mut().for_each(|c| *c /= 2);
        }
        // Only a hint for the next start: a failed write costs nothing but that.
        let _ = std::fs::write(&self.path, [Self::MAGIC.as_slice(), &self.counts].concat());
    }

    /// Experts to read first, most asked for first. Read in chunks sorted by place in the file, which
    /// a hard disk needs.
    fn order(&self) -> Vec<(u32, u32)> {
        let mut v: Vec<usize> = (0..self.counts.len()).collect();
        v.sort_by_key(|&i| std::cmp::Reverse(self.counts[i]));
        v.chunks_mut(256).for_each(|c| c.sort_unstable());
        v.into_iter().map(|i| ((i / self.n_expert) as u32, (i % self.n_expert) as u32)).collect()
    }
}

const AGE_EVERY: u64 = 4096;

struct CacheEntry {
    tiles: Arc<ExpertTiles>,
    tick: u64,
    count: u32,
}

#[derive(Default)]
struct StoreInner {
    map: HashMap<(u32, u32), CacheEntry>,
    used: usize,
    tick: u64,
    /// Read ahead for the next layer; taken by `fetch`.
    staged: HashMap<(u32, u32), Arc<ExpertTiles>>,
    /// Experts being read right now (by the prefetcher or a `fetch`).
    loading: HashSet<(u32, u32)>,
    /// Layer of the latest `fetch`.
    last_layer: Option<u32>,
}

impl ExpertStore {
    pub fn open(path: &Path, budget_bytes: usize) -> io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            file: File::open(path)?,
            budget: budget_bytes,
            inner: Mutex::new(StoreInner::default()),
            ready: Condvar::new(),
            sources: Mutex::new(Vec::new()),
            prefetch_tx: Mutex::new(None),
            hits: AtomicU64::new(0),
            staged_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            early: AtomicU64::new(0),
            asked: Mutex::new(None),
        }))
    }

    /// Bytes read by [`Self::preload`] so far.
    pub fn early_bytes(&self) -> u64 {
        self.early.load(Ordering::Relaxed)
    }

    /// Fills the free part of the cache in the background until the first question arrives, starting
    /// with the experts earlier questions needed (see [`Asked`], kept in `list`).
    pub fn preload(self: &Arc<Self>, list: PathBuf) {
        let sources: HashMap<u32, Arc<StreamSource>> =
            self.sources.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
        let (Some(last), Some(n_expert)) = (sources.keys().max(), sources.values().map(|s| s.n_expert).max()) else { return };
        let asked = Asked::open(list, *last as usize + 1, n_expert);
        let order = asked.order();
        *self.asked.lock().unwrap_or_else(|e| e.into_inner()) = Some(asked);
        let start = self.lock().tick;
        let shared = Arc::new((sources, order, AtomicUsize::new(0)));
        for _ in 0..io_threads() {
            let (weak, shared) = (Arc::downgrade(self), shared.clone());
            let _ = std::thread::Builder::new().name("beebit-moe-preload".into()).spawn(move || {
                let (sources, order, next) = &*shared;
                // Ends when the model is closed, a question arrives or the cache is full.
                while let (Some(st), Some(&key)) = (weak.upgrade(), order.get(next.fetch_add(1, Ordering::Relaxed))) {
                    let Some(src) = sources.get(&key.0).filter(|s| (key.1 as usize) < s.n_expert) else { continue };
                    {
                        let mut g = st.lock();
                        if g.tick != start || g.used + src.bytes() > st.budget {
                            return;
                        }
                        if g.map.contains_key(&key) || !g.loading.insert(key) {
                            continue;
                        }
                    }
                    let r = st.load_one(src, key.1 as usize);
                    let mut g = st.lock();
                    g.loading.remove(&key);
                    if let Ok(t) = r {
                        if g.used + t.byte_len() <= st.budget {
                            st.early.fetch_add(src.bytes() as u64, Ordering::Relaxed);
                            Self::insert(&mut g, key, Arc::new(t), 0, true, st.budget);
                        }
                    }
                    drop(g);
                    st.ready.notify_all();
                }
            });
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    /// `(cache hits, misses)` since load; read-ahead experts count as misses.
    pub fn stats(&self) -> (u64, u64) {
        let staged = self.staged_hits.load(Ordering::Relaxed);
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed) + staged)
    }

    /// Bytes read from the disk since load.
    pub fn disk_bytes(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    /// One-line summary: hits, read-ahead, on-demand reads, bytes read from disk.
    pub fn summary(&self) -> String {
        let h = self.hits.load(Ordering::Relaxed);
        let s = self.staged_hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let total = (h + s + m).max(1);
        format!(
            "MoE expert cache: {:.1}% hits, {:.1}% read ahead, {:.1}% read on demand, {:.2} GB read from disk ({:.2} GB before the first question)",
            100.0 * h as f64 / total as f64,
            100.0 * s as f64 / total as f64,
            100.0 * m as f64 / total as f64,
            self.bytes_read.load(Ordering::Relaxed) as f64 / 1e9,
            self.early_bytes() as f64 / 1e9
        )
    }

    fn register(&self, layer: u32, src: Arc<StreamSource>) {
        let mut v = self.sources.lock().unwrap_or_else(|e| e.into_inner());
        v.push((layer, src));
        v.sort_by_key(|x| x.0);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, StoreInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn load_one(&self, src: &StreamSource, e: usize) -> io::Result<ExpertTiles> {
        let t = src.load(&self.file, e)?;
        self.bytes_read.fetch_add(src.bytes() as u64, Ordering::Relaxed);
        Ok(t)
    }

    /// Inserts `tiles` and evicts down to the budget, never touching entries used at `tick`.
    fn insert(g: &mut StoreInner, key: (u32, u32), tiles: Arc<ExpertTiles>, tick: u64, scan: bool, budget: usize) {
        g.used += tiles.byte_len();
        let count = if scan { 0 } else { 1 };
        if let Some(old) = g.map.insert(key, CacheEntry { tiles, tick, count }) {
            g.used -= old.tiles.byte_len();
        }
        if g.used <= budget {
            return;
        }
        let mut cands: Vec<((u32, u32), u32, u64)> =
            g.map.iter().filter(|(_, v)| v.tick != tick).map(|(k, v)| (*k, v.count, v.tick)).collect();
        // Probation entries first, newest first; then the others, least recently used first.
        cands.sort_unstable_by(|a, b| {
            let (pa, pb) = (a.1 == 0, b.1 == 0);
            pb.cmp(&pa).then(if pa { b.2.cmp(&a.2) } else { a.2.cmp(&b.2) })
        });
        for (k, _, _) in cands {
            if g.used <= budget {
                break;
            }
            if let Some(v) = g.map.remove(&k) {
                g.used -= v.tiles.byte_len();
            }
        }
    }

    /// Returns experts `wanted` of `layer`: from the cache, the read-ahead area, or the GGUF
    /// (missing ones are read in parallel).
    fn fetch(
        &self,
        layer: u32,
        wanted: &[u32],
        src: &StreamSource,
        scan: bool,
        pool: &SubCorePool,
    ) -> io::Result<Vec<Arc<ExpertTiles>>> {
        if let Some(a) = self.asked.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            a.note(layer, wanted, scan);
        }
        let mut out: Vec<Option<Arc<ExpertTiles>>> = vec![None; wanted.len()];
        let mut mine = Vec::new();
        let tick;
        {
            let mut g = self.lock();
            g.tick += 1;
            tick = g.tick;
            if tick % AGE_EVERY == 0 {
                for v in g.map.values_mut() {
                    v.count /= 2;
                }
            }
            // Read-ahead of earlier layers (or of the previous pass) is stale now.
            let wrapped = g.last_layer.is_some_and(|l| layer < l);
            g.staged.retain(|k, _| k.0 == layer || (!wrapped && k.0 > layer));
            g.last_layer = Some(layer);
            loop {
                let mut waiting = false;
                mine.clear();
                for (i, &e) in wanted.iter().enumerate() {
                    if out[i].is_some() {
                        continue;
                    }
                    let key = (layer, e);
                    if let Some(entry) = g.map.get_mut(&key) {
                        entry.tick = tick;
                        entry.count = entry.count.saturating_add(1);
                        out[i] = Some(entry.tiles.clone());
                        self.hits.fetch_add(1, Ordering::Relaxed);
                    } else if let Some(t) = g.staged.remove(&key) {
                        Self::insert(&mut g, key, t.clone(), tick, scan, self.budget);
                        out[i] = Some(t);
                        self.staged_hits.fetch_add(1, Ordering::Relaxed);
                    } else if g.loading.contains(&key) {
                        waiting = true;
                    } else {
                        mine.push(i);
                    }
                }
                if !waiting || !mine.is_empty() {
                    break;
                }
                g = self.ready.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            for &i in &mine {
                g.loading.insert((layer, wanted[i]));
            }
        }
        if !mine.is_empty() {
            self.misses.fetch_add(mine.len() as u64, Ordering::Relaxed);
            let loaded: Vec<Loading> = mine.iter().map(|&i| Loading::new(wanted[i] as usize)).collect();
            // Every matrix is a job of its own: a disk gives the most with several requests at once, and
            // most layers miss a single expert. Smaller pieces (256 KB) were slower.
            let n_jobs = loaded.len() * 3;
            let job = |j: usize| loaded[j / 3].read(src, &self.file, j % 3);
            let io = io_threads().min(n_jobs);
            if io <= pool.num_threads() {
                pool.parallel_for(n_jobs, |_tid, j| job(j));
            } else {
                let next = AtomicUsize::new(0);
                std::thread::scope(|sc| {
                    for _ in 0..io {
                        sc.spawn(|| loop {
                            let j = next.fetch_add(1, Ordering::Relaxed);
                            if j >= n_jobs {
                                break;
                            }
                            job(j);
                        });
                    }
                });
            }
            let mut g = self.lock();
            let mut err = None;
            for (m, expert) in loaded.into_iter().enumerate() {
                let key = (layer, wanted[mine[m]]);
                g.loading.remove(&key);
                match expert.done.into_inner().unwrap_or_else(|p| p.into_inner()) {
                    Some(Ok(t)) => {
                        self.bytes_read.fetch_add(src.bytes() as u64, Ordering::Relaxed);
                        let t = Arc::new(t);
                        Self::insert(&mut g, key, t.clone(), tick, scan, self.budget);
                        out[mine[m]] = Some(t);
                    }
                    Some(Err(e)) => err = Some(e),
                    None => err = Some(io::Error::other("expert load did not run")),
                }
            }
            self.ready.notify_all();
            if let Some(e) = err {
                return Err(e);
            }
        }
        // Experts the prefetcher was reading arrive in `staged`: wait for any still missing.
        if out.iter().any(Option::is_none) {
            let mut g = self.lock();
            loop {
                let mut missing = false;
                for (i, &e) in wanted.iter().enumerate() {
                    if out[i].is_some() {
                        continue;
                    }
                    let key = (layer, e);
                    if let Some(t) = g.staged.remove(&key) {
                        Self::insert(&mut g, key, t.clone(), tick, scan, self.budget);
                        out[i] = Some(t);
                        self.staged_hits.fetch_add(1, Ordering::Relaxed);
                    } else if let Some(entry) = g.map.get(&key) {
                        out[i] = Some(entry.tiles.clone());
                        self.hits.fetch_add(1, Ordering::Relaxed);
                    } else if g.loading.contains(&key) {
                        missing = true;
                    } else {
                        drop(g);
                        // The read-ahead failed for this expert: read it here.
                        let t = Arc::new(self.load_one(src, e as usize)?);
                        self.misses.fetch_add(1, Ordering::Relaxed);
                        g = self.lock();
                        Self::insert(&mut g, key, t.clone(), tick, scan, self.budget);
                        out[i] = Some(t);
                    }
                }
                if !missing {
                    break;
                }
                g = self.ready.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        // Experts of this layer that no token picked will not be used: free them.
        self.lock().staged.retain(|k, _| k.0 != layer);
        Ok(out.into_iter().map(|t| t.expect("every expert fetched")).collect())
    }

    /// Starts reading the experts of the streamed layer after `layer` in the background.
    /// Off unless `BEEBIT_MOE_PREFETCH=1`: on a ~300 MB/s disk (Kaggle) it read experts that were
    /// never used and slowed prefill by 10-15% and decode by ~8%; untested on fast NVMe.
    fn prefetch_after(self: &Arc<Self>, layer: u32) {
        if !std::env::var("BEEBIT_MOE_PREFETCH").is_ok_and(|v| v == "1") {
            return;
        }
        let next = {
            let v = self.sources.lock().unwrap_or_else(|e| e.into_inner());
            v.iter().find(|x| x.0 > layer).map(|x| x.0)
        };
        let Some(next) = next else { return };
        let mut tx = self.prefetch_tx.lock().unwrap_or_else(|e| e.into_inner());
        if tx.is_none() {
            let (s, r) = mpsc::channel::<u32>();
            let weak = Arc::downgrade(self);
            let spawned = std::thread::Builder::new()
                .name("beebit-moe-prefetch".into())
                .spawn(move || {
                    while let Ok(l) = r.recv() {
                        match weak.upgrade() {
                            Some(st) => st.read_ahead(l),
                            None => break,
                        }
                    }
                });
            if spawned.is_err() {
                return;
            }
            *tx = Some(s);
        }
        if let Some(ref s) = *tx {
            let _ = s.send(next);
        }
    }

    /// Prefetcher body: reads every expert of `layer` that is not cached, staged or being read.
    fn read_ahead(&self, layer: u32) {
        let src = {
            let v = self.sources.lock().unwrap_or_else(|e| e.into_inner());
            match v.iter().find(|x| x.0 == layer) {
                Some(x) => x.1.clone(),
                None => return,
            }
        };
        for e in 0..src.n_expert as u32 {
            let key = (layer, e);
            {
                let mut g = self.lock();
                if g.map.contains_key(&key) || g.staged.contains_key(&key) || g.loading.contains(&key) {
                    continue;
                }
                // The engine already reached this layer (or passed it): stop reading ahead.
                if g.last_layer.is_some_and(|l| l >= layer) {
                    return;
                }
                g.loading.insert(key);
            }
            let r = self.load_one(&src, e as usize);
            let mut g = self.lock();
            g.loading.remove(&key);
            if let Ok(t) = r {
                g.staged.insert(key, Arc::new(t));
            }
            drop(g);
            self.ready.notify_all();
        }
    }
}

impl Drop for ExpertStore {
    fn drop(&mut self) {
        if self.misses.load(Ordering::Relaxed) + self.staged_hits.load(Ordering::Relaxed) > 0 {
            eprintln!("[BeeBit] {}", self.summary());
        }
    }
}

/// How a streamed bank reads one expert.
struct StreamSource {
    gate: ExpertSlice,
    up: ExpertSlice,
    down: ExpertSlice,
    n_ff: usize,
    n_expert: usize,
    prefer_q4: bool,
}

impl StreamSource {
    fn bytes(&self) -> usize {
        self.gate.bytes + self.up.bytes + self.down.bytes
    }

    fn load(&self, file: &File, e: usize) -> io::Result<ExpertTiles> {
        let g = self.gate.read(file, e, self.prefer_q4)?;
        let u = self.up.read(file, e, self.prefer_q4)?;
        let d = self.down.read(file, e, self.prefer_q4)?;
        Ok(ExpertTiles::pack(g, u, d, self.n_ff))
    }
}

/// One expert whose gate, up and down matrices are read by up to three threads. Whoever arranges the
/// last matrix finishes the expert.
struct Loading {
    e: usize,
    parts: [Mutex<Option<TiledMatrix>>; 3],
    parts_left: AtomicUsize,
    done: Mutex<Option<io::Result<ExpertTiles>>>,
}

impl Loading {
    fn new(e: usize) -> Self {
        Self { e, parts: Default::default(), parts_left: AtomicUsize::new(3), done: Mutex::new(None) }
    }

    /// Reads matrix `p` (`0..3`). Every matrix is read once.
    fn read(&self, src: &StreamSource, file: &File, p: usize) {
        let finish = |r| *self.done.lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
        match [&src.gate, &src.up, &src.down][p].read(file, self.e, src.prefer_q4) {
            Ok(m) => *self.parts[p].lock().unwrap_or_else(|p| p.into_inner()) = Some(m),
            // `parts_left` stays above zero: nobody finishes an expert with a hole.
            Err(err) => return finish(Err(err)),
        }
        if self.parts_left.fetch_sub(1, Ordering::AcqRel) == 1 {
            let [g, u, d] = [0, 1, 2].map(|i| {
                self.parts[i].lock().unwrap_or_else(|p| p.into_inner()).take().expect("every matrix is read")
            });
            finish(Ok(ExpertTiles::pack(g, u, d, src.n_ff)));
        }
    }
}

enum Storage {
    /// All experts packed in RAM, one `ExpertTiles` per expert.
    Resident(Vec<ExpertTiles>),
    /// Experts read from the GGUF on demand through a shared cache.
    Streamed { layer: u32, src: Arc<StreamSource>, store: Arc<ExpertStore> },
}

/// `n` experts of one layer (or the single shared expert).
pub struct ExpertBank {
    n_ff: usize,
    d: usize,
    need_in: ActNeed,
    need_mid: ActNeed,
    storage: Storage,
}

#[derive(Clone, Copy, Default)]
struct ActNeed {
    q8_0: bool,
    plain: bool,
    transposed: bool,
}

impl ActNeed {
    fn of(m: &TiledMatrix) -> Self {
        if m.uses_q8_0_act() {
            Self { q8_0: true, ..Self::default() }
        } else {
            // Plain blocks are always kept: single-token groups use the GEMV kernels.
            Self { q8_0: false, plain: true, transposed: m.needs_transposed_q8k() }
        }
    }

    fn union(self, o: Self) -> Self {
        Self {
            q8_0: self.q8_0 || o.q8_0,
            plain: self.plain || o.plain,
            transposed: self.transposed || o.transposed,
        }
    }
}

fn check_shapes(gate: &TiledMatrix, up: &TiledMatrix, down: &TiledMatrix, n: usize, n_ff: usize, d: usize) -> io::Result<()> {
    let ok = n > 0
        && n_ff % 4 == 0
        && d % 4 == 0
        && gate.rows() == n * n_ff
        && up.rows() == n * n_ff
        && gate.cols() == d
        && up.cols() == d
        && down.rows() == n * d
        && down.cols() == n_ff;
    if ok {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "MoE expert shapes do not match: n={n} n_ff={n_ff} d={d}, gate {}x{}, up {}x{}, down {}x{}",
            gate.rows(),
            gate.cols(),
            up.rows(),
            up.cols(),
            down.rows(),
            down.cols()
        ),
    ))
}

impl ExpertBank {
    /// One expert (the shared expert) from whole matrices.
    pub fn single(gate: TiledMatrix, up: TiledMatrix, down: TiledMatrix, d: usize) -> io::Result<Self> {
        let n_ff = gate.rows();
        check_shapes(&gate, &up, &down, 1, n_ff, d)?;
        let tiles = ExpertTiles::pack(gate, up, down, n_ff);
        Ok(Self { n_ff, d, need_in: tiles.need_in(), need_mid: tiles.need_mid(), storage: Storage::Resident(vec![tiles]) })
    }

    fn source(gguf: &GgufFile, l: usize, n: usize, n_ff: usize, prefer_q4: bool) -> io::Result<StreamSource> {
        let (gate, up) = ExpertSlice::gate_up(gguf, l, n)?;
        Ok(StreamSource {
            gate,
            up,
            down: ExpertSlice::of(gguf, &format!("blk.{l}.ffn_down_exps.weight"), n)?,
            n_ff,
            n_expert: n,
            prefer_q4,
        })
    }

    fn check_expert(t: &ExpertTiles, l: usize, n_ff: usize, d: usize) -> io::Result<()> {
        let (g_rows, g_cols) = match t.gate_up {
            Some(ref gu) => (gu.rows() / 2, gu.cols()),
            None => (t.gate.rows(), t.gate.cols()),
        };
        let up_ok = t.gate_up.is_some() || (t.up.rows() == n_ff && t.up.cols() == d);
        if n_ff % 4 != 0 || d % 4 != 0 || g_rows != n_ff || g_cols != d || !up_ok || t.down.rows() != d || t.down.cols() != n_ff {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("blk.{l}: expert shapes do not match n_ff={n_ff}, d={d}"),
            ));
        }
        Ok(())
    }

    /// All `n` routed experts of layer `l` in RAM, read and packed one expert per task.
    #[allow(clippy::too_many_arguments)]
    fn resident(
        gguf: &GgufFile,
        file: &File,
        l: usize,
        n: usize,
        n_ff: usize,
        d: usize,
        prefer_q4: bool,
        pool: &SubCorePool,
    ) -> io::Result<Self> {
        let src = Self::source(gguf, l, n, n_ff, prefer_q4)?;
        let cells: Vec<Mutex<Option<io::Result<ExpertTiles>>>> = (0..n).map(|_| Mutex::new(None)).collect();
        pool.parallel_for(n, |_tid, e| {
            let r = src.load(file, e);
            *cells[e].lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
        });
        let mut experts = Vec::with_capacity(n);
        for cell in cells {
            match cell.into_inner().unwrap_or_else(|p| p.into_inner()) {
                Some(r) => experts.push(r?),
                None => return Err(io::Error::other("expert load did not run")),
            }
        }
        for t in &experts {
            Self::check_expert(t, l, n_ff, d)?;
        }
        let (need_in, need_mid) = (experts[0].need_in(), experts[0].need_mid());
        Ok(Self { n_ff, d, need_in, need_mid, storage: Storage::Resident(experts) })
    }

    /// Experts stay in the GGUF; expert 0 is read now to check shapes and formats.
    #[allow(clippy::too_many_arguments)]
    fn streamed(
        gguf: &GgufFile,
        l: usize,
        n: usize,
        n_ff: usize,
        d: usize,
        prefer_q4: bool,
        store: &Arc<ExpertStore>,
        pool: &SubCorePool,
    ) -> io::Result<Self> {
        let src = Arc::new(Self::source(gguf, l, n, n_ff, prefer_q4)?);
        store.register(l as u32, src.clone());
        let first = store.fetch(l as u32, &[0], &src, false, pool)?;
        Self::check_expert(&first[0], l, n_ff, d)?;
        let (need_in, need_mid) = (first[0].need_in(), first[0].need_mid());
        Ok(Self {
            n_ff,
            d,
            need_in,
            need_mid,
            storage: Storage::Streamed { layer: l as u32, src, store: store.clone() },
        })
    }

    /// Bytes this bank keeps resident (streamed experts live in the shared cache).
    pub fn byte_len(&self) -> usize {
        match self.storage {
            Storage::Resident(ref t) => t.iter().map(ExpertTiles::byte_len).sum(),
            Storage::Streamed { .. } => 0,
        }
    }
}

/// What Gemma 4 adds to a MoE layer: the shared expert is the layer's normal FFN, the routed experts
/// and the router read the hidden state through norms of their own, and each branch is normalized
/// before the two are added.
struct Gemma4Moe {
    /// Router input norm weights: `ffn_gate_inp.scale / sqrt(d)`.
    router_norm: Vec<f32>,
    /// `pre_ffw_norm_2`: input of the routed experts.
    expert_norm: Vec<f32>,
    /// `post_ffw_norm_1` / `post_ffw_norm_2`: output of the shared FFN and of the routed experts.
    shared_post: Vec<f32>,
    routed_post: Vec<f32>,
    /// Output factor of every expert (`ffn_down_exps.scale`).
    expert_scale: Vec<f32>,
    eps: f32,
}

/// One MoE layer's FFN.
pub struct MoeFfn {
    pub n_expert: usize,
    pub n_used: usize,
    norm_topk: bool,
    gating: MoeGating,
    scale: f32,
    /// `[n_expert][d]` router weights, kept in f32 (llama.cpp keeps `ffn_gate_inp` unquantized).
    router: Vec<f32>,
    experts: ExpertBank,
    shared: Option<ExpertBank>,
    /// `[d]` gate of the shared expert (`sigmoid(dot)`), if the model has one.
    shared_gate: Option<Vec<f32>>,
    gemma4: Option<Gemma4Moe>,
}

fn load_matrix(gguf: &GgufFile, file: &mut File, name: &str, prefer_q4: bool) -> io::Result<TiledMatrix> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
    if info.cols() % 32 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: {} columns is not a multiple of 32", info.cols()),
        ));
    }
    let raw = gguf.read_tensor_bytes(file, name)?;
    Ok(TiledMatrix::from_gguf_raw(&raw, info.ggml_type, info.rows(), info.cols(), prefer_q4))
}

impl MoeFfn {
    /// True when layer `l` of `gguf` has a router (`blk.l.ffn_gate_inp.weight`).
    pub fn layer_is_moe(gguf: &GgufFile, l: usize) -> bool {
        gguf.tensors.contains_key(&format!("blk.{l}.ffn_gate_inp.weight"))
    }

    /// Loads layer `l`'s MoE FFN. With `store`, routed experts stay in the GGUF and are read
    /// on demand; router and shared expert are always in RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gguf: &GgufFile,
        file: &mut File,
        l: usize,
        d: usize,
        eps: f32,
        p: &MoeParams,
        prefer_q4: bool,
        store: Option<&Arc<ExpertStore>>,
        pool: &SubCorePool,
    ) -> io::Result<Self> {
        let router_name = format!("blk.{l}.ffn_gate_inp.weight");
        let router_info = gguf.tensors.get(&router_name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Missing {router_name}"))
        })?;
        if router_info.cols() != d || router_info.rows() != p.n_expert {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{router_name}: shape [{} x {}], expected [{} experts x {d}]",
                    router_info.rows(),
                    router_info.cols(),
                    p.n_expert
                ),
            ));
        }
        let router = gguf.read_tensor_f32(file, &router_name)?;

        let n_ff = if p.n_ff > 0 {
            p.n_ff
        } else {
            ExpertSlice::gate_up(gguf, l, p.n_expert)?.0.rows
        };
        let experts = match store {
            Some(st) => ExpertBank::streamed(gguf, l, p.n_expert, n_ff, d, prefer_q4, st, pool)?,
            None => ExpertBank::resident(gguf, file, l, p.n_expert, n_ff, d, prefer_q4, pool)?,
        };

        // Gemma 4 has its own router norm; its shared expert is the layer's normal FFN.
        let gemma4 = if p.gemma4 {
            let mut vec = |name: String, len: usize| -> io::Result<Vec<f32>> {
                let v = gguf.read_tensor_f32(file, &name)?;
                if v.len() != len {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name}: length {} != {len}", v.len())));
                }
                Ok(v)
            };
            let inv = 1.0 / (d as f32).sqrt();
            let scale_name = format!("blk.{l}.ffn_down_exps.scale");
            Some(Gemma4Moe {
                router_norm: vec(format!("blk.{l}.ffn_gate_inp.scale"), d)?.iter().map(|s| s * inv).collect(),
                expert_norm: vec(format!("blk.{l}.pre_ffw_norm_2.weight"), d)?,
                shared_post: vec(format!("blk.{l}.post_ffw_norm_1.weight"), d)?,
                routed_post: vec(format!("blk.{l}.post_ffw_norm_2.weight"), d)?,
                expert_scale: if gguf.tensors.contains_key(&scale_name) {
                    vec(scale_name, p.n_expert)?
                } else {
                    vec![1.0; p.n_expert]
                },
                eps,
            })
        } else {
            None
        };
        let sh = if p.gemma4 { "" } else { "_shexp" };
        let sh_gate_name = format!("blk.{l}.ffn_gate{sh}.weight");
        let shared = if gguf.tensors.contains_key(&sh_gate_name) {
            let g = load_matrix(gguf, file, &sh_gate_name, prefer_q4)?;
            let u = load_matrix(gguf, file, &format!("blk.{l}.ffn_up{sh}.weight"), prefer_q4)?;
            let dn = load_matrix(gguf, file, &format!("blk.{l}.ffn_down{sh}.weight"), prefer_q4)?;
            Some(ExpertBank::single(g, u, dn, d)?)
        } else if p.gemma4 {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("Missing {sh_gate_name}")));
        } else {
            None
        };
        let sg_name = format!("blk.{l}.ffn_gate_inp_shexp.weight");
        let shared_gate = if shared.is_some() && gguf.tensors.contains_key(&sg_name) {
            let v = gguf.read_tensor_f32(file, &sg_name)?;
            if v.len() != d {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{sg_name}: length {} != {d}", v.len()),
                ));
            }
            Some(v)
        } else {
            None
        };

        Ok(Self {
            n_expert: p.n_expert,
            n_used: p.n_used,
            norm_topk: p.norm_topk,
            gating: p.gating,
            scale: p.scale,
            router,
            experts,
            shared,
            shared_gate,
            gemma4,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.router.len() * 4
            + self.experts.byte_len()
            + self.shared.as_ref().map_or(0, ExpertBank::byte_len)
    }

    /// Computes the MoE FFN for `b` tokens whose normalized inputs are in `scratch.xn[..b*d]`
    /// and writes the result (not added) to `out[bi * out_stride ..][..d]`. `x[..b*d]` are the hidden
    /// states before that norm (Gemma 4 normalizes them again for the router and the experts).
    ///
    /// # Safety
    /// `out` must be valid for writes of `(b - 1) * out_stride + d` floats and not aliased.
    pub unsafe fn forward(
        &self,
        b: usize,
        x: &[f32],
        scratch: &mut MoeScratch,
        out: *mut f32,
        out_stride: usize,
        pool: &SubCorePool,
    ) {
        let d = self.experts.d;
        let k = self.n_used;
        let ne = self.n_expert;
        let n_slots = b * k;
        scratch.ensure(b, k, ne, d);
        if let Some(ref g) = self.gemma4 {
            assert!(x.len() >= b * d);
            grow(&mut scratch.router_in, b * d);
            grow(&mut scratch.expert_in, b * d);
            let ri = SyncPtr(scratch.router_in.as_mut_ptr());
            let ei = SyncPtr(scratch.expert_in.as_mut_ptr());
            pool.parallel_for(b, |_tid, bi| {
                let x = &x[bi * d..(bi + 1) * d];
                rmsnorm(x, &g.router_norm, g.eps, std::slice::from_raw_parts_mut(ri.get().add(bi * d), d));
                rmsnorm(x, &g.expert_norm, g.eps, std::slice::from_raw_parts_mut(ei.get().add(bi * d), d));
            });
        }
        let router_in = SyncPtr(match self.gemma4 {
            Some(_) => scratch.router_in.as_mut_ptr(),
            None => scratch.xn.as_mut_ptr(),
        });

        // 1. Router: per token logits -> probabilities -> top-k (descending) -> weights.
        // Decode has one or two tokens: one thread per token would read the whole f32 router
        // (n_expert x d, 1 MiB per layer on Qwen3-30B-A3B) alone, so the logits are split across
        // threads by expert first. Every dot product is the same, so results are bit-identical.
        let split = b <= ROUTER_SPLIT_MAX_B && router_split_on();
        if split {
            grow(&mut scratch.logits, b * ne);
            let chunks = ne.div_ceil(ROUTER_SPLIT_EXPERTS);
            let xn = router_in;
            let lg = SyncPtr(scratch.logits.as_mut_ptr());
            pool.parallel_for(b * chunks, |_tid, t| {
                let (bi, c) = (t / chunks, t % chunks);
                let x = std::slice::from_raw_parts(xn.get().add(bi * d), d);
                for e in c * ROUTER_SPLIT_EXPERTS..((c + 1) * ROUTER_SPLIT_EXPERTS).min(ne) {
                    *lg.get().add(bi * ne + e) = dot_f32(&self.router[e * d..(e + 1) * d], x);
                }
            });
        }
        {
            let lg = SyncPtr(scratch.logits.as_mut_ptr());
            let xn = router_in;
            let sel_e = SyncPtr(scratch.sel_e.as_mut_ptr());
            let sel_w = SyncPtr(scratch.sel_w.as_mut_ptr());
            let sh_w = SyncPtr(scratch.shared_w.as_mut_ptr());
            pool.parallel_for(b, |_tid, bi| {
                let x = std::slice::from_raw_parts(xn.get().add(bi * d), d);
                ROUTER_TMP.with(|cell| {
                    let mut probs = cell.borrow_mut();
                    probs.clear();
                    if split {
                        probs.extend_from_slice(std::slice::from_raw_parts(lg.get().add(bi * ne), ne));
                    } else {
                        probs.extend((0..ne).map(|e| dot_f32(&self.router[e * d..(e + 1) * d], x)));
                    }
                    match self.gating {
                        MoeGating::Softmax => {
                            let mx = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut sum = 0.0f32;
                            for p in probs.iter_mut() {
                                *p = (*p - mx).exp();
                                sum += *p;
                            }
                            let inv = 1.0 / sum;
                            for p in probs.iter_mut() {
                                *p *= inv;
                            }
                        }
                        MoeGating::Sigmoid => {
                            for p in probs.iter_mut() {
                                *p = 1.0 / (1.0 + (-*p).exp());
                            }
                        }
                    }
                    let e_out = std::slice::from_raw_parts_mut(sel_e.get().add(bi * k), k);
                    let w_out = std::slice::from_raw_parts_mut(sel_w.get().add(bi * k), k);
                    for j in 0..k {
                        let mut best = usize::MAX;
                        let mut best_p = f32::NEG_INFINITY;
                        for (e, &p) in probs.iter().enumerate() {
                            if p > best_p && !e_out[..j].contains(&(e as u32)) {
                                best = e;
                                best_p = p;
                            }
                        }
                        let best = if best == usize::MAX { j } else { best };
                        e_out[j] = best as u32;
                        w_out[j] = probs[best];
                    }
                    if self.norm_topk {
                        let sum: f32 = w_out.iter().sum();
                        let inv = 1.0 / sum.max(6.103_515_6e-5);
                        w_out.iter_mut().for_each(|w| *w *= inv);
                    }
                    if self.scale != 1.0 {
                        w_out.iter_mut().for_each(|w| *w *= self.scale);
                    }
                    if let Some(ref g) = self.gemma4 {
                        w_out.iter_mut().zip(e_out.iter()).for_each(|(w, &e)| *w *= g.expert_scale[e as usize]);
                    }
                });
                if let Some(ref g) = self.shared_gate {
                    *sh_w.get().add(bi) = 1.0 / (1.0 + (-dot_f32(g, x)).exp());
                } else {
                    *sh_w.get().add(bi) = 1.0;
                }
            });
        }

        // 2. Group the (token, expert) slots by expert.
        scratch.cnt[..ne].fill(0);
        for &e in &scratch.sel_e[..n_slots] {
            scratch.cnt[e as usize] += 1;
        }
        let mut acc = 0usize;
        for e in 0..ne {
            scratch.off[e] = acc;
            acc += scratch.cnt[e];
        }
        scratch.off[ne] = acc;
        {
            let fill = &mut scratch.fill[..ne];
            fill.fill(0);
            for s in 0..n_slots {
                let e = scratch.sel_e[s] as usize;
                let p = scratch.off[e] + fill[e];
                fill[e] += 1;
                scratch.slot_of[s] = p as u32;
                scratch.slot_tok[p] = (s / k) as u32;
                scratch.slot_grp[p] = e as u32;
            }
        }

        // 3. Routed experts.
        run_bank(
            &self.experts,
            b,
            n_slots,
            &scratch.cnt[..ne],
            &scratch.off[..ne],
            &scratch.slot_tok[..n_slots],
            &scratch.slot_grp[..n_slots],
            if self.gemma4.is_some() { &scratch.expert_in } else { &scratch.xn },
            self.gemma4.is_some(),
            &mut scratch.routed,
            pool,
        );

        // 4. Shared expert on every token.
        if let Some(ref sh) = self.shared {
            for bi in 0..b {
                scratch.ident_tok[bi] = bi as u32;
            }
            scratch.ident_grp[..b].fill(0);
            let cnt = [b];
            let off = [0usize];
            run_bank(
                sh,
                b,
                b,
                &cnt,
                &off,
                &scratch.ident_tok[..b],
                &scratch.ident_grp[..b],
                &scratch.xn,
                self.gemma4.is_some(),
                &mut scratch.shared,
                pool,
            );
        }

        // 5. Weighted sum per token, fixed expert order (deterministic).
        let y = SyncPtr(scratch.routed.y.as_mut_ptr());
        let ysh = SyncPtr(scratch.shared.y.as_mut_ptr());
        let has_shared = self.shared.is_some();
        let slot_of = &scratch.slot_of;
        let sel_w = &scratch.sel_w;
        let sh_w = &scratch.shared_w;
        let out = SyncPtr(out);
        pool.parallel_for(b, |_tid, bi| {
            let dst = std::slice::from_raw_parts_mut(out.get().add(bi * out_stride), d);
            for j in 0..k {
                let w = sel_w[bi * k + j];
                let src = std::slice::from_raw_parts(y.get().add(slot_of[bi * k + j] as usize * d), d);
                if j == 0 {
                    for (o, s) in dst.iter_mut().zip(src) {
                        *o = w * s;
                    }
                } else {
                    for (o, s) in dst.iter_mut().zip(src) {
                        *o += w * s;
                    }
                }
            }
            if let Some(ref g) = self.gemma4 {
                rmsnorm_inplace(dst, &g.routed_post, g.eps);
                rmsnorm_inplace(std::slice::from_raw_parts_mut(ysh.get().add(bi * d), d), &g.shared_post, g.eps);
            }
            if has_shared {
                let w = sh_w[bi];
                let src = std::slice::from_raw_parts(ysh.get().add(bi * d), d);
                for (o, s) in dst.iter_mut().zip(src) {
                    *o += w * s;
                }
            }
        });
    }
}

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    /// Method access makes closures capture the whole (Sync) wrapper, not the raw field.
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Grouped activations and outputs for one expert bank.
#[derive(Default)]
pub struct BankScratch {
    act_x: Vec<Q8KBlock>,
    act_x_t: Vec<Q8KBlock>,
    act_x_q8_0: Vec<Q8_0SuperBlock>,
    h: Vec<f32>,
    act_h: Vec<Q8KBlock>,
    act_h_t: Vec<Q8KBlock>,
    act_h_q8_0: Vec<Q8_0SuperBlock>,
    y: Vec<f32>,
    tasks: Vec<(u32, u32)>,
}

/// Reusable MoE buffers (grow on demand, no per-token allocation once warmed up).
#[derive(Default)]
pub struct MoeScratch {
    /// `[b][d]` normalized FFN inputs, filled by the caller before `MoeFfn::forward`.
    pub xn: Vec<f32>,
    /// Gemma 4: hidden states normalized for the router and for the routed experts.
    router_in: Vec<f32>,
    expert_in: Vec<f32>,
    logits: Vec<f32>,
    sel_e: Vec<u32>,
    sel_w: Vec<f32>,
    shared_w: Vec<f32>,
    cnt: Vec<usize>,
    off: Vec<usize>,
    fill: Vec<usize>,
    slot_of: Vec<u32>,
    slot_tok: Vec<u32>,
    slot_grp: Vec<u32>,
    ident_tok: Vec<u32>,
    ident_grp: Vec<u32>,
    routed: BankScratch,
    shared: BankScratch,
}

impl MoeScratch {
    /// Makes `xn` hold at least `b * d` floats.
    pub fn ensure_input(&mut self, b: usize, d: usize) {
        if self.xn.len() < b * d {
            self.xn.resize(b * d, 0.0);
        }
    }

    fn ensure(&mut self, b: usize, k: usize, ne: usize, d: usize) {
        self.ensure_input(b, d);
        let s = b * k;
        grow(&mut self.sel_e, s);
        grow(&mut self.sel_w, s);
        grow(&mut self.slot_of, s);
        grow(&mut self.slot_tok, s);
        grow(&mut self.slot_grp, s);
        grow(&mut self.shared_w, b);
        grow(&mut self.ident_tok, b);
        grow(&mut self.ident_grp, b);
        grow(&mut self.cnt, ne);
        grow(&mut self.fill, ne);
        grow(&mut self.off, ne + 1);
    }
}

fn grow<T: Default + Clone>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

/// Quantizes each slot's input row into its group's block-major layout
/// (`[off_g * bpr + blk * cnt_g + local]`), as the batched GEMM kernels expect.
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_quantized(
    n_rows: usize,
    row_len: usize,
    src: *const f32,
    src_row: &(dyn Fn(usize) -> usize + Sync),
    slot_grp: &[u32],
    cnt: &[usize],
    off: &[usize],
    need: ActNeed,
    plain: *mut Q8KBlock,
    transposed: *mut Q8KBlock,
    q8_0: *mut Q8_0SuperBlock,
    pool: &SubCorePool,
) {
    let bpr = row_len.div_ceil(256);
    let plain = SyncPtr(plain);
    let transposed = SyncPtr(transposed);
    let q8_0 = SyncPtr(q8_0);
    let src = SyncPtr(src as *mut f32);
    pool.parallel_for(n_rows, |_tid, p| {
        let g = slot_grp[p] as usize;
        let local = p - off[g];
        let c = cnt[g];
        let base = off[g] * bpr;
        let row = std::slice::from_raw_parts(src.get().add(src_row(p) * row_len), row_len);
        if need.plain || need.transposed {
            Q8K_TMP.with(|cell| {
                let mut tmp = cell.borrow_mut();
                if tmp.len() < bpr {
                    tmp.resize(bpr, Q8KBlock::default());
                }
                quantize_f32_to_q8k(row, &mut tmp[..bpr]);
                for blk in 0..bpr {
                    let idx = base + blk * c + local;
                    if need.plain {
                        *plain.get().add(idx) = tmp[blk];
                    }
                    if need.transposed {
                        transpose_q8k_subblocks(&tmp[blk], &mut *transposed.get().add(idx));
                    }
                }
            });
        }
        if need.q8_0 {
            Q8_0_TMP.with(|cell| {
                let mut tmp = cell.borrow_mut();
                if tmp.len() < bpr {
                    tmp.resize(bpr, Q8_0SuperBlock::default());
                }
                quantize_f32_to_q8_0(row, &mut tmp[..bpr]);
                for blk in 0..bpr {
                    *q8_0.get().add(base + blk * c + local) = tmp[blk];
                }
            });
        }
    });
}

/// Rows `rg0 .. rg0 + n_rg` of `m` times the `b_cnt` grouped activations, into
/// `out[j * b_cnt + bi]`.
#[inline]
fn mat_rows(
    m: &TiledMatrix,
    rg0: usize,
    n_rg: usize,
    b_cnt: usize,
    plain: &[Q8KBlock],
    transposed: &[Q8KBlock],
    q8_0: &[Q8_0SuperBlock],
    out: &mut [[f32; 4]],
) {
    if m.uses_q8_0_act() {
        if b_cnt == 1 {
            for j in 0..n_rg {
                out[j] = m.gemv_row_group_q8_0(rg0 + j, q8_0);
            }
        } else {
            m.gemm_row_groups_batch_flat_q8_0(rg0, n_rg, b_cnt, q8_0, out);
        }
    } else if b_cnt == 1 {
        for j in 0..n_rg {
            out[j] = m.gemv_row_group(rg0 + j, plain);
        }
    } else {
        m.gemm_row_groups_batch_flat(rg0, n_rg, b_cnt, plain, transposed, out);
    }
}

/// Runs `bank` on `n_slots` input rows grouped by expert (`cnt[g]` rows from `off[g]`),
/// leaving expert outputs in `s.y[slot * d ..]`.
#[allow(clippy::too_many_arguments)]
fn run_bank(
    bank: &ExpertBank,
    _b: usize,
    n_slots: usize,
    cnt: &[usize],
    off: &[usize],
    slot_tok: &[u32],
    slot_grp: &[u32],
    xn: &[f32],
    gelu: bool,
    s: &mut BankScratch,
    pool: &SubCorePool,
) {
    let d = bank.d;
    let n_ff = bank.n_ff;
    let bpr_d = d.div_ceil(256);
    let bpr_f = n_ff.div_ceil(256);
    let need_in = bank.need_in;
    let need_mid = bank.need_mid;

    // Tiles and expert index inside them for every group with rows. Streamed experts are
    // fetched (and held) for the duration of this call.
    let fetched: Vec<Arc<ExpertTiles>>;
    let mut view: Vec<Option<(&ExpertTiles, usize)>> = vec![None; cnt.len()];
    match bank.storage {
        Storage::Resident(ref t) => {
            for (g, &c) in cnt.iter().enumerate() {
                if c > 0 {
                    view[g] = Some((&t[g], 0));
                }
            }
        }
        Storage::Streamed { layer, ref src, ref store } => {
            let wanted: Vec<u32> =
                cnt.iter().enumerate().filter(|(_, &c)| c > 0).map(|(g, _)| g as u32).collect();
            fetched = store
                .fetch(layer, &wanted, src, n_slots >= PREFETCH_MIN_SLOTS, pool)
                .unwrap_or_else(|e| panic!("reading MoE experts of layer {layer} from the GGUF: {e}"));
            // Big batches touch most experts of every layer: read the next layer meanwhile.
            if n_slots >= PREFETCH_MIN_SLOTS {
                store.prefetch_after(layer);
            }
            for (i, &g) in wanted.iter().enumerate() {
                view[g as usize] = Some((&*fetched[i], 0));
            }
        }
    }
    let view = &view;

    let n_in = n_slots * bpr_d;
    let n_mid = n_slots * bpr_f;
    if need_in.plain {
        grow(&mut s.act_x, n_in);
    }
    if need_in.transposed {
        grow(&mut s.act_x_t, n_in);
    }
    if need_in.q8_0 {
        grow(&mut s.act_x_q8_0, n_in);
    }
    if need_mid.plain {
        grow(&mut s.act_h, n_mid);
    }
    if need_mid.transposed {
        grow(&mut s.act_h_t, n_mid);
    }
    if need_mid.q8_0 {
        grow(&mut s.act_h_q8_0, n_mid);
    }
    grow(&mut s.h, n_slots * n_ff);
    grow(&mut s.y, n_slots * d);

    // a. Quantize every slot's input token into its expert group.
    unsafe {
        scatter_quantized(
            n_slots,
            d,
            xn.as_ptr(),
            &|p| slot_tok[p] as usize,
            slot_grp,
            cnt,
            off,
            need_in,
            s.act_x.as_mut_ptr(),
            s.act_x_t.as_mut_ptr(),
            s.act_x_q8_0.as_mut_ptr(),
            pool,
        );
    }

    // b. Gate + up + SwiGLU: one task per (expert, strip of 8 row groups).
    let g_ff = n_ff / 4;
    let n_strips = g_ff.div_ceil(STRIP_GROUPS);
    s.tasks.clear();
    for (g, &c) in cnt.iter().enumerate() {
        if c > 0 {
            for st in 0..n_strips {
                s.tasks.push((g as u32, st as u32));
            }
        }
    }
    {
        let h = SyncPtr(s.h.as_mut_ptr());
        let act_x = &s.act_x;
        let act_x_t = &s.act_x_t;
        let act_x_q8_0 = &s.act_x_q8_0;
        let tasks = &s.tasks;
        pool.parallel_for(tasks.len(), |_tid, t| {
            let (g, st) = (tasks[t].0 as usize, tasks[t].1 as usize);
            let c = cnt[g];
            let a0 = off[g] * bpr_d;
            let a1 = a0 + c * bpr_d;
            let pl = if need_in.plain { &act_x[a0..a1] } else { &[][..] };
            let tr = if need_in.transposed { &act_x_t[a0..a1] } else { &[][..] };
            let q0 = if need_in.q8_0 { &act_x_q8_0[a0..a1] } else { &[][..] };
            let gs = st * STRIP_GROUPS;
            let n = (g_ff - gs).min(STRIP_GROUPS);
            OUT_TMP.with(|cell| {
                let mut both = cell.borrow_mut();
                let need = 2 * n * c;
                if both.len() < need {
                    both.resize(need, [0.0; 4]);
                }
                let (tiles, e) = view[g].expect("group has rows");
                if let Some(ref gu) = tiles.gate_up {
                    let rg0 = e * 2 * g_ff + st * 2 * STRIP_GROUPS;
                    mat_rows(gu, rg0, 2 * n, c, pl, tr, q0, &mut both[..need]);
                } else {
                    let (vg, vu) = both[..need].split_at_mut(n * c);
                    mat_rows(&tiles.gate, e * g_ff + gs, n, c, pl, tr, q0, vg);
                    mat_rows(&tiles.up, e * g_ff + gs, n, c, pl, tr, q0, vu);
                }
                let half = n * c;
                unsafe {
                    let gf = std::slice::from_raw_parts_mut(both.as_mut_ptr() as *mut f32, half * 4);
                    let uf = std::slice::from_raw_parts(both.as_ptr().add(half) as *const f32, half * 4);
                    if gelu {
                        gelu_mul_inplace_f32(gf, uf);
                    } else {
                        silu_mul_inplace_f32(gf, uf);
                    }
                }
                for bi in 0..c {
                    let row = unsafe { h.get().add((off[g] + bi) * n_ff + gs * 4) };
                    for j in 0..n {
                        unsafe {
                            std::ptr::copy_nonoverlapping(both[j * c + bi].as_ptr(), row.add(j * 4), 4);
                        }
                    }
                }
            });
        });
    }

    // c. Quantize the hidden rows (already grouped: slot p is row p).
    unsafe {
        scatter_quantized(
            n_slots,
            n_ff,
            s.h.as_ptr(),
            &|p| p,
            slot_grp,
            cnt,
            off,
            need_mid,
            s.act_h.as_mut_ptr(),
            s.act_h_t.as_mut_ptr(),
            s.act_h_q8_0.as_mut_ptr(),
            pool,
        );
    }

    // d. Down projection: one task per (expert, 16 output row groups).
    let g_d = d / 4;
    let n_chunks = g_d.div_ceil(DOWN_GROUPS);
    s.tasks.clear();
    for (g, &c) in cnt.iter().enumerate() {
        if c > 0 {
            for ch in 0..n_chunks {
                s.tasks.push((g as u32, ch as u32));
            }
        }
    }
    {
        let y = SyncPtr(s.y.as_mut_ptr());
        let act_h = &s.act_h;
        let act_h_t = &s.act_h_t;
        let act_h_q8_0 = &s.act_h_q8_0;
        let tasks = &s.tasks;
        pool.parallel_for(tasks.len(), |_tid, t| {
            let (g, ch) = (tasks[t].0 as usize, tasks[t].1 as usize);
            let c = cnt[g];
            let a0 = off[g] * bpr_f;
            let a1 = a0 + c * bpr_f;
            let pl = if need_mid.plain { &act_h[a0..a1] } else { &[][..] };
            let tr = if need_mid.transposed { &act_h_t[a0..a1] } else { &[][..] };
            let q0 = if need_mid.q8_0 { &act_h_q8_0[a0..a1] } else { &[][..] };
            let gs = ch * DOWN_GROUPS;
            let n = (g_d - gs).min(DOWN_GROUPS);
            OUT_TMP.with(|cell| {
                let mut out = cell.borrow_mut();
                let need = n * c;
                if out.len() < need {
                    out.resize(need, [0.0; 4]);
                }
                let (tiles, e) = view[g].expect("group has rows");
                mat_rows(&tiles.down, e * g_d + gs, n, c, pl, tr, q0, &mut out[..need]);
                for bi in 0..c {
                    let row = unsafe { y.get().add((off[g] + bi) * d + gs * 4) };
                    for j in 0..n {
                        unsafe {
                            std::ptr::copy_nonoverlapping(out[j * c + bi].as_ptr(), row.add(j * 4), 4);
                        }
                    }
                }
            });
        });
    }
}
