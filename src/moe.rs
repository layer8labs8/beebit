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
    dot_f32, quantize_f32_to_q8_0, quantize_f32_to_q8k, silu_mul_inplace_f32,
    transpose_q8k_subblocks, Q8KBlock, Q8_0SuperBlock, TiledMatrix,
};
use crate::threadpool::SubCorePool;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Gate and up rows are interleaved in strips of this many 4-row groups (as the dense FFN does).
const STRIP_GROUPS: usize = 8;
/// Output row groups per down-projection task.
const DOWN_GROUPS: usize = 16;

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
            .unwrap_or(matches!(arch, "qwen3moe" | "llama" | "mixtral" | "qwen3vlmoe"));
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
        })
    }

    fn read(&self, file: &File, e: usize, prefer_q4: bool) -> io::Result<TiledMatrix> {
        let mut raw = vec![0u8; self.bytes];
        read_exact_at(file, &mut raw, self.offset + (e * self.bytes) as u64)?;
        Ok(TiledMatrix::from_gguf_raw(&raw, self.ggml_type, self.rows, self.cols, prefer_q4))
    }
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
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

/// Experts read from the GGUF on demand, with the most recently used ones kept in RAM up to a
/// byte budget. Shared by all MoE layers of one engine.
pub struct ExpertStore {
    file: File,
    budget: usize,
    inner: Mutex<StoreInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

#[derive(Default)]
struct StoreInner {
    map: HashMap<(u32, u32), (Arc<ExpertTiles>, u64)>,
    used: usize,
    tick: u64,
}

impl ExpertStore {
    pub fn open(path: &Path, budget_bytes: usize) -> io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            file: File::open(path)?,
            budget: budget_bytes,
            inner: Mutex::new(StoreInner::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }))
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    /// `(cache hits, cache misses)` since load.
    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    /// Returns experts `wanted` of `layer`, reading the missing ones in parallel.
    fn fetch(
        &self,
        layer: u32,
        wanted: &[u32],
        src: &StreamSource,
        pool: &SubCorePool,
    ) -> io::Result<Vec<Arc<ExpertTiles>>> {
        let mut out: Vec<Option<Arc<ExpertTiles>>> = vec![None; wanted.len()];
        let mut missing = Vec::new();
        {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.tick += 1;
            let tick = g.tick;
            for (i, &e) in wanted.iter().enumerate() {
                if let Some(entry) = g.map.get_mut(&(layer, e)) {
                    entry.1 = tick;
                    out[i] = Some(entry.0.clone());
                } else {
                    missing.push(i);
                }
            }
        }
        self.hits.fetch_add((wanted.len() - missing.len()) as u64, Ordering::Relaxed);
        self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
        if !missing.is_empty() {
            let loaded: Vec<Mutex<Option<io::Result<ExpertTiles>>>> =
                missing.iter().map(|_| Mutex::new(None)).collect();
            pool.parallel_for(missing.len(), |_tid, m| {
                let e = wanted[missing[m]] as usize;
                let r = src.load(&self.file, e);
                *loaded[m].lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
            });
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let tick = g.tick;
            for (m, cell) in loaded.into_iter().enumerate() {
                let tiles = match cell.into_inner().unwrap_or_else(|p| p.into_inner()) {
                    Some(r) => Arc::new(r?),
                    None => return Err(io::Error::other("expert load did not run")),
                };
                g.used += tiles.byte_len();
                g.map.insert((layer, wanted[missing[m]]), (tiles.clone(), tick));
                out[missing[m]] = Some(tiles);
            }
            // Evict least recently used experts (never the ones this call returns: they carry
            // the current tick, and the caller holds its own references anyway).
            while g.used > self.budget {
                let victim = g
                    .map
                    .iter()
                    .filter(|(_, v)| v.1 != tick)
                    .min_by_key(|(_, v)| v.1)
                    .map(|(k, _)| *k);
                match victim {
                    Some(k) => {
                        if let Some((t, _)) = g.map.remove(&k) {
                            g.used -= t.byte_len();
                        }
                    }
                    None => break,
                }
            }
        }
        Ok(out.into_iter().map(|t| t.expect("every expert fetched")).collect())
    }
}

/// How a streamed bank reads one expert.
struct StreamSource {
    gate: ExpertSlice,
    up: ExpertSlice,
    down: ExpertSlice,
    n_ff: usize,
    prefer_q4: bool,
}

impl StreamSource {
    fn load(&self, file: &File, e: usize) -> io::Result<ExpertTiles> {
        let g = self.gate.read(file, e, self.prefer_q4)?;
        let u = self.up.read(file, e, self.prefer_q4)?;
        let d = self.down.read(file, e, self.prefer_q4)?;
        Ok(ExpertTiles::pack(g, u, d, self.n_ff))
    }
}

enum Storage {
    /// All experts packed in RAM, one `ExpertTiles` per expert.
    Resident(Vec<ExpertTiles>),
    /// Experts read from the GGUF on demand through a shared cache.
    Streamed { layer: u32, src: StreamSource, store: Arc<ExpertStore> },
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
        Ok(StreamSource {
            gate: ExpertSlice::of(gguf, &format!("blk.{l}.ffn_gate_exps.weight"), n)?,
            up: ExpertSlice::of(gguf, &format!("blk.{l}.ffn_up_exps.weight"), n)?,
            down: ExpertSlice::of(gguf, &format!("blk.{l}.ffn_down_exps.weight"), n)?,
            n_ff,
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
        let src = Self::source(gguf, l, n, n_ff, prefer_q4)?;
        let first = store.fetch(l as u32, &[0], &src, pool)?;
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
            gguf.tensors
                .get(&format!("blk.{l}.ffn_gate_exps.weight"))
                .map_or(0, |t| t.rows() / p.n_expert)
        };
        let experts = match store {
            Some(st) => ExpertBank::streamed(gguf, l, p.n_expert, n_ff, d, prefer_q4, st, pool)?,
            None => ExpertBank::resident(gguf, file, l, p.n_expert, n_ff, d, prefer_q4, pool)?,
        };

        let sh_gate_name = format!("blk.{l}.ffn_gate_shexp.weight");
        let shared = if gguf.tensors.contains_key(&sh_gate_name) {
            let g = load_matrix(gguf, file, &sh_gate_name, prefer_q4)?;
            let u = load_matrix(gguf, file, &format!("blk.{l}.ffn_up_shexp.weight"), prefer_q4)?;
            let dn = load_matrix(gguf, file, &format!("blk.{l}.ffn_down_shexp.weight"), prefer_q4)?;
            Some(ExpertBank::single(g, u, dn, d)?)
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
        })
    }

    pub fn byte_len(&self) -> usize {
        self.router.len() * 4
            + self.experts.byte_len()
            + self.shared.as_ref().map_or(0, ExpertBank::byte_len)
    }

    /// Computes the MoE FFN for `b` tokens whose normalized inputs are in `scratch.xn[..b*d]`
    /// and writes the result (not added) to `out[bi * out_stride ..][..d]`.
    ///
    /// # Safety
    /// `out` must be valid for writes of `(b - 1) * out_stride + d` floats and not aliased.
    pub unsafe fn forward(
        &self,
        b: usize,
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

        // 1. Router: per token logits -> probabilities -> top-k (descending) -> weights.
        {
            let xn = SyncPtr(scratch.xn.as_mut_ptr());
            let sel_e = SyncPtr(scratch.sel_e.as_mut_ptr());
            let sel_w = SyncPtr(scratch.sel_w.as_mut_ptr());
            let sh_w = SyncPtr(scratch.shared_w.as_mut_ptr());
            pool.parallel_for(b, |_tid, bi| {
                let x = std::slice::from_raw_parts(xn.get().add(bi * d), d);
                ROUTER_TMP.with(|cell| {
                    let mut probs = cell.borrow_mut();
                    probs.clear();
                    probs.extend((0..ne).map(|e| dot_f32(&self.router[e * d..(e + 1) * d], x)));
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
            &scratch.xn,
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
                .fetch(layer, &wanted, src, pool)
                .unwrap_or_else(|e| panic!("reading MoE experts of layer {layer} from the GGUF: {e}"));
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
                    silu_mul_inplace_f32(gf, uf);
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
