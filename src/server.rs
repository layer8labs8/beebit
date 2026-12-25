//! Pure-Rust Zero-Dependency Ollama & OpenAI Compatible HTTP/1.1 + SSE Server (`beebit serve`).
//!
//! Features:
//! - Zero external crates (`std::net::TcpListener` only).
//! - Embedded dark-mode **BeeBit Studio Web UI** at `GET /`.
//! - OpenAI-compatible API: `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (SSE streaming + JSON).
//! - Ollama-compatible API: `GET /api/tags`, `POST /api/chat`, `POST /api/generate`, `GET /api/beebit/status`.
//! - Supports full sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`, `stop`),
//!   persistent SSD+RAM Radix KV-Cache, and greedy speculative decoding (disabled automatically when `temperature > 0`).

use crate::fast_head::LmHeadStrategy;
use crate::gguf::GgufFile;
use crate::gpu::{list_gpu_devices, GpuLayersMode};
use crate::memory::process_rss_bytes;
use crate::pull::{
    addon_note, default_models_dir, discover_local_models, fetch_gguf_head, repo_head_file, list_hf_repo_ggufs, lookup_catalog,
    pull_model_with_progress, quant_of_filename, sanitize_pull_filename, search_hf_gguf_repos,
    name_matches_pattern, size_label_billions, PullProgress, MODEL_CATALOG, SUPPORTED_FAMILIES,
    UNSUPPORTED_FAMILIES,
};
use crate::engine::{DecodeScratch, Engine, EngineMode, KvCache, ModelConfig, AUTO_CONTEXT};
use crate::radix_kv::RadixKvCache;
use crate::sampler::{Sampler, SamplingParams};
use crate::speculative::{can_speculate, step_speculative, DraftModelRunner, SpeculativeStats};
use crate::threadpool::{SubCorePool, ThermalProfile};
use crate::tokenizer::{BpeTokenizer, ChatTemplateFamily, Utf8Stream};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, SocketAddr, Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LockResult, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const WEB_UI_HTML: &str = include_str!("web_ui.html");
const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Security configuration for `beebit serve` (F2: CORS Origin enforcement + optional API key).
#[derive(Debug, Clone, Default)]
pub struct ServerSecurity {
    /// Additional allowed browser `Origin` entries (`--allow-origin` / `BEEBIT_ORIGINS`).
    /// Standard loopback origins (`http://localhost[:port]`, `http://127.0.0.1[:port]`,
    /// `http://[::1][:port]`) are always permitted.
    pub allowed_origins: Vec<String>,
    /// Optional API key required via `Authorization: Bearer <key>` on API/MCP routes.
    pub api_key: Option<String>,
    /// Open phone access at start (`--phone`); the web page can switch it on later.
    pub phone: bool,
}

/// Configuration enabling Ollama-compatible dynamic model switching in `beebit serve`.
#[derive(Debug, Clone)]
pub struct DynamicModelConfig {
    pub active_path: PathBuf,
    pub models_dir: Option<PathBuf>,
    pub ctx_len: usize,
    pub ram_budget_mb: Option<usize>,
    pub gpu_mode: GpuLayersMode,
    pub gpu_device: Option<usize>,
    pub kv_cache_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiEndpoint {
    /// `/v1/chat/completions`, `/v1/completions` (default `temperature = 1.0`).
    OpenAi,
    /// `/api/chat`, `/api/generate` (default `temperature = 0.8`, `top_k = 40`, `top_p = 0.9`, `repeat_penalty = 1.1`).
    Ollama,
}

pub struct ServerState {
    pub engine: Engine,
    pub tokenizer: BpeTokenizer,
    pub pool: SubCorePool,
    pub kv: KvCache,
    pub scratch: DecodeScratch,
    pub radix_kv: RadixKvCache,
    pub draft_runner: Option<DraftModelRunner>,
    pub mode: EngineMode,
    pub head_strategy: LmHeadStrategy,
    pub mode_name: String,
    pub model_name: String,
    pub default_max_tokens: usize,
    pub default_sampling: SamplingParams,
    /// True when `--temp` was explicitly passed on the `beebit serve` CLI; otherwise each API
    /// endpoint uses its ecosystem default (`OpenAI`: temp=1.0, `Ollama`: temp=0.8).
    pub temp_explicit: bool,
    pub use_speculative: bool,
    /// Origin allow-list & optional Bearer API key (F2).
    pub security: ServerSecurity,
    /// Optional dynamic model switching across locally discovered GGUF models.
    pub dynamic_models: Option<DynamicModelConfig>,
    /// Optional per-token thermal pacing delay in milliseconds (`--thermal cool` / `--cool-ms`).
    pub cool_ms: u64,
}

/// What the server can tell about itself without the model: see [`Server`].
#[derive(Debug, Clone)]
pub struct ServerInfo {
    security: ServerSecurity,
    model_name: String,
    arch: String,
    mode_name: String,
    thermal: &'static str,
    cool_ms: u64,
    backend: String,
    layer_bytes: usize,
    gpu_layers: usize,
    gpu_vram_bytes: usize,
    ctx_len: usize,
    ctx_max: usize,
    kv_bytes_per_token: usize,
    threads: usize,
    has_draft: bool,
    active_path: Option<PathBuf>,
    models_dir: Option<PathBuf>,
}

/// The server state behind its lock, which a reply holds until its last token, plus a copy of the
/// facts that pages, health checks and model lists ask for, so those never wait for a reply.
pub struct Server {
    state: Mutex<ServerState>,
    seen: Mutex<ServerInfo>,
    phone: Mutex<Option<PhoneAccess>>,
}

/// A second listener on the computer's Wi-Fi address. Everything that comes through it needs `code`.
struct PhoneAccess {
    addr: SocketAddr,
    code: String,
    stop: Arc<AtomicBool>,
}

impl PhoneAccess {
    fn close(self) {
        self.stop.store(true, Ordering::Release);
        // Wakes the thread that waits for a connection, so it sees `stop` and frees the port.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(500));
    }
}

/// The link a phone opens. The code sits after `#`, which browsers never send over the network.
fn phone_url(addr: SocketAddr, code: &str) -> String {
    format!("http://{addr}/#key={code}")
}

impl Server {
    pub fn new(state: ServerState) -> Self {
        let seen = Mutex::new(state.info());
        Self { state: Mutex::new(state), seen, phone: Mutex::new(None) }
    }

    /// Lets phones in at `ip`, at `port` or one of the next free ones. Returns the address.
    pub fn phone_on(self: &Arc<Self>, ip: IpAddr, port: u16, code: String) -> Result<SocketAddr, String> {
        let mut phone = self.phone.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = phone.as_mut().filter(|p| p.addr.ip() == ip) {
            p.code = code;
            return Ok(p.addr);
        }
        if let Some(old) = phone.take() {
            old.close();
        }
        let listener = (0..10u16)
            .find_map(|i| TcpListener::bind((ip, port.checked_add(i)?)).ok())
            .ok_or_else(|| format!("Could not open {ip}:{port} for the phone"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));
        let (shared, stopped) = (Arc::clone(self), Arc::clone(&stop));
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let Ok(stream) = stream else {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                };
                let sh = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let Some(code) = sh.phone_link().map(|(_, code)| code) else { return };
                    let _ = serve_connection(stream, sh, Some(&code));
                });
            }
        });
        *phone = Some(PhoneAccess { addr, code, stop });
        Ok(addr)
    }

    pub fn phone_off(&self) {
        if let Some(p) = self.phone.lock().unwrap_or_else(|e| e.into_inner()).take() {
            p.close();
        }
    }

    /// Address and code of open phone access.
    fn phone_link(&self) -> Option<(SocketAddr, String)> {
        self.phone.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| (p.addr, p.code.clone()))
    }

    pub fn lock(&self) -> LockResult<MutexGuard<'_, ServerState>> {
        self.state.lock()
    }

    /// Keeps the facts current while `st` stays locked, e.g. after a request loaded another model.
    fn note(&self, st: &ServerState) -> ServerInfo {
        let info = st.info();
        *self.seen.lock().unwrap_or_else(|e| e.into_inner()) = info.clone();
        info
    }

    /// The current facts, or the latest noted ones while a reply is being written.
    fn info(&self) -> ServerInfo {
        match self.state.try_lock() {
            Ok(st) => self.note(&st),
            Err(TryLockError::Poisoned(e)) => self.note(&e.into_inner()),
            Err(TryLockError::WouldBlock) => self.seen.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }
}

impl ServerInfo {
    /// Lists all locally available models (active model first, plus deduplicated discovered GGUFs).
    /// Returns `(display_name, file_size_bytes, full_path, is_active)`.
    pub fn list_available_models(&self) -> Vec<(String, u64, PathBuf, bool)> {
        let mut out = Vec::new();
        let mut seen = HashSet::<String>::new();

        let active_path = self.active_path.clone().unwrap_or_else(|| PathBuf::from(&self.model_name));
        let active_size = std::fs::metadata(&active_path)
            .map(|m| m.len())
            .unwrap_or(self.layer_bytes as u64);
        let active_key = canonical_path_key(&active_path);
        seen.insert(active_key);
        out.push((self.model_name.clone(), active_size, active_path.clone(), true));

        let custom_dir = self.models_dir.as_deref();
        let mut search_dirs: Vec<Option<&Path>> = vec![custom_dir];
        let parent_dir = active_path.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(pd) = parent_dir {
            if custom_dir != Some(pd) {
                search_dirs.push(Some(pd));
            }
        }
        for dir in search_dirs {
            for (short_opt, size, path) in discover_local_models(dir) {
                let key = canonical_path_key(&path);
                if seen.insert(key) {
                    let display = short_opt
                        .map(|s| s.to_string())
                        .or_else(|| path.file_name().map(|n| n.to_string_lossy().into_owned()))
                        .unwrap_or_else(|| path.display().to_string());
                    out.push((display, size, path, false));
                }
            }
        }
        out
    }
}

impl ServerState {
    fn info(&self) -> ServerInfo {
        let dynamic = self.dynamic_models.as_ref();
        ServerInfo {
            security: self.security.clone(),
            model_name: self.model_name.clone(),
            arch: self.engine.cfg.arch.clone(),
            mode_name: self.mode_name.clone(),
            thermal: self.pool.thermal_profile().as_str(),
            cool_ms: self.cool_ms,
            backend: format_backend_short(&self.engine),
            layer_bytes: self.engine.resident_layer_bytes as usize,
            gpu_layers: self.engine.gpu_layers,
            gpu_vram_bytes: self.engine.gpu_vram_bytes as usize,
            ctx_len: self.engine.cfg.max_seq_len,
            ctx_max: self.engine.cfg.train_ctx,
            kv_bytes_per_token: self.engine.cfg.kv_bytes_per_token() as usize,
            threads: self.pool.active_threads(),
            has_draft: self.draft_runner.is_some(),
            active_path: dynamic.map(|d| d.active_path.clone()),
            models_dir: dynamic.and_then(|d| d.models_dir.clone()),
        }
    }

    /// See [`ServerInfo::list_available_models`].
    pub fn list_available_models(&self) -> Vec<(String, u64, PathBuf, bool)> {
        self.info().list_available_models()
    }

    /// Checks whether `spec` refers to the currently loaded model (by name, stem, or catalog alias).
    pub fn matches_active_model(&self, spec: &str) -> bool {
        let norm = normalize_model_tag(spec);
        if norm.is_empty() {
            return true;
        }
        if self.model_name.eq_ignore_ascii_case(norm) {
            return true;
        }
        if let Some(stem) = Path::new(&self.model_name).file_stem().and_then(|s| s.to_str()) {
            if stem.eq_ignore_ascii_case(norm) {
                return true;
            }
        }
        if let Some(entry) = lookup_catalog(norm) {
            if self.model_name.eq_ignore_ascii_case(entry.filename)
                || self.model_name.eq_ignore_ascii_case(entry.name)
            {
                return true;
            }
        }
        if let Some(ref dcfg) = self.dynamic_models {
            if let Some(fname) = dcfg.active_path.file_name().and_then(|s| s.to_str()) {
                if fname.eq_ignore_ascii_case(norm) {
                    return true;
                }
            }
            if let Some(stem) = dcfg.active_path.file_stem().and_then(|s| s.to_str()) {
                if stem.eq_ignore_ascii_case(norm) {
                    return true;
                }
            }
        }
        false
    }

    /// Resolves a client-requested model identifier ONLY against discovered local GGUF models
    /// (never allows arbitrary filesystem path traversal via HTTP).
    pub fn find_local_model_path(&self, spec: &str) -> Option<PathBuf> {
        let norm = normalize_model_tag(spec);
        if norm.is_empty() {
            return None;
        }
        let cat_filename = lookup_catalog(norm).map(|c| c.filename);
        let available = self.list_available_models();
        for (display, _, path, _) in &available {
            if display.eq_ignore_ascii_case(norm) {
                return Some(path.clone());
            }
            if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                if fname.eq_ignore_ascii_case(norm)
                    || cat_filename.is_some_and(|cf| fname.eq_ignore_ascii_case(cf))
                {
                    return Some(path.clone());
                }
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                if stem.eq_ignore_ascii_case(norm) {
                    return Some(path.clone());
                }
            }
        }
        None
    }

    /// Loads any local `.gguf` file into this server state, optionally overriding `GpuLayersMode`.
    pub fn load_model_from_path(
        &mut self,
        target_path: &Path,
        gpu_override: Option<GpuLayersMode>,
    ) -> Result<(), String> {
        let dcfg = self.dynamic_models.clone().unwrap_or(DynamicModelConfig {
            active_path: target_path.to_path_buf(),
            models_dir: None,
            ctx_len: self.engine.cfg.max_seq_len,
            ram_budget_mb: None,
            gpu_mode: GpuLayersMode::Auto,
            gpu_device: None,
            kv_cache_dir: None,
        });
        let gpu_mode = gpu_override.unwrap_or(dcfg.gpu_mode);

        let t0 = Instant::now();
        let gguf = GgufFile::open(target_path)
            .map_err(|e| format!("Failed to open requested model '{}': {e}", target_path.display()))?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)
            .map_err(|e| format!("Failed to load tokenizer for '{}': {e}", target_path.display()))?;
        let load = |st: &Self, gguf: &GgufFile, ctx: usize, gpu: GpuLayersMode| {
            Engine::load_with_gpu(gguf, &st.pool, st.mode, ctx, dcfg.ram_budget_mb, gpu, dcfg.gpu_device)
        };
        // The loaded model makes room first, and comes back if the new one cannot be loaded.
        let old = self.dynamic_models.as_ref().and_then(|d| GgufFile::open(&d.active_path).ok());
        if old.is_some() {
            self.engine.release();
            self.kv = KvCache::new(&ModelConfig { max_seq_len: 1, ..self.engine.cfg.clone() });
        }
        let engine = match load(self, &gguf, dcfg.ctx_len, gpu_mode) {
            Ok(e) => e,
            Err(e) => {
                if let Some(old) = old {
                    self.engine = load(self, &old, self.engine.cfg.max_seq_len, dcfg.gpu_mode).unwrap_or_else(|e| {
                        eprintln!("[BeeBit Serve] Cannot load '{}' again: {e}", old.path.display());
                        std::process::exit(1);
                    });
                    self.kv = self.engine.new_kv_cache();
                }
                return Err(format!("Failed to load requested model '{}': {e}", target_path.display()));
            }
        };

        let new_name = target_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| target_path.display().to_string());
        // The same model again (other context, CPU/GPU): its arena is locked by the cache in use.
        self.radix_kv.close_disk();
        let radix_kv = RadixKvCache::new(&gguf.path, &engine.cfg, dcfg.kv_cache_dir.clone(), 256);
        engine.preload_experts(&gguf.path, dcfg.kv_cache_dir.as_deref());
        let kv = engine.new_kv_cache();
        let scratch = engine.new_scratch(&self.pool);

        eprintln!(
            "[BeeBit Serve] Loaded model: {} ({}, backend={}, {:.1} MiB layer RAM) in {:.1} ms",
            new_name,
            engine.cfg.arch,
            format_backend_short(&engine),
            engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        self.engine = engine;
        self.tokenizer = tokenizer;
        self.kv = kv;
        self.scratch = scratch;
        self.radix_kv = radix_kv;
        self.draft_runner = None;
        self.model_name = new_name;
        let mut updated = dcfg;
        updated.active_path = target_path.to_path_buf();
        updated.gpu_mode = gpu_mode;
        self.dynamic_models = Some(updated);
        Ok(())
    }

    /// Changes the working context (KV-cache size) by reloading the active model, like Ollama does
    /// for a new `num_ctx`. The engine clamps it to the model's trained length and to free RAM.
    /// Asking again for the same value is a no-op.
    pub fn set_context_len(&mut self, requested: usize) -> Result<(), String> {
        let requested = requested.clamp(256, 1 << 24);
        let mut dcfg = self.dynamic_models.clone().unwrap_or(DynamicModelConfig {
            active_path: PathBuf::from(&self.model_name),
            models_dir: None,
            ctx_len: self.engine.cfg.max_seq_len,
            ram_budget_mb: None,
            gpu_mode: GpuLayersMode::Auto,
            gpu_device: None,
            kv_cache_dir: None,
        });
        if dcfg.ctx_len == requested || self.engine.cfg.max_seq_len == requested {
            return Ok(());
        }
        let path = dcfg.active_path.clone();
        if !path.is_file() {
            return Err("context can only be changed when the model was loaded from a file".into());
        }
        let previous = dcfg.ctx_len;
        dcfg.ctx_len = requested;
        self.dynamic_models = Some(dcfg);
        eprintln!("[BeeBit] Changing context to {requested} tokens (reloading the model)...");
        if let Err(e) = self.load_model_from_path(&path, None) {
            if let Some(d) = self.dynamic_models.as_mut() {
                d.ctx_len = previous;
            }
            return Err(e);
        }
        Ok(())
    }

    /// Longer context for a prompt that does not fit, when nobody chose the length: `fits` says whether
    /// a length is enough, `partly` whether one that is still too short helps. Stays as it is when the RAM free now is too little for a longer one.
    fn grow_context(&mut self, partly: bool, fits: impl Fn(usize) -> bool) {
        let cfg = &self.engine.cfg;
        let now = cfg.max_seq_len;
        if fits(now) || self.dynamic_models.as_ref().is_none_or(|d| d.ctx_len != AUTO_CONTEXT) {
            return;
        }
        let longer = cfg.longer_contexts();
        let Some(n) = longer.iter().copied().find(|&n| fits(n)).or(longer.last().copied().filter(|_| partly)) else { return };
        if let Err(e) = self.set_context_len(n) {
            eprintln!("[BeeBit] The context stays at {now} tokens: {e}");
        }
        // Still nobody's choice: the next model gets a length of its own.
        if let Some(d) = self.dynamic_models.as_mut() {
            d.ctx_len = AUTO_CONTEXT;
        }
    }

    /// Applies Ollama's `options.num_ctx` when a request carries one.
    fn apply_num_ctx(&mut self, body: &str) -> Result<(), String> {
        match json_get_usize(body, "num_ctx") {
            Some(n) if n > 0 => self.set_context_len(n),
            _ => Ok(()),
        }
    }

    /// Dynamically switches the active model when an Ollama/OpenAI client requests another
    /// locally discovered `.gguf` model. Unknown placeholder names (e.g. `"gpt-4"`, `"default"`)
    /// fall back to the active model for broad OpenAI client compatibility.
    pub fn ensure_model_loaded(&mut self, requested: Option<&str>) -> Result<(), String> {
        let Some(raw_spec) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        if self.matches_active_model(raw_spec) {
            return Ok(());
        }
        let Some(dcfg) = self.dynamic_models.clone() else {
            return Ok(());
        };
        let Some(target_path) = self.find_local_model_path(raw_spec) else {
            // Like llama-server: unknown names (e.g. "gpt-4o-mini" from OpenAI SDKs) are served
            // by the loaded model. Say so once per name so a typo is visible in the log.
            static WARNED: std::sync::OnceLock<Mutex<std::collections::HashSet<String>>> =
                std::sync::OnceLock::new();
            let warned = WARNED.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
            if warned.lock().unwrap_or_else(|e| e.into_inner()).insert(raw_spec.to_string()) {
                eprintln!(
                    "[BeeBit] Model '{raw_spec}' not found locally; answering with the loaded model '{}'",
                    self.model_name
                );
            }
            return Ok(());
        };
        if canonical_path_key(&target_path) == canonical_path_key(&dcfg.active_path) {
            return Ok(());
        }
        self.load_model_from_path(&target_path, None)
    }
}

fn canonical_path_key(p: &Path) -> String {
    let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon.to_string_lossy().to_ascii_lowercase()
}

fn normalize_model_tag(spec: &str) -> &str {
    let s = spec.trim();
    if let Some(stripped) = s.strip_suffix(":latest") {
        stripped.trim()
    } else if let Some(stripped) = s.strip_suffix(":LATEST") {
        stripped.trim()
    } else {
        s
    }
}

/// Checks whether a browser `Origin` header is permitted by `ServerSecurity` (F2).
///
/// Permits `http://localhost[:port]`, `http://127.0.0.1[:port]`, `http://[::1][:port]`,
/// and any exact match (or explicit `*`) in `extra_allowed`. Rejects lookalike hosts such
/// as `http://localhost.evil.com` or `https://evil.example`.
pub fn is_origin_allowed(origin: &str, extra_allowed: &[String]) -> bool {
    let trimmed = origin.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    if is_loopback_origin(trimmed) {
        return true;
    }
    for entry in extra_allowed {
        let e = entry.trim().trim_end_matches('/');
        if e == "*" || (!e.is_empty() && e.eq_ignore_ascii_case(trimmed)) {
            return true;
        }
    }
    false
}

fn is_valid_port_str(port_str: &str) -> bool {
    !port_str.is_empty()
        && port_str.len() <= 5
        && port_str.bytes().all(|b| b.is_ascii_digit())
        && port_str.parse::<u16>().is_ok_and(|p| p > 0)
}

fn is_loopback_hostname(host_lower: &str) -> bool {
    if matches!(host_lower, "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    if let Some(sub) = host_lower.strip_suffix(".localhost") {
        return !sub.is_empty()
            && !sub.starts_with('.')
            && !sub.ends_with('.')
            && !sub.contains("..")
            && sub
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'));
    }
    false
}

/// Parses an HTTP `Host` header value (`host` or `host:port` or `[ipv6]:port`) into its
/// lowercase hostname/IP (without brackets) if syntactically valid.
fn parse_host_header(host_hdr: &str) -> Option<String> {
    let trimmed = host_hdr.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#'))
    {
        return None;
    }
    let host_part = if let Some(rest) = trimmed.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        if inside.is_empty() {
            return None;
        }
        if !after.is_empty() {
            let port_str = after.strip_prefix(':')?;
            if !is_valid_port_str(port_str) {
                return None;
            }
        }
        inside
    } else if let Some((h, port_str)) = trimmed.split_once(':') {
        if h.is_empty() || port_str.contains(':') || !is_valid_port_str(port_str) {
            return None;
        }
        h
    } else {
        trimmed
    };
    Some(host_part.to_ascii_lowercase())
}

/// Validates the HTTP `Host` header to defeat DNS-rebinding attacks against local `GET`/`POST`
/// endpoints (e.g. `evil.example` resolving to `127.0.0.1`).
///
/// Permits loopback hostnames (`localhost`, `*.localhost` such as `beebit.localhost`, `127.0.0.1`,
/// `[::1]`), the socket's own bound IP literal (for direct LAN IP access under `--host 0.0.0.0`),
/// and hostnames explicitly listed in `extra_allowed` (`--allow-origin` / `BEEBIT_ORIGINS`).
pub fn is_host_allowed(
    host_hdr: &str,
    local_ip: Option<IpAddr>,
    extra_allowed: &[String],
) -> bool {
    let Some(host_lower) = parse_host_header(host_hdr) else {
        return false;
    };
    if is_loopback_hostname(&host_lower) {
        return true;
    }
    if let Some(ip) = local_ip {
        if host_lower.parse::<IpAddr>().ok() == Some(ip) {
            return true;
        }
    }
    for entry in extra_allowed {
        let e = entry.trim().trim_end_matches('/');
        if e == "*" {
            return true;
        }
        let authority = e
            .strip_prefix("http://")
            .or_else(|| e.strip_prefix("https://"))
            .unwrap_or(e)
            .split('/')
            .next()
            .unwrap_or("");
        if let Some(allowed_host) = parse_host_header(authority) {
            if allowed_host == host_lower {
                return true;
            }
        }
    }
    false
}

/// Returns true when a request is permitted to invoke mutating `/api/beebit/*` admin routes
/// (`pull`, `hf`, `select`, `gpu`, `thermal`): requires either a loopback peer or a verified
/// `--api-key` Bearer token (blocks unauthenticated LAN control when bound to `0.0.0.0`).
pub fn is_admin_access_allowed(peer_is_loopback: bool, has_valid_api_key: bool) -> bool {
    peer_is_loopback || has_valid_api_key
}

/// `origin` is the page served under this very `Host`: same scheme, name and port.
pub fn is_own_origin(origin: &str, host_header: &str) -> bool {
    origin.trim().strip_prefix("http://").is_some_and(|o| !o.is_empty() && o.eq_ignore_ascii_case(host_header.trim()))
}

fn is_loopback_origin(origin: &str) -> bool {
    let Some(rest) = origin.strip_prefix("http://") else {
        return false;
    };
    parse_host_header(rest).is_some_and(|h| is_loopback_hostname(&h))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn run_server(addr: &str, state: ServerState) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    run_server_with_listener(listener, addr, state)
}

pub fn run_server_with_listener(
    listener: TcpListener,
    addr: &str,
    state: ServerState,
) -> std::io::Result<()> {
    let shared = Arc::new(Server::new(state));
    {
        let st = shared.lock().unwrap_or_else(|e| e.into_inner());
        let host_part = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr);
        if !matches!(host_part, "127.0.0.1" | "localhost" | "::1" | "[::1]") {
            eprintln!(
                "[BeeBit Security] WARNING: Binding to non-loopback address '{addr}'. {}",
                if st.security.api_key.is_some() {
                    "Bearer API key authentication is ENABLED."
                } else {
                    "Consider passing --api-key <secret> and restricting --allow-origin."
                }
            );
        }
        println!("==================================================================");
        println!(" BeeBit Pure-Rust Server Ready (OpenAI + Ollama Compatible API)");
        println!("  Web UI:     http://{addr}/");
        println!("  OpenAI API: http://{addr}/v1/chat/completions  |  /v1/models");
        println!("  Ollama API: http://{addr}/api/chat  |  /api/generate  |  /api/tags  |  /api/show  |  /api/ps");
        println!("  MCP HTTP:   http://{addr}/mcp");
        println!(
            "  Model:      {} ({}, {:.1} MiB layer RAM, mode={}, ctx={}, thermal={})",
            st.model_name,
            st.engine.cfg.arch,
            st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
            st.mode_name,
            st.engine.cfg.max_seq_len,
            st.pool.thermal_profile().as_str()
        );
        println!(
            "  Security:   Origin allowlist (loopback + {} extra) | API Key={}",
            st.security.allowed_origins.len(),
            if st.security.api_key.is_some() { "ON" } else { "OFF" }
        );
        println!(
            "  Features:   Radix SSD KV-Cache ON | Dynamic Models={} | Sampling+TopK FastHead | Speculative={}",
            if st.dynamic_models.is_some() { "ON" } else { "OFF" },
            if st.draft_runner.is_some() {
                "Dual-Model + Prompt-Lookup (greedy only)"
            } else if st.use_speculative {
                "Prompt-Lookup Suffix Matcher (greedy only)"
            } else {
                "Standard"
            }
        );
        println!("==================================================================");
    }

    if shared.info().security.phone {
        let port = listener.local_addr().map_or(11434, |a| a.port());
        let opened = crate::phone::lan_ip()
            .ok_or_else(|| "this computer is not on a Wi-Fi or home network".to_string())
            .and_then(|ip| shared.phone_on(ip.into(), port, crate::phone::saved_code()));
        match opened {
            Ok(addr) => {
                let url = phone_url(addr, &shared.phone_link().map(|(_, c)| c).unwrap_or_default());
                println!("  Phone:      {url}\n  Scan with a phone on the same Wi-Fi:");
                if let Some(q) = crate::phone::qr_code(&url) {
                    println!("{}", crate::phone::qr_text(&q));
                }
            }
            Err(e) => eprintln!("[BeeBit] Phone access is off: {e}"),
        }
    }

    for stream in listener.incoming().flatten() {
        let sh = Arc::clone(&shared);
        std::thread::spawn(move || {
            let _ = handle_connection(stream, sh);
        });
    }
    Ok(())
}

/// Handles a single HTTP/1.1 connection on `stream` without panicking on malformed requests.
pub fn handle_connection(stream: TcpStream, shared: Arc<Server>) -> std::io::Result<()> {
    serve_connection(stream, shared, None)
}

/// Answers one request, then ends the connection in so many words. Closing the socket is not enough
/// on Windows: a program started meanwhile (`curl` for a download) inherits it, so the client would
/// wait for that program to end and then see the connection reset.
fn serve_connection(stream: TcpStream, shared: Arc<Server>, phone_code: Option<&str>) -> std::io::Result<()> {
    let end = stream.try_clone()?;
    let res = answer_request(stream, shared, phone_code);
    let _ = end.shutdown(Shutdown::Write);
    res
}

/// `phone_code` is set for connections that came in through [`PhoneAccess`]: they must bring that
/// code (or the `--api-key`) and never count as this computer, whatever address they come from.
fn answer_request(mut stream: TcpStream, shared: Arc<Server>, phone_code: Option<&str>) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json_error(&mut stream, "400 Bad Request", "Malformed HTTP request line", None);
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");
    let is_http_1_1 = parts.get(2).is_some_and(|v| v.eq_ignore_ascii_case("HTTP/1.1"));

    let mut content_length = 0usize;
    let mut header_count = 0usize;
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    let mut auth_header: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > 128 {
            return write_json_error(&mut stream, "400 Bad Request", "Too many HTTP headers", None);
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(n) => content_length = n,
                    Err(_) => {
                        return write_json_error(
                            &mut stream,
                            "400 Bad Request",
                            "Invalid Content-Length header",
                            None,
                        );
                    }
                }
            } else if k.eq_ignore_ascii_case("host") {
                if host_header.is_some() {
                    return write_json_error(
                        &mut stream,
                        "400 Bad Request",
                        "Duplicate Host header",
                        None,
                    );
                }
                host_header = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("origin") {
                origin_header = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("authorization") {
                auth_header = Some(v.trim().to_string());
            }
        }
    }

    // Security: Enforce Host allowlist (blocks DNS rebinding on GET & POST), Origin allowlist, and API key.
    let (allowed_origins, required_api_key) = {
        let security = shared.info().security;
        (security.allowed_origins, security.api_key)
    };
    let local_ip = stream.local_addr().ok().map(|a| a.ip());
    let peer_is_loopback =
        phone_code.is_none() && stream.peer_addr().map(|a| a.ip().is_loopback()).unwrap_or(false);
    if let Some(ref host_val) = host_header {
        if !is_host_allowed(host_val, local_ip, &allowed_origins) {
            return write_json_error(
                &mut stream,
                "403 Forbidden",
                "Host header not allowed by BeeBit server policy",
                None,
            );
        }
    } else if is_http_1_1 {
        return write_json_error(
            &mut stream,
            "400 Bad Request",
            "Missing required Host header",
            None,
        );
    }

    let cors_origin: Option<String> = if let Some(ref orig) = origin_header {
        // The page BeeBit itself served over the network. Its `Host` was checked above.
        let own_page = host_header.as_deref().is_some_and(|h| is_own_origin(orig, h));
        if !own_page && !is_origin_allowed(orig, &allowed_origins) {
            return write_json_error(
                &mut stream,
                "403 Forbidden",
                "Origin not allowed by BeeBit server policy",
                None,
            );
        }
        Some(orig.clone())
    } else {
        None
    };
    let cors_ref = cors_origin.as_deref();

    if method == "OPTIONS" {
        return write_response(&mut stream, "204 No Content", "text/plain", "", cors_ref);
    }

    // Optional Bearer API key check (Web UI `/` and `HEAD /` remain accessible).
    let is_public_ui = matches!((method, path), ("GET", "/") | ("HEAD", "/") | ("GET", "/index.html"));
    let mut has_valid_api_key = false;
    let accepted_keys: Vec<&str> = required_api_key.as_deref().into_iter().chain(phone_code).collect();
    if !accepted_keys.is_empty() {
        if !is_public_ui {
            let provided = auth_header
                .as_deref()
                .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
                .unwrap_or("");
            if !accepted_keys.iter().any(|k| constant_time_eq(provided.as_bytes(), k.as_bytes())) {
                return write_json_error(
                    &mut stream,
                    "401 Unauthorized",
                    "Missing or invalid Bearer API key",
                    cors_ref,
                );
            }
            has_valid_api_key = true;
        }
    }

    // Restrict mutating/admin `/api/beebit/*` routes on LAN (`--host 0.0.0.0`) unless `--api-key` is verified.
    let is_beebit_admin = matches!(
        (method, path),
        ("POST", "/api/beebit/thermal")
            | ("POST", "/api/beebit/select")
            | ("POST", "/api/beebit/gpu")
            | ("POST", "/api/beebit/context")
            | ("POST", "/api/beebit/hf")
            | ("POST", "/api/beebit/pull")
            | ("GET", "/api/beebit/pull/status")
    );
    if is_beebit_admin && !is_admin_access_allowed(peer_is_loopback, has_valid_api_key) {
        return write_json_error(
            &mut stream,
            "403 Forbidden",
            "Admin endpoint restricted to loopback unless --api-key is configured",
            cors_ref,
        );
    }

    // Only this computer may open the file dialog, or see and change phone access.
    if !peer_is_loopback && matches!(path, "/api/beebit/browse" | "/api/beebit/phone") {
        return write_json_error(&mut stream, "403 Forbidden", "Only allowed on the computer itself", cors_ref);
    }

    // The saved chats: only for BeeBit's own page on this computer, not for other pages it lets in.
    if matches!(path, "/api/beebit/chats" | "/api/beebit/chats/delete") {
        let other_page = origin_header.as_deref().is_some_and(|o| !host_header.as_deref().is_some_and(|h| is_own_origin(o, h)));
        if !peer_is_loopback || other_page {
            return write_json_error(&mut stream, "403 Forbidden", "Only allowed on the computer itself", cors_ref);
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        return write_json_error(
            &mut stream,
            "413 Payload Too Large",
            "Request body exceeds 8 MiB limit",
            cors_ref,
        );
    }

    let mut body = vec![0u8; content_length];
    if !body.is_empty() {
        if reader.read_exact(&mut body).is_err() {
            return write_json_error(&mut stream, "400 Bad Request", "Truncated request body", cors_ref);
        }
    }
    let body_str = match std::str::from_utf8(&body) {
        Ok(s) => s,
        Err(_) => {
            return write_json_error(
                &mut stream,
                "400 Bad Request",
                "Request body is not valid UTF-8",
                cors_ref,
            );
        }
    };

    // A phone chats with the model that runs on the computer. Everything that would change the
    // model, its context, the downloads or the power stays with the computer.
    let from_phone = phone_code.is_some();
    let phone_may = matches!(
        (method, path),
        ("GET", "/api/version" | "/api/beebit/status" | "/api/tags" | "/v1/models") | ("POST", "/v1/chat/completions")
    );
    if from_phone && !is_public_ui && !phone_may {
        return write_json_error(&mut stream, "403 Forbidden", "Only allowed on the computer itself", cors_ref);
    }

    match (method, path) {
        ("HEAD", "/") => write_response(&mut stream, "200 OK", "text/plain", "", cors_ref),
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", WEB_UI_HTML, cors_ref)
        }
        ("GET", "/api/version") => {
            let json = format!("{{\"version\":\"{}\"}}", env!("CARGO_PKG_VERSION"));
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("GET", "/api/beebit/status") => {
            let mut json = format_status_json(&shared.info());
            if from_phone {
                json.insert_str(1, "\"phone\":true,");
            }
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("POST", "/api/beebit/thermal") => {
            if !validate_json_object(body_str) {
                return write_json_error(&mut stream, "400 Bad Request", "Invalid JSON", cors_ref);
            }
            let Some(prof_str) = json_get_string(body_str, "profile") else {
                return write_json_error(&mut stream, "400 Bad Request", "Missing 'profile'", cors_ref);
            };
            let Some(profile) = ThermalProfile::parse(&prof_str) else {
                return write_json_error(
                    &mut stream,
                    "400 Bad Request",
                    "Invalid profile (expected performance|balanced|cool)",
                    cors_ref,
                );
            };
            let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
            st.pool.set_thermal_profile(profile);
            st.cool_ms = json_get_u64(body_str, "cool_ms").unwrap_or_else(|| profile.default_cool_ms());
            let json = format_status_json(&shared.note(&st));
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("POST", "/api/beebit/select") => {
            if !validate_json_object(body_str) {
                return write_json_error(&mut stream, "400 Bad Request", "Invalid JSON", cors_ref);
            }
            let Some(req_model) = json_get_string(body_str, "model") else {
                return write_json_error(&mut stream, "400 Bad Request", "Missing 'model'", cors_ref);
            };
            let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
            if !st.matches_active_model(&req_model) && st.find_local_model_path(&req_model).is_none() {
                return write_json_error(
                    &mut stream,
                    "404 Not Found",
                    &format!("Model '{}' not found locally", req_model),
                    cors_ref,
                );
            }
            if let Err(msg) = st.ensure_model_loaded(Some(&req_model)) {
                return write_json_error(&mut stream, "500 Internal Server Error", &msg, cors_ref);
            }
            let json = format_status_json(&shared.note(&st));
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("POST", "/api/beebit/gpu") => {
            handle_beebit_gpu(&mut stream, body_str, shared, cors_ref)
        }
        ("POST", "/api/beebit/context") => {
            if !validate_json_object(body_str) {
                return write_json_error(&mut stream, "400 Bad Request", "Invalid JSON", cors_ref);
            }
            let Some(ctx) = json_get_usize(body_str, "ctx") else {
                return write_json_error(&mut stream, "400 Bad Request", "Missing 'ctx' (tokens)", cors_ref);
            };
            let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(msg) = st.set_context_len(ctx) {
                return write_json_error(&mut stream, "500 Internal Server Error", &msg, cors_ref);
            }
            let json = format_status_json(&shared.note(&st));
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("GET", "/api/beebit/phone") => {
            write_response(&mut stream, "200 OK", "application/json", &format_phone_json(&shared), cors_ref)
        }
        ("POST", "/api/beebit/phone") => {
            let action = json_get_string(body_str, "action").unwrap_or_default();
            let code = match action.as_str() {
                "off" => {
                    shared.phone_off();
                    return write_response(&mut stream, "200 OK", "application/json", &format_phone_json(&shared), cors_ref);
                }
                "on" => crate::phone::saved_code(),
                "new_code" => crate::phone::save_code(crate::phone::new_code()),
                _ => return write_json_error(&mut stream, "400 Bad Request", "'action' must be on, off or new_code", cors_ref),
            };
            let port = stream.local_addr().map_or(11434, |a| a.port());
            let opened = crate::phone::lan_ip()
                .ok_or_else(|| "This computer is not on a Wi-Fi or home network".to_string())
                .and_then(|ip| shared.phone_on(ip.into(), port, code));
            match opened {
                Ok(_) => write_response(&mut stream, "200 OK", "application/json", &format_phone_json(&shared), cors_ref),
                Err(msg) => write_json_error(&mut stream, "409 Conflict", &msg, cors_ref),
            }
        }
        ("GET", "/api/beebit/chats") => {
            let all = crate::chats::list(&crate::chats::dir());
            write_response(&mut stream, "200 OK", "application/x-ndjson", &all, cors_ref)
        }
        ("POST", "/api/beebit/chats" | "/api/beebit/chats/delete") => {
            let id = if validate_json_object(body_str) { json_get_string(body_str, "id") } else { None };
            let Some(id) = id.filter(|id| crate::chats::is_id(id)) else {
                return write_json_error(&mut stream, "400 Bad Request", "Missing or invalid chat 'id'", cors_ref);
            };
            let dir = crate::chats::dir();
            let done = if path.ends_with("/delete") {
                crate::chats::delete(&dir, &id)
            } else {
                crate::chats::save(&dir, &id, body_str)
            };
            match done {
                Ok(()) => write_response(&mut stream, "200 OK", "application/json", "{\"ok\":true}", cors_ref),
                Err(e) => {
                    write_json_error(&mut stream, "500 Internal Server Error", &format!("{}: {e}", dir.display()), cors_ref)
                }
            }
        }
        ("POST", "/api/beebit/browse") => {
            handle_beebit_browse(&mut stream, shared, cors_ref)
        }
        ("GET", "/api/beebit/catalog") => {
            handle_beebit_catalog(&mut stream, shared, cors_ref)
        }
        ("GET", "/api/beebit/support") => {
            let fams: Vec<String> = SUPPORTED_FAMILIES
                .iter()
                .map(|f| {
                    format!(
                        "{{\"arch\":\"{}\",\"label\":\"{}\",\"search\":\"{}\"}}",
                        json_escape(f.arch),
                        json_escape(f.label),
                        json_escape(f.search)
                    )
                })
                .collect();
            let json = format!(
                "{{\"families\":[{}],\"unsupported\":\"{}\",\"formats\":\"{}\",\"formats_unsupported\":\"{}\"}}",
                fams.join(","),
                json_escape(UNSUPPORTED_FAMILIES),
                "Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K - Q6_K, IQ1_S - IQ4_XS, IQ4_NL, F16, BF16, F32, I2_S",
                "TQ1_0, TQ2_0, MXFP4, Q4_0_4_4/4_8/8_8, split files (-00001-of-...)"
            );
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("POST", "/api/beebit/hf") => {
            handle_beebit_hf_search(&mut stream, body_str, cors_ref)
        }
        ("POST", "/api/beebit/pull") => {
            handle_beebit_pull_start(&mut stream, body_str, shared, cors_ref)
        }
        ("GET", "/api/beebit/pull/status") => {
            let json = format_pull_status_json();
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("GET", "/v1/models") => {
            let now = unix_now();
            let models = shared.info().list_available_models();
            let items: Vec<String> = models
                .iter()
                .map(|(name, _, _, _)| {
                    format!(
                        "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"beebit\"}}",
                        json_escape(name),
                        now
                    )
                })
                .collect();
            let json = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("GET", "/api/tags") => {
            let models = shared.info().list_available_models();
            let items: Vec<String> = models
                .iter()
                .map(|(name, size, path, _)| {
                    // The file name says which quant it is (a catalog alias like `qwen3-0.6b`
                    // does not); family and size come from the file's GGUF header.
                    let file = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                    let head = local_gguf_head(path);
                    let family = head.as_ref().map_or("gguf", |h| h.arch.as_str());
                    let params = head.as_ref().and_then(|h| h.size_label.clone()).unwrap_or_default();
                    let quant = quant_of_filename(&file).map(|(q, _)| q).unwrap_or_default();
                    format!(
                        "{{\"name\":\"{}\",\"model\":\"{}\",\"size\":{},\"beebit_file\":\"{}\",\"details\":{{\"format\":\"gguf\",\"family\":\"{}\",\"parameter_size\":\"{}\",\"quantization_level\":\"{}\"}}}}",
                        json_escape(name),
                        json_escape(name),
                        size,
                        json_escape(&file),
                        json_escape(family),
                        json_escape(&params),
                        json_escape(&quant)
                    )
                })
                .collect();
            let json = format!("{{\"models\":[{}]}}", items.join(","));
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("GET", "/api/ps") => {
            let st = shared.info();
            let json = format!(
                "{{\"models\":[{{\"name\":\"{}\",\"model\":\"{}\",\"size\":{},\"size_vram\":{},\"details\":{{\"format\":\"gguf\",\"family\":\"{}\"}}}}]}}",
                json_escape(&st.model_name),
                json_escape(&st.model_name),
                st.layer_bytes + st.gpu_vram_bytes,
                st.gpu_vram_bytes,
                json_escape(&st.arch)
            );
            write_response(&mut stream, "200 OK", "application/json", &json, cors_ref)
        }
        ("POST", "/api/show") => handle_ollama_show(&mut stream, body_str, shared, cors_ref),
        ("POST", "/v1/embeddings") => {
            handle_embeddings(&mut stream, body_str, shared, cors_ref, EmbedApi::OpenAi)
        }
        ("POST", "/api/embed") => handle_embeddings(&mut stream, body_str, shared, cors_ref, EmbedApi::OllamaEmbed),
        ("POST", "/api/embeddings") => {
            handle_embeddings(&mut stream, body_str, shared, cors_ref, EmbedApi::OllamaLegacy)
        }
        ("POST", "/v1/chat/completions") => {
            handle_openai_chat(&mut stream, body_str, shared, cors_ref, from_phone)
        }
        ("POST", "/v1/completions") => {
            handle_openai_completion(&mut stream, body_str, shared, cors_ref)
        }
        ("POST", "/api/chat") => handle_ollama_chat(&mut stream, body_str, shared, cors_ref),
        ("POST", "/api/generate") => handle_ollama_generate(&mut stream, body_str, shared, cors_ref),
        ("POST", "/mcp") => {
            let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
            match crate::mcp::handle_http_mcp_with_server_state(body_str, &mut st) {
                Some(json) => write_response(&mut stream, "200 OK", "application/json", &json, cors_ref),
                None => write_response(&mut stream, "202 Accepted", "application/json", "", cors_ref),
            }
        }
        _ => write_json_error(&mut stream, "404 Not Found", "Endpoint not found", cors_ref),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmbedApi {
    /// `POST /v1/embeddings` (`input`: string or array) -> `data[].embedding`
    OpenAi,
    /// `POST /api/embed` (`input`: string or array) -> `embeddings[][]`
    OllamaEmbed,
    /// `POST /api/embeddings` (`prompt`: string) -> `embedding[]`
    OllamaLegacy,
}

fn format_f32_array(v: &[f32]) -> String {
    let mut out = String::with_capacity(v.len() * 12 + 2);
    out.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if x.is_finite() {
            out.push_str(&format!("{x}"));
        } else {
            out.push('0');
        }
    }
    out.push(']');
    out
}

/// Embeddings for OpenAI- and Ollama-style clients: last-token pooled, L2-normalised hidden
/// states of the loaded model (best with an embedding model such as Qwen3-Embedding).
fn handle_embeddings(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
    api: EmbedApi,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON", cors_origin);
    }
    let inputs = match api {
        EmbedApi::OllamaLegacy => json_get_string(body, "prompt").into_iter().collect::<Vec<_>>(),
        _ => json_get_string_or_array(body, "input"),
    };
    if inputs.is_empty() {
        let field = if api == EmbedApi::OllamaLegacy { "prompt" } else { "input" };
        return write_json_error(
            stream,
            "400 Bad Request",
            &format!("Missing '{field}' (a string or an array of strings)"),
            cors_origin,
        );
    }
    if inputs.len() > 256 {
        return write_json_error(stream, "400 Bad Request", "At most 256 inputs per request", cors_origin);
    }
    let req_model = json_get_string(body, "model");
    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(msg) = st.ensure_model_loaded(req_model.as_deref()) {
        return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
    }
    shared.note(&st);
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    for text in &inputs {
        let mut ids = st.tokenizer.encode(text);
        if st.tokenizer.add_bos_token {
            if let Some(bos) = st.tokenizer.bos_token_id {
                if ids.first().copied() != Some(bos) {
                    ids.insert(0, bos);
                }
            }
        }
        if st.tokenizer.add_eos_token && ids.last().copied() != Some(st.tokenizer.eos_token_id) {
            ids.push(st.tokenizer.eos_token_id);
        }
        if ids.is_empty() {
            ids.push(st.tokenizer.bos_token_id.unwrap_or(st.tokenizer.eos_token_id));
        }
        total_tokens += ids.len().min(st.engine.cfg.max_seq_len);
        let ServerState { engine, kv, scratch, pool, mode, .. } = &mut *st;
        pool.enter_burst();
        let v = engine.embed_last_token(&ids, kv, scratch, pool, *mode);
        pool.exit_burst();
        vectors.push(v);
    }
    let model_name = json_escape(&st.model_name);
    drop(st);

    let json = match api {
        EmbedApi::OpenAi => {
            let data: Vec<String> = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    format!("{{\"object\":\"embedding\",\"index\":{i},\"embedding\":{}}}", format_f32_array(v))
                })
                .collect();
            format!(
                "{{\"object\":\"list\",\"data\":[{}],\"model\":\"{model_name}\",\"usage\":{{\"prompt_tokens\":{total_tokens},\"total_tokens\":{total_tokens}}}}}",
                data.join(",")
            )
        }
        EmbedApi::OllamaEmbed => {
            let rows: Vec<String> = vectors.iter().map(|v| format_f32_array(v)).collect();
            format!(
                "{{\"model\":\"{model_name}\",\"embeddings\":[{}],\"prompt_eval_count\":{total_tokens}}}",
                rows.join(",")
            )
        }
        EmbedApi::OllamaLegacy => format!("{{\"embedding\":{}}}", format_f32_array(&vectors[0])),
    };
    write_response(stream, "200 OK", "application/json", &json, cors_origin)
}

fn handle_ollama_show(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON request body", cors_origin);
    }
    let req_name = json_get_string(body, "name").or_else(|| json_get_string(body, "model"));
    let st = shared.lock().unwrap_or_else(|e| e.into_inner());
    let (arch, ctx_len, n_layers, n_embd, vocab_size, label) = match req_name.as_deref() {
        Some(spec) if !st.matches_active_model(spec) => {
            if let Some(path) = st.find_local_model_path(spec) {
                match GgufFile::open(&path).and_then(|g| {
                    ModelConfig::from_gguf(&g, st.engine.cfg.max_seq_len).map(|c| (g, c))
                }) {
                    Ok((_, cfg)) => (
                        cfg.arch,
                        cfg.max_seq_len,
                        cfg.num_layers,
                        cfg.hidden_size,
                        cfg.vocab_size,
                        path.file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| spec.to_string()),
                    ),
                    Err(e) => {
                        return write_json_error(
                            stream,
                            "500 Internal Server Error",
                            &format!("Failed to inspect model: {e}"),
                            cors_origin,
                        );
                    }
                }
            } else {
                return write_json_error(
                    stream,
                    "404 Not Found",
                    &format!("model '{spec}' not found"),
                    cors_origin,
                );
            }
        }
        _ => (
            st.engine.cfg.arch.clone(),
            st.engine.cfg.max_seq_len,
            st.engine.cfg.num_layers,
            st.engine.cfg.hidden_size,
            st.engine.cfg.vocab_size,
            st.model_name.clone(),
        ),
    };
    let json = format!(
        "{{\"modelfile\":\"FROM {}\",\"parameters\":\"num_ctx {}\",\"details\":{{\"format\":\"gguf\",\"family\":\"{}\"}},\"model_info\":{{\"general.architecture\":\"{}\",\"{}.context_length\":{},\"{}.block_count\":{},\"{}.embedding_length\":{},\"beebit.vocab_size\":{}}}}}",
        json_escape(&label),
        ctx_len,
        json_escape(&arch),
        json_escape(&arch),
        json_escape(&arch),
        ctx_len,
        json_escape(&arch),
        n_layers,
        json_escape(&arch),
        n_embd,
        vocab_size
    );
    write_response(stream, "200 OK", "application/json", &json, cors_origin)
}

pub(crate) fn format_backend_short(engine: &Engine) -> String {
    if let Some(ref gname) = engine.gpu_device_name {
        format!("GPU {gname}")
    } else if crate::simd::has_avx512_vnni() {
        "CPU AVX-512".to_string()
    } else if crate::simd::has_avx2_fma_f16c() {
        "CPU AVX2".to_string()
    } else if crate::simd::has_neon() {
        "CPU NEON".to_string()
    } else {
        "CPU Scalar".to_string()
    }
}

fn cached_gpu_summary() -> &'static Option<(String, u64)> {
    static GPU_INFO: OnceLock<Option<(String, u64)>> = OnceLock::new();
    GPU_INFO.get_or_init(|| {
        let devs = list_gpu_devices();
        devs.into_iter().next().map(|d| (d.name, d.vram_bytes))
    })
}

fn format_status_json(st: &ServerInfo) -> String {
    let layer_ram_mb = st.layer_bytes as f64 / (1024.0 * 1024.0);
    let rss_bytes = process_rss_bytes();
    let rss_mb = if rss_bytes > 0 {
        rss_bytes as f64 / (1024.0 * 1024.0)
    } else {
        layer_ram_mb
    };
    let model_file_mb = st
        .active_path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(layer_ram_mb);
    let gpu_detected = cached_gpu_summary();
    let gpu_available = gpu_detected.is_some();
    let gpu_detected_name = gpu_detected
        .as_ref()
        .map(|(n, _)| n.as_str())
        .unwrap_or("");
    let gpu_active = st.gpu_layers > 0;
    let gpu_vram_mb = st.gpu_vram_bytes as f64 / (1024.0 * 1024.0);
    format!(
        "{{\"status\":\"ok\",\"version\":\"{}\",\"model\":\"{}\",\"arch\":\"{}\",\"mode\":\"{}\",\"thermal\":\"{}\",\"cool_ms\":{},\"backend\":\"{}\",\"layer_ram_mb\":{:.1},\"rss_mb\":{:.1},\"model_file_mb\":{:.1},\"ctx_len\":{},\"ctx_max\":{},\"kv_mb_per_1k\":{:.1},\"ram_free_mb\":{:.0},\"threads\":{},\"has_draft\":{},\"gpu_available\":{},\"gpu_active\":{},\"gpu_layers\":{},\"gpu_vram_mb\":{:.1},\"gpu_name\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        json_escape(&st.model_name),
        json_escape(&st.arch),
        json_escape(&st.mode_name),
        st.thermal,
        st.cool_ms,
        json_escape(&st.backend),
        layer_ram_mb,
        rss_mb,
        model_file_mb,
        st.ctx_len,
        st.ctx_max,
        (st.kv_bytes_per_token * 1024) as f64 / (1024.0 * 1024.0),
        crate::memory::available_ram_bytes() as f64 / (1024.0 * 1024.0),
        st.threads,
        st.has_draft,
        gpu_available,
        gpu_active,
        st.gpu_layers,
        gpu_vram_mb,
        json_escape(gpu_detected_name)
    )
}

// ============================================================================
// DESKTOP APP CONTROLS: LIVE GPU TOGGLE, NATIVE FILE PICKER, HF SEARCH & PULL
// ============================================================================

struct PullJobState {
    active: bool,
    spec: String,
    filename: String,
    saved_path: Option<PathBuf>,
    error: Option<String>,
    progress: Arc<PullProgress>,
}

fn pull_job_state() -> &'static Mutex<PullJobState> {
    static JOB: OnceLock<Mutex<PullJobState>> = OnceLock::new();
    JOB.get_or_init(|| {
        Mutex::new(PullJobState {
            active: false,
            spec: String::new(),
            filename: String::new(),
            saved_path: None,
            error: None,
            progress: Arc::new(PullProgress::new(0)),
        })
    })
}

fn format_phone_json(shared: &Server) -> String {
    let Some((addr, code)) = shared.phone_link() else {
        return "{\"on\":false}".to_string();
    };
    let link = phone_url(addr, &code);
    let rows: Vec<String> = crate::phone::qr_code(&link)
        .iter()
        .flatten()
        .map(|row| format!("\"{}\"", row.iter().map(|&d| if d { '1' } else { '0' }).collect::<String>()))
        .collect();
    format!("{{\"on\":true,\"address\":\"http://{addr}/\",\"code\":\"{code}\",\"qr\":[{}]}}", rows.join(","))
}

fn format_pull_status_json() -> String {
    let g = pull_job_state().lock().unwrap_or_else(|e| e.into_inner());
    let dl = g.progress.downloaded_bytes.load(Ordering::Relaxed);
    let tot = g.progress.total_bytes.load(Ordering::Relaxed);
    let pct = if tot > 0 {
        ((dl as f64 / tot as f64) * 100.0).clamp(0.0, 100.0)
    } else if !g.active && g.saved_path.is_some() {
        100.0
    } else {
        0.0
    };
    let saved = g
        .saved_path
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let err_json = match &g.error {
        Some(e) => format!("\"{}\"", json_escape(e)),
        None => "null".to_string(),
    };
    format!(
        "{{\"active\":{},\"phase\":\"{}\",\"spec\":\"{}\",\"filename\":\"{}\",\"downloaded_bytes\":{},\"total_bytes\":{},\"pct\":{:.1},\"saved\":\"{}\",\"error\":{}}}",
        g.active,
        json_escape(&g.progress.phase_str()),
        json_escape(&g.spec),
        json_escape(&g.filename),
        dl,
        tot,
        pct,
        json_escape(&saved),
        err_json
    )
}

fn handle_beebit_gpu(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON", cors_origin);
    }
    let Some(mode_str) = json_get_string(body, "mode") else {
        return write_json_error(stream, "400 Bad Request", "Missing 'mode' (cpu|gpu|auto)", cors_origin);
    };
    let gpu_mode = match mode_str.to_ascii_lowercase().as_str() {
        "cpu" | "off" | "0" => GpuLayersMode::CpuOnly,
        "gpu" | "all" | "on" => {
            if cached_gpu_summary().is_none() {
                return write_json_error(
                    stream,
                    "400 Bad Request",
                    "No OpenCL GPU detected on this machine",
                    cors_origin,
                );
            }
            GpuLayersMode::All
        }
        "auto" => GpuLayersMode::Auto,
        _ => {
            return write_json_error(
                stream,
                "400 Bad Request",
                "Invalid GPU mode (expected cpu|gpu|auto)",
                cors_origin,
            );
        }
    };
    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
    let active_path = match st.dynamic_models.as_ref().map(|d| d.active_path.clone()) {
        Some(p) if p.exists() => p,
        _ => {
            return write_json_error(
                stream,
                "400 Bad Request",
                "Active model path is unavailable for backend reload",
                cors_origin,
            );
        }
    };
    if let Err(msg) = st.load_model_from_path(&active_path, Some(gpu_mode)) {
        return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
    }
    let json = format_status_json(&shared.note(&st));
    write_response(stream, "200 OK", "application/json", &json, cors_origin)
}

fn handle_beebit_catalog(
    stream: &mut TcpStream,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    let installed_lower: HashSet<String> = {
        shared
            .info()
            .list_available_models()
            .into_iter()
            .filter_map(|(_, _, p, _)| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
            .collect()
    };
    let items: Vec<String> = MODEL_CATALOG
        .iter()
        .map(|e| {
            let installed = installed_lower.contains(&e.filename.to_ascii_lowercase());
            format!(
                "{{\"name\":\"{}\",\"filename\":\"{}\",\"size_bytes\":{},\"size_mb\":{:.1},\"summary\":\"{}\",\"installed\":{}}}",
                json_escape(e.name),
                json_escape(e.filename),
                e.size_bytes,
                e.size_bytes as f64 / (1024.0 * 1024.0),
                json_escape(e.summary),
                installed
            )
        })
        .collect();
    let json = format!("{{\"models\":[{}]}}", items.join(","));
    write_response(stream, "200 OK", "application/json", &json, cors_origin)
}

fn handle_beebit_hf_search(
    stream: &mut TcpStream,
    body: &str,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON", cors_origin);
    }
    // `{"search": "Qwen3"}`: GGUF repos on HuggingFace, most downloaded first.
    if let Some(q) = json_get_string(body, "search") {
        // `"family": "<label or arch>"` keeps only repos named like that family's models.
        // By label (two families share the `llama` arch), or by arch.
        let fam = json_get_string(body, "family")
            .and_then(|a| SUPPORTED_FAMILIES.iter().find(|f| f.label == a).or(SUPPORTED_FAMILIES.iter().find(|f| f.arch == a)));
        return match search_hf_gguf_repos(fam.map_or(q.as_str(), |f| f.search)) {
            Ok(repos) => {
                let items: Vec<String> = repos
                    .iter()
                    .filter(|(id, _)| {
                        let name = id.rsplit('/').next().unwrap_or(id);
                        fam.is_none_or(|f| f.keep.iter().any(|p| name_matches_pattern(name, p)))
                    })
                    .take(30)
                    .map(|(id, dl)| format!("{{\"id\":\"{}\",\"downloads\":{dl}}}", json_escape(id)))
                    .collect();
                let json = format!("{{\"search\":\"{}\",\"repos\":[{}]}}", json_escape(&q), items.join(","));
                write_response(stream, "200 OK", "application/json", &json, cors_origin)
            }
            Err(e) => write_json_error(stream, "502 Bad Gateway", &e.to_string(), cors_origin),
        };
    }
    let Some(repo_raw) = json_get_string(body, "repo") else {
        return write_json_error(stream, "400 Bad Request", "Missing 'repo' (e.g. Qwen/Qwen3-0.6B-GGUF)", cors_origin);
    };
    match list_hf_repo_ggufs(&repo_raw) {
        Ok((repo_id, files)) => {
            let is_split = |n: &str| n.contains("-of-0");
            // One header is enough for the repo: every model file in it has the same family.
            let head = repo_head_file(&files).and_then(|f| fetch_gguf_head(&f.url).ok());
            let family = head
                .as_ref()
                .and_then(|h| {
                    // Same arch, several families (Llama 3 and older Mistral): the repo name decides.
                    let name = repo_id.rsplit('/').next().unwrap_or(&repo_id);
                    let same: Vec<_> = SUPPORTED_FAMILIES.iter().filter(|fam| fam.arch == h.arch).collect();
                    same.iter()
                        .find(|fam| fam.keep.iter().any(|p| name_matches_pattern(name, p)))
                        .or(same.first())
                        .copied()
                });
            let billions = head.as_ref().and_then(|h| h.size_label.as_deref()).and_then(size_label_billions);
            let items: Vec<String> = files
                .iter()
                .map(|f| {
                    let quant = quant_of_filename(&f.filename);
                    let (ok, note) = if let Some(why) = addon_note(&f.filename) {
                        (false, why.to_string())
                    } else if is_split(&f.filename) {
                        (false, "split into parts: not supported yet".to_string())
                    } else if head.is_some() && family.is_none() {
                        (false, format!("{} models are not supported yet", head.as_ref().map_or("", |h| h.arch.as_str())))
                    } else if let Some((q, false)) = &quant {
                        (false, format!("{q} is not supported yet"))
                    } else {
                        let low = quant.as_ref().is_some_and(|(q, _)| {
                            q.starts_with("Q2_K") || q.starts_with("IQ2") || q.starts_with("IQ3_XXS") || q.starts_with("IQ1")
                        });
                        let small = billions.is_some_and(|b| b < 2.0);
                        let note = if low && small { "very low bits for a small model: answers may be broken" } else { "" };
                        (true, note.to_string())
                    };
                    format!(
                        "{{\"filename\":\"{}\",\"path\":\"{}\",\"size_bytes\":{},\"size_mb\":{:.1},\"url\":\"{}\",\"quant\":\"{}\",\"supported\":{},\"note\":\"{}\"}}",
                        json_escape(&f.filename),
                        json_escape(&f.path),
                        f.size_bytes,
                        f.size_bytes as f64 / (1024.0 * 1024.0),
                        json_escape(&f.url),
                        json_escape(quant.as_ref().map_or("", |(q, _)| q.as_str())),
                        ok,
                        json_escape(&note)
                    )
                })
                .collect();
            let (arch, size_label) = head
                .as_ref()
                .map_or((String::new(), String::new()), |h| (h.arch.clone(), h.size_label.clone().unwrap_or_default()));
            let json = format!(
                "{{\"repo\":\"{}\",\"arch\":\"{}\",\"family\":\"{}\",\"family_supported\":{},\"size_label\":\"{}\",\"files\":[{}]}}",
                json_escape(&repo_id),
                json_escape(&arch),
                json_escape(family.map_or("", |f| f.label)),
                if head.is_none() { "null".to_string() } else { family.is_some().to_string() },
                json_escape(&size_label),
                items.join(",")
            );
            write_response(stream, "200 OK", "application/json", &json, cors_origin)
        }
        Err(e) => {
            let status = if e.kind() == std::io::ErrorKind::InvalidInput {
                "400 Bad Request"
            } else if e.kind() == std::io::ErrorKind::NotFound {
                "404 Not Found"
            } else {
                "502 Bad Gateway"
            };
            write_json_error(stream, status, &e.to_string(), cors_origin)
        }
    }
}

fn handle_beebit_pull_start(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON", cors_origin);
    }
    let Some(raw_spec) = json_get_string(body, "spec") else {
        return write_json_error(stream, "400 Bad Request", "Missing 'spec' (catalog name or https://...gguf URL)", cors_origin);
    };
    let spec = raw_spec.trim().to_string();
    let (filename, size_hint) = if let Some(cat) = lookup_catalog(&spec) {
        (cat.filename.to_string(), cat.size_bytes)
    } else if spec.starts_with("https://") {
        let no_q = spec.split('?').next().unwrap_or(&spec);
        let no_f = no_q.split('#').next().unwrap_or(no_q);
        let raw_name = no_f.rsplit('/').next().unwrap_or("");
        match sanitize_pull_filename(raw_name) {
            Ok(f) => (f, 0u64),
            Err(e) => return write_json_error(stream, "400 Bad Request", &e.to_string(), cors_origin),
        }
    } else {
        return write_json_error(
            stream,
            "400 Bad Request",
            "Pass a built-in catalog short name or a direct https://...gguf URL (use /api/beebit/hf for HuggingFace repo IDs)",
            cors_origin,
        );
    };

    let dest_dir = shared.info().models_dir.unwrap_or_else(default_models_dir);

    let progress = Arc::new(PullProgress::new(size_hint));
    {
        let mut job = pull_job_state().lock().unwrap_or_else(|e| e.into_inner());
        if job.active {
            return write_json_error(
                stream,
                "409 Conflict",
                &format!("A model download is already in progress ({})", job.filename),
                cors_origin,
            );
        }
        job.active = true;
        job.spec = spec.clone();
        job.filename = filename;
        job.saved_path = None;
        job.error = None;
        job.progress = Arc::clone(&progress);
    }

    std::thread::spawn(move || {
        let res = pull_model_with_progress(&spec, &dest_dir, false, false, Some(&progress));
        let mut job = pull_job_state().lock().unwrap_or_else(|e| e.into_inner());
        job.active = false;
        match res {
            Ok(saved) => {
                job.saved_path = Some(saved);
                job.error = None;
            }
            Err(e) => {
                job.error = Some(e.to_string());
            }
        }
    });

    let json = format_pull_status_json();
    write_response(stream, "202 Accepted", "application/json", &json, cors_origin)
}

fn handle_beebit_browse(
    stream: &mut TcpStream,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    match pick_local_gguf_file() {
        Ok(None) => write_response(stream, "200 OK", "application/json", "{\"cancelled\":true}", cors_origin),
        Ok(Some(path)) => {
            if !path.is_file()
                || !path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                return write_json_error(
                    stream,
                    "400 Bad Request",
                    "Selected file must be an existing .gguf model",
                    cors_origin,
                );
            }
            let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(msg) = st.load_model_from_path(&path, None) {
                return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
            }
            let json = format_status_json(&shared.note(&st));
            write_response(stream, "200 OK", "application/json", &json, cors_origin)
        }
        Err(e) => write_json_error(stream, "500 Internal Server Error", &e, cors_origin),
    }
}

/// Opens the OS native modal file picker filtered to `*.gguf` with zero external crates.
fn pick_local_gguf_file() -> Result<Option<PathBuf>, String> {
    #[cfg(windows)]
    {
        use std::ffi::{c_void, CString};
        use std::ptr;

        #[repr(C)]
        struct OpenFileNameW {
            l_struct_size: u32,
            hwnd_owner: isize,
            h_instance: isize,
            lpstr_filter: *const u16,
            lpstr_custom_filter: *mut u16,
            n_max_cust_filter: u32,
            n_filter_index: u32,
            lpstr_file: *mut u16,
            n_max_file: u32,
            lpstr_file_title: *mut u16,
            n_max_file_title: u32,
            lpstr_initial_dir: *const u16,
            lpstr_title: *const u16,
            flags: u32,
            n_file_offset: u16,
            n_file_extension: u16,
            lpstr_def_ext: *const u16,
            l_cust_data: isize,
            lpfn_hook: isize,
            lp_template_name: *const u16,
            pv_reserved: *mut c_void,
            dw_reserved: u32,
            flags_ex: u32,
        }

        extern "system" {
            fn LoadLibraryA(name: *const i8) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
            fn FreeLibrary(module: *mut c_void) -> i32;
        }
        type FnGetOpenFileNameW = unsafe extern "system" fn(*mut OpenFileNameW) -> i32;

        const OFN_EXPLORER: u32 = 0x0008_0000;
        const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
        const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
        const OFN_NOCHANGEDIR: u32 = 0x0000_0008;

        let filter: Vec<u16> = "GGUF Models (*.gguf)\0*.gguf\0All Files (*.*)\0*.*\0\0"
            .encode_utf16()
            .collect();
        let title: Vec<u16> = "Open Local GGUF Model\0".encode_utf16().collect();
        let mut file_buf = vec![0u16; 4096];

        unsafe {
            let dll = CString::new("comdlg32.dll").unwrap();
            let hmod = LoadLibraryA(dll.as_ptr());
            if hmod.is_null() {
                return Err("Failed to load comdlg32.dll".to_string());
            }
            let sym = CString::new("GetOpenFileNameW").unwrap();
            let proc = GetProcAddress(hmod, sym.as_ptr());
            if proc.is_null() {
                FreeLibrary(hmod);
                return Err("Missing GetOpenFileNameW in comdlg32.dll".to_string());
            }
            let get_open_file_name: FnGetOpenFileNameW = std::mem::transmute(proc);
            let mut ofn = OpenFileNameW {
                l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
                hwnd_owner: 0,
                h_instance: 0,
                lpstr_filter: filter.as_ptr(),
                lpstr_custom_filter: ptr::null_mut(),
                n_max_cust_filter: 0,
                n_filter_index: 1,
                lpstr_file: file_buf.as_mut_ptr(),
                n_max_file: file_buf.len() as u32,
                lpstr_file_title: ptr::null_mut(),
                n_max_file_title: 0,
                lpstr_initial_dir: ptr::null(),
                lpstr_title: title.as_ptr(),
                flags: OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
                n_file_offset: 0,
                n_file_extension: 0,
                lpstr_def_ext: ptr::null(),
                l_cust_data: 0,
                lpfn_hook: 0,
                lp_template_name: ptr::null(),
                pv_reserved: ptr::null_mut(),
                dw_reserved: 0,
                flags_ex: 0,
            };
            let ok = get_open_file_name(&mut ofn);
            FreeLibrary(hmod);
            if ok == 0 {
                return Ok(None);
            }
            let nul = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
            let s = String::from_utf16_lossy(&file_buf[..nul]);
            if s.trim().is_empty() {
                Ok(None)
            } else {
                Ok(Some(PathBuf::from(s)))
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("osascript")
            .args([
                "-e",
                "POSIX path of (choose file of type {\"gguf\"} with prompt \"Open Local GGUF Model\")",
            ])
            .output()
            .map_err(|e| format!("Failed to invoke osascript file picker: {e}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Ok(if s.is_empty() { None } else { Some(PathBuf::from(s)) })
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(out) = std::process::Command::new("zenity")
            .args([
                "--file-selection",
                "--title=Open Local GGUF Model",
                "--file-filter=GGUF models (*.gguf) | *.gguf",
            ])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Ok(if s.is_empty() { None } else { Some(PathBuf::from(s)) });
            }
            return Ok(None);
        }
        if let Ok(out) = std::process::Command::new("kdialog")
            .args(["--getopenfilename", ".", "*.gguf"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Ok(if s.is_empty() { None } else { Some(PathBuf::from(s)) });
            }
            return Ok(None);
        }
        Err("No desktop file dialog found (install zenity or kdialog, or launch `beebit app /path/to/model.gguf`)".to_string())
    }
}

pub(crate) struct GenResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub pp_tok_s: f64,
    pub tok_s: f64,
    pub rss_mb: f64,
    pub spec_stats: SpeculativeStats,
    /// The model ended the reply itself, or a stop sequence did.
    pub complete: bool,
}

pub(crate) fn prepare_prompt_ids(
    st: &mut ServerState,
    formatted_prompt: &str,
    is_chat: bool,
) -> Result<Vec<u32>, String> {
    let mut prompt_ids = if is_chat { encode_chat(st, formatted_prompt) } else { st.tokenizer.encode(formatted_prompt) };
    if !is_chat && st.tokenizer.add_bos_token {
        if let Some(bos) = st.tokenizer.bos_token_id {
            if prompt_ids.first().copied() != Some(bos) {
                prompt_ids.insert(0, bos);
            }
        }
    }
    if prompt_ids.is_empty() {
        prompt_ids.push(st.tokenizer.bos_token_id.unwrap_or(1));
    }
    st.grow_context(false, |n| prompt_ids.len() < n);
    if prompt_ids.len() >= st.engine.cfg.max_seq_len {
        return Err(format!(
            "Prompt length ({} tokens) exceeds context window ({} tokens)",
            prompt_ids.len(),
            st.engine.cfg.max_seq_len
        ));
    }
    if is_chat {
        st.radix_kv.said.start(formatted_prompt, &prompt_ids);
    }
    Ok(prompt_ids)
}

/// Tokens of a chat prompt; earlier replies keep the tokens the model wrote them with.
fn encode_chat(st: &ServerState, formatted: &str) -> Vec<u32> {
    st.radix_kv.said.encode(formatted, |t| st.tokenizer.starts_with_control(t), |t| st.tokenizer.encode(t))
}

/// Architecture and size label of a local model, from the first 64 KiB of its file.
fn local_gguf_head(path: &std::path::Path) -> Option<crate::pull::GgufHead> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(64 * 1024);
    std::fs::File::open(path).ok()?.take(64 * 1024).read_to_end(&mut buf).ok()?;
    crate::pull::parse_gguf_head(&buf)
}

/// DeepSeek-R1 skips its `<think>` phase when the reply must be JSON or a tool call, or when the
/// client turned thinking off; otherwise the token budget is spent thinking first. Prompts of models
/// that can think in ChatML (Qwen3) already end with this empty block, the others never get it.
fn skip_reasoning(formatted: &mut String) {
    if formatted.ends_with("<｜Assistant｜>") {
        formatted.push_str("<think>\n\n</think>\n\n");
    }
}

/// Thinking as the client asked for it: Ollama `"think": true/false` or OpenAI-style
/// `"chat_template_kwargs": {"enable_thinking": ...}`; `None` keeps the model's default
/// (BeeBit's Qwen3 template answers at once, DeepSeek-R1 thinks).
fn thinking_request(body: &str) -> Option<bool> {
    let raw = json_get_top_raw(body, "think").or_else(|| {
        json_get_top_raw(body, "chat_template_kwargs").and_then(|k| json_get_top_raw(k, "enable_thinking"))
    });
    match raw.map(str::trim) {
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => None,
    }
}

fn thinking_off(body: &str) -> bool {
    thinking_request(body) == Some(false)
}

/// Qwen3 with thinking on: drop the empty think block BeeBit's template ends with, so the model
/// writes its own `<think>...</think>` first.
fn allow_reasoning(formatted: &mut String, arch: &str) {
    const EMPTY: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if arch.starts_with("qwen3") && formatted.ends_with(EMPTY) {
        formatted.truncate(formatted.len() - EMPTY.len() + "<|im_start|>assistant\n".len());
    }
    // Gemma 4 thinks when its system turn starts with `<|think|>`.
    if formatted.starts_with("<bos><|turn>") && !formatted.contains("<|think|>") {
        if formatted.ends_with(crate::tokenizer::GEMMA4_NO_THINKING) {
            formatted.truncate(formatted.len() - crate::tokenizer::GEMMA4_NO_THINKING.len());
        }
        const SYS: &str = "<bos><|turn>system\n";
        if formatted.starts_with(SYS) {
            formatted.insert_str(SYS.len(), "<|think|>\n");
        } else {
            formatted.insert_str("<bos>".len(), "<|turn>system\n<|think|>\n<turn|>\n");
        }
    }
}

/// Builds chat prompt ids that fit the context window: when the conversation is too long, the
/// oldest non-system messages are dropped (system prompt and the latest message are kept),
/// leaving room for up to `max_new` generated tokens (at most half the window).
pub(crate) fn prepare_chat_prompt_ids(
    st: &mut ServerState,
    messages: &[(String, String)],
    max_new: usize,
    no_reasoning: bool,
    reasoning: bool,
) -> Result<Vec<u32>, String> {
    let budget = |ctx: usize| ctx.saturating_sub(max_new.clamp(16, (ctx / 2).max(16))).max(1);
    let render = |st: &ServerState, msgs: &[(String, String)]| {
        let mut formatted = st.tokenizer.format_chat_messages(&st.engine.cfg.arch, msgs);
        if no_reasoning {
            skip_reasoning(&mut formatted);
        } else if reasoning {
            allow_reasoning(&mut formatted, &st.engine.cfg.arch);
        }
        formatted
    };
    let len = |st: &ServerState, msgs: &[(String, String)]| encode_chat(st, &render(st, msgs)).len();
    let full = len(st, messages);
    st.grow_context(true, |n| full <= budget(n));
    let ctx = st.engine.cfg.max_seq_len;
    let mut msgs: Vec<(String, String)> = messages.to_vec();
    let dropped = drop_oldest_messages(&mut msgs, budget(ctx), |m| len(st, m));
    if dropped > 0 {
        eprintln!("[BeeBit] Conversation longer than context ({ctx} tokens): dropped {dropped} oldest message(s)");
    }
    let formatted = render(st, &msgs);
    prepare_prompt_ids(st, &formatted, true)
}

/// Drops the oldest non-system messages of a conversation longer than `budget` tokens (`len` counts
/// them) and returns how many. The excess is rounded up to quarters of the budget: the cut then
/// stays at the same message for many turns, so the prompt keeps its cached prefix. Dropping only
/// what is needed would move the cut, and prefill the whole window again, on every turn.
/// Each message is counted once: counting the whole chat again after every dropped message took
/// longer than the reply itself after some hundred turns.
fn drop_oldest_messages(msgs: &mut Vec<(String, String)>, budget: usize, len: impl Fn(&[(String, String)]) -> usize) -> usize {
    let full = len(msgs);
    if full <= budget {
        return 0;
    }
    let step = (budget / 4).max(1);
    let mut excess = (full - budget).div_ceil(step) * step;
    let before = msgs.len();
    let frame = len(&[]);
    loop {
        if excess == 0 {
            // The parts may add up to a little less than the whole.
            let now = len(msgs);
            if now <= budget {
                break;
            }
            excess = now - budget;
        }
        // Oldest message that may be dropped: not a system prompt and not the latest turn.
        let Some(i) = msgs.iter().enumerate().position(|(i, (role, _))| role != "system" && i + 1 < msgs.len()) else {
            break;
        };
        let mut drop = |msgs: &mut Vec<(String, String)>| {
            let one = [msgs.remove(i)];
            excess = excess.saturating_sub(len(&one).saturating_sub(frame).max(1));
        };
        drop(msgs);
        // Do not start the history with an orphan assistant reply.
        while i + 1 < msgs.len() && msgs[i].0 == "assistant" {
            drop(msgs);
        }
    }
    before - msgs.len()
}

/// Where to save the state of a recurrent model: before the last turn header (`<|im_start|>`),
/// because the next prompt of the same chat repeats everything up to there but may render the
/// reply differently; without one, before the last token.
fn recurrent_save_point(tokenizer: &BpeTokenizer, prompt: &[u32]) -> usize {
    let start = tokenizer.special_tokens.iter().find(|(t, _)| t == "<|im_start|>").map(|&(_, id)| id);
    start
        .and_then(|id| prompt.iter().rposition(|&t| t == id))
        .filter(|&p| p > 0)
        .unwrap_or(prompt.len().saturating_sub(1))
}

pub(crate) fn generate_streamed<F>(
    st: &mut ServerState,
    prompt_ids: &[u32],
    max_tokens: usize,
    sampling: SamplingParams,
    mut on_piece: F,
) -> std::io::Result<GenResult>
where
    F: FnMut(&str) -> std::io::Result<()>,
{
    let t_start = Instant::now();
    let recurrent = st.engine.cfg.gdn.is_some();
    let cached = if recurrent {
        st.kv.resume_recurrent(prompt_ids)
    } else {
        st.radix_kv.restore_prefix(prompt_ids, &mut st.kv).matched_tokens
    };
    if cached > 0 {
        st.engine.sync_kv_prefix_to_gpu(&st.kv, cached);
    }

    let is_greedy = sampling.is_greedy();
    let stop_seqs = sampling.stop.clone();
    let mut sampler = Sampler::new(sampling);
    let mut logits_buf = Vec::new();

    // Non-greedy sampling evaluates full logits on CPU, so wake the pool when needed.
    // `BurstGuard` guarantees `exit_burst()` runs even on early return or panic (F6).
    let use_cpu_burst = !st.engine.is_full_gpu() || st.draft_runner.is_some() || !is_greedy;
    let _burst = st.pool.burst_guard(use_cpu_burst);

    // Recurrent models: stop at the point the next prompt will share and save the state there.
    let mut start = cached;
    if recurrent {
        let save = recurrent_save_point(&st.tokenizer, prompt_ids);
        if save > cached {
            let part = &prompt_ids[cached..save];
            st.engine.prefill_hidden_only(part, cached, &mut st.kv, &mut st.scratch, &st.pool, st.mode);
            st.kv.save_recurrent(&prompt_ids[..save]);
            start = save;
        }
    }
    let suffix = &prompt_ids[start..];
    let (mut next_tok, _) = if is_greedy {
        st.engine.prefill_tokens_greedy(
            suffix,
            start,
            &mut st.kv,
            &mut st.scratch,
            &st.pool,
            st.mode,
            st.head_strategy,
        )
    } else {
        st.engine.prefill_tokens_sampled(
            suffix,
            start,
            &mut st.kv,
            &mut st.scratch,
            &st.pool,
            st.mode,
            st.head_strategy,
            &mut sampler,
            prompt_ids,
            &mut logits_buf,
        )
    };
    let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // Persist newly computed prefix blocks to RAM + SSD `.beekv`!
    st.engine
        .sync_kv_range_from_gpu(&mut st.kv, cached, prompt_ids.len());
    st.radix_kv.store_prefix(prompt_ids, cached, &st.kv);

    let can_spec = can_speculate(&st.engine, is_greedy, st.use_speculative || st.draft_runner.is_some());
    if can_spec {
        if let Some(ref mut dr) = st.draft_runner {
            dr.prefill_prompt(prompt_ids, &st.pool);
        }
    }

    let mut utf8_stream = Utf8Stream::new();
    let mut full_text = String::new();
    let mut history = prompt_ids.to_vec();
    let mut pos = prompt_ids.len();
    let mut generated = 0usize;
    let mut stopped_by_seq = false;
    let mut complete = false;

    let new_prompt_tokens = prompt_ids.len().saturating_sub(cached).max(1);
    let pp_tok_s = if ttft_ms > 0.0 {
        new_prompt_tokens as f64 / (ttft_ms / 1000.0)
    } else {
        0.0
    };
    let rss_bytes = process_rss_bytes();
    let rss_mb = if rss_bytes > 0 {
        rss_bytes as f64 / (1024.0 * 1024.0)
    } else {
        st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0)
    };

    if max_tokens > 0 && !st.tokenizer.is_stop_token(next_tok) {
        let piece = utf8_stream.push_tokens(&st.tokenizer, &[next_tok]);
        if !piece.is_empty() {
            full_text.push_str(&piece);
            if stop_seqs.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                return Ok(GenResult {
                    text: trim_stop_seq(&full_text, &stop_seqs),
                    prompt_tokens: prompt_ids.len(),
                    cached_tokens: cached,
                    completion_tokens: 0,
                    ttft_ms,
                    pp_tok_s,
                    tok_s: 0.0,
                    rss_mb,
                    spec_stats: SpeculativeStats::default(),
                    complete: true,
                });
            }
            on_piece(&piece)?;
        }
        history.push(next_tok);
        generated += 1;
    } else {
        return Ok(GenResult {
            text: full_text,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: cached,
            completion_tokens: 0,
            ttft_ms,
            pp_tok_s,
            tok_s: 0.0,
            rss_mb,
            spec_stats: SpeculativeStats::default(),
            complete: true,
        });
    }

    let mut spec_stats = SpeculativeStats::default();
    let t_tg = Instant::now();
    let mut decode_runs = 0usize;
    let ctx_len = st.engine.cfg.max_seq_len;
    let cool_ms = st.cool_ms;

    while generated < max_tokens && pos + 1 < ctx_len {
        if can_spec && pos + 8 < ctx_len {
            let emitted = step_speculative(
                &st.engine,
                &mut st.kv,
                &mut st.scratch,
                st.head_strategy,
                st.draft_runner.as_mut(),
                &history,
                next_tok,
                pos,
                &st.pool,
                &mut spec_stats,
                (!is_greedy).then_some(&mut sampler),
            );
            let mut hit_stop = false;
            for tok in emitted {
                pos += 1;
                generated += 1;
                decode_runs += 1;
                next_tok = tok;
                if st.tokenizer.is_stop_token(tok) {
                    complete = true;
                    hit_stop = true;
                    break;
                }
                let piece = utf8_stream.push_tokens(&st.tokenizer, &[tok]);
                if !piece.is_empty() {
                    full_text.push_str(&piece);
                    if stop_seqs.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                        full_text = trim_stop_seq(&full_text, &stop_seqs);
                        stopped_by_seq = true;
                        hit_stop = true;
                        break;
                    }
                    on_piece(&piece)?;
                }
                history.push(tok);
                if generated >= max_tokens || pos + 1 >= ctx_len {
                    hit_stop = true;
                    break;
                }
            }
            if hit_stop {
                break;
            }
        } else {
            let (tok, _) = if is_greedy {
                st.engine.forward_token_greedy(
                    next_tok,
                    pos,
                    &mut st.kv,
                    &mut st.scratch,
                    &st.pool,
                    st.mode,
                    st.head_strategy,
                )
            } else {
                st.engine.forward_token_sampled(
                    next_tok,
                    pos,
                    &mut st.kv,
                    &mut st.scratch,
                    &st.pool,
                    st.mode,
                    st.head_strategy,
                    &mut sampler,
                    &history,
                    &mut logits_buf,
                )
            };
            next_tok = tok;
            pos += 1;
            generated += 1;
            decode_runs += 1;
            if st.tokenizer.is_stop_token(tok) {
                complete = true;
                break;
            }
            let piece = utf8_stream.push_tokens(&st.tokenizer, &[tok]);
            if !piece.is_empty() {
                full_text.push_str(&piece);
                if stop_seqs.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                    full_text = trim_stop_seq(&full_text, &stop_seqs);
                    stopped_by_seq = true;
                    break;
                }
                on_piece(&piece)?;
            }
            history.push(tok);
        }
        if cool_ms > 0 {
            std::thread::sleep(Duration::from_millis(cool_ms));
        }
    }

    if !stopped_by_seq {
        let tail = utf8_stream.flush();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            if stop_seqs.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                full_text = trim_stop_seq(&full_text, &stop_seqs);
            } else {
                on_piece(&tail)?;
            }
        }
    }
    drop(_burst);
    if !stopped_by_seq {
        st.radix_kv.said.finish(&full_text, &history);
    }

    let tg_secs = t_tg.elapsed().as_secs_f64();
    let tok_s = if tg_secs > 0.0 {
        decode_runs as f64 / tg_secs
    } else {
        0.0
    };
    // Keep the reply too: the next turn repeats it in its prompt. Not when the template will render
    // it differently (a thinking block is left out of the history), which makes the blocks useless.
    let tail = &prompt_ids[prompt_ids.len().saturating_sub(8)..];
    let same_again = st.tokenizer.detect_chat_family(&st.engine.cfg.arch) == ChatTemplateFamily::Qwen3
        || !st.tokenizer.decode(tail).contains("</think>");
    if same_again && !full_text.contains("</think>") {
        // `pos` tokens were fed to the model; the last sampled one was not.
        let fed = pos.min(history.len());
        st.engine.sync_kv_range_from_gpu(&mut st.kv, prompt_ids.len(), fed);
        st.radix_kv.store_prefix(&history[..fed], prompt_ids.len(), &st.kv);
        if recurrent && fed == pos {
            st.kv.save_recurrent(&history[..fed]);
        }
    }

    let rss_end = process_rss_bytes();
    let rss_mb_end = if rss_end > 0 {
        rss_end as f64 / (1024.0 * 1024.0)
    } else {
        rss_mb
    };

    Ok(GenResult {
        text: full_text,
        prompt_tokens: prompt_ids.len(),
        cached_tokens: cached,
        completion_tokens: generated,
        ttft_ms,
        pp_tok_s,
        tok_s,
        rss_mb: rss_mb_end,
        spec_stats,
        complete: complete || stopped_by_seq,
    })
}

fn trim_stop_seq(text: &str, stops: &[String]) -> String {
    for s in stops {
        if !s.is_empty() {
            if let Some(stripped) = text.strip_suffix(s.as_str()) {
                return stripped.to_string();
            }
        }
    }
    text.to_string()
}

/// Resolves request sampling parameters using predictable per-endpoint defaults when the client
/// omits `temperature` (and `--temp` was not overridden on `beebit serve`):
/// - OpenAI (`/v1/*`): `temperature = 1.0`, `top_k = 0`, `top_p = 1.0`, `repeat_penalty = 1.0`
/// - Ollama (`/api/*`): `temperature = 0.8`, `top_k = 40`, `top_p = 0.9`, `repeat_penalty = 1.1`
pub fn resolve_endpoint_sampling(
    body: &str,
    base: &SamplingParams,
    endpoint: ApiEndpoint,
    temp_explicit: bool,
) -> SamplingParams {
    let mut defaults = base.clone();
    if !temp_explicit {
        match endpoint {
            ApiEndpoint::OpenAi => {
                defaults.temperature = 1.0;
                defaults.top_k = 40;
                defaults.top_p = 0.95;
                defaults.min_p = 0.05;
                defaults.repeat_penalty = 1.1;
            }
            ApiEndpoint::Ollama => {
                defaults.temperature = 0.8;
                defaults.top_k = 40;
                defaults.top_p = 0.9;
                defaults.min_p = 0.0;
                defaults.repeat_penalty = 1.1;
            }
        }
    }
    let mut p = parse_sampling_from_json(body, &defaults);
    // When a client explicitly requests deterministic greedy (`temperature <= 0`) without
    // specifying `repeat_penalty`, clear endpoint defaults (e.g. Ollama's `repeat_penalty = 1.1`)
    // so `is_greedy()` triggers the fast `turbo-dense` LM-head path cleanly.
    if let Some(req_temp) = json_get_f32(body, "temperature") {
        if req_temp <= 0.0 && json_get_f32(body, "repeat_penalty").is_none() {
            p.repeat_penalty = 1.0;
        }
    }
    p
}

fn parse_sampling_from_json(body: &str, defaults: &SamplingParams) -> SamplingParams {
    let mut p = defaults.clone();
    if let Some(t) = json_get_f32(body, "temperature") {
        p.temperature = t.max(0.0);
    }
    if let Some(k) = json_get_usize(body, "top_k") {
        p.top_k = k;
    }
    if let Some(tp) = json_get_f32(body, "top_p") {
        p.top_p = tp.clamp(0.0, 1.0);
    }
    if let Some(mp) = json_get_f32(body, "min_p") {
        p.min_p = mp.clamp(0.0, 1.0);
    }
    if let Some(rp) = json_get_f32(body, "repeat_penalty") {
        p.repeat_penalty = rp.max(0.1);
    }
    if let Some(rn) = json_get_usize(body, "repeat_last_n") {
        p.repeat_last_n = rn;
    }
    if let Some(seed) = json_get_u64(body, "seed") {
        p.seed = Some(seed);
    }
    let stops = json_get_string_or_array(body, "stop");
    if !stops.is_empty() {
        p.stop = stops;
    }
    p
}

/// With `keep_model` (a phone asks) the loaded model answers, whatever model the request names.
fn handle_openai_chat(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
    keep_model: bool,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON request body", cors_origin);
    }
    let want_stream = json_get_bool(body, "stream").unwrap_or(false);
    let max_tokens = json_get_usize(body, "max_tokens")
        .or_else(|| json_get_usize(body, "max_completion_tokens"));
    let req_model = json_get_string(body, "model").filter(|_| !keep_model);
    let messages = parse_openai_messages(body);
    let messages = if messages.is_empty() {
        match json_get_string(body, "prompt") {
            Some(p) if !p.is_empty() => vec![("user".to_string(), p)],
            _ => {
                return write_json_error(
                    stream,
                    "400 Bad Request",
                    "Missing or empty 'messages' array",
                    cors_origin,
                );
            }
        }
    } else {
        messages
    };
    let tools = request_tools(body);
    let json_mode = json_output_mode(body);
    let mut messages = messages;
    add_output_instructions(&mut messages, &tools, json_mode.as_ref());

    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(msg) = st.ensure_model_loaded(req_model.as_deref()) {
        return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
    }
    shared.note(&st);
    let sampling =
        resolve_endpoint_sampling(body, &st.default_sampling, ApiEndpoint::OpenAi, st.temp_explicit);
    let max_t = max_tokens.unwrap_or(st.default_max_tokens);
    let model_name = st.model_name.clone();
    let prompt_ids = match prepare_chat_prompt_ids(
        &mut st,
        &messages,
        max_t,
        !tools.is_empty() || json_mode.is_some() || thinking_off(body),
        thinking_request(body) == Some(true),
    ) {
        Ok(ids) => ids,
        Err(msg) => return write_json_error(stream, "400 Bad Request", &msg, cors_origin),
    };
    let now = unix_now();
    let req_id = format!("chatcmpl-beebit-{now}");

    if !tools.is_empty() || json_mode.is_some() {
        // Tool calls and JSON output are only known once the whole reply exists.
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
        let finish = finish_reason(&res);
        let reply = shape_reply(&res.text, &tools, json_mode.is_some());
        let (finish, msg_fields) = if reply.tool_calls.is_empty() {
            (finish, format!("\"content\":\"{}\"", json_escape(&reply.content)))
        } else {
            let content = if reply.content.is_empty() {
                "null".to_string()
            } else {
                format!("\"{}\"", json_escape(&reply.content))
            };
            (
                "tool_calls",
                format!("\"content\":{content},\"tool_calls\":{}", openai_tool_calls_json(&reply.tool_calls, now)),
            )
        };
        let model = json_escape(&model_name);
        let usage = format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
            res.prompt_tokens,
            res.completion_tokens,
            res.prompt_tokens + res.completion_tokens
        );
        if want_stream {
            write_stream_headers(stream, "text/event-stream", true, cors_origin)?;
            let sse = format!(
                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",{msg_fields}}},\"finish_reason\":null}}]}}\n\n\
                 data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\"}}],\"usage\":{usage}}}\n\n\
                 data: [DONE]\n\n"
            );
            stream.write_all(sse.as_bytes())?;
            return stream.flush();
        }
        let json = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{now},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",{msg_fields}}},\"finish_reason\":\"{finish}\"}}],\"usage\":{usage}}}"
        );
        return write_response(stream, "200 OK", "application/json", &json, cors_origin);
    }

    if want_stream {
        write_stream_headers(stream, "text/event-stream", true, cors_origin)?;
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |piece| {
            let chunk = format!(
                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(&model_name),
                json_escape(piece)
            );
            stream.write_all(chunk.as_bytes())?;
            stream.flush()
        })?;
        let finish = finish_reason(&res);
        let final_chunk = format!(
            "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\"}}],\"beebit_stats\":{{\"tok_s\":{:.2},\"pp_tok_s\":{:.2},\"ttft_ms\":{:.2},\"rss_mb\":{:.1},\"cached_tokens\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"tok_per_step\":{:.2}}}}}\n\ndata: [DONE]\n\n",
            json_escape(&model_name),
            res.tok_s,
            res.pp_tok_s,
            res.ttft_ms,
            res.rss_mb,
            res.cached_tokens,
            res.prompt_tokens,
            res.completion_tokens,
            res.spec_stats.tokens_per_step()
        );
        stream.write_all(final_chunk.as_bytes())?;
        stream.flush()
    } else {
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
        let finish = finish_reason(&res);
        let json = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"beebit_stats\":{{\"tok_s\":{:.2},\"pp_tok_s\":{:.2},\"ttft_ms\":{:.2},\"rss_mb\":{:.1},\"cached_tokens\":{},\"tok_per_step\":{:.2}}}}}",
            json_escape(&model_name),
            json_escape(&res.text),
            res.prompt_tokens,
            res.completion_tokens,
            res.prompt_tokens + res.completion_tokens,
            res.tok_s,
            res.pp_tok_s,
            res.ttft_ms,
            res.rss_mb,
            res.cached_tokens,
            res.spec_stats.tokens_per_step()
        );
        write_response(stream, "200 OK", "application/json", &json, cors_origin)
    }
}

fn handle_openai_completion(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON request body", cors_origin);
    }
    let Some(prompt) = json_get_string(body, "prompt") else {
        return write_json_error(stream, "400 Bad Request", "Missing 'prompt' field", cors_origin);
    };
    let want_stream = json_get_bool(body, "stream").unwrap_or(false);
    let max_tokens = json_get_usize(body, "max_tokens");
    let req_model = json_get_string(body, "model");
    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(msg) = st.ensure_model_loaded(req_model.as_deref()) {
        return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
    }
    shared.note(&st);
    let sampling =
        resolve_endpoint_sampling(body, &st.default_sampling, ApiEndpoint::OpenAi, st.temp_explicit);
    let max_t = max_tokens.unwrap_or(st.default_max_tokens);
    let model = json_escape(&st.model_name);
    let prompt_ids = match prepare_prompt_ids(&mut st, &prompt, false) {
        Ok(ids) => ids,
        Err(msg) => return write_json_error(stream, "400 Bad Request", &msg, cors_origin),
    };
    let now = unix_now();
    let req_id = format!("cmpl-beebit-{now}");
    let usage = |r: &GenResult| {
        format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
            r.prompt_tokens,
            r.completion_tokens,
            r.prompt_tokens + r.completion_tokens
        )
    };

    if want_stream {
        write_stream_headers(stream, "text/event-stream", true, cors_origin)?;
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |piece| {
            let chunk = format!(
                "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{now},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}\n\n",
                json_escape(piece)
            );
            stream.write_all(chunk.as_bytes())?;
            stream.flush()
        })?;
        let finish = finish_reason(&res);
        let tail = format!(
            "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{now},\"model\":\"{model}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"{finish}\"}}],\"usage\":{}}}\n\ndata: [DONE]\n\n",
            usage(&res)
        );
        stream.write_all(tail.as_bytes())?;
        return stream.flush();
    }
    let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
    let finish = finish_reason(&res);
    let json = format!(
        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{now},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"{finish}\"}}],\"usage\":{},\"beebit_stats\":{{\"tok_s\":{:.2},\"ttft_ms\":{:.2},\"cached_tokens\":{}}}}}",
        json_escape(&res.text),
        usage(&res),
        res.tok_s,
        res.ttft_ms,
        res.cached_tokens
    );
    write_response(stream, "200 OK", "application/json", &json, cors_origin)
}

/// OpenAI `finish_reason` / Ollama `done_reason`: "length" when the reply was cut at the token limit
/// or at the end of the context.
fn finish_reason(res: &GenResult) -> &'static str {
    if res.complete {
        "stop"
    } else {
        "length"
    }
}

fn handle_ollama_chat(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON request body", cors_origin);
    }
    let want_stream = json_get_bool(body, "stream").unwrap_or(true);
    let req_model = json_get_string(body, "model");
    let mut messages = parse_openai_messages(body);
    if messages.is_empty() {
        return write_json_error(
            stream,
            "400 Bad Request",
            "Missing or empty 'messages' array",
            cors_origin,
        );
    }
    let tools = request_tools(body);
    let json_mode = json_output_mode(body);
    add_output_instructions(&mut messages, &tools, json_mode.as_ref());
    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(msg) = st.ensure_model_loaded(req_model.as_deref()).and_then(|_| st.apply_num_ctx(body)) {
        return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
    }
    shared.note(&st);
    let sampling =
        resolve_endpoint_sampling(body, &st.default_sampling, ApiEndpoint::Ollama, st.temp_explicit);
    let max_t = json_get_usize(body, "num_predict").unwrap_or(st.default_max_tokens);
    let model_name = st.model_name.clone();
    let prompt_ids = match prepare_chat_prompt_ids(
        &mut st,
        &messages,
        max_t,
        !tools.is_empty() || json_mode.is_some() || thinking_off(body),
        thinking_request(body) == Some(true),
    ) {
        Ok(ids) => ids,
        Err(msg) => return write_json_error(stream, "400 Bad Request", &msg, cors_origin),
    };

    if !tools.is_empty() || json_mode.is_some() {
        // Tool calls and JSON output are only known once the whole reply exists.
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
        let finish = finish_reason(&res);
        let reply = shape_reply(&res.text, &tools, json_mode.is_some());
        let calls = if reply.tool_calls.is_empty() {
            String::new()
        } else {
            format!(",\"tool_calls\":{}", ollama_tool_calls_json(&reply.tool_calls))
        };
        let model = json_escape(&model_name);
        let msg = format!("{{\"role\":\"assistant\",\"content\":\"{}\"{calls}}}", json_escape(&reply.content));
        let stats = format!(
            "\"eval_count\":{},\"prompt_eval_count\":{},\"beebit_cached_tokens\":{},\"beebit_tok_s\":{:.2}",
            res.completion_tokens, res.prompt_tokens, res.cached_tokens, res.tok_s
        );
        if want_stream {
            write_stream_headers(stream, "application/x-ndjson", false, cors_origin)?;
            let lines = format!(
                "{{\"model\":\"{model}\",\"message\":{msg},\"done\":false}}\n\
                 {{\"model\":\"{model}\",\"message\":{{\"role\":\"assistant\",\"content\":\"\"}},\"done\":true,\"done_reason\":\"{finish}\",{stats}}}\n"
            );
            stream.write_all(lines.as_bytes())?;
            return stream.flush();
        }
        let json = format!("{{\"model\":\"{model}\",\"message\":{msg},\"done\":true,\"done_reason\":\"{finish}\",{stats}}}");
        return write_response(stream, "200 OK", "application/json", &json, cors_origin);
    }

    if want_stream {
        write_stream_headers(stream, "application/x-ndjson", false, cors_origin)?;
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |piece| {
            let line = format!(
                "{{\"model\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"done\":false}}\n",
                json_escape(&model_name),
                json_escape(piece)
            );
            stream.write_all(line.as_bytes())?;
            stream.flush()
        })?;
        let finish = finish_reason(&res);
        let end = format!(
            "{{\"model\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"\"}},\"done\":true,\"done_reason\":\"{finish}\",\"eval_count\":{},\"prompt_eval_count\":{},\"beebit_cached_tokens\":{},\"beebit_tok_s\":{:.2}}}\n",
            json_escape(&model_name),
            res.completion_tokens,
            res.prompt_tokens,
            res.cached_tokens,
            res.tok_s
        );
        stream.write_all(end.as_bytes())?;
        stream.flush()
    } else {
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
        let finish = finish_reason(&res);
        let json = format!(
            "{{\"model\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"done\":true,\"done_reason\":\"{finish}\",\"eval_count\":{},\"prompt_eval_count\":{},\"beebit_cached_tokens\":{},\"beebit_tok_s\":{:.2}}}",
            json_escape(&model_name),
            json_escape(&res.text),
            res.completion_tokens,
            res.prompt_tokens,
            res.cached_tokens,
            res.tok_s
        );
        write_response(stream, "200 OK", "application/json", &json, cors_origin)
    }
}

fn handle_ollama_generate(
    stream: &mut TcpStream,
    body: &str,
    shared: Arc<Server>,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    if !validate_json_object(body) {
        return write_json_error(stream, "400 Bad Request", "Invalid JSON request body", cors_origin);
    }
    let Some(prompt) = json_get_string(body, "prompt") else {
        return write_json_error(stream, "400 Bad Request", "Missing 'prompt' field", cors_origin);
    };
    let want_stream = json_get_bool(body, "stream").unwrap_or(false);
    let raw_mode = json_get_bool(body, "raw").unwrap_or(false);
    let req_model = json_get_string(body, "model");
    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(msg) = st.ensure_model_loaded(req_model.as_deref()).and_then(|_| st.apply_num_ctx(body)) {
        return write_json_error(stream, "500 Internal Server Error", &msg, cors_origin);
    }
    shared.note(&st);
    let sampling =
        resolve_endpoint_sampling(body, &st.default_sampling, ApiEndpoint::Ollama, st.temp_explicit);
    let max_t = json_get_usize(body, "num_predict").unwrap_or(st.default_max_tokens);
    let model_name = st.model_name.clone();
    let json_mode = if raw_mode { None } else { json_output_mode(body) };
    let formatted = if raw_mode {
        prompt
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = json_get_top_raw(body, "system")
            .and_then(json_raw_to_string)
            .filter(|s| !s.trim().is_empty())
        {
            msgs.push(("system".to_string(), sys));
        }
        msgs.push(("user".to_string(), prompt));
        add_output_instructions(&mut msgs, &[], json_mode.as_ref());
        let mut f = st.tokenizer.format_chat_messages(&st.engine.cfg.arch, &msgs);
        if json_mode.is_some() || thinking_off(body) {
            skip_reasoning(&mut f);
        } else if thinking_request(body) == Some(true) {
            allow_reasoning(&mut f, &st.engine.cfg.arch);
        }
        f
    };
    let prompt_ids = match prepare_prompt_ids(&mut st, &formatted, !raw_mode) {
        Ok(ids) => ids,
        Err(msg) => return write_json_error(stream, "400 Bad Request", &msg, cors_origin),
    };

    if json_mode.is_some() {
        // JSON output is cleaned up once the whole reply exists.
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
        let finish = finish_reason(&res);
        let text = extract_json_reply(&res.text).unwrap_or(res.text);
        let model = json_escape(&model_name);
        let stats = format!(
            "\"eval_count\":{},\"prompt_eval_count\":{},\"beebit_cached_tokens\":{},\"beebit_tok_s\":{:.2}",
            res.completion_tokens, res.prompt_tokens, res.cached_tokens, res.tok_s
        );
        if want_stream {
            write_stream_headers(stream, "application/x-ndjson", false, cors_origin)?;
            let lines = format!(
                "{{\"model\":\"{model}\",\"response\":\"{}\",\"done\":false}}\n{{\"model\":\"{model}\",\"response\":\"\",\"done\":true,\"done_reason\":\"{finish}\",{stats}}}\n",
                json_escape(&text)
            );
            stream.write_all(lines.as_bytes())?;
            return stream.flush();
        }
        let json = format!(
            "{{\"model\":\"{model}\",\"response\":\"{}\",\"done\":true,\"done_reason\":\"{finish}\",{stats}}}",
            json_escape(&text)
        );
        return write_response(stream, "200 OK", "application/json", &json, cors_origin);
    }

    if want_stream {
        write_stream_headers(stream, "application/x-ndjson", false, cors_origin)?;
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |piece| {
            let line = format!(
                "{{\"model\":\"{}\",\"response\":\"{}\",\"done\":false}}\n",
                json_escape(&model_name),
                json_escape(piece)
            );
            stream.write_all(line.as_bytes())?;
            stream.flush()
        })?;
        let finish = finish_reason(&res);
        let end = format!(
            "{{\"model\":\"{}\",\"response\":\"\",\"done\":true,\"done_reason\":\"{finish}\",\"eval_count\":{},\"beebit_cached_tokens\":{},\"beebit_tok_s\":{:.2}}}\n",
            json_escape(&model_name),
            res.completion_tokens,
            res.cached_tokens,
            res.tok_s
        );
        stream.write_all(end.as_bytes())?;
        stream.flush()
    } else {
        let res = generate_streamed(&mut st, &prompt_ids, max_t, sampling, |_| Ok(()))?;
        let finish = finish_reason(&res);
        let json = format!(
            "{{\"model\":\"{}\",\"response\":\"{}\",\"done\":true,\"done_reason\":\"{finish}\",\"eval_count\":{},\"beebit_cached_tokens\":{},\"beebit_tok_s\":{:.2}}}",
            json_escape(&model_name),
            json_escape(&res.text),
            res.completion_tokens,
            res.cached_tokens,
            res.tok_s
        );
        write_response(stream, "200 OK", "application/json", &json, cors_origin)
    }
}

fn write_json_error(
    stream: &mut TcpStream,
    status: &str,
    msg: &str,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
        json_escape(msg)
    );
    write_response(stream, status, "application/json", &body, cors_origin)
}

fn format_cors_headers(cors_origin: Option<&str>) -> String {
    if let Some(orig) = cors_origin {
        format!(
            "Access-Control-Allow-Origin: {orig}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, Mcp-Session-Id\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n"
        )
    } else {
        "Vary: Origin\r\n".to_string()
    }
}

fn write_stream_headers(
    stream: &mut TcpStream,
    content_type: &str,
    no_cache: bool,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    let cache = if no_cache { "Cache-Control: no-cache\r\n" } else { "" };
    let cors = format_cors_headers(cors_origin);
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n{cache}{cors}Connection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
    cors_origin: Option<&str>,
) -> std::io::Result<()> {
    let cors = format_cors_headers(cors_origin);
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{cors}Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Validates that `body` is a structurally well-formed JSON object (`{ ... }`) with balanced
/// braces/brackets and properly terminated strings/escapes (zero external crates).
fn validate_json_object(body: &str) -> bool {
    let trimmed = body.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let mut stack: Vec<u8> = Vec::new();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                if i + 1 >= bytes.len() {
                    return false;
                }
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            } else if b < 0x20 {
                return false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' | b'[' => stack.push(b),
                b'}' => {
                    if stack.pop() != Some(b'{') {
                        return false;
                    }
                    if stack.is_empty() && i + 1 < bytes.len() {
                        return false;
                    }
                }
                b']' => {
                    if stack.pop() != Some(b'[') {
                        return false;
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    !in_str && stack.is_empty()
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn parse_json_str_at(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let hex4 = |at: usize| -> Option<u32> {
        let h = std::str::from_utf8(bytes.get(at..at + 4)?).ok()?;
        u32::from_str_radix(h, 16).ok()
    };
    let mut i = start + 1;
    let mut out: Vec<u8> = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((String::from_utf8_lossy(&out).into_owned(), i + 1));
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            let mut push = |c: char| {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            };
            match bytes[i] {
                b'"' => push('"'),
                b'\\' => push('\\'),
                b'/' => push('/'),
                b'n' => push('\n'),
                b'r' => push('\r'),
                b't' => push('\t'),
                b'b' => push('\u{8}'),
                b'f' => push('\u{c}'),
                b'u' => {
                    let Some(hi) = hex4(i + 1) else {
                        i += 1;
                        continue;
                    };
                    i += 4;
                    // UTF-16 surrogate pair (e.g. emoji from Python's json.dumps): 😀
                    if (0xD800..0xDC00).contains(&hi)
                        && bytes.get(i + 1) == Some(&b'\\')
                        && bytes.get(i + 2) == Some(&b'u')
                    {
                        if let Some(lo) = hex4(i + 3).filter(|lo| (0xDC00..0xE000).contains(lo)) {
                            let code = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                            push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                            i += 7; // past the low surrogate's last hex digit
                            continue;
                        }
                    }
                    push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                }
                other => out.push(other),
            }
            i += 1;
        } else {
            out.push(b);
            i += 1;
        }
    }
    None
}

/// Index just past the JSON value that starts at `i` (string, object, array or literal).
fn skip_json_value(b: &[u8], mut i: usize) -> Option<usize> {
    match *b.get(i)? {
        b'"' => {
            i += 1;
            while i < b.len() {
                match b[i] {
                    b'\\' => i += 2,
                    b'"' => return Some(i + 1),
                    _ => i += 1,
                }
            }
            None
        }
        b'{' | b'[' => {
            let mut depth = 0i32;
            let mut in_str = false;
            while i < b.len() {
                let c = b[i];
                if in_str {
                    if c == b'\\' {
                        i += 2;
                        continue;
                    }
                    if c == b'"' {
                        in_str = false;
                    }
                } else if c == b'"' {
                    in_str = true;
                } else if c == b'{' || c == b'[' {
                    depth += 1;
                } else if c == b'}' || c == b']' {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            let s = i;
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']') && !b[i].is_ascii_whitespace() {
                i += 1;
            }
            (i > s).then_some(i)
        }
    }
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// Raw text of the top-level member `key` of a JSON object (keys of nested objects are ignored).
fn json_get_top_raw<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let b = body.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    loop {
        i = skip_ws(b, i);
        match *b.get(i)? {
            b'}' => return None,
            b',' => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let (k, next) = parse_json_str_at(b, i)?;
        i = skip_ws(b, next);
        if b.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(b, i + 1);
        let end = skip_json_value(b, i)?;
        if k == key {
            return Some(&body[i..end]);
        }
        i = end;
    }
}

/// Raw text of each element of a JSON array.
fn json_array_items_raw(raw: &str) -> Vec<&str> {
    let b = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'[') {
        return out;
    }
    i += 1;
    loop {
        i = skip_ws(b, i);
        match b.get(i) {
            None | Some(b']') => break,
            Some(b',') => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let Some(end) = skip_json_value(b, i) else { break };
        out.push(&raw[i..end]);
        i = end;
    }
    out
}

fn json_raw_to_string(raw: &str) -> Option<String> {
    parse_json_str_at(raw.as_bytes(), 0).map(|(s, _)| s)
}

/// Re-spaces raw JSON like Python's `json.dumps` (`{"a": 1, "b": 2}`), the form chat
/// templates render tools in.
fn spaced_json(raw: &str) -> String {
    let compact = compact_json(raw);
    let mut out = String::with_capacity(compact.len() + compact.len() / 8);
    let mut in_str = false;
    let mut esc = false;
    for c in compact.chars() {
        out.push(c);
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
        } else if c == ':' || c == ',' {
            out.push(' ');
        }
    }
    out
}

/// Removes insignificant whitespace from raw JSON (strings are kept as-is).
fn compact_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_str = false;
    let mut esc = false;
    for c in raw.chars() {
        if in_str {
            out.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
            out.push(c);
        } else if !c.is_whitespace() {
            out.push(c);
        }
    }
    out
}

fn find_json_value_start(body: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\"");
    let mut off = 0usize;
    let bytes = body.as_bytes();
    while let Some(pos) = body[off..].find(&needle) {
        let mut i = off + pos + needle.len();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) == Some(&b':') {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            return Some(i);
        }
        off += pos + needle.len();
    }
    None
}

fn json_get_string(body: &str, key: &str) -> Option<String> {
    let idx = find_json_value_start(body, key)?;
    parse_json_str_at(body.as_bytes(), idx).map(|(s, _)| s)
}

fn json_get_bool(body: &str, key: &str) -> Option<bool> {
    let idx = find_json_value_start(body, key)?;
    let rest = &body[idx..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn json_get_usize(body: &str, key: &str) -> Option<usize> {
    let idx = find_json_value_start(body, key)?;
    let rest = &body[idx..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn json_get_u64(body: &str, key: &str) -> Option<u64> {
    let idx = find_json_value_start(body, key)?;
    let rest = &body[idx..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn json_get_f32(body: &str, key: &str) -> Option<f32> {
    let idx = find_json_value_start(body, key)?;
    let rest = &body[idx..];
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    token.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn json_get_string_or_array(body: &str, key: &str) -> Vec<String> {
    let Some(idx) = find_json_value_start(body, key) else {
        return Vec::new();
    };
    let bytes = body.as_bytes();
    if bytes.get(idx) == Some(&b'"') {
        return parse_json_str_at(bytes, idx)
            .map(|(s, _)| vec![s])
            .unwrap_or_default();
    }
    if bytes.get(idx) != Some(&b'[') {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = idx + 1;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if bytes.get(i) == Some(&b']') {
            break;
        }
        if let Some((s, next)) = parse_json_str_at(bytes, i) {
            out.push(s);
            i = next;
        } else {
            break;
        }
    }
    out
}

fn parse_openai_messages(body: &str) -> Vec<(String, String)> {
    let Some(raw) = json_get_top_raw(body, "messages") else {
        return Vec::new();
    };
    json_array_items_raw(raw)
        .into_iter()
        .filter(|m| m.starts_with('{'))
        .map(parse_chat_message)
        .collect()
}

/// Text of a message `content`: a string, or an array of parts (`[{"type":"text","text":...}]`).
fn message_content_text(raw: Option<&str>) -> String {
    match raw {
        Some(r) if r.starts_with('"') => json_raw_to_string(r).unwrap_or_default(),
        Some(r) if r.starts_with('[') => json_array_items_raw(r)
            .into_iter()
            .filter_map(|part| json_get_top_raw(part, "text").and_then(json_raw_to_string))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// One chat message as (role, text). Tool results and the assistant's earlier tool calls are
/// rendered in the Hermes `<tool_response>` / `<tool_call>` format used by Qwen chat templates.
fn parse_chat_message(obj: &str) -> (String, String) {
    let role = json_get_top_raw(obj, "role")
        .and_then(json_raw_to_string)
        .unwrap_or_else(|| "user".to_string());
    let mut content = message_content_text(json_get_top_raw(obj, "content"));
    if role == "tool" {
        return ("user".to_string(), format!("<tool_response>\n{content}\n</tool_response>"));
    }
    if let Some(calls) = json_get_top_raw(obj, "tool_calls") {
        for call in json_array_items_raw(calls) {
            let func = json_get_top_raw(call, "function").unwrap_or(call);
            let Some(name) = json_get_top_raw(func, "name").and_then(json_raw_to_string) else {
                continue;
            };
            let args = match json_get_top_raw(func, "arguments") {
                Some(a) if a.starts_with('"') => json_raw_to_string(a).unwrap_or_else(|| "{}".into()),
                Some(a) => a.to_string(),
                None => "{}".to_string(),
            };
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(&format!(
                "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>",
                json_escape(&name),
                spaced_json(&args)
            ));
        }
    }
    (role, content)
}

/// Tools the client offered (`tools`, unless `tool_choice` is `"none"`), as compact JSON.
fn request_tools(body: &str) -> Vec<String> {
    let choice = json_get_top_raw(body, "tool_choice").and_then(json_raw_to_string);
    if choice.as_deref() == Some("none") {
        return Vec::new();
    }
    json_get_top_raw(body, "tools")
        .map(|raw| json_array_items_raw(raw).into_iter().map(spaced_json).collect())
        .unwrap_or_default()
}

fn tool_names(tools: &[String]) -> Vec<String> {
    tools
        .iter()
        .filter_map(|t| {
            let f = json_get_top_raw(t, "function").unwrap_or(t);
            json_get_top_raw(f, "name").and_then(json_raw_to_string)
        })
        .collect()
}

/// `Some(schema)` when the client asked for JSON output: OpenAI `response_format`
/// (`json_object` / `json_schema`) or Ollama `format` (`"json"` or a schema object).
fn json_output_mode(body: &str) -> Option<Option<String>> {
    if let Some(rf) = json_get_top_raw(body, "response_format") {
        let ty = json_get_top_raw(rf, "type").and_then(json_raw_to_string).unwrap_or_default();
        return match ty.as_str() {
            "json_object" => Some(None),
            "json_schema" => Some(
                json_get_top_raw(rf, "json_schema")
                    .and_then(|js| json_get_top_raw(js, "schema"))
                    .map(compact_json),
            ),
            _ => None,
        };
    }
    match json_get_top_raw(body, "format") {
        Some(f) if f.starts_with('{') => Some(Some(compact_json(f))),
        Some(f) if json_raw_to_string(f).as_deref() == Some("json") => Some(None),
        _ => None,
    }
}

/// Adds the tool list (Hermes / Qwen format) and the JSON-output rule to the system prompt.
fn add_output_instructions(
    messages: &mut Vec<(String, String)>,
    tools: &[String],
    json_mode: Option<&Option<String>>,
) {
    let mut extra = String::new();
    if !tools.is_empty() {
        extra.push_str(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for t in tools {
            extra.push('\n');
            extra.push_str(t);
        }
        extra.push_str(
            "\n</tools>\n\nFor each function call, return a json object with function name and \
             arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
             {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
    }
    if let Some(schema) = json_mode {
        if !extra.is_empty() {
            extra.push_str("\n\n");
        }
        extra.push_str("Reply with one valid JSON value only: no explanations, no code fences.");
        if let Some(s) = schema {
            extra.push_str("\nThe JSON must match this JSON schema:\n");
            extra.push_str(s);
        }
    }
    if extra.is_empty() {
        return;
    }
    match messages.first_mut() {
        Some((role, content)) if role == "system" => {
            content.push_str("\n\n");
            content.push_str(&extra);
        }
        _ => messages.insert(0, ("system".to_string(), extra)),
    }
}

struct ToolCall {
    name: String,
    /// Arguments as a JSON object text.
    args: String,
}

struct ShapedReply {
    content: String,
    tool_calls: Vec<ToolCall>,
}

fn strip_code_fence(s: &str) -> &str {
    let t = s.trim();
    let t = t
        .strip_prefix("```json")
        .or_else(|| t.strip_prefix("```"))
        .unwrap_or(t);
    t.strip_suffix("```").unwrap_or(t).trim()
}

fn parse_tool_call_json(s: &str) -> Option<ToolCall> {
    let t = strip_code_fence(s);
    if !t.starts_with('{') {
        return None;
    }
    let end = skip_json_value(t.as_bytes(), 0)?;
    if !t[end..].trim().is_empty() {
        return None;
    }
    let obj = &t[..end];
    crate::mcp::parse_json(obj).ok()?;
    let name = json_get_top_raw(obj, "name").and_then(json_raw_to_string)?;
    let args = match json_get_top_raw(obj, "arguments").or_else(|| json_get_top_raw(obj, "parameters")) {
        Some(a) if a.starts_with('"') => json_raw_to_string(a)
            .filter(|x| x.trim_start().starts_with('{') && crate::mcp::parse_json(x).is_ok())
            .map(|x| compact_json(&x))
            .unwrap_or_else(|| "{}".to_string()),
        Some(a) if a.starts_with('{') => compact_json(a),
        _ => "{}".to_string(),
    };
    Some(ToolCall { name, args })
}

/// Splits `<tool_call>{...}</tool_call>` blocks out of the reply. A reply that is only a bare
/// `{"name": ..., "parameters": ...}` object naming an offered tool (Llama 3 style) also counts.
fn extract_tool_calls(text: &str, names: &[String]) -> ShapedReply {
    let mut calls = Vec::new();
    let mut rest = String::new();
    let mut s = text;
    while let Some(start) = s.find("<tool_call>") {
        rest.push_str(&s[..start]);
        let after = &s[start + "<tool_call>".len()..];
        let (inner, next) = match after.find("</tool_call>") {
            Some(e) => (&after[..e], &after[e + "</tool_call>".len()..]),
            None => (after, ""),
        };
        match parse_tool_call_json(inner) {
            Some(c) => calls.push(c),
            None => rest.push_str(inner),
        }
        s = next;
    }
    rest.push_str(s);
    if calls.is_empty() {
        if let Some(c) = parse_tool_call_json(text).filter(|c| names.contains(&c.name)) {
            return ShapedReply { content: String::new(), tool_calls: vec![c] };
        }
    }
    ShapedReply { content: rest.trim().to_string(), tool_calls: calls }
}

/// First complete, valid JSON object/array in the reply (drops prose and code fences around it).
fn extract_json_reply(text: &str) -> Option<String> {
    let text = match text.find("</think>") {
        Some(end) => &text[end + "</think>".len()..],
        None => text,
    };
    let t = strip_code_fence(text);
    let b = t.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'{' || c == b'[' {
            if let Some(end) = skip_json_value(b, i) {
                let cand = &t[i..end];
                if crate::mcp::parse_json(cand).is_ok() {
                    return Some(cand.to_string());
                }
            }
        }
    }
    None
}

fn shape_reply(text: &str, tools: &[String], json_mode: bool) -> ShapedReply {
    let mut reply = if tools.is_empty() {
        ShapedReply { content: text.to_string(), tool_calls: Vec::new() }
    } else {
        extract_tool_calls(text, &tool_names(tools))
    };
    if json_mode && reply.tool_calls.is_empty() {
        if let Some(j) = extract_json_reply(&reply.content) {
            reply.content = j;
        }
    }
    reply
}

fn openai_tool_calls_json(calls: &[ToolCall], now: u64) -> String {
    let items: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            format!(
                "{{\"index\":{i},\"id\":\"call_{now}_{i}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                json_escape(&c.name),
                json_escape(&c.args)
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn ollama_tool_calls_json(calls: &[ToolCall]) -> String {
    let items: Vec<String> = calls
        .iter()
        .map(|c| format!("{{\"function\":{{\"name\":\"{}\",\"arguments\":{}}}}}", json_escape(&c.name), c.args))
        .collect();
    format!("[{}]", items.join(","))
}

#[cfg(test)]
mod api_json_tests {
    use super::*;

    #[test]
    fn json_string_escapes_and_surrogate_pairs() {
        let (s, end) = parse_json_str_at(br#""a\u00e7 \ud83d\ude42 \b\f\n x" rest"#, 0).unwrap();
        assert_eq!(s, "a\u{e7} \u{1F642} \u{8}\u{c}\n x");
        assert_eq!(end, 31);
        // Lone high surrogate becomes U+FFFD instead of vanishing.
        assert_eq!(json_raw_to_string(r#""x\ud83dy""#).unwrap(), "x\u{FFFD}y");
    }

    #[test]
    fn top_level_lookup_ignores_nested_keys() {
        let body = r#"{"tools":[{"function":{"parameters":{"format":"date"}}}],"format":"json"}"#;
        assert_eq!(json_get_top_raw(body, "format"), Some(r#""json""#));
        assert_eq!(json_array_items_raw(json_get_top_raw(body, "tools").unwrap()).len(), 1);
        assert_eq!(spaced_json(r#"{"a":1,"b":[2,"x, y:z"]}"#), r#"{"a": 1, "b": [2, "x, y:z"]}"#);
    }

    #[test]
    fn messages_with_parts_tools_and_tool_results() {
        let body = r#"{"messages":[
            {"role":"user","content":[{"type":"text","text":"hi"},{"type":"text","text":"there"}]},
            {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"{\"temp\":17}"}]}"#;
        let m = parse_openai_messages(body);
        assert_eq!(m[0], ("user".to_string(), "hi\nthere".to_string()));
        assert_eq!(
            m[1].1,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"
        );
        assert_eq!(m[2], ("user".to_string(), "<tool_response>\n{\"temp\":17}\n</tool_response>".to_string()));
    }

    #[test]
    fn gemma4_thinking_switch() {
        let mut t = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n".to_string();
        allow_reasoning(&mut t, "gemma4");
        assert_eq!(t, "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n");
        let mut t = "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n".to_string();
        allow_reasoning(&mut t, "gemma4");
        assert!(t.starts_with("<bos><|turn>system\n<|think|>\nBe brief.<turn|>"));
        allow_reasoning(&mut t, "gemma4");
        assert_eq!(t.matches("<|think|>").count(), 1);
        // 12B and 26B: the empty thinking channel goes away when thinking is on.
        let mut t = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>".to_string();
        allow_reasoning(&mut t, "gemma4");
        assert_eq!(t, "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n");
    }

    #[test]
    fn tool_call_and_json_extraction() {
        let names = vec!["get_weather".to_string()];
        let r = extract_tool_calls(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
            &names,
        );
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].args, r#"{"city":"Tokyo"}"#);
        assert!(r.content.is_empty());
        // Llama-3 style bare object, only when it names an offered tool.
        let bare = r#"{"name": "get_weather", "parameters": {"city": "Oslo"}}"#;
        assert_eq!(extract_tool_calls(bare, &names).tool_calls.len(), 1);
        assert!(extract_tool_calls(bare, &[]).tool_calls.is_empty());
        assert_eq!(
            extract_json_reply("Sure!\n```json\n{\"a\": [1, 2]}\n```").as_deref(),
            Some("{\"a\": [1, 2]}")
        );
        assert_eq!(json_output_mode(r#"{"response_format":{"type":"text"}}"#), None);
        assert!(thinking_off(r#"{"think":false,"messages":[]}"#));
        assert!(thinking_off(r#"{"chat_template_kwargs":{"enable_thinking":false}}"#));
        assert!(!thinking_off(r#"{"think":true}"#));
        assert_eq!(thinking_request(r#"{"think":true}"#), Some(true));
        assert_eq!(thinking_request(r#"{"messages":[]}"#), None);
        let mut t = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string();
        allow_reasoning(&mut t, "qwen3");
        assert_eq!(t, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
        assert!(!thinking_off(r#"{"messages":[{"role":"user","content":"\"think\": false"}]}"#));
        let mut q = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n".to_string();
        skip_reasoning(&mut q);
        assert!(q.ends_with("assistant\n"), "Qwen2.5 and Qwen3-Coder have no think block");
        let mut r = "<｜User｜>hi<｜Assistant｜>".to_string();
        skip_reasoning(&mut r);
        assert!(r.ends_with("<｜Assistant｜><think>\n\n</think>\n\n"));
        assert_eq!(json_output_mode(r#"{"format":"json"}"#), Some(None));
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;

    fn msg(role: &str, n: usize) -> (String, String) {
        (role.to_string(), "x".repeat(n))
    }

    fn len(m: &[(String, String)]) -> usize {
        m.iter().map(|(_, c)| c.len()).sum()
    }

    /// A growing chat keeps the system prompt and the newest message, always fits, and its cut
    /// point moves only once in a while (each move costs a full prefill).
    #[test]
    fn long_chat_cut_is_stable() {
        let budget = 1000;
        let mut chat = vec![msg("system", 50)];
        let (mut moves, mut last_first, mut trimmed_turns) = (0, usize::MAX, 0);
        for turn in 0..60 {
            chat.push(msg("user", 20 + turn % 7));
            let mut m = chat.clone();
            let dropped = drop_oldest_messages(&mut m, budget, len);
            assert!(len(&m) <= budget, "turn {turn}: {} > {budget}", len(&m));
            assert_eq!(m[0], chat[0], "system prompt lost");
            assert_eq!(m.last(), chat.last(), "latest message lost");
            assert_eq!(m[1].0, "user", "history starts with a reply");
            assert_eq!(m[1..], chat[1 + dropped..], "only the oldest messages may go");
            if dropped > 0 {
                trimmed_turns += 1;
                assert!(len(&m) > budget / 2, "turn {turn}: dropped too much");
                if dropped != last_first {
                    moves += 1;
                    last_first = dropped;
                }
            }
            chat.push(msg("assistant", 40 + turn % 11));
        }
        assert!(trimmed_turns > 40 && moves * 3 <= trimmed_turns, "{moves} cuts in {trimmed_turns} turns");
    }

    /// The text counted for a cut grows with the chat, not with its square.
    #[test]
    fn long_chat_cut_counts_each_message_once() {
        let mut chat = vec![msg("system", 50)];
        for _ in 0..500 {
            chat.push(msg("user", 20));
            chat.push(msg("assistant", 200));
        }
        chat.push(msg("user", 20));
        let total = len(&chat);
        let counted = std::cell::Cell::new(0);
        let dropped = drop_oldest_messages(&mut chat, 1000, |m| {
            counted.set(counted.get() + len(m));
            len(m)
        });
        assert!(dropped > 900 && len(&chat) <= 1000);
        assert!(counted.get() <= 3 * total, "{} counted for a chat of {total}", counted.get());
    }

    #[test]
    fn chat_that_fits_is_untouched_and_a_huge_message_is_kept() {
        let mut m = vec![msg("system", 10), msg("user", 20), msg("assistant", 20), msg("user", 30)];
        assert_eq!(drop_oldest_messages(&mut m, 100, len), 0);
        assert_eq!(m.len(), 4);
        m.push(msg("assistant", 10));
        m.push(msg("user", 500));
        assert_eq!(drop_oldest_messages(&mut m, 100, len), 4);
        assert_eq!(m, vec![msg("system", 10), msg("user", 500)]);
    }
}
