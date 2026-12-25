//! Zero-dependency GGUF model downloader (`beebit pull <name|url>`).
//!
//! - Windows: dynamically loads `winhttp.dll` via `LoadLibraryA` / `GetProcAddress` (system TLS,
//!   zero external crates, automatic HTTPS redirect handling, HTTP `Range` resume).
//! - Linux / macOS: invokes the system `curl` binary with `-fSL -C -`.
//! - Pure-Rust FIPS 180-4 SHA-256 verification before atomically moving `.part` into place.

use std::env;
use std::fs::{self, File};
#[cfg(windows)]
use std::fs::OpenOptions;
use std::io::{self, Read};
#[cfg(windows)]
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
#[cfg(windows)]
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct ModelCatalogEntry {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub filename: &'static str,
    pub url: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
    pub summary: &'static str,
}

/// Curated catalog of verified public GGUF models with exact LFS SHA-256 checksums.
pub const MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        name: "qwen3-0.6b",
        aliases: &["qwen3:0.6b", "qwen3-0.6b-q4_0"],
        filename: "Qwen3-0.6B-Q4_0.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
        size_bytes: 382_156_480,
        sha256: "33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb",
        summary: "Qwen3 0.6B Q4_0 (364 MiB, fast CPU default)",
    },
    ModelCatalogEntry {
        name: "qwen3-0.6b-q4km",
        aliases: &["qwen3:0.6b-q4km", "qwen3-0.6b-q4_k_m"],
        filename: "Qwen3-0.6B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        size_bytes: 396_705_472,
        sha256: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        summary: "Qwen3 0.6B Q4_K_M (378 MiB)",
    },
    ModelCatalogEntry {
        name: "qwen3-0.6b-q5km",
        aliases: &["qwen3:0.6b-q5km", "qwen3-0.6b-q5_k_m"],
        filename: "Qwen3-0.6B-Q5_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q5_K_M.gguf",
        size_bytes: 444_415_680,
        sha256: "03c6e2127d155b89c21a512954010486b1e00e1a9eebdfad650d03b53ab4c74a",
        summary: "Qwen3 0.6B Q5_K_M (424 MiB, native Q5_K/Q6_K)",
    },
    ModelCatalogEntry {
        name: "qwen3-1.7b",
        aliases: &["qwen3:1.7b", "qwen3-1.7b-q4_k_m"],
        filename: "Qwen3-1.7B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        size_bytes: 1_107_409_472,
        sha256: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        summary: "Qwen3 1.7B Q4_K_M (1.03 GiB)",
    },
    ModelCatalogEntry {
        name: "qwen2.5-0.5b",
        aliases: &["qwen2.5:0.5b", "qwen2.5-0.5b-instruct"],
        filename: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        size_bytes: 491_400_032,
        sha256: "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        summary: "Qwen2.5 0.5B Instruct Q4_K_M (469 MiB)",
    },
    ModelCatalogEntry {
        name: "qwen2.5-1.5b",
        aliases: &["qwen2.5:1.5b", "qwen2.5-1.5b-instruct"],
        filename: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        size_bytes: 1_117_320_736,
        sha256: "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        summary: "Qwen2.5 1.5B Instruct Q4_K_M (1.04 GiB)",
    },
    ModelCatalogEntry {
        name: "llama3.2-1b",
        aliases: &["llama3.2:1b", "llama-3.2-1b"],
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        size_bytes: 807_694_464,
        sha256: "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83",
        summary: "Llama-3.2 1B Instruct Q4_K_M (770 MiB)",
    },
    ModelCatalogEntry {
        name: "llama3.2-3b",
        aliases: &["llama3.2:3b", "llama-3.2-3b"],
        filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        size_bytes: 2_019_377_696,
        sha256: "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
        summary: "Llama-3.2 3B Instruct Q4_K_M (1.88 GiB)",
    },
    ModelCatalogEntry {
        name: "deepseek-r1-1.5b",
        aliases: &["deepseek-r1:1.5b", "deepseek-1.5b"],
        filename: "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        size_bytes: 1_117_320_800,
        sha256: "1741e5b2d062b07acf048bf0d2c514dadf2a48f94e2b4aa0cfe069af3838ee2f",
        summary: "DeepSeek-R1-Distill-Qwen 1.5B Q4_K_M (1.04 GiB)",
    },
    ModelCatalogEntry {
        name: "bitnet-2b",
        aliases: &["bitnet:2b", "bitnet-b1.58-2b"],
        filename: "BitNet-b1.58-2B-4T-i2_s.gguf",
        url: "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf",
        size_bytes: 1_187_801_280,
        sha256: "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162",
        summary: "Microsoft BitNet b1.58 2B-4T I2_S (1.11 GiB, 1.58-bit)",
    },
    ModelCatalogEntry {
        name: "gemma3-1b",
        aliases: &["gemma3:1b", "gemma-3-1b"],
        filename: "gemma-3-1b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
        size_bytes: 806_058_272,
        sha256: "8270790f3ab69fdfe860b7b64008d9a19986d8df7e407bb018184caa08798ebd",
        summary: "Gemma 3 1B Instruct Q4_K_M (769 MiB)",
    },
    ModelCatalogEntry {
        name: "gemma3-4b",
        aliases: &["gemma3:4b", "gemma-3-4b"],
        filename: "gemma-3-4b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf",
        size_bytes: 2_489_894_016,
        sha256: "04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19",
        summary: "Gemma 3 4B Instruct Q4_K_M (2.32 GiB)",
    },
    ModelCatalogEntry {
        name: "phi4-mini",
        aliases: &["phi4-mini:3.8b", "phi-4-mini"],
        filename: "Phi-4-mini-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q4_K_M.gguf",
        size_bytes: 2_491_874_272,
        sha256: "88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a",
        summary: "Microsoft Phi-4-mini Instruct 3.8B Q4_K_M (2.32 GiB)",
    },
    ModelCatalogEntry {
        name: "nemotron-bolt-e2b",
        aliases: &["nemotron-bolt:e2b", "nemotron-3.5-bolt-e2b"],
        filename: "NVIDIA-Nemotron-3.5-Bolt-E2B-BF16.i1-Q4_K_M.gguf",
        url: "https://huggingface.co/mradermacher/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-i1-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16.i1-Q4_K_M.gguf",
        size_bytes: 3_426_667_584,
        sha256: "ed36273e40534cf10b3fc4823f5f5b2ceb4beb9a8c2523240ba60b6ffe8f2640",
        summary: "NVIDIA Nemotron 3.5 Bolt E2B Q4_K_M (3.19 GiB)",
    },
    ModelCatalogEntry {
        name: "nemotron-bolt-e4b",
        aliases: &["nemotron-bolt:e4b", "nemotron-3.5-bolt-e4b"],
        filename: "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
        url: "https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
        size_bytes: 5_060_482_240,
        sha256: "84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6",
        summary: "NVIDIA Nemotron 3.5 Bolt E4B UD-Q4_K_XL (4.71 GiB)",
    },
];

pub fn lookup_catalog(spec: &str) -> Option<&'static ModelCatalogEntry> {
    let q = spec.trim();
    for entry in MODEL_CATALOG {
        if entry.name.eq_ignore_ascii_case(q)
            || entry.filename.eq_ignore_ascii_case(q)
            || entry.aliases.iter().any(|a| a.eq_ignore_ascii_case(q))
        {
            return Some(entry);
        }
    }
    None
}

/// BeeBit's per-user data folder: `BEEBIT_HOME` if set, else `~/.beebit`
/// (`C:\Users\<name>\.beebit` on Windows), the same wherever BeeBit is started from.
pub fn beebit_home() -> PathBuf {
    if let Some(h) = env::var("BEEBIT_HOME").ok().map(|h| h.trim().to_string()).filter(|h| !h.is_empty()) {
        return PathBuf::from(h);
    }
    let home_var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    env::var_os(home_var)
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".beebit")
}

/// Default download folder for models: `<beebit_home>/models`.
pub fn user_models_dir() -> PathBuf {
    beebit_home().join("models")
}

/// Portable mode: a `models` folder next to the executable (e.g. on a USB stick).
fn portable_models_dir() -> Option<PathBuf> {
    let dir = env::current_exe().ok()?.parent()?.join("models");
    dir.is_dir().then_some(dir)
}

/// `BEEBIT_HOME` set: only BeeBit's own folders are used (no legacy or working-directory lookups).
fn isolated_home() -> bool {
    env::var("BEEBIT_HOME").is_ok_and(|h| !h.trim().is_empty())
}

/// Folders searched for `.gguf` models, in priority order.
pub fn model_search_dirs(extra: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = extra {
        dirs.push(d.to_path_buf());
    }
    if let Ok(env_dir) = env::var("BEEBIT_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed));
        }
    }
    if let Some(p) = portable_models_dir() {
        dirs.push(p);
    }
    dirs.push(user_models_dir());
    if !isolated_home() {
        #[cfg(windows)]
        dirs.push(PathBuf::from(r"D:\models"));
        dirs.push(PathBuf::from("models"));
    }
    dirs
}

/// Resolves a model path, catalog short name, or filename across search directories.
pub fn resolve_model_spec(raw: &str, extra_dir: Option<&Path>) -> String {
    let p = Path::new(raw);
    if p.exists() {
        return raw.to_string();
    }
    let mapped = lookup_catalog(raw).map(|e| e.filename).unwrap_or(raw);
    let fname = Path::new(mapped)
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new(mapped));
    for d in model_search_dirs(extra_dir) {
        let cand_rel = d.join(mapped);
        if cand_rel.exists() {
            return cand_rel.to_string_lossy().into_owned();
        }
        let cand_base = d.join(fname);
        if cand_base.exists() {
            return cand_base.to_string_lossy().into_owned();
        }
    }
    // Name without the `.gguf` extension, matched case-insensitively ("qwen3-0.6b-q4_0").
    if !mapped.to_ascii_lowercase().ends_with(".gguf") {
        let want = format!("{}.gguf", fname.to_string_lossy()).to_lowercase();
        for (_, _, path) in discover_local_models(extra_dir) {
            if path.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase() == want) {
                return path.to_string_lossy().into_owned();
            }
        }
    }
    raw.to_string()
}

/// Lists all `.gguf` files discovered across BeeBit's model search directories `(short_name, size_bytes, path)`.
/// Cheap check that a file starts like a GGUF model (skips broken or renamed files).
fn has_gguf_magic(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == b"GGUF"
}

pub fn discover_local_models(extra_dir: Option<&Path>) -> Vec<(Option<&'static str>, u64, PathBuf)> {
    let mut seen = std::collections::HashSet::new();
    let mut found = Vec::new();
    for dir in model_search_dirs(extra_dir) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)
                && path.is_file()
                && has_gguf_magic(&path)
            {
                let key = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if seen.insert(key) {
                    let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let short = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .and_then(lookup_catalog)
                        .map(|c| c.name);
                    found.push((short, size, path));
                }
            }
        }
    }
    found.sort_by(|a, b| a.2.file_name().cmp(&b.2.file_name()));
    found
}

/// Returns the default directory for downloaded models (`BEEBIT_MODELS_DIR` -> `D:\models` if
/// present -> `.\models`).
/// Where downloads go: `BEEBIT_MODELS_DIR`, else a portable `models` folder next to the
/// executable, else `~/.beebit/models` (never the current working directory, which may be
/// `System32` or change between runs).
pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = env::var("BEEBIT_MODELS_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir.trim());
        }
    }
    if let Some(p) = portable_models_dir() {
        return p;
    }
    #[cfg(windows)]
    {
        if !isolated_home() && Path::new(r"D:\models").is_dir() {
            return PathBuf::from(r"D:\models");
        }
    }
    user_models_dir()
}

pub fn print_catalog() {
    println!("Available BeeBit models (`beebit pull <name>`):");
    println!(
        "  {:<18} {:>9}  {}",
        "NAME", "SIZE", "DESCRIPTION"
    );
    for e in MODEL_CATALOG {
        let mib = e.size_bytes as f64 / (1024.0 * 1024.0);
        println!("  {:<18} {:>6.1} MiB  {}", e.name, mib, e.summary);
    }
    println!("\nYou can also pass any direct GGUF URL: `beebit pull https://.../model.gguf`");
}

/// Validates and sanitizes a destination filename derived from a URL (F5).
///
/// Rejects path traversal (`..`, `/`, `\`, `:`, `%2f`, `%5c`, `%2e`), control/disallowed
/// characters outside `[A-Za-z0-9._-]`, hidden leading dots, and non-`.gguf` extensions.
pub fn sanitize_pull_filename(raw: &str) -> io::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "URL must end with a valid .gguf filename",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("..")
        || lower.contains('/')
        || lower.contains('\\')
        || lower.contains(':')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
        || trimmed.starts_with('.')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Unsafe filename '{trimmed}' in pull URL (path traversal rejected)"),
        ));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Invalid characters in filename '{trimmed}' (only [A-Za-z0-9._-] are allowed)"
            ),
        ));
    }
    if !lower.ends_with(".gguf") || trimmed.len() <= 5 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Pulled URL filename '{trimmed}' must end with '.gguf'"),
        ));
    }
    Ok(trimmed.to_string())
}

/// Live atomic progress tracker shared between a background `pull` thread and the Desktop UI.
pub struct PullProgress {
    pub downloaded_bytes: AtomicU64,
    pub total_bytes: AtomicU64,
    pub phase: Mutex<String>,
}

impl PullProgress {
    pub fn new(total_hint: u64) -> Self {
        Self {
            downloaded_bytes: AtomicU64::new(0),
            total_bytes: AtomicU64::new(total_hint),
            phase: Mutex::new("starting".to_string()),
        }
    }

    pub fn set_phase(&self, p: &str) {
        let mut g = self.phase.lock().unwrap_or_else(|e| e.into_inner());
        g.clear();
        g.push_str(p);
    }

    pub fn phase_str(&self) -> String {
        self.phase.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// One `.gguf` file discovered inside a HuggingFace model repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfGgufFile {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub url: String,
}

/// Validates and normalizes a HuggingFace repository ID (`owner/repo` or `https://huggingface.co/owner/repo[...]`).
pub fn normalize_hf_repo_id(raw: &str) -> io::Result<String> {
    let mut s = raw.trim();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://www.huggingface.co/",
        "huggingface.co/",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    let s = s.split('?').next().unwrap_or(s).split('#').next().unwrap_or(s).trim_matches('/');
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Expected HuggingFace repo ID in 'owner/repo' format (e.g. Qwen/Qwen3-0.6B-GGUF)",
        ));
    }
    let (owner, repo) = (parts[0], parts[1]);
    let valid_seg = |seg: &str| {
        !seg.is_empty()
            && !seg.starts_with('.')
            && !seg.contains("..")
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if !valid_seg(owner) || !valid_seg(repo) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid HuggingFace repo ID '{owner}/{repo}'"),
        ));
    }
    Ok(format!("{owner}/{repo}"))
}

/// Parses a HuggingFace `/api/models/{owner}/{repo}/tree/main` JSON array into `.gguf` entries.
pub fn parse_hf_tree_json(repo_id: &str, body: &str) -> Vec<HfGgufFile> {
    let bytes = body.as_bytes();
    let mut files = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i;
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            while i < bytes.len() {
                let c = bytes[i];
                if in_str {
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        in_str = false;
                    }
                } else if c == b'"' {
                    in_str = true;
                } else if c == b'{' {
                    depth += 1;
                } else if c == b'}' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            let obj = &body[start..i];
            let ftype = hf_json_str(obj, "type").unwrap_or_default();
            if ftype != "file" {
                continue;
            }
            let Some(path) = hf_json_str(obj, "path") else {
                continue;
            };
            let lower = path.to_ascii_lowercase();
            if !lower.ends_with(".gguf") {
                continue;
            }
            let raw_name = path.rsplit('/').next().unwrap_or(&path);
            let Ok(fname) = sanitize_pull_filename(raw_name) else {
                continue;
            };
            // Prefer top-level `size` (bytes); LFS entries also include `"size": <bytes>`
            let size_bytes = hf_json_u64(obj, "size").unwrap_or(0);
            let url = format!("https://huggingface.co/{repo_id}/resolve/main/{path}");
            files.push(HfGgufFile {
                path,
                filename: fname,
                size_bytes,
                url,
            });
        } else {
            i += 1;
        }
    }
    let quant_tier = |name: &str| -> u8 {
        let u = name.to_ascii_uppercase();
        if u.contains("MMPROJ") {
            return 3;
        }
        if u.contains("IQ1") || u.contains("IQ2") || u.contains("IQ3") || u.contains("IQ4") {
            return 2;
        }
        if u.contains("Q4_0")
            || u.contains("Q4_1")
            || u.contains("Q4_K")
            || u.contains("Q5_0")
            || u.contains("Q5_K")
            || u.contains("Q6_K")
            || u.contains("Q8_0")
            || u.contains("I2_S")
            || u.contains("F16")
            || u.contains("BF16")
            || u.contains("F32")
        {
            return 0;
        }
        1
    };
    files.sort_by(|a, b| {
        quant_tier(&a.filename)
            .cmp(&quant_tier(&b.filename))
            .then(a.size_bytes.cmp(&b.size_bytes))
            .then(a.filename.cmp(&b.filename))
    });
    files
}

fn hf_json_str(obj: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut off = 0usize;
    while let Some(pos) = obj[off..].find(&needle) {
        let mut p = off + pos + needle.len();
        let rest = obj[p..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let v = after_colon.trim_start();
            if let Some(s) = v.strip_prefix('"') {
                let mut out = String::new();
                let mut esc = false;
                for ch in s.chars() {
                    if esc {
                        out.push(ch);
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        return Some(out);
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
        p = p.min(obj.len());
        off = p;
    }
    None
}

fn hf_json_u64(obj: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let mut off = 0usize;
    let mut best: Option<u64> = None;
    while let Some(pos) = obj[off..].find(&needle) {
        let p = off + pos + needle.len();
        let rest = obj[p..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let v = after_colon.trim_start();
            let digits: String = v.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u64>() {
                best = Some(best.map_or(n, |prev| prev.max(n)));
            }
        }
        off = p.min(obj.len());
    }
    best
}

/// A model family BeeBit runs (`general.architecture` in the GGUF header), with the HuggingFace
/// search that finds its GGUF files.
pub struct SupportedFamily {
    pub arch: &'static str,
    pub label: &'static str,
    pub search: &'static str,
    /// A search hit is kept when its repo name contains one of these (case ignored; `#` is any
    /// digit), so `Qwen3-8B-GGUF` stays and `Qwen3.5-9B-GGUF` or `Qwen3-VL-...` do not.
    pub keep: &'static [&'static str],
}

/// Families checked against llama.cpp (same file, same text: perplexity and tokens match).
pub const SUPPORTED_FAMILIES: &[SupportedFamily] = &[
    SupportedFamily { arch: "qwen3", label: "Qwen3 (0.6B - 32B)", search: "Qwen3-", keep: &["qwen3-#.#b", "qwen3-#b", "qwen3-##b"] },
    SupportedFamily { arch: "qwen35", label: "Qwen3.5 (0.8B - 27B)", search: "Qwen3.5-", keep: &["qwen3.5-#.#b", "qwen3.5-#b", "qwen3.5-27b"] },
    SupportedFamily { arch: "qwen35moe", label: "Qwen3.5 MoE (35B-A3B)", search: "Qwen3.5-35B-A3B", keep: &["qwen3.5-35b-a3b"] },
    // Qwen3.6, Qwen3.8 and Ornith 1.5 files use the Qwen3.5 architecture names.
    SupportedFamily { arch: "qwen35moe", label: "Qwen3.6 MoE (35B-A3B)", search: "Qwen3.6-35B-A3B", keep: &["qwen3.6-35b-a3b"] },
    SupportedFamily { arch: "qwen35", label: "Qwen3.8 (27B)", search: "Qwen3.8-27B", keep: &["qwen3.8-27b"] },
    SupportedFamily { arch: "qwen35", label: "Ornith 1.5 (9B)", search: "Ornith-1.5-9B", keep: &["ornith-1.5-9b"] },
    SupportedFamily { arch: "qwen35moe", label: "Ornith 1.5 MoE (35B-A3B)", search: "Ornith-1.5-35B", keep: &["ornith-1.5-35b"] },
    SupportedFamily { arch: "qwen3moe", label: "Qwen3 MoE (30B-A3B)", search: "Qwen3-30B-A3B", keep: &["qwen3-30b-a3b"] },
    SupportedFamily { arch: "qwen2", label: "Qwen2.5, DeepSeek-R1-Distill-Qwen", search: "Qwen2.5-", keep: &["qwen2.5-#", "r1-distill-qwen"] },
    SupportedFamily { arch: "llama", label: "Llama 3.x", search: "Llama-3", keep: &["llama-3.#-#", "llama-3-#", "r1-distill-llama"] },
    SupportedFamily { arch: "gemma3", label: "Gemma 3", search: "gemma-3-", keep: &["gemma-3-#"] },
    SupportedFamily { arch: "gemma4", label: "Gemma 4 (E2B - 12B, 26B-A4B MoE)", search: "gemma-4-", keep: &["gemma-4-e#b", "gemma-4-12b", "gemma-4-26b-a4b"] },
    // NVIDIA's models built on Gemma 4.
    SupportedFamily { arch: "gemma4", label: "NVIDIA Nemotron 3.5 Bolt (E2B, E4B)", search: "Nemotron-3.5-Bolt-E", keep: &["nemotron-3.5-bolt-e#b"] },
    SupportedFamily { arch: "phi3", label: "Phi-4-mini", search: "Phi-4-mini", keep: &["phi-4-mini"] },
    SupportedFamily { arch: "mistral3", label: "Ministral 3 (3B - 14B)", search: "Ministral-3-", keep: &["ministral-3-#"] },
    // Older Mistral files say `llama`; the repo name tells them apart from Llama 3.
    SupportedFamily {
        arch: "llama",
        label: "Mistral 7B, Nemo, Small 3",
        search: "Mistral-",
        keep: &["mistral-7b-instruct-v0.3", "mistral-nemo", "mistral-small-3"],
    },
    SupportedFamily { arch: "bitnet-b1.58", label: "BitNet b1.58", search: "bitnet-b1.58", keep: &["bitnet"] },
];

/// `keep` pattern match: `pat` (lowercase, `#` = any digit) occurs in `name` (case ignored).
pub fn name_matches_pattern(name: &str, pat: &str) -> bool {
    let n = name.to_ascii_lowercase().into_bytes();
    let p = pat.as_bytes();
    n.len() >= p.len()
        && (0..=n.len() - p.len()).any(|i| {
            p.iter().zip(&n[i..]).all(|(&pc, &nc)| if pc == b'#' { nc.is_ascii_digit() } else { pc == nc })
        })
}

/// Families people often look for that BeeBit does not run yet.
pub const UNSUPPORTED_FAMILIES: &str =
    "Gemma 2, Phi-3, DeepSeek V2/V3, gpt-oss, Mamba, RWKV, vision (mmproj) files";

/// Quant types in file names, longest first so `IQ2_XXS` is not read as `IQ2_XS`.
const QUANT_NAMES: &[(&str, bool)] = &[
    ("Q4_0_4_4", false), ("Q4_0_4_8", false), ("Q4_0_8_8", false),
    ("IQ2_XXS", true), ("IQ3_XXS", true), ("IQ2_XS", true), ("IQ3_XS", true), ("IQ4_XS", true),
    ("IQ4_NL", true), ("IQ1_S", true), ("IQ1_M", true), ("IQ2_S", true), ("IQ2_M", true),
    ("IQ3_S", true), ("IQ3_M", true), ("TQ1_0", false), ("TQ2_0", false), ("MXFP4", false),
    ("Q2_K", true), ("Q3_K", true), ("Q4_K", true), ("Q5_K", true), ("Q6_K", true), ("Q8_K", true),
    ("Q8_0", true), ("Q4_0", true), ("Q4_1", true), ("Q5_0", true), ("Q5_1", true),
    ("BF16", true), ("F16", true), ("F32", true), ("I2_S", true),
];

/// The quant type named in a GGUF file name (`Qwen3-8B-UD-Q3_K_XL.gguf` -> `Q3_K_XL`) and whether
/// BeeBit loads it; `None` when the name does not say.
pub fn quant_of_filename(name: &str) -> Option<(String, bool)> {
    let up = name.to_ascii_uppercase();
    for &(q, ok) in QUANT_NAMES {
        if let Some(pos) = up.find(q) {
            let before_ok = pos == 0 || !up.as_bytes()[pos - 1].is_ascii_alphanumeric();
            if !before_ok {
                continue;
            }
            // Keep a size suffix such as `_M`, `_S`, `_L`, `_XL`.
            let rest = &up[pos + q.len()..];
            let suffix: String = match rest.strip_prefix('_') {
                Some(r) if r.starts_with(['S', 'M', 'L', 'X']) => {
                    let s: String = r.chars().take_while(|c| matches!(c, 'S' | 'M' | 'L' | 'X')).collect();
                    let end = r.as_bytes().get(s.len()).copied();
                    if end.is_none_or(|b| !b.is_ascii_alphanumeric()) { format!("_{s}") } else { String::new() }
                }
                _ => String::new(),
            };
            return Some((format!("{q}{suffix}"), ok));
        }
    }
    None
}

/// What the start of a GGUF file says about the model, read without downloading the weights.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufHead {
    pub arch: String,
    pub size_label: Option<String>,
    pub basename: Option<String>,
}

/// Reads `general.architecture`, `general.size_label` and `general.basename` from the first bytes
/// of a GGUF file. Stops at the first key that does not fit in `bytes`.
pub fn parse_gguf_head(bytes: &[u8]) -> Option<GgufHead> {
    struct Rd<'a> {
        b: &'a [u8],
        p: usize,
    }
    impl Rd<'_> {
        fn take(&mut self, n: usize) -> Option<&[u8]> {
            let end = self.p.checked_add(n)?;
            let s = self.b.get(self.p..end)?;
            self.p = end;
            Some(s)
        }
        fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn u64(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        fn string(&mut self) -> Option<String> {
            let n = usize::try_from(self.u64()?).ok()?;
            Some(String::from_utf8_lossy(self.take(n)?).into_owned())
        }
    }
    fn scalar_size(t: u32) -> Option<usize> {
        match t {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }
    let mut r = Rd { b: bytes, p: 0 };
    if r.take(4)? != b"GGUF" {
        return None;
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut head = GgufHead::default();
    for _ in 0..n_kv {
        let Some(key) = r.string() else { break };
        let Some(ty) = r.u32() else { break };
        let value = match ty {
            8 => r.string(),
            9 => {
                let (Some(at), Some(n)) = (r.u32(), r.u64()) else { break };
                let skipped = if at == 8 {
                    (0..n).try_for_each(|_| r.string().map(|_| ()))
                } else {
                    scalar_size(at).and_then(|sz| r.take(usize::try_from(n).ok()?.checked_mul(sz)?).map(|_| ()))
                };
                if skipped.is_none() {
                    break;
                }
                None
            }
            t => {
                if r.take(scalar_size(t)?).is_none() {
                    break;
                }
                None
            }
        };
        match key.as_str() {
            "general.architecture" => head.arch = value.unwrap_or_default(),
            "general.size_label" => head.size_label = value,
            "general.basename" => head.basename = value,
            _ => {}
        }
    }
    (!head.arch.is_empty()).then_some(head)
}

/// Why a file in a model repo is not a chat model itself: vision part, draft model, statistics.
pub fn addon_note(filename: &str) -> Option<&'static str> {
    let n = filename.to_ascii_lowercase();
    if n.contains("mmproj") {
        Some("vision add-on, not a chat model")
    } else if n.starts_with("mtp-") || n.starts_with("eagle3-") || n.starts_with("dflash-") {
        Some("draft model add-on, not a chat model")
    } else if n.contains("imatrix") {
        Some("quantization data, not a chat model")
    } else {
        None
    }
}

/// The file whose header tells the family of a whole repo: the middle one by size of the chat
/// models, so that an add-on with an unknown name (they are small) does not decide.
pub fn repo_head_file(files: &[HfGgufFile]) -> Option<&HfGgufFile> {
    let mut models: Vec<_> = files
        .iter()
        .filter(|f| addon_note(&f.filename).is_none())
        .filter(|f| !f.filename.contains("-of-0") || f.filename.contains("00001-of-"))
        .collect();
    models.sort_by_key(|f| f.size_bytes);
    models.get(models.len() / 2).copied()
}

/// Downloads only the first 64 KiB of a GGUF file and reads its header.
pub fn fetch_gguf_head(url: &str) -> io::Result<GgufHead> {
    const HEAD: usize = 64 * 1024;
    #[cfg(windows)]
    let bytes = winhttp_get_bytes_range(url, HEAD, Some(HEAD))?;
    #[cfg(not(windows))]
    let bytes = {
        use std::process::Command;
        let out = Command::new("curl")
            .args(["-fsSL", "--max-time", "25", "-r", &format!("0-{}", HEAD - 1), "--"])
            .arg(url)
            .output()
            .map_err(|e| io::Error::new(e.kind(), format!("Failed to invoke curl: {e}")))?;
        if !out.status.success() {
            return Err(io::Error::other(format!("curl failed ({:?}) for {url}", out.status.code())));
        }
        out.stdout
    };
    parse_gguf_head(&bytes).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"))
}

/// Parameter count in billions from a GGUF size label (`0.6B`, `630M`, `30B-A3B`, `8x7B`).
pub fn size_label_billions(label: &str) -> Option<f64> {
    let l = label.trim().to_ascii_uppercase();
    let (mult, rest) = match l.split_once('X') {
        Some((m, r)) => (m.parse::<f64>().ok()?, r.to_string()),
        None => (1.0, l.clone()),
    };
    let first = rest.split('-').next()?;
    let (num, unit) = first.split_at(first.find(|c: char| c.is_ascii_alphabetic())?);
    let v: f64 = num.parse().ok()?;
    let scale = match unit {
        "B" => 1.0,
        "M" => 1e-3,
        "K" => 1e-6,
        "T" => 1e3,
        _ => return None,
    };
    Some(mult * v * scale)
}

/// Searches HuggingFace for GGUF repos, most downloaded first: `(repo id, downloads)`.
pub fn search_hf_gguf_repos(query: &str) -> io::Result<Vec<(String, u64)>> {
    let q: String = query
        .trim()
        .chars()
        .filter_map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '.' | '-' | '_' => Some(c.to_string()),
            ' ' | '+' => Some("%20".to_string()),
            _ => None,
        })
        .collect();
    if q.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Empty search"));
    }
    let url = format!("https://huggingface.co/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit=100");
    let body = https_get_text(&url, 2 * 1024 * 1024)?;
    Ok(parse_hf_search_json(&body))
}

/// `(id, downloads)` of each top-level object in a HuggingFace `/api/models` JSON array.
pub fn parse_hf_search_json(body: &str) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let (mut depth, mut start, mut in_str, mut esc) = (0usize, 0usize, false, false);
    for (i, c) in body.char_indices() {
        if in_str {
            match c {
                _ if esc => esc = false,
                '\\' => esc = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let obj = &body[start..=i];
                    if let Some(id) = hf_json_str(obj, "id").or_else(|| hf_json_str(obj, "modelId")) {
                        out.push((id, hf_json_u64(obj, "downloads").unwrap_or(0)));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Queries HuggingFace Hub API (`https://huggingface.co/api/models/{owner}/{repo}/tree/main`)
/// and returns all valid `.gguf` files sorted by size ascending.
pub fn list_hf_repo_ggufs(repo_input: &str) -> io::Result<(String, Vec<HfGgufFile>)> {
    let repo_id = normalize_hf_repo_id(repo_input)?;
    let api_url = format!("https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true");
    let body = https_get_text(&api_url, 4 * 1024 * 1024)?;
    let files = parse_hf_tree_json(&repo_id, &body);
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No .gguf files found in HuggingFace repo '{repo_id}'"),
        ));
    }
    Ok((repo_id, files))
}

fn https_get_text(url: &str, max_bytes: usize) -> io::Result<String> {
    https_get_text_raw(url, max_bytes).map_err(|e| io::Error::new(e.kind(), explain_network_error(&e.to_string())))
}

fn https_get_text_raw(url: &str, max_bytes: usize) -> io::Result<String> {
    #[cfg(windows)]
    {
        let bytes = winhttp_get_bytes(url, max_bytes)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    #[cfg(not(windows))]
    {
        use std::process::Command;
        let out = Command::new("curl")
            .args(["-fsSL", "--max-time", "25", "--"])
            .arg(url)
            .output()
            .map_err(|e| io::Error::new(e.kind(), format!("Failed to invoke curl: {e}")))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(io::Error::other(format!(
                "HuggingFace API request failed ({}): {}",
                out.status.code().unwrap_or(-1),
                err.trim()
            )));
        }
        let slice = &out.stdout[..out.stdout.len().min(max_bytes)];
        Ok(String::from_utf8_lossy(slice).into_owned())
    }
}

/// Pulls a catalog short name or direct HTTPS GGUF URL into `dest_dir` with resume & SHA-256 check.
/// Plain `http://` URLs are rejected unless `pull_model_with_opts(..., true)` (`--insecure`) is used.
pub fn pull_model(spec: &str, dest_dir: &Path, skip_verify: bool) -> io::Result<PathBuf> {
    pull_model_with_progress(spec, dest_dir, skip_verify, false, None)
}

/// Pulls a catalog short name or direct HTTP(S) GGUF URL into `dest_dir` with resume & SHA-256 check.
pub fn pull_model_with_opts(
    spec: &str,
    dest_dir: &Path,
    skip_verify: bool,
    allow_insecure_http: bool,
) -> io::Result<PathBuf> {
    pull_model_with_progress(spec, dest_dir, skip_verify, allow_insecure_http, None)
}

/// Pulls a catalog short name or direct HTTP(S) GGUF URL into `dest_dir` with optional live atomic
/// progress reporting (used by the Desktop App UI).
pub fn pull_model_with_progress(
    spec: &str,
    dest_dir: &Path,
    skip_verify: bool,
    allow_insecure_http: bool,
    progress: Option<&PullProgress>,
) -> io::Result<PathBuf> {
    pull_model_inner(spec, dest_dir, skip_verify, allow_insecure_http, progress)
        .map_err(|e| io::Error::new(e.kind(), explain_network_error(&e.to_string())))
}

/// Adds a plain-language hint to common network failures (WinHTTP error codes on Windows, `curl` texts elsewhere).
pub fn explain_network_error(msg: &str) -> String {
    let hint = [
        ("err=12007", "the server name could not be resolved: no internet connection or DNS problem"),
        ("err=12029", "could not connect to the server: check the internet connection, VPN or firewall"),
        ("err=12030", "the connection was dropped: check the internet connection and try again"),
        ("err=12002", "the connection timed out: the network is slow or blocked"),
        ("err=12175", "secure (HTTPS) connection failed: check the PC's date and time"),
        ("err=12045", "the server's HTTPS certificate is not trusted: check the PC's date and time"),
        ("Could not resolve host", "the server name could not be resolved: no internet connection or DNS problem"),
        ("HTTP 401", "no such model page, or it is private"),
        ("error: 401", "no such model page, or it is private"),
        ("HTTP 403", "this model asks for a HuggingFace sign-in, which BeeBit does not do"),
        ("error: 403", "this model asks for a HuggingFace sign-in, which BeeBit does not do"),
        ("HTTP 404", "no such page or file: check the name"),
        ("error: 404", "no such page or file: check the name"),
        ("HTTP 429", "HuggingFace asks to wait: too many requests, try again in a few minutes"),
        ("error: 429", "HuggingFace asks to wait: too many requests, try again in a few minutes"),
        ("No space left", "the disk is full: free some space and try again"),
        ("os error 112", "the disk is full: free some space and try again"),
    ]
    .iter()
    .find(|(code, _)| msg.contains(code))
    .map(|(_, h)| *h);
    match hint {
        Some(h) => format!("{h}\n  (details: {msg})"),
        None => msg.to_string(),
    }
}

fn pull_model_inner(
    spec: &str,
    dest_dir: &Path,
    skip_verify: bool,
    allow_insecure_http: bool,
    progress: Option<&PullProgress>,
) -> io::Result<PathBuf> {
    let (url, filename, expected_size, expected_sha) = if let Some(entry) = lookup_catalog(spec) {
        (
            entry.url.to_string(),
            entry.filename.to_string(),
            Some(entry.size_bytes),
            Some(entry.sha256),
        )
    } else if spec.starts_with("https://") || spec.starts_with("http://") {
        if spec.starts_with("http://") && !allow_insecure_http {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Refusing unencrypted http:// URL without --insecure flag; use https:// instead.",
            ));
        }
        let no_query = spec.split('?').next().unwrap_or(spec);
        let no_frag = no_query.split('#').next().unwrap_or(no_query);
        let raw_name = no_frag.rsplit('/').next().unwrap_or("");
        let fname = sanitize_pull_filename(raw_name)?;
        (spec.to_string(), fname, None, None)
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Unknown model '{spec}'. Run `beebit pull --list` to see supported short names, or pass a direct https://...gguf URL."
            ),
        ));
    };

    if let (Some(p), Some(es)) = (progress, expected_size) {
        p.total_bytes.store(es, Ordering::Relaxed);
    }

    fs::create_dir_all(dest_dir)?;

    let dest_path = dest_dir.join(&filename);
    if dest_path.exists() {
        let size_ok = expected_size
            .map(|es| fs::metadata(&dest_path).map(|m| m.len() == es).unwrap_or(false))
            .unwrap_or(true);
        if size_ok {
            if skip_verify || expected_sha.is_none() {
                eprintln!("[BeeBit pull] Already present: {}", dest_path.display());
                if let Some(p) = progress {
                    let sz = fs::metadata(&dest_path).map(|m| m.len()).unwrap_or(0);
                    p.total_bytes.store(sz, Ordering::Relaxed);
                    p.downloaded_bytes.store(sz, Ordering::Relaxed);
                    p.set_phase("ready");
                }
                return Ok(dest_path);
            }
            if let Some(exp) = expected_sha {
                eprintln!("[BeeBit pull] Verifying existing {} ...", dest_path.display());
                if let Some(p) = progress {
                    p.set_phase("verifying");
                }
                let got = sha256_file(&dest_path)?;
                if got.eq_ignore_ascii_case(exp) {
                    eprintln!("[BeeBit pull] Already up to date (SHA-256 verified): {}", dest_path.display());
                    if let Some(p) = progress {
                        let sz = fs::metadata(&dest_path).map(|m| m.len()).unwrap_or(0);
                        p.total_bytes.store(sz, Ordering::Relaxed);
                        p.downloaded_bytes.store(sz, Ordering::Relaxed);
                        p.set_phase("ready");
                    }
                    return Ok(dest_path);
                }
                eprintln!("[BeeBit pull] Existing file checksum mismatch; re-downloading.");
            }
        }
    }

    let part_path = dest_dir.join(format!("{filename}.part"));
    if let Some(p) = progress {
        p.set_phase("downloading");
    }
    download_with_resume_progress(&url, &part_path, expected_size, progress)?;

    if !skip_verify {
        if let Some(exp) = expected_sha {
            eprintln!("[BeeBit pull] Verifying SHA-256 ...");
            if let Some(p) = progress {
                p.set_phase("verifying");
            }
            let got = sha256_file(&part_path)?;
            if !got.eq_ignore_ascii_case(exp) {
                let _ = fs::remove_file(&part_path);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "SHA-256 mismatch for {filename}: expected {exp}, got {got} (removed partial file)"
                    ),
                ));
            }
            eprintln!("[BeeBit pull] SHA-256 OK ({got})");
        }
    }

    if dest_path.exists() {
        let _ = fs::remove_file(&dest_path);
    }
    fs::rename(&part_path, &dest_path)?;
    if let Some(p) = progress {
        let sz = fs::metadata(&dest_path).map(|m| m.len()).unwrap_or(0);
        if p.total_bytes.load(Ordering::Relaxed) == 0 {
            p.total_bytes.store(sz, Ordering::Relaxed);
        }
        p.downloaded_bytes.store(sz, Ordering::Relaxed);
        p.set_phase("ready");
    }
    eprintln!("[BeeBit pull] Saved to {}", dest_path.display());
    Ok(dest_path)
}

/// Downloads `url` into `part_path`, resuming from existing bytes on disk when the server
/// honors HTTP `Range`.
pub fn download_with_resume(
    url: &str,
    part_path: &Path,
    expected_total: Option<u64>,
) -> io::Result<()> {
    download_with_resume_progress(url, part_path, expected_total, None)
}

fn download_with_resume_progress(
    url: &str,
    part_path: &Path,
    expected_total: Option<u64>,
    progress: Option<&PullProgress>,
) -> io::Result<()> {
    #[cfg(windows)]
    {
        winhttp_download(url, part_path, expected_total, progress)
    }
    #[cfg(not(windows))]
    {
        curl_download(url, part_path, expected_total, progress)
    }
}

#[cfg(not(windows))]
fn curl_download(
    url: &str,
    part_path: &Path,
    expected_total: Option<u64>,
    progress: Option<&PullProgress>,
) -> io::Result<()> {
    use std::process::{Command, Stdio};
    if let (Some(p), Some(tot)) = (progress, expected_total) {
        p.total_bytes.store(tot, Ordering::Relaxed);
    }
    let mut cmd = Command::new("curl");
    cmd.args(["-fSL", "-C", "-", "-o"]).arg(part_path);
    if progress.is_some() {
        cmd.arg("-sS")
            .arg("--")
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("Failed to invoke system `curl` ({e}). Install curl or download {url} manually."),
            )
        })?;
        loop {
            if let Ok(meta) = fs::metadata(part_path) {
                if let Some(p) = progress {
                    p.downloaded_bytes.store(meta.len(), Ordering::Relaxed);
                }
            }
            if let Some(status) = child.try_wait()? {
                if !status.success() {
                    return Err(io::Error::other(format!(
                        "curl failed with exit code {:?} while downloading {url}",
                        status.code()
                    )));
                }
                if let Ok(meta) = fs::metadata(part_path) {
                    if let Some(p) = progress {
                        p.downloaded_bytes.store(meta.len(), Ordering::Relaxed);
                    }
                }
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
    let status = cmd
        .arg("--progress-bar")
        .arg("--")
        .arg(url)
        .status()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("Failed to invoke system `curl` ({e}). Install curl or download {url} manually."),
            )
        })?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "curl failed with exit code {:?} while downloading {url}",
            status.code()
        )));
    }
    Ok(())
}

// ============================================================================
// WINDOWS ZERO-DEPENDENCY HTTPS DOWNLOADER (DYNAMIC `winhttp.dll`)
// ============================================================================

#[cfg(windows)]
fn parse_http_url(url: &str) -> io::Result<(bool, String, u16, String)> {
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Unsupported URL scheme: {url}"),
        ));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = if let Some(colon) = authority.rfind(':') {
        let p: u16 = authority[colon + 1..].parse().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid port in URL: {url}"),
            )
        })?;
        (&authority[..colon], p)
    } else {
        (authority, if is_https { 443 } else { 80 })
    };
    if host.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Empty host in URL: {url}"),
        ));
    }
    Ok((is_https, host.to_string(), port, path.to_string()))
}

#[cfg(windows)]
fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn winhttp_get_bytes(url: &str, max_bytes: usize) -> io::Result<Vec<u8>> {
    winhttp_get_bytes_range(url, max_bytes, None)
}

/// GET into memory; `range` asks for `bytes=0-(range-1)` (a file's head) and also accepts 206.
#[cfg(windows)]
fn winhttp_get_bytes_range(url: &str, max_bytes: usize, range: Option<usize>) -> io::Result<Vec<u8>> {
    use std::ffi::{c_void, CString};
    use std::ptr;

    type HModule = *mut c_void;
    type HInternet = *mut c_void;
    type Dword = u32;
    type Bool = i32;

    extern "system" {
        fn LoadLibraryA(name: *const i8) -> HModule;
        fn GetProcAddress(module: HModule, name: *const i8) -> *mut c_void;
        fn FreeLibrary(module: HModule) -> Bool;
        fn GetLastError() -> Dword;
    }

    type FnWinHttpOpen = unsafe extern "system" fn(*const u16, Dword, *const u16, *const u16, Dword) -> HInternet;
    type FnWinHttpConnect = unsafe extern "system" fn(HInternet, *const u16, u16, Dword) -> HInternet;
    type FnWinHttpOpenRequest = unsafe extern "system" fn(
        HInternet, *const u16, *const u16, *const u16, *const u16, *const *const u16, Dword,
    ) -> HInternet;
    type FnWinHttpSetOption = unsafe extern "system" fn(HInternet, Dword, *const c_void, Dword) -> Bool;
    type FnWinHttpSendRequest = unsafe extern "system" fn(
        HInternet, *const u16, Dword, *const c_void, Dword, Dword, usize,
    ) -> Bool;
    type FnWinHttpReceiveResponse = unsafe extern "system" fn(HInternet, *mut c_void) -> Bool;
    type FnWinHttpQueryHeaders = unsafe extern "system" fn(
        HInternet, Dword, *const u16, *mut c_void, *mut Dword, *mut Dword,
    ) -> Bool;
    type FnWinHttpReadData = unsafe extern "system" fn(HInternet, *mut c_void, Dword, *mut Dword) -> Bool;
    type FnWinHttpCloseHandle = unsafe extern "system" fn(HInternet) -> Bool;

    const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: Dword = 4;
    const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: Dword = 0;
    const WINHTTP_FLAG_SECURE: Dword = 0x0080_0000;
    const WINHTTP_OPTION_REDIRECT_POLICY: Dword = 88;
    const WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS: Dword = 2;
    const WINHTTP_QUERY_STATUS_CODE: Dword = 19;
    const WINHTTP_QUERY_FLAG_NUMBER: Dword = 0x2000_0000;

    let (is_https, host, port, path) = parse_http_url(url)?;
    unsafe {
        let dll_name = CString::new("winhttp.dll").unwrap();
        let hmod = LoadLibraryA(dll_name.as_ptr());
        if hmod.is_null() {
            return Err(io::Error::other(format!("Failed to load winhttp.dll (err={})", GetLastError())));
        }
        macro_rules! load_sym {
            ($sym:literal, $ty:ty) => {{
                let cname = CString::new($sym).unwrap();
                let ptr = GetProcAddress(hmod, cname.as_ptr());
                if ptr.is_null() {
                    FreeLibrary(hmod);
                    return Err(io::Error::other(format!("Missing WinHTTP symbol {}", $sym)));
                }
                std::mem::transmute::<*mut c_void, $ty>(ptr)
            }};
        }
        let winhttp_open = load_sym!("WinHttpOpen", FnWinHttpOpen);
        let winhttp_connect = load_sym!("WinHttpConnect", FnWinHttpConnect);
        let winhttp_open_req = load_sym!("WinHttpOpenRequest", FnWinHttpOpenRequest);
        let winhttp_set_opt = load_sym!("WinHttpSetOption", FnWinHttpSetOption);
        let winhttp_send = load_sym!("WinHttpSendRequest", FnWinHttpSendRequest);
        let winhttp_recv = load_sym!("WinHttpReceiveResponse", FnWinHttpReceiveResponse);
        let winhttp_query_hdr = load_sym!("WinHttpQueryHeaders", FnWinHttpQueryHeaders);
        let winhttp_read = load_sym!("WinHttpReadData", FnWinHttpReadData);
        let winhttp_close = load_sym!("WinHttpCloseHandle", FnWinHttpCloseHandle);

        let ua = to_wide("BeeBit/0.9");
        let mut session = winhttp_open(ua.as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, ptr::null(), ptr::null(), 0);
        if session.is_null() {
            session = winhttp_open(ua.as_ptr(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, ptr::null(), ptr::null(), 0);
        }
        if session.is_null() {
            let err = GetLastError();
            FreeLibrary(hmod);
            return Err(io::Error::other(format!("WinHttpOpen failed (err={err})")));
        }
        let host_w = to_wide(&host);
        let conn = winhttp_connect(session, host_w.as_ptr(), port, 0);
        if conn.is_null() {
            let err = GetLastError();
            winhttp_close(session);
            FreeLibrary(hmod);
            return Err(io::Error::other(format!("WinHttpConnect failed (err={err})")));
        }
        let verb_w = to_wide("GET");
        let path_w = to_wide(&path);
        let flags = if is_https { WINHTTP_FLAG_SECURE } else { 0 };
        let req = winhttp_open_req(conn, verb_w.as_ptr(), path_w.as_ptr(), ptr::null(), ptr::null(), ptr::null(), flags);
        if req.is_null() {
            let err = GetLastError();
            winhttp_close(conn);
            winhttp_close(session);
            FreeLibrary(hmod);
            return Err(io::Error::other(format!("WinHttpOpenRequest failed (err={err})")));
        }
        let cleanup = |req: HInternet, conn: HInternet, session: HInternet, hmod: HModule| {
            winhttp_close(req);
            winhttp_close(conn);
            winhttp_close(session);
            FreeLibrary(hmod);
        };
        let policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
        let _ = winhttp_set_opt(req, WINHTTP_OPTION_REDIRECT_POLICY, &policy as *const Dword as *const c_void, 4);
        let range_hdr = range.map(|n| to_wide(&format!("Range: bytes=0-{}\r\n", n.saturating_sub(1))));
        let (hdr_ptr, hdr_len) = match &range_hdr {
            Some(h) => (h.as_ptr(), u32::MAX),
            None => (ptr::null(), 0),
        };
        if winhttp_send(req, hdr_ptr, hdr_len, ptr::null(), 0, 0, 0) == 0
            || winhttp_recv(req, ptr::null_mut()) == 0
        {
            let err = GetLastError();
            cleanup(req, conn, session, hmod);
            return Err(io::Error::other(format!("WinHTTP request failed for {url} (err={err})")));
        }
        let mut status_code: Dword = 0;
        let mut status_sz = std::mem::size_of::<Dword>() as Dword;
        let _ = winhttp_query_hdr(
            req,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            ptr::null(),
            &mut status_code as *mut Dword as *mut c_void,
            &mut status_sz,
            ptr::null_mut(),
        );
        if status_code != 200 && !(range.is_some() && status_code == 206) {
            cleanup(req, conn, session, hmod);
            return Err(io::Error::other(format!("HTTP {status_code} from {url}")));
        }
        let mut out = Vec::with_capacity(64 * 1024);
        let mut buf = vec![0u8; 32 * 1024];
        loop {
            let mut got: Dword = 0;
            if winhttp_read(req, buf.as_mut_ptr() as *mut c_void, buf.len() as Dword, &mut got) == 0 {
                let err = GetLastError();
                cleanup(req, conn, session, hmod);
                return Err(io::Error::other(format!("WinHttpReadData failed (err={err})")));
            }
            if got == 0 {
                break;
            }
            let take = (got as usize).min(max_bytes.saturating_sub(out.len()));
            out.extend_from_slice(&buf[..take]);
            if out.len() >= max_bytes {
                break;
            }
        }
        cleanup(req, conn, session, hmod);
        Ok(out)
    }
}

#[cfg(windows)]
fn winhttp_download(
    url: &str,
    part_path: &Path,
    expected_total: Option<u64>,
    progress: Option<&PullProgress>,
) -> io::Result<()> {
    use std::ffi::{c_void, CString};
    use std::ptr;

    type HModule = *mut c_void;
    type HInternet = *mut c_void;
    type Dword = u32;
    type Bool = i32;

    extern "system" {
        fn LoadLibraryA(name: *const i8) -> HModule;
        fn GetProcAddress(module: HModule, name: *const i8) -> *mut c_void;
        fn FreeLibrary(module: HModule) -> Bool;
        fn GetLastError() -> Dword;
    }

    type FnWinHttpOpen = unsafe extern "system" fn(
        *const u16,
        Dword,
        *const u16,
        *const u16,
        Dword,
    ) -> HInternet;
    type FnWinHttpConnect =
        unsafe extern "system" fn(HInternet, *const u16, u16, Dword) -> HInternet;
    type FnWinHttpOpenRequest = unsafe extern "system" fn(
        HInternet,
        *const u16,
        *const u16,
        *const u16,
        *const u16,
        *const *const u16,
        Dword,
    ) -> HInternet;
    type FnWinHttpSetOption =
        unsafe extern "system" fn(HInternet, Dword, *const c_void, Dword) -> Bool;
    type FnWinHttpAddRequestHeaders =
        unsafe extern "system" fn(HInternet, *const u16, Dword, Dword) -> Bool;
    type FnWinHttpSendRequest = unsafe extern "system" fn(
        HInternet,
        *const u16,
        Dword,
        *const c_void,
        Dword,
        Dword,
        usize,
    ) -> Bool;
    type FnWinHttpReceiveResponse = unsafe extern "system" fn(HInternet, *mut c_void) -> Bool;
    type FnWinHttpQueryHeaders = unsafe extern "system" fn(
        HInternet,
        Dword,
        *const u16,
        *mut c_void,
        *mut Dword,
        *mut Dword,
    ) -> Bool;
    type FnWinHttpReadData =
        unsafe extern "system" fn(HInternet, *mut c_void, Dword, *mut Dword) -> Bool;
    type FnWinHttpCloseHandle = unsafe extern "system" fn(HInternet) -> Bool;

    const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: Dword = 4;
    const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: Dword = 0;
    const WINHTTP_FLAG_SECURE: Dword = 0x0080_0000;
    const WINHTTP_OPTION_REDIRECT_POLICY: Dword = 88;
    const WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS: Dword = 2;
    const WINHTTP_ADDREQ_FLAG_ADD: Dword = 0x2000_0000;
    const WINHTTP_QUERY_STATUS_CODE: Dword = 19;
    const WINHTTP_QUERY_CONTENT_LENGTH: Dword = 5;
    const WINHTTP_QUERY_FLAG_NUMBER: Dword = 0x2000_0000;

    let (is_https, host, port, path) = parse_http_url(url)?;
    let existing_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);

    unsafe {
        let dll_name = CString::new("winhttp.dll").unwrap();
        let hmod = LoadLibraryA(dll_name.as_ptr());
        if hmod.is_null() {
            return Err(io::Error::other(format!(
                "Failed to load winhttp.dll (err={})",
                GetLastError()
            )));
        }

        macro_rules! load_sym {
            ($sym:literal, $ty:ty) => {{
                let cname = CString::new($sym).unwrap();
                let ptr = GetProcAddress(hmod, cname.as_ptr());
                if ptr.is_null() {
                    FreeLibrary(hmod);
                    return Err(io::Error::other(format!("Missing WinHTTP symbol {}", $sym)));
                }
                std::mem::transmute::<*mut c_void, $ty>(ptr)
            }};
        }

        let winhttp_open = load_sym!("WinHttpOpen", FnWinHttpOpen);
        let winhttp_connect = load_sym!("WinHttpConnect", FnWinHttpConnect);
        let winhttp_open_req = load_sym!("WinHttpOpenRequest", FnWinHttpOpenRequest);
        let winhttp_set_opt = load_sym!("WinHttpSetOption", FnWinHttpSetOption);
        let winhttp_add_hdr = load_sym!("WinHttpAddRequestHeaders", FnWinHttpAddRequestHeaders);
        let winhttp_send = load_sym!("WinHttpSendRequest", FnWinHttpSendRequest);
        let winhttp_recv = load_sym!("WinHttpReceiveResponse", FnWinHttpReceiveResponse);
        let winhttp_query_hdr = load_sym!("WinHttpQueryHeaders", FnWinHttpQueryHeaders);
        let winhttp_read = load_sym!("WinHttpReadData", FnWinHttpReadData);
        let winhttp_close = load_sym!("WinHttpCloseHandle", FnWinHttpCloseHandle);

        let ua = to_wide("BeeBit/0.9");
        let mut session = winhttp_open(
            ua.as_ptr(),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            ptr::null(),
            ptr::null(),
            0,
        );
        if session.is_null() {
            session = winhttp_open(
                ua.as_ptr(),
                WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            );
        }
        if session.is_null() {
            let err = GetLastError();
            FreeLibrary(hmod);
            return Err(io::Error::other(format!("WinHttpOpen failed (err={err})")));
        }

        let host_w = to_wide(&host);
        let conn = winhttp_connect(session, host_w.as_ptr(), port, 0);
        if conn.is_null() {
            let err = GetLastError();
            winhttp_close(session);
            FreeLibrary(hmod);
            return Err(io::Error::other(format!(
                "WinHttpConnect({host}:{port}) failed (err={err})"
            )));
        }

        let verb_w = to_wide("GET");
        let path_w = to_wide(&path);
        let flags = if is_https { WINHTTP_FLAG_SECURE } else { 0 };
        let req = winhttp_open_req(
            conn,
            verb_w.as_ptr(),
            path_w.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            flags,
        );
        if req.is_null() {
            let err = GetLastError();
            winhttp_close(conn);
            winhttp_close(session);
            FreeLibrary(hmod);
            return Err(io::Error::other(format!(
                "WinHttpOpenRequest failed (err={err})"
            )));
        }

        let cleanup = |req: HInternet, conn: HInternet, session: HInternet, hmod: HModule| {
            winhttp_close(req);
            winhttp_close(conn);
            winhttp_close(session);
            FreeLibrary(hmod);
        };

        // Follow HuggingFace 302 redirects to CDN hosts cleanly
        let policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
        let _ = winhttp_set_opt(
            req,
            WINHTTP_OPTION_REDIRECT_POLICY,
            &policy as *const Dword as *const c_void,
            std::mem::size_of::<Dword>() as Dword,
        );

        if existing_len > 0 {
            let range_hdr = to_wide(&format!("Range: bytes={existing_len}-\r\n"));
            let _ = winhttp_add_hdr(
                req,
                range_hdr.as_ptr(),
                (range_hdr.len() - 1) as Dword,
                WINHTTP_ADDREQ_FLAG_ADD,
            );
        }

        if winhttp_send(req, ptr::null(), 0, ptr::null(), 0, 0, 0) == 0 {
            let err = GetLastError();
            cleanup(req, conn, session, hmod);
            return Err(io::Error::other(format!(
                "WinHttpSendRequest failed for {url} (err={err})"
            )));
        }
        if winhttp_recv(req, ptr::null_mut()) == 0 {
            let err = GetLastError();
            cleanup(req, conn, session, hmod);
            return Err(io::Error::other(format!(
                "WinHttpReceiveResponse failed for {url} (err={err})"
            )));
        }

        let mut status_code: Dword = 0;
        let mut status_sz = std::mem::size_of::<Dword>() as Dword;
        if winhttp_query_hdr(
            req,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            ptr::null(),
            &mut status_code as *mut Dword as *mut c_void,
            &mut status_sz,
            ptr::null_mut(),
        ) == 0
        {
            let err = GetLastError();
            cleanup(req, conn, session, hmod);
            return Err(io::Error::other(format!(
                "WinHttpQueryHeaders(status) failed (err={err})"
            )));
        }

        // HTTP 416 Range Not Satisfiable when partial file already equals full length
        if status_code == 416 && expected_total.is_some_and(|t| existing_len == t) {
            cleanup(req, conn, session, hmod);
            return Ok(());
        }
        if status_code != 200 && status_code != 206 {
            cleanup(req, conn, session, hmod);
            return Err(io::Error::other(format!(
                "HTTP {status_code} while downloading {url}"
            )));
        }

        let mut clen_buf = [0u16; 64];
        let mut clen_bytes = (clen_buf.len() * 2) as Dword;
        let content_len = if winhttp_query_hdr(
            req,
            WINHTTP_QUERY_CONTENT_LENGTH,
            ptr::null(),
            clen_buf.as_mut_ptr() as *mut c_void,
            &mut clen_bytes,
            ptr::null_mut(),
        ) != 0
        {
            let n_u16 = (clen_bytes as usize) / 2;
            String::from_utf16_lossy(&clen_buf[..n_u16])
                .trim_matches('\0')
                .trim()
                .parse::<u64>()
                .ok()
        } else {
            None
        };

        let resuming = status_code == 206 && existing_len > 0;
        let start_offset = if resuming { existing_len } else { 0 };
        let total_bytes = expected_total.or_else(|| content_len.map(|c| c + start_offset));
        if let Some(p) = progress {
            if let Some(tot) = total_bytes {
                p.total_bytes.store(tot, Ordering::Relaxed);
            }
            p.downloaded_bytes.store(start_offset, Ordering::Relaxed);
        }

        let mut file = if resuming {
            eprintln!(
                "[BeeBit pull] Resuming download from {:.1} MiB ...",
                start_offset as f64 / (1024.0 * 1024.0)
            );
            OpenOptions::new().create(true).append(true).open(part_path)?
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(part_path)?
        };

        let mut buf = vec![0u8; 256 * 1024];
        let mut downloaded = start_offset;
        let t0 = Instant::now();
        let mut last_print = Instant::now();

        loop {
            let mut got: Dword = 0;
            if winhttp_read(
                req,
                buf.as_mut_ptr() as *mut c_void,
                buf.len() as Dword,
                &mut got,
            ) == 0
            {
                let err = GetLastError();
                cleanup(req, conn, session, hmod);
                return Err(io::Error::other(format!(
                    "WinHttpReadData interrupted at {downloaded} bytes (err={err}); re-run to resume"
                )));
            }
            if got == 0 {
                break;
            }
            file.write_all(&buf[..got as usize])?;
            downloaded += got as u64;
            if let Some(p) = progress {
                p.downloaded_bytes.store(downloaded, Ordering::Relaxed);
            }

            if last_print.elapsed().as_millis() >= 250 {
                let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
                let rate = ((downloaded - start_offset) as f64 / (1024.0 * 1024.0)) / elapsed;
                if let Some(tot) = total_bytes {
                    let pct = (downloaded as f64 / tot.max(1) as f64) * 100.0;
                    eprint!(
                        "\r[BeeBit pull] {:5.1}% ({:.1} / {:.1} MiB, {:.1} MiB/s)   ",
                        pct,
                        downloaded as f64 / (1024.0 * 1024.0),
                        tot as f64 / (1024.0 * 1024.0),
                        rate
                    );
                } else {
                    eprint!(
                        "\r[BeeBit pull] {:.1} MiB ({:.1} MiB/s)   ",
                        downloaded as f64 / (1024.0 * 1024.0),
                        rate
                    );
                }
                let _ = io::stderr().flush();
                last_print = Instant::now();
            }
        }
        file.flush()?;
        eprintln!(
            "\r[BeeBit pull] Downloaded {:.1} MiB in {:.1} s                    ",
            downloaded as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        cleanup(req, conn, session, hmod);
        Ok(())
    }
}

// ============================================================================
// PURE-RUST FIPS 180-4 SHA-256
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let blk = self.buf;
            self.compress(&blk);
            self.buf.fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);

        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}
