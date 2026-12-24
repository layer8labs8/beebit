//! BeeBit (`beebit.exe`): Portable Pure-Rust CPU & OpenCL GPU AI Engine, Ollama/OpenAI Server & Web UI.
//!
//! Subcommands:
//! - `beebit pull        <name|url> [--list] [--dir <path>] [--skip-verify]`
//! - `beebit serve       [model] [-m <model.gguf>] [--gpu-layers auto|all|0|N] [--port 11434] [-t 6]`
//! - `beebit run         [model] [-m <model.gguf>] [-p "<prompt>" | -f <file>] [--temp 0.0] [--top-k 40] [--top-p 0.95] [--seed N] [-n 128] [--chat]`
//! - `beebit interactive [model] [-m <model.gguf>] [--temp 0.7] [-n 192] [-t 6]`
//! - `beebit gui         [model] [-m <model.gguf>] [-n 96]  [-t 6] [--mode turbo-dense]`
//! - `beebit bench       [model] [-m <model.gguf>] [-p 64] [-n 128] [-t 6] [-r 3] [--pg] [--mode ...]`
//! - `beebit ppl         [model] [-m <model.gguf>] -f <text file> [-c 512] [--chunks N] [--mode ...]`
//! - `beebit gpu`
//! - `beebit info        [model] [-m <model.gguf>]`

use beebit::fast_head::LmHeadStrategy;
use beebit::gguf::GgufFile;
use beebit::gpu::{list_gpu_devices, GpuLayersMode};
use beebit::latency::Spread;
use beebit::mcp::{run_mcp_stdio, McpConfig};
use beebit::pull::{
    default_models_dir, discover_local_models, list_hf_repo_ggufs, lookup_catalog, print_catalog,
    pull_model_with_opts, resolve_model_spec,
};
use beebit::engine::{Engine, EngineMode, AUTO_CONTEXT};
use beebit::radix_kv::RadixKvCache;
use beebit::sampler::{Sampler, SamplingParams};
use beebit::server::{
    run_server_with_listener, DynamicModelConfig, ServerSecurity, ServerState,
};
use beebit::speculative::{can_speculate, check_draft_model, step_speculative, DraftModelRunner, SpeculativeStats};
use beebit::threadpool::{SubCorePool, ThermalProfile};
use beebit::tokenizer::{BpeTokenizer, Utf8Stream};
use beebit::tui::{run_tui, TuiConfig};
use std::env;
use std::fmt::Display;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::str::FromStr;
use std::time::{Duration, Instant};

/// Set when `beebit.exe` was started by double-clicking it in Explorer (its console window
/// closes as soon as the process exits, so errors must wait for a key press).
static DOUBLE_CLICKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn is_double_clicked() -> bool {
    DOUBLE_CLICKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// True when this process owns its console alone, i.e. it was launched from Explorer and not
/// from an existing PowerShell / cmd window.
#[cfg(windows)]
fn launched_from_explorer() -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
    }
    let mut pids = [0u32; 4];
    // SAFETY: the buffer is valid for `pids.len()` u32 entries.
    let n = unsafe { GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) };
    n == 1
}

#[cfg(not(windows))]
fn launched_from_explorer() -> bool {
    false
}

fn wait_for_enter() {
    eprint!("\nPress Enter to close this window...");
    let _ = io::stderr().flush();
    let mut line = String::new();
    let _ = io::stdin().read_line(&mut line);
}

fn die(msg: &str) -> ! {
    eprintln!("Error: {msg}");
    if is_double_clicked() {
        wait_for_enter();
    }
    std::process::exit(1);
}

/// Double-click start: no arguments, own console window. Starts the local server and opens
/// the web app, offering to download a small model on first run.
fn cmd_double_click() {
    DOUBLE_CLICKED.store(true, std::sync::atomic::Ordering::Relaxed);
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        wait_for_enter();
    }));

    eprintln!("BeeBit {} - offline AI engine", env!("CARGO_PKG_VERSION"));
    eprintln!("Keep this window open while you use BeeBit. Close it to stop BeeBit.\n");

    if offer_starter_model(None) {
        cmd_app(&[]);
    } else {
        wait_for_enter();
    }
}

/// Set by commands that may ask the user to download a first model (`app`, `tui`).
static OFFER_DOWNLOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// First run with no local model: asks to download the small starter model (when someone can
/// answer) and returns true once a model is available. On "no" it creates the models folder and
/// opens it, so the user can drop their own `.gguf` file in.
fn offer_starter_model(models_dir: Option<&Path>) -> bool {
    if !discover_local_models(models_dir).is_empty() {
        return true;
    }
    let dir = models_dir.map(Path::to_path_buf).unwrap_or_else(default_models_dir);
    let spec = env::var("BEEBIT_STARTER_MODEL").unwrap_or_else(|_| "qwen3-0.6b".to_string());
    let size_mib = lookup_catalog(&spec).map(|c| c.size_bytes / (1024 * 1024)).unwrap_or(365);
    if !(is_double_clicked() || io::stdin().is_terminal()) {
        return false; // nobody to ask; the caller prints how to get a model
    }
    eprintln!("No AI model found yet (models folder: {}).", dir.display());
    eprint!("Download the small starter model {spec} ({size_mib} MiB) now? [Y/n] ");
    let _ = io::stderr().flush();
    let mut answer = String::new();
    let _ = io::stdin().read_line(&mut answer);
    let answer = answer.trim().to_ascii_lowercase();
    if !(answer.is_empty() || answer == "y" || answer == "yes" || answer == "h" || answer == "he") {
        let _ = std::fs::create_dir_all(&dir);
        eprintln!(
            "\nOK. Put a .gguf model file into this folder and start BeeBit again:\n  {}",
            dir.display()
        );
        open_folder(&dir);
        return false;
    }
    let allow_http = env::var("BEEBIT_STARTER_INSECURE").as_deref() == Ok("1");
    match pull_model_with_opts(&spec, &dir, false, allow_http) {
        Ok(_) => {
            eprintln!();
            true
        }
        Err(e) => {
            eprintln!("\nDownload failed: {e}");
            eprintln!("Check the internet connection and try again (BeeBit itself works offline after this).");
            false
        }
    }
}

/// Opens a folder in the system file manager (best effort, interactive sessions only).
fn open_folder(dir: &Path) {
    if env::var("BEEBIT_NO_BROWSER").is_ok() {
        return;
    }
    let opener = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let _ = std::process::Command::new(opener).arg(dir).spawn();
}

/// Opens a model file, explaining the usual problems in plain words.
fn open_gguf_or_die(path: &str) -> GgufFile {
    match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            let msg = e.to_string();
            let why = if msg.contains("magic") {
                "this file is not a GGUF model (BeeBit runs .gguf files, e.g. from Hugging Face)"
            } else if msg.contains("Truncated") || msg.contains("fill whole buffer") || msg.contains("unexpected end") || msg.contains("UnexpectedEof") {
                "the file is incomplete or damaged (an interrupted download?). Delete it and download it again"
            } else if msg.contains("os error 2") || msg.contains("os error 3") {
                "the file does not exist"
            } else if msg.contains("os error 5") || msg.contains("os error 32") {
                "the file cannot be read (no permission, or it is still being copied/downloaded)"
            } else {
                "the model file could not be read"
            };
            die(&format!("cannot open model {path}: {why}\n  (details: {msg})"))
        }
    }
}

fn or_die<T, E: Display>(res: Result<T, E>, ctx: &str) -> T {
    match res {
        Ok(v) => v,
        Err(e) => die(&format!("{ctx}: {e}")),
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    match args.get(*i) {
        Some(v) => v.as_str(),
        None => die(&format!("missing value for {flag}")),
    }
}

fn parse_arg<T: FromStr>(args: &[String], i: &mut usize, flag: &str) -> T {
    let raw = next_arg(args, i, flag);
    match raw.parse::<T>() {
        Ok(v) => v,
        Err(_) => die(&format!("invalid value '{raw}' for {flag}")),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2
        && (launched_from_explorer() || env::var("BEEBIT_SIMULATE_DOUBLE_CLICK").as_deref() == Ok("1"))
    {
        cmd_double_click();
        return;
    }
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_usage();
        return;
    }
    if args[1] == "--version" || args[1] == "-V" {
        println!("beebit {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    let subcmd = args[1].as_str();
    // `beebit serve --help` must not start a server (`pull` prints its own list).
    if args.get(2).is_some_and(|a| a == "--help" || a == "-h") && !matches!(subcmd, "pull" | "download") {
        print_usage();
        return;
    }
    match subcmd {
        "pull" | "download" => cmd_pull(&args[2..]),
        "gpu" | "gpus" => cmd_gpu(),
        "info" => cmd_info(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "serve" | "server" => cmd_serve(&args[2..]),
        "app" | "desktop" | "studio" => cmd_app(&args[2..]),
        "tui" => cmd_tui(&args[2..]),
        "mcp" => cmd_mcp(&args[2..]),
        "interactive" | "chat" | "i" => cmd_interactive(&args[2..]),
        "gui" => cmd_gui(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "ppl" | "perplexity" => cmd_ppl(&args[2..]),
        "tokenize" => cmd_tokenize(&args[2..]),
        _ if subcmd.starts_with('-') => cmd_run(&args[1..]),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    }
}

fn cmd_pull(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "--list" || a == "-l" || a == "--help" || a == "-h") {
        print_catalog();
        return;
    }
    let mut spec = String::new();
    let mut dest_dir = default_models_dir();
    let mut skip_verify = false;
    let mut insecure_http = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" | "-d" => {
                dest_dir = PathBuf::from(next_arg(args, &mut i, "--dir"));
            }
            "--skip-verify" => {
                skip_verify = true;
            }
            "--insecure" => {
                insecure_http = true;
            }
            other if !other.starts_with('-') && spec.is_empty() => {
                spec = other.to_string();
            }
            other => {
                eprintln!("Warning: ignoring unrecognized pull flag '{other}'");
            }
        }
        i += 1;
    }
    if spec.is_empty() {
        print_catalog();
        return;
    }
    // Support HuggingFace repo IDs like `beebit pull Qwen/Qwen3-0.6B-GGUF` (lists available GGUFs)
    if !spec.starts_with("http://")
        && !spec.starts_with("https://")
        && spec.contains('/')
        && lookup_catalog(&spec).is_none()
    {
        let (repo_id, files) = or_die(list_hf_repo_ggufs(&spec), "HuggingFace repo lookup failed");
        println!("GGUF files in HuggingFace repo `{repo_id}`:");
        for f in &files {
            println!(
                "  {:>7.1} MiB  {}\n             beebit pull {}",
                f.size_bytes as f64 / (1024.0 * 1024.0),
                f.filename,
                f.url
            );
        }
        return;
    }
    let saved = or_die(
        pull_model_with_opts(&spec, &dest_dir, skip_verify, insecure_http),
        "Pull failed",
    );
    println!("Ready: {}", saved.display());
}

fn default_kv_cache_dir() -> PathBuf {
    if let Ok(env_dir) = env::var("BEEBIT_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir).join(".beekv");
        }
    }
    #[cfg(windows)]
    {
        if std::path::Path::new(r"D:\models").exists() {
            return PathBuf::from(r"D:\models\.beekv");
        }
    }
    PathBuf::from("models/.beekv")
}

fn cmd_gpu() {
    let devs = list_gpu_devices();
    println!("=== BeeBit Universal OpenCL GPU Discovery ===");
    if devs.is_empty() {
        println!("No OpenCL GPU devices detected (will use AVX2 CPU engine).");
        return;
    }
    for d in &devs {
        println!(
            "  [{}] {} ({}) | VRAM: {:.0} MiB (safe budget: {:.0} MiB, max alloc: {:.0} MiB) | CUs: {} | MaxWG: {} | {}",
            d.index,
            d.name,
            d.vendor,
            d.vram_bytes as f64 / (1024.0 * 1024.0),
            d.safe_vram_budget() as f64 / (1024.0 * 1024.0),
            d.max_alloc_bytes as f64 / (1024.0 * 1024.0),
            d.compute_units,
            d.max_wg_size,
            if d.is_unified_memory {
                "Integrated/Shared RAM (manual: --gpu-layers all|N)"
            } else if d.compute_units < 4 {
                "Dedicated VRAM, low-CU (auto skips for CPU speed; use --gpu-layers all for 0 MiB CPU RAM)"
            } else {
                "Dedicated VRAM (auto-probed vs CPU)"
            }
        );
    }
}

fn format_backend_label(engine: &Engine) -> String {
    if let Some(ref gname) = engine.gpu_device_name {
        let head_tag = if engine.gpu_has_lm_head { "+Head" } else { "" };
        format!(
            "GPU={} ({}/{}L{}, {:.1} MiB VRAM, {:.1} MiB CPU RAM)",
            gname,
            engine.gpu_layers,
            engine.cfg.num_layers,
            head_tag,
            engine.gpu_vram_bytes as f64 / (1024.0 * 1024.0),
            engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
        )
    } else {
        let cpu_tag = if beebit::simd::has_avx512_vnni() {
            "CPU AVX-512 VNNI"
        } else if beebit::simd::has_avx2_fma_f16c() {
            "CPU AVX2"
        } else if beebit::simd::has_neon() {
            "CPU NEON"
        } else {
            "CPU Scalar"
        };
        format!(
            "{cpu_tag} (layer_RAM={:.1} MiB, ctx={} KV={} {:.0} MiB)",
            engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
            engine.cfg.max_seq_len,
            if engine.cfg.kv_q8 { "q8" } else { "f16" },
            (engine.cfg.kv_bytes_per_token() * engine.cfg.max_seq_len) as f64 / (1024.0 * 1024.0)
        )
    }
}

struct CliOpts {
    model_path: String,
    models_dir: Option<PathBuf>,
    draft_path: Option<String>,
    draft_k: usize,
    prompt: String,
    prompt_file: Option<String>,
    n_predict: usize,
    /// `bench --pauses`: real text, cold and warm, instead of the speed table.
    pauses: bool,
    n_prompt_bench: usize,
    reps: usize,
    /// 0: found by the pool while writing.
    threads: usize,
    thermal: ThermalProfile,
    cool_ms: u64,
    mode_str: String,
    topk_head: usize,
    ram_budget_mb: Option<usize>,
    ctx_len: usize,
    chat: bool,
    ignore_eos: bool,
    combined_pg: bool,
    kv_cache_dir: Option<PathBuf>,
    host: String,
    port: u16,
    allowed_origins: Vec<String>,
    api_key: Option<String>,
    phone: bool,
    gpu_mode: GpuLayersMode,
    gpu_device: Option<usize>,
    sampling: SamplingParams,
    temp_explicit: bool,
}

impl CliOpts {
    fn parse(args: &[String]) -> Self {
        Self::parse_inner(args, true)
    }

    fn parse_allow_auto_model(args: &[String]) -> Self {
        Self::parse_inner(args, false)
    }

    fn parse_inner(args: &[String], require_model: bool) -> Self {
        let initial_thermal = ThermalProfile::from_env();
        let mut cool_ms_explicit: Option<u64> = None;

        let mut env_origins: Vec<String> = env::var("BEEBIT_ORIGINS")
            .ok()
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        let env_api_key = env::var("BEEBIT_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut opts = Self {
            model_path: String::new(),
            models_dir: None,
            draft_path: None,
            draft_k: 4,
            prompt: "The capital of France is".to_string(),
            prompt_file: None,
            n_predict: 128,
            pauses: false,
            n_prompt_bench: 64,
            reps: 3,
            threads: 0,
            thermal: initial_thermal,
            cool_ms: initial_thermal.default_cool_ms(),
            mode_str: "turbo-dense".to_string(),
            topk_head: 512,
            ram_budget_mb: None,
            ctx_len: AUTO_CONTEXT,
            chat: false,
            ignore_eos: false,
            combined_pg: false,
            kv_cache_dir: None,
            host: "127.0.0.1".to_string(),
            port: 11434,
            allowed_origins: std::mem::take(&mut env_origins),
            api_key: env_api_key,
            phone: false,
            gpu_mode: GpuLayersMode::Auto,
            gpu_device: None,
            sampling: SamplingParams::greedy(),
            temp_explicit: false,
        };

        let mut raw_model_spec: Option<String> = None;
        let mut raw_draft_spec: Option<String> = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "-m" | "--model" => {
                    raw_model_spec = Some(next_arg(args, &mut i, "-m").to_string());
                }
                "--models-dir" | "-d" => {
                    opts.models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")));
                }
                "--draft" | "-md" => {
                    raw_draft_spec = Some(next_arg(args, &mut i, "--draft").to_string());
                }
                "--draft-k" => {
                    opts.draft_k = parse_arg(args, &mut i, "--draft-k");
                }
                "-f" | "--file" => {
                    opts.prompt_file = Some(next_arg(args, &mut i, "-f").to_string());
                }
                "-p" | "--prompt" => {
                    let v = next_arg(args, &mut i, "-p");
                    if let Ok(num) = v.parse::<usize>() {
                        opts.n_prompt_bench = num;
                    } else {
                        opts.prompt = v.to_string();
                    }
                }
                "--port" => {
                    opts.port = parse_arg(args, &mut i, "--port");
                }
                "--host" => {
                    opts.host = next_arg(args, &mut i, "--host").to_string();
                }
                "--allow-origin" => {
                    let v = next_arg(args, &mut i, "--allow-origin");
                    for part in v.split(',') {
                        let p = part.trim();
                        if !p.is_empty() {
                            opts.allowed_origins.push(p.to_string());
                        }
                    }
                }
                "--phone" => opts.phone = true,
                "--api-key" => {
                    let k = next_arg(args, &mut i, "--api-key").trim().to_string();
                    opts.api_key = if k.is_empty() { None } else { Some(k) };
                }
                "--thermal" => {
                    let v = next_arg(args, &mut i, "--thermal");
                    match ThermalProfile::parse(v) {
                        Some(tp) => opts.thermal = tp,
                        None => die(&format!(
                            "invalid value '{v}' for --thermal (expected performance|balanced|cool)"
                        )),
                    }
                }
                "--cool-ms" => {
                    cool_ms_explicit = Some(parse_arg(args, &mut i, "--cool-ms"));
                }
                "--kv-cache" => {
                    opts.kv_cache_dir = Some(default_kv_cache_dir());
                }
                "--kv-cache-dir" => {
                    opts.kv_cache_dir = Some(PathBuf::from(next_arg(args, &mut i, "--kv-cache-dir")));
                }
                "--gpu-layers" | "-ngl" => {
                    let v = next_arg(args, &mut i, "--gpu-layers");
                    opts.gpu_mode = if v.eq_ignore_ascii_case("auto") {
                        GpuLayersMode::Auto
                    } else if v.eq_ignore_ascii_case("all")
                        || v.eq_ignore_ascii_case("max")
                        || v == "-1"
                    {
                        GpuLayersMode::All
                    } else if v == "0" || v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("off") {
                        GpuLayersMode::CpuOnly
                    } else {
                        match v.parse::<usize>() {
                            Ok(n) => GpuLayersMode::Exact(n),
                            Err(_) => die(&format!("invalid value '{v}' for --gpu-layers")),
                        }
                    };
                }
                "--gpu-device" => {
                    opts.gpu_device = Some(parse_arg(args, &mut i, "--gpu-device"));
                }
                "--temp" | "--temperature" => {
                    let t: f32 = parse_arg(args, &mut i, "--temp");
                    opts.sampling.temperature = t.max(0.0);
                    opts.temp_explicit = true;
                }
                "--top-k" => {
                    opts.sampling.top_k = parse_arg(args, &mut i, "--top-k");
                }
                "--top-p" => {
                    let tp: f32 = parse_arg(args, &mut i, "--top-p");
                    opts.sampling.top_p = tp.clamp(0.0, 1.0);
                }
                "--min-p" => {
                    let mp: f32 = parse_arg(args, &mut i, "--min-p");
                    opts.sampling.min_p = mp.clamp(0.0, 1.0);
                }
                "--repeat-penalty" => {
                    let rp: f32 = parse_arg(args, &mut i, "--repeat-penalty");
                    opts.sampling.repeat_penalty = rp.max(0.1);
                }
                "--repeat-last-n" => {
                    opts.sampling.repeat_last_n = parse_arg(args, &mut i, "--repeat-last-n");
                }
                "--seed" => {
                    opts.sampling.seed = Some(parse_arg(args, &mut i, "--seed"));
                }
                "-n" | "--n-predict" => {
                    opts.n_predict = parse_arg(args, &mut i, "-n");
                }
                "-r" | "--reps" => {
                    opts.reps = parse_arg(args, &mut i, "-r");
                }
                "-t" | "--threads" => {
                    let t: usize = parse_arg(args, &mut i, "-t");
                    if t == 0 {
                        die("-t / --threads must be >= 1");
                    }
                    opts.threads = t;
                }
                "--mode" => {
                    let m = next_arg(args, &mut i, "--mode");
                    const MODES: [&str; 7] =
                        ["turbo-dense", "dense", "certified", "exact", "turbo-q4", "speculative", "turbo"];
                    if !MODES.contains(&m) && m != "turbo-q3" {
                        die(&format!(
                            "invalid value '{m}' for --mode (expected turbo-dense|dense|turbo-q4|speculative)"
                        ));
                    }
                    opts.mode_str = m.to_string();
                }
                "--head-topk" => {
                    opts.topk_head = parse_arg(args, &mut i, "--head-topk");
                }
                "--kv-type" | "--cache-type" => {
                    let t = next_arg(args, &mut i, "--kv-type");
                    if let Err(e) = beebit::engine::set_kv_cache_type(t) {
                        die(&e);
                    }
                }
                "--ram-budget-mb" => {
                    opts.ram_budget_mb = Some(parse_arg(args, &mut i, "--ram-budget-mb"));
                }
                "-c" | "--ctx-size" => {
                    let c: usize = parse_arg(args, &mut i, "-c");
                    if c < 16 {
                        die("-c / --ctx-size must be >= 16");
                    }
                    opts.ctx_len = c;
                }
                "--chat" => {
                    opts.chat = true;
                }
                "--ignore-eos" => {
                    opts.ignore_eos = true;
                }
                "--pg" => {
                    opts.combined_pg = true;
                }
                "--pauses" => {
                    opts.pauses = true;
                }
                other if !other.starts_with('-') && raw_model_spec.is_none() => {
                    raw_model_spec = Some(other.to_string());
                }
                other => {
                    eprintln!("Warning: ignoring unrecognized flag '{other}'");
                }
            }
            i += 1;
        }

        if let Some(raw) = raw_model_spec {
            opts.model_path = resolve_model_spec(&raw, opts.models_dir.as_deref());
            if !std::path::Path::new(&opts.model_path).exists() {
                let mut msg = format!("model '{raw}' not found.");
                let local = discover_local_models(opts.models_dir.as_deref());
                if !local.is_empty() {
                    let names: Vec<String> = local
                        .iter()
                        .map(|(short, _, p)| {
                            short.map(str::to_string).unwrap_or_else(|| {
                                p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
                            })
                        })
                        .collect();
                    msg.push_str(&format!("\n  Local models: {}", names.join(", ")));
                }
                if beebit::pull::lookup_catalog(&raw).is_some() {
                    msg.push_str(&format!("\n  It is not downloaded yet: run `beebit pull {raw}`."));
                } else {
                    msg.push_str("\n  Pass a path to a .gguf file, or see `beebit pull --list` for downloadable models.");
                }
                die(&msg);
            }
        }
        if let Some(raw) = raw_draft_spec {
            opts.draft_path = Some(resolve_model_spec(&raw, opts.models_dir.as_deref()));
        }

        opts.cool_ms = cool_ms_explicit.unwrap_or_else(|| opts.thermal.default_cool_ms());

        if opts.model_path.is_empty() && !require_model {
            let mut found = discover_local_models(opts.models_dir.as_deref());
            // Pick the smallest local GGUF first for instant startup (e.g. Qwen3-0.6B in ~3s
            // instead of waiting 20s on a large alphabetically-first model).
            found.sort_by_key(|&(_, size, _)| size);
            if let Some((_, size, first_path)) = found.into_iter().next() {
                let fname = first_path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| first_path.display().to_string());
                eprintln!(
                    "[BeeBit] Model: {} ({:.0} MiB)",
                    fname,
                    size as f64 / (1024.0 * 1024.0)
                );
                opts.model_path = first_path.to_string_lossy().into_owned();
            }
        }
        if opts.model_path.is_empty()
            && !require_model
            && OFFER_DOWNLOAD.load(std::sync::atomic::Ordering::Relaxed)
            && offer_starter_model(opts.models_dir.as_deref())
        {
            if let Some((_, _, p)) = discover_local_models(opts.models_dir.as_deref())
                .into_iter()
                .min_by_key(|&(_, size, _)| size)
            {
                opts.model_path = p.to_string_lossy().into_owned();
            }
        }
        if opts.model_path.is_empty() {
            let local = discover_local_models(opts.models_dir.as_deref());
            if !local.is_empty() {
                let names: Vec<String> = local
                    .iter()
                    .map(|(_, _, p)| {
                        p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
                    })
                    .collect();
                die(&format!(
                    "which model? Name one after the command, e.g.  beebit run {} -p \"Hello\"\n  Local models: {}",
                    if names[0].contains(' ') { format!("\"{}\"", names[0]) } else { names[0].clone() },
                    names.join(", ")
                ));
            }
            let dir = opts.models_dir.clone().unwrap_or_else(default_models_dir);
            die(&format!(
                "no AI model found.\n  Download the small starter model:  beebit pull qwen3-0.6b   (364 MiB)\n  \
                 Or pass your own file:             beebit <command> C:\\path\\to\\model.gguf\n  \
                 Models folder: {}",
                dir.display()
            ));
        }
        opts
    }

    fn engine_and_head_mode(&self) -> (EngineMode, LmHeadStrategy) {
        match self.mode_str.as_str() {
            "dense" => (EngineMode::Exact, LmHeadStrategy::FullDense),
            "certified" => (EngineMode::Exact, LmHeadStrategy::CertifiedExact),
            "exact" => (EngineMode::Exact, LmHeadStrategy::SubspaceTopK(1024)),
            "turbo-dense" => (EngineMode::Turbo, LmHeadStrategy::SubspaceTopK(self.topk_head)),
            "turbo-q4" => (
                EngineMode::TurboQ4,
                LmHeadStrategy::SubspaceTopK(self.topk_head),
            ),
            "speculative" => (
                EngineMode::Speculative,
                LmHeadStrategy::SubspaceTopK(self.topk_head),
            ),
            removed @ ("turbo" | "turbo-q3") => {
                eprintln!(
                    "Error: --mode {removed} was removed: on Qwen3-0.6B it raised perplexity by \
                     39-133% for at most ~19% faster decoding. Use --mode turbo-dense."
                );
                std::process::exit(1);
            }
            other => {
                eprintln!("Unknown --mode '{other}', defaulting to 'turbo-dense'");
                (EngineMode::Turbo, LmHeadStrategy::SubspaceTopK(self.topk_head))
            }
        }
    }
}

fn encode_prompt_for_model(tokenizer: &BpeTokenizer, text: &str, is_chat: bool) -> Vec<u32> {
    let mut ids = tokenizer.encode(text);
    if !is_chat && tokenizer.add_bos_token {
        if let Some(bos) = tokenizer.bos_token_id {
            if ids.first().copied() != Some(bos) {
                ids.insert(0, bos);
            }
        }
    }
    if ids.is_empty() {
        ids.push(tokenizer.bos_token_id.unwrap_or(1));
    }
    ids
}

fn cmd_info(args: &[String]) {
    let opts = CliOpts::parse(args);
    let gguf = open_gguf_or_die(&opts.model_path);
    println!("=== BeeBit GGUF Inspector ===");
    println!("File:            {}", gguf.path.display());
    println!("GGUF Version:    v{}", gguf.version);
    println!("Alignment:       {} B", gguf.alignment);
    println!("Tensor Count:    {}", gguf.tensors.len());
    println!("Metadata Keys:   {}", gguf.metadata.len());

    let mut by_type: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    let mut total_bytes = 0usize;
    for t in gguf.tensors.values() {
        let entry = by_type.entry(format!("{:?}", t.ggml_type)).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.byte_len;
        total_bytes += t.byte_len;
    }
    println!(
        "Total Raw Size:  {:.2} MiB",
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    for (k, (cnt, bytes)) in &by_type {
        println!(
            "  - {:<8}: {:>4} tensors | {:>7.2} MiB ({:>5.1}%)",
            k,
            cnt,
            *bytes as f64 / (1024.0 * 1024.0),
            (*bytes as f64 / total_bytes as f64) * 100.0
        );
    }
    if let Some(emb) = gguf.tensors.get("token_embd.weight") {
        println!(
            "token_embd:      dims={:?}, type={:?}, {:.2} MiB",
            emb.dims,
            emb.ggml_type,
            emb.byte_len as f64 / (1024.0 * 1024.0)
        );
    }
    if let Some(out) = gguf.tensors.get("output.weight") {
        println!(
            "output.weight:   dims={:?}, type={:?}, {:.2} MiB",
            out.dims,
            out.ggml_type,
            out.byte_len as f64 / (1024.0 * 1024.0)
        );
    } else {
        println!("output.weight:   <tied to token_embd.weight>");
    }
}

fn cmd_run(args: &[String]) {
    let mut opts = CliOpts::parse(args);
    let (engine_mode, head_strategy) = opts.engine_and_head_mode();

    let t_load_start = Instant::now();
    let gguf = open_gguf_or_die(&opts.model_path);
    let tokenizer = or_die(BpeTokenizer::from_gguf(&gguf), "Failed to load BPE tokenizer");
    let pool = SubCorePool::with_thermal(opts.threads, opts.thermal);
    let engine = or_die(
        Engine::load_with_gpu(
            &gguf,
            &pool,
            engine_mode,
            opts.ctx_len,
            opts.ram_budget_mb,
            opts.gpu_mode,
            opts.gpu_device,
        ),
        "Failed to build engine",
    );
    let load_ms = t_load_start.elapsed().as_secs_f64() * 1000.0;
    opts.ctx_len = engine.cfg.max_seq_len;

    let prompt_text = if let Some(ref pfile) = opts.prompt_file {
        or_die(std::fs::read_to_string(pfile), "Failed to read prompt file")
    } else {
        opts.prompt.clone()
    };
    let formatted_prompt = if opts.chat {
        tokenizer.format_chat_messages(&engine.cfg.arch, &[("user".to_string(), prompt_text.clone())])
    } else {
        prompt_text.clone()
    };

    let mut draft_runner = opts.draft_path.as_ref().map(|dp| {
        let t_d = Instant::now();
        let d_gguf = or_die(GgufFile::open(dp), "Failed to open draft GGUF");
        let d_eng = or_die(
            Engine::load(&d_gguf, &pool, EngineMode::Turbo, engine.cfg.max_seq_len, None),
            "Failed to build draft engine",
        );
        eprintln!(
            "[BeeBit] Loaded draft model {} ({:.1} MiB) in {:.1} ms (K={})",
            d_eng.cfg.arch,
            d_eng.resident_layer_bytes as f64 / (1024.0 * 1024.0),
            t_d.elapsed().as_secs_f64() * 1000.0,
            opts.draft_k
        );
        let d_tok = or_die(BpeTokenizer::from_gguf(&d_gguf), "Failed to load draft tokenizer");
        or_die(check_draft_model(&d_eng, &d_tok, &tokenizer), "Cannot use this draft model");
        DraftModelRunner::new(
            d_eng,
            &pool,
            EngineMode::Turbo,
            LmHeadStrategy::SubspaceTopK(opts.topk_head),
            opts.draft_k,
        )
    });

    let mut radix_kv = opts.kv_cache_dir.as_ref().map(|dir| {
        RadixKvCache::new(&gguf.path, &engine.cfg, Some(dir.clone()), 256)
    });

    let prompt_tokens = encode_prompt_for_model(&tokenizer, &formatted_prompt, opts.chat);
    if prompt_tokens.len() >= opts.ctx_len {
        die(&format!(
            "Prompt length ({} tokens) exceeds context window (-c {}). Pass a larger -c.",
            prompt_tokens.len(),
            opts.ctx_len
        ));
    }
    eprintln!(
        "[BeeBit] Loaded {} ({} layers, d={}, hd={}, vocab={}{}) in {:.1} ms | threads={} | mode={} | {}{}",
        engine.cfg.arch,
        engine.cfg.num_layers,
        engine.cfg.hidden_size,
        engine.cfg.head_dim,
        engine.cfg.vocab_size,
        match engine.moe_experts {
            Some((n, k)) => match engine.moe_store {
                Some(ref st) => format!(
                    ", MoE {n} experts, {k} active, experts streamed from disk with a {:.1} GiB cache",
                    st.budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
                None => format!(", MoE {n} experts, {k} active"),
            },
            None => String::new(),
        },
        load_ms,
        pool.active_threads(),
        opts.mode_str,
        format_backend_label(&engine),
        if engine.streamed_layer_bytes_per_token > 0 {
            format!(
                " (MINI-CHUNK STREAMING {:.1} MiB/tok from disk!)",
                engine.streamed_layer_bytes_per_token as f64 / (1024.0 * 1024.0)
            )
        } else {
            String::new()
        }
    );

    let mut kv = engine.new_kv_cache();
    let mut scratch = engine.new_scratch(&pool);

    if !opts.chat {
        print!("{}", prompt_text);
        let _ = io::stdout().flush();
    }

    run_generation_turn(
        &engine,
        &tokenizer,
        &pool,
        &mut kv,
        &mut scratch,
        radix_kv.as_mut(),
        draft_runner.as_mut(),
        &prompt_tokens,
        opts.n_predict,
        opts.ctx_len,
        !opts.ignore_eos,
        engine_mode,
        head_strategy,
        &opts.sampling,
        opts.cool_ms,
    );
}

fn cmd_interactive(args: &[String]) {
    let mut opts = CliOpts::parse(args);
    opts.chat = true;
    let (engine_mode, head_strategy) = opts.engine_and_head_mode();

    let t_load_start = Instant::now();
    let gguf = open_gguf_or_die(&opts.model_path);
    let tokenizer = or_die(BpeTokenizer::from_gguf(&gguf), "Failed to load BPE tokenizer");
    let pool = SubCorePool::with_thermal(opts.threads, opts.thermal);
    let engine = or_die(
        Engine::load_with_gpu(
            &gguf,
            &pool,
            engine_mode,
            opts.ctx_len,
            opts.ram_budget_mb,
            opts.gpu_mode,
            opts.gpu_device,
        ),
        "Failed to build engine",
    );
    let load_ms = t_load_start.elapsed().as_secs_f64() * 1000.0;
    opts.ctx_len = engine.cfg.max_seq_len;
    engine.preload_experts(&gguf.path, Some(&opts.kv_cache_dir.clone().unwrap_or_else(default_kv_cache_dir)));

    let mut kv = engine.new_kv_cache();
    let mut scratch = engine.new_scratch(&pool);

    println!("==================================================================");
    println!(
        " BeeBit Pure-Rust Interactive Engine | arch={} | mode={} | threads={}",
        engine.cfg.arch, opts.mode_str, pool.active_threads()
    );
    println!(
        " Loaded in {:.1} ms | {} | Type '/exit' to quit",
        load_ms,
        format_backend_label(&engine)
    );
    println!("==================================================================");

    let stdin = io::stdin();
    loop {
        print!("\nYou> ");
        let _ = io::stdout().flush();

        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let user_msg = line.trim();
        if user_msg.is_empty() {
            continue;
        }
        if matches!(user_msg, "/exit" | "exit" | "quit" | "/quit") {
            println!("Goodbye!");
            break;
        }

        let formatted = tokenizer
            .format_chat_messages(&engine.cfg.arch, &[("user".to_string(), user_msg.to_string())]);
        let prompt_tokens = encode_prompt_for_model(&tokenizer, &formatted, true);
        if prompt_tokens.len() >= opts.ctx_len {
            eprintln!("Error: prompt exceeds context length ({})", opts.ctx_len);
            continue;
        }
        print!("BeeBit> ");
        let _ = io::stdout().flush();

        run_generation_turn(
            &engine,
            &tokenizer,
            &pool,
            &mut kv,
            &mut scratch,
            None,
            None,
            &prompt_tokens,
            opts.n_predict,
            opts.ctx_len,
            true,
            engine_mode,
            head_strategy,
            &opts.sampling,
            opts.cool_ms,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generation_turn(
    engine: &Engine,
    tokenizer: &BpeTokenizer,
    pool: &SubCorePool,
    kv: &mut beebit::engine::KvCache,
    scratch: &mut beebit::engine::DecodeScratch,
    mut radix_kv: Option<&mut RadixKvCache>,
    mut draft_runner: Option<&mut DraftModelRunner>,
    prompt_tokens: &[u32],
    n_predict: usize,
    ctx_len: usize,
    stop_on_eos: bool,
    engine_mode: EngineMode,
    head_strategy: LmHeadStrategy,
    sampling: &SamplingParams,
    cool_ms: u64,
) {
    let t_pp = Instant::now();
    let mut cached_tokens = 0usize;
    let mut disk_hits = 0usize;
    if let Some(ref mut rkv) = radix_kv {
        let stats = rkv.restore_prefix(prompt_tokens, kv);
        cached_tokens = stats.matched_tokens;
        disk_hits = stats.disk_hits;
        if cached_tokens > 0 {
            engine.sync_kv_prefix_to_gpu(kv, cached_tokens);
        }
    }
    let suffix = &prompt_tokens[cached_tokens..];

    let is_greedy = sampling.is_greedy();
    let mut sampler = Sampler::new(sampling.clone());
    let mut logits_buf = Vec::new();

    let use_cpu_burst = !engine.is_full_gpu() || draft_runner.is_some() || !is_greedy;
    let _burst = pool.burst_guard(use_cpu_burst);
    let (mut next_tok, _) = if is_greedy {
        engine.prefill_tokens_greedy(
            suffix,
            cached_tokens,
            kv,
            scratch,
            pool,
            engine_mode,
            head_strategy,
        )
    } else {
        engine.prefill_tokens_sampled(
            suffix,
            cached_tokens,
            kv,
            scratch,
            pool,
            engine_mode,
            head_strategy,
            &mut sampler,
            prompt_tokens,
            &mut logits_buf,
        )
    };
    let pp_secs = t_pp.elapsed().as_secs_f64();

    if let Some(ref mut rkv) = radix_kv {
        engine.sync_kv_range_from_gpu(kv, cached_tokens, prompt_tokens.len());
        rkv.store_prefix(prompt_tokens, cached_tokens, kv);
    }
    let opted_in = matches!(engine_mode, EngineMode::Speculative) || draft_runner.is_some();
    let is_spec = can_speculate(engine, is_greedy, opted_in);
    if is_spec {
        if let Some(ref mut dr) = draft_runner {
            dr.prefill_prompt(prompt_tokens, pool);
        }
    }

    let mut utf8_stream = Utf8Stream::new();
    let mut history = prompt_tokens.to_vec();
    let mut pos = prompt_tokens.len();
    let mut generated = 0usize;

    if n_predict > 0 && !(stop_on_eos && tokenizer.is_stop_token(next_tok)) {
        let piece = utf8_stream.push_tokens(tokenizer, &[next_tok]);
        if !piece.is_empty() {
            print!("{piece}");
            let _ = io::stdout().flush();
        }
        history.push(next_tok);
        generated += 1;
    } else {
        println!();
        return;
    }

    let mut spec_stats = SpeculativeStats::default();

    let t_tg = Instant::now();
    let mut decode_runs = 0usize;

    while generated < n_predict && pos + 1 < ctx_len {
        if is_spec && pos + 8 < ctx_len {
            let accepted = step_speculative(
                engine,
                kv,
                scratch,
                head_strategy,
                draft_runner.as_deref_mut(),
                &history,
                next_tok,
                pos,
                pool,
                &mut spec_stats,
                (!is_greedy).then_some(&mut sampler),
            );
            let mut hit_stop = false;
            for &tok in &accepted {
                if generated >= n_predict || pos + 1 >= ctx_len {
                    break;
                }
                if stop_on_eos && tokenizer.is_stop_token(tok) {
                    hit_stop = true;
                    break;
                }
                let piece = utf8_stream.push_tokens(tokenizer, &[tok]);
                if !piece.is_empty() {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                }
                history.push(tok);
                next_tok = tok;
                pos += 1;
                generated += 1;
                decode_runs += 1;
            }
            if hit_stop {
                break;
            }
        } else {
            let (tok, _) = if is_greedy {
                engine.forward_token_greedy(
                    next_tok,
                    pos,
                    kv,
                    scratch,
                    pool,
                    engine_mode,
                    head_strategy,
                )
            } else {
                engine.forward_token_sampled(
                    next_tok,
                    pos,
                    kv,
                    scratch,
                    pool,
                    engine_mode,
                    head_strategy,
                    &mut sampler,
                    &history,
                    &mut logits_buf,
                )
            };
            next_tok = tok;
            pos += 1;
            generated += 1;
            decode_runs += 1;
            if stop_on_eos && tokenizer.is_stop_token(tok) {
                break;
            }
            let piece = utf8_stream.push_tokens(tokenizer, &[tok]);
            if !piece.is_empty() {
                print!("{piece}");
                let _ = io::stdout().flush();
            }
            history.push(tok);
        }
        if cool_ms > 0 {
            std::thread::sleep(Duration::from_millis(cool_ms));
        }
    }
    let tail = utf8_stream.flush();
    if !tail.is_empty() {
        print!("{tail}");
        let _ = io::stdout().flush();
    }
    drop(_burst);
    let tg_secs = t_tg.elapsed().as_secs_f64();

    println!();
    if generated < n_predict && pos + 1 >= ctx_len {
        eprintln!("[BeeBit] The reply was cut: the context of {ctx_len} tokens is full. Pass a larger -c.");
    }
    let cache_note = if cached_tokens > 0 {
        format!(" | RadixKV HIT: {cached_tokens}/{} tok ({disk_hits} SSD blks)", prompt_tokens.len())
    } else {
        String::new()
    };
    let spec_note = if is_spec && spec_stats.draft_proposed > 0 {
        format!(
            " | Speculative: {:.2} tok/step ({}/{} accepted, {:.1}%, {} lookup hits)",
            spec_stats.tokens_per_step(),
            spec_stats.draft_accepted,
            spec_stats.draft_proposed,
            spec_stats.acceptance_rate_pct(),
            spec_stats.lookup_hits
        )
    } else {
        String::new()
    };
    eprintln!(
        "[BeeBit Perf] TTFT/prefill: {} tok ({} new) in {:.2} ms ({:.2} eff tok/s) | decode: {} tok in {:.2} ms ({:.2} ms/tok, {:.2} tok/s){}{}",
        prompt_tokens.len(),
        suffix.len(),
        pp_secs * 1000.0,
        prompt_tokens.len() as f64 / pp_secs,
        decode_runs,
        tg_secs * 1000.0,
        if decode_runs > 0 { (tg_secs * 1000.0) / decode_runs as f64 } else { 0.0 },
        if tg_secs > 0.0 { decode_runs as f64 / tg_secs } else { 0.0 },
        cache_note,
        spec_note
    );
}

fn cmd_bench(args: &[String]) {
    let opts = CliOpts::parse(args);
    let (engine_mode, head_strategy) = opts.engine_and_head_mode();
    if opts.pauses {
        measure_disk(&opts);
    }

    let t0 = Instant::now();
    let gguf = open_gguf_or_die(&opts.model_path);
    let pool = SubCorePool::with_thermal(opts.threads, opts.thermal);
    let engine = or_die(
        Engine::load_with_gpu(
            &gguf,
            &pool,
            engine_mode,
            (opts.n_prompt_bench + opts.n_predict + 64).max(512),
            opts.ram_budget_mb,
            opts.gpu_mode,
            opts.gpu_device,
        ),
        "Failed to load engine",
    );
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!("[BeeBit Bench] Backend: {}", format_backend_label(&engine));
    if opts.pauses {
        return bench_pauses(&opts, &gguf, &engine, &pool);
    }

    let mut kv = engine.new_kv_cache();
    let mut scratch = engine.new_scratch(&pool);

    let vmax = engine.cfg.vocab_size.min(30_000);
    let pp_tokens: Vec<u32> = (0..opts.n_prompt_bench)
        .map(|i| ((i * 131 + 17) % vmax) as u32)
        .collect();

    let use_cpu_burst = !engine.is_full_gpu();
    if use_cpu_burst {
        pool.enter_burst();
    }
    for i in 0..8 {
        let _ = engine.forward_token_greedy(
            pp_tokens[i % pp_tokens.len()],
            i,
            &mut kv,
            &mut scratch,
            &pool,
            engine_mode,
            head_strategy,
        );
    }

    let mut pp_rates = Vec::with_capacity(opts.reps);
    let mut tg_rates = Vec::with_capacity(opts.reps);
    let mut token_ms = Vec::with_capacity(opts.reps * opts.n_predict);
    let start_tg_pos = if opts.combined_pg {
        opts.n_prompt_bench
    } else {
        0
    };

    for _rep in 0..opts.reps {
        beebit::engine::profile::reset();
        let t_pp = Instant::now();
        let _ = engine.prefill_tokens_greedy(
            &pp_tokens,
            0,
            &mut kv,
            &mut scratch,
            &pool,
            engine_mode,
            head_strategy,
        );
        let dt_pp = t_pp.elapsed().as_secs_f64();
        pp_rates.push(opts.n_prompt_bench as f64 / dt_pp);
        if let Some(r) = beebit::engine::profile::report_prefill(dt_pp) {
            eprintln!("{r}");
        }

        beebit::engine::profile::reset();
        let t_tg = Instant::now();
        for step in 0..opts.n_predict {
            let synth_tok = ((step * 257 + 42) % vmax) as u32;
            let t_tok = Instant::now();
            let _ = engine.forward_token_greedy(
                synth_tok,
                start_tg_pos + step,
                &mut kv,
                &mut scratch,
                &pool,
                engine_mode,
                head_strategy,
            );
            token_ms.push(t_tok.elapsed().as_secs_f64() * 1e3);
        }
        let dt_tg = t_tg.elapsed().as_secs_f64();
        tg_rates.push(opts.n_predict as f64 / dt_tg);
        if let Some(r) = beebit::engine::profile::report(opts.n_predict, dt_tg) {
            eprintln!("{r}");
        }
    }
    if use_cpu_burst {
        pool.exit_burst();
    }

    let (pp_mean, pp_std) = mean_std(&pp_rates);
    let (tg_mean, tg_std) = mean_std(&tg_rates);
    let tg_label = if opts.combined_pg {
        format!("pg{}+{}", opts.n_prompt_bench, opts.n_predict)
    } else {
        format!("tg{}", opts.n_predict)
    };

    println!(
        "| engine     | mode         | layer RAM  | threads | load (ms) | test      |              t/s |"
    );
    println!(
        "| ---------- | ------------ | ---------: | ------: | --------: | --------: | ---------------: |"
    );
    println!(
        "| beebit     | {:<12} | {:>6.1} MiB | {:>7} | {:>9.1} | pp{:<7} | {:>8.2} ± {:>5.2} |",
        opts.mode_str,
        engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
        pool.active_threads(),
        load_ms,
        opts.n_prompt_bench,
        pp_mean,
        pp_std
    );
    println!(
        "| beebit     | {:<12} | {:>6.1} MiB | {:>7} | {:>9.1} | {:<9} | {:>8.2} ± {:>5.2} |",
        opts.mode_str,
        engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
        pool.active_threads(),
        load_ms,
        tg_label,
        tg_mean,
        tg_std
    );
    if let Some(s) = Spread::of(&token_ms) {
        println!("\nOne token: median {:.1} ms, p95 {:.1} ms, longest {:.1} ms", s.median, s.p95, s.longest);
    }
}

/// `bench --pauses`, before the model is loaded: random reads of its disk, then the system forgets the
/// file. Windows does that only while no program has the file open.
fn measure_disk(opts: &CliOpts) {
    let path = std::path::Path::new(&opts.model_path);
    for (name, block, n) in [("4 KiB", 4 << 10, 200), ("1 MiB", 1 << 20, 100)] {
        match beebit::latency::random_reads(path, block, n).map(|t| Spread::of(&t)) {
            Ok(Some(s)) => println!(
                "Disk, random reads of {name}, one at a time: median {:.2} ms, p95 {:.2} ms, longest {:.2} ms",
                s.median, s.p95, s.longest
            ),
            Ok(None) => {}
            Err(e) => println!("Disk, random reads of {name}: not measured ({e})"),
        }
    }
    if !beebit::latency::forget_file(path) {
        println!("The system cannot be asked to forget the model file: \"cold\" may be too fast");
    }
}

/// `bench --pauses`: the time of every token of two greedy texts. The first one starts with no expert
/// cached; the second one is about something else and finds what the first one left.
fn bench_pauses(opts: &CliOpts, gguf: &GgufFile, engine: &Engine, pool: &SubCorePool) {
    const TEXTS: [&str; 2] = [
        "A bicycle stays upright because the rider steers it. When it begins to lean to one side, the front wheel is \
         turned to the same side, and the wheels move back under the weight. The faster it goes,",
        "The bakery on the corner opened at six every morning. Anna carried the first trays to the window while her \
         brother counted the coins in the drawer. That day the first customer was a man who",
    ];
    let tokenizer = or_die(BpeTokenizer::from_gguf(gguf), "Failed to load BPE tokenizer");
    let (mode, head) = opts.engine_and_head_mode();
    let store = engine.moe_store.as_ref();
    match store {
        Some(s) => println!("Experts are read from the disk, {:.1} GB of them fit in RAM", s.budget_bytes() as f64 / 1e9),
        None => println!("The whole model is in RAM: tokens do not wait for the disk"),
    }
    let mut scratch = engine.new_scratch(pool);
    if !engine.is_full_gpu() {
        pool.enter_burst();
    }
    println!("\n| run  | first token (s) | median (ms) | p95 (ms) | longest (ms) |   t/s | tokens that read the disk | read (GB) |");
    println!("| ---- | --------------: | ----------: | -------: | -----------: | ----: | ------------------------: | --------: |");
    let read = || store.map_or(0, |s| s.disk_bytes());
    for (run, text) in ["cold", "warm"].into_iter().zip(TEXTS) {
        let ids = encode_prompt_for_model(&tokenizer, text, false);
        let mut kv = engine.new_kv_cache();
        let (before, t) = (read(), Instant::now());
        let (mut token, _) = engine.prefill_tokens_greedy(&ids, 0, &mut kv, &mut scratch, pool, mode, head);
        let first = t.elapsed().as_secs_f64();
        let (mut ms, mut waited) = (Vec::with_capacity(opts.n_predict), 0usize);
        for i in 0..opts.n_predict {
            let (seen, t) = (read(), Instant::now());
            token = engine.forward_token_greedy(token, ids.len() + i, &mut kv, &mut scratch, pool, mode, head).0;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            waited += (read() > seen) as usize;
        }
        let Some(s) = Spread::of(&ms) else { continue };
        println!(
            "| {run} | {first:>15.2} | {:>11.1} | {:>8.1} | {:>12.1} | {:>5.2} | {:>24.0}% | {:>9.2} |",
            s.median,
            s.p95,
            s.longest,
            1e3 * ms.len() as f64 / ms.iter().sum::<f64>(),
            100.0 * waited as f64 / ms.len() as f64,
            (read() - before) as f64 / 1e9
        );
        if std::env::var("BEEBIT_PROFILE").is_ok_and(|v| v == "1") {
            eprintln!("[BeeBit Profile] {run} ms: {}", ms.iter().map(|m| format!("{m:.0}")).collect::<Vec<_>>().join(" "));
        }
    }
    if !engine.is_full_gpu() {
        pool.exit_burst();
    }
}

/// `beebit tokenize -m <model> (-f <file> | -p <text>)`: prints the token ids as
/// `[id, id, ...]` (same format as llama.cpp's `llama-tokenize --ids`).
fn cmd_tokenize(args: &[String]) {
    let mut file = String::new();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-f" || args[i] == "--file" {
            file = next_arg(args, &mut i, "-f").to_string();
        } else {
            rest.push(args[i].clone());
        }
        i += 1;
    }
    let opts = CliOpts::parse(&rest);
    let text = if file.is_empty() {
        opts.prompt.clone()
    } else {
        or_die(std::fs::read_to_string(&file), "Failed to read -f file")
    };
    let gguf = open_gguf_or_die(&opts.model_path);
    let tokenizer = or_die(BpeTokenizer::from_gguf(&gguf), "Failed to load BPE tokenizer");
    let ids = encode_prompt_for_model(&tokenizer, &text, false);
    let list: Vec<String> = ids.iter().map(|t| t.to_string()).collect();
    println!("[{}]", list.join(", "));
    eprintln!("[BeeBit tokenize] {} tokens, pre-tokenizer {:?}", ids.len(), tokenizer.pre);
}

/// Perplexity over a text file, following llama.cpp's `llama-perplexity` method: the text is
/// split into chunks of `-c` tokens (KV cache restarted per chunk) and the negative
/// log-likelihood is averaged over the second half of every chunk. Tokens are run one at a
/// time through the same path as generation, so `--mode` affects the result exactly as it
/// affects generated text.
fn cmd_ppl(args: &[String]) {
    // Pull out ppl-only flags, pass the rest to the shared parser.
    let mut file = String::new();
    let mut max_chunks = usize::MAX;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-f" | "--file" => {
                file = next_arg(args, &mut i, "-f").to_string();
            }
            "--chunks" => {
                max_chunks = parse_arg(args, &mut i, "--chunks");
            }
            _ => rest.push(args[i].clone()),
        }
        i += 1;
    }
    if file.is_empty() {
        die("missing -f <text file>");
    }
    let mut opts = CliOpts::parse(&rest);
    if !rest.iter().any(|a| a == "-c" || a == "--ctx-size") {
        opts.ctx_len = 512;
    }
    let (engine_mode, _) = opts.engine_and_head_mode();
    let n_ctx = opts.ctx_len;
    if n_ctx < 4 {
        die("ppl requires --ctx-size >= 4");
    }

    let text = or_die(std::fs::read_to_string(&file), "Failed to read -f file");
    let gguf = open_gguf_or_die(&opts.model_path);
    let tokenizer = or_die(BpeTokenizer::from_gguf(&gguf), "Failed to load BPE tokenizer");
    let pool = SubCorePool::with_thermal(opts.threads, opts.thermal);
    let engine = or_die(
        Engine::load_with_gpu(
            &gguf,
            &pool,
            engine_mode,
            n_ctx,
            opts.ram_budget_mb,
            opts.gpu_mode,
            opts.gpu_device,
        ),
        "Failed to build engine",
    );

    // Like llama.cpp's llama-perplexity: tokenize the whole text with the model's BOS rule, so
    // chunk boundaries (and therefore the scored tokens) match llama.cpp exactly.
    let tokens = encode_prompt_for_model(&tokenizer, &text, false);
    let n_chunks = (tokens.len() / n_ctx).min(max_chunks);
    if n_chunks == 0 {
        die(&format!(
            "text too short ({} tokens) for one chunk of {n_ctx} tokens",
            tokens.len()
        ));
    }
    let first = n_ctx / 2;
    eprintln!(
        "[BeeBit ppl] {} tokens, {} chunks x {} ctx, mode={}, scoring positions {}..{}",
        tokens.len(),
        n_chunks,
        n_ctx,
        opts.mode_str,
        first,
        n_ctx - 1
    );

    let mut kv = engine.new_kv_cache();
    let mut scratch = engine.new_scratch(&pool);
    let mut logits = Vec::new();
    let mut nlls: Vec<f64> = Vec::new();
    let t0 = Instant::now();
    let bos_override = if tokenizer.add_bos_token {
        tokenizer.bos_token_id
    } else {
        None
    };
    pool.enter_burst();
    for c in 0..n_chunks {
        let chunk = &tokens[c * n_ctx..(c + 1) * n_ctx];
        engine.eval_chunk_nlls(
            chunk,
            bos_override,
            first,
            &mut kv,
            &mut scratch,
            &pool,
            engine_mode,
            &mut logits,
            &mut nlls,
        );
        let mean = nlls.iter().sum::<f64>() / nlls.len() as f64;
        eprintln!("  chunk {}/{}: running PPL = {:.4}", c + 1, n_chunks, mean.exp());
    }
    pool.exit_burst();

    let n = nlls.len() as f64;
    let mean = nlls.iter().sum::<f64>() / n;
    let var = nlls.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    let ppl = mean.exp();
    println!(
        "PPL = {:.4} +/- {:.4}  (mode={}, {} scored tokens, {:.1} s)",
        ppl,
        ppl * (var / n).sqrt(),
        opts.mode_str,
        nlls.len(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(r) = beebit::engine::profile::report_prefill(t0.elapsed().as_secs_f64()) {
        eprintln!("{r}");
    }
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

fn cmd_gui(args: &[String]) {
    #[cfg(not(windows))]
    {
        let _ = args;
        die("GUI mode is only available on Windows; use `beebit serve` or `beebit run` on Linux/macOS.");
    }
    #[cfg(windows)]
    {
        let opts = CliOpts::parse(args);
        let (engine_mode, head_strategy) = opts.engine_and_head_mode();
        let t0 = Instant::now();
        let gguf = open_gguf_or_die(&opts.model_path);
        let tokenizer = or_die(BpeTokenizer::from_gguf(&gguf), "Failed to load BPE tokenizer");
        let pool = SubCorePool::with_thermal(opts.threads, opts.thermal);
        let engine = or_die(
            Engine::load_with_gpu(
                &gguf,
                &pool,
                engine_mode,
                opts.ctx_len,
                opts.ram_budget_mb,
                opts.gpu_mode,
                opts.gpu_device,
            ),
            "Failed to build engine",
        );
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let model_label = gguf
            .path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| opts.model_path.clone());

        beebit::gui::win32_gui::run_gui(
            engine,
            tokenizer,
            pool,
            engine_mode,
            head_strategy,
            &opts.mode_str,
            &model_label,
            load_ms,
            opts.n_predict,
        );
    }
}

fn build_server_state(opts: CliOpts) -> (ServerState, String, u16) {
    let (engine_mode, head_strategy) = opts.engine_and_head_mode();
    let t0 = Instant::now();
    let gguf = open_gguf_or_die(&opts.model_path);
    let tokenizer = or_die(BpeTokenizer::from_gguf(&gguf), "Failed to load BPE tokenizer");
    let pool = SubCorePool::with_thermal(opts.threads, opts.thermal);
    let engine = or_die(
        Engine::load_with_gpu(
            &gguf,
            &pool,
            engine_mode,
            opts.ctx_len,
            opts.ram_budget_mb,
            opts.gpu_mode,
            opts.gpu_device,
        ),
        "Failed to load engine",
    );
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model_name = gguf
        .path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| opts.model_path.clone());
    eprintln!(
        "[BeeBit] Loaded {model_name} in {load_ms:.1} ms | {}",
        format_backend_label(&engine)
    );

    let draft_runner = opts.draft_path.as_ref().map(|dp| {
        let d_gguf = or_die(GgufFile::open(dp), "Failed to open draft GGUF");
        let d_eng = or_die(
            Engine::load(&d_gguf, &pool, EngineMode::Turbo, engine.cfg.max_seq_len, None),
            "Failed to load draft engine",
        );
        let d_tok = or_die(BpeTokenizer::from_gguf(&d_gguf), "Failed to load draft tokenizer");
        or_die(check_draft_model(&d_eng, &d_tok, &tokenizer), "Cannot use this draft model");
        DraftModelRunner::new(
            d_eng,
            &pool,
            EngineMode::Turbo,
            LmHeadStrategy::SubspaceTopK(opts.topk_head),
            opts.draft_k,
        )
    });

    let cache_dir = opts
        .kv_cache_dir
        .clone()
        .or_else(|| Some(default_kv_cache_dir()));
    let radix_kv = RadixKvCache::new(&gguf.path, &engine.cfg, cache_dir.clone(), 256);
    engine.preload_experts(&gguf.path, cache_dir.as_deref());
    let kv = engine.new_kv_cache();
    let scratch = engine.new_scratch(&pool);
    let use_speculative = matches!(engine_mode, EngineMode::Speculative) || draft_runner.is_some();

    let host = opts.host;
    let port = opts.port;
    let state = ServerState {
        engine,
        tokenizer,
        pool,
        kv,
        scratch,
        radix_kv,
        draft_runner,
        mode: engine_mode,
        head_strategy,
        mode_name: opts.mode_str,
        model_name,
        default_max_tokens: opts.n_predict,
        default_sampling: opts.sampling,
        temp_explicit: opts.temp_explicit,
        use_speculative,
        security: ServerSecurity {
            allowed_origins: opts.allowed_origins,
            api_key: opts.api_key,
            phone: opts.phone,
        },
        dynamic_models: Some(DynamicModelConfig {
            active_path: gguf.path.clone(),
            models_dir: opts.models_dir,
            ctx_len: opts.ctx_len,
            ram_budget_mb: opts.ram_budget_mb,
            gpu_mode: opts.gpu_mode,
            gpu_device: opts.gpu_device,
            kv_cache_dir: cache_dir,
        }),
        cool_ms: opts.cool_ms,
    };
    (state, host, port)
}

/// True when a BeeBit server (ready or still loading its model) answers at `addr`.
fn beebit_running_at(addr: &str) -> bool {
    use std::io::Read;
    use std::net::{TcpStream, ToSocketAddrs};
    let Some(sock) = addr.to_socket_addrs().ok().and_then(|mut a| a.next()) else {
        return false;
    };
    let timeout = std::time::Duration::from_millis(800);
    let Ok(mut s) = TcpStream::connect_timeout(&sock, timeout) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(timeout));
    let req = format!("GET /api/beebit/status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut body = String::new();
    let _ = s.read_to_string(&mut body);
    body.contains("\"beebit\":true") || (body.contains("\"status\":\"ok\"") && body.contains("\"mode\""))
}

/// Explains a port that is already taken (another BeeBit, or e.g. Ollama on 11434).
fn port_busy_message(addr: &str, port: u16) -> String {
    if beebit_running_at(addr) {
        format!(
            "BeeBit is already running at http://{addr}/ (close that window first, or start another one with --port {})",
            port.wrapping_add(1)
        )
    } else {
        format!(
            "port {port} is already used by another program (Ollama also uses 11434). Start BeeBit on another port: beebit serve --port {}",
            port.wrapping_add(1)
        )
    }
}

fn cmd_serve(args: &[String]) {
    let opts = CliOpts::parse_allow_auto_model(args);
    // Take the port before loading the model, so a busy port fails in a second, not after a
    // long model load.
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = match std::net::TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(_) => die(&port_busy_message(&addr, opts.port)),
    };
    let (state, _host, _port) = build_server_state(opts);
    or_die(run_server_with_listener(listener, &addr, state), "BeeBit server failed");
}

fn open_desktop_app_window(url: &str) {
    if env::var("BEEBIT_NO_BROWSER").as_deref() == Ok("1") {
        return;
    }
    #[cfg(windows)]
    {
        let app_arg = format!("--app={url}");
        let mut candidates: Vec<PathBuf> = vec![
            PathBuf::from(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            PathBuf::from(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            PathBuf::from(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            PathBuf::from(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        ];
        if let Ok(local) = env::var("LOCALAPPDATA") {
            candidates.push(PathBuf::from(&local).join(r"Google\Chrome\Application\chrome.exe"));
            candidates.push(PathBuf::from(&local).join(r"Microsoft\Edge\Application\msedge.exe"));
        }
        for bin in candidates {
            if bin.exists() {
                if std::process::Command::new(&bin)
                    .args([&app_arg, "--window-size=1140,760"])
                    .spawn()
                    .is_ok()
                {
                    return;
                }
            }
        }
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let app_arg = format!("--app={url}");
        let candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ];
        for bin in candidates {
            if std::path::Path::new(bin).exists()
                && std::process::Command::new(bin)
                    .args([&app_arg, "--window-size=1140,760"])
                    .spawn()
                    .is_ok()
            {
                return;
            }
        }
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let app_arg = format!("--app={url}");
        for bin in ["chromium", "chromium-browser", "google-chrome", "microsoft-edge"] {
            if std::process::Command::new(bin).arg(&app_arg).spawn().is_ok() {
                return;
            }
        }
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

/// Page shown in the app window while the model is still loading; silently polls
/// `/api/beebit/status` via fetch (zero page-reload flicker) and swaps in `/` once ready.
const LOADING_PAGE: &str = "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>BeeBit</title>\
<link rel=\"icon\" type=\"image/svg+xml\" href=\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' fill='none'%3E%3Crect x='2' y='2' width='60' height='60' rx='14' fill='%23141417' stroke='%232c2c33' stroke-width='2'/%3E%3Cg transform='translate(0,1)'%3E%3Cpath d='M25 25C24 14 33 9 43 11C42 20 35 26 25 25Z' fill='%23ececef'/%3E%3Cpath d='M12.5 42.5L21.5 29H31.5L22.5 42.5H12.5Z' fill='%23ececef'/%3E%3Cpath d='M26 42.5L35 29H43L34 42.5H26Z' fill='%23d49b2a'/%3E%3Cpath d='M37.5 42.5L46.5 29H51C53.7 29 55 32 53.3 34.2L47.3 42.5H37.5Z' fill='%23ececef'/%3E%3Cpolygon points='8.5,49.5 11.4,45.1 19.2,45.1' fill='%23ececef'/%3E%3C/g%3E%3C/svg%3E\">\
<style>html,body{height:100%;margin:0;background:#111112;\
color:#ececef;font-family:-apple-system,BlinkMacSystemFont,'Inter','Segoe UI',system-ui,sans-serif;display:flex;align-items:center;\
justify-content:center}.b{text-align:center}.s{width:30px;height:30px;margin:0 auto 16px;\
border:2.5px solid #26262a;border-top-color:#d49b2a;border-radius:50%;animation:r .9s linear infinite}\
@keyframes r{to{transform:rotate(360deg)}}h2{margin:0 0 6px;font-size:17px;font-weight:600}p{margin:0;color:#8a8a93;font-size:13px;font-family:ui-monospace,Consolas,monospace}</style></head><body>\
<div class=\"b\"><div class=\"s\"></div><h2>BeeBit</h2><p>Loading model...</p></div>\
<script>(function p(){fetch('/api/beebit/status',{cache:'no-store'}).then(function(r){if(r.ok)location.replace('/');else setTimeout(p,350);}).catch(function(){setTimeout(p,350);});})();</script>\
</body></html>";

/// Answers every request with `LOADING_PAGE` (or 503 for API calls) until `loading` is false.
fn serve_loading_page(
    listener: std::net::TcpListener,
    loading: Arc<std::sync::atomic::AtomicBool>,
    allowed_origins: Vec<String>,
) {
    use std::io::Read;
    use std::sync::atomic::Ordering;
    if listener.set_nonblocking(true).is_err() {
        return;
    }
    while loading.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                let host_hdr = head
                    .lines()
                    .skip(1)
                    .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("host")).map(|(_, v)| v.trim()));
                let local_ip = stream.local_addr().ok().map(|a| a.ip());
                if let Some(h) = host_hdr {
                    if !beebit::server::is_host_allowed(h, local_ip, &allowed_origins) {
                        let body = "{\"error\":\"Host not allowed\"}";
                        let resp = format!(
                            "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                }
                let is_page = head.starts_with("GET / ") || head.starts_with("GET /index.html ");
                let (status, ctype, body) = if is_page {
                    ("200 OK", "text/html; charset=utf-8", LOADING_PAGE)
                } else {
                    ("503 Service Unavailable", "application/json", "{\"error\":\"model is loading\",\"beebit\":true}")
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nRetry-After: 1\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(30)),
            Err(_) => std::thread::sleep(Duration::from_millis(30)),
        }
    }
}

fn browser_connect_url(bound_addr: &str) -> String {
    if let Some(port) = bound_addr.strip_prefix("0.0.0.0:") {
        format!("http://127.0.0.1:{port}/")
    } else if let Some(port) = bound_addr.strip_prefix("[::]:") {
        format!("http://[::1]:{port}/")
    } else {
        format!("http://{bound_addr}/")
    }
}

fn cmd_app(args: &[String]) {
    OFFER_DOWNLOAD.store(true, std::sync::atomic::Ordering::Relaxed);
    let opts = CliOpts::parse_allow_auto_model(args);
    // Bind and open the window first, then load the model: the window shows a loading page
    // right away instead of appearing only after the model is in RAM.
    let preferred = format!("{}:{}", opts.host, opts.port);
    let listener = match std::net::TcpListener::bind(&preferred) {
        Ok(l) => Ok(l),
        Err(_) if beebit_running_at(&preferred) => {
            // Second start (e.g. double-clicked again): reuse the running BeeBit instead of
            // loading the model a second time.
            let url = browser_connect_url(&preferred);
            eprintln!("BeeBit is already running -> {url}\nOpening its window.");
            open_desktop_app_window(&url);
            if is_double_clicked() {
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
            return;
        }
        Err(_) => {
            eprintln!(
                "Port {} is used by another program (Ollama also uses 11434); using a free port.",
                opts.port
            );
            std::net::TcpListener::bind(format!("{}:0", opts.host))
        }
    };
    let listener = or_die(listener, "Failed to bind BeeBit desktop app port");
    let bound_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or(preferred);
    let url = browser_connect_url(&bound_addr);

    let loading = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let allowed_origins = opts.allowed_origins.clone();
    let loader = listener.try_clone().ok().map(|l| {
        let flag = Arc::clone(&loading);
        std::thread::spawn(move || serve_loading_page(l, flag, allowed_origins))
    });
    eprintln!("[BeeBit App] Opening desktop window -> {url}");
    let url_launch = url.clone();
    std::thread::spawn(move || open_desktop_app_window(&url_launch));

    let (state, _host, _port) = build_server_state(opts);

    loading.store(false, std::sync::atomic::Ordering::Release);
    if let Some(t) = loader {
        let _ = t.join();
    }
    // The clone shares the socket, so its non-blocking mode must be undone for the real server.
    or_die(listener.set_nonblocking(false), "Failed to reset BeeBit app socket");
    or_die(
        run_server_with_listener(listener, &bound_addr, state),
        "BeeBit app server failed",
    );
}

fn cmd_tui(args: &[String]) {
    OFFER_DOWNLOAD.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut opts = CliOpts::parse_allow_auto_model(args);
    if !opts.temp_explicit {
        opts.sampling.temperature = 0.7;
        opts.sampling.top_k = 40;
        opts.sampling.top_p = 0.9;
        opts.sampling.min_p = 0.05;
        opts.sampling.repeat_penalty = 1.1;
    }
    let (mode, head_strategy) = opts.engine_and_head_mode();
    let cache_dir = opts
        .kv_cache_dir
        .clone()
        .or_else(|| Some(default_kv_cache_dir()));
    let cfg = TuiConfig {
        model_path: opts.model_path,
        models_dir: opts.models_dir,
        threads: opts.threads,
        thermal: opts.thermal,
        cool_ms: opts.cool_ms,
        ctx_len: opts.ctx_len,
        ram_budget_mb: opts.ram_budget_mb,
        gpu_mode: opts.gpu_mode,
        gpu_device: opts.gpu_device,
        mode,
        head_strategy,
        mode_name: opts.mode_str,
        kv_cache_dir: cache_dir,
        max_tokens: opts.n_predict.max(256),
        sampling: opts.sampling,
    };
    or_die(run_tui(cfg), "BeeBit TUI failed");
}

fn cmd_mcp(args: &[String]) {
    let mut cfg = McpConfig::default();
    let mut topk_head = 512usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                cfg.default_model = Some(next_arg(args, &mut i, "-m").to_string());
            }
            "--models-dir" | "-d" => {
                cfg.models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")));
            }
            "-t" | "--threads" => {
                cfg.threads = parse_arg(args, &mut i, "-t");
            }
            "-c" | "--ctx-size" | "--ctx" => {
                let c: usize = parse_arg(args, &mut i, "-c");
                if c < 16 {
                    die("-c / --ctx-size must be >= 16");
                }
                cfg.ctx_len = c;
            }
            "--kv-type" | "--cache-type" => {
                let t = next_arg(args, &mut i, "--kv-type");
                if let Err(e) = beebit::engine::set_kv_cache_type(t) {
                    die(&e);
                }
            }
            "--ram-budget-mb" | "--ram-budget" => {
                cfg.ram_budget_mb = Some(parse_arg(args, &mut i, "--ram-budget-mb"));
            }
            "--mode" => {
                cfg.mode_name = next_arg(args, &mut i, "--mode").to_string();
            }
            "--head-topk" => {
                topk_head = parse_arg(args, &mut i, "--head-topk");
            }
            "--gpu-layers" | "-ngl" => {
                let v = next_arg(args, &mut i, "--gpu-layers");
                cfg.gpu_mode = if v.eq_ignore_ascii_case("auto") {
                    GpuLayersMode::Auto
                } else if v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("max") || v == "-1" {
                    GpuLayersMode::All
                } else if v == "0" || v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("off") {
                    GpuLayersMode::CpuOnly
                } else {
                    match v.parse::<usize>() {
                        Ok(n) => GpuLayersMode::Exact(n),
                        Err(_) => die(&format!("invalid value '{v}' for --gpu-layers")),
                    }
                };
            }
            "--gpu-device" => {
                cfg.gpu_device = Some(parse_arg(args, &mut i, "--gpu-device"));
            }
            "--kv-cache-dir" => {
                cfg.kv_cache_dir = Some(PathBuf::from(next_arg(args, &mut i, "--kv-cache-dir")));
            }
            "--preload" => {
                cfg.preload = true;
            }
            other if !other.starts_with('-') && cfg.default_model.is_none() => {
                cfg.default_model = Some(other.to_string());
            }
            other => {
                eprintln!("Warning: ignoring unrecognized mcp flag '{other}'");
            }
        }
        i += 1;
    }
    let (mode, head_strategy) = match cfg.mode_name.as_str() {
        "dense" => (EngineMode::Exact, LmHeadStrategy::FullDense),
        "certified" => (EngineMode::Exact, LmHeadStrategy::CertifiedExact),
        "exact" => (EngineMode::Exact, LmHeadStrategy::SubspaceTopK(1024)),
        "turbo-dense" => (EngineMode::Turbo, LmHeadStrategy::SubspaceTopK(topk_head)),
        "turbo-q4" => (EngineMode::TurboQ4, LmHeadStrategy::SubspaceTopK(topk_head)),
        "speculative" => (EngineMode::Speculative, LmHeadStrategy::SubspaceTopK(topk_head)),
        other => {
            eprintln!("Unknown --mode '{other}', defaulting to 'turbo-dense'");
            cfg.mode_name = "turbo-dense".to_string();
            (EngineMode::Turbo, LmHeadStrategy::SubspaceTopK(topk_head))
        }
    };
    cfg.mode = mode;
    cfg.head_strategy = head_strategy;
    or_die(run_mcp_stdio(cfg), "BeeBit MCP stdio server failed");
}

fn print_usage() {
    eprintln!(
        "BeeBit v{} — Portable Pure-Rust CPU & OpenCL GPU GGUF Inference Engine\n\
         Usage:\n\
           beebit pull        <name|url> [--list] [--dir <path>] [--skip-verify] [--insecure]\n\
           beebit run         <model> [-p \"prompt\" | -f <file>] [--mode turbo-dense|dense|turbo-q4|speculative] [--thermal performance|balanced|cool] [--cool-ms N] [--temp 0.0] [--top-k 40] [--top-p 0.95] [--min-p 0.05] [--repeat-penalty 1.0] [--seed N] [--kv-cache] [-n 128] [--chat]\n\
           beebit app         [model] [--models-dir <dir>] [--phone] [--thermal performance|balanced|cool]  (Desktop app window)\n\
           beebit tui         [model] [--models-dir <dir>] [--thermal performance|balanced|cool]  (OpenCode-style TUI)\n\
           beebit serve       [model] [--models-dir <dir>] [--phone] [--allow-origin <url>] [--api-key <key>] [--thermal performance|balanced|cool] [--gpu-layers auto|all|0|N] [--port 11434] [-t 6] [-c <tokens>] [--kv-type f16|q8]\n\
           beebit mcp         [model] [--models-dir <dir>] [--preload] [-t 6]  (JSON-RPC 2.0 stdio)\n\
           beebit interactive <model> [--gpu-layers auto|all|0|N] [--temp 0.7] [-n 192]\n\
           beebit gui         <model> [--gpu-layers auto|all|0|N] [-n 96]\n\
           beebit bench       <model> [--gpu-layers auto|all|0|N] [-p 512] [-n 128] [-t 6] [-r 3] [--pauses]\n\
           beebit ppl         <model> -f <text file> [-c 512] [--chunks N]\n\
           beebit gpu         (list OpenCL GPUs & VRAM budgets)\n\
           beebit info        <model>\n\
         Modes:\n\
           turbo-dense (default): native Q4_0/Q4_1/Q5_0/Q4_K/Q5_K/Q6_K/Q8_0/I2_S tiles + fast LM-head top-K (same PPL as dense)\n\
           dense:                 native tiles + full-vocabulary LM head\n\
           turbo-q4 (opt-in):     requantizes Q6_K/Q8_0 layers to 4-bit (~1.5% higher PPL on Llama-3.2 Q4_K_M)\n\
           speculative:           native tiles + greedy n-gram speculative verification\n\
         Server defaults (when request omits temperature): /v1/* -> temp=1.0 (OpenAI), /api/* -> temp=0.8 (Ollama).\n\
         Context (-c): without it the longest one that fits in the free RAM, 2048 to 32768 tokens.\n\
         Models accept either a catalog short name (e.g. `qwen3-0.6b`) or `-m <path.gguf>`.\n\
         Search order: exact path, BEEBIT_MODELS_DIR, D:\\models, .\\models.",
        env!("CARGO_PKG_VERSION")
    );
}
