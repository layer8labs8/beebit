//! OpenCode-style Pure-Rust Zero-Dependency Terminal UI (`beebit tui`).
//!
//! Features:
//! - Minimal matte-monochrome layout with restrained warm-amber active rail (no neon clutter).
//! - 100% live engine telemetry: real prefill (`pp`), decode (`tg/s`), `ttft`, token counts,
//!   RadixKV cache hits, real process RSS (`VmRSS` / `WorkingSetSize`), disk size, and thermal mode.
//! - Live multi-turn chat with `Utf8Stream` (split emoji/CJK/Azerbaijani safe), fenced code block
//!   framing, and slash commands: `/models`, `/model <name>`, `/pull <name>`, `/thermal`, `/temp`,
//!   `/max`, `/status`, `/clear`, `/help`, `/quit`.

use crate::fast_head::LmHeadStrategy;
use crate::gguf::GgufFile;
use crate::gpu::GpuLayersMode;
use crate::memory::process_rss_bytes;
use crate::pull::{default_models_dir, lookup_catalog, pull_model_with_opts};
use crate::qwen3::{EngineMode, Qwen3Engine};
use crate::radix_kv::RadixKvCache;
use crate::sampler::SamplingParams;
use crate::server::{
    format_backend_short, generate_streamed, prepare_prompt_ids, DynamicModelConfig,
    ServerSecurity, ServerState,
};
use crate::threadpool::{SubCorePool, ThermalProfile};
use crate::tokenizer::BpeTokenizer;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

// Restrained monochrome ANSI palette (256-color, matches the BeeBit UI spec)
const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const FG_TEXT: &str = "\x1b[38;5;255m";
const FG_MUTED: &str = "\x1b[38;5;245m";
const FG_DIM: &str = "\x1b[38;5;240m";
const FG_RULE: &str = "\x1b[38;5;238m";
const FG_AMBER: &str = "\x1b[38;5;178m";
const FG_CODE: &str = "\x1b[38;5;252m";

/// Parsed slash command inside `beebit tui`.
#[derive(Debug, Clone, PartialEq)]
pub enum TuiCommand {
    Quit,
    Clear,
    Help,
    Status,
    ListModels,
    SwitchModel(String),
    PullModel(String),
    SetThermal(Option<String>),
    SetTemp(Option<f32>),
    SetMaxTokens(Option<usize>),
    Unknown(String),
    /// A recognised command with a bad argument (message shown as-is).
    Invalid(String),
}

pub fn parse_tui_command(line: &str) -> Option<TuiCommand> {
    let trimmed = line.trim().trim_start_matches('\u{feff}');
    if !trimmed.starts_with('/') {
        return None;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");
    match cmd.as_str() {
        // Qwen3 soft switches are part of the message, not TUI commands.
        "/think" | "/no_think" => None,
        "/quit" | "/exit" | "/q" => Some(TuiCommand::Quit),
        "/clear" | "/new" | "/reset" => Some(TuiCommand::Clear),
        "/help" | "/?" => Some(TuiCommand::Help),
        "/status" | "/info" => Some(TuiCommand::Status),
        "/models" | "/ls" => Some(TuiCommand::ListModels),
        "/model" | "/m" => {
            if arg.is_empty() {
                Some(TuiCommand::ListModels)
            } else {
                Some(TuiCommand::SwitchModel(arg.to_string()))
            }
        }
        "/pull" => {
            if arg.is_empty() {
                Some(TuiCommand::Help)
            } else {
                Some(TuiCommand::PullModel(arg.to_string()))
            }
        }
        "/thermal" | "/power" => Some(TuiCommand::SetThermal(if arg.is_empty() {
            None
        } else {
            Some(arg.to_string())
        })),
        "/temp" | "/temperature" => {
            if arg.is_empty() {
                Some(TuiCommand::SetTemp(None))
            } else {
                match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => Some(TuiCommand::SetTemp(Some(v))),
                    _ => Some(TuiCommand::Invalid(format!("invalid temperature '{arg}' (use 0.0..2.0)"))),
                }
            }
        }
        "/max" | "/tokens" => {
            if arg.is_empty() {
                Some(TuiCommand::SetMaxTokens(None))
            } else {
                match arg.parse::<usize>() {
                    Ok(v) if v > 0 => Some(TuiCommand::SetMaxTokens(Some(v))),
                    _ => Some(TuiCommand::Invalid(format!("invalid max tokens '{arg}'"))),
                }
            }
        }
        other => Some(TuiCommand::Unknown(other.to_string())),
    }
}

/// Formats a byte or MiB memory value cleanly (`493 MB` or `2.14 GB`).
pub fn format_mem_mib(mib: f64) -> String {
    if !mib.is_finite() || mib <= 0.0 {
        return "0 MB".to_string();
    }
    if mib >= 1024.0 {
        format!("{:.2} GB", mib / 1024.0)
    } else {
        format!("{:.0} MB", mib)
    }
}

/// Formats a compact 1-line real telemetry footer from measured generation metrics.
pub fn format_telemetry_line(
    pp_tok_s: f64,
    tg_tok_s: f64,
    ttft_ms: f64,
    completion_tokens: usize,
    rss_mb: f64,
    cached_tokens: usize,
) -> String {
    let mut parts = Vec::with_capacity(6);
    if pp_tok_s > 0.0 {
        parts.push(format!("{pp_tok_s:.1} pp"));
    }
    if tg_tok_s > 0.0 {
        parts.push(format!("{tg_tok_s:.1} tg/s"));
    }
    if ttft_ms > 0.0 {
        parts.push(format!("{ttft_ms:.0} ms ttft"));
    }
    parts.push(format!("{completion_tokens} tok"));
    if rss_mb > 0.0 {
        parts.push(format!("{} RAM", format_mem_mib(rss_mb)));
    }
    if cached_tokens > 0 {
        parts.push(format!("cached {cached_tokens}"));
    }
    parts.join(" · ")
}

fn short_name(model_name: &str) -> &str {
    model_name
        .strip_suffix(".gguf")
        .or_else(|| model_name.strip_suffix(".GGUF"))
        .unwrap_or(model_name)
}

fn enable_virtual_terminal() {
    #[cfg(windows)]
    {
        const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5u32; // -11i32 as u32
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
        const CP_UTF8: u32 = 65001;
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleMode(handle: *mut core::ffi::c_void, mode: *mut u32) -> i32;
            fn SetConsoleMode(handle: *mut core::ffi::c_void, mode: u32) -> i32;
            fn SetConsoleOutputCP(code_page_id: u32) -> i32;
            fn SetConsoleCP(code_page_id: u32) -> i32;
        }
        unsafe {
            let _ = SetConsoleOutputCP(CP_UTF8);
            let _ = SetConsoleCP(CP_UTF8);
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut mode = 0u32;
            if GetConsoleMode(h, &mut mode) != 0 {
                let _ = SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
        }
    }
}

fn terminal_width() -> usize {
    #[cfg(windows)]
    {
        const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5u32;
        #[repr(C)]
        struct Coord {
            x: i16,
            y: i16,
        }
        #[repr(C)]
        struct SmallRect {
            left: i16,
            top: i16,
            right: i16,
            bottom: i16,
        }
        #[repr(C)]
        struct ConsoleScreenBufferInfo {
            size: Coord,
            cursor: Coord,
            attrs: u16,
            window: SmallRect,
            max_window_size: Coord,
        }
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleScreenBufferInfo(
                handle: *mut core::ffi::c_void,
                info: *mut ConsoleScreenBufferInfo,
            ) -> i32;
        }
        unsafe {
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut info: ConsoleScreenBufferInfo = std::mem::zeroed();
            if GetConsoleScreenBufferInfo(h, &mut info) != 0 {
                let w = (info.window.right - info.window.left + 1).max(60) as usize;
                return w.min(140);
            }
        }
        88
    }
    #[cfg(not(windows))]
    {
        std::env::var("COLUMNS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|w| w.clamp(60, 140))
            .unwrap_or(88)
    }
}

fn current_rss_mib(st: &ServerState) -> f64 {
    let rss = process_rss_bytes();
    if rss > 0 {
        rss as f64 / (1024.0 * 1024.0)
    } else {
        st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0)
    }
}

fn active_disk_mib(st: &ServerState) -> f64 {
    st.dynamic_models
        .as_ref()
        .and_then(|d| std::fs::metadata(&d.active_path).ok())
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or_else(|| st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0))
}

fn draw_header(out: &mut impl Write, st: &ServerState, last_tg: Option<f64>, clear_screen: bool) -> io::Result<()> {
    let width = terminal_width();
    if clear_screen {
        write!(out, "\x1b[2J\x1b[H")?;
    }
    let left = format!("beebit {}", env!("CARGO_PKG_VERSION"));
    let speed = match last_tg {
        Some(v) if v > 0.0 => format!("{v:.1} tok/s · "),
        _ => String::new(),
    };
    let right = format!(
        "{} · {} · {}{} · {}",
        short_name(&st.model_name),
        format_backend_short(&st.engine),
        speed,
        format_mem_mib(current_rss_mib(st)),
        st.pool.thermal_profile().as_str()
    );
    let pad = width.saturating_sub(left.chars().count() + right.chars().count()).max(2);
    writeln!(
        out,
        "{BOLD}{FG_TEXT}{left}{RESET}{:pad$}{FG_MUTED}{right}{RESET}",
        "",
        pad = pad
    )?;
    writeln!(out, "{FG_RULE}{}{RESET}", "─".repeat(width))?;
    out.flush()
}

fn draw_prompt_hint(out: &mut impl Write, st: &ServerState, sampling: &SamplingParams) -> io::Result<()> {
    let width = terminal_width();
    writeln!(out, "{FG_RULE}{}{RESET}", "─".repeat(width))?;
    writeln!(
        out,
        "{FG_DIM}/model  /models  /pull  /thermal {}  /temp {:.1}  /clear  /status  /quit{RESET}",
        st.pool.thermal_profile().as_str(),
        sampling.temperature
    )?;
    write!(out, "{FG_TEXT}> {RESET}")?;
    out.flush()
}

pub struct TuiConfig {
    pub model_path: String,
    pub models_dir: Option<PathBuf>,
    pub threads: usize,
    pub thermal: ThermalProfile,
    pub cool_ms: u64,
    pub ctx_len: usize,
    pub ram_budget_mb: Option<usize>,
    pub gpu_mode: GpuLayersMode,
    pub gpu_device: Option<usize>,
    pub mode: EngineMode,
    pub head_strategy: LmHeadStrategy,
    pub mode_name: String,
    pub kv_cache_dir: Option<PathBuf>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
}

/// Runs the interactive OpenCode-style BeeBit terminal UI.
pub fn run_tui(cfg: TuiConfig) -> io::Result<()> {
    enable_virtual_terminal();
    let mut out = io::stdout();

    let t0 = Instant::now();
    let gguf = GgufFile::open(&cfg.model_path)?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let pool = SubCorePool::with_thermal(cfg.threads, cfg.thermal);
    let engine = Qwen3Engine::load_with_gpu(
        &gguf,
        &pool,
        cfg.mode,
        cfg.ctx_len,
        cfg.ram_budget_mb,
        cfg.gpu_mode,
        cfg.gpu_device,
    )?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model_name = gguf
        .path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| cfg.model_path.clone());
    let radix_kv = RadixKvCache::new(&gguf.path, &engine.cfg, cfg.kv_cache_dir.clone(), 256);
    let kv = engine.new_kv_cache();
    let scratch = engine.new_scratch(&pool);
    let use_speculative = matches!(cfg.mode, EngineMode::Speculative);

    let mut st = ServerState {
        engine,
        tokenizer,
        pool,
        kv,
        scratch,
        radix_kv,
        draft_runner: None,
        mode: cfg.mode,
        head_strategy: cfg.head_strategy,
        mode_name: cfg.mode_name,
        model_name,
        default_max_tokens: cfg.max_tokens,
        default_sampling: cfg.sampling.clone(),
        temp_explicit: true,
        use_speculative,
        security: ServerSecurity::default(),
        dynamic_models: Some(DynamicModelConfig {
            active_path: gguf.path.clone(),
            models_dir: cfg.models_dir.clone(),
            ctx_len: cfg.ctx_len,
            ram_budget_mb: cfg.ram_budget_mb,
            gpu_mode: cfg.gpu_mode,
            gpu_device: cfg.gpu_device,
            kv_cache_dir: cfg.kv_cache_dir.clone(),
        }),
        cool_ms: cfg.cool_ms,
    };

    let mut sampling = cfg.sampling;
    let mut max_tokens = cfg.max_tokens;
    let mut history: Vec<(String, String)> = Vec::new();
    let mut last_tg: Option<f64> = None;

    draw_header(&mut out, &st, last_tg, true)?;
    writeln!(
        out,
        "{FG_DIM}loaded {} in {:.0} ms · {} disk · {} RAM · ctx {} · {} threads{RESET}\n",
        short_name(&st.model_name),
        load_ms,
        format_mem_mib(active_disk_mib(&st)),
        format_mem_mib(current_rss_mib(&st)),
        st.engine.cfg.max_seq_len,
        st.pool.num_threads()
    )?;

    let stdin = io::stdin();
    let mut line_buf = String::new();
    loop {
        draw_prompt_hint(&mut out, &st, &sampling)?;
        line_buf.clear();
        if stdin.lock().read_line(&mut line_buf)? == 0 {
            writeln!(out)?;
            break;
        }
        let input = line_buf.trim().trim_start_matches('\u{feff}');
        if input.is_empty() {
            continue;
        }

        if let Some(cmd) = parse_tui_command(input) {
            match cmd {
                TuiCommand::Quit => break,
                TuiCommand::Clear => {
                    history.clear();
                    draw_header(&mut out, &st, last_tg, true)?;
                    writeln!(out, "{FG_DIM}session cleared{RESET}\n")?;
                }
                TuiCommand::Help => {
                    writeln!(out, "\n{FG_MUTED}Commands:{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/models{RESET}                     {FG_DIM}list discovered local GGUF models{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/model <name>{RESET}               {FG_DIM}switch active model live{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/pull <name|https://...>{RESET}    {FG_DIM}download & verify a GGUF model{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/thermal [perf|balanced|cool]{RESET} {FG_DIM}switch CPU thermal profile live{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/temp <0.0..2.0>{RESET}            {FG_DIM}set sampling temperature (0.0 = greedy){RESET}")?;
                    writeln!(out, "  {FG_TEXT}/max <tokens>{RESET}               {FG_DIM}set max tokens per turn{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/status{RESET}                     {FG_DIM}show real live engine & memory metrics{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/clear{RESET}                      {FG_DIM}start a fresh chat session{RESET}")?;
                    writeln!(out, "  {FG_TEXT}/quit{RESET}                       {FG_DIM}exit beebit tui{RESET}\n")?;
                }
                TuiCommand::Status => {
                    writeln!(out, "\n{FG_MUTED}Engine Status (live):{RESET}")?;
                    writeln!(
                        out,
                        "  model:   {} ({}, {} layers, ctx {})",
                        st.model_name, st.engine.cfg.arch, st.engine.cfg.num_layers, st.engine.cfg.max_seq_len
                    )?;
                    writeln!(
                        out,
                        "  backend: {} · mode={} · threads={}",
                        format_backend_short(&st.engine),
                        st.mode_name,
                        st.pool.num_threads()
                    )?;
                    writeln!(
                        out,
                        "  memory:  {} process RSS · {} layer RAM · {} disk",
                        format_mem_mib(current_rss_mib(&st)),
                        format_mem_mib(st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0)),
                        format_mem_mib(active_disk_mib(&st))
                    )?;
                    writeln!(
                        out,
                        "  thermal: {} (cool_ms={}) · temp={:.2} · max_tokens={} · turns={}\n",
                        st.pool.thermal_profile().as_str(),
                        st.cool_ms,
                        sampling.temperature,
                        max_tokens,
                        history.len() / 2
                    )?;
                }
                TuiCommand::ListModels => {
                    let models = st.list_available_models();
                    writeln!(out, "\n{FG_MUTED}Local GGUF Models ({}):{RESET}", models.len())?;
                    for (name, bytes, _, active) in &models {
                        let mark = if *active {
                            format!("{FG_AMBER}●{RESET}")
                        } else {
                            format!("{FG_DIM}○{RESET}")
                        };
                        writeln!(
                            out,
                            "  {mark} {:<36} {FG_DIM}{}{RESET}",
                            short_name(name),
                            format_mem_mib(*bytes as f64 / (1024.0 * 1024.0))
                        )?;
                    }
                    writeln!(out)?;
                }
                TuiCommand::SwitchModel(spec) => {
                    writeln!(out, "{FG_DIM}switching to '{spec}'...{RESET}")?;
                    out.flush()?;
                    if !st.matches_active_model(&spec) && st.find_local_model_path(&spec).is_none() {
                        writeln!(
                            out,
                            "{FG_MUTED}Model '{spec}' not found locally. Run /models or /pull {spec}.{RESET}\n"
                        )?;
                    } else {
                        match st.ensure_model_loaded(Some(&spec)) {
                            Ok(()) => {
                                history.clear();
                                last_tg = None;
                                draw_header(&mut out, &st, last_tg, false)?;
                                writeln!(
                                    out,
                                    "{FG_DIM}active: {} · {} RAM · {} disk{RESET}\n",
                                    short_name(&st.model_name),
                                    format_mem_mib(current_rss_mib(&st)),
                                    format_mem_mib(active_disk_mib(&st))
                                )?;
                            }
                            Err(e) => writeln!(out, "{FG_AMBER}switch error:{RESET} {e}\n")?,
                        }
                    }
                }
                TuiCommand::PullModel(spec) => {
                    let dest = cfg.models_dir.clone().unwrap_or_else(default_models_dir);
                    writeln!(out, "{FG_DIM}pulling '{spec}' into {}...{RESET}", dest.display())?;
                    out.flush()?;
                    match pull_model_with_opts(&spec, &dest, false, false) {
                        Ok(saved) => {
                            let sz = std::fs::metadata(&saved)
                                .map(|m| format_mem_mib(m.len() as f64 / (1024.0 * 1024.0)))
                                .unwrap_or_default();
                            let short = lookup_catalog(&spec)
                                .map(|c| c.name.to_string())
                                .or_else(|| saved.file_name().map(|s| s.to_string_lossy().into_owned()))
                                .unwrap_or(spec);
                            writeln!(
                                out,
                                "{FG_TEXT}ready:{RESET} {} ({sz}) — run {FG_TEXT}/model {short}{RESET}\n",
                                saved.display()
                            )?;
                        }
                        Err(e) => writeln!(out, "{FG_AMBER}pull error:{RESET} {e}\n")?,
                    }
                }
                TuiCommand::SetThermal(opt) => {
                    let next = match opt {
                        Some(ref name) => match ThermalProfile::parse(name) {
                            Some(p) => p,
                            None => {
                                writeln!(out, "{FG_AMBER}unknown thermal profile '{name}' (use perf|balanced|cool){RESET}\n")?;
                                continue;
                            }
                        },
                        None => match st.pool.thermal_profile() {
                            ThermalProfile::Performance => ThermalProfile::Balanced,
                            ThermalProfile::Balanced => ThermalProfile::Cool,
                            ThermalProfile::Cool => ThermalProfile::Performance,
                        },
                    };
                    st.pool.set_thermal_profile(next);
                    st.cool_ms = next.default_cool_ms();
                    writeln!(
                        out,
                        "{FG_DIM}thermal -> {} (cool_ms={}){RESET}\n",
                        next.as_str(),
                        st.cool_ms
                    )?;
                }
                TuiCommand::SetTemp(opt) => {
                    if let Some(t) = opt {
                        sampling.temperature = t;
                        if t <= 0.0 {
                            sampling.repeat_penalty = 1.0;
                        } else if sampling.top_k == 0 {
                            sampling.top_k = 40;
                            sampling.top_p = 0.9;
                            sampling.min_p = 0.05;
                            sampling.repeat_penalty = 1.1;
                        }
                        writeln!(out, "{FG_DIM}temperature -> {:.2}{RESET}\n", sampling.temperature)?;
                    } else {
                        writeln!(out, "{FG_DIM}temperature = {:.2}{RESET}\n", sampling.temperature)?;
                    }
                }
                TuiCommand::SetMaxTokens(opt) => {
                    if let Some(n) = opt {
                        max_tokens = n;
                    }
                    writeln!(out, "{FG_DIM}max_tokens = {max_tokens}{RESET}\n")?;
                }
                TuiCommand::Invalid(msg) => {
                    writeln!(out, "{FG_MUTED}{msg}{RESET}\n")?;
                }
                TuiCommand::Unknown(u) => {
                    writeln!(out, "{FG_MUTED}unknown command '{u}' — type /help{RESET}\n")?;
                }
            }
            continue;
        }

        // Append user message and trim oldest history turns if approaching context limit.
        history.push(("user".to_string(), input.to_string()));
        let mut prompt_ids = loop {
            let formatted = st.tokenizer.format_chat_messages(&st.engine.cfg.arch, &history);
            match prepare_prompt_ids(&st, &formatted, true) {
                Ok(ids) if ids.len() + 32 < st.engine.cfg.max_seq_len || history.len() <= 1 => {
                    break ids;
                }
                _ if history.len() >= 3 => {
                    history.drain(0..2);
                }
                Ok(ids) => break ids,
                Err(msg) => {
                    writeln!(out, "{FG_AMBER}error:{RESET} {msg}\n")?;
                    history.pop();
                    break Vec::new();
                }
            }
        };
        if prompt_ids.is_empty() {
            continue;
        }
        // Cap if single turn still exceeds ctx
        if prompt_ids.len() >= st.engine.cfg.max_seq_len {
            let keep = st.engine.cfg.max_seq_len.saturating_sub(16);
            prompt_ids = prompt_ids[prompt_ids.len() - keep..].to_vec();
        }

        writeln!(out)?;
        // OpenCode-style warm-amber left rail for the active streaming response
        write!(out, "{FG_AMBER}│{RESET} {FG_TEXT}")?;
        out.flush()?;

        let mut in_code_fence = false;
        let mut line_acc = String::new();
        let gen_res = generate_streamed(&mut st, &prompt_ids, max_tokens, sampling.clone(), |piece| {
            for ch in piece.chars() {
                if ch == '\n' {
                    if line_acc.trim_start().starts_with("```") {
                        in_code_fence = !in_code_fence;
                        if in_code_fence {
                            writeln!(out, "{RESET}")?;
                            write!(out, "{FG_AMBER}│{RESET} {FG_RULE}┌─{RESET}\n{FG_AMBER}│{RESET} {FG_RULE}│{RESET} {FG_CODE}")?;
                        } else {
                            writeln!(out, "{RESET}")?;
                            write!(out, "{FG_AMBER}│{RESET} {FG_RULE}└─{RESET}\n{FG_AMBER}│{RESET} {FG_TEXT}")?;
                        }
                    } else if in_code_fence {
                        write!(out, "\n{FG_AMBER}│{RESET} {FG_RULE}│{RESET} {FG_CODE}")?;
                    } else {
                        write!(out, "\n{FG_AMBER}│{RESET} {FG_TEXT}")?;
                    }
                    line_acc.clear();
                } else {
                    line_acc.push(ch);
                    write!(out, "{ch}")?;
                }
            }
            out.flush()
        });

        match gen_res {
            Ok(res) => {
                writeln!(out, "{RESET}")?;
                last_tg = if res.tok_s > 0.0 { Some(res.tok_s) } else { last_tg };
                let stats_line = format_telemetry_line(
                    res.pp_tok_s,
                    res.tok_s,
                    res.ttft_ms,
                    res.completion_tokens,
                    res.rss_mb,
                    res.cached_tokens,
                );
                writeln!(out, "  {FG_DIM}{stats_line}{RESET}\n")?;
                out.flush()?;
                history.push(("assistant".to_string(), res.text));
            }
            Err(e) => {
                writeln!(out, "{RESET}\n{FG_AMBER}generation error:{RESET} {e}\n")?;
                history.pop();
            }
        }
    }

    Ok(())
}
