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
use crate::pull::{default_models_dir, lookup_catalog, pull_model_with_opts, MODEL_CATALOG};
use crate::engine::{EngineMode, Engine};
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

/// Commands offered by Tab completion (a trailing space means the command takes an argument).
const TUI_COMMANDS: &[&str] =
    &["/model ", "/models", "/pull ", "/thermal ", "/temp ", "/max ", "/status", "/clear", "/help", "/quit"];

/// Tab completion candidates for the typed text, sorted: commands, then model names after
/// `/model `, catalog names after `/pull `, and profiles after `/thermal `.
pub fn tui_completions(text: &str, models: &[String]) -> Vec<String> {
    if !text.starts_with('/') {
        return Vec::new();
    }
    let mut out: Vec<String> = match text.split_once(' ') {
        None => {
            let t = text.to_ascii_lowercase();
            TUI_COMMANDS.iter().filter(|c| c.starts_with(&t)).map(|c| c.to_string()).collect()
        }
        Some((cmd, arg)) => {
            let pool: Vec<String> = match cmd.to_ascii_lowercase().as_str() {
                "/model" | "/m" => models.to_vec(),
                "/pull" => MODEL_CATALOG.iter().map(|e| e.name.to_string()).collect(),
                "/thermal" | "/power" => ["performance", "balanced", "cool"].map(String::from).to_vec(),
                _ => return Vec::new(),
            };
            let a = arg.trim_start().to_lowercase();
            pool.into_iter()
                .filter(|m| m.to_lowercase().starts_with(&a))
                .map(|m| format!("{cmd} {m}"))
                .collect()
        }
    };
    out.sort();
    out.dedup();
    out
}

/// One Tab press: the first press offers the first candidate; pressing Tab again on the text it
/// produced moves to the next candidate. `None` when nothing matches.
fn tab_step(typed: &str, cycle: &mut Option<(String, Vec<String>, usize)>, models: &dyn Fn() -> Vec<String>) -> Option<String> {
    let next = match cycle {
        Some((shown, cands, i)) if shown == typed => {
            *i = (*i + 1) % cands.len();
            Some(cands[*i].clone())
        }
        _ => {
            let cands = tui_completions(typed, &models());
            let first = cands.first().cloned();
            *cycle = first.as_ref().map(|_| (String::new(), cands, 0));
            first
        }
    };
    if let (Some(t), Some(c)) = (&next, cycle.as_mut()) {
        c.0 = t.clone();
    }
    next
}

/// Reads one input line. In a Windows console, Tab completes commands and model names the way
/// cmd.exe does (the console keeps its own line editing, history and Unicode input). In a Linux
/// terminal a small raw-mode editor gives Tab, Backspace, Ctrl+U, Ctrl+C / Ctrl+D. Pressing Tab
/// again cycles through the matches. Piped input and other systems: a plain line read. `None` at end of input.
fn read_input_line(models: &dyn Fn() -> Vec<String>) -> io::Result<Option<String>> {
    #[cfg(windows)]
    if let Some(r) = win_console_line::read(models) {
        return r;
    }
    #[cfg(target_os = "linux")]
    if let Some(r) = linux_console_line::read(models) {
        return r;
    }
    let _ = models;
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(line))
}

#[cfg(windows)]
mod win_console_line {
    use std::ffi::c_void;
    use std::io::{self, Write};

    #[repr(C)]
    struct ReadControl {
        n_length: u32,
        n_initial_chars: u32,
        ctrl_wakeup_mask: u32,
        control_key_state: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Coord {
        x: i16,
        y: i16,
    }
    #[repr(C)]
    struct ScreenInfo {
        size: Coord,
        cursor: Coord,
        attributes: u16,
        window: [i16; 4],
        max_window: Coord,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(n: u32) -> *mut c_void;
        fn GetConsoleMode(h: *mut c_void, mode: *mut u32) -> i32;
        fn ReadConsoleW(h: *mut c_void, buf: *mut c_void, n: u32, read: *mut u32, ctrl: *mut ReadControl) -> i32;
        fn GetConsoleScreenBufferInfo(h: *mut c_void, info: *mut c_void) -> i32;
        fn SetConsoleCursorPosition(h: *mut c_void, pos: Coord) -> i32;
    }
    const STD_INPUT: u32 = -10i32 as u32;
    const STD_OUTPUT: u32 = -11i32 as u32;
    const TAB: u16 = 9;

    /// `None` when input is not an interactive console (piped input uses the plain reader).
    pub fn read(models: &dyn Fn() -> Vec<String>) -> Option<io::Result<Option<String>>> {
        // SAFETY: plain Win32 console calls on the process's own standard handles; every
        // pointer refers to a live local buffer of the stated size.
        unsafe {
            let (hin, hout) = (GetStdHandle(STD_INPUT), GetStdHandle(STD_OUTPUT));
            let mut mode = 0u32;
            if GetConsoleMode(hin, &mut mode) == 0 {
                return None;
            }
            let mut info: ScreenInfo = std::mem::zeroed();
            let start = (GetConsoleScreenBufferInfo(hout, (&mut info as *mut ScreenInfo).cast()) != 0).then_some(info.cursor);
            let mut text: Vec<u16> = Vec::new();
            // (text shown after the last Tab, its candidates, index) for cycling.
            let mut cycle: Option<(String, Vec<String>, usize)> = None;
            let mut buf = vec![0u16; 32 * 1024];
            loop {
                buf[..text.len()].copy_from_slice(&text);
                let mut ctrl = ReadControl {
                    n_length: std::mem::size_of::<ReadControl>() as u32,
                    n_initial_chars: text.len() as u32,
                    ctrl_wakeup_mask: 1 << TAB,
                    control_key_state: 0,
                };
                let mut n = 0u32;
                if ReadConsoleW(hin, buf.as_mut_ptr().cast(), buf.len() as u32, &mut n, &mut ctrl) == 0 {
                    return Some(Err(io::Error::last_os_error()));
                }
                let got = &buf[..n as usize];
                if got.is_empty() {
                    return Some(Ok(None));
                }
                let Some(tab) = got.iter().position(|&c| c == TAB) else {
                    return Some(Ok(Some(String::from_utf16_lossy(got))));
                };
                let typed = String::from_utf16_lossy(&got[..tab]);
                let rest = String::from_utf16_lossy(&got[tab + 1..]);
                let new_text = match super::tab_step(&typed, &mut cycle, models) {
                    Some(t) => format!("{t}{rest}"),
                    None => format!("{typed}{rest}"),
                };
                // Redraw the input line from where it started.
                let mut out = io::stdout();
                if let Some(pos) = start {
                    SetConsoleCursorPosition(hout, pos);
                    let _ = write!(out, "{}", " ".repeat(got.len() + 8));
                    let _ = out.flush();
                    SetConsoleCursorPosition(hout, pos);
                }
                let _ = write!(out, "{new_text}");
                let _ = out.flush();
                text = new_text.encode_utf16().collect();
                text.truncate(buf.len() - 1);
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_console_line {
    use std::io::{self, Read, Write};

    /// glibc / musl `struct termios` on Linux.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Termios {
        iflag: u32,
        oflag: u32,
        cflag: u32,
        lflag: u32,
        line: u8,
        cc: [u8; 32],
        ispeed: u32,
        ospeed: u32,
    }
    extern "C" {
        fn tcgetattr(fd: i32, t: *mut Termios) -> i32;
        fn tcsetattr(fd: i32, action: i32, t: *const Termios) -> i32;
        fn isatty(fd: i32) -> i32;
    }
    const ISIG: u32 = 0o1;
    const ICANON: u32 = 0o2;
    const ECHO: u32 = 0o10;
    const VTIME: usize = 5;
    const VMIN: usize = 6;

    /// Puts the terminal back as it was, also on an early return or error.
    struct Restore(Termios);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: restores the attributes read from the same descriptor.
            unsafe {
                tcsetattr(0, 0, &self.0);
            }
        }
    }

    /// `None` when stdin is not a terminal (piped input uses the plain reader).
    pub fn read(models: &dyn Fn() -> Vec<String>) -> Option<io::Result<Option<String>>> {
        // SAFETY: termios calls on stdin with a correctly sized, initialised struct.
        let restore = unsafe {
            if isatty(0) == 0 {
                return None;
            }
            let mut t: Termios = std::mem::zeroed();
            if tcgetattr(0, &mut t) != 0 {
                return None;
            }
            let mut raw = t;
            // Ctrl+C arrives as a byte while we read, so the terminal is always restored.
            raw.lflag &= !(ICANON | ECHO | ISIG);
            raw.cc[VMIN] = 1;
            raw.cc[VTIME] = 0;
            if tcsetattr(0, 0, &raw) != 0 {
                return None;
            }
            Restore(t)
        };
        let r = edit(models);
        drop(restore);
        Some(r)
    }

    fn erase(out: &mut impl Write, text: &str) -> io::Result<()> {
        let n = text.chars().count();
        if n > 0 {
            write!(out, "\x1b[{n}D")?;
        }
        write!(out, "\x1b[K")
    }

    fn edit(models: &dyn Fn() -> Vec<String>) -> io::Result<Option<String>> {
        let mut out = io::stdout();
        let mut input = io::stdin().lock();
        let mut text = String::new();
        let mut utf8: Vec<u8> = Vec::new();
        let mut cycle: Option<(String, Vec<String>, usize)> = None;
        let mut b = [0u8; 1];
        loop {
            if input.read(&mut b)? == 0 {
                return Ok(if text.is_empty() { None } else { Some(text) });
            }
            match b[0] {
                b'\r' | b'\n' => {
                    writeln!(out)?;
                    return Ok(Some(text));
                }
                3 => {
                    writeln!(out)?;
                    return Ok(None); // Ctrl+C: leave like /quit
                }
                4 if text.is_empty() => return Ok(None), // Ctrl+D on an empty line
                9 => {
                    if let Some(t) = super::tab_step(&text, &mut cycle, models) {
                        erase(&mut out, &text)?;
                        write!(out, "{t}")?;
                        text = t;
                    }
                }
                0x7f | 8 => {
                    if text.pop().is_some() {
                        write!(out, "\x08 \x08")?;
                    }
                    cycle = None;
                }
                21 => {
                    erase(&mut out, &text)?; // Ctrl+U
                    text.clear();
                    cycle = None;
                }
                0x1b => {
                    // Arrow and function keys: skip the whole escape sequence.
                    if input.read(&mut b)? == 1 && (b[0] == b'[' || b[0] == b'O') {
                        while input.read(&mut b)? == 1 && !(0x40..=0x7e).contains(&b[0]) {}
                    }
                }
                c if c < 0x20 => {}
                c => {
                    utf8.push(c);
                    match std::str::from_utf8(&utf8) {
                        Ok(s) => {
                            text.push_str(s);
                            write!(out, "{s}")?;
                            utf8.clear();
                            cycle = None;
                        }
                        Err(e) if e.error_len().is_some() => utf8.clear(),
                        Err(_) => {} // wait for the rest of a multi-byte letter
                    }
                }
            }
            out.flush()?;
        }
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
            fn GetConsoleScreenBufferInfo(handle: *mut core::ffi::c_void, info: *mut core::ffi::c_void) -> i32;
        }
        unsafe {
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut info: ConsoleScreenBufferInfo = std::mem::zeroed();
            if GetConsoleScreenBufferInfo(h, (&mut info as *mut ConsoleScreenBufferInfo).cast()) != 0 {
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
    let engine = Engine::load_with_gpu(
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
    engine.preload_experts(&gguf.path, cfg.kv_cache_dir.as_deref());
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
        st.pool.active_threads()
    )?;

    loop {
        draw_prompt_hint(&mut out, &st, &sampling)?;
        let models = || st.list_available_models().into_iter().map(|m| m.0).collect::<Vec<String>>();
        let Some(line_buf) = read_input_line(&models)? else {
            writeln!(out)?;
            break;
        };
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
                    writeln!(out, "  {FG_TEXT}/quit{RESET}                       {FG_DIM}exit beebit tui{RESET}")?;
                    writeln!(out, "  {FG_DIM}Tab completes commands and model names (Tab again for the next match).{RESET}\n")?;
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
                        st.pool.active_threads()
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
            match prepare_prompt_ids(&mut st, &formatted, true) {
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
                if !res.complete {
                    let why = if res.completion_tokens >= max_tokens { "the token limit" } else { "the end of the context" };
                    writeln!(out, "  {FG_AMBER}reply cut at {why}{RESET}\n")?;
                }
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
