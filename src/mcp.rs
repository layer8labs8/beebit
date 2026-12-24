//! Native, zero-dependency Model Context Protocol (MCP) server for BeeBit.
//!
//! Exposes local GGUF inference to AI assistants (Antigravity, Claude Desktop, Claude Code,
//! Cursor, VS Code) over:
//! - **Stdio transport** (`beebit mcp`): newline-delimited JSON-RPC 2.0 on stdin/stdout (logs on stderr).
//! - **Streamable HTTP transport** (`POST /mcp` in `beebit serve`): shares the active server engine.

use crate::fast_head::LmHeadStrategy;
use crate::gguf::GgufFile;
use crate::gpu::GpuLayersMode;
use crate::pull::{default_models_dir, discover_local_models, lookup_catalog, resolve_model_spec};
use crate::engine::{EngineMode, ModelConfig, Engine};
use crate::radix_kv::RadixKvCache;
use crate::sampler::SamplingParams;
use crate::server::{generate_streamed, json_escape, prepare_prompt_ids, ServerSecurity, ServerState};
use crate::threadpool::SubCorePool;
use crate::tokenizer::BpeTokenizer;
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];

// ============================================================================
// Zero-Dependency Recursive-Descent JSON Parser
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64, String),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(v, _) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(v, raw) if *v >= 0.0 && v.is_finite() => {
                raw.parse::<u64>().ok().or_else(|| {
                    if v.fract() == 0.0 && *v <= (u64::MAX as f64) {
                        Some(*v as u64)
                    } else {
                        None
                    }
                })
            }
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    /// Serializes a JSON-RPC `id` (`String` or integer/number). Returns `None` for missing or `null`.
    pub fn to_raw_id(&self) -> Option<String> {
        match self {
            JsonValue::Null => None,
            JsonValue::Str(s) => Some(format!("\"{}\"", json_escape(s))),
            JsonValue::Number(_, raw) => Some(raw.clone()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > 64 {
            return Err("JSON nesting depth exceeds 64".to_string());
        }
        let Some(b) = self.peek() else {
            return Err("Unexpected end of JSON".to_string());
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err("Invalid literal".to_string())
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err("Invalid literal".to_string())
                }
            }
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    Err("Invalid literal".to_string())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!("Unexpected byte 0x{other:02x} at offset {}", self.pos)),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(format!("Expected object string key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after key at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("Expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("Expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err("Unterminated JSON escape".to_string());
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined =
                                        0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                        continue;
                                    }
                                }
                            }
                            out.push('\u{FFFD}');
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        } else {
                            out.push('\u{FFFD}');
                        }
                    }
                    other => return Err(format!("Invalid escape '\\{}'", other as char)),
                }
            } else if b < 0x20 {
                return Err("Unescaped control byte in JSON string".to_string());
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?;
                let ch = s.chars().next().ok_or_else(|| "Unexpected EOF".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "Truncated \\uXXXX escape".to_string())?;
        let hex = std::str::from_utf8(slice).map_err(|_| "Invalid \\uXXXX UTF-8".to_string())?;
        let val = u16::from_str_radix(hex, 16).map_err(|_| format!("Invalid \\uXXXX hex '{hex}'"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'0') {
            self.pos += 1;
        } else if matches!(self.bytes.get(self.pos), Some(b'1'..=b'9')) {
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        } else {
            return Err(format!("Invalid JSON number at offset {start}"));
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(format!("Invalid JSON fraction at offset {}", self.pos));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(format!("Invalid JSON exponent at offset {}", self.pos));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in number".to_string())?
            .to_string();
        let val = raw
            .parse::<f64>()
            .map_err(|_| format!("Invalid JSON number '{raw}'"))?;
        if !val.is_finite() {
            return Err("JSON number out of f64 range".to_string());
        }
        Ok(JsonValue::Number(val, raw))
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut p = JsonParser::new(input);
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("Trailing characters at offset {}", p.pos));
    }
    Ok(val)
}

// ============================================================================
// MCP Configuration, State & Shared Protocol Logic
// ============================================================================

#[derive(Clone)]
pub struct McpConfig {
    pub default_model: Option<String>,
    pub models_dir: Option<PathBuf>,
    /// 0: found by the pool while writing.
    pub threads: usize,
    pub ctx_len: usize,
    pub ram_budget_mb: Option<usize>,
    pub mode: EngineMode,
    pub head_strategy: LmHeadStrategy,
    pub mode_name: String,
    pub gpu_mode: GpuLayersMode,
    pub gpu_device: Option<usize>,
    pub kv_cache_dir: Option<PathBuf>,
    pub preload: bool,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            default_model: None,
            models_dir: None,
            threads: 0,
            ctx_len: crate::engine::AUTO_CONTEXT,
            ram_budget_mb: None,
            mode: EngineMode::Turbo,
            head_strategy: LmHeadStrategy::SubspaceTopK(512),
            mode_name: "turbo-dense".to_string(),
            gpu_mode: GpuLayersMode::Auto,
            gpu_device: None,
            kv_cache_dir: Some(default_models_dir().join(".beekv")),
            preload: false,
        }
    }
}

struct LoadedMcpModel {
    resolved_path: PathBuf,
    state: ServerState,
}

pub struct McpServer {
    config: McpConfig,
    loaded: Option<LoadedMcpModel>,
}

impl McpServer {
    pub fn new(config: McpConfig) -> Self {
        Self {
            config,
            loaded: None,
        }
    }

    /// Eagerly loads the default (or first discovered) model before entering the stdio loop.
    pub fn preload_default(&mut self) -> Result<String, String> {
        let path = self.select_target_model_path(None)?;
        self.ensure_loaded(&path)?;
        Ok(path.display().to_string())
    }

    fn resolve_explicit(&self, spec: &str) -> Result<PathBuf, String> {
        let resolved = resolve_model_spec(spec, self.config.models_dir.as_deref());
        let p = PathBuf::from(&resolved);
        if p.exists() && p.is_file() {
            Ok(std::fs::canonicalize(&p).unwrap_or(p))
        } else {
            Err(format!(
                "Model '{spec}' not found locally. Pass a valid GGUF path or pull one first (e.g. `beebit pull qwen3-0.6b`)."
            ))
        }
    }

    fn select_target_model_path(&self, requested: Option<&str>) -> Result<PathBuf, String> {
        if let Some(spec) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            return self.resolve_explicit(spec);
        }
        if let Some(ref loaded) = self.loaded {
            return Ok(loaded.resolved_path.clone());
        }
        if let Some(ref def_spec) = self.config.default_model {
            return self.resolve_explicit(def_spec);
        }
        let discovered = discover_local_models(self.config.models_dir.as_deref());
        if let Some((_, _, p)) = discovered
            .iter()
            .find(|(short, _, _)| *short == Some("qwen3-0.6b"))
            .or_else(|| discovered.first())
        {
            return Ok(std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
        }
        Err("No GGUF model loaded or found in models directories. Pass `model` (e.g. 'qwen3-0.6b' or full .gguf path).".to_string())
    }

    fn ensure_loaded(&mut self, path: &Path) -> Result<&mut ServerState, String> {
        let same = self
            .loaded
            .as_ref()
            .is_some_and(|m| m.resolved_path == path);
        if !same {
            self.loaded = None;
            let t0 = Instant::now();
            let gguf = GgufFile::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
            let tokenizer = BpeTokenizer::from_gguf(&gguf)
                .map_err(|e| format!("Failed to load tokenizer from {}: {e}", path.display()))?;
            let pool = SubCorePool::new(self.config.threads);
            let engine = Engine::load_with_gpu(
                &gguf,
                &pool,
                self.config.mode,
                self.config.ctx_len,
                self.config.ram_budget_mb,
                self.config.gpu_mode,
                self.config.gpu_device,
            )
            .map_err(|e| format!("Failed to build engine for {}: {e}", path.display()))?;
            let model_name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            eprintln!(
                "[BeeBit MCP] Loaded {model_name} ({}, {:.1} MiB CPU RAM) in {:.1} ms",
                engine.cfg.arch,
                engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let radix_kv = RadixKvCache::new(
                &gguf.path,
                &engine.cfg,
                self.config.kv_cache_dir.clone(),
                256,
            );
            engine.preload_experts(&gguf.path, self.config.kv_cache_dir.as_deref());
            let kv = engine.new_kv_cache();
            let scratch = engine.new_scratch(&pool);
            let use_speculative = matches!(self.config.mode, EngineMode::Speculative);
            let state = ServerState {
                engine,
                tokenizer,
                pool,
                kv,
                scratch,
                radix_kv,
                draft_runner: None,
                mode: self.config.mode,
                head_strategy: self.config.head_strategy,
                mode_name: self.config.mode_name.clone(),
                model_name,
                default_max_tokens: 256,
                default_sampling: SamplingParams::greedy(),
                temp_explicit: true,
                use_speculative,
                security: ServerSecurity::default(),
                dynamic_models: None,
                cool_ms: 0,
            };
            self.loaded = Some(LoadedMcpModel {
                resolved_path: path.to_path_buf(),
                state,
            });
        }
        Ok(&mut self.loaded.as_mut().expect("just loaded").state)
    }

    /// Processes a single JSON-RPC 2.0 line/body for stdio `beebit mcp`.
    /// Returns `None` for notifications (no response should be sent).
    pub fn handle_message(&mut self, line: &str) -> Option<String> {
        handle_jsonrpc_message(line, &mut StdioMcpTarget { server: self })
    }
}

/// Processes a single JSON-RPC 2.0 body on `beebit serve`'s `POST /mcp` endpoint.
pub(crate) fn handle_http_mcp_with_server_state(
    body: &str,
    state: &mut ServerState,
) -> Option<String> {
    handle_jsonrpc_message(body, &mut HttpMcpTarget { state })
}

/// Runs the MCP server over stdin/stdout (newline-delimited JSON-RPC 2.0).
pub fn run_mcp_stdio(config: McpConfig) -> io::Result<()> {
    let preload = config.preload;
    let mut server = McpServer::new(config);
    if preload {
        match server.preload_default() {
            Ok(p) => eprintln!("[BeeBit MCP] Preloaded model: {p}"),
            Err(err) => eprintln!("[BeeBit MCP] Warning: preload skipped ({err})"),
        }
    } else {
        eprintln!("[BeeBit MCP] Ready on stdio (lazy-load mode; 0 MiB RAM until first inference)");
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = server.handle_message(trimmed) {
            out.write_all(resp.as_bytes())?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(())
}

// ============================================================================
// Shared Protocol Dispatcher across Stdio and Streamable HTTP
// ============================================================================

trait McpTarget {
    fn list_models_text(&self) -> String;
    fn resolve_info_path(&self, spec: &str) -> Result<PathBuf, String>;
    fn tokenize_text(&self, text: &str, model_spec: Option<&str>) -> Result<String, String>;
    fn generate_text(
        &mut self,
        model_spec: Option<&str>,
        prompt: &str,
        system: Option<&str>,
        use_chat: bool,
        max_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<(String, String), String>;
    fn unload_text(&mut self) -> String;
}

struct StdioMcpTarget<'a> {
    server: &'a mut McpServer,
}

impl McpTarget for StdioMcpTarget<'_> {
    fn list_models_text(&self) -> String {
        let discovered = discover_local_models(self.server.config.models_dir.as_deref());
        let mut out = String::new();
        if let Some(ref loaded) = self.server.loaded {
            let st = &loaded.state;
            out.push_str(&format!(
                "Active loaded model: {} (arch={}, mode={}, layer_ram={:.1} MiB, ctx={})\n",
                st.model_name,
                st.engine.cfg.arch,
                st.mode_name,
                st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
                st.engine.cfg.max_seq_len
            ));
        } else {
            out.push_str("Active loaded model: <none (lazy-load ready, 0 MiB RAM)>\n");
        }
        if discovered.is_empty() {
            out.push_str("Local GGUF models: <none found>. Run `beebit pull qwen3-0.6b` or pass a full .gguf path.");
        } else {
            out.push_str(&format!("Discovered local GGUF models ({}):\n", discovered.len()));
            for (short, bytes, path) in &discovered {
                let mib = *bytes as f64 / (1024.0 * 1024.0);
                let tag = short.unwrap_or("-");
                out.push_str(&format!("- [{}] {:.1} MiB | {}\n", tag, mib, path.display()));
            }
        }
        out.trim_end().to_string()
    }

    fn resolve_info_path(&self, spec: &str) -> Result<PathBuf, String> {
        self.server.resolve_explicit(spec)
    }

    fn tokenize_text(&self, text: &str, model_spec: Option<&str>) -> Result<String, String> {
        let target = self.server.select_target_model_path(model_spec)?;
        if let Some(ref loaded) = self.server.loaded {
            if loaded.resolved_path == target {
                let ids = loaded.state.tokenizer.encode(text);
                return Ok(format_tokenize_result(&loaded.state.model_name, &ids));
            }
        }
        let gguf = GgufFile::open(&target).map_err(|e| format!("Failed to open {}: {e}", target.display()))?;
        let tok = BpeTokenizer::from_gguf(&gguf)
            .map_err(|e| format!("Failed to read tokenizer from {}: {e}", target.display()))?;
        let name = target
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| target.display().to_string());
        let ids = tok.encode(text);
        Ok(format_tokenize_result(&name, &ids))
    }

    fn generate_text(
        &mut self,
        model_spec: Option<&str>,
        prompt: &str,
        system: Option<&str>,
        use_chat: bool,
        max_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<(String, String), String> {
        let target = self.server.select_target_model_path(model_spec)?;
        let st = self.server.ensure_loaded(&target)?;
        run_mcp_generation(st, prompt, system, use_chat, max_tokens, sampling)
    }

    fn unload_text(&mut self) -> String {
        if let Some(prev) = self.server.loaded.take() {
            let freed_mb = prev.state.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0);
            format!(
                "Unloaded '{}' cleanly (freed {:.1} MiB CPU layer RAM).",
                prev.state.model_name, freed_mb
            )
        } else {
            "No model was loaded (0 MiB resident).".to_string()
        }
    }
}

struct HttpMcpTarget<'a> {
    state: &'a mut ServerState,
}

impl HttpMcpTarget<'_> {
    fn verify_requested_model(&self, model_spec: Option<&str>) -> Result<(), String> {
        let Some(spec) = model_spec.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let mapped = lookup_catalog(spec).map(|c| c.filename).unwrap_or(spec);
        let req_name = Path::new(mapped)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| mapped.to_string());
        if self.state.model_name.eq_ignore_ascii_case(spec)
            || self.state.model_name.eq_ignore_ascii_case(&req_name)
        {
            Ok(())
        } else {
            Err(format!(
                "`beebit serve` is bound to model '{}'; requested '{}' does not match. Omit `model` to use the active server model, or run stdio `beebit mcp` for multi-model switching.",
                self.state.model_name, spec
            ))
        }
    }
}

impl McpTarget for HttpMcpTarget<'_> {
    fn list_models_text(&self) -> String {
        let discovered = discover_local_models(None);
        let mut out = format!(
            "Active HTTP server model: {} (arch={}, mode={}, layer_ram={:.1} MiB, ctx={})\n",
            self.state.model_name,
            self.state.engine.cfg.arch,
            self.state.mode_name,
            self.state.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
            self.state.engine.cfg.max_seq_len
        );
        if !discovered.is_empty() {
            out.push_str(&format!("Discovered local GGUF models ({}):\n", discovered.len()));
            for (short, bytes, path) in &discovered {
                let mib = *bytes as f64 / (1024.0 * 1024.0);
                out.push_str(&format!("- [{}] {:.1} MiB | {}\n", short.unwrap_or("-"), mib, path.display()));
            }
        }
        out.trim_end().to_string()
    }

    fn resolve_info_path(&self, spec: &str) -> Result<PathBuf, String> {
        if let Some(p) = self.state.find_local_model_path(spec) {
            return Ok(p);
        }
        Err(format!(
            "Model '{spec}' not found among discovered local models."
        ))
    }

    fn tokenize_text(&self, text: &str, model_spec: Option<&str>) -> Result<String, String> {
        if model_spec.map(str::trim).filter(|s| !s.is_empty()).is_some()
            && self.verify_requested_model(model_spec).is_err()
        {
            let target = self.resolve_info_path(model_spec.unwrap_or_default())?;
            let gguf = GgufFile::open(&target).map_err(|e| format!("Failed to open {}: {e}", target.display()))?;
            let tok = BpeTokenizer::from_gguf(&gguf)
                .map_err(|e| format!("Failed to read tokenizer: {e}"))?;
            let name = target
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| target.display().to_string());
            let ids = tok.encode(text);
            return Ok(format_tokenize_result(&name, &ids));
        }
        let ids = self.state.tokenizer.encode(text);
        Ok(format_tokenize_result(&self.state.model_name, &ids))
    }

    fn generate_text(
        &mut self,
        model_spec: Option<&str>,
        prompt: &str,
        system: Option<&str>,
        use_chat: bool,
        max_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<(String, String), String> {
        if let Some(spec) = model_spec.map(str::trim).filter(|s| !s.is_empty()) {
            if !self.state.matches_active_model(spec) {
                if self.state.dynamic_models.is_some() && self.state.find_local_model_path(spec).is_some() {
                    self.state.ensure_model_loaded(Some(spec))?;
                } else {
                    self.verify_requested_model(Some(spec))?;
                }
            }
        }
        run_mcp_generation(self.state, prompt, system, use_chat, max_tokens, sampling)
    }

    fn unload_text(&mut self) -> String {
        format!(
            "HTTP server keeps bound model '{}' loaded while `beebit serve` is running.",
            self.state.model_name
        )
    }
}

fn format_tokenize_result(model_name: &str, ids: &[u32]) -> String {
    let preview: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
    format!(
        "model: {model_name}\ntoken_count: {}\ntoken_ids: [{}]",
        ids.len(),
        preview.join(", ")
    )
}

fn inspect_gguf_info(path: &Path) -> Result<String, String> {
    let file_len = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat {}: {e}", path.display()))?
        .len();
    let gguf = GgufFile::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let cfg = ModelConfig::from_gguf(&gguf, 2048)
        .map_err(|e| format!("Unsupported or invalid model config in {}: {e}", path.display()))?;
    let mut by_type: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for t in gguf.tensors.values() {
        let e = by_type.entry(format!("{:?}", t.ggml_type)).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.byte_len;
    }
    let quant_summary: Vec<String> = by_type
        .iter()
        .map(|(k, (cnt, bytes))| format!("{k}: {cnt} ({:.1} MiB)", *bytes as f64 / (1024.0 * 1024.0)))
        .collect();
    let tied = if gguf.tensors.contains_key("output.weight") {
        "untied (separate output.weight)"
    } else {
        "tied to token_embd.weight"
    };
    Ok(format!(
        "file: {}\nfile_size_mib: {:.2}\narch: {}\nlayers: {}\nhidden_size: {}\nintermediate_size: {}\nheads: {} (kv_heads: {}, head_dim: {})\nvocab_size: {}\nactivation: {}\nlm_head: {}\nquants: {}",
        {
            // Windows `canonicalize` adds the verbatim `\\?\` prefix; hide it from users.
            let shown = path.display().to_string();
            shown.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(shown)
        },
        file_len as f64 / (1024.0 * 1024.0),
        cfg.arch,
        cfg.num_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        if cfg.is_relu2 { "ReLU^2" } else { "SwiGLU" },
        tied,
        quant_summary.join(", ")
    ))
}

fn run_mcp_generation(
    st: &mut ServerState,
    prompt: &str,
    system: Option<&str>,
    use_chat: bool,
    max_tokens: usize,
    sampling: SamplingParams,
) -> Result<(String, String), String> {
    let formatted = if use_chat {
        let mut msgs: Vec<(String, String)> = Vec::new();
        if let Some(sys) = system.map(str::trim).filter(|s| !s.is_empty()) {
            msgs.push(("system".to_string(), sys.to_string()));
        }
        msgs.push(("user".to_string(), prompt.to_string()));
        st.tokenizer.format_chat_messages(&st.engine.cfg.arch, &msgs)
    } else {
        prompt.to_string()
    };
    let prompt_ids = prepare_prompt_ids(st, &formatted, use_chat)?;
    let res = generate_streamed(st, &prompt_ids, max_tokens, sampling, |_| Ok(()))
        .map_err(|e| format!("Inference failed: {e}"))?;
    let backend = if let Some(ref gname) = st.engine.gpu_device_name {
        format!("GPU={gname}")
    } else if crate::simd::has_avx512_vnni() {
        "CPU AVX-512 VNNI".to_string()
    } else if crate::simd::has_avx2_fma_f16c() {
        "CPU AVX2".to_string()
    } else if crate::simd::has_neon() {
        "CPU NEON".to_string()
    } else {
        "CPU Scalar".to_string()
    };
    let stats = format!(
        "[beebit] model={} | arch={} | backend={} | mode={} | prompt_tokens={} (cached={}) | completion_tokens={} | ttft={:.1} ms | speed={:.2} tok/s | layer_ram={:.1} MiB{}",
        st.model_name,
        st.engine.cfg.arch,
        backend,
        st.mode_name,
        res.prompt_tokens,
        res.cached_tokens,
        res.completion_tokens,
        res.ttft_ms,
        res.tok_s,
        st.engine.resident_layer_bytes as f64 / (1024.0 * 1024.0),
        if res.complete { "" } else { " | the reply was cut at the token limit or the end of the context" }
    );
    Ok((res.text, stats))
}

fn handle_jsonrpc_message(raw: &str, target: &mut dyn McpTarget) -> Option<String> {
    let root = match parse_json(raw) {
        Ok(v) => v,
        Err(err) => return Some(jsonrpc_error("null", -32700, &format!("Parse error: {err}"))),
    };
    // JSON-RPC batch: answer every request in one array (notifications produce no entry).
    if let JsonValue::Array(items) = &root {
        if items.is_empty() {
            return Some(jsonrpc_error("null", -32600, "Invalid Request: empty batch"));
        }
        let replies: Vec<String> = items.iter().filter_map(|m| handle_jsonrpc_value(m, target)).collect();
        return (!replies.is_empty()).then(|| format!("[{}]", replies.join(",")));
    }
    handle_jsonrpc_value(&root, target)
}

fn handle_jsonrpc_value(root: &JsonValue, target: &mut dyn McpTarget) -> Option<String> {
    let raw_id = root.get("id").and_then(JsonValue::to_raw_id);
    let method = match root.get("method").and_then(JsonValue::as_str) {
        Some(m) => m,
        None => {
            return raw_id.map(|id| jsonrpc_error(&id, -32600, "Invalid Request: missing 'method'"));
        }
    };

    // JSON-RPC notifications omit `id` (or pass null `id`) and MUST NOT produce a reply.
    let Some(id) = raw_id else {
        return None;
    };
    if method.starts_with("notifications/") {
        return None;
    }

    let params = root.get("params");
    match method {
        "initialize" => {
            let req_ver = params
                .and_then(|p| p.get("protocolVersion"))
                .and_then(JsonValue::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let proto = if SUPPORTED_PROTOCOL_VERSIONS.contains(&req_ver) {
                req_ver
            } else {
                DEFAULT_PROTOCOL_VERSION
            };
            let result = format!(
                "{{\"protocolVersion\":\"{}\",\"capabilities\":{{\"tools\":{{\"listChanged\":false}}}},\"serverInfo\":{{\"name\":\"beebit\",\"version\":\"{}\"}},\"instructions\":\"{}\"}}",
                json_escape(proto),
                json_escape(env!("CARGO_PKG_VERSION")),
                json_escape("Local zero-dependency GGUF LLM inference engine. Call beebit_list_models to see local models and beebit_generate to run offline inference.")
            );
            Some(jsonrpc_ok(&id, &result))
        }
        "ping" => Some(jsonrpc_ok(&id, "{}")),
        "resources/list" => Some(jsonrpc_ok(&id, "{\"resources\":[]}")),
        "prompts/list" => Some(jsonrpc_ok(&id, "{\"prompts\":[]}")),
        "tools/list" => Some(jsonrpc_ok(&id, &build_tools_list_json())),
        "tools/call" => {
            let Some(p) = params else {
                return Some(jsonrpc_error(&id, -32602, "Invalid params: expected object"));
            };
            let Some(tool_name) = p.get("name").and_then(JsonValue::as_str) else {
                return Some(jsonrpc_error(&id, -32602, "Invalid params: missing tool 'name'"));
            };
            let empty_obj = JsonValue::Object(Vec::new());
            let args = p.get("arguments").unwrap_or(&empty_obj);
            let tool_json = dispatch_tool_call(tool_name, args, target);
            Some(jsonrpc_ok(&id, &tool_json))
        }
        other => Some(jsonrpc_error(&id, -32601, &format!("Method not found: {other}"))),
    }
}

fn dispatch_tool_call(name: &str, args: &JsonValue, target: &mut dyn McpTarget) -> String {
    match name {
        "beebit_list_models" => mcp_text_result(&[target.list_models_text()], false),
        "beebit_model_info" => {
            let Some(spec) = args.get("model").and_then(JsonValue::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
                return mcp_text_result(&["Missing required argument 'model'.".to_string()], true);
            };
            match target.resolve_info_path(spec).and_then(|p| inspect_gguf_info(&p)) {
                Ok(info) => mcp_text_result(&[info], false),
                Err(err) => mcp_text_result(&[format!("Error: {err}")], true),
            }
        }
        "beebit_tokenize" => {
            let Some(text) = args.get("text").and_then(JsonValue::as_str) else {
                return mcp_text_result(&["Missing required argument 'text'.".to_string()], true);
            };
            let model_spec = args.get("model").and_then(JsonValue::as_str);
            match target.tokenize_text(text, model_spec) {
                Ok(res) => mcp_text_result(&[res], false),
                Err(err) => mcp_text_result(&[format!("Error: {err}")], true),
            }
        }
        "beebit_generate" => {
            let Some(prompt) = args.get("prompt").and_then(JsonValue::as_str) else {
                return mcp_text_result(&["Missing required argument 'prompt'.".to_string()], true);
            };
            if prompt.trim().is_empty() {
                return mcp_text_result(&["Argument 'prompt' must not be empty.".to_string()], true);
            }
            let model_spec = args.get("model").and_then(JsonValue::as_str);
            let system = args.get("system").and_then(JsonValue::as_str);
            let use_chat = args.get("chat").and_then(JsonValue::as_bool).unwrap_or(true);
            let max_tokens = args
                .get("max_tokens")
                .and_then(JsonValue::as_usize)
                .unwrap_or(256)
                .clamp(1, 4096);
            let mut sampling = SamplingParams::greedy();
            if let Some(t) = args.get("temperature").and_then(JsonValue::as_f64) {
                sampling.temperature = (t as f32).max(0.0);
            }
            if let Some(k) = args.get("top_k").and_then(JsonValue::as_usize) {
                sampling.top_k = k;
            }
            if let Some(tp) = args.get("top_p").and_then(JsonValue::as_f64) {
                sampling.top_p = (tp as f32).clamp(0.0, 1.0);
            }
            if let Some(mp) = args.get("min_p").and_then(JsonValue::as_f64) {
                sampling.min_p = (mp as f32).clamp(0.0, 1.0);
            }
            if let Some(rp) = args.get("repeat_penalty").and_then(JsonValue::as_f64) {
                sampling.repeat_penalty = (rp as f32).max(0.1);
            }
            if let Some(seed) = args.get("seed").and_then(JsonValue::as_u64) {
                sampling.seed = Some(seed);
            }
            match target.generate_text(model_spec, prompt, system, use_chat, max_tokens, sampling) {
                Ok((text, stats)) => mcp_text_result(&[text, stats], false),
                Err(err) => mcp_text_result(&[format!("Error: {err}")], true),
            }
        }
        "beebit_unload" => mcp_text_result(&[target.unload_text()], false),
        other => mcp_text_result(&[format!("Unknown BeeBit MCP tool: '{other}'")], true),
    }
}

fn mcp_text_result(texts: &[String], is_error: bool) -> String {
    let items: Vec<String> = texts
        .iter()
        .map(|t| format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(t)))
        .collect();
    if is_error {
        format!("{{\"content\":[{}],\"isError\":true}}", items.join(","))
    } else {
        format!("{{\"content\":[{}]}}", items.join(","))
    }
}

fn jsonrpc_ok(id_raw: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_raw},\"result\":{result_json}}}")
}

fn jsonrpc_error(id_raw: &str, code: i32, msg: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_raw},\"error\":{{\"code\":{code},\"message\":\"{}\"}}}}",
        json_escape(msg)
    )
}

fn build_tools_list_json() -> String {
    r#"{"tools":[{"name":"beebit_list_models","description":"List local GGUF models discovered by BeeBit (with catalog short names and sizes) plus the currently loaded model state.","inputSchema":{"type":"object","properties":{},"additionalProperties":false}},{"name":"beebit_model_info","description":"Inspect a local GGUF model header without loading tensor weights into RAM (architecture, dimensions, context length, vocab size, quantization breakdown).","inputSchema":{"type":"object","properties":{"model":{"type":"string","description":"Catalog short name (e.g. 'qwen3-0.6b') or path to a local .gguf file."}},"required":["model"],"additionalProperties":false}},{"name":"beebit_tokenize","description":"Tokenize text with a GGUF model's exact built-in BPE tokenizer and return token count and token IDs.","inputSchema":{"type":"object","properties":{"text":{"type":"string","description":"Input text to tokenize."},"model":{"type":"string","description":"Optional catalog short name or .gguf path; defaults to active/first local model."}},"required":["text"],"additionalProperties":false}},{"name":"beebit_generate","description":"Run offline LLM text generation using BeeBit's pure-Rust inference engine (lazily loads and caches the model with Radix KV prefix reuse).","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"User prompt text."},"model":{"type":"string","description":"Optional catalog short name (e.g. 'qwen3-0.6b') or local .gguf path."},"system":{"type":"string","description":"Optional system instruction used when chat=true."},"chat":{"type":"boolean","description":"Wrap prompt with the model family's chat template (default: true)."},"max_tokens":{"type":"integer","description":"Maximum tokens to generate, 1..4096 (default: 256)."},"temperature":{"type":"number","description":"Sampling temperature (0.0 = greedy, default: 0.0)."},"top_k":{"type":"integer","description":"Top-K sampling filter when temperature > 0 (default: 40)."},"top_p":{"type":"number","description":"Nucleus sampling threshold when temperature > 0 (default: 0.95)."},"min_p":{"type":"number","description":"Min-P threshold relative to max probability (default: 0.05)."},"repeat_penalty":{"type":"number","description":"Repetition penalty >= 1.0 (default: 1.0)."},"seed":{"type":"integer","description":"Optional PRNG seed for reproducible sampling."}},"required":["prompt"],"additionalProperties":false}},{"name":"beebit_unload","description":"Unload the active model from BeeBit's stdio MCP memory to free CPU/VRAM immediately.","inputSchema":{"type":"object","properties":{},"additionalProperties":false}}]}"#.to_string()
}
