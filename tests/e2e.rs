//! End-to-end tests of the real `beebit` binary: CLI, HTTP server (OpenAI + Ollama APIs),
//! MCP over stdio and the C API. Pure Rust, standard library only.
//!
//! Tests that need no model always run. Tests that load a model use `BEEBIT_TEST_MODEL`, or
//! `Qwen3-0.6B-Q4_0.gguf` from `BEEBIT_MODELS_DIR`, `D:\models` or `models`. Without a model
//! they print "SKIPPED"; with `BEEBIT_REQUIRE_MODELS=1` (release checks) they fail instead.
//!
//! ```powershell
//! $env:BEEBIT_TEST_MODEL = "D:\models\Qwen3-0.6B-Q4_0.gguf"
//! cargo test --release --test e2e -- --nocapture
//! ```

use beebit::mcp::{parse_json, JsonValue};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_beebit");

fn test_model() -> Option<String> {
    if let Ok(p) = std::env::var("BEEBIT_TEST_MODEL") {
        if std::path::Path::new(&p).exists() {
            return Some(p);
        }
    }
    let mut dirs: Vec<String> = std::env::var("BEEBIT_MODELS_DIR").into_iter().collect();
    dirs.extend([r"D:\models".to_string(), "models".to_string()]);
    for d in dirs {
        let p = std::path::Path::new(&d).join("Qwen3-0.6B-Q4_0.gguf");
        if p.exists() {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    assert!(
        !std::env::var("BEEBIT_REQUIRE_MODELS").is_ok_and(|v| v == "1"),
        "BEEBIT_REQUIRE_MODELS=1 but no test model: set BEEBIT_TEST_MODEL or BEEBIT_MODELS_DIR"
    );
    eprintln!("SKIPPED: no test model (set BEEBIT_TEST_MODEL=<small chat .gguf>)");
    None
}

fn run_cli(args: &[&str]) -> (i32, String) {
    let out = Command::new(BIN)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run beebit");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), text)
}

fn json(s: &str) -> JsonValue {
    parse_json(s).unwrap_or_else(|e| panic!("invalid JSON ({e}): {s}"))
}

fn get<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
    let mut cur = v;
    for key in path {
        cur = match (cur, key.parse::<usize>()) {
            (JsonValue::Array(items), Ok(i)) => &items[i],
            _ => cur.get(key).unwrap_or_else(|| panic!("missing '{key}' in {cur:?}")),
        };
    }
    cur
}

fn as_str<'a>(v: &'a JsonValue, path: &[&str]) -> &'a str {
    get(v, path).as_str().unwrap_or_else(|| panic!("{path:?} is not a string"))
}

fn as_num(v: &JsonValue, path: &[&str]) -> f64 {
    get(v, path).as_f64().unwrap_or_else(|| panic!("{path:?} is not a number"))
}

fn floats(v: &JsonValue) -> Vec<f32> {
    match v {
        JsonValue::Array(items) => items.iter().map(|x| x.as_f64().unwrap() as f32).collect(),
        _ => panic!("not an array: {v:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// CLI (no model needed)
// ---------------------------------------------------------------------------------------------

#[test]
fn cli_usage_and_argument_errors() {
    let (code, out) = run_cli(&[]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("Usage:"), "{out}");

    let (code, out) = run_cli(&["no-such-command"]);
    assert_eq!(code, 1);
    assert!(out.contains("Unknown subcommand"), "{out}");

    let (code, out) = run_cli(&["run", "model-that-does-not-exist-xyz", "-p", "hi"]);
    assert_eq!(code, 1);
    assert!(out.contains("not found"), "{out}");

    let (code, out) = run_cli(&["run", "x.gguf", "--mode", "bogus"]);
    assert_eq!(code, 1);
    assert!(out.contains("--mode"), "{out}");

    let (code, out) = run_cli(&["run", "x.gguf", "--thermal", "lava"]);
    assert_eq!(code, 1);
    assert!(out.contains("--thermal"), "{out}");

    let (code, out) = run_cli(&["info", "Cargo.toml"]);
    assert_eq!(code, 1);
    assert!(out.contains("GGUF"), "{out}");

    let (code, out) = run_cli(&["pull", "--list"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("qwen3-0.6b"), "{out}");
}

// ---------------------------------------------------------------------------------------------
// MCP over stdio (protocol part needs no model)
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// First run on a clean PC: no models, nothing configured, odd folders, broken files, busy port
// ---------------------------------------------------------------------------------------------

/// Runs beebit like on a fresh machine: an empty BeeBit home (`BEEBIT_HOME`, which also turns
/// off the legacy `D:\models` / `.\models` lookups), its own working directory, piped stdin.
fn run_fresh(home: &std::path::Path, args: &[&str], stdin: &str, env: &[(&str, &str)]) -> (i32, String) {
    let cwd = home.join("cwd");
    std::fs::create_dir_all(&cwd).unwrap();
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .current_dir(&cwd)
        .env("BEEBIT_HOME", home)
        .env("BEEBIT_NO_BROWSER", "1")
        .env_remove("BEEBIT_MODELS_DIR")
        .env_remove("BEEBIT_STARTER_MODEL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("run beebit");
    child.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), text)
}

#[test]
fn first_run_on_a_clean_pc() {
    // A user folder with spaces and non-ASCII letters, like "C:\Users\Əli Həsənov".
    let home = std::env::temp_dir().join(format!("beebit e2e Yükləmə {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let models = home.join("models");

    // No model at all: every command explains how to get one, nothing hangs waiting for input.
    for cmd in [&["serve"][..], &["app"], &["tui"], &["run", "-p", "hi"], &["bench"]] {
        let (code, out) = run_fresh(&home, cmd, "", &[]);
        assert_eq!(code, 1, "{cmd:?}: {out}");
        assert!(out.contains("no AI model found"), "{cmd:?}: {out}");
        assert!(out.contains("beebit pull qwen3-0.6b"), "{cmd:?}: {out}");
        assert!(!out.contains("Usage:"), "{cmd:?} should not dump the usage text: {out}");
    }
    let (code, out) = run_fresh(&home, &["run", "qwen3-0.6b", "-p", "hi"], "", &[]);
    assert_eq!(code, 1);
    assert!(out.contains("beebit pull qwen3-0.6b"), "{out}");

    // Double-click, user answers "no": the models folder is created and named.
    let dc = [("BEEBIT_SIMULATE_DOUBLE_CLICK", "1")];
    let (code, out) = run_fresh(&home, &[], "n\n\n", &dc);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("Download the small starter model"), "{out}");
    assert!(out.contains("Put a .gguf model file into this folder"), "{out}");
    assert!(out.contains("Press Enter to close"), "{out}");
    assert!(models.is_dir(), "models folder should be created for the user");

    // Double-click, user answers "yes" but there is no internet: a clear message, no crash.
    let offline = [("BEEBIT_SIMULATE_DOUBLE_CLICK", "1"), ("BEEBIT_STARTER_MODEL", "https://127.0.0.1:1/m.gguf")];
    let (code, out) = run_fresh(&home, &[], "y\n\n", &offline);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("Download failed"), "{out}");
    assert!(out.contains("internet"), "{out}");
    assert!(!out.contains("panicked"), "{out}");

    // Broken files in the models folder: a text file renamed to .gguf is ignored, an
    // interrupted download is explained.
    std::fs::write(models.join("aaa-not-a-model.gguf"), b"hello").unwrap();
    let mut partial = b"GGUF".to_vec();
    partial.extend_from_slice(&[3, 0, 0, 0, 0xff, 0xff]);
    std::fs::write(models.join("Yarım model.gguf"), &partial).unwrap();
    let (code, out) = run_fresh(&home, &["run", "-p", "hi"], "", &[]);
    assert_eq!(code, 1);
    assert!(out.contains("which model?") && out.contains("Yarım model"), "{out}");
    assert!(!out.contains("aaa-not-a-model"), "non-GGUF files must not be offered: {out}");
    let (code, out) = run_fresh(&home, &["run", "yarım model", "-p", "hi"], "", &[]);
    assert_eq!(code, 1);
    assert!(out.contains("incomplete or damaged"), "name without .gguf must resolve: {out}");
    let bad = models.join("aaa-not-a-model.gguf");
    let (code, out) = run_fresh(&home, &["run", bad.to_str().unwrap(), "-p", "hi"], "", &[]);
    assert_eq!(code, 1);
    assert!(out.contains("not a GGUF model"), "{out}");

    // Port already used by another program: fails at once with a hint, before loading a model.
    let blocker = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = blocker.local_addr().unwrap().port().to_string();
    let t0 = Instant::now();
    let (code, out) = run_fresh(&home, &["serve", "--port", &port], "", &[]);
    assert_eq!(code, 1);
    assert!(out.contains("already used by another program"), "{out}");
    assert!(t0.elapsed() < Duration::from_secs(10));
    drop(blocker);

    let _ = std::fs::remove_dir_all(&home);
}

fn mcp_session(lines: &[&str]) -> Vec<String> {
    let mut child = Command::new(BIN)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn beebit mcp");
    {
        let mut stdin = child.stdin.take().unwrap();
        for l in lines {
            writeln!(stdin, "{l}").unwrap();
        }
    } // closing stdin ends the session
    let out = child.wait_with_output().expect("mcp output");
    String::from_utf8_lossy(&out.stdout).lines().map(str::to_string).collect()
}

#[test]
fn mcp_stdio_protocol() {
    let replies = mcp_session(&[
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"e2e","version":"1"}}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"no/such/method"}"#,
        r#"not json"#,
        r#"[{"jsonrpc":"2.0","id":4,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/x"}]"#,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"no_such_tool","arguments":{}}}"#,
    ]);
    // The notification gets no reply: 6 replies for 7 lines.
    assert_eq!(replies.len(), 6, "{replies:#?}");

    let init = json(&replies[0]);
    assert_eq!(as_str(&init, &["result", "serverInfo", "name"]), "beebit");
    assert_eq!(as_str(&init, &["result", "serverInfo", "version"]), env!("CARGO_PKG_VERSION"));

    let tools = json(&replies[1]);
    let names: Vec<&str> = match get(&tools, &["result", "tools"]) {
        JsonValue::Array(t) => t.iter().map(|x| x.get("name").unwrap().as_str().unwrap()).collect(),
        other => panic!("{other:?}"),
    };
    for expected in [
        "beebit_list_models",
        "beebit_model_info",
        "beebit_tokenize",
        "beebit_generate",
        "beebit_unload",
    ] {
        assert!(names.contains(&expected), "missing tool {expected}: {names:?}");
    }

    assert_eq!(as_num(&json(&replies[2]), &["error", "code"]), -32601.0);
    assert_eq!(as_num(&json(&replies[3]), &["error", "code"]), -32700.0);
    let batch = json(&replies[4]);
    assert!(matches!(&batch, JsonValue::Array(a) if a.len() == 1), "{batch:?}");
    assert_eq!(get(&json(&replies[5]), &["result", "isError"]).as_bool(), Some(true));
}

// ---------------------------------------------------------------------------------------------
// HTTP server (needs BEEBIT_TEST_MODEL)
// ---------------------------------------------------------------------------------------------

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn start(model: &str) -> Server {
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let child = Command::new(BIN)
            .args(["serve", "-m", model, "--port", &port.to_string(), "--gpu-layers", "0", "-c", "1024"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn beebit serve");
        let server = Server { child, port };
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(120) {
            if let Ok((200, _)) = server.try_request("GET", "/api/version", "", &[]) {
                return server;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        panic!("server did not start within 120 s");
    }

    fn try_request(
        &self,
        method: &str,
        path: &str,
        body: &str,
        headers: &[(&str, &str)],
    ) -> std::io::Result<(u16, String)> {
        http(self.port, method, path, body, headers)
    }

    fn req(&self, method: &str, path: &str, body: &str) -> (u16, String) {
        self.try_request(method, path, body, &[]).expect("request failed")
    }

    fn post_ok(&self, path: &str, body: &str) -> JsonValue {
        let (code, text) = self.req("POST", path, body);
        assert_eq!(code, 200, "POST {path} -> {code}: {text}");
        json(&text)
    }
}

/// Minimal HTTP/1.1 client: the server closes every connection, so read to EOF.
fn http(
    port: u16,
    method: &str,
    path: &str,
    body: &str,
    headers: &[(&str, &str)],
) -> std::io::Result<(u16, String)> {
    {
        let mut s = TcpStream::connect(("127.0.0.1", port))?;
        s.set_read_timeout(Some(Duration::from_secs(300)))?;
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        s.write_all(req.as_bytes())?;
        s.write_all(body.as_bytes())?;
        let mut raw = Vec::new();
        s.read_to_end(&mut raw)?;
        let text = String::from_utf8(raw).expect("response is valid UTF-8");
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        Ok((status, body.to_string()))
    }
}

fn check(name: &str) {
    eprintln!("  ok  {name}");
}

#[test]
fn http_server_end_to_end() {
    let Some(model) = test_model() else { return };
    let srv = Server::start(&model);

    // --- basic GETs ---
    let (code, body) = srv.req("GET", "/api/version", "");
    assert_eq!(code, 200);
    assert_eq!(as_str(&json(&body), &["version"]), env!("CARGO_PKG_VERSION"));
    for path in ["/api/tags", "/api/ps", "/v1/models", "/api/beebit/status", "/api/beebit/catalog"] {
        let (code, body) = srv.req("GET", path, "");
        assert_eq!(code, 200, "{path}: {body}");
        json(&body);
    }
    let (code, html) = srv.req("GET", "/", "");
    assert!(code == 200 && html.contains("<html"), "web UI");
    assert_eq!(srv.req("HEAD", "/", "").0, 200);
    check("GET endpoints + web UI");

    // --- Ollama chat: greedy is deterministic, emoji/UTF-8 survive ---
    let chat = r#"{"model":"x","stream":false,"messages":[{"role":"user","content":"/no_think Reply with one short sentence about the sea. \ud83c\udf0a"}],"options":{"temperature":0,"num_predict":24}}"#;
    let a = srv.post_ok("/api/chat", chat);
    let b = srv.post_ok("/api/chat", chat);
    let text_a = as_str(&a, &["message", "content"]);
    assert!(!text_a.trim().is_empty());
    assert!(!text_a.contains('\u{FFFD}'), "{text_a}");
    assert_eq!(text_a, as_str(&b, &["message", "content"]), "greedy output must be deterministic");
    assert_eq!(get(&a, &["done"]).as_bool(), Some(true));
    check("/api/chat non-stream, deterministic");

    // --- Ollama chat streaming (NDJSON) ---
    let (code, nd) = srv.req(
        "POST",
        "/api/chat",
        r#"{"messages":[{"role":"user","content":"Count from 1 to 20."}],"options":{"temperature":0,"num_predict":8}}"#,
    );
    assert_eq!(code, 200);
    let lines: Vec<JsonValue> = nd.lines().filter(|l| !l.trim().is_empty()).map(json).collect();
    assert!(lines.len() >= 2);
    let last = lines.last().unwrap();
    assert_eq!(get(last, &["done"]).as_bool(), Some(true));
    assert_eq!(as_str(last, &["done_reason"]), "length");
    check("/api/chat stream + done_reason=length");

    // --- OpenAI chat: non-stream, stream, finish reasons ---
    let r = srv.post_ok(
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Write a long poem."}],"max_tokens":5,"temperature":0}"#,
    );
    assert_eq!(as_str(&r, &["choices", "0", "finish_reason"]), "length");
    assert_eq!(as_num(&r, &["usage", "completion_tokens"]), 5.0);
    let (code, sse) = srv.req(
        "POST",
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":6,"temperature":0,"stream":true}"#,
    );
    assert_eq!(code, 200);
    assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    for line in sse.lines().filter(|l| l.starts_with("data: {")) {
        json(&line[6..]);
    }
    check("/v1/chat/completions (+stream)");

    // --- OpenAI legacy completions: stream + usage ---
    let r = srv.post_ok("/v1/completions", r#"{"prompt":"The sky is","max_tokens":4,"temperature":0}"#);
    assert_eq!(as_num(&r, &["usage", "completion_tokens"]), 4.0);
    assert_eq!(as_str(&r, &["choices", "0", "finish_reason"]), "length");
    let (_, sse) = srv.req(
        "POST",
        "/v1/completions",
        r#"{"prompt":"The sky is","max_tokens":4,"temperature":0,"stream":true}"#,
    );
    assert!(sse.contains("\"object\":\"text_completion\"") && sse.trim_end().ends_with("[DONE]"), "{sse}");
    check("/v1/completions (+stream)");

    // --- /api/generate raw + system + format ---
    let r = srv.post_ok(
        "/api/generate",
        r#"{"prompt":"1, 2, 3,","raw":true,"stream":false,"options":{"temperature":0,"num_predict":4}}"#,
    );
    assert!(!as_str(&r, &["response"]).is_empty());
    let r = srv.post_ok(
        "/api/generate",
        r#"{"prompt":"Give a JSON object with keys a and b.","format":"json","stream":false,"options":{"temperature":0,"num_predict":60}}"#,
    );
    parse_json(as_str(&r, &["response"])).expect("format=json returns valid JSON");
    check("/api/generate raw + format=json");

    // --- JSON mode + tools on chat endpoints ---
    let r = srv.post_ok(
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Describe a cat as JSON with keys name and color."}],"response_format":{"type":"json_object"},"temperature":0,"max_tokens":80}"#,
    );
    parse_json(as_str(&r, &["choices", "0", "message", "content"])).expect("json_object mode");
    let tools = r#""tools":[{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;
    let r = srv.post_ok(
        "/v1/chat/completions",
        &format!(r#"{{"messages":[{{"role":"user","content":"What's the weather in Paris right now?"}}],{tools},"temperature":0}}"#),
    );
    let msg = get(&r, &["choices", "0", "message"]);
    if let Some(JsonValue::Array(calls)) = msg.get("tool_calls") {
        assert_eq!(as_str(&calls[0], &["function", "name"]), "get_weather");
        parse_json(as_str(&calls[0], &["function", "arguments"])).expect("arguments are JSON");
        assert_eq!(as_str(&r, &["choices", "0", "finish_reason"]), "tool_calls");
    } else {
        // Small models may answer in text; the request must still succeed.
        assert!(msg.get("content").is_some());
    }
    let r = srv.post_ok(
        "/v1/chat/completions",
        &format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],{tools},"tool_choice":"none","temperature":0,"max_tokens":8}}"#),
    );
    assert!(get(&r, &["choices", "0", "message"]).get("tool_calls").is_none());
    check("JSON mode + tool calling");

    // --- embeddings ---
    let r = srv.post_ok("/v1/embeddings", r#"{"input":["I like cats \ud83d\ude42","Stocks fell today."]}"#);
    let data = match get(&r, &["data"]) {
        JsonValue::Array(d) => d.clone(),
        other => panic!("{other:?}"),
    };
    assert_eq!(data.len(), 2);
    let e0 = floats(get(&data[0], &["embedding"]));
    let e1 = floats(get(&data[1], &["embedding"]));
    assert_eq!(e0.len(), e1.len());
    let norm: f32 = e0.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "embedding is L2-normalised: {norm}");
    // Same text sent as raw UTF-8 instead of a \u surrogate pair gives the same vector.
    let r2 = srv.post_ok("/api/embed", "{\"input\":\"I like cats \u{1F642}\"}");
    let e0b = floats(get(&r2, &["embeddings", "0"]));
    let diff = e0.iter().zip(&e0b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff < 1e-5, "surrogate-pair input decoded differently: {diff}");
    let r3 = srv.post_ok("/api/embeddings", r#"{"prompt":"hello"}"#);
    assert_eq!(floats(get(&r3, &["embedding"])).len(), e0.len());
    check("embeddings (3 endpoints, escapes)");

    // --- long chat is trimmed to the context instead of failing ---
    let filler = "The quick brown fox jumps over the lazy dog. ".repeat(60);
    let mut msgs = Vec::new();
    for i in 0..8 {
        msgs.push(format!(r#"{{"role":"user","content":"{filler} turn {i}"}}"#));
        msgs.push(r#"{"role":"assistant","content":"OK."}"#.to_string());
    }
    msgs.push(r#"{"role":"user","content":"/no_think What is 3 + 4?"}"#.to_string());
    let r = srv.post_ok(
        "/api/chat",
        &format!(r#"{{"stream":false,"messages":[{}],"options":{{"temperature":0,"num_predict":16}}}}"#, msgs.join(",")),
    );
    assert!(as_num(&r, &["prompt_eval_count"]) < 1024.0);
    check("long chat trimmed to context");

    // --- context size: admin endpoint, Ollama num_ctx, capped at the model's trained length ---
    let st = json(&srv.req("GET", "/api/beebit/status", "").1);
    assert_eq!(as_num(&st, &["ctx_len"]), 1024.0);
    assert!(as_num(&st, &["kv_mb_per_1k"]) > 0.0);
    let ctx_max = as_num(&st, &["ctx_max"]);
    let st = srv.post_ok("/api/beebit/context", r#"{"ctx":2048}"#);
    assert_eq!(as_num(&st, &["ctx_len"]), 2048.0);
    let r = srv.post_ok(
        "/api/generate",
        r#"{"stream":false,"prompt":"Hi","options":{"num_ctx":100000000,"num_predict":2,"temperature":0}}"#,
    );
    assert!(!as_str(&r, &["response"]).is_empty() || as_num(&r, &["eval_count"]) >= 0.0);
    let st = json(&srv.req("GET", "/api/beebit/status", "").1);
    let ctx = as_num(&st, &["ctx_len"]);
    assert!(ctx >= 512.0 && (ctx_max == 0.0 || ctx <= ctx_max), "ctx {ctx} max {ctx_max}");
    let (code, _) = srv.req("POST", "/api/beebit/context", "{}");
    assert_eq!(code, 400);
    srv.post_ok("/api/beebit/context", r#"{"ctx":1024}"#);
    check("context size: picker endpoint + num_ctx + caps");

    // --- errors and security ---
    assert_eq!(srv.req("POST", "/api/chat", "not json").0, 400);
    assert_eq!(srv.req("POST", "/api/chat", r#"{"messages":[]}"#).0, 400);
    assert_eq!(srv.req("POST", "/v1/embeddings", "{}").0, 400);
    assert_eq!(srv.req("GET", "/no/such/endpoint", "").0, 404);
    assert_eq!(srv.req("POST", "/api/show", r#"{"model":"no-such-model-xyz"}"#).0, 404);
    assert_eq!(srv.req("POST", "/api/beebit/thermal", r#"{"profile":"lava"}"#).0, 400);
    let evil_origin = srv
        .try_request("GET", "/api/version", "", &[("Origin", "https://evil.example")])
        .unwrap();
    assert_eq!(evil_origin.0, 403);
    let ok_origin = srv
        .try_request("GET", "/api/version", "", &[("Origin", "http://localhost:3000")])
        .unwrap();
    assert_eq!(ok_origin.0, 200);
    check("error codes + origin policy");

    // --- concurrent clients and a client that disconnects mid-stream ---
    let port = srv.port;
    let handles: Vec<_> = (0..3)
        .map(|i| {
            std::thread::spawn(move || {
                let body = format!(
                    r#"{{"stream":false,"messages":[{{"role":"user","content":"Say {i}"}}],"options":{{"num_predict":6}}}}"#
                );
                http(port, "POST", "/api/chat", &body, &[]).unwrap().0
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), 200);
    }
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let body = r#"{"messages":[{"role":"user","content":"Write a very long story."}],"options":{"num_predict":400}}"#;
        let req = format!(
            "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut first = [0u8; 64];
        let _ = s.read(&mut first);
    } // dropped mid-stream
    let t0 = Instant::now();
    let r = srv.post_ok(
        "/api/chat",
        r#"{"stream":false,"messages":[{"role":"user","content":"Hi"}],"options":{"num_predict":4}}"#,
    );
    assert!(get(&r, &["done"]).as_bool() == Some(true));
    assert!(t0.elapsed() < Duration::from_secs(60), "server stayed busy after client disconnect");
    check("concurrency + client disconnect");

    // --- MCP over HTTP ---
    let r = srv.post_ok("/mcp", r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
    assert!(matches!(get(&r, &["result", "tools"]), JsonValue::Array(t) if t.len() >= 5));
    let r = srv.post_ok(
        "/mcp",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"beebit_generate","arguments":{"prompt":"/no_think Say OK","max_tokens":8}}}"#,
    );
    assert!(!as_str(&r, &["result", "content", "0", "text"]).is_empty());
    check("MCP over HTTP");
}

// ---------------------------------------------------------------------------------------------
// C API (the beebit.dll / libbeebit.so surface), called directly
// ---------------------------------------------------------------------------------------------

#[test]
fn c_api_end_to_end() {
    use beebit::c_api::*;
    use std::ffi::{c_char, c_void, CStr, CString};

    let version = unsafe { CStr::from_ptr(beebit_version()) }.to_str().unwrap().to_string();
    assert_eq!(version, env!("CARGO_PKG_VERSION"));
    assert!(beebit_abi_version() >= 1);

    // Errors are reported, never crash.
    let h = unsafe { beebit_load(std::ptr::null(), 0, 0, 0) };
    assert!(h.is_null());
    let err = unsafe { CStr::from_ptr(beebit_last_error()) }.to_string_lossy().into_owned();
    assert!(err.contains("NULL"), "{err}");
    let missing = CString::new("no/such/model.gguf").unwrap();
    assert!(unsafe { beebit_load(missing.as_ptr(), 0, 0, 0) }.is_null());
    unsafe { beebit_free(std::ptr::null_mut()) };

    let Some(model) = test_model() else { return };
    let path = CString::new(model).unwrap();
    let h = unsafe { beebit_load(path.as_ptr(), 0, 512, 0) };
    assert!(!h.is_null(), "load failed: {:?}", unsafe { CStr::from_ptr(beebit_last_error()) });

    let text = CString::new("Salam dünya \u{1F642}").unwrap();
    let n = unsafe { beebit_tokenize(h, text.as_ptr(), std::ptr::null_mut(), 0) };
    assert!(n > 0);
    let mut ids = vec![0u32; n as usize];
    assert_eq!(unsafe { beebit_tokenize(h, text.as_ptr(), ids.as_mut_ptr(), n) }, n);

    unsafe extern "C" fn collect(piece: *const c_char, len: usize, user: *mut c_void) -> i32 {
        let out = &mut *(user as *mut Vec<u8>);
        out.extend_from_slice(std::slice::from_raw_parts(piece as *const u8, len));
        0
    }
    let prompt = CString::new("/no_think What is 2 + 2?").unwrap();
    let gen = |seed: u64, temp: f32| -> String {
        let mut buf: Vec<u8> = Vec::new();
        let n = unsafe {
            beebit_generate(h, prompt.as_ptr(), 16, temp, seed, 1, Some(collect), &mut buf as *mut _ as *mut c_void)
        };
        assert!(n > 0, "generate failed: {:?}", unsafe { CStr::from_ptr(beebit_last_error()) });
        String::from_utf8(buf).expect("callback pieces form valid UTF-8")
    };
    let a = gen(0, 0.0);
    assert!(!a.trim().is_empty());
    assert_eq!(a, gen(0, 0.0), "greedy must be deterministic");
    assert_eq!(gen(7, 0.8), gen(7, 0.8), "same seed must give same sample");
    let zero = unsafe { beebit_generate(h, prompt.as_ptr(), 0, 0.0, 0, 1, None, std::ptr::null_mut()) };
    assert_eq!(zero, 0);
    unsafe { beebit_free(h) };
}

// ---------------------------------------------------------------------------------------------
// Engine: results must not depend on thread scheduling (regression: BitNet sparse FFN reduction)
// ---------------------------------------------------------------------------------------------

#[test]
fn engine_logits_are_deterministic_across_runs() {
    use beebit::gguf::GgufFile;
    use beebit::engine::{EngineMode, Engine};
    use beebit::threadpool::SubCorePool;
    use beebit::tokenizer::BpeTokenizer;

    let Some(model) = test_model() else { return };
    let gguf = GgufFile::open(&model).unwrap();
    let pool = SubCorePool::new(4);
    let mut engine = Engine::load(&gguf, &pool, EngineMode::Exact, 256, None).unwrap();
    let tok = BpeTokenizer::from_gguf(&gguf).unwrap();
    let ids = tok.encode("Reply with one short sentence about the ocean waves and the moon tonight.");
    let n = ids.len();
    assert!(n > 4);
    // `splits` are prefill boundaries: one batch, or one token at a time (decode path).
    let logits_for = |splits: &[usize]| -> Vec<f32> {
        let mut kv = engine.new_kv_cache();
        let mut sc = engine.new_scratch(&pool);
        let mut logits = Vec::new();
        let mut start = 0;
        for &end in splits {
            engine.prefill_tokens_logits(
                &ids[start..end],
                start,
                &mut kv,
                &mut sc,
                &pool,
                EngineMode::Exact,
                &mut logits,
            );
            start = end;
        }
        logits
    };
    let tokenwise: Vec<usize> = (1..=n).collect();
    let f16_by_split = [logits_for(&[n]), logits_for(&tokenwise)];
    for splits in [vec![n], tokenwise.clone()] {
        let a = logits_for(&splits);
        for _ in 0..3 {
            assert!(a == logits_for(&splits), "logits changed between identical runs");
        }
    }

    // q8 KV cache: also deterministic, and the same next-token prediction as f16.
    engine.cfg.kv_q8 = true;
    let logits_for = |splits: &[usize]| -> Vec<f32> {
        let mut kv = engine.new_kv_cache();
        assert!(kv.is_q8());
        let mut sc = engine.new_scratch(&pool);
        let mut logits = Vec::new();
        let mut start = 0;
        for &end in splits {
            engine.prefill_tokens_logits(&ids[start..end], start, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut logits);
            start = end;
        }
        logits
    };
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    // Same split (same code path) for both cache types, so only the cache type differs.
    for (splits, f16_logits) in [vec![n], tokenwise].into_iter().zip(&f16_by_split) {
        let a = logits_for(&splits);
        assert!(a == logits_for(&splits), "q8 logits changed between identical runs");
        // q8 KV is lossy (logits move by up to ~1.0 here), so only a near-tie may flip: the token
        // q8 picks must be within 0.5 of the best f16 logit.
        let best = f16_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let pick = f16_logits[argmax(&a).unwrap()];
        assert!(pick >= best - 0.5, "q8 KV picked a token {:.3} below f16's best", best - pick);
    }
}
