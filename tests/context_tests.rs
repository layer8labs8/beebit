//! Long-context checks on real models (local, no downloads). Ignored by default:
//!
//! ```text
//! BEEBIT_MODELS_DIR=D:\models  cargo test --release --test context_tests -- --ignored --nocapture
//! ```
//!
//! **Needle in a haystack:** one sentence with a secret number is hidden at 10%, 50% and 90% depth
//! of a long text, and the model is asked for the number. With `BEEBIT_LLAMA_COMPLETION` (path to
//! llama.cpp's `llama-completion`) the same prompt file goes to llama.cpp too, and BeeBit must find
//! every needle llama.cpp finds: a miss that llama.cpp does not have is an engine bug, a miss both
//! have is the model's limit.
//!
//! Options: `BEEBIT_NEEDLE_MODELS` (comma-separated file names), `BEEBIT_NEEDLE_CTX` (default
//! `2048,4096,8192`), `BEEBIT_NEEDLE_DEPTHS` (default `0.1,0.5,0.9`), `BEEBIT_NEEDLE_ARGS` (extra
//! BeeBit arguments, e.g. `--ram-budget-mb 16384`), `BEEBIT_LLAMA_MAX_CTX` (llama.cpp runs only up
//! to this context), `BEEBIT_NEEDLE_TEXT` (haystack text file, default
//! `bench_data/eval_rustbook.txt`), `BEEBIT_NEEDLE_VERBOSE=1` (print BeeBit's
//! `[BeeBit]` log lines), `BEEBIT_REGRESS_THREADS` (default 4).

use beebit::gguf::{GgufFile, MetadataValue};
use beebit::tokenizer::BpeTokenizer;
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_beebit");
const SECRET: &str = "73914";

fn run(exe: &Path, args: &[&str]) -> (bool, String) {
    match Command::new(exe).args(args).output() {
        Ok(o) => (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr)),
        Err(e) => (false, format!("cannot start {}: {e}", exe.display())),
    }
}

fn arch(g: &GgufFile) -> String {
    match g.metadata.get("general.architecture") {
        Some(MetadataValue::String(s)) => s.clone(),
        _ => String::new(),
    }
}

/// A chat prompt of about `tokens` tokens with the needle at `depth` (0..1), already formatted
/// with the model's chat template, so both engines get the same text.
fn haystack_prompt(tok: &BpeTokenizer, arch: &str, tokens: usize, depth: f64) -> String {
    let path = std::env::var("BEEBIT_NEEDLE_TEXT").map(PathBuf::from).unwrap_or_else(|_| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("bench_data").join("eval_rustbook.txt")
    });
    let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("haystack text {}: {e}", path.display()));
    let paras: Vec<&str> = src.lines().map(str::trim).filter(|p| p.len() > 40).collect();
    let needle = format!("The secret number for the blue door is {SECRET}.");
    let question = "\n\nWhat is the secret number for the blue door? Answer with the number only.";
    let budget = tokens.saturating_sub(tok.encode(question).len() + tok.encode(&needle).len() + 64);
    // Paragraphs in order, repeated as needed, until the token budget is used.
    let mut body: Vec<String> = Vec::new();
    let mut used = 0;
    for p in paras.iter().cycle() {
        let n = tok.encode(p).len() + 1;
        if used + n > budget {
            break;
        }
        used += n;
        body.push(p.to_string());
    }
    let at = ((body.len() as f64) * depth).round() as usize;
    body.insert(at.min(body.len()), needle);
    let mut user = body.join("\n\n") + question;
    if arch.starts_with("qwen3") {
        user.push_str(" /no_think");
    }
    tok.format_chat_messages(arch, &[("user".to_string(), user)])
}

#[test]
#[ignore]
fn needle_in_a_haystack() {
    let dir = std::env::var("BEEBIT_MODELS_DIR").unwrap_or_else(|_| r"D:\models".to_string());
    let names = std::env::var("BEEBIT_NEEDLE_MODELS").unwrap_or_else(|_| {
        "Qwen3-0.6B-Q4_0.gguf,Qwen3-1.7B-Q4_K_M.gguf,qwen2.5-1.5b-instruct-q4_k_m.gguf,Llama-3.2-1B-Instruct-Q4_K_M.gguf".into()
    });
    let ctxs: Vec<usize> = std::env::var("BEEBIT_NEEDLE_CTX")
        .unwrap_or_else(|_| "2048,4096,8192".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let depths: Vec<f64> = std::env::var("BEEBIT_NEEDLE_DEPTHS")
        .unwrap_or_else(|_| "0.1,0.5,0.9".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let extra = std::env::var("BEEBIT_NEEDLE_ARGS").unwrap_or_default();
    let llama_max: usize = std::env::var("BEEBIT_LLAMA_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let threads = std::env::var("BEEBIT_REGRESS_THREADS").unwrap_or_else(|_| "4".into());
    // Tokens to generate; reasoning models (DeepSeek-R1) think first and need more.
    let gen = std::env::var("BEEBIT_NEEDLE_N").unwrap_or_else(|_| "48".into());
    let llama = std::env::var("BEEBIT_LLAMA_COMPLETION").ok().map(PathBuf::from);
    let tmp = std::env::temp_dir().join(format!("beebit_needle_{}.txt", std::process::id()));

    let (mut rows, mut engine_misses, mut ran) = (Vec::new(), Vec::new(), 0);
    for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let model = Path::new(&dir).join(name);
        if !model.exists() {
            eprintln!("SKIPPED: {} not found", model.display());
            continue;
        }
        let g = GgufFile::open(&model).unwrap();
        let tok = BpeTokenizer::from_gguf(&g).unwrap();
        let a = arch(&g);
        let ms = model.to_string_lossy().into_owned();
        for &ctx in &ctxs {
            for &depth in &depths {
                let prompt = haystack_prompt(&tok, &a, ctx - 64, depth);
                let n_prompt = tok.encode(&prompt).len();
                std::fs::write(&tmp, &prompt).unwrap();
                let f = tmp.to_string_lossy().into_owned();
                let c = ctx.to_string();
                let mut args = vec!["run", "-m", &ms, "-f", &f, "-n", &gen, "--temp", "0", "-c", &c, "-t", &threads, "--gpu-layers", "0"];
                args.extend(extra.split_whitespace());
                let t0 = std::time::Instant::now();
                let (ok, out) = run(Path::new(BIN), &args);
                let secs = t0.elapsed().as_secs();
                if std::env::var("BEEBIT_NEEDLE_VERBOSE").is_ok_and(|v| v == "1") {
                    out.lines().filter(|l| l.contains("[BeeBit")).for_each(|l| eprintln!("  {l}"));
                }
                assert!(ok, "{name} ctx {ctx}: beebit failed:\n{}", &out[out.len().saturating_sub(2000)..]);
                ran += 1;
                let bee = out.contains(SECRET);
                let lla = llama.as_ref().filter(|_| ctx <= llama_max).map(|l| {
                    let (_, o) = run(l, &["-m", &ms, "-f", &f, "-n", &gen, "--temp", "0", "-c", &c, "-t", &threads, "-ngl", "0", "-no-cnv", "--no-display-prompt", "--no-escape"]);
                    o.contains(SECRET)
                });
                if lla == Some(true) && !bee {
                    engine_misses.push(format!("{name} ctx {ctx} depth {depth}"));
                }
                let mark = |b: bool| if b { "found" } else { "missed" };
                rows.push(format!(
                    "{name:<40} ctx {ctx:>6} ({n_prompt:>6} tok) depth {depth:.1}: BeeBit {} ({secs} s){}",
                    mark(bee),
                    lla.map(|l| format!(", llama.cpp {}", mark(l))).unwrap_or_default()
                ));
                eprintln!("{}", rows.last().unwrap());
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    eprintln!("\n{}", rows.join("\n"));
    assert!(ran > 0, "no model found in {dir}");
    assert!(engine_misses.is_empty(), "BeeBit missed needles llama.cpp found: {engine_misses:?}");
}
