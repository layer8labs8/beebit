//! Regression check on real models, local only (no downloads, no Kaggle). For every GGUF in a
//! folder it takes the perplexity line and a greedy chat answer of this build and compares them,
//! text for text, with either a known-good snapshot or a baseline `beebit` build.
//!
//! Snapshot (the usual way): the first run records `.beebit_regress/snapshot.txt` (gitignored);
//! later runs must give the same text. After a change that is meant to change output, look at the
//! differences, then record again with `BEEBIT_REGRESS_UPDATE=1`.
//!
//! ```text
//! BEEBIT_REGRESS_MODELS=D:\models  cargo test --release --test regress_models -- --ignored --nocapture
//! ```
//!
//! Baseline build instead of the snapshot: `BEEBIT_BASELINE_EXE=<old beebit.exe>`.
//! Optional: `BEEBIT_REGRESS_SNAPSHOT=<file>`, `BEEBIT_REGRESS_CHUNKS` (default 3),
//! `BEEBIT_REGRESS_THREADS` (default 4). Models neither build can load are listed and skipped.
//! `BEEBIT_REGRESS_ONLY=qwen2.5-0.5b,BitNet` checks only models whose file name contains a part.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_beebit");

fn run(exe: &Path, args: &[&str]) -> (bool, String) {
    match Command::new(exe).args(args).output() {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            (o.status.success(), s)
        }
        Err(e) => (false, format!("cannot start {}: {e}", exe.display())),
    }
}

fn ppl_line(out: &str) -> Option<String> {
    // "PPL = 14.2854 +/- 1.5588  (mode=..., 1530 scored tokens, 12.3 s)": keep value and error.
    let line = out.lines().find(|l| l.trim_start().starts_with("PPL ="))?;
    Some(line.split("  (").next().unwrap_or(line).trim().to_string())
}

fn answer(out: &str) -> String {
    // Generated text only: drop log lines and timing.
    out.split("[BeeBit Perf]")
        .next()
        .unwrap_or("")
        .lines()
        .filter(|l| !l.starts_with("[BeeBit") && !l.starts_with("Loaded") && !l.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

struct Setup {
    text: String,
    chunks: String,
    threads: String,
}

/// One line per model: `PPL = x +/- y` and the answer, both as quoted strings.
fn outputs(exe: &Path, model: &Path, s: &Setup) -> Option<String> {
    let ms = model.to_string_lossy().into_owned();
    let ppl_args = ["ppl", "-m", &ms, "-f", &s.text, "-c", "512", "--chunks", &s.chunks, "-t", &s.threads, "--gpu-layers", "0"];
    let (ok, out) = run(exe, &ppl_args);
    let ppl = ppl_line(&out).filter(|_| ok)?;
    let run_args = ["run", "-m", &ms, "--chat", "-p", "Name three primary colors.", "-n", "24", "--temp", "0", "-t", &s.threads, "--gpu-layers", "0"];
    let (_, gen) = run(exe, &run_args);
    Some(format!("{ppl:?} {:?}", answer(&gen)))
}

fn read_snapshot(path: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[test]
#[ignore]
fn real_models_match_snapshot_or_baseline() {
    let Ok(dir) = std::env::var("BEEBIT_REGRESS_MODELS") else {
        eprintln!("SKIPPED: set BEEBIT_REGRESS_MODELS=<folder with .gguf files>");
        return;
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let setup = Setup {
        text: root.join("bench_data").join("eval_rustbook.txt").to_string_lossy().into_owned(),
        chunks: std::env::var("BEEBIT_REGRESS_CHUNKS").unwrap_or_else(|_| "3".into()),
        threads: std::env::var("BEEBIT_REGRESS_THREADS").unwrap_or_else(|_| "4".into()),
    };
    let baseline = std::env::var("BEEBIT_BASELINE_EXE").ok().map(PathBuf::from);
    let snap_path = std::env::var("BEEBIT_REGRESS_SNAPSHOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join(".beebit_regress").join("snapshot.txt"));
    let update = std::env::var("BEEBIT_REGRESS_UPDATE").is_ok_and(|v| v == "1");
    // Optional comma-separated file-name parts: check only the models a change touches.
    let only: Vec<String> = std::env::var("BEEBIT_REGRESS_ONLY")
        .map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default();
    let only_matches = |name: &str| only.is_empty() || only.iter().any(|o| name.contains(o.as_str()));
    let mut snap = read_snapshot(&snap_path);
    if update {
        // Re-record only the models checked now; keep the other entries.
        snap.retain(|k, _| !only_matches(k));
    }
    let had_snapshot = !snap.is_empty();
    // A snapshot only means something for the same settings.
    let key_prefix = format!("chunks={} threads={} | ", setup.chunks, setup.threads);

    let mut models: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("BEEBIT_REGRESS_MODELS is not a folder")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .filter(|p| only_matches(&p.file_name().unwrap().to_string_lossy()))
        .collect();
    models.sort();
    assert!(!models.is_empty(), "no .gguf files in {dir}");

    let new = PathBuf::from(BIN);
    let (mut failures, mut checked, mut recorded) = (Vec::new(), 0, 0);
    for m in &models {
        let name = m.file_name().unwrap().to_string_lossy().into_owned();
        let key = format!("{key_prefix}{name}");
        let now = outputs(&new, m, &setup);
        let expected = match &baseline {
            Some(b) => outputs(b, m, &setup),
            None => snap.get(&key).cloned(),
        };
        match (&expected, &now) {
            (None, None) => {
                eprintln!("{name}: not supported (skipped)");
                continue;
            }
            (None, Some(n)) if baseline.is_none() => {
                eprintln!("{name}: RECORDED {n}");
                snap.insert(key, n.clone());
                recorded += 1;
                continue;
            }
            (None, Some(n)) => {
                eprintln!("{name}: NEW (the baseline cannot load it) {n}");
                continue;
            }
            _ => {}
        }
        checked += 1;
        if expected == now {
            eprintln!("{name}: SAME {}", now.as_deref().unwrap_or(""));
        } else {
            eprintln!("{name}: DIFFERENT");
            eprintln!("  expected: {}", expected.as_deref().unwrap_or("no output"));
            eprintln!("  now:      {}", now.as_deref().unwrap_or("no output (failed to load or run)"));
            failures.push(name);
        }
    }
    if recorded > 0 {
        std::fs::create_dir_all(snap_path.parent().unwrap()).unwrap();
        let body: String = snap.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
        std::fs::write(&snap_path, body).unwrap();
        eprintln!("{recorded} models recorded in {}", snap_path.display());
    }
    eprintln!("{checked} models compared, {} different", failures.len());
    if baseline.is_none() && (!had_snapshot || update) {
        eprintln!("snapshot recorded, nothing to compare yet");
    } else {
        assert!(checked > 0, "no model could be compared");
    }
    assert!(failures.is_empty(), "output changed on: {failures:?}");
}
