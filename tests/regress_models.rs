//! Regression check on real models: a baseline `beebit` build and this build must give the same
//! WikiText-style perplexity (bit-identical text) and the same greedy answer on every GGUF in a
//! folder. Runs locally, no downloads.
//!
//! ```text
//! BEEBIT_REGRESS_MODELS=D:\models  BEEBIT_BASELINE_EXE=<old beebit.exe>
//! cargo test --release --test regress_models -- --ignored --nocapture
//! ```
//! Optional: `BEEBIT_REGRESS_CHUNKS` (default 3), `BEEBIT_REGRESS_THREADS` (default 4).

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

#[test]
#[ignore]
fn real_models_match_baseline() {
    let (Ok(dir), Ok(base)) = (std::env::var("BEEBIT_REGRESS_MODELS"), std::env::var("BEEBIT_BASELINE_EXE")) else {
        eprintln!("SKIPPED: set BEEBIT_REGRESS_MODELS and BEEBIT_BASELINE_EXE");
        return;
    };
    let base = PathBuf::from(base);
    let new = PathBuf::from(BIN);
    let chunks = std::env::var("BEEBIT_REGRESS_CHUNKS").unwrap_or_else(|_| "3".into());
    let threads = std::env::var("BEEBIT_REGRESS_THREADS").unwrap_or_else(|_| "4".into());
    let text = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench_data").join("eval_rustbook.txt");
    let text = text.to_string_lossy().into_owned();

    let mut models: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("BEEBIT_REGRESS_MODELS is not a folder")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .collect();
    models.sort();
    assert!(!models.is_empty(), "no .gguf files in {dir}");

    let mut failures = Vec::new();
    let mut checked = 0;
    for m in &models {
        let ms = m.to_string_lossy().into_owned();
        let name = m.file_name().unwrap().to_string_lossy().into_owned();
        let ppl_args = ["ppl", "-m", &ms, "-f", &text, "-c", "512", "--chunks", &chunks, "-t", &threads, "--gpu-layers", "0"];
        let (ok_b, out_b) = run(&base, &ppl_args);
        let (ok_n, out_n) = run(&new, &ppl_args);
        if !ok_b && !ok_n {
            eprintln!("{name}: not supported by either build (skipped)");
            continue;
        }
        let (pb, pn) = (ppl_line(&out_b), ppl_line(&out_n));
        let run_args = ["run", "-m", &ms, "--chat", "-p", "Name three primary colors.", "-n", "24", "--temp", "0", "-t", &threads, "--gpu-layers", "0"];
        let (_, gen_b) = run(&base, &run_args);
        let (_, gen_n) = run(&new, &run_args);
        let (ab, an) = (answer(&gen_b), answer(&gen_n));
        checked += 1;
        let same = pb.is_some() && pb == pn && ab == an;
        eprintln!(
            "{name}: {} | base {} | new {}",
            if same { "SAME" } else { "DIFFERENT" },
            pb.as_deref().unwrap_or("no PPL"),
            pn.as_deref().unwrap_or("no PPL")
        );
        if !same {
            if ab != an {
                eprintln!("  answer base: {ab:?}\n  answer new:  {an:?}");
            }
            failures.push(name);
        }
    }
    eprintln!("{checked} models checked, {} different", failures.len());
    assert!(checked > 0, "no model could be checked");
    assert!(failures.is_empty(), "output changed on: {failures:?}");
}
