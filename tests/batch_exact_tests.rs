//! Batched forward (prefill, speculative verification) vs one-token decode on real models.
//! Greedy speculative decoding gives the same text as plain decoding only if both paths agree, so
//! this compares, token by token, the decode logits with the batched pass on the same tokens.
//!
//! ```text
//! BEEBIT_MODELS_DIR=D:\models  cargo test --release --test batch_exact_tests -- --ignored --nocapture
//! ```

use beebit::engine::{Engine, EngineMode};
use beebit::gguf::GgufFile;
use beebit::threadpool::SubCorePool;
use beebit::tokenizer::BpeTokenizer;

fn nll(logits: &[f32], target: u32) -> f64 {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = logits.iter().map(|&l| (l as f64 - mx).exp()).sum::<f64>().ln() + mx;
    lse - logits[target as usize] as f64
}

#[test]
#[ignore]
fn batched_pass_matches_decode_on_real_models() {
    let dir = std::env::var("BEEBIT_MODELS_DIR").unwrap_or_else(|_| r"D:\models".to_string());
    let text = "A hash map stores key-value pairs. It hashes each key to pick a bucket, handles collisions \
                by chaining or probing, and grows its table when the load factor gets too high.";
    let mut report = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    entries.sort();
    let only = std::env::var("BEEBIT_BATCH_MODELS").unwrap_or_default();
    for path in entries.iter().filter(|p| p.extension().is_some_and(|e| e == "gguf")) {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !only.is_empty() && !only.split(',').any(|o| o.trim() == name) {
            continue;
        }
        let g = GgufFile::open(path).unwrap();
        let tok = BpeTokenizer::from_gguf(&g).unwrap();
        let mut ids = tok.encode(text);
        if let Some(b) = tok.bos_token_id {
            ids.insert(0, b);
        }
        let pool = SubCorePool::new(4);
        let mut eng = Engine::load(&g, &pool, EngineMode::Exact, 512, None).unwrap();
        // Sliding-window models: also check a window shorter than the text.
        let windows: Vec<usize> = if eng.cfg.swa_period > 0 { vec![eng.cfg.swa_window, 8] } else { vec![0] };
        for &w in &windows {
        if eng.cfg.swa_period > 0 {
            eng.cfg.swa_window = w;
        }
        // Decode, one token at a time.
        let mut kv = eng.new_kv_cache();
        let mut sc = eng.new_scratch(&pool);
        let mut lg = Vec::new();
        let mut dec = Vec::new();
        let mut dec_arg = Vec::new();
        for (pos, &t) in ids.iter().enumerate().take(ids.len() - 1) {
            eng.forward_token_logits(t, pos, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg);
            dec.push(nll(&lg, ids[pos + 1]));
            dec_arg.push(lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0);
        }
        // Batched pass over the same tokens.
        let mut kv = eng.new_kv_cache();
        let mut nlls = Vec::new();
        eng.eval_chunk_nlls(&ids, None, 0, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg, &mut nlls);
        let n = dec.len().min(nlls.len());
        let max_diff = (0..n).map(|i| (dec[i] - nlls[i]).abs()).fold(0.0, f64::max);
        let exact = (0..n).filter(|&i| dec[i] == nlls[i]).count();
        if std::env::var("BEEBIT_BATCH_DIFFS").is_ok_and(|v| v == "1") {
            let d: Vec<String> = (0..n).map(|i| format!("{:.3}", dec[i] - nlls[i])).collect();
            eprintln!("  per-position nll(decode)-nll(batch): {}", d.join(" "));
            eprintln!("  mean nll decode {:.4} batch {:.4}", dec[..n].iter().sum::<f64>() / n as f64, nlls[..n].iter().sum::<f64>() / n as f64);
        }
        let line = format!(
            "{:<45} {n} tokens: bit-identical {exact}/{n}, max |nll diff| {max_diff:.2e}{}",
            path.file_name().unwrap().to_string_lossy(),
            if w > 0 { format!(" (window {w})") } else { String::new() }
        );
        eprintln!("{line}");
        report.push((line, max_diff));
        }
    }
    eprintln!("\n{}", report.iter().map(|r| r.0.clone()).collect::<Vec<_>>().join("\n"));
    assert!(!report.is_empty(), "no model in {dir}");
    // Speculative decoding must give exactly the plain-decode text, so batch == decode bit for bit.
    let bad: Vec<&str> = report.iter().filter(|r| r.1 != 0.0).map(|r| r.0.as_str()).collect();
    assert!(bad.is_empty(), "batched pass differs from decode:\n{}", bad.join("\n"));
}
