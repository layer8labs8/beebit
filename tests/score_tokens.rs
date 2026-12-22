//! Scores given token ids with a real model, one by one, to compare with another engine:
//! `BEEBIT_SCORE_MODEL=<gguf> BEEBIT_SCORE_IDS=<file> cargo test --release --test score_tokens -- --ignored --nocapture`
//! Each line of the file is `<n>: <ids>`; for every id after the first `n` the log-probability and
//! the token the model prefers are printed as `S <line> <index> <id> <logprob> <best id> <best logprob>`.

use beebit::engine::{Engine, EngineMode};
use beebit::gguf::GgufFile;
use beebit::threadpool::SubCorePool;

#[test]
#[ignore]
fn score_tokens() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let text = std::fs::read_to_string(var("BEEBIT_SCORE_IDS")).unwrap();
    let gguf = GgufFile::open(var("BEEBIT_SCORE_MODEL")).unwrap();
    let threads = std::env::var("BEEBIT_REGRESS_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let pool = SubCorePool::new(threads);
    let eng = Engine::load(&gguf, &pool, EngineMode::Turbo, 2048, None).unwrap();
    let mut sc = eng.new_scratch(&pool);
    let mut logits = Vec::new();
    for (line, row) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let (n, ids) = row.split_once(':').unwrap();
        let n: usize = n.trim().parse().unwrap();
        let ids: Vec<u32> = ids.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let mut kv = eng.new_kv_cache();
        for pos in 0..ids.len() - 1 {
            eng.forward_token_logits(ids[pos], pos, &mut kv, &mut sc, &pool, EngineMode::Turbo, &mut logits);
            if pos + 1 < n {
                continue;
            }
            let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
            let max = logits[best] as f64;
            let sum = logits.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
            let lp = |t: usize| logits[t] as f64 - max - sum;
            println!("S {line} {} {} {:.5} {best} {:.5}", pos + 1, ids[pos + 1], lp(ids[pos + 1] as usize), lp(best));
        }
    }
}
