//! Does the sketched LM head pick the same greedy token as the full head on a real model?
//! Run: BEEBIT_TEST_MODEL=<file.gguf> cargo test --release --test head_accuracy -- --ignored --nocapture

use beebit::engine::{Engine, EngineMode};
use beebit::fast_head::{FastLmHead, LmHeadStrategy};
use beebit::gguf::GgufFile;
use beebit::threadpool::SubCorePool;
use beebit::tokenizer::BpeTokenizer;

const PASSAGE: &str = "The history of the city goes back to the Roman period, when a small fort was built on the hill above the river. During the Middle Ages the town grew into an important market, and its merchants traded wool, salt and timber with ports across the North Sea. In the nineteenth century the arrival of the railway brought new factories, and the population doubled within forty years. Today the old town is known for its narrow streets, its cathedral and a university that attracts students from many countries. Visitors often climb the tower to see the view across the valley, where vineyards cover the southern slopes.";

#[test]
#[ignore]
fn sketch_head_matches_full_head() {
    let model = std::env::var("BEEBIT_TEST_MODEL").expect("BEEBIT_TEST_MODEL");
    let gguf = GgufFile::open(&model).unwrap();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let pool = SubCorePool::new(threads);
    let mut engine = Engine::load(&gguf, &pool, EngineMode::Turbo, 512, None).unwrap();
    let ids = BpeTokenizer::from_gguf(&gguf).unwrap().encode(PASSAGE);
    // Fresh state per pass: recurrent layers (Qwen3.5) must see each token once.
    let pass = |engine: &Engine, head: LmHeadStrategy| {
        let (mut kv, mut sc) = (engine.new_kv_cache(), engine.new_scratch(&pool));
        let t0 = std::time::Instant::now();
        let got: Vec<u32> = ids
            .iter()
            .enumerate()
            .map(|(p, &t)| engine.forward_token_greedy(t, p, &mut kv, &mut sc, &pool, EngineMode::Turbo, head).0)
            .collect();
        (got, t0.elapsed().as_secs_f64() * 1000.0 / ids.len() as f64)
    };
    let (full, ms_full) = pass(&engine, LmHeadStrategy::FullDense);
    let (sketch, ms_sketch) = pass(&engine, LmHeadStrategy::SubspaceTopK(512));
    let wrong = full.iter().zip(&sketch).filter(|(a, b)| a != b).count();
    let kind = if engine.fast_head.vocab_size == 0 { "no sketch for this model" } else { "sketch" };
    let checks = engine.fast_head.full_checks.load(std::sync::atomic::Ordering::Relaxed);
    println!(
        "HEAD {kind}: {wrong}/{} wrong, {ms_sketch:.1} ms/token vs full head {ms_full:.1}, {checks} full checks",
        ids.len()
    );
    // `BEEBIT_HEAD_VARIANTS=1`: which part of the approximation loses tokens (scan or shortlist)?
    if std::env::var("BEEBIT_HEAD_VARIANTS").is_ok() {
        if engine.fast_head.vocab_size == 0 {
            let head = engine.lm_head_q8.as_ref().unwrap_or(&engine.token_embd_q8);
            engine.fast_head = FastLmHead::build(head, &pool);
        }
        engine.fast_head.full_checks.store(0, std::sync::atomic::Ordering::Relaxed);
        let default_half = engine.fast_head.half_scan;
        for (half, k) in [(true, 512), (false, 512), (true, 8192)] {
            engine.fast_head.half_scan = half;
            let (got, ms) = pass(&engine, LmHeadStrategy::SubspaceTopK(k));
            let checks = engine.fast_head.full_checks.swap(0, std::sync::atomic::Ordering::Relaxed);
            let w = full.iter().zip(&got).filter(|(a, b)| a != b).count();
            println!("HEAD variant half_scan={half} k={k}: {w}/{} wrong, {ms:.1} ms/token, {checks} full checks", ids.len());
        }
        engine.fast_head.half_scan = default_half;
    }
    assert!(wrong * 50 <= ids.len(), "the sketched head picks a wrong token in {wrong} of {} places", ids.len());
}
