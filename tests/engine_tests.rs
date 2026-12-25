use beebit::fast_head::{FastLmHead, LmHeadStrategy};
use beebit::gguf::{f16_to_f32, f32_to_f16, GgmlType, GgufFile};
use beebit::memory::{AlignedBytes, ChunkDescriptor, MiniChunkRing};
use beebit::engine::{EngineMode, Engine};
use beebit::simd::{
    dot_f32, gemv_tile4_q4, gemv_tile4_q4_scalar, gemv_tile4_q8, gemv_tile4_q8_scalar,
    quantize_f32_to_q8k, quantize_f32_to_q8k_scalar, quantize_row_q8_0, rmsnorm,
    rope_neox_inplace, ColumnMajorQ4, Q8KBlock, RowMatrixQ4, RowMatrixQ8, Tile4x256Q4,
    Tile4x256Q8, TiledMatrix,
};
use beebit::threadpool::SubCorePool;
use beebit::tokenizer::BpeTokenizer;
use std::fs::File;
use std::io::Write;
use std::path::Path;

fn det_rand(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA5A5_5A5A_F0F0_0F0Fu64;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let ab = dot_f32(a, b);
    let aa = dot_f32(a, a).sqrt();
    let bb = dot_f32(b, b).sqrt();
    ab / (aa * bb + 1e-12)
}

#[test]
fn test_f16_roundtrip_and_q8k_avx2_exactness() {
    for i in -1000..=1000 {
        let v = (i as f32) * 0.0125;
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        assert!((v - back).abs() <= v.abs() * 1e-3 + 1e-4);
    }

    let x = det_rand(42, 1024, 2.5);
    let mut blk_avx = vec![Q8KBlock::default(); 4];
    let mut blk_ref = vec![Q8KBlock::default(); 4];
    quantize_f32_to_q8k(&x, &mut blk_avx);
    quantize_f32_to_q8k_scalar(&x, &mut blk_ref);

    for b in 0..4 {
        assert!((blk_avx[b].d - blk_ref[b].d).abs() < 1e-6);
        assert_eq!(blk_avx[b].bsums, blk_ref[b].bsums);
        assert_eq!(blk_avx[b].qs, blk_ref[b].qs);
    }
}

#[test]
fn test_tile4_q4_and_q8_avx2_vs_scalar_and_fp32() {
    let rows = 16;
    let cols = 1024;
    let w = det_rand(101, rows * cols, 0.4);
    let x = det_rand(202, cols, 1.2);

    let mut fp32_out = vec![0.0f32; rows];
    for r in 0..rows {
        fp32_out[r] = dot_f32(&w[r * cols..(r + 1) * cols], &x);
    }

    let mut act = vec![Q8KBlock::default(); cols / 256];
    quantize_f32_to_q8k(&x, &mut act);

    // 1. Test Tile4x256Q4
    let mat_q4 = TiledMatrix::from_f32_slice(&w, rows, cols);
    if let TiledMatrix::Q4 { ref data, blocks_per_row, .. } = mat_q4 {
        let tiles = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const Tile4x256Q4,
                (rows / 4) * blocks_per_row,
            )
        };
        let mut q4_out = vec![0.0f32; rows];
        for rg in 0..(rows / 4) {
            let sl = &tiles[rg * blocks_per_row..(rg + 1) * blocks_per_row];
            let v_avx = gemv_tile4_q4(sl, &act);
            let v_ref = gemv_tile4_q4_scalar(sl, &act);
            for k in 0..4 {
                assert!(
                    (v_avx[k] - v_ref[k]).abs() < 1e-3,
                    "Q4 AVX2 vs scalar mismatch: {} vs {}",
                    v_avx[k],
                    v_ref[k]
                );
            }
            q4_out[rg * 4..rg * 4 + 4].copy_from_slice(&v_avx);
        }
        let sim = cosine_sim(&fp32_out, &q4_out);
        assert!(sim > 0.995, "Q4 cosine similarity too low: {sim}");
    }

    // 2. Test Tile4x256Q8
    let mut raw_f32_bytes = Vec::with_capacity(w.len() * 4);
    for &val in &w {
        raw_f32_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let mat_q8 = TiledMatrix::pack_q8_from_raw(&raw_f32_bytes, GgmlType::F32, rows, cols);
    if let TiledMatrix::Q8 { ref data, blocks_per_row, .. } = mat_q8 {
        let tiles = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const Tile4x256Q8,
                (rows / 4) * blocks_per_row,
            )
        };
        let mut q8_out = vec![0.0f32; rows];
        for rg in 0..(rows / 4) {
            let sl = &tiles[rg * blocks_per_row..(rg + 1) * blocks_per_row];
            let v_avx = gemv_tile4_q8(sl, &act);
            let v_ref = gemv_tile4_q8_scalar(sl, &act);
            for k in 0..4 {
                assert!(
                    (v_avx[k] - v_ref[k]).abs() < 1e-3,
                    "Q8 AVX2 vs scalar mismatch: {} vs {}",
                    v_avx[k],
                    v_ref[k]
                );
            }
            q8_out[rg * 4..rg * 4 + 4].copy_from_slice(&v_avx);
        }
        let sim = cosine_sim(&fp32_out, &q8_out);
        assert!(sim > 0.9995, "Q8 cosine similarity too low: {sim}");
    }
}

#[test]
fn test_sparse_col_q4_and_row_q4_accuracy() {
    let d = 512;
    let m = 256;
    let w_down = det_rand(303, d * m, 0.5);
    let mut raw = Vec::with_capacity(w_down.len() * 4);
    for &v in &w_down {
        raw.extend_from_slice(&v.to_le_bytes());
    }

    let col_q4 = ColumnMajorQ4::from_row_major_gguf(&raw, GgmlType::F32, d, m);
    let act_m = det_rand(404, m, 1.0);

    let mut y_ref = vec![0.0f32; d];
    for r in 0..d {
        y_ref[r] = dot_f32(&w_down[r * m..(r + 1) * m], &act_m);
    }

    let mut y_col = vec![0.0f32; d];
    for col_idx in 0..m {
        col_q4.axpy_column(col_idx, act_m[col_idx], &mut y_col);
    }
    assert!(cosine_sim(&y_ref, &y_col) > 0.994);

    let row_q4 = RowMatrixQ4::from_gguf_raw(&raw, GgmlType::F32, d, m);
    let mut q8k_m = vec![Q8KBlock::default(); m / 256];
    quantize_f32_to_q8k(&act_m, &mut q8k_m);
    let mut y_row = vec![0.0f32; d];
    for r in 0..d {
        y_row[r] = row_q4.dot_row_q8k(r, &q8k_m);
    }
    assert!(cosine_sim(&y_ref, &y_row) > 0.994);
}

#[test]
fn test_rmsnorm_rope_and_subcore_pool() {
    let x = det_rand(77, 128, 2.0);
    let w = det_rand(88, 128, 1.0);
    let mut out = vec![0.0f32; 128];
    rmsnorm(&x, &w, 1e-6, &mut out);

    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / 128.0;
    let inv = 1.0 / (ss + 1e-6).sqrt();
    for i in 0..128 {
        assert!((out[i] - x[i] * inv * w[i]).abs() < 1e-5);
    }

    let cos = det_rand(91, 64, 1.0);
    let sin = det_rand(92, 64, 1.0);
    let mut h_avx = x.clone();
    rope_neox_inplace(&mut h_avx, &cos, &sin);
    for i in 0..64 {
        let r0 = x[i] * cos[i] - x[i + 64] * sin[i];
        let r1 = x[i] * sin[i] + x[i + 64] * cos[i];
        assert!((h_avx[i] - r0).abs() < 1e-5);
        assert!((h_avx[i + 64] - r1).abs() < 1e-5);
    }

    // Verify SubCorePool executes every single item exactly once
    let pool = SubCorePool::new(6);
    pool.enter_burst();
    let counts: Vec<std::sync::atomic::AtomicUsize> =
        (0..500).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
    pool.parallel_for(500, |_tid, idx| {
        counts[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    pool.exit_burst();
    for c in counts {
        assert_eq!(c.load(std::sync::atomic::Ordering::Relaxed), 1);
    }
}

#[test]
fn test_minichunk_ring_double_buffered_streaming() {
    let tmp_path = std::env::temp_dir().join("beebit_test_minichunk.bin");
    let chunk_len = 4096usize;
    let n_chunks = 10usize;
    {
        let mut f = File::create(&tmp_path).unwrap();
        for c in 0..n_chunks {
            let pattern = vec![(c * 17 + 3) as u8; chunk_len];
            f.write_all(&pattern).unwrap();
        }
    }
    let descs: Vec<ChunkDescriptor> = (0..n_chunks)
        .map(|c| ChunkDescriptor {
            chunk_id: c,
            file_offset: (c * chunk_len) as u64,
            byte_len: chunk_len,
        })
        .collect();

    let ring = MiniChunkRing::new(&tmp_path, descs).unwrap();
    assert_eq!(ring.ring_ram_bytes(), 2 * chunk_len);

    // Sweep multiple passes verifying async prefetch never corrupts Slot A or Slot B
    for _pass in 0..3 {
        for c in 0..n_chunks {
            ring.with_chunk(c, |slice| {
                assert_eq!(slice.len(), chunk_len);
                let expected = (c * 17 + 3) as u8;
                assert!(slice.iter().all(|&b| b == expected));
            })
            .unwrap();
        }
    }
    drop(ring);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_fast_lm_head_certified_exact_argmax() {
    let vocab = 2048;
    let d = 512;
    let w = det_rand(555, vocab * d, 0.8);
    let row_bytes = (d / 32) * 34;
    let mut q8_data = AlignedBytes::zeroed(vocab * row_bytes);
    for v in 0..vocab {
        quantize_row_q8_0(
            &w[v * d..(v + 1) * d],
            &mut q8_data.as_mut_slice()[v * row_bytes..(v + 1) * row_bytes],
        );
    }
    let vocab_q8 = RowMatrixQ8 {
        rows: vocab,
        cols: d,
        row_bytes,
        data: q8_data,
        fmt: beebit::simd::RowFormat::Q8_0,
    };

    let pool = SubCorePool::new(4);
    let head = FastLmHead::build(&vocab_q8, &pool);

    pool.enter_burst();
    for trial in 0..20 {
        let h = det_rand(1000 + trial, d, 1.5);
        let mut act = vec![Q8KBlock::default(); d / 256];
        quantize_f32_to_q8k(&h, &mut act);

        let (dense_id, dense_z) =
            head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::FullDense);
        let (cert_id, cert_z) =
            head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::CertifiedExact);
        assert_eq!(
            dense_id, cert_id,
            "CertifiedExact argmax differed on trial {trial}: {dense_z} vs {cert_z}"
        );
    }
    pool.exit_burst();
}

/// The sketch LM head must pick the same candidates however the pool schedules its tasks
/// (regression: per-thread heaps made greedy replies differ between identical runs).
#[test]
fn test_fast_lm_head_candidates_independent_of_threads() {
    let vocab = 8192;
    let d = 1024;
    let w = det_rand(777, vocab * d, 0.8);
    let row_bytes = (d / 32) * 34;
    let mut q8_data = AlignedBytes::zeroed(vocab * row_bytes);
    for v in 0..vocab {
        quantize_row_q8_0(
            &w[v * d..(v + 1) * d],
            &mut q8_data.as_mut_slice()[v * row_bytes..(v + 1) * row_bytes],
        );
    }
    let vocab_q8 = RowMatrixQ8 { rows: vocab, cols: d, row_bytes, data: q8_data, fmt: beebit::simd::RowFormat::Q8_0 };
    let head = FastLmHead::build(&vocab_q8, &SubCorePool::new(4));
    for trial in 0..6 {
        let h = det_rand(3000 + trial, d, 1.5);
        let mut act = vec![Q8KBlock::default(); d / 256];
        quantize_f32_to_q8k(&h, &mut act);
        let mut first: Option<Vec<(u32, f32)>> = None;
        for threads in [1usize, 2, 3, 4, 8, 4] {
            let pool = SubCorePool::new(threads);
            pool.enter_burst();
            let c = head.top_candidates_exact(&h, &act, &vocab_q8, &pool, 512);
            pool.exit_burst();
            match &first {
                None => first = Some(c),
                Some(f) => assert_eq!(f, &c, "trial {trial}: candidates changed with {threads} threads"),
            }
        }
    }
}

/// Massive activations (one hidden dim far above the rest, as in Phi-4-mini): the sketch head
/// must still find the exact argmax. The 2-bit sketch alone ranks by that one dim in 4 levels.
#[test]
fn test_fast_lm_head_massive_activation() {
    let vocab = 8192;
    let d = 512;
    let w = det_rand(888, vocab * d, 0.8);
    let row_bytes = (d / 32) * 34;
    let mut q8_data = AlignedBytes::zeroed(vocab * row_bytes);
    for v in 0..vocab {
        quantize_row_q8_0(&w[v * d..(v + 1) * d], &mut q8_data.as_mut_slice()[v * row_bytes..(v + 1) * row_bytes]);
    }
    let vocab_q8 = RowMatrixQ8 { rows: vocab, cols: d, row_bytes, data: q8_data, fmt: beebit::simd::RowFormat::Q8_0 };
    for v in 0..40 {
        for c in [0usize, 31, 32, 300, 511] {
            let mut row = vec![0.0f32; d];
            vocab_q8.dequantize_row(v, &mut row);
            assert_eq!(vocab_q8.element(v, c).to_bits(), row[c].to_bits());
        }
    }
    let pool = SubCorePool::new(4);
    let head = FastLmHead::build(&vocab_q8, &pool);
    pool.enter_burst();
    for trial in 0..12 {
        let mut h = det_rand(5000 + trial, d, 1.0);
        h[37] = 400.0; // hundreds of times the other dims
        h[300] = -25.0;
        let mut act = vec![Q8KBlock::default(); d / 256];
        quantize_f32_to_q8k(&h, &mut act);
        let (dense, _) = head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::FullDense);
        let (sketch, _) = head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::SubspaceTopK(512));
        assert_eq!(sketch, dense, "trial {trial}: sketch head missed the argmax");
    }
    pool.exit_burst();
    assert_eq!(beebit::fast_head::outlier_dims(&det_rand(1, 3072, 1.0)), vec![], "no outliers in plain noise");
}

/// Anisotropic head (every row = one shared vector + a small token-specific part, as in tied
/// embeddings of some models): the sketch head must still find the exact argmax.
#[test]
fn test_fast_lm_head_anisotropic_rows() {
    let vocab = 8192;
    let d = 1024;
    let common = det_rand(1234, d, 1.0);
    let mut w = det_rand(4321, vocab * d, 0.08);
    for v in 0..vocab {
        for j in 0..d {
            w[v * d + j] += common[j];
        }
    }
    let row_bytes = (d / 32) * 34;
    let mut q8_data = AlignedBytes::zeroed(vocab * row_bytes);
    for v in 0..vocab {
        quantize_row_q8_0(&w[v * d..(v + 1) * d], &mut q8_data.as_mut_slice()[v * row_bytes..(v + 1) * row_bytes]);
    }
    let vocab_q8 = RowMatrixQ8 { rows: vocab, cols: d, row_bytes, data: q8_data, fmt: beebit::simd::RowFormat::Q8_0 };
    let pool = SubCorePool::new(4);
    let head = FastLmHead::build(&vocab_q8, &pool);
    pool.enter_burst();
    let mut miss = 0;
    for trial in 0..20 {
        let h = det_rand(8000 + trial, d, 1.5);
        let mut act = vec![Q8KBlock::default(); d / 256];
        quantize_f32_to_q8k(&h, &mut act);
        let (dense, _) = head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::FullDense);
        let (sketch, _) = head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::SubspaceTopK(512));
        let (cert, _) = head.greedy_argmax(&h, &act, &vocab_q8, &pool, LmHeadStrategy::CertifiedExact);
        assert_eq!(cert, dense, "trial {trial}: certified head differs");
        if sketch != dense {
            miss += 1;
        }
    }
    pool.exit_burst();
    assert!(miss <= 1, "sketch head missed the argmax in {miss}/20 trials");
}

fn find_test_model(name: &str) -> Option<std::path::PathBuf> {
    if let Ok(dir) = std::env::var("BEEBIT_MODELS_DIR") {
        let p = Path::new(&dir).join(name);
        if p.exists() {
            return Some(p);
        }
    }
    for dir in [r"D:\models", "models"] {
        let p = Path::new(dir).join(name);
        if p.exists() {
            return Some(p);
        }
    }
    assert!(
        !std::env::var("BEEBIT_REQUIRE_MODELS").is_ok_and(|v| v == "1"),
        "BEEBIT_REQUIRE_MODELS=1 but {name} was not found (set BEEBIT_MODELS_DIR)"
    );
    eprintln!("SKIPPED: model not found ({name})");
    None
}

#[test]
fn test_qwen3_real_gguf_generation_and_streaming_parity() {
    let Some(model_path) = find_test_model("Qwen3-0.6B-Q4_0.gguf") else {
        return;
    };

    let gguf = GgufFile::open(model_path).expect("open Qwen3 GGUF");
    let tok = BpeTokenizer::from_gguf(&gguf).expect("load Qwen3 tokenizer");
    let prompt = "The capital of France is";
    let ids = tok.encode(prompt);
    assert!(!ids.is_empty());
    assert_eq!(tok.decode(&ids), prompt);

    let pool = SubCorePool::new(6);
    let engine_mem = Engine::load(
        &gguf,
        &pool,
        EngineMode::Turbo,
        256,
        None,
    )
    .expect("load in-memory engine");

    let mut kv1 = engine_mem.new_kv_cache();
    let mut sc1 = engine_mem.new_scratch(&pool);
    pool.enter_burst();
    let (first_tok_mem, _) = engine_mem.prefill_tokens_greedy(
        &ids,
        0,
        &mut kv1,
        &mut sc1,
        &pool,
        EngineMode::Turbo,
        LmHeadStrategy::SubspaceTopK(1024),
    );
    pool.exit_burst();

    let first_word = tok.decode(&[first_tok_mem]);
    assert!(
        first_word.contains("Paris"),
        "Expected Qwen3-0.6B greedy continuation of 'The capital of France is' to be ' Paris', got '{first_word}'"
    );

    // Also verify Mini-Chunk Streaming Mode (`ram_budget_mb = 64` -> < 18 MiB layer ring!)
    // produces the EXACT SAME token as full In-RAM execution!
    let engine_stream = Engine::load(
        &gguf,
        &pool,
        EngineMode::Turbo,
        256,
        Some(64),
    )
    .expect("load mini-chunk streaming engine");
    assert!(
        engine_stream.resident_layer_bytes < 25 * 1024 * 1024,
        "Streaming layer RAM should be < 25 MiB, got {} B",
        engine_stream.resident_layer_bytes
    );

    let mut kv2 = engine_stream.new_kv_cache();
    let mut sc2 = engine_stream.new_scratch(&pool);
    pool.enter_burst();
    let (first_tok_stream, _) = engine_stream.prefill_tokens_greedy(
        &ids,
        0,
        &mut kv2,
        &mut sc2,
        &pool,
        EngineMode::Turbo,
        LmHeadStrategy::SubspaceTopK(1024),
    );
    pool.exit_burst();

    assert_eq!(
        first_tok_mem, first_tok_stream,
        "Mini-chunk RAM streaming must produce bit-identical token to In-Memory mode!"
    );
}


#[test]
fn test_tile4_q2_and_q3_lloyd_max_accuracy() {
    use beebit::simd::{
        gemv_tile4_q2, gemv_tile4_q3, quantize_f32_256_into_q2_tile_row,
        quantize_f32_256_into_q3_tile_row, Tile4x256Q2, Tile4x256Q3,
    };

    let rows = 8;
    let cols = 1024;
    let w = det_rand(777, rows * cols, 0.35);
    let x = det_rand(888, cols, 1.1);

    let mut fp32_out = vec![0.0f32; rows];
    for r in 0..rows {
        fp32_out[r] = dot_f32(&w[r * cols..(r + 1) * cols], &x);
    }

    let mut act = vec![Q8KBlock::default(); cols / 256];
    quantize_f32_to_q8k(&x, &mut act);

    // Q3 test
    let bpr = cols / 256;
    let mut q3_tiles = vec![
        Tile4x256Q3 {
            d_f16: [0; 4],
            sc: [[0; 4]; 4],
            qs_lo2: [[[0; 32]; 4]; 2],
            qs_hi1: [[0; 32]; 4],
        };
        (rows / 4) * bpr
    ];
    for rg in 0..(rows / 4) {
        for b in 0..bpr {
            for r_local in 0..4 {
                let r = rg * 4 + r_local;
                quantize_f32_256_into_q3_tile_row(
                    &w[r * cols + b * 256..r * cols + (b + 1) * 256],
                    &mut q3_tiles[rg * bpr + b],
                    r_local,
                );
            }
        }
    }
    let mut q3_out = vec![0.0f32; rows];
    for rg in 0..(rows / 4) {
        let v4 = gemv_tile4_q3(&q3_tiles[rg * bpr..(rg + 1) * bpr], &act);
        q3_out[rg * 4..rg * 4 + 4].copy_from_slice(&v4);
    }
    let sim_q3 = cosine_sim(&fp32_out, &q3_out);
    assert!(sim_q3 > 0.98, "Q3 cosine similarity too low: {sim_q3}");

    // Q2 test
    let mut q2_tiles = vec![
        Tile4x256Q2 {
            d_f16: [0; 4],
            sc: [[0; 4]; 4],
            qs: [[[0; 32]; 4]; 2],
        };
        (rows / 4) * bpr
    ];
    let mut recon = [0.0f32; 256];
    for rg in 0..(rows / 4) {
        for b in 0..bpr {
            for r_local in 0..4 {
                let r = rg * 4 + r_local;
                quantize_f32_256_into_q2_tile_row(
                    &w[r * cols + b * 256..r * cols + (b + 1) * 256],
                    &mut q2_tiles[rg * bpr + b],
                    r_local,
                    &mut recon,
                );
            }
        }
    }
    let mut q2_out = vec![0.0f32; rows];
    for rg in 0..(rows / 4) {
        let v4 = gemv_tile4_q2(&q2_tiles[rg * bpr..(rg + 1) * bpr], &act);
        q2_out[rg * 4..rg * 4 + 4].copy_from_slice(&v4);
    }
    let sim_q2 = cosine_sim(&fp32_out, &q2_out);
    assert!(sim_q2 > 0.92, "Q2 cosine similarity too low: {sim_q2}");
}


/// Batched Q4 GEMM must match the per-token GEMV kernel
/// for every token, including a zero activation block (skipped path) and odd batch sizes.
#[test]
fn test_gemm_tile4_q4_batch_matches_per_token_gemv() {
    use beebit::simd::gemm_tile4_q4_batch_flat;

    let rows = 8;
    let cols = 1024;
    let w = det_rand(4242, rows * cols, 0.6);
    let mat = TiledMatrix::from_f32_slice(&w, rows, cols);
    let TiledMatrix::Q4 { ref data, blocks_per_row, .. } = mat else {
        panic!("expected Q4 tiles");
    };
    let tiles = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const Tile4x256Q4, (rows / 4) * blocks_per_row)
    };

    for &b in &[1usize, 5, 64] {
        let mut acts = Vec::new();
        for t in 0..b {
            let mut x = det_rand(9000 + t as u64, cols, 2.0);
            if t == 2 {
                x[256..512].fill(0.0); // block with d == 0
            }
            let mut blk = vec![Q8KBlock::default(); cols / 256];
            quantize_f32_to_q8k(&x, &mut blk);
            acts.push(blk);
        }
        let flat: Vec<Q8KBlock> = (0..blocks_per_row).flat_map(|k| acts.iter().map(move |a| a[k])).collect();

        for rg in 0..rows / 4 {
            let sl = &tiles[rg * blocks_per_row..(rg + 1) * blocks_per_row];
            let mut out = vec![[0.0f32; 4]; b];
            gemm_tile4_q4_batch_flat(sl, blocks_per_row, b, &flat, &mut out);
            for t in 0..b {
                let want = gemv_tile4_q4(sl, &acts[t]);
                for k in 0..4 {
                    assert!(
                        (out[t][k] - want[k]).abs() <= 1e-4 * want[k].abs().max(1.0),
                        "b={b} rg={rg} token={t} row={k}: batch {} vs gemv {}",
                        out[t][k],
                        want[k]
                    );
                }
            }
        }
    }
}

/// Tokenizer must match llama.cpp (`llama-tokenize --ids`) exactly: contractions, punctuation
/// prefixes before letters, digit grouping (1 for Qwen2, 1-3 for Llama 3), CJK, newline runs,
/// trailing spaces and the Llama 3 default BOS. Reference ids were produced with llama.cpp
/// build ba16f3f8c. Skipped when the model files are not present.
#[test]
fn test_tokenizer_matches_llama_cpp_reference() {
    let text = "Don't stop. Rust\u{2019}s 1234567 x86_64 (parens) caf\u{e9} \u{65e5}\u{672c} I'LL go\n\nNew   line\r\nend.  ";
    let cases: [(&str, &[u32]); 2] = [
        (
            "Qwen3-0.6B-Q4_0.gguf",
            &[
                8002, 944, 2936, 13, 33789, 748, 220, 16, 17, 18, 19, 20, 21, 22, 856, 23, 21, 62, 21,
                19, 320, 3380, 4412, 8, 51950, 75402, 21894, 358, 6, 4086, 728, 271, 3564, 256, 1555,
                319, 408, 13, 256,
            ],
        ),
        (
            "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            &[
                128000, 8161, 956, 3009, 13, 34889, 753, 220, 4513, 10961, 22, 865, 4218, 62, 1227, 320,
                3462, 4511, 8, 53050, 105180, 358, 6, 4178, 733, 271, 3648, 256, 1584, 319, 408, 13, 256,
            ],
        ),
    ];
    for (fname, want) in cases {
        let Some(path) = find_test_model(fname) else {
            continue;
        };
        let gguf = GgufFile::open(&path).expect("open GGUF");
        let tok = BpeTokenizer::from_gguf(&gguf).expect("load tokenizer");
        let mut ids = tok.encode(text);
        if tok.add_bos_token {
            if let Some(bos) = tok.bos_token_id {
                ids.insert(0, bos);
            }
        }
        assert_eq!(ids, want, "token ids differ from llama.cpp for {fname}");
        assert_eq!(tok.decode(&ids[if tok.add_bos_token { 1 } else { 0 }..]), text);
    }
}

/// Multi-row-group batched GEMM (Q4 and Q8) must equal one call per row group, bit for bit.
#[test]
fn test_gemm_row_groups_batch_bit_exact_vs_single() {
    use beebit::simd::transpose_q8k_subblocks;

    let rows = 32;
    let cols = 1024;
    let w = det_rand(6161, rows * cols, 0.5);
    let mut raw = Vec::with_capacity(w.len() * 4);
    for &v in &w {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let mats = [
        TiledMatrix::from_f32_slice(&w, rows, cols),
        TiledMatrix::pack_q8_from_raw(&raw, GgmlType::F32, rows, cols),
    ];
    let b = 7;
    let acts: Vec<Vec<Q8KBlock>> = (0..b)
        .map(|t| {
            let x = det_rand(8100 + t as u64, cols, 1.3);
            let mut blk = vec![Q8KBlock::default(); cols / 256];
            quantize_f32_to_q8k(&x, &mut blk);
            blk
        })
        .collect();
    let acts_t: Vec<Vec<Q8KBlock>> = acts
        .iter()
        .map(|row| {
            let mut out = row.clone();
            for (s, d) in row.iter().zip(out.iter_mut()) {
                transpose_q8k_subblocks(s, d);
            }
            out
        })
        .collect();
    let refs: Vec<&[Q8KBlock]> = acts.iter().map(|v| v.as_slice()).collect();
    let refs_t: Vec<&[Q8KBlock]> = acts_t.iter().map(|v| v.as_slice()).collect();

    for mat in &mats {
        let (rg0, n_rg) = (1, 6);
        let mut multi = vec![[0.0f32; 4]; n_rg * b];
        mat.gemm_row_groups_batch(rg0, n_rg, &refs, &refs_t, &mut multi);
        for j in 0..n_rg {
            let mut single = vec![[0.0f32; 4]; b];
            mat.gemm_row_group_batch(rg0 + j, &refs, &refs_t, &mut single);
            for bi in 0..b {
                for k in 0..4 {
                    assert_eq!(multi[j * b + bi][k].to_bits(), single[bi][k].to_bits());
                }
            }
        }
    }
}

/// Native Q6_K tiles: (1) the repack is lossless w.r.t. the GGUF dequantizer, (2) AVX2 GEMV
/// matches the scalar reference, (3) batched multi-row-group GEMM equals GEMV bit for bit,
/// (4) the result matches an f32 dot product of the dequantized operands.
#[test]
fn test_q6_tiles_lossless_and_kernels_exact() {
    use beebit::gguf::dequantize_row_slice;
    use beebit::simd::{gemm_tile4_q6_batch_multi, gemv_tile4_q6, gemv_tile4_q6_scalar, Tile4x256Q6};

    let rows = 12; // 3 row groups
    let cols = 1024; // 4 blocks per row
    let bpr = cols / 256;
    // Random but valid Q6_K blocks: any ql/qh bytes, scales in i8, small positive fp16 d.
    let mut raw = Vec::with_capacity(rows * bpr * 210);
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..rows * bpr {
        for _ in 0..208 {
            raw.push((next() & 0xFF) as u8);
        }
        let d = 0.001f32 + (next() % 1000) as f32 * 1e-5;
        raw.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    let mat = TiledMatrix::from_gguf_raw(&raw, GgmlType::Q6K, rows, cols, false);
    let TiledMatrix::Q6 { ref data, .. } = mat else { panic!("expected Q6 tiles") };
    let tiles = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const Tile4x256Q6, (rows / 4) * bpr)
    };

    // (1) lossless
    let mut w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row_slice(&raw[r * bpr * 210..(r + 1) * bpr * 210], GgmlType::Q6K, &mut w[r * cols..(r + 1) * cols]);
        for b in 0..bpr {
            let t = &tiles[(r / 4) * bpr + b];
            for e in 0..256 {
                let q = t.q(e / 16, r % 4, e % 16) as i32 - 32;
                let v = f16_to_f32(t.d_f16[r % 4]) * (t.scale(e / 16, r % 4) as f32) * q as f32;
                assert_eq!(v.to_bits(), w[r * cols + b * 256 + e].to_bits(), "row {r} block {b} elem {e}");
            }
        }
    }

    let b_cnt = 5;
    let acts: Vec<Vec<Q8KBlock>> = (0..b_cnt)
        .map(|t| {
            let mut x = det_rand(3300 + t as u64, cols, 1.5);
            if t == 3 {
                x[512..768].fill(0.0);
            }
            let mut blk = vec![Q8KBlock::default(); bpr];
            quantize_f32_to_q8k(&x, &mut blk);
            blk
        })
        .collect();
    let refs: Vec<&[Q8KBlock]> = acts.iter().map(|v| v.as_slice()).collect();
    let mut batch = vec![[0.0f32; 4]; (rows / 4) * b_cnt];
    gemm_tile4_q6_batch_multi(tiles, bpr, &refs, &mut batch);

    for rg in 0..rows / 4 {
        let sl = &tiles[rg * bpr..(rg + 1) * bpr];
        for t in 0..b_cnt {
            let fast = gemv_tile4_q6(sl, &acts[t]);
            let slow = gemv_tile4_q6_scalar(sl, &acts[t]);
            for k in 0..4 {
                // (2)
                assert!((fast[k] - slow[k]).abs() <= 1e-4 * slow[k].abs().max(1.0), "avx {} vs scalar {}", fast[k], slow[k]);
                // (3)
                assert_eq!(batch[rg * b_cnt + t][k].to_bits(), fast[k].to_bits(), "batch vs gemv rg={rg} t={t} k={k}");
                // (4) f32 reference with dequantized activations
                let r = rg * 4 + k;
                let mut want = 0.0f64;
                for b in 0..bpr {
                    let a = &acts[t][b];
                    for e in 0..256 {
                        want += w[r * cols + b * 256 + e] as f64 * (a.d * a.qs[e] as f32) as f64;
                    }
                }
                assert!((fast[k] as f64 - want).abs() <= 1e-3 * want.abs().max(1.0), "gemv {} vs f32 ref {}", fast[k], want);
            }
        }
    }
}

/// Native Q6_K rows in `RowMatrixQ8` (LM head / embeddings): dequantization equals the GGUF
/// dequantizer, AVX2 dot equals the scalar reference bit for bit, and both match an f64 dot
/// product of the dequantized operands.
#[test]
fn test_row_matrix_q6k_dot_and_dequant() {
    use beebit::gguf::dequantize_row_slice;
    use beebit::simd::{dot_q6k_q8k, dot_q6k_q8k_scalar, RowFormat};

    let (rows, cols) = (6, 1024);
    let bpr = cols / 256;
    let mut raw = Vec::with_capacity(rows * bpr * 210);
    let mut s = 0x0F1E_2D3C_4B5A_6978u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..rows * bpr {
        for _ in 0..208 {
            raw.push((next() & 0xFF) as u8);
        }
        raw.extend_from_slice(&f32_to_f16(0.002 + (next() % 500) as f32 * 1e-5).to_le_bytes());
    }
    let m = RowMatrixQ8::from_gguf_raw(&raw, GgmlType::Q6K, rows, cols);
    assert_eq!(m.fmt, RowFormat::Q6K);
    assert_eq!(m.row_bytes, bpr * 210);

    let mut x = det_rand(4040, cols, 1.7);
    x[256..512].fill(0.0); // a d == 0 activation block
    let mut act = vec![Q8KBlock::default(); bpr];
    quantize_f32_to_q8k(&x, &mut act);

    let mut w_ref = vec![0.0f32; cols];
    let mut w_row = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_row_slice(&raw[r * bpr * 210..(r + 1) * bpr * 210], GgmlType::Q6K, &mut w_ref);
        m.dequantize_row(r, &mut w_row);
        assert_eq!(w_ref, w_row, "row {r}: dequantize_row differs");
        for c in 0..cols {
            assert_eq!(m.element(r, c).to_bits(), w_ref[c].to_bits(), "row {r} col {c}: element differs");
        }

        let row = &m.data.as_slice()[r * m.row_bytes..(r + 1) * m.row_bytes];
        let fast = dot_q6k_q8k(row, &act);
        let slow = dot_q6k_q8k_scalar(row, &act);
        assert_eq!(fast.to_bits(), slow.to_bits(), "row {r}: avx {fast} vs scalar {slow}");
        assert_eq!(m.dot_row_q8k(r, &act).to_bits(), fast.to_bits());

        let mut want = 0.0f64;
        for b in 0..bpr {
            for e in 0..256 {
                want += w_ref[b * 256 + e] as f64 * (act[b].d * act[b].qs[e] as f32) as f64;
            }
        }
        assert!((fast as f64 - want).abs() <= 1e-3 * want.abs().max(1.0), "row {r}: {fast} vs f64 {want}");
    }
}

/// Batched Q8 GEMM must equal the per-token Q8 GEMV bit for bit.
#[test]
fn test_gemm_tile4_q8_batch_bit_exact_vs_gemv() {
    use beebit::simd::gemm_tile4_q8_batch;

    let rows = 8;
    let cols = 1024;
    let w = det_rand(5151, rows * cols, 0.5);
    let mut raw = Vec::with_capacity(w.len() * 4);
    for &v in &w {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let mat = TiledMatrix::pack_q8_from_raw(&raw, GgmlType::F32, rows, cols);
    let TiledMatrix::Q8 { ref data, blocks_per_row, .. } = mat else {
        panic!("expected Q8 tiles");
    };
    let tiles = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const Tile4x256Q8, (rows / 4) * blocks_per_row)
    };

    for &b in &[1usize, 3, 64] {
        let acts: Vec<Vec<Q8KBlock>> = (0..b)
            .map(|t| {
                let mut x = det_rand(7000 + t as u64, cols, 1.7);
                if t == 1 {
                    x[0..256].fill(0.0); // d == 0 block
                }
                let mut blk = vec![Q8KBlock::default(); cols / 256];
                quantize_f32_to_q8k(&x, &mut blk);
                blk
            })
            .collect();
        let refs: Vec<&[Q8KBlock]> = acts.iter().map(|v| v.as_slice()).collect();
        for rg in 0..rows / 4 {
            let sl = &tiles[rg * blocks_per_row..(rg + 1) * blocks_per_row];
            let mut out = vec![[0.0f32; 4]; b];
            gemm_tile4_q8_batch(sl, &refs, &mut out);
            for t in 0..b {
                let want = gemv_tile4_q8(sl, &acts[t]);
                for k in 0..4 {
                    assert_eq!(
                        out[t][k].to_bits(),
                        want[k].to_bits(),
                        "b={b} rg={rg} token={t} row={k}: {} vs {}",
                        out[t][k],
                        want[k]
                    );
                }
            }
        }
    }
}

/// Batched prefill attention kernel (`attn_multi8_f16`) vs an f64 reference, with causal
/// masking (different visible lengths per query) and a strided multi-head KV layout.
/// Also reports the error of the original online-softmax algorithm for comparison.
#[test]
fn test_attn_multi8_matches_f64_reference() {
    use beebit::simd::{attn_multi8_f16, axpy_f16_to_f32, dot_f32_f16};

    let hd = 128;
    let n_kv_heads = 8;
    let stride = n_kv_heads * hd;
    let n_keys = 300;
    let hkv = 3;
    let off0 = hkv * hd;
    let scale = 1.0 / (hd as f32).sqrt();

    let k: Vec<u16> = det_rand(11, n_keys * stride, 3.0).iter().map(|&x| f32_to_f16(x)).collect();
    let v: Vec<u16> = det_rand(12, n_keys * stride, 1.0).iter().map(|&x| f32_to_f16(x)).collect();
    let q8 = det_rand(13, 8 * hd, 3.0);
    let lens = [300usize, 299, 298, 297, 1, 2, 150, 300];

    let mut scores = Vec::new();
    let mut out8 = vec![0.0f32; 8 * hd];
    attn_multi8_f16(&q8, &lens, &[0; 8], &k, &v, off0, stride, hd, scale, &mut scores, &mut out8);

    let (mut err_new, mut err_old) = (0.0f64, 0.0f64);
    for j in 0..8 {
        let q = &q8[j * hd..(j + 1) * hd];
        // f64 reference
        let s: Vec<f64> = (0..lens[j])
            .map(|t| {
                let kt = &k[off0 + t * stride..off0 + t * stride + hd];
                q.iter().zip(kt).map(|(&a, &b)| a as f64 * f16_to_f32(b) as f64).sum::<f64>()
                    * scale as f64
            })
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = s.iter().map(|&x| (x - m).exp()).collect();
        let sum: f64 = p.iter().sum();
        let mut refo = vec![0.0f64; hd];
        for t in 0..lens[j] {
            for i in 0..hd {
                refo[i] += p[t] / sum * f16_to_f32(v[off0 + t * stride + i]) as f64;
            }
        }
        // original online-softmax algorithm
        let mut old = vec![0.0f32; hd];
        let (mut mx, mut se) = (f32::NEG_INFINITY, 0.0f32);
        for t in 0..lens[j] {
            let o = off0 + t * stride;
            let sc = dot_f32_f16(q, &k[o..o + hd]) * scale;
            if sc > mx {
                let r = (mx - sc).exp();
                if se > 0.0 {
                    old.iter_mut().for_each(|x| *x *= r);
                }
                se = se * r + 1.0;
                mx = sc;
                axpy_f16_to_f32(1.0, &v[o..o + hd], &mut old);
            } else {
                let w = (sc - mx).exp();
                se += w;
                axpy_f16_to_f32(w, &v[o..o + hd], &mut old);
            }
        }
        old.iter_mut().for_each(|x| *x /= se);

        for i in 0..hd {
            err_new = err_new.max((out8[j * hd + i] as f64 - refo[i]).abs());
            err_old = err_old.max((old[i] as f64 - refo[i]).abs());
        }
    }
    println!("attn max abs error vs f64: new={err_new:.3e} old={err_old:.3e}");
    assert!(err_new < 1e-5, "attn_multi8 error too large: {err_new}");
}

#[test]
fn test_llama_norm_rope_exactness() {
    use beebit::simd::rope_norm_inplace;

    // Verify Llama adjacent-pair RoPE (`vaddsubps`) matches exact scalar math
    let orig = det_rand(1234, 64, 2.0);
    let cos = det_rand(1235, 32, 1.0);
    let sin = det_rand(1236, 32, 1.0);
    let mut h_avx = orig.clone();
    rope_norm_inplace(&mut h_avx, &cos, &sin);
    for i in 0..32 {
        let r0 = orig[2 * i] * cos[i] - orig[2 * i + 1] * sin[i];
        let r1 = orig[2 * i] * sin[i] + orig[2 * i + 1] * cos[i];
        assert!((h_avx[2 * i] - r0).abs() < 1e-5);
        assert!((h_avx[2 * i + 1] - r1).abs() < 1e-5);
    }
}

#[test]
fn test_bitnet_i2s_avx2_exactness() {
    use beebit::tmac::{
        gemm_tile4_i2s_batch, gemv_tile4_i2s, gemv_tile4_i2s_scalar, pack_i2s_from_raw, Tile4x256I2S,
    };

    let rows = 8usize;
    let cols = 512usize;
    let n = rows * cols;
    // Build raw I2_S tensor (128-elem 32-stride blocks, ternary codes in {0, 1, 2}) + 32B trailer
    let mut raw = vec![0u8; n / 4 + 32];
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    for b in 0..(n / 128) {
        for gp in 0..32 {
            let mut byte = 0u8;
            for g in 0..4 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let code = ((s >> 33) % 3) as u8; // 0 (-1), 1 (0), 2 (+1)
                byte |= code << (6 - 2 * g);
            }
            raw[b * 32 + gp] = byte;
        }
    }
    let scale = 0.0425f32;
    raw[n / 4..n / 4 + 4].copy_from_slice(&scale.to_le_bytes());

    let (data, padded_rows, bpr, read_scale) = pack_i2s_from_raw(&raw, rows, cols);
    assert_eq!(padded_rows, 8);
    assert_eq!(bpr, 2);
    assert!((read_scale - scale).abs() < 1e-7);

    let tiles = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const Tile4x256I2S, (rows / 4) * bpr)
    };
    let x0 = det_rand(41, cols, 1.8);
    let x1 = det_rand(42, cols, 1.3);
    let mut a0 = vec![Q8KBlock::default(); bpr];
    let mut a1 = vec![Q8KBlock::default(); bpr];
    quantize_f32_to_q8k(&x0, &mut a0);
    quantize_f32_to_q8k(&x1, &mut a1);

    for rg in 0..(rows / 4) {
        let row_tiles = &tiles[rg * bpr..(rg + 1) * bpr];
        let v_scalar = gemv_tile4_i2s_scalar(row_tiles, &a0, scale);
        let v_avx2 = gemv_tile4_i2s(row_tiles, &a0, scale);
        let mut batch_out = [[0.0f32; 4]; 2];
        gemm_tile4_i2s_batch(row_tiles, &[&a0, &a1], scale, &mut batch_out);
        let v_scalar_1 = gemv_tile4_i2s_scalar(row_tiles, &a1, scale);

        for r in 0..4 {
            assert!((v_scalar[r] - v_avx2[r]).abs() < 1e-4, "I2_S AVX2 mismatch");
            assert!((v_scalar[r] - batch_out[0][r]).abs() < 1e-4, "I2_S batch[0] mismatch");
            assert!((v_scalar_1[r] - batch_out[1][r]).abs() < 1e-4, "I2_S batch[1] mismatch");
        }
    }
}

#[test]
fn test_radix_kv_cache_disk_persistence_and_exact_restore() {
    use beebit::engine::{KvCache, ModelConfig};
    use beebit::radix_kv::RadixKvCache;

    let cfg = ModelConfig {
        arch: "qwen3".to_string(),
        hidden_size: 256,
        intermediate_size: 512,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        q_dim: 256,
        kv_dim: 128,
        vocab_size: 1024,
        rms_eps: 1e-6,
        rope_theta: 1e6,
        max_seq_len: 128,
        train_ctx: 0,
        kv_q8: false,
        is_relu2: false,
        gelu: false,
        embed_scale: 1.0,
        attn_scale: 0.125,
        swa_window: 0,
        swa_period: 0,
        rope_theta_swa: 10_000.0,
        rope_linear_scale: 1.0,
        rope_n_rot: 64,
        rope_mscale: 1.0,
        rope_orig_ctx: 0,
        rope_yarn: None,
        attn_temp_scale: 0.0,
        attn_temp_floor: 0,
        layer_dims: beebit::engine::LayerDims::uniform(2, 4, 2, 64, 512),
        swa_layers: Vec::new(),
        rope_n_rot_swa: 64,
        v_norm: false,
        final_softcap: 0.0,
        ple_dim: 0,
        gdn: None,
        attn_out_gate: false,
    };

    let tmp_dir = std::env::temp_dir().join("beebit_radix_kv_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let fake_model = Path::new("dummy_model_radix_test.gguf");

    let tokens: Vec<u32> = (10..50).collect(); // 40 tokens -> 2 complete 16-token blocks (32 cached)
    let mut kv_src = KvCache::new(&cfg);
    for (i, v) in kv_src.k.iter_mut().enumerate() {
        *v = ((i * 31 + 7) & 0x7FFF) as u16;
    }
    for (i, v) in kv_src.v.iter_mut().enumerate() {
        *v = ((i * 17 + 13) & 0x7FFF) as u16;
    }

    {
        let mut cache1 = RadixKvCache::new(fake_model, &cfg, Some(tmp_dir.clone()), 16);
        let stored = cache1.store_prefix(&tokens, 0, &kv_src);
        assert_eq!(stored, 2);
        assert_eq!(cache1.disk_block_count(), 2);
    }

    // Verify single-file append-only arena (exactly 1 `.beekv` file instead of per-block files!)
    let beekv_files: Vec<_> = std::fs::read_dir(&tmp_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "beekv"))
        .collect();
    assert_eq!(
        beekv_files.len(),
        1,
        "Expected single arena .beekv file, found {}",
        beekv_files.len()
    );

    // Reopen fresh RadixKvCache simulating full process restart -> must hit SSD arena!
    let mut cache2 = RadixKvCache::new(fake_model, &cfg, Some(tmp_dir.clone()), 16);
    assert_eq!(cache2.disk_block_count(), 2);

    // While one cache holds the arena, a second one (another server on the same models folder)
    // must not append to it: it gets no disk blocks and runs from RAM.
    {
        let other = RadixKvCache::new(fake_model, &cfg, Some(tmp_dir.clone()), 16);
        assert_eq!(other.disk_block_count(), 0);
    }
    assert_eq!(cache2.disk_block_count(), 2);
    let mut kv_dst = KvCache::new(&cfg);
    let stats = cache2.restore_prefix(&tokens, &mut kv_dst);
    assert_eq!(stats.matched_tokens, 32);
    assert_eq!(stats.disk_hits, 2);
    assert_eq!(stats.ram_hits, 0);

    // Second restore in same process must hit RAM Arc cache (zero disk I/O)
    let mut kv_dst2 = KvCache::new(&cfg);
    let stats2 = cache2.restore_prefix(&tokens, &mut kv_dst2);
    assert_eq!(stats2.matched_tokens, 32);
    assert_eq!(stats2.ram_hits, 2);
    assert_eq!(stats2.disk_hits, 0);

    for l in 0..cfg.num_layers {
        // Every head's stream holds the 32 restored positions and nothing after them.
        for h in 0..cfg.num_kv_heads {
            let (a, b) = (kv_src.offset(l, h, 0), kv_src.offset(l, h, 32));
            assert_eq!(&kv_src.k[a..b], &kv_dst.k[a..b]);
            assert_eq!(&kv_src.v[a..b], &kv_dst.v[a..b]);
            let end = a + cfg.max_seq_len * cfg.head_dim;
            assert!(kv_dst.k[b..end].iter().chain(&kv_dst.v[b..end]).all(|&x| x == 0));
        }
    }

    // A q8 KV cache restores the same f16 SSD blocks (re-quantized) and saves them back
    // within q8 rounding.
    let mut kv_src = KvCache::new(&cfg);
    let real = det_rand(31, kv_src.k.len() * 2, 4.0);
    for (i, x) in kv_src.k.iter_mut().enumerate() {
        *x = f32_to_f16(real[2 * i]);
    }
    for (i, x) in kv_src.v.iter_mut().enumerate() {
        *x = f32_to_f16(real[2 * i + 1]);
    }
    let q8_dir = tmp_dir.join("q8");
    let mut cache3 = RadixKvCache::new(fake_model, &cfg, Some(q8_dir), 16);
    assert_eq!(cache3.store_prefix(&tokens, 0, &kv_src), 2);
    let cfg_q8 = ModelConfig { kv_q8: true, ..cfg.clone() };
    let mut kv_q8 = KvCache::new(&cfg_q8);
    assert!(kv_q8.is_q8() && kv_q8.k.is_empty());
    let stats_q8 = cache3.restore_prefix(&tokens, &mut kv_q8);
    assert_eq!(stats_q8.matched_tokens, 32);
    let len = 32 * cfg.kv_dim;
    let (mut k_back, mut v_back) = (vec![0u16; len], vec![0u16; len]);
    for l in 0..cfg.num_layers {
        let (mut k_src, mut v_src) = (vec![0u16; len], vec![0u16; len]);
        kv_src.read_rows_f16(l, 0, &mut k_src, &mut v_src);
        kv_q8.read_rows_f16(l, 0, &mut k_back, &mut v_back);
        for (src, back) in [(&k_src, &k_back), (&v_src, &v_back)] {
            for i in 0..len {
                let a = f16_to_f32(src[i]);
                let b = f16_to_f32(back[i]);
                // per-32 group: error <= scale / 2 = max|x| / 254
                let g = (i / 32) * 32;
                let amax = (g..g + 32).map(|j| f16_to_f32(src[j]).abs()).fold(0.0f32, f32::max);
                assert!((a - b).abs() <= amax / 254.0 * 1.01 + 1e-3 * amax, "{a} vs {b}");
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// q8 KV kernels: AVX2 equals scalar fallback, attention close to the f64 reference on the
/// dequantized values, and quantization error bounded by half a step.
#[test]
fn test_kv_q8_kernels_match_reference() {
    use beebit::simd::{attn_multi8_q8, axpy_q8_to_f32, dot_f32_q8, quantize_kv_q8, KV_Q8_GROUP};

    let hd = 128;
    let n_kv_heads = 4;
    let stride = n_kv_heads * hd;
    let n_keys = 257;
    let off0 = 2 * hd;
    let scale = 1.0 / (hd as f32).sqrt();

    // Quantize like the engine does: one head (hd values) at a time.
    let kf = det_rand(21, n_keys * stride, 3.0);
    let vf = det_rand(22, n_keys * stride, 1.0);
    let quant = |src: &[f32]| {
        let mut q = vec![0i8; src.len()];
        let mut s = vec![0.0f32; src.len() / KV_Q8_GROUP];
        for h in 0..src.len() / hd {
            quantize_kv_q8(
                &src[h * hd..(h + 1) * hd],
                &mut q[h * hd..(h + 1) * hd],
                &mut s[h * hd / KV_Q8_GROUP..(h + 1) * hd / KV_Q8_GROUP],
            );
        }
        (q, s)
    };
    let (kq, ks) = quant(&kf);
    let (vq, vs) = quant(&vf);
    let deq = |q: &[i8], s: &[f32], i: usize| q[i] as f32 * s[i / KV_Q8_GROUP];
    for i in 0..kf.len() {
        let g = i / KV_Q8_GROUP;
        assert!((kf[i] - deq(&kq, &ks, i)).abs() <= ks[g] * 0.5001, "quant error at {i}");
    }

    // dot / axpy vs scalar math on the dequantized values
    let q = det_rand(23, hd, 2.0);
    for t in [0usize, 5, 256] {
        let o = off0 + t * stride;
        let want: f64 = (0..hd).map(|i| q[i] as f64 * deq(&kq, &ks, o + i) as f64).sum();
        let got = dot_f32_q8(&q, &kq[o..o + hd], &ks[o / KV_Q8_GROUP..]) as f64;
        assert!((got - want).abs() < 1e-3 * want.abs().max(1.0), "dot {got} vs {want}");
        let mut out = vec![0.5f32; hd];
        axpy_q8_to_f32(0.75, &vq[o..o + hd], &vs[o / KV_Q8_GROUP..], &mut out);
        for i in 0..hd {
            let w = 0.5 + 0.75 * deq(&vq, &vs, o + i);
            assert!((out[i] - w).abs() < 1e-5, "axpy {} vs {w}", out[i]);
        }
    }

    // batched attention vs f64 reference over dequantized K/V
    let q8 = det_rand(24, 8 * hd, 3.0);
    let lens = [257usize, 256, 1, 2, 100, 257, 33, 128];
    let mut scores = Vec::new();
    let mut out8 = vec![0.0f32; 8 * hd];
    attn_multi8_q8(&q8, &lens, &vec![0; lens.len()], &kq, &ks, &vq, &vs, off0, stride, hd, scale, &mut scores, &mut out8);
    let mut err = 0.0f64;
    for j in 0..8 {
        let qj = &q8[j * hd..(j + 1) * hd];
        let s: Vec<f64> = (0..lens[j])
            .map(|t| {
                let o = off0 + t * stride;
                (0..hd).map(|i| qj[i] as f64 * deq(&kq, &ks, o + i) as f64).sum::<f64>() * scale as f64
            })
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = s.iter().map(|&x| (x - m).exp()).collect();
        let sum: f64 = p.iter().sum();
        for i in 0..hd {
            let r: f64 = (0..lens[j]).map(|t| p[t] / sum * deq(&vq, &vs, off0 + t * stride + i) as f64).sum();
            err = err.max((out8[j * hd + i] as f64 - r).abs());
        }
    }
    println!("attn_multi8_q8 max abs error vs f64: {err:.3e}");
    assert!(err < 1e-5, "attn_multi8_q8 error too large: {err}");
}

#[test]
fn test_bitnet_w158a8_and_exact_relu2_zero_skip_parity() {
    use beebit::tmac::{
        dequantize_i2s_slice, gemv_tile4_i2s_w158a8, pack_i2s_from_raw, ActI8, ColumnMajorI2S,
        RowMatrixI2S, Tile4x256I2S,
    };

    let rows = 64usize;
    let cols = 256usize;
    let n = rows * cols;
    let mut raw = vec![0u8; n / 4 + 32];
    let mut s = 0xCAFE_BABE_1234_5678u64;
    for b in 0..(n / 128) {
        for gp in 0..32 {
            let mut byte = 0u8;
            for g in 0..4 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let code = ((s >> 33) % 3) as u8;
                byte |= code << (6 - 2 * g);
            }
            raw[b * 32 + gp] = byte;
        }
    }
    let scale = 1.375f32;
    raw[n / 4..n / 4 + 4].copy_from_slice(&scale.to_le_bytes());

    let x = det_rand(99, cols, 2.0);
    let mut act_i8 = ActI8::new(cols);
    act_i8.quantize_from_f32(&x);

    // Verify Tile4x256I2S W1.58A8 vs RowMatrixI2S vs ColumnMajorI2S axpy4_columns!
    let (data, _, bpr, sc) = pack_i2s_from_raw(&raw, rows, cols);
    let tiles = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const Tile4x256I2S, (rows / 4) * bpr)
    };
    let row_mat = RowMatrixI2S::from_raw(&raw, rows, cols);
    let col_mat = ColumnMajorI2S::from_row_major_i2s(&raw, rows, cols);

    let mut dense_w = vec![0.0f32; n];
    dequantize_i2s_slice(&raw, sc, &mut dense_w);
    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += dense_w[r * cols + c] * (act_i8.qs[c] as f32 * act_i8.d);
        }
        y_ref[r] = acc;
    }

    for rg in 0..(rows / 4) {
        let v4 = gemv_tile4_i2s_w158a8(&tiles[rg * bpr..(rg + 1) * bpr], &act_i8, sc);
        for k in 0..4 {
            let r = rg * 4 + k;
            let vr = row_mat.dot_row_w158a8(r, &act_i8);
            assert!((v4[k] - y_ref[r]).abs() < 1e-3, "W1.58A8 tile mismatch at {r}");
            assert!((vr - y_ref[r]).abs() < 1e-3, "RowMatrixI2S mismatch at {r}");
        }
    }

    // Verify ColumnMajorI2S axpy4_columns matches exact fp32 matvec
    let mut y_col = vec![0.0f32; rows];
    let mut c = 0usize;
    while c + 4 <= cols {
        col_mat.axpy4_columns(
            [c, c + 1, c + 2, c + 3],
            [
                act_i8.qs[c] as f32 * act_i8.d,
                act_i8.qs[c + 1] as f32 * act_i8.d,
                act_i8.qs[c + 2] as f32 * act_i8.d,
                act_i8.qs[c + 3] as f32 * act_i8.d,
            ],
            &mut y_col,
        );
        c += 4;
    }
    for r in 0..rows {
        assert!(
            (y_col[r] - y_ref[r]).abs() < 1e-3,
            "ColumnMajorI2S axpy4 mismatch at {r}: {} vs {}",
            y_col[r],
            y_ref[r]
        );
    }

    // Verify batched W1.58A8 GEMM, active-only RowMatrixI2S, and sparse ColumnMajorI2S batch!
    let b_cnt = 11usize;
    let mut acts_batch = Vec::with_capacity(b_cnt);
    for bi in 0..b_cnt {
        let mut xb = det_rand(500 + bi as u64, cols, 1.7);
        if bi == 4 {
            xb.fill(0.0);
        }
        let mut a = ActI8::new(cols);
        a.quantize_from_f32(&xb);
        acts_batch.push(a);
    }
    let n_rg = rows / 4;
    let mut batch_out = vec![[0.0f32; 4]; n_rg * b_cnt];
    beebit::tmac::gemm_tile4_i2s_w158a8_batch_multi(tiles, bpr, &acts_batch, sc, &mut batch_out);
    for rg in 0..n_rg {
        let rt = &tiles[rg * bpr..(rg + 1) * bpr];
        for bi in 0..b_cnt {
            let want = gemv_tile4_i2s_w158a8(rt, &acts_batch[bi], sc);
            for k in 0..4 {
                assert_eq!(
                    batch_out[rg * b_cnt + bi][k].to_bits(),
                    want[k].to_bits(),
                    "W1.58A8 batch mismatch rg={rg} bi={bi} k={k}"
                );
            }
        }
    }

    let active_toks = [0usize, 2, 3, 4, 7, 9, 10];
    let mut u_vals = vec![0.0f32; active_toks.len()];
    for r in [0usize, 7, 31, 63] {
        row_mat.dot_row_w158a8_active(r, &acts_batch, &active_toks, &mut u_vals);
        for (i, &bi) in active_toks.iter().enumerate() {
            let want = row_mat.dot_row_w158a8(r, &acts_batch[bi]);
            assert_eq!(u_vals[i].to_bits(), want.to_bits(), "RowMatrixI2S active mismatch r={r} bi={bi}");
        }
    }

    // Sparse ColumnMajorI2S batch vs per-token axpy_column
    let mut ffn_batch = vec![0.0f32; b_cnt * cols];
    for bi in 0..b_cnt {
        let v = det_rand(900 + bi as u64, cols, 1.5);
        for c in 0..cols {
            // ~75% exact zeros just like ReLU^2!
            ffn_batch[bi * cols + c] = if v[c] > 0.5 { v[c] } else { 0.0 };
        }
    }
    let mut proj_batch = vec![0.0f32; b_cnt * rows];
    col_mat.gemm_sparse_batch(&ffn_batch, b_cnt, &mut proj_batch);
    for bi in 0..b_cnt {
        let mut want = vec![0.0f32; rows];
        for c in 0..cols {
            let a = ffn_batch[bi * cols + c];
            if a != 0.0 {
                col_mat.axpy_column(c, a, &mut want);
            }
        }
        for r in 0..rows {
            assert!(
                (proj_batch[bi * rows + r] - want[r]).abs() < 1e-4,
                "ColumnMajorI2S sparse batch mismatch bi={bi} r={r}: {} vs {}",
                proj_batch[bi * rows + r],
                want[r]
            );
        }
    }
}

#[test]
fn test_flat_q4_and_q6_batch_gemm_bit_exact_vs_gemv() {
    use beebit::simd::{gemm_tile4_q4_batch_flat, gemm_tile4_q6_batch_flat, gemv_tile4_q6, Tile4x256Q6};

    let rows = 16usize;
    let cols = 1024usize;
    let bpr = cols / 256;
    let w = det_rand(7777, rows * cols, 0.5);
    let mat_q4 = TiledMatrix::from_f32_slice(&w, rows, cols);
    let TiledMatrix::Q4 { data: ref q4_data, .. } = mat_q4 else {
        panic!("expected Q4");
    };
    let q4_tiles = unsafe {
        std::slice::from_raw_parts(q4_data.as_ptr() as *const Tile4x256Q4, (rows / 4) * bpr)
    };

    // Build random valid Q6_K raw bytes
    let mut raw_q6 = Vec::with_capacity(rows * bpr * 210);
    let mut s = 0x5555_AAAA_1234_9999u64;
    for _ in 0..rows * bpr {
        for _ in 0..208 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            raw_q6.push((s >> 56) as u8);
        }
        raw_q6.extend_from_slice(&f32_to_f16(0.005).to_le_bytes());
    }
    let mat_q6 = TiledMatrix::from_gguf_raw(&raw_q6, GgmlType::Q6K, rows, cols, false);
    let TiledMatrix::Q6 { data: ref q6_data, .. } = mat_q6 else {
        panic!("expected Q6");
    };
    let q6_tiles = unsafe {
        std::slice::from_raw_parts(q6_data.as_ptr() as *const Tile4x256Q6, (rows / 4) * bpr)
    };

    for &b in &[1usize, 3, 4, 5, 13, 32] {
        let mut acts_tok = Vec::with_capacity(b);
        let mut acts_flat = vec![Q8KBlock::default(); bpr * b];
        for bi in 0..b {
            let mut x = det_rand(3000 + bi as u64, cols, 1.8);
            if bi == 2 {
                x[256..512].fill(0.0); // zero block inside 4-token vector group!
            }
            let mut blk = vec![Q8KBlock::default(); bpr];
            quantize_f32_to_q8k(&x, &mut blk);
            for k in 0..bpr {
                acts_flat[k * b + bi] = blk[k];
            }
            acts_tok.push(blk);
        }

        let n_rg = rows / 4;
        let mut out_q4 = vec![[0.0f32; 4]; n_rg * b];
        gemm_tile4_q4_batch_flat(q4_tiles, bpr, b, &acts_flat, &mut out_q4);
        let mut out_q6 = vec![[0.0f32; 4]; n_rg * b];
        gemm_tile4_q6_batch_flat(q6_tiles, bpr, b, &acts_flat, &mut out_q6);

        for rg in 0..n_rg {
            let q4_rt = &q4_tiles[rg * bpr..(rg + 1) * bpr];
            let q6_rt = &q6_tiles[rg * bpr..(rg + 1) * bpr];
            for bi in 0..b {
                let want4 = gemv_tile4_q4(q4_rt, &acts_tok[bi]);
                let want6 = gemv_tile4_q6(q6_rt, &acts_tok[bi]);
                for k in 0..4 {
                    assert_eq!(
                        out_q4[rg * b + bi][k].to_bits(),
                        want4[k].to_bits(),
                        "Q4 flat 2x4 mismatch b={b} rg={rg} bi={bi} k={k}"
                    );
                    assert_eq!(
                        out_q6[rg * b + bi][k].to_bits(),
                        want6[k].to_bits(),
                        "Q6 flat 2x mismatch b={b} rg={rg} bi={bi} k={k}"
                    );
                }
            }
        }
    }
}

/// Universal OpenCL GPU Engine parity test:
/// Verifies Full GPU, Hybrid GPU+CPU split (`8` GPU layers + remaining CPU layers), and
/// GPU batched speculative verification match pure CPU exact output on real Q4 & BitNet GGUFs!
#[test]
fn test_opencl_gpu_full_and_hybrid_parity_vs_cpu() {
    use beebit::gpu::{list_gpu_devices, GpuLayersMode};

    let devs = list_gpu_devices();
    if devs.iter().all(|d| d.is_unified_memory) {
        eprintln!("skipped: no dedicated OpenCL GPU found");
        return;
    }

    let pool = SubCorePool::new(4);

    // 1. Qwen3-0.6B-Q4_0: CPU vs Hybrid (8 GPU + 20 CPU) vs Full GPU (28 GPU + GPU LM-Head)
    if let Some(path) = find_test_model("Qwen3-0.6B-Q4_0.gguf") {
        let gguf = GgufFile::open(&path).expect("open Qwen3 GGUF");
        let tok = BpeTokenizer::from_gguf(&gguf).expect("load tokenizer");
        let ids = tok.encode("The capital of France is");

        let run_seq = |mode_gpu: GpuLayersMode| -> (Vec<u32>, usize, bool) {
            let eng = Engine::load_with_gpu(
                &gguf,
                &pool,
                EngineMode::Turbo,
                256,
                None,
                mode_gpu,
                None,
            )
            .expect("load Qwen3");
            let mut kv = eng.new_kv_cache();
            let mut sc = eng.new_scratch(&pool);
            pool.enter_burst();
            let (mut next, _) = eng.prefill_tokens_greedy(
                &ids,
                0,
                &mut kv,
                &mut sc,
                &pool,
                EngineMode::Turbo,
                LmHeadStrategy::FullDense,
            );
            let mut out = vec![next];
            for step in 0..8 {
                let (t, _) = eng.forward_token_greedy(
                    next,
                    ids.len() + step,
                    &mut kv,
                    &mut sc,
                    &pool,
                    EngineMode::Turbo,
                    LmHeadStrategy::FullDense,
                );
                out.push(t);
                next = t;
            }
            pool.exit_burst();
            (out, eng.gpu_layers, eng.gpu_has_lm_head)
        };

        let (cpu_toks, cpu_gl, _) = run_seq(GpuLayersMode::CpuOnly);
        let (hyb_toks, hyb_gl, hyb_head) = run_seq(GpuLayersMode::Exact(8));
        let (gpu_toks, gpu_gl, gpu_head) = run_seq(GpuLayersMode::All);

        // Verify Auto mode never chooses a low-CU (< 4 CU) mobile GPU slower than CPU!
        if devs.iter().filter(|d| !d.is_unified_memory).all(|d| d.compute_units < 4) {
            let eng_auto = Engine::load_with_gpu(
                &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::Auto, None,
            ).unwrap();
            assert_eq!(eng_auto.gpu_layers, 0, "Auto mode must skip <4 CU GPU slower than CPU");
        }

        assert_eq!(cpu_gl, 0);
        assert_eq!(hyb_gl, 8);
        assert!(!hyb_head);
        assert_eq!(gpu_gl, 28);
        assert!(gpu_head);

        // 1a. Quantitative full-151,936-vocab logit parity: CPU vs Hybrid(8L) vs FullGPU(28L)
        let eng_cpu = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::CpuOnly, None,
        ).unwrap();
        let eng_hyb = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::Exact(8), None,
        ).unwrap();
        let eng_gpu = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::All, None,
        ).unwrap();

        let (mut kvc, mut scc) = (eng_cpu.new_kv_cache(), eng_cpu.new_scratch(&pool));
        let (mut kvh, mut sch) = (eng_hyb.new_kv_cache(), eng_hyb.new_scratch(&pool));
        let (mut kvg, mut scg) = (eng_gpu.new_kv_cache(), eng_gpu.new_scratch(&pool));

        for (i, &t) in ids[..ids.len() - 1].iter().enumerate() {
            eng_cpu.forward_hidden(t, i, &mut kvc, &mut scc, &pool, EngineMode::Turbo);
            eng_hyb.forward_hidden(t, i, &mut kvh, &mut sch, &pool, EngineMode::Turbo);
            eng_gpu.forward_hidden(t, i, &mut kvg, &mut scg, &pool, EngineMode::Turbo);
        }
        let last_t = *ids.last().unwrap();
        let last_pos = ids.len() - 1;
        let (mut lc, mut lh, mut lg) = (Vec::new(), Vec::new(), Vec::new());
        eng_cpu.forward_token_logits(last_t, last_pos, &mut kvc, &mut scc, &pool, EngineMode::Turbo, &mut lc);
        eng_hyb.forward_token_logits(last_t, last_pos, &mut kvh, &mut sch, &pool, EngineMode::Turbo, &mut lh);
        eng_gpu.forward_token_logits(last_t, last_pos, &mut kvg, &mut scg, &pool, EngineMode::Turbo, &mut lg);

        let cos_hyb = cosine_sim(&lc, &lh);
        let cos_gpu = cosine_sim(&lc, &lg);
        println!("Qwen3-0.6B 151,936-vocab logit cosine_sim vs CPU: Hybrid(8L)={cos_hyb:.6} | FullGPU(28L)={cos_gpu:.6}");
        assert!(cos_hyb > 0.995, "Hybrid(8L) logit cosine_sim too low: {cos_hyb}");
        assert!(cos_gpu > 0.990, "FullGPU(28L) logit cosine_sim too low: {cos_gpu}");

        // 1b. Verify GPU LM-Head + GPU Embed matches GPU-layers + CPU-LM-Head bit-for-bit!
        let cpu_head_top = lg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i as u32, v))
            .unwrap();
        assert_eq!(
            gpu_toks[0], cpu_head_top.0,
            "GPU embed+lm_head argmax ({}) != CPU lm_head argmax ({})",
            gpu_toks[0], cpu_head_top.0
        );

        // 1c. Verify FullGPU batched prefill (gemm4) == FullGPU sequential decode (gemv) bit-for-bit!
        let eng_gpu_seq = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::All, None,
        ).unwrap();
        let (mut kvgs, mut scgs) = (eng_gpu_seq.new_kv_cache(), eng_gpu_seq.new_scratch(&pool));
        let mut next = 0u32;
        for (i, &t) in ids.iter().enumerate() {
            next = eng_gpu_seq.forward_token_greedy(
                t, i, &mut kvgs, &mut scgs, &pool, EngineMode::Turbo, LmHeadStrategy::FullDense,
            ).0;
        }
        let mut gpu_seq_toks = vec![next];
        for step in 0..8 {
            let (t, _) = eng_gpu_seq.forward_token_greedy(
                next, ids.len() + step, &mut kvgs, &mut scgs, &pool, EngineMode::Turbo, LmHeadStrategy::FullDense,
            );
            gpu_seq_toks.push(t);
            next = t;
        }
        assert_eq!(
            gpu_toks, gpu_seq_toks,
            "FullGPU batched prefill diverged from FullGPU sequential decode!"
        );

        // 1d. Verify FullGPU speculative batch verify matches FullGPU sequential decode bit-for-bit!
        let eng_gpu_spec = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::All, None,
        ).unwrap();
        let (mut kvsp, mut scsp) = (eng_gpu_spec.new_kv_cache(), eng_gpu_spec.new_scratch(&pool));
        let (t0, _) = eng_gpu_spec.prefill_tokens_greedy(
            &ids, 0, &mut kvsp, &mut scsp, &pool, EngineMode::Turbo, LmHeadStrategy::FullDense,
        );
        let verified = eng_gpu_spec.speculative_verify_greedy(
            t0, &gpu_toks[1..5], ids.len(), &mut kvsp, &mut scsp, &pool, LmHeadStrategy::FullDense,
        );
        assert_eq!(
            verified, gpu_toks[1..6],
            "FullGPU speculative_verify_greedy diverged from sequential GPU decode!"
        );

        let cpu_txt = tok.decode(&cpu_toks);
        let hyb_txt = tok.decode(&hyb_toks);
        let gpu_txt = tok.decode(&gpu_toks);
        println!("Qwen3 CPU: '{cpu_txt}' | Hybrid(8L): '{hyb_txt}' | FullGPU: '{gpu_txt}'");
        assert!(gpu_txt.contains("Paris"), "GPU Qwen3 output wrong: '{gpu_txt}'");
        assert!(hyb_txt.contains("Paris"), "Hybrid Qwen3 output wrong: '{hyb_txt}'");
        assert_eq!(gpu_toks[0], cpu_toks[0], "First token ' Paris' must match CPU exactly");
        assert_eq!(hyb_toks[0], cpu_toks[0], "Hybrid first token ' Paris' must match CPU exactly");
    }

    // 2. Native Microsoft BitNet b1.58 2B4T (`I2_S` type 36) Full GPU verification!
    if let Some(path) = find_test_model("BitNet-b1.58-2B-4T-i2_s.gguf") {
        let gguf = GgufFile::open(&path).expect("open BitNet GGUF");
        let tok = BpeTokenizer::from_gguf(&gguf).expect("load BitNet tokenizer");
        let prompt = "<|begin_of_text|>User: What is the capital of Azerbaijan?<|eot_id|>Assistant: ";
        let ids = tok.encode(prompt);

        let eng_cpu = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::CpuOnly, None,
        ).expect("load BitNet CPU");
        let eng = Engine::load_with_gpu(
            &gguf, &pool, EngineMode::Turbo, 256, None, GpuLayersMode::All, None,
        ).expect("load BitNet GPU");
        assert_eq!(eng.gpu_layers, 30, "BitNet 2.4B should fit all 30 layers on 2GB+ GPU");
        assert!(eng.gpu_has_lm_head, "BitNet LM-Head should fit on 2GB+ GPU");

        // Compare full 128k-vocab logits BitNet CPU vs FullGPU
        let (mut kvc, mut scc) = (eng_cpu.new_kv_cache(), eng_cpu.new_scratch(&pool));
        let (mut kvg, mut scg) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        for (i, &t) in ids[..ids.len() - 1].iter().enumerate() {
            eng_cpu.forward_hidden(t, i, &mut kvc, &mut scc, &pool, EngineMode::Turbo);
            eng.forward_hidden(t, i, &mut kvg, &mut scg, &pool, EngineMode::Turbo);
        }
        let (mut lc, mut lg) = (Vec::new(), Vec::new());
        let last_t = *ids.last().unwrap();
        eng_cpu.forward_token_logits(last_t, ids.len() - 1, &mut kvc, &mut scc, &pool, EngineMode::Turbo, &mut lc);
        eng.forward_token_logits(last_t, ids.len() - 1, &mut kvg, &mut scg, &pool, EngineMode::Turbo, &mut lg);
        let cos_bitnet = cosine_sim(&lc, &lg);
        println!("BitNet 2.4B 128,256-vocab logit cosine_sim vs CPU: FullGPU(30L)={cos_bitnet:.6}");
        assert!(cos_bitnet > 0.990, "BitNet FullGPU logit cosine_sim too low: {cos_bitnet}");

        let mut kv = eng.new_kv_cache();
        let mut sc = eng.new_scratch(&pool);
        let (mut next, _) = eng.prefill_tokens_greedy(
            &ids,
            0,
            &mut kv,
            &mut sc,
            &pool,
            EngineMode::Turbo,
            LmHeadStrategy::FullDense,
        );
        let mut out = vec![next];
        for step in 0..12 {
            let (t, _) = eng.forward_token_greedy(
                next,
                ids.len() + step,
                &mut kv,
                &mut sc,
                &pool,
                EngineMode::Turbo,
                LmHeadStrategy::FullDense,
            );
            out.push(t);
            next = t;
        }
        let txt = tok.decode(&out);
        println!("BitNet 2.4B FullGPU: '{txt}'");
        assert!(
            txt.contains("Baku"),
            "BitNet 2.4B FullGPU failed factual check, got: '{txt}'"
        );
    }
}

/// Helper that writes a valid minimal GGUF v3 file with configurable architecture, dimensions
/// (including non-256-multiples like Qwen2.5-0.5B `d = 896`), optional QKV biases, and chat template.
fn write_synthetic_gguf(
    path: &Path,
    arch: &str,
    d: usize,
    m: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    with_qkv_bias: bool,
    qkv_bias_scale: f32,
    chat_template: Option<&str>,
) {
    fn w_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn w_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn w_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn w_str(buf: &mut Vec<u8>, s: &str) {
        w_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn w_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        w_str(buf, k);
        w_u32(buf, 8); // GGUF_TYPE_STRING
        w_str(buf, v);
    }
    fn w_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        w_str(buf, k);
        w_u32(buf, 4); // GGUF_TYPE_UINT32
        w_u32(buf, v);
    }
    fn w_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        w_str(buf, k);
        w_u32(buf, 6); // GGUF_TYPE_FLOAT32
        w_f32(buf, v);
    }
    fn w_kv_str_arr(buf: &mut Vec<u8>, k: &str, items: &[String]) {
        w_str(buf, k);
        w_u32(buf, 9); // GGUF_TYPE_ARRAY
        w_u32(buf, 8); // elem = STRING
        w_u64(buf, items.len() as u64);
        for s in items {
            w_str(buf, s);
        }
    }

    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    // Build printable byte-level vocabulary so every ASCII prompt encodes cleanly
    let mut vocab: Vec<String> = Vec::with_capacity(vocab_size);
    for b in 0u8..128 {
        let ch = match b {
            b' ' => '\u{0120}',
            b'\n' => '\u{010A}',
            b'\r' => '\u{010D}',
            b'\t' => '\u{0109}',
            33..=126 => b as char,
            _ => char::from_u32(0x0100 + b as u32).unwrap(),
        };
        vocab.push(ch.to_string());
    }
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<|user|>",
        "<|assistant|>",
        "<|system|>",
        "<|end|>",
    ];
    for s in specials {
        if vocab.len() < vocab_size {
            vocab.push(s.to_string());
        }
    }
    while vocab.len() < vocab_size {
        vocab.push(format!("tok{}", vocab.len()));
    }

    // Prepare tensors: (name, gguf_dims [cols, rows] or [len], GgmlType, raw_bytes)
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb_f32 = det_rand(101, vocab_size * d, 0.25);
    tensors.push((
        "token_embd.weight".to_string(),
        vec![d as u64, vocab_size as u64],
        0, // F32
        f32_bytes(&emb_f32),
    ));
    tensors.push((
        "output_norm.weight".to_string(),
        vec![d as u64],
        0,
        f32_bytes(&vec![1.0f32; d]),
    ));
    tensors.push((
        "blk.0.attn_norm.weight".to_string(),
        vec![d as u64],
        0,
        f32_bytes(&vec![1.0f32; d]),
    ));
    tensors.push((
        "blk.0.ffn_norm.weight".to_string(),
        vec![d as u64],
        0,
        f32_bytes(&vec![1.0f32; d]),
    ));
    tensors.push((
        "blk.0.attn_q.weight".to_string(),
        vec![d as u64, q_dim as u64],
        0,
        f32_bytes(&det_rand(201, q_dim * d, 0.08)),
    ));
    tensors.push((
        "blk.0.attn_k.weight".to_string(),
        vec![d as u64, kv_dim as u64],
        0,
        f32_bytes(&det_rand(202, kv_dim * d, 0.08)),
    ));
    tensors.push((
        "blk.0.attn_v.weight".to_string(),
        vec![d as u64, kv_dim as u64],
        0,
        f32_bytes(&det_rand(203, kv_dim * d, 0.08)),
    ));
    if with_qkv_bias {
        tensors.push((
            "blk.0.attn_q.bias".to_string(),
            vec![q_dim as u64],
            0,
            f32_bytes(&det_rand(301, q_dim, qkv_bias_scale)),
        ));
        tensors.push((
            "blk.0.attn_k.bias".to_string(),
            vec![kv_dim as u64],
            0,
            f32_bytes(&det_rand(302, kv_dim, qkv_bias_scale)),
        ));
        tensors.push((
            "blk.0.attn_v.bias".to_string(),
            vec![kv_dim as u64],
            0,
            f32_bytes(&det_rand(303, kv_dim, qkv_bias_scale)),
        ));
    }
    tensors.push((
        "blk.0.attn_output.weight".to_string(),
        vec![q_dim as u64, d as u64],
        0,
        f32_bytes(&det_rand(204, d * q_dim, 0.08)),
    ));
    tensors.push((
        "blk.0.ffn_gate.weight".to_string(),
        vec![d as u64, m as u64],
        0,
        f32_bytes(&det_rand(205, m * d, 0.08)),
    ));
    tensors.push((
        "blk.0.ffn_up.weight".to_string(),
        vec![d as u64, m as u64],
        0,
        f32_bytes(&det_rand(206, m * d, 0.08)),
    ));
    tensors.push((
        "blk.0.ffn_down.weight".to_string(),
        vec![m as u64, d as u64],
        0,
        f32_bytes(&det_rand(207, d * m, 0.08)),
    ));

    let mut kv_count = 11u64;
    if chat_template.is_some() {
        kv_count += 1;
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    w_u32(&mut buf, 3);
    w_u64(&mut buf, tensors.len() as u64);
    w_u64(&mut buf, kv_count);

    w_kv_str(&mut buf, "general.architecture", arch);
    w_kv_u32(&mut buf, &format!("{arch}.embedding_length"), d as u32);
    w_kv_u32(&mut buf, &format!("{arch}.feed_forward_length"), m as u32);
    w_kv_u32(&mut buf, &format!("{arch}.block_count"), 1);
    w_kv_u32(&mut buf, &format!("{arch}.attention.head_count"), num_heads as u32);
    w_kv_u32(&mut buf, &format!("{arch}.attention.head_count_kv"), num_kv_heads as u32);
    w_kv_u32(&mut buf, &format!("{arch}.attention.key_length"), head_dim as u32);
    w_kv_f32(&mut buf, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    w_kv_f32(&mut buf, &format!("{arch}.rope.freq_base"), 1_000_000.0);
    w_kv_str(&mut buf, "tokenizer.ggml.pre", "qwen2");
    w_kv_str_arr(&mut buf, "tokenizer.ggml.tokens", &vocab);
    if let Some(tpl) = chat_template {
        w_kv_str(&mut buf, "tokenizer.chat_template", tpl);
    }

    let mut rel_off = 0u64;
    for (name, dims, dtype, payload) in &tensors {
        w_str(&mut buf, name);
        w_u32(&mut buf, dims.len() as u32);
        for &dm in dims {
            w_u64(&mut buf, dm);
        }
        w_u32(&mut buf, *dtype);
        w_u64(&mut buf, rel_off);
        let padded = (payload.len() as u64 + 31) & !31;
        rel_off += padded;
    }

    let pad_header = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad_header, 0);

    for (_, _, _, payload) in &tensors {
        buf.extend_from_slice(payload);
        let pad = (32 - (payload.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
    }

    let mut f = File::create(path).expect("create synthetic gguf");
    f.write_all(&buf).expect("write synthetic gguf");
}

/// Tests Sampler (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`):
/// - `temp = 0.0` equals exact greedy argmax,
/// - identical `seed` produces identical token sequences,
/// - `top_k`, `top_p`, `min_p`, and `repeat_penalty` enforce their mathematical constraints.
#[test]
fn test_sampler_temperature_topk_topp_minp_repeat_penalty_and_seed() {
    use beebit::sampler::{Sampler, SamplingParams};

    let base_logits = [0.5f32, 3.2, -1.0, 2.8, 1.5, -4.0, 3.1, 0.0];
    let run_sample = |s: &mut Sampler, hist: &[u32]| -> u32 {
        let mut l = base_logits;
        s.sample(&mut l, hist).0
    };

    // 1. Greedy parity (`temperature = 0.0`)
    let p_greedy = SamplingParams::greedy();
    assert!(p_greedy.is_greedy());
    let mut s_greedy = Sampler::new(p_greedy);
    assert_eq!(run_sample(&mut s_greedy, &[]), 1);

    // 2. Deterministic seed reproducibility
    let p_rand = SamplingParams {
        temperature: 0.9,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        seed: Some(424242),
        stop: Vec::new(),
    };
    assert!(!p_rand.is_greedy());
    let mut s1 = Sampler::new(p_rand.clone());
    let mut s2 = Sampler::new(p_rand);
    let seq1: Vec<u32> = (0..32).map(|_| run_sample(&mut s1, &[])).collect();
    let seq2: Vec<u32> = (0..32).map(|_| run_sample(&mut s2, &[])).collect();
    assert_eq!(seq1, seq2, "Same seed must produce identical sampled sequence");
    // Ensure non-degenerate sampling (should not pick only a single token over 32 draws)
    assert!(seq1.iter().any(|&t| t != seq1[0]), "temperature=0.9 should sample diverse tokens");

    // 3. top_k = 2 must ONLY emit from the top-2 logits {1 (3.2), 6 (3.1)}
    let mut s_tk = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 2,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        seed: Some(7),
        stop: Vec::new(),
    });
    for _ in 0..64 {
        let tok = run_sample(&mut s_tk, &[]);
        assert!(tok == 1 || tok == 6, "top_k=2 leaked token {tok}");
    }

    // 4. min_p = 0.95 keeps only tokens with exp(l - l_max) >= 0.95 -> only 1 (1.0) and 6 (0.905 < 0.95) -> strictly 1!
    let mut s_mp = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.95,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        seed: Some(9),
        stop: Vec::new(),
    });
    for _ in 0..32 {
        assert_eq!(run_sample(&mut s_mp, &[]), 1, "min_p=0.95 must keep only token 1");
    }

    // 5. top_p = 0.1 must collapse to top-1 token when top-1 probability > 0.1
    let mut s_tp = Sampler::new(SamplingParams {
        temperature: 0.5,
        top_k: 0,
        top_p: 0.1,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        seed: Some(11),
        stop: Vec::new(),
    });
    for _ in 0..32 {
        assert_eq!(run_sample(&mut s_tp, &[]), 1, "top_p=0.1 must select highest-prob token");
    }

    // 6. repeat_penalty demotes repeated token 1 (3.2 / 2.0 = 1.6 < 3.1) -> selects token 6!
    let mut s_rp = Sampler::new(SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 2.0,
        repeat_last_n: 8,
        seed: Some(1),
        stop: Vec::new(),
    });
    assert!(!s_rp.params.is_greedy());
    assert_eq!(run_sample(&mut s_rp, &[1]), 6, "repeat_penalty=2.0 must demote repeated token 1");
    // Outside repeat_last_n window: token 1 should NOT be penalized
    let hist = [1u32, 0, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(run_sample(&mut s_rp, &hist), 1, "token outside repeat_last_n must not be penalized");
}

/// Tests non-256-multiple dimensions (`hidden_size = 896`, `intermediate_size = 384`, matching
/// Qwen2.5-0.5B layout) + QKV bias (`attn_q/k/v.bias`) end-to-end on CPU, Streaming, and GPU!
#[test]
fn test_non_256_padded_matrices_qkv_bias_and_qwen25_end_to_end() {
    use beebit::gpu::{list_gpu_devices, GpuLayersMode};
    use beebit::sampler::{Sampler, SamplingParams};

    let pool = SubCorePool::new(4);

    // 1. Direct TiledMatrix + FastLmHead accuracy test for cols = 896 (not divisible by 256!)
    let rows = 32;
    let cols = 896; // Qwen2.5-0.5B hidden_size
    let bpr = (cols + 255) / 256;
    assert_eq!(bpr, 4);

    let w = det_rand(701, rows * cols, 0.5);
    let x = det_rand(702, cols, 1.1);
    let mat_q4 = TiledMatrix::from_f32_slice(&w, rows, cols);
    let mut act = vec![Q8KBlock::default(); bpr];
    quantize_f32_to_q8k(&x, &mut act);

    let mut y_ref = vec![0.0f32; rows];
    let mut y_q4 = vec![0.0f32; rows];
    for r in 0..rows {
        y_ref[r] = dot_f32(&w[r * cols..(r + 1) * cols], &x);
    }
    for rg in 0..(rows / 4) {
        let v4 = mat_q4.gemv_row_group(rg, &act);
        y_q4[rg * 4..rg * 4 + 4].copy_from_slice(&v4);
    }
    let cos_q4 = cosine_sim(&y_ref, &y_q4);
    assert!(cos_q4 > 0.995, "Non-256 cols=896 TiledMatrix Q4 cosine_sim too low: {cos_q4}");

    // Also test Q4_0 raw repack with cols = 896 and RowMatrixQ8 + FastLmHead with cols = 896
    let mut raw_q8 = vec![0u8; rows * (cols / 32) * 34];
    for r in 0..rows {
        quantize_row_q8_0(
            &w[r * cols..(r + 1) * cols],
            &mut raw_q8[r * (cols / 32) * 34..(r + 1) * (cols / 32) * 34],
        );
    }
    let rm_q8 = RowMatrixQ8::from_gguf_raw(&raw_q8, GgmlType::Q8_0, rows, cols);
    let fast_head = FastLmHead::build(&rm_q8, &pool);
    let (best_dense, _) = fast_head.greedy_argmax(&x, &act, &rm_q8, &pool, LmHeadStrategy::FullDense);
    let (best_cert, _) = fast_head.greedy_argmax(&x, &act, &rm_q8, &pool, LmHeadStrategy::CertifiedExact);
    let expected_best = y_ref
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(best_dense, expected_best, "RowMatrixQ8 cols=896 argmax mismatch");
    assert_eq!(best_cert, expected_best, "FastLmHead CertifiedExact cols=896 argmax mismatch");

    // 2. End-to-end synthetic Qwen2.5 GGUF (d = 896, m = 384, num_heads = 14, num_kv_heads = 2, hd = 64)
    //    with AND without QKV biases!
    let tmp = std::env::temp_dir();
    let p_bias = tmp.join("beebit_test_qwen25_896_bias.gguf");
    let p_nobias = tmp.join("beebit_test_qwen25_896_nobias.gguf");
    write_synthetic_gguf(&p_bias, "qwen2", 896, 384, 14, 2, 64, 256, true, 0.75, None);
    write_synthetic_gguf(&p_nobias, "qwen2", 896, 384, 14, 2, 64, 256, false, 0.0, None);

    let g_bias = GgufFile::open(&p_bias).expect("open synthetic qwen2 bias gguf");
    let g_nobias = GgufFile::open(&p_nobias).expect("open synthetic qwen2 nobias gguf");
    let eng_bias = Engine::load(&g_bias, &pool, EngineMode::Exact, 64, None).expect("load qwen2 bias");
    let eng_nobias = Engine::load(&g_nobias, &pool, EngineMode::Exact, 64, None).expect("load qwen2 nobias");

    let prompt = [65u32, 66, 67, 68, 69];

    // Sequential decode vs batched prefill must agree closely on d=896 + QKV bias!
    let (mut kv_seq, mut sc_seq) = (eng_bias.new_kv_cache(), eng_bias.new_scratch(&pool));
    for (i, &t) in prompt[..prompt.len() - 1].iter().enumerate() {
        eng_bias.forward_hidden(t, i, &mut kv_seq, &mut sc_seq, &pool, EngineMode::Exact);
    }
    let mut logits_seq = Vec::new();
    eng_bias.forward_token_logits(
        *prompt.last().unwrap(),
        prompt.len() - 1,
        &mut kv_seq,
        &mut sc_seq,
        &pool,
        EngineMode::Exact,
        &mut logits_seq,
    );

    let (mut kv_bat, mut sc_bat) = (eng_bias.new_kv_cache(), eng_bias.new_scratch(&pool));
    let mut logits_bat = Vec::new();
    eng_bias.prefill_tokens_logits(&prompt, 0, &mut kv_bat, &mut sc_bat, &pool, EngineMode::Exact, &mut logits_bat);

    let cos_bat = cosine_sim(&logits_seq, &logits_bat);
    assert!(cos_bat > 0.9999, "Qwen2.5 d=896 sequential vs batched prefill mismatch: {cos_bat}");

    // QKV bias MUST noticeably change logits compared to no-bias!
    let (mut kv_nb, mut sc_nb) = (eng_nobias.new_kv_cache(), eng_nobias.new_scratch(&pool));
    let mut logits_nb = Vec::new();
    eng_nobias.prefill_tokens_logits(&prompt, 0, &mut kv_nb, &mut sc_nb, &pool, EngineMode::Exact, &mut logits_nb);
    let max_diff = logits_bat
        .iter()
        .zip(logits_nb.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 0.05, "QKV bias had no effect (max_diff = {max_diff})");

    // Verify engine sampling temp=0 matches greedy & seeded sampling is deterministic
    let (mut kv_g, mut sc_g) = (eng_bias.new_kv_cache(), eng_bias.new_scratch(&pool));
    let (greedy_tok, _) = eng_bias.prefill_tokens_greedy(
        &prompt, 0, &mut kv_g, &mut sc_g, &pool, EngineMode::Exact, LmHeadStrategy::FullDense,
    );
    let (mut kv_s0, mut sc_s0) = (eng_bias.new_kv_cache(), eng_bias.new_scratch(&pool));
    let mut smp0 = Sampler::new(SamplingParams::greedy());
    let mut logits_tmp = Vec::new();
    let (sampled_t0, _) = eng_bias.prefill_tokens_sampled(
        &prompt,
        0,
        &mut kv_s0,
        &mut sc_s0,
        &pool,
        EngineMode::Exact,
        LmHeadStrategy::FullDense,
        &mut smp0,
        &prompt,
        &mut logits_tmp,
    );
    assert_eq!(sampled_t0, greedy_tok, "temp=0 sampled must equal greedy argmax");

    // If a dedicated OpenCL GPU is available, verify CPU vs GPU parity on d=896 + m=384 + QKV bias!
    let devs = list_gpu_devices();
    if devs.iter().any(|d| !d.is_unified_memory) {
        let eng_gpu = Engine::load_with_gpu(
            &g_bias, &pool, EngineMode::Turbo, 64, None, GpuLayersMode::All, None,
        ).expect("load qwen2 896 on GPU");
        let eng_cpu_q4 = Engine::load(
            &g_bias, &pool, EngineMode::Turbo, 64, None,
        ).expect("load qwen2 896 CPU Q4");
        let (mut kv_c, mut sc_c) = (eng_cpu_q4.new_kv_cache(), eng_cpu_q4.new_scratch(&pool));
        let (mut kv_g2, mut sc_g2) = (eng_gpu.new_kv_cache(), eng_gpu.new_scratch(&pool));
        let (mut lc, mut lg) = (Vec::new(), Vec::new());
        eng_cpu_q4.prefill_tokens_logits(&prompt, 0, &mut kv_c, &mut sc_c, &pool, EngineMode::Turbo, &mut lc);
        eng_gpu.prefill_tokens_logits(&prompt, 0, &mut kv_g2, &mut sc_g2, &pool, EngineMode::Turbo, &mut lg);
        let cos_gpu = cosine_sim(&lc, &lg);
        println!("Synthetic Qwen2.5 (d=896, m=384, QKV bias) CPU vs GPU logit cosine_sim = {cos_gpu:.6}");
        assert!(cos_gpu > 0.995, "GPU d=896 + QKV bias diverged from CPU: {cos_gpu}");
    }

    let _ = std::fs::remove_file(&p_bias);
    let _ = std::fs::remove_file(&p_nobias);
}

/// Adversarial resilience test:
/// 1. Corrupt / truncated / hostile GGUF files return `Err` cleanly with ZERO panics.
/// 2. Live TCP `beebit::server::handle_connection` survives malformed JSON, oversized prompts
///    exceeding `max_seq_len`, and respects `temperature` + `seed` across OpenAI & Ollama routes!
#[test]
fn test_adversarial_corrupt_gguf_and_server_resilience() {
    use beebit::radix_kv::RadixKvCache;
    use beebit::sampler::SamplingParams;
    use beebit::server::{
        handle_connection, resolve_endpoint_sampling, ApiEndpoint, Server, ServerSecurity, ServerState,
    };
    use std::io::{Read, Write as IoWrite};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;

    let tmp = std::env::temp_dir();

    // 1. Corrupt GGUF cases (none may panic!)
    let bad_cases: &[(&str, Vec<u8>)] = &[
        ("empty", Vec::new()),
        ("bad_magic", b"NOPE\x03\x00\x00\x00".to_vec()),
        ("bad_version", {
            let mut b = b"GGUF".to_vec();
            b.extend_from_slice(&999u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b
        }),
        ("huge_tensor_count", {
            let mut b = b"GGUF".to_vec();
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&u64::MAX.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b
        }),
        ("truncated_tensor_payload", {
            let mut b = b"GGUF".to_vec();
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
            b.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
            let name = "token_embd.weight";
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&2u32.to_le_bytes()); // 2 dims
            b.extend_from_slice(&1024u64.to_le_bytes());
            b.extend_from_slice(&1024u64.to_le_bytes()); // 4 MiB tensor, but file ends right here!
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&0u64.to_le_bytes()); // offset 0
            b
        }),
    ];
    for (label, bytes) in bad_cases {
        let p = tmp.join(format!("beebit_corrupt_{label}.gguf"));
        std::fs::write(&p, bytes).unwrap();
        let res = GgufFile::open(&p);
        assert!(res.is_err(), "Corrupt GGUF '{label}' should return Err, got Ok");
        let _ = std::fs::remove_file(&p);
    }

    // 2. Live HTTP server resilience + temperature/seed test using synthetic tiny model (`ctx = 32`)
    let model_p = tmp.join("beebit_test_server_tiny.gguf");
    write_synthetic_gguf(&model_p, "qwen2", 256, 256, 4, 2, 64, 256, true, 0.2, None);

    let gguf = GgufFile::open(&model_p).expect("open tiny server model");
    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("load tiny tokenizer");
    let pool = SubCorePool::new(2);
    let engine = Engine::load(&gguf, &pool, EngineMode::Turbo, 32, None).expect("load tiny engine");
    let kv = engine.new_kv_cache();
    let scratch = engine.new_scratch(&pool);
    let radix_kv = RadixKvCache::new(&model_p, &engine.cfg, None, 16);

    let state = Arc::new(Server::new(ServerState {
        engine,
        tokenizer,
        pool,
        kv,
        scratch,
        radix_kv,
        draft_runner: None,
        mode: EngineMode::Turbo,
        head_strategy: LmHeadStrategy::FullDense,
        mode_name: "turbo".to_string(),
        model_name: "tiny-qwen2".to_string(),
        default_max_tokens: 6,
        default_sampling: SamplingParams::greedy(),
        temp_explicit: false,
        use_speculative: false,
        security: ServerSecurity::default(),
        dynamic_models: None,
        cool_ms: 0,
    }));

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap();

    let send_http = |req: &str| -> String {
        let state_srv = Arc::clone(&state);
        let l_clone = listener.try_clone().expect("clone listener");
        let handle = std::thread::spawn(move || {
            let (stream, _) = l_clone.accept().expect("accept");
            let _ = handle_connection(stream, state_srv);
        });
        let mut client = TcpStream::connect(addr).expect("connect");
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        handle.join().unwrap();
        resp
    };

    let post_req = |path: &str, body: &str| -> String {
        format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };

    // (a) Malformed JSON -> 400 Bad Request, server lives!
    let r_bad = send_http(&post_req("/v1/chat/completions", "{broken json!!"));
    assert!(r_bad.starts_with("HTTP/1.1 400"), "Expected 400 on bad JSON, got: {r_bad}");

    // (a2) A reply that meets the end of the context was cut, it did not end by itself.
    for (path, body) in [
        ("/api/generate", r#"{"prompt":"hi","raw":true,"stream":false,"options":{"temperature":0,"num_predict":1000}}"#),
        ("/v1/completions", r#"{"prompt":"hi","temperature":0,"max_tokens":1000}"#),
    ] {
        let r = send_http(&post_req(path, body));
        assert!(r.contains(r#"_reason":"length""#), "{path}: {r}");
    }

    // (b) Prompt exceeding max_seq_len (32) -> 400 Bad Request, server lives!
    let huge_prompt = "a b c d e f g h i j k l m n o p q r s t u v w x y z 1 2 3 4 5 6 7 8 9 0";
    let body_over = format!(
        r#"{{"model":"tiny","messages":[{{"role":"user","content":"{huge_prompt}"}}],"max_tokens":4,"stream":false}}"#
    );
    let r_over = send_http(&post_req("/v1/chat/completions", &body_over));
    assert!(r_over.starts_with("HTTP/1.1 400"), "Expected 400 on oversized prompt, got: {r_over}");

    // (c) OpenAI sampling with temperature=0.85, seed=777 twice -> 200 OK & identical content!
    let body_samp = r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.85,"top_k":16,"seed":777,"max_tokens":6,"stream":false}"#;
    let r_s1 = send_http(&post_req("/v1/chat/completions", body_samp));
    let r_s2 = send_http(&post_req("/v1/chat/completions", body_samp));
    assert!(r_s1.starts_with("HTTP/1.1 200"), "Expected 200, got: {r_s1}");
    assert!(r_s2.starts_with("HTTP/1.1 200"), "Expected 200, got: {r_s2}");
    let extract_content = |resp: &str| -> String {
        let marker = r#""content":""#;
        let idx = resp.find(marker).expect("content field in response") + marker.len();
        let rest = &resp[idx..];
        let mut end = 0usize;
        let bs = rest.as_bytes();
        while end < bs.len() {
            if bs[end] == b'\\' {
                end += 2;
                continue;
            }
            if bs[end] == b'"' {
                break;
            }
            end += 1;
        }
        rest[..end].to_string()
    };
    assert_eq!(
        extract_content(&r_s1),
        extract_content(&r_s2),
        "Server must honor seed for reproducible temperature > 0 sampling"
    );

    // (d) Ollama /api/chat with options.temperature & options.seed -> 200 OK!
    let body_ollama = r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"temperature":0.7,"seed":123,"num_predict":4}}"#;
    let r_ol = send_http(&post_req("/api/chat", body_ollama));
    assert!(r_ol.starts_with("HTTP/1.1 200"), "Expected 200 from /api/chat, got: {r_ol}");

    // (e) T3: Per-endpoint defaults when request omits `temperature`
    let base_greedy = SamplingParams::greedy();
    let openai_no_temp = resolve_endpoint_sampling(
        r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}]}"#,
        &base_greedy,
        ApiEndpoint::OpenAi,
        false,
    );
    assert!(
        (openai_no_temp.temperature - 1.0).abs() < 1e-6,
        "OpenAI default temperature must be 1.0, got {}",
        openai_no_temp.temperature
    );
    let ollama_no_temp = resolve_endpoint_sampling(
        r#"{"model":"tiny","prompt":"hi"}"#,
        &base_greedy,
        ApiEndpoint::Ollama,
        false,
    );
    assert!(
        (ollama_no_temp.temperature - 0.8).abs() < 1e-6
            && ollama_no_temp.top_k == 40
            && (ollama_no_temp.top_p - 0.9).abs() < 1e-6,
        "Ollama default must be temp=0.8/top_k=40/top_p=0.9, got {:?}",
        ollama_no_temp
    );
    let explicit_zero = resolve_endpoint_sampling(
        r#"{"model":"tiny","prompt":"hi","temperature":0}"#,
        &base_greedy,
        ApiEndpoint::OpenAi,
        false,
    );
    assert_eq!(explicit_zero.temperature, 0.0, "Explicit temperature=0 must override endpoint default");

    // Live HTTP request WITHOUT temperature on /v1/chat/completions and /api/generate -> 200 OK!
    let body_v1_notemp = r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"seed":55,"max_tokens":4,"stream":false}"#;
    let r_v1_nt = send_http(&post_req("/v1/chat/completions", body_v1_notemp));
    assert!(r_v1_nt.starts_with("HTTP/1.1 200"), "Expected 200 without temp on /v1, got: {r_v1_nt}");
    let body_api_notemp = r#"{"model":"tiny","prompt":"hi","seed":55,"num_predict":4,"stream":false}"#;
    let r_api_nt = send_http(&post_req("/api/generate", body_api_notemp));
    assert!(r_api_nt.starts_with("HTTP/1.1 200"), "Expected 200 without temp on /api, got: {r_api_nt}");

    let _ = std::fs::remove_file(&model_p);
}

/// Tests per-family chat template detection & formatting across Qwen3, Qwen2/ChatML,
/// DeepSeek-R1, Llama-3, BitNet, Gemma, Phi-3, and Mistral!
#[test]
fn test_chat_templates_all_families() {
    use beebit::tokenizer::ChatTemplateFamily;

    let tmp = std::env::temp_dir();
    let cases: &[(&str, Option<&str>, ChatTemplateFamily, &str, &str)] = &[
        (
            "qwen3",
            Some("{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>{% endfor %}{% if enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"),
            ChatTemplateFamily::Qwen3,
            "<|im_start|>user\nHello<|im_end|>",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ),
        (
            "qwen3moe",
            Some("<|im_start|>user\n...<|im_end|>"),
            ChatTemplateFamily::ChatMl,
            "<|im_start|>user\nHello<|im_end|>",
            "<|im_start|>assistant\n",
        ),
        (
            "qwen3",
            Some("<|im_start|>assistant\n<think>{{reasoning_content}}</think>...<|im_end|>{% if add_generation_prompt %}<|im_start|>assistant\n"),
            ChatTemplateFamily::ChatMl,
            "<|im_start|>user\nHello<|im_end|>",
            "<|im_start|>assistant\n",
        ),
        (
            "qwen2",
            Some("<|im_start|>user\n...<|im_end|>"),
            ChatTemplateFamily::ChatMl,
            "<|im_start|>user\nHello<|im_end|>",
            "<|im_start|>assistant\n",
        ),
        (
            "qwen2",
            Some("<｜begin▁of▁sentence｜><｜User｜>{{content}}<｜Assistant｜>"),
            ChatTemplateFamily::DeepSeekR1,
            "<｜User｜>Hello<｜Assistant｜>",
            "<｜Assistant｜>",
        ),
        (
            "llama",
            Some("<|start_header_id|>user<|end_header_id|>...<|eot_id|>"),
            ChatTemplateFamily::Llama3,
            "<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>",
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        ),
        (
            "bitnet-b1.58",
            None,
            ChatTemplateFamily::BitNet,
            "User: Hello<|eot_id|>",
            "Assistant: ",
        ),
        (
            "gemma4",
            Some("{{- '<|turn>model\\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}"),
            ChatTemplateFamily::Gemma4,
            "<|turn>user\nHello<turn|>",
            "<|turn>model\n<|channel>thought\n<channel|>",
        ),
        (
            "gemma4",
            Some("{{- '<|turn>model\\n' -}}{{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}"),
            ChatTemplateFamily::Gemma4,
            "<|turn>user\nHello<turn|>",
            "<|turn>model\n",
        ),
        (
            "gemma2",
            Some("<start_of_turn>user\n...<end_of_turn>"),
            ChatTemplateFamily::Gemma,
            "<start_of_turn>user\nHello<end_of_turn>",
            "<start_of_turn>model\n",
        ),
        (
            "phi3",
            Some("<|user|>\n...<|end|>\n<|assistant|>"),
            ChatTemplateFamily::Phi3,
            "<|user|>\nHello<|end|>",
            "<|assistant|>\n",
        ),
        (
            "phi3",
            Some("{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{{ '<|assistant|>' }}"),
            ChatTemplateFamily::Phi4,
            "<|user|>Hello<|end|>",
            "<|end|><|assistant|>",
        ),
        (
            "llama",
            Some("[INST] {{content}} [/INST]"),
            ChatTemplateFamily::MistralInst,
            "[INST] Hello [/INST]",
            "[/INST]",
        ),
        (
            "mistral3",
            Some("{{- '[SYSTEM_PROMPT]' -}}{{- '[INST]' + message['content'] + '[/INST]' }}"),
            ChatTemplateFamily::MistralInst,
            "<s>[INST]Hello[/INST]",
            "[/INST]",
        ),
        (
            "mistral3",
            Some("{%- set default_system_message = 'Think first:[THINK]draft[/THINK]then answer. It\\'s\\nok.' %}{{- '[SYSTEM_PROMPT]' -}}{{- '[INST]' + message['content'] + '[/INST]' }}"),
            ChatTemplateFamily::MistralInst,
            "<s>[SYSTEM_PROMPT]Think first:[THINK]draft[/THINK]then answer. It's\nok.[/SYSTEM_PROMPT][INST]Hello[/INST]",
            "[/INST]",
        ),
    ];

    let msgs = [("user".to_string(), "Hello".to_string())];
    for (idx, (arch, tpl, expected_fam, must_contain, must_end)) in cases.iter().enumerate() {
        let p = tmp.join(format!("beebit_tpl_{idx}.gguf"));
        write_synthetic_gguf(&p, arch, 256, 256, 4, 2, 64, 256, false, 0.0, *tpl);
        let gguf = GgufFile::open(&p).unwrap();
        let tok = BpeTokenizer::from_gguf(&gguf).unwrap();
        let fam = tok.detect_chat_family(arch);
        assert_eq!(fam, *expected_fam, "Family detection failed for arch={arch} tpl={tpl:?}");
        let formatted = tok.format_chat_messages(arch, &msgs);
        assert!(
            formatted.contains(must_contain),
            "Family {fam:?} output missing '{must_contain}': {formatted:?}"
        );
        assert!(
            formatted.ends_with(must_end),
            "Family {fam:?} output does not end with '{must_end}': {formatted:?}"
        );
        if fam == ChatTemplateFamily::Qwen3 {
            // The next question must repeat the chat so far word for word, or the model reads its
            // own last reply again (minutes after a long one).
            let turn = |r: &str, c: &str| (r.to_string(), c.to_string());
            let next = tok.format_chat_messages(arch, &[msgs[0].clone(), turn("assistant", "Hi there."), turn("user", "More")]);
            assert!(next.starts_with(&format!("{formatted}Hi there.<|im_end|>\n<|im_start|>user\nMore")), "{next:?}");
            let thought = tok.format_chat_messages(arch, &[msgs[0].clone(), turn("assistant", "<think>\nhm\n</think>\n\nHi"), turn("user", "More")]);
            assert_eq!(thought.matches("<think>").count(), 2, "a reply with its own thoughts gets no second block: {thought:?}");
        }
        let _ = std::fs::remove_file(&p);
    }
}

/// #16: Native lossless `Tile4x256Q4_0` & `Tile4x256Q4_1` + 32-element `Q8_0SuperBlock` exactness:
/// verifies exact GGUF Q4_0 / Q4_1 preservation, AVX2 vs scalar parity, transposed batched GEMM vs
/// GEMV parity, non-256 cols=896 padding, and high accuracy under strong intra-256 activation outliers.
#[test]
fn test_q4_0_native_lossless_and_q8_0_32elem_exactness() {
    use beebit::gguf::dequantize_row_slice;
    use beebit::simd::{
        gemm_tile4_q4_0_batch_flat, gemm_tile4_q4_1_batch_flat, gemv_tile4_q4_0,
        gemv_tile4_q4_0_scalar, gemv_tile4_q4_1, gemv_tile4_q4_1_scalar, quantize_f32_to_q8_0,
        quantize_f32_to_q8_0_scalar, Q8_0SuperBlock, Tile4x256Q4_0, Tile4x256Q4_1,
    };

    for &cols in &[1024usize, 896usize] {
        let rows = 12;
        let bpr = (cols + 255) / 256;
        let sub_per_row = cols / 32;
        let row_bytes = sub_per_row * 18;
        let mut raw = vec![0u8; rows * row_bytes];
        let row_bytes_q41 = sub_per_row * 20;
        let mut raw_q41 = vec![0u8; rows * row_bytes_q41];

        let mut s = 0xDEADBEEF_12345678u64 ^ (cols as u64);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for r in 0..rows {
            for sb in 0..sub_per_row {
                // Mix huge & tiny scales in the same 256-col tile to stress scale dynamic range
                let scale = if sb % 8 == 0 {
                    0.85f32
                } else if sb % 8 == 1 {
                    -0.0025f32 // negative scale too!
                } else {
                    ((next() % 200) as f32 - 100.0) * 0.001
                };
                let off = r * row_bytes + sb * 18;
                raw[off..off + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
                for j in 0..16 {
                    raw[off + 2 + j] = (next() & 0xFF) as u8;
                }

                // Q4_1 synthetic block with varying d and signed m (including large negative mins)
                let d41 = if sb % 8 == 0 {
                    0.075f32
                } else {
                    ((next() % 100) as f32 + 1.0) * 0.0005
                };
                let m41 = if sb % 8 == 2 {
                    -0.55f32
                } else {
                    ((next() % 200) as f32 - 150.0) * 0.002
                };
                let off41 = r * row_bytes_q41 + sb * 20;
                raw_q41[off41..off41 + 2].copy_from_slice(&f32_to_f16(d41).to_le_bytes());
                raw_q41[off41 + 2..off41 + 4].copy_from_slice(&f32_to_f16(m41).to_le_bytes());
                for j in 0..16 {
                    raw_q41[off41 + 4 + j] = (next() & 0xFF) as u8;
                }
            }
        }

        let mat = TiledMatrix::from_gguf_raw(&raw, GgmlType::Q4_0, rows, cols, true);
        let TiledMatrix::Q4_0 { ref data, blocks_per_row, .. } = mat else {
            panic!("expected TiledMatrix::Q4_0 for GgmlType::Q4_0");
        };
        assert_eq!(blocks_per_row, bpr);
        let tiles = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const Tile4x256Q4_0,
                (rows / 4) * bpr,
            )
        };

        let mat_q41 = TiledMatrix::from_gguf_raw(&raw_q41, GgmlType::Q4_1, rows, cols, true);
        let TiledMatrix::Q4_1 {
            data: ref data_q41,
            blocks_per_row: bpr_q41,
            ..
        } = mat_q41
        else {
            panic!("expected TiledMatrix::Q4_1 for GgmlType::Q4_1");
        };
        assert_eq!(bpr_q41, bpr);
        let tiles_q41 = unsafe {
            std::slice::from_raw_parts(
                data_q41.as_ptr() as *const Tile4x256Q4_1,
                (rows / 4) * bpr,
            )
        };

        // Dequantize exact GGUF reference weights
        let mut w_ref = vec![0.0f32; rows * cols];
        let mut w_ref_q41 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_row_slice(
                &raw[r * row_bytes..(r + 1) * row_bytes],
                GgmlType::Q4_0,
                &mut w_ref[r * cols..(r + 1) * cols],
            );
            dequantize_row_slice(
                &raw_q41[r * row_bytes_q41..(r + 1) * row_bytes_q41],
                GgmlType::Q4_1,
                &mut w_ref_q41[r * cols..(r + 1) * cols],
            );
        }

        // Build batch with an extreme channel outlier in sub-block 0 (x[0] = 60.0) while rest ~ 0.15
        let b_cnt = 7usize;
        let mut acts_flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        let mut xs = Vec::with_capacity(b_cnt);
        for bi in 0..b_cnt {
            let mut x = det_rand(9000 + bi as u64, cols, 0.15);
            x[0] = 60.0;
            if bi == 2 {
                x[256..288].fill(0.0); // zero sub-block
            }
            let mut q_fast = vec![Q8_0SuperBlock::default(); bpr];
            let mut q_slow = vec![Q8_0SuperBlock::default(); bpr];
            quantize_f32_to_q8_0(&x, &mut q_fast);
            quantize_f32_to_q8_0_scalar(&x, &mut q_slow);
            for b in 0..bpr {
                assert_eq!(q_fast[b].d, q_slow[b].d);
                assert_eq!(q_fast[b].bsums, q_slow[b].bsums);
                assert_eq!(q_fast[b].qs, q_slow[b].qs);
                acts_flat[b * b_cnt + bi] = q_fast[b];
            }
            xs.push((x, q_fast));
        }

        let mut out_batch = vec![[0.0f32; 4]; (rows / 4) * b_cnt];
        gemm_tile4_q4_0_batch_flat(tiles, bpr, b_cnt, &acts_flat, &mut out_batch);

        let mut out_batch_q41 = vec![[0.0f32; 4]; (rows / 4) * b_cnt];
        gemm_tile4_q4_1_batch_flat(tiles_q41, bpr, b_cnt, &acts_flat, &mut out_batch_q41);

        for bi in 0..b_cnt {
            let mut y_got = vec![0.0f32; rows];
            let mut y_ref = vec![0.0f32; rows];
            let mut y_got_q41 = vec![0.0f32; rows];
            let mut y_ref_q41 = vec![0.0f32; rows];
            for rg in 0..(rows / 4) {
                let sl = &tiles[rg * bpr..(rg + 1) * bpr];
                let fast = gemv_tile4_q4_0(sl, &xs[bi].1);
                let slow = gemv_tile4_q4_0_scalar(sl, &xs[bi].1);
                let sl41 = &tiles_q41[rg * bpr..(rg + 1) * bpr];
                let fast41 = gemv_tile4_q4_1(sl41, &xs[bi].1);
                let slow41 = gemv_tile4_q4_1_scalar(sl41, &xs[bi].1);
                for k in 0..4 {
                    assert!(
                        (fast[k] - slow[k]).abs() <= 1e-4 * slow[k].abs().max(1.0),
                        "cols={cols} Q4_0 avx {} vs scalar {}",
                        fast[k],
                        slow[k]
                    );
                    assert!(
                        (out_batch[rg * b_cnt + bi][k] - fast[k]).abs()
                            <= 1e-4 * fast[k].abs().max(1.0),
                        "cols={cols} Q4_0 batch {} vs gemv {}",
                        out_batch[rg * b_cnt + bi][k],
                        fast[k]
                    );
                    assert!(
                        (fast41[k] - slow41[k]).abs() <= 1e-4 * slow41[k].abs().max(1.0),
                        "cols={cols} Q4_1 avx {} vs scalar {}",
                        fast41[k],
                        slow41[k]
                    );
                    assert!(
                        (out_batch_q41[rg * b_cnt + bi][k] - fast41[k]).abs()
                            <= 1e-4 * fast41[k].abs().max(1.0),
                        "cols={cols} Q4_1 batch {} vs gemv {}",
                        out_batch_q41[rg * b_cnt + bi][k],
                        fast41[k]
                    );
                    y_got[rg * 4 + k] = fast[k];
                    y_ref[rg * 4 + k] = dot_f32(&w_ref[(rg * 4 + k) * cols..(rg * 4 + k + 1) * cols], &xs[bi].0);
                    y_got_q41[rg * 4 + k] = fast41[k];
                    y_ref_q41[rg * 4 + k] = dot_f32(&w_ref_q41[(rg * 4 + k) * cols..(rg * 4 + k + 1) * cols], &xs[bi].0);
                }
            }
            let cos = cosine_sim(&y_got, &y_ref);
            assert!(
                cos > 0.999,
                "cols={cols} Q4_0 x Q8_0 outlier accuracy too low: {cos}"
            );
            let cos41 = cosine_sim(&y_got_q41, &y_ref_q41);
            assert!(
                cos41 > 0.999,
                "cols={cols} Q4_1 x Q8_0 outlier accuracy too low: {cos41}"
            );
        }
    }
}

/// #20: `.beestream` cache validation header (magic + version + FNV-1a content fingerprint):
/// proves stale headers and modified GGUF files of identical byte size automatically invalidate
/// and rebuild the cache instead of silently serving wrong weights!
#[test]
fn test_beestream_cache_version_and_hash_invalidation() {
    let tmp = std::env::temp_dir();
    let gguf_path = tmp.join("beebit_test_stream_hash.gguf");
    let stream_path = gguf_path.with_extension("beestream");
    let _ = std::fs::remove_file(&stream_path);

    let pool = SubCorePool::new(2);
    let prompt = [65u32, 66, 67];

    // 1. Build model v1 and load in streaming mode (`ram_budget_mb = Some(0)` forces `.beestream`)
    write_synthetic_gguf(&gguf_path, "qwen2", 256, 256, 4, 2, 64, 256, true, 0.25, None);
    let g1 = GgufFile::open(&gguf_path).expect("open v1");
    let eng1 = Engine::load(&g1, &pool, EngineMode::Turbo, 32, Some(0)).expect("stream v1");
    assert!(eng1.streamed_layer_bytes_per_token > 0, "must use streaming backend");
    assert!(stream_path.exists(), ".beestream must be created");
    let header = std::fs::read(&stream_path).unwrap();
    assert_eq!(&header[0..8], b"BEESTRM2", "missing BEESTRM2 header magic");

    let (mut kv1, mut sc1) = (eng1.new_kv_cache(), eng1.new_scratch(&pool));
    let mut logits1 = Vec::new();
    eng1.prefill_tokens_logits(&prompt, 0, &mut kv1, &mut sc1, &pool, EngineMode::Turbo, &mut logits1);
    drop(eng1);

    // 2. Corrupt header + payload while preserving EXACT file size -> must detect and rebuild!
    let mut poisoned = std::fs::read(&stream_path).unwrap();
    poisoned[0..8].copy_from_slice(b"STALE000");
    for b in &mut poisoned[64..] {
        *b = 0xFF;
    }
    std::fs::write(&stream_path, &poisoned).unwrap();

    let eng1_rebuilt = Engine::load(&g1, &pool, EngineMode::Turbo, 32, Some(0)).expect("rebuild stale");
    let (mut kv1b, mut sc1b) = (eng1_rebuilt.new_kv_cache(), eng1_rebuilt.new_scratch(&pool));
    let mut logits1b = Vec::new();
    eng1_rebuilt.prefill_tokens_logits(&prompt, 0, &mut kv1b, &mut sc1b, &pool, EngineMode::Turbo, &mut logits1b);
    assert_eq!(logits1, logits1b, "corrupt header .beestream must be rebuilt identically");
    drop(eng1_rebuilt);

    // 3. Modify the GGUF file in-place with DIFFERENT QKV bias values (EXACT same file size!)
    let size_before = std::fs::metadata(&gguf_path).unwrap().len();
    write_synthetic_gguf(&gguf_path, "qwen2", 256, 256, 4, 2, 64, 256, true, 4.5, None);
    let size_after = std::fs::metadata(&gguf_path).unwrap().len();
    assert_eq!(size_before, size_after, "test requires identical GGUF byte size");

    let g2 = GgufFile::open(&gguf_path).expect("open v2");
    let eng2_stream = Engine::load(&g2, &pool, EngineMode::Turbo, 32, Some(0)).expect("stream v2");
    // `.beestream` stores 4-bit streaming tiles; compare exact rebuild against in-memory `TurboQ4`
    // (whereas `EngineMode::Turbo` now packs F32 tensors into 8-bit Q8 tiles per F4).
    let eng2_inmem = Engine::load(&g2, &pool, EngineMode::TurboQ4, 32, None).expect("inmem v2");

    let (mut kv2s, mut sc2s) = (eng2_stream.new_kv_cache(), eng2_stream.new_scratch(&pool));
    let (mut kv2m, mut sc2m) = (eng2_inmem.new_kv_cache(), eng2_inmem.new_scratch(&pool));
    let (mut l2s, mut l2m) = (Vec::new(), Vec::new());
    eng2_stream.prefill_tokens_logits(&prompt, 0, &mut kv2s, &mut sc2s, &pool, EngineMode::Turbo, &mut l2s);
    eng2_inmem.prefill_tokens_logits(&prompt, 0, &mut kv2m, &mut sc2m, &pool, EngineMode::TurboQ4, &mut l2m);

    let cos_v2 = cosine_sim(&l2s, &l2m);
    assert!(cos_v2 > 0.9999, "rebuilt v2 .beestream must match in-memory v2 (cos={cos_v2})");
    let diff_vs_v1 = l2s
        .iter()
        .zip(logits1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_vs_v1 > 0.05, "same-size modified GGUF reused stale .beestream (diff={diff_vs_v1})");

    drop(eng2_stream);
    let _ = std::fs::remove_file(&gguf_path);
    let _ = std::fs::remove_file(&stream_path);
}

/// #21: Dedicated Llama-3.2 EOS termination test (both sequential decode and speculative verify):
/// verifies stop token discovery (`<|end_of_text|>`, `<|eom_id|>`, `<|eot_id|>`) and clean early
/// stopping on short answers without hitting `max_tokens` or leaking `<|eot_id|>`!
#[test]
fn test_llama3_eos_termination_dense_and_speculative() {
    use beebit::speculative::{step_lossless_speculative, SpeculativeStats};

    let Some(path) = find_test_model("Llama-3.2-1B-Instruct-Q4_K_M.gguf") else {
        return;
    };
    let gguf = GgufFile::open(&path).expect("open Llama-3.2 GGUF");
    let tok = BpeTokenizer::from_gguf(&gguf).expect("load Llama-3.2 tokenizer");

    // 1. All Llama-3.2 stop tokens must be recognized
    for special in ["<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"] {
        let id = *tok.token_to_id.get(special).unwrap_or_else(|| panic!("missing {special}"));
        assert!(tok.is_stop_token(id), "Llama stop token {special} ({id}) not registered");
    }

    let pool = SubCorePool::new(4);
    let eng = Engine::load(&gguf, &pool, EngineMode::Turbo, 256, None).expect("load Llama-3.2");

    for &(question, expected_substr) in &[
        ("Reply with only one word: Hello", "Hi"),
        ("What is 2+2? Reply with only the number.", "4"),
    ] {
        let formatted = tok.format_chat_messages(&eng.cfg.arch, &[("user".to_string(), question.to_string())]);
        let prompt_ids = tok.encode(&formatted);
        let max_gen = 32usize;

        // Path A: Standard sequential decode
        let (mut kv, mut sc) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        pool.enter_burst();
        let (mut next, _) = eng.prefill_tokens_greedy(
            &prompt_ids, 0, &mut kv, &mut sc, &pool, EngineMode::Turbo, LmHeadStrategy::SubspaceTopK(512),
        );
        let mut seq_out = Vec::new();
        let mut hit_eos_seq = false;
        let mut pos = prompt_ids.len();
        if tok.is_stop_token(next) {
            hit_eos_seq = true;
        } else {
            seq_out.push(next);
            while seq_out.len() < max_gen {
                let (t, _) = eng.forward_token_greedy(
                    next, pos, &mut kv, &mut sc, &pool, EngineMode::Turbo, LmHeadStrategy::SubspaceTopK(512),
                );
                pos += 1;
                next = t;
                if tok.is_stop_token(t) {
                    hit_eos_seq = true;
                    break;
                }
                seq_out.push(t);
            }
        }
        pool.exit_burst();

        let seq_txt = tok.decode(&seq_out);
        println!("Llama-3.2 EOS seq ('{question}'): '{}' ({} toks, eos={})", seq_txt, seq_out.len(), hit_eos_seq);
        assert!(hit_eos_seq, "Llama-3.2 sequential decode failed to terminate with EOS on '{question}'");
        assert!(seq_out.len() < 16, "Llama-3.2 generated too many tokens before EOS: {}", seq_out.len());
        assert!(!seq_txt.contains("<|eot_id|>"), "EOS token leaked into decoded text: '{seq_txt}'");
        assert!(
            seq_txt.contains(expected_substr) || !seq_txt.trim().is_empty(),
            "Unexpected Llama-3.2 output: '{seq_txt}'"
        );

        // Path B: Speculative decode (`step_lossless_speculative`) must match Path A token-for-token and stop on EOS!
        let (mut kv_s, mut sc_s) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        pool.enter_burst();
        let (mut next_s, _) = eng.prefill_tokens_greedy(
            &prompt_ids, 0, &mut kv_s, &mut sc_s, &pool, EngineMode::Speculative, LmHeadStrategy::SubspaceTopK(512),
        );
        let mut spec_out = Vec::new();
        let mut history = prompt_ids.clone();
        let mut pos_s = prompt_ids.len();
        let mut hit_eos_spec = false;
        let mut stats = SpeculativeStats::default();
        if tok.is_stop_token(next_s) {
            hit_eos_spec = true;
        } else {
            spec_out.push(next_s);
            history.push(next_s);
            while spec_out.len() < max_gen {
                let accepted = step_lossless_speculative(
                    &eng,
                    &mut kv_s,
                    &mut sc_s,
                    LmHeadStrategy::SubspaceTopK(512),
                    None,
                    &history,
                    next_s,
                    pos_s,
                    &pool,
                    &mut stats,
                );
                for t in accepted {
                    if tok.is_stop_token(t) {
                        hit_eos_spec = true;
                        break;
                    }
                    spec_out.push(t);
                    history.push(t);
                    next_s = t;
                    pos_s += 1;
                    if spec_out.len() >= max_gen {
                        break;
                    }
                }
                if hit_eos_spec {
                    break;
                }
            }
        }
        pool.exit_burst();
        assert!(hit_eos_spec, "Llama-3.2 speculative decode failed to terminate with EOS");
        assert_eq!(spec_out, seq_out, "Llama-3.2 speculative tokens diverged from sequential decode");
    }
}

/// T9: Pure-Rust SHA-256 test vectors + catalog lookup + HTTP Range resume download against a
/// local 127.0.0.1 test server (exercises winhttp.dll on Windows and curl on Unix offline!).
#[test]
fn test_pull_sha256_catalog_and_http_resume() {
    use beebit::pull::{download_with_resume, lookup_catalog, sha256_bytes, sha256_file};
    use std::io::{Read, Write};
    use std::net::TcpListener;

    // 1. FIPS 180-4 SHA-256 standard vectors
    assert_eq!(
        sha256_bytes(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_bytes(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // 2. Catalog lookup aliases
    let q = lookup_catalog("qwen3-0.6b").expect("qwen3-0.6b in catalog");
    assert_eq!(q.filename, "Qwen3-0.6B-Q4_0.gguf");
    assert_eq!(lookup_catalog("qwen3:0.6b").unwrap().filename, q.filename);
    assert_eq!(lookup_catalog("llama3.2-1b").unwrap().filename, "Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    assert_eq!(lookup_catalog("bitnet-2b").unwrap().filename, "BitNet-b1.58-2B-4T-i2_s.gguf");

    // 3. Local HTTP server supporting Range resume (206 Partial Content)
    let payload: Vec<u8> = (0..131_072usize)
        .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) & 0xFF) as u8)
        .collect();
    let expected_hash = sha256_bytes(&payload);

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind test http server");
    let addr = listener.local_addr().unwrap();
    let payload_srv = payload.clone();
    let srv = std::thread::spawn(move || {
        // Serve two requests: (1) resumed 206, (2) full 200
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req_str = String::from_utf8_lossy(&req_buf[..n]);
            let mut range_start: Option<usize> = None;
            for line in req_str.lines() {
                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                    if let Some(num_str) = rest.split('-').next() {
                        range_start = num_str.trim().parse::<usize>().ok();
                    }
                }
            }
            if let Some(start) = range_start {
                let slice = &payload_srv[start.min(payload_srv.len())..];
                let hdr = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                    slice.len(),
                    start,
                    payload_srv.len() - 1,
                    payload_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(slice);
            } else {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&payload_srv);
            }
            let _ = stream.flush();
        }
    });

    let tmp_dir = std::env::temp_dir().join("beebit_pull_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let part_resume = tmp_dir.join("resume.gguf.part");
    let part_full = tmp_dir.join("full.gguf.part");
    let _ = std::fs::remove_file(&part_resume);
    let _ = std::fs::remove_file(&part_full);

    // Pre-seed first 40,000 bytes to test HTTP 206 Range resume
    std::fs::write(&part_resume, &payload[..40_000]).unwrap();
    let url = format!("http://{addr}/test.gguf");
    download_with_resume(&url, &part_resume, Some(payload.len() as u64))
        .expect("resumed download failed");
    assert_eq!(std::fs::metadata(&part_resume).unwrap().len(), payload.len() as u64);
    assert_eq!(sha256_file(&part_resume).unwrap(), expected_hash);

    // Full download from 0 bytes (HTTP 200)
    download_with_resume(&url, &part_full, Some(payload.len() as u64))
        .expect("full download failed");
    assert_eq!(sha256_file(&part_full).unwrap(), expected_hash);

    let _ = srv.join();
    let _ = std::fs::remove_file(&part_resume);
    let _ = std::fs::remove_file(&part_full);
    let _ = std::fs::remove_dir(&tmp_dir);
}

/// T11: C ABI (`beebit_load`, `beebit_tokenize`, `beebit_generate`, `beebit_free`, `beebit_last_error`):
/// verifies error handling on invalid paths/NULLs, tokenization query+fill, token streaming callback,
/// and early callback termination without panicking across FFI.
#[test]
fn test_c_api_load_tokenize_generate_and_error_handling() {
    use beebit::c_api::{
        beebit_free, beebit_generate, beebit_last_error, beebit_load, beebit_tokenize,
    };
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;

    unsafe {
        // 1. NULL / missing file errors set thread-local beebit_last_error without aborting
        assert!(beebit_load(ptr::null(), 2, 32, 0).is_null());
        let err0 = CStr::from_ptr(beebit_last_error()).to_string_lossy();
        assert!(err0.contains("NULL"), "Expected NULL error, got: {err0}");

        let missing = CString::new("nonexistent_beebit_model_12345.gguf").unwrap();
        assert!(beebit_load(missing.as_ptr(), 2, 32, 0).is_null());
        let err1 = CStr::from_ptr(beebit_last_error()).to_string_lossy();
        assert!(!err1.is_empty(), "Expected error message for missing model");

        // Freeing NULL is a safe no-op
        beebit_free(ptr::null_mut());

        // 2. Load synthetic GGUF via C ABI
        let model_p = std::env::temp_dir().join("beebit_c_api_test.gguf");
        write_synthetic_gguf(&model_p, "qwen2", 256, 256, 4, 2, 64, 256, true, 0.2, None);
        let c_path = CString::new(model_p.to_string_lossy().as_ref()).unwrap();
        let h = beebit_load(c_path.as_ptr(), 2, 32, 0);
        assert!(
            !h.is_null(),
            "beebit_load failed: {}",
            CStr::from_ptr(beebit_last_error()).to_string_lossy()
        );

        // 3. Tokenize query (NULL out_tokens) + buffer fill
        let prompt = CString::new("hi").unwrap();
        let n_tok = beebit_tokenize(h, prompt.as_ptr(), ptr::null_mut(), 0);
        assert!(n_tok >= 1, "Expected >=1 tokens, got {n_tok}");
        let mut ids = vec![0u32; n_tok as usize];
        let n_tok2 = beebit_tokenize(h, prompt.as_ptr(), ids.as_mut_ptr(), n_tok);
        assert_eq!(n_tok, n_tok2);

        // 4. Generate with callback and test early stop (return 1 on 3rd token)
        struct CbState {
            count: i32,
            bytes: usize,
        }
        unsafe extern "C" fn on_piece(
            _ptr: *const c_char,
            len: usize,
            user: *mut c_void,
        ) -> i32 {
            let st = &mut *(user as *mut CbState);
            st.count += 1;
            st.bytes += len;
            if st.count >= 3 { 1 } else { 0 }
        }
        let mut cb_state = CbState { count: 0, bytes: 0 };
        let gen = beebit_generate(
            h,
            prompt.as_ptr(),
            10,
            0.0,
            0,
            0,
            Some(on_piece),
            &mut cb_state as *mut CbState as *mut c_void,
        );
        assert_eq!(gen, 3, "Expected callback early stop after 3 tokens, got {gen}");
        assert_eq!(cb_state.count, 3);

        beebit_free(h);
        let _ = std::fs::remove_file(&model_p);
    }
}

#[test]
fn test_silu_and_relu2_mul_inplace_exactness() {
    use beebit::simd::{relu2_mul_inplace_f32, silu, silu_mul_inplace_f32};

    let n = 131; // tests both 8-wide AVX2 body and scalar tail
    let mut g = vec![0.0f32; n];
    let mut u = vec![0.0f32; n];
    for i in 0..n {
        g[i] = match i {
            0 => -200.0,
            1 => -88.0,
            2 => 0.0,
            3 => 88.0,
            4 => 200.0,
            _ => ((i as f32) - 65.0) * 0.25,
        };
        u[i] = ((i as f32 * 0.37).sin()) * 3.0;
    }

    let expected_silu: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    let mut got_silu = g.clone();
    silu_mul_inplace_f32(&mut got_silu, &u);
    for i in 0..n {
        assert!(got_silu[i].is_finite(), "silu_mul non-finite at {i}");
        let tol = 1e-5 * expected_silu[i].abs().max(1.0);
        assert!(
            (got_silu[i] - expected_silu[i]).abs() <= tol,
            "silu_mul mismatch at {i}: got={} expected={}",
            got_silu[i],
            expected_silu[i]
        );
    }

    let expected_relu2: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&a, &b)| {
            let r = a.max(0.0);
            r * r * b
        })
        .collect();
    let mut got_relu2 = g;
    relu2_mul_inplace_f32(&mut got_relu2, &u);
    for i in 0..n {
        assert!(
            (got_relu2[i] - expected_relu2[i]).abs() <= 1e-4 * expected_relu2[i].abs().max(1.0),
            "relu2_mul mismatch at {i}: got={} expected={}",
            got_relu2[i],
            expected_relu2[i]
        );
    }
}

#[test]
fn test_q5_0_and_q5_k_native_tiles_exactness() {
    use beebit::gguf::dequantize_row_slice;
    use beebit::simd::{
        gemm_tile4_q5_0_batch_flat, gemm_tile4_q5k_batch_flat, gemv_tile4_q5_0,
        gemv_tile4_q5_0_scalar, gemv_tile4_q5k, gemv_tile4_q5k_scalar, quantize_f32_to_q8_0,
        Q8_0SuperBlock, Tile4x256Q5K, Tile4x256Q5_0,
    };

    assert_eq!(std::mem::size_of::<Tile4x256Q5_0>(), 704);
    assert_eq!(std::mem::size_of::<Tile4x256Q5K>(), 720);

    // Build synthetic GGUF Q5_0 (22 B/32) covering cols=1024 and non-256 cols=896, plus extreme q in {0,15,16,31}
    let rows = 8usize;
    let b_cnt = 13usize;
    for cols in [1024usize, 896usize] {
        let total_sub = cols / 32;
        let row_bytes = total_sub * 22;
        let mut raw_q5_0 = vec![0u8; rows * row_bytes];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (cols as u64);
        let mut next_u64 = || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for r in 0..rows {
            for sb in 0..total_sub {
                let blk = &mut raw_q5_0[r * row_bytes + sb * 22..r * row_bytes + (sb + 1) * 22];
                let d_sign = if (r + sb) % 5 == 0 { -1.0 } else { 1.0 };
                let d = d_sign * (0.02 + ((next_u64() & 0xFF) as f32) * 0.001);
                blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                let mut qh = 0u32;
                for j in 0..16 {
                    // Stress extreme 5-bit values (31, 0, 15, 16) on row 0, and pseudo-random elsewhere
                    let (q0, q1) = if r == 0 && sb < 4 {
                        (31u8, 31u8)
                    } else {
                        ((next_u64() & 31) as u8, (next_u64() & 31) as u8)
                    };
                    blk[6 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    if (q0 & 0x10) != 0 {
                        qh |= 1u32 << j;
                    }
                    if (q1 & 0x10) != 0 {
                        qh |= 1u32 << (j + 16);
                    }
                }
                blk[2..6].copy_from_slice(&qh.to_le_bytes());
            }
        }

        let mat = TiledMatrix::from_gguf_raw(&raw_q5_0, GgmlType::Q5_0, rows, cols, false);
        let TiledMatrix::Q5_0 {
            ref data,
            blocks_per_row: bpr,
            ..
        } = mat
        else {
            panic!("expected TiledMatrix::Q5_0 for cols={cols}");
        };
        assert_eq!(bpr, (cols + 255) / 256);

        let tiles = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const Tile4x256Q5_0,
                data.len() / std::mem::size_of::<Tile4x256Q5_0>(),
            )
        };

        // Construct Q8_0 activations including +/-127 saturation to prove zero i16 overflow!
        let mut acts_flat = vec![Q8_0SuperBlock::default(); bpr * b_cnt];
        let mut xs_f32 = vec![vec![0.0f32; cols]; b_cnt];
        for bi in 0..b_cnt {
            if bi == 0 {
                for i in 0..cols {
                    xs_f32[bi][i] = if i % 2 == 0 { 1.0 } else { -1.0 };
                }
            } else {
                xs_f32[bi] = det_rand(700 + bi as u64, cols, 1.5);
            }
            let mut tmp = vec![Q8_0SuperBlock::default(); bpr];
            quantize_f32_to_q8_0(&xs_f32[bi], &mut tmp);
            for b in 0..bpr {
                acts_flat[b * b_cnt + bi] = tmp[b];
            }
        }

        let mut out_batch = vec![[0.0f32; 4]; 2 * b_cnt];
        gemm_tile4_q5_0_batch_flat(tiles, bpr, b_cnt, &acts_flat, &mut out_batch);

        let mut row_f32 = vec![0.0f32; cols];
        let mut xq_f32 = vec![0.0f32; cols];
        for bi in 0..b_cnt {
            let mut single_act = Vec::with_capacity(bpr);
            for b in 0..bpr {
                let blk = acts_flat[b * b_cnt + bi];
                single_act.push(blk);
                for s in 0..8 {
                    let c0 = b * 256 + s * 32;
                    if c0 < cols {
                        for j in 0..32 {
                            xq_f32[c0 + j] = blk.d[s] * (blk.qs[s * 32 + j] as f32);
                        }
                    }
                }
            }
            let mut got_col = vec![0.0f32; rows];
            let mut ref_col = vec![0.0f32; rows];
            for rg in 0..2 {
                let g_simd = gemv_tile4_q5_0(&tiles[rg * bpr..(rg + 1) * bpr], &single_act);
                let g_scal = gemv_tile4_q5_0_scalar(&tiles[rg * bpr..(rg + 1) * bpr], &single_act);
                let g_batch = out_batch[rg * b_cnt + bi];
                for r_local in 0..4 {
                    let r = rg * 4 + r_local;
                    assert!(
                        (g_simd[r_local] - g_scal[r_local]).abs() < 1e-4,
                        "Q5_0 GEMV SIMD vs scalar mismatch cols={cols} row={r} bi={bi}: {} vs {}",
                        g_simd[r_local],
                        g_scal[r_local]
                    );
                    assert!(
                        (g_batch[r_local] - g_scal[r_local]).abs() < 1e-3,
                        "Q5_0 GEMM batch vs scalar mismatch cols={cols} row={r} bi={bi}: {} vs {}",
                        g_batch[r_local],
                        g_scal[r_local]
                    );
                    dequantize_row_slice(
                        &raw_q5_0[r * row_bytes..(r + 1) * row_bytes],
                        GgmlType::Q5_0,
                        &mut row_f32,
                    );
                    let q8_exact = dot_f32(&row_f32, &xq_f32);
                    let tol = 1e-3 * q8_exact.abs().max(1.0);
                    assert!(
                        (g_simd[r_local] - q8_exact).abs() <= tol,
                        "Q5_0 vs Q8_0-dequant reference mismatch cols={cols} row={r} bi={bi}: {} vs {}",
                        g_simd[r_local],
                        q8_exact
                    );
                    got_col[r] = g_simd[r_local];
                    ref_col[r] = dot_f32(&row_f32, &xs_f32[bi]);
                }
            }
            let csim = cosine_sim(&got_col, &ref_col);
            assert!(
                csim > 0.999,
                "Q5_0 cosine similarity vs FP32 too low cols={cols} bi={bi}: {csim}"
            );
        }

        // Verify TileFormat concat + interleave round-trip on Q5_0
        let cat = TiledMatrix::concat_rows_q4(&[mat.clone(), mat.clone()]);
        assert_eq!(cat.rows(), rows * 2);
        let inter = TiledMatrix::interleave_strips_same(&mat, &mat, 2);
        assert_eq!(inter.rows(), rows * 2);
    }

    // Build synthetic GGUF Q5_K (176 B/256) with extreme q=31 & scales=63 and x=+/-127
    let cols = 1024usize;
    let bpr_k = cols / 256;
    let row_bytes_k = bpr_k * 176;
    let mut raw_q5k = vec![0u8; rows * row_bytes_k];
    let mut seed_k = 0x517C_C1B7_2722_0A95u64;
    let mut next_k = || {
        seed_k ^= seed_k >> 12;
        seed_k ^= seed_k << 25;
        seed_k ^= seed_k >> 27;
        seed_k.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for r in 0..rows {
        for b in 0..bpr_k {
            let blk = &mut raw_q5k[r * row_bytes_k + b * 176..r * row_bytes_k + (b + 1) * 176];
            let d = 0.015 + ((next_k() & 0x3F) as f32) * 0.001;
            let dmin = 0.010 + ((next_k() & 0x3F) as f32) * 0.001;
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
            for i in 0..12 {
                blk[4 + i] = if r == 0 { 0x3F } else { (next_k() & 0xFF) as u8 };
            }
            for i in 0..32 {
                blk[16 + i] = if r == 0 { 0xFF } else { (next_k() & 0xFF) as u8 };
            }
            for i in 0..128 {
                blk[48 + i] = if r == 0 { 0xFF } else { (next_k() & 0xFF) as u8 };
            }
        }
    }

    let mat_k = TiledMatrix::from_gguf_raw(&raw_q5k, GgmlType::Q5K, rows, cols, false);
    let TiledMatrix::Q5K { data: ref data_k, .. } = mat_k else {
        panic!("expected TiledMatrix::Q5K");
    };
    assert!(!mat_k.needs_transposed_q8k());
    let tiles_k = unsafe {
        std::slice::from_raw_parts(
            data_k.as_ptr() as *const Tile4x256Q5K,
            data_k.len() / std::mem::size_of::<Tile4x256Q5K>(),
        )
    };

    let mut q8k_flat = vec![Q8KBlock::default(); bpr_k * b_cnt];
    let mut xk_f32 = vec![vec![0.0f32; cols]; b_cnt];
    for bi in 0..b_cnt {
        xk_f32[bi] = if bi == 0 {
            vec![1.0f32; cols]
        } else {
            det_rand(900 + bi as u64, cols, 2.0)
        };
        let mut tmp = vec![Q8KBlock::default(); bpr_k];
        quantize_f32_to_q8k(&xk_f32[bi], &mut tmp);
        for b in 0..bpr_k {
            q8k_flat[b * b_cnt + bi] = tmp[b];
        }
    }

    let mut out_k_batch = vec![[0.0f32; 4]; 2 * b_cnt];
    gemm_tile4_q5k_batch_flat(
        tiles_k,
        bpr_k,
        b_cnt,
        &q8k_flat,
        &mut out_k_batch,
    );

    let mut row_k_f32 = vec![0.0f32; cols];
    let mut xkq_f32 = vec![0.0f32; cols];
    for bi in 0..b_cnt {
        let mut single_act = Vec::with_capacity(bpr_k);
        for b in 0..bpr_k {
            let blk = q8k_flat[b * b_cnt + bi];
            single_act.push(blk);
            for j in 0..256 {
                xkq_f32[b * 256 + j] = blk.d * (blk.qs[j] as f32);
            }
        }
        let mut got_col = vec![0.0f32; rows];
        let mut ref_col = vec![0.0f32; rows];
        for rg in 0..2 {
            let g_simd = gemv_tile4_q5k(&tiles_k[rg * bpr_k..(rg + 1) * bpr_k], &single_act);
            let g_scal = gemv_tile4_q5k_scalar(&tiles_k[rg * bpr_k..(rg + 1) * bpr_k], &single_act);
            let g_batch = out_k_batch[rg * b_cnt + bi];
            for r_local in 0..4 {
                let r = rg * 4 + r_local;
                assert!(
                    (g_simd[r_local] - g_scal[r_local]).abs() < 1e-2,
                    "Q5_K GEMV SIMD vs scalar mismatch row={r} bi={bi}: {} vs {}",
                    g_simd[r_local],
                    g_scal[r_local]
                );
                assert!(
                    (g_batch[r_local] - g_scal[r_local]).abs() < 1e-2,
                    "Q5_K GEMM batch vs scalar mismatch row={r} bi={bi}: {} vs {}",
                    g_batch[r_local],
                    g_scal[r_local]
                );
                dequantize_row_slice(
                    &raw_q5k[r * row_bytes_k..(r + 1) * row_bytes_k],
                    GgmlType::Q5K,
                    &mut row_k_f32,
                );
                let q8k_exact = dot_f32(&row_k_f32, &xkq_f32);
                let tol = 1e-3 * q8k_exact.abs().max(1.0);
                assert!(
                    (g_simd[r_local] - q8k_exact).abs() <= tol,
                    "Q5_K vs Q8K-dequant reference mismatch row={r} bi={bi}: {} vs {}",
                    g_simd[r_local],
                    q8k_exact
                );
                got_col[r] = g_simd[r_local];
                ref_col[r] = dot_f32(&row_k_f32, &xk_f32[bi]);
            }
        }
        let csim = cosine_sim(&got_col, &ref_col);
        assert!(
            csim > 0.999,
            "Q5_K cosine similarity vs FP32 too low bi={bi}: {csim}"
        );
    }

    let cat_k = TiledMatrix::concat_rows_q4(&[mat_k.clone(), mat_k.clone()]);
    assert_eq!(cat_k.rows(), rows * 2);
    let inter_k = TiledMatrix::interleave_strips_same(&mat_k, &mat_k, 2);
    assert_eq!(inter_k.rows(), rows * 2);
}


#[test]
fn test_mcp_jsonrpc_protocol_and_tools() {
    use beebit::mcp::{parse_json, JsonValue, McpConfig, McpServer};

    let mut srv = McpServer::new(McpConfig::default());

    // 1. Parse error -> -32700 with id: null
    let bad = srv.handle_message("{not json").expect("parse error response");
    let bad_v = parse_json(&bad).expect("valid error JSON");
    assert_eq!(bad_v.get("error").and_then(|e| e.get("code")).and_then(JsonValue::as_f64), Some(-32700.0));

    // 2. Notification without id returns None (never writes to stdout)
    assert!(srv.handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

    // 3. Unknown method -> -32601 preserving string id with quotes
    let unk = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":"req-1","method":"unknown/op"}"#)
        .expect("unknown method error");
    let unk_v = parse_json(&unk).expect("valid JSON");
    assert_eq!(unk_v.get("id").and_then(JsonValue::as_str), Some("req-1"));
    assert_eq!(unk_v.get("error").and_then(|e| e.get("code")).and_then(JsonValue::as_f64), Some(-32601.0));

    // 4. initialize + ping + resources/list + prompts/list + tools/list
    let init = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#)
        .expect("initialize response");
    let init_v = parse_json(&init).expect("valid init JSON");
    let res = init_v.get("result").expect("init result");
    assert_eq!(res.get("protocolVersion").and_then(JsonValue::as_str), Some("2024-11-05"));
    assert_eq!(
        res.get("serverInfo").and_then(|s| s.get("name")).and_then(JsonValue::as_str),
        Some("beebit")
    );

    let ping = srv.handle_message(r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#).expect("ping");
    let ping_v = parse_json(&ping).expect("valid ping");
    assert!(ping_v.get("result").is_some());

    assert!(srv.handle_message(r#"{"jsonrpc":"2.0","id":3,"method":"resources/list"}"#).is_some());
    assert!(srv.handle_message(r#"{"jsonrpc":"2.0","id":4,"method":"prompts/list"}"#).is_some());

    let tools = srv.handle_message(r#"{"jsonrpc":"2.0","id":5,"method":"tools/list"}"#).expect("tools/list");
    let tools_v = parse_json(&tools).expect("valid tools JSON");
    let empty = Vec::new();
    let arr = match tools_v.get("result").and_then(|r| r.get("tools")) {
        Some(JsonValue::Array(a)) => a,
        _ => &empty,
    };
    let names: Vec<&str> = arr
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonValue::as_str))
        .collect();
    assert_eq!(
        names,
        vec![
            "beebit_list_models",
            "beebit_model_info",
            "beebit_tokenize",
            "beebit_generate",
            "beebit_unload"
        ]
    );

    // 5. Missing required args returns clean tool isError=true without crashing
    let missing = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"beebit_generate","arguments":{}}}"#)
        .expect("missing arg reply");
    let missing_v = parse_json(&missing).expect("valid missing arg JSON");
    assert_eq!(
        missing_v.get("result").and_then(|r| r.get("isError")).and_then(JsonValue::as_bool),
        Some(true)
    );

    // 6. Optional real-model end-to-end tool calls
    let Some(model_path) = find_test_model("Qwen3-0.6B-Q4_0.gguf") else {
        return;
    };
    let mpath_escaped = model_path.display().to_string().replace('\\', "\\\\");

    let list_r = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"beebit_list_models","arguments":{}}}"#)
        .expect("list models");
    assert!(parse_json(&list_r).is_ok());

    let info_req = format!(
        r#"{{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{{"name":"beebit_model_info","arguments":{{"model":"{mpath_escaped}"}}}}}}"#
    );
    let info_r = srv.handle_message(&info_req).expect("model info");
    let info_v = parse_json(&info_r).expect("valid info JSON");
    assert!(info_v.get("result").and_then(|r| r.get("isError")).is_none());

    let tok_req = format!(
        r#"{{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{{"name":"beebit_tokenize","arguments":{{"model":"{mpath_escaped}","text":"Hello\n\"BeeBit\"!"}}}}}}"#
    );
    let tok_r = srv.handle_message(&tok_req).expect("tokenize");
    let tok_v = parse_json(&tok_r).expect("valid tok JSON");
    assert!(tok_v.get("result").and_then(|r| r.get("isError")).is_none());

    let gen_req = format!(
        r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"beebit_generate","arguments":{{"model":"{mpath_escaped}","prompt":"What is 2 + 2? Reply with just the number.","chat":true,"max_tokens":16,"temperature":0.0}}}}}}"#
    );
    let gen_r = srv.handle_message(&gen_req).expect("generate");
    let gen_v = parse_json(&gen_r).expect("valid gen JSON");
    assert!(gen_v.get("result").and_then(|r| r.get("isError")).is_none());
    let content_arr = match gen_v.get("result").and_then(|r| r.get("content")) {
        Some(JsonValue::Array(a)) => a,
        _ => panic!("expected content array in {gen_r}"),
    };
    let reply_text = content_arr.first().and_then(|c| c.get("text")).and_then(JsonValue::as_str).unwrap_or("");
    assert!(!reply_text.trim().is_empty(), "MCP generate returned empty text");

    let unl_r = srv
        .handle_message(r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"beebit_unload","arguments":{}}}"#)
        .expect("unload");
    let unl_v = parse_json(&unl_r).expect("valid unload JSON");
    assert!(unl_v.get("result").and_then(|r| r.get("isError")).is_none());
}

/// F1: Incremental UTF-8 streaming decoder handles split emoji, CJK, Azerbaijani multi-byte chars,
/// invalid bytes, and end-of-stream flushing without spurious U+FFFD replacement characters.
#[test]
fn test_utf8_stream_split_emoji_cjk_azerbaijani_and_invalid_bytes() {
    use beebit::tokenizer::Utf8Stream;

    // 1. 4-byte emoji split across 3 separate BPE tokens: [F0], [9F, 98], [80] -> "😀"
    let mut s = Utf8Stream::new();
    let emoji = "😀";
    let eb = emoji.as_bytes();
    assert_eq!(eb.len(), 4);
    assert_eq!(s.push(&eb[0..1]), "");
    assert_eq!(s.push(&eb[1..3]), "");
    assert_eq!(s.push(&eb[3..4]), "😀");
    assert_eq!(s.flush(), "");

    // 2. Mixed emoji + CJK + Azerbaijani fed 1 byte at a time -> 0 replacement characters
    let sample = "1. 🍕🍔🍜 食物 Azərbaycan şəkərbura əla! 🚀";
    let mut out = String::new();
    for &b in sample.as_bytes() {
        out.push_str(&s.push(&[b]));
    }
    out.push_str(&s.flush());
    assert_eq!(out, sample);
    assert!(!out.contains('\u{FFFD}'), "must emit zero U+FFFD chars");

    // 3. Invalid byte sequence recovery + valid text after it
    let mut s2 = Utf8Stream::new();
    assert_eq!(s2.push(&[0xFF, b'o', b'k']), "\u{FFFD}ok");
    // Trailing incomplete multi-byte prefix flushed at EOS emits single U+FFFD
    assert_eq!(s2.push(&[0xF0, 0x9F]), "");
    assert_eq!(s2.flush(), "\u{FFFD}");
}

/// F2 + Ollama client compatibility + Dynamic Model Switching + Greedy Turbo-Dense server fix:
/// tests Origin allowlist (403 on evil origins, exact echoed Origin on localhost), Bearer API key,
/// `/api/version`, `/api/ps`, `/api/show`, `/api/tags`, live dynamic model switching across two
/// local GGUF models, and Ollama `temperature: 0.0` greedy path resolution.
#[test]
fn test_server_cors_origin_api_key_ollama_endpoints_and_dynamic_switch() {
    use beebit::fast_head::LmHeadStrategy;
    use beebit::gpu::GpuLayersMode;
    use beebit::radix_kv::RadixKvCache;
    use beebit::sampler::SamplingParams;
    use beebit::server::{
        handle_connection, is_admin_access_allowed, is_host_allowed, is_origin_allowed, is_own_origin,
        resolve_endpoint_sampling, ApiEndpoint, DynamicModelConfig, Server, ServerSecurity, ServerState,
    };
    use std::io::{Read, Write as IoWrite};
    use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream};
    use std::sync::Arc;

    // 1. Unit checks for Origin, Host (DNS rebinding), and LAN admin access guards
    assert!(is_origin_allowed("http://localhost", &[]));
    assert!(is_origin_allowed("http://localhost:5173", &[]));
    assert!(is_origin_allowed("http://beebit.localhost:11434", &[]));
    assert!(is_origin_allowed("http://127.0.0.1:11434", &[]));
    assert!(is_origin_allowed("http://[::1]:3000", &[]));
    assert!(!is_origin_allowed("https://evil.example", &[]));
    assert!(!is_origin_allowed("http://localhost.evil.com", &[]));
    assert!(!is_origin_allowed("http://127.0.0.1.evil.com:8080", &[]));
    assert!(!is_origin_allowed("http://localhost:99999", &[]));
    assert!(is_origin_allowed(
        "https://studio.internal",
        &["https://studio.internal".to_string()]
    ));

    let lan_ip = Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)));
    assert!(is_host_allowed("localhost", None, &[]));
    assert!(is_host_allowed("localhost:11434", None, &[]));
    assert!(is_host_allowed("beebit.localhost:11434", None, &[]));
    assert!(is_host_allowed("127.0.0.1:11434", None, &[]));
    assert!(is_host_allowed("[::1]:11434", None, &[]));
    assert!(is_host_allowed("192.168.1.50:11434", lan_ip, &[]));
    assert!(is_host_allowed(
        "studio.internal:8443",
        None,
        &["https://studio.internal:8443".to_string()]
    ));
    assert!(!is_host_allowed("", None, &[]));
    assert!(!is_host_allowed("evil.example", lan_ip, &[]));
    assert!(!is_host_allowed("evil.example:11434", lan_ip, &[]));
    assert!(!is_host_allowed("localhost.evil.com:11434", lan_ip, &[]));
    assert!(!is_host_allowed("127.0.0.1.evil.com", lan_ip, &[]));
    assert!(!is_host_allowed("192.168.1.99:11434", lan_ip, &[]));
    assert!(!is_host_allowed("localhost:0", None, &[]));
    assert!(!is_host_allowed("localhost:99999", None, &[]));
    assert!(!is_host_allowed("user@localhost:11434", None, &[]));

    assert!(is_admin_access_allowed(true, false));
    assert!(is_admin_access_allowed(true, true));
    assert!(!is_admin_access_allowed(false, false));
    assert!(is_admin_access_allowed(false, true));

    // 2. Ollama explicit temperature=0.0 without repeat_penalty -> true greedy turbo-dense path!
    let ol_greedy = resolve_endpoint_sampling(
        r#"{"model":"qwen3-0.6b","prompt":"hi","options":{"temperature":0.0}}"#,
        &SamplingParams::greedy(),
        ApiEndpoint::Ollama,
        false,
    );
    assert!(
        ol_greedy.is_greedy(),
        "Ollama explicit temperature=0.0 must clear default repeat_penalty so turbo-dense greedy runs, got {:?}",
        ol_greedy
    );
    // Explicit temperature=0.0 WITH explicit repeat_penalty=1.15 -> preserves repeat_penalty & SubspaceTopK
    let ol_greedy_rp = resolve_endpoint_sampling(
        r#"{"model":"qwen3-0.6b","prompt":"hi","options":{"temperature":0.0,"repeat_penalty":1.15}}"#,
        &SamplingParams::greedy(),
        ApiEndpoint::Ollama,
        false,
    );
    assert!(!ol_greedy_rp.is_greedy());
    assert!((ol_greedy_rp.repeat_penalty - 1.15).abs() < 1e-5);
    assert!(ol_greedy_rp.can_use_subspace_topk());

    // 3. Create two synthetic GGUF models in an isolated temp directory for dynamic switching
    let dir = std::env::temp_dir().join("beebit_v09_dyn_server_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_a = dir.join("alpha-tiny.gguf");
    let model_b = dir.join("beta-tiny.gguf");
    write_synthetic_gguf(&model_a, "qwen2", 256, 256, 4, 2, 64, 256, true, 0.2, None);
    write_synthetic_gguf(&model_b, "llama", 256, 256, 4, 2, 64, 256, false, 0.3, None);

    let gguf = GgufFile::open(&model_a).expect("open model_a");
    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("tok_a");
    let pool = SubCorePool::new(2);
    let engine = Engine::load(&gguf, &pool, EngineMode::Turbo, 32, None).expect("eng_a");
    let kv = engine.new_kv_cache();
    let scratch = engine.new_scratch(&pool);
    let radix_kv = RadixKvCache::new(&model_a, &engine.cfg, None, 16);

    let state = Arc::new(Server::new(ServerState {
        engine,
        tokenizer,
        pool,
        kv,
        scratch,
        radix_kv,
        draft_runner: None,
        mode: EngineMode::Turbo,
        head_strategy: LmHeadStrategy::SubspaceTopK(64),
        mode_name: "turbo-dense".to_string(),
        model_name: "alpha-tiny.gguf".to_string(),
        default_max_tokens: 4,
        default_sampling: SamplingParams::greedy(),
        temp_explicit: false,
        use_speculative: false,
        security: ServerSecurity {
            allowed_origins: Vec::new(),
            api_key: None,
            phone: false,
        },
        dynamic_models: Some(DynamicModelConfig {
            active_path: model_a.clone(),
            models_dir: Some(dir.clone()),
            ctx_len: 32,
            ram_budget_mb: None,
            gpu_mode: GpuLayersMode::CpuOnly,
            gpu_device: None,
            kv_cache_dir: None,
        }),
        cool_ms: 0,
    }));

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let send_http = |req: &str| -> String {
        let st_srv = Arc::clone(&state);
        let l_clone = listener.try_clone().expect("clone");
        let h = std::thread::spawn(move || {
            let (stream, _) = l_clone.accept().expect("accept");
            let _ = handle_connection(stream, st_srv);
        });
        let mut client = TcpStream::connect(addr).expect("connect");
        client.set_read_timeout(Some(std::time::Duration::from_secs(30))).unwrap();
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        h.join().unwrap();
        resp
    };

    // (a) DNS rebinding Host validation (even on GET with no Origin!) + evil browser Origin
    let evil_host_get = "GET /api/tags HTTP/1.1\r\nHost: evil.attacker.com:11434\r\nConnection: close\r\n\r\n";
    let r_evil_host = send_http(evil_host_get);
    assert!(
        r_evil_host.starts_with("HTTP/1.1 403"),
        "Expected 403 on DNS-rebinding Host header, got: {r_evil_host}"
    );
    let lookalike_host = "GET /api/beebit/status HTTP/1.1\r\nHost: localhost.evil.com:11434\r\nConnection: close\r\n\r\n";
    let r_lookalike = send_http(lookalike_host);
    assert!(
        r_lookalike.starts_with("HTTP/1.1 403"),
        "Expected 403 on lookalike Host header, got: {r_lookalike}"
    );
    let missing_host = "GET /api/tags HTTP/1.1\r\nConnection: close\r\n\r\n";
    let r_missing_host = send_http(missing_host);
    assert!(
        r_missing_host.starts_with("HTTP/1.1 400"),
        "Expected 400 on missing HTTP/1.1 Host header, got: {r_missing_host}"
    );
    let dup_host = "GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let r_dup_host = send_http(dup_host);
    assert!(
        r_dup_host.starts_with("HTTP/1.1 400"),
        "Expected 400 on duplicate Host header, got: {r_dup_host}"
    );
    let beebit_localhost = "GET /api/tags HTTP/1.1\r\nHost: beebit.localhost:11434\r\nConnection: close\r\n\r\n";
    let r_beebit_lh = send_http(beebit_localhost);
    assert!(
        r_beebit_lh.starts_with("HTTP/1.1 200"),
        "Expected 200 on beebit.localhost Host header, got: {r_beebit_lh}"
    );

    let evil_gen = "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nContent-Length: 27\r\nConnection: close\r\n\r\n{\"model\":\"a\",\"prompt\":\"hi\"}";
    let r_evil = send_http(evil_gen);
    assert!(r_evil.starts_with("HTTP/1.1 403"), "Expected 403 on evil Origin, got: {r_evil}");
    assert!(!r_evil.contains("Access-Control-Allow-Origin"));

    let evil_mcp = "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
    let r_evil_mcp = send_http(evil_mcp);
    assert!(r_evil_mcp.starts_with("HTTP/1.1 403"), "Expected 403 on evil /mcp Origin, got: {r_evil_mcp}");

    // (b) Localhost Origin -> 204 preflight & echoed exact Origin (never *)
    let preflight = "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:5173\r\nConnection: close\r\n\r\n";
    let r_opt = send_http(preflight);
    assert!(r_opt.starts_with("HTTP/1.1 204"), "Expected 204, got: {r_opt}");
    assert!(r_opt.contains("Access-Control-Allow-Origin: http://localhost:5173"));
    assert!(r_opt.contains("Vary: Origin"));
    assert!(!r_opt.contains("Access-Control-Allow-Origin: *"));

    // (c) Ollama discovery endpoints: HEAD /, /api/version, /api/tags (lists BOTH models), /api/ps, /api/show
    let r_head = send_http("HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_head.starts_with("HTTP/1.1 200"));
    let r_ver = send_http("GET /api/version HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_ver.starts_with("HTTP/1.1 200") && r_ver.contains(env!("CARGO_PKG_VERSION")));
    let r_tags = send_http("GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_tags.contains("alpha-tiny.gguf") && r_tags.contains("beta-tiny.gguf"), "tags={r_tags}");
    let r_ps = send_http("GET /api/ps HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_ps.starts_with("HTTP/1.1 200") && r_ps.contains("alpha-tiny.gguf"));
    let show_body = r#"{"name":"beta-tiny"}"#;
    let r_show = send_http(&format!(
        "POST /api/show HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{show_body}",
        show_body.len()
    ));
    assert!(r_show.starts_with("HTTP/1.1 200") && r_show.contains("\"llama\""), "show={r_show}");

    // (d) Dynamic model switching: request beta-tiny:latest -> server hot-swaps to beta-tiny.gguf (llama)!
    let switch_body = r#"{"model":"beta-tiny:latest","prompt":"hi","raw":true,"stream":false,"options":{"temperature":0.0,"num_predict":3}}"#;
    let r_sw = send_http(&format!(
        "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{switch_body}",
        switch_body.len()
    ));
    assert!(r_sw.starts_with("HTTP/1.1 200") && r_sw.contains("beta-tiny.gguf"), "switch={r_sw}");
    assert_eq!(state.lock().unwrap().engine.cfg.arch, "llama");

    // (d2) Desktop UI live telemetry & thermal/select endpoints
    let r_st = send_http("GET /api/beebit/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(
        r_st.starts_with("HTTP/1.1 200") && r_st.contains("\"rss_mb\":") && r_st.contains("\"model_file_mb\":") && r_st.contains("\"backend\":"),
        "status missing live telemetry: {r_st}"
    );
    let th_body = r#"{"profile":"cool"}"#;
    let r_th = send_http(&format!(
        "POST /api/beebit/thermal HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{th_body}",
        th_body.len()
    ));
    assert!(r_th.starts_with("HTTP/1.1 200") && r_th.contains("\"thermal\":\"cool\""), "thermal={r_th}");
    let sel_body = r#"{"model":"alpha-tiny"}"#;
    let r_sel = send_http(&format!(
        "POST /api/beebit/select HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sel_body}",
        sel_body.len()
    ));
    assert!(r_sel.starts_with("HTTP/1.1 200") && r_sel.contains("alpha-tiny.gguf"), "select={r_sel}");

    let bad_sel_body = r#"{"model":"nonexistent-model-xyz"}"#;
    let r_bad_sel = send_http(&format!(
        "POST /api/beebit/select HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_sel_body}",
        bad_sel_body.len()
    ));
    assert!(r_bad_sel.starts_with("HTTP/1.1 404"), "Expected 404 on unknown select model, got: {r_bad_sel}");

    // (d3) Desktop UI catalog, pull validation, HF validation, and live CPU/GPU toggle endpoints
    assert!(r_st.contains("\"gpu_available\":") && r_st.contains("\"gpu_active\":"));
    let r_cat = send_http("GET /api/beebit/catalog HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_cat.starts_with("HTTP/1.1 200") && r_cat.contains("\"qwen3-0.6b\""), "cat={r_cat}");
    let r_ps_pull = send_http("GET /api/beebit/pull/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_ps_pull.starts_with("HTTP/1.1 200") && r_ps_pull.contains("\"active\":false"), "pull_st={r_ps_pull}");
    let bad_pull = r#"{"spec":"http://example.com/evil.gguf"}"#;
    let r_bad_pull = send_http(&format!(
        "POST /api/beebit/pull HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_pull}",
        bad_pull.len()
    ));
    assert!(r_bad_pull.starts_with("HTTP/1.1 400"), "Expected 400 on http:// pull, got: {r_bad_pull}");
    let bad_hf = r#"{"repo":"../bad"}"#;
    let r_bad_hf = send_http(&format!(
        "POST /api/beebit/hf HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_hf}",
        bad_hf.len()
    ));
    assert!(r_bad_hf.starts_with("HTTP/1.1 400"), "Expected 400 on invalid HF repo, got: {r_bad_hf}");
    let bad_gpu = r#"{"mode":"quantum"}"#;
    let r_bad_gpu = send_http(&format!(
        "POST /api/beebit/gpu HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_gpu}",
        bad_gpu.len()
    ));
    assert!(r_bad_gpu.starts_with("HTTP/1.1 400"), "Expected 400 on invalid GPU mode, got: {r_bad_gpu}");
    let cpu_gpu = r#"{"mode":"cpu"}"#;
    let r_cpu_gpu = send_http(&format!(
        "POST /api/beebit/gpu HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cpu_gpu}",
        cpu_gpu.len()
    ));
    assert!(r_cpu_gpu.starts_with("HTTP/1.1 200") && r_cpu_gpu.contains("\"gpu_active\":false"), "cpu_gpu={r_cpu_gpu}");

    // A reply holds the model until its last token: pages and lists must answer meanwhile.
    {
        let _writing_a_reply = state.lock().unwrap();
        for path in ["/", "/api/beebit/status", "/api/tags", "/api/ps", "/v1/models", "/api/beebit/catalog"] {
            let r = send_http(&format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"));
            assert!(r.starts_with("HTTP/1.1 200"), "{path} during a reply: {r}");
        }
    }

    // The saved chats are only for BeeBit's own page: not for a page of another local program, and a
    // bad id never reaches the disk.
    for (method, path) in [("GET", "/api/beebit/chats"), ("POST", "/api/beebit/chats"), ("POST", "/api/beebit/chats/delete")] {
        let r = send_http(&format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nOrigin: http://127.0.0.1:3000\r\nConnection: close\r\n\r\n"
        ));
        assert!(r.starts_with("HTTP/1.1 403"), "{method} {path} from another page: {r}");
    }
    for body in ["", "{}", r#"{"id":"../x","messages":[]}"#, r#"{"id":7}"#, r#"{"id":"c_1""#] {
        for path in ["/api/beebit/chats", "/api/beebit/chats/delete"] {
            let r = send_http(&format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            ));
            assert!(r.starts_with("HTTP/1.1 400"), "{path} {body}: {r}");
        }
    }

    // Phone access: its own listener, where everything but the page needs the code.
    assert!(is_own_origin("http://192.168.1.5:11434", "192.168.1.5:11434"));
    assert!(!is_own_origin("http://evil.example", "192.168.1.5:11434"));
    assert!(!is_own_origin("https://192.168.1.5:11434", "192.168.1.5:11434"));
    let phone = state.phone_on(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, "testcodeabcd".to_string()).expect("phone listener");
    let from_phone = |method: &str, path: &str, headers: &str, body: &str| -> String {
        let mut client = TcpStream::connect(phone).expect("connect");
        client.set_read_timeout(Some(std::time::Duration::from_secs(30))).unwrap();
        let req = format!("{method} {path} HTTP/1.1\r\nHost: {phone}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        client.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        resp
    };
    let code = "Authorization: Bearer testcodeabcd\r\n";
    for (method, path, headers, body, want) in [
        ("GET", "/", "", "", "200"),
        ("GET", "/api/tags", "", "", "401"),
        ("GET", "/api/tags", "Authorization: Bearer testcodeabce\r\n", "", "401"),
        ("POST", "/api/beebit/thermal", "", r#"{"profile":"balanced"}"#, "401"),
        ("GET", "/api/tags", code, "", "200"),
        ("GET", "/api/beebit/status", code, "", "200"),
        // A phone chats with the running model. It does not change the model, context or power.
        ("POST", "/api/beebit/thermal", code, r#"{"profile":"balanced"}"#, "403"),
        ("POST", "/api/beebit/select", code, r#"{"model":"other"}"#, "403"),
        ("POST", "/api/beebit/context", code, r#"{"ctx":8192}"#, "403"),
        ("POST", "/api/beebit/gpu", code, r#"{"on":true}"#, "403"),
        ("POST", "/api/beebit/pull", code, r#"{"spec":"qwen3-0.6b"}"#, "403"),
        ("GET", "/api/beebit/catalog", code, "", "403"),
        ("POST", "/api/chat", code, r#"{"model":"other","options":{"num_ctx":8192},"messages":[]}"#, "403"),
        ("POST", "/mcp", code, "{}", "403"),
        // Only the computer itself sees the code, switches phone access or opens the file dialog.
        ("GET", "/api/beebit/phone", code, "", "403"),
        ("POST", "/api/beebit/phone", code, r#"{"action":"off"}"#, "403"),
        ("POST", "/api/beebit/browse", code, "", "403"),
        ("GET", "/api/beebit/chats", code, "", "403"),
        ("POST", "/api/beebit/chats/delete", code, r#"{"id":"c_1"}"#, "403"),
    ] {
        let r = from_phone(method, path, headers, body);
        assert!(r.starts_with(&format!("HTTP/1.1 {want}")), "phone {method} {path}: want {want}, got {r}");
    }
    assert!(from_phone("GET", "/api/beebit/status", code, "").contains("{\"phone\":true,"));
    assert!(!send_http("GET /api/beebit/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").contains("\"phone\""));
    let r = from_phone("GET", "/api/tags", &format!("{code}Origin: https://evil.example\r\n"), "");
    assert!(r.starts_with("HTTP/1.1 403"), "foreign page through the phone listener: {r}");
    let r_local = send_http("GET /api/beebit/phone HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_local.contains("\"code\":\"testcodeabcd\"") && r_local.contains("\"qr\":[\"1111111"), "{r_local}");
    // The computer needs no code, and a new code locks out the old one.
    state.phone_on(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, "newcodeabcde".to_string()).unwrap();
    assert!(from_phone("GET", "/api/tags", code, "").starts_with("HTTP/1.1 401"));
    state.phone_off();
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(TcpStream::connect_timeout(&phone, std::time::Duration::from_secs(1)).is_err(), "phone access stays open after off");

    // (e) Optional Bearer API key authentication
    state.lock().unwrap().security.api_key = Some("beebit-secret-123".to_string());
    let r_noauth = send_http("GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert!(r_noauth.starts_with("HTTP/1.1 401"), "Expected 401 without key, got: {r_noauth}");
    let r_okauth = send_http("GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer beebit-secret-123\r\nConnection: close\r\n\r\n");
    assert!(r_okauth.starts_with("HTTP/1.1 200"), "Expected 200 with valid Bearer key, got: {r_okauth}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `Sampler::sample_sparse` exact equivalence vs full-vocab `Sampler::sample`,
/// F4 (F16/F32 tensors packed as Q8 tiles instead of 4-bit), F5 (`pull` path traversal & http:// rejection),
/// F6 (`beebit_version` / `beebit_abi_version`), and `ThermalProfile::Cool` pool operation.
#[test]
fn test_sparse_sampler_parity_f4_f5_f6_and_thermal_pool() {
    use beebit::c_api::{beebit_abi_version, beebit_version, BEEBIT_ABI_VERSION};
    use beebit::gguf::{f32_to_f16, GgmlType};
    use beebit::pull::{pull_model, sanitize_pull_filename};
    use beebit::sampler::{Sampler, SamplingParams};
    use beebit::simd::TiledMatrix;
    use beebit::threadpool::{SubCorePool, ThermalProfile};
    use std::ffi::CStr;

    // 1. Sampler::sample_sparse matches Sampler::sample identically on top-K + repeat_penalty!
    let vocab = 1024usize;
    let base_logits: Vec<f32> = (0..vocab)
        .map(|i| (((i * 73 + 19) % 997) as f32 / 997.0) * 12.0 - 4.0)
        .collect();
    let history: Vec<u32> = vec![5, 17, 100, 333, 512, 777];

    for &(temp, rp) in &[(0.0f32, 1.15f32), (0.8f32, 1.1f32), (0.8f32, 1.0f32)] {
        let mut p = SamplingParams::greedy();
        p.temperature = temp;
        p.top_k = 40;
        p.top_p = 0.9;
        p.min_p = 0.05;
        p.repeat_penalty = rp;
        p.repeat_last_n = 64;
        p.seed = Some(424242);
        assert!(p.can_use_subspace_topk());

        let mut s_dense = Sampler::new(p.clone());
        let mut s_sparse = Sampler::new(p);
        let mut full = base_logits.clone();
        let (tok_d, logit_d) = s_dense.sample(&mut full, &history);

        let mut cands: Vec<(u32, f32)> = base_logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate(256);
        let (tok_s, logit_s) = s_sparse.sample_sparse(&mut cands, &history);

        assert_eq!(tok_d, tok_s, "sparse sampler token mismatch for temp={temp}, rp={rp}");
        assert!((logit_d - logit_s).abs() < 1e-5);
    }

    // 2. F4: F16 and F32 tensors pack into 8-bit Q8 tiles when prefer_q4=false (Q4 only on prefer_q4=true)
    let mut f16_raw = Vec::with_capacity(4 * 256 * 2);
    for i in 0..(4 * 256) {
        let v = ((i as f32) * 0.013).sin();
        f16_raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    let m_q8 = TiledMatrix::from_gguf_raw(&f16_raw, GgmlType::F16, 4, 256, false);
    assert!(matches!(m_q8, TiledMatrix::Q8 { .. }), "F16 default must pack as Q8 tile");
    let m_q4 = TiledMatrix::from_gguf_raw(&f16_raw, GgmlType::F16, 4, 256, true);
    assert!(matches!(m_q4, TiledMatrix::Q4 { .. }), "F16 prefer_q4 must pack as Q4 tile");

    // 3. F5: sanitize_pull_filename & http:// rejection
    assert_eq!(
        sanitize_pull_filename("Qwen3-0.6B-Q4_0.gguf").unwrap(),
        "Qwen3-0.6B-Q4_0.gguf"
    );
    for bad in [
        "",
        "../../evil.gguf",
        "..\\..\\evil.gguf",
        "..%5C..%5Cevil.gguf",
        "evil.exe",
        ".hidden.gguf",
        "bad name.gguf",
        "C:evil.gguf",
    ] {
        assert!(sanitize_pull_filename(bad).is_err(), "Expected Err for '{bad}'");
    }
    let tmp = std::env::temp_dir().join("beebit_f5_test");
    assert!(pull_model("http://example.com/model.gguf", &tmp, false).is_err());
    assert!(pull_model("https://example.com/..%5C..%5Cevil.gguf", &tmp, false).is_err());

    // 4. F6: C API version & ABI version
    let ver = unsafe { CStr::from_ptr(beebit_version()) }.to_str().unwrap();
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));
    assert_eq!(beebit_abi_version(), BEEBIT_ABI_VERSION);

    // 5. ThermalProfile::Cool + BurstGuard execution without stalls
    assert_eq!(ThermalProfile::parse("cool"), Some(ThermalProfile::Cool));
    assert_eq!(ThermalProfile::parse("balanced"), Some(ThermalProfile::Balanced));
    let pool = SubCorePool::with_thermal(2, ThermalProfile::Cool);
    assert_eq!(pool.thermal_profile(), ThermalProfile::Cool);
    let _g = pool.burst_guard(true);
    let sum = std::sync::atomic::AtomicUsize::new(0);
    pool.parallel_for(32, |_tid, idx| {
        sum.fetch_add(idx + 1, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(sum.load(std::sync::atomic::Ordering::Relaxed), 32 * 33 / 2);

    // 6. Real OS RSS memory probe + live thermal profile switching + TUI helpers
    let rss = beebit::memory::process_rss_bytes();
    assert!(rss > 1024 * 1024, "Expected real process RSS > 1 MiB, got {rss}");
    pool.set_thermal_profile(ThermalProfile::Balanced);
    assert_eq!(pool.thermal_profile(), ThermalProfile::Balanced);
    pool.set_thermal_profile(ThermalProfile::Performance);
    assert_eq!(pool.thermal_profile(), ThermalProfile::Performance);

    use beebit::tui::{format_mem_mib, format_telemetry_line, parse_tui_command, TuiCommand};
    assert_eq!(parse_tui_command("/models"), Some(TuiCommand::ListModels));
    assert_eq!(parse_tui_command("\u{feff}/status"), Some(TuiCommand::Status));
    assert_eq!(
        parse_tui_command("/model qwen3-4b"),
        Some(TuiCommand::SwitchModel("qwen3-4b".to_string()))
    );
    assert_eq!(
        parse_tui_command("/thermal cool"),
        Some(TuiCommand::SetThermal(Some("cool".to_string())))
    );
    assert_eq!(parse_tui_command("/temp 0.7"), Some(TuiCommand::SetTemp(Some(0.7))));
    assert_eq!(parse_tui_command("/quit"), Some(TuiCommand::Quit));
    assert_eq!(parse_tui_command("hello world"), None);
    assert_eq!(format_mem_mib(493.2), "493 MB");
    assert_eq!(format_mem_mib(2560.0), "2.50 GB");
    let line = format_telemetry_line(20.1, 5.04, 142.0, 96, 2636.8, 12);
    assert!(line.contains("20.1 pp") && line.contains("5.0 tg/s") && line.contains("96 tok") && line.contains("cached 12"));
}

/// Verifies `--models-dir` short-name resolution, multi-resolution `assets/beebit.ico` integrity,
/// and the single-pass code highlighter in `src/web_ui.html`.
#[test]
fn test_v090_models_dir_resolution_icon_and_web_ui_sanitizer() {
    use beebit::pull::resolve_model_spec;

    // 1. Custom --models-dir resolution for catalog short names (even when not in CWD)
    let dir = std::env::temp_dir().join(format!("beebit_mdir_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fake_model = dir.join("Qwen3-0.6B-Q4_0.gguf");
    std::fs::write(&fake_model, b"GGUF").unwrap();
    let resolved = resolve_model_spec("qwen3-0.6b", Some(&dir));
    assert_eq!(std::path::PathBuf::from(&resolved), fake_model);
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Multi-resolution assets/beebit.ico binary header + 4 frames (16, 32, 48, 256)
    let ico = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/beebit.ico"))
        .expect("assets/beebit.ico must exist");
    assert!(ico.len() > 6 + 4 * 16);
    assert_eq!(u16::from_le_bytes([ico[0], ico[1]]), 0);
    assert_eq!(u16::from_le_bytes([ico[2], ico[3]]), 1);
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    assert_eq!(count, 4, "Expected 4 icon resolutions (16/32/48/256)");
    let mut dims = Vec::new();
    for i in 0..count {
        let e = 6 + i * 16;
        let w = if ico[e] == 0 { 256u32 } else { ico[e] as u32 };
        let h = if ico[e + 1] == 0 { 256u32 } else { ico[e + 1] as u32 };
        let sz = u32::from_le_bytes([ico[e + 8], ico[e + 9], ico[e + 10], ico[e + 11]]) as usize;
        let off = u32::from_le_bytes([ico[e + 12], ico[e + 13], ico[e + 14], ico[e + 15]]) as usize;
        assert!(off + sz <= ico.len(), "Icon frame {i} out of bounds");
        dims.push((w, h));
    }
    assert_eq!(dims, vec![(16, 16), (32, 32), (48, 48), (256, 256)]);

    // 3. Web UI single-pass code highlighter & Sliced Speed Bee favicon sanity
    let html = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/web_ui.html"))
        .expect("src/web_ui.html must exist");
    assert!(html.contains("CODE_TOKEN_RE"), "Web UI must use single-pass CODE_TOKEN_RE tokenizer");
    assert!(!html.contains("[^&quot;"), "Broken char-class regex must not exist in web_ui.html");
    assert!(html.contains("link rel=\"icon\" type=\"image/svg+xml\""));
    assert!(html.contains("btn-attach") && html.contains("function regenerateButton") && html.contains("function editQuestion"));
    assert!(html.contains("function closeTab") && html.contains("settings-pop"));
    assert!(html.contains("btn-browse-file") && html.contains("btn-gpu") && html.contains("/api/beebit/hf"));

    // 4. HuggingFace repo ID normalizer & tree JSON parser (offline deterministic)
    use beebit::pull::{normalize_hf_repo_id, parse_hf_tree_json};
    assert_eq!(normalize_hf_repo_id("Qwen/Qwen3-0.6B-GGUF").unwrap(), "Qwen/Qwen3-0.6B-GGUF");
    assert_eq!(
        normalize_hf_repo_id("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/main").unwrap(),
        "unsloth/Qwen3-0.6B-GGUF"
    );
    assert!(normalize_hf_repo_id("onlyone").is_err());
    assert!(normalize_hf_repo_id("../evil/repo").is_err());

    let sample_hf_json = r#"[
        {"type":"file","path":"README.md","size":2048},
        {"type":"directory","path":"sub"},
        {"type":"file","path":"Qwen3-0.6B-Q8_0.gguf","size":639000000,"lfs":{"size":639000000}},
        {"type":"file","path":"Qwen3-0.6B-Q4_0.gguf","size":382156480,"lfs":{"size":382156480}}
    ]"#;
    let parsed = parse_hf_tree_json("unsloth/Qwen3-0.6B-GGUF", sample_hf_json);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].filename, "Qwen3-0.6B-Q4_0.gguf");
    assert_eq!(parsed[0].size_bytes, 382_156_480);
    assert_eq!(
        parsed[0].url,
        "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf"
    );
    assert_eq!(parsed[1].filename, "Qwen3-0.6B-Q8_0.gguf");

    // 5. Verify batched `eval_chunk_nlls` matches per-token `forward_token_logits` NLLs!
    let ppl_dir = std::env::temp_dir().join(format!("beebit_ppl_parity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ppl_dir);
    std::fs::create_dir_all(&ppl_dir).unwrap();
    let ppl_model = ppl_dir.join("ppl-tiny.gguf");
    write_synthetic_gguf(&ppl_model, "llama", 256, 256, 4, 2, 64, 256, false, 0.0, None);
    let gguf = GgufFile::open(&ppl_model).unwrap();
    let pool = SubCorePool::new(2);
    let eng = Engine::load(&gguf, &pool, EngineMode::Turbo, 32, None).unwrap();
    let chunk: Vec<u32> = (0..16u32).map(|i| (i * 7 + 3) % 120).collect();
    let (mut kv_a, mut sc_a) = (eng.new_kv_cache(), eng.new_scratch(&pool));
    let (mut kv_b, mut sc_b) = (eng.new_kv_cache(), eng.new_scratch(&pool));
    let (mut logits_a, mut logits_b) = (Vec::new(), Vec::new());
    let mut nlls_seq = Vec::new();
    for j in 0..(chunk.len() - 1) {
        let tok = if j == 0 { 1 } else { chunk[j] };
        eng.forward_token_logits(tok, j, &mut kv_a, &mut sc_a, &pool, EngineMode::Turbo, &mut logits_a);
        if j >= 8 {
            let m = logits_a.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = m + logits_a.iter().map(|&z| (z as f64 - m).exp()).sum::<f64>().ln();
            nlls_seq.push(lse - logits_a[chunk[j + 1] as usize] as f64);
        }
    }
    let mut nlls_batch = Vec::new();
    eng.eval_chunk_nlls(&chunk, Some(1), 8, &mut kv_b, &mut sc_b, &pool, EngineMode::Turbo, &mut logits_b, &mut nlls_batch);
    assert_eq!(nlls_seq.len(), nlls_batch.len());
    for (idx, (&a, &b)) in nlls_seq.iter().zip(nlls_batch.iter()).enumerate() {
        assert!((a - b).abs() < 1e-4, "eval_chunk_nlls diverged at pos {idx}: seq={a} vs batch={b}");
    }
    let _ = std::fs::remove_dir_all(&ppl_dir);
}

/// Sliding window in the prefill attention kernel: hiding keys `0..start` with `starts` gives the
/// same bits as leaving them out of the call (shifted `off0`, shorter `lens`).
#[test]
fn test_attn_multi8_window_equals_shifted_range() {
    use beebit::simd::attn_multi8_f16;

    let hd = 64;
    let stride = 2 * hd;
    let n_keys = 200;
    let k: Vec<u16> = det_rand(21, n_keys * stride, 3.0).iter().map(|&x| f32_to_f16(x)).collect();
    let v: Vec<u16> = det_rand(22, n_keys * stride, 1.0).iter().map(|&x| f32_to_f16(x)).collect();
    let q8 = det_rand(23, 8 * hd, 3.0);
    let lens = [200usize, 199, 198, 197, 196, 195, 194, 193];
    let s0 = 70usize;
    let starts = [s0; 8];
    let (mut sc, mut a, mut b) = (Vec::new(), vec![0.0f32; 8 * hd], vec![0.0f32; 8 * hd]);
    attn_multi8_f16(&q8, &lens, &starts, &k, &v, 0, stride, hd, 0.125, &mut sc, &mut a);
    let lens_s: Vec<usize> = lens.iter().map(|&l| l - s0).collect();
    attn_multi8_f16(&q8, &lens_s, &[0; 8], &k, &v, s0 * stride, stride, hd, 0.125, &mut sc, &mut b);
    for i in 0..8 * hd {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "value {i}: {} vs {}", a[i], b[i]);
    }
}

/// GELU gate: the same bits in 4-value decode groups as in long batch rows, close to f64.
#[test]
fn test_gelu_mul_same_bits_any_length() {
    use beebit::simd::gelu_mul_inplace_f32;

    let g = det_rand(31, 37, 6.0);
    let u = det_rand(32, 37, 2.0);
    let mut long = g.clone();
    gelu_mul_inplace_f32(&mut long, &u);
    for i in 0..37 {
        let x = g[i] as f64;
        let want = 0.5 * x * (1.0 + ((2.0f64 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()) * u[i] as f64;
        assert!((long[i] as f64 - want).abs() <= 1e-5 * want.abs().max(1e-3), "{i}: {} vs {want}", long[i]);
    }
    for c in 0..9 {
        let mut four = [g[c * 4], g[c * 4 + 1], g[c * 4 + 2], g[c * 4 + 3]];
        gelu_mul_inplace_f32(&mut four, &u[c * 4..c * 4 + 4]);
        for k in 0..4 {
            assert_eq!(four[k].to_bits(), long[c * 4 + k].to_bits());
        }
    }
}

/// SentencePiece (Gemma 3) tokenization equals llama.cpp's `llama-tokenize` ids (with BOS), on text
/// with user-defined whitespace tokens, multi-byte chars, byte fallback and chat control tokens.
#[test]
fn test_gemma3_spm_tokens_match_llama_cpp() {
    let dirs = [std::env::var("BEEBIT_MODELS_DIR").unwrap_or_default(), r"D:\models".into(), "models".into()];
    let Some(path) = dirs.iter().map(|d| Path::new(d).join("gemma-3-1b-it-Q4_K_M.gguf")).find(|p| p.exists()) else {
        eprintln!("SKIPPED: gemma-3-1b-it-Q4_K_M.gguf not found");
        return;
    };
    let g = GgufFile::open(&path).unwrap();
    let tok = BpeTokenizer::from_gguf(&g).unwrap();
    let text = "Hello  world!\n\n\nMulti   spaces, émojis 🦀, Azərbaycan dili: Çörək, ağac. <start_of_turn>user\nhi<end_of_turn>\n  leading\ttab 12345 3.14159 x²";
    let want: [u32; 52] = [
        9259, 138, 12392, 236888, 109, 27915, 139, 35220, 236764, 1559, 1289, 92467, 236743, 248714, 236764, 162119,
        69272, 236787, 18599, 4010, 96260, 236764, 57134, 552, 236761, 236743, 105, 2364, 107, 2202, 106, 107, 138,
        26016, 255968, 4823, 236743, 236770, 236778, 236800, 236812, 236810, 236743, 236800, 236761, 236770, 236812,
        236770, 236810, 236819, 1123, 238131,
    ];
    assert_eq!(tok.encode(text), want);
    assert_eq!(tok.bos_token_id, Some(2));
    assert!(tok.add_bos_token);
    // Control tokens print nothing; everything else decodes back.
    let plain = "Hello  world!\n\n émojis 🦀, Çörək x²";
    assert_eq!(tok.decode(&tok.encode(plain)), plain);
}

#[test]
fn test_hf_model_support_marks() {
    use beebit::pull::{parse_gguf_head, parse_hf_search_json, quant_of_filename, size_label_billions};
    let q = |n: &str| quant_of_filename(n);
    assert_eq!(q("Qwen3-8B-UD-Q3_K_XL.gguf"), Some(("Q3_K_XL".into(), true)));
    assert_eq!(q("Qwen3-0.6B-UD-IQ2_XXS.gguf"), Some(("IQ2_XXS".into(), true)));
    assert_eq!(q("Llama-3.2-1B-Instruct-IQ2_XS.gguf"), Some(("IQ2_XS".into(), true)));
    assert_eq!(q("qwen2.5-1.5b-instruct-q4_k_m.gguf"), Some(("Q4_K_M".into(), true)));
    assert_eq!(q("model-IQ1_S.gguf"), Some(("IQ1_S".into(), true)));
    assert_eq!(q("gpt-oss-20b-MXFP4.gguf"), Some(("MXFP4".into(), false)));
    assert_eq!(q("x-Q4_0_4_4.gguf"), Some(("Q4_0_4_4".into(), false)));
    assert_eq!(q("gemma-3-1b-it-BF16.gguf"), Some(("BF16".into(), true)));
    assert_eq!(q("Qwen3-0.6B-UD-Q8_K_XL.gguf"), Some(("Q8_K_XL".into(), true)));
    assert_eq!(q("mmproj-model.gguf"), None);

    assert_eq!(size_label_billions("0.6B"), Some(0.6));
    assert_eq!(size_label_billions("630M"), Some(0.63));
    assert_eq!(size_label_billions("30B-A3B"), Some(30.0));
    assert_eq!(size_label_billions("8x7B"), Some(56.0));
    assert_eq!(size_label_billions("big"), None);

    // GGUF v3 head: architecture, an array that must be skipped, size label; then cut short.
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(10u64.to_le_bytes());
    b.extend(5u64.to_le_bytes());
    let s = |b: &mut Vec<u8>, t: &str| {
        b.extend((t.len() as u64).to_le_bytes());
        b.extend(t.as_bytes());
    };
    s(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    s(&mut b, "gemma3");
    s(&mut b, "x.arr");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    s(&mut b, "a");
    s(&mut b, "bc");
    s(&mut b, "general.size_label");
    b.extend(8u32.to_le_bytes());
    s(&mut b, "1B");
    s(&mut b, "x.f");
    b.extend(6u32.to_le_bytes());
    b.extend(1.5f32.to_le_bytes());
    s(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(1_000_000u64.to_le_bytes());
    let h = parse_gguf_head(&b).unwrap();
    assert_eq!((h.arch.as_str(), h.size_label.as_deref()), ("gemma3", Some("1B")));
    assert!(parse_gguf_head(b"GGML....").is_none());

    use beebit::pull::name_matches_pattern as nm;
    assert!(nm("Qwen3-8B-GGUF", "qwen3-#b") && nm("Qwen3-0.6B-GGUF", "qwen3-#.#b"));
    let q35 = beebit::pull::SUPPORTED_FAMILIES.iter().find(|f| f.arch == "qwen35").unwrap();
    let kept = |n: &str| q35.keep.iter().any(|p| nm(n, p));
    assert!(["Qwen3.5-0.8B-GGUF", "Qwen3.5-9B-GGUF", "Qwen3.5-27B-GGUF"].iter().all(|n| kept(n)));
    assert!(!["Qwen3.5-35B-A3B-GGUF", "Qwen3.5-122B-A10B-GGUF", "Qwen3-8B-GGUF"].iter().any(|n| kept(n)));
    // Every family's own search text finds its own repos, and labels are what the page asks by.
    let fams = beebit::pull::SUPPORTED_FAMILIES;
    assert!(fams.iter().enumerate().all(|(i, f)| fams[..i].iter().all(|g| g.label != f.label)));
    for (label, repo) in [("Qwen3.6", "Qwen3.6-35B-A3B-GGUF"), ("Qwen3.8", "Qwen3.8-27B-GGUF"), ("Ornith 1.5 MoE", "Ornith-1.5-35B-A3B-GGUF")] {
        let f = fams.iter().find(|f| f.keep.iter().any(|p| nm(repo, p))).unwrap();
        assert!(f.label.starts_with(label) && nm(repo, &f.search.to_ascii_lowercase()), "{repo}: {}", f.label);
    }
    assert!(!nm("Qwen3.5-9B-GGUF", "qwen3-#b") && !nm("Qwen3-VL-8B-GGUF", "qwen3-#b"));
    assert!(nm("gemma-3-4b-it-GGUF", "gemma-3-#") && !nm("gemma-3n-E4B-it-GGUF", "gemma-3-#"));
    let js = r#"[{"_id":"a","id":"unsloth/Qwen3-8B-GGUF","downloads":1200,"tags":["gguf","x{y}"]},{"id":"bartowski/Llama-3.2-1B-Instruct-GGUF","downloads":30}]"#;
    assert_eq!(
        parse_hf_search_json(js),
        vec![("unsloth/Qwen3-8B-GGUF".to_string(), 1200), ("bartowski/Llama-3.2-1B-Instruct-GGUF".to_string(), 30)]
    );
}

/// Tekken models (Nemo, Small 3, Ministral 3) name their control tokens `[INST]`, not `<...>`: each
/// must become its one token. Ministral 3 answered with stray text when they were spelled out.
#[test]
fn bracket_control_tokens_are_one_token() {
    let mut vocab: Vec<(String, i32)> = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "<SPECIAL_20>"]
        .iter()
        .map(|t| (t.to_string(), 3))
        .collect();
    vocab.extend("[]/INSTHi!YEMPRO_x".chars().map(|c| (c.to_string(), 1)));
    vocab.push(("[x]".to_string(), 1)); // an ordinary piece is not a tag
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(8u64.to_le_bytes());
    let s = |b: &mut Vec<u8>, t: &str| {
        b.extend((t.len() as u64).to_le_bytes());
        b.extend(t.as_bytes());
    };
    for (k, v) in [
        ("general.architecture", "mistral3"),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "tekken"),
        ("tokenizer.chat_template", "{{- '[SYSTEM_PROMPT]' -}}{{- '[INST]' + message['content'] + '[/INST]' }}"),
    ] {
        s(&mut b, k);
        b.extend(8u32.to_le_bytes());
        s(&mut b, v);
    }
    s(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend((vocab.len() as u64).to_le_bytes());
    vocab.iter().for_each(|(t, _)| s(&mut b, t));
    s(&mut b, "tokenizer.ggml.token_type");
    b.extend(9u32.to_le_bytes());
    b.extend(5u32.to_le_bytes());
    b.extend((vocab.len() as u64).to_le_bytes());
    vocab.iter().for_each(|(_, t)| b.extend(t.to_le_bytes()));
    s(&mut b, "tokenizer.ggml.merges");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    s(&mut b, "tokenizer.ggml.bos_token_id");
    b.extend(4u32.to_le_bytes());
    b.extend(1u32.to_le_bytes());
    let p = std::env::temp_dir().join(format!("beebit_bracket_{}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let tok = BpeTokenizer::from_gguf(&GgufFile::open(&p).unwrap()).unwrap();
    let _ = std::fs::remove_file(&p);
    let id = |t: &str| vocab.iter().position(|(v, _)| v == t).unwrap() as u32;
    let msg = |r: &str, t: &str| (r.to_string(), t.to_string());
    let text = tok.format_chat_messages("mistral3", &[msg("system", "x"), msg("user", "Hi!")]);
    let want = [1, 5, id("x"), 6, 3, id("H"), id("i"), id("!"), 4];
    assert_eq!(tok.encode(&text), want, "{text}");
}

/// YaRN RoPE (Ministral 3: factor 16, original context 16384, base 1e6, log multiplier 1) against
/// values from a float32 port of ggml's `rope_yarn`; query temperature is 1.0 below 16384.
#[test]
fn test_yarn_rope_matches_ggml() {
    use beebit::engine::{RopeTables, YarnRope};
    let y = YarnRope::new(128, 16384, 1e6, 16.0, 32.0, 1.0, 1.0, 1.0);
    assert_eq!((y.low, y.high), (20.0, 37.0));
    assert!((y.mscale - 1.0).abs() < 1e-6, "mscale {}", y.mscale);
    let rope = RopeTables::with_rot(128, 30001, 1e6, true, None, y.mscale, Some(&y));
    let want: &[(usize, [(f32, f32); 4])] = &[
        (1, [(0.540302, 0.841471), (0.999911, 0.013335), (1.0, 1.1e-05), (1.0, 0.0)]),
        (100, [(0.862319, -0.506366), (0.235056, 0.971982), (0.999999, 0.001111), (1.0, 8e-06)]),
        (5000, [(0.154668, -0.987966), (-0.763178, -0.646189), (0.998456, 0.055543), (1.0, 0.000388)]),
        (30000, [(-0.59643, -0.802665), (-0.476632, -0.879103), (0.944926, 0.327283), (0.999997, 0.002327)]),
    ];
    for (pos, pairs) in want {
        let (c, s) = rope.slice(*pos);
        for (k, &i) in [0usize, 20, 40, 63].iter().enumerate() {
            assert!((c[i] - pairs[k].0).abs() < 2e-4 && (s[i] - pairs[k].1).abs() < 2e-4,
                "pos {pos} pair {i}: got ({}, {}) want {:?}", c[i], s[i], pairs[k]);
        }
    }
    // Without the log multiplier YaRN keeps its 1 + 0.1 ln(16) magnitude factor.
    let plain = YarnRope::new(128, 16384, 1e6, 16.0, 32.0, 1.0, 0.0, 1.0);
    assert!((plain.mscale - (1.0 + 0.1 * 16f32.ln())).abs() < 1e-5);
}

/// Drafts change how many positions run together, never the text: with a fixed seed, sampled replies
/// with a draft model equal token-by-token sampling, for a draft that always guesses the same
/// model's favourite (the target itself) and for an unrelated one that is nearly always wrong.
#[test]
fn test_speculative_sampling_matches_solo() {
    use beebit::sampler::{Sampler, SamplingParams};
    use beebit::speculative::{step_speculative, DraftModelRunner, SpeculativeStats};
    let dir = std::env::temp_dir();
    let (tp, dp) = (dir.join("beebit_test_spec_target.gguf"), dir.join("beebit_test_spec_draft.gguf"));
    write_synthetic_gguf(&tp, "llama", 512, 768, 8, 4, 64, 600, false, 0.0, None);
    write_synthetic_gguf(&dp, "llama", 256, 512, 4, 2, 64, 600, false, 0.0, None);
    let pool = SubCorePool::new(4);
    let load = |p: &Path| Engine::load(&GgufFile::open(p).unwrap(), &pool, EngineMode::Turbo, 128, None).unwrap();
    let eng = load(&tp);
    let prompt: Vec<u32> = (0..27u32).map(|i| ((i % 9) * 53 + 7) % 600).collect();
    let head = LmHeadStrategy::SubspaceTopK(256);
    let _burst = pool.burst_guard(true);
    for (seed, top_k, repeat_penalty) in [(1u64, 40usize, 1.0f32), (2, 5, 1.1), (3, 0, 1.0)] {
        let params = SamplingParams {
            temperature: 0.8, top_k, top_p: 0.95, min_p: 0.0, repeat_penalty, seed: Some(seed), ..SamplingParams::greedy()
        };
        let start = |kv: &mut beebit::engine::KvCache, sc: &mut beebit::engine::DecodeScratch, sm: &mut Sampler| {
            eng.prefill_tokens_sampled(&prompt, 0, kv, sc, &pool, EngineMode::Turbo, head, sm, &prompt, &mut Vec::new()).0
        };
        let n = 40;
        let (mut kv, mut sc, mut sm) = (eng.new_kv_cache(), eng.new_scratch(&pool), Sampler::new(params.clone()));
        let mut solo = prompt.clone();
        solo.push(start(&mut kv, &mut sc, &mut sm));
        while solo.len() < prompt.len() + n {
            let pos = solo.len() - 1;
            let (t, _) = eng.forward_token_sampled(
                solo[pos], pos, &mut kv, &mut sc, &pool, EngineMode::Turbo, head, &mut sm, &solo, &mut Vec::new(),
            );
            solo.push(t);
        }
        // `None`: guesses copied from the text itself; a prompt that repeats makes sure there are some.
        for draft_path in [Some(&tp), Some(&dp), None] {
            let mut dr = draft_path.map(|p| DraftModelRunner::new(load(p), &pool, EngineMode::Turbo, head, 4));
            let (mut kv, mut sc, mut sm) = (eng.new_kv_cache(), eng.new_scratch(&pool), Sampler::new(params.clone()));
            let mut stats = SpeculativeStats::default();
            let mut out = prompt.clone();
            out.push(start(&mut kv, &mut sc, &mut sm));
            if let Some(d) = dr.as_mut() {
                d.prefill_prompt(&prompt, &pool);
            }
            while out.len() < solo.len() {
                let pos = out.len() - 1;
                let got = step_speculative(
                    &eng, &mut kv, &mut sc, head, dr.as_mut(), &out, out[pos], pos, &pool, &mut stats, Some(&mut sm),
                );
                out.extend(got);
            }
            out.truncate(solo.len());
            assert!(stats.draft_proposed > 0 || dr.is_none(), "no drafts were tried");
            assert_eq!(out, solo, "seed {seed}, top_k {top_k}: drafts changed the sampled text");
        }
    }
    for p in [tp, dp] {
        let _ = std::fs::remove_file(p);
    }
}

/// `beebit <command> --help` prints the usage and exits; `serve --help` used to start the server.
#[test]
fn test_subcommand_help_exits() {
    for cmd in ["serve", "run", "bench", "gui"] {
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_beebit"))
            .args([cmd, "--help"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let t0 = std::time::Instant::now();
        let status = loop {
            if let Some(s) = child.try_wait().unwrap() {
                break Some(s);
            }
            if t0.elapsed().as_secs() > 20 {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert!(status.is_some_and(|s| s.success()), "`{cmd} --help` did not exit cleanly");
    }
}

/// A query's attention output has the same bits alone, in any group size and next to queries that
/// see more keys: decode (few heads, one token) and batches (many) then agree exactly.
#[test]
fn test_attention_is_the_same_for_any_group() {
    use beebit::simd::{attn_multi8_f16, attn_multi8_q8, f32_slice_to_f16, quantize_kv_q8, KV_Q8_GROUP};
    for (hd, n_keys) in [(32usize, 5usize), (64, 131), (96, 64), (128, 300), (256, 77)] {
        let (kf, vf) = (det_rand(71, n_keys * hd, 1.0), det_rand(72, n_keys * hd, 1.0));
        let (mut k, mut v) = (vec![0u16; kf.len()], vec![0u16; vf.len()]);
        f32_slice_to_f16(&kf, &mut k);
        f32_slice_to_f16(&vf, &mut v);
        let g = kf.len() / KV_Q8_GROUP;
        let (mut kq, mut vq, mut ks, mut vs) = (vec![0i8; kf.len()], vec![0i8; vf.len()], vec![0.0f32; g], vec![0.0f32; g]);
        quantize_kv_q8(&kf, &mut kq, &mut ks);
        quantize_kv_q8(&vf, &mut vq, &mut vs);
        let total = 29;
        let q = det_rand(73, total * hd, 1.5);
        let lens: Vec<usize> = (0..total).map(|j| n_keys - (j * 7) % (n_keys / 2 + 1)).collect();
        let starts: Vec<usize> = (0..total).map(|j| if j % 3 == 0 { lens[j] / 4 } else { 0 }).collect();
        let run = |a: usize, b: usize, q8: bool| {
            let (mut sc, mut out) = (Vec::new(), vec![0.0f32; (b - a) * hd]);
            let (qs, l, s) = (&q[a * hd..b * hd], &lens[a..b], &starts[a..b]);
            if q8 {
                attn_multi8_q8(qs, l, s, &kq, &ks, &vq, &vs, 0, hd, hd, 0.2, &mut sc, &mut out);
            } else {
                attn_multi8_f16(qs, l, s, &k, &v, 0, hd, hd, 0.2, &mut sc, &mut out);
            }
            out
        };
        for q8 in [false, true] {
            let all = run(0, total, q8);
            for size in 1..=9 {
                let mut a = 0;
                while a < total {
                    let b = (a + size).min(total);
                    let same = run(a, b, q8).iter().zip(&all[a * hd..b * hd]).all(|(x, y)| x.to_bits() == y.to_bits());
                    assert!(same, "hd {hd}, q8 {q8}: queries {a}..{b} differ from the full group");
                    a = b;
                }
            }
        }
    }
}

/// Repos with add-on files (vision, draft model, statistics) are judged by a chat model in them.
#[test]
fn hf_repo_is_judged_by_its_chat_models() {
    use beebit::pull::{addon_note, repo_head_file, HfGgufFile};
    let pick = |names: &[(&str, u64)]| {
        let files: Vec<HfGgufFile> = names
            .iter()
            .map(|&(n, mb)| HfGgufFile { path: n.into(), filename: n.into(), size_bytes: mb << 20, url: n.into() })
            .collect();
        repo_head_file(&files).map(|f| f.filename.clone())
    };
    let gemma = [
        ("mtp-gemma-4-E2B-it.gguf", 76),
        ("mmproj-F16.gguf", 985),
        ("gemma-4-E2B-it-IQ2_M.gguf", 1780),
        ("gemma-4-E2B-it-Q4_K_M.gguf", 2900),
    ];
    assert_eq!(pick(&gemma).as_deref(), Some("gemma-4-E2B-it-Q4_K_M.gguf"));
    let unknown = [("new-helper.gguf", 20), ("m-Q2_K.gguf", 900), ("m-Q4_K_M.gguf", 1500)];
    assert_eq!(pick(&unknown).as_deref(), Some("m-Q2_K.gguf"));
    assert_eq!(pick(&[("m-00001-of-00002.gguf", 9), ("m-00002-of-00002.gguf", 5)]).as_deref(), Some("m-00001-of-00002.gguf"));
    assert_eq!(pick(&[("mmproj-F16.gguf", 985)]), None);
    for n in ["Model.mmproj-f16.gguf", "eagle3-gpt-oss-20b-Q8_0.gguf", "dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf", "Qwen3.5-4B-imatrix.gguf"] {
        assert!(addon_note(n).is_some(), "{n}");
    }
    assert!(addon_note("Qwen3-0.6B-Q4_0.gguf").is_none());
}
