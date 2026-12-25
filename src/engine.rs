//! Pure-Rust transformer inference engine (`Engine`), the one engine for every supported family:
//! Qwen2/2.5/3, DeepSeek-R1-Distill, Llama-3, BitNet b1.58 (`I2_S`), and mixture-of-experts
//! Qwen3-MoE / Qwen2-MoE (FFN in `crate::moe`). Family differences are small switches here;
//! a family that computes something different gets its own module, like `moe`.
//!
//! Architecture overview:
//! 1. Fused `[W_Q; W_K; W_V]` projection, optional QKV bias / QK-RMSNorm, NeoX/Norm RoPE, F16 KV-cache.
//! 2. Multi-head GQA attention with AVX2+F16C and portable scalar fallback.
//! 3. Dense 4x256 tiled matmuls (`Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `Q8_0`, `I2_S`).
//! 4. Double-buffered `MiniChunkRing` streaming (`--ram-budget-mb`) backed by `.beestream`.
//! 5. Dynamic-energy `FastLmHead` candidate filter + greedy n-gram speculative batch verification.

use crate::fast_head::{FastLmHead, LmHeadStrategy};
use crate::gguf::{f16_to_f32, f32_to_f16, GgufFile, MetadataValue};
use crate::gpu::{GpuEngine, GpuLayersMode};
use crate::memory::{ChunkDescriptor, MiniChunkRing};
use crate::moe::{ExpertStore, MoeFfn, MoeParams, MoeScratch};
use crate::simd::{
    attn_multi8_f16, attn_multi8_q8, ATTN_MAX_SETS,
    f32_slice_to_f16, gemv_raw_q4_bytes, quantize_kv_q8, KV_Q8_GROUP,
    quantize_f32_to_q8_0, quantize_f32_to_q8k, relu2_mul_inplace_f32, rmsnorm, rmsnorm_inplace,
    rope_neox_inplace, rope_norm_inplace, silu, silu_mul_inplace_f32, transpose_q8k_subblocks,
    Q8KBlock, Q8_0SuperBlock, RowMatrixQ8, Tile4x256Q4, TiledMatrix,
};
use crate::threadpool::SubCorePool;
use crate::tmac::{ActI8, ColumnMajorI2S, RowMatrixI2S, I2S_DOWN_RANGE};
use std::cell::UnsafeCell;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

const BEESTREAM_MAGIC: &[u8; 8] = b"BEESTRM2";
const BEESTREAM_VERSION: u32 = 3;
const BEESTREAM_HEADER_BYTES: usize = 64;

thread_local! {
    /// Per-thread score scratch for attention (`8 * seq_len` floats per set of 8 queries).
    static ATTN_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread reusable GEMM output scratch (eliminates concurrent heap malloc/free during prefill & verify!).
    static BATCH_OUT_TMP: std::cell::RefCell<Vec<[f32; 4]>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread reusable head buffers for batched QKV (`b` heads of up to `MAX_HEAD_DIM` floats).
    static BATCH_HEAD_BUFS: std::cell::RefCell<Vec<[f32; MAX_HEAD_DIM]>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread query and output blocks of batched prefill attention.
    static ATTN_QO: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread scratch for the Gemma 4 per-layer embedding step.
    static BATCH_PLE_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Per-thread reusable norm/quant scratch for parallel batch activation prep.
    static BATCH_NORM_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static BATCH_Q8K_TMP: std::cell::RefCell<Vec<Q8KBlock>> = const { std::cell::RefCell::new(Vec::new()) };
    static BATCH_Q8_0_TMP: std::cell::RefCell<Vec<Q8_0SuperBlock>> = const { std::cell::RefCell::new(Vec::new()) };
}


#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EngineMode {
    /// Dense layers with native Q6_K/Q8_0/Q4_0/Q4_1/Q4_K tiles and full-vocab LM head.
    Exact,
    /// Native tiles (no lossy Q6_K->Q4 requantization) + fast LM-head candidate search.
    Turbo,
    /// Opt-in lossy Q4 requantization of Q6_K/Q8_0 layers (+1.5% PPL on Llama-3.2 Q4_K_M).
    TurboQ4,
    /// Native tiles + greedy n-gram speculative batch verification.
    ///
    /// (The former `TurboQ3` / FFN-sparsity modes were removed: on Qwen3-0.6B they raised
    /// perplexity by 39-133% for at most ~19% decode speed.)
    Speculative,
}

impl ModelConfig {
    /// Extracts and validates transformer dimensions and hyperparameters from GGUF metadata
    /// without reading tensor payloads into memory.
    pub fn from_gguf(gguf: &GgufFile, max_seq_len: usize) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen3")
            .to_string();

        let get_meta = |suffix: &str| {
            let key = format!("{arch}.{suffix}");
            gguf.metadata.get(&key).or_else(|| {
                if arch.starts_with("bitnet") {
                    gguf
                        .metadata
                        .get(&format!("bitnet.{suffix}"))
                        .or_else(|| {
                            let k = format!("bitnet-b1.58.{suffix}");
                            gguf.metadata.get(&k)
                        })
                        .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                } else {
                    None
                }
            })
        };
        let get_usize = |suffix: &str| -> io::Result<usize> {
            // Per-layer arrays (Gemma 4) give their largest value here.
            get_meta(suffix)
                .and_then(|v| match v {
                    MetadataValue::ArrayI32(a) => a.iter().map(|&x| x.max(0) as usize).max(),
                    MetadataValue::ArrayU32(a) => a.iter().map(|&x| x as usize).max(),
                    _ => v.as_usize(),
                })
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Missing key {arch}.{suffix}"),
                    )
                })
        };

        let hidden_size = get_usize("embedding_length")?;
        // MoE GGUFs may only state the per-expert width.
        let intermediate_size = get_usize("feed_forward_length")
            .or_else(|_| get_usize("expert_feed_forward_length"))?;
        // `block_count` includes the draft (MTP) layers some files carry after the model's own; they are not run.
        let num_layers = get_usize("block_count")?.saturating_sub(get_usize("nextn_predict_layers").unwrap_or(0));
        let num_heads = get_usize("attention.head_count")?;
        if hidden_size == 0
            || intermediate_size == 0
            || num_layers == 0
            || num_heads == 0
            || hidden_size % 32 != 0
            || intermediate_size % 32 != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid model dimensions (d={hidden_size}, m={intermediate_size}, layers={num_layers}, heads={num_heads}; d and m must be positive multiples of 32)"
                ),
            ));
        }
        let num_kv_heads = get_usize("attention.head_count_kv").unwrap_or(num_heads);
        if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid GQA head configuration: num_heads={num_heads}, num_kv_heads={num_kv_heads}"),
            ));
        }
        let head_dim = get_meta("attention.key_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size / num_heads);
        let is_gemma4 = arch == "gemma4";
        // Gemma 4: sliding-window layers have their own head size; the last `shared_kv_layers`
        // layers reuse the K/V of the last earlier layer of the same kind.
        let swa_layers: Vec<bool> = match get_meta("attention.sliding_window_pattern") {
            Some(MetadataValue::ArrayBool(p)) if is_gemma4 && p.len() == num_layers => p.clone(),
            _ => Vec::new(),
        };
        let head_dim_swa = get_meta("attention.key_length_swa").and_then(|v| v.as_usize()).unwrap_or(head_dim);
        let n_shared = if is_gemma4 {
            get_meta("attention.shared_kv_layers").and_then(|v| v.as_usize()).unwrap_or(0)
        } else {
            0
        };
        // Qwen3.5: every `full_attention_interval`-th layer attends; the others are Gated DeltaNet.
        let is_qwen35 = arch == "qwen35" || arch == "qwen35moe";
        let gdn = if is_qwen35 {
            let g = |k: &str| get_meta(k).and_then(|v| v.as_usize()).unwrap_or(0);
            let dims = crate::gdn::GdnDims {
                conv_k: g("ssm.conv_kernel"),
                d: g("ssm.state_size"),
                n_k: g("ssm.group_count"),
                n_v: g("ssm.time_step_rank"),
            };
            if dims.conv_k == 0
                || dims.d == 0
                || dims.d % 4 != 0
                || dims.n_k == 0
                || dims.n_v % dims.n_k != 0
                || g("ssm.inner_size") != dims.value_dim()
            {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unsupported Gated DeltaNet shape {dims:?}")));
            }
            Some(dims)
        } else {
            None
        };
        let full_attn_interval = get_meta("full_attention_interval").and_then(|v| v.as_usize()).unwrap_or(4).max(1);
        let kv_from = num_layers.saturating_sub(n_shared);
        if n_shared > 0 && kv_from < 2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "too many shared KV layers"));
        }
        let per_layer = |suffix: &str, l: usize, dflt: usize| get_meta(suffix).and_then(|v| v.usize_at(l)).unwrap_or(dflt);
        let mut layer_dims: Vec<LayerDims> = (0..num_layers)
            .map(|l| {
                let swa = swa_layers.get(l).copied().unwrap_or(false);
                LayerDims {
                    num_heads: per_layer("attention.head_count", l, num_heads),
                    num_kv_heads: per_layer("attention.head_count_kv", l, num_kv_heads),
                    head_dim: if swa { head_dim_swa } else { head_dim },
                    ffn: per_layer("feed_forward_length", l, intermediate_size),
                    kv_src: if l >= kv_from { kv_from - if swa { 2 } else { 1 } } else { l },
                    recurrent: gdn.is_some() && (l + 1) % full_attn_interval != 0,
                }
            })
            .collect();
        for ld in layer_dims.iter_mut().filter(|ld| ld.recurrent) {
            ld.num_heads = 0;
            ld.num_kv_heads = 0;
        }
        for (l, ld) in layer_dims.iter().enumerate() {
            if ld.recurrent {
                if ld.ffn == 0 || ld.ffn % 32 != 0 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unsupported layer {l}: ffn={}", ld.ffn)));
                }
                continue;
            }
            let hd = ld.head_dim;
            if hd == 0
                || hd > MAX_HEAD_DIM
                || hd % 4 != 0
                || ld.num_kv_heads == 0
                || ld.num_heads % ld.num_kv_heads != 0
                || ld.q_dim() % 32 != 0
                || ld.ffn % 32 != 0
                || layer_dims[ld.kv_src].head_dim != hd
                || layer_dims[ld.kv_src].num_kv_heads != ld.num_kv_heads
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Unsupported layer {l}: heads={}/{}, head_dim={hd}, ffn={} (head_dim must be a multiple of 4 up to {MAX_HEAD_DIM}, q_dim and ffn multiples of 32)",
                        ld.num_heads, ld.num_kv_heads, ld.ffn
                    ),
                ));
            }
        }
        let head_dim = layer_dims.iter().map(|ld| ld.head_dim).max().unwrap_or(head_dim);
        if max_seq_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "max_seq_len must be > 0",
            ));
        }

        let rms_eps = get_meta("attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(if arch.starts_with("bitnet") { 1e-5 } else { 1e-6 });
        let rope_theta = get_meta("rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(if arch.starts_with("bitnet") { 500_000.0 } else { 1_000_000.0 });
        let is_relu2 = arch.starts_with("bitnet");
        // Gemma 3: GELU gate, embedding times sqrt(d), 5 of every 6 layers use a sliding window
        // with their own RoPE base (10000); the global layers may use linear RoPE scaling.
        let is_gemma3 = arch == "gemma3" || is_gemma4;
        let swa_window = if is_gemma3 {
            get_meta("attention.sliding_window").and_then(|v| v.as_usize()).unwrap_or(0)
        } else {
            0
        };
        let rope_linear_scale = match get_meta("rope.scaling.type").and_then(|v| v.as_str()) {
            Some("linear") => get_meta("rope.scaling.factor").and_then(|v| v.as_f32()).unwrap_or(1.0),
            _ => 1.0,
        };
        // llama.cpp: Gemma 3 27B scales queries by 1/sqrt(d / heads), the others by 1/sqrt(head_dim).
        let attn_scale = if is_gemma4 {
            1.0 // Gemma 4 normalizes Q and K instead.
        } else if is_gemma3 && num_layers == 62 {
            1.0 / ((hidden_size / num_heads) as f32).sqrt()
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let train_ctx = get_meta("context_length").and_then(|v| v.as_usize()).unwrap_or(0);
        // Partial RoPE (Phi-4-mini rotates 96 of 128 dims) and LongRoPE's cos/sin scale.
        let rope_n_rot = get_meta("rope.dimension_count")
            .and_then(|v| v.as_usize())
            .filter(|&r| r > 0 && r <= head_dim && r % 2 == 0)
            .unwrap_or(head_dim);
        let rope_n_rot_swa = get_meta("rope.dimension_count_swa")
            .and_then(|v| v.as_usize())
            .filter(|&r| r > 0 && r <= head_dim_swa && r % 2 == 0)
            .unwrap_or(head_dim_swa);
        let mut rope_mscale = get_meta("rope.scaling.attn_factor").and_then(|v| v.as_f32()).unwrap_or(1.0);
        let mut rope_orig_ctx = get_meta("rope.scaling.original_context_length").and_then(|v| v.as_usize()).unwrap_or(0);
        // YaRN (Ministral 3, long-context Qwen3 files): llama.cpp applies it at every context length.
        let rope_yarn = match (get_meta("rope.scaling.type").and_then(|v| v.as_str()), rope_orig_ctx) {
            (Some("yarn"), orig) if orig > 0 => {
                let factor = get_meta("rope.scaling.factor").and_then(|v| v.as_f32()).unwrap_or(1.0);
                let beta_fast = get_meta("rope.scaling.yarn_beta_fast").and_then(|v| v.as_f32()).unwrap_or(32.0);
                let beta_slow = get_meta("rope.scaling.yarn_beta_slow").and_then(|v| v.as_f32()).unwrap_or(1.0);
                let log_mul = get_meta("rope.scaling.yarn_log_multiplier").and_then(|v| v.as_f32()).unwrap_or(0.0);
                let yarn = YarnRope::new(rope_n_rot, orig, rope_theta, factor, beta_fast, beta_slow, log_mul, rope_mscale);
                rope_mscale = yarn.mscale;
                Some(yarn)
            }
            _ => None,
        };
        if rope_yarn.is_some() {
            rope_orig_ctx = 0; // not LongRoPE
        }
        // Llama 4 style query temperature (Ministral 3): `1 + s * ln(1 + floor(pos / n))`, 1.0 below n.
        let attn_temp_scale = get_meta("attention.temperature_scale").and_then(|v| v.as_f32()).unwrap_or(0.0);
        let attn_temp_floor = if attn_temp_scale != 0.0 {
            get_meta("rope.scaling.original_context_length").and_then(|v| v.as_usize()).unwrap_or(0)
        } else {
            0
        };
        // Phi-3 style: one window for every layer, only when it is shorter than the trained context.
        let phi3_window = if arch == "phi3" {
            get_meta("attention.sliding_window")
                .and_then(|v| v.as_usize())
                .filter(|&w| w > 0 && w < train_ctx)
                .unwrap_or(0)
        } else {
            0
        };
        let num_kv_heads = layer_dims.iter().map(|ld| ld.num_kv_heads).max().unwrap_or(num_kv_heads);
        let q_dim = layer_dims.iter().map(LayerDims::q_dim).max().unwrap_or(num_heads * head_dim);
        let kv_dim = layer_dims.iter().map(LayerDims::kv_dim).max().unwrap_or(num_kv_heads * head_dim);
        let final_softcap = get_meta("final_logit_softcapping").and_then(|v| v.as_f32()).unwrap_or(0.0);
        let ple_dim = if is_gemma4 {
            get_meta("embedding_length_per_layer_input").and_then(|v| v.as_usize()).unwrap_or(0)
        } else {
            0
        };

        let rope_theta_swa = if is_gemma4 {
            get_meta("rope.freq_base_swa").and_then(|v| v.as_f32()).unwrap_or(10_000.0)
        } else if is_gemma3 {
            10_000.0
        } else {
            rope_theta
        };
        let emb_info = gguf.tensors.get("token_embd.weight").ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "Missing token_embd.weight")
        })?;
        let vocab_size = emb_info.rows();
        if vocab_size == 0 || emb_info.cols() != hidden_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "token_embd.weight shape mismatch: got [{} x {}], expected [vocab x {}]",
                    vocab_size,
                    emb_info.cols(),
                    hidden_size
                ),
            ));
        }

        Ok(ModelConfig {
            arch,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            vocab_size,
            rms_eps,
            rope_theta,
            max_seq_len,
            train_ctx,
            kv_q8: false,
            is_relu2,
            gelu: is_gemma3,
            embed_scale: if is_gemma3 { (hidden_size as f32).sqrt() } else { 1.0 },
            attn_scale,
            swa_window: if phi3_window > 0 { phi3_window } else { swa_window },
            swa_period: if is_gemma4 {
                0
            } else if is_gemma3 && swa_window > 0 {
                6
            } else if phi3_window > 0 {
                usize::MAX
            } else {
                0
            },
            rope_theta_swa,
            rope_linear_scale,
            rope_n_rot,
            rope_mscale,
            rope_orig_ctx,
            rope_yarn,
            attn_temp_scale: if attn_temp_floor > 0 { attn_temp_scale } else { 0.0 },
            attn_temp_floor,
            layer_dims,
            swa_layers,
            rope_n_rot_swa,
            v_norm: is_gemma4,
            final_softcap,
            ple_dim,
            gdn,
            attn_out_gate: is_qwen35,
        })
    }
}

/// YaRN RoPE scaling as ggml computes it (`rope_yarn`, `ggml_rope_yarn_corr_dims`, and the
/// attention factor from `llama_model::get_yarn_attn_factor`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnRope {
    /// `1 / factor`.
    pub freq_scale: f32,
    /// Ramp ends in rotation-pair units (`corr_dims`).
    pub low: f32,
    pub high: f32,
    /// Final factor on cos/sin.
    pub mscale: f32,
}

impl YarnRope {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_rot: usize,
        orig_ctx: usize,
        base: f32,
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        log_mul: f32,
        rope_attn_factor: f32,
    ) -> Self {
        let freq_scale = 1.0f32 / factor;
        let corr_dim = |beta: f32| {
            n_rot as f32 * (orig_ctx as f32 / (beta * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
        };
        let low = corr_dim(beta_fast).floor().max(0.0);
        let high = corr_dim(beta_slow).ceil().min(n_rot as f32 - 1.0);
        let get_mscale = |scale: f32, m: f32| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
        let f = 1.0f32 / freq_scale;
        let mut attn = if log_mul != 0.0 { get_mscale(f, 1.0) / get_mscale(f, log_mul) } else { get_mscale(f, 1.0) };
        // llama.cpp cancels the factor ggml applies again inside the rope.
        attn *= 1.0 / (1.0 + 0.1 * f.ln());
        attn *= rope_attn_factor;
        let mscale = attn * (1.0 + 0.1 * (1.0f32 / freq_scale).ln());
        Self { freq_scale, low, high, mscale }
    }

    /// Angle of rotation pair `i` for the unscaled angle `theta_extrap`.
    #[inline]
    pub fn angle(&self, theta_extrap: f32, i: usize) -> f32 {
        let theta_interp = self.freq_scale * theta_extrap;
        let y = (i as f32 - self.low) / (self.high - self.low).max(0.001);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        theta_interp * (1.0 - ramp) + theta_extrap * ramp
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Working context in tokens (what the KV cache holds).
    pub max_seq_len: usize,
    /// Longest context the model was trained for (`<arch>.context_length`), 0 if unknown.
    pub train_ctx: usize,
    /// KV cache stored as int8 + per-32 scales instead of f16.
    pub kv_q8: bool,
    pub is_relu2: bool,
    /// GELU (tanh form) gate instead of SiLU (Gemma).
    pub gelu: bool,
    /// Multiplier on the token embedding (Gemma: `sqrt(hidden_size)`), 1.0 otherwise.
    pub embed_scale: f32,
    /// Attention score scale (`1/sqrt(head_dim)` unless the model says otherwise).
    pub attn_scale: f32,
    /// Sliding-window attention: window in tokens, 0 = none.
    pub swa_window: usize,
    /// Every `swa_period`-th layer attends globally, the others use the window (0 = none,
    /// `usize::MAX` = every layer uses the window).
    pub swa_period: usize,
    /// RoPE base of the sliding-window layers.
    pub rope_theta_swa: f32,
    /// Linear RoPE scaling of the global layers (1.0 = none).
    pub rope_linear_scale: f32,
    /// Dimensions RoPE rotates at the start of each head (`head_dim` = all).
    pub rope_n_rot: usize,
    /// Factor on RoPE cos/sin (LongRoPE attention factor; 1.0 = none).
    pub rope_mscale: f32,
    /// LongRoPE: contexts above this use the long frequency factors (0 = no LongRoPE).
    pub rope_orig_ctx: usize,
    /// YaRN RoPE scaling (`rope_mscale` then holds its cos/sin factor).
    pub rope_yarn: Option<YarnRope>,
    /// Query temperature `1 + s * ln(1 + floor(pos / attn_temp_floor))` (0.0 = none).
    pub attn_temp_scale: f32,
    pub attn_temp_floor: usize,
    /// Head counts, head size, FFN width and K/V source of every layer (the fields above hold
    /// the largest values, which size the scratch buffers).
    pub layer_dims: Vec<LayerDims>,
    /// Gemma 4: which layers use the sliding window (empty = `swa_period` decides).
    pub swa_layers: Vec<bool>,
    /// Dimensions RoPE rotates in the sliding-window layers.
    pub rope_n_rot_swa: usize,
    /// RMS-normalize V heads without a weight (Gemma 4).
    pub v_norm: bool,
    /// `c * tanh(logit / c)` on the output logits (0.0 = none).
    pub final_softcap: f32,
    /// Gemma 4 per-layer token embeddings: width per layer (0 = none).
    pub ple_dim: usize,
    /// Qwen3.5 Gated DeltaNet shapes (recurrent layers are marked in `layer_dims`).
    pub gdn: Option<crate::gdn::GdnDims>,
    /// Qwen3.5: `attn_q` also yields a per-head output gate, `out *= sigmoid(gate)`.
    pub attn_out_gate: bool,
}

/// Largest attention head size the kernels and stack buffers take.
pub const MAX_HEAD_DIM: usize = 512;

/// Shape of one transformer layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerDims {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// FFN width.
    pub ffn: usize,
    /// Layer whose K/V cache this layer attends to (itself unless it reuses an earlier one).
    pub kv_src: usize,
    /// Gated DeltaNet layer (Qwen3.5): no attention and no K/V, a recurrent state instead.
    pub recurrent: bool,
}

impl LayerDims {
    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }
    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    /// Same shape in every layer, each with its own K/V (all families but Gemma 4).
    pub fn uniform(num_layers: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize, ffn: usize) -> Vec<Self> {
        (0..num_layers).map(|l| Self { num_heads, num_kv_heads, head_dim, ffn, kv_src: l, recurrent: false }).collect()
    }
}

impl ModelConfig {
    /// Factor on the roped query at `pos` (llama.cpp `llm_graph_input_attn_temp`), 1.0 if none.
    #[inline]
    pub fn q_temperature(&self, pos: usize) -> f32 {
        if self.attn_temp_floor == 0 {
            return 1.0;
        }
        let steps = (pos as f32 / self.attn_temp_floor as f32).floor() as f64;
        ((steps + 1.0).ln() * self.attn_temp_scale as f64 + 1.0) as f32
    }

    /// True when layer `l` attends only to the last `swa_window` tokens.
    #[inline]
    pub fn is_swa_layer(&self, l: usize) -> bool {
        if !self.swa_layers.is_empty() {
            return self.swa_layers[l];
        }
        self.swa_period > 0 && (l + 1) % self.swa_period != 0
    }

    /// First key position the query at `pos` sees in layer `l` (llama.cpp's standard window:
    /// keys with `pos - key < swa_window`).
    #[inline]
    pub fn attn_window_start(&self, l: usize, pos: usize) -> usize {
        if self.is_swa_layer(l) {
            (pos + 1).saturating_sub(self.swa_window)
        } else {
            0
        }
    }

    /// Model features only the CPU path implements (no GPU offload or layer streaming).
    #[inline]
    pub fn needs_cpu_layers(&self) -> bool {
        self.gelu
            || self.swa_period > 0
            || self.embed_scale != 1.0
            || self.rope_n_rot != self.head_dim
            || self.rope_mscale != 1.0
            || self.rope_yarn.is_some()
            || self.attn_temp_floor > 0
            || self.arch == "phi3"
            || self.v_norm
            || self.ple_dim > 0
            || self.final_softcap != 0.0
            || self.gdn.is_some()
            || self.attn_out_gate
    }

    /// KV-cache memory per token of context, in bytes.
    pub fn kv_bytes_per_token(&self) -> usize {
        let per_value = if self.kv_q8 { 1.0 + 4.0 / KV_Q8_GROUP as f64 } else { 2.0 };
        (self.kv_values_per_token() as f64 * per_value * 2.0) as usize
    }

    /// K (or V) values the cache keeps per token: every layer with its own K/V.
    pub fn kv_values_per_token(&self) -> usize {
        self.layer_dims.iter().enumerate().filter(|(l, ld)| ld.kv_src == *l).map(|(_, ld)| ld.kv_dim()).sum()
    }

    /// Longest context this model computes the same way at every length (0 = not known). Past its
    /// original context a LongRoPE model uses other factors.
    fn context_limit(&self) -> usize {
        [self.train_ctx, self.rope_orig_ctx].into_iter().filter(|&n| n > 0).min().unwrap_or(0)
    }

    /// Longer contexts a loaded model could change to, with the RAM that is free now.
    pub(crate) fn longer_contexts(&self) -> Vec<usize> {
        let limit = self.context_limit();
        let room = crate::memory::available_ram_bytes() as f64 * KV_MAX_SHARE_OF_FREE_RAM;
        AUTO_CONTEXTS
            .into_iter()
            .filter(|&n| n > self.max_seq_len && (limit == 0 || n <= limit) && (n * self.kv_bytes_per_token()) as f64 <= room)
            .collect()
    }

    /// Shape of layer `l`.
    #[inline]
    pub fn ld(&self, l: usize) -> &LayerDims {
        &self.layer_dims[l]
    }
}

/// KV cache storage chosen with `--kv-type` / `BEEBIT_KV_TYPE`: 0 = not set, 1 = f16, 2 = q8.
static KV_TYPE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the KV cache type for models loaded from now on (`f16` or `q8`, also `q8_0`).
pub fn set_kv_cache_type(name: &str) -> Result<(), String> {
    let v = match name.trim().to_ascii_lowercase().as_str() {
        "f16" | "fp16" => 1,
        "q8" | "q8_0" | "int8" => 2,
        other => return Err(format!("unknown KV cache type '{other}' (expected f16 or q8)")),
    };
    KV_TYPE.store(v, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// True when the q8 KV cache was requested (flag first, then `BEEBIT_KV_TYPE`).
pub fn kv_q8_requested() -> bool {
    match KV_TYPE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("BEEBIT_KV_TYPE")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "q8" | "q8_0" | "int8"))
            .unwrap_or(false),
    }
}

/// Never let the KV cache take more than this share of the RAM that is free at load time.
const KV_MAX_SHARE_OF_FREE_RAM: f64 = 0.6;

/// Clamps a requested context to what the model was trained for (without RoPE scaling the model
/// produces garbage past it) and to what fits in free RAM, saying why when it changes it.
pub fn fit_context(requested: usize, train_ctx: usize, kv_bytes_per_token: usize) -> usize {
    let mut ctx = requested;
    if train_ctx > 0 && ctx > train_ctx {
        eprintln!(
            "[BeeBit] Context {requested} is longer than this model supports ({train_ctx} tokens); using {train_ctx}."
        );
        ctx = train_ctx;
    }
    let free = crate::memory::available_ram_bytes();
    if free > 0 && kv_bytes_per_token > 0 {
        let fits = ((free as f64 * KV_MAX_SHARE_OF_FREE_RAM) / kv_bytes_per_token as f64) as usize;
        let fits = (fits / 256 * 256).max(512);
        if ctx > fits {
            let mib = |t: usize| (t * kv_bytes_per_token) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[BeeBit] Context {ctx} needs {:.0} MiB RAM but only {:.0} MiB is free; using {fits} ({:.0} MiB).",
                mib(ctx),
                free as f64 / (1024.0 * 1024.0),
                mib(fits)
            );
            ctx = fits;
        }
    }
    ctx
}

/// Context length that lets the engine choose (see [`auto_context`]); the default of the programs.
pub const AUTO_CONTEXT: usize = 0;
/// The smallest context `AUTO_CONTEXT` gives, and the default before it existed.
const MIN_AUTO_CONTEXT: usize = 2048;
/// The longer ones.
const AUTO_CONTEXTS: [usize; 4] = [4096, 8192, 16384, 32768];

/// RAM the model may use: `--ram-budget-mb`, or what is free minus a reserve. `None` = unknown.
fn ram_budget(ram_budget_mb: Option<usize>) -> Option<u64> {
    match ram_budget_mb {
        Some(mb) => Some((mb as u64) << 20),
        None => match crate::memory::available_ram_bytes() {
            0 => None,
            free => Some(free.saturating_sub((free / 10).max(1 << 30))),
        },
    }
}

/// Bytes the weights take in RAM, with the `IQ1`/`IQ2`/`IQ3` ones unpacked or as they are in the file.
fn resident_bytes(gguf: &GgufFile, unpacked: bool) -> u64 {
    gguf.tensors
        .values()
        .map(|t| {
            let tile = if unpacked { crate::simd::iq_unpacked_tile_bytes(t.ggml_type) as u64 } else { 0 };
            // The embedding / head rows become Q8_0 rows plus the 2-bit head sketch.
            let head = matches!(t.name.as_str(), "token_embd.weight" | "output.weight");
            match (head, tile) {
                (true, _) => t.n_elements() as u64 * 11 / 8,
                (_, 0) => t.byte_len as u64,
                _ => t.n_elements() as u64 / 1024 * tile,
            }
        })
        .sum()
}

/// The longest context whose KV cache fits next to the weights: `left` bytes, `kv` bytes per token,
/// at most `limit` tokens (0 = no limit). A longer one than 2048 never takes RAM the weights need, so
/// it changes neither the speed nor what is kept in RAM.
fn auto_context(left: u64, kv: u64, limit: usize) -> usize {
    let limit = if limit == 0 { usize::MAX } else { limit };
    AUTO_CONTEXTS
        .into_iter()
        .rev()
        .find(|&n| n <= limit && n as u64 * kv <= left)
        .unwrap_or(MIN_AUTO_CONTEXT.min(limit))
}

#[cfg(test)]
#[test]
fn auto_context_fits_beside_the_weights() {
    const GB: u64 = 1 << 30;
    assert_eq!(auto_context(4 * GB, 100 << 10, 0), 32768);
    assert_eq!(auto_context(GB, 100 << 10, 131072), 8192);
    // No room or not known: the old default. Never longer than the model allows.
    assert_eq!(auto_context(0, 100 << 10, 131072), 2048);
    assert_eq!(auto_context(100 * GB, 100 << 10, 4096), 4096);
    assert_eq!(auto_context(100 * GB, 100 << 10, 1024), 1024);
}

/// Whether the `IQ1`/`IQ2`/`IQ3` weights can be kept unpacked (see [`crate::simd::set_iq_unpack`]): the
/// model, its KV cache and the unpacked growth must fit the RAM budget. `BEEBIT_IQ_PACKED=1` keeps
/// the packed layout.
fn iq_unpack_fits(gguf: &GgufFile, kv_bytes: u64, ram_budget_mb: Option<usize>) -> bool {
    if std::env::var("BEEBIT_IQ_PACKED").is_ok_and(|v| v == "1") {
        return false;
    }
    // Expert streaming sizes its cache by the packed experts.
    if std::env::var("BEEBIT_MOE_STREAM").is_ok_and(|v| v == "1") || MOE_CACHE_FRACTION.with(|c| c.get()).is_some() {
        return false;
    }
    ram_budget(ram_budget_mb).is_none_or(|budget| resident_bytes(gguf, true) + kv_bytes <= budget)
}

/// The sketched LM head, or no sketch for models where it picks wrong tokens: on Phi-4-mini 37 of
/// 117 greedy tokens differed from the full head and the replies were nonsense.
fn build_fast_head(gguf: &GgufFile, arch: &str, head: &RowMatrixQ8, pool: &SubCorePool) -> FastLmHead {
    if arch == "phi3" {
        return FastLmHead::empty();
    }
    let mut h = FastLmHead::build(head, pool);
    h.always_verify = special_token_ids(gguf);
    h
}

/// Decode-time split per token with `BEEBIT_PROFILE=1`: attention part of each layer, FFN/MoE part
/// of each layer, and the whole `forward_hidden` (the rest of a token is the LM head and sampling).
pub mod profile {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    pub static ATTN_NS: AtomicU64 = AtomicU64::new(0);
    pub static FFN_NS: AtomicU64 = AtomicU64::new(0);
    pub static HIDDEN_NS: AtomicU64 = AtomicU64::new(0);
    /// Core attention time inside batched (prefill) layers.
    pub static PP_ATTN_NS: AtomicU64 = AtomicU64::new(0);
    /// Perplexity: LM head plus log-softmax of the scored tokens.
    pub static PP_HEAD_NS: AtomicU64 = AtomicU64::new(0);
    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("BEEBIT_PROFILE").is_ok_and(|v| v == "1"))
    }
    pub fn add(c: &AtomicU64, since: Option<std::time::Instant>) {
        if let Some(t) = since {
            c.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    pub fn now() -> Option<std::time::Instant> {
        on().then(std::time::Instant::now)
    }
    pub fn reset() {
        for c in [&ATTN_NS, &FFN_NS, &HIDDEN_NS, &PP_ATTN_NS, &PP_HEAD_NS] {
            c.store(0, Relaxed);
        }
    }
    /// Prefill: share of the time spent in core attention.
    pub fn report_prefill(total_s: f64) -> Option<String> {
        if !on() {
            return None;
        }
        let a = PP_ATTN_NS.load(Relaxed) as f64 / 1e9;
        let h = PP_HEAD_NS.load(Relaxed) as f64 / 1e9;
        Some(format!(
            "[BeeBit Profile] prefill: attention {a:.2} s ({:.0}%), head+nll {h:.2} s ({:.0}%) of {total_s:.2} s",
            100.0 * a / total_s,
            100.0 * h / total_s
        ))
    }
    /// Milliseconds per token of each part for `tokens` decoded tokens that took `total_s`.
    pub fn report(tokens: usize, total_s: f64) -> Option<String> {
        if !on() || tokens == 0 {
            return None;
        }
        let ms = |c: &AtomicU64| c.load(Relaxed) as f64 / 1e6 / tokens as f64;
        let total = total_s * 1e3 / tokens as f64;
        let (a, f, h) = (ms(&ATTN_NS), ms(&FFN_NS), ms(&HIDDEN_NS));
        Some(format!(
            "[BeeBit Profile] per token: attention {a:.2} ms, ffn/moe {f:.2} ms, other layer work {:.2} ms, head+sampling {:.2} ms, total {total:.2} ms",
            (h - a - f).max(0.0),
            (total - h).max(0.0)
        ))
    }
}

/// `act(g) * u` for one 4-row group in decode, with the same kernels as the batched path, so both
/// give the same bits.
#[inline(always)]
fn gated4(relu2_act: bool, gelu_act: bool, g: [f32; 4], u: [f32; 4]) -> [f32; 4] {
    let mut g = g;
    if relu2_act {
        crate::simd::relu2_mul_inplace_f32(&mut g, &u);
    } else if gelu_act {
        crate::simd::gelu_mul_inplace_f32(&mut g, &u);
    } else {
        crate::simd::silu_mul_inplace_f32(&mut g, &u);
    }
    g
}


struct LayerNorms {
    attn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    attn_sub_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_sub_norm: Option<Vec<f32>>,
    /// Gemma: RMSNorm of the attention output before the residual add.
    post_attn_norm: Option<Vec<f32>>,
    /// Gemma: RMSNorm of the FFN output before the residual add.
    post_ffn_norm: Option<Vec<f32>>,
}

struct InMemoryLayer {
    norms: LayerNorms,
    wq: TiledMatrix,
    wk: TiledMatrix,
    wv: TiledMatrix,
    wqkv_merged: Option<TiledMatrix>,
    wo: TiledMatrix,
    w_gate: TiledMatrix,
    w_up: TiledMatrix,
    w_gate_up_interleaved: Option<TiledMatrix>,
    w_down: TiledMatrix,
    /// Exact `ReLU^2` zero-skipping tables for native BitNet `I2_S` FFN (`gate <= 0.0` skips `w_up` & `w_down`).
    relu2_exact_ffn: Option<(RowMatrixI2S, ColumnMajorI2S)>,
    /// Mixture-of-experts FFN (replaces the dense FFN matrices, which are then empty).
    moe: Option<MoeFfn>,
    /// Gemma 4 per-layer embedding weights.
    ple: Option<crate::ple::PleLayer>,
    /// Gemma 4 `layer_output_scale` (1.0 = none).
    out_scale: f32,
    /// Qwen3.5 Gated DeltaNet mixer (replaces attention; the attention matrices are empty).
    gdn: Option<crate::gdn::GdnLayer>,
    /// Qwen3.5 attention output gate rows of `attn_q` (`q_dim` x hidden).
    w_qgate: Option<TiledMatrix>,
}

/// Which quantized forms of one input the matrices that read it need. Files that mix formats inside
/// a layer (Unsloth "UD") can need both: `Q8_0` blocks for one matrix, `Q8_K` for the next.
#[derive(Clone, Copy)]
struct ActKinds {
    q8_0: bool,
    q8k: bool,
}

impl ActKinds {
    /// One form for all where it fits every matrix (`prefer_q8_0` picks `Q8_0` then, also when none
    /// asks for it), otherwise each matrix gets its own.
    fn of(mats: &[&TiledMatrix], prefer_q8_0: bool) -> Self {
        let any = mats.iter().any(|m| m.uses_q8_0_act());
        if (any || prefer_q8_0) && mats.iter().all(|m| m.supports_q8_0_act()) {
            return Self { q8_0: true, q8k: false };
        }
        Self { q8_0: any, q8k: mats.iter().any(|m| !m.uses_q8_0_act()) }
    }

    /// Whether `m` reads the `Q8_0` form.
    #[inline]
    fn q8_0_for(self, m: &TiledMatrix) -> bool {
        self.q8_0 && (!self.q8k || m.uses_q8_0_act())
    }
}

impl InMemoryLayer {
    #[inline]
    fn has_any_q8_0_weights(&self) -> bool {
        self.wqkv_merged.as_ref().is_some_and(TiledMatrix::uses_q8_0_act)
            || self.wq.uses_q8_0_act()
            || self.wk.uses_q8_0_act()
            || self.wv.uses_q8_0_act()
            || self.wo.uses_q8_0_act()
            || self.w_gate_up_interleaved.as_ref().is_some_and(TiledMatrix::uses_q8_0_act)
            || self.w_gate.uses_q8_0_act()
            || self.w_up.uses_q8_0_act()
            || self.w_down.uses_q8_0_act()
    }

    #[inline]
    fn qkv_acts(&self) -> ActKinds {
        match self.wqkv_merged {
            Some(ref m) => ActKinds::of(&[m], false),
            None => ActKinds::of(&[&self.wq, &self.wk, &self.wv], false),
        }
    }

    #[inline]
    fn use_q8_0_wo(&self) -> bool {
        self.wo.uses_q8_0_act()
            || (self.has_any_q8_0_weights() && self.wo.supports_q8_0_act())
    }

    #[inline]
    fn gate_up_acts(&self) -> ActKinds {
        let prefer = self.has_any_q8_0_weights();
        match self.w_gate_up_interleaved {
            Some(ref gu) => ActKinds::of(&[gu], prefer),
            None => ActKinds::of(&[&self.w_gate, &self.w_up], prefer),
        }
    }

    #[inline]
    fn use_q8_0_down(&self) -> bool {
        self.w_down.uses_q8_0_act()
            || (self.has_any_q8_0_weights() && self.w_down.supports_q8_0_act())
    }
}

#[derive(Clone, Copy)]
struct StreamLayerOffsets {
    off_wqkv: usize,
    off_wo: usize,
    off_wgate: usize,
    off_wup: usize,
    off_wdown: usize,
}

enum LayerBackend {
    InMemory(Vec<InMemoryLayer>),
    MiniChunkStream {
        ring: Arc<MiniChunkRing>,
        norms: Vec<LayerNorms>,
        layout: StreamLayerOffsets,
    },
}

pub struct RopeTables {
    pub half_dim: usize,
    pub is_norm_rope: bool,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl RopeTables {
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        theta: f32,
        is_norm_rope: bool,
        freq_factors: Option<&[f32]>,
    ) -> Self {
        Self::with_rot(head_dim, max_seq_len, theta, is_norm_rope, freq_factors, 1.0, None)
    }

    /// Tables that rotate the first `n_rot` dims of a head and scale cos/sin by `mscale`.
    pub fn with_rot(
        n_rot: usize,
        max_seq_len: usize,
        theta: f32,
        is_norm_rope: bool,
        freq_factors: Option<&[f32]>,
        mscale: f32,
        yarn: Option<&YarnRope>,
    ) -> Self {
        let head_dim = n_rot;
        let half_dim = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq_len * half_dim];
        let mut sin = vec![0.0f32; max_seq_len * half_dim];
        let mut inv_freq = vec![0.0f32; half_dim];
        for i in 0..half_dim {
            let factor = freq_factors.and_then(|f| f.get(i).copied()).unwrap_or(1.0);
            inv_freq[i] = 1.0 / (theta.powf((2 * i) as f32 / (head_dim as f32)) * factor);
        }
        for pos in 0..max_seq_len {
            let p = pos as f32;
            let row = pos * half_dim;
            for i in 0..half_dim {
                let mut angle = p * inv_freq[i];
                if let Some(y) = yarn {
                    angle = y.angle(angle, i);
                }
                cos[row + i] = angle.cos();
                sin[row + i] = angle.sin();
            }
        }
        if mscale != 1.0 {
            for v in cos.iter_mut().chain(sin.iter_mut()) {
                *v *= mscale;
            }
        }
        Self {
            half_dim,
            is_norm_rope,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn slice(&self, pos: usize) -> (&[f32], &[f32]) {
        let off = pos * self.half_dim;
        (&self.cos[off..off + self.half_dim], &self.sin[off..off + self.half_dim])
    }

    #[inline]
    pub fn apply_inplace(&self, head: &mut [f32], pos: usize) {
        let (cos, sin) = self.slice(pos);
        let head = &mut head[..2 * self.half_dim];
        if self.is_norm_rope {
            rope_norm_inplace(head, cos, sin);
        } else {
            rope_neox_inplace(head, cos, sin);
        }
    }
}

/// Multiplies a roped query head by its temperature (no-op at 1.0).
#[inline]
fn scale_query(head: &mut [f32], t: f32) {
    if t != 1.0 {
        for v in head {
            *v *= t;
        }
    }
}

/// Attention key/value cache: `[layer][KV head][pos][head_dim]`, stored as f16 or, with
/// `--kv-type q8`, as int8 with one f32 scale per 32 values (about half the RAM). Attention reads
/// all positions of one head, so each head is one contiguous stream (interleaving the heads per
/// position made long contexts several times slower). Layers that reuse another layer's K/V
/// (Gemma 4) have no storage of their own.
pub struct KvCache {
    pub num_layers: usize,
    pub max_seq_len: usize,
    /// Largest per-layer K/V width.
    pub kv_dim: usize,
    /// Start of each layer's region (a sharing layer points at its source).
    pub layer_off: Vec<usize>,
    /// K/V width of each layer.
    pub layer_kv_dim: Vec<usize>,
    /// Head size of each layer.
    pub layer_head_dim: Vec<usize>,
    /// Whether each layer has storage of its own.
    pub layer_own: Vec<bool>,
    /// f16 storage (empty in q8 mode).
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    /// q8 storage (empty in f16 mode): values and per-32 scales.
    pub kq: Vec<i8>,
    pub vq: Vec<i8>,
    pub ks: Vec<f32>,
    pub vs: Vec<f32>,
    /// Gated DeltaNet state of every recurrent layer (empty for other models), at `rs_off[l]`.
    pub rs: Vec<f32>,
    pub rs_off: Vec<usize>,
    /// Copies of `rs` after prefixes of the current sequence, with the tokens of each prefix: the
    /// last two places saved, shortest first (before a reply, and after it).
    rs_snaps: Vec<(Vec<u32>, Vec<f32>)>,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        let mut layer_off = vec![0usize; cfg.num_layers];
        let mut total = 0usize;
        for (l, ld) in cfg.layer_dims.iter().enumerate() {
            if ld.kv_src == l {
                layer_off[l] = total;
                total += cfg.max_seq_len * ld.kv_dim();
            } else {
                layer_off[l] = layer_off[ld.kv_src];
            }
        }
        let (f16_len, q8_len) = if cfg.kv_q8 { (0, total) } else { (total, 0) };
        let mut rs_off = vec![usize::MAX; cfg.num_layers];
        let mut rs_total = 0usize;
        if let Some(g) = cfg.gdn {
            for (l, ld) in cfg.layer_dims.iter().enumerate() {
                if ld.recurrent {
                    rs_off[l] = rs_total;
                    rs_total += g.state_len();
                }
            }
        }
        Self {
            num_layers: cfg.num_layers,
            max_seq_len: cfg.max_seq_len,
            kv_dim: cfg.kv_dim,
            layer_off,
            layer_kv_dim: cfg.layer_dims.iter().map(LayerDims::kv_dim).collect(),
            layer_head_dim: cfg.layer_dims.iter().map(|ld| ld.head_dim).collect(),
            layer_own: cfg.layer_dims.iter().enumerate().map(|(l, ld)| ld.kv_src == l).collect(),
            k: vec![0u16; f16_len],
            v: vec![0u16; f16_len],
            kq: vec![0i8; q8_len],
            vq: vec![0i8; q8_len],
            ks: vec![0.0f32; q8_len / KV_Q8_GROUP],
            vs: vec![0.0f32; q8_len / KV_Q8_GROUP],
            rs: vec![0.0f32; rs_total],
            rs_off,
            rs_snaps: Vec::new(),
        }
    }

    /// Recurrent state of layer `l` (Gated DeltaNet layers only).
    #[inline]
    pub fn recurrent_state(&mut self, l: usize, len: usize) -> &mut [f32] {
        let off = self.rs_off[l];
        &mut self.rs[off..off + len]
    }

    /// Clears the recurrent state: a sequence restarts at position 0.
    #[inline]
    pub fn reset_recurrent(&mut self) {
        self.rs.fill(0.0);
        // Positions from 0 on are about to be overwritten, so the saved prefix is gone too.
        self.rs_snaps.clear();
    }

    /// Remembers the recurrent state reached after exactly `tokens`, so that a later prompt that
    /// starts with them can continue from there (the state cannot be rolled back like K/V).
    pub fn save_recurrent(&mut self, tokens: &[u32]) {
        if self.rs.is_empty() {
            return;
        }
        self.rs_snaps.retain(|(t, _)| t.len() < tokens.len() && tokens.starts_with(t));
        let (mut t, mut rs) = if self.rs_snaps.len() == 2 { self.rs_snaps.remove(0) } else { Default::default() };
        t.clear();
        t.extend_from_slice(tokens);
        rs.clear();
        rs.extend_from_slice(&self.rs);
        self.rs_snaps.push((t, rs));
    }

    /// Restores the longest saved state whose tokens `prompt` starts with, when it has at least one
    /// more. Returns how many tokens need no prefill (0 = start over). K/V of those positions is
    /// still in place: every sequence that restarts at position 0 drops the saved states, and one
    /// that restarts at an earlier save drops the later one, whose positions it overwrites.
    pub fn resume_recurrent(&mut self, prompt: &[u32]) -> usize {
        let Some(i) = self.rs_snaps.iter().rposition(|(t, _)| t.len() < prompt.len() && prompt.starts_with(t)) else {
            return 0;
        };
        self.rs_snaps.truncate(i + 1);
        let (t, rs) = &self.rs_snaps[i];
        self.rs.copy_from_slice(rs);
        t.len()
    }

    #[inline]
    pub fn is_q8(&self) -> bool {
        !self.kq.is_empty()
    }

    /// Stores one head's key (`src.len()` values at flat offset `off`).
    #[inline]
    pub fn store_k(&mut self, off: usize, src: &[f32]) {
        let n = src.len();
        if self.is_q8() {
            let g = off / KV_Q8_GROUP;
            quantize_kv_q8(src, &mut self.kq[off..off + n], &mut self.ks[g..g + n / KV_Q8_GROUP]);
        } else {
            f32_slice_to_f16(src, &mut self.k[off..off + n]);
        }
    }

    /// Stores one head's value.
    #[inline]
    pub fn store_v(&mut self, off: usize, src: &[f32]) {
        let n = src.len();
        if self.is_q8() {
            let g = off / KV_Q8_GROUP;
            quantize_kv_q8(src, &mut self.vq[off..off + n], &mut self.vs[g..g + n / KV_Q8_GROUP]);
        } else {
            f32_slice_to_f16(src, &mut self.v[off..off + n]);
        }
    }

    /// Attention outputs of queries that share one KV head: key 0 is at flat offset `off0`, the
    /// next ones follow every `hd` values. See [`attn_multi8_f16`].
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        q: &[f32],
        lens: &[usize],
        starts: &[usize],
        off0: usize,
        hd: usize,
        scale: f32,
        scores: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        if self.is_q8() {
            attn_multi8_q8(q, lens, starts, &self.kq, &self.ks, &self.vq, &self.vs, off0, hd, hd, scale, scores, out);
        } else {
            attn_multi8_f16(q, lens, starts, &self.k, &self.v, off0, hd, hd, scale, scores, out);
        }
    }

    /// Copies `n` keys and values starting at flat offset `off` out as f16 (SSD prefix cache).
    pub fn read_f16(&self, off: usize, k_out: &mut [u16], v_out: &mut [u16]) {
        let n = k_out.len();
        if self.is_q8() {
            for i in 0..n {
                let g = (off + i) / KV_Q8_GROUP;
                k_out[i] = f32_to_f16(self.kq[off + i] as f32 * self.ks[g]);
                v_out[i] = f32_to_f16(self.vq[off + i] as f32 * self.vs[g]);
            }
        } else {
            k_out.copy_from_slice(&self.k[off..off + n]);
            v_out.copy_from_slice(&self.v[off..off + n]);
        }
    }

    /// Writes `n` f16 keys and values at flat offset `off` (multiple of 32 in q8 mode).
    pub fn write_f16(&mut self, off: usize, k_in: &[u16], v_in: &[u16]) {
        let n = k_in.len();
        if self.is_q8() {
            let kf: Vec<f32> = k_in.iter().map(|&h| f16_to_f32(h)).collect();
            let vf: Vec<f32> = v_in.iter().map(|&h| f16_to_f32(h)).collect();
            self.store_k(off, &kf);
            self.store_v(off, &vf);
        } else {
            self.k[off..off + n].copy_from_slice(k_in);
            self.v[off..off + n].copy_from_slice(v_in);
        }
    }

    /// Flat offset of KV head `head` of `layer` at position `pos`; the next position follows
    /// `layer_head_dim[layer]` values later.
    #[inline]
    pub fn offset(&self, layer: usize, head: usize, pos: usize) -> usize {
        self.layer_off[layer] + (head * self.max_seq_len + pos) * self.layer_head_dim[layer]
    }

    /// Copies positions `pos..` of `layer` out as f16 rows `[pos][kv_dim]` (prefix cache, GPU).
    pub fn read_rows_f16(&self, layer: usize, pos: usize, k_out: &mut [u16], v_out: &mut [u16]) {
        let (kvd, hd) = (self.layer_kv_dim[layer], self.layer_head_dim[layer]);
        for (t, (k, v)) in k_out.chunks_exact_mut(kvd).zip(v_out.chunks_exact_mut(kvd)).enumerate() {
            for (h, (k, v)) in k.chunks_exact_mut(hd).zip(v.chunks_exact_mut(hd)).enumerate() {
                self.read_f16(self.offset(layer, h, pos + t), k, v);
            }
        }
    }

    /// Writes f16 rows `[pos][kv_dim]` into positions `pos..` of `layer`.
    pub fn write_rows_f16(&mut self, layer: usize, pos: usize, k_in: &[u16], v_in: &[u16]) {
        let (kvd, hd) = (self.layer_kv_dim[layer], self.layer_head_dim[layer]);
        for (t, (k, v)) in k_in.chunks_exact(kvd).zip(v_in.chunks_exact(kvd)).enumerate() {
            for (h, (k, v)) in k.chunks_exact(hd).zip(v.chunks_exact(hd)).enumerate() {
                self.write_f16(self.offset(layer, h, pos + t), k, v);
            }
        }
    }

    /// `(layer, kv_dim)` of every layer with its own storage, in layer order.
    pub fn own_layers(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.num_layers).filter(|&l| self.layer_own[l]).map(|l| (l, self.layer_kv_dim[l]))
    }
}

struct SyncSliceF64(UnsafeCell<Vec<f64>>);
unsafe impl Sync for SyncSliceF64 {}
impl SyncSliceF64 {
    #[inline]
    fn get(&self) -> *mut Vec<f64> {
        self.0.get()
    }
}

struct SyncSliceF32(UnsafeCell<Vec<f32>>);
unsafe impl Sync for SyncSliceF32 {}
impl SyncSliceF32 {
    #[inline]
    fn get(&self) -> *mut Vec<f32> {
        self.0.get()
    }
    #[inline]
    unsafe fn as_mut_ptr(&self) -> *mut f32 {
        (*self.0.get()).as_mut_ptr()
    }
    #[inline]
    unsafe fn as_slice(&self) -> &[f32] {
        (*self.0.get()).as_slice()
    }
}

/// Raw `f32` pointer shared with pool tasks that write disjoint ranges.
#[derive(Clone, Copy)]
struct SyncPtrF32(*mut f32);
unsafe impl Sync for SyncPtrF32 {}
impl SyncPtrF32 {
    #[inline(always)]
    fn get(&self) -> *mut f32 {
        self.0
    }
}

struct SyncSliceQ8K(UnsafeCell<Vec<Q8KBlock>>);
unsafe impl Sync for SyncSliceQ8K {}
impl SyncSliceQ8K {
    #[inline]
    unsafe fn as_mut_ptr(&self) -> *mut Q8KBlock {
        (*self.0.get()).as_mut_ptr()
    }
    #[inline]
    unsafe fn as_slice(&self) -> &[Q8KBlock] {
        (*self.0.get()).as_slice()
    }
}

struct SyncSliceQ8_0(UnsafeCell<Vec<Q8_0SuperBlock>>);
unsafe impl Sync for SyncSliceQ8_0 {}
impl SyncSliceQ8_0 {
    #[inline]
    unsafe fn as_mut_ptr(&self) -> *mut Q8_0SuperBlock {
        (*self.0.get()).as_mut_ptr()
    }
    #[inline]
    unsafe fn as_slice(&self) -> &[Q8_0SuperBlock] {
        (*self.0.get()).as_slice()
    }
}

struct SyncSliceActI8(UnsafeCell<Vec<ActI8>>);
unsafe impl Sync for SyncSliceActI8 {}
impl SyncSliceActI8 {
    #[inline]
    unsafe fn as_mut_ptr(&self) -> *mut ActI8 {
        (*self.0.get()).as_mut_ptr()
    }
    #[inline]
    unsafe fn as_slice(&self) -> &[ActI8] {
        (*self.0.get()).as_slice()
    }
}

/// Persistent zero-allocation scratch buffers reused across all prefill chunks and speculative verify steps!
struct BatchScratch {
    cap: usize,
    xs: SyncSliceF32,
    acts_d_flat: SyncSliceQ8K,
    acts_d_t_flat: SyncSliceQ8K,
    acts_q_flat: SyncSliceQ8K,
    acts_q_t_flat: SyncSliceQ8K,
    acts_m_flat: SyncSliceQ8K,
    acts_m_t_flat: SyncSliceQ8K,
    acts_d_q8_0_flat: SyncSliceQ8_0,
    acts_q_q8_0_flat: SyncSliceQ8_0,
    acts_m_q8_0_flat: SyncSliceQ8_0,
    acts_d_i8: SyncSliceActI8,
    acts_q_i8: SyncSliceActI8,
    q_batch: SyncSliceF32,
    attn_batch: SyncSliceF32,
    proj_batch: SyncSliceF32,
    ffn_batch: SyncSliceF32,
}

impl BatchScratch {
    fn empty() -> Self {
        Self {
            cap: 0,
            xs: SyncSliceF32(UnsafeCell::new(Vec::new())),
            acts_d_flat: SyncSliceQ8K(UnsafeCell::new(Vec::new())),
            acts_d_t_flat: SyncSliceQ8K(UnsafeCell::new(Vec::new())),
            acts_q_flat: SyncSliceQ8K(UnsafeCell::new(Vec::new())),
            acts_q_t_flat: SyncSliceQ8K(UnsafeCell::new(Vec::new())),
            acts_m_flat: SyncSliceQ8K(UnsafeCell::new(Vec::new())),
            acts_m_t_flat: SyncSliceQ8K(UnsafeCell::new(Vec::new())),
            acts_d_q8_0_flat: SyncSliceQ8_0(UnsafeCell::new(Vec::new())),
            acts_q_q8_0_flat: SyncSliceQ8_0(UnsafeCell::new(Vec::new())),
            acts_m_q8_0_flat: SyncSliceQ8_0(UnsafeCell::new(Vec::new())),
            acts_d_i8: SyncSliceActI8(UnsafeCell::new(Vec::new())),
            acts_q_i8: SyncSliceActI8(UnsafeCell::new(Vec::new())),
            q_batch: SyncSliceF32(UnsafeCell::new(Vec::new())),
            attn_batch: SyncSliceF32(UnsafeCell::new(Vec::new())),
            proj_batch: SyncSliceF32(UnsafeCell::new(Vec::new())),
            ffn_batch: SyncSliceF32(UnsafeCell::new(Vec::new())),
        }
    }

    fn ensure_capacity(&mut self, cfg: &ModelConfig, b: usize, need_w158a8: bool, need_q8_0: bool) {
        let d = cfg.hidden_size;
        let bpr_d = (d + 255) / 256;
        let bpr_q = (cfg.q_dim + 255) / 256;
        let bpr_m = (cfg.intermediate_size + 255) / 256;

        if self.cap >= b {
            if need_w158a8 && self.acts_d_i8.0.get_mut().len() < b {
                self.acts_d_i8
                    .0
                    .get_mut()
                    .resize_with(b, || ActI8::new(cfg.hidden_size));
                self.acts_q_i8
                    .0
                    .get_mut()
                    .resize_with(b, || ActI8::new(cfg.q_dim));
            }
            if need_q8_0 && self.acts_d_q8_0_flat.0.get_mut().len() < bpr_d * b {
                self.acts_d_q8_0_flat
                    .0
                    .get_mut()
                    .resize(bpr_d * self.cap, Q8_0SuperBlock::default());
                self.acts_q_q8_0_flat
                    .0
                    .get_mut()
                    .resize(bpr_q * self.cap, Q8_0SuperBlock::default());
                self.acts_m_q8_0_flat
                    .0
                    .get_mut()
                    .resize(bpr_m * self.cap, Q8_0SuperBlock::default());
            }
            return;
        }

        self.xs.0.get_mut().resize(b * d, 0.0);
        if need_w158a8 {
            self.acts_d_i8
                .0
                .get_mut()
                .resize_with(b, || ActI8::new(d));
            self.acts_q_i8
                .0
                .get_mut()
                .resize_with(b, || ActI8::new(cfg.q_dim));
        } else {
            self.acts_d_flat
                .0
                .get_mut()
                .resize(bpr_d * b, Q8KBlock::default());
            self.acts_d_t_flat
                .0
                .get_mut()
                .resize(bpr_d * b, Q8KBlock::default());
            self.acts_q_flat
                .0
                .get_mut()
                .resize(bpr_q * b, Q8KBlock::default());
            self.acts_q_t_flat
                .0
                .get_mut()
                .resize(bpr_q * b, Q8KBlock::default());
            self.acts_m_flat
                .0
                .get_mut()
                .resize(bpr_m * b, Q8KBlock::default());
            self.acts_m_t_flat
                .0
                .get_mut()
                .resize(bpr_m * b, Q8KBlock::default());
            if need_q8_0 {
                self.acts_d_q8_0_flat
                    .0
                    .get_mut()
                    .resize(bpr_d * b, Q8_0SuperBlock::default());
                self.acts_q_q8_0_flat
                    .0
                    .get_mut()
                    .resize(bpr_q * b, Q8_0SuperBlock::default());
                self.acts_m_q8_0_flat
                    .0
                    .get_mut()
                    .resize(bpr_m * b, Q8_0SuperBlock::default());
            }
        }
        let d_stride = if !cfg.is_relu2 && d % 1024 == 0 { d + 16 } else { d };
        let m_stride = if !cfg.is_relu2 && cfg.intermediate_size % 1024 == 0 {
            cfg.intermediate_size + 16
        } else {
            cfg.intermediate_size
        };
        self.q_batch.0.get_mut().resize(b * cfg.q_dim, 0.0);
        self.attn_batch.0.get_mut().resize(b * cfg.q_dim, 0.0);
        self.proj_batch.0.get_mut().resize(b * d_stride, 0.0);
        self.ffn_batch.0.get_mut().resize(b * m_stride, 0.0);
        self.cap = b;
    }
}

struct SyncKv<'a>(UnsafeCell<&'a mut KvCache>);
unsafe impl<'a> Sync for SyncKv<'a> {}
impl<'a> SyncKv<'a> {
    #[inline]
    fn get(&self) -> *mut &'a mut KvCache {
        self.0.get()
    }
}

pub struct DecodeScratch {
    x: Vec<f32>,
    x_norm: Vec<f32>,
    act_d: Vec<Q8KBlock>,
    act_q: Vec<Q8KBlock>,
    act_m: Vec<Q8KBlock>,
    act_d_q8_0: Vec<Q8_0SuperBlock>,
    act_q_q8_0: Vec<Q8_0SuperBlock>,
    act_m_q8_0: Vec<Q8_0SuperBlock>,
    act_d_i8: ActI8,
    act_q_i8: ActI8,
    q: SyncSliceF32,
    attn_out: SyncSliceF32,
    proj_tmp: SyncSliceF32,
    ffn_hidden: SyncSliceF32,
    thread_partials: SyncSliceF32,
    active_ffn_idx: Vec<usize>,
    active_ffn_val: Vec<f32>,
    batch: BatchScratch,
    moe: MoeScratch,
    /// Gemma 4 per-layer embedding inputs of the current token (`n_layers * ple_dim`).
    ple_inp: Vec<f32>,
    /// Scratch for one layer's per-layer embedding step.
    ple_tmp: Vec<f32>,
    /// Per-layer embedding inputs of a batch (`b * n_layers * ple_dim`).
    ple_batch: Vec<f32>,
    /// Qwen3.5: Gated DeltaNet scratch, normed batch inputs, attention output gates.
    gdn: crate::gdn::GdnScratch,
    gdn_xn: Vec<f32>,
    qgate: Vec<f32>,
    /// Measured cost of steps over several tokens; kept from reply to reply.
    pub step_cost: crate::speculative::StepCost,
}

/// RMSNorm weight of ones (Gemma 4 normalizes V heads without a weight).
static ONES: [f32; MAX_HEAD_DIM] = [1.0; MAX_HEAD_DIM];

impl DecodeScratch {
    pub fn new(cfg: &ModelConfig, _n_threads: usize) -> Self {
        let partials_len = if cfg.is_relu2 {
            cfg.intermediate_size.div_ceil(I2S_DOWN_RANGE) * cfg.hidden_size
        } else {
            0
        };
        let bpr_d = (cfg.hidden_size + 255) / 256;
        let bpr_q = (cfg.q_dim + 255) / 256;
        let bpr_m = (cfg.intermediate_size + 255) / 256;
        Self {
            x: vec![0.0f32; cfg.hidden_size],
            x_norm: vec![0.0f32; cfg.hidden_size],
            act_d: vec![Q8KBlock::default(); bpr_d],
            act_q: vec![Q8KBlock::default(); bpr_q],
            act_m: vec![Q8KBlock::default(); bpr_m],
            act_d_q8_0: vec![Q8_0SuperBlock::default(); bpr_d],
            act_q_q8_0: vec![Q8_0SuperBlock::default(); bpr_q],
            act_m_q8_0: vec![Q8_0SuperBlock::default(); bpr_m],
            act_d_i8: ActI8::new(cfg.hidden_size),
            act_q_i8: ActI8::new(cfg.q_dim),
            q: SyncSliceF32(UnsafeCell::new(vec![0.0f32; cfg.q_dim])),
            attn_out: SyncSliceF32(UnsafeCell::new(vec![0.0f32; cfg.q_dim])),
            proj_tmp: SyncSliceF32(UnsafeCell::new(vec![0.0f32; cfg.hidden_size])),
            ffn_hidden: SyncSliceF32(UnsafeCell::new(vec![0.0f32; cfg.intermediate_size])),
            thread_partials: SyncSliceF32(UnsafeCell::new(vec![0.0f32; partials_len])),
            active_ffn_idx: Vec::with_capacity(cfg.intermediate_size),
            active_ffn_val: Vec::with_capacity(cfg.intermediate_size),
            batch: BatchScratch::empty(),
            moe: MoeScratch::default(),
            ple_inp: vec![0.0f32; cfg.ple_dim * cfg.num_layers],
            ple_tmp: Vec::new(),
            ple_batch: Vec::new(),
            gdn: Default::default(),
            gdn_xn: Vec::new(),
            qgate: Vec::new(),
            step_cost: Default::default(),
        }
    }
}

/// Old name of [`Engine`].
pub type Qwen3Engine = Engine;

/// Inference engine for every supported GGUF family.
pub struct Engine {
    pub cfg: ModelConfig,
    pub token_embd_q8: RowMatrixQ8,
    pub lm_head_q8: Option<RowMatrixQ8>,
    pub output_norm: Vec<f32>,
    pub fast_head: FastLmHead,
    pub rope: RopeTables,
    /// RoPE of the sliding-window layers when their base differs (Gemma 3).
    pub rope_swa: Option<RopeTables>,
    layers: LayerBackend,
    gpu: Option<Mutex<GpuEngine>>,
    pub gpu_layers: usize,
    pub gpu_has_lm_head: bool,
    pub gpu_vram_bytes: usize,
    pub gpu_device_name: Option<String>,
    pub resident_layer_bytes: usize,
    pub streamed_layer_bytes_per_token: usize,
    /// `(experts, active per token)` for mixture-of-experts models.
    pub moe_experts: Option<(usize, usize)>,
    /// Set when routed experts are read from the GGUF on demand instead of kept in RAM.
    pub moe_store: Option<Arc<ExpertStore>>,
    /// Gemma 4 per-layer embeddings (E2B/E4B).
    ple: Option<crate::ple::PleModel>,
}

/// Control and user-defined token ids from GGUF `tokenizer.ggml.token_type` (types 3 and 4),
/// capped at 1024: chat-format tokens the fast LM head must always score exactly.
fn special_token_ids(gguf: &GgufFile) -> Vec<u32> {
    match gguf.metadata.get("tokenizer.ggml.token_type") {
        Some(crate::gguf::MetadataValue::ArrayI32(types)) => types
            .iter()
            .enumerate()
            .filter(|(_, &t)| t == 3 || t == 4)
            .map(|(id, _)| id as u32)
            .take(1024)
            .collect(),
        _ => Vec::new(),
    }
}

impl Engine {
    /// Loads the model in pure CPU mode (backwards-compatible default for tests/CPU callers).
    /// Loads a MoE model with its experts streamed through a cache of `fraction` of the expert
    /// bytes, whatever the free RAM (for tests and experiments).
    pub fn load_with_moe_cache(
        gguf: &GgufFile,
        pool: &SubCorePool,
        mode: EngineMode,
        max_seq_len: usize,
        fraction: f64,
    ) -> io::Result<Self> {
        MOE_CACHE_FRACTION.with(|c| c.set(Some(fraction)));
        let r = Self::load(gguf, pool, mode, max_seq_len, None);
        MOE_CACHE_FRACTION.with(|c| c.set(None));
        r
    }

    pub fn load(
        gguf: &GgufFile,
        pool: &SubCorePool,
        mode: EngineMode,
        max_seq_len: usize,
        ram_budget_mb: Option<usize>,
    ) -> io::Result<Self> {
        Self::load_with_gpu(
            gguf,
            pool,
            mode,
            max_seq_len,
            ram_budget_mb,
            GpuLayersMode::CpuOnly,
            None,
        )
    }

    /// Frees the weights and the GPU before another model is loaded in this one's place: with both in
    /// RAM the new one would find too little free. Must not be used for generation afterwards.
    pub(crate) fn release(&mut self) {
        self.layers = LayerBackend::InMemory(Vec::new());
        self.gpu = None;
        self.moe_store = None;
        self.lm_head_q8 = None;
        self.ple = None;
        crate::memory::return_freed_to_os();
    }

    /// Reads experts kept on disk into memory while the user is still typing (see
    /// [`ExpertStore::preload`]). The list of experts to begin with is a small file in `dir`.
    pub fn preload_experts(&self, model: &Path, dir: Option<&Path>) {
        let (Some(st), Some(dir), Some(name)) = (&self.moe_store, dir, model.file_name()) else { return };
        let _ = std::fs::create_dir_all(dir);
        let len = model.metadata().map_or(0, |m| m.len());
        st.preload(dir.join(format!("{}.{len}.experts", name.to_string_lossy())));
    }

    /// Loads the model with universal automatic GPU + CPU Hybrid offload (`--gpu-layers auto|0|N`).
    /// Works on any OpenCL GPU from 2 GB MX230 to 24 GB RTX 4090, never duplicating GPU layers in CPU RAM!
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_gpu(
        gguf: &GgufFile,
        pool: &SubCorePool,
        mode: EngineMode,
        max_seq_len: usize,
        ram_budget_mb: Option<usize>,
        gpu_mode: GpuLayersMode,
        gpu_device: Option<usize>,
    ) -> io::Result<Self> {
        let auto = max_seq_len == AUTO_CONTEXT;
        let mut cfg = ModelConfig::from_gguf(gguf, if auto { MIN_AUTO_CONTEXT } else { max_seq_len })?;
        // q8 KV needs whole 32-value groups per head; the GPU path keeps f16.
        cfg.kv_q8 = kv_q8_requested()
            && cfg.head_dim % KV_Q8_GROUP == 0
            && matches!(gpu_mode, GpuLayersMode::CpuOnly | GpuLayersMode::Auto);
        if auto {
            let kv = cfg.kv_bytes_per_token() as u64;
            let unpacked = iq_unpack_fits(gguf, kv * MIN_AUTO_CONTEXT as u64, ram_budget_mb);
            let need = resident_bytes(gguf, unpacked);
            // Repacking, scratch buffers and the prefix cache need some too.
            let left = ram_budget(ram_budget_mb).map_or(0, |b| b.saturating_sub(need + need / 20 + (512 << 20)));
            cfg.max_seq_len = auto_context(left, kv, cfg.context_limit());
        }
        cfg.max_seq_len = fit_context(cfg.max_seq_len, cfg.train_ctx, cfg.kv_bytes_per_token());
        let max_seq_len = cfg.max_seq_len;
        let kv_bytes = (max_seq_len * cfg.kv_bytes_per_token()) as u64;
        crate::simd::set_iq_unpack(iq_unpack_fits(gguf, kv_bytes, ram_budget_mb));
        let emb_info = gguf.tensors.get("token_embd.weight").ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "Missing token_embd.weight")
        })?;
        let vocab_size = cfg.vocab_size;
        let hidden_size = cfg.hidden_size;
        let num_layers = cfg.num_layers;
        let rope_theta = cfg.rope_theta;

        let mut file = File::open(&gguf.path)?;
        let emb_raw = gguf.read_tensor_bytes(&mut file, "token_embd.weight")?;
        let token_embd_q8 =
            RowMatrixQ8::from_gguf_raw(&emb_raw, emb_info.ggml_type, vocab_size, hidden_size);
        drop(emb_raw);

        let lm_head_q8 = if let Some(out_info) = gguf.tensors.get("output.weight") {
            let out_raw = gguf.read_tensor_bytes(&mut file, "output.weight")?;
            Some(RowMatrixQ8::from_gguf_raw(
                &out_raw,
                out_info.ggml_type,
                vocab_size,
                hidden_size,
            ))
        } else {
            None
        };

        let output_norm = gguf.read_tensor_f32(&mut file, "output_norm.weight")?;
        if output_norm.len() != hidden_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "output_norm.weight length {} != hidden_size {}",
                    output_norm.len(),
                    hidden_size
                ),
            ));
        }
        // LongRoPE (Phi-3/4): short factors up to the original context, long ones beyond (llama.cpp).
        let longrope_name = if cfg.rope_orig_ctx > 0 && max_seq_len > cfg.rope_orig_ctx {
            "rope_factors_long.weight"
        } else {
            "rope_factors_short.weight"
        };
        let rope_freqs = if gguf.tensors.contains_key("rope_freqs.weight") {
            Some(gguf.read_tensor_f32(&mut file, "rope_freqs.weight")?)
        } else if gguf.tensors.contains_key(longrope_name) {
            Some(gguf.read_tensor_f32(&mut file, longrope_name)?)
        } else {
            None
        };
        let is_norm_rope = matches!(cfg.arch.as_str(), "llama" | "mistral3");
        let linear_factors = (cfg.rope_linear_scale != 1.0).then(|| vec![cfg.rope_linear_scale; cfg.rope_n_rot / 2]);
        let rope = RopeTables::with_rot(
            cfg.rope_n_rot,
            max_seq_len,
            rope_theta,
            is_norm_rope,
            rope_freqs.as_deref().or(linear_factors.as_deref()),
            cfg.rope_mscale,
            cfg.rope_yarn.as_ref(),
        );
        let rope_swa = ((cfg.swa_period > 0 || !cfg.swa_layers.is_empty()) && cfg.rope_theta_swa != rope_theta)
            .then(|| RopeTables::with_rot(cfg.rope_n_rot_swa, max_seq_len, cfg.rope_theta_swa, is_norm_rope, None, 1.0, None));

        let prefer_q4 = matches!(mode, EngineMode::TurboQ4);
        // Mixture-of-experts models run on the CPU with all layers in RAM (no GPU or streaming yet).
        let moe_params = MoeParams::from_gguf(gguf, &cfg.arch, num_layers)?;
        let gpu_mode = if moe_params.is_some() || cfg.needs_cpu_layers() { GpuLayersMode::CpuOnly } else { gpu_mode };

        // Initialize universal OpenCL GPU backend if requested & available
        let mut gpu_opt = match GpuEngine::try_init(&cfg, &rope, gpu_mode, gpu_device, pool) {
            Ok(g) => g,
            Err(err) => {
                eprintln!("[BeeBit GPU] Warning: GPU init failed ({err}), falling back to CPU.");
                None
            }
        };
        let max_gpu_layers = match gpu_mode {
            GpuLayersMode::CpuOnly => 0,
            GpuLayersMode::Auto | GpuLayersMode::All => num_layers,
            GpuLayersMode::Exact(n) => n.min(num_layers),
        };

        // Dynamically estimate full Q4 layer footprint for any model size; switch to MiniChunkStream if budget < layer_mb + 64!
        let params_per_layer = cfg.hidden_size * (cfg.q_dim + 2 * cfg.kv_dim)
            + cfg.q_dim * cfg.hidden_size
            + 3 * cfg.hidden_size * cfg.intermediate_size;
        let est_layer_mb = (num_layers * params_per_layer * 9) / (16 * 1024 * 1024);
        let use_streaming = gpu_opt.is_none()
            && moe_params.is_none()
            && !cfg.needs_cpu_layers()
            && ram_budget_mb.is_some_and(|mb| mb < est_layer_mb + 64);
        let moe_store = match moe_params {
            Some(ref p) => moe_expert_store(gguf, p, num_layers, ram_budget_mb, (max_seq_len * cfg.kv_bytes_per_token()) as u64)?,
            None => None,
        };

        if use_streaming {
            let head_ref = lm_head_q8.as_ref().unwrap_or(&token_embd_q8);
            let fast_head = build_fast_head(gguf, &cfg.arch, head_ref, pool);
            Self::load_streaming_backend(
                gguf,
                &mut file,
                cfg,
                token_embd_q8,
                lm_head_q8,
                output_norm,
                fast_head,
                rope,
            )
        } else {
            let mut layers = Vec::with_capacity(num_layers);
            let mut resident_layer_bytes = 0usize;
            let mut gpu_full = gpu_opt.is_none() || max_gpu_layers == 0;

            for l in 0..num_layers {
                let norms = read_layer_norms(gguf, &mut file, l, &cfg)?;
                let ld = *cfg.ld(l);

                let qkv_name = format!("blk.{l}.attn_qkv.weight");
                let v_name = format!("blk.{l}.attn_v.weight");
                let gdn = if ld.recurrent {
                    let g = crate::gdn::GdnLayer::load(gguf, &mut file, l, hidden_size, cfg.gdn.as_ref().unwrap())?;
                    resident_layer_bytes += g.byte_len();
                    Some(g)
                } else {
                    None
                };
                let mut w_qgate = None;
                let (mut wq, mut wk, mut wv) = if ld.recurrent {
                    (TiledMatrix::empty(), TiledMatrix::empty(), TiledMatrix::empty())
                } else if cfg.attn_out_gate {
                    // Qwen3.5: per head, `head_dim` query rows then `head_dim` gate rows.
                    let name = format!("blk.{l}.attn_q.weight");
                    let hd = ld.head_dim;
                    let pick = |gate: bool| (0..ld.num_heads).map(move |h| (2 * h + gate as usize) * hd..(2 * h + gate as usize + 1) * hd);
                    let q = load_tiled_row_ranges(gguf, &mut file, &name, pick(false), prefer_q4)?;
                    w_qgate = Some(load_tiled_row_ranges(gguf, &mut file, &name, pick(true), prefer_q4)?);
                    (
                        q,
                        load_tiled(gguf, &mut file, &format!("blk.{l}.attn_k.weight"), prefer_q4)?,
                        load_tiled(gguf, &mut file, &v_name, prefer_q4)?,
                    )
                } else if ld.kv_src != l {
                    // Gemma 4: attends to an earlier layer's K/V; only Q is computed here.
                    (
                        load_tiled(gguf, &mut file, &format!("blk.{l}.attn_q.weight"), prefer_q4)?,
                        TiledMatrix::empty(),
                        TiledMatrix::empty(),
                    )
                } else if gguf.tensors.contains_key(&qkv_name) {
                    // Fused Q|K|V rows (Phi-3/4).
                    let (q, kv) = (ld.q_dim(), ld.kv_dim());
                    (
                        load_tiled_rows(gguf, &mut file, &qkv_name, 0, q, prefer_q4)?,
                        load_tiled_rows(gguf, &mut file, &qkv_name, q, q + kv, prefer_q4)?,
                        load_tiled_rows(gguf, &mut file, &qkv_name, q + kv, q + 2 * kv, prefer_q4)?,
                    )
                } else {
                    let k_name = format!("blk.{l}.attn_k.weight");
                    // Gemma 4 full-attention layers without `attn_v` use the K projection as V.
                    let v_src = if !gguf.tensors.contains_key(&v_name) && cfg.v_norm { &k_name } else { &v_name };
                    (
                        load_tiled(gguf, &mut file, &format!("blk.{l}.attn_q.weight"), prefer_q4)?,
                        load_tiled(gguf, &mut file, &k_name, prefer_q4)?,
                        load_tiled(gguf, &mut file, v_src, prefer_q4)?,
                    )
                };
                let wo = if ld.recurrent {
                    TiledMatrix::empty()
                } else {
                    load_tiled(gguf, &mut file, &format!("blk.{l}.attn_output.weight"), prefer_q4)?
                };
                if let Some(ref g) = w_qgate {
                    resident_layer_bytes += g.byte_len();
                }
                let gate_name = format!("blk.{l}.ffn_gate.weight");
                let up_name = format!("blk.{l}.ffn_up.weight");
                let down_name = format!("blk.{l}.ffn_down.weight");

                let moe = match moe_params {
                    Some(ref p) if MoeFfn::layer_is_moe(gguf, l) => {
                        Some(MoeFfn::load(
                            gguf,
                            &mut file,
                            l,
                            cfg.hidden_size,
                            cfg.rms_eps,
                            p,
                            prefer_q4,
                            moe_store.as_ref(),
                            pool,
                        )?)
                    }
                    _ => None,
                };
                // Fused gate|up rows in ffn_up (Phi-3/4): no ffn_gate tensor.
                let fused_up = moe.is_none() && !gguf.tensors.contains_key(&gate_name);
                let mut w_gate = if moe.is_some() {
                    TiledMatrix::empty()
                } else if fused_up {
                    load_tiled_rows(gguf, &mut file, &up_name, 0, ld.ffn, prefer_q4)?
                } else {
                    load_tiled(gguf, &mut file, &gate_name, prefer_q4)?
                };

                // Try GPU offload first: if it fits in VRAM, upload directly and keep 0 bytes in CPU RAM!
                if !gpu_full && l < max_gpu_layers {
                    if let Some(ref mut g) = gpu_opt {
                        let w_up_gpu = load_tiled(gguf, &mut file, &up_name, prefer_q4)?;
                        let w_down_gpu = load_tiled(gguf, &mut file, &down_name, prefer_q4)?;
                        match g.try_push_layer(
                            &norms.attn_norm,
                            norms.q_norm.as_deref(),
                            norms.k_norm.as_deref(),
                            norms.q_bias.as_deref(),
                            norms.k_bias.as_deref(),
                            norms.v_bias.as_deref(),
                            norms.attn_sub_norm.as_deref(),
                            &norms.ffn_norm,
                            norms.ffn_sub_norm.as_deref(),
                            &wq,
                            &wk,
                            &wv,
                            &wo,
                            &w_gate,
                            &w_up_gpu,
                            &w_down_gpu,
                        ) {
                            Ok(true) => {
                                // Layer `l` resides entirely in GPU VRAM; drop CPU copies immediately.
                                continue;
                            }
                            Ok(false) => {
                                gpu_full = true;
                            }
                            Err(err) => {
                                eprintln!("[BeeBit GPU] Layer {l} upload stopped ({err}), remaining layers on CPU.");
                                gpu_full = true;
                            }
                        }
                    }
                }

                // For CPU-resident native BitNet `ReLU^2` I2_S layers, build ONLY the exact
                // zero-skipping `RowMatrixI2S` (w_up) and `ColumnMajorI2S` (w_down) tables.
                let is_bitnet_i2s_ffn = cfg.is_relu2
                    && gguf
                        .tensors
                        .get(&up_name)
                        .is_some_and(|t| t.ggml_type == crate::gguf::GgmlType::I2S)
                    && gguf
                        .tensors
                        .get(&down_name)
                        .is_some_and(|t| t.ggml_type == crate::gguf::GgmlType::I2S);

                let (mut w_up, w_down, relu2_exact_ffn) = if moe.is_some() {
                    (TiledMatrix::empty(), TiledMatrix::empty(), None)
                } else if is_bitnet_i2s_ffn {
                    let up_info = gguf.tensors.get(&up_name).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, format!("Missing {up_name}"))
                    })?;
                    let dn_info = gguf.tensors.get(&down_name).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, format!("Missing {down_name}"))
                    })?;
                    let up_raw = gguf.read_tensor_bytes(&mut file, &up_name)?;
                    let dn_raw = gguf.read_tensor_bytes(&mut file, &down_name)?;
                    let up_rows = RowMatrixI2S::from_raw(&up_raw, up_info.rows(), up_info.cols());
                    let dn_cols = ColumnMajorI2S::from_row_major_i2s_parallel(
                        &dn_raw,
                        dn_info.rows(),
                        dn_info.cols(),
                        pool,
                    );
                    (
                        TiledMatrix::empty(),
                        TiledMatrix::empty(),
                        Some((up_rows, dn_cols)),
                    )
                } else {
                    let ff = ld.ffn;
                    (
                        if fused_up {
                            load_tiled_rows(gguf, &mut file, &up_name, ff, 2 * ff, prefer_q4)?
                        } else {
                            load_tiled(gguf, &mut file, &up_name, prefer_q4)?
                        },
                        load_tiled(gguf, &mut file, &down_name, prefer_q4)?,
                        None,
                    )
                };

                let same_qkv_kind = ld.kv_src == l && !ld.recurrent && wq.same_tile_kind(&wk) && wq.same_tile_kind(&wv);
                let wqkv_merged = if same_qkv_kind {
                    let q_take = std::mem::replace(&mut wq, TiledMatrix::empty());
                    let k_take = std::mem::replace(&mut wk, TiledMatrix::empty());
                    let v_take = std::mem::replace(&mut wv, TiledMatrix::empty());
                    Some(TiledMatrix::concat_rows_q4(&[q_take, k_take, v_take]))
                } else {
                    None
                };

                let w_gate_up_interleaved = if moe.is_none() && w_gate.same_tile_kind(&w_up) {
                    let merged = TiledMatrix::interleave_strips_same(&w_gate, &w_up, 8);
                    w_gate = TiledMatrix::empty();
                    w_up = TiledMatrix::empty();
                    Some(merged)
                } else {
                    None
                };

                if let Some(ref m) = wqkv_merged {
                    resident_layer_bytes += m.byte_len();
                } else {
                    resident_layer_bytes += wq.byte_len() + wk.byte_len() + wv.byte_len();
                }
                if let Some(ref gu) = w_gate_up_interleaved {
                    resident_layer_bytes += gu.byte_len();
                } else {
                    resident_layer_bytes += w_gate.byte_len() + w_up.byte_len();
                }
                resident_layer_bytes += wo.byte_len() + w_down.byte_len();
                if let Some((ref up_r, ref dn_c)) = relu2_exact_ffn {
                    resident_layer_bytes += up_r.data.len() + dn_c.data.len();
                }
                if let Some(ref m) = moe {
                    resident_layer_bytes += m.byte_len();
                }
                let ple = if cfg.ple_dim > 0 {
                    Some(crate::ple::PleLayer::load(gguf, &mut file, l, cfg.ple_dim, cfg.hidden_size)?)
                } else {
                    None
                };
                if let Some(ref p) = ple {
                    resident_layer_bytes += p.byte_len();
                }
                let scale_name = format!("blk.{l}.layer_output_scale.weight");
                let out_scale = if gguf.tensors.contains_key(&scale_name) {
                    gguf.read_tensor_f32(&mut file, &scale_name)?.first().copied().unwrap_or(1.0)
                } else {
                    1.0
                };

                layers.push(InMemoryLayer {
                    norms,
                    wq,
                    wk,
                    wv,
                    wqkv_merged,
                    wo,
                    w_gate,
                    w_up,
                    w_gate_up_interleaved,
                    w_down,
                    relu2_exact_ffn,
                    moe,
                    ple,
                    out_scale,
                    gdn,
                    w_qgate,
                });
            }
            let ple = if cfg.ple_dim > 0 {
                let p = crate::ple::PleModel::load(gguf, &mut file, cfg.ple_dim, num_layers, hidden_size, cfg.rms_eps)?;
                resident_layer_bytes += p.byte_len();
                Some(p)
            } else {
                None
            };

            // If ALL layers fit on GPU, also try uploading LM-Head to GPU (skips CPU FastLmHead build + saves ~100 MiB RAM!)
            let mut gpu_layers = 0usize;
            let mut gpu_has_lm_head = false;
            let mut gpu_vram_bytes = 0usize;
            let mut gpu_device_name = None;

            if let Some(ref mut g) = gpu_opt {
                gpu_layers = g.num_layers();
                if gpu_layers == num_layers {
                    let head_ref = lm_head_q8.as_ref().unwrap_or(&token_embd_q8);
                    if let Ok(true) = g.try_upload_lm_head(head_ref, &output_norm) {
                        gpu_has_lm_head = true;
                    }
                }
                gpu_vram_bytes = g.vram_used_bytes;
                gpu_device_name = Some(g.device.name.clone());
            }
            if gpu_layers == 0 {
                gpu_opt = None;
                gpu_device_name = None;
                gpu_vram_bytes = 0;
            } else if cfg.kv_q8 {
                eprintln!("[BeeBit] q8 KV cache is CPU-only; using f16 KV with GPU layers.");
                cfg.kv_q8 = false;
            }

            let fast_head = if gpu_has_lm_head {
                FastLmHead::empty()
            } else {
                let head_ref = lm_head_q8.as_ref().unwrap_or(&token_embd_q8);
                build_fast_head(gguf, &cfg.arch, head_ref, pool)
            };

            Ok(Self {
                cfg,
                token_embd_q8,
                lm_head_q8,
                output_norm,
                fast_head,
                rope,
                rope_swa,
                layers: LayerBackend::InMemory(layers),
                gpu: gpu_opt.map(Mutex::new),
                gpu_layers,
                gpu_has_lm_head,
                gpu_vram_bytes,
                gpu_device_name,
                resident_layer_bytes,
                streamed_layer_bytes_per_token: 0,
                moe_experts: moe_params.as_ref().map(|p| (p.n_expert, p.n_used)),
                moe_store,
                ple,
            })
        }
    }

    fn load_streaming_backend(
        gguf: &GgufFile,
        file: &mut File,
        cfg: ModelConfig,
        token_embd_q8: RowMatrixQ8,
        lm_head_q8: Option<RowMatrixQ8>,
        output_norm: Vec<f32>,
        fast_head: FastLmHead,
        rope: RopeTables,
    ) -> io::Result<Self> {
        let pack_path = gguf.path.with_extension("beestream");
        let mut norms = Vec::with_capacity(cfg.num_layers);
        let mut descriptors = Vec::with_capacity(cfg.num_layers);

        let tile_sz = std::mem::size_of::<Tile4x256Q4>();
        let qkv_rows = cfg.q_dim + 2 * cfg.kv_dim;
        let bpr_d = (cfg.hidden_size + 255) / 256;
        let bpr_q = (cfg.q_dim + 255) / 256;
        let bpr_m = (cfg.intermediate_size + 255) / 256;
        let len_wqkv = (qkv_rows / 4) * bpr_d * tile_sz;
        let len_wo = (cfg.hidden_size / 4) * bpr_q * tile_sz;
        let len_wgate = (cfg.intermediate_size / 4) * bpr_d * tile_sz;
        let len_wup = len_wgate;
        let len_wdown = (cfg.hidden_size / 4) * bpr_m * tile_sz;

        let off_wqkv = 0;
        let off_wo = off_wqkv + len_wqkv;
        let off_wgate = off_wo + len_wo;
        let off_wup = off_wgate + len_wgate;
        let off_wdown = off_wup + len_wup;
        let total_bytes = (off_wdown + len_wdown + 63) & !63;

        let layout = StreamLayerOffsets {
            off_wqkv,
            off_wo,
            off_wgate,
            off_wup,
            off_wdown,
        };

        let expected_header = build_beestream_header(gguf, file, &cfg, total_bytes)?;
        let expected_file_size = (BEESTREAM_HEADER_BYTES + cfg.num_layers * total_bytes) as u64;
        let reuse_existing = verify_beestream_cache(&pack_path, expected_file_size, &expected_header);

        let mut writer = if !reuse_existing {
            let mut bw = BufWriter::with_capacity(
                4 * 1024 * 1024,
                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&pack_path)?,
            );
            bw.write_all(&expected_header)?;
            Some(bw)
        } else {
            None
        };

        for l in 0..cfg.num_layers {
            norms.push(read_layer_norms(gguf, file, l, &cfg)?);
            let file_offset = (BEESTREAM_HEADER_BYTES + l * total_bytes) as u64;
            descriptors.push(ChunkDescriptor {
                chunk_id: l,
                file_offset,
                byte_len: total_bytes,
            });

            if let Some(ref mut w) = writer {
                let wq = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.attn_q.weight"))?;
                let wk = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.attn_k.weight"))?;
                let wv = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.attn_v.weight"))?;
                let wqkv = TiledMatrix::concat_rows_q4(&[wq, wk, wv]);
                let wo = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.attn_output.weight"))?;
                let wgate = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.ffn_gate.weight"))?;
                let wup = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.ffn_up.weight"))?;
                let wdown = load_tiled_q4_stream(gguf, file, &format!("blk.{l}.ffn_down.weight"))?;

                for mat in [&wqkv, &wo, &wgate, &wup, &wdown] {
                    if let TiledMatrix::Q4 { data, .. } = mat {
                        w.write_all(data.as_slice())?;
                    }
                }
                let written = off_wdown + len_wdown;
                if total_bytes > written {
                    let pad = vec![0u8; total_bytes - written];
                    w.write_all(&pad)?;
                }
            }
        }
        if let Some(mut w) = writer {
            w.flush()?;
        }

        let ring = MiniChunkRing::new(&pack_path, descriptors)?;
        let resident_layer_bytes = ring.ring_ram_bytes();
        let streamed_layer_bytes_per_token = ring.total_streamed_bytes_per_pass;

        Ok(Self {
            cfg,
            token_embd_q8,
            lm_head_q8,
            output_norm,
            fast_head,
            rope,
            rope_swa: None,
            layers: LayerBackend::MiniChunkStream {
                ring,
                norms,
                layout,
            },
            gpu: None,
            gpu_layers: 0,
            gpu_has_lm_head: false,
            gpu_vram_bytes: 0,
            gpu_device_name: None,
            resident_layer_bytes,
            streamed_layer_bytes_per_token,
            moe_experts: None,
            moe_store: None,
            ple: None,
        })
    }

    /// RoPE tables of layer `l`.
    #[inline]
    fn rope_for(&self, l: usize) -> &RopeTables {
        match self.rope_swa {
            Some(ref r) if self.cfg.is_swa_layer(l) => r,
            _ => &self.rope,
        }
    }

    /// Token embedding row into `dst`, times the model's embedding scale.
    #[inline]
    fn embed_into(&self, token: u32, dst: &mut [f32]) {
        self.token_embd_q8.dequantize_row(token as usize, dst);
        if self.cfg.embed_scale != 1.0 {
            let s = self.cfg.embed_scale;
            for v in dst.iter_mut() {
                *v *= s;
            }
        }
    }

    /// Returns `true` when all transformer layers and the LM head run on the GPU
    /// (so CPU worker threads do not need spin-wait burst mode during generation).
    #[inline]
    pub fn layers_in_memory(&self) -> bool {
        matches!(self.layers, LayerBackend::InMemory(_))
    }

    #[inline]
    pub fn is_full_gpu(&self) -> bool {
        self.gpu_layers == self.cfg.num_layers && self.gpu_has_lm_head
    }

    /// Uploads Radix-restored KV prefix `[0..matched_tokens]` to GPU VRAM (no-op on pure CPU).
    pub fn sync_kv_prefix_to_gpu(&self, kv: &KvCache, matched_tokens: usize) {
        if let Some(ref g) = self.gpu {
            g.lock()
                .unwrap_or_else(|e| e.into_inner())
                .upload_kv_prefix(kv, matched_tokens);
        }
    }

    /// Downloads newly computed GPU KV blocks `[start_pos..end_pos]` into `kv` for SSD `.beekv` persistence.
    pub fn sync_kv_range_from_gpu(&self, kv: &mut KvCache, start_pos: usize, end_pos: usize) {
        if let Some(ref g) = self.gpu {
            g.lock()
                .unwrap_or_else(|e| e.into_inner())
                .download_kv_range(kv, start_pos, end_pos);
        }
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(&self.cfg)
    }

    pub fn new_scratch(&self, pool: &SubCorePool) -> DecodeScratch {
        DecodeScratch::new(&self.cfg, pool.num_threads())
    }

    /// Executes a single-token forward pass at sequence position `pos` and returns `(argmax_token, max_logit)`.
    pub fn forward_token_greedy(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
    ) -> (u32, f32) {
        if pos >= self.cfg.max_seq_len {
            return (0, 0.0);
        }
        // Full-GPU zero-PCIe fast path!
        if self.gpu_layers == self.cfg.num_layers && self.gpu_has_lm_head {
            if let Some(ref g_mtx) = self.gpu {
                let mut g = g_mtx.lock().unwrap_or_else(|e| e.into_inner());
                if self.lm_head_q8.is_none() {
                    return g.forward_tied_gpu_argmax(&[token_id], pos, 0);
                } else {
                    self.token_embd_q8
                        .dequantize_row(token_id as usize, &mut scratch.x);
                    g.forward_layers_batch(&mut scratch.x, 1, pos, false);
                    return g.gpu_argmax_at(0);
                }
            }
        }

        self.forward_hidden(token_id, pos, kv, scratch, pool, mode);

        rmsnorm(
            &scratch.x,
            &self.output_norm,
            self.cfg.rms_eps,
            &mut scratch.x_norm,
        );
        quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);

        let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
        self.fast_head.greedy_argmax(
            &scratch.x_norm,
            &scratch.act_d,
            head_q8,
            pool,
            head_strategy,
        )
    }

    /// Runs one token through all layers and writes the FULL-vocabulary logits into `logits`.
    /// Used for perplexity evaluation and non-greedy sampling (`temperature > 0` / `repeat_penalty`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_logits(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        logits: &mut Vec<f32>,
    ) {
        if pos >= self.cfg.max_seq_len {
            logits.clear();
            logits.resize(self.cfg.vocab_size, 0.0);
            return;
        }
        self.forward_hidden(token_id, pos, kv, scratch, pool, mode);
        self.compute_logits_from_hidden(scratch, pool, logits);
    }

    fn compute_logits_from_hidden(
        &self,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        logits: &mut Vec<f32>,
    ) {
        rmsnorm(&scratch.x, &self.output_norm, self.cfg.rms_eps, &mut scratch.x_norm);
        quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);

        let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
        let vocab = self.cfg.vocab_size;
        logits.resize(vocab, 0.0);
        let out = SyncSliceF32(UnsafeCell::new(std::mem::take(logits)));
        let act = &scratch.act_d;
        let z = head_q8.head_act_q8_0(&scratch.x_norm);
        let z = &z;
        let chunk = 1024usize;
        pool.parallel_for((vocab + chunk - 1) / chunk, |_tid, t| {
            let s = t * chunk;
            let e = (s + chunk).min(vocab);
            let o = unsafe { &mut *out.get() };
            for v in s..e {
                o[v] = self.softcap(head_q8.dot_row_exact(v, act, z));
            }
        });
        *logits = out.0.into_inner();
    }

    /// Gemma 4 final logit softcapping `c * tanh(z / c)` (identity when the model has none).
    #[inline]
    fn softcap(&self, z: f32) -> f32 {
        let c = self.cfg.final_softcap;
        if c == 0.0 {
            z
        } else {
            (z / c).tanh() * c
        }
    }

    /// `-log p(target)` for several final hidden states (`hiddens`: `targets.len()` rows of
    /// `hidden_size`), appended to `nlls` in order. The logits are the same per-row dot products as
    /// [`Self::compute_logits_from_hidden`] and the log-softmax is the same f64 sum, so every value
    /// has the same bits; but each LM-head row is read once per group of tokens instead of once per
    /// token, and the log-softmax runs one token per thread.
    fn nlls_from_hiddens(
        &self,
        hiddens: &[f32],
        targets: &[u32],
        pool: &SubCorePool,
        logits: &mut Vec<f32>,
        nlls: &mut Vec<f64>,
    ) {
        const GROUP: usize = 32;
        let d = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
        let bpr_d = d.div_ceil(256);
        for (gi, tg) in targets.chunks(GROUP).enumerate() {
            let n = tg.len();
            let mut acts = vec![vec![Q8KBlock::default(); bpr_d]; n];
            let mut zs = Vec::with_capacity(n);
            let mut x_norm = vec![0.0f32; d];
            for (t, act) in acts.iter_mut().enumerate() {
                let h = &hiddens[(gi * GROUP + t) * d..(gi * GROUP + t + 1) * d];
                rmsnorm(h, &self.output_norm, self.cfg.rms_eps, &mut x_norm);
                quantize_f32_to_q8k(&x_norm, act);
                zs.push(head_q8.head_act_q8_0(&x_norm));
            }
            logits.resize(n * vocab, 0.0);
            let out = SyncSliceF32(UnsafeCell::new(std::mem::take(logits)));
            let (acts, zs) = (&acts, &zs);
            let chunk = 256usize;
            pool.parallel_for(vocab.div_ceil(chunk), |_tid, c| {
                let o = unsafe { &mut *out.get() };
                for v in c * chunk..((c + 1) * chunk).min(vocab) {
                    for t in 0..n {
                        o[t * vocab + v] = self.softcap(head_q8.dot_row_exact(v, &acts[t], &zs[t]));
                    }
                }
            });
            *logits = out.0.into_inner();
            let res = SyncSliceF64(UnsafeCell::new(vec![f64::NAN; n]));
            let lg = &*logits;
            pool.parallel_for(n, |_tid, t| {
                let row = &lg[t * vocab..(t + 1) * vocab];
                let tid = tg[t] as usize;
                if tid < row.len() {
                    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = m + row.iter().map(|&z| (z as f64 - m).exp()).sum::<f64>().ln();
                    unsafe { (&mut *res.get())[t] = lse - row[tid] as f64 };
                }
            });
            nlls.extend(res.0.into_inner().into_iter().filter(|x| !x.is_nan()));
        }
    }

    /// Prefills `tokens` starting at `start_pos` and writes full-vocabulary logits for the final token.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tokens_logits(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        logits: &mut Vec<f32>,
    ) {
        if tokens.is_empty() || start_pos >= self.cfg.max_seq_len {
            logits.clear();
            logits.resize(self.cfg.vocab_size, 0.0);
            return;
        }
        let tokens = &tokens[..tokens.len().min(self.cfg.max_seq_len - start_pos)];
        if tokens.len() > 1 {
            self.prefill_hidden_only(&tokens[..tokens.len() - 1], start_pos, kv, scratch, pool, mode);
        }
        let last_idx = tokens.len() - 1;
        self.forward_token_logits(tokens[last_idx], start_pos + last_idx, kv, scratch, pool, mode, logits);
    }

    /// Evaluates per-token negative log-likelihoods for `chunk[score_from + 1 .. chunk.len()]`.
    /// When layers are in CPU memory (`LayerBackend::InMemory` with `gpu_layers == 0`), runs
    /// decode-exact batched layer forward (`batch_cap = 128`) so layer weights are read up to
    /// 128x fewer times than single-token evaluation while preserving exact logits and KV state.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_chunk_nlls(
        &self,
        chunk: &[u32],
        bos_override: Option<u32>,
        score_from: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        logits: &mut Vec<f32>,
        nlls: &mut Vec<f64>,
    ) {
        if chunk.len() < 2 {
            return;
        }
        let eval_len = (chunk.len() - 1).min(self.cfg.max_seq_len);
        if score_from >= eval_len {
            return;
        }
        let mut inputs = chunk[..eval_len].to_vec();
        if let Some(bos) = bos_override {
            inputs[0] = bos;
        }
        let push_nll = |logits: &[f32], target: u32, nlls: &mut Vec<f64>| {
            let tid = target as usize;
            if tid >= logits.len() {
                return;
            }
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = m + logits.iter().map(|&z| (z as f64 - m).exp()).sum::<f64>().ln();
            nlls.push(lse - logits[tid] as f64);
        };

        if let LayerBackend::InMemory(ref layers) = self.layers {
            if self.gpu_layers == 0 {
                let d = self.cfg.hidden_size;
                let batch_cap = 128usize;
                let mut offset = 0usize;
                while offset < eval_len {
                    let b = (eval_len - offset).min(batch_cap);
                    if b >= 2 {
                        self.forward_hidden_batch_into_scratch(
                            layers,
                            &inputs[offset..offset + b],
                            offset,
                            kv,
                            scratch,
                            pool,
                        );
                        let score_start = score_from.saturating_sub(offset);
                        let t_head = profile::now();
                        if score_start < b {
                            let hidden = unsafe { &scratch.batch.xs.as_slice()[score_start * d..b * d] };
                            let targets = &chunk[offset + score_start + 1..offset + b + 1];
                            self.nlls_from_hiddens(hidden, targets, pool, logits, nlls);
                        }
                        profile::add(&profile::PP_HEAD_NS, t_head);
                    } else {
                        self.forward_hidden(inputs[offset], offset, kv, scratch, pool, mode);
                        if offset >= score_from {
                            self.compute_logits_from_hidden(scratch, pool, logits);
                            push_nll(logits, chunk[offset + 1], nlls);
                        }
                    }
                    offset += b;
                }
                return;
            }
        }

        // Disk-streamed or GPU-offloaded path: batch unscored prefix, then per-token scored half.
        self.prefill_tokens_logits(&inputs[..=score_from], 0, kv, scratch, pool, mode, logits);
        push_nll(logits, chunk[score_from + 1], nlls);
        for j in (score_from + 1)..eval_len {
            self.forward_token_logits(inputs[j], j, kv, scratch, pool, mode, logits);
            push_nll(logits, chunk[j + 1], nlls);
        }
    }

    /// Prefills `tokens` and selects the next token via `sampler`.
    /// When `sampler.params.is_greedy()` is true, takes the exact zero-overhead greedy fast path.
    /// When `head_strategy` is `LmHeadStrategy::SubspaceTopK` and `sampler.params.can_use_subspace_topk()`,
    /// uses `FastLmHead::top_candidates_exact` to accelerate `top_k` sampling on CPU as well.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tokens_sampled(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        logits_buf: &mut Vec<f32>,
    ) -> (u32, f32) {
        if sampler.params.is_greedy() {
            return self.prefill_tokens_greedy(tokens, start_pos, kv, scratch, pool, mode, head_strategy);
        }
        if let LmHeadStrategy::SubspaceTopK(k_verify) = head_strategy {
            if !self.is_full_gpu()
                && self.fast_head.vocab_size > 0
                && sampler.params.can_use_subspace_topk()
                && !tokens.is_empty()
                && start_pos < self.cfg.max_seq_len
            {
                let clipped = &tokens[..tokens.len().min(self.cfg.max_seq_len - start_pos)];
                self.prefill_hidden_only(clipped, start_pos, kv, scratch, pool, mode);
                return self.sample_from_hidden_subspace(scratch, pool, k_verify, sampler, history);
            }
        }
        self.prefill_tokens_logits(tokens, start_pos, kv, scratch, pool, mode, logits_buf);
        sampler.sample(logits_buf, history)
    }

    /// Runs one decode token and selects the next token via `sampler`.
    /// When `sampler.params.is_greedy()` is true, takes the exact zero-overhead greedy fast path.
    /// When `head_strategy` is `LmHeadStrategy::SubspaceTopK` and `sampler.params.can_use_subspace_topk()`,
    /// uses `FastLmHead::top_candidates_exact` to accelerate `top_k` sampling on CPU as well.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_sampled(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        logits_buf: &mut Vec<f32>,
    ) -> (u32, f32) {
        if sampler.params.is_greedy() {
            return self.forward_token_greedy(token_id, pos, kv, scratch, pool, mode, head_strategy);
        }
        if pos >= self.cfg.max_seq_len {
            self.forward_token_logits(token_id, pos, kv, scratch, pool, mode, logits_buf);
            return sampler.sample(logits_buf, history);
        }
        self.forward_hidden(token_id, pos, kv, scratch, pool, mode);
        self.sample_from_hidden(scratch, pool, head_strategy, sampler, history, logits_buf)
    }

    /// Samples the next token from the final hidden state in `scratch.x`.
    fn sample_from_hidden(
        &self,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        head_strategy: LmHeadStrategy,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        logits_buf: &mut Vec<f32>,
    ) -> (u32, f32) {
        if let LmHeadStrategy::SubspaceTopK(k_verify) = head_strategy {
            if !self.is_full_gpu() && self.fast_head.vocab_size > 0 && sampler.params.can_use_subspace_topk() {
                return self.sample_from_hidden_subspace(scratch, pool, k_verify, sampler, history);
            }
        }
        self.compute_logits_from_hidden(scratch, pool, logits_buf);
        sampler.sample(logits_buf, history)
    }

    /// Runs `cur_token` and `drafts` through the model in one sweep, then samples each position with
    /// the caller's sampler, as token-by-token decoding would, and stops at the first token that is
    /// not the draft. Every token is drawn from the target's own distribution and uses one random
    /// number, so with a fixed seed the text is the same as without drafts.
    #[allow(clippy::too_many_arguments)]
    pub fn speculative_verify_sampled(
        &self,
        cur_token: u32,
        drafts: &[u32],
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        head_strategy: LmHeadStrategy,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
    ) -> Vec<u32> {
        let mut logits = Vec::new();
        let layers = match self.layers {
            LayerBackend::InMemory(ref layers) if !drafts.is_empty() && self.gpu_layers == 0 => layers,
            _ => {
                let (next, _) = self.forward_token_sampled(
                    cur_token, pos, kv, scratch, pool, EngineMode::Turbo, head_strategy, sampler, history, &mut logits,
                );
                return vec![next];
            }
        };
        let mut seq = Vec::with_capacity(1 + drafts.len());
        seq.push(cur_token);
        seq.extend_from_slice(drafts);
        self.forward_hidden_batch_into_scratch(layers, &seq, pos, kv, scratch, pool);
        let d = self.cfg.hidden_size;
        let mut hist = history.to_vec();
        let mut accepted = Vec::with_capacity(seq.len());
        for idx in 0..seq.len() {
            // SAFETY: the batch call above filled `seq.len()` rows of `d` floats.
            scratch.x.copy_from_slice(unsafe { &scratch.batch.xs.as_slice()[idx * d..(idx + 1) * d] });
            let (tok, _) = self.sample_from_hidden(scratch, pool, head_strategy, sampler, &hist, &mut logits);
            accepted.push(tok);
            hist.push(tok);
            if drafts.get(idx) != Some(&tok) {
                break;
            }
        }
        accepted
    }

    fn sample_from_hidden_subspace(
        &self,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        k_verify: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
    ) -> (u32, f32) {
        rmsnorm(
            &scratch.x,
            &self.output_norm,
            self.cfg.rms_eps,
            &mut scratch.x_norm,
        );
        quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
        let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
        let margin = sampler.params.top_k.max(1) + sampler.params.repeat_last_n.min(256) + 256;
        let n_verify = k_verify.max(margin).min(self.cfg.vocab_size);
        let mut cands = self.fast_head.top_candidates_exact(
            &scratch.x_norm,
            &scratch.act_d,
            head_q8,
            pool,
            n_verify,
        );
        if self.cfg.final_softcap != 0.0 {
            for c in cands.iter_mut() {
                c.1 = self.softcap(c.1);
            }
        }
        sampler.sample_sparse(&mut cands, history)
    }

    /// Populates KV-cache for `tokens` starting at `start_pos` WITHOUT running the LM-head.
    /// Used by `DraftModelRunner` to synchronize draft KV-cache with zero wasted vocab compute!
    pub fn prefill_hidden_only(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
    ) {
        if tokens.is_empty() || start_pos >= self.cfg.max_seq_len {
            return;
        }
        let tokens = &tokens[..tokens.len().min(self.cfg.max_seq_len - start_pos)];
        if self.gpu_layers == self.cfg.num_layers && self.gpu_has_lm_head && self.lm_head_q8.is_none() {
            if let Some(ref g_mtx) = self.gpu {
                let mut g = g_mtx.lock().unwrap_or_else(|e| e.into_inner());
                let batch_cap = 64usize;
                let mut offset = 0usize;
                while offset < tokens.len() {
                    let b = (tokens.len() - offset).min(batch_cap);
                    g.forward_tied_gpu_hidden_only(&tokens[offset..offset + b], start_pos + offset);
                    offset += b;
                }
                return;
            }
        }
        if let LayerBackend::InMemory(ref layers) = self.layers {
            if tokens.len() >= 2 {
                let batch_cap = if self.gpu_layers > 0 { 64usize } else { 128usize };
                let mut offset = 0usize;
                while offset < tokens.len() {
                    let b = (tokens.len() - offset).min(batch_cap);
                    self.forward_hidden_batch_inmem(
                        layers,
                        &tokens[offset..offset + b],
                        start_pos + offset,
                        kv,
                        scratch,
                        pool,
                    );
                    offset += b;
                }
                return;
            }
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_hidden(tok, start_pos + i, kv, scratch, pool, mode);
        }
    }

    /// Executes prompt prefill over `tokens[0..n]` starting at `start_pos`, returning greedy next token.
    /// Processes the prompt tokens through layers and evaluates `LM-Head` ONLY on the final prompt token!
    pub fn prefill_tokens_greedy(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
    ) -> (u32, f32) {
        if tokens.is_empty() || start_pos >= self.cfg.max_seq_len {
            return (0, 0.0);
        }
        let tokens = &tokens[..tokens.len().min(self.cfg.max_seq_len - start_pos)];

        // Full-GPU zero-PCIe batched prefill path!
        if self.gpu_layers == self.cfg.num_layers && self.gpu_has_lm_head {
            if let Some(ref g_mtx) = self.gpu {
                let mut g = g_mtx.lock().unwrap_or_else(|e| e.into_inner());
                let batch_cap = 64usize;
                let mut offset = 0usize;
                if self.lm_head_q8.is_none() {
                    while offset + batch_cap < tokens.len() {
                        g.forward_tied_gpu_hidden_only(
                            &tokens[offset..offset + batch_cap],
                            start_pos + offset,
                        );
                        offset += batch_cap;
                    }
                    let rem = &tokens[offset..];
                    return g.forward_tied_gpu_argmax(rem, start_pos + offset, rem.len() - 1);
                } else {
                    let d = self.cfg.hidden_size;
                    scratch.batch.ensure_capacity(&self.cfg, batch_cap.min(tokens.len()), false, false);
                    while offset < tokens.len() {
                        let b = (tokens.len() - offset).min(batch_cap);
                        let xs_mut = unsafe {
                            std::slice::from_raw_parts_mut(scratch.batch.xs.as_mut_ptr(), b * d)
                        };
                        for (bi, &tok) in tokens[offset..offset + b].iter().enumerate() {
                            self.token_embd_q8
                                .dequantize_row(tok as usize, &mut xs_mut[bi * d..(bi + 1) * d]);
                        }
                        g.forward_layers_batch(xs_mut, b, start_pos + offset, false);
                        if offset + b == tokens.len() {
                            return g.gpu_argmax_at(b - 1);
                        }
                        offset += b;
                    }
                }
            }
        }

        pool.enter_burst();

        // For in-memory layers (pure CPU or GPU+CPU hybrid) and multiple tokens, run micro-batched sweeps!
        if let LayerBackend::InMemory(ref layers) = self.layers {
            if tokens.len() >= 2 {
                let batch_cap = if self.gpu_layers > 0 { 64usize } else { 128usize };
                let mut offset = 0usize;
                while offset < tokens.len() {
                    let b = (tokens.len() - offset).min(batch_cap);
                    self.forward_hidden_batch_inmem(
                        layers,
                        &tokens[offset..offset + b],
                        start_pos + offset,
                        kv,
                        scratch,
                        pool,
                    );
                    offset += b;
                }
                rmsnorm(
                    &scratch.x,
                    &self.output_norm,
                    self.cfg.rms_eps,
                    &mut scratch.x_norm,
                );
                quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
                let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
                return self.fast_head.greedy_argmax(
                    &scratch.x_norm,
                    &scratch.act_d,
                    head_q8,
                    pool,
                    head_strategy,
                );
            }
        }

        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_hidden(tok, start_pos + i, kv, scratch, pool, mode);
        }
        rmsnorm(
            &scratch.x,
            &self.output_norm,
            self.cfg.rms_eps,
            &mut scratch.x_norm,
        );
        quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
        let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
        self.fast_head.greedy_argmax(
            &scratch.x_norm,
            &scratch.act_d,
            head_q8,
            pool,
            head_strategy,
        )
    }

    /// Greedy-exact speculative verification step:
    /// Feeds `[cur_token, draft_0, ..., draft_{k-1}]` in one weight sweep (`forward_hidden_batch_inmem`),
    /// verifies greedy predictions at each position, and returns accepted tokens plus one bonus token.
    pub fn speculative_verify_greedy(
        &self,
        cur_token: u32,
        drafts: &[u32],
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        head_strategy: LmHeadStrategy,
    ) -> Vec<u32> {
        let LayerBackend::InMemory(ref layers) = self.layers else {
            let (next, _) =
                self.forward_token_greedy(cur_token, pos, kv, scratch, pool, EngineMode::Exact, head_strategy);
            return vec![next];
        };
        if drafts.is_empty() {
            let (next, _) = self.forward_token_greedy(
                cur_token,
                pos,
                kv,
                scratch,
                pool,
                EngineMode::Turbo,
                head_strategy,
            );
            return vec![next];
        }

        let mut seq_stack = [0u32; 32];
        let mut seq_vec;
        let seq: &[u32] = if 1 + drafts.len() <= seq_stack.len() {
            seq_stack[0] = cur_token;
            seq_stack[1..1 + drafts.len()].copy_from_slice(drafts);
            &seq_stack[..1 + drafts.len()]
        } else {
            seq_vec = Vec::with_capacity(1 + drafts.len());
            seq_vec.push(cur_token);
            seq_vec.extend_from_slice(drafts);
            &seq_vec
        };

        // Full-GPU batched speculative verification (all `K+1` tokens in ONE GPU gemm4 sweep!)
        if self.gpu_layers == self.cfg.num_layers && self.gpu_has_lm_head {
            if let Some(ref g_mtx) = self.gpu {
                let mut g = g_mtx.lock().unwrap_or_else(|e| e.into_inner());
                if self.lm_head_q8.is_none() {
                    return g.forward_tied_gpu_verify_batch(seq, pos, drafts);
                } else {
                    let b = seq.len();
                    let d = self.cfg.hidden_size;
                    scratch.batch.ensure_capacity(&self.cfg, b, false, false);
                    let xs_mut = unsafe {
                        std::slice::from_raw_parts_mut(scratch.batch.xs.as_mut_ptr(), b * d)
                    };
                    for (bi, &tok) in seq.iter().enumerate() {
                        self.token_embd_q8
                            .dequantize_row(tok as usize, &mut xs_mut[bi * d..(bi + 1) * d]);
                    }
                    g.forward_layers_batch(xs_mut, b, pos, false);
                    let mut accepted = Vec::with_capacity(b);
                    for idx in 0..b {
                        let (pred, _) = g.gpu_argmax_at(idx);
                        accepted.push(pred);
                        if idx < drafts.len() && pred != drafts[idx] {
                            break;
                        }
                    }
                    return accepted;
                }
            }
        }

        self.forward_hidden_batch_into_scratch(layers, seq, pos, kv, scratch, pool);
        let head_q8 = self.lm_head_q8.as_ref().unwrap_or(&self.token_embd_q8);
        let d = self.cfg.hidden_size;

        let mut accepted = Vec::with_capacity(seq.len());
        for idx in 0..seq.len() {
            let h_raw = unsafe { &scratch.batch.xs.as_slice()[idx * d..(idx + 1) * d] };
            rmsnorm(h_raw, &self.output_norm, self.cfg.rms_eps, &mut scratch.x_norm);
            quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
            let (pred, _) = self.fast_head.greedy_argmax(
                &scratch.x_norm,
                &scratch.act_d,
                head_q8,
                pool,
                head_strategy,
            );
            accepted.push(pred);
            if idx < drafts.len() && pred != drafts[idx] {
                break;
            }
        }
        accepted
    }

    /// Sentence embedding of `tokens`: hidden state of the last token after the final norm,
    /// L2-normalised (last-token pooling, as used by Qwen3-Embedding). Overwrites `kv` from
    /// position 0. Input longer than the context window is truncated to its first tokens.
    pub fn embed_last_token(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        mode: EngineMode,
    ) -> Vec<f32> {
        let n = tokens.len().min(self.cfg.max_seq_len);
        if n == 0 {
            return vec![0.0; self.cfg.hidden_size];
        }
        if n > 1 {
            self.prefill_hidden_only(&tokens[..n - 1], 0, kv, scratch, pool, mode);
        }
        self.forward_hidden(tokens[n - 1], n - 1, kv, scratch, pool, mode);
        let mut out = vec![0.0f32; self.cfg.hidden_size];
        rmsnorm(&scratch.x, &self.output_norm, self.cfg.rms_eps, &mut out);
        let norm = out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
        if norm > 0.0 {
            let inv = (1.0 / norm) as f32;
            out.iter_mut().for_each(|v| *v *= inv);
        }
        out
    }

    pub fn forward_hidden(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
        _mode: EngineMode,
    ) {
        if pos >= self.cfg.max_seq_len {
            return;
        }
        // `_mode` is kept for API stability: the weight format is fixed at load time and every
        // remaining mode runs the same dense per-token path.
        let t_hidden = profile::now();
        if pos == 0 {
            kv.reset_recurrent();
        }
        self.embed_into(token_id, &mut scratch.x);
        if let Some(ref p) = self.ple {
            scratch.ple_inp.resize(p.dim * p.n_layers, 0.0);
            if let Err(err) = p.token_inputs(token_id, &scratch.x, &mut scratch.ple_inp, Some(pool)) {
                eprintln!("[BeeBit] per-layer embedding read failed: {err}");
            }
        }

        // GPU layers `0..self.gpu_layers` (followed seamlessly by CPU layers `self.gpu_layers..num_layers`!)
        if let Some(ref g_mtx) = self.gpu {
            g_mtx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .forward_layers_batch(&mut scratch.x, 1, pos, true);
        }

        match &self.layers {
            LayerBackend::InMemory(layers) => pool.step(1, self.moe_store.is_some(), || {
                for (l_local, layer) in layers.iter().enumerate() {
                    self.run_layer_inmem(self.gpu_layers + l_local, layer, pos, kv, scratch, pool);
                }
            }),
            LayerBackend::MiniChunkStream {
                ring,
                norms,
                layout,
            } => {
                for l in 0..self.cfg.num_layers {
                    if let Err(err) = ring.with_chunk(l, |chunk_bytes| {
                        self.run_layer_streamed(
                            l,
                            &norms[l],
                            chunk_bytes,
                            *layout,
                            pos,
                            kv,
                            scratch,
                            pool,
                        );
                    }) {
                        eprintln!("[BeeBit] MiniChunkRing I/O error on layer {l}: {err}");
                        break;
                    }
                }
            }
        }
        profile::add(&profile::HIDDEN_NS, t_hidden);
    }

    fn run_layer_inmem(
        &self,
        layer_idx: usize,
        layer: &InMemoryLayer,
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
    ) {
        let cfg = &self.cfg;
        let ld = cfg.ld(layer_idx);
        let hd = ld.head_dim;
        let (n_heads, n_kv) = (ld.num_heads, ld.num_kv_heads);
        let q_dim = ld.q_dim();
        let ffn = ld.ffn;
        // Layers that reuse an earlier layer's K/V compute only Q.
        let own_kv = ld.kv_src == layer_idx;
        let groups_per_head = hd / 4;
        let t_attn = profile::now();
        if let Some(ref g) = layer.gdn {
            // Qwen3.5 Gated DeltaNet mixer instead of attention.
            let d = cfg.hidden_size;
            rmsnorm(&scratch.x, &layer.norms.attn_norm, cfg.rms_eps, &mut scratch.x_norm);
            let dims = cfg.gdn.expect("Gated DeltaNet layer without dims");
            let proj = unsafe { &mut (&mut *scratch.proj_tmp.get())[..d] };
            g.forward(
                &dims,
                &scratch.x_norm,
                1,
                d,
                kv.recurrent_state(layer_idx, dims.state_len()),
                cfg.rms_eps,
                proj,
                d,
                &mut scratch.gdn,
                pool,
            );
            for i in 0..d {
                scratch.x[i] += proj[i];
            }
        } else {

            // 1. Attention RMSNorm + Activation Quantize (W1.58A8 per-vector for BitNet, Q8K for Qwen/Llama)
            rmsnorm(
                &scratch.x,
                &layer.norms.attn_norm,
                cfg.rms_eps,
                &mut scratch.x_norm,
            );
            let use_w158a8 = cfg.is_relu2 && matches!(layer.wq, TiledMatrix::I2S { .. });
            let qkv_acts = layer.qkv_acts();
            if use_w158a8 {
                scratch.act_d_i8.quantize_from_f32(&scratch.x_norm);
            } else {
                if qkv_acts.q8_0 {
                    quantize_f32_to_q8_0(&scratch.x_norm, &mut scratch.act_d_q8_0);
                }
                if qkv_acts.q8k {
                    quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
                }
            }

            // 2. SINGLE-BARRIER CONTIGUOUS QKV + QK-RMSNorm + RoPE + F16 KV-Cache Write!
            let gqa_mul = n_heads / n_kv;
            let inv_sqrt_hd = cfg.attn_scale;
            let seq_len = pos + 1;
            let w0 = cfg.attn_window_start(layer_idx, pos);
            let rope = self.rope_for(layer_idx);
            let kv_base_off = kv.offset(layer_idx, 0, pos);
            let kv_head_stride = kv.max_seq_len * hd;
            let act_d = &scratch.act_d;
            let act_d_q8_0 = &scratch.act_d_q8_0;
            let act_d_i8 = &scratch.act_d_i8;
            let attn_out_sync = &scratch.attn_out;
            let kv_sync = SyncKv(UnsafeCell::new(kv));

            let total_head_tasks = n_heads + if own_kv { 2 * n_kv } else { 0 };
            let q_sync = &scratch.q;

            pool.parallel_for(total_head_tasks, |_tid, h_task| {
                let mut head_buf = [0.0f32; MAX_HEAD_DIM];
                if let Some(ref wqkv) = layer.wqkv_merged {
                    let rg_base = h_task * groups_per_head;
                    for g in 0..groups_per_head {
                        let v4 = if qkv_acts.q8_0_for(wqkv) {
                            wqkv.gemv_row_group_q8_0(rg_base + g, act_d_q8_0)
                        } else {
                            wqkv.gemv_row_group(rg_base + g, act_d)
                        };
                        head_buf[g * 4..g * 4 + 4].copy_from_slice(&v4);
                    }
                } else if h_task < n_heads {
                    let rg_base = h_task * groups_per_head;
                    for g in 0..groups_per_head {
                        let v4 = if use_w158a8 {
                            layer.wq.gemv_row_group_w158a8(rg_base + g, act_d_i8)
                        } else if qkv_acts.q8_0_for(&layer.wq) {
                            layer.wq.gemv_row_group_q8_0(rg_base + g, act_d_q8_0)
                        } else {
                            layer.wq.gemv_row_group(rg_base + g, act_d)
                        };
                        head_buf[g * 4..g * 4 + 4].copy_from_slice(&v4);
                    }
                } else if h_task < n_heads + n_kv {
                    let hk = h_task - n_heads;
                    let rg_base = hk * groups_per_head;
                    for g in 0..groups_per_head {
                        let v4 = if use_w158a8 {
                            layer.wk.gemv_row_group_w158a8(rg_base + g, act_d_i8)
                        } else if qkv_acts.q8_0_for(&layer.wk) {
                            layer.wk.gemv_row_group_q8_0(rg_base + g, act_d_q8_0)
                        } else {
                            layer.wk.gemv_row_group(rg_base + g, act_d)
                        };
                        head_buf[g * 4..g * 4 + 4].copy_from_slice(&v4);
                    }
                } else {
                    let hv = h_task - n_heads - n_kv;
                    let rg_base = hv * groups_per_head;
                    for g in 0..groups_per_head {
                        let v4 = if use_w158a8 {
                            layer.wv.gemv_row_group_w158a8(rg_base + g, act_d_i8)
                        } else if qkv_acts.q8_0_for(&layer.wv) {
                            layer.wv.gemv_row_group_q8_0(rg_base + g, act_d_q8_0)
                        } else {
                            layer.wv.gemv_row_group(rg_base + g, act_d)
                        };
                        head_buf[g * 4..g * 4 + 4].copy_from_slice(&v4);
                    }
                }

                if h_task < n_heads {
                    if let Some(ref qb) = layer.norms.q_bias {
                        let b_slice = &qb[h_task * hd..(h_task + 1) * hd];
                        for j in 0..hd {
                            head_buf[j] += b_slice[j];
                        }
                    }
                    if let Some(ref qn) = layer.norms.q_norm {
                        rmsnorm_inplace(&mut head_buf[..hd], qn, cfg.rms_eps);
                    }
                    rope.apply_inplace(&mut head_buf[..hd], pos);
                    scale_query(&mut head_buf[..hd], cfg.q_temperature(pos));
                    unsafe {
                        let q_dst = &mut (&mut *q_sync.get())[h_task * hd..(h_task + 1) * hd];
                        q_dst.copy_from_slice(&head_buf[..hd]);
                    }
                } else if h_task < n_heads + n_kv {
                    let hk = h_task - n_heads;
                    if let Some(ref kb) = layer.norms.k_bias {
                        let b_slice = &kb[hk * hd..(hk + 1) * hd];
                        for j in 0..hd {
                            head_buf[j] += b_slice[j];
                        }
                    }
                    if let Some(ref kn) = layer.norms.k_norm {
                        rmsnorm_inplace(&mut head_buf[..hd], kn, cfg.rms_eps);
                    }
                    rope.apply_inplace(&mut head_buf[..hd], pos);
                    unsafe {
                        let kv_mut = &mut **kv_sync.get();
                        let off = kv_base_off + hk * kv_head_stride;
                        kv_mut.store_k(off, &head_buf[..hd]);
                    }
                } else {
                    let hv = h_task - n_heads - n_kv;
                    if let Some(ref vb) = layer.norms.v_bias {
                        let b_slice = &vb[hv * hd..(hv + 1) * hd];
                        for j in 0..hd {
                            head_buf[j] += b_slice[j];
                        }
                    }
                    if cfg.v_norm {
                        rmsnorm_inplace(&mut head_buf[..hd], &ONES[..hd], cfg.rms_eps);
                    }
                    unsafe {
                        let kv_mut = &mut **kv_sync.get();
                        let off = kv_base_off + hv * kv_head_stride;
                        kv_mut.store_v(off, &head_buf[..hd]);
                    }
                }
            });

            // Qwen3.5 output gates: the gate rows of `attn_q`, same activations as Q.
            if let Some(ref wg) = layer.w_qgate {
                scratch.qgate.resize(q_dim, 0.0);
                let gp = SyncPtrF32(scratch.qgate.as_mut_ptr());
                let groups = q_dim / 4;
                pool.parallel_for(groups.div_ceil(16), |_tid, t| {
                    for g in t * 16..(t * 16 + 16).min(groups) {
                        let v4 = if qkv_acts.q8_0_for(wg) { wg.gemv_row_group_q8_0(g, act_d_q8_0) } else { wg.gemv_row_group(g, act_d) };
                        unsafe { std::ptr::copy_nonoverlapping(v4.as_ptr(), gp.get().add(g * 4), 4) };
                    }
                });
            }
            let kv_ref: &KvCache = unsafe { *kv_sync.get() };
            unsafe {
                decode_attention(kv_ref, layer_idx, n_kv, gqa_mul, hd, w0, seq_len, inv_sqrt_hd, &*q_sync.get(), &mut *attn_out_sync.get(), pool);
            }

            if layer.w_qgate.is_some() {
                let attn_mut = unsafe { &mut (&mut *attn_out_sync.get())[..q_dim] };
                for (a, &g) in attn_mut.iter_mut().zip(&scratch.qgate[..q_dim]) {
                    *a *= 1.0 / (1.0 + (-g).exp());
                }
            }
            // 4. Optional BitNet `attn_sub_norm` + Output Projection `W_o * attn_out` + Residual Add onto `x`
            if let Some(ref sub_n) = layer.norms.attn_sub_norm {
                let attn_mut = unsafe { &mut (&mut *attn_out_sync.get())[..q_dim] };
                rmsnorm_inplace(attn_mut, sub_n, cfg.rms_eps);
            }
            let attn_slice = unsafe { &(&*attn_out_sync.get())[..q_dim] };
            let use_q8_0_wo = !use_w158a8 && layer.use_q8_0_wo();
            if use_w158a8 {
                scratch.act_q_i8.quantize_from_f32(attn_slice);
            } else if use_q8_0_wo {
                quantize_f32_to_q8_0(attn_slice, &mut scratch.act_q_q8_0);
            } else {
                quantize_f32_to_q8k(attn_slice, &mut scratch.act_q);
            }
            let act_q = &scratch.act_q;
            let act_q_q8_0 = &scratch.act_q_q8_0;
            let act_q_i8 = &scratch.act_q_i8;
            let proj_sync = &scratch.proj_tmp;
            let wo_groups = cfg.hidden_size / 4;
            let wo_step = 16usize; // 64 rows per micro-task
            let wo_tasks = (wo_groups + wo_step - 1) / wo_step;

            pool.parallel_for(wo_tasks, |_tid, task_idx| {
                let g_start = task_idx * wo_step;
                let g_end = (g_start + wo_step).min(wo_groups);
                for g in g_start..g_end {
                    let v4 = if use_w158a8 {
                        layer.wo.gemv_row_group_w158a8(g, act_q_i8)
                    } else if use_q8_0_wo {
                        layer.wo.gemv_row_group_q8_0(g, act_q_q8_0)
                    } else {
                        layer.wo.gemv_row_group(g, act_q)
                    };
                    unsafe {
                        (&mut *proj_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&v4);
                    }
                }
            });
            if let Some(ref pn) = layer.norms.post_attn_norm {
                rmsnorm_inplace(unsafe { &mut (&mut *proj_sync.get())[..cfg.hidden_size] }, pn, cfg.rms_eps);
            }
            let proj_out = unsafe { &*proj_sync.get() };
            for i in 0..cfg.hidden_size {
                scratch.x[i] += proj_out[i];
            }

        }
        profile::add(&profile::ATTN_NS, t_attn);
        let proj_sync = &scratch.proj_tmp;
        let t_ffn = profile::now();
        // 5. FFN RMSNorm + Activation Quantize
        rmsnorm(
            &scratch.x,
            &layer.norms.ffn_norm,
            cfg.rms_eps,
            &mut scratch.x_norm,
        );

        // 6. Mixture-of-experts vs BitNet exact `ReLU^2` Zero-Skipping vs Standard Dense SwiGLU FFN
        if let Some(ref moe) = layer.moe {
            let d = cfg.hidden_size;
            scratch.moe.ensure_input(1, d);
            scratch.moe.xn[..d].copy_from_slice(&scratch.x_norm);
            let proj = scratch.proj_tmp.get();
            unsafe {
                moe.forward(1, &scratch.x, &mut scratch.moe, (*proj).as_mut_ptr(), d, pool);
                if let Some(ref pn) = layer.norms.post_ffn_norm {
                    rmsnorm_inplace(&mut (&mut *proj)[..d], pn, cfg.rms_eps);
                }
                let out = &*proj;
                for i in 0..d {
                    scratch.x[i] += out[i];
                }
            }
        } else if let Some((ref up_rows, ref down_cols)) = layer.relu2_exact_ffn {
            scratch.act_d_i8.quantize_from_f32(&scratch.x_norm);
            let act_d_i8 = &scratch.act_d_i8;
            let gate_groups = ffn / 4;
            let g_step = 16usize;
            let g_tasks = (gate_groups + g_step - 1) / g_step;
            let ffn_sync = &scratch.ffn_hidden;

            // Fused W_gate + exact active-only W_up (`gate <= 0.0` skips W_up with 0.00000% loss!)
            pool.parallel_for(g_tasks, |_tid, t_idx| {
                let gs = t_idx * g_step;
                let ge = (gs + g_step).min(gate_groups);
                for g in gs..ge {
                    let vg = layer.w_gate.gemv_row_group_w158a8(g, act_d_i8);
                    let mut out4 = [0.0f32; 4];
                    for k in 0..4 {
                        if vg[k] > 0.0 {
                            let u = up_rows.dot_row_w158a8(g * 4 + k, act_d_i8);
                            out4[k] = (vg[k] * vg[k]) * u;
                        }
                    }
                    unsafe {
                        (&mut *ffn_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&out4);
                    }
                }
            });

            // `ffn_sub_norm` with the batched path's kernel, then collect the active columns
            // (zeros stay exact 0.0 and are skipped).
            if let Some(ref sub_n) = layer.norms.ffn_sub_norm {
                rmsnorm_inplace(unsafe { &mut *ffn_sync.get() }, sub_n, cfg.rms_eps);
            }
            let ffn_slice = unsafe { &(&*ffn_sync.get())[..ffn] };
            scratch.active_ffn_idx.clear();
            scratch.active_ffn_val.clear();
            for (m, &val) in ffn_slice.iter().enumerate() {
                if val != 0.0 {
                    scratch.active_ffn_idx.push(m);
                    scratch.active_ffn_val.push(val);
                }
            }
            if !scratch.active_ffn_idx.is_empty() {
                // W_down: one partial sum per fixed column range (`I2S_DOWN_RANGE`), ranges then
                // added in order. The batched kernel uses the same ranges, so decode, prefill and
                // speculative verify give the same bits, with any thread count.
                let d = cfg.hidden_size;
                let n_ranges = ffn.div_ceil(I2S_DOWN_RANGE);
                let partials_sync = &scratch.thread_partials;
                let act_idx = &scratch.active_ffn_idx;
                let act_val = &scratch.active_ffn_val;

                pool.parallel_for(n_ranges, |_tid, k| {
                    let lo = k * I2S_DOWN_RANGE;
                    let s = act_idx.partition_point(|&c| c < lo);
                    let e = act_idx.partition_point(|&c| c < lo + I2S_DOWN_RANGE);
                    let y_local = unsafe { &mut (&mut *partials_sync.get())[k * d..(k + 1) * d] };
                    y_local.fill(0.0);
                    let mut i = s;
                    while i + 4 <= e {
                        down_cols.axpy4_columns(
                            [act_idx[i], act_idx[i + 1], act_idx[i + 2], act_idx[i + 3]],
                            [act_val[i], act_val[i + 1], act_val[i + 2], act_val[i + 3]],
                            y_local,
                        );
                        i += 4;
                    }
                    while i < e {
                        down_cols.axpy_column(act_idx[i], act_val[i], y_local);
                        i += 1;
                    }
                });

                // Sum the ranges in order per output, then the residual add (as the batch path).
                let partials = unsafe { &*partials_sync.get() };
                let x_ptr = scratch.x.as_mut_ptr() as usize;
                let strip = 256usize;
                pool.parallel_for(d.div_ceil(strip), |_tid, si| {
                    let s0 = si * strip;
                    let s1 = (s0 + strip).min(d);
                    let x = unsafe { std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(s0), s1 - s0) };
                    for (i, xi) in x.iter_mut().enumerate() {
                        let mut t = 0.0f32;
                        for k in 0..n_ranges {
                            t += partials[k * d + s0 + i];
                        }
                        *xi += t;
                    }
                });
            }
        } else {
            let gu_acts = layer.gate_up_acts();
            if gu_acts.q8_0 {
                quantize_f32_to_q8_0(&scratch.x_norm, &mut scratch.act_d_q8_0);
            }
            if gu_acts.q8k {
                quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
            }
            let act_d = &scratch.act_d;
            let act_d_q8_0 = &scratch.act_d_q8_0;

            let gate_groups = ffn / 4;
            let g_step = 8usize;
            let g_tasks = (gate_groups + g_step - 1) / g_step;
            let ffn_sync = &scratch.ffn_hidden;

            pool.parallel_for(g_tasks, |_tid, t_idx| {
                let gs = t_idx * g_step;
                let ge = (gs + g_step).min(gate_groups);
                if let Some(ref gu_interleaved) = layer.w_gate_up_interleaved {
                    let cnt = ge - gs;
                    let base = t_idx * (2 * g_step);
                    for local_g in 0..cnt {
                        let (vg, vu) = if gu_acts.q8_0 {
                            (
                                gu_interleaved.gemv_row_group_q8_0(base + local_g, act_d_q8_0),
                                gu_interleaved.gemv_row_group_q8_0(base + cnt + local_g, act_d_q8_0),
                            )
                        } else {
                            (
                                gu_interleaved.gemv_row_group(base + local_g, act_d),
                                gu_interleaved.gemv_row_group(base + cnt + local_g, act_d),
                            )
                        };
                        let g = gs + local_g;
                        let out4 = gated4(cfg.is_relu2, cfg.gelu, vg, vu);
                        unsafe {
                            (&mut *ffn_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&out4);
                        }
                    }
                } else {
                    let mul = |m: &TiledMatrix, g: usize| {
                        if gu_acts.q8_0_for(m) { m.gemv_row_group_q8_0(g, act_d_q8_0) } else { m.gemv_row_group(g, act_d) }
                    };
                    for g in gs..ge {
                        let (vg, vu) = (mul(&layer.w_gate, g), mul(&layer.w_up, g));
                        let out4 = gated4(cfg.is_relu2, cfg.gelu, vg, vu);
                        unsafe {
                            (&mut *ffn_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&out4);
                        }
                    }
                }
            });

            if let Some(ref sub_n) = layer.norms.ffn_sub_norm {
                let ffn_mut = unsafe { &mut (&mut *ffn_sync.get())[..ffn] };
                rmsnorm_inplace(ffn_mut, sub_n, cfg.rms_eps);
            }
            let ffn_slice = unsafe { &(&*ffn_sync.get())[..ffn] };
            let use_q8_0_down = layer.use_q8_0_down();
            if use_q8_0_down {
                quantize_f32_to_q8_0(ffn_slice, &mut scratch.act_m_q8_0);
            } else {
                quantize_f32_to_q8k(ffn_slice, &mut scratch.act_m);
            }
            let act_m = &scratch.act_m;
            let act_m_q8_0 = &scratch.act_m_q8_0;

            let dn_groups = cfg.hidden_size / 4;
            let dn_step = 16usize;
            let dn_tasks = (dn_groups + dn_step - 1) / dn_step;

            pool.parallel_for(dn_tasks, |_tid, t_idx| {
                let gs = t_idx * dn_step;
                let ge = (gs + dn_step).min(dn_groups);
                for g in gs..ge {
                    let v4 = if use_q8_0_down {
                        layer.w_down.gemv_row_group_q8_0(g, act_m_q8_0)
                    } else {
                        layer.w_down.gemv_row_group(g, act_m)
                    };
                    unsafe {
                        (&mut *proj_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&v4);
                    }
                }
            });
            if let Some(ref pn) = layer.norms.post_ffn_norm {
                rmsnorm_inplace(unsafe { &mut (&mut *proj_sync.get())[..cfg.hidden_size] }, pn, cfg.rms_eps);
            }
            let dn_out = unsafe { &*proj_sync.get() };
            for i in 0..cfg.hidden_size {
                scratch.x[i] += dn_out[i];
            }
        }
        self.layer_tail(layer, layer_idx, &mut scratch.x, &scratch.ple_inp, &mut scratch.ple_tmp, Some(pool));
        profile::add(&profile::FFN_NS, t_ffn);
    }

    /// Gemma 4 end of a layer for one token: the per-layer embedding, then `layer_output_scale`.
    #[inline]
    fn layer_tail(
        &self,
        layer: &InMemoryLayer,
        l: usize,
        x: &mut [f32],
        ple_inp: &[f32],
        tmp: &mut Vec<f32>,
        pool: Option<&SubCorePool>,
    ) {
        if let Some(ref p) = layer.ple {
            let dim = self.cfg.ple_dim;
            let d = self.cfg.hidden_size;
            if tmp.len() < dim + d {
                tmp.resize(dim + d, 0.0);
            }
            let (t, y) = tmp.split_at_mut(dim);
            p.apply(x, &ple_inp[l * dim..(l + 1) * dim], self.cfg.rms_eps, t, y, pool);
        }
        if layer.out_scale != 1.0 {
            let s = layer.out_scale;
            for v in x.iter_mut() {
                *v *= s;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_streamed(
        &self,
        layer_idx: usize,
        norms: &LayerNorms,
        chunk: &[u8],
        layout: StreamLayerOffsets,
        pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
    ) {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let groups_per_head = hd / 4;
        let bpr_d = (cfg.hidden_size + 255) / 256;
        let bpr_q = (cfg.q_dim + 255) / 256;
        let bpr_m = (cfg.intermediate_size + 255) / 256;

        rmsnorm(&scratch.x, &norms.attn_norm, cfg.rms_eps, &mut scratch.x_norm);
        quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);

        let wqkv_bytes = &chunk[layout.off_wqkv..layout.off_wo];
        let wo_bytes = &chunk[layout.off_wo..layout.off_wgate];
        let wgate_bytes = &chunk[layout.off_wgate..layout.off_wup];
        let wup_bytes = &chunk[layout.off_wup..layout.off_wdown];
        let wdown_bytes = &chunk[layout.off_wdown..];

        let total_head_tasks = cfg.num_heads + 2 * cfg.num_kv_heads;
        let act_d = &scratch.act_d;
        let q_sync = &scratch.q;
        let kv_base_off = kv.offset(layer_idx, 0, pos);
        let kv_head_stride = kv.max_seq_len * hd;
        let kv_sync = SyncKv(UnsafeCell::new(kv));

        pool.parallel_for(total_head_tasks, |_tid, h_task| {
            let mut head_buf = [0.0f32; 256];
            let rg_base = h_task * groups_per_head;
            for g in 0..groups_per_head {
                let v4 = gemv_raw_q4_bytes(wqkv_bytes, bpr_d, rg_base + g, act_d);
                head_buf[g * 4..g * 4 + 4].copy_from_slice(&v4);
            }
            if h_task < cfg.num_heads {
                if let Some(ref qb) = norms.q_bias {
                    let b_slice = &qb[h_task * hd..(h_task + 1) * hd];
                    for j in 0..hd {
                        head_buf[j] += b_slice[j];
                    }
                }
                if let Some(ref qn) = norms.q_norm {
                    rmsnorm_inplace(&mut head_buf[..hd], qn, cfg.rms_eps);
                }
                self.rope_for(layer_idx).apply_inplace(&mut head_buf[..hd], pos);
                scale_query(&mut head_buf[..hd], cfg.q_temperature(pos));
                unsafe {
                    (&mut *q_sync.get())[h_task * hd..(h_task + 1) * hd]
                        .copy_from_slice(&head_buf[..hd]);
                }
            } else if h_task < cfg.num_heads + cfg.num_kv_heads {
                let hk = h_task - cfg.num_heads;
                if let Some(ref kb) = norms.k_bias {
                    let b_slice = &kb[hk * hd..(hk + 1) * hd];
                    for j in 0..hd {
                        head_buf[j] += b_slice[j];
                    }
                }
                if let Some(ref kn) = norms.k_norm {
                    rmsnorm_inplace(&mut head_buf[..hd], kn, cfg.rms_eps);
                }
                self.rope_for(layer_idx).apply_inplace(&mut head_buf[..hd], pos);
                unsafe {
                    let kv_mut = &mut **kv_sync.get();
                    let off = kv_base_off + hk * kv_head_stride;
                    kv_mut.store_k(off, &head_buf[..hd]);
                }
            } else {
                let hv = h_task - cfg.num_heads - cfg.num_kv_heads;
                if let Some(ref vb) = norms.v_bias {
                    let b_slice = &vb[hv * hd..(hv + 1) * hd];
                    for j in 0..hd {
                        head_buf[j] += b_slice[j];
                    }
                }
                unsafe {
                    let kv_mut = &mut **kv_sync.get();
                    let off = kv_base_off + hv * kv_head_stride;
                    kv_mut.store_v(off, &head_buf[..hd]);
                }
            }
        });

        let kv_ref: &KvCache = unsafe { *kv_sync.get() };
        let gqa_mul = cfg.num_heads / cfg.num_kv_heads;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let seq_len = pos + 1;
        let attn_out_sync = &scratch.attn_out;

        unsafe {
            decode_attention(kv_ref, layer_idx, cfg.num_kv_heads, gqa_mul, hd, 0, seq_len, inv_sqrt_hd, &*q_sync.get(), &mut *attn_out_sync.get(), pool);
        }

        let attn_slice = unsafe { &*attn_out_sync.get() };
        quantize_f32_to_q8k(attn_slice, &mut scratch.act_q);
        let act_q = &scratch.act_q;
        let proj_sync = &scratch.proj_tmp;
        let wo_groups = cfg.hidden_size / 4;
        let wo_step = 8usize;
        let wo_tasks = (wo_groups + wo_step - 1) / wo_step;
        pool.parallel_for(wo_tasks, |_tid, t_idx| {
            let gs = t_idx * wo_step;
            let ge = (gs + wo_step).min(wo_groups);
            for g in gs..ge {
                let v4 = gemv_raw_q4_bytes(wo_bytes, bpr_q, g, act_q);
                unsafe {
                    (&mut *proj_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&v4);
                }
            }
        });
        for i in 0..cfg.hidden_size {
            scratch.x[i] += unsafe { (&*proj_sync.get())[i] };
        }

        rmsnorm(&scratch.x, &norms.ffn_norm, cfg.rms_eps, &mut scratch.x_norm);
        quantize_f32_to_q8k(&scratch.x_norm, &mut scratch.act_d);
        let act_d = &scratch.act_d;

        let gate_groups = cfg.intermediate_size / 4;
        let g_step = 8usize;
        let g_tasks = (gate_groups + g_step - 1) / g_step;
        let ffn_sync = &scratch.ffn_hidden;
        pool.parallel_for(g_tasks, |_tid, t_idx| {
            let gs = t_idx * g_step;
            let ge = (gs + g_step).min(gate_groups);
            for g in gs..ge {
                let vg = gemv_raw_q4_bytes(wgate_bytes, bpr_d, g, act_d);
                let vu = gemv_raw_q4_bytes(wup_bytes, bpr_d, g, act_d);
                let out4 = [
                    silu(vg[0]) * vu[0],
                    silu(vg[1]) * vu[1],
                    silu(vg[2]) * vu[2],
                    silu(vg[3]) * vu[3],
                ];
                unsafe {
                    (&mut *ffn_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&out4);
                }
            }
        });

        quantize_f32_to_q8k(unsafe { &*ffn_sync.get() }, &mut scratch.act_m);
        let act_m = &scratch.act_m;
        pool.parallel_for(wo_tasks, |_tid, t_idx| {
            let gs = t_idx * wo_step;
            let ge = (gs + wo_step).min(wo_groups);
            for g in gs..ge {
                let v4 = gemv_raw_q4_bytes(wdown_bytes, bpr_m, g, act_m);
                unsafe {
                    (&mut *proj_sync.get())[g * 4..g * 4 + 4].copy_from_slice(&v4);
                }
            }
        });
        for i in 0..cfg.hidden_size {
            scratch.x[i] += unsafe { (&*proj_sync.get())[i] };
        }
    }

    fn forward_hidden_batch_inmem(
        &self,
        layers: &[InMemoryLayer],
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
    ) {
        let b = tokens.len();
        let d = self.cfg.hidden_size;
        // Layers after the last one with its own K/V (Gemma 4) store nothing, so only the last token,
        // whose hidden state is the result, runs through them.
        let own = self.cfg.layer_dims.iter().enumerate().filter(|(l, ld)| ld.kv_src == *l).map(|(l, _)| l + 1).max();
        let split = own.unwrap_or(0).saturating_sub(self.gpu_layers).clamp(1, layers.len().max(1)).min(layers.len());
        self.forward_hidden_batch_into_scratch(&layers[..split], tokens, start_pos, kv, scratch, pool);
        let last_off = (b - 1) * d;
        if split < layers.len() {
            if let Some(ref p) = self.ple {
                self.embed_into(tokens[b - 1], &mut scratch.x);
                scratch.ple_inp.resize(p.dim * p.n_layers, 0.0);
                if let Err(err) = p.token_inputs(tokens[b - 1], &scratch.x, &mut scratch.ple_inp, Some(pool)) {
                    eprintln!("[BeeBit] per-layer embedding read failed: {err}");
                }
            }
        }
        let last_hidden = unsafe { &scratch.batch.xs.as_slice()[last_off..last_off + d] };
        scratch.x.copy_from_slice(last_hidden);
        for (i, layer) in layers.iter().enumerate().skip(split) {
            self.run_layer_inmem(self.gpu_layers + i, layer, start_pos + b - 1, kv, scratch, pool);
        }
    }

    /// Runs `B` tokens simultaneously through all layers, reading each weight tile ONCE per
    /// layer instead of `B` times, with ZERO heap allocations via `scratch.batch` + thread-local
    /// temporaries and block-major contiguous activations!
    ///
    /// Final hidden states for token `bi` are written into `scratch.batch.xs[bi * d .. (bi + 1) * d]`.
    /// Attention is the same kernel as single-token decode, so speculative verification is
    /// bit-identical to normal generation.
    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_batch_into_scratch(
        &self,
        layers: &[InMemoryLayer],
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
    ) {
        pool.step(tokens.len(), self.moe_store.is_some(), || self.batch_pass(layers, tokens, start_pos, kv, scratch, pool));
    }

    fn batch_pass(
        &self,
        layers: &[InMemoryLayer],
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        pool: &SubCorePool,
    ) {
        let b = tokens.len();
        let cfg = &self.cfg;
        let d = cfg.hidden_size;
        let d_stride = if !cfg.is_relu2 && d % 1024 == 0 { d + 16 } else { d };
        let bpr_d = (d + 255) / 256;

        let use_w158a8 =
            cfg.is_relu2 && layers.first().is_some_and(|l| matches!(l.wq, TiledMatrix::I2S { .. }));
        let need_q8_0 = !use_w158a8 && layers.iter().any(InMemoryLayer::has_any_q8_0_weights);
        scratch.batch.ensure_capacity(cfg, b, use_w158a8, need_q8_0);

        let batch = &scratch.batch;
        let xs = &batch.xs;
        let q_batch = &batch.q_batch;
        let attn_batch = &batch.attn_batch;
        let proj_batch = &batch.proj_batch;
        let ffn_batch = &batch.ffn_batch;

        // 0. Dequantize token embeddings into contiguous `xs[bi * d .. (bi + 1) * d]`
        if b >= 16 {
            pool.parallel_for(b, |_tid, bi| {
                let dst = unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().add(bi * d), d) };
                self.embed_into(tokens[bi], dst);
            });
        } else {
            for (bi, &tok) in tokens.iter().enumerate() {
                let dst = unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().add(bi * d), d) };
                self.embed_into(tok, dst);
            }
        }

        if start_pos == 0 {
            kv.reset_recurrent();
        }
        if self.cfg.attn_out_gate && scratch.qgate.len() < b * cfg.q_dim {
            scratch.qgate.resize(b * cfg.q_dim, 0.0);
        }
        let qg_ptr = SyncPtrF32(scratch.qgate.as_mut_ptr());

        // 0a. Gemma 4 per-layer embedding inputs of every token.
        let ple_n = self.ple.as_ref().map_or(0, |p| p.dim * p.n_layers);
        if let Some(ref p) = self.ple {
            if scratch.ple_batch.len() < b * ple_n {
                scratch.ple_batch.resize(b * ple_n, 0.0);
            }
            let x0 = unsafe { std::slice::from_raw_parts(xs.as_mut_ptr() as *const f32, b * d) };
            let n_layers = self.gpu_layers + layers.len();
            if let Err(err) = p.batch_inputs(tokens, x0, n_layers, &mut scratch.ple_batch[..b * ple_n], pool) {
                eprintln!("[BeeBit] per-layer embedding read failed: {err}");
            }
        }
        let ple_batch = SyncPtrF32(scratch.ple_batch.as_mut_ptr());

        // 0b. Hybrid GPU+CPU split: run GPU layers `0..self.gpu_layers` first in ONE batched burst!
        if let Some(ref g_mtx) = self.gpu {
            let xs_mut = unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr(), b * d) };
            g_mtx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .forward_layers_batch(xs_mut, b, start_pos, true);
            if layers.is_empty() {
                return;
            }
        }

        // Helper: quantize `src` (length `bpr * 256`) and scatter into block-major `[blk * b + bi]`,
        // skipping plain or sub-block-transposed buffers when the consuming matrix doesn't read them.
        #[inline]
        fn quantize_scatter_q8k(
            src: &[f32],
            bi: usize,
            b: usize,
            bpr: usize,
            flat_ptr: *mut Q8KBlock,
            flat_t_ptr: *mut Q8KBlock,
            write_plain: bool,
            write_transposed: bool,
        ) {
            BATCH_Q8K_TMP.with(|qtmp_cell| {
                let mut qtmp = qtmp_cell.borrow_mut();
                if qtmp.len() < bpr {
                    qtmp.resize(bpr, Q8KBlock::default());
                }
                quantize_f32_to_q8k(src, &mut qtmp[..bpr]);
                for blk in 0..bpr {
                    unsafe {
                        let dst_idx = blk * b + bi;
                        if write_plain {
                            *flat_ptr.add(dst_idx) = qtmp[blk];
                        }
                        if write_transposed {
                            transpose_q8k_subblocks(&qtmp[blk], &mut *flat_t_ptr.add(dst_idx));
                        }
                    }
                }
            });
        }

        #[inline]
        fn quantize_scatter_q8_0(
            src: &[f32],
            bi: usize,
            b: usize,
            bpr: usize,
            flat_ptr: *mut Q8_0SuperBlock,
        ) {
            BATCH_Q8_0_TMP.with(|qtmp_cell| {
                let mut qtmp = qtmp_cell.borrow_mut();
                if qtmp.len() < bpr {
                    qtmp.resize(bpr, Q8_0SuperBlock::default());
                }
                quantize_f32_to_q8_0(src, &mut qtmp[..bpr]);
                for blk in 0..bpr {
                    unsafe {
                        *flat_ptr.add(blk * b + bi) = qtmp[blk];
                    }
                }
            });
        }

        let inv_sqrt_hd = cfg.attn_scale;
        // Prefill attention takes up to `ATTN_MAX_SETS` sets of 8 queries per K/V pass.
        let q_per_blk = 8 * ATTN_MAX_SETS;

        let d_groups = d / 4;
        let d_step = if b >= 256 { 8usize } else { 16usize };
        let d_tasks = (d_groups + d_step - 1) / d_step;

        if layers.iter().any(|l| l.moe.is_some()) {
            scratch.moe.ensure_input(b, d);
        }
        let moe_xn = SyncPtrF32(scratch.moe.xn.as_mut_ptr());

        for (l_local, layer) in layers.iter().enumerate() {
            let l = self.gpu_layers + l_local;
            let ld = *cfg.ld(l);
            let hd = ld.head_dim;
            let (n_heads, n_kv) = (ld.num_heads, ld.num_kv_heads);
            let q_dim = ld.q_dim();
            let m = ld.ffn;
            let m_stride = if !cfg.is_relu2 && m % 1024 == 0 { m + 16 } else { m };
            let bpr_q = (q_dim + 255) / 256;
            let bpr_m = (m + 255) / 256;
            let m_groups = m / 4;
            // Layers that reuse an earlier layer's K/V compute only Q.
            let own_kv = ld.kv_src == l;
            let total_head_tasks = n_heads + if own_kv { 2 * n_kv } else { 0 };
            let groups_per_head = hd / 4;
            let gqa_mul = n_heads / n_kv.max(1); // 0 / 1 for Gated DeltaNet layers
            let q_per_kv = b * gqa_mul;
            let blocks_per_kv = q_per_kv.div_ceil(q_per_blk);
            let layer_kv_base = kv.offset(l, 0, 0);
            let kv_head_stride = kv.max_seq_len * hd;
            let is_moe = layer.moe.is_some();
            let qkv_acts = layer.qkv_acts();
            let use_q8_0_wo = !use_w158a8 && layer.use_q8_0_wo();
            let gu_acts = layer.gate_up_acts();
            let use_q8_0_down = !use_w158a8 && layer.use_q8_0_down();
            let simd_avail = crate::simd::has_avx2_fma_f16c();
            let qkv_need_t = if let Some(ref m) = layer.wqkv_merged {
                m.needs_transposed_q8k()
            } else {
                layer.wq.needs_transposed_q8k()
                    || layer.wk.needs_transposed_q8k()
                    || layer.wv.needs_transposed_q8k()
            };
            let qkv_need_plain = if let Some(ref m) = layer.wqkv_merged {
                !m.needs_transposed_q8k() || !simd_avail
            } else {
                !layer.wq.needs_transposed_q8k()
                    || !layer.wk.needs_transposed_q8k()
                    || !layer.wv.needs_transposed_q8k()
                    || !simd_avail
            };
            let wo_need_t = layer.wo.needs_transposed_q8k();
            let wo_need_plain = !wo_need_t || !simd_avail;
            let gu_need_t = if let Some(ref gu) = layer.w_gate_up_interleaved {
                gu.needs_transposed_q8k()
            } else {
                layer.w_gate.needs_transposed_q8k() || layer.w_up.needs_transposed_q8k()
            };
            let gu_need_plain = if let Some(ref gu) = layer.w_gate_up_interleaved {
                !gu.needs_transposed_q8k() || !simd_avail
            } else {
                !layer.w_gate.needs_transposed_q8k()
                    || !layer.w_up.needs_transposed_q8k()
                    || !simd_avail
            };
            let dn_need_t = layer.w_down.needs_transposed_q8k();
            let dn_need_plain = !dn_need_t || !simd_avail;

            if let Some(ref g) = layer.gdn {
                // Qwen3.5 Gated DeltaNet mixer: batched projections, token-by-token recurrence.
                let dims = cfg.gdn.expect("Gated DeltaNet layer without dims");
                scratch.gdn_xn.resize(b * d, 0.0);
                for bi in 0..b {
                    let x_src = unsafe { std::slice::from_raw_parts(xs.as_mut_ptr().add(bi * d), d) };
                    rmsnorm(x_src, &layer.norms.attn_norm, cfg.rms_eps, &mut scratch.gdn_xn[bi * d..(bi + 1) * d]);
                }
                let out = unsafe { std::slice::from_raw_parts_mut(proj_batch.as_mut_ptr(), (b - 1) * d_stride + d) };
                g.forward(
                    &dims,
                    &scratch.gdn_xn,
                    b,
                    d,
                    kv.recurrent_state(l, dims.state_len()),
                    cfg.rms_eps,
                    out,
                    d_stride,
                    &mut scratch.gdn,
                    pool,
                );
            } else {
                // 1. Attention RMSNorm + Activation Quantize (parallel across tokens when b >= 8!)
                let prep_attn_tok = |bi: usize| {
                    BATCH_NORM_TMP.with(|nt_cell| {
                        let mut x_norm = nt_cell.borrow_mut();
                        if x_norm.len() < d {
                            x_norm.resize(d, 0.0);
                        }
                        let x_src = unsafe { std::slice::from_raw_parts(xs.as_mut_ptr().add(bi * d), d) };
                        rmsnorm(x_src, &layer.norms.attn_norm, cfg.rms_eps, &mut x_norm[..d]);
                        if use_w158a8 {
                            unsafe {
                                (&mut *batch.acts_d_i8.as_mut_ptr().add(bi))
                                    .quantize_from_f32(&x_norm[..d]);
                            }
                        } else {
                            if qkv_acts.q8_0 {
                                quantize_scatter_q8_0(
                                    &x_norm[..d],
                                    bi,
                                    b,
                                    bpr_d,
                                    unsafe { batch.acts_d_q8_0_flat.as_mut_ptr() },
                                );
                            }
                            if qkv_acts.q8k {
                                quantize_scatter_q8k(
                                    &x_norm[..d],
                                    bi,
                                    b,
                                    bpr_d,
                                    unsafe { batch.acts_d_flat.as_mut_ptr() },
                                    unsafe { batch.acts_d_t_flat.as_mut_ptr() },
                                    qkv_need_plain,
                                    qkv_need_t,
                                );
                            }
                        }
                    });
                };
                if b >= 8 {
                    pool.parallel_for(b, |_tid, bi| prep_attn_tok(bi));
                } else {
                    for bi in 0..b {
                        prep_attn_tok(bi);
                    }
                }

                // 2. Batched Fused QKV + QK-Norm + RoPE + F16 KV-Cache Write (zero heap allocs!)
                let kv_sync = SyncKv(UnsafeCell::new(kv));
                pool.parallel_for(total_head_tasks, |_tid, h_task| {
                    BATCH_HEAD_BUFS.with(|hb_cell| {
                        BATCH_OUT_TMP.with(|ot_cell| {
                            let mut head_bufs = hb_cell.borrow_mut();
                            if head_bufs.len() < b {
                                head_bufs.resize(b, [0.0f32; MAX_HEAD_DIM]);
                            }
                            let mut out_tmp = ot_cell.borrow_mut();
                            let need_out = groups_per_head * b;
                            if out_tmp.len() < need_out {
                                out_tmp.resize(need_out, [0.0f32; 4]);
                            }

                            let (mat, rg0) = if let Some(ref wqkv) = layer.wqkv_merged {
                                (wqkv, h_task * groups_per_head)
                            } else if h_task < n_heads {
                                (&layer.wq, h_task * groups_per_head)
                            } else if h_task < n_heads + n_kv {
                                (&layer.wk, (h_task - n_heads) * groups_per_head)
                            } else {
                                (&layer.wv, (h_task - n_heads - n_kv) * groups_per_head)
                            };

                            if use_w158a8 {
                                let acts_i8 = unsafe { &batch.acts_d_i8.as_slice()[..b] };
                                mat.gemm_row_groups_w158a8_batch(
                                    rg0,
                                    groups_per_head,
                                    acts_i8,
                                    &mut out_tmp[..need_out],
                                );
                            } else if qkv_acts.q8_0_for(mat) {
                                let acts_q8_0 = unsafe { &batch.acts_d_q8_0_flat.as_slice()[..bpr_d * b] };
                                mat.gemm_row_groups_batch_flat_q8_0(
                                    rg0,
                                    groups_per_head,
                                    b,
                                    acts_q8_0,
                                    &mut out_tmp[..need_out],
                                );
                            } else {
                                let acts_f = unsafe { &batch.acts_d_flat.as_slice()[..bpr_d * b] };
                                let acts_tf = unsafe { &batch.acts_d_t_flat.as_slice()[..bpr_d * b] };
                                mat.gemm_row_groups_batch_flat(
                                    rg0,
                                    groups_per_head,
                                    b,
                                    acts_f,
                                    acts_tf,
                                    &mut out_tmp[..need_out],
                                );
                            }

                            for g in 0..groups_per_head {
                                for bi in 0..b {
                                    head_bufs[bi][g * 4..g * 4 + 4]
                                        .copy_from_slice(&out_tmp[g * b + bi]);
                                }
                            }

                            for bi in 0..b {
                                let pos = start_pos + bi;
                                let kv_base = layer_kv_base + pos * hd;

                                if h_task < n_heads {
                                    if let Some(ref qb) = layer.norms.q_bias {
                                        let b_slice = &qb[h_task * hd..(h_task + 1) * hd];
                                        for j in 0..hd {
                                            head_bufs[bi][j] += b_slice[j];
                                        }
                                    }
                                    if let Some(ref qn) = layer.norms.q_norm {
                                        rmsnorm_inplace(&mut head_bufs[bi][..hd], qn, cfg.rms_eps);
                                    }
                                    self.rope_for(l).apply_inplace(&mut head_bufs[bi][..hd], pos);
                                    scale_query(&mut head_bufs[bi][..hd], cfg.q_temperature(pos));
                                    unsafe {
                                        let off = bi * q_dim + h_task * hd;
                                        std::ptr::copy_nonoverlapping(
                                            head_bufs[bi].as_ptr(),
                                            q_batch.as_mut_ptr().add(off),
                                            hd,
                                        );
                                    }
                                } else if h_task < n_heads + n_kv {
                                    let hk = h_task - n_heads;
                                    if let Some(ref kb) = layer.norms.k_bias {
                                        let b_slice = &kb[hk * hd..(hk + 1) * hd];
                                        for j in 0..hd {
                                            head_bufs[bi][j] += b_slice[j];
                                        }
                                    }
                                    if let Some(ref kn) = layer.norms.k_norm {
                                        rmsnorm_inplace(&mut head_bufs[bi][..hd], kn, cfg.rms_eps);
                                    }
                                    self.rope_for(l).apply_inplace(&mut head_bufs[bi][..hd], pos);
                                    unsafe {
                                        let kv_mut = &mut **kv_sync.get();
                                        let off = kv_base + hk * kv_head_stride;
                                        kv_mut.store_k(off, &head_bufs[bi][..hd]);
                                    }
                                } else {
                                    let hv = h_task - n_heads - n_kv;
                                    if let Some(ref vb) = layer.norms.v_bias {
                                        let b_slice = &vb[hv * hd..(hv + 1) * hd];
                                        for j in 0..hd {
                                            head_bufs[bi][j] += b_slice[j];
                                        }
                                    }
                                    if cfg.v_norm {
                                        rmsnorm_inplace(&mut head_bufs[bi][..hd], &ONES[..hd], cfg.rms_eps);
                                    }
                                    unsafe {
                                        let kv_mut = &mut **kv_sync.get();
                                        let off = kv_base + hv * kv_head_stride;
                                        kv_mut.store_v(off, &head_bufs[bi][..hd]);
                                    }
                                }
                            }
                        });
                    });
                });

                // Qwen3.5 output gates of every token.
                if let Some(ref wg) = layer.w_qgate {
                    let groups = q_dim / 4;
                    pool.parallel_for(groups.div_ceil(4), |_tid, t| {
                        let g0 = t * 4;
                        let n = 4.min(groups - g0);
                        BATCH_OUT_TMP.with(|ot_cell| {
                            let mut out_tmp = ot_cell.borrow_mut();
                            if out_tmp.len() < n * b {
                                out_tmp.resize(n * b, [0.0f32; 4]);
                            }
                            if qkv_acts.q8_0_for(wg) {
                                let acts_q8_0 = unsafe { &batch.acts_d_q8_0_flat.as_slice()[..bpr_d * b] };
                                wg.gemm_row_groups_batch_flat_q8_0(g0, n, b, acts_q8_0, &mut out_tmp[..n * b]);
                            } else {
                                let acts_f = unsafe { &batch.acts_d_flat.as_slice()[..bpr_d * b] };
                                let acts_tf = unsafe { &batch.acts_d_t_flat.as_slice()[..bpr_d * b] };
                                wg.gemm_row_groups_batch_flat(g0, n, b, acts_f, acts_tf, &mut out_tmp[..n * b]);
                            }
                            for j in 0..n {
                                for bi in 0..b {
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            out_tmp[j * b + bi].as_ptr(),
                                            qg_ptr.get().add(bi * q_dim + (g0 + j) * 4),
                                            4,
                                        );
                                    }
                                }
                            }
                        });
                    });
                }

                // 3. Causal Multi-Head Attention
                let t_pp_attn = profile::now();
                let kv_ref: &KvCache = unsafe { *kv_sync.get() };
                pool.parallel_for(n_kv * blocks_per_kv, |_tid, task| {
                    let hkv = task / blocks_per_kv;
                    let blk = task % blocks_per_kv;
                    let n_real = (q_per_kv - blk * q_per_blk).min(q_per_blk);

                  ATTN_QO.with(|qo_cell| {
                    let mut qo = qo_cell.borrow_mut();
                    if qo.len() < 2 * 8 * ATTN_MAX_SETS * hd {
                        qo.resize(2 * 8 * ATTN_MAX_SETS * hd, 0.0);
                    }
                    let (q8, out8) = qo.split_at_mut(8 * ATTN_MAX_SETS * hd);
                    let mut lens = [1usize; 8 * ATTN_MAX_SETS];
                    let mut starts = [0usize; 8 * ATTN_MAX_SETS];
                    let mut q_offs = [0usize; 8 * ATTN_MAX_SETS];
                    let q_all = unsafe { q_batch.as_slice() };
                    let nq = n_real;
                    for j in 0..nq {
                        let qi = blk * q_per_blk + j;
                        let bi = qi / gqa_mul;
                        let hq = hkv * gqa_mul + qi % gqa_mul;
                        let q_off = bi * q_dim + hq * hd;
                        q_offs[j] = q_off;
                        lens[j] = start_pos + bi + 1;
                        starts[j] = cfg.attn_window_start(l, start_pos + bi);
                        q8[j * hd..(j + 1) * hd].copy_from_slice(&q_all[q_off..q_off + hd]);
                    }
                    // Sliding window: skip the keys no query of this block sees.
                    let s0 = starts[..nq].iter().copied().min().unwrap_or(0);
                    for j in 0..nq {
                        lens[j] -= s0;
                        starts[j] -= s0;
                    }
                    let kv_off0 = layer_kv_base + hkv * kv_head_stride + s0 * hd;

                    ATTN_SCORES.with(|sc| {
                        kv_ref.attend(
                            &q8[..nq * hd],
                            &lens[..nq],
                            &starts[..nq],
                            kv_off0,
                            hd,
                            inv_sqrt_hd,
                            &mut sc.borrow_mut(),
                            &mut out8[..nq * hd],
                        )
                    });

                    for j in 0..n_real {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                out8.as_ptr().add(j * hd),
                                attn_batch.as_mut_ptr().add(q_offs[j]),
                                hd,
                            );
                        }
                    }
                  });
                });

                profile::add(&profile::PP_ATTN_NS, t_pp_attn);
                // 4. Optional BitNet `attn_sub_norm` + Quantize `attn_batch` -> Batched `W_o`
                let prep_wo_tok = |bi: usize| {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(attn_batch.as_mut_ptr().add(bi * q_dim), q_dim)
                    };
                    if layer.w_qgate.is_some() {
                        let gate = unsafe { std::slice::from_raw_parts(qg_ptr.get().add(bi * q_dim), q_dim) };
                        for (x, &g) in dst.iter_mut().zip(gate) {
                            *x *= 1.0 / (1.0 + (-g).exp());
                        }
                    }
                    if let Some(ref sub_n) = layer.norms.attn_sub_norm {
                        rmsnorm_inplace(dst, sub_n, cfg.rms_eps);
                    }
                    if use_w158a8 {
                        unsafe {
                            (&mut *batch.acts_q_i8.as_mut_ptr().add(bi)).quantize_from_f32(dst);
                        }
                    } else if use_q8_0_wo {
                        quantize_scatter_q8_0(
                            dst,
                            bi,
                            b,
                            bpr_q,
                            unsafe { batch.acts_q_q8_0_flat.as_mut_ptr() },
                        );
                    } else {
                        quantize_scatter_q8k(
                            dst,
                            bi,
                            b,
                            bpr_q,
                            unsafe { batch.acts_q_flat.as_mut_ptr() },
                            unsafe { batch.acts_q_t_flat.as_mut_ptr() },
                            wo_need_plain,
                            wo_need_t,
                        );
                    }
                };
                if b >= 8 {
                    pool.parallel_for(b, |_tid, bi| prep_wo_tok(bi));
                } else {
                    for bi in 0..b {
                        prep_wo_tok(bi);
                    }
                }

                pool.parallel_for(d_tasks, |_tid, t_idx| {
                    let gs = t_idx * d_step;
                    let ge = (gs + d_step).min(d_groups);
                    let n = ge - gs;
                    let need = n * b;
                    BATCH_OUT_TMP.with(|ot_cell| {
                        let mut out_tmp = ot_cell.borrow_mut();
                        if out_tmp.len() < need {
                            out_tmp.resize(need, [0.0f32; 4]);
                        }
                        if use_w158a8 {
                            let acts_q = unsafe { &batch.acts_q_i8.as_slice()[..b] };
                            layer
                                .wo
                                .gemm_row_groups_w158a8_batch(gs, n, acts_q, &mut out_tmp[..need]);
                        } else if use_q8_0_wo {
                            let acts_q8_0 = unsafe { &batch.acts_q_q8_0_flat.as_slice()[..bpr_q * b] };
                            layer.wo.gemm_row_groups_batch_flat_q8_0(
                                gs,
                                n,
                                b,
                                acts_q8_0,
                                &mut out_tmp[..need],
                            );
                        } else {
                            let acts_qf = unsafe { &batch.acts_q_flat.as_slice()[..bpr_q * b] };
                            let acts_qtf = unsafe { &batch.acts_q_t_flat.as_slice()[..bpr_q * b] };
                            layer.wo.gemm_row_groups_batch_flat(
                                gs,
                                n,
                                b,
                                acts_qf,
                                acts_qtf,
                                &mut out_tmp[..need],
                            );
                        }
                        for bi in 0..b {
                            let dst_base = unsafe { proj_batch.as_mut_ptr().add(bi * d_stride + gs * 4) };
                            for j in 0..n {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        out_tmp[j * b + bi].as_ptr(),
                                        dst_base.add(j * 4),
                                        4,
                                    );
                                }
                            }
                        }
                    });
                });

            }

            // 5. Fused Residual Add + FFN RMSNorm + Quantize (parallel when b >= 8!)
            let prep_ffn_tok = |bi: usize| {
                BATCH_NORM_TMP.with(|nt_cell| {
                    let mut x_norm = nt_cell.borrow_mut();
                    if x_norm.len() < d {
                        x_norm.resize(d, 0.0);
                    }
                    let x_mut =
                        unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().add(bi * d), d) };
                    let p_src =
                        unsafe { std::slice::from_raw_parts_mut(proj_batch.as_mut_ptr().add(bi * d_stride), d) };
                    if let Some(ref pn) = layer.norms.post_attn_norm {
                        rmsnorm_inplace(p_src, pn, cfg.rms_eps);
                    }
                    for i in 0..d {
                        x_mut[i] += p_src[i];
                    }
                    if is_moe {
                        let dst = unsafe { std::slice::from_raw_parts_mut(moe_xn.get().add(bi * d), d) };
                        rmsnorm(x_mut, &layer.norms.ffn_norm, cfg.rms_eps, dst);
                        return;
                    }
                    rmsnorm(x_mut, &layer.norms.ffn_norm, cfg.rms_eps, &mut x_norm[..d]);
                    if use_w158a8 {
                        unsafe {
                            (&mut *batch.acts_d_i8.as_mut_ptr().add(bi))
                                .quantize_from_f32(&x_norm[..d]);
                        }
                    } else {
                        if gu_acts.q8_0 {
                            quantize_scatter_q8_0(
                                &x_norm[..d],
                                bi,
                                b,
                                bpr_d,
                                unsafe { batch.acts_d_q8_0_flat.as_mut_ptr() },
                            );
                        }
                        if gu_acts.q8k {
                            quantize_scatter_q8k(
                                &x_norm[..d],
                                bi,
                                b,
                                bpr_d,
                                unsafe { batch.acts_d_flat.as_mut_ptr() },
                                unsafe { batch.acts_d_t_flat.as_mut_ptr() },
                                gu_need_plain,
                                gu_need_t,
                            );
                        }
                    }
                });
            };
            if b >= 8 {
                pool.parallel_for(b, |_tid, bi| prep_ffn_tok(bi));
            } else {
                for bi in 0..b {
                    prep_ffn_tok(bi);
                }
            }

            // 6. Batched FFN: mixture of experts, BitNet exact `ReLU^2` Zero-Skipping, or Dense SwiGLU
            if let Some(ref moe) = layer.moe {
                unsafe {
                    let x = std::slice::from_raw_parts(xs.as_mut_ptr(), b * d);
                    moe.forward(b, x, &mut scratch.moe, proj_batch.as_mut_ptr(), d_stride, pool)
                };
            } else if let Some((ref up_rows, ref down_cols)) = layer.relu2_exact_ffn {
                let m_step = 16usize;
                let m_tasks = (m_groups + m_step - 1) / m_step;
                let acts_i8 = unsafe { &batch.acts_d_i8.as_slice()[..b] };

                pool.parallel_for(m_tasks, |_tid, t_idx| {
                    let gs = t_idx * m_step;
                    let ge = (gs + m_step).min(m_groups);
                    let cnt = ge - gs;
                    let need = cnt * b;
                    BATCH_OUT_TMP.with(|ot_cell| {
                        let mut vg = ot_cell.borrow_mut();
                        if vg.len() < need {
                            vg.resize(need, [0.0f32; 4]);
                        }
                        layer.w_gate.gemm_row_groups_w158a8_batch(
                            gs,
                            cnt,
                            acts_i8,
                            &mut vg[..need],
                        );

                        let mut active_toks = [0usize; 128];
                        let mut u_vals = [0.0f32; 128];
                        let ffn_ptr = unsafe { ffn_batch.as_mut_ptr() };

                        for j in 0..cnt {
                            let g = gs + j;
                            for k in 0..4 {
                                let r = g * 4 + k;
                                let mut n_act = 0usize;
                                for bi in 0..b {
                                    let gv = vg[j * b + bi][k];
                                    if gv > 0.0 {
                                        active_toks[n_act] = bi;
                                        n_act += 1;
                                    } else {
                                        unsafe {
                                            *ffn_ptr.add(bi * m + r) = 0.0;
                                        }
                                    }
                                }
                                if n_act > 0 {
                                    up_rows.dot_row_w158a8_active(
                                        r,
                                        acts_i8,
                                        &active_toks[..n_act],
                                        &mut u_vals[..n_act],
                                    );
                                    for idx in 0..n_act {
                                        let bi = active_toks[idx];
                                        let gv = vg[j * b + bi][k];
                                        unsafe {
                                            *ffn_ptr.add(bi * m + r) = (gv * gv) * u_vals[idx];
                                        }
                                    }
                                }
                            }
                        }
                    });
                });

                // Exact `ffn_sub_norm` per token (zeros stay exact 0.0!)
                if let Some(ref sub_n) = layer.norms.ffn_sub_norm {
                    let norm_tok = |bi: usize| {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ffn_batch.as_mut_ptr().add(bi * m), m)
                        };
                        rmsnorm_inplace(dst, sub_n, cfg.rms_eps);
                    };
                    if b >= 8 {
                        pool.parallel_for(b, |_tid, bi| norm_tok(bi));
                    } else {
                        for bi in 0..b {
                            norm_tok(bi);
                        }
                    }
                }

                // Exact sparse `ColumnMajorI2S` W_down across disjoint 128-row output strips
                // (`chunk_step = 4` -> 20 balanced tasks for d=2560, 16 KB L1 tile handles 32 tokens in 1 pass!).
                let n_chunks = d / 32;
                let chunk_step = 4usize;
                let strip_tasks = (n_chunks + chunk_step - 1) / chunk_step;
                let ffn_slice = unsafe { &ffn_batch.as_slice()[..b * m] };
                pool.parallel_for(strip_tasks, |_tid, t_idx| {
                    let cs = t_idx * chunk_step;
                    let ce = (cs + chunk_step).min(n_chunks);
                    unsafe {
                        down_cols.gemm_sparse_strip_raw(
                            cs,
                            ce,
                            ffn_slice,
                            b,
                            proj_batch.as_mut_ptr(),
                        );
                    }
                });
            } else {
                // Standard Dense SwiGLU Gate + Up
                let acts_df = unsafe { &batch.acts_d_flat.as_slice()[..bpr_d * b] };
                let acts_dtf = unsafe { &batch.acts_d_t_flat.as_slice()[..bpr_d * b] };
                let acts_dq8 = if gu_acts.q8_0 {
                    unsafe { &batch.acts_d_q8_0_flat.as_slice()[..bpr_d * b] }
                } else {
                    &[]
                };

                if let Some(ref gu_interleaved) = layer.w_gate_up_interleaved {
                    // Interleaved in 8-group strips: combine `k_strips = 2` strips (32 row groups!)
                    // into ONE GEMM call for 2x higher L1d activation reuse and zero heap allocs!
                    let strip_g = 8usize;
                    let n_strips = (m_groups + strip_g - 1) / strip_g;
                    let k_strips = if b >= 256 { 1usize } else { 2usize };
                    let n_tasks = (n_strips + k_strips - 1) / k_strips;

                    pool.parallel_for(n_tasks, |_tid, t_idx| {
                        let s0 = t_idx * k_strips;
                        let s_end = (s0 + k_strips).min(n_strips);
                        let num_s = s_end - s0;
                        // All full 8-group strips except possibly last if m_groups % 8 != 0
                        let base_rg = s0 * (2 * strip_g);
                        let total_g_orig = ((s_end * strip_g).min(m_groups)) - (s0 * strip_g);
                        let total_rg = 2 * total_g_orig;
                        let need = total_rg * b;

                        BATCH_OUT_TMP.with(|ot_cell| {
                            let mut both = ot_cell.borrow_mut();
                            if both.len() < need {
                                both.resize(need, [0.0f32; 4]);
                            }
                            if gu_acts.q8_0 {
                                gu_interleaved.gemm_row_groups_batch_flat_q8_0(
                                    base_rg,
                                    total_rg,
                                    b,
                                    acts_dq8,
                                    &mut both[..need],
                                );
                            } else {
                                gu_interleaved.gemm_row_groups_batch_flat(
                                    base_rg,
                                    total_rg,
                                    b,
                                    acts_df,
                                    acts_dtf,
                                    &mut both[..need],
                                );
                            }
                            let mut local_rg = 0usize;
                            for ls in 0..num_s {
                                let gs = (s0 + ls) * strip_g;
                                let cnt = (m_groups - gs).min(strip_g);
                                let g_off = local_rg * b;
                                let u_off = (local_rg + cnt) * b;
                                let n_floats = cnt * b * 4;
                                unsafe {
                                    let g_f32 = std::slice::from_raw_parts_mut(
                                        both.as_mut_ptr().add(g_off) as *mut f32,
                                        n_floats,
                                    );
                                    let u_f32 = std::slice::from_raw_parts(
                                        both.as_ptr().add(u_off) as *const f32,
                                        n_floats,
                                    );
                                    if cfg.is_relu2 {
                                        relu2_mul_inplace_f32(g_f32, u_f32);
                                    } else if cfg.gelu {
                                        crate::simd::gelu_mul_inplace_f32(g_f32, u_f32);
                                    } else {
                                        silu_mul_inplace_f32(g_f32, u_f32);
                                    }
                                }
                                for bi in 0..b {
                                    let dst_base = unsafe { ffn_batch.as_mut_ptr().add(bi * m_stride + gs * 4) };
                                    for j in 0..cnt {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                both[g_off + j * b + bi].as_ptr(),
                                                dst_base.add(j * 4),
                                                4,
                                            );
                                        }
                                    }
                                }
                                local_rg += 2 * cnt;
                            }
                        });
                    });
                } else {
                    let m_step = 16usize;
                    let m_tasks = (m_groups + m_step - 1) / m_step;
                    pool.parallel_for(m_tasks, |_tid, t_idx| {
                        let gs = t_idx * m_step;
                        let ge = (gs + m_step).min(m_groups);
                        let cnt = ge - gs;
                        let half = cnt * b;
                        let need = 2 * half;
                        BATCH_OUT_TMP.with(|ot_cell| {
                            let mut both = ot_cell.borrow_mut();
                            if both.len() < need {
                                both.resize(need, [0.0f32; 4]);
                            }
                            let (vg, vu) = both[..need].split_at_mut(half);
                            for (w, out) in [(&layer.w_gate, &mut *vg), (&layer.w_up, &mut *vu)] {
                                if gu_acts.q8_0_for(w) {
                                    w.gemm_row_groups_batch_flat_q8_0(gs, cnt, b, acts_dq8, out);
                                } else {
                                    w.gemm_row_groups_batch_flat(gs, cnt, b, acts_df, acts_dtf, out);
                                }
                            }
                            unsafe {
                                let n_floats = half * 4;
                                let g_f32 = std::slice::from_raw_parts_mut(vg.as_mut_ptr() as *mut f32, n_floats);
                                let u_f32 = std::slice::from_raw_parts(vu.as_ptr() as *const f32, n_floats);
                                if cfg.is_relu2 {
                                    relu2_mul_inplace_f32(g_f32, u_f32);
                                } else if cfg.gelu {
                                    crate::simd::gelu_mul_inplace_f32(g_f32, u_f32);
                                } else {
                                    silu_mul_inplace_f32(g_f32, u_f32);
                                }
                            }
                            for bi in 0..b {
                                let dst_base = unsafe { ffn_batch.as_mut_ptr().add(bi * m_stride + gs * 4) };
                                for j in 0..cnt {
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            vg[j * b + bi].as_ptr(),
                                            dst_base.add(j * 4),
                                            4,
                                        );
                                    }
                                }
                            }
                        });
                    });
                }

                // Batched `ffn_sub_norm` + Quantize + Transpose -> Batched `W_down`
                let prep_dn_tok = |bi: usize| {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(ffn_batch.as_mut_ptr().add(bi * m_stride), m)
                    };
                    if let Some(ref sub_n) = layer.norms.ffn_sub_norm {
                        rmsnorm_inplace(dst, sub_n, cfg.rms_eps);
                    }
                    if use_q8_0_down {
                        quantize_scatter_q8_0(
                            dst,
                            bi,
                            b,
                            bpr_m,
                            unsafe { batch.acts_m_q8_0_flat.as_mut_ptr() },
                        );
                    } else {
                        quantize_scatter_q8k(
                            dst,
                            bi,
                            b,
                            bpr_m,
                            unsafe { batch.acts_m_flat.as_mut_ptr() },
                            unsafe { batch.acts_m_t_flat.as_mut_ptr() },
                            dn_need_plain,
                            dn_need_t,
                        );
                    }
                };
                if b >= 8 {
                    pool.parallel_for(b, |_tid, bi| prep_dn_tok(bi));
                } else {
                    for bi in 0..b {
                        prep_dn_tok(bi);
                    }
                }

                let acts_mf = unsafe { &batch.acts_m_flat.as_slice()[..bpr_m * b] };
                let acts_mtf = unsafe { &batch.acts_m_t_flat.as_slice()[..bpr_m * b] };
                let acts_mq8 = if use_q8_0_down {
                    unsafe { &batch.acts_m_q8_0_flat.as_slice()[..bpr_m * b] }
                } else {
                    &[]
                };
                pool.parallel_for(d_tasks, |_tid, t_idx| {
                    let gs = t_idx * d_step;
                    let ge = (gs + d_step).min(d_groups);
                    let n = ge - gs;
                    let need = n * b;
                    BATCH_OUT_TMP.with(|ot_cell| {
                        let mut out_tmp = ot_cell.borrow_mut();
                        if out_tmp.len() < need {
                            out_tmp.resize(need, [0.0f32; 4]);
                        }
                        if use_q8_0_down {
                            layer.w_down.gemm_row_groups_batch_flat_q8_0(
                                gs,
                                n,
                                b,
                                acts_mq8,
                                &mut out_tmp[..need],
                            );
                        } else {
                            layer.w_down.gemm_row_groups_batch_flat(
                                gs,
                                n,
                                b,
                                acts_mf,
                                acts_mtf,
                                &mut out_tmp[..need],
                            );
                        }
                        for bi in 0..b {
                            let dst_base = unsafe { proj_batch.as_mut_ptr().add(bi * d_stride + gs * 4) };
                            for j in 0..n {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        out_tmp[j * b + bi].as_ptr(),
                                        dst_base.add(j * 4),
                                        4,
                                    );
                                }
                            }
                        }
                    });
                });
            }

            // 7. Residual Add onto `xs` (parallel when b >= 8!)
            let add_res_tok = |bi: usize| {
                let x_mut =
                    unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().add(bi * d), d) };
                let p_src =
                    unsafe { std::slice::from_raw_parts_mut(proj_batch.as_mut_ptr().add(bi * d_stride), d) };
                if let Some(ref pn) = layer.norms.post_ffn_norm {
                    rmsnorm_inplace(p_src, pn, cfg.rms_eps);
                }
                for i in 0..d {
                    x_mut[i] += p_src[i];
                }
                if layer.ple.is_none() && layer.out_scale != 1.0 {
                    x_mut.iter_mut().for_each(|v| *v *= layer.out_scale);
                }
            };
            if b >= 8 {
                pool.parallel_for(b, |_tid, bi| add_res_tok(bi));
            } else {
                for bi in 0..b {
                    add_res_tok(bi);
                }
            }
            if let Some(ref p) = layer.ple {
                // Groups of tokens share one pass over the layer's projections.
                let step = 16usize.min(b.div_ceil(pool.num_threads()).next_multiple_of(4));
                pool.parallel_for(b.div_ceil(step), |_tid, t| {
                    let t0 = t * step;
                    let n = step.min(b - t0);
                    // SAFETY: each task owns the hidden states of its tokens.
                    let x = unsafe { std::slice::from_raw_parts_mut(xs.as_mut_ptr().add(t0 * d), n * d) };
                    let inp = unsafe {
                        std::slice::from_raw_parts(ple_batch.get().add(t0 * ple_n + l * cfg.ple_dim), (n - 1) * ple_n + cfg.ple_dim)
                    };
                    BATCH_PLE_TMP.with(|tmp| p.apply_batch(x, n, inp, ple_n, cfg.rms_eps, &mut tmp.borrow_mut()));
                    if layer.out_scale != 1.0 {
                        x.iter_mut().for_each(|v| *v *= layer.out_scale);
                    }
                });
            }
        }
    }
}

/// Attention of one decoded token: every query head over keys `w0..seq_len` of its KV head. Query
/// heads that share a KV head go together, so its K/V stream is read once for all of them.
#[allow(clippy::too_many_arguments)]
fn decode_attention(
    kv: &KvCache,
    layer: usize,
    n_kv: usize,
    gqa_mul: usize,
    hd: usize,
    w0: usize,
    seq_len: usize,
    scale: f32,
    q: &[f32],
    out: &mut [f32],
    pool: &SubCorePool,
) {
    let group = attn_group_size(n_kv, gqa_mul, pool.num_threads());
    let parts = gqa_mul.div_ceil(group);
    assert!(q.len() >= n_kv * gqa_mul * hd && out.len() >= n_kv * gqa_mul * hd);
    let out = SyncPtrF32(out.as_mut_ptr());
    pool.parallel_for(n_kv * parts, |_tid, task| {
        let hkv = task / parts;
        let h0 = hkv * gqa_mul + (task % parts) * group;
        let nq = group.min((hkv + 1) * gqa_mul - h0);
        // SAFETY: every task writes the outputs of its own query heads.
        let out = unsafe { std::slice::from_raw_parts_mut(out.get().add(h0 * hd), nq * hd) };
        ATTN_SCORES.with(|sc| {
            kv.attend(
                &q[h0 * hd..(h0 + nq) * hd],
                &[seq_len - w0; ATTN_MULTI_MAX_Q][..nq],
                &[0; ATTN_MULTI_MAX_Q][..nq],
                kv.offset(layer, hkv, w0),
                hd,
                scale,
                &mut sc.borrow_mut(),
                out,
            )
        });
    });
}

/// Most query heads one decode attention task handles.
const ATTN_MULTI_MAX_Q: usize = 16;

/// How many query heads of one KV head a decode task handles: all of them (the K/V stream is then
/// read once), or fewer when that would leave threads idle.
fn attn_group_size(n_kv: usize, gqa_mul: usize, threads: usize) -> usize {
    let mut parts = gqa_mul.div_ceil(ATTN_MULTI_MAX_Q).max(1);
    while parts < gqa_mul && (n_kv * parts) % threads != 0 && n_kv * parts < 2 * threads {
        parts += 1;
    }
    gqa_mul.div_ceil(parts).max(1)
}

fn read_layer_norms(
    gguf: &GgufFile,
    file: &mut File,
    l: usize,
    cfg: &ModelConfig,
) -> io::Result<LayerNorms> {
    let check_len = |name: &str, v: Vec<f32>, expected: usize| -> io::Result<Vec<f32>> {
        if v.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tensor {name} length {} != expected {expected}", v.len()),
            ));
        }
        Ok(v)
    };
    let read_opt = |gguf: &GgufFile, file: &mut File, name: String, expected: usize| -> io::Result<Option<Vec<f32>>> {
        if gguf.tensors.contains_key(&name) {
            let v = gguf.read_tensor_f32(file, &name)?;
            Ok(Some(check_len(&name, v, expected)?))
        } else {
            Ok(None)
        }
    };

    let an_name = format!("blk.{l}.attn_norm.weight");
    let fn_name = format!("blk.{l}.ffn_norm.weight");
    let attn_norm = check_len(&an_name, gguf.read_tensor_f32(file, &an_name)?, cfg.hidden_size)?;
    // Qwen3.5 names its pre-FFN norm `post_attention_norm` and has no `ffn_norm`.
    let pan_name = format!("blk.{l}.post_attention_norm.weight");
    let pre_ffn_is_post_attn = !gguf.tensors.contains_key(&fn_name) && gguf.tensors.contains_key(&pan_name);
    let fn_name = if pre_ffn_is_post_attn { pan_name } else { fn_name };
    let ffn_norm = check_len(&fn_name, gguf.read_tensor_f32(file, &fn_name)?, cfg.hidden_size)?;
    let ld = cfg.ld(l);
    let q_norm = read_opt(gguf, file, format!("blk.{l}.attn_q_norm.weight"), ld.head_dim)?;
    let k_norm = read_opt(gguf, file, format!("blk.{l}.attn_k_norm.weight"), ld.head_dim)?;
    let q_bias = read_opt(gguf, file, format!("blk.{l}.attn_q.bias"), ld.q_dim())?;
    let k_bias = read_opt(gguf, file, format!("blk.{l}.attn_k.bias"), ld.kv_dim())?;
    let v_bias = read_opt(gguf, file, format!("blk.{l}.attn_v.bias"), ld.kv_dim())?;
    let attn_sub_norm = read_opt(gguf, file, format!("blk.{l}.attn_sub_norm.weight"), ld.q_dim())?;
    let ffn_sub_norm = read_opt(gguf, file, format!("blk.{l}.ffn_sub_norm.weight"), ld.ffn)?;
    let post_attn_norm = if pre_ffn_is_post_attn {
        None
    } else {
        read_opt(gguf, file, format!("blk.{l}.post_attention_norm.weight"), cfg.hidden_size)?
    };
    let post_ffn_norm = read_opt(gguf, file, format!("blk.{l}.post_ffw_norm.weight"), cfg.hidden_size)?;
    Ok(LayerNorms {
        attn_norm,
        q_norm,
        k_norm,
        q_bias,
        k_bias,
        v_bias,
        attn_sub_norm,
        ffn_norm,
        ffn_sub_norm,
        post_attn_norm,
        post_ffn_norm,
    })
}

fn load_tiled(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    prefer_q4: bool,
) -> io::Result<TiledMatrix> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
    let raw = gguf.read_tensor_bytes(file, name)?;
    Ok(TiledMatrix::from_gguf_raw(
        &raw,
        info.ggml_type,
        info.rows(),
        info.cols(),
        prefer_q4,
    ))
}

/// Rows `r0..r1` of a row-major GGUF weight (a part of a fused tensor such as `attn_qkv`).
fn load_tiled_rows(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    r0: usize,
    r1: usize,
    prefer_q4: bool,
) -> io::Result<TiledMatrix> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
    let rows = info.rows();
    if r0 >= r1 || r1 > rows {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: rows {r0}..{r1} outside 0..{rows}"),
        ));
    }
    let raw = gguf.read_tensor_bytes(file, name)?;
    let row_bytes = raw.len() / rows;
    Ok(TiledMatrix::from_gguf_raw(
        &raw[r0 * row_bytes..r1 * row_bytes],
        info.ggml_type,
        r1 - r0,
        info.cols(),
        prefer_q4,
    ))
}

/// Rows `ranges` (in order) of a row-major GGUF weight, as one matrix.
fn load_tiled_row_ranges(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    ranges: impl Iterator<Item = std::ops::Range<usize>>,
    prefer_q4: bool,
) -> io::Result<TiledMatrix> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
    let rows = info.rows();
    let raw = gguf.read_tensor_bytes(file, name)?;
    let row_bytes = raw.len() / rows;
    let mut picked = Vec::new();
    let mut n = 0usize;
    for r in ranges {
        if r.start >= r.end || r.end > rows {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name}: rows {r:?} outside 0..{rows}")));
        }
        picked.extend_from_slice(&raw[r.start * row_bytes..r.end * row_bytes]);
        n += r.end - r.start;
    }
    Ok(TiledMatrix::from_gguf_raw(&picked, info.ggml_type, n, info.cols(), prefer_q4))
}

fn load_tiled_q4_stream(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
) -> io::Result<TiledMatrix> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
    let raw = gguf.read_tensor_bytes(file, name)?;
    Ok(TiledMatrix::pack_q4_from_raw(
        &raw,
        info.ggml_type,
        info.rows(),
        info.cols(),
    ))
}

#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Builds a 64-byte cache-aligned `.beestream` validation header containing magic, format version,
/// model geometry, source GGUF size, and an FNV-1a content fingerprint over the GGUF tensor table
/// plus the first and last 64 KiB of the GGUF file (prevents stale cache reuse on modified models).
fn build_beestream_header(
    gguf: &GgufFile,
    file: &mut File,
    cfg: &ModelConfig,
    layer_chunk_bytes: usize,
) -> io::Result<[u8; BEESTREAM_HEADER_BYTES]> {
    let file_size = file.metadata()?.len();
    let mut fp = 0xCBF2_9CE4_8422_2325u64;
    fp = fnv1a_update(fp, &file_size.to_le_bytes());
    fp = fnv1a_update(fp, &(gguf.tensors.len() as u64).to_le_bytes());

    let mut tensor_keys: Vec<&String> = gguf.tensors.keys().collect();
    tensor_keys.sort();
    for key in tensor_keys {
        let t = &gguf.tensors[key];
        fp = fnv1a_update(fp, key.as_bytes());
        fp = fnv1a_update(fp, &(t.ggml_type as u32).to_le_bytes());
        fp = fnv1a_update(fp, &t.rel_offset.to_le_bytes());
        for &dim in &t.dims {
            fp = fnv1a_update(fp, &dim.to_le_bytes());
        }
    }

    // Hash first 64 KiB and last 64 KiB of the GGUF file so weight/metadata edits invalidate the cache
    let sample_len = (64 * 1024usize).min(file_size as usize);
    let mut sample = vec![0u8; sample_len];
    if sample_len > 0 {
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut sample)?;
        fp = fnv1a_update(fp, &sample);
        if file_size as usize > sample_len {
            file.seek(SeekFrom::Start(file_size - sample_len as u64))?;
            file.read_exact(&mut sample)?;
            fp = fnv1a_update(fp, &sample);
        }
    }

    let mut hdr = [0u8; BEESTREAM_HEADER_BYTES];
    hdr[0..8].copy_from_slice(BEESTREAM_MAGIC);
    hdr[8..12].copy_from_slice(&BEESTREAM_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&(cfg.num_layers as u32).to_le_bytes());
    hdr[16..20].copy_from_slice(&(cfg.hidden_size as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&(cfg.intermediate_size as u32).to_le_bytes());
    hdr[24..28].copy_from_slice(&(cfg.q_dim as u32).to_le_bytes());
    hdr[28..32].copy_from_slice(&(cfg.kv_dim as u32).to_le_bytes());
    hdr[32..40].copy_from_slice(&file_size.to_le_bytes());
    hdr[40..48].copy_from_slice(&fp.to_le_bytes());
    hdr[48..56].copy_from_slice(&(layer_chunk_bytes as u64).to_le_bytes());
    Ok(hdr)
}

fn verify_beestream_cache(
    pack_path: &Path,
    expected_file_size: u64,
    expected_header: &[u8; BEESTREAM_HEADER_BYTES],
) -> bool {
    let Ok(mut f) = File::open(pack_path) else {
        return false;
    };
    let Ok(meta) = f.metadata() else {
        return false;
    };
    if meta.len() != expected_file_size {
        return false;
    }
    let mut on_disk = [0u8; BEESTREAM_HEADER_BYTES];
    if f.read_exact(&mut on_disk).is_err() {
        return false;
    }
    &on_disk == expected_header
}

/// Decides whether a MoE model keeps its routed experts in RAM (the default, unchanged path)
/// or reads them from the GGUF on demand through an LRU cache.
///
/// The budget is `--ram-budget-mb` when given, otherwise the free RAM minus a reserve. Experts
/// are streamed only when the whole model would not fit; `BEEBIT_MOE_STREAM=1` forces it and
/// `BEEBIT_MOE_CACHE_MB` sets the cache size.
fn moe_expert_store(
    gguf: &GgufFile,
    p: &MoeParams,
    num_layers: usize,
    ram_budget_mb: Option<usize>,
    kv_bytes: u64,
) -> io::Result<Option<Arc<ExpertStore>>> {
    const MB: u64 = 1024 * 1024;
    let mut expert_bytes = 0u64;
    let mut per_layer_max = 0u64;
    for l in 0..num_layers {
        let mut layer = 0u64;
        for part in ["gate", "up", "gate_up", "down"] {
            if let Some(t) = gguf.tensors.get(&format!("blk.{l}.ffn_{part}_exps.weight")) {
                layer += t.byte_len as u64;
            }
        }
        expert_bytes += layer;
        per_layer_max = per_layer_max.max(layer);
    }
    if expert_bytes == 0 {
        return Ok(None);
    }
    let total_bytes: u64 = gguf.tensors.values().map(|t| t.byte_len as u64).sum();
    // Embedding and output head are kept as Q8 rows (34 bytes per 32 values), plus the 2-bit
    // fast head (280 bytes per 4 x 256 tile): count them at those sizes, not the GGUF sizes.
    let mut head_extra = 0u64;
    let mut vocab_elems = 0u64;
    for name in ["token_embd.weight", "output.weight"] {
        if let Some(t) = gguf.tensors.get(name) {
            let n = t.n_elements() as u64;
            head_extra += (n * 34 / 32).saturating_sub(t.byte_len as u64);
            vocab_elems = n;
        }
    }
    head_extra += vocab_elems * 280 / 1024;
    let rest = total_bytes.saturating_sub(expert_bytes) + head_extra;
    let budget = ram_budget(ram_budget_mb).unwrap_or(u64::MAX);
    if let Some(f) = MOE_CACHE_FRACTION.with(|c| c.get()) {
        crate::memory::return_large_frees_to_os();
        let cache = ((expert_bytes as f64 * f) as u64).max(1);
        return Ok(Some(ExpertStore::open(&gguf.path, cache as usize)?));
    }
    let forced = std::env::var("BEEBIT_MOE_STREAM").is_ok_and(|v| v == "1");
    // One layer's worth of experts at minimum, so a batch never evicts what it is using.
    let min_cache = per_layer_max / p.n_expert.max(1) as u64 * p.n_used.max(1) as u64 * 2;
    // Minus one layer of read-ahead staging (outside the cache) when read-ahead is on.
    let staging = if std::env::var("BEEBIT_MOE_PREFETCH").is_ok_and(|v| v == "1") { per_layer_max } else { 0 };
    let Some(planned) = moe_cache_plan(expert_bytes, rest, kv_bytes, budget, min_cache, staging, forced) else {
        return Ok(None);
    };
    let cache = match std::env::var("BEEBIT_MOE_CACHE_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(mb) => (mb * MB).max(min_cache),
        None => planned,
    };
    crate::memory::return_large_frees_to_os();
    Ok(Some(ExpertStore::open(&gguf.path, cache as usize)?))
}

/// MoE memory plan: `None` keeps every expert in RAM, `Some(bytes)` streams experts with a cache of
/// that size. Everything else the process holds counts against `budget`: the non-expert weights
/// (`rest`, plus 5% for repacking and scratch), the KV cache for the whole context (`kv_bytes`),
/// 256 MiB of working memory and any read-ahead `staging`.
pub fn moe_cache_plan(
    expert_bytes: u64,
    rest: u64,
    kv_bytes: u64,
    budget: u64,
    min_cache: u64,
    staging: u64,
    forced: bool,
) -> Option<u64> {
    const MB: u64 = 1024 * 1024;
    let need = expert_bytes + rest;
    if need + need / 20 + kv_bytes <= budget && !forced {
        return None;
    }
    let held = rest + rest / 20 + kv_bytes + 256 * MB + staging;
    Some(budget.saturating_sub(held).min(expert_bytes).max(min_cache))
}

thread_local! {
    /// Set by `Engine::load_with_moe_cache` for the duration of one load.
    static MOE_CACHE_FRACTION: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod attn_group_tests {
    use super::*;

    #[test]
    fn groups_cover_all_heads_and_keep_threads_busy() {
        for threads in [1usize, 2, 4, 6, 8, 16] {
            for (n_kv, gqa) in [(1usize, 4usize), (1, 8), (2, 6), (2, 7), (3, 3), (4, 8), (8, 4), (16, 1), (1, 40)] {
                let g = attn_group_size(n_kv, gqa, threads);
                assert!((1..=ATTN_MULTI_MAX_Q).contains(&g) && g <= gqa);
                let tasks = n_kv * gqa.div_ceil(g);
                assert!(4 * tasks >= 3 * threads.min(n_kv * gqa.div_ceil(2)), "{n_kv} x {gqa}, {threads} threads: {tasks} tasks");
            }
        }
        // Llama/Ministral on 4 threads: one pass per KV head.
        assert_eq!(attn_group_size(8, 4, 4), 4);
    }
}
