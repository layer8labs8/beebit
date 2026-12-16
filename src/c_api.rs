//! C ABI shared library interface (`beebit.dll` / `libbeebit.so` / `libbeebit.dylib`).
//!
//! Build with `cargo build --profile release-dll -p beebit-ffi` (`panic = "unwind"`).
//! Every exported function wraps its body in `std::panic::catch_unwind` and records any error
//! in thread-local storage retrievable via `beebit_last_error()`.

use crate::fast_head::LmHeadStrategy;
use crate::gguf::GgufFile;
use crate::gpu::GpuLayersMode;
use crate::qwen3::{DecodeScratch, EngineMode, KvCache, Qwen3Engine};
use crate::sampler::{Sampler, SamplingParams};
use crate::threadpool::SubCorePool;
use crate::tokenizer::{BpeTokenizer, Utf8Stream};
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

/// Current C ABI compatibility version (incremented only on breaking ABI changes).
pub const BEEBIT_ABI_VERSION: u32 = 1;
const BEEBIT_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Returns a static NUL-terminated UTF-8 library version string (e.g. `"0.9.0"`).
#[no_mangle]
pub extern "C" fn beebit_version() -> *const c_char {
    BEEBIT_VERSION_CSTR.as_ptr() as *const c_char
}

/// Returns the C ABI compatibility version (`BEEBIT_ABI_VERSION`).
#[no_mangle]
pub extern "C" fn beebit_abi_version() -> u32 {
    BEEBIT_ABI_VERSION
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn clear_last_error() {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = CString::new("").unwrap();
    });
}

fn set_last_error(msg: impl Into<String>) {
    let clean: String = msg
        .into()
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    });
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic: {s}")
    } else {
        "internal panic".to_string()
    }
}

/// Opaque BeeBit model instance owned by the caller and released via `beebit_free`.
pub struct BeebitHandle {
    engine: Qwen3Engine,
    tokenizer: BpeTokenizer,
    pool: SubCorePool,
    kv: KvCache,
    scratch: DecodeScratch,
    logits: Vec<f32>,
}

/// Callback invoked for each generated UTF-8 token piece.
/// Return `0` to continue generating, or any non-zero value to stop early.
pub type BeebitTokenCallback =
    Option<unsafe extern "C" fn(piece_utf8: *const c_char, piece_len: usize, user_data: *mut c_void) -> i32>;

/// Returns a thread-local NUL-terminated UTF-8 description of the last error (or `""`).
#[no_mangle]
pub extern "C" fn beebit_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Loads a GGUF model from `model_path` (UTF-8, NUL-terminated).
///
/// - `threads <= 0`: chooses default thread count (`6` on >=8 logical CPUs, else logical CPUs).
/// - `ctx_len <= 0`: defaults to `2048`.
/// - `gpu_layers`: `-1` = `auto`, `0` = CPU only, `>= 9999` = `all`, `> 0` = exact layer count.
///
/// Returns `NULL` on failure (check `beebit_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn beebit_load(
    model_path: *const c_char,
    threads: i32,
    ctx_len: i32,
    gpu_layers: i32,
) -> *mut BeebitHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut BeebitHandle, String> {
        if model_path.is_null() {
            return Err("model_path is NULL".to_string());
        }
        let path_str = CStr::from_ptr(model_path)
            .to_str()
            .map_err(|_| "model_path is not valid UTF-8".to_string())?;
        if path_str.is_empty() {
            return Err("model_path is empty".to_string());
        }

        let n_threads = if threads <= 0 {
            let cpus = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            if cpus >= 8 { 6 } else { cpus }
        } else {
            threads as usize
        };
        let max_ctx = if ctx_len <= 0 { 2048 } else { (ctx_len as usize).max(16) };
        let gpu_mode = if gpu_layers < 0 {
            GpuLayersMode::Auto
        } else if gpu_layers == 0 {
            GpuLayersMode::CpuOnly
        } else if gpu_layers >= 9999 {
            GpuLayersMode::All
        } else {
            GpuLayersMode::Exact(gpu_layers as usize)
        };

        let gguf = GgufFile::open(path_str).map_err(|e| format!("Failed to open GGUF: {e}"))?;
        let tokenizer =
            BpeTokenizer::from_gguf(&gguf).map_err(|e| format!("Failed to load tokenizer: {e}"))?;
        let pool = SubCorePool::new(n_threads);
        let engine = Qwen3Engine::load_with_gpu(
            &gguf,
            &pool,
            EngineMode::Turbo,
            max_ctx,
            None,
            gpu_mode,
            None,
        )
        .map_err(|e| format!("Failed to load engine: {e}"))?;
        let kv = engine.new_kv_cache();
        let scratch = engine.new_scratch(&pool);
        let handle = Box::new(BeebitHandle {
            engine,
            tokenizer,
            pool,
            kv,
            scratch,
            logits: Vec::new(),
        });
        Ok(Box::into_raw(handle))
    }));

    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_last_error(msg);
            ptr::null_mut()
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            ptr::null_mut()
        }
    }
}

/// Tokenizes `text_utf8` into `out_tokens[0..out_cap]`.
///
/// Pass `out_tokens == NULL` or `out_cap == 0` to query the required token count without writing.
/// Returns the total token count (`>= 0`), or `-1` on error (check `beebit_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn beebit_tokenize(
    handle: *const BeebitHandle,
    text_utf8: *const c_char,
    out_tokens: *mut u32,
    out_cap: i32,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<i32, String> {
        if handle.is_null() {
            return Err("handle is NULL".to_string());
        }
        if text_utf8.is_null() {
            return Err("text_utf8 is NULL".to_string());
        }
        let h = &*handle;
        let text = CStr::from_ptr(text_utf8)
            .to_str()
            .map_err(|_| "text_utf8 is not valid UTF-8".to_string())?;
        let ids = h.tokenizer.encode(text);
        if !out_tokens.is_null() && out_cap > 0 {
            let n_copy = ids.len().min(out_cap as usize);
            ptr::copy_nonoverlapping(ids.as_ptr(), out_tokens, n_copy);
        }
        Ok(ids.len() as i32)
    }));

    match res {
        Ok(Ok(n)) => n,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            -1
        }
    }
}

/// Generates up to `max_tokens` tokens from `prompt_utf8`, streaming each UTF-8 piece to `cb`.
///
/// - `temperature <= 0.0`: greedy decoding; `temperature > 0.0`: stochastic sampling.
/// - `seed == 0`: non-deterministic seed; `seed != 0`: deterministic sampling seed.
/// - `apply_chat_template != 0`: wraps `prompt_utf8` as a single user turn using the model's
///   detected chat template.
///
/// Returns the number of generated tokens (`>= 0`), or `-1` on error (check `beebit_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn beebit_generate(
    handle: *mut BeebitHandle,
    prompt_utf8: *const c_char,
    max_tokens: i32,
    temperature: f32,
    seed: u64,
    apply_chat_template: i32,
    cb: BeebitTokenCallback,
    user_data: *mut c_void,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<i32, String> {
        if handle.is_null() {
            return Err("handle is NULL".to_string());
        }
        if prompt_utf8.is_null() {
            return Err("prompt_utf8 is NULL".to_string());
        }
        let h = &mut *handle;
        let prompt = CStr::from_ptr(prompt_utf8)
            .to_str()
            .map_err(|_| "prompt_utf8 is not valid UTF-8".to_string())?;
        let max_gen = max_tokens.max(0) as usize;
        if max_gen == 0 {
            return Ok(0);
        }

        let formatted = if apply_chat_template != 0 {
            h.tokenizer
                .format_chat_messages(&h.engine.cfg.arch, &[("user".to_string(), prompt.to_string())])
        } else {
            prompt.to_string()
        };

        let mut prompt_ids = h.tokenizer.encode(&formatted);
        if apply_chat_template == 0 && h.tokenizer.add_bos_token {
            if let Some(bos) = h.tokenizer.bos_token_id {
                if prompt_ids.first().copied() != Some(bos) {
                    prompt_ids.insert(0, bos);
                }
            }
        }
        if prompt_ids.is_empty() {
            prompt_ids.push(h.tokenizer.bos_token_id.unwrap_or(1));
        }
        if prompt_ids.len() >= h.engine.cfg.max_seq_len {
            return Err(format!(
                "Prompt length ({}) exceeds context size ({})",
                prompt_ids.len(),
                h.engine.cfg.max_seq_len
            ));
        }

        let mut params = SamplingParams::greedy();
        if temperature > 0.0 {
            params.temperature = temperature;
            params.top_k = 40;
            params.top_p = 0.95;
            params.min_p = 0.05;
        }
        if seed != 0 {
            params.seed = Some(seed);
        }
        let mut sampler = Sampler::new(params);
        let head_strategy = LmHeadStrategy::SubspaceTopK(512);
        let _burst = h.pool.burst_guard(!h.engine.is_full_gpu());

        let mut history = prompt_ids.clone();
        let (mut next_tok, _) = h.engine.prefill_tokens_sampled(
            &prompt_ids,
            0,
            &mut h.kv,
            &mut h.scratch,
            &h.pool,
            EngineMode::Turbo,
            head_strategy,
            &mut sampler,
            &history,
            &mut h.logits,
        );

        let mut utf8_stream = Utf8Stream::new();
        let mut generated = 0i32;
        let mut cur_pos = prompt_ids.len();
        let mut stopped_by_cb = false;

        for step in 0..max_gen {
            if h.tokenizer.is_stop_token(next_tok) {
                break;
            }
            let piece = utf8_stream.push_tokens(&h.tokenizer, &[next_tok]);
            generated += 1;
            if !piece.is_empty() {
                if let Some(func) = cb {
                    let stop = func(piece.as_ptr() as *const c_char, piece.len(), user_data);
                    if stop != 0 {
                        stopped_by_cb = true;
                        break;
                    }
                }
            }
            history.push(next_tok);
            if step + 1 >= max_gen || cur_pos >= h.engine.cfg.max_seq_len {
                break;
            }
            let (tok, _) = h.engine.forward_token_sampled(
                next_tok,
                cur_pos,
                &mut h.kv,
                &mut h.scratch,
                &h.pool,
                EngineMode::Turbo,
                head_strategy,
                &mut sampler,
                &history,
                &mut h.logits,
            );
            next_tok = tok;
            cur_pos += 1;
        }

        if !stopped_by_cb {
            let tail = utf8_stream.flush();
            if !tail.is_empty() {
                if let Some(func) = cb {
                    let _ = func(tail.as_ptr() as *const c_char, tail.len(), user_data);
                }
            }
        }
        Ok(generated)
    }));

    match res {
        Ok(Ok(n)) => n,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            -1
        }
    }
}

/// Frees a handle returned by `beebit_load`. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn beebit_free(handle: *mut BeebitHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}
