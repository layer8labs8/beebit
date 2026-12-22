# BeeBit Roadmap

State: **v0.9.5**, verified on Windows x86-64 (i7-8565U, 8T) and Cloud Linux x86-64 (Xeon, 2C/4T; v0.9.2 regression check:
[bench_results/kaggle_v0.9.2_check.md](bench_results/kaggle_v0.9.2_check.md); v0.9.3 MoE:
[bench_results/kaggle_moe_check.md](bench_results/kaggle_moe_check.md)). Current speeds are in the [README](README.md#speed).

Every task below is self-contained: pick one, do it, check the "Done when" line.
Speed and quality are measured before a change lands.

---

## v0.6.2 — finish the product base

### [DONE] T1. Default mode must not lose quality
- **Why:** default `turbo-dense` gives Llama PPL 12.081 vs 11.853 in `dense` (+1.5%).
  Cause: `src/qwen3.rs:725` `let prefer_q4 = !matches!(mode, EngineMode::Exact);` — in Turbo
  mode Q6_K layers are re-quantized to Q4 (lossy). Qwen is not affected (its layers are Q4_0).
- **Do:** keep native Q6_K tiles in Turbo mode too (`prefer_q4 = false`), keep only the
  turbo LM-head trick. If the Q4 re-quantization is worth keeping, move it behind an opt-in
  flag (e.g. `--mode turbo-q4`) with its PPL cost printed in `--help`.
- **Done when:** default-mode PPL == `dense` PPL on both models; tg speed of the new default
  recorded in the README.
- **Size:** small.

### [DONE — scalar tested; physical pre-2013 CPU check pending] T2. CPUs without AVX2
- **Already checked:** `BEEBIT_SCALAR=1` (forces the scalar path) gives identical text to the
  AVX2 path on Qwen3-0.6B (24 tokens, dense).
- **Do:** run `BEEBIT_SCALAR=1 cargo test --release`; run the release exe on a real
  non-AVX2 CPU (or Intel SDE `-snb`/`-nhm` emulation); note scalar-path tok/s in the README.
- **Done when:** tests pass in scalar mode and the exe runs on a pre-2013 CPU.
- **Size:** small.

### [DONE] T3. Server defaults
- **Why:** when a client does not send `temperature`, behaviour must be predictable
  (Ollama defaults to 0.8, OpenAI to 1.0; `src/server.rs:467`).
- **Do:** pick the defaults per endpoint (`/api/*` like Ollama, `/v1/*` like OpenAI or greedy),
  document them, add a test.
- **Done when:** documented in README + a test for a request without `temperature`.
- **Size:** small.

### [DONE] T4. Commit the license files
- `LICENSE` (AGPL-3.0), `COMMERCIAL.md`, `CLA.md`, `THIRD_PARTY_NOTICES.md`, `Cargo.toml` license.
- **Size:** trivial.

---

## v0.7.0 — release package (most important for adoption)

### [DONE] T5. README.md
- One-sentence value ("~1.2 MB single-file offline LLM engine, no install, no dependencies").
- Quick start in one command, supported models table, benchmark table
  with the exact command to reproduce it, **Limitations** section (x86-64 only, which
  quant formats, turbo mode trade-offs, GPU is optional and often slower on laptops).
- License section: AGPL-3.0 + commercial (link `COMMERCIAL.md`).
- **Done when:** a new user can run a model in under 5 minutes using only the README.

### [DONE] T6. Remove unmeasured claims
- `Cargo.toml` description, code comments (`grep -rn "Lossless\|Beat\|100%\|!" src`).
- **Done when:** every remaining claim has a number in `bench_results/` behind it.

### [DONE — ready for GitHub push] T7. CI (GitHub Actions)
- Jobs: Windows + Linux `cargo build --release` and `cargo test --release`;
  a second test job with `BEEBIT_SCALAR=1`; fail if the exe is larger than 2 MB.
- Tests that need a model file must print a clear "skipped: model not found" line.
- **Done when:** green CI badge in README.

### [DONE — ready for tag v* push] T8. Release binaries
- Workflow on tag `v*`: build `beebit-windows-x64.zip`, `beebit-linux-x64.tar.gz`,
  attach to GitHub Releases with SHA-256 sums.
- **Done when:** a release page with downloadable binaries exists.

### [DONE] T9. `beebit pull <name>`
- Zero dependencies means no built-in TLS. Windows: load `winhttp.dll` dynamically (same
  pattern as `OpenCL.dll` in `src/gpu.rs`). Linux/macOS: call the system `curl`.
- Short-name table (e.g. `qwen3-0.6b` → HuggingFace URL), resume of partial downloads,
  SHA-256 check, save into the models dir (`BEEBIT_MODELS_DIR` / `.\models`).
- **Done when:** `beebit pull qwen3-0.6b && beebit run qwen3-0.6b -p "hi"` works on a clean PC.

### [DONE] T10. Examples
- `examples/python/`, `examples/node/`, `examples/csharp/`: ~20 lines each, using the
  OpenAI-compatible HTTP API (`beebit serve`).
- **Done when:** each example runs against a local `beebit serve`.

### [DONE] T11. `beebit.dll` C API
- `cdylib` target, separate profile with `panic = "unwind"`, `catch_unwind` at every exported
  function. API: `beebit_load`, `beebit_generate(callback)`, `beebit_tokenize`, `beebit_free`,
  `beebit_last_error`. Header `include/beebit.h`, Python `ctypes` and C# P/Invoke samples.
- **Done when:** a C test program and the Python sample generate text through the DLL.

### [DONE] T12. Model matrix
- Measured PPL + speed across all 8 GGUF models + BitNet b1.58 2B:
  Qwen3 0.6B Q4_0, Qwen3 0.6B Q5_K_M, Qwen3 1.7B Q4_K_M, Qwen2.5 0.5B (`d=896`, QKV bias),
  Qwen2.5 1.5B, DeepSeek-R1-Distill-Qwen-1.5B, Llama 3.2 1B/3B, BitNet b1.58 2B.
- **Done when:** table in README.

### [DONE] T13. BitNet b1.58 2B measured
- Linux x86-64, 4 vCPUs: `tg128` **21.57 tok/s** (`turbo-dense`) / **15.69** (`dense`), `pp512` `27.98` / `28.12`.
- Laptop report: [bench_results/bitnet_report.md](bench_results/bitnet_report.md).

---

## v0.8.0 — speed

### [DONE] T14. Llama Q4_K prefill
- Profiled `Llama-3.2-1B-Instruct-Q4_K_M` `pp512`: scalar `silu` + 32 KiB L1d-aliased `ffn_batch`
  scatter consumed ~24% of total prefill time, and `Q6_K` (`ffn_down`) spent 25% of inner ops
  on per-chunk `-32` bias subtraction.
- Added 8-wide AVX2 `silu_mul_inplace_f32` / `relu2_mul_inplace_f32`, padded `ffn_batch`/`proj_batch`
  strides to avoid L1d set aliasing, hoisted `Q6_K` `bsums16` out of the `n_rg` loop, replaced slow
  `phaddd` in batched `Q4_K`/`Q6_K` kernels, and skipped unused plain/transposed `Q8_K` copies.
- Measured on `Llama-3.2-1B-Instruct-Q4_K_M` (`pp512`, `batch_cap=128`, same thermal window):
  - `t=4`: **83.07 ± 1.29 tok/s**
  - `t=8`: **94.13 ± 4.14 tok/s**

### [DONE] T15. Native Q5_K / Q5_0
- Added native `Tile4x256Q5_0` / `Tile4x256Q5K` tiles, overflow-safe AVX2 + scalar reference + OpenCL
  GPU kernels, `qwen3-0.6b-q5km` catalog entry, and exactness tests (`test_q5_0_and_q5_k_native_tiles_exactness`).
- Verified on `Qwen3-0.6B-Q5_K_M`: PPL **13.587**, `tg128` **39.1 tok/s** (`turbo-dense`) / **32.6** (`dense`).

### [DONE — compile-verified; AVX-512 hardware benchmark pending] T16. AVX-512 / VNNI
- Added runtime-detected `_mm256_dpbusd_epi32` VNNI kernels in `src/simd.rs` for `Q4_K`, `Q4_0`, `Q4_1`,
  `Q5_0`, `Q5_K`, `Q6_K`, and `Q8_0` (`BEEBIT_NO_AVX512` opt-out, compiled cleanly on `rustc 1.99.1`).
- Needs runtime benchmark on a physical AVX-512 VNNI CPU.

### [DONE — aarch64 NEON & CI compile-verified; Apple Silicon / RPi 5 runtime benchmark pending] T17. ARM64 (NEON)
- Added baseline ARMv8.0-A NEON kernels in `src/simd.rs` and `src/tmac.rs` (all 7 tile GEMV formats, `I2_S`,
  `Q8K`/`Q8_0`/`ActI8` quantization, `dot_f32`, `rmsnorm`, `rope`, `relu2`), fixed all non-x86 build warnings,
  and added the `aarch64-check` CI job (`.github/workflows/ci.yml`).
- Needs runtime test/benchmark run on physical Apple Silicon / Raspberry Pi 5 hardware.

### [DONE] T18. Generic kernel structure
- Implemented `TileFormat` trait + generic `tiles_from_bytes`, `slab_gemv_*`, `slab_gemm_*`, `concat_tile_slabs`,
  and `interleave_tile_slabs` helpers in `src/simd.rs` and wired `src/qwen3.rs`.

### [DONE — see bench_results/gpu_evaluation.md] T19. GPU decision
- Benchmarked BeeBit OpenCL (NVIDIA MX230 & Intel UHD 620) against our CPU AVX2 path.
- Decision: keep OpenCL 1.2 optional for 0 MiB CPU RAM offload (`--gpu-layers all`, skipped automatically on slow
  laptop GPUs in `auto`), and focus optimization effort on portable CPU SIMD rather than Vulkan/CUDA.

---

## v0.9.0 — Desktop App, TUI, Security, Thermal Control & 3B–8B Proof [DONE]

- **Minimalist Desktop App (`beebit app`) & OpenCode-style TUI (`beebit tui`)** with live `pp`/`tg` tok/s, real OS process RSS (Windows/Linux/macOS), dynamic model switching, and thermal controls.
- **Original brand emblem** (`assets/beebit.svg`, `assets/beebit.ico`), embedded directly into `beebit.exe` via pure-Rust `build.rs` (GNU COFF `.rsrc` + MSVC Win32 `.res`), Web UI favicon, Win32 GUI, and `README.md`.
- **Hardening (`F1–F6`):** `Utf8Stream` split multi-byte safety (`0` `U+FFFD`), strict localhost CORS/Origin + `--api-key` Bearer auth, `beebit serve` greedy `turbo-dense` + `SubspaceTopK` sampling, full Ollama compatibility (`/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `HEAD /`, live dynamic switching), laptop thermal profiles (`--thermal performance|balanced|cool`, `--cool-ms`), `F16/BF16/F32 -> Q8` tiles, `pull` filename sanitization + HTTPS enforcement, and `beebit_version` / `beebit_abi_version`.
- **Cloud Linux verification** on 0.6B–8B models and BitNet 2B.
- **Cross-platform CI & Releases:** Windows x64, static Linux x64 (`musl` binary + `glibc` `libbeebit.so`), and native Apple Silicon macOS ARM64 (`macos-latest`).

---

## v0.9.1 — Security Hardening, Fair 20-Chunk Benchmarks, UI QA & Attested Release [DONE]

- **HTTP Security:** Strict `Host` header DNS-rebinding guard (`403` on non-allowlisted hosts, `400` on missing/duplicate `Host`, supports `beebit.localhost`) and LAN admin endpoint isolation (`/api/beebit/*` restricted to loopback or verified `--api-key` on `0.0.0.0`).
- **BOS-Matched Batched `beebit ppl`:** Verified over **20 chunks × 512 ctx** on WikiText-2 across 0.6B–8B, with `-t 2` & `-t 4` speed runs.
- **Desktop First-Run & UI QA:** Double-click `beebit.exe` starter-model prompt + instant dark `#111112` loading screen, interactive `t=0.7`/`top_k=40`/`repeat_penalty=1.1` chat defaults, 10-flow headless Edge QA (`0` console errors), plus `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, and honest macOS (`xattr` / CPU-only NEON) docs.
- **Public Signed Provenance:** GitHub Actions `actions/attest-build-provenance@v2` verified via `gh attestation verify`.

---

## v0.9.2 — Context Control, q8 KV Cache, Embeddings, Tools & Clean-PC First Run [DONE]

- **Context length:** `-c` on every command, web UI `ctx` picker with RAM per size, Ollama `num_ctx`; capped at the trained length and 60% of free RAM.
- **q8 KV cache (`--kv-type q8`):** 44% less KV RAM; WikiText-2 PPL +0.07%…+2.6% vs f16 (`20×512` and `4×2048`, 4 models), decode speed equal or faster.
- **Embeddings API, tool calling, JSON mode** for the OpenAI and Ollama APIs.
- **Clean-PC first run:** starter-model offer, `~/.beebit/models`, broken/partial GGUF detection, busy-port check before load, plain network-error messages.
- **Verified on Kaggle:** f16 PPL bit-identical to v0.9.1, same-machine speed A/B within noise, `tests/e2e.rs` 6/6 per model ([kaggle_v0.9.2_speed_ab.md](bench_results/kaggle_v0.9.2_speed_ab.md)).

---

## v0.9.3 — Mixture-of-Experts, Expert Streaming & Local Release Check [DONE]

- **MoE:** Qwen3-MoE and Qwen2-MoE in the one engine (`src/moe.rs`); Qwen3-30B-A3B writes 8.48 tok/s on a 4-vCPU Xeon ([kaggle_moe_check.md](bench_results/kaggle_moe_check.md)).
- **Expert streaming** picked automatically when a MoE model does not fit RAM; 16 GB check: 5.7-6.3 tok/s on Qwen3-30B-A3B ([kaggle_moe_16gb.md](bench_results/kaggle_moe_16gb.md)).
- **Engine file renamed** to `src/engine.rs` (old names kept as aliases); **TUI Tab completion**.
- **Local release check** (`scripts/check_local.ps1`): all tests with models required plus a real-model output snapshot; dense outputs bit-identical to v0.9.2 on 10 models.

---

## v0.9.4 — Low-bit Quant Formats, New Model Families, Phone Access & Web UI [DONE]

- **Quant formats:** `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`,
  `IQ2_S` and `Q5_1` exact (original bits, decode = batch).
- **Gemma 3:** GELU gate, post-attention/FFN norms, 5:1 sliding-window layers with their own RoPE,
  embedding scale, SentencePiece tokenizer. CPU only.
- **Phi-4-mini:** fused QKV and gate/up, partial RoPE (96 of 128), LongRoPE factors, GPT-4o
  pre-tokenizer, its chat format. CPU only. WikiText-2 PPL 4096 x 4: 7.932.

Family x format, WikiText-2 PPL at 4096 x 4 (Kaggle):

| Model | Q3_K_M | Q2_K | IQ4_XS | IQ4_NL | IQ3 (XXS/S mix) | IQ2 (XXS/S mix) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | 19.11 | 32.49 | 17.62 | 17.794 | 31.52 (UD-IQ3_XXS) | 226.0 (UD-IQ2_XXS) |
| Qwen2.5-1.5B | 9.136 | 13.559 | 8.313 | - | 9.186 (IQ3_XS) | 11.850 (IQ2_M) |
| Llama-3.2-1B | 12.258 | 23.229 | 11.504 | - | 12.486 (IQ3_M) | - |

WikiText-2 4096 x 4: Gemma 3 1B 19.212, Gemma 3 4B 12.485.

---

## v1.0 — complete product

- ~~**T20.** `/api/embeddings` and `/v1/embeddings` (needed for RAG).~~ Done in v0.9.2.
- ~~**T21.** Q8 KV cache (halves KV RAM for long contexts), PPL-checked.~~ Done in v0.9.2.
- **T22.** More families: Gemma, Phi, Mistral (chat template + tokenizer + PPL check each).
  Gemma 3 and Phi-4-mini in v0.9.4; Gemma 2, Phi-3 and Mistral next.
- **T23.** macOS binaries (after T17).
- **T24.** Launch: Hacker News post with the honest benchmark table and the reproduce command.

Order of work after v0.9.3 (every step PPL-checked and A/B-timed on one Kaggle
machine, never on the throttling laptop):

0. **v0.9.4, first:** the MoE memory plan (`moe_expert_store` in `src/engine.rs`) ignores the KV
   cache. Subtract `max_seq x KV bytes per token` (Qwen3-30B-A3B: ~96 KB/token f16, 3 GB at 32K)
   from the budget in both the fits-in-RAM decision and the expert cache size; synthetic test; then
   Kaggle 16 GB check at ctx 8K and 32K plus MoE perplexity at 2048/4096 (only 512 tested so far).

Long-term goal, **very long context on a normal PC** (research project, after context shift and
YaRN): keep compressed KV blocks on SSD, a small summary per block in RAM, and read only the blocks
each token needs (sparse attention, cached like MoE experts). Pair it with the Radix SSD KV cache so
a large book or codebase is processed once (prefill is hours on a CPU) and then queried any time.
Ships only if needle-in-a-haystack and long-context PPL tests hold.

1. **MoE:** `qwen3moe` and `qwen2moe` done, with automatic expert streaming when the model does not fit in
   RAM. Next: measure streaming on a 16 GB budget, prefetch the next layer's experts, then
   `olmoe`, Mixtral, Granite MoE, and automatic hybrid streaming for dense models.
2. **Quant formats:** `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`,
   `IQ2_XS`, `IQ2_S` done: exact (original bits, decode = batch), on
   CPU only, `Q5_1` too. Next: family x format matrix
   on Kaggle (PPL and speed), then speed work; `IQ1_S`, `IQ1_M`,
   `TQ1_0`, `TQ2_0`, `MXFP4` (with gpt-oss) last. Not GGUF: safetensors (FP16/BF16) direct load
   and GPTQ/AWQ repacked to our tiles, after the GGUF formats.
3. **Server and continuity:** parallel requests (one engine lock today), context shift when the
   window fills mid-answer (keep the system prompt, drop half of the old tokens, keep generating;
   server, web UI and terminal chat), YaRN RoPE scaling for >32K. Soak test before each release:
   server under hours of mixed requests (long/short chats, parallel, model reloads) with RSS
   sampled every minute, it must stay flat. Terminal chat history saved with `--resume`, and a
   short summary of dropped messages so long chats keep their start.
   **Workspace sessions** (TUI and desktop app): a session is tied to a folder
   (`beebit tui --dir <folder>`, "Open folder" in the app). Its chats are kept in a small per-session
   store in that folder (`.beebit/sessions/*.jsonl`, plain files, no database crate) and can be
   resumed. When the model writes code or a file ("write main.rs"), BeeBit offers to save each
   fenced block under its file name inside that folder only, showing the path and asking before
   it writes or overwrites anything. Tool calling (read/list/write files in the folder) for models
   that handle it (Qwen3-1.7B and larger); the 0.6B model gets the save-block flow only.
4. **Families:** Gemma 3 and Phi-4-mini done (v0.9.4, CPU only); next Gemma 2, Phi-3, Mistral,
   GPU path for the new layer features.
5. **q8 KV for Qwen:** f16 K + q8 V (Qwen keys have outliers; q8 K costs up to +2.6% PPL).
6. **Vulkan GPU backend** (loaded at runtime like `OpenCL.dll`, SPIR-V embedded; 0 crates).
7. **Metal, ARM64 builds, NPU research** (DirectML ships with Windows; TPUs are cloud-only or
   too small for LLMs).
8. Grammar-constrained JSON, vision models, signed Windows binary, winget/scoop, Python package.
9. ~~Rename `src/qwen3.rs` to `src/engine.rs`~~ Done (`beebit::qwen3::Qwen3Engine` still compiles).
10. Desktop app first-run tests (clean PC, exe downloaded from GitHub). Automate what can be
    automated (e2e with `BEEBIT_SIMULATE_DOUBLE_CLICK`, the web UI over HTTP), keep the rest as a
    short manual checklist run before every release:
    - Where the models folder goes when none is chosen (next to the exe or in the user profile),
      that it is created, and that a model put there shows up in the model list without a restart.
    - Opening with no model: the screen explains what to do; starter-model download with progress,
      a broken connection, and a resumed download.
    - Settings persist across restarts and take effect (threads, context, KV type, thermal mode).
    - Every button and menu works; status text at the bottom does not flicker or loop; the window
      does not close by itself; no high CPU while idle; exe starts without SmartScreen surprises
      beyond the documented one.
    - Long session soak (ties to item 3: hours of chat, memory flat).
