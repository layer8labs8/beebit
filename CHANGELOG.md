# Changelog

All notable changes to BeeBit are documented in this file.

## [Unreleased]

### Added
- **Low-bit GGUF formats, exact:** `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` run on their original bits with llama.cpp's activation types, so the batched pass equals token-by-token decode bit for bit. Unsloth "UD" mixes load. `Q5_1` loads by dequantization. WikiText-2 PPL at 4096 x 4 on Kaggle matches llama.cpp within 0.3% on Qwen3-0.6B, Qwen2.5-1.5B and Llama-3.2-1B (table in [ROADMAP.md](ROADMAP.md)).
- **Gemma 3** (`gemma3`): GELU gate, post-attention and post-FFN norms, sliding-window layers (5 of 6) with their own RoPE base, linear RoPE scaling on global layers, embedding scale. SentencePiece tokenizer with byte fallback, token ids equal to llama.cpp's. `beebit pull gemma3-1b`. Gemma 3 1B PPL 13.499 vs llama.cpp 13.486. CPU only.
- **Phi-4-mini** (`phi3`): fused QKV and gate/up weights, partial RoPE, LongRoPE factors, GPT-4o pre-tokenizer and its chat format. CPU only.

### Changed
- Q2_K and Q3_K/IQ kernels: Q2_K mins from per-token sub-block sums (tg 39 -> 56 tok/s on Qwen3-0.6B), IQ3/IQ2 grid lookups by AVX2 gather (IQ3_S gemv 3x faster).

## [0.9.3] - 2026-12-19

### Added
- **Mixture-of-experts models:** `qwen3moe` (Qwen3-30B-A3B) and `qwen2moe` (Qwen1.5-MoE, shared expert with sigmoid gate). Router in f32, top-k with llama.cpp's renormalization rules, tokens grouped by expert so each expert's weights are read once per batch. On Kaggle (4 vCPU Xeon, Q4_K_M, WikiText-2 20x512): PPL within -0.3%..+0.0% of llama.cpp, prefill +75..88%, decode +15..32%, peak RAM 30% lower ([kaggle_moe_check.md](bench_results/kaggle_moe_check.md)).
- **Expert streaming:** when a MoE model does not fit in free RAM (or `--ram-budget-mb`), routed experts stay in the GGUF and are read on demand through an LRU cache; attention, router and shared expert stay in RAM. Output is bit-identical to the in-RAM path. Models that fit load exactly as before. Qwen3-30B-A3B with `--ram-budget-mb 12000` on Kaggle: ready in 15 s instead of 65-80 s, same PPL, peak RSS 13.9 GB instead of 18.5 GB, pp512 7.1 and tg128 5.1 tok/s (in RAM: 23.7 / 8.5) ([kaggle_moe_load.md](bench_results/kaggle_moe_load.md)).
- **Three engines on one CPU** (Kaggle Xeon 2 cores / 4 threads, measured RAM bandwidth 24.3 GB/s, Qwen3-30B-A3B Q4_K_M in RAM): BeeBit pp512 22.5 / tg128 7.76 tok/s, ik_llama.cpp (built with `-march=native`, `-fmoe 1 -rtr 1`) 18.1 / 7.32, llama.cpp 11.4 / 6.78. Decode reaches 61% of the bandwidth ceiling (12.7 tok/s). Perplexity 9.72 / 9.76 / 9.74, equal within one standard error ([kaggle_moe_compare.md](bench_results/kaggle_moe_compare.md)).
- **TUI:** Tab completes commands, model names and thermal profiles; Tab again cycles. Windows keeps the console's own line editing and history; Linux uses a small raw-mode editor (Backspace, Ctrl+U, Ctrl+C / Ctrl+D).
- **Local release check:** `scripts/check_local.ps1` builds, runs every test with models required, and compares perplexity and a greedy answer of every local GGUF with a recorded snapshot (no Kaggle, no downloads).
- **16 GB PC check** (Kaggle with 15.7 GB held by a balloon process, no swap, model page cache dropped before each run; BeeBit without flags picks streaming itself): Qwen3-30B-A3B decode 5.7-6.3 tok/s vs llama.cpp mmap 1.6 tok/s (3.5-3.8x), PPL over 3 x 512 in 157 s vs 304 s, peak RSS 13.3 GB vs 15.0 GB, same PPL (8.3798 vs 8.3706). Cold prefill from disk is 10-15% behind llama.cpp (7.6-9.3 vs 10.9 tok/s) ([kaggle_moe_16gb.md](bench_results/kaggle_moe_16gb.md)). Missing experts are read by up to 16 threads (`BEEBIT_MOE_IO_THREADS`); the expert cache keeps LRU for decode and a probation rule for batch loads; read-ahead of the next layer exists but is off (`BEEBIT_MOE_PREFETCH=1`), it was slower on Kaggle's disk.
- **Faster MoE load:** experts are read and packed in parallel, one expert per task (Qwen3-30B-A3B: 95-101 s -> 63-78 s, same weights, same PPL).
- Rust GGUF writer (`GgufWriter`) and synthetic MoE tests against an f32 reference.

## [0.9.2] - 2026-12-19

### Added
- **Context length control:** `-c` on every command, a context picker in the web UI (shows KV RAM per size), and Ollama `num_ctx` in `/api/chat` and `/api/generate` (reloads the model, like Ollama). The context is capped at the model's trained length and at 60% of free RAM, with a clear message.
- **q8 KV cache (`--kv-type q8`):** 8-bit K/V with one scale per 32 values, 44% less KV RAM than f16. Off by default. WikiText-2 PPL change vs f16: +0.07% to +2.6% (Llama, BitNet near zero), decode speed equal or faster at long context ([kaggle_v0.9.2_check.md](bench_results/kaggle_v0.9.2_check.md)).
- **Embeddings API:** `/v1/embeddings`, `/api/embed`, `/api/embeddings`.
- **Tool calling and JSON mode** for the OpenAI and Ollama APIs.
- **End-to-end tests** (`tests/e2e.rs`) for CLI, HTTP API, MCP, C API, first run on a clean PC, and deterministic output.

### Fixed
- **First run without models:** clear messages on every command, starter model offer, models kept in `~/.beebit/models` (or a `models` folder next to the exe), broken or partial `.gguf` files detected, a model name works without `.gguf`.
- **Busy port:** checked before the model loads; a second double-click opens the running BeeBit.
- **Network errors** while downloading now say what went wrong (no internet, timeout, disk full).
- Special tokens are always scored exactly in the fast LM head (fixes rare missed end-of-turn tokens).
- BitNet output is the same on every run (fixed-order FFN reduction).
- Streaming `/v1/completions`, `finish_reason: length`, 404 in `/api/show`, JSON mode for R1, MCP batch requests, long chats drop the oldest messages instead of failing.

### Verified
- f16 WikiText-2 PPL bit-identical to v0.9.1 on Qwen3-0.6B, Llama-3.2-1B, DeepSeek-R1-1.5B and BitNet-2B; speed equal to v0.9.1 on the same Kaggle machine, all four models within noise ([kaggle_v0.9.2_speed_ab.md](bench_results/kaggle_v0.9.2_speed_ab.md)).

## [0.9.1] - 2026-12-16

### Security
- **DNS rebinding protection (`Host` header validation):** Reject missing/duplicate `Host` headers (`400`) and non-allowlisted `Host` values (`403`) on all HTTP routes (including `GET` discovery endpoints) before dispatch. Supports `localhost`, `*.localhost` (e.g. `beebit.localhost`), `127.0.0.1`, `[::1]`, the socket's bound local IP, and hosts from `--allow-origin` / `BEEBIT_ORIGINS`.
- **LAN admin endpoint guard:** When bound to `0.0.0.0`, mutating/admin `/api/beebit/*` routes (`pull`, `pull/status`, `hf`, `select`, `gpu`, `thermal`) require loopback or a verified `--api-key` Bearer token (`403` otherwise); `/api/beebit/browse` remains strictly loopback-only.

### Fixed
- **Perplexity (`beebit ppl`) BOS parity & full-chunk batching:** Tokenize evaluation text with the model's BOS rule and evaluate full chunks via decode-exact batched layer forward (`eval_chunk_nlls`), matching `llama-perplexity b13378` within `±0.04%` on Llama/Qwen2.5 (`20×512` WikiText-2) while running `12%–22%` faster than `llama-perplexity` on 3B–8B models.
- **Web UI, TUI & OpenAI chat sampling defaults:** Switched interactive chat default from greedy `t=0.0` (`repeat_penalty=1.0`, which caused repetition loops on small models like Qwen3-0.6B) to `t=0.7`, `top_k=40`, `top_p=0.9`, `min_p=0.05`, `repeat_penalty=1.1` (still toggleable to `t=0.0` greedy in 1 click).
- **Web UI QA hardening:** Fixed chat ID uniqueness, stream abort handling on empty turns and chat switches, control locking during streaming, strict markdown bullet lists, narrow `640px` layout (`+ New` mobile button, `0px` horizontal overflow), and visible error messages on model/GPU switch failures.
- **Bind-all desktop launch URL:** Opening `beebit app --host 0.0.0.0` now launches the browser on `http://127.0.0.1:<port>/` instead of unconnectable `0.0.0.0`.
- **Instant loading screen polish:** Match `#111112` dark charcoal theme, embed the Sliced Speed Bee SVG favicon, and validate `Host` headers on the temporary startup listener.

### Added
- **Double-click desktop experience on Windows:** Launching `beebit.exe` from Explorer automatically starts the Desktop App, offers to download the small `qwen3-0.6b` starter model when no local `.gguf` exists, keeps the console open on errors, and opens the chat window immediately (`~1.3 s`) with a live loading screen while weights load.
- **Standard project governance docs:** Added `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, honest macOS notes (`xattr` quarantine removal & CPU-only NEON status), and reproducible benchmark script `scripts/kaggle_bench_v091.py`.
- **Public GitHub Build Provenance:** Signed `v0.9.1` release archives verifiable via `gh attestation verify`.

## [0.9.0] - 2026-12-15

- Initial public release of BeeBit: zero-dependency pure-Rust GGUF inference engine (`~1.7 MiB` single binary) with AVX2, AVX-512 VNNI, ARM64 NEON, scalar fallback, optional OpenCL GPU offload, Desktop Web App (`beebit app`), OpenCode-style TUI (`beebit tui`), OpenAI/Ollama HTTP API, MCP server, C ABI (`beebit.dll` / `libbeebit.so` / `libbeebit.dylib`), and native BitNet b1.58 `I2_S` support.
