# Changelog

All notable changes to BeeBit are documented in this file.

## [0.9.5] - 2026-12-23

### Changed
- **The number of threads is chosen while writing.** BeeBit starts with every thread of the CPU (before: at most 6), now and then compares it with a smaller number on a few words, and keeps the faster one, for example while another program is busy. The text does not change. `-t N` still fixes the number.

### Fixed
- Qwen3-Coder ended its reply at once without any text: it got the empty thinking block of the other Qwen3 models, and so did the Qwen3 2507 models (30B-A3B: stray words in front of the replies of Instruct-2507, thoughts shown as the reply in Thinking-2507). Now only models with a thinking switch in their own chat format get it.

## [0.9.4] - 2026-12-22

Speeds are from one kind of machine: Kaggle, Intel Xeon @ 2.20 GHz, 4 vCPUs, AVX2, no GPU.

### Added
- **Mixture-of-experts models:** Qwen3.5-35B-A3B (6.6 tokens/s written, `Q4_K_M`), Qwen3.6-35B-A3B (6.8), Ornith-1.5-35B-A3B (8.4) and Gemma 4 26B-A4B (4.6 with `UD-Q4_K_M`, 5.5 with `UD-IQ2_M`). All can keep their experts on disk when RAM is short, with the same output.
- **Model families:** Gemma 3 and Gemma 4 (E2B to 12B), Qwen3.5 (0.8B to 27B), Qwen3.8-27B, Ornith 1.5 9B, Mistral 7B / Nemo / Small 3, Ministral 3, Phi-4-mini. These run on the CPU only, except Mistral 7B. New catalog names: `gemma3-1b`, `gemma3-4b`, `phi4-mini`.
- **Low-bit GGUF formats on their original bits:** `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q5_1`, in dense and mixture-of-experts models. Files that mix them (Unsloth "UD") load.
- **Several tokens per step when a reply copies text from the chat** (editing code, quoting). BeeBit measures what a larger step costs on this computer and guesses only where it pays. The text does not change. `BEEBIT_LOOKUP=0` turns it off.
- **Models dialog in the web UI:** lists the supported families, searches HuggingFace per family, marks files that cannot run or have very few bits. Replies show speed, waiting time and RAM; thinking can be switched on and off.
- **Use BeeBit from a phone on the same Wi-Fi:** the **Phone** button (or `--phone`) shows a QR code with the address and an access code. Phone access has its own listener on the computer's private address, is off by default, and answers nothing but the page without the code. The page has a phone layout with the chat list. The phone chats with the model that runs on the computer and cannot change the model, context or power. Chats started on the phone are kept there.
- **Chat tabs in the web UI:** several chats open side by side like browser tabs. A reply goes on while you look at another tab, and each tab keeps its unsent text. Closing a tab keeps the chat in the list. Keys: Alt+N, Alt+W, Alt+1 to 9.
- **Web UI chat:** write a reply again, edit a sent question, attach text and code files (button or drag and drop, up to 256 KB each). Files are read in the browser; PDF, Word and pictures are not supported.
- **Web UI formatting:** tables, nested and numbered lists, quotes and links in replies.

### Changed
- **Long chats write faster:** after 4096 tokens Mistral-7B 2.0 -> 3.2 tokens/s, Ministral-3-3B 3.0 -> 5.6, Qwen2.5-1.5B 11.8 -> 12.8; after 2048 tokens Qwen3-30B-A3B 4.5 -> 5.8. At 512 tokens the gain is 2-7%.
- **Long prompts are read faster:** 35-45% at 4096 tokens.
- **Less waiting in long chats:** the reply stays in the prefix cache and old messages are dropped at a stable point. Qwen3.5-0.8B, fifth turn: 36 s -> 8 s until the reply starts.
- Batched and token-by-token runs give the same bits for every format.
- The program file grew to about 2.6 MB (new formats and model families); the size limit checked in CI is now 3 MiB instead of 2.
- The kernels are split into one source file per format; code that nothing used is removed.
- Web UI: only file, thinking, model and send stay at the text field; temperature, answer length, instructions, chat memory, CPU/GPU and power moved to one Settings panel. Long replies are redrawn much less often, and scrolling up during a reply no longer jumps back down.

### Fixed
- **The server answers while a reply is being written:** the status, the model lists and the web page no longer wait for the reply to end.
- Files that mix formats inside one layer (such as `IQ4_NL` next to `IQ4_XS` in Unsloth "UD" files) no longer crash on the first token.
- `Q8_0` weights keep their exact blocks.
- The fast next-token choice checks the whole vocabulary when in doubt (no wrong token in greedy checks on 7 models); it is off for Phi-4-mini.
- The memory plan for mixture-of-experts models counts the KV cache of the whole context.
- The web page can chat when BeeBit is opened over the network (`--host`); its requests were refused as coming from a foreign page.
- Web UI: the GPU button and the context picker are locked while a reply is written, the send button keeps its size on a phone.
- Model search no longer refuses HuggingFace repos that also hold add-on files (Gemma 4).
- Windows: a reply could end with "connection reset", or not end at once, when BeeBit started another program (a model download) at the same moment.
- The prefix cache on disk stays in use after the context or CPU/GPU is changed while BeeBit runs; before, it stayed off until the next start.
- Two BeeBit programs can share one KV cache folder.

## [0.9.3] - 2026-12-19

### Added
- **Mixture-of-experts models:** `qwen3moe` (Qwen3-30B-A3B) and `qwen2moe` (Qwen1.5-MoE, shared expert with sigmoid gate). Router in f32, tokens grouped by expert so each expert's weights are read once per batch. On Kaggle (4 vCPU Xeon, Q4_K_M) Qwen3-30B-A3B in RAM reads 22.5 and writes 7.76 tokens/s.
- **Expert streaming:** when a MoE model does not fit in free RAM (or `--ram-budget-mb`), routed experts stay in the GGUF and are read on demand through an LRU cache; attention, router and shared expert stay in RAM. Output is bit-identical to the in-RAM path. Models that fit load exactly as before. Qwen3-30B-A3B with `--ram-budget-mb 12000` on Kaggle: ready in 15 s instead of 65-80 s, same PPL, peak RSS 13.9 GB instead of 18.5 GB, pp512 7.1 and tg128 5.1 tok/s (in RAM: 23.7 / 8.5).
- **TUI:** Tab completes commands, model names and thermal profiles; Tab again cycles. Windows keeps the console's own line editing and history; Linux uses a small raw-mode editor (Backspace, Ctrl+U, Ctrl+C / Ctrl+D).
- **Local release check:** `scripts/check_local.ps1` builds, runs every test with models required, and compares perplexity and a greedy answer of every local GGUF with a recorded snapshot (no Kaggle, no downloads).
- **16 GB PC check** (Kaggle with 15.7 GB held by a balloon process, no swap, model page cache dropped before each run; BeeBit without flags picks streaming itself): Qwen3-30B-A3B writes 5.7-6.3 tok/s with a peak of 13.3 GB RAM; the first prompt, read from a cold disk, runs at 7.6-9.3 tok/s. Missing experts are read by up to 16 threads (`BEEBIT_MOE_IO_THREADS`); the expert cache keeps LRU for decode and a probation rule for batch loads; read-ahead of the next layer exists but is off (`BEEBIT_MOE_PREFETCH=1`), it was slower on Kaggle's disk.
- **Faster MoE load:** experts are read and packed in parallel, one expert per task (Qwen3-30B-A3B: 95-101 s -> 63-78 s, same weights, same PPL).
- Rust GGUF writer (`GgufWriter`) and synthetic MoE tests against an f32 reference.

## [0.9.2] - 2026-12-19

### Added
- **Context length control:** `-c` on every command, a context picker in the web UI (shows KV RAM per size), and `num_ctx` in `/api/chat` and `/api/generate` (reloads the model). The context is capped at the model's trained length and at 60% of free RAM, with a clear message.
- **q8 KV cache (`--kv-type q8`):** 8-bit K/V with one scale per 32 values, 44% less KV RAM than f16. Off by default. WikiText-2 PPL change vs f16: +0.07% to +2.6% (Llama, BitNet near zero), decode speed equal or faster at long context ([kaggle_v0.9.2_check.md](bench_results/kaggle_v0.9.2_check.md)).
- **Embeddings API:** `/v1/embeddings`, `/api/embed`, `/api/embeddings`.
- **Tool calling and JSON mode** for the `/v1/*` and `/api/*` APIs.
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
- **Perplexity (`beebit ppl`) BOS parity & full-chunk batching:** Tokenize evaluation text with the model's BOS rule and evaluate full chunks via decode-exact batched layer forward (`eval_chunk_nlls`).
- **Web UI, TUI & OpenAI chat sampling defaults:** Switched interactive chat default from greedy `t=0.0` (`repeat_penalty=1.0`, which caused repetition loops on small models like Qwen3-0.6B) to `t=0.7`, `top_k=40`, `top_p=0.9`, `min_p=0.05`, `repeat_penalty=1.1` (still toggleable to `t=0.0` greedy in 1 click).
- **Web UI QA hardening:** Fixed chat ID uniqueness, stream abort handling on empty turns and chat switches, control locking during streaming, strict markdown bullet lists, narrow `640px` layout (`+ New` mobile button, `0px` horizontal overflow), and visible error messages on model/GPU switch failures.
- **Bind-all desktop launch URL:** Opening `beebit app --host 0.0.0.0` now launches the browser on `http://127.0.0.1:<port>/` instead of unconnectable `0.0.0.0`.
- **Instant loading screen polish:** Match `#111112` dark charcoal theme, embed the Sliced Speed Bee SVG favicon, and validate `Host` headers on the temporary startup listener.

### Added
- **Double-click desktop experience on Windows:** Launching `beebit.exe` from Explorer automatically starts the Desktop App, offers to download the small `qwen3-0.6b` starter model when no local `.gguf` exists, keeps the console open on errors, and opens the chat window immediately (`~1.3 s`) with a live loading screen while weights load.
- **Standard project governance docs:** Added `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, honest macOS notes (`xattr` quarantine removal & CPU-only NEON status), and reproducible benchmark script `scripts/kaggle_bench_v091.py`.
- **Public GitHub Build Provenance:** Signed `v0.9.1` release archives verifiable via `gh attestation verify`.

## [0.9.0] - 2026-12-15

- Initial public release of BeeBit: zero-dependency pure-Rust GGUF inference engine (`~1.7 MiB` single binary) with AVX2, AVX-512 VNNI, ARM64 NEON, scalar fallback, optional OpenCL GPU offload, Desktop Web App (`beebit app`), OpenCode-style TUI (`beebit tui`), OpenAI-compatible HTTP API, MCP server, C ABI (`beebit.dll` / `libbeebit.so` / `libbeebit.dylib`), and native BitNet b1.58 `I2_S` support.
