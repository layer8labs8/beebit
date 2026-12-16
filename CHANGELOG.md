# Changelog

All notable changes to BeeBit are documented in this file.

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
