<div align="center">

<img src="assets/beebit.svg" width="76" height="76" alt="BeeBit emblem" />

# BeeBit

**A single-file (~2.6 MB), zero-dependency GGUF LLM inference engine in pure Rust.**

Run local LLMs on a plain CPU, from 0.6B up to 35B mixture-of-experts models, 1.58-bit to 8-bit, with a built-in **Desktop App**, **Terminal UI**, **OpenAI-compatible HTTP API**, **MCP Server**, and **C Shared Library** — with **0 external crates** and no runtime installation.

[![CI](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml/badge.svg)](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/layer8labs8/beebit?include_prereleases&style=flat&color=d49b2a)](https://github.com/layer8labs8/beebit/releases)
[![Stars](https://img.shields.io/github/stars/layer8labs8/beebit?style=flat&color=d49b2a&label=stars)](https://github.com/layer8labs8/beebit/stargazers)
[![Downloads](https://img.shields.io/github/downloads/layer8labs8/beebit/total?style=flat&color=2c2c33&label=downloads)](https://github.com/layer8labs8/beebit/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-2c2c33?style=flat)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates-0%20dependencies-1f1f23?style=flat)](#architecture--simd-backends)
[![Binary Size](https://img.shields.io/badge/binary-~2.6%20MB-1f1f23?style=flat)](#quick-start)

[Quick Start](#quick-start) · [Speed](#speed) · [Desktop App & TUI](#desktop-app-tui--thermal-control) · [HTTP API & MCP](#http-server-security--mcp) · [C API](#c-api-shared-library) · [Limitations](#limitations) · [Report a bug](#feedback--bug-reports)

<br />

<img src="assets/beebit_app_preview.png" width="880" alt="BeeBit Desktop App running Qwen3-1.7B offline on CPU AVX2" />

<sub><i><code>beebit app</code> running <code>Qwen3-1.7B-Q4_K_M</code> completely offline on laptop CPU AVX2 — chat tabs, file attachments, and the speed, waiting time and RAM of every reply.</i></sub>

</div>

---

## Why BeeBit?

| | BeeBit |
| --- | --- |
| **Executable size** | **~2.6 MB**, one file (Windows `.exe`, static Linux `musl`, macOS ARM64) |
| **External dependencies** | **0 crates** (pure Rust `std` + SIMD chosen at run time) |
| **Big models on a CPU** | Mixture-of-experts models up to 35B write at **4.6–9.5 tokens/s** on 4 vCPUs ([table](#mixture-of-experts-models)); when one does not fit in RAM, its experts are read from disk on demand |
| **Low-bit files** | 2-bit and 3-bit GGUF files (`Q2_K`, `Q3_K`, `IQ2`, `IQ3`) run on their original bits, not converted |
| **Interfaces** | **Desktop App** (`beebit app` or double-click the `.exe`), **TUI** (`beebit tui`), **CLI**, **HTTP API**, **MCP**, **C DLL** |

### New in v0.9.5

- **Qwen3-Coder answers again.** In v0.9.4 it loaded but its reply was empty. The Qwen3 2507 models got the same wrong chat format, also fixed.
- **The number of threads is chosen by itself,** also while another program is busy. `-t N` still fixes it.

### New in v0.9.4

- **More model families:** Gemma 3, Gemma 4 (E2B to 12B and the 26B-A4B MoE), Qwen3.5 (0.8B to 27B and the 35B-A3B MoE), Ministral 3, Mistral, Phi-4-mini.
- **2-bit and 3-bit files:** `Q2_K`, `Q3_K`, `IQ2_*`, `IQ3_*`, `IQ4_*` and `Q5_1` on their original bits, in dense and MoE models.
- **Faster long chats:** after 4096 tokens Mistral-7B writes at 3.2 tokens/s instead of 2.0, Ministral-3-3B at 5.6 instead of 3.0.
- **Copied text comes faster:** when a reply repeats text from the chat (editing code, quoting), BeeBit checks several tokens in one step, only where it measures that this pays on your computer. The text stays the same.
- **From your phone:** scan a QR code and chat in the phone's browser with the model that runs on the computer.
- **Web UI:** chat tabs, regenerate a reply, edit a sent question, attach text and code files; tables, nested lists, links and quotes in replies; a models dialog that lists the supported families and searches HuggingFace.

Full list in [CHANGELOG.md](CHANGELOG.md).

---

## Quick Start

### Option 1 — Download a prebuilt binary

Grab the archive for your OS from [GitHub Releases](https://github.com/layer8labs8/beebit/releases) (`beebit-windows-x64.zip`, static `beebit-linux-x64.tar.gz`, or `beebit-macos-arm64.tar.gz`) — no installer required.

**Verify your download.** Every release binary is built by GitHub Actions from this repository's source (no local builds), and ships with `SHA256SUMS.txt` and a signed build-provenance attestation:

```bash
# Check the hash
sha256sum -c SHA256SUMS.txt                       # Linux / macOS: shasum -a 256 -c
Get-FileHash beebit-windows-x64.zip -Algorithm SHA256   # Windows PowerShell

# Prove the file was built from this repo by GitHub Actions
gh attestation verify beebit-windows-x64.zip --repo layer8labs8/beebit
```

> **Windows:** Double-click `beebit.exe` to launch the Desktop App directly (if no local `.gguf` exists, it offers to download the small `qwen3-0.6b` starter model and opens the chat window immediately with a loading screen). The `.exe` is not code-signed yet, so Windows SmartScreen may show "unknown publisher" on first run (click *More info → Run anyway*).  
> **macOS (Apple Silicon):** The release binary is unsigned — clear quarantine on first run with `xattr -d com.apple.quarantine beebit`. BeeBit runs CPU-only via ARM64 NEON (no Metal GPU yet). Prefer building from source? Option 2 below needs only `cargo`.

### Option 2 — Build from source (only `rustc` / `cargo` needed)

```bash
git clone https://github.com/layer8labs8/beebit.git
cd beebit
cargo build --release
# Output: target/release/beebit.exe (~2.6 MB) or target/release/beebit
```

### Run your first offline model in 30 seconds

```bash
# 1. Pull a verified model from the built-in catalog (with resume + SHA-256 check)
beebit pull qwen3-0.6b

# 2. Launch the minimalist Desktop App (with native file picker, HuggingFace pull & CPU/GPU toggle)
beebit app

# 3. Or launch the Terminal UI
beebit tui

# 4. Run a single prompt in CLI
beebit run qwen3-0.6b -p "The capital of France is" -n 32

# 5. Or start the HTTP server: OpenAI-compatible API, /api/* and MCP (http://127.0.0.1:11434)
beebit serve qwen3-0.6b --thermal balanced

# 6. Longer context with less RAM (8192 tokens, 8-bit context memory)
beebit app qwen3-0.6b -c 8192 --kv-type q8
```

You can also browse any HuggingFace GGUF repo directly from CLI or inside `beebit app`:

```bash
beebit pull unsloth/Qwen3-0.6B-GGUF        # lists GGUF quantizations (native formats first)
beebit pull https://huggingface.co/.../model.gguf
beebit app path/to/any-local-model.gguf    # open any .gguf directly
```

---

## Speed

Measured on a small cloud machine: Intel Xeon @ 2.20 GHz, **4 vCPUs, AVX2, no GPU**, model in RAM, builds made on the way to v0.9.4. "Writing" is the speed of the reply, "reading" the speed at which a prompt is taken in, both in tokens per second. On big models the writing speed is limited mostly by how fast the RAM is, so expect other numbers on other computers.

### Mixture-of-experts models

| Model | File | Weights in RAM | Reading | Writing |
| --- | --- | ---: | ---: | ---: |
| **Qwen3-30B-A3B** | `Q4_K_M` | 17.3 GiB | 28 | **8.0–9.5** |
| | `UD-IQ3_XXS` | 15.0 GiB | 20 | **8.4** |
| | `UD-IQ2_M` | 13.3 GiB | 17 | **7.8** |
| **Qwen3.5-35B-A3B** | `Q4_K_M` | 19.5 GiB | 13 | **6.6** |
| | `UD-IQ3_XXS` | 14.9 GiB | 16 | **6.8** |
| | `UD-Q2_K_XL` | 14.9 GiB | 18 | **6.5** |
| **Qwen3.6-35B-A3B** | `UD-Q4_K_M` | 19.6 GiB | 16 | **6.8** |
| **Ornith-1.5-35B-A3B** | `Q4_K_M` | 19.4 GiB | 21 | **8.4** |
| **Gemma 4 26B-A4B** | `UD-Q4_K_M` | 16.2 GiB | 14 | **4.6** |
| | `UD-IQ2_M` | 11.8 GiB | 17 | **5.5** |

Further into a chat, after 2048 tokens, Qwen3-30B-A3B `Q4_K_M` writes at 5.8 tokens/s.

**Not enough RAM?** BeeBit then keeps the experts on disk and reads them when needed, chosen automatically. On a machine limited to 16 GB, Qwen3-30B-A3B `Q4_K_M` (17.3 GiB of weights) writes at **5.7–6.3 tokens/s** (measured with v0.9.3).

### Big dense models

| Model | File | Reading | Writing |
| --- | --- | ---: | ---: |
| **Qwen3-8B** | `Q4_K_M` | 12 | **4.3** |
| **Mistral-7B-v0.3** | `Q4_K_M` | 12–14 | **3.5** |
| **Qwen3.5-9B** | `Q4_K_M` | 11 | **3.4** |
| **Ornith-1.5-9B** | `Q4_K_M` | 12 | **3.8** |
| **Qwen3-14B** | `Q4_K_M` | 6 | **2.1** |
| **Qwen3.8-27B** | `UD-Q4_K_M` | 3 | **1.2** |

A dense model reads all its weights for every token, a mixture-of-experts model only a small part. That is why a 30B MoE model writes faster here than an 8B dense one.

### Smaller models

| Model | File | Reading | Writing |
| --- | --- | ---: | ---: |
| **Qwen3-0.6B** | `Q3_K_M` | 143 | **37** |
| **Qwen3.5-0.8B** | `Q4_K_M` | 79 | **27** |
| **Llama-3.2-1B** | `IQ3_M` | 67 | **20** |
| **Qwen2.5-1.5B** | `Q5_K_M` | 60 | **17** |
| **Qwen3.5-2B** | `Q4_K_M` | 45 | **13** |
| **Gemma 4 E2B** | `Q4_K_M` | 99 | **9.8** |
| **Ministral-3-3B** | `Q4_K_M` | 24 | **7.9** |
| **Gemma 4 E4B** | `Q4_K_M` | 33 | **6.0** |
| **Qwen3.5-4B** | `Q4_K_M` | 16 | **5.2** |

Measure your own computer:

```bash
beebit bench path/to/model.gguf -p 512 -n 128
```

---

## Desktop App, TUI & Thermal Control

- **`beebit app [model]`** — Frameless native desktop window with:
  - **Live hardware telemetry:** real prefill (`pp`), decode (`tg/s`), `ttft`, token count, Radix KV cache hits, and real OS process RSS (`WorkingSetSize` on Windows, `VmRSS` on Linux, `task_info(MACH_TASK_BASIC_INFO)` on macOS).
  - **Models dialog** ("Get more models" in the model list): native OS `.gguf` file dialog (`comdlg32.dll` / `osascript` / `zenity`), HuggingFace repo ID search (`owner/repo`), direct `https://...gguf` URL download with live progress bar, and 1-click SHA-256 verified catalog.
  - **1-click `CPU / GPU` toggle** (offloads all layers to OpenCL VRAM or returns to CPU live).
- **From your phone** — press **Phone** in the app (or start with `--phone`), scan the QR code, and chat in the phone's browser. The phone must be on the same Wi-Fi.
  - Models, files and the work stay on the computer. The phone always uses the model that runs on the computer: model, context, CPU/GPU and power are set on the computer only. If both ask at once, the answers are written one after the other. Chats started on the phone are kept there, not synced.
  - Off until you turn it on, and nothing opens without the code. The connection is not encrypted, so use it on your own Wi-Fi. If the page does not open, allow BeeBit in the firewall. Some routers keep devices apart: then connect the phone to the computer's hotspot. No internet is needed; without any Wi-Fi, connect the computer to the phone's hotspot.
- **`beebit tui [model]`** — Minimal monochrome Terminal UI with live header, syntax-framed code blocks, and `/model`, `/models`, `/pull`, `/thermal`, `/temp`, `/max`, `/status`, `/clear`, `/quit`.
- **Laptop thermal control (`--thermal performance|balanced|cool`, `--cool-ms N`):**
  - `performance`: all threads, zero pacing.
  - `balanced`: capped threads for cooler, quieter laptops.
  - `cool`: half threads + brief per-token pacing for sustained thermal headroom.

---

## Supported Models & Quantizations

Run `beebit pull --list` to view built-in SHA-256 verified short names:

| Short name | File | Size | Family / Quant |
| --- | --- | ---: | --- |
| `qwen3-0.6b` | `Qwen3-0.6B-Q4_0.gguf` | 364.5 MiB | Qwen3 / `Q4_0` + `Q4_1` |
| `qwen3-0.6b-q4km` | `Qwen3-0.6B-Q4_K_M.gguf` | 378.3 MiB | Qwen3 / `Q4_K` + `Q6_K` |
| `qwen3-0.6b-q5km` | `Qwen3-0.6B-Q5_K_M.gguf` | 423.8 MiB | Qwen3 / `Q5_K` + `Q6_K` |
| `qwen3-1.7b` | `Qwen3-1.7B-Q4_K_M.gguf` | 1056.1 MiB | Qwen3 / `Q4_K` + `Q6_K` |
| `qwen2.5-0.5b` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 468.6 MiB | Qwen2.5 / `Q4_K` + `Q6_K` |
| `qwen2.5-1.5b` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1065.6 MiB | Qwen2.5 / `Q4_K` + `Q6_K` |
| `llama3.2-1b` | `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 770.3 MiB | Llama-3.2 / `Q4_K` + `Q6_K` |
| `llama3.2-3b` | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 1925.8 MiB | Llama-3.2 / `Q4_K` + `Q6_K` |
| `deepseek-r1-1.5b` | `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf` | 1065.6 MiB | DeepSeek-R1-Distill / `Q4_K` + `Q6_K` |
| `bitnet-2b` | `BitNet-b1.58-2B-4T-i2_s.gguf` | 1132.8 MiB | BitNet b1.58 / `I2_S` (1.58-bit) |
| `gemma3-1b` | `gemma-3-1b-it-Q4_K_M.gguf` | 768.7 MiB | Gemma 3 / `Q4_K` + `Q6_K` |
| `gemma3-4b` | `gemma-3-4b-it-Q4_K_M.gguf` | 2374.5 MiB | Gemma 3 / `Q4_K` + `Q6_K` |
| `phi4-mini` | `Phi-4-mini-instruct-Q4_K_M.gguf` | 2376.4 MiB | Phi-4-mini / `Q4_K` + `Q6_K` |

- **Families:** Qwen3 (0.6B–32B), Qwen3.5 (0.8B–27B), Qwen3.8-27B, Ornith 1.5 9B, Qwen2.5, DeepSeek-R1-Distill, Llama 3.x, Gemma 3, Gemma 4 (E2B–12B), Mistral 7B / Nemo / Small 3, Ministral 3, Phi-4-mini, BitNet b1.58.
- **Mixture-of-experts:** Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Ornith 1.5 35B-A3B, Gemma 4 26B-A4B, Qwen1.5-MoE-A2.7B.
- **Formats, on their original bits:** `Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS` to `IQ4_XS`, `IQ4_NL`, `I2_S`, and files that mix them (Unsloth "UD"). `F16`, `BF16` and `F32` are packed to 8 bits when loaded.
- **Not supported yet:** Gemma 2, Phi-3, DeepSeek V2/V3, gpt-oss, Mamba, RWKV, vision files, GGUF files split into parts, `IQ1`, `TQ1_0`, `TQ2_0`.
- **Context length:** default `2048` tokens; change it with `-c 8192` (`run`, `serve`, `app`, `tui`), from Settings in the web UI (shows the RAM each size needs), or per request with `options.num_ctx` on `/api/*`. BeeBit caps it at the model's trained length and at what fits in free RAM, and says so. `--kv-type q8` (or `BEEBIT_KV_TYPE=q8`) stores the context memory as int8 instead of f16: about 44% less RAM for the same context (Qwen3-0.6B at 4096 tokens: 448 → 252 MiB). CPU only; with GPU layers it stays f16.
- **Where models live:** downloads go to `C:\Users\<you>\.beebit\models` (`~/.beebit/models` on Linux/macOS), the same folder whichever way BeeBit is started. Portable mode: put a `models` folder next to `beebit.exe` (e.g. on a USB stick) and BeeBit uses it. Models can be named with or without `.gguf`.
- **Model search order:** explicit path → `--models-dir` → `BEEBIT_MODELS_DIR` → `models` next to the exe → `~/.beebit/models` → `D:\models` (Windows) → `.\models`. Files that are not GGUF models are skipped.

---

## HTTP Server, Security & MCP

`beebit serve [model] [--models-dir <dir>] [--port 11434] [--host 127.0.0.1] [--thermal balanced] [--allow-origin <url>] [--api-key <key>]`

- **OpenAI API:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (JSON + UTF-8-safe SSE streaming), `POST /v1/embeddings`
- **`/api/*` API (switches models per request):** `HEAD /`, `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `POST /api/embeddings`
- **Desktop Controls & Telemetry:** `GET /api/beebit/status`, `POST /api/beebit/thermal`, `POST /api/beebit/select`, `POST /api/beebit/gpu`, `POST /api/beebit/browse` and `/api/beebit/phone` *(loopback-only)*, `GET /api/beebit/catalog`, `POST /api/beebit/hf`, `POST /api/beebit/pull`, `GET /api/beebit/pull/status`
- **Security defaults ([SECURITY.md](SECURITY.md)):**
  - **DNS rebinding guard:** validates HTTP `Host` headers on every request (allows `localhost`, `*.localhost` e.g. `beebit.localhost`, `127.0.0.1`, `[::1]`, the socket's bound LAN IP, and `--allow-origin` hosts; rejects unknown hosts with `403`).
  - **CORS / `Origin` allowlist:** rejects non-loopback browser origins (`403`) unless explicitly allow-listed via `--allow-origin` / `BEEBIT_ORIGINS` (never sends `Access-Control-Allow-Origin: *`).
  - **LAN admin isolation:** when bound to `0.0.0.0`, `/api/beebit/{pull,pull/status,hf,select,gpu,thermal}` require loopback or a valid `--api-key` Bearer token (`403` otherwise); `/api/beebit/browse` is strictly loopback-only.
  - **Download safety:** enforces HTTPS on `pull` (`--insecure` opt-in for plain HTTP), SHA-256 verification on catalog models, and strict filename sanitization.

Zero-dependency client examples: [Python](examples/python/chat.py) · [Python MCP](examples/python/mcp_client.py) · [Node.js 18+](examples/node/chat.mjs) · [C# (.NET 8+)](examples/csharp/Program.cs)

### MCP Server (Antigravity, Claude, Cursor, VS Code)

Exposes a zero-dependency **Model Context Protocol (MCP)** server over **Stdio** (`beebit mcp`) and **Streamable HTTP** (`POST /mcp` on `beebit serve`), with lazy loading (`0 MiB` RAM until first inference) and Radix KV prefix caching (`beebit_list_models`, `beebit_model_info`, `beebit_tokenize`, `beebit_generate`, `beebit_unload`).

```json
{
  "mcpServers": {
    "beebit": {
      "command": "path/to/beebit.exe",
      "args": ["mcp", "--models-dir", "path/to/models", "-t", "6"]
    },
    "beebit-http": {
      "url": "http://127.0.0.1:11434/mcp"
    }
  }
}
```

---

## C API Shared Library

Build the unwind-safe shared library (`panic = "unwind"`, `catch_unwind` at every FFI boundary, ~1.0 MB):

```bash
cargo build --profile release-dll -p beebit-ffi
# Output: target/release-dll/beebit.dll | libbeebit.so | libbeebit.dylib
```

Exported C ABI in [`include/beebit.h`](include/beebit.h): `beebit_version`, `beebit_abi_version`, `beebit_load`, `beebit_tokenize`, `beebit_generate` (UTF-8 streaming callback), `beebit_free`, `beebit_last_error`.

Samples: [C](examples/c/main.c) · [Python `ctypes`](examples/python/ctypes_dll.py) · [C# P/Invoke](examples/csharp/DllInterop.cs)

---

## Architecture & SIMD Backends

| Target / ISA | Dispatch | Verification Status |
| --- | --- | --- |
| x86-64 AVX2 + FMA + F16C | Runtime (`is_x86_feature_detected!`) | **Hardware-measured** (Windows i7-8565U & Linux Xeon, 0.5B–8B + BitNet 2B, static `musl` & GNU) |
| x86-64 AVX-512 VNNI (`vpdpbusd`) | Runtime (`BEEBIT_NO_AVX512` opt-out) | **Compile-verified** (`Q4_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`); physical AVX-512 bench pending |
| ARM64 NEON (`aarch64`) | Runtime (`has_neon()`, respects `BEEBIT_SCALAR=1`) | **CI-tested** on `macos-latest` (Apple Silicon) + `aarch64-unknown-linux-gnu` cross-check |
| Portable Scalar Fallback | Automatic or `BEEBIT_SCALAR=1` | **Verified** (full test suite passes on Windows, Linux, and macOS) |
| OpenCL 1.2 GPU | Optional `--gpu-layers all\|N` or UI toggle | **Hardware-measured** on NVIDIA MX230 & Intel UHD 620 |

| Execution Mode (`--mode`) | Layer Weights | LM Head | Quality vs `dense` |
| --- | --- | --- | --- |
| `turbo-dense` *(default)* | Native (`Q4_0..Q8_0`, `I2_S`, `Q8`) | Top-K candidate search (`temp=0` & `top_k > 0`) | Same PPL (`0.0%` delta) |
| `dense` | Native | Full vocabulary every step | Reference |
| `turbo-q4` *(opt-in)* | Requantizes `Q6_K`/`Q8_0` to 4-bit | Top-K candidate search | `+1.5%` PPL on Llama-3.2 |
| `speculative` | Native | Top-K + greedy draft verification | Same greedy output (`temp=0`) |

---

## Limitations

- **Results vary by CPU and RAM:** the numbers above come from one kind of machine. Please share your own in an issue.
- **macOS (Apple Silicon):** unsigned binary (requires `xattr -d com.apple.quarantine beebit` on first run), CPU only (ARM64 NEON), no Metal yet.
- **GPU:** an optional OpenCL 1.2 backend; no CUDA, Vulkan or Metal. BeeBit is made for CPUs first: on weak laptop GPUs the CPU is faster, and Gemma, Phi, Qwen3.5, Ministral and all mixture-of-experts models run on the CPU only.
- **Big dense models are slow on a CPU:** every token reads all the weights from RAM. For a big model on a CPU, prefer a mixture-of-experts one.
- **2-bit files** are smaller but answer worse than 4-bit ones, mostly in small models.
- **Embeddings:** last-token pooled and L2-normalised (the method used by `Qwen3-Embedding`). Chat models also return vectors, but use a dedicated embedding model for search/RAG quality.
- **Tool calling & JSON mode:** `tools` → `tool_calls`; `response_format` (`json_object` / `json_schema`) on `/v1/*` and `format` on `/api/*`. JSON is requested through the prompt and cleaned up (first valid JSON value is returned); it is not grammar-constrained decoding yet. Tool calling needs a model trained for it: `qwen3-1.7b` and larger work well, `0.6B` sometimes answers in text instead.
- **Model names:** a request whose `model` is not found locally is answered by the loaded model, so OpenAI SDK defaults such as `gpt-4o-mini` work; the server log notes it once per name.
- **Long chats:** when a conversation no longer fits the context window (`-c`, default 2048), the oldest messages are dropped automatically (system prompt and latest message are kept).
- **Full-precision weights:** `F16`/`BF16`/`F32` GGUF models load cleanly and pack into 8-bit `Q8` tiles in RAM (negligible PPL difference, 2–4× smaller RAM); native unquantized float matmul kernels are not implemented.

---

## Testing

`cargo test --release` runs the kernel, tokenizer and protocol tests (no model needed).
Point `BEEBIT_TEST_MODEL` at a small chat GGUF to also run the end-to-end tests of the real binary
(CLI, every HTTP endpoint, streaming, tools, JSON mode, embeddings, MCP, C API, determinism):

```powershell
$env:BEEBIT_TEST_MODEL = "D:\models\Qwen3-0.6B-Q4_0.gguf"; cargo test --release --test e2e -- --nocapture
```

## Feedback & Bug Reports

BeeBit is young and moves fast. If something breaks, looks wrong or is slower than expected on your machine, please [open an issue](https://github.com/layer8labs8/beebit/issues/new/choose) with your OS, CPU, model file and the command you ran — bugs are fixed quickly.

---

## Sponsors

<div align="center">

**Looking for sponsors**

BeeBit is an independent, zero-dependency open-source local AI project.  
We are currently looking for sponsors to support cross-platform hardware testing (Apple Silicon, AVX-512, RTX GPUs) and long-term maintenance.

| Tier | Sponsors |
| --- | --- |
| **Gold / Hardware Sponsors** | *Open slot — your logo here* |
| **Community Sponsors** | *Open slot — become the first sponsor* |

Interested in sponsoring BeeBit or licensing it commercially? Contact **layer8labs8@gmail.com** (see [COMMERCIAL.md](COMMERCIAL.md)).

</div>

---

## License

BeeBit is dual-licensed:

- **Open Source:** [GNU AGPL-3.0](LICENSE) — free to use, modify, and share under AGPL-3.0 terms.
- **Commercial License:** Available for proprietary / closed-source embedding without AGPL obligations — see [COMMERCIAL.md](COMMERCIAL.md).
- **Governance & Trust:** [SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md) · [CHANGELOG.md](CHANGELOG.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [ROADMAP.md](ROADMAP.md)
