<div align="center">

<img src="assets/beebit.svg" width="76" height="76" alt="BeeBit emblem" />

# BeeBit

**A ~1.7 MB single-file, zero-dependency GGUF LLM inference engine in pure Rust.**

Run local LLMs (0.5B–8B & BitNet 1.58-bit) with a built-in **Desktop App**, **Terminal UI**, **OpenAI/Ollama HTTP API**, **MCP Server**, and **C Shared Library** — with **0 external crates** and no runtime installation.

[![CI](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml/badge.svg)](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/layer8labs8/beebit?include_prereleases&style=flat&color=d49b2a)](https://github.com/layer8labs8/beebit/releases)
[![Stars](https://img.shields.io/github/stars/layer8labs8/beebit?style=flat&color=d49b2a&label=stars)](https://github.com/layer8labs8/beebit/stargazers)
[![Downloads](https://img.shields.io/github/downloads/layer8labs8/beebit/total?style=flat&color=2c2c33&label=downloads)](https://github.com/layer8labs8/beebit/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-2c2c33?style=flat)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates-0%20dependencies-1f1f23?style=flat)](#architecture--simd-backends)
[![Binary Size](https://img.shields.io/badge/binary-~1.7%20MB-1f1f23?style=flat)](#quick-start)

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Desktop App & TUI](#desktop-app-tui--thermal-control) · [HTTP API & MCP](#http-server-security--mcp) · [C API](#c-api-shared-library) · [Sponsors](#sponsors) · [Limitations](#limitations)

<br />

<img src="assets/beebit_app_preview.png" width="880" alt="BeeBit Desktop App running Qwen3-1.7B offline on CPU AVX2" />

<sub><i><code>beebit app</code> running <code>Qwen3-1.7B-Q4_K_M</code> completely offline on laptop CPU AVX2 — live prefill/decode tok/s, real OS process RSS, native <code>.gguf</code> picker, HuggingFace pull, and 1-click CPU/GPU switch.</i></sub>

</div>

---

## Why BeeBit?

| | BeeBit (`v0.9.0`) | Typical Local LLM Stack |
| --- | --- | --- |
| **Executable size** | **~1.7 MB** single binary (Windows `.exe`, static Linux `musl`, macOS ARM64) | 100 MB – 2+ GB runtime & libraries |
| **External dependencies** | **0 crates** (pure Rust `std` + runtime-dispatched SIMD) | CMake, C++ toolchain, Go/Python/Electron |
| **Built-in interfaces** | **Desktop App** (`beebit app`), **TUI** (`beebit tui`), **CLI**, **OpenAI/Ollama API**, **MCP**, **C DLL** | Separate daemon + separate Web UI + separate MCP bridge |
| **Native quantization** | `Q4_0`, `Q4_1`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, **BitNet `I2_S` (1.58-bit)** | BitNet typically requires a separate `bitnet.cpp` fork |
| **CPU throughput** | Outperforms `llama.cpp` (`0.5B–8B`), `Ollama` (`+15%…+65%`), and `bitnet.cpp` (`+67%` decode) | Reference baselines (see [Benchmarks](#benchmarks)) |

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

> The Windows `.exe` is not code-signed yet, so Windows SmartScreen may show "unknown publisher" on first run (click *More info → Run anyway*). Prefer to build it yourself? Option 2 below needs only `cargo`.

### Option 2 — Build from source (only `rustc` / `cargo` needed)

```bash
git clone https://github.com/layer8labs8/beebit.git
cd beebit
cargo build --release
# Output: target/release/beebit.exe (~1.7 MB) or target/release/beebit (~1.6 MB)
```

### Run your first offline model in 30 seconds

```bash
# 1. Pull a verified model from the built-in catalog (with resume + SHA-256 check)
beebit pull qwen3-0.6b

# 2. Launch the minimalist Desktop App (with native file picker, HuggingFace pull & CPU/GPU toggle)
beebit app

# 3. Or launch the OpenCode-style Terminal UI
beebit tui

# 4. Run a single prompt in CLI
beebit run qwen3-0.6b -p "The capital of France is" -n 32

# 5. Or start the OpenAI + Ollama + MCP HTTP server (http://127.0.0.1:11434)
beebit serve qwen3-0.6b --thermal balanced
```

You can also browse any HuggingFace GGUF repo directly from CLI or inside `beebit app`:

```bash
beebit pull unsloth/Qwen3-0.6B-GGUF        # lists GGUF quantizations (native formats first)
beebit pull https://huggingface.co/.../model.gguf
beebit app path/to/any-local-model.gguf    # open any .gguf directly
```

---

## Benchmarks

All numbers below are reproducible from raw reports in [`bench_results/`](bench_results/). Perplexity (`PPL`, lower is better) is measured alongside speed so optimizations never silently degrade output quality.

### 1. `beebit serve` vs Ollama (Same GGUF, CPU-Only HTTP API)

Measured on **Intel Xeon @ 2.20 GHz (4 vCPUs, Linux x86-64 AVX2)** — full report in [kaggle_v0.9.0_linux_cpu.md](bench_results/kaggle_v0.9.0_linux_cpu.md).

| Model | Mode | BeeBit decode (tok/s) | Ollama decode (tok/s) | Delta | RSS (BeeBit vs Ollama) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B-Q4_0** | `t=0` / `t=0.8` | **31.02** / **32.20** | 18.81 / 24.25 | **+65.0%** / **+32.7%** | 493 vs 707 MiB |
| **Llama-3.2-1B-Q4_K_M** | `t=0` / `t=0.8` | **19.12** / **15.68** | 12.23 / 13.59 | **+56.3%** / **+15.4%** | 962 vs 975 MiB |
| **Llama-3.2-3B-Q4_K_M** | `t=0` / `t=0.8` | **6.05** / **6.63** | 5.61 / 6.30 | **+7.8%** / **+5.2%** | — |
| **Qwen3-4B-Q4_K_M** | `t=0` / `t=0.8` | 4.32 / **4.73** | **4.55** / 4.31 | -5.1% / **+9.8%** | — |
| **Qwen2.5-7B-Q4_K_M** | `t=0` / `t=0.8` | **2.96** / 2.38 | 2.72 / **2.71** | **+8.9%** / -12.3% | — |
| **Llama-3.1-8B-Q4_K_M** | `t=0` / `t=0.8` | **2.83** / **3.00** | 2.43 / 2.87 | **+16.8%** / **+4.4%** | — |

### 2. Big Models (3B–8B) vs Official `llama.cpp` (`b13338`) + WikiText-2 PPL

| Model | Metric | `llama.cpp b13338` | BeeBit `turbo-dense` | BeeBit `dense` | WikiText-2 PPL (BB vs llama) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Llama-3.2-3B-Q4_K_M** | `pp512` / `tg64` | 16.84 / 5.83 | **25.62** (+52%) / **6.39** (+10%) | 25.48 / 5.51 | 9.20 vs 8.98 (+2.46%) |
| **Qwen3-4B-Q4_K_M** | `pp512` / `tg64` | 13.06 / 4.48 | **20.09** (+54%) / **5.04** (+13%) | 20.33 / 4.49 | 13.27 vs 13.24 (+0.23%) |
| **Qwen2.5-7B-Q4_K_M** | `pp256` / `tg64` | 8.12 / 2.91 | **12.16** (+50%) / **3.04** (+4%) | 12.13 / 2.76 | 6.94 vs 6.88 (+0.92%) |
| **Llama-3.1-8B-Q4_K_M** | `pp256` / `tg64` | 7.28 / 2.60 | **11.80** (+62%) / **2.97** (+14%) | 11.90 / 2.80 | 6.04 vs 5.97 (+1.17%) |

### 3. BitNet b1.58 2B (`I2_S`) vs Official `microsoft/BitNet` (`bitnet.cpp`)

Built from official `microsoft/BitNet` (Clang 18.1.3) on the same 4-vCPU runner:

| Metric | `bitnet.cpp` | BeeBit `turbo-dense` | BeeBit `dense` |
| --- | ---: | ---: | ---: |
| `pp512` (tok/s) | **34.96** | 27.98 (-20.0%) | 28.12 (-19.6%) |
| `tg128` (tok/s) | 12.90 | **21.57 (+67.2%)** | **15.69 (+21.6%)** |
| WikiText-2 PPL (`6×512`) | *(see [report](bench_results/kaggle_v0.9.0_linux_cpu.md))* | **9.8248** | — |

<details>
<summary><b>Expand full 8-model laptop CPU matrix (Intel Core i7-8565U), GPU & Scalar benchmarks</b></summary>

<br />

Alternating `llama.cpp` (`b12894`) and BeeBit via [`scripts/compare.ps1`](scripts/compare.ps1) on **Intel Core i7-8565U (4C/8T)**; PPL measured with `ctx=512`, `4 chunks` on `eval_rustbook.txt`:

| Model | Engine / Mode | `pp512` (tok/s) | `tg128` (tok/s) | `tg128@512` (tok/s) | PPL | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen3-0.6B-Q4_0** | `llama.cpp` | 125.1 | 19.9 | 17.4 | 13.845 | [2026-12-07_2329.md](bench_results/2026-12-07_2329.md) |
| | `beebit turbo-dense` (default) | 141.4 (+13%) | **33.5 (+68%)** | 21.1 (+21%) | **13.835 (-0.1%)** | |
| | `beebit dense` | 135.3 (+8%) | 23.8 (+19%) | **22.3 (+28%)** | **13.835 (-0.1%)** | |
| **Qwen3-0.6B-Q5_K_M** | `llama.cpp` | **275.7** | 31.4 | 23.8 | **13.543** | [2026-12-09_1706.md](bench_results/2026-12-09_1706.md) |
| | `beebit turbo-dense` | 206.7 (-25%) | **39.1 (+24%)** | **29.9 (+26%)** | 13.587 (+0.3%) | |
| | `beebit dense` | 232.9 (-16%) | 32.6 (+4%) | 25.5 (+7%) | 13.587 (+0.3%) | |
| **Qwen3-1.7B-Q4_K_M** | `llama.cpp` | 61.4 | 8.4 | 10.3 | 11.418 | [2026-12-07_2329.md](bench_results/2026-12-07_2329.md) |
| | `beebit turbo-dense` | 77.1 (+26%) | **14.1 (+67%)** | **11.1 (+8%)** | **11.401 (-0.1%)** | |
| | `beebit dense` | **77.9 (+27%)** | 11.8 (+40%) | 9.8 (-5%) | **11.401 (-0.1%)** | |
| **Qwen2.5-0.5B-Q4_K_M** | `llama.cpp` | 202.6 | 31.4 | 31.9 | **11.192** | [2026-12-09_1731.md](bench_results/2026-12-09_1731.md) |
| | `beebit turbo-dense` | **223.4 (+10%)** | **47.5 (+51%)** | **40.9 (+28%)** | 11.221 (+0.3%) | |
| | `beebit dense` | 222.2 (+10%) | 35.1 (+12%) | 28.9 (-9%) | 11.221 (+0.3%) | |
| **Qwen2.5-1.5B-Q4_K_M** | `llama.cpp` | **112.8** | 14.1 | 13.3 | **8.603** | [2026-12-09_1807.md](bench_results/2026-12-09_1807.md) |
| | `beebit turbo-dense` | 89.5 (-21%) | **17.1 (+22%)** | **15.8 (+19%)** | 8.620 (+0.2%) | |
| | `beebit dense` | 88.0 (-22%) | 14.3 (+2%) | 13.6 (+3%) | 8.620 (+0.2%) | |
| **DeepSeek-R1-Distill-1.5B-Q4_K_M** | `llama.cpp` | **101.4** | 14.2 | 13.4 | 17.195 | [2026-12-09_1807.md](bench_results/2026-12-09_1807.md) |
| | `beebit turbo-dense` | 88.2 (-13%) | **17.1 (+20%)** | **15.8 (+18%)** | **16.937 (-1.5%)** | |
| | `beebit dense` | 87.1 (-14%) | 14.6 (+3%) | 13.6 (+1%) | **16.937 (-1.5%)** | |
| **Llama-3.2-1B-Q4_K_M** | `llama.cpp` | **144.2** | 17.4 | 16.3 | 11.904 | [2026-12-09_1807.md](bench_results/2026-12-09_1807.md) |
| | `beebit turbo-dense` | 117.4 (-19%) | **22.7 (+31%)** | **19.7 (+21%)** | **11.853 (-0.4%)** | |
| | `beebit dense` | 118.0 (-18%) | 18.0 (+3%) | 15.9 (-2%) | **11.853 (-0.4%)** | |
| **Llama-3.2-3B-Q4_K_M** | `llama.cpp` | 41.2 | 7.5 | 6.9 | 9.252 | [2026-12-09_1835.md](bench_results/2026-12-09_1835.md) |
| | `beebit turbo-dense` | 45.7 (+11%) | **8.5 (+14%)** | **7.8 (+12%)** | **9.164 (-1.0%)** | |
| | `beebit dense` | **46.6 (+13%)** | 7.4 (-2%) | 6.9 (-1%) | **9.164 (-1.0%)** | |
| **BitNet-b1.58-2B-4T (`I2_S`)** | `beebit turbo-dense` | 59.7 | 28.2 | 21.3 | 9.462 | [bitnet_report.md](bench_results/bitnet_report.md) |
| (`496.9 MiB` layer RAM) | `beebit dense` | 52.2 | 18.3 | 13.8 | **9.452** | [kaggle_v0.9.0_linux_cpu.md](bench_results/kaggle_v0.9.0_linux_cpu.md) |

- **OpenCL GPU ([gpu_evaluation.md](bench_results/gpu_evaluation.md)):** Optional zero-dependency OpenCL 1.2 offload (`--gpu-layers all|N`, safely skipped by `--gpu-layers auto` on low-CU laptop GPUs) enabling **0.0 MiB CPU layer RAM** on NVIDIA MX230 and Intel UHD 620.
- **Portable Scalar Fallback (`BEEBIT_SCALAR=1`):** `Qwen3-0.6B-Q4_0` (8 threads) runs at `pp512 = 9.27 tok/s`, `tg128 = 9.89 tok/s`, producing identical greedy tokens and passing **37/37** Linux (`36/36` CPU) release tests.

```powershell
# Reproduce local comparison
powershell -ExecutionPolicy Bypass -File scripts\compare.ps1 -Models @("D:\models\Qwen3-0.6B-Q4_0.gguf","D:\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf") -Threads 8 -Reps 3 -Rounds 2
```

</details>

---

## Desktop App, TUI & Thermal Control

- **`beebit app [model]`** — Frameless native desktop window with:
  - **Live hardware telemetry:** real prefill (`pp`), decode (`tg/s`), `ttft`, token count, Radix KV cache hits, and real OS process RSS (`WorkingSetSize` on Windows, `VmRSS` on Linux, `task_info(MACH_TASK_BASIC_INFO)` on macOS).
  - **`+ Models` manager:** native OS `.gguf` file dialog (`comdlg32.dll` / `osascript` / `zenity`), HuggingFace repo ID search (`owner/repo`), direct `https://...gguf` URL download with live progress bar, and 1-click SHA-256 verified catalog.
  - **1-click `CPU / GPU` toggle** (offloads all layers to OpenCL VRAM or returns to CPU live).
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

- **Native exact-repack tile formats:** `Q4_0`, `Q4_1`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `I2_S` (plus 8-bit `Q8` tiles for `F16`/`BF16`/`F32`).
- **Supported architectures & chat templates:** Qwen3, Qwen2/Qwen2.5 (including QKV bias and non-256-multiple widths like `d=896`), DeepSeek-R1-Distill, Llama-3/3.1/3.2, BitNet b1.58 (`ReLU^2` + sub-norms).
- **Model search order:** explicit path → `--models-dir` → `BEEBIT_MODELS_DIR` → `D:\models` (Windows) → `.\models`.

---

## HTTP Server, Security & MCP

`beebit serve [model] [--models-dir <dir>] [--port 11434] [--host 127.0.0.1] [--thermal balanced] [--allow-origin <url>] [--api-key <key>]`

- **OpenAI API:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (JSON + UTF-8-safe SSE streaming)
- **Ollama API (with live dynamic model switching):** `HEAD /`, `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`
- **Desktop Controls & Telemetry:** `GET /api/beebit/status`, `POST /api/beebit/thermal`, `POST /api/beebit/select`, `POST /api/beebit/gpu`, `POST /api/beebit/browse` *(loopback-only)*, `GET /api/beebit/catalog`, `POST /api/beebit/hf`, `POST /api/beebit/pull`, `GET /api/beebit/pull/status`
- **Security defaults:** Rejects cross-origin browser requests (`403`) unless matching loopback (`localhost`/`127.0.0.1`/`[::1]`) or `--allow-origin` / `BEEBIT_ORIGINS`; optional Bearer auth via `--api-key` / `BEEBIT_API_KEY`; enforces HTTPS on `pull` (`--insecure` opt-in for plain HTTP) and strict filename sanitization.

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

- **OpenCL GPU vs CUDA/Vulkan/Metal:** BeeBit includes a zero-dependency OpenCL 1.2 GPU backend for VRAM offload (`0 MiB` CPU layer RAM), not yet dedicated CUDA, Vulkan, or Metal backends. On weak laptop GPUs (e.g. MX230), CPU AVX2 is faster than OpenCL.
- **Prefill gaps on specific formats:** `Q5_K` `pp512` (`-16%` to `-25%` vs `llama.cpp`) and BitNet `I2_S` `pp512` (`-20%` vs `bitnet.cpp`) trail their decode gains (`+24%` to `+67%`).
- **Model families:** Gemma, Phi, Mistral, and MoE architectures are planned for `v1.0+` (see [ROADMAP.md](ROADMAP.md)).
- **No embeddings endpoint yet:** `/v1/embeddings` and `/api/embeddings` are planned for `v1.0`.
- **Full-precision weights:** `F16`/`BF16`/`F32` GGUF models load cleanly and pack into 8-bit `Q8` tiles in RAM (negligible PPL difference, 2–4× smaller RAM); native unquantized float matmul kernels are not implemented.

---

## Sponsors

<div align="center">

**Looking for sponsors**

BeeBit is an independent, zero-dependency open-source local AI project.  
We are currently looking for sponsors to support cross-platform hardware testing (Apple Silicon, AVX-512, RTX GPUs), new model families (Gemma, Mistral, MoE), and long-term maintenance.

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
- Contributors: see [CLA.md](CLA.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
