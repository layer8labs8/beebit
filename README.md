<div align="center">

<img src="assets/beebit.svg" width="76" height="76" alt="BeeBit emblem" />

# BeeBit

**A ~1.8 MB single-file, zero-dependency GGUF LLM inference engine in pure Rust.**

Run local LLMs (0.5B–8B & BitNet 1.58-bit) with a built-in **Desktop App**, **Terminal UI**, **OpenAI/Ollama HTTP API**, **MCP Server**, and **C Shared Library** — with **0 external crates** and no runtime installation.

[![CI](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml/badge.svg)](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/layer8labs8/beebit?include_prereleases&style=flat&color=d49b2a)](https://github.com/layer8labs8/beebit/releases)
[![Stars](https://img.shields.io/github/stars/layer8labs8/beebit?style=flat&color=d49b2a&label=stars)](https://github.com/layer8labs8/beebit/stargazers)
[![Downloads](https://img.shields.io/github/downloads/layer8labs8/beebit/total?style=flat&color=2c2c33&label=downloads)](https://github.com/layer8labs8/beebit/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-2c2c33?style=flat)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates-0%20dependencies-1f1f23?style=flat)](#architecture--simd-backends)
[![Binary Size](https://img.shields.io/badge/binary-~1.8%20MB-1f1f23?style=flat)](#quick-start)

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Desktop App & TUI](#desktop-app-tui--thermal-control) · [HTTP API & MCP](#http-server-security--mcp) · [C API](#c-api-shared-library) · [Limitations](#limitations) · [Report a bug](#feedback--bug-reports)

<br />

<img src="assets/beebit_app_preview.png" width="880" alt="BeeBit Desktop App running Qwen3-1.7B offline on CPU AVX2" />

<sub><i><code>beebit app</code> running <code>Qwen3-1.7B-Q4_K_M</code> completely offline on laptop CPU AVX2 — live prefill/decode tok/s, real OS process RSS, native <code>.gguf</code> picker, HuggingFace pull, and 1-click CPU/GPU switch.</i></sub>

</div>

---

## Why BeeBit?

| | BeeBit (`v0.9.3`) | Typical Local LLM Stack |
| --- | --- | --- |
| **Executable size** | **~1.8 MB** single binary (Windows `.exe`, static Linux `musl`, macOS ARM64) | 100 MB – 2+ GB runtime & libraries |
| **External dependencies** | **0 crates** (pure Rust `std` + runtime-dispatched SIMD) | CMake, C++ toolchain, Go/Python/Electron |
| **Built-in interfaces** | **Desktop App** (`beebit app` or double-click `.exe`), **TUI** (`beebit tui`), **CLI**, **OpenAI/Ollama API**, **MCP**, **C DLL** | Separate daemon + separate Web UI + separate MCP bridge |
| **Native quantization** | `Q4_0`, `Q4_1`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, **BitNet `I2_S` (1.58-bit)** | BitNet typically requires a separate `bitnet.cpp` fork |
| **x86-64 CPU throughput** | On a 4-vCPU Xeon (Kaggle): **+35%…+59%** prefill & **+8%…+32%** decode vs `llama.cpp` (`0.6B–8B`), **+1%…+23%** vs `Ollama` (`0.6B–4B`), **+67%** decode vs `bitnet.cpp`. Results vary by CPU: on a 4C/8T laptop (i7-8565U) decode is ahead but `Q4_K_M` prefill trails `llama.cpp` by 13–25% | Reference baselines (see [Benchmarks](#benchmarks); macOS is CPU-only NEON, no Metal yet) |

### What's new in v0.9.3

- **Mixture-of-experts models:** Qwen3-MoE (Qwen3-30B-A3B) and Qwen2-MoE (Qwen1.5-MoE-A2.7B). On one 4-vCPU Xeon with the model in RAM, Qwen3-30B-A3B runs at **22.5 / 7.76 tok/s** (prefill / decode) vs **18.1 / 7.32** for ik_llama.cpp and **11.4 / 6.78** for llama.cpp, same perplexity ([report](bench_results/kaggle_moe_compare.md), with the machine's measured RAM bandwidth).
- **Models bigger than RAM:** when a MoE model does not fit, BeeBit streams experts from disk with a cache, chosen automatically. On a 16 GB PC Qwen3-30B-A3B decodes at **5.7-6.3 tok/s vs 1.6** for llama.cpp ([report](bench_results/kaggle_moe_16gb.md)).
- **TUI Tab completion** for commands and model names (Windows and Linux).
- **Same output on every dense model:** perplexity and greedy answers bit-identical to v0.9.2 on 10 local models (Qwen3, Qwen2.5, Llama-3.2, DeepSeek-R1-Distill, BitNet). Full list in [CHANGELOG.md](CHANGELOG.md).

### What's new in v0.9.2

- **Context length you can change:** `-c 8192` on any command, a `ctx` picker in the Desktop App (shows the RAM each size needs), or Ollama `num_ctx` per request. Capped at the model's trained length and at free RAM, with a clear message.
- **`--kv-type q8`:** 8-bit context memory, **44% less KV RAM**, same speed (faster at long context). Off by default.
- **Embeddings API** (`/v1/embeddings`, `/api/embed`), **tool calling** and **JSON mode** for the OpenAI and Ollama APIs.
- **First run on a clean PC:** starter-model offer, one models folder (`~/.beebit/models`), clear messages for a missing, broken or half-downloaded model, a busy port, or no internet.
- **Same quality, same speed:** f16 perplexity is bit-identical to v0.9.1 on 4 models, speed equal on the same machine ([check](#4-v092-regression-check-same-quality-same-speed)). Full list in [CHANGELOG.md](CHANGELOG.md).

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
> **macOS (Apple Silicon):** The release binary is unsigned — clear quarantine on first run with `xattr -d com.apple.quarantine beebit`. BeeBit runs CPU-only via ARM64 NEON (no Metal GPU yet), so it is slower than Ollama / `llama.cpp` Metal on Mac. Prefer building from source? Option 2 below needs only `cargo`.

### Option 2 — Build from source (only `rustc` / `cargo` needed)

```bash
git clone https://github.com/layer8labs8/beebit.git
cd beebit
cargo build --release
# Output: target/release/beebit.exe (~1.8 MB) or target/release/beebit (~1.7 MB)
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

## Benchmarks

All numbers below are reproducible from raw reports in [`bench_results/`](bench_results/) and [`scripts/kaggle_bench_v091.py`](scripts/kaggle_bench_v091.py). Perplexity (`PPL`, lower is better) is measured over **20 chunks × 512 ctx (`10,240` tokens)** with identical BOS chunking alongside speed so optimizations never silently degrade output quality.

### 1. Fair Linux x86-64 CPU vs `llama.cpp b13378` (`-t 2` & `-t 4` ABBA) + `20×512` WikiText-2 PPL

Measured on **Intel Xeon @ 2.20 GHz (2 physical cores / 4 vCPUs, AVX2 + FMA + F16C)** in ABBA order (`llama -> beebit_td -> beebit_d -> beebit_td -> llama`), reporting medians — full report in [kaggle_v0.9.1_linux_cpu.md](bench_results/kaggle_v0.9.1_linux_cpu.md).

| Model | Metric | `-t 2` physical (`BB` vs `llama`) | `-t 4` vCPUs (`BB` vs `llama`) | WikiText-2 PPL `20×512` (`BB` vs `llama`) | PPL Delta |
| --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B-Q4_0** | `pp512` / `tg128` | **150.9** (+59%) / **40.6** (+32%) | **162.0** (+45%) / **47.8** (+23%) | `25.49` vs `25.45` | `+0.16%` |
| **Llama-3.2-1B-Q4_K_M** | `pp512` / `tg128` | **86.1** (+43%) / **20.8** (+26%) | **93.9** (+49%) / **26.2** (+20%) | `16.22` vs `16.21` | **`+0.02%`** |
| **DeepSeek-R1-Distill-1.5B** | `pp512` / `tg128` | **62.8** (+44%) / **16.2** (+24%) | **68.3** (+55%) / **19.0** (+11%) | `44.84` vs `45.26` | **`-0.92%`** |
| **Llama-3.2-3B-Q4_K_M** | `pp512` / `tg64` | **27.1** (+47%) / **7.37** (+18%) | **29.4** (+54%) / **9.17** (+12%) | `11.89` vs `11.89` | **`-0.02%`** |
| **Qwen3-4B-Q4_K_M** | `pp512` / `tg64` | **20.9** (+50%) / **5.86** (+19%) | **22.6** (+56%) / **7.17** (+10%) | `16.38` vs `16.33` | `+0.34%` |
| **Qwen2.5-7B-Q4_K_M** | `pp256` / `tg64` | **10.2** (+35%) / 2.65 (-1.9%) | **13.4** (+55%) / **4.31** (+7.5%) | `7.41` vs `7.41` | **`-0.02%`** |
| **Llama-3.1-8B-Q4_K_M** | `pp256` / `tg64` | **11.1** (+50%) / **3.08** (+12%) | **11.9** (+52%) / **3.78** (+12%) | `8.40` vs `8.40` | **`-0.04%`** |

<sub><i>Batched <code>beebit ppl</code> is also 12%–22% faster in wall-clock time than <code>llama-perplexity</code> on 3B–8B models (e.g. <code>Llama-3.1-8B</code> 20×512: 1112s vs 1420s). Full <code>dense</code> medians and <code>mean ± std</code> are in <a href="bench_results/kaggle_v0.9.1_linux_cpu.md">kaggle_v0.9.1_linux_cpu.md</a>.</i></sub>

### 2. `beebit serve` vs `Ollama 0.40.22` (Same GGUF, CPU-Only HTTP API, `-t 4`)

| Model | Mode | BeeBit decode (tok/s) | Ollama decode (tok/s) | Delta | RSS (BeeBit vs Ollama) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B-Q4_0** | `t=0` / `t=0.8` | **41.61** / **45.25** | 37.24 / 36.78 | **+11.7%** / **+23.0%** | 491 vs 703 MiB |
| **Llama-3.2-1B-Q4_K_M** | `t=0` / `t=0.8` | **23.61** / **24.25** | 21.81 / 21.29 | **+8.3%** / **+13.9%** | 952 vs 973 MiB |
| **Llama-3.2-3B-Q4_K_M** | `t=0` / `t=0.8` | **8.22** / **8.73** | 7.82 / 8.12 | **+5.1%** / **+7.5%** | 2179 vs 2286 MiB |
| **Qwen3-4B-Q4_K_M** | `t=0` / `t=0.8` | **6.40** / **6.82** | 6.35 / 6.43 | **+0.8%** / **+6.1%** | 2629 vs 2792 MiB |
| **Qwen2.5-7B-Q4_K_M** | `t=0` / `t=0.8` | 3.74 / **4.08** | **3.86** / 3.97 | -3.1% / **+2.8%** | 5090 vs 4688 MiB |
| **Llama-3.1-8B-Q4_K_M** | `t=0` / `t=0.8` | 3.20 / **3.67** | **3.71** / 3.64 | -13.7% / **+0.8%** | 5273 vs 5081 MiB |

### 3. BitNet b1.58 2B (`I2_S`) vs Official `microsoft/BitNet` (`bitnet.cpp`)

Built from official `microsoft/BitNet` (Clang 18.1.3) on the same 4-vCPU runner ([kaggle_v0.9.0_linux_cpu.md](bench_results/kaggle_v0.9.0_linux_cpu.md)); 20-chunk WikiText-2 PPL re-measured on `v0.9.1`:

| Metric | `bitnet.cpp` | BeeBit `turbo-dense` | BeeBit `dense` |
| --- | ---: | ---: | ---: |
| `pp512` (tok/s) | **34.96** | 27.98 (-20.0%) | 28.12 (-19.6%) |
| `tg128` (tok/s) | 12.90 | **21.57 (+67.2%)** | **15.69 (+21.6%)** |
| WikiText-2 PPL (`20×512`) | *(unsupported upstream)* | **16.8362 ± 0.7034** | — |

### 4. v0.9.2 regression check: same quality, same speed

Every release is checked against the previous one on Kaggle (`Intel Xeon @ 2.20 GHz`, 4 vCPUs, `-t 4`): all Rust tests with SIMD and scalar, end-to-end tests per model, WikiText-2 PPL, and a same-machine speed A/B with versions interleaved (`v0.9.1 → … → v0.9.2 → … → v0.9.1`, 2 passes). Reports: [kaggle_v0.9.2_check.md](bench_results/kaggle_v0.9.2_check.md), [kaggle_v0.9.2_speed_ab.md](bench_results/kaggle_v0.9.2_speed_ab.md).

| Model | PPL `20×512` v0.9.1 → v0.9.2 | Speed v0.9.2 vs v0.9.1 (`pp512` / `tg128`) | PPL q8 KV vs f16 (`20×512` / `4×2048`) | KV RAM @ 4096, f16 → q8 |
| --- | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B-Q4_0** | `25.4947` → `25.4947` | +1.1% / +3.3% | +1.47% / +0.65% | 448 → **252 MiB** |
| **Llama-3.2-1B-Q4_K_M** | `16.2172` → `16.2172` | +0.7% / −0.9% | +0.18% / +0.07% | 128 → **72 MiB** |
| **DeepSeek-R1-Distill-1.5B** | `44.8417` → `44.8417` | −0.2% / −0.7% | +0.81% / +2.56% | 112 → **63 MiB** |
| **BitNet-b1.58-2B-4T** | `16.8362` → `16.8362` | +0.2% / +1.3% | +0.17% / −0.03% | 300 → **169 MiB** |

<sub><i>Speed differences are within run-to-run noise. q8 KV decode speed equals f16, and is faster deep into a long prompt (Qwen3-0.6B after ~1700 tokens: 13.3 → 16.7 tok/s). q8 costs most on Qwen-family models, whose keys have large outliers; f16 stays the default.</i></sub>

<details>
<summary><b>Expand full 8-model laptop CPU matrix (Intel Core i7-8565U), GPU & Scalar benchmarks</b></summary>

<br />

Alternating `llama.cpp` (`b12894`) and BeeBit (`v0.9.0`) via [`scripts/compare.ps1`](scripts/compare.ps1) on **Intel Core i7-8565U (4C/8T)**; `eval_rustbook.txt` `4-chunk` PPLs are legacy `v0.9.0` numbers (see the authoritative `20×512` BOS-matched WikiText-2 PPL table above for `v0.9.1`):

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
- **Supported architectures & chat templates:** Qwen3, Qwen2/Qwen2.5 (including QKV bias and non-256-multiple widths like `d=896`), DeepSeek-R1-Distill, Llama-3/3.1/3.2, BitNet b1.58 (`ReLU^2` + sub-norms), mixture-of-experts Qwen3-MoE (Qwen3-30B-A3B) and Qwen2-MoE (Qwen1.5-MoE-A2.7B, shared experts). MoE models that do not fit in free RAM keep their experts on disk and read them on demand (automatic; the in-RAM path is unchanged when the model fits).
- **Context length:** default `2048` tokens; change it with `-c 8192` (`run`, `serve`, `app`, `tui`), from the `ctx` picker in the web UI (shows the RAM each size needs), or per request with Ollama's `options.num_ctx`. BeeBit caps it at the model's trained length and at what fits in free RAM, and says so. `--kv-type q8` (or `BEEBIT_KV_TYPE=q8`) stores the context memory as int8 instead of f16: about 44% less RAM for the same context (Qwen3-0.6B at 4096 tokens: 448 → 252 MiB). CPU only; with GPU layers it stays f16.
- **Where models live:** downloads go to `C:\Users\<you>\.beebit\models` (`~/.beebit/models` on Linux/macOS), the same folder whichever way BeeBit is started. Portable mode: put a `models` folder next to `beebit.exe` (e.g. on a USB stick) and BeeBit uses it. Models can be named with or without `.gguf`.
- **Model search order:** explicit path → `--models-dir` → `BEEBIT_MODELS_DIR` → `models` next to the exe → `~/.beebit/models` → `D:\models` (Windows) → `.\models`. Files that are not GGUF models are skipped.

---

## HTTP Server, Security & MCP

`beebit serve [model] [--models-dir <dir>] [--port 11434] [--host 127.0.0.1] [--thermal balanced] [--allow-origin <url>] [--api-key <key>]`

- **OpenAI API:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (JSON + UTF-8-safe SSE streaming), `POST /v1/embeddings`
- **Ollama API (with live dynamic model switching):** `HEAD /`, `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `POST /api/embeddings`
- **Desktop Controls & Telemetry:** `GET /api/beebit/status`, `POST /api/beebit/thermal`, `POST /api/beebit/select`, `POST /api/beebit/gpu`, `POST /api/beebit/browse` *(loopback-only)*, `GET /api/beebit/catalog`, `POST /api/beebit/hf`, `POST /api/beebit/pull`, `GET /api/beebit/pull/status`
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

- **Results vary by CPU:** the headline numbers come from a 4-vCPU Xeon. On the i7-8565U laptop, `Q4_K_M` prefill is 13–25% behind `llama.cpp` while decode is ahead. Please share your own numbers in an issue.
- **macOS (Apple Silicon):** Unsigned binary (requires `xattr -d com.apple.quarantine beebit` on first run) and CPU-only ARM64 NEON with no Metal GPU backend yet — expect BeeBit on macOS to be slower than Ollama or `llama.cpp` with Metal.
- **OpenCL GPU vs CUDA/Vulkan/Metal:** BeeBit includes a zero-dependency OpenCL 1.2 GPU backend for VRAM offload (`0 MiB` CPU layer RAM), not yet dedicated CUDA, Vulkan, or Metal backends. On weak laptop GPUs (e.g. MX230), CPU AVX2 is faster than OpenCL.
- **Large-model memory bandwidth:** On 7B–8B models, single-token CPU decode is RAM-bandwidth bound (`~3–4 tok/s` on 4-vCPU Xeon, matching Ollama at `t=0.8`); draft-model speculative decoding (`0.6B -> 4B/8B`) is the planned lever for higher decode speed.
- **Prefill gaps on specific formats:** `Q5_K` `pp512` (`-16%` to `-25%` vs `llama.cpp`) and BitNet `I2_S` `pp512` (`-20%` vs `bitnet.cpp`) trail their decode gains (`+24%` to `+67%`).
- **Model families:** Gemma, Phi, Mistral, OLMoE and Mixtral are planned (see [ROADMAP.md](ROADMAP.md)).
- **Embeddings:** last-token pooled and L2-normalised (the method used by `Qwen3-Embedding`). Chat models also return vectors, but use a dedicated embedding model for search/RAG quality.
- **Tool calling & JSON mode:** OpenAI `tools` → `tool_calls` and Ollama `tools`; `response_format` (`json_object` / `json_schema`) and Ollama `format`. JSON is requested through the prompt and cleaned up (first valid JSON value is returned); it is not grammar-constrained decoding yet. Tool calling needs a model trained for it: `qwen3-1.7b` and larger work well, `0.6B` sometimes answers in text instead.
- **Model names:** a request whose `model` is not found locally is answered by the loaded model (like `llama-server`), so OpenAI SDK defaults such as `gpt-4o-mini` work; the server log notes it once per name.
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
- **Governance & Trust:** [SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md) · [CHANGELOG.md](CHANGELOG.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [ROADMAP.md](ROADMAP.md)
