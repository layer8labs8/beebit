# BeeBit v0.9.0 — Linux CPU Benchmark Report (Ollama, `llama.cpp`, `bitnet.cpp`)

- **Environment:** Kaggle Linux x86-64 CPU (`Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPUs, AVX2 + FMA + F16C)
- **Build:** `beebit 0.9.0` (`1.53 MiB`, 0 warnings), `libbeebit.so` (`1.09 MiB`), 35/35 SIMD + 35/35 Scalar tests PASS
- **v0.9.0 Live Security & Streaming Checks:**
  - `Utf8Stream` (split emoji, CJK, Azerbaijani): HTTP `200`, `U+FFFD` replacement chars = **`0`**
  - CORS / Origin protection: cross-origin `POST /api/generate` -> **`403`**, `POST /mcp` -> **`403`**, `http://localhost:5173` allowed
  - Dynamic Ollama model switch: switched live from `Qwen3-0.6B-Q4_0.gguf` to `Llama-3.2-1B-Instruct-Q4_K_M.gguf` on request

---

## 1. `beebit serve` vs Ollama (Same GGUF, CPU-only HTTP API)

| Model | Size | Mode | BeeBit decode (tok/s) | Ollama decode (tok/s) | Delta | RSS (BeeBit vs Ollama) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | 365 MiB | `temp=0` (greedy) | **31.02** | 18.81 | **+65.0%** | 493 vs 707 MiB |
| `Qwen3-0.6B-Q4_0` | 365 MiB | `temp=0.8` (sampled) | **32.20** | 24.25 | **+32.7%** | 493 vs 707 MiB |
| `Llama-3.2-1B-Q4_K_M` | 770 MiB | `temp=0` (greedy) | **19.12** | 12.23 | **+56.3%** | 962 vs 975 MiB |
| `Llama-3.2-1B-Q4_K_M` | 770 MiB | `temp=0.8` (sampled) | **15.68** | 13.59 | **+15.4%** | 962 vs 975 MiB |
| `Llama-3.2-3B-Q4_K_M` | 1.88 GiB | `temp=0` / `temp=0.8` | **6.05** / **6.63** | 5.61 / 6.30 | **+7.8%** / **+5.2%** | — |
| `Qwen3-4B-Q4_K_M` | 2.33 GiB | `temp=0` / `temp=0.8` | 4.32 / **4.73** | **4.55** / 4.31 | -5.1% / **+9.8%** | — |
| `Qwen2.5-7B-Q4_K_M` | 4.36 GiB | `temp=0` / `temp=0.8` | **2.96** / 2.38 | 2.72 / **2.71** | **+8.9%** / -12.3% | — |
| `Llama-3.1-8B-Q4_K_M` | 4.58 GiB | `temp=0` / `temp=0.8` | **2.83** / **3.00** | 2.43 / 2.87 | **+16.8%** / **+4.4%** | — |

---

## 2. Big Models (3B / 4B / 7B / 8B) vs Official `llama.cpp` (`b13338`) + WikiText-2 PPL

| Model | Size | Metric | `llama.cpp b13338` | BeeBit `turbo-dense` | BeeBit `dense` | WikiText-2 PPL (BeeBit vs `llama.cpp`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `Llama-3.2-3B-Q4_K_M` | 1.88 GiB | `pp512` / `tg64` | 16.84 / 5.83 | **25.62** (+52.1%) / **6.39** (+9.6%) | 25.48 / 5.51 | 9.2039 vs 8.9827 (+2.46%) |
| `Qwen3-4B-Q4_K_M` | 2.33 GiB | `pp512` / `tg64` | 13.06 / 4.48 | **20.09** (+53.8%) / **5.04** (+12.5%) | 20.33 / 4.49 | 13.2674 vs 13.2375 (+0.23%) |
| `Qwen2.5-7B-Q4_K_M` | 4.36 GiB | `pp256` / `tg64` | 8.12 / 2.91 | **12.16** (+49.8%) / **3.04** (+4.5%) | 12.13 / 2.76 | 6.9399 vs 6.8766 (+0.92%) |
| `Llama-3.1-8B-Q4_K_M` | 4.58 GiB | `pp256` / `tg64` | 7.28 / 2.60 | **11.80** (+62.1%) / **2.97** (+14.2%) | 11.90 / 2.80 | 6.0408 vs 5.9707 (+1.17%) |

---

## 3. BitNet b1.58 2B (`I2_S`): BeeBit vs Official `microsoft/BitNet` (`bitnet.cpp`)

Built from official `microsoft/BitNet` with Clang 18.1.3 (`-DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON`) on the same 4-vCPU Xeon runner:

| Metric | `bitnet.cpp` (default) | `bitnet.cpp` (`-b 1`) | BeeBit `turbo-dense` | BeeBit `dense` |
| --- | ---: | ---: | ---: | ---: |
| `pp512` (tok/s) | **34.96** | 12.02 | 27.98 (-20.0%) | 28.12 (-19.6%) |
| `tg128` (tok/s) | 12.90 | 13.02 | **21.57 (+67.2%)** | **15.69 (+21.6%)** |
| WikiText-2 PPL (`6×512`) | *(upstream `llama-perplexity` returned `104.7`)* | — | **9.8248** | — |

*Note:* Upstream `bitnet.cpp`'s `llama-perplexity` binary returned `104.7` on `BitNet-b1.58-2B-4T-i2_s.gguf` (likely a BOS/kernel mismatch in upstream `llama-perplexity`), so we report BeeBit's own measured WikiText-2 PPL (`9.8248`) rather than claiming a perplexity advantage over `bitnet.cpp`.
