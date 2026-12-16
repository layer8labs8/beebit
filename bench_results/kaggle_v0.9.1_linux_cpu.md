# BeeBit v0.9.1 — Fair Linux CPU Benchmark & 20-Chunk Perplexity Report

Reproducible via [`scripts/kaggle_bench_v091.py`](../scripts/kaggle_bench_v091.py) (executed across 4 parallel Kaggle Linux x86-64 CPU runners on identical hardware).

- **Date (UTC):** `2026-12-16`
- **Hardware:** `Intel(R) Xeon(R) CPU @ 2.20GHz` (`2` physical cores / `4` vCPUs, AVX2 + FMA + F16C, no AVX-512 VNNI)
- **Tool Versions:**
  - `beebit 0.9.1` (`rustc 1.100.1 (20ddd0171 2026-11-25)`)
  - `llama.cpp b13378` (`llama-bench` & `llama-perplexity`)
  - `Ollama 0.40.22` (CPU-only, `OLLAMA_NUM_GPU=0`, identical GGUF files)
- **Build & Unit Tests:** `beebit` = `1.705 MiB`, `libbeebit.so` = `1.088 MiB`, **36/36 SIMD + 36/36 Scalar (`BEEBIT_SCALAR=1`) tests PASS**
- **Live v0.9.1 Security & Streaming Checks:**
  - DNS-rebinding `GET /api/tags` with `Host: evil.attacker.com:11434` -> **`403`**
  - `GET /api/tags` with `Host: beebit.localhost:11434` -> **`200`**
  - Cross-origin `POST /api/generate` with `Origin: https://evil.example` -> **`403`**
  - `Utf8Stream` emoji / CJK / Azerbaijani SSE streaming -> HTTP **`200`**, `U+FFFD` replacement chars = **`0`**

---

## 1. Fair WikiText-2 Perplexity (`20 chunks x 512 ctx` = 10,240 tokens, BOS-matched)

Both `llama-perplexity` (`b13378`) and `beebit ppl` (`v0.9.1` batched `eval_chunk_nlls` + BOS parity fix) evaluated the exact same `wiki.test.raw` file, chunk size (`512`), chunk count (`20`), and thread count (`-t 4`).

| Model | Chunks | `llama-perplexity b13378` | BeeBit `v0.9.1` `ppl` | Delta | Wall Time (BeeBit vs `llama`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | 20×512 | `25.4543 ± 1.1910` | `25.4947 ± 1.1932` | **+0.16%** | 141s vs 109s |
| `Llama-3.2-1B-Q4_K_M` | 20×512 | `16.2143 ± 0.6622` | `16.2172 ± 0.6623` | **+0.02%** | 217s vs 194s |
| `DeepSeek-R1-Distill-1.5B-Q4_K_M` | 20×512 | `45.2577 ± 2.3752` | `44.8417 ± 2.3492` | **-0.92%** | **240s** vs 249s |
| `Llama-3.2-3B-Q4_K_M` | 20×512 | `11.8942 ± 0.4663` | `11.8922 ± 0.4662` | **-0.02%** | **514s** vs 584s |
| `Qwen3-4B-Q4_K_M` | 20×512 | `16.3271 ± 0.8290` | `16.3831 ± 0.8312` | **+0.34%** | **645s** vs 745s |
| `Qwen2.5-7B-Q4_K_M` | 20×512 | `7.4142 ± 0.2742` | `7.4126 ± 0.2740` | **-0.02%** | **1063s** vs 1345s |
| `Llama-3.1-8B-Q4_K_M` | 20×512 | `8.4017 ± 0.2930` | `8.3981 ± 0.2930` | **-0.04%** | **1112s** vs 1420s |
| `BitNet-b1.58-2B-4T-i2_s` | 20×512 | *(unsupported upstream)* | `16.8362 ± 0.7034` | — | 455s |

---

## 2. Fair ABBA Speed vs `llama.cpp b13378` — Physical Cores (`-t 2`)

ABBA order (`llama -> beebit turbo-dense -> beebit dense -> beebit turbo-dense -> llama`), identical `-t 2` (2 physical Xeon cores, no hyperthreading), reporting median (`llama` also shows `mean ± std`).

| Model | Metric | `llama.cpp b13378` median (mean ± std) | BeeBit `turbo-dense` median | Delta | BeeBit `dense` median | Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | `pp512` | 95.05 (94.42 ± 1.69) | **150.86** | **+58.7%** | **151.65** | **+59.5%** |
| `Qwen3-0.6B-Q4_0` | `tg128` | 30.81 (30.83 ± 0.36) | **40.56** | **+31.6%** | **30.91** | +0.3% |
| `Llama-3.2-1B-Q4_K_M` | `pp512` | 60.27 (58.09 ± 4.61) | **86.11** | **+42.9%** | **85.21** | **+41.4%** |
| `Llama-3.2-1B-Q4_K_M` | `tg128` | 16.49 (16.44 ± 0.29) | **20.76** | **+25.9%** | 15.85 | -3.9% |
| `DeepSeek-R1-Distill-1.5B-Q4_K_M` | `pp512` | 43.79 (43.76 ± 0.28) | **62.84** | **+43.5%** | **62.65** | **+43.1%** |
| `DeepSeek-R1-Distill-1.5B-Q4_K_M` | `tg128` | 13.06 (12.68 ± 1.01) | **16.20** | **+24.0%** | **13.49** | +3.3% |
| `Llama-3.2-3B-Q4_K_M` | `pp512` | 18.50 (18.50 ± 0.04) | **27.11** | **+46.5%** | **24.38** | **+31.8%** |
| `Llama-3.2-3B-Q4_K_M` | `tg64` | 6.24 (6.25 ± 0.04) | **7.37** | **+18.1%** | **6.27** | +0.5% |
| `Qwen3-4B-Q4_K_M` | `pp512` | 13.95 (13.85 ± 0.23) | **20.88** | **+49.7%** | **20.89** | **+49.7%** |
| `Qwen3-4B-Q4_K_M` | `tg64` | 4.92 (4.92 ± 0.03) | **5.86** | **+19.1%** | **5.18** | +5.3% |
| `Qwen2.5-7B-Q4_K_M` | `pp256` | 7.58 (7.48 ± 0.48) | **10.21** | **+34.7%** | **10.40** | **+37.2%** |
| `Qwen2.5-7B-Q4_K_M` | `tg64` | **2.70** (2.69 ± 0.35) | 2.65 | -1.9% | 2.55 | -5.6% |
| `Llama-3.1-8B-Q4_K_M` | `pp256` | 7.40 (7.40 ± 0.12) | **11.11** | **+50.1%** | **10.77** | **+45.5%** |
| `Llama-3.1-8B-Q4_K_M` | `tg64` | 2.75 (2.75 ± 0.08) | **3.08** | **+12.0%** | **2.81** | +2.2% |

---

## 3. Fair ABBA Speed vs `llama.cpp b13378` — All vCPUs (`-t 4`)

Same ABBA protocol with `-t 4` (all 4 hardware threads on both engines).

| Model | Metric | `llama.cpp b13378` median (mean ± std) | BeeBit `turbo-dense` median | Delta | BeeBit `dense` median | Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | `pp512` | 112.01 (112.33 ± 1.06) | **161.97** | **+44.6%** | **161.36** | **+44.1%** |
| `Qwen3-0.6B-Q4_0` | `tg128` | 38.84 (38.62 ± 0.62) | **47.84** | **+23.2%** | 37.68 | -3.0% |
| `Llama-3.2-1B-Q4_K_M` | `pp512` | 63.15 (63.12 ± 0.42) | **93.92** | **+48.7%** | **94.75** | **+50.0%** |
| `Llama-3.2-1B-Q4_K_M` | `tg128` | 21.88 (21.97 ± 0.27) | **26.23** | **+19.9%** | 20.32 | -7.1% |
| `DeepSeek-R1-Distill-1.5B-Q4_K_M` | `pp512` | 44.09 (43.83 ± 2.11) | **68.32** | **+55.0%** | **68.95** | **+56.4%** |
| `DeepSeek-R1-Distill-1.5B-Q4_K_M` | `tg128` | 17.11 (16.93 ± 0.57) | **18.95** | **+10.8%** | 16.45 | -3.9% |
| `Llama-3.2-3B-Q4_K_M` | `pp512` | 19.05 (19.03 ± 0.08) | **29.36** | **+54.1%** | **28.26** | **+48.3%** |
| `Llama-3.2-3B-Q4_K_M` | `tg64` | 8.22 (8.21 ± 0.07) | **9.17** | **+11.6%** | 7.88 | -4.1% |
| `Qwen3-4B-Q4_K_M` | `pp512` | 14.55 (14.54 ± 0.04) | **22.62** | **+55.5%** | **22.59** | **+55.3%** |
| `Qwen3-4B-Q4_K_M` | `tg64` | 6.53 (6.52 ± 0.04) | **7.17** | **+9.8%** | 6.40 | -2.0% |
| `Qwen2.5-7B-Q4_K_M` | `pp256` | 8.64 (8.64 ± 0.04) | **13.38** | **+54.9%** | **13.38** | **+54.9%** |
| `Qwen2.5-7B-Q4_K_M` | `tg64` | 4.01 (4.02 ± 0.02) | **4.31** | **+7.5%** | 3.94 | -1.7% |
| `Llama-3.1-8B-Q4_K_M` | `pp256` | 7.78 (7.77 ± 0.02) | **11.86** | **+52.4%** | **12.09** | **+55.4%** |
| `Llama-3.1-8B-Q4_K_M` | `tg64` | 3.39 (3.34 ± 0.28) | **3.78** | **+11.5%** | **3.57** | +5.3% |

---

## 4. `beebit serve` vs `Ollama 0.40.22` (Same GGUF, CPU-Only HTTP API, `-t 4`)

ABBA-alternated `/api/generate` requests (`raw: true`, `num_ctx: 2048`, `num_thread: 4`, `num_gpu: 0`), reporting median decode tok/s and process-tree RSS.

| Model | Mode | BeeBit decode (tok/s) | Ollama decode (tok/s) | Delta | RSS (BeeBit vs Ollama) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B-Q4_0` | `t=0` / `t=0.8` | **41.61** / **45.25** | 37.24 / 36.78 | **+11.7%** / **+23.0%** | 491 vs 703 MiB |
| `Llama-3.2-1B-Q4_K_M` | `t=0` / `t=0.8` | **23.61** / **24.25** | 21.81 / 21.29 | **+8.3%** / **+13.9%** | 952 vs 973 MiB |
| `Llama-3.2-3B-Q4_K_M` | `t=0` / `t=0.8` | **8.22** / **8.73** | 7.82 / 8.12 | **+5.1%** / **+7.5%** | 2179 vs 2286 MiB |
| `Qwen3-4B-Q4_K_M` | `t=0` / `t=0.8` | **6.40** / **6.82** | 6.35 / 6.43 | **+0.8%** / **+6.1%** | 2629 vs 2792 MiB |
| `Qwen2.5-7B-Q4_K_M` | `t=0` / `t=0.8` | 3.74 / **4.08** | **3.86** / 3.97 | -3.1% / **+2.8%** | 5090 vs 4688 MiB |
| `Llama-3.1-8B-Q4_K_M` | `t=0` / `t=0.8` | 3.20 / **3.67** | **3.71** / 3.64 | -13.7% / **+0.8%** | 5273 vs 5081 MiB |
