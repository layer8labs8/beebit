# GPU Evaluation Report (T19)

Measured on 2026-12-09 on the reference Windows x86_64 laptop:
- **CPU:** Intel Core i7-8565U (4C/8T, Whiskey Lake, AVX2 + FMA + F16C, dual-channel DDR4-2400 ~38.4 GiB/s)
- **Discrete GPU (`0` / `Vulkan0`):** NVIDIA GeForce MX230 (2048 MiB dedicated GDDR5, 64-bit ~48 GiB/s, 2 OpenCL CUs)
- **Integrated GPU (`1` / `Vulkan1`):** Intel UHD Graphics 620 (shared system RAM, `uma: 1`, 24 OpenCL CUs)
- **Engines tested:**
  - BeeBit (`beebit.exe`, pure-Rust CPU AVX2 + dynamic `OpenCL.dll`)
  - `llama.cpp` CPU (`b12894` / `ba16f3f8c`)
  - `llama.cpp` Vulkan (`b13098` / `7b9a6d7ec`)

---

## 1. Device Enumeration

`beebit gpu`:
```text
[0] NVIDIA GeForce MX230 (NVIDIA Corporation) | VRAM: 2048 MiB (safe budget: 1679 MiB, max alloc: 512 MiB) | CUs: 2 | MaxWG: 1024
[1] Intel(R) UHD Graphics 620 (Intel(R) Corporation) | VRAM: 3216 MiB (safe budget: 2637 MiB, max alloc: 1608 MiB) | CUs: 24 | MaxWG: 256
```

`llama-bench.exe --list-devices` (Vulkan `b13098`):
```text
Vulkan0: NVIDIA GeForce MX230 (2198 MiB, 1900 MiB free) | uma: 0 | fp16: 0 | int dot: 1 | matrix cores: none
Vulkan1: Intel(R) UHD Graphics 620 (3617 MiB, 3617 MiB free) | uma: 1 | fp16: 0 | int dot: 0 | matrix cores: none
```

---

## 2. Benchmark Results (`pp512`, `tg128`, `-r 2`)

CPU runs use `-t 8`. GPU runs offload all layers (`BeeBit: --gpu-layers all --mode dense`, `llama.cpp: -ngl 99`).

### Qwen3-0.6B (`Q4_0`, 358.8 MiB)

| Engine & Backend | CPU Layer RAM | `pp512` (tok/s) | `tg128` (tok/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| **BeeBit CPU AVX2 (`turbo-dense`)** | 236.8 MiB | 356.23 ± 8.03 | **45.73 ± 2.77** | Fastest `tg128` on this host |
| BeeBit CPU AVX2 (`dense`) | 236.8 MiB | 246.24 ± 5.10 | 38.80 ± 0.28 | Zero-loss reference CPU |
| `llama.cpp` CPU AVX2 | — | 165.92 ± 2.69 | 36.80 ± 0.03 | `b12894` CPU baseline |
| `llama.cpp` Vulkan0 (MX230) | — | **476.98 ± 0.38** | 45.49 ± 1.43 | Batched Vulkan GEMM helps `pp512` |
| BeeBit OpenCL 0 (MX230) | **0.0 MiB** | 55.71 ± 2.36 | 32.15 ± 0.02 | Full offload saves 237 MiB CPU RAM |
| BeeBit OpenCL 1 (UHD 620) | **0.0 MiB** | 30.63 ± 0.09 | 12.17 ± 0.05 | Competes with CPU for DDR4 bandwidth |
| `llama.cpp` Vulkan1 (UHD 620) | — | crashed | crashed | Access violation (`0xC0000005`) during `load_tensors` |

### Llama-3.2-1B-Instruct (`Q4_K_M`, 770.3 MiB)

| Engine & Backend | CPU Layer RAM | `pp512` (tok/s) | `tg128` (tok/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| **BeeBit CPU AVX2 (`turbo-dense`)** | 570.5 MiB | 147.73 ± 22.55 | **23.83 ± 0.05** | Beats both Vulkan and OpenCL on `tg128` |
| BeeBit CPU AVX2 (`dense`) | 570.5 MiB | 125.90 ± 0.57 | 18.81 ± 0.01 | Matches `llama.cpp` CPU `tg128` |
| `llama.cpp` CPU AVX2 | — | 121.29 ± 0.10 | 18.80 ± 0.03 | `b12894` CPU baseline |
| `llama.cpp` Vulkan0 (MX230) | — | **170.60 ± 1.69** | 22.13 ± 0.41 | +15% vs BeeBit `pp512`, -7% vs BeeBit `tg128` |
| BeeBit OpenCL 0 (MX230) | **0.0 MiB** | 29.77 ± 1.27 | 15.78 ± 0.89 | Full offload saves 570 MiB CPU RAM |
| BeeBit OpenCL 1 (UHD 620) | **0.0 MiB** | 18.99 ± 0.12 | 6.80 ± 0.01 | Integrated shared-RAM bottleneck |
| `llama.cpp` Vulkan1 (UHD 620) | — | crashed | crashed | Access violation (`0xC0000005`) during `load_tensors` |

---

## 3. Root-Cause Analysis

1. **Token generation (`tg128`) is memory-bandwidth bound:**
   On this ultrabook, discrete MX230 GDDR5 (64-bit bus, ~48 GiB/s peak) is barely faster than dual-channel DDR4-2400 (~38.4 GiB/s). Even `llama.cpp` Vulkan (`45.49` and `22.13` tok/s) does **not** beat BeeBit CPU `turbo-dense` (`45.73` and `23.83` tok/s) on decode.
2. **Where `llama.cpp` Vulkan wins (`pp512`):**
   `llama.cpp` uses cooperative shared-memory tiled Vulkan GEMM shaders during batched prefill, delivering `477` tok/s on Qwen3-0.6B vs BeeBit's OpenCL per-token kernel (`55.7` tok/s) and CPU (`356.2` tok/s).
3. **Why BeeBit OpenCL exists and performs as measured:**
   BeeBit's OpenCL path targets OpenCL 1.2 dynamically via `OpenCL.dll` with zero external SDK/crates (~40 KB compiled code) and achieves **0.0 MiB CPU layer RAM** when RAM-constrained users explicitly request `--gpu-layers all`. Integrated iGPUs (UHD 620) share DDR4 with the CPU and add OpenCL launch overhead, making them strictly slower than CPU AVX2.
4. **Auto-selection safety (`--gpu-layers auto`):**
   `GpuLayersMode::Auto` already skips integrated/shared-RAM GPUs (`Intel UHD 620`) and low-CU discrete GPUs (`MX230`, 2 CUs) so default runs never regress behind CPU speed.

---

## 4. Decision (T19)

**Keep OpenCL 1.2 GPU support as a lightweight, zero-dependency optional backend (`--gpu-layers all|N` for VRAM offload when CPU RAM is scarce, with `--gpu-layers auto` defaulting safely to CPU on slow/low-CU laptop GPUs), and do NOT invest in a Vulkan or CUDA rewrite.**

Rationale:
- Rewriting a zero-dependency Vulkan backend in pure Rust (SPIR-V codegen + shader pipelines + descriptor/allocator management) would substantially inflate binary size (`> 2 MiB`), maintenance surface, and driver fragility (as demonstrated by Vulkan `b13098` crashing on Intel UHD 620 in `load_tensors`), while yielding minimal or zero `tg128` benefit on entry-level laptops compared to BeeBit's CPU AVX2 engine.
- Focusing engineering effort on CPU SIMD (`AVX2`, `AVX-512 VNNI`, `ARM64 NEON`) aligns directly with BeeBit's core goal: a portable ~1.3 MiB single-file inference engine.
