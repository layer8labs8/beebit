# BitNet b1.58 2B Evaluation Report (T13)

Measured on 2026-12-09 on the reference Windows x86_64 laptop:
- **CPU:** Intel Core i7-8565U (4C/8T, Whiskey Lake, AVX2 + FMA + F16C), `-t 8`
- **Model:** `D:\models\BitNet-b1.58-2B-4T-i2_s.gguf` (`1,187,801,280` bytes on disk, SHA-256 `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`)
- **Format / Kernels:** Native ternary 1.58-bit `I2_S` (Type 36), `W1.58A8` AVX2 integer `Tile4x256I2S` + `ReLU^2` exact zero-skipping column AXPY4, `496.9 MiB` resident CPU layer RAM
- **Perplexity method:** `bench_data\eval_rustbook.txt`, `-c 512 --chunks 4` (`1,020` scored tokens)
- **Bench repetitions:** `-r 2`, `-p 512 -n 128` (and `--pg` for `pg512+128`)

---

## 1. BeeBit Measured Performance & Quality

| Mode | Layer RAM | `pp512` (tok/s) | `tg128` (tok/s) | `tg128@512` (`pg512+128`, tok/s) | PPL (`1,020` tokens) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `turbo-dense` *(default)* | 496.9 MiB | 59.73 ± 7.24 | **28.24 ± 0.46** | **21.30 ± 0.04** | 9.4621 ± 0.7386 |
| `dense` *(full LM head)* | 496.9 MiB | 52.19 ± 0.06 | 18.26 ± 0.06 | 13.75 ± 0.22 | **9.4520 ± 0.7370** |

*Note:* The `turbo-dense` `pg` run also recorded `pp512 = 51.56 ± 0.02`, and `dense` `pg` recorded `pp512 = 42.19 ± 0.27` under continuous laptop thermal load.

Exact commands:
```powershell
.\target\release\beebit.exe bench -m D:\models\BitNet-b1.58-2B-4T-i2_s.gguf -p 512 -n 128 -t 8 -r 2 --mode turbo-dense
.\target\release\beebit.exe bench -m D:\models\BitNet-b1.58-2B-4T-i2_s.gguf -p 512 -n 128 -t 8 -r 2 --mode turbo-dense --pg
.\target\release\beebit.exe ppl   -m D:\models\BitNet-b1.58-2B-4T-i2_s.gguf -f bench_data\eval_rustbook.txt -c 512 --chunks 4 -t 8 --mode turbo-dense
```
(Replace `--mode turbo-dense` with `--mode dense` for full-vocabulary reference measurements.)

---

## 2. Status of `bitnet.cpp` Side-by-Side Comparison

A direct `bitnet.cpp` comparison column could **not** be run on this host for three concrete, verified reasons:
1. **Upstream `llama.cpp` rejects `I2_S`:** `bench_tools\llama\llama-bench.exe` (`b12894`) does not support Microsoft `GGML_TYPE_I2_S` (GGML type 36) and refuses to load `BitNet-b1.58-2B-4T-i2_s.gguf`.
2. **No official Windows binary release:** `microsoft/BitNet` (`bitnet.cpp`) distributes source code and Python setup scripts rather than prebuilt Windows `.exe` release artifacts.
3. **No local C/C++ build toolchain on this host:** Verified via `Get-Command cl, clang, g++, gcc, cmake, ninja` — no C/C++ compiler or CMake installation is present on this Windows machine.

---

## 3. Reproducing `bitnet.cpp` Side-by-Side (on a Host with MSVC / Clang + CMake)

```bash
git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet
python setup_env.py -md /path/to/BitNet-b1.58-2B-4T -q i2_s
# Run matching 512/128/8-thread bench and perplexity:
./build/bin/llama-bench -m /path/to/BitNet-b1.58-2B-4T-i2_s.gguf -t 8 -p 512 -n 128 -d 0,512 -r 2
./build/bin/llama-perplexity -m /path/to/BitNet-b1.58-2B-4T-i2_s.gguf -f bench_data/eval_rustbook.txt -c 512 --chunks 4 -t 8
```
