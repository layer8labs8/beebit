# Qwen3-30B-A3B on one CPU: BeeBit vs llama.cpp vs ik_llama.cpp (Kaggle)

All numbers below come from the same machine in the same run.

## Machine

- CPU: `Intel(R) Xeon(R) CPU @ 2.20GHz`, 1 socket(s), 2 core(s) per socket, 2 thread(s) per core, 4 logical CPUs, virtual machine (KVM)
- Caches: L2 512 KiB (2 instances), L3 55 MiB (1 instance); NUMA nodes: 1; SIMD: avx2 fma f16c
- RAM: 31.3 GB; measured bandwidth (STREAM-style, 4 threads): triad 24.33 GB/s, copy 24.34 GB/s; one thread: triad 11.87 GB/s
- Linux 6.18.55+, gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, rustc 1.100.1 (20ddd0171 2026-11-25)
- Engines: BeeBit commit 5727beb, llama.cpp b13523 (prebuilt CPU release), ik_llama.cpp bd8c4cd 2026-12-19 (built here with -march=native, 874 s) with `-fmoe 1 -rtr 1`
- All engines: `-t 4`, CPU only, model in RAM. BeeBit tests on this machine: {'passed': 59, 'failed': 0}

Model: Qwen3-30B-A3B-Q4_K_M, 18.55 GB file, 128 experts, 8 active; one decode step reads about 1.92 GB of weights.

Decode ceiling from bandwidth: 24.33 / 1.92 = **12.7 tok/s** (weights only; attention and KV reads come on top).

## Speed (tok/s, median; order llama.cpp, ik, BeeBit, BeeBit, ik, llama.cpp)

| Engine | pp512 | tg128 | tg128 / ceiling | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp | 11.36 | 6.78 | 54% | 26674.5 MB |
| ik_llama.cpp | 18.05 | 7.32 | 58% | 17895.0 MB |
| BeeBit | 22.51 | 7.76 | 61% | 18490.0 MB |

## Perplexity (WikiText-2, 10 x 512, lower is better)

| Engine | PPL | Time |
| --- | ---: | ---: |
| llama.cpp | 9.7408 ± 0.58027 | 507.3 s |
| ik_llama.cpp | 9.7567 ± 0.58260 | ~355 s |
| BeeBit | 9.7177 ± 0.5791 | 364.0 s |

llama.cpp and ik_llama.cpp map the file (RSS counts mapped pages); BeeBit copies weights into its own tiles.

## Notes

- ik_llama.cpp perplexity did not accept `-fmoe -rtr` and ran with defaults; its final line has a different format, so the value was read from the log by hand (the script now parses it). Time is from the run log (19:03:24 to 19:09:19, includes the 56 s load).
- All three perplexities agree within one standard error.

Run time: 61.2 min.
