# BeeBit MoE load time and expert streaming (Kaggle)

CPU `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPUs, 32098 MB RAM, `-t 4`, rustc 1.100.1 (20ddd0171 2026-11-25), llama.cpp b13511, 38.6 min. Model Qwen3-30B-A3B-Q4_K_M.

moe_tests: ['test result: ok. 9 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 2.77s']

## Time to first token (one-token run, wall time; page cache warm)

| Engine | Wall | BeeBit load | Page cache |
| --- | ---: | ---: | ---: |
| old | 103.2 s | 101.5 s | 11561 MB |
| new | 79.7 s | 77.8 s | 11676 MB |
| new | 65.1 s | 63.1 s | 11688 MB |
| old | 96.6 s | 94.6 s | 11572 MB |
| llama.cpp | 99.3 s | - s | 17047 MB |
| llama.cpp | 71.2 s | - s | 17306 MB |
| new streamed | 14.9 s | 9.9 s | 7794 MB |

## Quality (WikiText-2, 512 context)

| Run | PPL | Time |
| --- | ---: | ---: |
| new_20 | 9.8402 ± 0.4251 | 654.8 s |
| old_3 | 8.3798 ± 0.9771 | 208.9 s |
| new_3 | 8.3798 ± 0.9771 | 170.2 s |

## Expert streaming, `--ram-budget-mb 12000`

Load line: `[BeeBit] Loaded qwen3moe (48 layers, d=2048, hd=128, vocab=151936, MoE 128 experts, 8 active, experts streamed from disk with a 10.5 GiB cache) in 9919.6 ms | threads=4 | mode=turbo-dense | CPU AVX2 (layer_RAM=553.5 MiB, ctx=2048 KV=f16 192 MiB)`

PPL 3 chunks streamed: 8.3798 ± 0.9771 (157.8 s); in RAM: 8.3798

| Mode | pp512 | tg128 | Peak RSS |
| --- | ---: | ---: | ---: |
| in RAM | 23.66 | 8.49 | 18490 MB |
| streamed (12000 MB budget) | 7.1 | 5.07 | 13908 MB |

Kaggle has 32 GB, so the OS page cache refills while streaming: the streamed speed is an upper bound for a real 16 GB machine (there, expert reads come from the SSD).
