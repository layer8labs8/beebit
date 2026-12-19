# BeeBit vs llama.cpp on a simulated 16 GB PC (Kaggle)

CPU `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPUs, 32098 MB RAM of which 15714 MB held by a balloon process (MemAvailable after: 15787 MB, swap 0 MB), `-t 4`, rustc 1.100.1 (20ddd0171 2026-11-25), llama.cpp b13514, 27.4 min.
Model Qwen3-30B-A3B-Q4_K_M (18.6 GB file). BeeBit without flags (automatic mode), llama.cpp default mmap. Page cache dropped for the model before each run; 2400 s limit per run.

| Engine | Status | pp512 | tg128 | Peak RSS | Wall |
| --- | --- | ---: | ---: | ---: | ---: |
| llama.cpp (mmap) | ok | 9.1 | 1.51 | 15105 MB | 336.5 s |
| BeeBit (auto) | ok | 8.53 | 5.64 | 13241 MB | 118.0 s |
| BeeBit (auto) | ok | 8.71 | 5.67 | 13250 MB | 115.3 s |
| llama.cpp (mmap) | ok | 9.19 | 1.48 | 14993 MB | 335.9 s |

WikiText-2 PPL, 3 x 512:

| Engine | PPL | Time | Status |
| --- | ---: | ---: | --- |
| llama.cpp | 8.3706 | 321.3 s | ok |
| BeeBit | 8.3798 | 182.6 s | ok |

BeeBit load line: ``

llama.cpp RSS counts the model pages it has mapped in; BeeBit RSS is its own memory.
