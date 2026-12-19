# BeeBit vs llama.cpp on a simulated 16 GB PC (Kaggle)

CPU `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPUs, 32098 MB RAM of which 15714 MB held by a balloon process (MemAvailable after: 15775 MB, swap 0 MB), `-t 4`, rustc 1.100.1 (20ddd0171 2026-11-25), llama.cpp b13521, 27.7 min.
Model Qwen3-30B-A3B-Q4_K_M (18.6 GB file). BeeBit without flags (automatic mode), llama.cpp default mmap. Page cache dropped for the model before each run; 2400 s limit per run.

| Engine | Status | pp512 | tg128 | Peak RSS | Wall |
| --- | --- | ---: | ---: | ---: | ---: |
| llama.cpp (mmap) | ok | 10.94 | 1.63 | 15132 MB | 312.3 s |
| BeeBit (auto) | ok | 9.29 | 6.26 | 13277 MB | 108.4 s |
| BeeBit (auto, 4 IO threads) | ok | 9.71 | 5.09 | 13271 MB | 109.5 s |
| BeeBit (auto) | ok | 7.63 | 5.72 | 13258 MB | 134.3 s |
| llama.cpp (mmap) | ok | 10.97 | 1.63 | 14997 MB | 303.5 s |

WikiText-2 PPL, 3 x 512:

| Engine | PPL | Time | Status |
| --- | ---: | ---: | --- |
| llama.cpp | 8.3706 | 303.8 s | ok |
| BeeBit | 8.3798 | 156.9 s | ok |

BeeBit expert cache:

- BeeBit (auto) bench: [BeeBit] MoE expert cache: 92.2% hits, 0.0% read ahead, 7.8% read on demand, 14.59 GB read from disk
- BeeBit (auto, 4 IO threads) bench: [BeeBit] MoE expert cache: 92.2% hits, 0.0% read ahead, 7.8% read on demand, 14.63 GB read from disk
- BeeBit (auto) bench: [BeeBit] MoE expert cache: 92.2% hits, 0.0% read ahead, 7.8% read on demand, 14.64 GB read from disk
- PPL run: [BeeBit] MoE expert cache: 86.3% hits, 0.0% read ahead, 13.7% read on demand, 16.34 GB read from disk

llama.cpp RSS counts the model pages it has mapped in; BeeBit RSS is its own memory.
