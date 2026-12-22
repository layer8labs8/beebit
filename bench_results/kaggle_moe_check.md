# BeeBit MoE check (Kaggle)

CPU `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 vCPUs, 32098 MB RAM, `-t 4`, rustc 1.100.1 (20ddd0171 2026-11-25), 75.5 min.

cargo test: {'passed': 56, 'failed': 0, 'failing': []}

## Perplexity (WikiText-2, 20 x 512, lower is better)

| Model | PPL | Time |
| --- | ---: | ---: |
| Qwen1.5-MoE-A2.7B-Chat-Q4_K_M | 9.0161 ± 0.3443 | 492.9 s |
| Qwen3-30B-A3B-Q4_K_M | 9.8402 ± 0.4251 | 716.2 s |

## Speed (tok/s, median) and peak RSS

| Model | pp512 | tg128 | RSS | Load |
| --- | ---: | ---: | ---: | ---: |
| Qwen1.5-MoE-A2.7B-Chat-Q4_K_M | 32.61 | 10.95 | 9947.0 MB | 47.0 s |
| Qwen3-30B-A3B-Q4_K_M | 24.15 | 8.48 | 18461.5 MB | 85.75 s |

## Notes and greedy chat samples

### Qwen1.5-MoE-A2.7B-Chat-Q4_K_M

qwen2moe: 60 experts, top-4, shared expert with sigmoid gate, QKV bias

```
[BeeBit] Loaded qwen2moe (24 layers, d=2048, hd=128, vocab=151936, MoE 60 experts, 4 active) in 65905.0 ms | threads=4 | mode=turbo-dense | CPU AVX2 (layer_RAM=9128.6 MiB, ctx=2048 KV=f16 384 MiB)
The sky appears blue because the Earth's atmosphere scatters sunlight in all directions and blue light is scattered more than other colors because it travels as shorter, smaller waves. This causes the blue light to be dispersed in all directions, making the sky appear blue to us.
```

### Qwen3-30B-A3B-Q4_K_M

qwen3moe: 128 experts, top-8, renormalized weights

```
[BeeBit] Loaded qwen3moe (48 layers, d=2048, hd=128, vocab=151936, MoE 128 experts, 8 active) in 104495.0 ms | threads=4 | mode=turbo-dense | CPU AVX2 (layer_RAM=17689.5 MiB, ctx=2048 KV=f16 192 MiB)
The sky appears blue because molecules in the Earth's atmosphere scatter shorter wavelengths of light more effectively. Blue light, which has a shorter wavelength, is scattered in all directions, making the sky look blue to our eyes.
```

