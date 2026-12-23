# Roadmap

What is planned, in order. Finished work is in the [changelog](CHANGELOG.md). Plans can change;
ideas and votes are welcome in the [issues](https://github.com/layer8labs8/beebit/issues).

## v0.9.6: speed on ordinary computers

- Faster kernels for 2-bit to 8-bit models on Intel, AMD and ARM CPUs
- Faster start and shorter pauses when a mixture-of-experts model does not fit in RAM
- `bench` shows the pauses between tokens and the speed of the disk
- `IQ1` files

## v0.9.7: phones and formats

- Android
- gpt-oss models and their `MXFP4` format, `TQ1_0` and `TQ2_0`

## v0.9.8: GPU

- A faster GPU path for more model families

## Later

- More model families, such as Qwen4
- GGUF files split into parts
- Several requests at the same time
- JSON output guaranteed by a grammar
- Signed Windows program

## What will not change

- Pure Rust, no external crates, one small file
- Weights stay in the bits they were published in
- A change that makes answers worse is not accepted for speed
