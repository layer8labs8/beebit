<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/beebit.svg" />
  <img src="assets/beebit-light.svg" width="76" height="76" alt="BeeBit logo" />
</picture>

# BeeBit

**Run AI models on your own computer. No graphics card, nothing to install, works offline.**

One file of about 2.6 MB, written in pure Rust with no external crates.

[![CI](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml/badge.svg)](https://github.com/layer8labs8/beebit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/layer8labs8/beebit?include_prereleases&style=flat&color=d49b2a)](https://github.com/layer8labs8/beebit/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-2c2c33?style=flat)](LICENSE)

[Quick start](#quick-start) · [Speed](#speed) · [Models](#models) · [API](#use-it-from-other-programs) · [Sponsors](#sponsors) · [Reference](REFERENCE.md) · [Roadmap](ROADMAP.md)

<br />

<img src="assets/beebit_app_preview.png" width="880" alt="BeeBit desktop app running Qwen3-1.7B on a laptop CPU" />

</div>

<h2 align="center">Sponsors</h2>

<p align="center">
  <a href="mailto:layer8labs8@gmail.com?subject=BeeBit%20sponsorship">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/sponsor-dark.svg" />
      <img src="assets/sponsor-light.svg" width="880" alt="Your logo here. Become the first BeeBit sponsor." />
    </picture>
  </a>
</p>

<p align="center">
  BeeBit is free and made by an independent developer. Sponsors help pay for test machines (ARM, Apple, AMD, GPUs).<br />
  Write to <a href="mailto:layer8labs8@gmail.com?subject=BeeBit%20sponsorship">layer8labs8@gmail.com</a>.
</p>

## Features

- **Big models on a CPU.** Mixture-of-experts models up to 35B write 4.6 to 9.5 tokens per second on 4 CPU threads.
- **Works when RAM is short.** If such a model does not fit, BeeBit reads the missing parts from disk while it runs.
- **Small files.** 1.58-bit to 8-bit GGUF models run in their original bits, without conversion.
- **Your choice of interface.** Desktop app, terminal, command line, HTTP API, MCP server and C library.
- **Use it from your phone.** Scan a QR code and chat with the model that runs on your computer.

## Quick start

**1. Download** the file for your system from [Releases](https://github.com/layer8labs8/beebit/releases) and unpack it.

| System | File |
| --- | --- |
| Windows x64 | `beebit-windows-x64.zip` |
| Linux x64 | `beebit-linux-x64.tar.gz` |
| macOS (Apple Silicon) | `beebit-macos-arm64.tar.gz` |

**2. Start it.** On Windows, double-click `beebit.exe`. It offers to download a small model and opens the chat window.
On Linux and macOS:

```bash
beebit pull qwen3-0.6b     # download a small model
beebit app                 # open the chat window
```

The program is not signed yet. Windows may show "unknown publisher": choose *More info*, then *Run anyway*.
On macOS, run `xattr -d com.apple.quarantine beebit` once. You can
[check that your download is genuine](REFERENCE.md#verify-a-download).

**Or build it yourself.** Only Rust is needed:

```bash
git clone https://github.com/layer8labs8/beebit.git
cd beebit
cargo build --release
```

### Other ways to use it

```bash
beebit tui                                            # chat in the terminal
beebit run qwen3-0.6b -p "The capital of France is"   # one prompt
beebit serve qwen3-0.6b                               # HTTP API on port 11434
beebit pull unsloth/Qwen3-0.6B-GGUF                   # list the files of a HuggingFace repo
beebit app path/to/model.gguf                         # open any GGUF file
```

## Speed

Tokens per second on a small cloud machine: Intel Xeon 2.20 GHz, 4 vCPUs, AVX2, no GPU, model in RAM.
*Reading* is how fast a prompt is taken in, *writing* is how fast the reply appears.

**Mixture-of-experts models**

| Model | File | RAM for weights | Reading | Writing |
| --- | --- | ---: | ---: | ---: |
| Qwen3-30B-A3B | `Q4_K_M` | 17.3 GiB | 28 | **8.0–9.5** |
| Qwen3-30B-A3B | `UD-IQ2_M` | 13.3 GiB | 17 | **7.8** |
| Qwen3.5-35B-A3B | `Q4_K_M` | 19.5 GiB | 13 | **6.6** |
| Qwen3.6-35B-A3B | `UD-Q4_K_M` | 19.6 GiB | 16 | **6.8** |
| Ornith-1.5-35B-A3B | `Q4_K_M` | 19.4 GiB | 21 | **8.4** |
| Gemma 4 26B-A4B | `UD-IQ2_M` | 11.8 GiB | 17 | **5.5** |

On a machine limited to 16 GB of RAM, Qwen3-30B-A3B `Q4_K_M` writes 5.7 to 6.3 tokens per second, with part of the model on disk.

**Dense models**

| Model | File | Reading | Writing |
| --- | --- | ---: | ---: |
| Qwen3-8B | `Q4_K_M` | 12 | **4.3** |
| Qwen3.5-9B | `Q4_K_M` | 11 | **3.4** |
| Qwen3-14B | `Q4_K_M` | 6 | **2.1** |
| Qwen3.8-27B | `UD-Q4_K_M` | 3 | **1.2** |

A dense model reads all its weights for every token, a mixture-of-experts model only a small part.
That is why the 30B model writes faster than the 8B one. [More results](REFERENCE.md#speed).

Measure your own computer with `beebit bench path/to/model.gguf`.

## Models

- **Dense:** Qwen 2.5, Qwen3, Qwen3.5, Qwen3.8, Llama 3, Gemma 3, Gemma 4, Mistral, Ministral 3, Phi-4-mini, Ornith 1.5, DeepSeek-R1-Distill, BitNet b1.58
- **Mixture-of-experts:** Qwen3 30B, Qwen3.5 35B, Qwen3.6 35B, Gemma 4 26B, Ornith 1.5 35B, Qwen1.5-MoE
- **Formats:** `Q2_K` to `Q8_0`, `IQ2` to `IQ4`, `I2_S`, and files that mix them

`beebit pull --list` shows models that are ready to download. The app can also search HuggingFace.
[Full list, and what is not supported yet](REFERENCE.md#models-and-formats).

## Use it from other programs

`beebit serve` offers an OpenAI-compatible API, so most tools only need a new address:

```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

It listens only on your own computer unless you allow more ([security](SECURITY.md)).

- [HTTP API](REFERENCE.md#http-api): chat, streaming, tools, JSON, embeddings
- [MCP server](REFERENCE.md#mcp-server) for Claude, Cursor, VS Code and others
- [C library](REFERENCE.md#c-library)
- Examples: [Python](examples/python/chat.py) · [Node.js](examples/node/chat.mjs) · [C#](examples/csharp/Program.cs) · [C](examples/c/main.c)

## Limitations

- Big dense models are slow on a CPU. For a big model, choose a mixture-of-experts one.
- 2-bit files are smaller, but answer worse than 4-bit ones, mostly in small models.
- The GPU path is optional (OpenCL) and does not cover every model. On weak laptop GPUs the CPU is faster.
- No pictures or audio, text only.

## Help and contributing

Something broken or slow? [Open an issue](https://github.com/layer8labs8/beebit/issues/new/choose) with your system, CPU, model file and command.
To change the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Free under the [GNU AGPL-3.0](LICENSE). A [commercial license](COMMERCIAL.md) is available for closed-source products.
For licensing: **layer8labs8@gmail.com**

## Star history

<p align="center">
  <a href="https://www.star-history.com/layer8labs8/beebit">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=layer8labs8/beebit&type=Date&theme=dark" />
      <img src="https://api.star-history.com/svg?repos=layer8labs8/beebit&type=Date" width="700" alt="BeeBit star history" />
    </picture>
  </a>
</p>
