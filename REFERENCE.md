# BeeBit reference

Details that do not fit in the [README](README.md).

[Commands](#commands) · [Models and formats](#models-and-formats) · [Context length](#context-length) · [Speed](#speed) · [HTTP API](#http-api) · [MCP server](#mcp-server) · [C library](#c-library) · [Processors and GPU](#processors-and-gpu) · [Tests](#tests) · [Verify a download](#verify-a-download)

## Commands

| Command | What it does |
| --- | --- |
| `beebit app [model]` | Desktop app window |
| `beebit tui [model]` | Chat in the terminal (`/model`, `/pull`, `/temp`, `/clear`, `/quit` and others) |
| `beebit run <model> -p "..."` | One prompt; `-n` sets the length of the reply, `--chat` uses the model's chat format |
| `beebit serve [model]` | HTTP API and web page |
| `beebit mcp [model]` | MCP server over stdio |
| `beebit pull <name or URL>` | Download a model; `--list` shows the built-in names |
| `beebit bench <model>` | Speed; `-p` prompt tokens, `-n` written tokens, `--pauses` adds the pauses between tokens and the speed of the disk |
| `beebit ppl <model> -f <file>` | Perplexity on a text file |
| `beebit info <model>`, `beebit gpu` | Facts about a model; OpenCL devices |

Common options:

| Option | Meaning |
| --- | --- |
| `-t N` | Number of CPU threads. Without it BeeBit chooses and adjusts it while writing |
| `-c N` | Context length in tokens |
| `--kv-type q8` | Smaller context memory, see [Context length](#context-length) |
| `--thermal performance\|balanced\|cool` | Full speed, fewer threads, or half the threads with short rests for a cooler laptop |
| `--models-dir <dir>` | Folder with models |
| `--gpu-layers auto\|all\|0\|N` | Layers that run on an OpenCL GPU |
| `--phone` | Allow a phone on the same Wi-Fi |

### Phone

Press **Phone** in the app or start with `--phone`, then scan the QR code. The model and the work stay on the computer, and the
phone uses the model that is running there. Phone access is off by default and needs the code. The connection is not encrypted,
so use it on your own network. If the page does not open, allow BeeBit in the firewall. Some routers keep devices apart: connect
the phone to the computer's hotspot, or the computer to the phone's. Internet is not needed.

### Chats

BeeBit keeps the chats of the app in `~/.beebit/chats` (`C:\Users\<you>\.beebit\chats` on Windows), one JSON file per chat. They do not
leave the computer, and deleting a chat deletes its file. `BEEBIT_HOME` moves the whole folder. A phone keeps its own chats in its browser.
If other people have an account on the same computer, start with `--api-key`: without it they can open the page and read the chats.

## Models and formats

Names for `beebit pull`, checked with SHA-256 after the download:

| Short name | File | Size | Family / Quant |
| --- | --- | ---: | --- |
| `qwen3-0.6b` | `Qwen3-0.6B-Q4_0.gguf` | 364.5 MiB | Qwen3 / `Q4_0` + `Q4_1` |
| `qwen3-0.6b-q4km` | `Qwen3-0.6B-Q4_K_M.gguf` | 378.3 MiB | Qwen3 / `Q4_K` + `Q6_K` |
| `qwen3-0.6b-q5km` | `Qwen3-0.6B-Q5_K_M.gguf` | 423.8 MiB | Qwen3 / `Q5_K` + `Q6_K` |
| `qwen3-1.7b` | `Qwen3-1.7B-Q4_K_M.gguf` | 1056.1 MiB | Qwen3 / `Q4_K` + `Q6_K` |
| `qwen2.5-0.5b` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 468.6 MiB | Qwen2.5 / `Q4_K` + `Q6_K` |
| `qwen2.5-1.5b` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1065.6 MiB | Qwen2.5 / `Q4_K` + `Q6_K` |
| `llama3.2-1b` | `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 770.3 MiB | Llama-3.2 / `Q4_K` + `Q6_K` |
| `llama3.2-3b` | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 1925.8 MiB | Llama-3.2 / `Q4_K` + `Q6_K` |
| `deepseek-r1-1.5b` | `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf` | 1065.6 MiB | DeepSeek-R1-Distill / `Q4_K` + `Q6_K` |
| `bitnet-2b` | `BitNet-b1.58-2B-4T-i2_s.gguf` | 1132.8 MiB | BitNet b1.58 / `I2_S` (1.58-bit) |
| `gemma3-1b` | `gemma-3-1b-it-Q4_K_M.gguf` | 768.7 MiB | Gemma 3 / `Q4_K` + `Q6_K` |
| `gemma3-4b` | `gemma-3-4b-it-Q4_K_M.gguf` | 2374.5 MiB | Gemma 3 / `Q4_K` + `Q6_K` |
| `phi4-mini` | `Phi-4-mini-instruct-Q4_K_M.gguf` | 2376.4 MiB | Phi-4-mini / `Q4_K` + `Q6_K` |
| `nemotron-bolt-e2b` | `NVIDIA-Nemotron-3.5-Bolt-E2B-BF16.i1-Q4_K_M.gguf` | 3267.9 MiB | Nemotron 3.5 Bolt (Gemma 4) / `Q4_K` + `Q6_K` |
| `nemotron-bolt-e4b` | `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` | 4826.1 MiB | Nemotron 3.5 Bolt (Gemma 4) / `Q4_K` and larger |

- **Dense families:** Qwen 2.5, Qwen3 (0.6B to 32B), Qwen3.5 (0.8B to 27B), Qwen3.8-27B, Ornith 1.5 9B, DeepSeek-R1-Distill, Llama 3.x, Gemma 3, Gemma 4 (E2B to 12B), NVIDIA Nemotron 3.5 Bolt (E2B, E4B), Mistral 7B / Nemo / Small 3, Ministral 3, Phi-4-mini, BitNet b1.58.
- **Mixture-of-experts:** Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Ornith 1.5 35B-A3B, Gemma 4 26B-A4B, Qwen1.5-MoE-A2.7B.
- **Formats in their original bits:** `Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_S` to `IQ4_XS`, `IQ4_NL`, `I2_S`, and files that mix them. `F16`, `BF16` and `F32` are packed to 8 bits when loaded.
- **Not supported yet:** Gemma 2, Phi-3, DeepSeek V2/V3, gpt-oss, Qwen4, Mamba, RWKV, vision files, GGUF files split into parts, `TQ1_0`, `TQ2_0`.

**Where models are kept.** Downloads go to `~/.beebit/models` (`C:\Users\<you>\.beebit\models` on Windows). If there is a `models`
folder next to the program, for example on a USB stick, that one is used. BeeBit looks for a model in this order: the given path,
`--models-dir`, `BEEBIT_MODELS_DIR`, `models` next to the program, `~/.beebit/models`, `D:\models` (Windows), `./models`.

## Context length

Without `-c`, BeeBit takes the longest context that fits in the free RAM, from 2048 to 32768 tokens. It never goes past the
length the model was trained for. It can also be set in the app's Settings, or per request with `options.num_ctx` on `/api/*`.

`--kv-type q8` keeps the context memory in 8 bits instead of 16 and needs about 44% less RAM (Qwen3-0.6B at 4096 tokens: 448 to
252 MiB). It works on the CPU only.

When a chat no longer fits, the oldest messages are dropped. The system prompt and the latest message stay. A reply that
meets the end of the context is cut; the app says so, and the API returns `length` as the end reason.

Text that was already read is kept on the disk (`.beekv` next to the models), at most 4 GiB per model.

## Speed

Intel Xeon 2.20 GHz, 4 vCPUs, AVX2, no GPU, model in RAM, measured for v0.9.6. Reading (a prompt of 256 tokens) and
writing (a chat reply) are in tokens per second. The writing speed of big models depends mostly on how fast the RAM is, and
machines of this kind differ a little from each other.

**Mixture-of-experts models**

| Model | File | Weights in RAM | Reading | Writing |
| --- | --- | ---: | ---: | ---: |
| Qwen3-30B-A3B | `Q4_K_M` | 17.2 GiB | 33 | 11.2 |
| | `UD-IQ2_M` | 12.7 GiB | 28 | 10.1 |
| Ornith-1.5-35B-A3B | `Q4_K_M` | 19.3 GiB | 31 | 10.3 |
| Qwen3.6-35B-A3B | `UD-Q4_K_M` | 19.6 GiB | 23 | 8.2 |
| Qwen3.5-35B-A3B | `Q4_K_M` | 19.5 GiB | 23 | 7.8 |
| | `UD-IQ3_XXS` | 14.4 GiB | 29 | 8.6 |
| Gemma 4 26B-A4B | QAT `Q4_0` | 13.2 GiB | 25 | 7.8 |
| | `UD-IQ2_M` | 11.4 GiB | 25 | 7.8 |

A long chat is slower: after 4000 tokens Qwen3-30B-A3B `Q4_K_M` writes about 6 tokens per second, after 8000 about 4.5.

**Dense models**

| Model | File | Reading | Writing |
| --- | --- | ---: | ---: |
| Qwen3-8B | `Q4_K_M` | 12 | 4.9 |
| Mistral-7B-v0.3 | `Q4_K_M` | 13 | 5.1 |
| Qwen3.5-9B | `Q4_K_M` | 14 | 4.4 |
| Ornith-1.5-9B | `Q4_K_M` | 15 | 4.4 |
| Qwen3-14B | `Q4_K_M` | 8 | 2.5 |
| | `UD-IQ3_XXS` | 8 | 2.6 |
| Qwen3.8-27B | `UD-Q4_K_M` | 3 | 1.2 |
| Qwen3.5-4B | `Q4_K_M` | 28 | 8.0 |
| Gemma 4 E4B | `Q4_K_M` | 44 | 7.4 |
| Phi-4-mini | `Q4_K_M` | 34 | 8.1 |
| Gemma 3 4B | `Q4_K_M` | 35 | 9.3 |
| Ministral-3-3B | `Q4_K_M` | 37 | 10.3 |
| Llama-3.2-3B | `Q4_K_M` | 40 | 11.6 |
| Qwen3-1.7B | `Q4_K_M` | 78 | 21 |
| Qwen2.5-1.5B | `Q4_K_M` | 84 | 23 |
| BitNet b1.58 2B | `I2_S` | 34 | 24 |
| Qwen3-0.6B | `Q4_0` | 184 | 49 |

**One model, all formats** (Qwen3-8B). Perplexity on a short English text shows how much quality is lost, lower is better:

| File | Size | Reading | Writing | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| `UD-IQ1_S` | 2.3 GB | 12 | 6.2 | 11.9 |
| `UD-IQ2_M` | 3.1 GB | 11 | 4.5 | 6.9 |
| `Q2_K` | 3.3 GB | 12 | 5.3 | 6.7 |
| `UD-IQ3_XXS` | 3.4 GB | 12 | 4.5 | 6.2 |
| `UD-Q2_K_XL` | 3.5 GB | 12 | 5.0 | 6.5 |
| `Q3_K_M` | 4.1 GB | 13 | 5.2 | 6.3 |
| `IQ4_XS` | 4.6 GB | 9 | 4.4 | 6.1 |
| `Q4_K_M` | 5.0 GB | 12 | 4.9 | 6.1 |
| `Q5_K_M` | 5.9 GB | 12 | 3.9 | 6.2 |
| `Q6_K` | 6.7 GB | 12 | 3.7 | 6.1 |
| `Q8_0` | 8.7 GB | 7 | 3.0 | 6.2 |

`Q4_K_M` is a good first choice. The loss in 1-bit and 2-bit files depends on the model: with Mistral 7B and Phi-4-mini it is much larger.

## HTTP API

```text
beebit serve [model] [--host 127.0.0.1] [--port 11434] [--models-dir <dir>] [--allow-origin <url>] [--api-key <key>]
```

| Path | |
| --- | --- |
| `GET /v1/models` | Models |
| `POST /v1/chat/completions`, `POST /v1/completions` | Chat and text, with streaming |
| `POST /v1/embeddings` | Embeddings |
| `POST /api/chat`, `POST /api/generate` | Chat and text; can switch the model per request |
| `POST /api/embed`, `POST /api/embeddings` | Embeddings |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | Models, running model, details, version |

- **Tools:** send `tools`, get `tool_calls`. The model must be trained for it; `qwen3-1.7b` and larger work well.
- **JSON:** `response_format` on `/v1/*`, `format` on `/api/*`. JSON is asked for in the prompt and cleaned up, not enforced by a grammar.
- **Embeddings:** last token, L2-normalized. Use an embedding model for search.
- **Unknown model name:** the loaded model answers, so the default names of OpenAI clients work.
- **Security:** only this computer can connect by default. Host and origin checks, API keys and use on a network are described in [SECURITY.md](SECURITY.md).

## MCP server

`beebit mcp` speaks MCP over stdio, `beebit serve` over HTTP at `POST /mcp`. The model is loaded at the first request.
Tools: `beebit_list_models`, `beebit_model_info`, `beebit_tokenize`, `beebit_generate`, `beebit_unload`.

```json
{
  "mcpServers": {
    "beebit": {
      "command": "path/to/beebit.exe",
      "args": ["mcp", "--models-dir", "path/to/models", "-t", "6"]
    },
    "beebit-http": {
      "url": "http://127.0.0.1:11434/mcp"
    }
  }
}
```

## C library

```bash
cargo build --profile release-dll -p beebit-ffi
# target/release-dll/: beebit.dll, libbeebit.so or libbeebit.dylib
```

The functions are in [`include/beebit.h`](include/beebit.h): load, tokenize, generate with a callback, free, last error, version.
A panic inside BeeBit is returned as an error and does not close your program. Samples: [C](examples/c/main.c) ·
[Python](examples/python/ctypes_dll.py) · [C#](examples/csharp/DllInterop.cs).

## Processors and GPU

The best kernels for the CPU are chosen when the program starts.

| Processor | Tested on |
| --- | --- |
| x86-64 with AVX2 | Intel and AMD, Windows and Linux |
| x86-64 with AVX-512 VNNI | Intel and AMD servers, Linux |
| ARM64 with NEON | Linux, macOS (Apple Silicon) |
| Any other 64-bit CPU | Plain Rust code, several times slower |
| OpenCL 1.2 GPU, optional | NVIDIA MX230, Intel UHD 620 |

`BEEBIT_SCALAR=1` turns SIMD off, `BEEBIT_NO_AVX512=1` turns AVX-512 off. Gemma, Phi, Qwen3.5, Ministral and all mixture-of-experts
models run on the CPU only.

| `--mode` | What it does |
| --- | --- |
| `turbo-dense` (default) | Original weights; looks for the next word in a shortlist first. Same perplexity as `dense` |
| `dense` | Original weights, scores the whole vocabulary every time |
| `speculative` | Original weights, checks several guessed tokens at once. Same text at temperature 0 |
| `turbo-q4` | Turns `Q6_K` and `Q8_0` into 4 bits. Answers get slightly worse |

## Tests

`cargo test --release` needs no model. To test the finished program with a real one (command line, HTTP, MCP, C library), set
`BEEBIT_TEST_MODEL`:

```powershell
$env:BEEBIT_TEST_MODEL = "path\to\Qwen3-0.6B-Q4_0.gguf"; cargo test --release --test e2e
```

## Verify a download

Releases are built by GitHub Actions from this repository. Each one has `SHA256SUMS.txt` and a signed record of where it was built:

```bash
sha256sum -c SHA256SUMS.txt        # macOS: shasum -a 256 -c SHA256SUMS.txt
gh attestation verify beebit-windows-x64.zip --repo layer8labs8/beebit
```

On Windows, `Get-FileHash beebit-windows-x64.zip` prints the hash.
