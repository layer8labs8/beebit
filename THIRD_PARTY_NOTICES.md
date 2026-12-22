# Third-party notices

BeeBit has no third-party code dependencies. Parts of it are derived from the projects below,
whose licenses require these notices.

## llama.cpp

`split_pretokens` in `src/tokenizer.rs` is a Rust port of `unicode_regex_split_custom_llama3`
from llama.cpp (`src/unicode.cpp`). The perplexity method in `beebit ppl` follows
`llama-perplexity`.

The lookup tables in `src/iq_tables.rs` (IQ2/IQ3 formats) are copied unchanged from
llama.cpp (`ggml/src/ggml-common.h`).

The Gated DeltaNet layer in `src/gdn.rs` (Qwen3.5) is a Rust port of llama.cpp's
`qwen35.cpp`, `delta-net-base.cpp` and the CPU operations they use.

Source: https://github.com/ggml-org/llama.cpp

```
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unicode Character Database

`src/unicode_tables.rs` is generated (by `scripts/gen_unicode_tables.py`) from Unicode 16.0.0
general-category data.

Source: https://www.unicode.org/ — Copyright © 1991-2024 Unicode, Inc. Distributed under the
Unicode License v3: https://www.unicode.org/license.txt
