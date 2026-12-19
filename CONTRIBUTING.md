# Contributing to BeeBit

Thank you for your interest in contributing to BeeBit!

## Project Principles

1. **Zero external Rust crate dependencies.** The core engine (`Cargo.toml`) and C API (`crates/beebit-ffi`) use only the Rust standard library (`std`) and OS system libraries.
2. **Small, portable single binary.** Keep `beebit.exe` / `beebit` compact (`<= 2 MiB`) and portable across CPUs (runtime SIMD dispatch for AVX2, AVX-512 VNNI, ARM64 NEON, and scalar fallback — never compile-time `-C target-cpu=native`).
3. **Zero compiler warnings** across Windows (`gnu` & `msvc`), Linux (`gnu`, static `musl`, `aarch64`), and macOS (`aarch64-apple-darwin`).
4. **Measured claims only.** Performance and quality changes must be verified with reproducible commands (same model, same thread count, same chunk count).

## Development & Testing

```bash
# Build release binary
cargo build --release

# Build C FFI shared library
cargo build --profile release-dll -p beebit-ffi

# Run fast SIMD unit & integration tests
cargo test --release -- --skip test_opencl_gpu

# Verify scalar portability fallback (no SIMD)
BEEBIT_SCALAR=1 cargo test --release -- --skip test_opencl_gpu
```

Tests that need a real model look in `BEEBIT_MODELS_DIR` (or `D:\models`, `models`) and print
`SKIPPED` when it is missing; `BEEBIT_REQUIRE_MODELS=1` turns those skips into failures.

Local release check (no Kaggle, no downloads): release build, all tests with models required, and
a real-model regression that compares the perplexity and a greedy answer of every GGUF in the
model folder with a recorded snapshot:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check_local.ps1 -Models D:\models
powershell -ExecutionPolicy Bypass -File scripts\check_local.ps1 -Quick   # skip the model regression
```

The first run records `.beebit_regress/snapshot.txt`. A change that is meant to change output
(a numerics fix, a new kernel) records again after the differences are checked, with
`BEEBIT_REGRESS_UPDATE=1`. To compare against an older build instead, set
`BEEBIT_BASELINE_EXE=<old beebit.exe>`.

## Pull Request Checklist

- [ ] Code builds with zero warnings (`cargo build --release`).
- [ ] Both SIMD and scalar (`BEEBIT_SCALAR=1`) test suites pass.
- [ ] Engine changes: `scripts/check_local.ps1` passes (or the PR explains each output change).
- [ ] No new external crate dependencies added to `Cargo.toml`.
- [ ] You have read and agreed to the [Contributor License Agreement](CLA.md) by including the confirmation line in your first PR description.

## License

BeeBit is dual-licensed under [GNU AGPL-3.0](LICENSE) and a separate commercial license (see [COMMERCIAL.md](COMMERCIAL.md)).
