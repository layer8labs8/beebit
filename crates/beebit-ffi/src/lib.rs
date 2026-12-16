//! Thin `cdylib` wrapper re-exporting BeeBit's C ABI (`beebit.dll` / `libbeebit.so`).
//! Build with: `cargo build --profile release-dll -p beebit-ffi`

pub use beebit::c_api::{
    beebit_abi_version, beebit_free, beebit_generate, beebit_last_error, beebit_load,
    beebit_tokenize, beebit_version,
};
