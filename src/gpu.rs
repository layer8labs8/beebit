//! Pure-Rust, zero-external-crate dynamic OpenCL 1.2 GPU backend (`src/gpu.rs`).
//!
//! Dynamically loads `OpenCL.dll` (Windows) / `libOpenCL.so.1` (Linux) at runtime without an SDK
//! or bundled DLLs. Supports hybrid GPU + CPU layer offload (`--gpu-layers auto|all|0|N`).
//! In `auto` mode, low-CU or slower GPUs are skipped automatically so CPU speed is never regressed.
//!
//! Each BeeBit `Tile4x256*` super-tile (`Q4`, `I2S`, `Q6`, `Q8`) stores 32 contiguous elements per
//! row for coalesced 32-lane warp/wavefront loads without repacking.

use crate::engine::{KvCache, ModelConfig, RopeTables};
use crate::simd::{
    gemv_tile4_q4, quantize_f32_to_q8k, tiles_from_bytes, Q8KBlock, RowFormat, RowMatrixQ8, Tile4x256Q4,
    Tile4x256Q4_0, Tile4x256Q4_1, Tile4x256Q5K, Tile4x256Q5_0, Tile4x256Q6, Tile4x256Q8,
    TiledMatrix,
};
use crate::threadpool::SubCorePool;
use crate::tmac::Tile4x256I2S;
#[cfg(all(unix, not(target_env = "musl")))]
use std::ffi::c_int;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

// ============================================================================
// OPENCL 1.2 C ABI CONSTANTS & DYNAMIC FUNCTION TABLE
// ============================================================================

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;
type ClBool = u32;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClMem = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;

const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;
const CL_DEVICE_MAX_MEM_ALLOC_SIZE: ClUint = 0x1010;
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_VENDOR: ClUint = 0x102C;
const CL_DEVICE_HOST_UNIFIED_MEMORY: ClUint = 0x1035;

const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

const CL_MEM_READ_WRITE: ClUlong = 1 << 0;
const CL_MEM_READ_ONLY: ClUlong = 1 << 2;
const CL_MEM_COPY_HOST_PTR: ClUlong = 1 << 5;

const CL_TRUE: ClBool = 1;
const CL_FALSE: ClBool = 0;

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
}

#[cfg(all(unix, not(target_env = "musl")))]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[allow(non_snake_case)]
struct OpenClApi {
    clGetPlatformIDs: unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    clGetDeviceIDs:
        unsafe extern "system" fn(ClPlatformId, ClUlong, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    clGetDeviceInfo:
        unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateContext: unsafe extern "system" fn(
        *const isize,
        ClUint,
        *const ClDeviceId,
        *const c_void,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext,
    clReleaseContext: unsafe extern "system" fn(ClContext) -> ClInt,
    clCreateCommandQueue:
        unsafe extern "system" fn(ClContext, ClDeviceId, ClUlong, *mut ClInt) -> ClCommandQueue,
    clReleaseCommandQueue: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    clFinish: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
    clCreateProgramWithSource: unsafe extern "system" fn(
        ClContext,
        ClUint,
        *const *const c_char,
        *const usize,
        *mut ClInt,
    ) -> ClProgram,
    clBuildProgram: unsafe extern "system" fn(
        ClProgram,
        ClUint,
        *const ClDeviceId,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clGetProgramBuildInfo: unsafe extern "system" fn(
        ClProgram,
        ClDeviceId,
        ClUint,
        usize,
        *mut c_void,
        *mut usize,
    ) -> ClInt,
    clReleaseProgram: unsafe extern "system" fn(ClProgram) -> ClInt,
    clCreateKernel:
        unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    clSetKernelArg:
        unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    clEnqueueNDRangeKernel: unsafe extern "system" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clReleaseKernel: unsafe extern "system" fn(ClKernel) -> ClInt,
    clCreateBuffer:
        unsafe extern "system" fn(ClContext, ClUlong, usize, *mut c_void, *mut ClInt) -> ClMem,
    clEnqueueWriteBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClBool,
        usize,
        usize,
        *const c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clEnqueueReadBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClBool,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clReleaseMemObject: unsafe extern "system" fn(ClMem) -> ClInt,
}

unsafe impl Send for OpenClApi {}
unsafe impl Sync for OpenClApi {}

impl OpenClApi {
    fn load() -> Option<Self> {
        unsafe {
            let lib = load_opencl_lib()?;
            macro_rules! sym {
                ($name:literal) => {{
                    let p = get_proc(lib, concat!($name, "\0"));
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute(p)
                }};
            }
            Some(Self {
                clGetPlatformIDs: sym!("clGetPlatformIDs"),
                clGetDeviceIDs: sym!("clGetDeviceIDs"),
                clGetDeviceInfo: sym!("clGetDeviceInfo"),
                clCreateContext: sym!("clCreateContext"),
                clReleaseContext: sym!("clReleaseContext"),
                clCreateCommandQueue: sym!("clCreateCommandQueue"),
                clReleaseCommandQueue: sym!("clReleaseCommandQueue"),
                clFinish: sym!("clFinish"),
                clCreateProgramWithSource: sym!("clCreateProgramWithSource"),
                clBuildProgram: sym!("clBuildProgram"),
                clGetProgramBuildInfo: sym!("clGetProgramBuildInfo"),
                clReleaseProgram: sym!("clReleaseProgram"),
                clCreateKernel: sym!("clCreateKernel"),
                clSetKernelArg: sym!("clSetKernelArg"),
                clEnqueueNDRangeKernel: sym!("clEnqueueNDRangeKernel"),
                clReleaseKernel: sym!("clReleaseKernel"),
                clCreateBuffer: sym!("clCreateBuffer"),
                clEnqueueWriteBuffer: sym!("clEnqueueWriteBuffer"),
                clEnqueueReadBuffer: sym!("clEnqueueReadBuffer"),
                clReleaseMemObject: sym!("clReleaseMemObject"),
            })
        }
    }
}

unsafe fn load_opencl_lib() -> Option<*mut c_void> {
    #[cfg(windows)]
    {
        let h = LoadLibraryA(b"OpenCL.dll\0".as_ptr() as *const c_char);
        if h.is_null() { None } else { Some(h) }
    }
    #[cfg(all(unix, not(target_env = "musl")))]
    {
        for name in [b"libOpenCL.so.1\0".as_slice(), b"libOpenCL.so\0".as_slice()] {
            let h = dlopen(name.as_ptr() as *const c_char, 1);
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }
    #[cfg(all(unix, target_env = "musl"))]
    {
        // Static musl binaries cannot dlopen dynamic OpenCL ICD libraries; fall back to CPU cleanly.
        None
    }
}

unsafe fn get_proc(lib: *mut c_void, name_nul: &str) -> *mut c_void {
    #[cfg(windows)]
    {
        GetProcAddress(lib, name_nul.as_ptr() as *const c_char)
    }
    #[cfg(all(unix, not(target_env = "musl")))]
    {
        dlsym(lib, name_nul.as_ptr() as *const c_char)
    }
    #[cfg(all(unix, target_env = "musl"))]
    {
        let _ = (lib, name_nul);
        std::ptr::null_mut()
    }
}

// ============================================================================
// DEVICE DISCOVERY & UNIVERSAL HARDWARE CAPABILITY INFO
// ============================================================================

#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub vram_bytes: u64,
    pub max_alloc_bytes: u64,
    pub compute_units: u32,
    pub max_wg_size: usize,
    pub is_unified_memory: bool,
    device_id: ClDeviceId,
}

unsafe impl Send for GpuDeviceInfo {}
unsafe impl Sync for GpuDeviceInfo {}

impl GpuDeviceInfo {
    /// Safe usable VRAM budget leaving display/driver headroom for any GPU (2 GB MX230 -> 24 GB RTX).
    pub fn safe_vram_budget(&self) -> usize {
        let total = self.vram_bytes as usize;
        if total <= 384 * 1024 * 1024 {
            return 0;
        }
        let pct = (total * 82) / 100;
        let margin = total.saturating_sub(256 * 1024 * 1024);
        pct.min(margin)
    }
}

/// Discovers all OpenCL GPUs on the system (NVIDIA, AMD, Intel, etc.) without any external SDK.
pub fn list_gpu_devices() -> Vec<GpuDeviceInfo> {
    let Some(api) = OpenClApi::load() else {
        return Vec::new();
    };
    list_gpu_devices_with_api(&api)
}

fn list_gpu_devices_with_api(api: &OpenClApi) -> Vec<GpuDeviceInfo> {
    let mut out = Vec::new();
    unsafe {
        let mut n_plat: ClUint = 0;
        if (api.clGetPlatformIDs)(0, ptr::null_mut(), &mut n_plat) != CL_SUCCESS || n_plat == 0 {
            return out;
        }
        let mut plats = vec![ptr::null_mut(); n_plat as usize];
        if (api.clGetPlatformIDs)(n_plat, plats.as_mut_ptr(), ptr::null_mut()) != CL_SUCCESS {
            return out;
        }
        for &plat in &plats {
            let mut n_dev: ClUint = 0;
            if (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut n_dev)
                != CL_SUCCESS
                || n_dev == 0
            {
                continue;
            }
            let mut devs = vec![ptr::null_mut(); n_dev as usize];
            if (api.clGetDeviceIDs)(
                plat,
                CL_DEVICE_TYPE_GPU,
                n_dev,
                devs.as_mut_ptr(),
                ptr::null_mut(),
            ) != CL_SUCCESS
            {
                continue;
            }
            for &dev in &devs {
                let name = query_device_string(api, dev, CL_DEVICE_NAME);
                let vendor = query_device_string(api, dev, CL_DEVICE_VENDOR);
                let mut vram_bytes: ClUlong = 0;
                let mut max_alloc_bytes: ClUlong = 0;
                let mut compute_units: ClUint = 1;
                let mut max_wg_size: usize = 64;
                let mut unified: ClBool = 0;
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_GLOBAL_MEM_SIZE,
                    std::mem::size_of::<ClUlong>(),
                    &mut vram_bytes as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                    std::mem::size_of::<ClUlong>(),
                    &mut max_alloc_bytes as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_MAX_COMPUTE_UNITS,
                    std::mem::size_of::<ClUint>(),
                    &mut compute_units as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_MAX_WORK_GROUP_SIZE,
                    std::mem::size_of::<usize>(),
                    &mut max_wg_size as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let _ = (api.clGetDeviceInfo)(
                    dev,
                    CL_DEVICE_HOST_UNIFIED_MEMORY,
                    std::mem::size_of::<ClBool>(),
                    &mut unified as *mut _ as *mut c_void,
                    ptr::null_mut(),
                );
                let idx = out.len();
                out.push(GpuDeviceInfo {
                    index: idx,
                    name,
                    vendor,
                    vram_bytes,
                    max_alloc_bytes,
                    compute_units,
                    max_wg_size,
                    is_unified_memory: unified != 0,
                    device_id: dev,
                });
            }
        }
    }
    out
}

unsafe fn query_device_string(api: &OpenClApi, dev: ClDeviceId, param: ClUint) -> String {
    let mut len: usize = 0;
    if (api.clGetDeviceInfo)(dev, param, 0, ptr::null_mut(), &mut len) != CL_SUCCESS || len == 0 {
        return String::new();
    }
    let mut buf = vec![0u8; len];
    if (api.clGetDeviceInfo)(dev, param, len, buf.as_mut_ptr() as *mut c_void, ptr::null_mut())
        != CL_SUCCESS
    {
        return String::new();
    }
    CStr::from_bytes_until_nul(&buf)
        .map(|s| s.to_string_lossy().trim().to_string())
        .unwrap_or_else(|_| String::from_utf8_lossy(&buf).trim().to_string())
}

/// GPU offload policy requested by CLI / API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuLayersMode {
    /// Force pure CPU (0 GPU layers).
    CpuOnly,
    /// Auto-select GPU only if a dedicated GPU is measurably faster than CPU (never regresses speed).
    Auto,
    /// Force offloading as many layers + LM-head as fit safely in VRAM (useful on low-CU laptop GPUs
    /// like MX230 when the priority is minimizing system RAM usage rather than peak tok/s).
    All,
    /// Offload up to `n` layers on GPU (works on discrete OR integrated GPUs).
    Exact(usize),
}

// ============================================================================
// GPU BUFFER & KERNEL WRAPPERS (RAII)
// ============================================================================

struct GpuBuf {
    mem: ClMem,
    bytes: usize,
}

#[derive(Clone, Copy)]
enum GpuMatKind {
    Q4,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5K,
    I2S { scale: f32 },
    Q6,
    Q8,
}

struct GpuMatrix {
    kind: GpuMatKind,
    rows: usize,
    bpr: usize,
    tile_stride: usize,
    buf: GpuBuf,
}

struct GpuLayer {
    attn_norm: GpuBuf,
    q_norm: Option<GpuBuf>,
    k_norm: Option<GpuBuf>,
    q_bias: Option<GpuBuf>,
    k_bias: Option<GpuBuf>,
    v_bias: Option<GpuBuf>,
    attn_sub_norm: Option<GpuBuf>,
    ffn_norm: GpuBuf,
    ffn_sub_norm: Option<GpuBuf>,
    wq: GpuMatrix,
    wk: GpuMatrix,
    wv: GpuMatrix,
    wo: GpuMatrix,
    w_gate: GpuMatrix,
    w_up: GpuMatrix,
    w_down: GpuMatrix,
    kv_k: GpuBuf,
    kv_v: GpuBuf,
}

struct GpuLmHead {
    fmt: RowFormat,
    vocab_size: usize,
    row_bytes: usize,
    weights: GpuBuf,
    output_norm: GpuBuf,
    partial_ids: GpuBuf,
    partial_vals: GpuBuf,
    n_groups: usize,
}

struct GpuKernels {
    rmsnorm: ClKernel,
    gemv_q4: ClKernel,
    gemm4_q4: ClKernel,
    gemv_q4_0: ClKernel,
    gemm4_q4_0: ClKernel,
    gemv_q4_1: ClKernel,
    gemm4_q4_1: ClKernel,
    gemv_q5_0: ClKernel,
    gemm4_q5_0: ClKernel,
    gemv_q5k: ClKernel,
    gemm4_q5k: ClKernel,
    gemv_i2s: ClKernel,
    gemm4_i2s: ClKernel,
    gemv_q6: ClKernel,
    gemm4_q6: ClKernel,
    gemv_q8: ClKernel,
    gemm4_q8: ClKernel,
    qk_rope_kv: ClKernel,
    gqa_attn: ClKernel,
    act_mul: ClKernel,
    embed_q8: ClKernel,
    embed_q6: ClKernel,
    argmax_q8: ClKernel,
    argmax_q6: ClKernel,
}

impl GpuKernels {
    unsafe fn release(&self, api: &OpenClApi) {
        for k in [
            self.rmsnorm,
            self.gemv_q4,
            self.gemm4_q4,
            self.gemv_q4_0,
            self.gemm4_q4_0,
            self.gemv_q4_1,
            self.gemm4_q4_1,
            self.gemv_q5_0,
            self.gemm4_q5_0,
            self.gemv_q5k,
            self.gemm4_q5k,
            self.gemv_i2s,
            self.gemm4_i2s,
            self.gemv_q6,
            self.gemm4_q6,
            self.gemv_q8,
            self.gemm4_q8,
            self.qk_rope_kv,
            self.gqa_attn,
            self.act_mul,
            self.embed_q8,
            self.embed_q6,
            self.argmax_q8,
            self.argmax_q6,
        ] {
            if !k.is_null() {
                let _ = (api.clReleaseKernel)(k);
            }
        }
    }
}

/// Complete OpenCL GPU Runtime Context + Offloaded Transformer Layers + GPU KV-Cache.
pub struct GpuEngine {
    api: OpenClApi,
    pub device: GpuDeviceInfo,
    ctx: ClContext,
    queue: ClCommandQueue,
    program: ClProgram,
    kernels: GpuKernels,
    cfg: ModelConfig,
    is_norm_rope: bool,
    rope_cos: GpuBuf,
    rope_sin: GpuBuf,
    layers: Vec<GpuLayer>,
    lm_head: Option<GpuLmHead>,
    /// Reusable GPU activation scratch buffers (dynamically resized up to `batch_cap`)
    batch_cap: usize,
    buf_x: GpuBuf,
    buf_x_norm: GpuBuf,
    buf_q: GpuBuf,
    buf_k: GpuBuf,
    buf_v: GpuBuf,
    buf_attn: GpuBuf,
    buf_gate: GpuBuf,
    buf_up: GpuBuf,
    buf_tok_ids: GpuBuf,
    pub vram_used_bytes: usize,
}

unsafe impl Send for GpuEngine {}
unsafe impl Sync for GpuEngine {}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.clFinish)(self.queue);
            let rel = |m: ClMem| {
                if !m.is_null() {
                    let _ = (self.api.clReleaseMemObject)(m);
                }
            };
            rel(self.rope_cos.mem);
            rel(self.rope_sin.mem);
            rel(self.buf_x.mem);
            rel(self.buf_x_norm.mem);
            rel(self.buf_q.mem);
            rel(self.buf_k.mem);
            rel(self.buf_v.mem);
            rel(self.buf_attn.mem);
            rel(self.buf_gate.mem);
            rel(self.buf_up.mem);
            rel(self.buf_tok_ids.mem);
            for l in &self.layers {
                rel(l.attn_norm.mem);
                if let Some(ref b) = l.q_norm { rel(b.mem); }
                if let Some(ref b) = l.k_norm { rel(b.mem); }
                if let Some(ref b) = l.q_bias { rel(b.mem); }
                if let Some(ref b) = l.k_bias { rel(b.mem); }
                if let Some(ref b) = l.v_bias { rel(b.mem); }
                if let Some(ref b) = l.attn_sub_norm { rel(b.mem); }
                rel(l.ffn_norm.mem);
                if let Some(ref b) = l.ffn_sub_norm { rel(b.mem); }
                rel(l.wq.buf.mem);
                rel(l.wk.buf.mem);
                rel(l.wv.buf.mem);
                rel(l.wo.buf.mem);
                rel(l.w_gate.buf.mem);
                rel(l.w_up.buf.mem);
                rel(l.w_down.buf.mem);
                rel(l.kv_k.mem);
                rel(l.kv_v.mem);
            }
            if let Some(ref h) = self.lm_head {
                rel(h.weights.mem);
                rel(h.output_norm.mem);
                rel(h.partial_ids.mem);
                rel(h.partial_vals.mem);
            }
            self.kernels.release(&self.api);
            if !self.program.is_null() {
                let _ = (self.api.clReleaseProgram)(self.program);
            }
            if !self.queue.is_null() {
                let _ = (self.api.clReleaseCommandQueue)(self.queue);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.clReleaseContext)(self.ctx);
            }
        }
    }
}

impl GpuEngine {
    /// Initializes an OpenCL GPU runtime for `cfg` + `rope` if a suitable GPU is present.
    /// Returns `Ok(None)` when `mode == CpuOnly`, no OpenCL driver exists, or `Auto` determines
    /// the GPU is integrated/low-CU/slower than CPU (so `auto` never regresses below CPU speed).
    pub fn try_init(
        cfg: &ModelConfig,
        rope: &RopeTables,
        mode: GpuLayersMode,
        preferred_device: Option<usize>,
        pool: &SubCorePool,
    ) -> Result<Option<Self>, String> {
        if matches!(mode, GpuLayersMode::CpuOnly | GpuLayersMode::Exact(0)) {
            return Ok(None);
        }
        let Some(api) = OpenClApi::load() else {
            return Ok(None);
        };
        let devs = list_gpu_devices_with_api(&api);
        if devs.is_empty() {
            return Ok(None);
        }

        let device = if let Some(idx) = preferred_device {
            match devs.get(idx) {
                Some(d) => d.clone(),
                None => return Err(format!("GPU device index {idx} out of range (found {})", devs.len())),
            }
        } else {
            // Auto-select best dedicated VRAM GPU; fall back to integrated only if user explicitly passed Exact(n) or All.
            let best_discrete = devs
                .iter()
                .filter(|d| !d.is_unified_memory)
                .max_by_key(|d| d.vram_bytes.saturating_mul(d.compute_units as u64));
            match best_discrete {
                Some(d) => d.clone(),
                None => match mode {
                    GpuLayersMode::Auto | GpuLayersMode::CpuOnly => return Ok(None),
                    GpuLayersMode::All | GpuLayersMode::Exact(_) => devs
                        .iter()
                        .max_by_key(|d| d.vram_bytes.saturating_mul(d.compute_units as u64))
                        .unwrap()
                        .clone(),
                },
            }
        };

        if device.safe_vram_budget() == 0 {
            return Ok(None);
        }

        // In Auto mode, never choose an entry-level mobile GPU (< 4 CUs) that throttles below AVX2 CPU.
        if mode == GpuLayersMode::Auto && device.compute_units < 4 {
            eprintln!(
                "[BeeBit GPU] Auto-mode skipped {} ({} CUs — slower than CPU; use --gpu-layers all for 0 MiB CPU RAM).",
                device.name, device.compute_units
            );
            return Ok(None);
        }

        let (ctx, queue, program, kernels) = unsafe { init_opencl_context(&api, device.device_id)? };

        // In Auto mode, run a quick (~15 ms) 14 MiB Q4 GEMV probe comparing GPU vs CPU throughput.
        // Only engage GPU when it is measurably faster (>= 1.15x) than this machine's CPU!
        if mode == GpuLayersMode::Auto {
            let (gpu_gbs, cpu_gbs) =
                benchmark_gpu_vs_cpu_q4_probe(&api, ctx, queue, kernels.gemv_q4, pool);
            if gpu_gbs < cpu_gbs * 1.15 {
                eprintln!(
                    "[BeeBit GPU] Auto-mode skipped {} (probe: GPU {:.1} GB/s vs CPU {:.1} GB/s; use --gpu-layers all to force VRAM offload).",
                    device.name, gpu_gbs, cpu_gbs
                );
                unsafe {
                    kernels.release(&api);
                    let _ = (api.clReleaseProgram)(program);
                    let _ = (api.clReleaseCommandQueue)(queue);
                    let _ = (api.clReleaseContext)(ctx);
                }
                return Ok(None);
            }
        }

        let mut vram_used = 0usize;
        let rope_cos = alloc_copy_f32(&api, ctx, &rope.cos, &mut vram_used)?;
        let rope_sin = alloc_copy_f32(&api, ctx, &rope.sin, &mut vram_used)?;

        let init_cap = 64usize;
        let d_pad = ((cfg.hidden_size + 255) / 256) * 256;
        let q_pad = ((cfg.q_dim + 255) / 256) * 256;
        let m_pad = ((cfg.intermediate_size + 255) / 256) * 256;
        let buf_x = alloc_rw(&api, ctx, init_cap * cfg.hidden_size * 4, &mut vram_used)?;
        let buf_x_norm = alloc_rw(&api, ctx, init_cap * d_pad * 4, &mut vram_used)?;
        let buf_q = alloc_rw(&api, ctx, init_cap * cfg.q_dim * 4, &mut vram_used)?;
        let buf_k = alloc_rw(&api, ctx, init_cap * cfg.kv_dim * 4, &mut vram_used)?;
        let buf_v = alloc_rw(&api, ctx, init_cap * cfg.kv_dim * 4, &mut vram_used)?;
        let buf_attn = alloc_rw(&api, ctx, init_cap * q_pad * 4, &mut vram_used)?;
        let buf_gate = alloc_rw(&api, ctx, init_cap * m_pad * 4, &mut vram_used)?;
        let buf_up = alloc_rw(&api, ctx, init_cap * m_pad * 4, &mut vram_used)?;
        let buf_tok_ids = alloc_rw(&api, ctx, init_cap * 4, &mut vram_used)?;

        Ok(Some(Self {
            api,
            device,
            ctx,
            queue,
            program,
            kernels,
            cfg: cfg.clone(),
            is_norm_rope: rope.is_norm_rope,
            rope_cos,
            rope_sin,
            layers: Vec::new(),
            lm_head: None,
            batch_cap: init_cap,
            buf_x,
            buf_x_norm,
            buf_q,
            buf_k,
            buf_v,
            buf_attn,
            buf_gate,
            buf_up,
            buf_tok_ids,
            vram_used_bytes: vram_used,
        }))
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn remaining_vram_budget(&self) -> usize {
        self.device.safe_vram_budget().saturating_sub(self.vram_used_bytes)
    }

    /// Uploads one transformer layer + allocates its GPU F16 KV-cache.
    /// Returns `Ok(true)` if uploaded, or `Ok(false)` if it wouldn't fit safely in remaining VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn try_push_layer(
        &mut self,
        attn_norm: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        q_bias: Option<&[f32]>,
        k_bias: Option<&[f32]>,
        v_bias: Option<&[f32]>,
        attn_sub_norm: Option<&[f32]>,
        ffn_norm: &[f32],
        ffn_sub_norm: Option<&[f32]>,
        wq: &TiledMatrix,
        wk: &TiledMatrix,
        wv: &TiledMatrix,
        wo: &TiledMatrix,
        w_gate: &TiledMatrix,
        w_up: &TiledMatrix,
        w_down: &TiledMatrix,
    ) -> Result<bool, String> {
        let kv_bytes_each = self.cfg.max_seq_len * self.cfg.kv_dim * 2; // F16 u16
        let weight_bytes = wq.byte_len()
            + wk.byte_len()
            + wv.byte_len()
            + wo.byte_len()
            + w_gate.byte_len()
            + w_up.byte_len()
            + w_down.byte_len();
        let norm_bytes = (attn_norm.len()
            + ffn_norm.len()
            + q_norm.map_or(0, |s| s.len())
            + k_norm.map_or(0, |s| s.len())
            + q_bias.map_or(0, |s| s.len())
            + k_bias.map_or(0, |s| s.len())
            + v_bias.map_or(0, |s| s.len())
            + attn_sub_norm.map_or(0, |s| s.len())
            + ffn_sub_norm.map_or(0, |s| s.len()))
            * 4;
        let need_total = weight_bytes + norm_bytes + 2 * kv_bytes_each;
        let max_alloc = self.device.max_alloc_bytes as usize;

        if need_total > self.remaining_vram_budget()
            || kv_bytes_each > max_alloc
            || [wq, wk, wv, wo, w_gate, w_up, w_down]
                .iter()
                .any(|m| m.byte_len() > max_alloc)
        {
            return Ok(false);
        }

        let mut used = 0usize;
        let g_attn_norm = alloc_copy_f32(&self.api, self.ctx, attn_norm, &mut used)?;
        let g_q_norm = match q_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_k_norm = match k_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_q_bias = match q_bias {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_k_bias = match k_bias {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_v_bias = match v_bias {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_attn_sub = match attn_sub_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };
        let g_ffn_norm = alloc_copy_f32(&self.api, self.ctx, ffn_norm, &mut used)?;
        let g_ffn_sub = match ffn_sub_norm {
            Some(s) => Some(alloc_copy_f32(&self.api, self.ctx, s, &mut used)?),
            None => None,
        };

        let g_wq = upload_tiled_matrix(&self.api, self.ctx, wq, &mut used)?;
        let g_wk = upload_tiled_matrix(&self.api, self.ctx, wk, &mut used)?;
        let g_wv = upload_tiled_matrix(&self.api, self.ctx, wv, &mut used)?;
        let g_wo = upload_tiled_matrix(&self.api, self.ctx, wo, &mut used)?;
        let g_wgate = upload_tiled_matrix(&self.api, self.ctx, w_gate, &mut used)?;
        let g_wup = upload_tiled_matrix(&self.api, self.ctx, w_up, &mut used)?;
        let g_wdown = upload_tiled_matrix(&self.api, self.ctx, w_down, &mut used)?;

        let kv_k = alloc_rw(&self.api, self.ctx, kv_bytes_each, &mut used)?;
        let kv_v = alloc_rw(&self.api, self.ctx, kv_bytes_each, &mut used)?;

        self.vram_used_bytes += used;
        self.layers.push(GpuLayer {
            attn_norm: g_attn_norm,
            q_norm: g_q_norm,
            k_norm: g_k_norm,
            q_bias: g_q_bias,
            k_bias: g_k_bias,
            v_bias: g_v_bias,
            attn_sub_norm: g_attn_sub,
            ffn_norm: g_ffn_norm,
            ffn_sub_norm: g_ffn_sub,
            wq: g_wq,
            wk: g_wk,
            wv: g_wv,
            wo: g_wo,
            w_gate: g_wgate,
            w_up: g_wup,
            w_down: g_wdown,
            kv_k,
            kv_v,
        });
        Ok(true)
    }

    /// Uploads `lm_head` (`RowMatrixQ8`: native `Q8_0` or `Q6_K`) + `output_norm` to GPU for exact
    /// full-vocabulary GPU argmax (zero approximation, zero CPU `FastLmHead` RAM!) if it fits in VRAM.
    pub fn try_upload_lm_head(
        &mut self,
        head: &RowMatrixQ8,
        output_norm: &[f32],
    ) -> Result<bool, String> {
        let w_bytes = head.data.len();
        let n_groups = 512usize;
        let need = w_bytes + output_norm.len() * 4 + n_groups * 8;
        if need > self.remaining_vram_budget() || w_bytes > self.device.max_alloc_bytes as usize {
            return Ok(false);
        }
        let mut used = 0usize;
        let weights = alloc_copy_bytes(&self.api, self.ctx, head.data.as_slice(), &mut used)?;
        let g_norm = alloc_copy_f32(&self.api, self.ctx, output_norm, &mut used)?;
        let partial_ids = alloc_rw(&self.api, self.ctx, n_groups * 4, &mut used)?;
        let partial_vals = alloc_rw(&self.api, self.ctx, n_groups * 4, &mut used)?;
        self.vram_used_bytes += used;
        self.lm_head = Some(GpuLmHead {
            fmt: head.fmt,
            vocab_size: head.rows,
            row_bytes: head.row_bytes,
            weights,
            output_norm: g_norm,
            partial_ids,
            partial_vals,
            n_groups,
        });
        Ok(true)
    }

    fn ensure_batch_cap(&mut self, b: usize) {
        if b <= self.batch_cap {
            return;
        }
        unsafe {
            let _ = (self.api.clFinish)(self.queue);
            let rel = |m: ClMem| {
                let _ = (self.api.clReleaseMemObject)(m);
            };
            let old = self.buf_x.bytes
                + self.buf_x_norm.bytes
                + self.buf_q.bytes
                + self.buf_k.bytes
                + self.buf_v.bytes
                + self.buf_attn.bytes
                + self.buf_gate.bytes
                + self.buf_up.bytes
                + self.buf_tok_ids.bytes;
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(old);
            rel(self.buf_x.mem);
            rel(self.buf_x_norm.mem);
            rel(self.buf_q.mem);
            rel(self.buf_k.mem);
            rel(self.buf_v.mem);
            rel(self.buf_attn.mem);
            rel(self.buf_gate.mem);
            rel(self.buf_up.mem);
            rel(self.buf_tok_ids.mem);
        }
        let mut used = 0usize;
        let d_pad = ((self.cfg.hidden_size + 255) / 256) * 256;
        let q_pad = ((self.cfg.q_dim + 255) / 256) * 256;
        let m_pad = ((self.cfg.intermediate_size + 255) / 256) * 256;
        self.buf_x = alloc_rw(&self.api, self.ctx, b * self.cfg.hidden_size * 4, &mut used).expect("GPU buf_x alloc");
        self.buf_x_norm = alloc_rw(&self.api, self.ctx, b * d_pad * 4, &mut used).expect("GPU buf_x_norm alloc");
        self.buf_q = alloc_rw(&self.api, self.ctx, b * self.cfg.q_dim * 4, &mut used).expect("GPU buf_q alloc");
        self.buf_k = alloc_rw(&self.api, self.ctx, b * self.cfg.kv_dim * 4, &mut used).expect("GPU buf_k alloc");
        self.buf_v = alloc_rw(&self.api, self.ctx, b * self.cfg.kv_dim * 4, &mut used).expect("GPU buf_v alloc");
        self.buf_attn = alloc_rw(&self.api, self.ctx, b * q_pad * 4, &mut used).expect("GPU buf_attn alloc");
        self.buf_gate = alloc_rw(&self.api, self.ctx, b * m_pad * 4, &mut used).expect("GPU buf_gate alloc");
        self.buf_up = alloc_rw(&self.api, self.ctx, b * m_pad * 4, &mut used).expect("GPU buf_up alloc");
        self.buf_tok_ids = alloc_rw(&self.api, self.ctx, b * 4, &mut used).expect("GPU buf_tok_ids alloc");
        self.vram_used_bytes += used;
        self.batch_cap = b;
    }

    /// Synchronizes cached KV prefix `[0 .. matched_tokens]` from CPU `KvCache` -> GPU VRAM
    /// (enables SSD Radix KV-Cache hits on GPU with 1 async burst!).
    pub fn upload_kv_prefix(&self, kv: &KvCache, matched_tokens: usize) {
        if matched_tokens == 0 {
            return;
        }
        let copy_elems = matched_tokens * self.cfg.kv_dim;
        let copy_bytes = copy_elems * 2;
        let (mut k_rows, mut v_rows) = (vec![0u16; copy_elems], vec![0u16; copy_elems]);
        for (l, gl) in self.layers.iter().enumerate() {
            // The GPU keeps `[pos][kv_dim]` rows. Blocking writes: the staging rows are reused.
            kv.read_rows_f16(l, 0, &mut k_rows, &mut v_rows);
            unsafe {
                let _ = (self.api.clEnqueueWriteBuffer)(
                    self.queue,
                    gl.kv_k.mem,
                    CL_TRUE,
                    0,
                    copy_bytes,
                    k_rows.as_ptr() as *const c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                );
                let _ = (self.api.clEnqueueWriteBuffer)(
                    self.queue,
                    gl.kv_v.mem,
                    CL_TRUE,
                    0,
                    copy_bytes,
                    v_rows.as_ptr() as *const c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                );
            }
        }
        unsafe {
            let _ = (self.api.clFinish)(self.queue);
        }
    }

    /// Downloads newly computed KV prefix `[start_pos .. end_pos]` from GPU VRAM -> CPU `KvCache`
    /// so `RadixKvCache::store_prefix` can persist GPU-prefilled blocks to the single-file SSD arena!
    pub fn download_kv_range(&self, kv: &mut KvCache, start_pos: usize, end_pos: usize) {
        if end_pos <= start_pos {
            return;
        }
        let off_elems = start_pos * self.cfg.kv_dim;
        let cnt_elems = (end_pos - start_pos) * self.cfg.kv_dim;
        let off_bytes = off_elems * 2;
        let cnt_bytes = cnt_elems * 2;
        let (mut k_rows, mut v_rows) = (vec![0u16; cnt_elems], vec![0u16; cnt_elems]);
        for (l, gl) in self.layers.iter().enumerate() {
            unsafe {
                let _ = (self.api.clEnqueueReadBuffer)(
                    self.queue,
                    gl.kv_k.mem,
                    CL_TRUE,
                    off_bytes,
                    cnt_bytes,
                    k_rows.as_mut_ptr() as *mut c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                );
                let _ = (self.api.clEnqueueReadBuffer)(
                    self.queue,
                    gl.kv_v.mem,
                    CL_TRUE,
                    off_bytes,
                    cnt_bytes,
                    v_rows.as_mut_ptr() as *mut c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                );
            }
            kv.write_rows_f16(l, start_pos, &k_rows, &v_rows);
        }
        unsafe {
            let _ = (self.api.clFinish)(self.queue);
        }
    }

    /// Runs `B` tokens (`xs_host`: length `B * d`) through ALL GPU-offloaded layers `0..self.layers.len()`.
    /// If `readback_x == true`, reads final hidden states back into `xs_host` (for hybrid CPU tail).
    pub fn forward_layers_batch(
        &mut self,
        xs_host: &mut [f32],
        b: usize,
        start_pos: usize,
        readback_x: bool,
    ) {
        self.ensure_batch_cap(b);
        let d = self.cfg.hidden_size;
        let bytes = b * d * 4;
        unsafe {
            let _ = (self.api.clEnqueueWriteBuffer)(
                self.queue,
                self.buf_x.mem,
                CL_FALSE,
                0,
                bytes,
                xs_host.as_ptr() as *const c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            );
        }
        self.enqueue_all_layers(b, start_pos);
        if readback_x {
            unsafe {
                let _ = (self.api.clEnqueueReadBuffer)(
                    self.queue,
                    self.buf_x.mem,
                    CL_TRUE,
                    0,
                    bytes,
                    xs_host.as_mut_ptr() as *mut c_void,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                );
            }
        }
    }

    /// Zero-PCIe-upload hidden-only prefill (populates GPU KV-cache without evaluating `lm_head`).
    pub fn forward_tied_gpu_hidden_only(&mut self, tokens: &[u32], start_pos: usize) {
        let b = tokens.len();
        self.ensure_batch_cap(b);
        unsafe {
            let _ = (self.api.clEnqueueWriteBuffer)(
                self.queue,
                self.buf_tok_ids.mem,
                CL_FALSE,
                0,
                b * 4,
                tokens.as_ptr() as *const c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            );
        }
        self.enqueue_embed_lookup(b);
        self.enqueue_all_layers(b, start_pos);
    }

    /// Zero-PCIe-upload fast path when `token_embd` is tied to GPU `lm_head`:
    /// looks up embeddings directly on GPU, runs ALL GPU layers, then computes exact GPU argmax
    /// for `tokens[eval_idx]` (`eval_idx` = `b - 1` for prefill/single-token)!
    pub fn forward_tied_gpu_argmax(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        eval_idx: usize,
    ) -> (u32, f32) {
        let b = tokens.len();
        self.ensure_batch_cap(b);
        unsafe {
            let _ = (self.api.clEnqueueWriteBuffer)(
                self.queue,
                self.buf_tok_ids.mem,
                CL_FALSE,
                0,
                b * 4,
                tokens.as_ptr() as *const c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            );
        }
        self.enqueue_embed_lookup(b);
        self.enqueue_all_layers(b, start_pos);
        self.gpu_argmax_at(eval_idx)
    }

    /// Runs `B` tokens on GPU (tied embeddings + all layers), then evaluates exact GPU argmax
    /// for each token `0..B` — used by greedy speculative verification (`B = 2..8`).
    pub fn forward_tied_gpu_verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        drafts: &[u32],
    ) -> Vec<u32> {
        let b = tokens.len();
        self.ensure_batch_cap(b);
        unsafe {
            let _ = (self.api.clEnqueueWriteBuffer)(
                self.queue,
                self.buf_tok_ids.mem,
                CL_FALSE,
                0,
                b * 4,
                tokens.as_ptr() as *const c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            );
        }
        self.enqueue_embed_lookup(b);
        self.enqueue_all_layers(b, start_pos);

        let mut accepted = Vec::with_capacity(b);
        for idx in 0..b {
            let (pred, _) = self.gpu_argmax_at(idx);
            accepted.push(pred);
            if idx < drafts.len() && pred != drafts[idx] {
                break;
            }
        }
        accepted
    }

    /// Runs `output_norm` + exact full-vocab GPU `argmax` on token `tok_idx` already sitting in `self.buf_x`.
    pub fn gpu_argmax_at(&self, tok_idx: usize) -> (u32, f32) {
        let head = self.lm_head.as_ref().expect("GPU lm_head not uploaded");
        let d = self.cfg.hidden_size;
        let eps = self.cfg.rms_eps;
        let x_off = (tok_idx * d) as u32;
        let zero_off = 0u32;

        // 1. output_norm(buf_x[tok_idx * d ..], output_norm, buf_x_norm[0..d])
        let d_pad = ((d + 255) / 256) * 256;
        unsafe {
            let k = self.kernels.rmsnorm;
            set_arg(&self.api, k, 0, &self.buf_x.mem);
            set_arg(&self.api, k, 1, &head.output_norm.mem);
            set_arg(&self.api, k, 2, &self.buf_x_norm.mem);
            set_arg(&self.api, k, 3, &(d as u32));
            set_arg(&self.api, k, 4, &eps);
            set_arg(&self.api, k, 5, &x_off);
            set_arg(&self.api, k, 6, &zero_off);
            set_arg(&self.api, k, 7, &(d as u32));
            set_arg(&self.api, k, 8, &(d_pad as u32));
            let wg = 128usize.min(self.device.max_wg_size);
            enqueue_1d(&self.api, self.queue, k, wg, wg);

            // 2. Stage-1 parallel full-vocab exact dot-product + workgroup reduction
            let ak = match head.fmt {
                RowFormat::Q8_0 => self.kernels.argmax_q8,
                RowFormat::Q6K => self.kernels.argmax_q6,
            };
            set_arg(&self.api, ak, 0, &head.weights.mem);
            set_arg(&self.api, ak, 1, &self.buf_x_norm.mem);
            set_arg(&self.api, ak, 2, &head.partial_ids.mem);
            set_arg(&self.api, ak, 3, &head.partial_vals.mem);
            set_arg(&self.api, ak, 4, &(head.vocab_size as u32));
            set_arg(&self.api, ak, 5, &(d as u32));
            set_arg(&self.api, ak, 6, &(head.row_bytes as u32));
            let smem_bytes = if d <= 4096 { d * 4 } else { 4 };
            let _ = (self.api.clSetKernelArg)(ak, 7, smem_bytes, ptr::null());
            let wg_a = 128usize; // 16 rows/WG (8 lanes/row, 4 warps/WG)
            let global_a = head.n_groups * wg_a;
            enqueue_1d(&self.api, self.queue, ak, global_a, wg_a);

            let prof = gpu_profile_enabled();
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            // 3. Read back ONLY partial winners (`2-4 KB`)!
            let mut ids = [0u32; 512];
            let mut vals = [f32::NEG_INFINITY; 512];
            let _ = (self.api.clEnqueueReadBuffer)(
                self.queue,
                head.partial_ids.mem,
                CL_FALSE,
                0,
                head.n_groups * 4,
                ids.as_mut_ptr() as *mut c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            );
            let _ = (self.api.clEnqueueReadBuffer)(
                self.queue,
                head.partial_vals.mem,
                CL_TRUE,
                0,
                head.n_groups * 4,
                vals.as_mut_ptr() as *mut c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            );
            if let Some(t0) = t0 {
                eprintln!("[GPU PROF] lm_head_argmax (vocab={}, d={}): {:.2} ms", head.vocab_size, d, t0.elapsed().as_secs_f64() * 1000.0);
            }
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for i in 0..head.n_groups {
                if vals[i] > best_val {
                    best_val = vals[i];
                    best_id = ids[i];
                }
            }
            (best_id, best_val)
        }
    }

    fn enqueue_embed_lookup(&self, b: usize) {
        let head = self.lm_head.as_ref().expect("tied GPU embed requires lm_head");
        let d = self.cfg.hidden_size;
        unsafe {
            let k = match head.fmt {
                RowFormat::Q8_0 => self.kernels.embed_q8,
                RowFormat::Q6K => self.kernels.embed_q6,
            };
            set_arg(&self.api, k, 0, &head.weights.mem);
            set_arg(&self.api, k, 1, &self.buf_tok_ids.mem);
            set_arg(&self.api, k, 2, &self.buf_x.mem);
            set_arg(&self.api, k, 3, &(d as u32));
            set_arg(&self.api, k, 4, &(head.row_bytes as u32));
            set_arg(&self.api, k, 5, &(b as u32));
            let wg = 128usize;
            let total = b * d;
            let global = ((total + wg - 1) / wg) * wg;
            enqueue_1d(&self.api, self.queue, k, global, wg);
        }
    }

    fn enqueue_all_layers(&self, b: usize, start_pos: usize) {
        let d = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim;
        let kv_dim = self.cfg.kv_dim;
        let m = self.cfg.intermediate_size;
        let d_pad = ((d + 255) / 256) * 256;
        let q_pad = ((q_dim + 255) / 256) * 256;
        let m_pad = ((m + 255) / 256) * 256;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        let is_relu2 = if self.cfg.is_relu2 { 1u32 } else { 0u32 };
        let is_norm_rope = if self.is_norm_rope { 1u32 } else { 0u32 };
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let gqa_mul = (self.cfg.num_heads / self.cfg.num_kv_heads) as u32;
        let wg_norm = 128usize.min(self.device.max_wg_size);

        let prof = gpu_profile_enabled();
        let (mut t_norm, mut t_qkv, mut t_rope, mut t_attn, mut t_wo, mut t_gu, mut t_act, mut t_dn) =
            (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let sync_t = |q: ClCommandQueue, api: &OpenClApi| {
            if prof {
                unsafe { let _ = (api.clFinish)(q); }
            }
        };

        for layer in &self.layers {
            unsafe {
                // 1. Attention RMSNorm: buf_x (stride d) -> buf_x_norm (stride d_pad, zero-padded)
                let ts = std::time::Instant::now();
                self.enqueue_rmsnorm(&self.buf_x, &layer.attn_norm, &self.buf_x_norm, d, d, d_pad, eps, b, wg_norm);
                sync_t(self.queue, &self.api);
                if prof { t_norm += ts.elapsed().as_secs_f64() * 1000.0; }

                // 2. Q, K, V projections
                let ts = std::time::Instant::now();
                self.enqueue_mat(&layer.wq, &self.buf_x_norm, &self.buf_q, b, 0, q_dim);
                self.enqueue_mat(&layer.wk, &self.buf_x_norm, &self.buf_k, b, 0, kv_dim);
                self.enqueue_mat(&layer.wv, &self.buf_x_norm, &self.buf_v, b, 0, kv_dim);
                sync_t(self.queue, &self.api);
                if prof { t_qkv += ts.elapsed().as_secs_f64() * 1000.0; }

                // 3. Optional QKV Bias + QK-Norm + RoPE + F16 KV-Cache write
                let ts = std::time::Instant::now();
                let qn_mem = layer.q_norm.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                let kn_mem = layer.k_norm.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                let qb_mem = layer.q_bias.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                let kb_mem = layer.k_bias.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                let vb_mem = layer.v_bias.as_ref().map_or(layer.attn_norm.mem, |x| x.mem);
                let has_qn: u32 = u32::from(layer.q_norm.is_some());
                let has_kn: u32 = u32::from(layer.k_norm.is_some());
                let has_qb: u32 = u32::from(layer.q_bias.is_some());
                let has_kb: u32 = u32::from(layer.k_bias.is_some());
                let has_vb: u32 = u32::from(layer.v_bias.is_some());
                let kr = self.kernels.qk_rope_kv;
                set_arg(&self.api, kr, 0, &self.buf_q.mem);
                set_arg(&self.api, kr, 1, &self.buf_k.mem);
                set_arg(&self.api, kr, 2, &self.buf_v.mem);
                set_arg(&self.api, kr, 3, &qn_mem);
                set_arg(&self.api, kr, 4, &kn_mem);
                set_arg(&self.api, kr, 5, &qb_mem);
                set_arg(&self.api, kr, 6, &kb_mem);
                set_arg(&self.api, kr, 7, &vb_mem);
                set_arg(&self.api, kr, 8, &self.rope_cos.mem);
                set_arg(&self.api, kr, 9, &self.rope_sin.mem);
                set_arg(&self.api, kr, 10, &layer.kv_k.mem);
                set_arg(&self.api, kr, 11, &layer.kv_v.mem);
                set_arg(&self.api, kr, 12, &(self.cfg.num_heads as u32));
                set_arg(&self.api, kr, 13, &(self.cfg.num_kv_heads as u32));
                set_arg(&self.api, kr, 14, &(hd as u32));
                set_arg(&self.api, kr, 15, &(start_pos as u32));
                set_arg(&self.api, kr, 16, &(b as u32));
                set_arg(&self.api, kr, 17, &eps);
                set_arg(&self.api, kr, 18, &has_qn);
                set_arg(&self.api, kr, 19, &has_kn);
                set_arg(&self.api, kr, 20, &has_qb);
                set_arg(&self.api, kr, 21, &has_kb);
                set_arg(&self.api, kr, 22, &has_vb);
                set_arg(&self.api, kr, 23, &is_norm_rope);
                let total_heads = self.cfg.num_heads + self.cfg.num_kv_heads;
                let wg_r = hd.min(256);
                enqueue_2d(&self.api, self.queue, kr, total_heads * wg_r, b, wg_r, 1);
                sync_t(self.queue, &self.api);
                if prof { t_rope += ts.elapsed().as_secs_f64() * 1000.0; }

                // 4. Online Flash GQA Attention (directly over GPU F16 KV-Cache!)
                let ts = std::time::Instant::now();
                let ka = self.kernels.gqa_attn;
                set_arg(&self.api, ka, 0, &self.buf_q.mem);
                set_arg(&self.api, ka, 1, &layer.kv_k.mem);
                set_arg(&self.api, ka, 2, &layer.kv_v.mem);
                set_arg(&self.api, ka, 3, &self.buf_attn.mem);
                set_arg(&self.api, ka, 4, &(self.cfg.num_heads as u32));
                set_arg(&self.api, ka, 5, &(kv_dim as u32));
                set_arg(&self.api, ka, 6, &(hd as u32));
                set_arg(&self.api, ka, 7, &gqa_mul);
                set_arg(&self.api, ka, 8, &(start_pos as u32));
                set_arg(&self.api, ka, 9, &inv_sqrt_hd);
                set_arg(&self.api, ka, 10, &(q_pad as u32));
                let wg_att = hd.min(256);
                enqueue_2d(&self.api, self.queue, ka, self.cfg.num_heads * wg_att, b, wg_att, 1);
                sync_t(self.queue, &self.api);
                if prof { t_attn += ts.elapsed().as_secs_f64() * 1000.0; }

                // 5. Optional BitNet `attn_sub_norm` in-place + W_o fused with residual add onto `buf_x`!
                let ts = std::time::Instant::now();
                if let Some(ref asn) = layer.attn_sub_norm {
                    self.enqueue_rmsnorm(&self.buf_attn, asn, &self.buf_attn, q_dim, q_pad, q_pad, eps, b, wg_norm);
                }
                self.enqueue_mat(&layer.wo, &self.buf_attn, &self.buf_x, b, 1, d);
                sync_t(self.queue, &self.api);
                if prof { t_wo += ts.elapsed().as_secs_f64() * 1000.0; }

                // 6. FFN RMSNorm: buf_x -> buf_x_norm (padded stride d_pad)
                let ts = std::time::Instant::now();
                self.enqueue_rmsnorm(&self.buf_x, &layer.ffn_norm, &self.buf_x_norm, d, d, d_pad, eps, b, wg_norm);
                sync_t(self.queue, &self.api);
                if prof { t_norm += ts.elapsed().as_secs_f64() * 1000.0; }

                // 7. W_gate + W_up + SiLU / ReLU^2 activation (stride m_pad)
                let ts = std::time::Instant::now();
                self.enqueue_mat(&layer.w_gate, &self.buf_x_norm, &self.buf_gate, b, 0, m_pad);
                self.enqueue_mat(&layer.w_up, &self.buf_x_norm, &self.buf_up, b, 0, m_pad);
                sync_t(self.queue, &self.api);
                if prof { t_gu += ts.elapsed().as_secs_f64() * 1000.0; }

                let ts = std::time::Instant::now();
                let km = self.kernels.act_mul;
                let total_m = b * m_pad;
                set_arg(&self.api, km, 0, &self.buf_gate.mem);
                set_arg(&self.api, km, 1, &self.buf_up.mem);
                set_arg(&self.api, km, 2, &(m as u32));
                set_arg(&self.api, km, 3, &(m_pad as u32));
                set_arg(&self.api, km, 4, &(total_m as u32));
                set_arg(&self.api, km, 5, &is_relu2);
                let wg_m = 128usize;
                enqueue_1d(&self.api, self.queue, km, ((total_m + wg_m - 1) / wg_m) * wg_m, wg_m);
                sync_t(self.queue, &self.api);
                if prof { t_act += ts.elapsed().as_secs_f64() * 1000.0; }

                // 8. Optional BitNet `ffn_sub_norm` in-place + W_down fused with residual add onto `buf_x`!
                let ts = std::time::Instant::now();
                if let Some(ref fsn) = layer.ffn_sub_norm {
                    self.enqueue_rmsnorm(&self.buf_gate, fsn, &self.buf_gate, m, m_pad, m_pad, eps, b, wg_norm);
                }
                self.enqueue_mat(&layer.w_down, &self.buf_gate, &self.buf_x, b, 1, d);
                sync_t(self.queue, &self.api);
                if prof { t_dn += ts.elapsed().as_secs_f64() * 1000.0; }
            }
        }
        if prof {
            let tot = t_norm + t_qkv + t_rope + t_attn + t_wo + t_gu + t_act + t_dn;
            eprintln!("[GPU PROF] b={b} layers={}: total={tot:.2}ms | norm={t_norm:.2} qkv={t_qkv:.2} rope={t_rope:.2} attn={t_attn:.2} wo={t_wo:.2} gate_up={t_gu:.2} act={t_act:.2} down={t_dn:.2}", self.layers.len());
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_rmsnorm(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        out: &GpuBuf,
        dim: usize,
        in_stride: usize,
        out_stride: usize,
        eps: f32,
        b: usize,
        wg: usize,
    ) {
        let k = self.kernels.rmsnorm;
        let zero = 0u32;
        set_arg(&self.api, k, 0, &x.mem);
        set_arg(&self.api, k, 1, &w.mem);
        set_arg(&self.api, k, 2, &out.mem);
        set_arg(&self.api, k, 3, &(dim as u32));
        set_arg(&self.api, k, 4, &eps);
        set_arg(&self.api, k, 5, &zero);
        set_arg(&self.api, k, 6, &zero);
        set_arg(&self.api, k, 7, &(in_stride as u32));
        set_arg(&self.api, k, 8, &(out_stride as u32));
        enqueue_2d(&self.api, self.queue, k, wg, b, wg, 1);
    }

    unsafe fn enqueue_mat(
        &self,
        mat: &GpuMatrix,
        x: &GpuBuf,
        out: &GpuBuf,
        b: usize,
        add_res: u32,
        out_stride: usize,
    ) {
        let n_rg = (mat.rows + 3) / 4;
        // 4 warps of 32 lanes (128 threads) per workgroup -> 16 output rows/WG, 8 lanes/row, 128B coalesced LDG.U32!
        let n_rg_pad = (n_rg + 3) & !3;
        let global_x = n_rg_pad * 32;
        let local_x = 128usize;

        match mat.kind {
            GpuMatKind::Q4 => {
                if b == 1 {
                    let k = self.kernels.gemv_q4;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q4;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::Q4_0 => {
                if b == 1 {
                    let k = self.kernels.gemv_q4_0;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q4_0;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::Q4_1 => {
                if b == 1 {
                    let k = self.kernels.gemv_q4_1;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q4_1;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::Q5_0 => {
                if b == 1 {
                    let k = self.kernels.gemv_q5_0;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q5_0;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::Q5K => {
                if b == 1 {
                    let k = self.kernels.gemv_q5k;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q5k;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::I2S { scale } => {
                if b == 1 {
                    let k = self.kernels.gemv_i2s;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &scale);
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_i2s;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &scale);
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::Q6 => {
                if b == 1 {
                    let k = self.kernels.gemv_q6;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q6;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
            GpuMatKind::Q8 => {
                if b == 1 {
                    let k = self.kernels.gemv_q8;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &add_res);
                    enqueue_1d(&self.api, self.queue, k, global_x, local_x);
                } else {
                    let k = self.kernels.gemm4_q8;
                    set_arg(&self.api, k, 0, &mat.buf.mem);
                    set_arg(&self.api, k, 1, &x.mem);
                    set_arg(&self.api, k, 2, &out.mem);
                    set_arg(&self.api, k, 3, &(mat.bpr as u32));
                    set_arg(&self.api, k, 4, &(mat.rows as u32));
                    set_arg(&self.api, k, 5, &(mat.tile_stride as u32));
                    set_arg(&self.api, k, 6, &(b as u32));
                    set_arg(&self.api, k, 7, &add_res);
                    set_arg(&self.api, k, 8, &(out_stride as u32));
                    enqueue_2d(&self.api, self.queue, k, global_x, (b + 7) / 8, local_x, 1);
                }
            }
        }
    }
}

// ============================================================================
// OPENCL LOW-LEVEL HELPERS
// ============================================================================

/// Runs a ~15 ms L3-exceeding (~14 MiB) `Tile4x256Q4` GEMV probe on GPU vs CPU and returns
/// `(gpu_gb_per_s, cpu_gb_per_s)` so `GpuLayersMode::Auto` never picks a GPU slower than CPU.
fn benchmark_gpu_vs_cpu_q4_probe(
    api: &OpenClApi,
    ctx: ClContext,
    queue: ClCommandQueue,
    gemv_q4: ClKernel,
    pool: &SubCorePool,
) -> (f64, f64) {
    let rows = 4096usize;
    let bpr = 24usize; // cols = 6144 -> 1024 * 24 * 592 = 14.55 MiB (exceeds laptop L3 cache)
    let cols = bpr * 256;
    let n_rg = rows / 4;
    let tile_stride = std::mem::size_of::<Tile4x256Q4>();
    let n_tiles = n_rg * bpr;
    let total_bytes = n_tiles * tile_stride;

    let tiles = vec![
        Tile4x256Q4 {
            d_f16: [0x3C00; 4],
            dmin_f16: [0; 4],
            sc: [[1; 4]; 8],
            mn: [[0; 8]; 4],
            qs: [[[0x11; 32]; 4]; 4],
        };
        n_tiles
    ];
    let x_f32 = vec![0.25f32; cols];
    let mut act = vec![Q8KBlock::default(); bpr];
    quantize_f32_to_q8k(&x_f32, &mut act);

    let iters = 4usize;
    let bytes_total = (total_bytes * iters) as f64;

    // 1. CPU Q4 GEMV probe (warm up 1 pass, time `iters` passes)
    let run_cpu_pass = || {
        pool.parallel_for(n_rg / 16, |_tid, t_idx| {
            let gs = t_idx * 16;
            let ge = (gs + 16).min(n_rg);
            let mut sink = 0.0f32;
            for g in gs..ge {
                let v = gemv_tile4_q4(&tiles[g * bpr..(g + 1) * bpr], &act);
                sink += v[0];
            }
            std::hint::black_box(sink);
        });
    };
    pool.enter_burst();
    run_cpu_pass();
    let t_cpu = std::time::Instant::now();
    for _ in 0..iters {
        run_cpu_pass();
    }
    let cpu_s = t_cpu.elapsed().as_secs_f64().max(1e-6);
    pool.exit_burst();
    let cpu_gbs = (bytes_total / 1e9) / cpu_s;

    // 2. GPU Q4 GEMV probe
    let mut used = 0usize;
    let tile_bytes = unsafe { std::slice::from_raw_parts(tiles.as_ptr() as *const u8, total_bytes) };
    let Ok(g_tiles) = alloc_copy_bytes(api, ctx, tile_bytes, &mut used) else {
        return (0.0, cpu_gbs);
    };
    let Ok(g_x) = alloc_copy_f32(api, ctx, &x_f32, &mut used) else {
        unsafe { let _ = (api.clReleaseMemObject)(g_tiles.mem); }
        return (0.0, cpu_gbs);
    };
    let Ok(g_out) = alloc_rw(api, ctx, rows * 4, &mut used) else {
        unsafe {
            let _ = (api.clReleaseMemObject)(g_tiles.mem);
            let _ = (api.clReleaseMemObject)(g_x.mem);
        }
        return (0.0, cpu_gbs);
    };

    let n_rg_pad = (n_rg + 3) & !3;
    let global_x = n_rg_pad * 32;
    let local_x = 128usize;
    let add_res = 0u32;
    let gpu_s = unsafe {
        set_arg(api, gemv_q4, 0, &g_tiles.mem);
        set_arg(api, gemv_q4, 1, &g_x.mem);
        set_arg(api, gemv_q4, 2, &g_out.mem);
        set_arg(api, gemv_q4, 3, &(bpr as u32));
        set_arg(api, gemv_q4, 4, &(rows as u32));
        set_arg(api, gemv_q4, 5, &(tile_stride as u32));
        set_arg(api, gemv_q4, 6, &add_res);
        // 1 warmup + `iters` timed
        enqueue_1d(api, queue, gemv_q4, global_x, local_x);
        let _ = (api.clFinish)(queue);
        let t_gpu = std::time::Instant::now();
        for _ in 0..iters {
            enqueue_1d(api, queue, gemv_q4, global_x, local_x);
        }
        let _ = (api.clFinish)(queue);
        let dt = t_gpu.elapsed().as_secs_f64().max(1e-6);
        let _ = (api.clReleaseMemObject)(g_tiles.mem);
        let _ = (api.clReleaseMemObject)(g_x.mem);
        let _ = (api.clReleaseMemObject)(g_out.mem);
        dt
    };
    let gpu_gbs = (bytes_total / 1e9) / gpu_s;
    (gpu_gbs, cpu_gbs)
}

#[inline]
fn gpu_profile_enabled() -> bool {
    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROF.get_or_init(|| std::env::var_os("BEEBIT_GPU_PROFILE").is_some())
}

#[inline]
unsafe fn set_arg<T>(api: &OpenClApi, k: ClKernel, idx: u32, val: &T) {
    let err = (api.clSetKernelArg)(k, idx, std::mem::size_of::<T>(), val as *const T as *const c_void);
    debug_assert_eq!(err, CL_SUCCESS, "clSetKernelArg({idx}) failed: {err}");
}

#[inline]
unsafe fn enqueue_1d(api: &OpenClApi, q: ClCommandQueue, k: ClKernel, global: usize, local: usize) {
    let err = (api.clEnqueueNDRangeKernel)(
        q,
        k,
        1,
        ptr::null(),
        &global,
        &local,
        0,
        ptr::null(),
        ptr::null_mut(),
    );
    debug_assert_eq!(err, CL_SUCCESS, "clEnqueueNDRangeKernel 1D failed: {err}");
}

#[inline]
unsafe fn enqueue_2d(
    api: &OpenClApi,
    q: ClCommandQueue,
    k: ClKernel,
    gx: usize,
    gy: usize,
    lx: usize,
    ly: usize,
) {
    let g = [gx, gy];
    let l = [lx, ly];
    let err = (api.clEnqueueNDRangeKernel)(
        q,
        k,
        2,
        ptr::null(),
        g.as_ptr(),
        l.as_ptr(),
        0,
        ptr::null(),
        ptr::null_mut(),
    );
    debug_assert_eq!(err, CL_SUCCESS, "clEnqueueNDRangeKernel 2D failed: {err}");
}

fn alloc_rw(api: &OpenClApi, ctx: ClContext, bytes: usize, used: &mut usize) -> Result<GpuBuf, String> {
    let sz = bytes.max(16);
    let mut err: ClInt = 0;
    let mem = unsafe { (api.clCreateBuffer)(ctx, CL_MEM_READ_WRITE, sz, ptr::null_mut(), &mut err) };
    if err != CL_SUCCESS || mem.is_null() {
        return Err(format!("clCreateBuffer(RW, {sz}B) failed: {err}"));
    }
    *used += sz;
    Ok(GpuBuf { mem, bytes: sz })
}

fn alloc_copy_bytes(
    api: &OpenClApi,
    ctx: ClContext,
    src: &[u8],
    used: &mut usize,
) -> Result<GpuBuf, String> {
    let sz = src.len().max(16);
    let mut err: ClInt = 0;
    let mem = if src.is_empty() {
        unsafe { (api.clCreateBuffer)(ctx, CL_MEM_READ_ONLY, sz, ptr::null_mut(), &mut err) }
    } else {
        unsafe {
            (api.clCreateBuffer)(
                ctx,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                src.len(),
                src.as_ptr() as *mut c_void,
                &mut err,
            )
        }
    };
    if err != CL_SUCCESS || mem.is_null() {
        return Err(format!("clCreateBuffer(RO, {sz}B) failed: {err}"));
    }
    *used += sz;
    Ok(GpuBuf { mem, bytes: sz })
}

fn alloc_copy_f32(
    api: &OpenClApi,
    ctx: ClContext,
    src: &[f32],
    used: &mut usize,
) -> Result<GpuBuf, String> {
    let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
    alloc_copy_bytes(api, ctx, bytes, used)
}

fn upload_tiled_matrix(
    api: &OpenClApi,
    ctx: ClContext,
    mat: &TiledMatrix,
    used: &mut usize,
) -> Result<GpuMatrix, String> {
    match mat {
        TiledMatrix::Q4 {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let tiles: Vec<Tile4x256Q4> = tiles_from_bytes::<Tile4x256Q4>(data).iter().map(Tile4x256Q4::for_gpu).collect();
            // SAFETY: the tile is plain bytes without padding.
            let bytes = unsafe { std::slice::from_raw_parts(tiles.as_ptr() as *const u8, std::mem::size_of_val(&tiles[..])) };
            let buf = alloc_copy_bytes(api, ctx, bytes, used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q4,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q4>(),
                buf,
            })
        }
        TiledMatrix::Q4_0 {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let buf = alloc_copy_bytes(api, ctx, data.as_slice(), used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q4_0,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q4_0>(),
                buf,
            })
        }
        TiledMatrix::Q4_1 {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let buf = alloc_copy_bytes(api, ctx, data.as_slice(), used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q4_1,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q4_1>(),
                buf,
            })
        }
        TiledMatrix::Q5_0 {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let buf = alloc_copy_bytes(api, ctx, data.as_slice(), used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q5_0,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q5_0>(),
                buf,
            })
        }
        TiledMatrix::Q5K {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let tiles: Vec<Tile4x256Q5K> = tiles_from_bytes::<Tile4x256Q5K>(data).iter().map(Tile4x256Q5K::for_gpu).collect();
            // SAFETY: the tile is plain bytes without padding.
            let bytes = unsafe { std::slice::from_raw_parts(tiles.as_ptr() as *const u8, std::mem::size_of_val(&tiles[..])) };
            let buf = alloc_copy_bytes(api, ctx, bytes, used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q5K,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q5K>(),
                buf,
            })
        }
        TiledMatrix::I2S {
            rows,
            blocks_per_row,
            scale,
            data,
            ..
        } => {
            let buf = alloc_copy_bytes(api, ctx, data.as_slice(), used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::I2S { scale: *scale },
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256I2S>(),
                buf,
            })
        }
        TiledMatrix::Q6 {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let tiles: Vec<Tile4x256Q6> = tiles_from_bytes::<Tile4x256Q6>(data).iter().map(Tile4x256Q6::for_gpu).collect();
            // SAFETY: the tile is plain bytes without padding.
            let bytes = unsafe { std::slice::from_raw_parts(tiles.as_ptr() as *const u8, std::mem::size_of_val(&tiles[..])) };
            let buf = alloc_copy_bytes(api, ctx, bytes, used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q6,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q6>(),
                buf,
            })
        }
        TiledMatrix::Q8 {
            rows,
            blocks_per_row,
            data,
            ..
        } => {
            let buf = alloc_copy_bytes(api, ctx, data.as_slice(), used)?;
            Ok(GpuMatrix {
                kind: GpuMatKind::Q8,
                rows: *rows,
                bpr: *blocks_per_row,
                tile_stride: std::mem::size_of::<Tile4x256Q8>(),
                buf,
            })
        }
        TiledMatrix::Q3 { .. } => Err("Q3 tiles are not supported on GPU".to_string()),
        TiledMatrix::Q8_0 { .. } => Err("Q8_0 tiles are not supported on GPU yet".to_string()),
        TiledMatrix::Q5_1 { .. }
        | TiledMatrix::Q3K { .. }
        | TiledMatrix::Q2K { .. }
        | TiledMatrix::IQ4XS { .. }
        | TiledMatrix::IQ3XXS { .. }
        | TiledMatrix::IQ3S { .. }
        | TiledMatrix::IQ2XXS { .. }
        | TiledMatrix::IQ2XS { .. }
        | TiledMatrix::IQ2S { .. }
        | TiledMatrix::IQ2U { .. }
        | TiledMatrix::IQ1S { .. }
        | TiledMatrix::IQ1M { .. }
        | TiledMatrix::IQ1U { .. }
        | TiledMatrix::IQ3XXSU { .. }
        | TiledMatrix::IQ3SU { .. }
        | TiledMatrix::IQ4NL { .. } => {
            Err("Q3_K/Q2_K/IQ4_XS/IQ3/IQ2/IQ1 tiles are not supported on GPU yet".to_string())
        }
    }
}

unsafe fn init_opencl_context(
    api: &OpenClApi,
    dev: ClDeviceId,
) -> Result<(ClContext, ClCommandQueue, ClProgram, GpuKernels), String> {
    let mut err: ClInt = 0;
    let ctx = (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
    if err != CL_SUCCESS || ctx.is_null() {
        return Err(format!("clCreateContext failed: {err}"));
    }
    let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut err);
    if err != CL_SUCCESS || queue.is_null() {
        let _ = (api.clReleaseContext)(ctx);
        return Err(format!("clCreateCommandQueue failed: {err}"));
    }

    let src_ptr = OPENCL_KERNEL_SRC.as_ptr() as *const c_char;
    let src_len = OPENCL_KERNEL_SRC.len();
    let program = (api.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
    if err != CL_SUCCESS || program.is_null() {
        let _ = (api.clReleaseCommandQueue)(queue);
        let _ = (api.clReleaseContext)(ctx);
        return Err(format!("clCreateProgramWithSource failed: {err}"));
    }

    let opts = b"-cl-fast-relaxed-math\0".as_ptr() as *const c_char;
    let berr = (api.clBuildProgram)(program, 1, &dev, opts, ptr::null(), ptr::null_mut());
    if berr != CL_SUCCESS {
        let mut log_len = 0usize;
        let _ = (api.clGetProgramBuildInfo)(
            program,
            dev,
            CL_PROGRAM_BUILD_LOG,
            0,
            ptr::null_mut(),
            &mut log_len,
        );
        let mut log = vec![0u8; log_len.max(1)];
        let _ = (api.clGetProgramBuildInfo)(
            program,
            dev,
            CL_PROGRAM_BUILD_LOG,
            log.len(),
            log.as_mut_ptr() as *mut c_void,
            ptr::null_mut(),
        );
        let msg = String::from_utf8_lossy(&log).into_owned();
        let _ = (api.clReleaseProgram)(program);
        let _ = (api.clReleaseCommandQueue)(queue);
        let _ = (api.clReleaseContext)(ctx);
        return Err(format!("OpenCL build failed ({berr}):\n{msg}"));
    }

    let make_k = |name: &str| -> Result<ClKernel, String> {
        let cname = CString::new(name).unwrap();
        let mut ke: ClInt = 0;
        let k = (api.clCreateKernel)(program, cname.as_ptr(), &mut ke);
        if ke != CL_SUCCESS || k.is_null() {
            return Err(format!("clCreateKernel({name}) failed: {ke}"));
        }
        Ok(k)
    };

    let kernels = GpuKernels {
        rmsnorm: make_k("rmsnorm_batch")?,
        gemv_q4: make_k("gemv_tile4_q4")?,
        gemm4_q4: make_k("gemm4_tile4_q4")?,
        gemv_q4_0: make_k("gemv_tile4_q4_0")?,
        gemm4_q4_0: make_k("gemm4_tile4_q4_0")?,
        gemv_q4_1: make_k("gemv_tile4_q4_1")?,
        gemm4_q4_1: make_k("gemm4_tile4_q4_1")?,
        gemv_q5_0: make_k("gemv_tile4_q5_0")?,
        gemm4_q5_0: make_k("gemm4_tile4_q5_0")?,
        gemv_q5k: make_k("gemv_tile4_q5k")?,
        gemm4_q5k: make_k("gemm4_tile4_q5k")?,
        gemv_i2s: make_k("gemv_tile4_i2s")?,
        gemm4_i2s: make_k("gemm4_tile4_i2s")?,
        gemv_q6: make_k("gemv_tile4_q6")?,
        gemm4_q6: make_k("gemm4_tile4_q6")?,
        gemv_q8: make_k("gemv_tile4_q8")?,
        gemm4_q8: make_k("gemm4_tile4_q8")?,
        qk_rope_kv: make_k("qk_norm_rope_kv_store")?,
        gqa_attn: make_k("gqa_attention_f16")?,
        act_mul: make_k("act_mul_batch")?,
        embed_q8: make_k("embed_lookup_q8_0")?,
        embed_q6: make_k("embed_lookup_q6_k")?,
        argmax_q8: make_k("argmax_lm_head_q8_0")?,
        argmax_q6: make_k("argmax_lm_head_q6_k")?,
    };

    Ok((ctx, queue, program, kernels))
}

// ============================================================================
// PORTABLE OPENCL 1.2 GPU KERNELS (NVIDIA / AMD / INTEL — ZERO EXTENSIONS!)
// ============================================================================

const OPENCL_KERNEL_SRC: &str = r#"
__kernel void rmsnorm_batch(
    const __global float* x,
    const __global float* weight,
    __global float* out,
    uint dim,
    float eps,
    uint x_off,
    uint o_off,
    uint in_stride,
    uint out_stride
) {
    uint lid = get_local_id(0);
    uint lsz = get_local_size(0);
    uint bi  = get_global_id(1);
    const __global float* xs = x + x_off + bi * in_stride;
    __global float* os = out + o_off + bi * out_stride;

    __local float smem[256];
    float ss = 0.0f;
    for (uint i = lid; i < dim; i += lsz) {
        float v = xs[i];
        ss = fma(v, v, ss);
    }
    smem[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(smem[0] / (float)dim + eps);
    for (uint i = lid; i < dim; i += lsz) {
        os[i] = xs[i] * inv * weight[i];
    }
    for (uint i = dim + lid; i < out_stride; i += lsz) {
        os[i] = 0.0f;
    }
}

// 128-byte coalesced LDG.U32 + float4 + hardware vload_half + __local LUT + 1-barrier Tile4x256Q4!
// 4 warps/WG (128 threads = 16 rows/WG), 8 lanes/row (lane = r*8 + c4 -> 4 cols/lane).
__kernel void gemv_tile4_q4(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float2 lut_q4[256];
    __local float red[4][4][8];
    lut_q4[lid]        = (float2)((float)(lid & 0x0Fu), (float)(lid >> 4));
    lut_q4[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu), (float)((lid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            float m = vload_half(r, (const __global half*)(t + 8u));
            const __global uint* mnp = (const __global uint*)(t + 48u + r * 8u);
            uint mn0 = mnp[0];
            uint mn1 = mnp[1];
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = d * (float)t[16u + s0 * 4u + r];
                float ds1 = d * (float)t[16u + s1 * 4u + r];
                uint mw = (pair < 2u) ? mn0 : mn1;
                uint ms = (pair & 1u) * 16u;
                float dm0 = m * (float)((mw >> ms) & 0xFFu);
                float dm1 = m * (float)((mw >> (ms + 8u)) & 0xFFu);

                uint q4 = ((const __global uint*)(t + 80u + pair * 128u))[lane];
                float2 q0 = lut_q4[q4 & 0xFFu];
                float2 q1 = lut_q4[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4[q4 >> 24];

                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];

                float p0 = fma(q0.x, x0.x, fma(q1.x, x0.y, fma(q2.x, x0.z, q3.x * x0.w)));
                float p1 = fma(q0.y, x1.x, fma(q1.y, x1.y, fma(q2.y, x1.z, q3.y * x1.w)));
                float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
                float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc = fma(ds0, p0, fma(-dm0, sx0, fma(ds1, p1, fma(-dm1, sx1, acc))));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q4(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint lid    = get_local_id(0);
    uint warp   = lid >> 5;
    uint lane   = lid & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float2 lut_q4[256];
    __local float red[4][4][8][8];
    lut_q4[lid]        = (float2)((float)(lid & 0x0Fu), (float)(lid >> 4));
    lut_q4[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu), (float)((lid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            float m = vload_half(r, (const __global half*)(t + 8u));
            const __global uint* mnp = (const __global uint*)(t + 48u + r * 8u);
            uint mn0 = mnp[0];
            uint mn1 = mnp[1];

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = d * (float)t[16u + s0 * 4u + r];
                float ds1 = d * (float)t[16u + s1 * 4u + r];
                uint mw = (pair < 2u) ? mn0 : mn1;
                uint ms = (pair & 1u) * 16u;
                float dm0 = m * (float)((mw >> ms) & 0xFFu);
                float dm1 = m * (float)((mw >> (ms + 8u)) & 0xFFu);

                uint q4 = ((const __global uint*)(t + 80u + pair * 128u))[lane];
                float2 q0 = lut_q4[q4 & 0xFFu];
                float2 q1 = lut_q4[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4[q4 >> 24];
                float4 w0 = fma((float4)(q0.x, q1.x, q2.x, q3.x), (float4)ds0, (float4)(-dm0));
                float4 w1 = fma((float4)(q0.y, q1.y, q2.y, q3.y), (float4)ds1, (float4)(-dm1));

                uint off0 = b * 256u + s0 * 32u;
                uint off1 = b * 256u + s1 * 32u;
                const __global float* xp = x + b_base * cols;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    const __global float* xt = xp + tk * cols;
                    acc[tk] += dot(w0, ((const __global float4*)(xt + off0))[c4])
                             + dot(w1, ((const __global float4*)(xt + off1))[c4]);
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

// Native Tile4x256Q4_0 (576 B = 4.50 bpw): exact GGUF FP16 scales + (q - 8) LUT.
__kernel void gemv_tile4_q4_0(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float2 lut_q4_0[256];
    __local float red[4][4][8];
    lut_q4_0[lid]        = (float2)((float)(lid & 0x0Fu) - 8.0f, (float)(lid >> 4) - 8.0f);
    lut_q4_0[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu) - 8.0f, (float)((lid + 128u) >> 4) - 8.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));

                uint q4 = ((const __global uint*)(t + 64u + pair * 128u))[lane];
                float2 q0 = lut_q4_0[q4 & 0xFFu];
                float2 q1 = lut_q4_0[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4_0[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4_0[q4 >> 24];

                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];

                float p0 = fma(q0.x, x0.x, fma(q1.x, x0.y, fma(q2.x, x0.z, q3.x * x0.w)));
                float p1 = fma(q0.y, x1.x, fma(q1.y, x1.y, fma(q2.y, x1.z, q3.y * x1.w)));
                acc = fma(ds0, p0, fma(ds1, p1, acc));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q4_0(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint lid    = get_local_id(0);
    uint warp   = lid >> 5;
    uint lane   = lid & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float2 lut_q4_0[256];
    __local float red[4][4][8][8];
    lut_q4_0[lid]        = (float2)((float)(lid & 0x0Fu) - 8.0f, (float)(lid >> 4) - 8.0f);
    lut_q4_0[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu) - 8.0f, (float)((lid + 128u) >> 4) - 8.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));

                uint q4 = ((const __global uint*)(t + 64u + pair * 128u))[lane];
                float2 q0 = lut_q4_0[q4 & 0xFFu];
                float2 q1 = lut_q4_0[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4_0[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4_0[q4 >> 24];
                float4 w0 = (float4)(q0.x, q1.x, q2.x, q3.x) * ds0;
                float4 w1 = (float4)(q0.y, q1.y, q2.y, q3.y) * ds1;

                uint off0 = b * 256u + s0 * 32u;
                uint off1 = b * 256u + s1 * 32u;
                const __global float* xp = x + b_base * cols;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    const __global float* xt = xp + tk * cols;
                    acc[tk] += dot(w0, ((const __global float4*)(xt + off0))[c4])
                             + dot(w1, ((const __global float4*)(xt + off1))[c4]);
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

__kernel void gemv_tile4_q4_1(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float2 lut_q4[256];
    __local float red[4][4][8];
    lut_q4[lid]        = (float2)((float)(lid & 0x0Fu), (float)(lid >> 4));
    lut_q4[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu), (float)((lid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));
                float ms0 = vload_half(r, (const __global half*)(t + 64u + s0 * 8u));
                float ms1 = vload_half(r, (const __global half*)(t + 64u + s1 * 8u));

                uint q4 = ((const __global uint*)(t + 128u + pair * 128u))[lane];
                float2 q0 = lut_q4[q4 & 0xFFu];
                float2 q1 = lut_q4[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4[q4 >> 24];

                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];

                float p0 = fma(q0.x, x0.x, fma(q1.x, x0.y, fma(q2.x, x0.z, q3.x * x0.w)));
                float p1 = fma(q0.y, x1.x, fma(q1.y, x1.y, fma(q2.y, x1.z, q3.y * x1.w)));
                float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
                float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc = fma(ds0, p0, fma(ms0, sx0, fma(ds1, p1, fma(ms1, sx1, acc))));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q4_1(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint lid    = get_local_id(0);
    uint warp   = lid >> 5;
    uint lane   = lid & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float2 lut_q4[256];
    __local float red[4][4][8][8];
    lut_q4[lid]        = (float2)((float)(lid & 0x0Fu), (float)(lid >> 4));
    lut_q4[lid + 128u] = (float2)((float)((lid + 128u) & 0x0Fu), (float)((lid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));
                float ms0 = vload_half(r, (const __global half*)(t + 64u + s0 * 8u));
                float ms1 = vload_half(r, (const __global half*)(t + 64u + s1 * 8u));

                uint q4 = ((const __global uint*)(t + 128u + pair * 128u))[lane];
                float2 q0 = lut_q4[q4 & 0xFFu];
                float2 q1 = lut_q4[(q4 >> 8) & 0xFFu];
                float2 q2 = lut_q4[(q4 >> 16) & 0xFFu];
                float2 q3 = lut_q4[q4 >> 24];
                float4 w0 = (float4)(q0.x, q1.x, q2.x, q3.x) * ds0 + (float4)(ms0);
                float4 w1 = (float4)(q0.y, q1.y, q2.y, q3.y) * ds1 + (float4)(ms1);

                uint off0 = b * 256u + s0 * 32u;
                uint off1 = b * 256u + s1 * 32u;
                const __global float* xp = x + b_base * cols;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    const __global float* xt = xp + tk * cols;
                    acc[tk] += dot(w0, ((const __global float4*)(xt + off0))[c4])
                             + dot(w1, ((const __global float4*)(xt + off1))[c4]);
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

// Native Tile4x256Q5_0 (704 B) and Tile4x256Q5K (720 B) kernels.
__kernel void gemv_tile4_q5_0(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            const __global float* xb = x + b * 256u;
            uint qh4 = ((const __global uint*)(t + 576u))[lane];

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));
                uint q4 = ((const __global uint*)(t + 64u + pair * 128u))[lane];

                float4 w0 = (float4)(
                    (float)((int)(((q4       ) & 0x0Fu) | (((qh4        >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >>  8u) & 0x0Fu) | ((((qh4 >>  8u) >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 16u) & 0x0Fu) | ((((qh4 >> 16u) >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 24u) & 0x0Fu) | ((((qh4 >> 24u) >> s0) & 1u) << 4)) - 16)
                );
                float4 w1 = (float4)(
                    (float)((int)(((q4 >>  4u) & 0x0Fu) | (((qh4        >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 12u) & 0x0Fu) | ((((qh4 >>  8u) >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 20u) & 0x0Fu) | ((((qh4 >> 16u) >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 28u) & 0x0Fu) | ((((qh4 >> 24u) >> s1) & 1u) << 4)) - 16)
                );
                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];
                acc = fma(ds0, dot(w0, x0), fma(ds1, dot(w1, x1), acc));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q5_0(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint lid    = get_local_id(0);
    uint warp   = lid >> 5;
    uint lane   = lid & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float red[4][4][8][8];
    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            uint qh4 = ((const __global uint*)(t + 576u))[lane];
            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = vload_half(r, (const __global half*)(t + s0 * 8u));
                float ds1 = vload_half(r, (const __global half*)(t + s1 * 8u));
                uint q4 = ((const __global uint*)(t + 64u + pair * 128u))[lane];
                float4 w0 = (float4)(
                    (float)((int)(((q4       ) & 0x0Fu) | (((qh4        >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >>  8u) & 0x0Fu) | ((((qh4 >>  8u) >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 16u) & 0x0Fu) | ((((qh4 >> 16u) >> s0) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 24u) & 0x0Fu) | ((((qh4 >> 24u) >> s0) & 1u) << 4)) - 16)
                ) * ds0;
                float4 w1 = (float4)(
                    (float)((int)(((q4 >>  4u) & 0x0Fu) | (((qh4        >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 12u) & 0x0Fu) | ((((qh4 >>  8u) >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 20u) & 0x0Fu) | ((((qh4 >> 16u) >> s1) & 1u) << 4)) - 16),
                    (float)((int)(((q4 >> 28u) & 0x0Fu) | ((((qh4 >> 24u) >> s1) & 1u) << 4)) - 16)
                ) * ds1;
                uint off0 = b * 256u + s0 * 32u;
                uint off1 = b * 256u + s1 * 32u;
                const __global float* xp = x + b_base * cols;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    const __global float* xt = xp + tk * cols;
                    acc[tk] += dot(w0, ((const __global float4*)(xt + off0))[c4])
                             + dot(w1, ((const __global float4*)(xt + off1))[c4]);
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

__kernel void gemv_tile4_q5k(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            float m = vload_half(r, (const __global half*)(t + 8u));
            const __global uint* mnp = (const __global uint*)(t + 48u + r * 8u);
            uint mn0 = mnp[0];
            uint mn1 = mnp[1];
            uint qh4 = ((const __global uint*)(t + 592u))[lane];
            const __global float* xb = x + b * 256u;

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = d * (float)t[16u + s0 * 4u + r];
                float ds1 = d * (float)t[16u + s1 * 4u + r];
                uint mw = (pair < 2u) ? mn0 : mn1;
                uint ms = (pair & 1u) * 16u;
                float dm0 = m * (float)((mw >> ms) & 0xFFu);
                float dm1 = m * (float)((mw >> (ms + 8u)) & 0xFFu);

                uint q4 = ((const __global uint*)(t + 80u + pair * 128u))[lane];
                float4 q0 = (float4)(
                    (float)(((q4       ) & 0x0Fu) | (((qh4        >> s0) & 1u) << 4)),
                    (float)(((q4 >>  8u) & 0x0Fu) | ((((qh4 >>  8u) >> s0) & 1u) << 4)),
                    (float)(((q4 >> 16u) & 0x0Fu) | ((((qh4 >> 16u) >> s0) & 1u) << 4)),
                    (float)(((q4 >> 24u) & 0x0Fu) | ((((qh4 >> 24u) >> s0) & 1u) << 4))
                );
                float4 q1 = (float4)(
                    (float)(((q4 >>  4u) & 0x0Fu) | (((qh4        >> s1) & 1u) << 4)),
                    (float)(((q4 >> 12u) & 0x0Fu) | ((((qh4 >>  8u) >> s1) & 1u) << 4)),
                    (float)(((q4 >> 20u) & 0x0Fu) | ((((qh4 >> 16u) >> s1) & 1u) << 4)),
                    (float)(((q4 >> 28u) & 0x0Fu) | ((((qh4 >> 24u) >> s1) & 1u) << 4))
                );
                float4 x0 = ((const __global float4*)(xb + s0 * 32u))[c4];
                float4 x1 = ((const __global float4*)(xb + s1 * 32u))[c4];
                float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
                float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc = fma(ds0, dot(q0, x0), fma(-dm0, sx0, fma(ds1, dot(q1, x1), fma(-dm1, sx1, acc))));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q5k(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint lid    = get_local_id(0);
    uint warp   = lid >> 5;
    uint lane   = lid & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float red[4][4][8][8];
    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            float m = vload_half(r, (const __global half*)(t + 8u));
            const __global uint* mnp = (const __global uint*)(t + 48u + r * 8u);
            uint mn0 = mnp[0];
            uint mn1 = mnp[1];
            uint qh4 = ((const __global uint*)(t + 592u))[lane];

            for (uint pair = 0; pair < 4u; ++pair) {
                uint s0 = pair * 2u;
                uint s1 = s0 + 1u;
                float ds0 = d * (float)t[16u + s0 * 4u + r];
                float ds1 = d * (float)t[16u + s1 * 4u + r];
                uint mw = (pair < 2u) ? mn0 : mn1;
                uint ms = (pair & 1u) * 16u;
                float dm0 = m * (float)((mw >> ms) & 0xFFu);
                float dm1 = m * (float)((mw >> (ms + 8u)) & 0xFFu);

                uint q4 = ((const __global uint*)(t + 80u + pair * 128u))[lane];
                float4 w0 = fma((float4)(
                    (float)(((q4       ) & 0x0Fu) | (((qh4        >> s0) & 1u) << 4)),
                    (float)(((q4 >>  8u) & 0x0Fu) | ((((qh4 >>  8u) >> s0) & 1u) << 4)),
                    (float)(((q4 >> 16u) & 0x0Fu) | ((((qh4 >> 16u) >> s0) & 1u) << 4)),
                    (float)(((q4 >> 24u) & 0x0Fu) | ((((qh4 >> 24u) >> s0) & 1u) << 4))
                ), (float4)ds0, (float4)(-dm0));
                float4 w1 = fma((float4)(
                    (float)(((q4 >>  4u) & 0x0Fu) | (((qh4        >> s1) & 1u) << 4)),
                    (float)(((q4 >> 12u) & 0x0Fu) | ((((qh4 >>  8u) >> s1) & 1u) << 4)),
                    (float)(((q4 >> 20u) & 0x0Fu) | ((((qh4 >> 16u) >> s1) & 1u) << 4)),
                    (float)(((q4 >> 28u) & 0x0Fu) | ((((qh4 >> 24u) >> s1) & 1u) << 4))
                ), (float4)ds1, (float4)(-dm1));

                uint off0 = b * 256u + s0 * 32u;
                uint off1 = b * 256u + s1 * 32u;
                const __global float* xp = x + b_base * cols;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    const __global float* xt = xp + tk * cols;
                    acc[tk] += dot(w0, ((const __global float4*)(xt + off0))[c4])
                             + dot(w1, ((const __global float4*)(xt + off1))[c4]);
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

// Native Microsoft BitNet b1.58 I2_S (2.0 bpw) — GPU T-MAC 4KB LUT + 128B LDG.U32 + 1-barrier!
__kernel void gemv_tile4_i2s(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    float scale,
    uint add_res
) {
    uint lid  = get_local_id(0);
    uint warp = lid >> 5;
    uint lane = lid & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float4 lut_i2s[256];
    __local float red[4][4][8];
    uint i0 = lid, i1 = lid + 128u;
    lut_i2s[i0] = (float4)((float)((i0 >> 6) & 3u) - 1.0f, (float)((i0 >> 4) & 3u) - 1.0f, (float)((i0 >> 2) & 3u) - 1.0f, (float)(i0 & 3u) - 1.0f);
    lut_i2s[i1] = (float4)((float)((i1 >> 6) & 3u) - 1.0f, (float)((i1 >> 4) & 3u) - 1.0f, (float)((i1 >> 2) & 3u) - 1.0f, (float)(i1 & 3u) - 1.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * 256ul;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * 256ul;
            for (uint half_i = 0; half_i < 2u; ++half_i) {
                const __global float* xh = x + b * 256u + half_i * 128u;
                float4 x0 = ((const __global float4*)(xh +  0u))[c4];
                float4 x1 = ((const __global float4*)(xh + 32u))[c4];
                float4 x2 = ((const __global float4*)(xh + 64u))[c4];
                float4 x3 = ((const __global float4*)(xh + 96u))[c4];

                uint p = ((const __global uint*)(t + half_i * 128u))[lane];
                float4 w0 = lut_i2s[p & 0xFFu];
                float4 w1 = lut_i2s[(p >> 8) & 0xFFu];
                float4 w2 = lut_i2s[(p >> 16) & 0xFFu];
                float4 w3 = lut_i2s[p >> 24];

                acc += dot(w0, (float4)(x0.x, x1.x, x2.x, x3.x))
                     + dot(w1, (float4)(x0.y, x1.y, x2.y, x3.y))
                     + dot(w2, (float4)(x0.z, x1.z, x2.z, x3.z))
                     + dot(w3, (float4)(x0.w, x1.w, x2.w, x3.w));
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = (((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  +  ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]))) * scale;
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_i2s(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    float scale,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint lid    = get_local_id(0);
    uint warp   = lid >> 5;
    uint lane   = lid & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float4 lut_i2s[256];
    __local float red[4][4][8][8];
    uint i0 = lid, i1 = lid + 128u;
    lut_i2s[i0] = (float4)((float)((i0 >> 6) & 3u) - 1.0f, (float)((i0 >> 4) & 3u) - 1.0f, (float)((i0 >> 2) & 3u) - 1.0f, (float)(i0 & 3u) - 1.0f);
    lut_i2s[i1] = (float4)((float)((i1 >> 6) & 3u) - 1.0f, (float)((i1 >> 4) & 3u) - 1.0f, (float)((i1 >> 2) & 3u) - 1.0f, (float)(i1 & 3u) - 1.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * 256ul;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * 256ul;
            for (uint half_i = 0; half_i < 2u; ++half_i) {
                uint p = ((const __global uint*)(t + half_i * 128u))[lane];
                float4 w0 = lut_i2s[p & 0xFFu];
                float4 w1 = lut_i2s[(p >> 8) & 0xFFu];
                float4 w2 = lut_i2s[(p >> 16) & 0xFFu];
                float4 w3 = lut_i2s[p >> 24];

                uint base_c = b * 256u + half_i * 128u;
                const __global float* xp = x + b_base * cols + base_c;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    const __global float* xt = xp + tk * cols;
                    float4 x0 = ((const __global float4*)(xt +  0u))[c4];
                    float4 x1 = ((const __global float4*)(xt + 32u))[c4];
                    float4 x2 = ((const __global float4*)(xt + 64u))[c4];
                    float4 x3 = ((const __global float4*)(xt + 96u))[c4];
                    acc[tk] += dot(w0, (float4)(x0.x, x1.x, x2.x, x3.x))
                             + dot(w1, (float4)(x0.y, x1.y, x2.y, x3.y))
                             + dot(w2, (float4)(x0.z, x1.z, x2.z, x3.z))
                             + dot(w3, (float4)(x0.w, x1.w, x2.w, x3.w));
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = (((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  +  ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]))) * scale;
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

// Native Tile4x256Q6 & Tile4x256Q8 — 128B coalesced LDG.U32 + 1-barrier reduction.
__kernel void gemv_tile4_q6(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint warp = get_local_id(0) >> 5;
    uint lane = get_local_id(0) & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint hsub = c4 >> 2;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;

    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            const __global char* sc = (const __global char*)(t + 8u);
            const __global float* xb = x + b * 256u;

            for (uint grp = 0; grp < 2u; ++grp) {
                uint qh4 = ((const __global uint*)(t + 584u + grp * 128u))[lane];
                for (uint p_in = 0; p_in < 2u; ++p_in) {
                    uint pair = grp * 2u + p_in;
                    uint ql4 = ((const __global uint*)(t + 72u + pair * 128u))[lane];
                    for (uint hl = 0; hl < 2u; ++hl) {
                        uint c = pair * 2u + hl;
                        uint sh_lo = hl * 4u;
                        uint sh_hi = (p_in * 2u + hl) * 2u;
                        float sd = d * (float)sc[(c * 2u + hsub) * 4u + r];
                        float4 qf = (float4)(
                            (float)((int)(((ql4        >> sh_lo) & 0x0Fu) | (((qh4        >> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 8) >> sh_lo) & 0x0Fu) | ((((qh4 >> 8) >> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 16)>> sh_lo) & 0x0Fu) | ((((qh4 >> 16)>> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 24)>> sh_lo) & 0x0Fu) | ((((qh4 >> 24)>> sh_hi) & 3u) << 4)) - 32)
                        );
                        float4 xv = ((const __global float4*)(xb + c * 32u))[c4];
                        acc = fma(sd, dot(qf, xv), acc);
                    }
                }
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q6(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint warp   = get_local_id(0) >> 5;
    uint lane   = get_local_id(0) & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint hsub   = c4 >> 2;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float red[4][4][8][8];
    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            const __global char* sc = (const __global char*)(t + 8u);

            for (uint grp = 0; grp < 2u; ++grp) {
                uint qh4 = ((const __global uint*)(t + 584u + grp * 128u))[lane];
                for (uint p_in = 0; p_in < 2u; ++p_in) {
                    uint pair = grp * 2u + p_in;
                    uint ql4 = ((const __global uint*)(t + 72u + pair * 128u))[lane];
                    for (uint hl = 0; hl < 2u; ++hl) {
                        uint c = pair * 2u + hl;
                        uint sh_lo = hl * 4u;
                        uint sh_hi = (p_in * 2u + hl) * 2u;
                        float sd = d * (float)sc[(c * 2u + hsub) * 4u + r];
                        float4 wv = sd * (float4)(
                            (float)((int)(((ql4        >> sh_lo) & 0x0Fu) | (((qh4        >> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 8) >> sh_lo) & 0x0Fu) | ((((qh4 >> 8) >> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 16)>> sh_lo) & 0x0Fu) | ((((qh4 >> 16)>> sh_hi) & 3u) << 4)) - 32),
                            (float)((int)((((ql4 >> 24)>> sh_lo) & 0x0Fu) | ((((qh4 >> 24)>> sh_hi) & 3u) << 4)) - 32)
                        );
                        uint off = b * 256u + c * 32u;
                        const __global float* xp = x + b_base * cols + off;
                        for (uint tk = 0; tk < n_tok; ++tk) {
                            acc[tk] += dot(wv, ((const __global float4*)(xp + tk * cols))[c4]);
                        }
                    }
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

__kernel void gemv_tile4_q8(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint add_res
) {
    uint warp = get_local_id(0) >> 5;
    uint lane = get_local_id(0) & 31u;
    uint r    = lane >> 3;
    uint c4   = lane & 7u;
    uint hsub = c4 >> 2;
    uint rg   = get_group_id(0) * 4u + warp;
    uint row  = rg * 4u + r;

    __local float red[4][4][8];
    float acc = 0.0f;

    if (row < rows) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            const __global char* sc = (const __global char*)(t + 8u);
            const __global float* xb = x + b * 256u;

            for (uint c = 0; c < 8u; ++c) {
                uint q4 = ((const __global uint*)(t + 72u + c * 128u))[lane];
                float sd = d * (float)sc[(c * 2u + hsub) * 4u + r];
                float4 qf = (float4)((float)(char)(q4 & 0xFFu), (float)(char)((q4 >> 8) & 0xFFu), (float)(char)((q4 >> 16) & 0xFFu), (float)(char)(q4 >> 24));
                float4 xv = ((const __global float4*)(xb + c * 32u))[c4];
                acc = fma(sd, dot(qf, xv), acc);
            }
        }
    }
    red[warp][r][c4] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0u && row < rows) {
        float val = ((red[warp][r][0] + red[warp][r][1]) + (red[warp][r][2] + red[warp][r][3]))
                  + ((red[warp][r][4] + red[warp][r][5]) + (red[warp][r][6] + red[warp][r][7]));
        if (add_res != 0u) out[row] += val;
        else out[row] = val;
    }
}

__kernel void gemm4_tile4_q8(
    const __global uchar* tiles,
    const __global float* x,
    __global float* out,
    uint bpr,
    uint rows,
    uint tile_stride,
    uint b_cnt,
    uint add_res,
    uint out_stride
) {
    uint warp   = get_local_id(0) >> 5;
    uint lane   = get_local_id(0) & 31u;
    uint r      = lane >> 3;
    uint c4     = lane & 7u;
    uint hsub   = c4 >> 2;
    uint rg     = get_group_id(0) * 4u + warp;
    uint row    = rg * 4u + r;
    uint b_base = get_global_id(1) * 8u;
    uint cols   = bpr * 256u;
    uint n_tok  = (b_base + 8u <= b_cnt) ? 8u : (b_cnt - b_base);

    __local float red[4][4][8][8];
    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    if (row < rows && b_base < b_cnt) {
        const __global uchar* row_base = tiles + (ulong)(rg * bpr) * (ulong)tile_stride;
        for (uint b = 0; b < bpr; ++b) {
            const __global uchar* t = row_base + (ulong)b * (ulong)tile_stride;
            float d = vload_half(r, (const __global half*)t);
            const __global char* sc = (const __global char*)(t + 8u);

            for (uint c = 0; c < 8u; ++c) {
                uint q4 = ((const __global uint*)(t + 72u + c * 128u))[lane];
                float sd = d * (float)sc[(c * 2u + hsub) * 4u + r];
                float4 wv = sd * (float4)((float)(char)(q4 & 0xFFu), (float)(char)((q4 >> 8) & 0xFFu), (float)(char)((q4 >> 16) & 0xFFu), (float)(char)(q4 >> 24));
                uint off = b * 256u + c * 32u;
                const __global float* xp = x + b_base * cols + off;
                for (uint tk = 0; tk < n_tok; ++tk) {
                    acc[tk] += dot(wv, ((const __global float4*)(xp + tk * cols))[c4]);
                }
            }
        }
    }
    for (uint tk = 0; tk < 8u; ++tk) red[warp][r][tk][c4] = acc[tk];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 < n_tok && row < rows) {
        float val = ((red[warp][r][c4][0] + red[warp][r][c4][1]) + (red[warp][r][c4][2] + red[warp][r][c4][3]))
                  + ((red[warp][r][c4][4] + red[warp][r][c4][5]) + (red[warp][r][c4][6] + red[warp][r][c4][7]));
        uint oidx = (b_base + c4) * out_stride + row;
        if (add_res != 0u) out[oidx] += val;
        else out[oidx] = val;
    }
}

__kernel void qk_norm_rope_kv_store(
    __global float* q,
    __global float* k,
    const __global float* v,
    const __global float* q_norm,
    const __global float* k_norm,
    const __global float* q_bias,
    const __global float* k_bias,
    const __global float* v_bias,
    const __global float* rope_cos,
    const __global float* rope_sin,
    __global half* kv_k,
    __global half* kv_v,
    uint num_heads,
    uint num_kv_heads,
    uint hd,
    uint start_pos,
    uint b_cnt,
    float eps,
    uint has_q_norm,
    uint has_k_norm,
    uint has_q_bias,
    uint has_k_bias,
    uint has_v_bias,
    uint is_norm_rope
) {
    uint h_task = get_group_id(0);
    uint bi     = get_global_id(1);
    uint tid    = get_local_id(0);
    if (bi >= b_cnt || tid >= hd) return;

    __local float hbuf[256];
    __local float smem[256];

    uint pos = start_pos + bi;
    uint half_hd = hd >> 1;
    const __global float* cos_p = rope_cos + pos * half_hd;
    const __global float* sin_p = rope_sin + pos * half_hd;

    if (h_task < num_heads) {
        uint off = bi * (num_heads * hd) + h_task * hd;
        float val = q[off + tid];
        if (has_q_bias != 0u) val += q_bias[h_task * hd + tid];
        hbuf[tid] = val;
        if (has_q_norm != 0u) {
            smem[tid] = val * val;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = hd >> 1; s > 0u; s >>= 1) {
                if (tid < s) smem[tid] += smem[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float inv = rsqrt(smem[0] / (float)hd + eps);
            hbuf[tid] = val * inv * q_norm[tid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < half_hd) {
            float c = cos_p[tid], s = sin_p[tid];
            if (is_norm_rope != 0u) {
                float x0 = hbuf[2u * tid], x1 = hbuf[2u * tid + 1u];
                q[off + 2u * tid]      = x0 * c - x1 * s;
                q[off + 2u * tid + 1u] = x0 * s + x1 * c;
            } else {
                float x0 = hbuf[tid], x1 = hbuf[tid + half_hd];
                q[off + tid]           = x0 * c - x1 * s;
                q[off + tid + half_hd] = x0 * s + x1 * c;
            }
        }
    } else {
        uint hkv = h_task - num_heads;
        uint kv_dim = num_kv_heads * hd;
        uint src_off = bi * kv_dim + hkv * hd;
        uint dst_off = pos * kv_dim + hkv * hd;

        float v_val = v[src_off + tid];
        if (has_v_bias != 0u) v_val += v_bias[hkv * hd + tid];
        vstore_half(v_val, dst_off + tid, kv_v);

        float val = k[src_off + tid];
        if (has_k_bias != 0u) val += k_bias[hkv * hd + tid];
        hbuf[tid] = val;
        if (has_k_norm != 0u) {
            smem[tid] = val * val;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = hd >> 1; s > 0u; s >>= 1) {
                if (tid < s) smem[tid] += smem[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float inv = rsqrt(smem[0] / (float)hd + eps);
            hbuf[tid] = val * inv * k_norm[tid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < half_hd) {
            float c = cos_p[tid], s = sin_p[tid];
            if (is_norm_rope != 0u) {
                float x0 = hbuf[2u * tid], x1 = hbuf[2u * tid + 1u];
                vstore_half(x0 * c - x1 * s, dst_off + 2u * tid,      kv_k);
                vstore_half(x0 * s + x1 * c, dst_off + 2u * tid + 1u, kv_k);
            } else {
                float x0 = hbuf[tid], x1 = hbuf[tid + half_hd];
                vstore_half(x0 * c - x1 * s, dst_off + tid,           kv_k);
                vstore_half(x0 * s + x1 * c, dst_off + tid + half_hd, kv_k);
            }
        }
    }
}

__kernel void gqa_attention_f16(
    const __global float* q,
    const __global half* kv_k,
    const __global half* kv_v,
    __global float* out,
    uint num_heads,
    uint kv_dim,
    uint hd,
    uint gqa_mul,
    uint start_pos,
    float inv_sqrt_hd,
    uint out_stride
) {
    uint hq  = get_group_id(0);
    uint bi  = get_global_id(1);
    uint tid = get_local_id(0);
    if (tid >= hd) return;

    uint hkv = hq / gqa_mul;
    uint seq_len = start_pos + bi + 1u;
    uint q_dim = num_heads * hd;
    uint q_off = bi * q_dim + hq * hd;

    float q_val = q[q_off + tid];
    float o_val = 0.0f;
    float max_score = -3.402823466e+38f;
    float sum_exp = 0.0f;

    __local float smem[256];
    uint kv_head_off = hkv * hd;

    for (uint t = 0; t < seq_len; ++t) {
        uint kv_off = t * kv_dim + kv_head_off;
        float k_val = vload_half(kv_off + tid, kv_k);
        smem[tid] = q_val * k_val;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = hd >> 1; s > 0u; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float score = smem[0] * inv_sqrt_hd;
        barrier(CLK_LOCAL_MEM_FENCE);
        float v_val = vload_half(kv_off + tid, kv_v);
        if (t == 0u) {
            max_score = score;
            sum_exp = 1.0f;
            o_val = v_val;
        } else if (score > max_score) {
            float rescale = exp(max_score - score);
            o_val = fma(o_val, rescale, v_val);
            sum_exp = fma(sum_exp, rescale, 1.0f);
            max_score = score;
        } else {
            float w = exp(score - max_score);
            sum_exp += w;
            o_val = fma(w, v_val, o_val);
        }
    }
    out[bi * out_stride + hq * hd + tid] = o_val / sum_exp;
    if (hq == 0u) {
        for (uint z = q_dim + tid; z < out_stride; z += hd) {
            out[bi * out_stride + z] = 0.0f;
        }
    }
}

__kernel void act_mul_batch(
    __global float* gate_io,
    const __global float* up,
    uint m,
    uint m_pad,
    uint total_n,
    uint is_relu2
) {
    uint i = get_global_id(0);
    if (i >= total_n) return;
    if ((i % m_pad) >= m) {
        gate_io[i] = 0.0f;
        return;
    }
    float g = gate_io[i];
    float a;
    if (is_relu2 != 0u) {
        float r = fmax(g, 0.0f);
        a = r * r;
    } else {
        a = g / (1.0f + exp(-g));
    }
    gate_io[i] = a * up[i];
}

__kernel void embed_lookup_q8_0(
    const __global uchar* rows,
    const __global uint* tok_ids,
    __global float* out,
    uint d,
    uint row_bytes,
    uint b_cnt
) {
    uint idx = get_global_id(0);
    if (idx >= b_cnt * d) return;
    uint bi = idx / d;
    uint col = idx - bi * d;
    uint tok = tok_ids[bi];
    uint blk = col >> 5;
    uint j   = col & 31u;
    const __global uchar* bp = rows + (ulong)tok * (ulong)row_bytes + blk * 34u;
    float scale = vload_half(0, (const __global half*)bp);
    char q = (char)bp[2u + j];
    out[idx] = scale * (float)q;
}

__kernel void embed_lookup_q6_k(
    const __global uchar* rows,
    const __global uint* tok_ids,
    __global float* out,
    uint d,
    uint row_bytes,
    uint b_cnt
) {
    uint idx = get_global_id(0);
    if (idx >= b_cnt * d) return;
    uint bi = idx / d;
    uint col = idx - bi * d;
    uint tok = tok_ids[bi];
    uint blk = col >> 8;
    uint e   = col & 255u;
    const __global uchar* bp = rows + (ulong)tok * (ulong)row_bytes + blk * 210u;
    uint half_i = e >> 7;
    uint rem    = e & 127u;
    uint k      = rem >> 5;
    uint l      = rem & 31u;
    uint ql_idx = half_i * 64u + ((k & 1u) * 32u) + l;
    uchar lo = (k < 2u) ? (bp[ql_idx] & 0x0Fu) : (bp[ql_idx] >> 4);
    uchar hi = (bp[128u + half_i * 32u + l] >> (2u * k)) & 0x03u;
    int q = (int)(lo | (hi << 4)) - 32;
    char sc = (char)bp[192u + (e >> 4)];
    float scale = vload_half(0, (const __global half*)(bp + 208u));
    out[idx] = scale * (float)sc * (float)q;
}

// High-bandwidth exact full-vocab GPU argmax (16 rows/WG, 8 lanes/row, dynamic __local x_smem + LUT!)
__kernel void argmax_lm_head_q8_0(
    const __global uchar* rows,
    const __global float* x,
    __global uint* partial_ids,
    __global float* partial_vals,
    uint vocab_size,
    uint d,
    uint row_bytes,
    __local float* x_smem
) {
    uint lid = get_local_id(0);
    uint sub = lid >> 3;
    uint l8  = lid & 7u;
    uint gid = get_group_id(0);
    uint n_groups = get_num_groups(0);
    uint n_blocks = d >> 5;

    __local float lut_i8[256];
    __local float red[16][8];
    __local float best_v_smem[16];
    __local uint  best_i_smem[16];

    lut_i8[lid]        = (float)(char)lid;
    lut_i8[lid + 128u] = (float)(char)(lid + 128u);
    if (d <= 4096u) {
        for (uint i = lid; i < d; i += 128u) x_smem[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float best_val = -3.402823466e+38f;
    uint  best_id  = 0u;

    uint stride_rows = n_groups * 16u;
    uint start_row = gid * 16u + sub;
    uint n_iters = (vocab_size + stride_rows - 1u) / stride_rows;
    for (uint it = 0u; it < n_iters; ++it) {
        uint v = it * stride_rows + start_row;
        float acc = 0.0f;
        if (v < vocab_size) {
            const __global uchar* rp = rows + (ulong)v * (ulong)row_bytes;
            for (uint blk = 0; blk < n_blocks; ++blk) {
                const __global uchar* bp = rp + blk * 34u;
                float scale = vload_half(0, (const __global half*)bp);
                const __global ushort* qp16 = (const __global ushort*)(bp + 2u + l8 * 4u);
                ushort w01 = qp16[0];
                ushort w23 = qp16[1];
                float4 qf = (float4)(lut_i8[w01 & 0xFFu], lut_i8[w01 >> 8], lut_i8[w23 & 0xFFu], lut_i8[w23 >> 8]);
                uint xb = blk * 32u + l8 * 4u;
                float4 xv = (d <= 4096u)
                    ? (float4)(x_smem[xb], x_smem[xb + 1u], x_smem[xb + 2u], x_smem[xb + 3u])
                    : ((const __global float4*)(x + blk * 32u))[l8];
                acc = fma(scale, dot(qf, xv), acc);
            }
        }
        red[sub][l8] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l8 == 0u && v < vocab_size) {
            float dot_v = ((red[sub][0] + red[sub][1]) + (red[sub][2] + red[sub][3]))
                        + ((red[sub][4] + red[sub][5]) + (red[sub][6] + red[sub][7]));
            if (dot_v > best_val) {
                best_val = dot_v;
                best_id = v;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l8 == 0u) {
        best_v_smem[sub] = best_val;
        best_i_smem[sub] = best_id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float bv = best_v_smem[0];
        uint  bi = best_i_smem[0];
        for (uint k = 1u; k < 16u; ++k) {
            if (best_v_smem[k] > bv) {
                bv = best_v_smem[k];
                bi = best_i_smem[k];
            }
        }
        partial_vals[gid] = bv;
        partial_ids[gid]  = bi;
    }
}

__kernel void argmax_lm_head_q6_k(
    const __global uchar* rows,
    const __global float* x,
    __global uint* partial_ids,
    __global float* partial_vals,
    uint vocab_size,
    uint d,
    uint row_bytes,
    __local float* x_smem
) {
    uint lid = get_local_id(0);
    uint sub = lid >> 3;
    uint l8  = lid & 7u;
    uint hsub = l8 >> 2;
    uint gid = get_group_id(0);
    uint n_groups = get_num_groups(0);
    uint n_blocks = d >> 8;

    __local float lut_q6[64];
    __local float red[16][8];
    __local float best_v_smem[16];
    __local uint  best_i_smem[16];

    if (lid < 64u) lut_q6[lid] = (float)((int)lid - 32);
    if (d <= 4096u) {
        for (uint i = lid; i < d; i += 128u) x_smem[i] = x[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float best_val = -3.402823466e+38f;
    uint  best_id  = 0u;

    uint stride_rows = n_groups * 16u;
    uint start_row = gid * 16u + sub;
    uint n_iters = (vocab_size + stride_rows - 1u) / stride_rows;
    for (uint it = 0u; it < n_iters; ++it) {
        uint v = it * stride_rows + start_row;
        float acc = 0.0f;
        if (v < vocab_size) {
            const __global uchar* rp = rows + (ulong)v * (ulong)row_bytes;
            for (uint blk = 0; blk < n_blocks; ++blk) {
                const __global uchar* bp = rp + blk * 210u;
                float scale = vload_half(0, (const __global half*)(bp + 208u));
                const __global char* sc = (const __global char*)(bp + 192u);
                uint xbase_blk = blk * 256u;

                for (uint half_i = 0; half_i < 2u; ++half_i) {
                    const __global ushort* ql0p = (const __global ushort*)(bp + half_i * 64u + l8 * 4u);
                    const __global ushort* ql1p = (const __global ushort*)(bp + half_i * 64u + 32u + l8 * 4u);
                    const __global ushort* qhp  = (const __global ushort*)(bp + 128u + half_i * 32u + l8 * 4u);
                    uint ql0 = (uint)ql0p[0] | ((uint)ql0p[1] << 16);
                    uint ql1 = (uint)ql1p[0] | ((uint)ql1p[1] << 16);
                    uint qh  = (uint)qhp[0]  | ((uint)qhp[1]  << 16);

                    uint c0 = half_i * 4u;
                    float s0 = scale * (float)sc[(c0 + 0u) * 2u + hsub];
                    float s1 = scale * (float)sc[(c0 + 1u) * 2u + hsub];
                    float s2 = scale * (float)sc[(c0 + 2u) * 2u + hsub];
                    float s3 = scale * (float)sc[(c0 + 3u) * 2u + hsub];

                    float4 q0 = (float4)(
                        lut_q6[( ql0        & 0x0Fu) | (( qh        & 3u) << 4)],
                        lut_q6[((ql0 >>  8) & 0x0Fu) | (((qh >>  8) & 3u) << 4)],
                        lut_q6[((ql0 >> 16) & 0x0Fu) | (((qh >> 16) & 3u) << 4)],
                        lut_q6[((ql0 >> 24) & 0x0Fu) | (((qh >> 24) & 3u) << 4)]);
                    float4 q1 = (float4)(
                        lut_q6[( ql1        & 0x0Fu) | (((qh >>  2) & 3u) << 4)],
                        lut_q6[((ql1 >>  8) & 0x0Fu) | (((qh >> 10) & 3u) << 4)],
                        lut_q6[((ql1 >> 16) & 0x0Fu) | (((qh >> 18) & 3u) << 4)],
                        lut_q6[((ql1 >> 24) & 0x0Fu) | (((qh >> 26) & 3u) << 4)]);
                    float4 q2 = (float4)(
                        lut_q6[((ql0 >>  4) & 0x0Fu) | (((qh >>  4) & 3u) << 4)],
                        lut_q6[((ql0 >> 12) & 0x0Fu) | (((qh >> 12) & 3u) << 4)],
                        lut_q6[((ql0 >> 20) & 0x0Fu) | (((qh >> 20) & 3u) << 4)],
                        lut_q6[((ql0 >> 28) & 0x0Fu) | (((qh >> 28) & 3u) << 4)]);
                    float4 q3 = (float4)(
                        lut_q6[((ql1 >>  4) & 0x0Fu) | (((qh >>  6) & 3u) << 4)],
                        lut_q6[((ql1 >> 12) & 0x0Fu) | (((qh >> 14) & 3u) << 4)],
                        lut_q6[((ql1 >> 20) & 0x0Fu) | (((qh >> 22) & 3u) << 4)],
                        lut_q6[((ql1 >> 28) & 0x0Fu) | (((qh >> 30) & 3u) << 4)]);

                    uint x0i = xbase_blk + (c0 + 0u) * 32u + l8 * 4u;
                    uint x1i = xbase_blk + (c0 + 1u) * 32u + l8 * 4u;
                    uint x2i = xbase_blk + (c0 + 2u) * 32u + l8 * 4u;
                    uint x3i = xbase_blk + (c0 + 3u) * 32u + l8 * 4u;
                    float4 xv0, xv1, xv2, xv3;
                    if (d <= 4096u) {
                        xv0 = (float4)(x_smem[x0i], x_smem[x0i+1u], x_smem[x0i+2u], x_smem[x0i+3u]);
                        xv1 = (float4)(x_smem[x1i], x_smem[x1i+1u], x_smem[x1i+2u], x_smem[x1i+3u]);
                        xv2 = (float4)(x_smem[x2i], x_smem[x2i+1u], x_smem[x2i+2u], x_smem[x2i+3u]);
                        xv3 = (float4)(x_smem[x3i], x_smem[x3i+1u], x_smem[x3i+2u], x_smem[x3i+3u]);
                    } else {
                        xv0 = ((const __global float4*)(x + xbase_blk + (c0 + 0u) * 32u))[l8];
                        xv1 = ((const __global float4*)(x + xbase_blk + (c0 + 1u) * 32u))[l8];
                        xv2 = ((const __global float4*)(x + xbase_blk + (c0 + 2u) * 32u))[l8];
                        xv3 = ((const __global float4*)(x + xbase_blk + (c0 + 3u) * 32u))[l8];
                    }
                    acc = fma(s0, dot(q0, xv0), fma(s1, dot(q1, xv1), fma(s2, dot(q2, xv2), fma(s3, dot(q3, xv3), acc))));
                }
            }
        }
        red[sub][l8] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l8 == 0u && v < vocab_size) {
            float dot_v = ((red[sub][0] + red[sub][1]) + (red[sub][2] + red[sub][3]))
                        + ((red[sub][4] + red[sub][5]) + (red[sub][6] + red[sub][7]));
            if (dot_v > best_val) {
                best_val = dot_v;
                best_id = v;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l8 == 0u) {
        best_v_smem[sub] = best_val;
        best_i_smem[sub] = best_id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float bv = best_v_smem[0];
        uint  bi = best_i_smem[0];
        for (uint k = 1u; k < 16u; ++k) {
            if (best_v_smem[k] > bv) {
                bv = best_v_smem[k];
                bi = best_i_smem[k];
            }
        }
        partial_vals[gid] = bv;
        partial_ids[gid]  = bi;
    }
}
"#;
