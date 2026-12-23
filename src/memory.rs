//! 64-byte Cache-Line-Aligned Memory Allocator & Double-Buffered Mini-Chunk RAM Ring Arena.
//!
//! Solves two fundamental CPU LLM memory bottlenecks:
//! 1. Eliminates split cache-line loads by aligning all SIMD tiles and activation buffers to 64B.
//! 2. Breaks physical RAM barriers (`MiniChunkRing`): partitions memory into fixed-size mini-chunks
//!    and overlaps sequential disk/NVMe reads in Slot B with multi-core AVX2 compute in Slot A,
//!    preventing Belady cyclic OS `mmap` page-fault thrashing when `W_model > Available RAM`.

use std::alloc::{self, Layout};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const CACHE_LINE: usize = 64;

/// Physical memory currently available to new allocations, in bytes (`GlobalMemoryStatusEx`
/// on Windows, `MemAvailable` on Linux). Returns `0` when unknown (e.g. macOS).
pub fn available_ram_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        }
        // SAFETY: the struct is plain data sized as the API expects; `length` is set first.
        unsafe {
            let mut st: MemoryStatusEx = std::mem::zeroed();
            st.length = std::mem::size_of::<MemoryStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut st) != 0 {
                return st.avail_phys;
            }
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/meminfo") {
            for line in info.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
                    return kb * 1024;
                }
            }
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

/// Returns the current process resident memory (RSS / WorkingSetSize) in bytes using zero
/// external crates (`K32GetProcessMemoryInfo` on Windows, `/proc/self/status` `VmRSS` on Linux,
/// `task_info(MACH_TASK_BASIC_INFO)` on macOS). Returns `0` if unavailable on the current OS.
pub fn process_rss_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        unsafe {
            let mut counters: ProcessMemoryCounters = std::mem::zeroed();
            counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
            let ok = K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb);
            if ok != 0 {
                return counters.working_set_size as u64;
            }
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct TimeValue {
            seconds: i32,
            microseconds: i32,
        }
        #[repr(C)]
        struct MachTaskBasicInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            user_time: TimeValue,
            system_time: TimeValue,
            policy: i32,
            suspend_count: i32,
        }
        const KERN_SUCCESS: i32 = 0;
        const MACH_TASK_BASIC_INFO: u32 = 20;
        #[link(name = "System")]
        extern "C" {
            #[link_name = "mach_task_self_"]
            static MACH_TASK_SELF: u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut core::ffi::c_void,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        unsafe {
            let mut info: MachTaskBasicInfo = std::mem::zeroed();
            let mut count =
                (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
            let kr = task_info(
                MACH_TASK_SELF,
                MACH_TASK_BASIC_INFO,
                &mut info as *mut MachTaskBasicInfo as *mut core::ffi::c_void,
                &mut count,
            );
            if kr == KERN_SUCCESS {
                return info.resident_size;
            }
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

/// Makes freed buffers of 256 KiB or more go straight back to the OS. glibc otherwise raises its
/// mmap threshold after the first large free and keeps later frees in its heaps, so a cache that
/// keeps replacing megabyte-sized buffers (streamed MoE experts) grows past its budget. Windows
/// and macOS already return such blocks to the OS.
pub fn return_large_frees_to_os() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_MMAP_THRESHOLD: i32 = -3;
        // SAFETY: plain glibc call with a valid parameter; setting it once is thread-safe enough
        // at load time (before worker threads allocate expert buffers).
        unsafe {
            mallopt(M_MMAP_THRESHOLD, 256 * 1024);
        }
    }
}

/// Gives freed memory back to the OS now. glibc keeps much of a closed model in its heaps otherwise
/// (9 GB seen after switching between 30B, 14B and 4B models), and the next one finds less RAM free.
pub fn return_freed_to_os() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: plain glibc call, thread-safe, touches only memory that is already free.
        unsafe {
            malloc_trim(0);
        }
    }
}

/// Transparent huge page size on x86-64 and most arm64 Linux systems.
const HUGE_PAGE: usize = 2 << 20;

/// Asks Linux to back a buffer with 2 MiB pages: weights are read front to back for every token,
/// and with 4 KiB pages the hardware prefetcher stops and the TLB misses at each page end. No
/// effect on contents or RAM use; ignored where the kernel has it switched off.
/// `BEEBIT_HUGE_PAGES=0` turns it off.
fn advise_huge_pages(_ptr: *mut u8, _len: usize) {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var("BEEBIT_HUGE_PAGES").map_or(true, |v| v != "0")) {
            // SAFETY: advice on whole pages inside a live allocation; it cannot change contents.
            unsafe {
                madvise(_ptr as *mut core::ffi::c_void, _len & !(HUGE_PAGE - 1), MADV_HUGEPAGE);
            }
        }
    }
}

/// Contiguous byte buffer guaranteed to be aligned to a 64-byte cache-line boundary.
pub struct AlignedBytes {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedBytes {}
unsafe impl Sync for AlignedBytes {}

impl AlignedBytes {
    pub fn zeroed(len: usize) -> Self {
        let cap = ((len.max(CACHE_LINE)) + CACHE_LINE - 1) & !(CACHE_LINE - 1);
        let layout = Self::layout(cap);
        // SAFETY: `layout` has a nonzero size; every byte is zeroed before use.
        let raw = unsafe {
            if layout.align() > CACHE_LINE {
                let p = alloc::alloc(layout);
                if !p.is_null() {
                    // Before the first write: the pages are chosen when they are touched.
                    advise_huge_pages(p, cap);
                    std::ptr::write_bytes(p, 0, cap);
                }
                p
            } else {
                alloc::alloc_zeroed(layout)
            }
        };
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        Self { ptr, len, cap }
    }

    /// Buffers of a huge page or more start on a huge-page boundary (Linux).
    fn layout(cap: usize) -> Layout {
        let align = if cfg!(target_os = "linux") && cap >= HUGE_PAGE { HUGE_PAGE } else { CACHE_LINE };
        Layout::from_size_align(cap, align).expect("invalid aligned layout")
    }

    pub fn from_slice(src: &[u8]) -> Self {
        let mut buf = Self::zeroed(src.len());
        buf.as_mut_slice().copy_from_slice(src);
        buf
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Deref for AlignedBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for AlignedBytes {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Clone for AlignedBytes {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.cap > 0 {
            // SAFETY: allocated in `zeroed` with this same layout.
            unsafe { alloc::dealloc(self.ptr.as_ptr(), Self::layout(self.cap)) };
        }
    }
}

/// Typed 64-byte-aligned slice for `Copy` primitives (`f32`, `i8`, `u16`, etc.).
pub struct AlignedVec<T: Copy> {
    bytes: AlignedBytes,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Copy> AlignedVec<T> {
    pub fn zeroed(len: usize) -> Self {
        let byte_len = len * std::mem::size_of::<T>();
        Self {
            bytes: AlignedBytes::zeroed(byte_len),
            len,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.bytes.as_ptr() as *const T, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.bytes.as_mut_ptr() as *mut T, self.len) }
    }
}

impl<T: Copy> Deref for AlignedVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for AlignedVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

/// Metadata for one serialized layer mini-chunk stored in the BeeBit streaming pack file.
#[derive(Debug, Clone, Copy)]
pub struct ChunkDescriptor {
    pub chunk_id: usize,
    pub file_offset: u64,
    pub byte_len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlotState {
    Empty,
    Loading(usize),
    Ready(usize),
    InUse(usize),
}

struct RingShared {
    states: [SlotState; 2],
    next_request: Option<(usize, usize)>, // (slot_idx, chunk_id)
    shutdown: bool,
    io_error: Option<String>,
}

/// Double-Buffered Mini-Chunk RAM Ring Streamer.
/// Keeps ONLY `2 * max_chunk_bytes` of layer weight RAM allocated at any instant,
/// overlapping async sequential prefetch of chunk `c + 1` with CPU execution on chunk `c`.
pub struct MiniChunkRing {
    slots: [UnsafeSlot; 2],
    descriptors: Vec<ChunkDescriptor>,
    shared: Arc<(Mutex<RingShared>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
    pub max_chunk_bytes: usize,
    pub total_streamed_bytes_per_pass: usize,
}

struct UnsafeSlot {
    buf: std::cell::UnsafeCell<AlignedBytes>,
}

unsafe impl Send for UnsafeSlot {}
unsafe impl Sync for UnsafeSlot {}

impl MiniChunkRing {
    pub fn new<P: AsRef<Path>>(
        pack_path: P,
        descriptors: Vec<ChunkDescriptor>,
    ) -> io::Result<Arc<Self>> {
        let max_chunk_bytes = descriptors
            .iter()
            .map(|d| d.byte_len)
            .max()
            .unwrap_or(CACHE_LINE);
        let total_streamed_bytes_per_pass = descriptors.iter().map(|d| d.byte_len).sum();
        let path_buf: PathBuf = pack_path.as_ref().to_path_buf();

        let slots = [
            UnsafeSlot {
                buf: std::cell::UnsafeCell::new(AlignedBytes::zeroed(max_chunk_bytes)),
            },
            UnsafeSlot {
                buf: std::cell::UnsafeCell::new(AlignedBytes::zeroed(max_chunk_bytes)),
            },
        ];

        let shared = Arc::new((
            Mutex::new(RingShared {
                states: [SlotState::Empty, SlotState::Empty],
                next_request: None,
                shutdown: false,
                io_error: None,
            }),
            Condvar::new(),
        ));

        let arc_self = Arc::new(Self {
            slots,
            descriptors: descriptors.clone(),
            shared: Arc::clone(&shared),
            worker: Mutex::new(None),
            max_chunk_bytes,
            total_streamed_bytes_per_pass,
        });

        let ring_clone = Arc::clone(&arc_self);
        let handle = thread::Builder::new()
            .name("beebit-minichunk-io".into())
            .spawn(move || {
                let mut file = match File::open(&path_buf) {
                    Ok(f) => f,
                    Err(e) => {
                        let (lock, cvar) = &*ring_clone.shared;
                        let mut st = lock.lock().unwrap();
                        st.io_error = Some(e.to_string());
                        cvar.notify_all();
                        return;
                    }
                };

                loop {
                    let (slot_idx, chunk_id) = {
                        let (lock, cvar) = &*ring_clone.shared;
                        let mut st = lock.lock().unwrap();
                        while st.next_request.is_none() && !st.shutdown {
                            st = cvar.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        st.next_request.take().unwrap()
                    };

                    let desc = ring_clone.descriptors[chunk_id];
                    let dst = unsafe {
                        let buf_mut = &mut *ring_clone.slots[slot_idx].buf.get();
                        &mut buf_mut.as_mut_slice()[..desc.byte_len]
                    };

                    let res = file
                        .seek(SeekFrom::Start(desc.file_offset))
                        .and_then(|_| file.read_exact(dst));

                    let (lock, cvar) = &*ring_clone.shared;
                    let mut st = lock.lock().unwrap();
                    match res {
                        Ok(()) => {
                            st.states[slot_idx] = SlotState::Ready(chunk_id);
                        }
                        Err(e) => {
                            st.io_error = Some(e.to_string());
                        }
                    }
                    cvar.notify_all();
                }
            })?;

        *arc_self.worker.lock().unwrap() = Some(handle);
        Ok(arc_self)
    }

    /// Acquires `chunk_id` into slot `chunk_id % 2`, automatically triggering async
    /// prefetch of `(chunk_id + 1) % num_chunks` into the alternate slot `(chunk_id + 1) % 2`.
    pub fn with_chunk<F, R>(&self, chunk_id: usize, f: F) -> io::Result<R>
    where
        F: FnOnce(&[u8]) -> R,
    {
        let n_chunks = self.descriptors.len();
        let slot = chunk_id & 1;
        let alt_slot = 1 - slot;
        let next_chunk = (chunk_id + 1) % n_chunks;

        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap();
            if let Some(ref err) = st.io_error {
                return Err(io::Error::other(err.clone()));
            }

            // If target slot doesn't already hold or load `chunk_id`, dispatch load immediately
            match st.states[slot] {
                SlotState::Ready(id) if id == chunk_id => {}
                SlotState::Loading(id) if id == chunk_id => {}
                _ => {
                    st.states[slot] = SlotState::Loading(chunk_id);
                    st.next_request = Some((slot, chunk_id));
                    cvar.notify_all();
                }
            }

            // Wait until target slot is Ready(chunk_id)
            while st.states[slot] != SlotState::Ready(chunk_id) {
                if let Some(ref err) = st.io_error {
                    return Err(io::Error::other(err.clone()));
                }
                if st.states[slot] != SlotState::Loading(chunk_id)
                    && st.next_request != Some((slot, chunk_id))
                {
                    st.states[slot] = SlotState::Loading(chunk_id);
                    st.next_request = Some((slot, chunk_id));
                    cvar.notify_all();
                }
                st = cvar.wait(st).unwrap();
            }

            st.states[slot] = SlotState::InUse(chunk_id);

            // Kick off background prefetch for `next_chunk` in `alt_slot` if more than 1 chunk exists
            if n_chunks > 1 {
                let alt_ready = matches!(
                    st.states[alt_slot],
                    SlotState::Ready(id) | SlotState::Loading(id) if id == next_chunk
                );
                if !alt_ready && !matches!(st.states[alt_slot], SlotState::InUse(_)) {
                    st.states[alt_slot] = SlotState::Loading(next_chunk);
                    st.next_request = Some((alt_slot, next_chunk));
                    cvar.notify_all();
                }
            }
        }

        let len = self.descriptors[chunk_id].byte_len;
        let slice = unsafe { &(&*self.slots[slot].buf.get()).as_slice()[..len] };
        let out = f(slice);

        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.states[slot] = SlotState::Ready(chunk_id);
            cvar.notify_all();
        }

        Ok(out)
    }

    #[inline]
    pub fn ring_ram_bytes(&self) -> usize {
        2 * self.max_chunk_bytes
    }
}

impl Drop for MiniChunkRing {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}
