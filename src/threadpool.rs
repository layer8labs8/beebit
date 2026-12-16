//! Lock-Free Straggler-Immune Work-Stealing Pool (`SubCorePool`).
//!
//! Fixes the classic all-thread barrier convoy / OS preemption collapse (`-t 8`, `-t 12`, `-t 16`):
//! - Instead of waiting for `completed_workers == n_workers` (which stalls all cores whenever Windows
//!   preempts a single thread or livelocks when `n_threads > logical_cpus`), each job uses a 64-bit
//!   epoch-tagged atomic ticket state `(job_id_24b << 40) | (n_items_20b << 20) | cursor_20b` and
//!   completes the instant `completed_items == n_items`!
//! - Preempted or oversubscribed straggler threads never block active cores and safely skip already-completed
//!   epochs without touching expired stack closures.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// CPU power / thermal management profile for `SubCorePool` and decode loops.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalProfile {
    /// Maximum throughput: full busy-spin during generation bursts, zero pacing.
    Performance = 0,
    /// Laptop balanced mode: caps default threads near physical cores and yields/parks faster
    /// between bursts to reduce power spikes without inter-token sleep.
    Balanced = 1,
    /// Laptop cool/quiet mode: caps default threads to physical cores, avoids hot busy-spinning
    /// by parking workers on condvar between barriers, and supports inter-token cooldown pacing.
    Cool = 2,
}

impl ThermalProfile {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Balanced,
            2 => Self::Cool,
            _ => Self::Performance,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "perf" | "performance" | "fast" | "max" => Some(Self::Performance),
            "balanced" | "auto" | "laptop" => Some(Self::Balanced),
            "cool" | "quiet" | "eco" | "low-power" | "thermal" => Some(Self::Cool),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("BEEBIT_THERMAL")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Performance)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Cool => "cool",
        }
    }

    /// Default inter-token cooldown in milliseconds for this profile.
    pub fn default_cool_ms(&self) -> u64 {
        match self {
            Self::Cool => 6,
            Self::Performance | Self::Balanced => 0,
        }
    }
}

/// Estimates physical core count using zero external crates.
/// On hyper-threaded laptops (`logical >= 4` and even), defaults to `logical / 2` unless Linux
/// sysfs topology reports otherwise.
pub fn physical_core_estimate() -> usize {
    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    #[cfg(target_os = "linux")]
    {
        if let Ok(sib) = std::fs::read_to_string(
            "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list",
        ) {
            let mut smt = 0usize;
            for part in sib.trim().split(',') {
                if let Some((a, b)) = part.split_once('-') {
                    if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                        smt += hi.saturating_sub(lo) + 1;
                    }
                } else if !part.trim().is_empty() {
                    smt += 1;
                }
            }
            if smt >= 1 && logical >= smt {
                return (logical / smt).max(1);
            }
        }
    }
    if logical >= 4 && logical % 2 == 0 {
        (logical / 2).max(1)
    } else {
        logical.max(1)
    }
}

/// Recommends a default worker thread count for `profile` when the user did not pass `-t`.
pub fn recommended_threads(profile: ThermalProfile) -> usize {
    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    match profile {
        ThermalProfile::Performance => {
            if logical >= 8 {
                6
            } else {
                logical
            }
        }
        ThermalProfile::Balanced => physical_core_estimate().min(logical).max(1),
        ThermalProfile::Cool => physical_core_estimate().min(4).max(1),
    }
}

/// RAII guard that keeps `SubCorePool` awake during a generation burst and guarantees
/// `exit_burst()` is called even on early return or panic unwind (F6).
pub struct BurstGuard<'a> {
    pool: &'a SubCorePool,
    active: bool,
}

impl<'a> BurstGuard<'a> {
    pub fn enter(pool: &'a SubCorePool, enable: bool) -> Self {
        let active = enable && pool.thermal_profile() != ThermalProfile::Cool;
        if active {
            pool.enter_burst();
        }
        Self { pool, active }
    }
}

impl Drop for BurstGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.pool.exit_burst();
        }
    }
}

const RING_SLOTS: usize = 64;
const RING_MASK: usize = RING_SLOTS - 1;
const MAX_ITEMS: usize = (1 << 20) - 1;
const CURSOR_MASK: u64 = (1 << 20) - 1;

fn noop_job(_: *const (), _: usize, _: usize) {}

#[repr(C, align(64))]
struct JobSlot {
    /// Packed `(job_id_24b << 40) | (n_items_20b << 20) | cursor_20b`.
    state: AtomicU64,
    completed: AtomicUsize,
    fn_ptr: UnsafeCell<fn(*const (), usize, usize)>,
    ctx_ptr: UnsafeCell<*const ()>,
}

unsafe impl Send for JobSlot {}
unsafe impl Sync for JobSlot {}

impl JobSlot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            completed: AtomicUsize::new(0),
            fn_ptr: UnsafeCell::new(noop_job),
            ctx_ptr: UnsafeCell::new(std::ptr::null()),
        }
    }
}

#[repr(C, align(64))]
struct SharedPool {
    /// Latest active `job_id` (1..=0xFF_FFFF, wraps skipping 0). `shutdown` is separate.
    latest_job: AtomicU32,
    shutdown: AtomicBool,
    sleeping: AtomicBool,
    oversubscribed: bool,
    thermal: AtomicU8,
    park_lock: Mutex<u32>,
    park_cvar: Condvar,
    slots: [JobSlot; RING_SLOTS],
}

pub struct SubCorePool {
    n_threads: usize,
    next_job_id: UnsafeCell<u32>,
    shared: Arc<SharedPool>,
    handles: Vec<JoinHandle<()>>,
}

unsafe impl Send for SubCorePool {}
unsafe impl Sync for SubCorePool {}

impl SubCorePool {
    pub fn new(n_threads: usize) -> Self {
        Self::with_thermal(n_threads, ThermalProfile::Performance)
    }

    pub fn with_thermal(n_threads: usize, thermal: ThermalProfile) -> Self {
        let n_threads = n_threads.max(1);
        let n_workers = n_threads - 1;
        let hw_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // When `n_threads >= hw_threads`, Windows background processes share at least 1 logical CPU,
        // so idle workers should cooperatively yield sooner instead of hogging SMT execution ports.
        let oversubscribed = n_threads >= hw_threads || thermal != ThermalProfile::Performance;

        let slots = std::array::from_fn(|_| JobSlot::new());
        let shared = Arc::new(SharedPool {
            latest_job: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            sleeping: AtomicBool::new(true),
            oversubscribed,
            thermal: AtomicU8::new(thermal as u8),
            park_lock: Mutex::new(0),
            park_cvar: Condvar::new(),
            slots,
        });

        let mut handles = Vec::with_capacity(n_workers);
        for worker_idx in 0..n_workers {
            let thread_id = worker_idx + 1;
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("beebit-subcore-{thread_id}"))
                .spawn(move || worker_loop(thread_id, sh))
                .expect("failed to spawn subcore worker");
            handles.push(h);
        }

        Self {
            n_threads,
            next_job_id: UnsafeCell::new(1),
            shared,
            handles,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    #[inline]
    pub fn thermal_profile(&self) -> ThermalProfile {
        ThermalProfile::from_u8(self.shared.thermal.load(Ordering::Relaxed))
    }

    /// Updates the thermal profile live with zero thread restarts (used by Desktop UI & TUI).
    pub fn set_thermal_profile(&self, profile: ThermalProfile) {
        self.shared.thermal.store(profile as u8, Ordering::Release);
        if profile == ThermalProfile::Cool {
            self.shared.sleeping.store(true, Ordering::Release);
        }
    }

    /// Returns an RAII guard that calls `enter_burst()` (unless in `ThermalProfile::Cool`)
    /// and always calls `exit_burst()` on drop, including during panic unwinding.
    #[inline]
    pub fn burst_guard(&self, enable: bool) -> BurstGuard<'_> {
        BurstGuard::enter(self, enable)
    }

    pub fn enter_burst(&self) {
        if self.n_threads <= 1 || self.thermal_profile() == ThermalProfile::Cool {
            return;
        }
        if self.shared.sleeping.swap(false, Ordering::AcqRel) {
            let _g = self.shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.park_cvar.notify_all();
        }
    }

    pub fn exit_burst(&self) {
        if self.n_threads <= 1 {
            return;
        }
        self.shared.sleeping.store(true, Ordering::Release);
    }

    /// Executes `f(thread_id, item_idx)` for `item_idx in 0..n_items`.
    /// Completes as soon as all `n_items` finish — zero straggler barrier stall!
    #[inline]
    pub fn parallel_for<F>(&self, n_items: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if n_items == 0 {
            return;
        }
        if self.n_threads == 1 || n_items == 1 {
            for i in 0..n_items {
                f(0, i);
            }
            return;
        }
        assert!(n_items <= MAX_ITEMS, "n_items exceeds 20-bit ticket limit");

        fn trampoline<F: Fn(usize, usize)>(ctx: *const (), tid: usize, idx: usize) {
            let closure = unsafe { &*(ctx as *const F) };
            closure(tid, idx);
        }

        let job_id = unsafe {
            let p = self.next_job_id.get();
            let cur = *p;
            let mut nxt = (cur + 1) & 0x00FF_FFFF;
            if nxt == 0 {
                nxt = 1;
            }
            *p = nxt;
            cur
        };

        let slot = &self.shared.slots[(job_id as usize) & RING_MASK];

        // Ensure no ancient wrap-around straggler from `job_id - 64` is still draining this slot
        // (virtually never spins because 64 jobs ago finished milliseconds earlier).
        loop {
            let old = slot.state.load(Ordering::Acquire);
            let old_n = ((old >> 20) & CURSOR_MASK) as usize;
            if old_n == 0 || slot.completed.load(Ordering::Acquire) >= old_n {
                break;
            }
            thread::yield_now();
        }

        // Disarm slot (`n_items = 0`) before updating `fn_ptr` and `ctx_ptr`
        slot.state.store(0, Ordering::Release);
        slot.completed.store(0, Ordering::Relaxed);
        unsafe {
            *slot.fn_ptr.get() = trampoline::<F>;
            *slot.ctx_ptr.get() = &f as *const F as *const ();
        }

        let packed_init = ((job_id as u64) << 40) | ((n_items as u64) << 20);
        slot.state.store(packed_init, Ordering::Release);
        self.shared.latest_job.store(job_id, Ordering::Release);

        if self.shared.sleeping.load(Ordering::Relaxed) {
            let mut g = self.shared.park_lock.lock().unwrap();
            *g = job_id;
            self.shared.park_cvar.notify_all();
        }

        // Main thread steals tickets alongside worker threads (`tid = 0`)
        drain_slot_tickets(0, slot, job_id);

        // Wait ONLY until all `n_items` have completed — NEVER wait on preempted OS threads!
        let mut wait_spins = 0u32;
        while slot.completed.load(Ordering::Acquire) < n_items {
            wait_spins = wait_spins.wrapping_add(1);
            if self.shared.oversubscribed && (wait_spins & 255) == 0 {
                // If an active ticket-holder was preempted on an oversubscribed CPU, yield our SMT slot!
                thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

#[inline]
fn drain_slot_tickets(tid: usize, slot: &JobSlot, target_job: u32) {
    let mut state = slot.state.load(Ordering::Acquire);
    loop {
        let j = (state >> 40) as u32;
        let n = ((state >> 20) & CURSOR_MASK) as usize;
        let c = (state & CURSOR_MASK) as usize;
        if j != target_job || c >= n {
            break;
        }
        match slot.state.compare_exchange_weak(
            state,
            state + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                // Ticket `c < n` is exclusively ours, and `slot.completed < n` is guaranteed
                // until we increment `slot.completed` below, so `fn_ptr` & `ctx_ptr` are 100% live!
                let fn_ptr = unsafe { *slot.fn_ptr.get() };
                let ctx_ptr = unsafe { *slot.ctx_ptr.get() };
                fn_ptr(ctx_ptr, tid, c);
                slot.completed.fetch_add(1, Ordering::Release);
                state = slot.state.load(Ordering::Acquire);
            }
            Err(actual) => {
                state = actual;
            }
        }
    }
}

fn worker_loop(tid: usize, sh: Arc<SharedPool>) {
    let mut last_seen = 0u32;

    loop {
        let thermal = ThermalProfile::from_u8(sh.thermal.load(Ordering::Relaxed));
        let yield_mask = match thermal {
            ThermalProfile::Cool => 31u32,
            ThermalProfile::Balanced => 63u32,
            ThermalProfile::Performance => {
                if sh.oversubscribed {
                    127u32
                } else {
                    1023u32
                }
            }
        };
        let park_spin_limit = match thermal {
            ThermalProfile::Cool => 64u32,
            ThermalProfile::Balanced => 256u32,
            ThermalProfile::Performance => 1_000u32,
        };
        let yield_enabled = sh.oversubscribed || thermal != ThermalProfile::Performance;

        let mut spins = 0u32;
        let cur_job = loop {
            if sh.shutdown.load(Ordering::Acquire) {
                return;
            }
            let j = sh.latest_job.load(Ordering::Acquire);
            if j != 0 && j != last_seen {
                break j;
            }
            if sh.sleeping.load(Ordering::Relaxed) && spins > park_spin_limit {
                let guard = sh.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                if sh.shutdown.load(Ordering::Acquire) {
                    return;
                }
                let j2 = sh.latest_job.load(Ordering::Acquire);
                if j2 != 0 && j2 != last_seen {
                    break j2;
                }
                if sh.sleeping.load(Ordering::Relaxed) {
                    let _guard = sh.park_cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                spins = 0;
            } else {
                spins = spins.saturating_add(1);
                if yield_enabled && (spins & yield_mask) == 0 {
                    thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        };

        last_seen = cur_job;
        let slot = &sh.slots[(cur_job as usize) & RING_MASK];
        drain_slot_tickets(tid, slot, cur_job);
    }
}

impl Drop for SubCorePool {
    fn drop(&mut self) {
        if self.n_threads <= 1 {
            return;
        }
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.sleeping.store(false, Ordering::Release);
        {
            let _g = self.shared.park_lock.lock().unwrap();
            self.shared.park_cvar.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
