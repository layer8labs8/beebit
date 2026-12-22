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
use std::time::Instant;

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
        ThermalProfile::Performance => logical,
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
    /// Threads allowed to work, the main one included; the others sleep.
    active: AtomicUsize,
    hw_threads: usize,
    /// Yield between jobs whatever the number of threads (balanced and cool profiles).
    yields: bool,
    thermal: AtomicU8,
    park_lock: Mutex<u32>,
    park_cvar: Condvar,
    slots: [JobSlot; RING_SLOTS],
}

impl SharedPool {
    /// With a thread on every logical CPU the system's own work shares at least one of them, so idle
    /// workers should yield sooner instead of hogging SMT execution ports.
    #[inline]
    fn oversubscribed(&self) -> bool {
        self.yields || self.active.load(Ordering::Relaxed) >= self.hw_threads
    }
}

/// Finds the fastest number of threads while a reply is written. More threads usually win by a few
/// percent, but not when another program is busy or the CPU is hot, and it differs between CPUs. So
/// now and then a few words are written in turns with the current and with another number, and the
/// faster one is kept. The text does not depend on the number of threads.
struct Tuner {
    /// Numbers of threads to choose from, ascending.
    levels: Vec<usize>,
    cur: usize,
    probe: Option<Probe>,
    /// Words since the last comparison, and how many to write before the next one.
    since: u32,
    wait: u32,
    up_next: bool,
    /// Time of a word at the last comparison, and how many words in a row took much longer.
    base: f64,
    slow: u32,
}

struct Probe {
    other: usize,
    /// Seconds with the current and with the other number, in pairs: AB BA AB BA ...
    times: [Vec<f64>; 2],
}

impl Tuner {
    const PAIRS: usize = 6;
    const FIRST_WAIT: u32 = 16;
    const MAX_WAIT: u32 = 256;
    /// Below the highest number: when the other program ends, a word gets only a little faster, too
    /// little to notice, so more threads are tried often.
    const MAX_WAIT_BELOW: u32 = 32;

    fn new(max: usize) -> Self {
        let mut levels = vec![max.div_ceil(2), (max * 3).div_ceil(4), max];
        levels.dedup();
        let cur = levels.len() - 1;
        Self { levels, cur, probe: None, since: 0, wait: Self::FIRST_WAIT, up_next: false, base: 0.0, slow: 0 }
    }

    /// Whether the next word of a comparison is written with the other number.
    fn other_turn(p: &Probe) -> bool {
        matches!((p.times[0].len() + p.times[1].len()) % 4, 1 | 2)
    }

    fn best(&self) -> usize {
        self.levels[self.cur]
    }

    /// Threads for the next word.
    fn next(&mut self) -> usize {
        if self.probe.is_none() && self.levels.len() > 1 && (self.since >= self.wait || self.slow >= 6) {
            let up = self.cur == 0 || (self.up_next && self.cur + 1 < self.levels.len());
            self.up_next = !up;
            let other = if up { self.cur + 1 } else { self.cur - 1 };
            self.probe = Some(Probe { other, times: [Vec::new(), Vec::new()] });
        }
        match &self.probe {
            Some(p) if Self::other_turn(p) => self.levels[p.other],
            _ => self.best(),
        }
    }

    /// Time the word took with the number `next` gave.
    fn record(&mut self, secs: f64) {
        let Some(p) = &mut self.probe else {
            self.since += 1;
            self.slow = if self.base > 0.0 && secs > 1.15 * self.base { self.slow + 1 } else { 0 };
            return;
        };
        let turn = Self::other_turn(p) as usize;
        p.times[turn].push(secs);
        if p.times[0].len() < Self::PAIRS || p.times[1].len() < Self::PAIRS {
            return;
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
        };
        let ratio = median(p.times[1].iter().zip(&p.times[0]).map(|(o, c)| o / c).collect());
        let [cur, other] = [median(p.times[0].clone()), median(p.times[1].clone())];
        // Steps over several words gain more from extra threads, so fewer must win clearly.
        let up = p.other > self.cur;
        let switch = ratio < if up { 1.0 } else { 0.97 };
        if switch {
            self.cur = p.other;
            self.up_next = up;
            self.wait = Self::FIRST_WAIT;
        } else {
            let below = self.cur + 1 < self.levels.len();
            self.wait = (self.wait * 2).min(if below { Self::MAX_WAIT_BELOW } else { Self::MAX_WAIT });
        }
        self.base = if switch { other } else { cur };
        (self.probe, self.since, self.slow) = (None, 0, 0);
    }
}

pub struct SubCorePool {
    n_threads: usize,
    /// `Some`: the number of threads is found while writing.
    tuner: Option<Mutex<Tuner>>,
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

    /// `n_threads` 0: as many as the CPU has, and in the performance profile the pool finds out while
    /// writing how many of them are fastest (see `step`).
    pub fn with_thermal(n_threads: usize, thermal: ThermalProfile) -> Self {
        let auto = n_threads == 0;
        let n_threads = if auto { recommended_threads(ThermalProfile::Performance) } else { n_threads };
        let n_workers = n_threads - 1;
        let hw_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let slots = std::array::from_fn(|_| JobSlot::new());
        let shared = Arc::new(SharedPool {
            latest_job: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            sleeping: AtomicBool::new(true),
            active: AtomicUsize::new(if auto { recommended_threads(thermal) } else { n_threads }),
            hw_threads,
            yields: thermal != ThermalProfile::Performance,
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
            tuner: auto.then(|| Mutex::new(Tuner::new(n_threads))),
            next_job_id: UnsafeCell::new(1),
            shared,
            handles,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Threads at work now: at most `num_threads()`.
    pub fn active_threads(&self) -> usize {
        self.shared.active.load(Ordering::Relaxed)
    }

    fn set_active(&self, n: usize) {
        let n = n.clamp(1, self.n_threads);
        if self.active_threads() != n {
            let _g = self.shared.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.active.store(n, Ordering::Relaxed);
            self.shared.park_cvar.notify_all();
        }
    }

    /// Runs one pass of the model over `words` tokens. A pool that chooses its number of threads
    /// learns from passes over one word, uses what it learned for a few words, and reads prompts
    /// with all threads. It also uses all threads when `disk` says that the pass may read experts from
    /// disk: the time of a word then says little about the threads.
    pub fn step<R>(&self, words: usize, disk: bool, f: impl FnOnce() -> R) -> R {
        let Some(tuner) = &self.tuner else { return f() };
        let thermal = self.thermal_profile();
        if thermal != ThermalProfile::Performance {
            self.set_active(recommended_threads(thermal));
            return f();
        }
        if disk {
            self.set_active(self.n_threads);
            return f();
        }
        let lock = || tuner.lock().unwrap_or_else(|e| e.into_inner());
        self.set_active(match words {
            1 => lock().next(),
            2..=16 => lock().best(),
            _ => self.n_threads,
        });
        let start = Instant::now();
        let r = f();
        if words == 1 {
            lock().record(start.elapsed().as_secs_f64());
        }
        r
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
            if (wait_spins & 255) == 0 && self.shared.oversubscribed() {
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
        let oversubscribed = sh.oversubscribed();
        let yield_mask = match thermal {
            ThermalProfile::Cool => 31u32,
            ThermalProfile::Balanced => 63u32,
            ThermalProfile::Performance => {
                if oversubscribed {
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
        let yield_enabled = oversubscribed || thermal != ThermalProfile::Performance;

        let mut spins = 0u32;
        let cur_job = loop {
            if sh.shutdown.load(Ordering::Acquire) {
                return;
            }
            let idle = tid >= sh.active.load(Ordering::Relaxed);
            let j = sh.latest_job.load(Ordering::Acquire);
            if !idle && j != 0 && j != last_seen {
                break j;
            }
            if idle || (sh.sleeping.load(Ordering::Relaxed) && spins > park_spin_limit) {
                let guard = sh.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                if sh.shutdown.load(Ordering::Acquire) {
                    return;
                }
                let idle = tid >= sh.active.load(Ordering::Relaxed);
                let j2 = sh.latest_job.load(Ordering::Acquire);
                if !idle && j2 != 0 && j2 != last_seen {
                    break j2;
                }
                if idle || sh.sleeping.load(Ordering::Relaxed) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `words` words on a made-up computer where a word takes `ms(threads, word)`; returns the
    /// number of threads in use at the end and how many words were written with another number.
    fn write(t: &mut Tuner, words: usize, ms: impl Fn(usize, usize) -> f64) -> (usize, usize) {
        let mut used = Vec::new();
        for w in 0..words {
            let n = t.next();
            t.record(ms(n, w));
            used.push(n);
        }
        (t.best(), used.iter().filter(|&&n| n != t.best()).count())
    }

    /// Repeatable noise of up to +-`share`, with a long stall now and then.
    fn noise(w: usize, share: f64) -> f64 {
        let x = (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        let stall = if x % 29 == 0 { 2.0 } else { 1.0 };
        stall * (1.0 + share * ((x % 1000) as f64 / 500.0 - 1.0))
    }

    #[test]
    fn tuner_keeps_the_fastest_number_of_threads() {
        // All threads are fastest: stays there and spends few words on comparing.
        let mut t = Tuner::new(8);
        let (best, others) = write(&mut t, 1000, |n, w| (60.0 - n as f64) * noise(w, 0.05));
        assert_eq!(best, 8);
        assert!(others <= 60, "{others} of 1000 words with another number");
        // Another program takes two threads: goes down, and back up when it ends.
        assert_eq!(write(&mut t, 300, |n, w| if n > 6 { 90.0 } else { 70.0 } * noise(w, 0.05)).0, 6);
        assert_eq!(write(&mut t, 700, |n, w| (60.0 - n as f64) * noise(w, 0.02)).0, 8);
        // Busy for long, so that a word gets only 5% faster when the other program ends (Qwen3-8B on
        // 4 threads): still back at all threads soon.
        let mut t = Tuner::new(4);
        assert_eq!(write(&mut t, 900, |n, w| if n > 3 { 275.0 } else { 258.0 } * noise(w, 0.02)).0, 3);
        assert_eq!(write(&mut t, 110, |n, w| if n > 3 { 222.0 } else { 245.0 } * noise(w, 0.02)).0, 4);
        // Twice as many threads as useful: reaches the lowest level.
        assert_eq!(write(&mut Tuner::new(16), 300, |n, w| (50.0 + 3.0 * n as f64) * noise(w, 0.05)).0, 8);
        assert_eq!(Tuner::new(1).next(), 1);
    }

    #[test]
    fn pool_runs_every_item_with_any_number_of_active_threads() {
        let pool = SubCorePool::new(8);
        let _burst = pool.burst_guard(true);
        for round in 0..400 {
            let active = [8, 1, 6, 4, 3][round % 5];
            pool.set_active(active);
            let hits: Vec<AtomicUsize> = (0..97).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for(hits.len(), |_, i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}, {active} threads");
        }
    }
}
