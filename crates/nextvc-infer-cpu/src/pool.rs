//! Zero-allocation low-latency persistent worker pool with optional Linux CPU core affinity.
//!
//! Designed specifically for real-time 10 ms audio hops on dual-core / quad-core CPUs:
//! - Zero heap allocations on `join()` / `parallel_for()`
//! - Brief spin-wait followed by condvar parking so idle CPU usage drops to ~0%
//! - Optional `libc::sched_setaffinity` pinning per `CpuConfig::core_affinity`

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Applies Linux CPU core affinity to the calling thread (no-op on non-Linux targets).
pub fn set_current_thread_affinity(cores: &[usize]) -> bool {
    if cores.is_empty() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let mut valid = false;
            for &core in cores {
                if core < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(core, &mut set);
                    valid = true;
                }
            }
            if !valid {
                return false;
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cores;
        false
    }
}

struct TaskSlot {
    /// Function pointer `(data_ptr, worker_idx)`
    func: AtomicPtr<()>,
    data: AtomicPtr<()>,
    /// Incremented to dispatch a new task
    epoch: AtomicU64,
    /// Number of workers remaining for current epoch
    remaining: AtomicUsize,
    /// Number of workers currently parked on `park_cv`
    parked: AtomicUsize,
    shutdown: AtomicBool,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

/// Lightweight zero-allocation worker pool supporting `join(a, b)` and `scope_2`.
pub struct WorkerPool {
    num_threads: usize,
    slot: Arc<TaskSlot>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    /// Creates a pool with `num_threads` total execution threads (including caller).
    /// When `num_threads <= 1`, no background threads are spawned.
    pub fn new(num_threads: usize, core_affinity: Option<&[usize]>) -> Self {
        let num_threads = num_threads.clamp(1, 8);
        let slot = Arc::new(TaskSlot {
            func: AtomicPtr::new(std::ptr::null_mut()),
            data: AtomicPtr::new(std::ptr::null_mut()),
            epoch: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        });

        let mut handles = Vec::new();
        let bg_workers = num_threads.saturating_sub(1);
        for worker_idx in 1..=bg_workers {
            let slot_c = Arc::clone(&slot);
            let affinity_core = core_affinity.and_then(|c| {
                if c.is_empty() {
                    None
                } else {
                    Some(vec![c[worker_idx % c.len()]])
                }
            });
            let handle = thread::Builder::new()
                .name(format!("nextvc-cpu-{worker_idx}"))
                .spawn(move || {
                    if let Some(ref cores) = affinity_core {
                        let _ = set_current_thread_affinity(cores);
                    }
                    worker_loop(&slot_c, worker_idx);
                })
                .expect("failed to spawn nextvc-cpu worker thread");
            handles.push(handle);
        }

        Self {
            num_threads,
            slot,
            handles,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes two independent closures in parallel (when `num_threads >= 2`) or sequentially.
    /// Zero heap allocations!
    #[inline]
    pub fn join<A, B, RA, RB>(&self, op_a: A, op_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        if self.num_threads < 2 {
            return (op_a(), op_b());
        }

        struct JoinPayload<B, RB> {
            op_b: Option<B>,
            res_b: Option<RB>,
        }

        unsafe fn run_b<B: FnOnce() -> RB, RB>(ptr: *mut (), worker_idx: usize) {
            if worker_idx != 1 {
                return;
            }
            let payload = &mut *(ptr as *mut JoinPayload<B, RB>);
            if let Some(f) = payload.op_b.take() {
                payload.res_b = Some(f());
            }
        }

        let mut payload = JoinPayload {
            op_b: Some(op_b),
            res_b: None,
        };

        let bg_workers = self.num_threads - 1;
        let fn_ptr = run_b::<B, RB> as unsafe fn(*mut (), usize) as *mut ();
        self.slot
            .data
            .store(&mut payload as *mut _ as *mut (), Ordering::Relaxed);
        self.slot.func.store(fn_ptr, Ordering::Relaxed);
        self.slot.remaining.store(bg_workers, Ordering::Relaxed);
        self.slot.epoch.fetch_add(1, Ordering::SeqCst);

        // Wake parked workers only if at least one is sleeping (zero mutex overhead when hot)
        if self.slot.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.slot.park_lock.lock().unwrap();
            self.slot.park_cv.notify_all();
        }

        // Execute op_a on the caller thread
        let res_a = op_a();

        // Spin briefly waiting for worker completion
        let mut spins = 0u32;
        while self.slot.remaining.load(Ordering::Acquire) != 0 {
            if spins < 2048 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }

        let res_b = payload
            .res_b
            .expect("worker thread must complete op_b before decrementing remaining");
        (res_a, res_b)
    }

    /// Executes a closure `f(thread_idx, num_threads)` across all pool threads in parallel.
    /// Zero heap allocations!
    #[inline]
    pub fn broadcast<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.num_threads < 2 {
            f(0, 1);
            return;
        }

        struct BroadcastPayload<'a, F> {
            f: &'a F,
            num_threads: usize,
        }

        unsafe fn run_worker<F: Fn(usize, usize) + Sync>(ptr: *mut (), worker_idx: usize) {
            let payload = &*(ptr as *const BroadcastPayload<'_, F>);
            (payload.f)(worker_idx, payload.num_threads);
        }

        let payload = BroadcastPayload {
            f: &f,
            num_threads: self.num_threads,
        };

        let bg_workers = self.num_threads - 1;
        let fn_ptr = run_worker::<F> as unsafe fn(*mut (), usize) as *mut ();
        self.slot
            .data
            .store(&payload as *const _ as *mut (), Ordering::Relaxed);
        self.slot.func.store(fn_ptr, Ordering::Relaxed);
        self.slot.remaining.store(bg_workers, Ordering::Relaxed);
        self.slot.epoch.fetch_add(1, Ordering::SeqCst);

        if self.slot.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.slot.park_lock.lock().unwrap();
            self.slot.park_cv.notify_all();
        }

        f(0, self.num_threads);

        let mut spins = 0u32;
        while self.slot.remaining.load(Ordering::Acquire) != 0 {
            if spins < 2048 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.slot.shutdown.store(true, Ordering::Release);
        {
            let _g = self.slot.park_lock.lock().unwrap();
            self.slot.park_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(slot: &TaskSlot, worker_idx: usize) {
    let mut seen_epoch = 0u64;
    loop {
        // Short spin phase for ultra-low latency during active 10ms streaming
        let mut spins = 0u32;
        let mut cur_epoch = slot.epoch.load(Ordering::Acquire);
        while cur_epoch == seen_epoch {
            if slot.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
                cur_epoch = slot.epoch.load(Ordering::Acquire);
            } else {
                // Park on condvar so idle CPU usage drops to ~0%
                let guard = slot.park_lock.lock().unwrap();
                slot.parked.fetch_add(1, Ordering::SeqCst);
                cur_epoch = slot.epoch.load(Ordering::SeqCst);
                if cur_epoch == seen_epoch && !slot.shutdown.load(Ordering::Acquire) {
                    drop(slot.park_cv.wait(guard).unwrap());
                    cur_epoch = slot.epoch.load(Ordering::SeqCst);
                }
                slot.parked.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
            }
        }

        seen_epoch = cur_epoch;
        let fn_ptr = slot.func.load(Ordering::Relaxed);
        let data_ptr = slot.data.load(Ordering::Relaxed);
        if !fn_ptr.is_null() {
            let f: unsafe fn(*mut (), usize) = unsafe { std::mem::transmute(fn_ptr) };
            unsafe {
                f(data_ptr, worker_idx);
            }
        }
        slot.remaining.fetch_sub(1, Ordering::Release);
    }
}
