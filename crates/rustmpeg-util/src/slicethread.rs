//! `libavutil/slicethread.c` + `slicethread.h` (release/9.1) port: the slice
//! threading helper used by codecs to split work into independent jobs.
//!
//! The C `void *priv` becomes the generic `P` shared by all callbacks;
//! `worker_func` is `Fn(&P, jobnr, threadnr, nb_jobs, nb_threads) -> i32` and
//! `main_func` is `FnMut(&P) -> i32`. As in C, `worker_func` runs concurrently
//! on the workers (hence `Send + Sync`) while `main_func` runs on the thread
//! calling [`AVSliceThread::execute2`].
//!
//! The scheduling algorithm is the literal one:
//! * `first_job`/`current_job` are atomics; a participant claims its first job
//!   with `first_job++` (that value is also its `threadnr`) and every further
//!   job with `current_job++`;
//! * a non-zero worker return value is stored once in `error`
//!   (compare-exchange) and aborts the remaining jobs;
//! * the participant that observes `current_job == nb_jobs +
//!   nb_active_threads - 1` is the last one and signals the caller;
//! * `main_func` (when executed) returns the final error even if a worker
//!   failed first.
//!
//! `avpriv_slicethread_create2()` returns `nb_threads` in C next to the context
//! pointer; here the context is returned and the count is available through
//! [`AVSliceThread::nb_threads`].
//!
//! Limits forced by safe Rust: the C `av_assert0(nb_jobs > 0)` is a Rust panic,
//! and a failed thread spawn is mapped from `std::io::Error` to
//! `AVERROR(errno)`. Dropping the context joins every worker (C
//! `avpriv_slicethread_free`).
//!
//! Trap kept from upstream: with a `main_func` and `nb_threads == 1`,
//! `execute2(.., execute_main = 1)` runs `main_func` and then waits for a
//! completion signal from a worker thread that does not exist (upstream
//! callers guard `thread_count > 1`).

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::cpu::av_cpu_count;
use crate::error::averror;
use crate::mem::ENOMEM;

/// `MAX_AUTO_THREADS` (slicethread.c).
const MAX_AUTO_THREADS: usize = 16;

/// POSIX `EAGAIN` (also the UCRT value), the fallback for spawn failures.
const EAGAIN: i32 = 11;

/// C `int (*worker_func)(void *priv, int jobnr, int threadnr, int nb_jobs,
/// int nb_threads)`.
pub type AVSliceThreadWorker<P> =
    Box<dyn Fn(&P, usize, usize, usize, usize) -> i32 + Send + Sync>;
/// C `int (*main_func)(void *priv)`.
pub type AVSliceThreadMain<P> = Box<dyn FnMut(&P) -> i32 + Send>;

struct Shared<P> {
    priv_data: P,
    worker_func: AVSliceThreadWorker<P>,
    first_job: AtomicUsize,
    current_job: AtomicUsize,
    nb_jobs: AtomicUsize,
    nb_active_threads: AtomicUsize,
    error: AtomicI32,
    done: Mutex<bool>,
    done_cond: Condvar,
    finished: AtomicBool,
}

struct WorkerState {
    done: bool,
}

struct WorkerSync {
    state: Mutex<WorkerState>,
    cond: Condvar,
}

struct Worker {
    sync: Arc<WorkerSync>,
    handle: Option<JoinHandle<()>>,
}

/// `AVSliceThread`: the thread pool plus the shared job state.
pub struct AVSliceThread<P> {
    shared: Arc<Shared<P>>,
    workers: Vec<Worker>,
    main_func: Option<AVSliceThreadMain<P>>,
    nb_threads: i32,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `run_jobs()`: claim and run jobs until none are left; returns whether this
/// participant was the last one.
fn run_jobs<P>(ctx: &Shared<P>) -> bool {
    let nb_jobs = ctx.nb_jobs.load(Ordering::Relaxed);
    let nb_active_threads = ctx.nb_active_threads.load(Ordering::Relaxed);
    let first_job = ctx.first_job.fetch_add(1, Ordering::AcqRel);
    let mut current_job = first_job;

    loop {
        let mut ret = ctx.error.load(Ordering::Relaxed);
        if ret == 0 {
            ret = (ctx.worker_func)(
                &ctx.priv_data,
                current_job,
                first_job,
                nb_jobs,
                nb_active_threads,
            );
            if ret != 0 {
                let _ = ctx
                    .error
                    .compare_exchange(0, ret, Ordering::Relaxed, Ordering::Relaxed);
            }
        }
        current_job = ctx.current_job.fetch_add(1, Ordering::AcqRel);
        if current_job >= nb_jobs {
            break;
        }
    }

    current_job == nb_jobs + nb_active_threads - 1
}

/// `thread_worker()`: wait for a batch, run jobs, signal completion when last.
fn thread_worker<P>(shared: Arc<Shared<P>>, sync: Arc<WorkerSync>) {
    let mut state = lock(&sync.state);
    sync.cond.notify_one();

    loop {
        state.done = true;
        while state.done {
            state = sync.cond.wait(state).unwrap_or_else(|e| e.into_inner());
        }

        if shared.finished.load(Ordering::Acquire) {
            return;
        }

        if run_jobs(&shared) {
            let mut done = lock(&shared.done);
            *done = true;
            shared.done_cond.notify_one();
        }
    }
}

/// Stop and join every worker (`avpriv_slicethread_free` body, also used when
/// thread creation fails half-way).
fn shutdown<P>(shared: &Arc<Shared<P>>, workers: &mut Vec<Worker>) {
    shared.finished.store(true, Ordering::Release);
    for worker in workers.iter() {
        let mut state = lock(&worker.sync.state);
        state.done = false;
        worker.sync.cond.notify_one();
    }
    for worker in workers.drain(..) {
        if let Some(handle) = worker.handle {
            let _ = handle.join();
        }
    }
}

/// `avpriv_slicethread_create2()`: create the context with `nb_threads`
/// threads (0 = automatic from the CPU count).
///
/// # Errors
/// `AVERROR(errno)` when a worker thread cannot be spawned.
pub fn avpriv_slicethread_create2<P, W, M>(
    priv_data: P,
    worker_func: W,
    main_func: Option<M>,
    nb_threads: i32,
) -> Result<AVSliceThread<P>, i32>
where
    P: Send + Sync + 'static,
    W: Fn(&P, usize, usize, usize, usize) -> i32 + Send + Sync + 'static,
    M: FnMut(&P) -> i32 + Send + 'static,
{
    assert!(nb_threads >= 0, "avpriv_slicethread_create2: nb_threads >= 0");
    let nb_threads = if nb_threads == 0 {
        let nb_cpus = av_cpu_count();
        if nb_cpus > 1 {
            (nb_cpus + 1).min(MAX_AUTO_THREADS) as i32
        } else {
            1
        }
    } else {
        nb_threads
    };

    let nb_workers = if main_func.is_some() {
        nb_threads
    } else {
        nb_threads - 1
    } as usize;

    let shared = Arc::new(Shared {
        priv_data,
        worker_func: Box::new(worker_func),
        first_job: AtomicUsize::new(0),
        current_job: AtomicUsize::new(0),
        nb_jobs: AtomicUsize::new(0),
        nb_active_threads: AtomicUsize::new(0),
        error: AtomicI32::new(0),
        done: Mutex::new(false),
        done_cond: Condvar::new(),
        finished: AtomicBool::new(false),
    });

    let mut workers = Vec::new();
    // C: av_calloc(nb_workers, sizeof(*ctx->workers)); a refused allocation
    // is AVERROR(ENOMEM), not an abort.
    if workers.try_reserve(nb_workers).is_err() {
        return Err(averror(ENOMEM));
    }
    for i in 0..nb_workers {
        let sync = Arc::new(WorkerSync {
            state: Mutex::new(WorkerState { done: false }),
            cond: Condvar::new(),
        });
        let shared2 = Arc::clone(&shared);
        let sync2 = Arc::clone(&sync);
        let handle = match std::thread::Builder::new()
            .name(format!("av-slice-{i}"))
            .spawn(move || thread_worker(shared2, sync2))
        {
            Ok(handle) => handle,
            Err(e) => {
                let err = averror(e.raw_os_error().unwrap_or(EAGAIN));
                shutdown(&shared, &mut workers);
                return Err(err);
            }
        };
        // Wait until the worker is parked (C waits on w->cond until w->done).
        let mut state = lock(&sync.state);
        while !state.done {
            state = sync.cond.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        drop(state);
        workers.push(Worker {
            sync,
            handle: Some(handle),
        });
    }

    Ok(AVSliceThread {
        shared,
        workers,
        main_func: main_func.map(|m| Box::new(m) as AVSliceThreadMain<P>),
        nb_threads,
    })
}

impl<P> AVSliceThread<P> {
    /// Number of threads the context was created with (the value C's
    /// `avpriv_slicethread_create2()` returns).
    #[must_use]
    pub fn nb_threads(&self) -> i32 {
        self.nb_threads
    }

    /// `avpriv_slicethread_execute2()`: run `nb_jobs` jobs; `execute_main`
    /// makes the calling thread run `main_func` instead of taking jobs.
    ///
    /// Returns 0 on success, the first worker error, or `main_func`'s return
    /// value.
    ///
    /// # Panics
    /// When `nb_jobs <= 0` (C `av_assert0`).
    pub fn execute2(&mut self, nb_jobs: i32, execute_main: i32) -> i32 {
        assert!(nb_jobs > 0, "avpriv_slicethread_execute2: nb_jobs > 0");
        let nb_jobs = nb_jobs as usize;
        let shared = &self.shared;

        shared.nb_jobs.store(nb_jobs, Ordering::Relaxed);
        let nb_active_threads = nb_jobs.min(self.nb_threads as usize);
        shared
            .nb_active_threads
            .store(nb_active_threads, Ordering::Relaxed);
        shared.error.store(0, Ordering::Relaxed);
        shared.first_job.store(0, Ordering::Relaxed);
        shared.current_job.store(nb_active_threads, Ordering::Relaxed);

        let mut nb_workers = nb_active_threads;
        let exec_main = self.main_func.is_some() && execute_main != 0;
        if !exec_main {
            nb_workers -= 1;
        }

        for i in 0..nb_workers {
            let worker = &self.workers[i];
            let mut state = lock(&worker.sync.state);
            state.done = false;
            worker.sync.cond.notify_one();
        }

        let mut ret = 0;
        let mut is_last = false;
        if exec_main {
            ret = (self.main_func.as_mut().expect("checked above"))(&self.shared.priv_data);
        } else {
            is_last = run_jobs(shared);
        }

        if !is_last {
            let mut done = lock(&shared.done);
            while !*done {
                done = shared.done_cond.wait(done).unwrap_or_else(|e| e.into_inner());
            }
            *done = false;
        }

        if ret == 0 {
            ret = shared.error.load(Ordering::Relaxed);
        }
        ret
    }
}

impl<P> Drop for AVSliceThread<P> {
    fn drop(&mut self) {
        shutdown(&self.shared, &mut self.workers);
    }
}

/// `avpriv_slicethread_create()` (deprecated v1 wrapper for
/// `LIBAVUTIL_VERSION_MAJOR < 62`, and release/9.1 is 61).
pub fn avpriv_slicethread_create<P, W, M>(
    priv_data: P,
    worker_func: W,
    main_func: Option<M>,
    nb_threads: i32,
) -> Result<AVSliceThread<P>, i32>
where
    P: Send + Sync + 'static,
    W: Fn(&P, usize, usize, usize, usize) + Send + Sync + 'static,
    M: Fn(&P) + Send + 'static,
{
    let worker = move |p: &P, jobnr, threadnr, nb_jobs, nb_threads| {
        worker_func(p, jobnr, threadnr, nb_jobs, nb_threads);
        0
    };
    let main = main_func.map(|main_func| {
        move |p: &P| {
            main_func(p);
            0
        }
    });
    avpriv_slicethread_create2(priv_data, worker, main, nb_threads)
}

/// `avpriv_slicethread_execute()` (deprecated v1 wrapper).
pub fn avpriv_slicethread_execute<P>(ctx: &mut AVSliceThread<P>, nb_jobs: i32, execute_main: i32) {
    let _ = ctx.execute2(nb_jobs, execute_main);
}

/// `avpriv_slicethread_free()`: joins the workers and sets the handle to
/// NULL.
pub fn avpriv_slicethread_free<P>(pctx: &mut Option<AVSliceThread<P>>) {
    *pctx = None;
}
