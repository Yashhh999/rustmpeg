//! `libavcodec/executor.c` + `executor.h` (release/9.1) port: the priority
//! task executor used by the VVC decoder (`libavcodec/vvc/thread.c`).
//!
//! The header notes that this is a copy of the libavutil executor (kept in
//! avcodec until the VVC-facing API stabilizes); unlike the libavutil
//! version ([`rustmpeg_util::executor`]) it has *no* `priority_higher` /
//! `ready` callbacks: tasks are intrusive `FFTask` nodes carrying an `int
//! priority`, queued FIFO into one of `cb.priorities` priority levels.
//!
//! # Scheduling algorithm (literal port)
//!
//! * `ff_executor_execute(e, t)` appends `t` to queue `t->priority %
//!   priorities` (C truncated `int` remainder) and, with worker threads,
//!   wakes one of them. A `NULL` task only wakes a worker.
//! * A worker pops the head of the *first* non-empty queue (lowest index =
//!   highest priority), so tasks run in strict priority order, FIFO within
//!   each priority. The queue lock is not held while `run` executes (C
//!   unlocks `e->lock` around the callback), so producers can enqueue
//!   concurrently with a running task.
//! * With `thread_count == 0` the caller drains every queued task
//!   synchronously. A per-executor `recursive` flag makes a nested
//!   `ff_executor_execute()` (issued from inside a `run` callback) only
//!   enqueue; the outer drain loop picks the task up after the current
//!   callback returns. The flag is executor-global, not per-thread (C plain
//!   `bool`).
//! * `ff_executor_free(e)` signals `die`, broadcasts, joins all workers and
//!   frees the executor. C does *not* free tasks still queued (they leak).
//!
//! # C -> Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `struct FFTask { FFTask *next; int priority; }` | [`FFTask<T>`] `{ priority, payload }`. `next` is the intrusive queue link and is executor-internal here. C users embed `FFTask` as the first field of their own struct (VVC unions it with a debug-only `next`) and the `run` callback casts the pointer back; Rust cannot do intrusive embedding, so the user payload travels in [`FFTask::payload`] and the callback receives `&mut T` directly. |
//! | `FFTaskCallbacks { void *user_data; int local_context_size; int priorities; int (*run)(FFTask *, void *, void *); }` | [`FFTaskCallbacks<T, U>`]: `user_data: Arc<U>` (C rejects NULL — impossible here), `local_context_size: usize`, `priorities: i32`, `run: fn(&mut T, &mut [u8], &U) -> i32`. The C `int` return is kept for fidelity; the executor ignores it. |
//! | `Queue { FFTask *head; FFTask *tail; }` intrusive FIFO | [`VecDeque<FFTask<T>>`] per priority; `push_back` / `pop_front` are `add_task` / `remove_task`. |
//! | `ThreadInfo { FFExecutor *e; pthread_t thread; }` + `pthread_create` | `Vec<JoinHandle<()>>` + [`std::thread::Builder`]; worker index = spawn order (C `ti - e->threads`). |
//! | `uint8_t *local_contexts` — one zeroed block of `FFMAX(thread_count, 1) * local_context_size` bytes; worker `i` uses slice `i * size .. (i+1) * size`, the main thread slice 0 | one zeroed `Vec<u8>` per worker (byte-identical to its C slice: a worker only ever touches its own slice, and the main thread only touches slice 0 when `thread_count == 0`, i.e. no workers exist) + `Mutex<Vec<u8>>` for the single-threaded drain path. |
//! | `AVMutex lock` / `AVCond cond` / `int die` | `Mutex<QueueState<T>>` (holding `die: bool`) / `Condvar`; crate-wide poison-tolerant `lock()`. |
//! | `bool recursive` | [`AtomicBool`] (Relaxed). |
//! | `av_mallocz` / `av_calloc` / `av_free` | [`av_mallocz`] / [`av_calloc`] *probes* (OOM policy, see below) + Rust ownership. |
//! | `av_cold` | `#[cold]`. |
//! | `ff_executor_free(FFExecutor **e)` | [`ff_executor_free`] takes `&mut Option<FFExecutor<T, U>>` and sets it to `None` (C `NULL`); [`Drop`] joins the workers. |
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * The crate root is `#![forbid(unsafe_code)]`; the port uses only safe
//!   `std::sync` primitives. `FFExecutor<T, U>` is `Send + Sync` for
//!   `T: Send`, `U: Send + Sync` — the same sharing the C API allows.
//! * C `ff_executor_alloc()` validates `!cb || !cb->user_data || !cb->run ||
//!   !cb->priorities`. The first three are value types in Rust (a struct, an
//!   `Arc`, a `fn` pointer — none can be null); only `priorities == 0` is
//!   checkable and is rejected. `priorities < 0` passes the C check but
//!   makes `av_calloc(priorities, sizeof(Queue))` overflow its `size_t`
//!   multiply and return NULL; the Rust port reproduces that outcome with
//!   `usize::try_from(..)?`.
//! * Allocation failure: C returns NULL from its three `av_calloc` calls.
//!   Rust `Vec` / `VecDeque` construction aborts on OOM, so each C
//!   allocation is first *probed* with `av_mallocz` / `av_calloc` (which
//!   honour the process-global `av_max_alloc` limit and return `None` on
//!   failure, exactly like C). This keeps `ff_executor_alloc()` total and
//!   lets tests inject OOM, matching the libavutil executor port.
//! * C `t->priority % priorities` with a negative `priority` is UB
//!   (out-of-bounds queue pointer). Rust panics (index out of bounds); the
//!   header contract (`priority >= 0`) is unchanged. The modulo itself
//!   wraps `priority >= priorities` (exercised by the C harness).
//! * C `ff_executor_free()` does not free tasks still queued (they leak);
//!   dropping the Rust executor drops the queues and therefore the queued
//!   tasks. Completed tasks are dropped after `run` returns (C: the callback
//!   owns the task memory — VVC recycles a preallocated array).
//! * C worker local contexts are slices of one block; the Rust port gives
//!   each worker its own zeroed `Vec<u8>` (see table). The bytes are
//!   identical; only the address layout differs.
//! * `thread_count < 0`: C spawns no workers (loop guard `0 < negative` is
//!   false) and leaves `e->thread_count == 0`, so the executor behaves
//!   single-threaded; `ff_executor_free` then skips mutex/cond destroy (a C
//!   leak). The Rust port reproduces the single-threaded behaviour;
//!   `Mutex` / `Condvar` drop implicitly.
//! * A `run` callback that panics unwinds out of the worker thread (C has no
//!   exceptions); the default hook reports it and [`Drop`]'s
//!   `JoinHandle::join` ignores the `Err`. In the single-threaded drain a
//!   panic leaves `recursive == true` (C cannot unwind); the executor is
//!   then stuck in "enqueue only" mode, matching the C field state.
//! * `ff_executor_free` is optional in Rust (dropping an executor joins the
//!   workers); C requires the explicit call.
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use rustmpeg_util::mem::{av_calloc, av_mallocz};

/// `FFTask` (executor.h): a task header plus the user payload.
///
/// C embeds `FFTask` as the first field of the user's struct and the `run`
/// callback casts the pointer back; Rust cannot do intrusive embedding, so
/// the payload is a field here and the callback receives `&mut T` instead of
/// a cast pointer. The C `next` link (the intrusive queue linkage) is
/// executor-internal and not exposed.
pub struct FFTask<T> {
    /// C `FFTask.priority` — must be `>= 0`; the executor queues the task
    /// at `priority % priorities` (C truncated remainder).
    pub priority: i32,
    /// The user task data (C: the enclosing struct that embeds `FFTask`).
    pub payload: T,
}

/// `FFTaskCallbacks` (executor.h): user data plus the `run` callback.
pub struct FFTaskCallbacks<T, U> {
    /// C `void *user_data`; the executor rejects NULL, impossible here.
    pub user_data: Arc<U>,
    /// C `int local_context_size`: bytes of per-worker local context handed
    /// to `run`. A negative C value overflows `av_calloc` -> NULL
    /// (unrepresentable as `usize`).
    pub local_context_size: usize,
    /// C `int priorities`: number of priority queues (>= 1; `0` is rejected
    /// by [`ff_executor_alloc`]). Task `priority` is taken modulo this.
    pub priorities: i32,
    /// C `int (*run)(FFTask *t, void *local_context, void *user_data)`.
    /// `local_context` is the worker's (or drain thread's) private
    /// `local_context_size`-byte slice. The C `int` return is kept for
    /// fidelity; the executor ignores it.
    pub run: fn(&mut T, &mut [u8], &U) -> i32,
}

/// C `Queue { FFTask *head; FFTask *tail; }` — one FIFO per priority level.
struct QueueState<T> {
    /// C `int die` (lives in `FFExecutor` in C, guarded by `lock`).
    die: bool,
    /// C `Queue *q` — `priorities` intrusive FIFO queues.
    tasks: Vec<VecDeque<FFTask<T>>>,
}

/// C `AVMutex lock` + `AVCond cond` + `int die`: the mutex protects the
/// queues and `die`.
struct TaskQueue<T> {
    state: Mutex<QueueState<T>>,
    cond: Condvar,
}

/// `FFExecutor` (executor.h). Opaque in C; a safe-Rust owner here.
pub struct FFExecutor<T: Send + 'static, U: Send + Sync + 'static> {
    cb: Arc<FFTaskCallbacks<T, U>>,
    /// C `int thread_count`: number of *spawned* workers (`0` =
    /// single-threaded). Starts at 0 (C `av_mallocz`) and counts successful
    /// spawns, so a negative `thread_count` argument leaves it 0.
    thread_count: i32,
    /// C `bool recursive`.
    recursive: AtomicBool,
    queue: Arc<TaskQueue<T>>,
    /// C `uint8_t *local_contexts` slice 0 (only used by the single-threaded
    /// drain path, i.e. when there are no workers).
    local_contexts: Mutex<Vec<u8>>,
    /// C `ThreadInfo *threads` (spawn order = worker index).
    threads: Vec<JoinHandle<()>>,
}

/// Poison-tolerant mutex lock (crate-wide convention, e.g.
/// `rustmpeg-util` `refstruct` / `slicethread`, `mpegpicture`,
/// `threadprogress`).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// C `remove_task()`: pop the head of one priority queue. C clears
/// `t->next` and, when the queue empties, `q->tail`; `VecDeque::pop_front`
/// is the safe-Rust equivalent.
fn remove_task<T>(q: &mut VecDeque<FFTask<T>>) -> Option<FFTask<T>> {
    q.pop_front()
}

/// C `add_task()`: append to the tail of one priority queue (C clears
/// `t->next` first). `VecDeque::push_back` is the safe-Rust equivalent.
fn add_task<T>(q: &mut VecDeque<FFTask<T>>, t: FFTask<T>) {
    q.push_back(t);
}

/// The queue scan of C `run_one_task()`: pop the head of the first non-empty
/// priority queue (`for (int i = 0; i < e->cb.priorities && !t; i++)`).
fn pop_task<T>(state: &mut QueueState<T>) -> Option<FFTask<T>> {
    for q in state.tasks.iter_mut() {
        if let Some(t) = remove_task(q) {
            return Some(t);
        }
    }
    None
}

/// C `run_one_task()`: run the highest-priority queued task, if any.
///
/// C unlocks `e->lock` around `cb->run` when `thread_count > 0` so that
/// concurrent `ff_executor_execute()` calls can enqueue while a task runs.
/// The Rust port never holds the queue lock across `run` (the guard is
/// dropped before the callback), which is the same semantics.
fn run_one_task<T, U>(
    queue: &TaskQueue<T>,
    cb: &FFTaskCallbacks<T, U>,
    lc: &mut [u8],
) -> bool
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    let task = {
        let mut state = lock(&queue.state);
        pop_task(&mut state)
    };
    if let Some(mut t) = task {
        (cb.run)(&mut t.payload, lc, &cb.user_data);
        return true;
    }
    false
}

/// C `executor_worker_task()`: one worker loop.
///
/// C computes `lc = e->local_contexts + (ti - e->threads) *
/// local_context_size` — worker `i`'s private slice. The Rust port passes
/// each worker its own zeroed `Vec<u8>` of the same length (see module
/// docs).
fn executor_worker_task<T, U>(
    queue: Arc<TaskQueue<T>>,
    cb: Arc<FFTaskCallbacks<T, U>>,
    mut local_context: Vec<u8>,
) where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    loop {
        let mut state = lock(&queue.state);
        if state.die {
            return;
        }
        // C: if (!run_one_task(e, lc)) ff_cond_wait(&e->cond, &e->lock);
        // The queue lock is dropped before `run` (C unlocks e->lock around
        // the callback).
        let task = pop_task(&mut state);
        match task {
            Some(mut t) => {
                drop(state);
                (cb.run)(&mut t.payload, &mut local_context, &cb.user_data);
            }
            None => {
                // No task in one loop.
                let _state = queue
                    .cond
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
    }
}

impl<T, U> FFExecutor<T, U>
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    /// `av_cold FFExecutor* ff_executor_alloc(const FFTaskCallbacks *cb, int thread_count)`.
    #[cold]
    pub fn alloc(cb: FFTaskCallbacks<T, U>, thread_count: i32) -> Option<Self> {
        // C: if (!cb || !cb->user_data || !cb->run || !cb->priorities)
        //    return NULL;
        // cb / user_data / run are value types in Rust and cannot be null;
        // only priorities == 0 is checkable.
        if cb.priorities == 0 {
            return None;
        }
        // C: e->q = av_calloc(e->cb.priorities, sizeof(Queue)) — a negative
        // priorities overflows the size_t multiply and av_calloc returns
        // NULL.
        let nqueues = usize::try_from(cb.priorities).ok()?;
        let local_context_size = cb.local_context_size;
        // C: av_calloc(FFMAX(thread_count, 1), ...).
        let local_count = usize::try_from(thread_count.max(1))
            .expect("thread_count.max(1) is positive");

        // OOM probes (see module docs): each C allocation is checked with the
        // av_mallocz / av_calloc policy (max_alloc_size, overflow) so that
        // ff_executor_alloc returns None instead of aborting.
        // e->local_contexts = av_calloc(FFMAX(thread_count, 1),
        //                              e->cb.local_context_size);
        av_mallocz(local_count.checked_mul(local_context_size)?)?;
        // e->q = av_calloc(e->cb.priorities, sizeof(Queue)) — C Queue is two
        // pointers.
        av_calloc(nqueues, 2 * std::mem::size_of::<usize>())?;
        // e->threads = av_calloc(FFMAX(thread_count, 1), sizeof(ThreadInfo))
        // — C ThreadInfo is { FFExecutor *, pthread_t } (two pointer-sized
        // words).
        av_mallocz(local_count.checked_mul(2 * std::mem::size_of::<usize>())?)?;

        let mut e = Self {
            cb: Arc::new(cb),
            thread_count: 0,
            recursive: AtomicBool::new(false),
            queue: Arc::new(TaskQueue {
                state: Mutex::new(QueueState {
                    die: false,
                    tasks: (0..nqueues).map(|_| VecDeque::new()).collect(),
                }),
                cond: Condvar::new(),
            }),
            local_contexts: Mutex::new(vec![0u8; local_context_size]),
            threads: Vec::new(),
        };

        // C: if (!thread_count) return e;
        if thread_count == 0 {
            return Some(e);
        }

        // C: has_lock = !ff_mutex_init(&e->lock, NULL);
        //    has_cond  = !ff_cond_init(&e->cond, NULL);
        //    if (!has_lock || !has_cond) goto free_executor;
        // Rust Mutex / Condvar cannot fail to initialize.

        // C: for (/* nothing */; e->thread_count < thread_count;
        //           e->thread_count++) {
        //        ThreadInfo *ti = e->threads + e->thread_count;
        //        ti->e = e;
        //        if (executor_thread_create(&ti->thread, NULL,
        //                                   executor_worker_task, ti))
        //            goto free_executor;
        //    }
        while e.thread_count < thread_count {
            let i = e.thread_count;
            let queue = Arc::clone(&e.queue);
            let cb = Arc::clone(&e.cb);
            // C: e->local_contexts + i * e->cb.local_context_size (zeroed).
            let local_context = vec![0u8; local_context_size];
            match std::thread::Builder::new()
                .name(format!("ff-executor-{i}"))
                .spawn(move || executor_worker_task(queue, cb, local_context))
            {
                Ok(handle) => {
                    e.threads.push(handle);
                    e.thread_count += 1;
                }
                // C: pthread_create failure -> goto free_executor: the
                // executor is freed (workers joined) and NULL returned.
                // Rust: returning None drops `e`, whose Drop signals die and
                // joins the already-spawned workers.
                Err(_) => return None,
            }
        }
        Some(e)
    }

    /// `void ff_executor_execute(FFExecutor *e, FFTask *t)`.
    pub fn execute(&self, t: Option<FFTask<T>>) {
        // C:
        //   if (e->thread_count) ff_mutex_lock(&e->lock);
        //   if (t) add_task(e->q + t->priority % e->cb.priorities, t);
        //   if (e->thread_count) {
        //       ff_cond_signal(&e->cond);
        //       ff_mutex_unlock(&e->lock);
        //   }
        {
            let mut state = lock(&self.queue.state);
            if let Some(t) = t {
                // C truncated int remainder; a negative priority is C UB
                // (out-of-bounds queue pointer) -> Rust panic (contract:
                // priority >= 0).
                let idx = t.priority % self.cb.priorities;
                let idx = usize::try_from(idx)
                    .expect("ff_executor_execute: task priority must be >= 0");
                add_task(&mut state.tasks[idx], t);
            }
            if self.thread_count != 0 {
                self.queue.cond.notify_one();
                return;
            }
        }

        // C: if (!e->thread_count || !HAVE_THREADS) { ... }
        // (Rust is always built with threads; the !HAVE_THREADS case is the
        // same single-threaded drain.)
        if self.recursive.load(Ordering::Relaxed) {
            return;
        }
        self.recursive.store(true, Ordering::Relaxed);
        {
            let mut lc = lock(&self.local_contexts);
            // C: while (run_one_task(e, e->local_contexts)) ;
            while run_one_task(&self.queue, &self.cb, lc.as_mut_slice()) {}
        }
        self.recursive.store(false, Ordering::Relaxed);
    }

    /// The C `thread_count` field: number of spawned workers (`0` =
    /// single-threaded). Rust-only accessor (C reads the struct field
    /// directly); useful for tests.
    #[must_use]
    pub fn thread_count(&self) -> i32 {
        self.thread_count
    }
}

impl<T, U> Drop for FFExecutor<T, U>
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    /// C `av_cold void executor_free(FFExecutor *e, const int has_lock, const int has_cond)`
    /// as called from `ff_executor_free` (`has_lock == has_cond == thread_count`).
    #[cold]
    fn drop(&mut self) {
        // C: if (e->thread_count) {
        //        ff_mutex_lock(&e->lock);
        //        e->die = 1;
        //        ff_cond_broadcast(&e->cond);
        //        ff_mutex_unlock(&e->lock);
        //        for (int i = 0; i < e->thread_count; i++)
        //            executor_thread_join(e->threads[i].thread, NULL);
        //    }
        if self.thread_count != 0 {
            let mut state = lock(&self.queue.state);
            state.die = true;
            self.queue.cond.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        // C: destroy cond / lock (only when has_cond / has_lock), free
        // threads / q / local_contexts / e. Rust: Mutex / Condvar drop
        // implicitly; the queues drop the queued tasks (C leaks them — see
        // module docs).
    }
}

/// `av_cold FFExecutor* ff_executor_alloc(const FFTaskCallbacks *callbacks, int thread_count)`.
///
/// Returns `None` when `cb.priorities == 0`, when `priorities < 0` (C
/// `av_calloc` overflow -> NULL; a negative C `local_context_size` is
/// unrepresentable as `usize`), on OOM (the `av_max_alloc` policy is
/// honoured), or when a worker thread cannot be spawned.
#[cold]
pub fn ff_executor_alloc<T, U>(
    cb: FFTaskCallbacks<T, U>,
    thread_count: i32,
) -> Option<FFExecutor<T, U>>
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    FFExecutor::alloc(cb, thread_count)
}

/// `av_cold void ff_executor_free(FFExecutor **executor)`: frees the
/// executor and sets the handle to `NULL` (`None`). A `None` handle (or a
/// handle to `None`) is a no-op, exactly like C.
#[cold]
pub fn ff_executor_free<T, U>(executor: &mut Option<FFExecutor<T, U>>)
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    // C: if (!executor || !*executor) return;
    //    thread_count = (*executor)->thread_count;
    //    executor_free(*executor, thread_count, thread_count);
    //    *executor = NULL;
    // Rust: setting to None runs Drop (die + join + free).
    *executor = None;
}

/// `void ff_executor_execute(FFExecutor *e, FFTask *t)`: queue `t` (or just
/// wake one worker when `None`) and, without worker threads, drain every
/// queued task.
pub fn ff_executor_execute<T, U>(e: &FFExecutor<T, U>, t: Option<FFTask<T>>)
where
    T: Send + 'static,
    U: Send + Sync + 'static,
{
    e.execute(t);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop_run(_t: &mut u32, _lc: &mut [u8], _u: &()) -> i32 {
        0
    }

    fn cb(priorities: i32) -> FFTaskCallbacks<u32, ()> {
        FFTaskCallbacks {
            user_data: Arc::new(()),
            local_context_size: 0,
            priorities,
            run: noop_run,
        }
    }

    #[test]
    fn queue_helpers_fifo_and_priority_scan() {
        let mut q: VecDeque<FFTask<u32>> = VecDeque::new();
        assert!(remove_task(&mut q).is_none());
        add_task(&mut q, FFTask { priority: 0, payload: 1 });
        add_task(&mut q, FFTask { priority: 0, payload: 2 });
        assert_eq!(remove_task(&mut q).unwrap().payload, 1);
        assert_eq!(remove_task(&mut q).unwrap().payload, 2);
        assert!(remove_task(&mut q).is_none());

        let mut state = QueueState {
            die: false,
            tasks: vec![VecDeque::new(), VecDeque::new(), VecDeque::new()],
        };
        add_task(&mut state.tasks[2], FFTask { priority: 0, payload: 30 });
        add_task(&mut state.tasks[0], FFTask { priority: 0, payload: 10 });
        add_task(&mut state.tasks[1], FFTask { priority: 0, payload: 20 });
        assert_eq!(pop_task(&mut state).unwrap().payload, 10);
        assert_eq!(pop_task(&mut state).unwrap().payload, 20);
        assert_eq!(pop_task(&mut state).unwrap().payload, 30);
        assert!(pop_task(&mut state).is_none());
    }

    #[test]
    fn alloc_validation() {
        // C: !cb->priorities -> NULL.
        assert!(ff_executor_alloc(cb(0), 0).is_none());
        // C: av_calloc(negative, ...) overflows -> NULL.
        assert!(ff_executor_alloc(cb(-1), 0).is_none());
        // C: a valid config allocates.
        let mut e = ff_executor_alloc(cb(1), 0);
        assert_eq!(e.as_ref().expect("executor").thread_count(), 0);
        ff_executor_free(&mut e);
        assert!(e.is_none());
        // C: ff_executor_free(NULL) / ff_executor_free(&NULL) are no-ops.
        ff_executor_free::<u32, ()>(&mut None);
    }

    #[test]
    fn single_threaded_runs_and_recursion_guard() {
        struct Ctx {
            log: Mutex<Vec<u32>>,
            exec: Mutex<Option<Arc<FFExecutor<u32, Ctx>>>>,
        }

        fn run(t: &mut u32, _lc: &mut [u8], u: &Ctx) -> i32 {
            u.log.lock().unwrap().push(*t);
            if *t == 1 {
                let e = u.exec.lock().unwrap().clone().expect("executor");
                // Nested execute: the recursion guard must only enqueue.
                ff_executor_execute(&e, Some(FFTask { priority: 0, payload: 2 }));
            }
            0
        }

        let ctx = Arc::new(Ctx {
            log: Mutex::new(Vec::new()),
            exec: Mutex::new(None),
        });
        let executor = Arc::new(
            ff_executor_alloc(
                FFTaskCallbacks {
                    user_data: Arc::clone(&ctx),
                    local_context_size: 0,
                    priorities: 1,
                    run,
                },
                0,
            )
            .expect("executor"),
        );
        *ctx.exec.lock().unwrap() = Some(Arc::clone(&executor));

        ff_executor_execute(&executor, Some(FFTask { priority: 0, payload: 1 }));
        // Without the guard task 2 would run inside task 1's callback.
        assert_eq!(*ctx.log.lock().unwrap(), vec![1, 2]);
    }

    #[test]
    fn send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FFExecutor<u32, ()>>();
        assert_send_sync::<FFTask<u32>>();
    }
}
