//! `libavcodec/threadprogress.c` (+ `threadprogress.h`, `pthread_internal.h`)
//! port — the frame-threading progress notification primitive.
//!
//! `ThreadProgress` is an API to notify other threads about progress of any
//! kind, as long as it can be packaged into an `int` and is consistent with
//! the natural ordering of integers (C header doc). Each initialized
//! `ThreadProgress` is in one of two modes:
//!
//! * *no-op* (`init_mode == 0`): `progress` is `INT_MAX`, so
//!   [`ThreadProgress::ff_thread_progress_report`] and
//!   [`ThreadProgress::ff_thread_progress_await`] always early-return. Used
//!   for non-frame-threading.
//! * *ordinary* (`init_mode != 0`): `progress` is `-1`, and `report`/`await`
//!   perform the actual notification/wait.
//!
//! The mode is *not* checked by `report`/`await` — it is encoded entirely in
//! the initial `progress` value (faithful to C).
//!
//! # C -> Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `atomic_int progress` | [`AtomicI32`] (relaxed load / release store / acquire load — the same orderings as C) |
//! | `unsigned init` | [`AtomicU32`] (0 = no-op, 2 = ordinary: the mutex+cond count stored by `ff_pthread_init`) |
//! | `AVMutex progress_mutex` | [`Mutex<()>`] |
//! | `AVCond progress_cond` | [`Condvar`] |
//! | `av_cold` | [`#[cold]`] |
//! | `DEFINE_OFFSET_ARRAY(...)` | [`THREAD_PROGRESS_OFFSETS`] (Rust-layout offsets, see below) |
//! | `ff_pthread_init`/`ff_pthread_free` (pthread.c) | *not ported* — `Mutex`/`Condvar` init/destroy implicitly; `init` stores the C count (2) |
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * The crate root is `#![forbid(unsafe_code)]`; the port uses only safe
//!   `std::sync` primitives. `ThreadProgress` is therefore `Send + Sync`
//!   (auto traits), matching the C usage (shared across worker threads).
//! * `ff_pthread_init`/`ff_pthread_free` (libavcodec/pthread.c) are not ported
//!   here (pthread.c is a separate PENDING module). Rust `Mutex`/`Condvar`
//!   cannot fail to initialize and need no explicit destruction, so
//!   [`ThreadProgress::ff_thread_progress_init`] always returns 0 and
//!   [`ThreadProgress::ff_thread_progress_destroy`] only zeroes `init` (C's
//!   `ff_pthread_free` zeroes `init` and destroys the first `init`
//!   mutexes+conds).
//! * C's `ff_pthread_init` returns an *uninitialized* `err` when all pthread
//!   inits succeed (upstream UB); in practice it is 0 from the last successful
//!   `pthread_cond_init`. The Rust port returns 0 deterministically.
//! * Rust `Mutex::lock` can fail with `PoisonError` if a thread panics while
//!   holding the lock (C has no equivalent). The crate-wide convention
//!   (`rustmpeg-util` `refstruct`/`slicethread`, `mpegpicture`) is
//!   poison-tolerant: `unwrap_or_else(PoisonError::into_inner)`.
//! * [`ThreadProgress::ff_thread_progress_reset`] reads `pro->init`
//!   non-atomically in C; the Rust port uses `AtomicU32::load(Relaxed)`. C
//!   requires reset to be called only when the progress is not in use by any
//!   thread, so there is no race to synchronize.
//! * [`THREAD_PROGRESS_OFFSETS`] mirrors the C `DEFINE_OFFSET_ARRAY` table,
//!   but its values are *Rust* layout offsets (`core::mem::offset_of!`), not
//!   C ABI offsets. It is kept for structural fidelity only; nothing in this
//!   port consumes it (the C consumer, `ff_pthread_init`/`ff_pthread_free`, is
//!   not ported).
//! * [`Default`] is C `memset(0)`: `progress = 0`, `init = 0`. A zeroed
//!   `ThreadProgress` is *not* initialized; `ff_thread_progress_init` must be
//!   called before use. `ff_thread_progress_destroy` may be called on a
//!   never-initialized zeroed struct (C header contract).
//! * Upstream property (not a porting bug): `ff_thread_progress_report`
//!   stores `n` unconditionally once the relaxed fast-path check passes, so
//!   two *concurrent* reporters with non-monotonic values can leave a lower
//!   value in `progress` (the mutex serializes the stores but not the
//!   fast-path loads). Upstream callers report monotonically from a single
//!   thread. Ported literally.
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

#![allow(clippy::cast_possible_truncation)] // offset_of!() as u32

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

/// `THREAD_SENTINEL` (`pthread_internal.h`): 0. Forbids putting a
/// mutex/condition variable at the front of an offset array.
pub const THREAD_SENTINEL: u32 = 0;

/// `thread_progress_offsets` — the `DEFINE_OFFSET_ARRAY(ThreadProgress,
/// thread_progress, init, (offsetof(ThreadProgress, progress_mutex)),
/// (offsetof(ThreadProgress, progress_cond)))` table from threadprogress.c.
///
/// C layout: `{ offsetof(ThreadProgress, init), offsetof(ThreadProgress,
/// progress_mutex), THREAD_SENTINEL, offsetof(ThreadProgress, progress_cond),
/// THREAD_SENTINEL }`, consumed by `ff_pthread_init`/`ff_pthread_free`
/// (pthread.c) to initialize/destroy the mutex+cond in place. The values here
/// are Rust layout offsets (see module docs); the table is not consumed by
/// anything in this port.
pub const THREAD_PROGRESS_OFFSETS: [u32; 5] = [
    core::mem::offset_of!(ThreadProgress, init) as u32,
    core::mem::offset_of!(ThreadProgress, progress_mutex) as u32,
    THREAD_SENTINEL,
    core::mem::offset_of!(ThreadProgress, progress_cond) as u32,
    THREAD_SENTINEL,
];

/// `ThreadProgress` (threadprogress.h): progress notification for frame
/// threading. Treat as opaque (C header contract).
pub struct ThreadProgress {
    /// C `atomic_int progress`.
    progress: AtomicI32,
    /// C `unsigned init` (0 = no-op mode; nonzero = ordinary mode; C stores
    /// the initialized mutex+cond count, i.e. 2, via `ff_pthread_init`).
    init: AtomicU32,
    /// C `AVMutex progress_mutex`.
    progress_mutex: Mutex<()>,
    /// C `AVCond progress_cond`.
    progress_cond: Condvar,
}

impl Default for ThreadProgress {
    /// C `memset(0)`: `progress = 0`, `init = 0`. **`ff_thread_progress_init`
    /// must be called before use** (a zeroed struct is not initialized).
    fn default() -> Self {
        Self {
            progress: AtomicI32::new(0),
            init: AtomicU32::new(0),
            progress_mutex: Mutex::new(()),
            progress_cond: Condvar::new(),
        }
    }
}

impl ThreadProgress {
    /// `av_cold int ff_thread_progress_init(ThreadProgress *pro, int
    /// init_mode)`.
    ///
    /// `atomic_init(&pro->progress, init_mode ? -1 : INT_MAX)`, then (C
    /// `HAVE_THREADS`): if `init_mode != 0`, `ff_pthread_init()` initializes
    /// the mutex+cond and stores their count (2) into `pro->init`; otherwise
    /// `pro->init = 0`. Always returns 0 (Rust `Mutex`/`Condvar` cannot fail
    /// to initialize).
    #[cold]
    pub fn ff_thread_progress_init(&mut self, init_mode: i32) -> i32 {
        // atomic_init(&pro->progress, init_mode ? -1 : INT_MAX);
        self.progress.store(
            if init_mode != 0 { -1 } else { i32::MAX },
            Ordering::Relaxed,
        );
        // C (HAVE_THREADS): init_mode != 0 -> ff_pthread_init() stores 2
        // (mutex + cond) into pro->init and returns 0; else pro->init = 0.
        self.init
            .store(if init_mode != 0 { 2 } else { 0 }, Ordering::Relaxed);
        0
    }

    /// `av_cold void ff_thread_progress_destroy(ThreadProgress *pro)`.
    ///
    /// C's `ff_pthread_free` zeroes `pro->init` and destroys the first
    /// `init` mutexes+conds. Rust `Mutex`/`Condvar` drop implicitly, so only
    /// the `init` zeroing is reproduced. May be called on a never-initialized
    /// zeroed struct (C header contract).
    #[cold]
    pub fn ff_thread_progress_destroy(&mut self) {
        self.init.store(0, Ordering::Relaxed);
    }

    /// `ff_thread_progress_reset()` (static inline in threadprogress.h).
    ///
    /// `atomic_init(&pro->progress, pro->init ? -1 : INT_MAX)`. Must only be
    /// called when the progress is not in use by any thread (no thread may be
    /// waiting via `ff_thread_progress_await`).
    #[inline]
    pub fn ff_thread_progress_reset(&mut self) {
        // atomic_init(&pro->progress, pro->init ? -1 : INT_MAX);
        let v = if self.init.load(Ordering::Relaxed) != 0 {
            -1
        } else {
            i32::MAX
        };
        self.progress.store(v, Ordering::Relaxed);
    }

    /// `void ff_thread_progress_report(ThreadProgress *pro, int n)`.
    ///
    /// No-op once `progress >= n` (relaxed load). Otherwise locks the mutex,
    /// stores `n` (release) and broadcasts the condition. Later calls with
    /// lower values have no effect (see module docs for the concurrent
    /// non-monotonic caveat).
    pub fn ff_thread_progress_report(&self, n: i32) {
        if self.progress.load(Ordering::Relaxed) >= n {
            return;
        }

        let _guard = lock(&self.progress_mutex);
        self.progress.store(n, Ordering::Release);
        self.progress_cond.notify_all();
    }

    /// `void ff_thread_progress_await(const ThreadProgress *pro_c, int n)`.
    ///
    /// No-op once `progress >= n` (acquire load). Otherwise locks the mutex
    /// and waits on the condition until `progress >= n` (relaxed load in the
    /// loop). C casts away `const` because it only reads `progress` and
    /// leaves the object as it found it; Rust's `&self` + `Mutex` interior
    /// mutability is the safe equivalent.
    pub fn ff_thread_progress_await(&self, n: i32) {
        if self.progress.load(Ordering::Acquire) >= n {
            return;
        }

        let mut guard = lock(&self.progress_mutex);
        while self.progress.load(Ordering::Relaxed) < n {
            guard = self
                .progress_cond
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// The raw progress counter (C `atomic_load(&pro->progress, ...)`;
    /// tests/debugging).
    #[must_use]
    pub fn progress(&self) -> i32 {
        self.progress.load(Ordering::Relaxed)
    }

    /// The mode flag (C `pro->init`; tests/debugging). 0 = no-op mode,
    /// nonzero = ordinary mode.
    #[must_use]
    pub fn init(&self) -> u32 {
        self.init.load(Ordering::Relaxed)
    }
}

/// Poison-tolerant mutex lock (crate-wide convention, e.g.
/// `rustmpeg-util` `refstruct`/`slicethread`, `mpegpicture`).
fn lock(m: &Mutex<()>) -> MutexGuard<'_, ()> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_machine_matches_c() {
        // memset(0)
        let mut pro = ThreadProgress::default();
        assert_eq!(pro.progress(), 0);
        assert_eq!(pro.init(), 0);

        // no-op mode
        assert_eq!(pro.ff_thread_progress_init(0), 0);
        assert_eq!(pro.progress(), i32::MAX);
        assert_eq!(pro.init(), 0);
        pro.ff_thread_progress_report(5);
        assert_eq!(pro.progress(), i32::MAX);
        pro.ff_thread_progress_await(5); // must not block
        pro.ff_thread_progress_reset();
        assert_eq!(pro.progress(), i32::MAX);
        pro.ff_thread_progress_destroy();
        assert_eq!(pro.init(), 0);

        // ordinary mode
        assert_eq!(pro.ff_thread_progress_init(1), 0);
        assert_eq!(pro.progress(), -1);
        assert_eq!(pro.init(), 2);
        pro.ff_thread_progress_report(5);
        assert_eq!(pro.progress(), 5);
        pro.ff_thread_progress_report(3); // lower: no effect
        assert_eq!(pro.progress(), 5);
        pro.ff_thread_progress_report(7);
        assert_eq!(pro.progress(), 7);
        pro.ff_thread_progress_await(7); // fast path
        pro.ff_thread_progress_reset();
        assert_eq!(pro.progress(), -1);
        pro.ff_thread_progress_destroy();
        assert_eq!(pro.init(), 0);
    }

    #[test]
    fn destroy_on_zeroed_is_safe() {
        let mut pro = ThreadProgress::default();
        pro.ff_thread_progress_destroy();
        assert_eq!(pro.init(), 0);
        assert_eq!(pro.progress(), 0);
    }

    #[test]
    fn send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ThreadProgress>();
    }
}
