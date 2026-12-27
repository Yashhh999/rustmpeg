//! Oracle tests for the `libavcodec/executor.c` + `executor.h` (release/9.1)
//! port: [`rustmpeg_codecs_video::executor`].
//!
//! # Oracles
//!
//! * **Primary: gcc-compiled C harness** (`oracle_video_executor/c_harness.hex`).
//!   `executor.c` has no upstream unit test and no ffmpeg CLI surface (it is
//!   the internal VVC scheduling primitive, `libavcodec/vvc/thread.c`'s task
//!   pool). The fixture is the stdout of a C program that `#include`s the
//!   **verbatim** release/9.1 `libavcodec/executor.c` from the FFmpeg source
//!   tree, compiled with msys2 ucrt64 gcc:
//!
//!   ```text
//!   gcc -O2 -I harness_include -I ffmpeg-src -I ffmpeg-src/libavcodec \
//!       executor_harness.c -o executor_harness.exe -lpthread
//!   ```
//!
//!   `harness_include/config.h` (shipped next to the harness source) forces
//!   `HAVE_THREADS=1` / `HAVE_PTHREADS=1` so the real pthread path is used —
//!   the FFmpeg tree's own `config.h` was configured for Windows w32threads.
//!   `libavutil/mem.h` only declares `av_malloc`/`av_mallocz`/`av_calloc`/
//!   `av_free`; the harness provides faithful stubs of the FFmpeg 9.1
//!   semantics `executor.c` relies on (zeroed memory, `av_malloc(0)` ->
//!   1-byte block, `av_calloc` size overflow -> NULL). The exact harness
//!   source is shipped as `oracle_video_executor/executor_harness.c`.
//!
//!   The harness exercises: alloc validation (NULL cb / user_data / run,
//!   priorities=0), single-threaded strict-priority + FIFO ordering,
//!   `priority % priorities` wrapping, the recursion guard, per-thread local
//!   context persistence, worker-thread execution (deterministic facts only:
//!   counts, per-thread local-context stability, exactly-once, "never on the
//!   submitting thread"), negative `thread_count`, the ignored `run` return
//!   value, and the C `sizeof`/`offsetof` ABI. The Rust tests replay the
//!   identical scenarios and compare the transcripts byte-for-byte.
//!
//! * **Live ffmpeg/ffprobe** (`live_ffmpeg_oracle`): walks `PATH` (honouring
//!   `ORACLE_FFMPEG`), skips any binary whose `-version` mentions
//!   `rustmpeg`, and when a 9.1 build is found verifies that it contains the
//!   `vvc` decoder — the executor's only consumer. `executor.c` has no CLI
//!   surface, so no behavioral comparison is possible; the C harness is the
//!   oracle (same precedent as the libavutil executor port in
//!   `rustmpeg-util/tests/oracle_util_batch11.rs`).
//!
//! * **OOM policy** (`alloc_oom`): the process-global `av_max_alloc` limit is
//!   honoured by the `av_mallocz`/`av_calloc` probes, exactly like C's
//!   `av_calloc` returning NULL.
//!
//! # C-only checks pinned by the fixture
//!
//! `ff_executor_alloc(NULL, ..)`, `cb.user_data = NULL` and `cb.run = NULL`
//! are unrepresentable in Rust (value types: struct / `Arc` / `fn` pointer).
//! The C harness verifies them; the Rust replay emits the same transcript
//! lines from pinned constants (the Rust type system is the guarantee).

use rustmpeg_codecs_video::executor::FFTask;
use rustmpeg_codecs_video::executor::FFTaskCallbacks;
use rustmpeg_codecs_video::executor::FFExecutor;
use rustmpeg_codecs_video::executor::ff_executor_alloc;
use rustmpeg_codecs_video::executor::ff_executor_execute;
use rustmpeg_codecs_video::executor::ff_executor_free;
use rustmpeg_util::mem::av_max_alloc;
use rustmpeg_util::mem::av_max_alloc_get;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// `av_max_alloc` is process-global (like upstream); every test in this file
/// that touches it takes the lock so OOM injection cannot leak into a
/// concurrent test.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets `av_max_alloc` and restores the previous value on drop.
struct MaxAllocGuard {
    old: usize,
}

impl MaxAllocGuard {
    fn set(limit: usize) -> Self {
        let old = av_max_alloc_get();
        av_max_alloc(limit);
        Self { old }
    }
}

impl Drop for MaxAllocGuard {
    fn drop(&mut self) {
        av_max_alloc(self.old);
    }
}

fn unhex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| c.is_ascii_hexdigit()).collect();
    b.chunks(2)
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap() as u8;
            let lo = (c[1] as char).to_digit(16).unwrap() as u8;
            (hi << 4) | lo
        })
        .collect()
}

// ===========================================================================
// C-harness transcript replay
// ===========================================================================

/// The C `sizeof`/`offsetof` ABI dump (x86-64), pinned by the gcc-compiled
/// harness fixture. The Rust port does not reproduce the C layout (it is a
/// safe-Rust owner), so these are asserted as documented C facts.
const C_ABI: &str = "\
abi sizeof_FFTask 16
abi sizeof_FFTaskCallbacks 24
abi sizeof_Queue 16
abi sizeof_ThreadInfo 16
abi offsetof_FFTask_next 0
abi offsetof_FFTask_priority 8
abi offsetof_FFTaskCallbacks_user_data 0
abi offsetof_FFTaskCallbacks_local_context_size 8
abi offsetof_FFTaskCallbacks_priorities 12
abi offsetof_FFTaskCallbacks_run 16
abi offsetof_ThreadInfo_e 0
abi offsetof_ThreadInfo_thread 8
abi offsetof_Queue_head 0
abi offsetof_Queue_tail 8
";

/// C-only alloc-validation results (NULL cb / user_data / run are
/// unrepresentable in Rust; the C harness verifies them).
const C_ALLOC_NULL: &str = "\
alloc null_cb 1
alloc null_userdata 1
alloc null_run 1
";

struct OrderTask {
    id: i32,
}

struct OrderCtx {
    log: Mutex<Vec<i32>>,
    exec: Mutex<Option<Arc<FFExecutor<OrderTask, OrderCtx>>>>,
}

fn order_run(t: &mut OrderTask, _lc: &mut [u8], u: &OrderCtx) -> i32 {
    u.log.lock().unwrap().push(t.id);
    if t.id == 100 {
        let e = u.exec.lock().unwrap().clone().expect("executor");
        // Nested executes: the recursion guard must only enqueue; the outer
        // drain loop runs them after this callback returns.
        for (id, prio) in [
            (101, 3),
            (102, 0),
            (103, 1),
            (104, 7),    // 7 % 4 = 3
            (105, 4),    // 4 % 4 = 0
            (106, 1000), // 1000 % 4 = 0
        ] {
            ff_executor_execute(
                &e,
                Some(FFTask {
                    priority: prio,
                    payload: OrderTask { id },
                }),
            );
        }
        ff_executor_execute(&e, None); // wake: drains nothing here
    }
    0
}

fn scenario_order(out: &mut String) {
    let ctx = Arc::new(OrderCtx {
        log: Mutex::new(Vec::new()),
        exec: Mutex::new(None),
    });
    let executor = Arc::new(
        ff_executor_alloc(
            FFTaskCallbacks {
                user_data: Arc::clone(&ctx),
                local_context_size: 0,
                priorities: 4,
                run: order_run,
            },
            0,
        )
        .expect("executor"),
    );
    *ctx.exec.lock().unwrap() = Some(Arc::clone(&executor));

    ff_executor_execute(
        &executor,
        Some(FFTask {
            priority: 1,
            payload: OrderTask { id: 100 },
        }),
    );
    // Expected: 100, then q0:102,105,106 q1:103 q3:101,104
    out.push_str("order seq");
    for (i, id) in ctx.log.lock().unwrap().iter().enumerate() {
        out.push_str(if i == 0 { " " } else { "," });
        out.push_str(&id.to_string());
    }
    out.push('\n');
    ff_executor_execute(&executor, None); // empty drain: no-op
    out.push_str(&format!(
        "order null_execute_noop {}\n",
        usize::from(ctx.log.lock().unwrap().len() == 7)
    ));
    drop(executor);
}

struct LcTask {
    id: i32,
}

struct LcCtx {
    size: usize,
    seen: Mutex<Vec<(i32, i32)>>,
}

fn lc_run(t: &mut LcTask, lc: &mut [u8], u: &LcCtx) -> i32 {
    let seen = if u.size > 0 { lc[0] as i32 } else { -1 };
    u.seen.lock().unwrap().push((t.id, seen));
    if u.size > 0 {
        lc[0] = (t.id * 3 + 1) as u8;
    }
    0
}

fn scenario_lc(out: &mut String) {
    let ctx = Arc::new(LcCtx {
        size: 4,
        seen: Mutex::new(Vec::new()),
    });
    let mut executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::clone(&ctx),
            local_context_size: 4,
            priorities: 1,
            run: lc_run,
        },
        0,
    );
    for i in 0..4 {
        ff_executor_execute(
            executor.as_ref().unwrap(),
            Some(FFTask {
                priority: 0,
                payload: LcTask { id: i },
            }),
        );
    }
    ff_executor_free(&mut executor);
    for (id, seen) in ctx.seen.lock().unwrap().iter() {
        out.push_str(&format!("lc id {id} seen {seen}\n"));
    }

    // local_context_size = 0: av_calloc(1, 0) -> 1-byte block, alloc ok.
    let ctx0 = Arc::new(LcCtx {
        size: 0,
        seen: Mutex::new(Vec::new()),
    });
    let mut executor0 = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::clone(&ctx0),
            local_context_size: 0,
            priorities: 1,
            run: lc_run,
        },
        0,
    );
    out.push_str(&format!(
        "lc zero_size_alloc {}\n",
        usize::from(executor0.is_some())
    ));
    if let Some(ref mut e) = executor0 {
        ff_executor_execute(
            e,
            Some(FFTask {
                priority: 0,
                payload: LcTask { id: 9 },
            }),
        );
    }
    ff_executor_free(&mut executor0);
    for (id, seen) in ctx0.seen.lock().unwrap().iter() {
        out.push_str(&format!("lc id {id} seen {seen}\n"));
    }
}

struct RecTask {
    id: i32,
}

struct RecCtx {
    log: Mutex<Vec<&'static str>>,
    exec: Mutex<Option<Arc<FFExecutor<RecTask, RecCtx>>>>,
}

fn rec_run(t: &mut RecTask, _lc: &mut [u8], u: &RecCtx) -> i32 {
    if t.id == 0 {
        u.log.lock().unwrap().push("A-start");
        let e = u.exec.lock().unwrap().clone().expect("executor");
        ff_executor_execute(
            &e,
            Some(FFTask {
                priority: 0,
                payload: RecTask { id: 1 },
            }),
        );
        u.log.lock().unwrap().push("A-end");
    } else {
        u.log.lock().unwrap().push("B");
    }
    0
}

fn scenario_rec(out: &mut String) {
    let ctx = Arc::new(RecCtx {
        log: Mutex::new(Vec::new()),
        exec: Mutex::new(None),
    });
    let executor = Arc::new(
        ff_executor_alloc(
            FFTaskCallbacks {
                user_data: Arc::clone(&ctx),
                local_context_size: 0,
                priorities: 1,
                run: rec_run,
            },
            0,
        )
        .expect("executor"),
    );
    *ctx.exec.lock().unwrap() = Some(Arc::clone(&executor));
    ff_executor_execute(
        &executor,
        Some(FFTask {
            priority: 0,
            payload: RecTask { id: 0 },
        }),
    );
    // Without the guard: A-start, B, A-end. With it: A-start, A-end, B.
    for marker in ctx.log.lock().unwrap().iter() {
        out.push_str("rec ");
        out.push_str(marker);
        out.push('\n');
    }
    drop(executor);
}

struct MtTask {
    id: i32,
}

struct MtCtx {
    main: ThreadId,
    total: AtomicUsize,
    ran_on_main: AtomicUsize,
    lc_stable: AtomicBool,
    all_once: AtomicBool,
    seen: Mutex<Vec<bool>>,
    pending: Mutex<usize>,
    done: Condvar,
}

thread_local! {
    static MY_LC: std::cell::RefCell<Option<usize>> = const { std::cell::RefCell::new(None) };
}

fn mt_run(t: &mut MtTask, lc: &mut [u8], u: &MtCtx) -> i32 {
    let my_lc = lc.as_ptr() as usize;
    MY_LC.with(|cell| {
        let mut cell = cell.borrow_mut();
        match *cell {
            None => *cell = Some(my_lc),
            Some(prev) if prev != my_lc => {
                u.lc_stable.store(false, Ordering::SeqCst);
            }
            _ => {}
        }
    });
    if std::thread::current().id() == u.main {
        u.ran_on_main.fetch_add(1, Ordering::SeqCst);
    }
    {
        let mut seen = u.seen.lock().unwrap_or_else(|e| e.into_inner());
        let id = t.id as usize;
        if id < seen.len() {
            if seen[id] {
                u.all_once.store(false, Ordering::SeqCst);
            }
            seen[id] = true;
        }
    }
    u.total.fetch_add(1, Ordering::SeqCst);
    let mut pending = u.pending.lock().unwrap_or_else(|e| e.into_inner());
    *pending -= 1;
    if *pending == 0 {
        u.done.notify_one();
    }
    0
}

fn scenario_mt(out: &mut String) {
    let ctx = Arc::new(MtCtx {
        main: std::thread::current().id(),
        total: AtomicUsize::new(0),
        ran_on_main: AtomicUsize::new(0),
        lc_stable: AtomicBool::new(true),
        all_once: AtomicBool::new(true),
        seen: Mutex::new(vec![false; 64]),
        pending: Mutex::new(64),
        done: Condvar::new(),
    });
    let mut executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::clone(&ctx),
            local_context_size: 8,
            priorities: 2,
            run: mt_run,
        },
        2,
    );
    out.push_str(&format!(
        "mt alloc {}\n",
        usize::from(executor.is_some())
    ));
    let e = executor.as_ref().expect("executor");
    for i in 0..64 {
        ff_executor_execute(
            e,
            Some(FFTask {
                priority: i % 2,
                payload: MtTask { id: i },
            }),
        );
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut pending = ctx.pending.lock().unwrap_or_else(|e| e.into_inner());
    while *pending > 0 {
        assert!(
            Instant::now() < deadline,
            "worker threads did not run the tasks"
        );
        pending = ctx
            .done
            .wait_timeout(pending, Duration::from_millis(10))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(pending);

    out.push_str(&format!("mt total {}\n", ctx.total.load(Ordering::SeqCst)));
    out.push_str(&format!(
        "mt ran_on_main {}\n",
        ctx.ran_on_main.load(Ordering::SeqCst)
    ));
    out.push_str(&format!(
        "mt lc_stable {}\n",
        usize::from(ctx.lc_stable.load(Ordering::SeqCst))
    ));
    out.push_str(&format!(
        "mt all_once {}\n",
        usize::from(ctx.all_once.load(Ordering::SeqCst))
    ));
    ff_executor_free(&mut executor); // joins the workers
    out.push_str("mt free_ok 1\n");
}

struct NegCtx {
    n: AtomicUsize,
}

fn neg_run(_t: &mut (), _lc: &mut [u8], u: &NegCtx) -> i32 {
    u.n.fetch_add(1, Ordering::SeqCst);
    0
}

fn scenario_neg(out: &mut String) {
    let ctx = Arc::new(NegCtx {
        n: AtomicUsize::new(0),
    });
    // C: FFMAX(-3, 1) = 1 for the allocations; the spawn loop guard
    // (0 < -3) is false, so no workers spawn and e->thread_count stays 0:
    // the executor behaves single-threaded.
    let mut executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::clone(&ctx),
            local_context_size: 0,
            priorities: 1,
            run: neg_run,
        },
        -3,
    );
    out.push_str(&format!(
        "neg alloc {}\n",
        usize::from(executor.is_some())
    ));
    let e = executor.as_ref().expect("executor");
    assert_eq!(e.thread_count(), 0, "C e->thread_count stays 0");
    ff_executor_execute(e, Some(FFTask { priority: 0, payload: () }));
    out.push_str(&format!("neg ran {}\n", ctx.n.load(Ordering::SeqCst)));
    ff_executor_free(&mut executor);
    out.push_str("neg free_ok 1\n");
}

fn ret_run(_t: &mut (), _lc: &mut [u8], n: &AtomicUsize) -> i32 {
    n.fetch_add(1, Ordering::SeqCst);
    42 // the executor must ignore the C int return
}

fn scenario_retval(out: &mut String) {
    let n = Arc::new(AtomicUsize::new(0));
    let mut executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::clone(&n),
            local_context_size: 0,
            priorities: 1,
            run: ret_run,
        },
        0,
    );
    ff_executor_execute(
        executor.as_ref().unwrap(),
        Some(FFTask { priority: 0, payload: () }),
    );
    ff_executor_execute(
        executor.as_ref().unwrap(),
        Some(FFTask { priority: 0, payload: () }),
    );
    out.push_str(&format!(
        "retval ignored {}\n",
        usize::from(n.load(Ordering::SeqCst) == 2)
    ));
    ff_executor_free(&mut executor);
}

/// Replay every C-harness scenario in Rust and compare the transcript
/// byte-for-byte against the gcc-compiled release/9.1 `executor.c` fixture.
#[test]
fn c_harness_transcript_matches() {
    let _g = lock();
    let mut out = String::new();
    out.push_str("harness executor.c release/9.1 HAVE_THREADS=1\n");
    out.push_str(C_ABI);
    out.push_str(C_ALLOC_NULL);

    // alloc validation (the Rust-testable subset).
    let noop = |_t: &mut (), _lc: &mut [u8], _u: &()| 0;
    let cb_zero = FFTaskCallbacks {
        user_data: Arc::new(()),
        local_context_size: 0,
        priorities: 0,
        run: noop,
    };
    out.push_str(&format!(
        "alloc zero_priorities {}\n",
        usize::from(ff_executor_alloc(cb_zero, 0).is_none())
    ));
    let mut executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::new(()),
            local_context_size: 0,
            priorities: 1,
            run: noop,
        },
        0,
    );
    out.push_str(&format!(
        "alloc ok {}\n",
        usize::from(executor.is_some())
    ));
    ff_executor_free(&mut executor);
    out.push_str(&format!(
        "alloc freed_null {}\n",
        usize::from(executor.is_none())
    ));
    ff_executor_free::<(), ()>(&mut None); // C: ff_executor_free(&NULL) no-op
    out.push_str("alloc free_null_safe 1\n");

    scenario_order(&mut out);
    scenario_lc(&mut out);
    scenario_rec(&mut out);
    scenario_mt(&mut out);
    scenario_neg(&mut out);
    scenario_retval(&mut out);

    let fixture = String::from_utf8(unhex(include_str!(
        "oracle_video_executor/c_harness.hex"
    )))
    .expect("fixture is ASCII");
    assert_eq!(out, fixture, "C harness transcript mismatch");
}

// ===========================================================================
// OOM policy (av_max_alloc)
// ===========================================================================

#[test]
fn alloc_oom() {
    let _g = lock();
    let noop = |_t: &mut (), _lc: &mut [u8], _u: &()| 0;
    {
        let _guard = MaxAllocGuard::set(1);
        // local_contexts probe (1 * 8 bytes) exceeds the limit -> None.
        let cb = FFTaskCallbacks {
            user_data: Arc::new(()),
            local_context_size: 8,
            priorities: 2,
            run: noop,
        };
        assert!(ff_executor_alloc(cb, 0).is_none());
        // local_context_size = 0: the first probe (size 0) succeeds, the q
        // probe (2 * sizeof(Queue)) exceeds the limit -> None.
        let cb = FFTaskCallbacks {
            user_data: Arc::new(()),
            local_context_size: 0,
            priorities: 2,
            run: noop,
        };
        assert!(ff_executor_alloc(cb, 0).is_none());
    }
    // Control: restored limit -> alloc succeeds.
    let cb = FFTaskCallbacks {
        user_data: Arc::new(()),
        local_context_size: 8,
        priorities: 2,
        run: noop,
    };
    let mut executor = ff_executor_alloc(cb, 0);
    ff_executor_free(&mut executor);
}

// ===========================================================================
// Concurrency: C allows concurrent ff_executor_execute on a threaded executor
// ===========================================================================

struct ConcTask {
    id: usize,
}

struct ConcCtx {
    count: AtomicUsize,
    seen: Mutex<Vec<bool>>,
    dup: AtomicBool,
}

fn conc_run(t: &mut ConcTask, _lc: &mut [u8], u: &ConcCtx) -> i32 {
    let mut seen = u.seen.lock().unwrap_or_else(|e| e.into_inner());
    if seen[t.id] {
        u.dup.store(true, Ordering::SeqCst);
    }
    seen[t.id] = true;
    u.count.fetch_add(1, Ordering::SeqCst);
    0
}

#[test]
fn concurrent_execute_from_multiple_threads() {
    // av_max_alloc is process-global; alloc_oom injects OOM under TEST_LOCK,
    // so every test that allocates an executor takes the lock too.
    let _g = lock();
    const THREADS: usize = 4;
    const PER_THREAD: usize = 256;
    let ctx = Arc::new(ConcCtx {
        count: AtomicUsize::new(0),
        seen: Mutex::new(vec![false; THREADS * PER_THREAD]),
        dup: AtomicBool::new(false),
    });
    let mut executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::clone(&ctx),
            local_context_size: 4,
            priorities: 3,
            run: conc_run,
        },
        4,
    );
    let e = executor.as_ref().unwrap();
    std::thread::scope(|s| {
        for t in 0..THREADS {
            s.spawn(move || {
                for i in 0..PER_THREAD {
                    ff_executor_execute(
                        e,
                        Some(FFTask {
                            priority: ((i + t) % 3) as i32,
                            payload: ConcTask {
                                id: t * PER_THREAD + i,
                            },
                        }),
                    );
                }
            });
        }
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    while ctx.count.load(Ordering::SeqCst) < THREADS * PER_THREAD {
        assert!(
            Instant::now() < deadline,
            "worker threads did not run the tasks"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    ff_executor_free(&mut executor);
    assert_eq!(ctx.count.load(Ordering::SeqCst), THREADS * PER_THREAD);
    assert!(!ctx.dup.load(Ordering::SeqCst));
    assert!(
        ctx.seen
            .lock()
            .unwrap()
            .iter()
            .all(|&s| s),
        "every task ran exactly once"
    );
}

// ===========================================================================
// Documented limits
// ===========================================================================

/// C `t->priority % priorities` with a negative priority is UB (out-of-bounds
/// queue pointer); the Rust port panics (module docs).
#[test]
#[should_panic(expected = "task priority must be >= 0")]
fn negative_priority_panics() {
    // Takes TEST_LOCK: ff_executor_alloc must not race alloc_oom's global
    // av_max_alloc injection.
    let _g = lock();
    let noop = |_t: &mut (), _lc: &mut [u8], _u: &()| 0;
    let executor = ff_executor_alloc(
        FFTaskCallbacks {
            user_data: Arc::new(()),
            local_context_size: 0,
            priorities: 2,
            run: noop,
        },
        0,
    );
    ff_executor_execute(
        executor.as_ref().unwrap(),
        Some(FFTask { priority: -1, payload: () }),
    );
}

#[test]
fn send_sync_assertions() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FFExecutor<(), ()>>();
    assert_send_sync::<FFTask<()>>();
}

// ===========================================================================
// Live oracle: re-run system ffmpeg/ffprobe 9.1 when available
// ===========================================================================

/// Locate a system ffmpeg/ffprobe oracle. `cargo test` puts the workspace
/// target directory on PATH and this workspace builds its own `ffmpeg` CLI
/// there, so candidates are probed and the first whose `-version` says
/// `ffmpeg version` / `ffprobe version` and does NOT say `rustmpeg` wins.
/// `ORACLE_FFMPEG` overrides (ffmpeg only).
fn oracle_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        return Some(p.into());
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        for exe in ["ffmpeg.exe", "ffmpeg"] {
            let candidate = dir.join(exe);
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                let text = String::from_utf8_lossy(&out.stdout);
                let text = format!("{text}{}", String::from_utf8_lossy(&out.stderr));
                if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn oracle_ffprobe() -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        for exe in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(exe);
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                let text = String::from_utf8_lossy(&out.stdout);
                let text = format!("{text}{}", String::from_utf8_lossy(&out.stderr));
                if text.contains("ffprobe version") && !text.contains("rustmpeg") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// `executor.c` has no ffmpeg CLI surface (it is the VVC decoder's internal
/// task pool), so no behavioral comparison is possible. This test verifies
/// the live 9.1 oracle is present, is not a rustmpeg build, and contains the
/// `vvc` decoder — the executor's only consumer. The C harness transcript is
/// the behavioral oracle. A non-9.1 system ffmpeg is skipped (the oracle is
/// specifically release/9.1), not failed.
#[test]
fn live_ffmpeg_oracle() {
    let Some(ff) = oracle_ffmpeg() else {
        eprintln!("skipping live_ffmpeg_oracle: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ff)
        .arg("-version")
        .output()
        .expect("spawn oracle ffmpeg");
    let version = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        !version.contains("rustmpeg"),
        "oracle ffmpeg is a rustmpeg build: {version}"
    );
    if !version.contains("ffmpeg version 9.1") {
        eprintln!("skipping live_ffmpeg_oracle: system ffmpeg is not 9.1: {version}");
        return;
    }

    // The executor's only consumer is the VVC decoder; verify the oracle
    // binary actually contains it.
    let dec = Command::new(&ff)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("spawn oracle ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&dec.stdout);
    assert!(
        decoders.lines().any(|l| l.split_whitespace().any(|w| w == "vvc")),
        "oracle ffmpeg has no vvc decoder: {decoders}"
    );

    if let Some(probe) = oracle_ffprobe() {
        let out = Command::new(probe)
            .arg("-version")
            .output()
            .expect("spawn oracle ffprobe");
        let version = String::from_utf8_lossy(&out.stdout);
        assert!(
            !version.contains("rustmpeg"),
            "oracle ffprobe is a rustmpeg build: {version}"
        );
        if !version.contains("ffprobe version 9.1") {
            eprintln!("skipping ffprobe check: system ffprobe is not 9.1: {version}");
        }
    }
}
