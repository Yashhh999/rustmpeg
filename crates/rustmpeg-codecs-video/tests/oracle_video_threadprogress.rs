//! Oracle test for `rustmpeg_codecs_video::threadprogress` — the
//! `libavcodec/threadprogress.c` (+ `threadprogress.h`, `pthread_internal.h`)
//! port (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! 1. **Embedded hex fixture** (`C_TRANSCRIPT_HEX`): the byte-exact transcript
//!    of a deterministic scenario run against the *verbatim upstream C*
//!    (`threadprogress.c` plus the `ff_pthread_init`/`ff_pthread_free`
//!    helpers from `pthread.c`), compiled with gcc from the self-contained
//!    harness `C_HARNESS` (stub headers for `pthread_internal.h`,
//!    `threadprogress.h`, `libavutil/attributes.h`, `libavutil/thread.h`,
//!    `libavutil/error.h`, `config.h`). This is the strongest possible oracle
//!    for an internal synchronization primitive: it is upstream C, not a
//!    reimplementation.
//! 2. **Live gcc re-compilation** (`live_c_source_oracle`): when a C compiler
//!    is available (MSYS2 locations or `PATH`), `C_HARNESS` is re-compiled and
//!    re-run, and its transcript must equal both the embedded fixture and the
//!    Rust port's transcript. Skipped when no compiler is found.
//! 3. **Live ffmpeg/ffprobe 9.1** (`live_ffmpeg_frame_threading_smoke`): walks
//!    `PATH`, skips binaries whose `-version` mentions `rustmpeg`, and
//!    verifies that a real ffmpeg 9.1 *frame-threaded* decode
//!    (`-threads 2 -thread_type frame`, which exercises `ThreadProgress`
//!    internally via `pthread_frame.c`) produces the same framemd5 as a
//!    single-threaded decode. `ThreadProgress` is an internal API not exposed
//!    by the ffmpeg/ffprobe CLI, so this is a consistency/smoke oracle, not a
//!    bit-exact comparison (see "Why not a direct CLI comparison").
//!
//! # Why not a direct ffmpeg CLI comparison?
//!
//! `ff_thread_progress_*` is internal to libavcodec (frame threading); no
//! ffmpeg/ffprobe option reads or writes a `ThreadProgress` directly, and the
//! CLI cannot dump its state. The CLI-observable behavior it governs
//! (frame-threaded decode correctness) is exercised by oracle 3; the
//! bit-exact state machine is oracle 1/2.
//!
//! # Fixtures
//!
//! * `C_TRANSCRIPT_HEX` — hex of the C harness stdout, LF-normalized (the C
//!   runtime on Windows translates `\n` to `\r\n` in text mode; the test
//!   normalizes both the live C output and the embedded fixture to LF, and
//!   the Rust mirror emits LF). See `C_HARNESS` for the scenario.
//!
//! # Determinism / documented limits
//!
//! * The multi-threaded scenario is made deterministic by a ready-counter +
//!   short-sleep barrier (all waiters are confirmed blocked before the
//!   reporter runs) and by recording per-waiter observations in index-ordered
//!   slots: wake-up *order* is not asserted, only the observed values.
//! * The acquire/release happens-before check (scenario 2d) is a semantic
//!   check; on x86-64 (TSO) it cannot distinguish relaxed from
//!   acquire/release atomics, but it is the correct upstream-contract test.
//! * The C harness uses winpthreads (`-pthread`) on Windows; the transcript is
//!   platform-independent (only i32/u32 decimal values and ASCII).
//! * The C harness's `ff_pthread_init` returns an uninitialized `err` when all
//!   pthread inits succeed (upstream UB); in practice gcc returns 0 from the
//!   last successful `pthread_cond_init`, which is what the transcript
//!   records. The Rust port returns 0 deterministically.

use rustmpeg_codecs_video::threadprogress::{
    ThreadProgress, THREAD_PROGRESS_OFFSETS, THREAD_SENTINEL,
};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Embedded fixtures
// ---------------------------------------------------------------------------

/// The verbatim upstream C (threadprogress.c + pthread.c helpers + stub
/// headers) plus the deterministic scenario, compiled with
/// `gcc -O2 -std=c11 -pthread`. See the module docs.
const C_HARNESS: &str = r##"/*
 * Self-contained oracle harness for libavcodec/threadprogress.c
 * (FFmpeg release/9.1).  The threadprogress.c / pthread.c / threadprogress.h /
 * pthread_internal.h / libavutil/thread.h / libavutil/attributes.h logic
 * below is VERBATIM upstream C; only the #include lines are replaced by the
 * stub definitions above them.  Prints a deterministic transcript to stdout.
 */
#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#ifdef _WIN32
#include <windows.h>
#define TP_SLEEP_MS(ms) Sleep((DWORD)(ms))
#else
#include <unistd.h>
#define TP_SLEEP_MS(ms) usleep((unsigned)(ms) * 1000u)
#endif

/* ---- config.h (subset) ---- */
#define HAVE_THREADS 1

/* ---- libavutil/error.h (subset) ---- */
#define AVERROR(e) (-(e))

/* ---- libavutil/attributes.h ---- */
#define av_cold

/* ---- libavutil/thread.h (HAVE_PTHREADS branch) ---- */
#define AVMutex pthread_mutex_t
#define AVCond pthread_cond_t
#define ff_mutex_init pthread_mutex_init
#define ff_mutex_lock pthread_mutex_lock
#define ff_mutex_unlock pthread_mutex_unlock
#define ff_mutex_destroy pthread_mutex_destroy
#define ff_cond_init pthread_cond_init
#define ff_cond_destroy pthread_cond_destroy
#define ff_cond_signal pthread_cond_signal
#define ff_cond_broadcast pthread_cond_broadcast
#define ff_cond_wait pthread_cond_wait

/* ---- pthread_internal.h ---- */
#define THREAD_SENTINEL 0
#define OFFSET_ARRAY(...) __VA_ARGS__, THREAD_SENTINEL
#define DEFINE_OFFSET_ARRAY(type, name, cnt_variable, mutexes, conds)         \
static const unsigned name ## _offsets[] = { offsetof(type, cnt_variable),    \
                                             OFFSET_ARRAY mutexes,            \
                                             OFFSET_ARRAY conds }

/* ---- threadprogress.h (verbatim) ---- */
typedef struct ThreadProgress {
    atomic_int progress;
    unsigned   init;
    AVMutex progress_mutex;
    AVCond  progress_cond;
} ThreadProgress;

static inline void ff_thread_progress_reset(ThreadProgress *pro)
{
    atomic_init(&pro->progress, pro->init ? -1 : INT_MAX);
}

/* ---- pthread.c (verbatim ff_pthread_free / ff_pthread_init) ---- */
av_cold void ff_pthread_free(void *obj, const unsigned offsets[])
{
    unsigned cnt = *(unsigned*)((char*)obj + offsets[0]);
    const unsigned *cur_offset = offsets;

    *(unsigned*)((char*)obj + offsets[0]) = 0;

    for (; *(++cur_offset) != THREAD_SENTINEL && cnt; cnt--)
        pthread_mutex_destroy((pthread_mutex_t*)((char*)obj + *cur_offset));
    for (; *(++cur_offset) != THREAD_SENTINEL && cnt; cnt--)
        pthread_cond_destroy ((pthread_cond_t *)((char*)obj + *cur_offset));
}

av_cold int ff_pthread_init(void *obj, const unsigned offsets[])
{
    const unsigned *cur_offset = offsets;
    unsigned cnt = 0;
    int err;

#define PTHREAD_INIT_LOOP(type)                                               \
    for (; *(++cur_offset) != THREAD_SENTINEL; cnt++) {                       \
        pthread_ ## type ## _t *dst = (void*)((char*)obj + *cur_offset);      \
        err = pthread_ ## type ## _init(dst, NULL);                           \
        if (err) {                                                            \
            err = AVERROR(err);                                               \
            goto fail;                                                        \
        }                                                                     \
    }
    PTHREAD_INIT_LOOP(mutex)
    PTHREAD_INIT_LOOP(cond)

fail:
    *(unsigned*)((char*)obj + offsets[0]) = cnt;
    return err;
}

/* ---- threadprogress.c (verbatim) ---- */
DEFINE_OFFSET_ARRAY(ThreadProgress, thread_progress, init,
                    (offsetof(ThreadProgress, progress_mutex)),
                    (offsetof(ThreadProgress, progress_cond)));

av_cold int ff_thread_progress_init(ThreadProgress *pro, int init_mode)
{
    atomic_init(&pro->progress, init_mode ? -1 : INT_MAX);
#if HAVE_THREADS
    if (init_mode)
        return ff_pthread_init(pro, thread_progress_offsets);
#endif
    pro->init = init_mode;
    return 0;
}

av_cold void ff_thread_progress_destroy(ThreadProgress *pro)
{
#if HAVE_THREADS
    ff_pthread_free(pro, thread_progress_offsets);
#else
    pro->init = 0;
#endif
}

void ff_thread_progress_report(ThreadProgress *pro, int n)
{
    if (atomic_load_explicit(&pro->progress, memory_order_relaxed) >= n)
        return;

    ff_mutex_lock(&pro->progress_mutex);
    atomic_store_explicit(&pro->progress, n, memory_order_release);
    ff_cond_broadcast(&pro->progress_cond);
    ff_mutex_unlock(&pro->progress_mutex);
}

void ff_thread_progress_await(const ThreadProgress *pro_c, int n)
{
    /* Casting const away here is safe, because we only read from progress
     * and will leave pro_c in the same state upon leaving the function
     * as it had at the beginning. */
    ThreadProgress *pro = (ThreadProgress*)pro_c;

    if (atomic_load_explicit(&pro->progress, memory_order_acquire) >= n)
        return;

    ff_mutex_lock(&pro->progress_mutex);
    while (atomic_load_explicit(&pro->progress, memory_order_relaxed) < n)
        ff_cond_wait(&pro->progress_cond, &pro->progress_mutex);
    ff_mutex_unlock(&pro->progress_mutex);
}

/* ---- test harness ---- */
static char buf[1 << 16];
static size_t blen;

static void emit2(const char *tag, int progress, unsigned init)
{
    blen += (size_t)snprintf(buf + blen, sizeof(buf) - blen, "%s %d %u\n",
                             tag, progress, init);
}
static void emit1(const char *tag, int v)
{
    blen += (size_t)snprintf(buf + blen, sizeof(buf) - blen, "%s %d\n", tag, v);
}

typedef struct {
    ThreadProgress *pro;
    int await_val;
    atomic_int *ready;
    atomic_int observed;
    atomic_int done;
} Waiter;

static void *waiter_fn(void *arg)
{
    Waiter *w = (Waiter*)arg;
    atomic_fetch_add_explicit(w->ready, 1, memory_order_relaxed);
    ff_thread_progress_await(w->pro, w->await_val);
    atomic_store_explicit(&w->observed,
                          atomic_load_explicit(&w->pro->progress, memory_order_relaxed),
                          memory_order_relaxed);
    atomic_store_explicit(&w->done, 1, memory_order_relaxed);
    return NULL;
}

typedef struct {
    ThreadProgress *pro;
    int await_val;
    atomic_int *data;
    atomic_int observed;
} FastWaiter;

static void *fast_waiter_fn(void *arg)
{
    FastWaiter *w = (FastWaiter*)arg;
    ff_thread_progress_await(w->pro, w->await_val);
    atomic_store_explicit(&w->observed,
                          atomic_load_explicit(w->data, memory_order_relaxed),
                          memory_order_relaxed);
    return NULL;
}

static void spawn_waiter(pthread_t *t, Waiter *w)
{
    if (pthread_create(t, NULL, waiter_fn, w) != 0) {
        fprintf(stderr, "pthread_create failed\n");
        exit(2);
    }
}

int main(void)
{
    ThreadProgress pro;
    memset(&pro, 0, sizeof(pro));
    emit2("zeroed", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);

    ff_thread_progress_init(&pro, 0);
    emit2("init0", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_report(&pro, 5);
    emit2("report5_noop", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_await(&pro, 5);
    emit2("await5_noop", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_reset(&pro);
    emit2("reset_noop", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_destroy(&pro);
    emit2("destroy0", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);

    ff_thread_progress_init(&pro, 1);
    emit2("init1", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_report(&pro, 5);
    emit2("report5", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_report(&pro, 3);
    emit2("report3_lower", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_report(&pro, 7);
    emit2("report7", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_await(&pro, 7);
    emit2("await7_fast", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_reset(&pro);
    emit2("reset_ord", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);
    ff_thread_progress_destroy(&pro);
    emit2("destroy1", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);

    {
        ThreadProgress pro2;
        memset(&pro2, 0, sizeof(pro2));
        ff_thread_progress_destroy(&pro2);
        emit2("destroy_zeroed", atomic_load_explicit(&pro2.progress, memory_order_relaxed), pro2.init);
    }

    /* Part 2: multi-threaded */
    ff_thread_progress_init(&pro, 1);
    emit2("p2_init", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);

    /* 2a: 3 waiters await 10; a single report(10) broadcasts to all. */
    {
        atomic_int ready = 0;
        Waiter w[3];
        pthread_t t[3];
        for (int i = 0; i < 3; i++) {
            w[i].pro = &pro; w[i].await_val = 10; w[i].ready = &ready;
            atomic_init(&w[i].observed, -1);
            atomic_init(&w[i].done, 0);
            spawn_waiter(&t[i], &w[i]);
        }
        while (atomic_load_explicit(&ready, memory_order_relaxed) < 3) TP_SLEEP_MS(1);
        TP_SLEEP_MS(50);
        ff_thread_progress_report(&pro, 10);
        for (int i = 0; i < 3; i++) pthread_join(t[i], NULL);
        for (int i = 0; i < 3; i++) {
            char tag[16];
            snprintf(tag, sizeof(tag), "p2a_w%d", i);
            emit1(tag, atomic_load_explicit(&w[i].observed, memory_order_relaxed));
        }
    }

    /* 2b: waiter awaits 20; report(15) must not wake it; report(20) does. */
    {
        atomic_int ready = 0;
        Waiter w;
        pthread_t t;
        w.pro = &pro; w.await_val = 20; w.ready = &ready;
        atomic_init(&w.observed, -1);
        atomic_init(&w.done, 0);
        spawn_waiter(&t, &w);
        while (atomic_load_explicit(&ready, memory_order_relaxed) < 1) TP_SLEEP_MS(1);
        TP_SLEEP_MS(50);
        ff_thread_progress_report(&pro, 15);
        TP_SLEEP_MS(50);
        int still_blocked = !atomic_load_explicit(&w.done, memory_order_relaxed);
        ff_thread_progress_report(&pro, 20);
        pthread_join(t, NULL);
        emit1("p2b_still_blocked", still_blocked);
        emit1("p2b_observed", atomic_load_explicit(&w.observed, memory_order_relaxed));
    }

    /* 2c: waiter awaits 25; report(30) wakes it with 30. */
    {
        atomic_int ready = 0;
        Waiter w;
        pthread_t t;
        w.pro = &pro; w.await_val = 25; w.ready = &ready;
        atomic_init(&w.observed, -1);
        atomic_init(&w.done, 0);
        spawn_waiter(&t, &w);
        while (atomic_load_explicit(&ready, memory_order_relaxed) < 1) TP_SLEEP_MS(1);
        TP_SLEEP_MS(50);
        ff_thread_progress_report(&pro, 30);
        pthread_join(t, NULL);
        emit1("p2c_observed", atomic_load_explicit(&w.observed, memory_order_relaxed));
    }

    /* 2d: fast-path acquire: data=42 (relaxed) then report(40); a waiter
     * that awaits 40 takes the acquire-load fast path and must see data. */
    {
        atomic_int data = 0;
        FastWaiter w;
        pthread_t t;
        w.pro = &pro; w.await_val = 40; w.data = &data;
        atomic_init(&w.observed, -1);
        atomic_store_explicit(&data, 42, memory_order_relaxed);
        ff_thread_progress_report(&pro, 40);
        if (pthread_create(&t, NULL, fast_waiter_fn, &w) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            exit(2);
        }
        pthread_join(t, NULL);
        emit1("p2d_data", atomic_load_explicit(&w.observed, memory_order_relaxed));
    }

    ff_thread_progress_destroy(&pro);
    emit2("p2_destroy", atomic_load_explicit(&pro.progress, memory_order_relaxed), pro.init);

    fputs(buf, stdout);
    return 0;
}
"##;

/// Hex of the C harness stdout (LF-normalized), generated once from
/// `C_HARNESS` compiled with gcc 15.2.0 (MSYS2 ucrt64) on Windows. 367 bytes.
const C_TRANSCRIPT_HEX: &str = "7a65726f6564203020300a696e697430203231343734383336343720300a7265706f7274355f6e6f6f70203231343734383336343720300a6177616974355f6e6f6f70203231343734383336343720300a72657365745f6e6f6f70203231343734383336343720300a64657374726f7930203231343734383336343720300a696e697431202d3120320a7265706f727435203520320a7265706f7274335f6c6f776572203520320a7265706f727437203720320a6177616974375f66617374203720320a72657365745f6f7264202d3120320a64657374726f7931202d3120300a64657374726f795f7a65726f6564203020300a70325f696e6974202d3120320a7032615f77302031300a7032615f77312031300a7032615f77322031300a7032625f7374696c6c5f626c6f636b656420310a7032625f6f627365727665642032300a7032635f6f627365727665642033300a7032645f646174612034320a70325f64657374726f7920343020300a";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn unhex(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn hex_encode(b: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        write!(s, "{x:02x}").unwrap();
    }
    s
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_tp_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn find_gcc() -> Option<PathBuf> {
    for c in [
        "C:/msys64/ucrt64/bin/gcc.exe",
        "C:/msys64/mingw64/bin/gcc.exe",
        "C:/mingw64/bin/gcc.exe",
    ] {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    for name in ["gcc", "cc", "clang"] {
        if let Ok(out) = Command::new(name).arg("--version").output()
            && out.status.success()
        {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// Run `exe` capturing stdout, with a wall-clock timeout (a deadlocked
/// harness must fail the test, not hang it). `None` on timeout/nonzero exit.
fn run_with_timeout(exe: &PathBuf, timeout: Duration) -> Option<Vec<u8>> {
    let exe = exe.to_path_buf();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = Command::new(&exe)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output();
        let _ = tx.send(out);
    });
    match rx.recv_timeout(timeout) {
        Ok(Ok(out)) if out.status.success() => Some(out.stdout),
        _ => None,
    }
}

/// Walk PATH for a real ffmpeg/ffprobe 9.1, skipping binaries whose
/// `-version` mentions "rustmpeg" or whose version is not 9.1.
/// `ORACLE_FFMPEG` / `ORACLE_FFPROBE` override the search.
fn find_ffmpeg_bin(name: &str) -> Option<(PathBuf, String)> {
    let env_override = format!("ORACLE_{name}");
    if let Some(p) = std::env::var_os(&env_override) {
        let p = PathBuf::from(p);
        if let Ok(out) = Command::new(&p).arg("-version").output() {
            let all = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if !all.contains("rustmpeg") && all.lines().next().is_some_and(|l| l.contains("9.1")) {
                return Some((p, all.lines().next().unwrap_or("").to_string()));
            }
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for fname in [format!("{name}.exe"), name.to_string()] {
            let p = dir.join(&fname);
            if !p.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&p).arg("-version").output() else {
                continue;
            };
            let all = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if all.contains("rustmpeg") {
                continue;
            }
            let version = all.lines().next().unwrap_or("").to_string();
            if !version.contains("9.1") {
                continue;
            }
            return Some((p, version));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Rust mirror of the C harness scenario (must produce the identical transcript)
// ---------------------------------------------------------------------------

fn emit2(out: &mut String, tag: &str, pro: &ThreadProgress) {
    out.push_str(&format!("{tag} {} {}\n", pro.progress(), pro.init()));
}

fn emit1(out: &mut String, tag: &str, v: i32) {
    out.push_str(&format!("{tag} {v}\n"));
}

fn rust_transcript() -> String {
    let mut out = String::new();

    let mut pro = ThreadProgress::default();
    emit2(&mut out, "zeroed", &pro);

    pro.ff_thread_progress_init(0);
    emit2(&mut out, "init0", &pro);
    pro.ff_thread_progress_report(5);
    emit2(&mut out, "report5_noop", &pro);
    pro.ff_thread_progress_await(5);
    emit2(&mut out, "await5_noop", &pro);
    pro.ff_thread_progress_reset();
    emit2(&mut out, "reset_noop", &pro);
    pro.ff_thread_progress_destroy();
    emit2(&mut out, "destroy0", &pro);

    pro.ff_thread_progress_init(1);
    emit2(&mut out, "init1", &pro);
    pro.ff_thread_progress_report(5);
    emit2(&mut out, "report5", &pro);
    pro.ff_thread_progress_report(3);
    emit2(&mut out, "report3_lower", &pro);
    pro.ff_thread_progress_report(7);
    emit2(&mut out, "report7", &pro);
    pro.ff_thread_progress_await(7);
    emit2(&mut out, "await7_fast", &pro);
    pro.ff_thread_progress_reset();
    emit2(&mut out, "reset_ord", &pro);
    pro.ff_thread_progress_destroy();
    emit2(&mut out, "destroy1", &pro);

    {
        let mut pro2 = ThreadProgress::default();
        pro2.ff_thread_progress_destroy();
        emit2(&mut out, "destroy_zeroed", &pro2);
    }

    /* Part 2: multi-threaded */
    pro.ff_thread_progress_init(1);
    emit2(&mut out, "p2_init", &pro);
    let pro = Arc::new(pro);

    /* 2a: 3 waiters await 10; a single report(10) broadcasts to all. */
    {
        let ready = Arc::new(AtomicUsize::new(0));
        let observed: Vec<Arc<AtomicI32>> = (0..3)
            .map(|_| Arc::new(AtomicI32::new(-1)))
            .collect();
        let mut handles = Vec::new();
        for i in 0..3 {
            let pro = Arc::clone(&pro);
            let ready = Arc::clone(&ready);
            let observed = Arc::clone(&observed[i]);
            handles.push(std::thread::spawn(move || {
                ready.fetch_add(1, Ordering::Relaxed);
                pro.ff_thread_progress_await(10);
                observed.store(pro.progress(), Ordering::Relaxed);
            }));
        }
        while ready.load(Ordering::Relaxed) < 3 {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        pro.ff_thread_progress_report(10);
        for h in handles {
            h.join().expect("waiter thread");
        }
        for (i, o) in observed.iter().enumerate() {
            emit1(&mut out, &format!("p2a_w{i}"), o.load(Ordering::Relaxed));
        }
    }

    /* 2b: waiter awaits 20; report(15) must not wake it; report(20) does. */
    {
        let ready = Arc::new(AtomicUsize::new(0));
        let observed = Arc::new(AtomicI32::new(-1));
        let done = Arc::new(AtomicI32::new(0));
        let pro_t = Arc::clone(&pro);
        let ready_t = Arc::clone(&ready);
        let observed_t = Arc::clone(&observed);
        let done_t = Arc::clone(&done);
        let handle = std::thread::spawn(move || {
            ready_t.fetch_add(1, Ordering::Relaxed);
            pro_t.ff_thread_progress_await(20);
            observed_t.store(pro_t.progress(), Ordering::Relaxed);
            done_t.store(1, Ordering::Relaxed);
        });
        while ready.load(Ordering::Relaxed) < 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        pro.ff_thread_progress_report(15);
        std::thread::sleep(Duration::from_millis(50));
        let still_blocked = done.load(Ordering::Relaxed) == 0;
        pro.ff_thread_progress_report(20);
        handle.join().expect("waiter thread");
        emit1(&mut out, "p2b_still_blocked", still_blocked as i32);
        emit1(&mut out, "p2b_observed", observed.load(Ordering::Relaxed));
    }

    /* 2c: waiter awaits 25; report(30) wakes it with 30. */
    {
        let ready = Arc::new(AtomicUsize::new(0));
        let observed = Arc::new(AtomicI32::new(-1));
        let pro_t = Arc::clone(&pro);
        let ready_t = Arc::clone(&ready);
        let observed_t = Arc::clone(&observed);
        let handle = std::thread::spawn(move || {
            ready_t.fetch_add(1, Ordering::Relaxed);
            pro_t.ff_thread_progress_await(25);
            observed_t.store(pro_t.progress(), Ordering::Relaxed);
        });
        while ready.load(Ordering::Relaxed) < 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        pro.ff_thread_progress_report(30);
        handle.join().expect("waiter thread");
        emit1(&mut out, "p2c_observed", observed.load(Ordering::Relaxed));
    }

    /* 2d: fast-path acquire: data=42 (relaxed) then report(40); a waiter
     * that awaits 40 takes the acquire-load fast path and must see data. */
    {
        let data = Arc::new(AtomicI32::new(0));
        let observed = Arc::new(AtomicI32::new(-1));
        data.store(42, Ordering::Relaxed);
        pro.ff_thread_progress_report(40);
        let pro_t = Arc::clone(&pro);
        let data_t = Arc::clone(&data);
        let observed_t = Arc::clone(&observed);
        let handle = std::thread::spawn(move || {
            pro_t.ff_thread_progress_await(40);
            observed_t.store(data_t.load(Ordering::Relaxed), Ordering::Relaxed);
        });
        handle.join().expect("fast waiter thread");
        emit1(&mut out, "p2d_data", observed.load(Ordering::Relaxed));
    }

    let mut pro = Arc::try_unwrap(pro).ok().expect("ThreadProgress uniquely owned");
    pro.ff_thread_progress_destroy();
    emit2(&mut out, "p2_destroy", &pro);

    out
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// The Rust port's transcript must equal the embedded verbatim-C fixture.
#[test]
fn embedded_fixture_matches_rust_port() {
    let ours = hex_encode(rust_transcript().as_bytes());
    assert_eq!(
        ours, C_TRANSCRIPT_HEX,
        "Rust threadprogress transcript != verbatim upstream C fixture"
    );
    // The fixture must be valid, LF-only, printable ASCII.
    let fixture = unhex(C_TRANSCRIPT_HEX);
    assert!(!fixture.is_empty());
    assert!(!fixture.contains(&b'\r'), "fixture must be LF-normalized");
    assert!(fixture.iter().all(|b| b.is_ascii_graphic() || *b == b'\n' || *b == b' '));
    assert!(String::from_utf8(fixture.clone()).is_ok());
}

/// Re-compile and re-run the verbatim upstream C harness; its transcript must
/// equal both the embedded fixture and the Rust port. Skipped without a
/// compiler.
#[test]
fn live_c_source_oracle() {
    let Some(gcc) = find_gcc() else {
        eprintln!("skipping live_c_source_oracle: no C compiler found");
        return;
    };
    let dir = scratch_dir("c_oracle");
    let src = dir.join("harness.c");
    let exe = dir.join("harness.exe");
    std::fs::write(&src, C_HARNESS).unwrap();
    let status = Command::new(&gcc)
        .args(["-O2", "-std=c11", "-pthread"])
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("spawn gcc");
    if !status.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        panic!(
            "gcc failed to compile the verbatim C harness: {}",
            String::from_utf8_lossy(&status.stderr)
        );
    }
    let out = run_with_timeout(&exe, Duration::from_secs(60))
        .unwrap_or_else(|| {
            let _ = std::fs::remove_dir_all(&dir);
            panic!("C harness did not finish within 60s (deadlock?)")
        });
    let _ = std::fs::remove_dir_all(&dir);
    // Normalize Windows CRLF (C runtime text mode) to LF, like the fixture.
    let stdout = String::from_utf8_lossy(&out).replace("\r\n", "\n");
    let c_hex = hex_encode(stdout.as_bytes());
    assert_eq!(
        c_hex, C_TRANSCRIPT_HEX,
        "live verbatim-C transcript != embedded fixture"
    );
    assert_eq!(
        c_hex,
        hex_encode(rust_transcript().as_bytes()),
        "live verbatim-C transcript != Rust port"
    );
}

/// Live ffmpeg/ffprobe 9.1 smoke oracle: a frame-threaded decode (which
/// exercises ThreadProgress internally) must produce the same framemd5 as a
/// single-threaded decode. Skipped when no real ffmpeg 9.1 is on PATH.
#[test]
fn live_ffmpeg_frame_threading_smoke() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("skipping live_ffmpeg_frame_threading_smoke: no system ffmpeg 9.1 on PATH");
        return;
    };
    let Some((ffprobe, probe_version)) = find_ffmpeg_bin("ffprobe") else {
        eprintln!("skipping live_ffmpeg_frame_threading_smoke: no system ffprobe 9.1 on PATH");
        return;
    };
    assert!(version.contains("9.1"), "oracle ffmpeg is not 9.1: {version}");
    assert!(probe_version.contains("9.1"), "oracle ffprobe is not 9.1: {probe_version}");

    let dir = scratch_dir("ffmpeg");
    let m4v = dir.join("tiny.m4v");
    // 8 frames, GOP 4, 2 B-frames: enough structure that frame threading is
    // actually engaged by the mpeg4 decoder (AV_CODEC_CAP_FRAME_THREADS).
    let enc = Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25",
            "-frames:v", "8", "-c:v", "mpeg4", "-q:v", "2",
            "-g", "4", "-bf", "2", "-y",
        ])
        .arg(&m4v)
        .output()
        .expect("spawn oracle ffmpeg (encode)");
    assert!(
        enc.status.success(),
        "oracle ffmpeg encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );

    // ffprobe sanity: the stream is a valid 64x48 mpeg4 video.
    let probe = Command::new(&ffprobe)
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height",
            "-of", "csv=p=0",
        ])
        .arg(&m4v)
        .output()
        .expect("spawn oracle ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe_out = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    assert_eq!(probe_out, "mpeg4,64,48", "unexpected stream: {probe_out}");

    let md5 = |threads: &str, thread_type: Option<&str>| -> Vec<u8> {
        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&m4v)
            .args(["-threads", threads]);
        if let Some(tt) = thread_type {
            cmd.args(["-thread_type", tt]);
        }
        let out = cmd
            .args(["-f", "framemd5", "-"])
            .output()
            .expect("spawn oracle ffmpeg (decode)");
        assert!(
            out.status.success(),
            "oracle ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    let st = md5("1", None);
    let ft = md5("2", Some("frame"));
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        st, ft,
        "frame-threaded decode differs from single-threaded decode \
         (ThreadProgress-driven frame threading is broken in the oracle ffmpeg?)"
    );
    assert!(!st.is_empty(), "empty framemd5");
}

/// Structural checks on the C `DEFINE_OFFSET_ARRAY` port.
#[test]
fn offset_table_and_sentinel() {
    assert_eq!(THREAD_SENTINEL, 0);
    // { offsetof(init), offsetof(progress_mutex), SENTINEL, offsetof(progress_cond), SENTINEL }
    assert_eq!(THREAD_PROGRESS_OFFSETS.len(), 5);
    assert_eq!(THREAD_PROGRESS_OFFSETS[2], THREAD_SENTINEL);
    assert_eq!(THREAD_PROGRESS_OFFSETS[4], THREAD_SENTINEL);
    let size = std::mem::size_of::<ThreadProgress>();
    let fields = [
        THREAD_PROGRESS_OFFSETS[0] as usize,
        THREAD_PROGRESS_OFFSETS[1] as usize,
        THREAD_PROGRESS_OFFSETS[3] as usize,
    ];
    for &off in &fields {
        assert!(
            off < size,
            "offset {off} outside ThreadProgress (size {size})"
        );
    }
    // The three field offsets are distinct (all fields are non-zero-sized).
    // Note: `repr(Rust)` may reorder fields, so no C declaration-order
    // assumption is made here.
    let mut sorted: Vec<usize> = fields.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 3, "field offsets must be distinct");
}

/// `ThreadProgress` must be shareable across the worker threads (C usage).
#[test]
fn thread_progress_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ThreadProgress>();
}
