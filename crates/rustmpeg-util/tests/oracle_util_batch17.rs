//! Oracle batch 17 for `libavutil/refstruct.c`, `slicethread.c`,
//! `threadmessage.c` and `time.c` (release/9.1).
//!
//! Oracle sources: C harnesses compiled against the real release/9.1
//! libavutil (`libavutil.a` from a scratch FFmpeg tree, MSYS2 ucrt64 gcc) and
//! run on Windows; every deterministic line they print is replayed here byte
//! for byte. There is no upstream test in `libavutil/tests/` for these four
//! files, so the harnesses drive the exact upstream API sequences:
//! * `refstruct`: ref/unref/exclusive/replace plus a pool with all four
//!   callbacks, `ZERO_EVERY_TIME` and an init-error path;
//! * `threadmessage`: bounded queue traffic, non-blocking EAGAIN, send/recv
//!   error codes, `flush` with a free callback, and a producer thread;
//! * `slicethread`: job distribution summaries (each job exactly once, valid
//!   `threadnr`/`nb_jobs`/`nb_threads`) for 1/2 threads, with and without
//!   `main_func`, plus worker and main error propagation;
//! * `time`: clock invariants (monotonic flag, monotonic deltas, wall clock
//!   agreement, sleep return values).
//!
//! No ffmpeg CLI option routes these helpers through the command line, so the
//! compiled upstream code is the oracle.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rustmpeg_util::error::{averror, AVERROR_EOF};
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get, EINVAL};
use rustmpeg_util::refstruct::{
    av_refstruct_alloc_ext, av_refstruct_allocz, av_refstruct_exclusive, av_refstruct_pool_alloc,
    av_refstruct_pool_alloc_ext, av_refstruct_pool_get, av_refstruct_pool_uninit,
    av_refstruct_ref, av_refstruct_replace, av_refstruct_unref, AVRefStructFree,
    AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR, AV_REFSTRUCT_POOL_FLAG_NO_ZEROING,
    AV_REFSTRUCT_POOL_FLAG_RESET_ON_INIT_ERROR, AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME,
};
use rustmpeg_util::slicethread::{
    avpriv_slicethread_create2, avpriv_slicethread_free, AVSliceThread,
};
use rustmpeg_util::threadmessage::{
    av_thread_message_queue_free, AVThreadMessageQueue, AV_THREAD_MESSAGE_NONBLOCK, EAGAIN,
};
use rustmpeg_util::time::{
    av_gettime, av_gettime_relative, av_gettime_relative_is_monotonic, av_usleep,
};

/// `av_max_alloc` is process-global (like upstream); every test takes the lock
/// so limits set by one test cannot leak into another.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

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

fn yesno(b: bool) -> i32 {
    i32::from(b)
}

// =========================================================================
// libavutil/refstruct.c
// =========================================================================

#[derive(Default)]
struct PoolCounters {
    init: AtomicI32,
    reset: AtomicI32,
    free_entry: AtomicI32,
    pool_free: AtomicI32,
}

/// Exact stdout of the refstruct C harness built against release/9.1.
const REFSTRUCT_EXPECTED: &str = r##"alloc: nonnull=1 zeroed_exclusive=1
ref: same=1 p_exclusive=0 q_exclusive=0
unref: q_null=1 p_exclusive=1 free_calls=0
unref last: p_null=1 free_calls=1 sum=42 opaque=1
unref null: free_calls=1
allocz: a=0 b=0
replace: a_eq_b=1
replace self: a_eq_b=1 exclusive=0
unref one of two: a_null=1 b_exclusive=1 b_val=2
replace null: b_null=1
pool get: e1=1001 e2=1002 init=2
pool return: reset=1
pool reuse: init=2 value=1002
pool uninit: null=1 free_entry=1 pool_free=0
pool last out: free_entry=2 pool_free=1
zero every time: 0
init fail: null=1 reset=1 free_entry=1
init fail pool_free: 2
"##;

/// 1:1 replay of the refstruct C harness.
fn refstruct_upstream_output() -> String {
    let mut out = String::new();

    // --- basic refcounting ---
    let free_calls = Arc::new(AtomicI32::new(0));
    let free_sum = Arc::new(AtomicI32::new(0));
    let opaque_counter = Arc::new(AtomicI32::new(0));

    let (fc, fs) = (Arc::clone(&free_calls), Arc::clone(&free_sum));
    let free_cb: AVRefStructFree<i32> = Box::new(move |opaque, obj| {
        fc.fetch_add(1, Ordering::SeqCst);
        fs.fetch_add(obj, Ordering::SeqCst);
        if let Some(opaque) = opaque {
            if let Some(counter) = opaque.downcast_mut::<Arc<AtomicI32>>() {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        }
    });
    let mut p = Some(
        av_refstruct_alloc_ext(
            42i32,
            0,
            Some(Box::new(Arc::clone(&opaque_counter))),
            Some(free_cb),
        )
        .expect("alloc"),
    );
    writeln!(
        out,
        "alloc: nonnull={} zeroed_exclusive={}",
        yesno(p.is_some()),
        yesno(av_refstruct_exclusive(p.as_ref().unwrap()))
    )
    .unwrap();
    let mut q = Some(av_refstruct_ref(p.as_ref().unwrap()));
    writeln!(
        out,
        "ref: same={} p_exclusive={} q_exclusive={}",
        yesno(std::ptr::eq(q.as_ref().unwrap().data(), p.as_ref().unwrap().data())),
        yesno(av_refstruct_exclusive(p.as_ref().unwrap())),
        yesno(av_refstruct_exclusive(q.as_ref().unwrap()))
    )
    .unwrap();
    av_refstruct_unref(&mut q);
    writeln!(
        out,
        "unref: q_null={} p_exclusive={} free_calls={}",
        yesno(q.is_none()),
        yesno(av_refstruct_exclusive(p.as_ref().unwrap())),
        free_calls.load(Ordering::SeqCst)
    )
    .unwrap();
    av_refstruct_unref(&mut p);
    writeln!(
        out,
        "unref last: p_null={} free_calls={} sum={} opaque={}",
        yesno(p.is_none()),
        free_calls.load(Ordering::SeqCst),
        free_sum.load(Ordering::SeqCst),
        opaque_counter.load(Ordering::SeqCst)
    )
    .unwrap();
    // unref NULL is a no-op
    av_refstruct_unref(&mut p);
    writeln!(out, "unref null: free_calls={}", free_calls.load(Ordering::SeqCst)).unwrap();

    // --- allocz + replace ---
    let mut a = Some(av_refstruct_allocz::<i32>().expect("allocz"));
    let mut b = Some(av_refstruct_allocz::<i32>().expect("allocz"));
    writeln!(
        out,
        "allocz: a={} b={}",
        a.as_ref().unwrap().data(),
        b.as_ref().unwrap().data()
    )
    .unwrap();
    *a.as_mut().unwrap().data_mut().unwrap() = 1;
    *b.as_mut().unwrap().data_mut().unwrap() = 2;
    av_refstruct_replace(&mut a, b.as_ref());
    writeln!(
        out,
        "replace: a_eq_b={}",
        yesno(std::ptr::eq(a.as_ref().unwrap().data(), b.as_ref().unwrap().data()))
    )
    .unwrap();
    av_refstruct_replace(&mut a, b.as_ref());
    writeln!(
        out,
        "replace self: a_eq_b={} exclusive={}",
        yesno(std::ptr::eq(a.as_ref().unwrap().data(), b.as_ref().unwrap().data())),
        yesno(av_refstruct_exclusive(a.as_ref().unwrap()))
    )
    .unwrap();
    av_refstruct_unref(&mut a);
    writeln!(
        out,
        "unref one of two: a_null={} b_exclusive={} b_val={}",
        yesno(a.is_none()),
        yesno(av_refstruct_exclusive(b.as_ref().unwrap())),
        b.as_ref().unwrap().data()
    )
    .unwrap();
    av_refstruct_replace(&mut b, None);
    writeln!(out, "replace null: b_null={}", yesno(b.is_none())).unwrap();

    // --- pool with all callbacks ---
    let counters = Arc::new(PoolCounters::default());
    {
        let (c1, c2, c3, c4) = (
            Arc::clone(&counters),
            Arc::clone(&counters),
            Arc::clone(&counters),
            Arc::clone(&counters),
        );
        let mut pool = Some(
            av_refstruct_pool_alloc_ext::<i32>(
                0,
                None,
                Some(Box::new(move |_opaque, obj: &mut i32| {
                    let n = c1.init.fetch_add(1, Ordering::SeqCst) + 1;
                    *obj = 1000 + n;
                    0
                })),
                Some(Box::new(move |_opaque, obj: &mut i32| {
                    c2.reset.fetch_add(1, Ordering::SeqCst);
                    *obj += 1;
                })),
                Some(Box::new(move |_opaque, _obj: i32| {
                    c3.free_entry.fetch_add(1, Ordering::SeqCst);
                })),
                Some(Box::new(move |_opaque| {
                    c4.pool_free.fetch_add(1, Ordering::SeqCst);
                })),
            )
            .expect("pool"),
        );
        let mut e1 = Some(av_refstruct_pool_get(pool.as_ref().unwrap()).expect("e1"));
        let mut e2 = Some(av_refstruct_pool_get(pool.as_ref().unwrap()).expect("e2"));
        writeln!(
            out,
            "pool get: e1={} e2={} init={}",
            e1.as_ref().unwrap().data(),
            e2.as_ref().unwrap().data(),
            counters.init.load(Ordering::SeqCst)
        )
        .unwrap();
        av_refstruct_unref(&mut e1);
        writeln!(out, "pool return: reset={}", counters.reset.load(Ordering::SeqCst)).unwrap();
        let mut e3 = Some(av_refstruct_pool_get(pool.as_ref().unwrap()).expect("e3"));
        writeln!(
            out,
            "pool reuse: init={} value={}",
            counters.init.load(Ordering::SeqCst),
            e3.as_ref().unwrap().data()
        )
        .unwrap();
        av_refstruct_unref(&mut e3);
        av_refstruct_pool_uninit(&mut pool);
        writeln!(
            out,
            "pool uninit: null={} free_entry={} pool_free={}",
            yesno(pool.is_none()),
            counters.free_entry.load(Ordering::SeqCst),
            counters.pool_free.load(Ordering::SeqCst)
        )
        .unwrap();
        av_refstruct_unref(&mut e2);
        writeln!(
            out,
            "pool last out: free_entry={} pool_free={}",
            counters.free_entry.load(Ordering::SeqCst),
            counters.pool_free.load(Ordering::SeqCst)
        )
        .unwrap();
    }

    // --- ZERO_EVERY_TIME ---
    {
        let mut pool = Some(
            av_refstruct_pool_alloc::<i32>(
                AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME | AV_REFSTRUCT_POOL_FLAG_NO_ZEROING,
            )
            .expect("pool"),
        );
        let mut e = Some(av_refstruct_pool_get(pool.as_ref().unwrap()).expect("e"));
        *e.as_mut().unwrap().data_mut().unwrap() = 55;
        av_refstruct_unref(&mut e);
        let e = av_refstruct_pool_get(pool.as_ref().unwrap()).expect("e");
        writeln!(out, "zero every time: {}", e.data()).unwrap();
        drop(e);
        av_refstruct_pool_uninit(&mut pool);
    }

    // --- init error path ---
    {
        let (c1, c2, c3) = (
            Arc::clone(&counters),
            Arc::clone(&counters),
            Arc::clone(&counters),
        );
        let mut pool = Some(
            av_refstruct_pool_alloc_ext::<i32>(
                AV_REFSTRUCT_POOL_FLAG_RESET_ON_INIT_ERROR
                    | AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR,
                None,
                Some(Box::new(|_opaque, obj: &mut i32| {
                    *obj = 77;
                    -123
                })),
                Some(Box::new(move |_opaque, obj: &mut i32| {
                    c1.reset.fetch_add(1, Ordering::SeqCst);
                    *obj += 1;
                })),
                Some(Box::new(move |_opaque, _obj: i32| {
                    c2.free_entry.fetch_add(1, Ordering::SeqCst);
                })),
                Some(Box::new(move |_opaque| {
                    c3.pool_free.fetch_add(1, Ordering::SeqCst);
                })),
            )
            .expect("pool"),
        );
        let before_reset = counters.reset.load(Ordering::SeqCst);
        let before_free = counters.free_entry.load(Ordering::SeqCst);
        let e = av_refstruct_pool_get(pool.as_ref().unwrap());
        writeln!(
            out,
            "init fail: null={} reset={} free_entry={}",
            yesno(e.is_none()),
            counters.reset.load(Ordering::SeqCst) - before_reset,
            counters.free_entry.load(Ordering::SeqCst) - before_free
        )
        .unwrap();
        av_refstruct_pool_uninit(&mut pool);
        writeln!(
            out,
            "init fail pool_free: {}",
            counters.pool_free.load(Ordering::SeqCst)
        )
        .unwrap();
    }

    out
}

#[test]
fn refstruct_matches_oracle() {
    let _guard = lock();
    assert_eq!(refstruct_upstream_output(), REFSTRUCT_EXPECTED);
}

#[test]
fn refstruct_shared_across_threads() {
    let _guard = lock();
    let free_calls = Arc::new(AtomicI32::new(0));
    let fc = Arc::clone(&free_calls);
    let base = Arc::new(
        av_refstruct_alloc_ext(
            5i32,
            0,
            None,
            Some(Box::new(move |_opaque, _value: i32| {
                fc.fetch_add(1, Ordering::SeqCst);
            })),
        )
        .expect("alloc"),
    );
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let base = Arc::clone(&base);
            std::thread::spawn(move || {
                for _ in 0..100 {
                    let mut r = Some((*base).clone());
                    assert!(!av_refstruct_exclusive(r.as_ref().unwrap()));
                    av_refstruct_unref(&mut r);
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().expect("worker");
    }
    assert_eq!(free_calls.load(Ordering::SeqCst), 0);
    assert!(av_refstruct_exclusive(&base));
    drop(base);
    assert_eq!(free_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn refstruct_oom_paths() {
    let _guard = lock();
    let _limit = MaxAllocGuard::set(1);
    assert!(av_refstruct_alloc_ext(0i32, 0, None, None).is_none());
    assert!(av_refstruct_allocz::<i32>().is_none());
    assert!(av_refstruct_pool_alloc::<i32>(0).is_none());
    assert!(AVThreadMessageQueue::<i32>::alloc(4).is_err());
}

// =========================================================================
// libavutil/threadmessage.c
// =========================================================================

/// Exact stdout of the threadmessage C harness built against release/9.1.
const THREADMESSAGE_EXPECTED: &str = r##"alloc: ret=0 nonnull=1
alloc too big: 1
send 1: 0
send 2: 0
send 3: 0
send 4: 0
nb_elems full: 4
send full nonblock: 1
recv: ret=0 value=1
recv: ret=0 value=2
recv: ret=0 value=3
recv: ret=0 value=4
recv empty nonblock: 1
send after err: 1
recv with pending: ret=0 value=7
recv after err: 1
flush: freed=2 sum=30 nb=0
free: null=1
threaded: sum=150
flush without free_func: before=2 after=2
"##;

/// 1:1 replay of the threadmessage C harness (plus the separately measured
/// no-free-func flush quirk).
fn threadmessage_upstream_output() -> String {
    let mut out = String::new();

    let mut mq = Some(AVThreadMessageQueue::<i32>::alloc(4).expect("alloc"));
    writeln!(out, "alloc: ret=0 nonnull={}", yesno(mq.is_some())).unwrap();
    let err = AVThreadMessageQueue::<i32>::alloc(i32::MAX as usize)
        .err()
        .expect("alloc must fail");
    writeln!(out, "alloc too big: {}", yesno(err == averror(EINVAL))).unwrap();

    let mq_ref = mq.as_ref().unwrap();
    for v in 1..=4 {
        let ret = mq_ref.send(v, 0);
        writeln!(out, "send {v}: {ret}").unwrap();
    }
    writeln!(out, "nb_elems full: {}", mq_ref.nb_elems()).unwrap();
    writeln!(
        out,
        "send full nonblock: {}",
        yesno(mq_ref.send(99, AV_THREAD_MESSAGE_NONBLOCK) == averror(EAGAIN))
    )
    .unwrap();
    for _ in 0..4 {
        let (ret, value) = match mq_ref.recv(AV_THREAD_MESSAGE_NONBLOCK) {
            Ok(v) => (0, v),
            Err(e) => (e, 0),
        };
        writeln!(out, "recv: ret={ret} value={value}").unwrap();
    }
    writeln!(
        out,
        "recv empty nonblock: {}",
        yesno(mq_ref.recv(AV_THREAD_MESSAGE_NONBLOCK) == Err(averror(EAGAIN)))
    )
    .unwrap();

    mq_ref.set_err_send(averror(32)); // EPIPE
    writeln!(
        out,
        "send after err: {}",
        yesno(mq_ref.send(0, 0) == averror(32))
    )
    .unwrap();
    mq_ref.set_err_send(0);

    mq_ref.set_err_recv(AVERROR_EOF);
    mq_ref.send(7, 0);
    let (ret, value) = match mq_ref.recv(0) {
        Ok(v) => (0, v),
        Err(e) => (e, 0),
    };
    writeln!(out, "recv with pending: ret={ret} value={value}").unwrap();
    writeln!(
        out,
        "recv after err: {}",
        yesno(mq_ref.recv(0) == Err(AVERROR_EOF))
    )
    .unwrap();
    mq_ref.set_err_recv(0);

    mq_ref.send(10, 0);
    mq_ref.send(20, 0);
    let freed = Arc::new(AtomicI32::new(0));
    let freed_sum = Arc::new(AtomicI32::new(0));
    let (f, s) = (Arc::clone(&freed), Arc::clone(&freed_sum));
    mq_ref.set_free_func(Some(Box::new(move |msg: i32| {
        f.fetch_add(1, Ordering::SeqCst);
        s.fetch_add(msg, Ordering::SeqCst);
    })));
    mq_ref.flush();
    writeln!(
        out,
        "flush: freed={} sum={} nb={}",
        freed.load(Ordering::SeqCst),
        freed_sum.load(Ordering::SeqCst),
        mq_ref.nb_elems()
    )
    .unwrap();

    av_thread_message_queue_free(&mut mq);
    writeln!(out, "free: null={}", yesno(mq.is_none())).unwrap();

    // Blocking send/recv across threads (capacity 1).
    let mq = Arc::new(AVThreadMessageQueue::<i32>::alloc(1).expect("alloc"));
    let producer = Arc::clone(&mq);
    let handle = std::thread::spawn(move || {
        for v in [10, 20, 30, 40, 50] {
            producer.send(v, 0);
        }
    });
    let mut sum = 0;
    for _ in 0..5 {
        sum += mq.recv(0).expect("recv");
    }
    handle.join().expect("producer");
    writeln!(out, "threaded: sum={sum}").unwrap();
    drop(mq);

    // Upstream quirk: flush only drains when a free callback is installed.
    let mq = AVThreadMessageQueue::<i32>::alloc(4).expect("alloc");
    mq.send(1, 0);
    mq.send(2, 0);
    let before = mq.nb_elems();
    mq.flush();
    writeln!(out, "flush without free_func: before={before} after={}", mq.nb_elems())
        .unwrap();

    out
}

#[test]
fn threadmessage_matches_oracle() {
    let _guard = lock();
    assert_eq!(threadmessage_upstream_output(), THREADMESSAGE_EXPECTED);
}

// =========================================================================
// libavutil/slicethread.c
// =========================================================================

struct SliceStats {
    counts: [AtomicI32; 32],
    calls: AtomicI32,
    max_threadnr: AtomicI32,
    bad_params: AtomicI32,
    main_calls: AtomicI32,
    expected_jobs: usize,
    expected_threads: usize,
    fail_all: AtomicI32,
    main_ret: i32,
}

impl SliceStats {
    fn new(expected_jobs: usize, expected_threads: usize) -> Arc<Self> {
        Arc::new(Self {
            counts: std::array::from_fn(|_| AtomicI32::new(0)),
            calls: AtomicI32::new(0),
            max_threadnr: AtomicI32::new(0),
            bad_params: AtomicI32::new(0),
            main_calls: AtomicI32::new(0),
            expected_jobs,
            expected_threads,
            fail_all: AtomicI32::new(0),
            main_ret: 0,
        })
    }

    fn unique_jobs(&self, nb_jobs: usize) -> usize {
        (0..nb_jobs)
            .filter(|&i| self.counts[i].load(Ordering::SeqCst) != 0)
            .count()
    }

    fn dump(&self, label: &str, nb_jobs: usize, ret: i32) -> String {
        format!(
            "{}: ret={} calls={} unique={} max_threadnr={} bad_params={} main_calls={}\n",
            label,
            ret,
            self.calls.load(Ordering::SeqCst),
            self.unique_jobs(nb_jobs),
            self.max_threadnr.load(Ordering::SeqCst),
            self.bad_params.load(Ordering::SeqCst),
            self.main_calls.load(Ordering::SeqCst),
        )
    }
}

fn slice_worker(
    s: &Arc<SliceStats>,
    jobnr: usize,
    threadnr: usize,
    nb_jobs: usize,
    nb_threads: usize,
) -> i32 {
    s.calls.fetch_add(1, Ordering::SeqCst);
    if jobnr < s.counts.len() {
        s.counts[jobnr].fetch_add(1, Ordering::SeqCst);
    }
    s.max_threadnr
        .fetch_max(threadnr as i32, Ordering::SeqCst);
    if nb_jobs != s.expected_jobs || nb_threads != s.expected_threads {
        s.bad_params.fetch_add(1, Ordering::SeqCst);
    }
    s.fail_all.load(Ordering::SeqCst)
}

fn slice_main(s: &Arc<SliceStats>) -> i32 {
    s.main_calls.fetch_add(1, Ordering::SeqCst);
    s.main_ret
}

/// Exact stdout of the slicethread C harness built against release/9.1.
const SLICETHREAD_EXPECTED: &str = r##"create 1: ret=1 nonnull=1
exec 1: ret=0 calls=5 unique=5 max_threadnr=0 bad_params=0 main_calls=0
free 1: null=1
create 2: ret=2
exec 2: ret=0 calls=5 unique=5 max_threadnr=1 bad_params=0 main_calls=0
create 3: ret=2
exec 3: ret=0 calls=5 unique=5 max_threadnr=1 bad_params=0 main_calls=0
create 4: ret=2
exec 4: ret=0 calls=1 unique=1 max_threadnr=0 bad_params=0 main_calls=1
create 5: ret=1
exec 5: ret=-7 calls=1 unique=1 max_threadnr=0 bad_params=0 main_calls=0
create 6: ret=2
exec 6: ret=-42 calls=1 unique=1 max_threadnr=0 bad_params=0 main_calls=1
create auto: in_range=1
"##;

fn no_main() -> Option<fn(&Arc<SliceStats>) -> i32> {
    None
}

/// 1:1 replay of the slicethread C harness.
fn slicethread_upstream_output() -> String {
    let mut out = String::new();

    // 1: one thread, no main func: caller runs every job.
    let stats = SliceStats::new(5, 1);
    let mut ctx: Option<AVSliceThread<Arc<SliceStats>>> =
        Some(avpriv_slicethread_create2(Arc::clone(&stats), slice_worker, no_main(), 1).expect("create"));
    writeln!(
        out,
        "create 1: ret={} nonnull={}",
        ctx.as_ref().unwrap().nb_threads(),
        yesno(ctx.is_some())
    )
    .unwrap();
    let ret = ctx.as_mut().unwrap().execute2(5, 0);
    out.push_str(&stats.dump("exec 1", 5, ret));
    avpriv_slicethread_free(&mut ctx);
    writeln!(out, "free 1: null={}", yesno(ctx.is_none())).unwrap();

    // 2: two threads, no main func.
    let stats = SliceStats::new(5, 2);
    let mut ctx: Option<AVSliceThread<Arc<SliceStats>>> =
        Some(avpriv_slicethread_create2(Arc::clone(&stats), slice_worker, no_main(), 2).expect("create"));
    writeln!(out, "create 2: ret={}", ctx.as_ref().unwrap().nb_threads()).unwrap();
    let ret = ctx.as_mut().unwrap().execute2(5, 0);
    out.push_str(&stats.dump("exec 2", 5, ret));
    avpriv_slicethread_free(&mut ctx);

    // 3: two threads, main func present but not executed.
    let stats = SliceStats::new(5, 2);
    let mut ctx: Option<AVSliceThread<Arc<SliceStats>>> = Some(
        avpriv_slicethread_create2(Arc::clone(&stats), slice_worker, Some(slice_main), 2)
            .expect("create"),
    );
    writeln!(out, "create 3: ret={}", ctx.as_ref().unwrap().nb_threads()).unwrap();
    let ret = ctx.as_mut().unwrap().execute2(5, 0);
    out.push_str(&stats.dump("exec 3", 5, ret));
    avpriv_slicethread_free(&mut ctx);

    // 4: two threads, main func executed, single job.
    let stats = SliceStats::new(1, 1);
    let mut ctx: Option<AVSliceThread<Arc<SliceStats>>> = Some(
        avpriv_slicethread_create2(Arc::clone(&stats), slice_worker, Some(slice_main), 2)
            .expect("create"),
    );
    writeln!(out, "create 4: ret={}", ctx.as_ref().unwrap().nb_threads()).unwrap();
    let ret = ctx.as_mut().unwrap().execute2(1, 1);
    out.push_str(&stats.dump("exec 4", 1, ret));
    avpriv_slicethread_free(&mut ctx);

    // 5: worker error aborts the remaining jobs.
    let stats = SliceStats::new(3, 1);
    stats.fail_all.store(-7, Ordering::SeqCst);
    let mut ctx: Option<AVSliceThread<Arc<SliceStats>>> =
        Some(avpriv_slicethread_create2(Arc::clone(&stats), slice_worker, no_main(), 1).expect("create"));
    writeln!(out, "create 5: ret={}", ctx.as_ref().unwrap().nb_threads()).unwrap();
    let ret = ctx.as_mut().unwrap().execute2(3, 0);
    out.push_str(&stats.dump("exec 5", 3, ret));
    avpriv_slicethread_free(&mut ctx);

    // 6: main func error wins over the worker error.
    let stats = SliceStats::new(1, 1);
    stats.fail_all.store(-7, Ordering::SeqCst);
    let stats = {
        let mut s = stats;
        // main_ret is a plain field set before the context is built.
        let inner = Arc::get_mut(&mut s).unwrap();
        inner.main_ret = -42;
        s
    };
    let mut ctx: Option<AVSliceThread<Arc<SliceStats>>> = Some(
        avpriv_slicethread_create2(Arc::clone(&stats), slice_worker, Some(slice_main), 2)
            .expect("create"),
    );
    writeln!(out, "create 6: ret={}", ctx.as_ref().unwrap().nb_threads()).unwrap();
    let ret = ctx.as_mut().unwrap().execute2(1, 1);
    out.push_str(&stats.dump("exec 6", 1, ret));
    avpriv_slicethread_free(&mut ctx);

    // 7: automatic thread count.
    let ctx = avpriv_slicethread_create2(SliceStats::new(2, 0), slice_worker, no_main(), 0)
        .expect("create");
    let ret = ctx.nb_threads();
    writeln!(out, "create auto: in_range={}", yesno((1..=16).contains(&ret))).unwrap();

    out
}

#[test]
fn slicethread_matches_oracle() {
    let _guard = lock();
    assert_eq!(slicethread_upstream_output(), SLICETHREAD_EXPECTED);
}

#[test]
fn slicethread_runs_every_job_once() {
    let _guard = lock();
    for nb_jobs in 1..=13usize {
        for nb_threads in 1..=4i32 {
            let nb_active = nb_jobs.min(nb_threads as usize);
            for has_main in [false, true] {
                for execute_main in [0, 1] {
                    // Upstream trap: main_func with a single thread waits for a
                    // worker that does not exist.
                    if has_main && nb_threads == 1 && execute_main == 1 {
                        continue;
                    }
                    let stats = SliceStats::new(nb_jobs, nb_active);
                    let mut ctx = if has_main {
                        avpriv_slicethread_create2(
                            Arc::clone(&stats),
                            slice_worker,
                            Some(slice_main),
                            nb_threads,
                        )
                        .expect("create")
                    } else {
                        avpriv_slicethread_create2(
                            Arc::clone(&stats),
                            slice_worker,
                            no_main(),
                            nb_threads,
                        )
                        .expect("create")
                    };
                    let ret = ctx.execute2(nb_jobs as i32, execute_main);
                    assert_eq!(
                        ret, 0,
                        "jobs={nb_jobs} threads={nb_threads} main={has_main} exec_main={execute_main}"
                    );
                    assert_eq!(stats.calls.load(Ordering::SeqCst), nb_jobs as i32);
                    assert_eq!(stats.bad_params.load(Ordering::SeqCst), 0);
                    for (j, count) in stats.counts.iter().enumerate().take(nb_jobs) {
                        assert_eq!(
                            count.load(Ordering::SeqCst),
                            1,
                            "job {j} jobs={nb_jobs} threads={nb_threads} main={has_main} exec_main={execute_main}"
                        );
                    }
                    assert_eq!(
                        stats.main_calls.load(Ordering::SeqCst),
                        i32::from(has_main && execute_main == 1)
                    );
                    assert!((stats.max_threadnr.load(Ordering::SeqCst) as usize) < nb_active);
                    drop(ctx);
                }
            }
        }
    }
}

// =========================================================================
// libavutil/time.c
// =========================================================================

#[test]
fn time_matches_oracle() {
    let _guard = lock();

    // C harness: monotonic: 1
    assert_eq!(av_gettime_relative_is_monotonic(), 1);

    let t0 = av_gettime();
    let r0 = av_gettime_relative();
    // C harness: usleep returns: 0 0
    let m0 = av_usleep(10_000);
    let r1 = av_gettime_relative();
    // C harness: relative delta >= 10000: 1
    assert!(r1 - r0 >= 10_000, "delta {}", r1 - r0);
    // C harness: relative nondecreasing: 1
    assert!(r1 >= r0);
    // C harness: gettime near clock: 1
    let clock_us = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_micros() as i64;
    assert!((t0 - clock_us).abs() < 5_000_000);
    let m1 = av_usleep(0);
    let m2 = av_usleep(1);
    assert_eq!(m0, 0);
    assert_eq!(m1, 0);
    assert_eq!(m2, 0);
    // C harness: wall advanced: 1
    assert!(av_gettime() >= t0);
}
