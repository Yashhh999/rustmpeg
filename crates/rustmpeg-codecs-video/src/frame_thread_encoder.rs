//! `libavcodec/frame_thread_encoder.c` (+ `frame_thread_encoder.h`,
//! `pthread_internal.h`) port — the frame-level multithreading encoder wrapper
//! (`FF_THREAD_FRAME`).
//!
//! The C file implements a ring buffer of `BUFFER_SIZE = MAX_THREADS + 2`
//! tasks shared between the calling (main) thread and `thread_count` worker
//! threads. The main thread submits whole `AVFrame`s and collects encoded
//! `AVPacket`s strictly in FIFO order; the workers run the codec's encode
//! callback (`ff_encode_encode_cb`) on the submitted frames. The ring is
//! sized so that at most `thread_count + 1` tasks are outstanding, which lets
//! the main thread distinguish "no task" from "buffer full" modulo the ring
//! size (see the C comment on `BUFFER_SIZE`).
//!
//! # C -> Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `pthread_mutex_t task_fifo_mutex` / `finished_task_mutex` | [`Mutex<()>`] (poison-tolerant lock) |
//! | `pthread_cond_t task_fifo_cond` / `finished_task_cond` | [`Condvar`] |
//! | `unsigned pthread_init_cnt` | plain `u32` = 4 (C `ff_pthread_init` stores the count of initialized mutexes+conds; here 2 mutexes + 2 conds) |
//! | `unsigned max_tasks` | plain `u32` (set once at init, never mutated) |
//! | `Task tasks[BUFFER_SIZE]` | [`Vec<Task>`] of [`BUFFER_SIZE`] entries |
//! | `unsigned next_task_index` / `task_index` / `finished_task_index` | [`AtomicU32`] (C guards the first two with `task_fifo_mutex` and the last with `finished_task_mutex`; the atomics carry the same synchronization, see below) |
//! | `pthread_t worker[MAX_THREADS]` | [`Vec<JoinHandle<()>>`] owned by the outer [`ThreadContext`] |
//! | `atomic_int exit` | [`AtomicI32`] (0 = run, 1 = exit) |
//! | `av_cold` | [`#[cold]`] |
//! | `DEFINE_OFFSET_ARRAY(...)` | [`THREAD_CTX_OFFSETS`] (Rust-layout offsets, see below) |
//! | `ff_pthread_init`/`ff_pthread_free` | *not ported* — `Mutex`/`Condvar` init/destroy implicitly; `pthread_init_cnt` stores the C count (4) |
//! | `pthread_create` | [`std::thread::Builder::spawn`] (a spawn failure maps to `AVERROR(errno)`) |
//! | `av_mallocz` / `av_freep` | `Arc::new` / `drop` (OOM panics instead of returning `AVERROR(ENOMEM)`) |
//!
//! # Mapping onto the local codec model
//!
//! * The C stores the `ThreadContext *` in `avctx->internal->frame_thread_encoder`
//!   and later reads it back from there. The local [`AVCodecContext`] has no
//!   such field (and this crate may not extend `rustmpeg-codec-core`), so the
//!   port returns the [`ThreadContext`] to the caller instead:
//!   [`ff_frame_thread_encoder_init`] yields `Ok(None)` when frame threading is
//!   not enabled (C `return 0` before allocating) and `Ok(Some(c))` otherwise.
//!   The caller passes `c` to [`ff_thread_video_encode_frame`] /
//!   [`ff_frame_thread_encoder_free`].
//! * C re-opens `avctx->codec` for every worker (`avcodec_alloc_context3` +
//!   `avcodec_open2`). The local `AVCodec` is a descriptor without a factory
//!   and encoder instances are not cloneable, so the init takes a
//!   `new_encoder` closure that returns a fresh [`AVCodecHandle`] per worker
//!   (the C `avcodec_open2(thread_avctx, avctx->codec, NULL)` step).
//! * `AVCodecContext` fields that do not exist in the local model are not
//!   modeled (documented per-site): `active_thread_type`, `intra_matrix`,
//!   `chroma_intra_matrix`, `inter_matrix`, `opaque`, `get_encode_buffer`,
//!   `execute`, `execute2`, `stats_in`, and the private `priv_class` /
//!   `priv_data` option copy. The corresponding C statements are no-ops here.
//! * `av_assert0(!avctx->internal->frame_thread_encoder)` (no double init) and
//!   the worker-context `av_assert0` are not representable; the caller must
//!   not init twice. `av_assert1(!*got_packet_ptr)` becomes a `debug_assert!`.
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * The crate root is `#![forbid(unsafe_code)]`; the port uses only safe
//!   `std::sync` primitives. The C ring-buffer ownership protocol (each task
//!   slot is owned by exactly one thread at a time) is expressed with
//!   per-slot [`Mutex`]es around the payload (`indata`/`outdata`) and
//!   atomics for the metadata (`return_code`/`finished`/`got_packet`). The
//!   protocol guarantees the per-slot mutexes never contend, so the
//!   concurrency of the C original is preserved.
//! * C reads/writes `next_task_index`/`task_index` under `task_fifo_mutex`
//!   and `finished_task_index` under `finished_task_mutex`. The Rust port
//!   uses [`AtomicU32`] for all three (the mutexes are still taken around the
//!   index updates, so the happens-before edges are identical). The main
//!   thread is the only writer of `task_index`/`finished_task_index`; the
//!   workers only read `task_index` (under `task_fifo_mutex`).
//! * C `pthread_cond_signal` maps to [`Condvar::notify_one`] and
//!   `pthread_cond_broadcast` to [`Condvar::notify_all`].
//! * Rust `Mutex::lock` can fail with a `PoisonError` if a thread panics
//!   while holding the lock (C has no equivalent). The crate-wide convention
//!   (`rustmpeg-util` `refstruct`/`slicethread`, `mpegpicture`) is
//!   poison-tolerant: `unwrap_or_else(PoisonError::into_inner)`.
//! * [`THREAD_CTX_OFFSETS`] mirrors the C `DEFINE_OFFSET_ARRAY` table, but its
//!   values are *Rust* layout offsets (`core::mem::offset_of!`), not C ABI
//!   offsets. It is kept for structural fidelity only; nothing in this port
//!   consumes it (the C consumer, `ff_pthread_init`/`ff_pthread_free`, is not
//!   ported).
//! * The C `ff_frame_thread_encoder_free` guards the exit signaling with
//!   `avctx->thread_count > 0` (the mutexes may be uninitialized after a
//!   failed `ff_pthread_init`). Rust `Mutex`/`Condvar` always initialize, so
//!   the guard is unnecessary; [`ff_frame_thread_encoder_free`] always
//!   signals and joins.
//!
//! # Traps
//!
//! * `av_frame_move_ref` has `debug_assert!(dst.width == 0 && dst.height == 0)`:
//!   a task slot's `indata` is always empty when the main thread submits into
//!   it (fresh slot, or emptied by the worker's move-out), and the worker
//!   moves into a fresh `AVFrame`. Keep it that way.
//! * The backpressure condition uses *unsigned* C arithmetic
//!   `(task_index - finished_task_index + max_tasks) % max_tasks`; the Rust
//!   port uses `wrapping_sub`/`wrapping_add` to reproduce the wrap when
//!   `task_index < finished_task_index` after a ring wrap.
//! * `ff_thread_video_encode_frame` returns 0 both when "no packet was
//!   collected now" and when the collected task's `return_code` is 0; only
//!   `got_packet_ptr` distinguishes them (C `av_assert1` requires the caller
//!   to pass `*got_packet_ptr == 0`).
//! * Upstream property (not a porting bug): the C worker reads
//!   `task->indata`/`task->outdata` without a lock, relying on the ring
//!   ownership protocol. The Rust per-slot `Mutex`es are a safe encoding of
//!   that protocol, not an extra synchronization requirement.
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, avcodec_free_context, avcodec_open2, avcodec_parameters_from_context,
    avcodec_parameters_to_context, AVCodecContext, AVCodecHandle,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_FFVHUFF, AV_CODEC_ID_HUFFYUV, AV_CODEC_ID_MJPEG,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::decode::{av_packet_alloc, av_packet_move_ref};
use rustmpeg_codec_core::encode::ff_encode_encode_cb;
use rustmpeg_util::{
    av_cpu_count, av_frame_alloc, av_frame_move_ref, av_log, av_opt_copy, av_opt_get_int, averror,
    AVFrame, AVPacket, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_WARNING,
};

use rustmpeg_codec_core::avcodec::{
    AV_CODEC_FLAG_PASS1, AV_CODEC_FLAG_QSCALE, FF_THREAD_FRAME,
};

/// `MAX_THREADS` (frame_thread_encoder.c).
pub const MAX_THREADS: usize = 64;

/// `BUFFER_SIZE` (frame_thread_encoder.c): `MAX_THREADS + 2`. There can be as
/// many as `MAX_THREADS + 1` outstanding tasks; the additional `+ 1` lets the
/// main thread distinguish "zero outstanding" from "MAX_THREADS + 1
/// outstanding" modulo the number of buffers.
pub const BUFFER_SIZE: usize = MAX_THREADS + 2;

/// `AV_CODEC_CAP_FRAME_THREADS` (libavcodec/codec.h, release/9.1).
///
/// Not defined in `rustmpeg-codec-core` (the local codec descriptors carry
/// `capabilities == 0`); kept here so the gating check is bit-exact.
pub const AV_CODEC_CAP_FRAME_THREADS: i64 = 1 << 12;

/// `THREAD_SENTINEL` (`pthread_internal.h`): 0. Forbids putting a
/// mutex/condition variable at the front of an offset array.
pub const THREAD_SENTINEL: u32 = 0;

/// POSIX `EINVAL`.
const EINVAL: i32 = 22;
/// POSIX `ENOMEM`.
const ENOMEM: i32 = 12;

/// `thread_ctx_offsets` — the
/// `DEFINE_OFFSET_ARRAY(ThreadContext, thread_ctx, pthread_init_cnt,
/// (OFF(task_fifo_mutex), OFF(finished_task_mutex)),
/// (OFF(task_fifo_cond), OFF(finished_task_cond)))` table from
/// frame_thread_encoder.c.
///
/// C layout: `{ offsetof(ThreadContext, pthread_init_cnt),
/// offsetof(ThreadContext, task_fifo_mutex), offsetof(ThreadContext,
/// finished_task_mutex), THREAD_SENTINEL, offsetof(ThreadContext,
/// task_fifo_cond), offsetof(ThreadContext, finished_task_cond),
/// THREAD_SENTINEL }`, consumed by `ff_pthread_init`/`ff_pthread_free`
/// (pthread.c) to initialize/destroy the mutex+cond in place. The values here
/// are Rust layout offsets (see module docs); the table is not consumed by
/// anything in this port.
pub const THREAD_CTX_OFFSETS: [u32; 7] = [
    core::mem::offset_of!(Inner, pthread_init_cnt) as u32,
    core::mem::offset_of!(Inner, task_fifo_mutex) as u32,
    core::mem::offset_of!(Inner, finished_task_mutex) as u32,
    THREAD_SENTINEL,
    core::mem::offset_of!(Inner, task_fifo_cond) as u32,
    core::mem::offset_of!(Inner, finished_task_cond) as u32,
    THREAD_SENTINEL,
];

/// C `Task` (frame_thread_encoder.c).
///
/// The payload (`indata`/`outdata`) is owned by exactly one thread at a time
/// (the ring protocol); the per-slot [`Mutex`] is a safe encoding of that
/// ownership and never contends. The metadata (`return_code`/`finished`/
/// `got_packet`) is guarded by `finished_task_mutex` in C; here it is
/// atomic (the mutex is still taken around the updates, so the happens-before
/// edges are identical).
pub struct Task {
    /// C `AVFrame *indata` (allocated once, moved into by the main thread,
    /// moved out by the worker).
    pub indata: Mutex<AVFrame>,
    /// C `AVPacket *outdata` (allocated once, written by the worker, moved
    /// out by the main thread).
    pub outdata: Mutex<AVPacket>,
    /// C `int return_code`.
    pub return_code: AtomicI32,
    /// C `int finished`.
    pub finished: AtomicBool,
    /// C `int got_packet`.
    pub got_packet: AtomicBool,
}

impl Task {
    /// C `av_frame_alloc()` + `av_packet_alloc()` + zeroed metadata.
    fn new() -> Self {
        Self {
            indata: Mutex::new(av_frame_alloc()),
            outdata: Mutex::new(av_packet_alloc()),
            return_code: AtomicI32::new(0),
            finished: AtomicBool::new(false),
            got_packet: AtomicBool::new(false),
        }
    }
}

/// The C `ThreadContext` shared state (everything except the C
/// `pthread_t worker[MAX_THREADS]` array, which the outer [`ThreadContext`]
/// owns as [`JoinHandle`]s).
struct Inner {
    /// C `pthread_mutex_t task_fifo_mutex` (guards `next_task_index`).
    task_fifo_mutex: Mutex<()>,
    /// C `pthread_cond_t task_fifo_cond`.
    task_fifo_cond: Condvar,
    /// C `unsigned pthread_init_cnt` (C `ff_pthread_init` stores 2 mutexes +
    /// 2 conds = 4).
    pthread_init_cnt: u32,
    /// C `unsigned max_tasks` (`thread_count + 2`).
    max_tasks: u32,
    /// C `Task tasks[BUFFER_SIZE]`.
    tasks: Vec<Task>,
    /// C `pthread_mutex_t finished_task_mutex` (guards `tasks[i].finished`).
    finished_task_mutex: Mutex<()>,
    /// C `pthread_cond_t finished_task_cond`.
    finished_task_cond: Condvar,
    /// C `unsigned next_task_index` (next slot for a worker to encode).
    next_task_index: AtomicU32,
    /// C `unsigned task_index` (next slot for the main thread to submit).
    task_index: AtomicU32,
    /// C `unsigned finished_task_index` (oldest outstanding slot).
    finished_task_index: AtomicU32,
    /// C `atomic_int exit` (0 = run, 1 = exit).
    exit: AtomicI32,
}

/// The C `ThreadContext` handle: the shared state ([`Inner`]) plus the worker
/// threads. Dropping it (or calling [`ff_frame_thread_encoder_free`]) signals
/// the workers to exit and joins them.
pub struct ThreadContext {
    inner: Arc<Inner>,
    /// C `pthread_t worker[MAX_THREADS]` (only `thread_count` entries used).
    workers: Vec<JoinHandle<()>>,
}

impl ThreadContext {
    /// C `unsigned max_tasks` (tests/debugging).
    #[must_use]
    pub fn max_tasks(&self) -> u32 {
        self.inner.max_tasks
    }

    /// C `unsigned next_task_index` (tests/debugging).
    #[must_use]
    pub fn next_task_index(&self) -> u32 {
        self.inner.next_task_index.load(Ordering::Relaxed)
    }

    /// C `unsigned task_index` (tests/debugging).
    #[must_use]
    pub fn task_index(&self) -> u32 {
        self.inner.task_index.load(Ordering::Relaxed)
    }

    /// C `unsigned finished_task_index` (tests/debugging).
    #[must_use]
    pub fn finished_task_index(&self) -> u32 {
        self.inner.finished_task_index.load(Ordering::Relaxed)
    }

    /// C `atomic_int exit` (tests/debugging).
    #[must_use]
    pub fn exit(&self) -> i32 {
        self.inner.exit.load(Ordering::Relaxed)
    }

    /// Number of worker threads (C `avctx->thread_count` after a successful
    /// init).
    #[must_use]
    pub fn thread_count(&self) -> usize {
        self.workers.len()
    }

    /// The shared task ring (tests/debugging).
    #[must_use]
    pub fn tasks(&self) -> &[Task] {
        &self.inner.tasks
    }
}

/// Poison-tolerant mutex lock (crate-wide convention, e.g.
/// `rustmpeg-util` `refstruct`/`slicethread`, `mpegpicture`).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// C `worker()` (frame_thread_encoder.c): the per-thread task FIFO loop.
///
/// Waits for a submitted task (`next_task_index != task_index`), encodes it
/// with [`ff_encode_encode_cb`], and publishes the result under
/// `finished_task_mutex`. Exits when `exit` is set.
fn worker(c: Arc<Inner>, mut avctx: AVCodecContext) {
    // C: while (!atomic_load(&c->exit)) { ... }
    'outer: loop {
        if c.exit.load(Ordering::Relaxed) != 0 {
            break;
        }

        // C: pthread_mutex_lock(&c->task_fifo_mutex);
        let mut fifo = lock(&c.task_fifo_mutex);
        // C: while (c->next_task_index == c->task_index || atomic_load(&c->exit)) {
        while c.next_task_index.load(Ordering::Relaxed) == c.task_index.load(Ordering::Relaxed)
            || c.exit.load(Ordering::Relaxed) != 0
        {
            // C: if (atomic_load(&c->exit)) { unlock; goto end; }
            if c.exit.load(Ordering::Relaxed) != 0 {
                drop(fifo);
                break 'outer;
            }
            // C: pthread_cond_wait(&c->task_fifo_cond, &c->task_fifo_mutex);
            fifo = c
                .task_fifo_cond
                .wait(fifo)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        // C: task_index = c->next_task_index;
        // C: c->next_task_index = (c->next_task_index + 1) % c->max_tasks;
        let task_index = c.next_task_index.load(Ordering::Relaxed);
        c.next_task_index
            .store((task_index + 1) % c.max_tasks, Ordering::Relaxed);
        // C: pthread_mutex_unlock(&c->task_fifo_mutex);
        drop(fifo);

        // The main thread ensures that any two outstanding tasks have
        // different indices, ergo each worker thread owns its element of
        // c->tasks with the exception of `finished`, which is shared with the
        // main thread and guarded by `finished_task_mutex`.
        let task = &c.tasks[task_index as usize];

        // C: frame = task->indata;  (the worker owns the slot's frame)
        let mut frame = AVFrame::new();
        {
            let mut indata = lock(&task.indata);
            av_frame_move_ref(&mut frame, &mut indata);
        }
        // C: pkt = task->outdata;
        // C: ret = ff_encode_encode_cb(avctx, pkt, frame, &task->got_packet);
        let mut got_packet = false;
        let ret = {
            let mut outdata = lock(&task.outdata);
            ff_encode_encode_cb(&mut avctx, &mut outdata, Some(&mut frame), &mut got_packet)
        };

        // C: pthread_mutex_lock(&c->finished_task_mutex);
        {
            let _finished = lock(&c.finished_task_mutex);
            // C: task->return_code = ret; task->finished = 1;
            task.return_code.store(ret.err().unwrap_or(0), Ordering::Relaxed);
            task.got_packet.store(got_packet, Ordering::Relaxed);
            task.finished.store(true, Ordering::Release);
            // C: pthread_cond_signal(&c->finished_task_cond);
            c.finished_task_cond.notify_one();
        }
        // C: pthread_mutex_unlock(&c->finished_task_mutex);
    }

    // C: end: avcodec_free_context(&avctx); return NULL;
    avcodec_free_context(&mut Some(avctx));
}

/// C `ff_frame_thread_encoder_init()`.
///
/// Returns `Ok(None)` when frame threading is not enabled (C `return 0`
/// before allocating the context) and `Ok(Some(c))` on success.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when `thread_count > MAX_THREADS`, or the first error
/// from `avcodec_parameters_from_context` / `avcodec_parameters_to_context` /
/// `av_opt_copy` / `avcodec_open2` / thread spawn (C `goto fail`). On error
/// the already-spawned workers are joined and `avctx`'s `threads` option is
/// set to the number of successfully created workers (C `avctx->thread_count
/// = i`).
pub fn ff_frame_thread_encoder_init<F>(
    avctx: &mut AVCodecContext,
    new_encoder: F,
) -> Result<Option<ThreadContext>, i32>
where
    F: Fn() -> Option<AVCodecHandle>,
{
    // C: if (!(avctx->thread_type & FF_THREAD_FRAME) ||
    //          !(avctx->codec->capabilities & AV_CODEC_CAP_FRAME_THREADS))
    //        return 0;
    let codec_caps = i64::from(avctx.codec.map_or(0, |c| c.capabilities));
    if avctx.option_int("thread_type") & FF_THREAD_FRAME == 0
        || codec_caps & AV_CODEC_CAP_FRAME_THREADS == 0
    {
        return Ok(None);
    }

    // C: MJPEG without a constant quantizer: force thread count to 1 when
    //    auto, warn when > 1.
    if avctx.option_int("threads") == 0
        && avctx.codec_id == AV_CODEC_ID_MJPEG
        && avctx.flags() & AV_CODEC_FLAG_QSCALE == 0
    {
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            "Forcing thread count to 1 for MJPEG encoding, use -thread_type slice or a constant quantizer if you want to use multiple cpu cores\n",
        );
        avctx.set_option_int("threads", 1);
    }
    if avctx.option_int("threads") > 1
        && avctx.codec_id == AV_CODEC_ID_MJPEG
        && avctx.flags() & AV_CODEC_FLAG_QSCALE == 0
    {
        av_log(
            Some(&avctx.opts),
            AV_LOG_WARNING,
            "MJPEG CBR encoding works badly with frame multi-threading, consider using -threads 1, -thread_type slice or a constant quantizer.\n",
        );
    }

    // C: huffyuv / ffvhuff: first pass or context 1 forces thread count to 1.
    if avctx.codec_id == AV_CODEC_ID_HUFFYUV || avctx.codec_id == AV_CODEC_ID_FFVHUFF {
        let mut warn = false;
        if avctx.flags() & AV_CODEC_FLAG_PASS1 != 0 {
            warn = true;
        } else if let Some(priv_data) = avctx.priv_data.as_ref() {
            // C: av_opt_get_int(avctx->priv_data, "context", 0, &tmp) >= 0 && tmp > 0
            if let Ok(tmp) = av_opt_get_int(priv_data, "context", 0) {
                if tmp > 0 {
                    // C: warn = av_opt_get_int(priv_data, "non_deterministic", 0, &tmp) < 0 || !tmp;
                    warn = match av_opt_get_int(priv_data, "non_deterministic", 0) {
                        Ok(v) => v == 0,
                        Err(_) => true,
                    };
                }
            }
        }
        if warn {
            av_log(
                Some(&avctx.opts),
                AV_LOG_WARNING,
                "Forcing thread count to 1 for huffyuv encoding with first pass or context 1\n",
            );
            avctx.set_option_int("threads", 1);
        }
    }

    // C: if (!avctx->thread_count) {
    //        avctx->thread_count = av_cpu_count();
    //        avctx->thread_count = FFMIN(avctx->thread_count, MAX_THREADS);
    //    }
    if avctx.option_int("threads") == 0 {
        let n = i64::from(av_cpu_count() as i32).min(MAX_THREADS as i64);
        avctx.set_option_int("threads", n);
    }
    // C: if (avctx->thread_count <= 1) return 0;
    if avctx.option_int("threads") <= 1 {
        return Ok(None);
    }
    // C: if (avctx->thread_count > MAX_THREADS) return AVERROR(EINVAL);
    if avctx.option_int("threads") > MAX_THREADS as i64 {
        return Err(averror(EINVAL));
    }

    let thread_count = avctx.option_int("threads") as u32;

    // C: av_assert0(!avctx->internal->frame_thread_encoder);
    //    c = avctx->internal->frame_thread_encoder = av_mallocz(sizeof(ThreadContext));
    //    if (!c) return AVERROR(ENOMEM);
    //    c->parent_avctx = avctx;
    //    ret = ff_pthread_init(c, thread_ctx_offsets);
    //    atomic_init(&c->exit, 0);
    //    c->max_tasks = avctx->thread_count + 2;
    //    for (j = 0; j < c->max_tasks; j++) { tasks[j].indata = av_frame_alloc(); tasks[j].outdata = av_packet_alloc(); }
    // Rust: `parent_avctx` is not stored (the C field is write-only in this
    // file); `ff_pthread_init` cannot fail; OOM panics.
    let inner = Arc::new(Inner {
        task_fifo_mutex: Mutex::new(()),
        task_fifo_cond: Condvar::new(),
        pthread_init_cnt: 4,
        max_tasks: thread_count + 2,
        tasks: (0..(thread_count + 2) as usize)
            .map(|_| Task::new())
            .collect(),
        finished_task_mutex: Mutex::new(()),
        finished_task_cond: Condvar::new(),
        next_task_index: AtomicU32::new(0),
        task_index: AtomicU32::new(0),
        finished_task_index: AtomicU32::new(0),
        exit: AtomicI32::new(0),
    });

    // C: par = avcodec_parameters_alloc();
    //    ret = avcodec_parameters_from_context(par, avctx);
    //    for (i = 0; i < avctx->thread_count; i++) { ... avcodec_open2 ... pthread_create ... }
    //    avcodec_parameters_free(&par);
    //    avctx->active_thread_type = FF_THREAD_FRAME;
    //    return 0;
    // Rust: `par` is a value (dropped at the end); `active_thread_type` is
    // not modeled (no local field).
    let mut par = AVCodecParameters::default();
    if let Err(e) = avcodec_parameters_from_context(&mut par, avctx) {
        return Err(e);
    }

    let mut workers = Vec::new();
    let mut i: u32 = 0;
    let result = (|| -> Result<(), i32> {
        while i < thread_count {
            // C: thread_avctx = avcodec_alloc_context3(avctx->codec);
            let mut thread_avctx = avcodec_alloc_context3(avctx.codec.as_ref());
            // C: ret = avcodec_parameters_to_context(thread_avctx, par);
            avcodec_parameters_to_context(&mut thread_avctx, &par)?;
            // C: ret = av_opt_copy(thread_avctx, avctx);
            let ret = av_opt_copy(&mut thread_avctx.opts, &avctx.opts);
            if ret < 0 {
                return Err(ret);
            }
            // C: if (avctx->codec->priv_class) av_opt_copy(priv_data, ...);
            //    -- not modeled (the local codec model has no priv_class).
            // C: thread_avctx->thread_count = 1;
            thread_avctx.set_option_int("threads", 1);
            // C: thread_avctx->active_thread_type &= ~FF_THREAD_FRAME;
            //    -- not modeled (no local active_thread_type field).
            // C: DUP_MATRIX(intra_matrix); DUP_MATRIX(chroma_intra_matrix); DUP_MATRIX(inter_matrix);
            //    -- not modeled (no local matrix fields).
            // C: thread_avctx->opaque/get_encode_buffer/execute/execute2/stats_in = avctx->...;
            //    -- not modeled (no local fields).
            // C: if ((ret = avcodec_open2(thread_avctx, avctx->codec, NULL)) < 0) goto fail;
            let handle = new_encoder().ok_or_else(|| averror(ENOMEM))?;
            avcodec_open2(&mut thread_avctx, Some(handle), None)?;
            // C: av_assert0(!thread_avctx->internal->frame_thread_encoder);
            //    thread_avctx->internal->frame_thread_encoder = c;
            //    -- not modeled; the worker receives the Arc<Inner> directly.
            // C: if ((ret = pthread_create(&c->worker[i], NULL, worker, thread_avctx))) { ret = AVERROR(ret); goto fail; }
            let inner_clone = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name(format!("frame-thread-encoder-{i}"))
                .spawn(move || worker(inner_clone, thread_avctx))
                .map_err(|e| averror(e.raw_os_error().unwrap_or(11)))?;
            workers.push(handle);
            i += 1;
        }
        Ok(())
    })();

    if let Err(ret) = result {
        // C: fail:
        //    avcodec_parameters_free(&par);
        //    avcodec_free_context(&thread_avctx);
        //    avctx->thread_count = i;
        //    av_log(avctx, AV_LOG_ERROR, "ff_frame_thread_encoder_init failed\n");
        //    ff_frame_thread_encoder_free(avctx);
        //    return ret;
        avctx.set_option_int("threads", i64::from(i));
        inner.exit.store(1, Ordering::Release);
        {
            let _fifo = lock(&inner.task_fifo_mutex);
            inner.task_fifo_cond.notify_all();
        }
        for w in workers {
            let _ = w.join();
        }
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "ff_frame_thread_encoder_init failed\n",
        );
        return Err(ret);
    }

    Ok(Some(ThreadContext { inner, workers }))
}

/// C `ff_frame_thread_encoder_free()`.
///
/// Signals the workers to exit and joins them, then releases the task ring.
/// Idempotent: a second call (or the [`Drop`] impl) is a no-op.
pub fn ff_frame_thread_encoder_free(_avctx: &AVCodecContext, c: &mut ThreadContext) {
    // C: if (avctx->thread_count > 0) {
    //        pthread_mutex_lock(&c->task_fifo_mutex);
    //        atomic_store(&c->exit, 1);
    //        pthread_cond_broadcast(&c->task_fifo_cond);
    //        pthread_mutex_unlock(&c->task_fifo_mutex);
    //        for (i = 0; i < avctx->thread_count; i++) pthread_join(c->worker[i], NULL);
    //    }
    // Rust: the guard is unnecessary (Mutex/Condvar always initialize); the
    // worker count is the JoinHandle count.
    {
        let _fifo = lock(&c.inner.task_fifo_mutex);
        c.inner.exit.store(1, Ordering::Release);
        c.inner.task_fifo_cond.notify_all();
    }
    for w in c.workers.drain(..) {
        let _ = w.join();
    }
    // C: for (i = 0; i < c->max_tasks; i++) { av_frame_free(&c->tasks[i].indata); av_packet_free(&c->tasks[i].outdata); }
    //    ff_pthread_free(c, thread_ctx_offsets);
    //    av_freep(&avctx->internal->frame_thread_encoder);
    // Rust: the tasks/ring/mutexes are dropped with `c` (the caller's
    // ThreadContext); nothing else to do.
}

/// C `ff_thread_video_encode_frame()`.
///
/// Submits `frame` (when `Some`) into the ring and collects the oldest
/// finished task's packet into `pkt`.
///
/// Returns the collected task's `return_code`, or 0 when no packet was
/// collected now (either no task outstanding, or the backpressure condition
/// deferred collection). `*got_packet_ptr` is set to the task's `got_packet`
/// only when a packet was collected.
pub fn ff_thread_video_encode_frame(
    avctx: &AVCodecContext,
    c: &ThreadContext,
    pkt: &mut AVPacket,
    frame: Option<&mut AVFrame>,
    got_packet_ptr: &mut bool,
) -> i32 {
    // C: av_assert1(!*got_packet_ptr);
    debug_assert!(!*got_packet_ptr);

    let has_frame = frame.is_some();

    // C: if (frame) {
    //        av_frame_move_ref(c->tasks[c->task_index].indata, frame);
    //        pthread_mutex_lock(&c->task_fifo_mutex);
    //        c->task_index = (c->task_index + 1) % c->max_tasks;
    //        pthread_cond_signal(&c->task_fifo_cond);
    //        pthread_mutex_unlock(&c->task_fifo_mutex);
    //    }
    if let Some(frame) = frame {
        let task_index = c.inner.task_index.load(Ordering::Relaxed) as usize;
        {
            let mut indata = lock(&c.inner.tasks[task_index].indata);
            av_frame_move_ref(&mut indata, frame);
        }
        {
            let _fifo = lock(&c.inner.task_fifo_mutex);
            let ti = c.inner.task_index.load(Ordering::Relaxed);
            c.inner
                .task_index
                .store((ti + 1) % c.inner.max_tasks, Ordering::Relaxed);
            c.inner.task_fifo_cond.notify_one();
        }
    }

    // C: outtask = &c->tasks[c->finished_task_index];
    let outtask_index = c.inner.finished_task_index.load(Ordering::Relaxed) as usize;
    let outtask = &c.inner.tasks[outtask_index];

    // C: pthread_mutex_lock(&c->finished_task_mutex);
    let mut finished = lock(&c.inner.finished_task_mutex);
    // C: if (c->task_index == c->finished_task_index ||
    //        (frame && !outtask->finished &&
    //         (c->task_index - c->finished_task_index + c->max_tasks) % c->max_tasks <= avctx->thread_count)) {
    //        pthread_mutex_unlock(&c->finished_task_mutex);
    //        return 0;
    //    }
    let ti = c.inner.task_index.load(Ordering::Relaxed);
    let fi = c.inner.finished_task_index.load(Ordering::Relaxed);
    let outstanding = ti
        .wrapping_sub(fi)
        .wrapping_add(c.inner.max_tasks) % c.inner.max_tasks;
    if ti == fi
        || (has_frame
            && !outtask.finished.load(Ordering::Acquire)
            && outstanding <= avctx.option_int("threads") as u32)
    {
        drop(finished);
        return 0;
    }
    // C: while (!outtask->finished) pthread_cond_wait(&c->finished_task_cond, &c->finished_task_mutex);
    while !outtask.finished.load(Ordering::Acquire) {
        finished = c
            .inner
            .finished_task_cond
            .wait(finished)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    // C: pthread_mutex_unlock(&c->finished_task_mutex);
    drop(finished);

    // We now own outtask completely: no worker thread touches it any more,
    // because there is no outstanding task with this index.
    // C: outtask->finished = 0;
    outtask.finished.store(false, Ordering::Relaxed);
    // C: av_packet_move_ref(pkt, outtask->outdata);
    {
        let mut outdata = lock(&outtask.outdata);
        av_packet_move_ref(pkt, &mut outdata);
    }
    // C: *got_packet_ptr = outtask->got_packet;
    *got_packet_ptr = outtask.got_packet.load(Ordering::Relaxed);
    // C: c->finished_task_index = (c->finished_task_index + 1) % c->max_tasks;
    c.inner
        .finished_task_index
        .store((fi + 1) % c.inner.max_tasks, Ordering::Relaxed);

    // C: return outtask->return_code;
    outtask.return_code.load(Ordering::Relaxed)
}

impl Drop for ThreadContext {
    /// Safety net: joining is the C `ff_frame_thread_encoder_free` contract.
    /// Calling the free function explicitly first is idiomatic (it drains the
    /// worker list); this impl then only sees an empty list.
    fn drop(&mut self) {
        {
            let _fifo = lock(&self.inner.task_fifo_mutex);
            self.inner.exit.store(1, Ordering::Release);
            self.inner.task_fifo_cond.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::{AVCodec, AVCodecInstance, AVCodecKind};
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RAWVIDEO};
    use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
    use rustmpeg_util::AV_NOPTS_VALUE;

    /// The C backpressure condition, factored out for unit testing.
    fn defer(ti: u32, fi: u32, max_tasks: u32, has_frame: bool, finished: bool, threads: i64) -> bool {
        ti == fi
            || (has_frame
                && !finished
                && ti.wrapping_sub(fi).wrapping_add(max_tasks) % max_tasks <= threads as u32)
    }

    #[test]
    fn constants_match_c() {
        assert_eq!(MAX_THREADS, 64);
        assert_eq!(BUFFER_SIZE, 66);
        assert_eq!(AV_CODEC_CAP_FRAME_THREADS, 1 << 12);
        assert_eq!(THREAD_SENTINEL, 0);
        assert_eq!(THREAD_CTX_OFFSETS.len(), 7);
        // [cnt, mutex1, mutex2, SENTINEL, cond1, cond2, SENTINEL]
        assert_eq!(THREAD_CTX_OFFSETS[3], THREAD_SENTINEL);
        assert_eq!(THREAD_CTX_OFFSETS[6], THREAD_SENTINEL);
    }

    #[test]
    fn backpressure_condition_matches_c() {
        // max_tasks = thread_count + 2. The main thread defers collection
        // while outstanding <= thread_count and the oldest task is unfinished.
        let mt = 5u32; // thread_count = 3
        // no outstanding
        assert!(defer(0, 0, mt, true, false, 3));
        // outstanding 1..=3, oldest unfinished -> defer
        for d in 1..=3u32 {
            assert!(defer(d, 0, mt, true, false, 3), "d={d}");
        }
        // outstanding 4 (> thread_count) -> collect (no defer)
        assert!(!defer(4, 0, mt, true, false, 3));
        // oldest finished -> collect even if outstanding is small
        assert!(!defer(1, 0, mt, true, true, 3));
        // no frame (drain) -> never defer on the frame clause
        assert!(!defer(1, 0, mt, false, false, 3));
        // wrap: ti < fi
        assert!(defer(1, 4, mt, true, false, 3)); // (1-4+5)%5 = 2 <= 3
        assert!(!defer(3, 4, mt, true, false, 3)); // (3-4+5)%5 = 4 > 3
    }

    /// Minimal video encoder double: echoes the frame pts into an 8-byte
    /// packet payload.
    struct EchoEncoder {
        pts: i64,
    }

    impl Encoder for EchoEncoder {
        fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
            Ok(())
        }
        fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
            self.pts = frame.map_or(AV_NOPTS_VALUE, |f| f.pts);
            Ok(())
        }
        fn receive_packet(&mut self) -> Result<AVPacket, i32> {
            let pts = std::mem::replace(&mut self.pts, AV_NOPTS_VALUE);
            if pts == AV_NOPTS_VALUE {
                return Err(AVERROR_EAGAIN);
            }
            let mut pkt = AVPacket::new(&[0u8; 8]);
            pkt.buf.as_mut().unwrap().make_mut()[..8]
                .copy_from_slice(&pts.to_le_bytes());
            Ok(pkt)
        }
        fn codec_id(&self) -> i32 {
            AV_CODEC_ID_RAWVIDEO
        }
        fn name(&self) -> &'static str {
            "echo_test_encoder"
        }
    }

    /// Build an open parent context whose codec descriptor carries
    /// `AV_CODEC_CAP_FRAME_THREADS`, plus a factory for fresh worker handles.
    fn test_context(threads: i64) -> (AVCodecContext, AVCodec) {
        let codec = AVCodec {
            name: "echo_test_encoder",
            long_name: "echo test encoder",
            media_type: AVMEDIA_TYPE_VIDEO,
            id: AV_CODEC_ID_RAWVIDEO,
            capabilities: AV_CODEC_CAP_FRAME_THREADS as i32,
            kind: AVCodecKind::Encoder,
        };
        let mut avctx = avcodec_alloc_context3(Some(&codec));
        avctx.set_option_int("threads", threads);
        avctx.set_option_int("thread_type", FF_THREAD_FRAME);
        avctx.set_width_height(16, 16);
        avctx.set_pix_fmt(rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P);
        (avctx, codec)
    }

    fn factory(codec: AVCodec) -> impl Fn() -> Option<AVCodecHandle> {
        move || {
            Some(AVCodecHandle {
                codec,
                instance: AVCodecInstance::Encoder(Box::new(EchoEncoder {
                    pts: AV_NOPTS_VALUE,
                })),
            })
        }
    }

    #[test]
    fn init_gating() {
        // thread_type without FF_THREAD_FRAME -> not enabled
        let (mut avctx, _codec) = test_context(4);
        avctx.set_option_int("thread_type", 0);
        assert!(ff_frame_thread_encoder_init(&mut avctx, factory(_codec)).unwrap().is_none());

        // codec without the cap -> not enabled
        let (mut avctx, _codec) = test_context(4);
        avctx.codec.as_mut().unwrap().capabilities = 0;
        let codec = avctx.codec.unwrap();
        assert!(ff_frame_thread_encoder_init(&mut avctx, factory(codec)).unwrap().is_none());

        // thread_count <= 1 -> not enabled
        let (mut avctx, codec) = test_context(1);
        assert!(ff_frame_thread_encoder_init(&mut avctx, factory(codec)).unwrap().is_none());

        // thread_count > MAX_THREADS -> EINVAL
        let (mut avctx, codec) = test_context(MAX_THREADS as i64 + 1);
        let err = match ff_frame_thread_encoder_init(&mut avctx, factory(codec)) {
            Ok(_) => panic!("expected AVERROR(EINVAL)"),
            Err(e) => e,
        };
        assert_eq!(err, averror(EINVAL));
    }

    #[test]
    fn ring_buffer_roundtrip() {
        let (mut avctx, codec) = test_context(3);
        let mut c = ff_frame_thread_encoder_init(&mut avctx, factory(codec))
            .unwrap()
            .expect("frame threading enabled");
        assert_eq!(c.thread_count(), 3);
        assert_eq!(c.max_tasks(), 5);

        let n = 10i64;
        let mut collected = Vec::new();
        for pts in 0..n {
            let mut frame = AVFrame::new();
            frame.pts = pts;
            frame.width = 16;
            frame.height = 16;
            let mut pkt = AVPacket::new(&[]);
            let mut got = false;
            let ret = ff_thread_video_encode_frame(
                &avctx,
                &c,
                &mut pkt,
                Some(&mut frame),
                &mut got,
            );
            assert_eq!(ret, 0);
            if got {
                collected.push(i64::from_le_bytes(pkt.data()[..8].try_into().unwrap()));
            }
        }
        // drain
        loop {
            let mut pkt = AVPacket::new(&[]);
            let mut got = false;
            let ret = ff_thread_video_encode_frame(&avctx, &c, &mut pkt, None, &mut got);
            assert_eq!(ret, 0);
            if !got {
                break;
            }
            collected.push(i64::from_le_bytes(pkt.data()[..8].try_into().unwrap()));
        }
        assert_eq!(collected, (0..n).collect::<Vec<_>>());
        assert_eq!(c.task_index(), c.finished_task_index());

        ff_frame_thread_encoder_free(&avctx, &mut c);
        assert_eq!(c.thread_count(), 0);
        assert_eq!(c.exit(), 1);
    }

    #[test]
    fn send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ThreadContext>();
        assert_send_sync::<Task>();
    }

    #[test]
    fn echo_encoder_standalone() {
        // sanity: the double obeys the Encoder contract used by
        // ff_encode_encode_cb (EAGAIN before any frame, EAGAIN after a flush).
        let mut e = EchoEncoder { pts: AV_NOPTS_VALUE };
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        let mut f = AVFrame::new();
        f.pts = 7;
        e.send_frame(Some(&f)).unwrap();
        let p = e.receive_packet().unwrap();
        assert_eq!(p.data(), &7i64.to_le_bytes());
        e.send_frame(None).unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    }
}
