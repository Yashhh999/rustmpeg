//! `libavfilter/framequeue.c` + `framequeue.h` (FFmpeg release/9.1) — the
//! generic frame queue used by `ff_framesync` and by every `AVFilterLink`
//! (`link->fifo`).
//!
//! Upstream is a small circular buffer of `AVFrame *` with monotonically
//! increasing head/tail statistics:
//!
//! ```c
//! typedef struct FFFrameBucket { AVFrame *frame; } FFFrameBucket;
//! typedef struct FFFrameQueueGlobal { size_t max_queued, queued; } FFFrameQueueGlobal;
//! typedef struct FFFrameQueue {
//!     FFFrameQueueGlobal *global;   // shared statistics/budget
//!     FFFrameBucket *queue;         // circular buffer, power-of-two size
//!     size_t allocated, tail, queued;
//!     FFFrameBucket first_bucket;   // inline slot for allocated == 1
//!     uint64_t total_frames_head, total_frames_tail;
//!     uint64_t total_samples_head, total_samples_tail;
//!     int samples_skipped;
//! } FFFrameQueue;
//! ```
//!
//! # Literal-port notes
//!
//! * The ring buffer is modeled exactly: [`FFFrameQueue::queue`] is the ring
//!   array (`queue.len() == allocated`, always a power of two: 1, 8, 16, …),
//!   [`FFFrameQueue::tail`] is the index of the next frame to take, and
//!   logical slot `idx` lives at `queue[(tail + idx) & (allocated - 1)]`
//!   (C `bucket()`).  Growth is the upstream 1 → 8 → 16 → … doubling; when
//!   `tail != 0` the wrapped elements are relocated to the second half of
//!   the new ring (C `memmove(nq + allocated, nq, tail * sizeof(*nq))`).
//!   C's inline `first_bucket` is the initial one-element `Vec`.
//! * C `AVFrame *` ownership maps to Rust `AVFrame` by value: `AVFrame` is
//!   the refcounted owner (Arc-backed planes), so storing/moving one is the
//!   C pointer copy.  [`ff_framequeue_add`] consumes the frame,
//!   [`ff_framequeue_take`] returns it.
//! * The shared `FFFrameQueueGlobal *` is an [`FrameQueueGlobalRef`]
//!   (`Rc<RefCell<FFFrameQueueGlobal>>`): several queues add/take against
//!   one budget, exactly like the graph-wide `frame_queues`.  Like upstream
//!   the API is *not* thread-safe; `RefCell` reproduces the single-threaded
//!   aliasing rules without `unsafe`.
//! * `check_consistency()` is compiled out of the reference build
//!   (`ASSERT_LEVEL` is undefined, so `#if defined(ASSERT_LEVEL) &&
//!   ASSERT_LEVEL >= 2` is false).  Its invariants are therefore not
//!   asserted here either: `queued == total_frames_head - total_frames_tail`
//!   and `sum(nb_samples) == total_samples_head - total_samples_tail`.
//! * `av_assert1()` is likewise a no-op upstream.  Where it guards UB
//!   (take/peek on an empty/out-of-range queue, skip on an empty queue) the
//!   Rust API returns `None` / early-returns instead of dereferencing stale
//!   bucket memory.
//! * All C `size_t`/`uint64_t` arithmetic is ported with `wrapping_*`
//!   (growth mask, counters, `bytes`, `nb_samples`, `linesize[0]`, plane
//!   offsets, `pts`), so overflow behavior is bit-identical to
//!   `gcc -fwrapv`.
//!
//! # Documented limits / divergences
//!
//! * Allocation failure (C `av_realloc_array` → `AVERROR(ENOMEM)`) aborts
//!   in Rust (the allocator has no fallible path here); only the
//!   `max_queued` budget returns `AVERROR(ENOMEM)`.
//! * [`ff_framequeue_add`] consumes `frame` even on the `ENOMEM` path (it is
//!   dropped); C callers keep ownership and free the frame themselves.
//! * The growth `memmove` *relocates* the wrapped buckets (C copies the
//!   pointer bits and leaves a stale duplicate in the old slot).  The stale
//!   slots are never read through the API, and relocating avoids a
//!   transient `AVFrame` refcount bump, matching C's refcount behavior.
//!   Unused ring slots hold a default `AVFrame` where C has uninitialized
//!   memory.
//! * After [`ff_framequeue_free`] with `allocated > 1` the ring is empty
//!   (C `queue == NULL`); add/peek/take on it panic where C would
//!   dereference NULL.  Re-initialize first.  With `allocated == 1` the
//!   inline slot survives and the queue stays usable for a single add,
//!   like upstream.
//! * [`ff_framequeue_peek_mut`] is a Rust-only convenience for the C
//!   `AVFrame *` return of `ff_framequeue_peek` (modify a peeked frame,
//!   then [`ff_framequeue_update_peeked`]).
//! * `ff_framequeue_skip_samples` with `planes > 8` walks
//!   `extended_data_offset`; a malformed frame claiming more planes than it
//!   has offsets silently skips the missing ones (C would segfault).
//!
//! # API mapping vs the C header
//!
//! | C | Rust |
//! |---|------|
//! | `FFFrameQueueGlobal` | [`FFFrameQueueGlobal`] |
//! | `FFFrameQueueGlobal *` | [`FrameQueueGlobalRef`] |
//! | `FFFrameBucket` | [`FFFrameBucket`] |
//! | `FFFrameQueue` | [`FFFrameQueue`] |
//! | `ff_framequeue_global_init` | [`ff_framequeue_global_init`] |
//! | `ff_framequeue_init` | [`ff_framequeue_init`] |
//! | `ff_framequeue_free` | [`ff_framequeue_free`] |
//! | `ff_framequeue_add` | [`ff_framequeue_add`] |
//! | `ff_framequeue_take` | [`ff_framequeue_take`] |
//! | `ff_framequeue_peek` | [`ff_framequeue_peek`] / [`ff_framequeue_peek_mut`] |
//! | `ff_framequeue_queued_frames` | [`ff_framequeue_queued_frames`] |
//! | `ff_framequeue_queued_samples` | [`ff_framequeue_queued_samples`] |
//! | `ff_framequeue_update_peeked` | [`ff_framequeue_update_peeked`] |
//! | `ff_framequeue_skip_samples` | [`ff_framequeue_skip_samples`] |
//! | `bucket()` (static inline) | private [`bucket`] / [`bucket_mut`] |

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_util::error::{averror, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{AVFrame, AV_NUM_DATA_POINTERS};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::mem::ENOMEM;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{av_get_bytes_per_sample, av_sample_fmt_is_planar};

/// Shared handle to the graph-wide frame queue statistics/budget
/// (C `FFFrameQueueGlobal *`).
pub type FrameQueueGlobalRef = Rc<RefCell<FFFrameQueueGlobal>>;

/// `FFFrameQueueGlobal` (framequeue.h): global options and statistics for
/// the frame queues of one graph.
#[derive(Debug, Default)]
pub struct FFFrameQueueGlobal {
    /// Maximum number of allowed frames in the queues combined.
    pub max_queued: usize,
    /// Total number of queued frames in the queues combined.
    pub queued: usize,
}

/// `void ff_framequeue_global_init(FFFrameQueueGlobal *fqg)`.
///
/// Sets `max_queued = SIZE_MAX` and `queued = 0`.  Idempotent.
pub fn ff_framequeue_global_init(fqg: &mut FFFrameQueueGlobal) {
    fqg.max_queued = usize::MAX;
    fqg.queued = 0;
}

/// `FFFrameBucket` (framequeue.h): one queue slot.
///
/// C holds an `AVFrame *` whose ownership is transferred on add and returned
/// on take; Rust stores the `AVFrame` by value (a move is the pointer copy).
#[derive(Clone, Debug, Default)]
pub struct FFFrameBucket {
    /// C `AVFrame *frame` (NULL/unused slots are never read).
    pub frame: AVFrame,
}

/// `FFFrameQueue` (framequeue.h): queue of AVFrame pointers.
///
/// Zero-initialized ([`Default`]) like a C `memset`'d struct; call
/// [`ff_framequeue_init`] before use.  See the module docs for the ring
/// buffer model.
#[derive(Debug, Default)]
pub struct FFFrameQueue {
    /// C `FFFrameQueueGlobal *global` — `None` until
    /// [`ff_framequeue_init`].
    pub global: Option<FrameQueueGlobalRef>,
    /// C `FFFrameBucket *queue` — the ring array, `queue.len() == allocated`
    /// while initialized (empty after [`ff_framequeue_free`] with
    /// `allocated > 1`, C `queue == NULL`).
    pub queue: Vec<FFFrameBucket>,
    /// C `size_t allocated` — ring capacity, a power of two (1, 8, 16, …).
    pub allocated: usize,
    /// C `size_t tail` — index of the next frame to take.
    pub tail: usize,
    /// C `size_t queued` — number of currently queued frames.
    pub queued: usize,
    /// C `uint64_t total_frames_head`.
    pub total_frames_head: u64,
    /// C `uint64_t total_frames_tail` (`queued == head - tail`).
    pub total_frames_tail: u64,
    /// C `uint64_t total_samples_head`.
    pub total_samples_head: u64,
    /// C `uint64_t total_samples_tail`
    /// (`queued_samples == head - tail`).
    pub total_samples_tail: u64,
    /// C `int samples_skipped` — set by [`ff_framequeue_skip_samples`],
    /// cleared by [`ff_framequeue_take`].
    pub samples_skipped: i32,
}

/// `static inline FFFrameBucket *bucket(FFFrameQueue *fq, size_t idx)`.
#[inline]
fn bucket(fq: &FFFrameQueue, idx: usize) -> &FFFrameBucket {
    &fq.queue[fq.tail.wrapping_add(idx) & (fq.allocated - 1)]
}

/// Mutable `bucket()`.
#[inline]
fn bucket_mut(fq: &mut FFFrameQueue, idx: usize) -> &mut FFFrameBucket {
    let i = fq.tail.wrapping_add(idx) & (fq.allocated - 1);
    &mut fq.queue[i]
}

/// `void ff_framequeue_init(FFFrameQueue *fq, FFFrameQueueGlobal *fqg)`.
///
/// Resets only `queue` (to the inline one-element ring), `allocated` (1)
/// and `global`.  `tail`, `queued` and the `total_*` counters survive
/// exactly like upstream — callers zero the struct first.
///
/// # Panics
/// None.
pub fn ff_framequeue_init(fq: &mut FFFrameQueue, fqg: FrameQueueGlobalRef) {
    fq.queue = vec![FFFrameBucket::default()];
    fq.allocated = 1;
    fq.global = Some(fqg);
}

/// `void ff_framequeue_free(FFFrameQueue *fq)`.
///
/// Takes and drops every queued frame (C `av_frame_free`), then frees the
/// ring array when it is not the inline `first_bucket` (C `av_freep`).
/// `allocated`, `tail` and the counters are left untouched; the queue must
/// be re-initialized before reuse (except when `allocated == 1`, where the
/// inline slot survives and a single add still works, like upstream).
///
/// # Panics
/// None.
pub fn ff_framequeue_free(fq: &mut FFFrameQueue) {
    while ff_framequeue_take(fq).is_some() {}
    // C: if (fq->queue != &fq->first_bucket) av_freep(&fq->queue);
    fq.queue = if fq.allocated == 1 {
        vec![FFFrameBucket::default()]
    } else {
        Vec::new()
    };
}

/// `int ff_framequeue_add(FFFrameQueue *fq, AVFrame *frame)`.
///
/// Appends `frame` to the queue, growing the ring (1 → 8 → 16 → …) when
/// full.  Returns 0, or `AVERROR(ENOMEM)` (`-12`) when the shared global
/// budget is exhausted (`global->queued >= global->max_queued`); the queue
/// is then unchanged.
///
/// Like the sibling ports, the Rust signature consumes `frame`: on the
/// `ENOMEM` path it is dropped, where C callers retain ownership and free
/// it themselves.
///
/// # Panics
/// Panics if [`ff_framequeue_init`] was not called (C dereferences a NULL
/// `global`), or on allocation failure (C returns `AVERROR(ENOMEM)`).
pub fn ff_framequeue_add(fq: &mut FFFrameQueue, frame: AVFrame) -> i32 {
    let global = fq
        .global
        .as_ref()
        .expect("FFFrameQueue::global must be initialized");
    if global.borrow().queued >= global.borrow().max_queued {
        return averror(ENOMEM);
    }

    if fq.queued == fq.allocated {
        if fq.allocated == 1 {
            // C: size_t na = 8; FFFrameBucket *nq = av_realloc_array(NULL, na, ...);
            //    nq[0] = fq->queue[0];
            let na = 8;
            let mut nq = Vec::with_capacity(na);
            let first = std::mem::take(&mut fq.queue[0]);
            nq.push(first);
            nq.resize(na, FFFrameBucket::default());
            fq.queue = nq;
            fq.allocated = na;
        } else {
            // C: size_t na = fq->allocated << 1;
            //    FFFrameBucket *nq = av_realloc_array(fq->queue, na, ...);
            //    if (fq->tail) memmove(nq + fq->allocated, nq, fq->tail * sizeof(*nq));
            let na = fq.allocated << 1;
            let old_allocated = fq.allocated;
            let tail = fq.tail;
            let mut nq = Vec::with_capacity(na);
            nq.append(&mut fq.queue);
            nq.resize(na, FFFrameBucket::default());
            if tail != 0 {
                // Relocate (not copy) the wrapped elements: the source slots
                // are stale either way and moving avoids a transient
                // AVFrame refcount bump (C copies pointer bits only).
                for i in 0..tail {
                    nq.swap(i, old_allocated + i);
                }
            }
            fq.queue = nq;
            fq.allocated = na;
        }
    }

    let nb_samples = frame.nb_samples as u64;
    let idx = fq.tail.wrapping_add(fq.queued) & (fq.allocated - 1);
    fq.queue[idx].frame = frame;
    fq.queued = fq.queued.wrapping_add(1);
    {
        let mut g = global.borrow_mut();
        g.queued = g.queued.wrapping_add(1);
    }
    fq.total_frames_head = fq.total_frames_head.wrapping_add(1);
    fq.total_samples_head = fq.total_samples_head.wrapping_add(nb_samples);
    0
}

/// `AVFrame *ff_framequeue_take(FFFrameQueue *fq)`.
///
/// Removes and returns the first frame, advancing `tail` and the tail
/// statistics, and clears `samples_skipped`.  Returns `None` when the queue
/// is empty; upstream asserts `av_assert1(fq->queued)` (a no-op at
/// `ASSERT_LEVEL 0`) and then dereferences stale bucket memory, so empty
/// takes are UB there.
///
/// # Panics
/// Panics if [`ff_framequeue_init`] was not called (C dereferences a NULL
/// `global`).
#[must_use]
pub fn ff_framequeue_take(fq: &mut FFFrameQueue) -> Option<AVFrame> {
    if fq.queued == 0 {
        return None;
    }
    let idx = fq.tail & (fq.allocated - 1);
    let nb_samples = fq.queue[idx].frame.nb_samples;
    let frame = std::mem::replace(&mut fq.queue[idx].frame, AVFrame::new());
    fq.queued = fq.queued.wrapping_sub(1);
    {
        let global = fq
            .global
            .as_ref()
            .expect("FFFrameQueue::global must be initialized");
        let mut g = global.borrow_mut();
        g.queued = g.queued.wrapping_sub(1);
    }
    fq.tail = fq.tail.wrapping_add(1) & (fq.allocated - 1);
    fq.total_frames_tail = fq.total_frames_tail.wrapping_add(1);
    fq.total_samples_tail = fq.total_samples_tail.wrapping_add(nb_samples as u64);
    fq.samples_skipped = 0;
    Some(frame)
}

/// `AVFrame *ff_framequeue_peek(FFFrameQueue *fq, size_t idx)`.
///
/// Accesses a frame without removing it (0 is the first).  Returns `None`
/// when `idx >= queued`; upstream asserts `av_assert1(idx < fq->queued)`
/// (a no-op at `ASSERT_LEVEL 0`) and then reads stale bucket memory.
///
/// # Panics
/// Panics if [`ff_framequeue_init`] was not called and `idx < queued`
/// (impossible: `queued` is 0 before init).
#[must_use]
pub fn ff_framequeue_peek(fq: &FFFrameQueue, idx: usize) -> Option<&AVFrame> {
    if idx >= fq.queued {
        return None;
    }
    Some(&bucket(fq, idx).frame)
}

/// Mutable variant of [`ff_framequeue_peek`] (Rust-only convenience for the
/// C `AVFrame *` return): modify a peeked frame in place, then call
/// [`ff_framequeue_update_peeked`].  Same bounds behavior as
/// [`ff_framequeue_peek`].
///
/// # Panics
/// Panics if [`ff_framequeue_init`] was not called and `idx < queued`
/// (impossible: `queued` is 0 before init).
#[must_use]
pub fn ff_framequeue_peek_mut(fq: &mut FFFrameQueue, idx: usize) -> Option<&mut AVFrame> {
    if idx >= fq.queued {
        return None;
    }
    Some(&mut bucket_mut(fq, idx).frame)
}

/// `static inline size_t ff_framequeue_queued_frames(const FFFrameQueue *fq)`.
#[must_use]
pub fn ff_framequeue_queued_frames(fq: &FFFrameQueue) -> usize {
    fq.queued
}

/// `static inline uint64_t ff_framequeue_queued_samples(const FFFrameQueue *fq)`.
#[must_use]
pub fn ff_framequeue_queued_samples(fq: &FFFrameQueue) -> u64 {
    fq.total_samples_head.wrapping_sub(fq.total_samples_tail)
}

/// `static inline void ff_framequeue_update_peeked(FFFrameQueue *fq, size_t idx)`.
///
/// Empty marker upstream (statistics are only recomputed by add/take); kept
/// for API completeness.  No-op.
pub fn ff_framequeue_update_peeked(_fq: &mut FFFrameQueue, _idx: usize) {}

/// `void ff_framequeue_skip_samples(FFFrameQueue *fq, size_t samples, AVRational time_base)`.
///
/// Adapts the head frame's data pointers, timestamps and sample count after
/// `samples` samples were consumed from it (the frame must have been
/// accessed through [`ff_framequeue_peek`]).  Upstream asserts
/// `av_assert1(samples < b->frame->nb_samples)` — a no-op at
/// `ASSERT_LEVEL 0`, so larger skips wrap exactly like C.  No-op when the
/// queue is empty (upstream UB).
///
/// The Rust `AVFrame` model stores plane pointers as offsets into the
/// plane's backing buffer (`data_offset[i]`, and `extended_data_offset[i - 8]`
/// for planes >= 8), so the C `extended_data[i] += bytes` loop becomes a
/// single offset advance per plane and the `data[i] = extended_data[i]`
/// copy-back is structural (one offset array, no separate `extended_data`
/// pointer array).  `bytes`, `nb_samples`, `linesize[0]` and `pts` use the
/// exact C unsigned/wrapping arithmetic.
///
/// # Panics
/// Panics if [`ff_framequeue_init`] was not called (C dereferences a NULL
/// `global`).
pub fn ff_framequeue_skip_samples(fq: &mut FFFrameQueue, samples: usize, time_base: AVRational) {
    if fq.queued == 0 {
        return;
    }
    let frame = &mut bucket_mut(fq, 0).frame;

    let planar = av_sample_fmt_is_planar(frame.format);
    let planes = if planar {
        frame.ch_layout.nb_channels
    } else {
        1
    };
    // C: size_t bytes = samples * av_get_bytes_per_sample(format);
    //    if (!planar) bytes *= ch_layout.nb_channels;
    let mut bytes = samples.wrapping_mul(av_get_bytes_per_sample(frame.format) as usize);
    if !planar {
        bytes = bytes.wrapping_mul(frame.ch_layout.nb_channels as usize);
    }
    // C: av_make_q(1, b->frame->sample_rate) — no reduction.
    if frame.pts != AV_NOPTS_VALUE {
        frame.pts = frame.pts.wrapping_add(av_rescale_q(
            samples as i64,
            AVRational::new(1, frame.sample_rate),
            time_base,
        ));
    }
    // C: int -= size_t / size_t (unsigned arithmetic, low 32 bits kept).
    frame.nb_samples = frame.nb_samples.wrapping_sub(samples as i32);
    frame.linesize[0] = frame.linesize[0].wrapping_sub(bytes as i32);
    // C: for (i = 0; i < planes; i++) extended_data[i] += bytes;
    //    for (i = 0; i < planes && i < AV_NUM_DATA_POINTERS; i++)
    //        data[i] = extended_data[i];
    for i in 0..planes.max(0) as usize {
        if i < AV_NUM_DATA_POINTERS {
            frame.data_offset[i] = frame.data_offset[i].wrapping_add(bytes);
        } else if let Some(off) = frame.extended_data_offset.get_mut(i - AV_NUM_DATA_POINTERS) {
            *off = off.wrapping_add(bytes);
        }
    }
    // C: uint64_t += size_t (identity on LP64, zero-extend on 32-bit).
    fq.total_samples_tail = fq.total_samples_tail.wrapping_add(samples as u64);
    fq.samples_skipped = 1;
    // ff_framequeue_update_peeked(fq, 0) — empty marker upstream.
}
