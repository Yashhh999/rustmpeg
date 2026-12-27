//! `libavcodec/mpegpicture.c` (+ `mpegpicture.h`, `threadprogress.h/.c`) port.
//!
//! Mpeg video formats-related picture management: the `MPVPicture` /
//! `MPVWorkPicture` structures, the picture pool (`ff_mpv_alloc_pic_pool`),
//! the scratchpad/edge-emulation buffers (`ff_mpv_framesize_alloc`), the
//! per-picture accessory tables (`ff_mpv_alloc_pic_accessories` /
//! `alloc_picture_tables`), the linesize consistency check
//! (`ff_mpv_pic_check_linesize`) and the workpic copy/replace/unref helpers.
//! `ThreadProgress` (the frame-threading progress notification embedded in
//! every `MPVPicture`) is ported here as well, since `threadprogress.c` has
//! no crate of its own yet.
//!
//! # C -> Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `AVRefStructPool *` / `av_refstruct_pool_*` | [`AVRefStructPool<T>`] / [`rustmpeg_util::refstruct`] (refcount = `Arc`) |
//! | `MPVPicture *` (pool entry) | [`MPVPicture`] behind `AVRefStruct` |
//! | `AVFrame *f` | owned [`AVFrame`] value (see limits) |
//! | `int8_t *qscale_table_base` etc. (pool byte blocks) | `Option<AVRefStruct<Vec<T>>>` with the C element type `T` |
//! | `int8_t *qscale_table` (= `base + 2*mb_stride + 1`) | `Option<usize>` element offset into the base entry |
//! | `int16_t (*motion_val_base[2])[2]` | `[Option<AVRefStruct<Vec<[i16; 2]>>>; 2]` |
//! | `uint8_t *data[3]` / `ptrdiff_t linesize[3]` (workpic) | [`AVPlaneRef`] (buffer + byte offset) / `[i64; 3]` |
//! | `uint8_t *edge_emu_buffer` / `*scratchpad_buf` | `Option<Vec<u8>>` (`av_calloc`/`av_freep`) |
//! | `uint8_t *obmc_scratchpad` (= `scratchpad_buf + 16`) | `usize` byte offset into `scratchpad_buf` |
//! | `ThreadProgress` | [`ThreadProgress`] (`AtomicI32` + `Mutex`/`Condvar`) |
//! | `av_log` | [`rustmpeg_util::log::av_log`] (pre-formatted message) |
//!
//! # Pool entries (`alloc_picture_tables`)
//!
//! C's `av_refstruct_pool_alloc(size, flags)` hands out a fixed-size zeroed
//! *byte block*; the Rust [`AVRefStructPool`] recycles the payload `T`
//! itself, so the entry length is established by the pool's *init callback*
//! (fresh entries) and preserved across recycling. [`av_refstruct_pool_alloc_table`]
//! builds such a pool; the element counts mirror `ff_mpv_init_context_frame()`
//! (`mv_table_size = (mb_height + 2) * mb_stride + 1`,
//! `mb_array_size = mb_height * mb_stride`,
//! `b8_array_size = b8_stride * mb_height * 2`, `b8_stride = mb_width * 2 + 1`):
//!
//! | pool | C size | Rust entry |
//! |---|---|---|
//! | `mbskip_table_pool` | `mb_array_size + 2` bytes | `Vec<u8>` of `mb_array_size + 2` |
//! | `qscale_table_pool` | `mv_table_size` bytes | `Vec<i8>` of `mv_table_size` |
//! | `mb_type_pool` | `mv_table_size * 4` bytes | `Vec<u32>` of `mv_table_size` |
//! | `motion_val_pool` | `2 * (b8_array_size + 4) * 2` bytes | `Vec<[i16; 2]>` of `b8_array_size + 4` |
//! | `ref_index_pool` | `4 * mb_array_size` bytes | `Vec<i8>` of `4 * mb_array_size` |
//!
//! C's `AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME` (used for `motion_val_pool`
//! and, for MPEG-4 decoding, `mbskip_table_pool`) is emulated with a *zeroing
//! reset callback* instead of the flag: the Rust pool's `ZERO_EVERY_TIME`
//! replaces a recycled entry with `T::default()` — for `Vec` that is an
//! *empty* vector, losing the length. A zeroing `reset_cb` runs when the
//! entry's last reference is released (before it returns to the pool), which
//! is observably equivalent: the next `get` sees zeroed contents of the same
//! length, and fresh entries are zeroed by the init callback.
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * `avctx->hwaccel` is **not modeled**: `rustmpeg-codec-core`'s
//!   `AVCodecContext` has no `hwaccel` field (hardware acceleration is
//!   absent, see `decode.rs`), so `ff_mpv_framesize_alloc`'s
//!   `if (avctx->hwaccel) return 0;` early-out is unreachable and omitted.
//! * `av_frame_alloc()` returns a value and cannot fail in the safe model,
//!   so `mpv_pic_init`'s `AVERROR(ENOMEM)` path is unreachable; `f` is an
//!   owned `AVFrame`, never NULL.
//! * `av_image_check_size2()` is ported locally (see the function) *with* its
//!   C `av_log` messages: the `rustmpeg-codec-core` port of the same function
//!   omits logging (crate-wide convention), but `ff_mpv_framesize_alloc`'s
//!   observable behavior includes those messages, so the faithful version
//!   lives here.
//! * Allocation failure is modeled only through the process-wide
//!   `av_max_alloc` limit (see `rustmpeg-util` `mem`/`refstruct`); Rust
//!   `Arc`/`Vec` metadata allocations abort on true OOM instead of
//!   returning NULL.
//! * C's `GET_BUFFER` assigns `pic->field = av_refstruct_pool_get(...)`
//!   without unref'ing a previous value, so calling `alloc_picture_tables`
//!   twice on one picture *leaks* the first table set in C (no upstream
//!   caller does this). Rust's assignment drops the old entry (returning it
//!   to the pool) — the only observable divergence, in a path no upstream
//!   caller exercises.
//! * `ThreadProgress::init` is `2` in ordinary mode (C's `ff_pthread_init`
//!   stores the count of initialized mutex+cond) and `0` in no-op mode;
//!   only zero/non-zero is semantically meaningful. `ff_thread_progress_destroy`
//!   zeroes `init` (C's `ff_pthread_free` does) and otherwise is a no-op
//!   (`Mutex`/`Condvar` need no explicit destruction).
//! * The workpic's plane views (`AVPlaneRef`) share the picture's
//!   `AVBuffer`s by refcount bump, exactly like C's pointer copy. Writes
//!   must go through the picture's `AVFrame` (`AVBuffer::make_mut` /
//!   `AVFrame::plane_mut`); writing through the workpic's *shared*
//!   `AVBuffer` clone would copy-on-write and detach from the picture.
//! * Table mutation goes through the owning `MPVPicture`
//!   (`AVRefStruct::data_mut`, requires the pool entry to be exclusively
//!   referenced — the common case while one picture is being decoded).
//! * `ff_mpv_alloc_pic_accessories` requires `wpic->ptr` to be set and to
//!   be the *sole* reference to the picture (C mutates through a raw
//!   pointer unconditionally; safe Rust's `AVRefStruct::data_mut` needs
//!   uniqueness). Every upstream caller satisfies this: the picture was
//!   just obtained from the pool and transferred into the workpic.
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

// C-faithful bit-exact casts (sign extension / two's-complement wrap), see
// the per-function comments.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]

use std::any::Any;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_util::error::{averror, AVERROR_PATCHWELCOME};
use rustmpeg_util::frame::{av_frame_alloc, av_frame_unref, AVBuffer, AVFrame};
use rustmpeg_util::imgutils::{av_image_get_linesize, av_pix_fmt_count_planes};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::mem::{av_calloc, av_freep};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::refstruct::{
    av_refstruct_replace, av_refstruct_unref, AVRefStruct, AVRefStructInit, AVRefStructOpaque,
    AVRefStructPool, AVRefStructReset, AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR,
};

/// `MPV_MAX_PLANES` (mpegpicture.h).
pub const MPV_MAX_PLANES: usize = 3;
/// `EDGE_WIDTH` (mpegpicture.h).
pub const EDGE_WIDTH: usize = 16;
/// `EMU_EDGE_HEIGHT` (local to `ff_mpv_framesize_alloc`: `4 * 70`).
const EMU_EDGE_HEIGHT: i32 = 4 * 70;

// ============================================================================
// ThreadProgress (libavcodec/threadprogress.h/.c)
// ============================================================================

/// `ThreadProgress`: progress notification for frame threading.
///
/// C: `{ atomic_int progress; unsigned init; AVMutex progress_mutex;
/// AVCond progress_cond; }`. The Rust model uses `AtomicI32` for the progress
/// counter (same memory orderings as C: relaxed load / release store /
/// acquire load) and `Mutex<()>` + `Condvar` for the wait queue.
///
/// Two modes (C): *no-op* (`init == 0`, progress initialized to `INT_MAX`,
/// so `report`/`await` always early-return) and *ordinary* (`init != 0`,
/// progress initialized to `-1`). `report`/`await` themselves do not check
/// the mode — the mode is encoded in the initial progress value.
pub struct ThreadProgress {
    /// C `atomic_int progress`.
    progress: AtomicI32,
    /// C `unsigned init` (0 = no-op mode; nonzero = ordinary mode; C stores
    /// the initialized mutex/cond count, i.e. 2, via `ff_pthread_init`).
    init: AtomicU32,
    /// C `AVMutex progress_mutex`.
    progress_mutex: Mutex<()>,
    /// C `AVCond progress_cond`.
    progress_cond: Condvar,
}

impl Default for ThreadProgress {
    /// C `memset(0)`: `progress = 0`, `init = 0`. **`ff_thread_progress_init`
    /// must be called before use** (the picture pool's init callback always
    /// does).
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
    /// `ff_thread_progress_init()`. Always returns 0 (C's `ff_pthread_init`
    /// only fails if a pthread init fails, which `Mutex`/`Condvar::new`
    /// cannot).
    pub fn ff_thread_progress_init(&mut self, init_mode: i32) -> i32 {
        // atomic_init(&pro->progress, init_mode ? -1 : INT_MAX);
        self.progress.store(
            if init_mode != 0 { -1 } else { i32::MAX },
            Ordering::Relaxed,
        );
        // C (HAVE_THREADS): init_mode != 0 -> ff_pthread_init() stores 2
        // (mutex + cond) into pro->init and returns 0; else pro->init = 0.
        self.init.store(if init_mode != 0 { 2 } else { 0 }, Ordering::Relaxed);
        0
    }

    /// `ff_thread_progress_destroy()`. C's `ff_pthread_free` destroys the
    /// mutex/cond and zeroes `init`; the Rust primitives drop implicitly, so
    /// only the `init` zeroing is reproduced.
    pub fn ff_thread_progress_destroy(&mut self) {
        self.init.store(0, Ordering::Relaxed);
    }

    /// `ff_thread_progress_reset()` (static inline in C): must only be
    /// called when the progress is not in use.
    pub fn ff_thread_progress_reset(&mut self) {
        // atomic_init(&pro->progress, pro->init ? -1 : INT_MAX);
        let v = if self.init.load(Ordering::Relaxed) != 0 {
            -1
        } else {
            i32::MAX
        };
        self.progress.store(v, Ordering::Relaxed);
    }

    /// `ff_thread_progress_report()`: no-op once `progress >= n`; otherwise
    /// stores `n` (release) and wakes all waiters. Later calls with lower
    /// values have no effect.
    pub fn ff_thread_progress_report(&self, n: i32) {
        if self.progress.load(Ordering::Relaxed) >= n {
            return;
        }
        let _guard = lock(&self.progress_mutex);
        self.progress.store(n, Ordering::Release);
        self.progress_cond.notify_all();
    }

    /// `ff_thread_progress_await()`: no-op once `progress >= n`; otherwise
    /// blocks until another thread reports `n` or higher.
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

    /// The raw progress counter (C `atomic_load`; tests/debugging).
    #[must_use]
    pub fn progress(&self) -> i32 {
        self.progress.load(Ordering::Relaxed)
    }

    /// The mode flag (C `pro->init`; tests/debugging).
    #[must_use]
    pub fn init(&self) -> u32 {
        self.init.load(Ordering::Relaxed)
    }
}

/// Poison-tolerant mutex lock (matches the crate-wide convention, e.g.
/// `rustmpeg-util` `refstruct`).
fn lock(m: &Mutex<()>) -> MutexGuard<'_, ()> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

// ============================================================================
// Plane views (workpic data[])
// ============================================================================

/// A plane pointer decomposed into its backing buffer and byte offset
/// (C `uint8_t *data[i]`: the pointer value split into allocation + offset).
/// `None` models a C NULL pointer.
///
/// The buffer is shared with the picture's `AVFrame` by refcount bump,
/// exactly like C's pointer copy; the workpic never owns plane data.
#[derive(Clone, Debug)]
pub struct AVPlaneRef {
    /// The backing buffer (C: the allocation the pointer points into).
    pub buf: AVBuffer,
    /// Byte offset of the pointer inside `buf` (C: `ptr - buffer->data`).
    pub offset: usize,
}

/// Decompose `f`'s plane `i` into an [`AVPlaneRef`], mirroring
/// `AVFrame::plane`'s buffer selection (`buf[i]` when present, else
/// `buf[0]` for video frames). Returns `None` for a NULL C pointer.
fn plane_ptr(f: &AVFrame, i: usize) -> Option<AVPlaneRef> {
    let buf = match &f.buf[i] {
        Some(b) => b,
        None if f.nb_samples == 0 && (i == 0 || f.data_offset[i] != 0) => {
            f.buf[0].as_ref()?
        }
        None => return None,
    };
    Some(AVPlaneRef {
        buf: buf.clone(),
        offset: f.data_offset[i],
    })
}

// ============================================================================
// MPVPicture (mpegpicture.h)
// ============================================================================

/// `MPVPicture`: one reference-counted picture (pool entry).
///
/// Table pointers are modeled as the pool entry (`*_base`, an
/// `AVRefStruct<Vec<T>>`) plus an element offset (`*_table`, `Option<usize>`)
/// for the working pointer (`qscale_table = qscale_table_base + 2*mb_stride + 1`).
/// `None` models a C NULL pointer.
pub struct MPVPicture {
    /// C `struct AVFrame *f` — always allocated by `mpv_pic_init` (see
    /// module docs); owned here.
    pub f: AVFrame,

    /// C `int8_t *qscale_table_base` (pool entry).
    pub qscale_table_base: Option<AVRefStruct<Vec<i8>>>,
    /// C `int8_t *qscale_table` = `qscale_table_base + 2*mb_stride + 1`.
    pub qscale_table: Option<usize>,

    /// C `int16_t (*motion_val_base[2])[2]` (pool entries).
    pub motion_val_base: [Option<AVRefStruct<Vec<[i16; 2]>>>; 2],
    /// C `int16_t (*motion_val[2])[2]` = `motion_val_base[i] + 4`.
    pub motion_val: [Option<usize>; 2],

    /// C `uint32_t *mb_type_base` (pool entry).
    pub mb_type_base: Option<AVRefStruct<Vec<u32>>>,
    /// C `uint32_t *mb_type` = `mb_type_base + 2*mb_stride + 1`.
    pub mb_type: Option<usize>,

    /// C `uint8_t *mbskip_table` (pool entry, no offset).
    pub mbskip_table: Option<AVRefStruct<Vec<u8>>>,

    /// C `int8_t *ref_index[2]` (pool entries, no offset).
    pub ref_index: [Option<AVRefStruct<Vec<i8>>>; 2],

    /// C `void *hwaccel_picture_private` (a `RefStruct` reference). Hardware
    /// acceleration is not modeled, so this is always `None`; typed as
    /// `AVRefStruct<()>` to keep the field (reset unrefs it).
    pub hwaccel_picture_private: Option<AVRefStruct<()>>,

    /// C `int mb_width` (of the tables).
    pub mb_width: i32,
    /// C `int mb_height`.
    pub mb_height: i32,
    /// C `int mb_stride`.
    pub mb_stride: i32,

    /// C `int dummy` (picture is a dummy, must not be output).
    pub dummy: i32,
    /// C `int field_picture`.
    pub field_picture: i32,
    /// C `int b_frame_score`.
    pub b_frame_score: i32,
    /// C `int reference`.
    pub reference: i32,
    /// C `int shared`.
    pub shared: i32,
    /// C `int display_picture_number`.
    pub display_picture_number: i32,
    /// C `int coded_picture_number`.
    pub coded_picture_number: i32,

    /// C `ThreadProgress progress`.
    pub progress: ThreadProgress,
}

impl Default for MPVPicture {
    /// C `memset(0)` + `av_frame_alloc()` defaults (the pool's init callback
    /// replaces `f` with a fresh frame and initializes `progress`).
    fn default() -> Self {
        Self {
            f: AVFrame::new(),
            qscale_table_base: None,
            qscale_table: None,
            motion_val_base: [None, None],
            motion_val: [None, None],
            mb_type_base: None,
            mb_type: None,
            mbskip_table: None,
            ref_index: [None, None],
            hwaccel_picture_private: None,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            dummy: 0,
            field_picture: 0,
            b_frame_score: 0,
            reference: 0,
            shared: 0,
            display_picture_number: 0,
            coded_picture_number: 0,
            progress: ThreadProgress::default(),
        }
    }
}

impl MPVPicture {
    /// C `pic->qscale_table[i]` read view (`base + offset`).
    #[must_use]
    pub fn qscale_table_slice(&self) -> Option<&[i8]> {
        let off = self.qscale_table?;
        Some(&self.qscale_table_base.as_ref()?.data()[off..])
    }

    /// C `pic->mb_type[i]` read view.
    #[must_use]
    pub fn mb_type_slice(&self) -> Option<&[u32]> {
        let off = self.mb_type?;
        Some(&self.mb_type_base.as_ref()?.data()[off..])
    }

    /// C `pic->motion_val[dir][i]` read view.
    #[must_use]
    pub fn motion_val_slice(&self, dir: usize) -> Option<&[[i16; 2]]> {
        let off = self.motion_val.get(dir).copied()??;
        Some(&self.motion_val_base.get(dir)?.as_ref()?.data()[off..])
    }

    /// C `pic->mbskip_table[i]` read view.
    #[must_use]
    pub fn mbskip_table_slice(&self) -> Option<&[u8]> {
        Some(self.mbskip_table.as_ref()?.data())
    }

    /// C `pic->ref_index[dir][i]` read view.
    #[must_use]
    pub fn ref_index_slice(&self, dir: usize) -> Option<&[i8]> {
        Some(self.ref_index.get(dir)?.as_ref()?.data())
    }

    /// Mutable C `pic->qscale_table[i]` view. Requires the pool entry to be
    /// exclusively referenced (`AVRefStruct::data_mut`).
    pub fn qscale_table_mut(&mut self) -> Option<&mut [i8]> {
        let off = self.qscale_table?;
        self.qscale_table_base
            .as_mut()?
            .data_mut()
            .map(|v| &mut v[off..])
    }

    /// Mutable C `pic->mb_type[i]` view (same constraint).
    pub fn mb_type_mut(&mut self) -> Option<&mut [u32]> {
        let off = self.mb_type?;
        self.mb_type_base
            .as_mut()?
            .data_mut()
            .map(|v| &mut v[off..])
    }

    /// Mutable C `pic->motion_val[dir][i]` view (same constraint).
    pub fn motion_val_mut(&mut self, dir: usize) -> Option<&mut [[i16; 2]]> {
        let off = self.motion_val.get_mut(dir).copied()??;
        self.motion_val_base
            .get_mut(dir)?
            .as_mut()?
            .data_mut()
            .map(|v| &mut v[off..])
    }

    /// Mutable C `pic->mbskip_table[i]` view (same constraint).
    pub fn mbskip_table_mut(&mut self) -> Option<&mut [u8]> {
        self.mbskip_table.as_mut()?.data_mut().map(|v| &mut v[..])
    }

    /// Mutable C `pic->ref_index[dir][i]` view (same constraint).
    pub fn ref_index_mut(&mut self, dir: usize) -> Option<&mut [i8]> {
        self.ref_index
            .get_mut(dir)?
            .as_mut()?
            .data_mut()
            .map(|v| &mut v[..])
    }
}

// ============================================================================
// MPVWorkPicture (mpegpicture.h)
// ============================================================================

/// `MPVWorkPicture`: a working view of an [`MPVPicture`] (one per slice
/// thread / context). All plane and table pointers alias the picture
/// (C: raw pointers into `pic->f` / `pic->*`); the workpic holds the
/// picture by `AVRefStruct` reference.
pub struct MPVWorkPicture {
    /// C `uint8_t *data[MPV_MAX_PLANES]`: plane views copied from
    /// `pic->f->data[i]` (buffer + byte offset; `None` = NULL).
    pub data: [Option<AVPlaneRef>; MPV_MAX_PLANES],
    /// C `ptrdiff_t linesize[MPV_MAX_PLANES]`.
    pub linesize: [i64; MPV_MAX_PLANES],

    /// C `MPVPicture *ptr` (`RefStruct` reference).
    pub ptr: Option<AVRefStruct<MPVPicture>>,

    /// C `int8_t *qscale_table`: element offset into the picture's
    /// `qscale_table_base` (aliases `pic->qscale_table`).
    pub qscale_table: Option<usize>,
    /// C `int16_t (*motion_val[2])[2]`: element offsets into the picture's
    /// `motion_val_base[i]`.
    pub motion_val: [Option<usize>; 2],
    /// C `uint32_t *mb_type`: element offset into the picture's
    /// `mb_type_base`.
    pub mb_type: Option<usize>,
    /// C `uint8_t *mbskip_table`: element offset into the picture's
    /// `mbskip_table` (always 0; the picture field is the entry itself).
    pub mbskip_table: Option<usize>,
    /// C `int8_t *ref_index[2]`: element offsets into the picture's
    /// `ref_index[i]` (always 0).
    pub ref_index: [Option<usize>; 2],

    /// C `int reference`.
    pub reference: i32,
}

impl Default for MPVWorkPicture {
    /// C `memset(0)`.
    fn default() -> Self {
        Self {
            data: [None, None, None],
            linesize: [0; MPV_MAX_PLANES],
            ptr: None,
            qscale_table: None,
            motion_val: [None, None],
            mb_type: None,
            mbskip_table: None,
            ref_index: [None, None],
            reference: 0,
        }
    }
}

impl MPVWorkPicture {
    /// C `wpic->data[i]` read view (shared with the picture's frame).
    #[must_use]
    pub fn plane(&self, i: usize) -> Option<&[u8]> {
        let p = self.data.get(i)?.as_ref()?;
        Some(&p.buf.as_slice()[p.offset..])
    }

    /// C `wpic->qscale_table[i]` read view (through the picture).
    #[must_use]
    pub fn qscale_table_slice(&self) -> Option<&[i8]> {
        let pic = self.ptr.as_ref()?.data();
        let off = self.qscale_table?;
        Some(&pic.qscale_table_base.as_ref()?.data()[off..])
    }

    /// C `wpic->mb_type[i]` read view (through the picture).
    #[must_use]
    pub fn mb_type_slice(&self) -> Option<&[u32]> {
        let pic = self.ptr.as_ref()?.data();
        let off = self.mb_type?;
        Some(&pic.mb_type_base.as_ref()?.data()[off..])
    }

    /// C `wpic->motion_val[dir][i]` read view (through the picture).
    #[must_use]
    pub fn motion_val_slice(&self, dir: usize) -> Option<&[[i16; 2]]> {
        let pic = self.ptr.as_ref()?.data();
        let off = self.motion_val.get(dir).copied()??;
        Some(&pic.motion_val_base.get(dir)?.as_ref()?.data()[off..])
    }

    /// C `wpic->mbskip_table[i]` read view (through the picture).
    #[must_use]
    pub fn mbskip_table_slice(&self) -> Option<&[u8]> {
        let pic = self.ptr.as_ref()?.data();
        let off = self.mbskip_table?;
        Some(&pic.mbskip_table.as_ref()?.data()[off..])
    }

    /// C `wpic->ref_index[dir][i]` read view (through the picture).
    #[must_use]
    pub fn ref_index_slice(&self, dir: usize) -> Option<&[i8]> {
        let pic = self.ptr.as_ref()?.data();
        let off = self.ref_index.get(dir).copied()??;
        Some(&pic.ref_index.get(dir)?.as_ref()?.data()[off..])
    }
}

// ============================================================================
// ScratchpadContext / BufferPoolContext (mpegpicture.h)
// ============================================================================

/// `ScratchpadContext`: temporary buffers for edge emulation / OBMC.
#[derive(Default)]
pub struct ScratchpadContext {
    /// C `uint8_t *edge_emu_buffer` (temporary buffer for out-of-frame MVs).
    pub edge_emu_buffer: Option<Vec<u8>>,
    /// C `uint8_t *obmc_scratchpad` = `scratchpad_buf + 16` (byte offset).
    pub obmc_scratchpad: usize,
    /// C `uint8_t *scratchpad_buf` (union alias `rd_scratchpad`).
    pub scratchpad_buf: Option<Vec<u8>>,
    /// C `int linesize` (the buffers' allocation linesize).
    pub linesize: i32,
}

impl ScratchpadContext {
    /// C `sc->obmc_scratchpad` read view (offset into `scratchpad_buf`).
    #[must_use]
    pub fn obmc_scratchpad_slice(&self) -> Option<&[u8]> {
        Some(&self.scratchpad_buf.as_ref()?.as_slice()[self.obmc_scratchpad..])
    }
}

/// `BufferPoolContext`: the refstruct pools holding the per-picture
/// accessory tables, plus the geometry they were allocated for.
///
/// The pools are created by `ff_mpv_init_context_frame()` (mpegvideo.c, not
/// ported yet) with [`av_refstruct_pool_alloc_table`]; the element counts
/// are documented there and on the helper.
#[derive(Default)]
pub struct BufferPoolContext {
    /// C `struct AVRefStructPool *mbskip_table_pool` (`mb_array_size + 2`
    /// `uint8_t` elements; `ZERO_EVERY_TIME` for MPEG-4 decoding).
    pub mbskip_table_pool: Option<AVRefStructPool<Vec<u8>>>,
    /// C `qscale_table_pool` (`mv_table_size` `int8_t` elements).
    pub qscale_table_pool: Option<AVRefStructPool<Vec<i8>>>,
    /// C `mb_type_pool` (`mv_table_size` `uint32_t` elements).
    pub mb_type_pool: Option<AVRefStructPool<Vec<u32>>>,
    /// C `motion_val_pool` (`b8_array_size + 4` `int16_t[2]` elements,
    /// `ZERO_EVERY_TIME`).
    pub motion_val_pool: Option<AVRefStructPool<Vec<[i16; 2]>>>,
    /// C `ref_index_pool` (`4 * mb_array_size` `int8_t` elements).
    pub ref_index_pool: Option<AVRefStructPool<Vec<i8>>>,
    /// C `int alloc_mb_width`.
    pub alloc_mb_width: i32,
    /// C `int alloc_mb_height`.
    pub alloc_mb_height: i32,
    /// C `int alloc_mb_stride`.
    pub alloc_mb_stride: i32,
}

/// Create a pool of zeroed `Vec<T>` table entries of `nelem` elements,
/// mirroring C `av_refstruct_pool_alloc(nelem * sizeof(T), flags)` with
/// `flags = 0` or `AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME`.
///
/// See the module docs for the entry model and the `ZERO_EVERY_TIME`
/// emulation (zeroing reset callback instead of the flag).
#[must_use]
pub fn av_refstruct_pool_alloc_table<T>(
    nelem: usize,
    zero_every_time: bool,
) -> Option<AVRefStructPool<Vec<T>>>
where
    T: Clone + Default + Send + 'static,
{
    let init_cb: AVRefStructInit<Vec<T>> = Box::new(
        move |_opaque: Option<&mut (dyn Any + Send + Sync)>, entry: &mut Vec<T>| -> i32 {
            // Fresh entry: C's av_mallocz zeroes the whole block.
            entry.resize(nelem, T::default());
            0
        },
    );
    let reset_cb: Option<AVRefStructReset<Vec<T>>> = if zero_every_time {
        Some(Box::new(
            move |_opaque: Option<&mut (dyn Any + Send + Sync)>, entry: &mut Vec<T>| {
                // C's ZERO_EVERY_TIME memsets the block before every get;
                // zeroing on return is observably equivalent (see module docs).
                entry.fill(T::default());
            },
        ))
    } else {
        None
    };
    AVRefStructPool::alloc_ext(0, None, Some(init_cb), reset_cb, None, None)
}

// ============================================================================
// mpegpicture.c
// ============================================================================

/// C `mpv_pic_reset` (pool reset callback): unref every table, reset the
/// frame and the progress counter, and zero the scalar fields.
fn mpv_pic_reset(_opaque: Option<&mut (dyn Any + Send + Sync)>, pic: &mut MPVPicture) {
    av_refstruct_unref(&mut pic.hwaccel_picture_private);
    av_frame_unref(&mut pic.f);
    pic.progress.ff_thread_progress_reset();

    av_refstruct_unref(&mut pic.mbskip_table);
    av_refstruct_unref(&mut pic.qscale_table_base);
    av_refstruct_unref(&mut pic.mb_type_base);

    for i in 0..2 {
        av_refstruct_unref(&mut pic.motion_val_base[i]);
        av_refstruct_unref(&mut pic.ref_index[i]);

        pic.motion_val[i] = None;
    }

    pic.mb_type = None;
    pic.qscale_table = None;

    pic.mb_stride = 0;
    pic.mb_width = 0;
    pic.mb_height = 0;

    pic.dummy = 0;
    pic.field_picture = 0;
    pic.b_frame_score = 0;
    pic.reference = 0;
    pic.shared = 0;
    pic.display_picture_number = 0;
    pic.coded_picture_number = 0;
}

/// C `mpv_pic_init` (pool init callback). `opaque` carries `init_progress`
/// (C: `(void *)(uintptr_t)init_progress`).
fn mpv_pic_init(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    pic: &mut MPVPicture,
) -> i32 {
    let init_progress = opaque
        .and_then(|o| o.downcast_mut::<usize>())
        .copied()
        .unwrap_or(0);

    let ret = pic.progress.ff_thread_progress_init(init_progress as i32);
    if ret < 0 {
        return ret;
    }

    // C: pic->f = av_frame_alloc(); if (!pic->f) return AVERROR(ENOMEM);
    // av_frame_alloc() returns a value and cannot fail in the safe model.
    pic.f = av_frame_alloc();
    0
}

/// C `mpv_pic_free` (pool free-entry callback): destroy the progress and
/// free the frame (both happen by dropping `pic`; the explicit destroy call
/// reproduces C's `ff_thread_progress_destroy` + `av_frame_free`).
fn mpv_pic_free(_opaque: Option<&mut (dyn Any + Send + Sync)>, mut pic: MPVPicture) {
    pic.progress.ff_thread_progress_destroy();
    // C: av_frame_free(&pic->f); — the owned AVFrame is released when `pic`
    // drops at the end of this callback.
}

/// `ff_mpv_alloc_pic_pool`: allocate a pool of [`MPVPicture`]s.
///
/// C: `av_refstruct_pool_alloc_ext(sizeof(MPVPicture),
/// AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR, (void *)(uintptr_t)init_progress,
/// mpv_pic_init, mpv_pic_reset, mpv_pic_free, NULL)`.
pub fn ff_mpv_alloc_pic_pool(init_progress: i32) -> Option<AVRefStructPool<MPVPicture>> {
    let opaque: AVRefStructOpaque = Box::new(init_progress as usize);
    AVRefStructPool::alloc_ext(
        AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR,
        Some(opaque),
        Some(Box::new(mpv_pic_init)),
        Some(Box::new(mpv_pic_reset)),
        Some(Box::new(mpv_pic_free)),
        None,
    )
}

/// `ff_mpv_unref_picture`: release the workpic's picture reference and zero
/// the whole workpic (C `memset`).
pub fn ff_mpv_unref_picture(pic: &mut MPVWorkPicture) {
    av_refstruct_unref(&mut pic.ptr);
    *pic = MPVWorkPicture::default();
}

/// C `set_workpic_from_pic` (static): copy the plane pointers/linesizes and
/// table pointers from `pic` into `wpic` (no reference bump — the workpic
/// already holds `pic` via `ptr`).
fn set_workpic_from_pic(wpic: &mut MPVWorkPicture, pic: &MPVPicture) {
    for i in 0..MPV_MAX_PLANES {
        wpic.data[i] = plane_ptr(&pic.f, i);
        wpic.linesize[i] = i64::from(pic.f.linesize[i]);
    }
    wpic.qscale_table = pic.qscale_table;
    wpic.mb_type = pic.mb_type;
    wpic.mbskip_table = pic.mbskip_table.as_ref().map(|_| 0);

    for i in 0..2 {
        wpic.motion_val[i] = pic.motion_val[i];
        wpic.ref_index[i] = pic.ref_index[i].as_ref().map(|_| 0);
    }
    wpic.reference = pic.reference;
}

/// `ff_mpv_replace_picture`: make `dst` a copy of `src` (C `av_refstruct_replace`
/// + `memcpy`). `dst != src` (C `av_assert1`).
#[allow(clippy::assigning_clones)] // the field assignment is the C memcpy
pub fn ff_mpv_replace_picture(dst: &mut MPVWorkPicture, src: &MPVWorkPicture) {
    debug_assert!(!std::ptr::eq(dst, src));
    av_refstruct_replace(&mut dst.ptr, src.ptr.as_ref());
    // memcpy(dst, src, sizeof(*dst)) — every field except ptr (already set).
    dst.data = src.data.clone();
    dst.linesize = src.linesize;
    dst.qscale_table = src.qscale_table;
    dst.motion_val = src.motion_val;
    dst.mb_type = src.mb_type;
    dst.mbskip_table = src.mbskip_table;
    dst.ref_index = src.ref_index;
    dst.reference = src.reference;
}

/// `ff_mpv_workpic_from_pic`: build a workpic from a picture reference
/// (`None` models C NULL: the workpic is zeroed).
///
/// # Panics
/// Panics only if the `Some` replacement invariant fails (the argument is
/// checked for `None` first, so this is unreachable).
pub fn ff_mpv_workpic_from_pic(wpic: &mut MPVWorkPicture, pic: Option<&AVRefStruct<MPVPicture>>) {
    av_refstruct_replace(&mut wpic.ptr, pic);
    if pic.is_none() {
        *wpic = MPVWorkPicture::default();
        return;
    }
    set_workpic_from_pic(wpic, pic.expect("checked some").data());
}

/// `av_image_check_size2()` (libavutil/imgutils.c) *with* its `av_log`
/// messages. The `rustmpeg-codec-core` port of this function omits logging
/// (crate-wide convention), but `ff_mpv_framesize_alloc`'s observable
/// behavior includes the messages, so the faithful version lives here.
///
/// The arithmetic is the literal C one: `stride = av_image_get_linesize(
/// pix_fmt, w, 0)`, falling back to `8*w` when `<= 0`, then `+ 128*8`. The
/// overflow guard `stride*(h + 128ULL) >= INT_MAX` is reached only when
/// `stride < INT_MAX` and `h <= INT32_MAX` (earlier short-circuit operands),
/// so the product cannot overflow i64 and `saturating_mul` is exact here.
fn av_image_check_size2(avctx: &AVCodecContext, w: u32, h: u32, pix_fmt: i32) -> i32 {
    let max_pixels = avctx.max_pixels();
    let mut stride = match av_image_get_linesize(pix_fmt, w as i32, 0) {
        Ok(v) => i64::from(v),
        Err(_) => -1,
    };
    if stride <= 0 {
        stride = 8 * i64::from(w);
    }
    stride += 128 * 8;

    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride.saturating_mul(i64::from(h) + 128) >= i64::from(i32::MAX)
    {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("Picture size {w}x{h} is invalid\n"),
        );
        return averror(22); // AVERROR(EINVAL)
    }

    if max_pixels < i64::MAX && i64::from(w) * i64::from(h) > max_pixels {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!(
                "Picture size {w}x{h} exceeds specified max pixel count {max_pixels}, see the documentation if you wish to increase it\n"
            ),
        );
        return averror(22);
    }

    0
}

/// `ff_mpv_framesize_alloc`: (re)allocate the scratchpad/edge-emulation
/// buffers for `linesize` (absolute value).
pub fn ff_mpv_framesize_alloc(
    avctx: &AVCodecContext,
    sc: &mut ScratchpadContext,
    linesize: i32,
) -> i32 {
    // C: int linesizeabs = FFABS(linesize); — wrapping for INT_MIN (C UB,
    // two's-complement wrap in practice; matches -fwrapv builds).
    let linesizeabs = linesize.wrapping_abs();
    // C: int alloc_size = FFALIGN(linesizeabs + 64, 32); — wrapping adds.
    let alloc_size = linesizeabs.wrapping_add(64).wrapping_add(31) & !31;

    if linesizeabs <= sc.linesize {
        return 0;
    }

    // C: if (avctx->hwaccel) return 0; — hardware acceleration is not
    // modeled (AVCodecContext has no hwaccel field), so this is unreachable.

    if linesizeabs < 24 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "Image too small, temporary buffers cannot function\n",
        );
        return AVERROR_PATCHWELCOME;
    }

    // C: av_image_check_size2(alloc_size, EMU_EDGE_HEIGHT, avctx->max_pixels,
    //    AV_PIX_FMT_NONE, 0, avctx) < 0 -> AVERROR(ENOMEM).
    if av_image_check_size2(avctx, alloc_size as u32, EMU_EDGE_HEIGHT as u32, AV_PIX_FMT_NONE) < 0
    {
        return averror(12); // AVERROR(ENOMEM)
    }

    av_freep(&mut sc.edge_emu_buffer);
    av_freep(&mut sc.scratchpad_buf);

    // edge emu needs blocksize + filter length - 1
    // (= 17x17 for halfpel / 21x21 for H.264)
    // VC-1 computes luma and chroma simultaneously and needs 19x19 + 9x9
    // at uvlinesize. It supports only YUV420 so 24x24 is enough
    // linesize * interlaced * MBsize
    // we also use this buffer for encoding in encode_mb_internal() needing
    // an additional 32 lines
    // C: the products are int arithmetic (wrap); FF_ALLOCZ_TYPED_ARRAY is
    //    av_calloc(nelem, sizeof(*p)) and short-circuits on the first failure.
    let edge_n = alloc_size.wrapping_mul(EMU_EDGE_HEIGHT) as usize;
    let scratch_n = alloc_size.wrapping_mul(4 * 16 * 2) as usize;
    sc.edge_emu_buffer = av_calloc(edge_n, 1);
    if sc.edge_emu_buffer.is_some() {
        sc.scratchpad_buf = av_calloc(scratch_n, 1);
    }
    if sc.edge_emu_buffer.is_none() || sc.scratchpad_buf.is_none() {
        sc.linesize = 0;
        av_freep(&mut sc.edge_emu_buffer);
        return averror(12); // AVERROR(ENOMEM)
    }
    sc.linesize = linesizeabs;

    // C: sc->obmc_scratchpad = sc->scratchpad_buf + 16;
    sc.obmc_scratchpad = 16;

    0
}

/// `ff_mpv_pic_check_linesize`: check that the frame's linesizes are
/// consistent with the working linesizes (C `ptrdiff_t *`).
pub fn ff_mpv_pic_check_linesize(
    logctx: Option<&OptObject>,
    f: &AVFrame,
    linesizep: &mut isize,
    uvlinesizep: &mut isize,
) -> i32 {
    let linesize = *linesizep;
    let uvlinesize = *uvlinesizep;

    if (linesize != 0 && linesize != f.linesize[0] as isize)
        || (uvlinesize != 0 && uvlinesize != f.linesize[1] as isize)
    {
        let mut msg = format!(
            "Stride change unsupported: linesize={}/{} uvlinesize={}/{})",
            linesize,
            f.linesize[0],
            uvlinesize,
            f.linesize[1]
        );
        msg.push('\n');
        av_log(logctx, AV_LOG_ERROR, &msg);
        return AVERROR_PATCHWELCOME;
    }

    if av_pix_fmt_count_planes(f.format).is_ok_and(|n| n > 2)
        && f.linesize[1] != f.linesize[2]
    {
        av_log(logctx, AV_LOG_ERROR, "uv stride mismatch unsupported\n");
        return AVERROR_PATCHWELCOME;
    }
    *linesizep = f.linesize[0] as isize;
    *uvlinesizep = f.linesize[1] as isize;

    0
}

/// C `alloc_picture_tables` (static): get the table entries from the pools
/// and set the working-pointer offsets.
fn alloc_picture_tables(
    pools: &BufferPoolContext,
    pic: &mut MPVPicture,
    mb_height: i32,
) -> i32 {
    // C GET_BUFFER(name, buf_suffix, idx_suffix):
    //   pic->name... = av_refstruct_pool_get(pools->name_pool);
    //   if (!pic->name...) return AVERROR(ENOMEM);
    // The required pools (qscale/mb_type/ref_index) are dereferenced
    // unconditionally in C (NULL would crash); `expect` models that
    // invariant. Rust's assignment drops a previous entry instead of
    // leaking it (see module docs).
    pic.qscale_table_base = pools
        .qscale_table_pool
        .as_ref()
        .expect("qscale_table_pool")
        .get();
    if pic.qscale_table_base.is_none() {
        return averror(12); // AVERROR(ENOMEM)
    }
    pic.mb_type_base = pools
        .mb_type_pool
        .as_ref()
        .expect("mb_type_pool")
        .get();
    if pic.mb_type_base.is_none() {
        return averror(12);
    }
    if let Some(motion_val_pool) = &pools.motion_val_pool {
        if let Some(mbskip_pool) = &pools.mbskip_table_pool {
            pic.mbskip_table = mbskip_pool.get();
            if pic.mbskip_table.is_none() {
                return averror(12);
            }
        }
        for i in 0..2 {
            pic.ref_index[i] = pools.ref_index_pool.as_ref().expect("ref_index_pool").get();
            if pic.ref_index[i].is_none() {
                return averror(12);
            }
            pic.motion_val_base[i] = motion_val_pool.get();
            if pic.motion_val_base[i].is_none() {
                return averror(12);
            }
            // C: pic->motion_val[i] = pic->motion_val_base[i] + 4;
            pic.motion_val[i] = Some(4);
        }
    }

    pic.mb_width = pools.alloc_mb_width;
    pic.mb_height = mb_height;
    pic.mb_stride = pools.alloc_mb_stride;

    // C: pic->qscale_table = pic->qscale_table_base + 2 * pic->mb_stride + 1;
    pic.qscale_table = Some((2 * pic.mb_stride + 1) as usize);
    // C: pic->mb_type = pic->mb_type_base + 2 * pic->mb_stride + 1;
    pic.mb_type = Some((2 * pic.mb_stride + 1) as usize);

    0
}

/// `ff_mpv_alloc_pic_accessories`: allocate the picture's accessories (but
/// not the `AVFrame` buffer itself) and set the workpic's fields.
///
/// # Panics
/// Panics if `wpic.ptr` is `None` (C dereferences NULL) or if the workpic's
/// reference is not the sole reference to the picture (C mutates through a
/// raw pointer unconditionally; safe Rust's `AVRefStruct::data_mut` needs
/// uniqueness, which every upstream caller satisfies).
pub fn ff_mpv_alloc_pic_accessories(
    avctx: &AVCodecContext,
    wpic: &mut MPVWorkPicture,
    sc: &mut ScratchpadContext,
    pools: &BufferPoolContext,
    mb_height: i32,
) -> i32 {
    // C: MPVPicture *pic = wpic->ptr; — the mutable access below requires
    // the workpic's reference to be the sole one (see module docs).
    let ret = {
        let pic = wpic
            .ptr
            .as_mut()
            .expect("wpic->ptr must be set")
            .data_mut()
            .expect("wpic->ptr must be the sole reference to the picture");
        let ret = ff_mpv_framesize_alloc(avctx, sc, pic.f.linesize[0]);
        if ret < 0 {
            ret
        } else {
            alloc_picture_tables(pools, pic, mb_height)
        }
    };
    if ret < 0 {
        // C: goto fail
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "Error allocating picture accessories.\n",
        );
        return ret;
    }

    // C: set_workpic_from_pic(wpic, pic) — inlined: `pic` is borrowed from
    // `wpic.ptr`, so the copies write the workpic's other fields directly
    // (disjoint field borrows).
    {
        let pic = wpic.ptr.as_ref().expect("wpic->ptr");
        let p = pic.data();
        let f = &p.f;
        for i in 0..MPV_MAX_PLANES {
            wpic.data[i] = plane_ptr(f, i);
            wpic.linesize[i] = i64::from(f.linesize[i]);
        }
        wpic.qscale_table = p.qscale_table;
        wpic.mb_type = p.mb_type;
        wpic.mbskip_table = p.mbskip_table.as_ref().map(|_| 0);
        for i in 0..2 {
            wpic.motion_val[i] = p.motion_val[i];
            wpic.ref_index[i] = p.ref_index[i].as_ref().map(|_| 0);
        }
        wpic.reference = p.reference;
    }

    0
}

// ============================================================================
// Unit tests (scalar reference checks; the full C-oracle comparison lives in
// tests/oracle_video_mpegpicture.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    use rustmpeg_util::refstruct::av_refstruct_pool_uninit;

    fn avctx() -> AVCodecContext {
        let mut c = avcodec_alloc_context3(None);
        let _ = rustmpeg_util::opt::av_opt_set_int(
            &mut c.opts,
            "max_pixels",
            i64::from(i32::MAX),
            0,
        );
        c
    }

    #[test]
    fn thread_progress_modes() {
        let mut p = ThreadProgress::default();
        assert_eq!(p.ff_thread_progress_init(0), 0);
        assert_eq!(p.progress(), i32::MAX);
        assert_eq!(p.init(), 0);
        p.ff_thread_progress_report(1);
        assert_eq!(p.progress(), i32::MAX);
        p.ff_thread_progress_destroy();
        assert_eq!(p.init(), 0);

        let mut p = ThreadProgress::default();
        assert_eq!(p.ff_thread_progress_init(1), 0);
        assert_eq!(p.progress(), -1);
        assert_eq!(p.init(), 2);
        p.ff_thread_progress_report(5);
        p.ff_thread_progress_report(2);
        assert_eq!(p.progress(), 5);
        p.ff_thread_progress_reset();
        assert_eq!(p.progress(), -1);
        p.ff_thread_progress_destroy();
        assert_eq!(p.init(), 0);
    }

    #[test]
    fn framesize_alloc_sizes() {
        let mut c = avctx();
        let mut sc = ScratchpadContext::default();
        assert_eq!(ff_mpv_framesize_alloc(&c, &mut sc, 0), 0);
        assert!(sc.edge_emu_buffer.is_none());
        assert_eq!(
            ff_mpv_framesize_alloc(&c, &mut sc, 16),
            AVERROR_PATCHWELCOME
        );
        assert_eq!(ff_mpv_framesize_alloc(&c, &mut sc, 24), 0);
        assert_eq!(sc.edge_emu_buffer.as_ref().map(Vec::len), Some(96 * 280));
        assert_eq!(sc.scratchpad_buf.as_ref().map(Vec::len), Some(96 * 128));
        assert_eq!(sc.obmc_scratchpad, 16);
        assert_eq!(sc.linesize, 24);
        // negative linesize uses the absolute value
        let mut sc2 = ScratchpadContext::default();
        assert_eq!(ff_mpv_framesize_alloc(&c, &mut sc2, -100), 0);
        assert_eq!(sc2.edge_emu_buffer.as_ref().map(Vec::len), Some(192 * 280));
        // av_image_check_size2 failure -> ENOMEM
        let mut sc3 = ScratchpadContext::default();
        assert_eq!(ff_mpv_framesize_alloc(&c, &mut sc3, 1 << 28), averror(12));
        // INT_MIN wraps (C UB, -fwrapv)
        let mut sc4 = ScratchpadContext::default();
        assert_eq!(ff_mpv_framesize_alloc(&c, &mut sc4, i32::MIN), 0);
        // max_pixels
        let mut c2 = avctx();
        let _ = rustmpeg_util::opt::av_opt_set_int(&mut c2.opts, "max_pixels", 1000, 0);
        let mut sc5 = ScratchpadContext::default();
        assert_eq!(ff_mpv_framesize_alloc(&c2, &mut sc5, 24), averror(12));
        let _ = &mut c;
    }

    #[test]
    fn pic_pool_recycles_and_resets() {
        let mut pool = Some(ff_mpv_alloc_pic_pool(0).expect("pool"));
        let mut pic = pool.as_ref().expect("pool").get().expect("pic");
        assert_eq!(pic.data().progress.progress(), i32::MAX);
        assert_eq!(pic.data().progress.init(), 0);
        {
            let p = pic.data_mut().expect("unique");
            p.dummy = 7;
            p.reference = 3;
            p.mb_stride = 5;
            p.f.width = 99;
        }
        drop(pic);
        let pic = pool.as_ref().expect("pool").get().expect("recycled");
        let p = pic.data();
        assert_eq!(p.dummy, 0);
        assert_eq!(p.reference, 0);
        assert_eq!(p.mb_stride, 0);
        assert_eq!(p.f.width, 0);
        assert_eq!(p.progress.progress(), i32::MAX);
        drop(pic);
        av_refstruct_pool_uninit(&mut pool);
    }

    #[test]
    fn workpic_copy_replace_unref() {
        let mut pool = Some(ff_mpv_alloc_pic_pool(0).expect("pool"));
        let mut pic = pool.as_ref().expect("pool").get().expect("pic");
        pic.data_mut().expect("unique").reference = 2;
        pic.data_mut().expect("unique").f.linesize[0] = 16;

        let mut a = MPVWorkPicture::default();
        ff_mpv_workpic_from_pic(&mut a, None);
        assert!(a.ptr.is_none());
        assert_eq!(a.reference, 0);

        ff_mpv_workpic_from_pic(&mut a, Some(&pic));
        assert!(same_pic_test(a.ptr.as_ref(), &pic));
        assert_eq!(a.reference, 2);
        assert_eq!(a.linesize[0], 16);

        let mut b = MPVWorkPicture::default();
        ff_mpv_replace_picture(&mut b, &a);
        assert!(same_pic_test(b.ptr.as_ref(), &pic));
        assert_eq!(b.reference, 2);

        ff_mpv_unref_picture(&mut b);
        assert!(b.ptr.is_none());
        assert_eq!(b.reference, 0);
        assert!(a.ptr.is_some());

        ff_mpv_unref_picture(&mut a);
        drop(pic);
        av_refstruct_pool_uninit(&mut pool);
    }

    fn same_pic_test(a: Option<&AVRefStruct<MPVPicture>>, b: &AVRefStruct<MPVPicture>) -> bool {
        a.is_some_and(|p| std::ptr::eq(p.data(), b.data()))
    }

    #[test]
    fn check_linesize_paths() {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV420P;
        f.linesize[0] = 100;
        f.linesize[1] = 50;
        f.linesize[2] = 50;
        let mut ls = 100isize;
        let mut uv = 50isize;
        assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), 0);
        assert_eq!((ls, uv), (100, 50));
        let mut ls = 0isize;
        let mut uv = 0isize;
        assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), 0);
        assert_eq!((ls, uv), (100, 50));
        let mut ls = 50isize;
        let mut uv = 50isize;
        assert_eq!(
            ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv),
            AVERROR_PATCHWELCOME
        );
        f.linesize[2] = 99;
        let mut ls = 100isize;
        let mut uv = 50isize;
        assert_eq!(
            ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv),
            AVERROR_PATCHWELCOME
        );
        f.format = rustmpeg_util::pixfmt::AV_PIX_FMT_NV12;
        assert_eq!(ff_mpv_pic_check_linesize(None, &f, &mut ls, &mut uv), 0);
    }

    #[test]
    fn plane_ref_view() {
        let mut f = AVFrame::new();
        f.buf[0] = Some(AVBuffer::from_bytes(b"hello world"));
        f.data_offset[0] = 0;
        f.linesize[0] = 11;
        let p = AVPlaneRef {
            buf: f.buf[0].clone().expect("buf"),
            offset: 0,
        };
        assert_eq!(&p.buf.as_slice()[p.offset..], b"hello world");
    }
}

