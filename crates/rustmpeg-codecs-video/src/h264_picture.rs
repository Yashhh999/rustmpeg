//! `libavcodec/h264_picture.c` (FFmpeg release/9.1) port.
//!
//! H.264 picture management: the [`H264Picture`] reference-counted picture
//! (the `AVFrame` + accessory tables + POC/reference bookkeeping), the
//! picture ref/replace/unref helpers, the `ERPicture` bridge
//! ([`ff_h264_set_erpic`]) and [`ff_h264_field_end`] (the per-picture
//! decoder epilogue: reference marking, film-grain synthesis, thread
//! progress notification).
//!
//! # C → Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `H264Picture` (value embedded in `DPB[]`) | [`H264Picture`] value |
//! | `AVFrame *f` / `AVFrame *f_grain` | owned [`AVFrame`] values |
//! | `ThreadFrame tf` | [`ThreadFrame`] (see below) |
//! | `int8_t *qscale_table_base` etc. (RefStruct refs) | `Option<AVRefStruct<Vec<T>>>` |
//! | `int8_t *qscale_table` (= `base + 2*mb_stride + 1`) | `Option<usize>` element offset |
//! | `int16_t (*motion_val_base[2])[2]` | `[Option<AVRefStruct<Vec<[i16; 2]>>>; 2]` |
//! | `const PPS *pps` | `Option<AVRefStruct<()>>` (PPS not ported yet) |
//! | `atomic_int *decode_error_flags` | `Option<AVRefStruct<AtomicI32>>` |
//! | `void *hwaccel_picture_private` | `Option<AVRefStruct<()>>` (hwaccel not modelled) |
//! | `ThreadFrameProgress` (pthread_frame.c) | [`ThreadFrameProgress`] |
//! | `av_refstruct_*` | [`rustmpeg_util::refstruct`] (refcount = `Arc`) |
//! | `av_log` | [`rustmpeg_util::log::av_log`] (pre-formatted message) |
//! | `emms_c()` | no-op (see below) |
//!
//! # `ThreadFrame.f` (a self-reference)
//!
//! C's `ThreadFrame` is `{ AVFrame *f; AVCodecContext *owner[2];
//! ThreadFrameProgress *progress; }` and the decoder always sets
//! `pic->tf.f = pic->f` immediately before calling the `ff_thread_*`
//! helpers. Safe Rust cannot store that self-reference, so the `f` field is
//! **not modelled**: [`ff_thread_ref_frame`], [`ff_thread_replace_frame`]
//! and [`ff_thread_release_ext_buffer`] take the frame(s) as explicit
//! arguments (C's `dst->f` / `src->f`). The
//! `av_assert0(src->tf.f == src->f)` invariant is trivially satisfied.
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * **`avctx->hwaccel` is not modelled.** `rustmpeg-codec-core`'s
//!   `AVCodecContext` has no `hwaccel` field (hardware acceleration is
//!   absent), so `ff_h264_field_end`'s `if (avctx->hwaccel)` branch is
//!   unreachable and omitted.
//! * **`avctx->active_thread_type` is modelled by the `thread_type`
//!   AVOption.** The crate's `AVCodecContext` has no `active_thread_type`
//!   field (frame threading is not otherwise modelled); [`H264Context`]'s
//!   private accessor reads the `thread_type` option instead. Note the C
//!   field is the *active* type (0 when `thread_count == 1`), while the
//!   option is the *requested* type (default `FF_THREAD_SLICE |
//!   FF_THREAD_FRAME`); callers that need the C default must set the option
//!   explicitly.
//! * **`ff_h264_execute_ref_pic_marking` (`h264_refs.c`) is a hook.**
//!   `h264_refs.c` is not ported yet (`h264_refs.rs` is a stub), so
//!   [`H264Context::execute_ref_pic_marking`] holds the function pointer
//!   (`None` = skip, return 0). Wire the real port in when it lands.
//! * **`ff_h274_apply_film_grain` (`h274.c`) is a hook.** `h274.c` is not
//!   ported yet, so [`H264Context::h274_apply_film_grain`] holds the
//!   function pointer (`None` = return `AVERROR_PATCHWELCOME`, which
//!   exercises the C `err < 0` fallback that copies the decoded picture
//!   through the grain buffer).
//! * **`emms_c()` is a no-op.** On x86 it executes the `emms` instruction
//!   to empty the MMX state after MMX DSP code. The Rust port uses no MMX
//!   state (and the crate forbids `unsafe`/inline asm), so the observable
//!   behavior is identical.
//! * **`av_frame_alloc()` cannot fail** in the safe model, so the C
//!   `AVERROR(ENOMEM)` paths of the picture allocation are unreachable;
//!   `f` / `f_grain` are always owned [`AVFrame`] values, never NULL.
//! * **`ff_h264_unref_picture`'s early return is preserved.** C returns
//!   without touching anything when `!pic->f || !pic->f->buf[0]`; in
//!   particular a *failed* `ff_h264_ref_picture` (whose `av_frame_ref`
//!   already unref'd `dst->f`) leaves the destination's table pointers
//!   untouched — the same (leaking) behavior as C.
//! * **`ERPicture` aliases are copies.** C's `dst->f = src->f` /
//!   `dst->tf = &src->tf` are pointer copies; Rust clones the `AVFrame`
//!   (plane refcount bump) and the [`ThreadFrame`] (owner `Rc` + progress
//!   RefStruct refcount bump). Mutations of the source after the copy are
//!   therefore not visible through the `ERPicture` (the C pointer would see
//!   them). `ERPicture` is only consumed by `error_resilience.c` (not
//!   ported), so this is not observable yet.
//! * **`ThreadFrameProgress`'s mutex/cond are per-object.** C stores them
//!   in the owning `PerThreadContext`; frame threading is not modelled, so
//!   they live in [`ThreadFrameProgress`] itself (shared by every
//!   `ThreadFrame` that references the same progress object, exactly like
//!   C shares the owner's).
//! * **`H264Context` is a subset.** Only the picture-management fields are
//!   present; the full structure (DSP contexts, parameter sets, SEI, ER,
//!   ...) will be assembled here when the remaining `h264_*.c` files are
//!   ported.
//! * **`H264SliceContext` is an opaque placeholder.** `ff_h264_field_end`
//!   does not read the slice context at all (the C parameter is unused).
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext, FF_THREAD_FRAME};
use rustmpeg_util::error::{av_err2str, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::film_grain_params::AVFilmGrainParams;
use rustmpeg_util::frame::{
    av_frame_copy, av_frame_get_side_data, av_frame_ref, av_frame_replace, av_frame_unref,
    frame_side_data, AVFrame,
};
use rustmpeg_util::log::{av_log, AV_LOG_WARNING};
use rustmpeg_util::opt::av_opt_get_int;
use rustmpeg_util::refstruct::{av_refstruct_replace, av_refstruct_unref, AVRefStruct};

use crate::mpegvideo::AvctxHandle;

/// `H264_MAX_PICTURE_COUNT` (h264dec.h).
pub const H264_MAX_PICTURE_COUNT: usize = 36;
/// `DELAYED_PIC_REF` (h264dec.h): set in `H264Picture.reference` when the
/// picture is held for delayed output.
pub const DELAYED_PIC_REF: i32 = 1 << 2;
/// `PICT_TOP_FIELD` (mpegutils.h).
pub const PICT_TOP_FIELD: i32 = 1;
/// `PICT_BOTTOM_FIELD` (mpegutils.h).
pub const PICT_BOTTOM_FIELD: i32 = 2;
/// `PICT_FRAME` (mpegutils.h).
pub const PICT_FRAME: i32 = 3;

// ============================================================================
// ThreadFrameProgress / ThreadFrame (libavcodec/threadframe.h, pthread_frame.c,
// utils.c)
// ============================================================================

/// `ThreadFrameProgress` (pthread_frame.c): `{ atomic_int progress[2]; }`.
///
/// C carries the synchronization primitives in the owning
/// `PerThreadContext` (`progress_mutex` / `progress_cond`); frame threading
/// is not modelled, so they live here — one per shared progress object,
/// which is exactly how C shares the owner's mutex between the frames of one
/// thread.
pub struct ThreadFrameProgress {
    /// C `atomic_int progress[2]` (one counter per field).
    pub progress: [AtomicI32; 2],
    /// C `PerThreadContext.progress_mutex` (see the type docs).
    mutex: Mutex<()>,
    /// C `PerThreadContext.progress_cond` (see the type docs).
    cond: Condvar,
}

impl Default for ThreadFrameProgress {
    /// `av_refstruct_allocz(sizeof(*f->progress))`: both atomics zeroed.
    fn default() -> Self {
        Self {
            progress: [AtomicI32::new(0), AtomicI32::new(0)],
            mutex: Mutex::new(()),
            cond: Condvar::new(),
        }
    }
}

impl ThreadFrameProgress {
    /// `atomic_init(&f->progress->progress[0], -1); atomic_init(&f->progress->progress[1], -1);`
    /// — the initialization `ff_thread_get_ext_buffer` performs.
    pub fn init_fields(&self) {
        for p in &self.progress {
            p.store(-1, Ordering::Relaxed);
        }
    }

    /// Poison-tolerant mutex lock (crate-wide convention).
    fn lock(&self) -> MutexGuard<'_, ()> {
        self.mutex.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// `ThreadFrame` (libavcodec/threadframe.h).
///
/// C's `AVFrame *f` is a **non-owning** pointer that the decoder always sets
/// to the owning picture's `f` (`pic->tf.f = pic->f`) immediately before
/// calling the `ff_thread_*` helpers. Safe Rust cannot store that
/// self-reference, so the field is not modelled: the helpers take the
/// frame(s) as explicit arguments (see [`ff_thread_ref_frame`],
/// [`ff_thread_replace_frame`], [`ff_thread_release_ext_buffer`]).
#[derive(Clone)]
pub struct ThreadFrame {
    /// C `AVCodecContext *owner[2]` (the frame-threading owner contexts).
    pub owner: [Option<AvctxHandle>; 2],
    /// C `struct ThreadFrameProgress *progress` (a RefStruct reference).
    pub progress: Option<AVRefStruct<ThreadFrameProgress>>,
}

impl Default for ThreadFrame {
    /// C `memset(0)`.
    fn default() -> Self {
        Self {
            owner: [None, None],
            progress: None,
        }
    }
}

/// `int ff_thread_ref_frame(ThreadFrame *dst, const ThreadFrame *src)`
/// (libavcodec/utils.c).
///
/// `dst_f` / `src_f` are C's `dst->f` / `src->f` (always the owning
/// pictures' `f`; see [`ThreadFrame`]).
pub fn ff_thread_ref_frame(
    dst: &mut ThreadFrame,
    dst_f: &mut AVFrame,
    src: &ThreadFrame,
    src_f: &AVFrame,
) -> i32 {
    dst.owner = src.owner.clone();

    let ret = av_frame_ref(dst_f, src_f);
    if ret < 0 {
        return ret;
    }

    // av_assert0(!dst->progress);
    assert!(dst.progress.is_none(), "ff_thread_ref_frame: dst->progress must be NULL");
    if let Some(p) = &src.progress {
        dst.progress = Some(p.clone());
    }

    0
}

/// `int ff_thread_replace_frame(ThreadFrame *dst, const ThreadFrame *src)`
/// (libavcodec/utils.c).
///
/// `dst_f` / `src_f` are C's `dst->f` / `src->f` (see [`ThreadFrame`]).
pub fn ff_thread_replace_frame(
    dst: &mut ThreadFrame,
    dst_f: &mut AVFrame,
    src: &ThreadFrame,
    src_f: &AVFrame,
) -> i32 {
    dst.owner = src.owner.clone();

    let ret = av_frame_replace(dst_f, src_f);
    if ret < 0 {
        return ret;
    }

    av_refstruct_replace(&mut dst.progress, src.progress.as_ref());

    0
}

/// `void ff_thread_release_ext_buffer(ThreadFrame *f)`
/// (libavcodec/pthread_frame.c).
///
/// `f_f` is C's `f->f` (see [`ThreadFrame`]).
pub fn ff_thread_release_ext_buffer(f: &mut ThreadFrame, f_f: &mut AVFrame) {
    av_refstruct_unref(&mut f.progress);
    f.owner = [None, None];
    // C: if (f->f) av_frame_unref(f->f); — f->f is always non-NULL in Rust.
    av_frame_unref(f_f);
}

/// `void ff_thread_report_progress(ThreadFrame *f, int n, int field)`
/// (libavcodec/pthread_frame.c).
///
/// Later calls with lower values of `n` have no effect.
pub fn ff_thread_report_progress(f: &ThreadFrame, n: i32, field: usize) {
    let Some(progress) = f.progress.as_ref() else {
        return;
    };
    let progress = progress.data();
    if progress.progress[field].load(Ordering::Relaxed) >= n {
        return;
    }
    // C: p = f->owner[field]->internal->thread_ctx; — frame threading is not
    // modelled, so the per-thread mutex/cond live in ThreadFrameProgress.
    let _guard = progress.lock();
    progress.progress[field].store(n, Ordering::Release);
    progress.cond.notify_all();
}

/// `void ff_thread_await_progress(const ThreadFrame *f, int n, int field)`
/// (libavcodec/pthread_frame.c).
pub fn ff_thread_await_progress(f: &ThreadFrame, n: i32, field: usize) {
    let Some(progress) = f.progress.as_ref() else {
        return;
    };
    let progress = progress.data();
    if progress.progress[field].load(Ordering::Acquire) >= n {
        return;
    }
    let mut guard = progress.lock();
    while progress.progress[field].load(Ordering::Relaxed) < n {
        guard = progress
            .cond
            .wait(guard)
            .unwrap_or_else(|e| e.into_inner());
    }
}

// ============================================================================
// H264Picture (libavcodec/h264dec.h)
// ============================================================================

/// `H264Picture` (h264dec.h): one reference-counted picture.
///
/// Table pointers are modelled as the RefStruct entry (`*_base`, an
/// `AVRefStruct<Vec<T>>`) plus an element offset (`*_table`, `Option<usize>`)
/// for the working pointer (e.g. `qscale_table = qscale_table_base +
/// 2*mb_stride + 1`), exactly like [`crate::mpegpicture::MPVPicture`].
/// `None` models a C NULL pointer.
#[derive(Clone)]
pub struct H264Picture {
    /// C `AVFrame *f` (always allocated by the decoder; owned here).
    pub f: AVFrame,
    /// C `ThreadFrame tf` (`tf.f` aliases `f`; see [`ThreadFrame`]).
    pub tf: ThreadFrame,
    /// C `AVFrame *f_grain` (film-grain synthesis output; always allocated).
    pub f_grain: AVFrame,

    /// C `int8_t *qscale_table_base` (RefStruct reference).
    pub qscale_table_base: Option<AVRefStruct<Vec<i8>>>,
    /// C `int8_t *qscale_table` (element offset into `qscale_table_base`).
    pub qscale_table: Option<usize>,

    /// C `int16_t (*motion_val_base[2])[2]` (RefStruct references).
    pub motion_val_base: [Option<AVRefStruct<Vec<[i16; 2]>>>; 2],
    /// C `int16_t (*motion_val[2])[2]` (element offsets).
    pub motion_val: [Option<usize>; 2],

    /// C `uint32_t *mb_type_base` (RefStruct reference).
    pub mb_type_base: Option<AVRefStruct<Vec<u32>>>,
    /// C `uint32_t *mb_type` (element offset).
    pub mb_type: Option<usize>,

    /// C `void *hwaccel_picture_private` (a RefStruct reference). Hardware
    /// acceleration is not modelled, so this is always `None`.
    pub hwaccel_picture_private: Option<AVRefStruct<()>>,

    /// C `int8_t *ref_index[2]` (RefStruct references).
    pub ref_index: [Option<AVRefStruct<Vec<i8>>>; 2],

    /// C `int field_poc[2]` (top/bottom POC).
    pub field_poc: [i32; 2],
    /// C `int poc` (frame POC).
    pub poc: i32,
    /// C `int frame_num` (raw frame_num from the slice header).
    pub frame_num: i32,
    /// C `int mmco_reset` (MMCO_RESET set this 1).
    pub mmco_reset: i32,
    /// C `int pic_id` (short: no-wrap pic_num; long: long_pic_num).
    pub pic_id: i32,
    /// C `int long_ref` (1 = long-term reference, 0 = short-term).
    pub long_ref: i32,
    /// C `int ref_poc[2][2][32]` (POCs of the frames/fields used as reference).
    pub ref_poc: [[[i32; 32]; 2]; 2],
    /// C `int ref_count[2][2]` (number of entries in `ref_poc`).
    pub ref_count: [[i32; 2]; 2],
    /// C `int mbaff` (1 = MBAFF frame, 0 = not MBAFF).
    pub mbaff: i32,
    /// C `int field_picture` (whether the picture was encoded in separate fields).
    pub field_picture: i32,
    /// C `int reference` (with [`DELAYED_PIC_REF`]).
    pub reference: i32,
    /// C `int recovered` (picture at IDR or recovery point + recovery count).
    pub recovered: i32,
    /// C `int invalid_gap`.
    pub invalid_gap: i32,
    /// C `int sei_recovery_frame_cnt`.
    pub sei_recovery_frame_cnt: i32,
    /// C `int needs_fg` (whether the picture needs film grain synthesis).
    pub needs_fg: i32,

    /// C `const PPS *pps` (RefStruct reference). The PPS type is not ported
    /// yet (`h264_ps.rs` is a stub), so the payload is opaque `()`.
    pub pps: Option<AVRefStruct<()>>,

    /// C `int mb_width`.
    pub mb_width: i32,
    /// C `int mb_height`.
    pub mb_height: i32,
    /// C `int mb_stride`.
    pub mb_stride: i32,

    /// C `atomic_int *decode_error_flags` (RefStruct reference; its pointee
    /// is shared between decoding threads).
    pub decode_error_flags: Option<AVRefStruct<AtomicI32>>,
    /// C `int gray`.
    pub gray: i32,
}

impl Default for H264Picture {
    /// C `av_mallocz(sizeof(H264Picture))` + `av_frame_alloc()` for `f` and
    /// `f_grain` (both always succeed in the safe model).
    fn default() -> Self {
        Self {
            f: AVFrame::new(),
            tf: ThreadFrame::default(),
            f_grain: AVFrame::new(),
            qscale_table_base: None,
            qscale_table: None,
            motion_val_base: [None, None],
            motion_val: [None, None],
            mb_type_base: None,
            mb_type: None,
            hwaccel_picture_private: None,
            ref_index: [None, None],
            field_poc: [0, 0],
            poc: 0,
            frame_num: 0,
            mmco_reset: 0,
            pic_id: 0,
            long_ref: 0,
            ref_poc: [[[0; 32]; 2]; 2],
            ref_count: [[0; 2]; 2],
            mbaff: 0,
            field_picture: 0,
            reference: 0,
            recovered: 0,
            invalid_gap: 0,
            sei_recovery_frame_cnt: 0,
            needs_fg: 0,
            pps: None,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            decode_error_flags: None,
            gray: 0,
        }
    }
}

impl H264Picture {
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

    /// C `pic->ref_index[dir][i]` read view.
    #[must_use]
    pub fn ref_index_slice(&self, dir: usize) -> Option<&[i8]> {
        Some(&self.ref_index.get(dir)?.as_ref()?.data()[..])
    }
}

// ============================================================================
// ERPicture (libavcodec/error_resilience.h)
// ============================================================================

/// `ERPicture` (error_resilience.h).
///
/// `f` / `tf` are copies of the source picture's (C pointer copies; see the
/// module docs). `motion_val` / `ref_index` / `mb_type` are element offsets
/// into the owning picture's blocks (C pointers).
#[derive(Clone, Default)]
pub struct ERPicture {
    /// C `AVFrame *f`.
    pub f: Option<AVFrame>,
    /// C `const struct ThreadFrame *tf`.
    pub tf: Option<ThreadFrame>,
    /// C `const struct ThreadProgress *progress` (not modelled).
    pub progress: Option<()>,
    /// C `int16_t (*motion_val[2])[2]` (element offsets).
    pub motion_val: [Option<usize>; 2],
    /// C `int8_t *ref_index[2]` (element offsets).
    pub ref_index: [Option<usize>; 2],
    /// C `uint32_t *mb_type` (element offset).
    pub mb_type: Option<usize>,
    /// C `int field_picture`.
    pub field_picture: i32,
}

// ============================================================================
// H264POCContext (libavcodec/h264_parse.h) / H264SliceContext (h264dec.h)
// ============================================================================

/// `H264POCContext` (h264_parse.h).
#[derive(Clone, Copy, Default)]
pub struct H264POCContext {
    /// C `int poc_lsb`.
    pub poc_lsb: i32,
    /// C `int poc_msb`.
    pub poc_msb: i32,
    /// C `int delta_poc_bottom`.
    pub delta_poc_bottom: i32,
    /// C `int delta_poc[2]`.
    pub delta_poc: [i32; 2],
    /// C `int frame_num`.
    pub frame_num: i32,
    /// C `int prev_poc_msb` (poc_msb of the last reference pic for POC type 0).
    pub prev_poc_msb: i32,
    /// C `int prev_poc_lsb` (poc_lsb of the last reference pic for POC type 0).
    pub prev_poc_lsb: i32,
    /// C `int frame_num_offset` (for POC type 2).
    pub frame_num_offset: i32,
    /// C `int prev_frame_num_offset` (for POC type 2).
    pub prev_frame_num_offset: i32,
    /// C `int prev_frame_num` (frame_num of the last pic for POC type 1/2).
    pub prev_frame_num: i32,
}

/// `H264SliceContext` (h264dec.h).
///
/// Only the fields this module needs: `ff_h264_field_end` does not read the
/// slice context at all (the C parameter is unused), so the type is an
/// opaque placeholder kept for signature fidelity. The full structure will
/// live here when `h264_slice.c` is ported.
#[derive(Default)]
pub struct H264SliceContext;

// ============================================================================
// H264Context (libavcodec/h264dec.h) — picture-management subset
// ============================================================================

/// `int ff_h264_execute_ref_pic_marking(H264Context *h)` (h264_refs.c).
///
/// `h264_refs.c` is not ported yet (`h264_refs.rs` is a stub), so the call
/// is a **hook**: [`H264Context::execute_ref_pic_marking`] holds the
/// function pointer (or `None`, in which case the call is skipped and 0 is
/// returned).
pub type ExecuteRefPicMarkingFn = fn(&mut H264Context) -> i32;

/// `int ff_h274_apply_film_grain(AVFrame *out, const AVFrame *in, const AVFilmGrainParams *params)`
/// (h274.c).
///
/// `h274.c` is not ported yet, so the call is a **hook**:
/// [`H264Context::h274_apply_film_grain`] holds the function pointer (or
/// `None`, in which case `AVERROR_PATCHWELCOME` is returned, exercising the
/// C `err < 0` fallback that copies the decoded picture through the grain
/// buffer).
pub type H274ApplyFilmGrainFn = fn(&mut AVFrame, &AVFrame, &AVFilmGrainParams) -> i32;

/// `H264Context` (h264dec.h) — the picture-management subset.
///
/// Only the fields this module needs are present; the full structure (DSP
/// contexts, parameter sets, SEI, ER, ...) will be assembled here when the
/// remaining `h264_*.c` files are ported.
pub struct H264Context {
    /// C `AVCodecContext *avctx` (owned here; C shares the decoder's).
    pub avctx: AVCodecContext,
    /// C `H264Picture DPB[H264_MAX_PICTURE_COUNT]`.
    pub dpb: [H264Picture; H264_MAX_PICTURE_COUNT],
    /// C `H264Picture *cur_pic_ptr` (index into `dpb`; `None` = NULL).
    pub cur_pic_ptr: Option<usize>,
    /// C `H264Picture cur_pic`.
    pub cur_pic: H264Picture,
    /// C `H264Picture last_pic_for_ec`.
    pub last_pic_for_ec: H264Picture,
    /// C `int droppable`.
    pub droppable: i32,
    /// C `int picture_structure` (`PICT_*`).
    pub picture_structure: i32,
    /// C `int first_field`.
    pub first_field: i32,
    /// C `int current_slice`.
    pub current_slice: i32,
    /// C `int mb_y`.
    pub mb_y: i32,
    /// C `H264POCContext poc`.
    pub poc: H264POCContext,
    /// Hook for `ff_h264_execute_ref_pic_marking` (see [`ExecuteRefPicMarkingFn`]).
    pub execute_ref_pic_marking: Option<ExecuteRefPicMarkingFn>,
    /// Hook for `ff_h274_apply_film_grain` (see [`H274ApplyFilmGrainFn`]).
    pub h274_apply_film_grain: Option<H274ApplyFilmGrainFn>,
}

impl Default for H264Context {
    /// C `av_mallocz(sizeof(H264Context))` (all scalar fields zero, `avctx`
    /// freshly allocated).
    fn default() -> Self {
        Self {
            avctx: avcodec_alloc_context3(None),
            dpb: std::array::from_fn(|_| H264Picture::default()),
            cur_pic_ptr: None,
            cur_pic: H264Picture::default(),
            last_pic_for_ec: H264Picture::default(),
            droppable: 0,
            picture_structure: 0,
            first_field: 0,
            current_slice: 0,
            mb_y: 0,
            poc: H264POCContext::default(),
            execute_ref_pic_marking: None,
            h274_apply_film_grain: None,
        }
    }
}

impl H264Context {
    /// C `avctx->active_thread_type`.
    ///
    /// The crate's `AVCodecContext` has no `active_thread_type` field (frame
    /// threading is not modelled); the `thread_type` AVOption is the closest
    /// analogue (see the module docs).
    fn active_thread_type(&self) -> i64 {
        av_opt_get_int(&self.avctx.opts, "thread_type", 0).unwrap_or(0)
    }

    /// C `ff_h264_execute_ref_pic_marking(h)` (hook, see
    /// [`ExecuteRefPicMarkingFn`]).
    fn call_execute_ref_pic_marking(&mut self) -> i32 {
        match self.execute_ref_pic_marking {
            Some(f) => f(self),
            None => 0,
        }
    }
}

// ============================================================================
// libavcodec/h264_picture.c
// ============================================================================

/// `void ff_h264_unref_picture(H264Picture *pic)`.
pub fn ff_h264_unref_picture(pic: &mut H264Picture) {
    // C: int off = offsetof(H264Picture, f_grain) + sizeof(pic->f_grain);
    // C: if (!pic->f || !pic->f->buf[0]) return;
    if pic.f.buf[0].is_none() {
        return;
    }

    av_refstruct_unref(&mut pic.hwaccel_picture_private);
    ff_thread_release_ext_buffer(&mut pic.tf, &mut pic.f);
    av_frame_unref(&mut pic.f_grain);

    av_refstruct_unref(&mut pic.qscale_table_base);
    av_refstruct_unref(&mut pic.mb_type_base);
    av_refstruct_unref(&mut pic.pps);
    for i in 0..2 {
        av_refstruct_unref(&mut pic.motion_val_base[i]);
        av_refstruct_unref(&mut pic.ref_index[i]);
    }
    av_refstruct_unref(&mut pic.decode_error_flags);

    // memset((uint8_t*)pic + off, 0, sizeof(*pic) - off): every field from
    // qscale_table_base to gray is zeroed. f / tf / f_grain are before the
    // memset region (f and f_grain were unref'd above, tf was cleared by
    // ff_thread_release_ext_buffer).
    pic.qscale_table = None;
    pic.motion_val = [None, None];
    pic.mb_type = None;
    pic.field_poc = [0, 0];
    pic.poc = 0;
    pic.frame_num = 0;
    pic.mmco_reset = 0;
    pic.pic_id = 0;
    pic.long_ref = 0;
    pic.ref_poc = [[[0; 32]; 2]; 2];
    pic.ref_count = [[0; 2]; 2];
    pic.mbaff = 0;
    pic.field_picture = 0;
    pic.reference = 0;
    pic.recovered = 0;
    pic.invalid_gap = 0;
    pic.sei_recovery_frame_cnt = 0;
    pic.needs_fg = 0;
    pic.mb_width = 0;
    pic.mb_height = 0;
    pic.mb_stride = 0;
    pic.gray = 0;
}

/// C `static void h264_copy_picture_params(H264Picture *dst, const H264Picture *src)`.
fn h264_copy_picture_params(dst: &mut H264Picture, src: &H264Picture) {
    av_refstruct_replace(&mut dst.qscale_table_base, src.qscale_table_base.as_ref());
    av_refstruct_replace(&mut dst.mb_type_base, src.mb_type_base.as_ref());
    av_refstruct_replace(&mut dst.pps, src.pps.as_ref());

    for i in 0..2 {
        av_refstruct_replace(&mut dst.motion_val_base[i], src.motion_val_base[i].as_ref());
        av_refstruct_replace(&mut dst.ref_index[i], src.ref_index[i].as_ref());
    }

    av_refstruct_replace(&mut dst.decode_error_flags, src.decode_error_flags.as_ref());

    dst.qscale_table = src.qscale_table;
    dst.mb_type = src.mb_type;

    for i in 0..2 {
        dst.motion_val[i] = src.motion_val[i];
    }

    for i in 0..2 {
        dst.field_poc[i] = src.field_poc[i];
    }

    // memcpy(dst->ref_poc, src->ref_poc, sizeof(src->ref_poc));
    dst.ref_poc = src.ref_poc;
    // memcpy(dst->ref_count, src->ref_count, sizeof(src->ref_count));
    dst.ref_count = src.ref_count;

    dst.poc = src.poc;
    dst.frame_num = src.frame_num;
    dst.mmco_reset = src.mmco_reset;
    dst.long_ref = src.long_ref;
    dst.mbaff = src.mbaff;
    dst.field_picture = src.field_picture;
    dst.reference = src.reference;
    dst.recovered = src.recovered;
    dst.gray = src.gray;
    dst.invalid_gap = src.invalid_gap;
    dst.sei_recovery_frame_cnt = src.sei_recovery_frame_cnt;
    dst.mb_width = src.mb_width;
    dst.mb_height = src.mb_height;
    dst.mb_stride = src.mb_stride;
    dst.needs_fg = src.needs_fg;
}

/// `int ff_h264_ref_picture(H264Picture *dst, const H264Picture *src)`.
pub fn ff_h264_ref_picture(dst: &mut H264Picture, src: &H264Picture) -> i32 {
    // av_assert0(!dst->f->buf[0]);
    assert!(
        dst.f.buf[0].is_none(),
        "ff_h264_ref_picture: dst->f->buf[0] must be NULL"
    );
    // av_assert0(src->f->buf[0]);
    assert!(
        src.f.buf[0].is_some(),
        "ff_h264_ref_picture: src->f->buf[0] must be non-NULL"
    );
    // av_assert0(src->tf.f == src->f); — trivially true: ThreadFrame does not
    // store the frame (see ThreadFrame).

    // dst->tf.f = dst->f; — not modelled (see ThreadFrame).
    let ret = ff_thread_ref_frame(&mut dst.tf, &mut dst.f, &src.tf, &src.f);
    if ret < 0 {
        // goto fail
        ff_h264_unref_picture(dst);
        return ret;
    }
    av_refstruct_replace(
        &mut dst.hwaccel_picture_private,
        src.hwaccel_picture_private.as_ref(),
    );

    if src.needs_fg != 0 {
        let ret = av_frame_ref(&mut dst.f_grain, &src.f_grain);
        if ret < 0 {
            // goto fail
            ff_h264_unref_picture(dst);
            return ret;
        }
    }

    h264_copy_picture_params(dst, src);

    0
}

/// `int ff_h264_replace_picture(H264Picture *dst, const H264Picture *src)`.
pub fn ff_h264_replace_picture(dst: &mut H264Picture, src: &H264Picture) -> i32 {
    // C: if (!src->f || !src->f->buf[0]) { ff_h264_unref_picture(dst); return 0; }
    if src.f.buf[0].is_none() {
        ff_h264_unref_picture(dst);
        return 0;
    }

    // av_assert0(src->tf.f == src->f); — trivially true (see ThreadFrame).

    // dst->tf.f = dst->f; — not modelled (see ThreadFrame).
    av_refstruct_replace(
        &mut dst.hwaccel_picture_private,
        src.hwaccel_picture_private.as_ref(),
    );
    let ret = ff_thread_replace_frame(&mut dst.tf, &mut dst.f, &src.tf, &src.f);
    if ret < 0 {
        // goto fail
        av_refstruct_unref(&mut dst.hwaccel_picture_private);
        ff_h264_unref_picture(dst);
        return ret;
    }

    if src.needs_fg != 0 {
        av_frame_unref(&mut dst.f_grain);
        let ret = av_frame_ref(&mut dst.f_grain, &src.f_grain);
        if ret < 0 {
            // goto fail
            av_refstruct_unref(&mut dst.hwaccel_picture_private);
            ff_h264_unref_picture(dst);
            return ret;
        }
    }

    h264_copy_picture_params(dst, src);

    0
}

/// `void ff_h264_set_erpic(ERPicture *dst, const H264Picture *src)`.
///
/// `src == None` models a C NULL pointer (the destination is still zeroed,
/// exactly like C's `memset(dst, 0, sizeof(*dst))` before the NULL check).
pub fn ff_h264_set_erpic(dst: &mut ERPicture, src: Option<&H264Picture>) {
    // #if CONFIG_ERROR_RESILIENCE
    *dst = ERPicture::default();

    let Some(src) = src else {
        return;
    };

    dst.f = Some(src.f.clone());
    dst.tf = Some(src.tf.clone());

    for i in 0..2 {
        dst.motion_val[i] = src.motion_val[i];
        dst.ref_index[i] = src.ref_index[i].as_ref().map(|_| 0);
    }

    dst.mb_type = src.mb_type;
    dst.field_picture = src.field_picture;
    // #endif /* CONFIG_ERROR_RESILIENCE */
}

/// `emms_c()` (libavutil/emms.h).
///
/// On x86 this executes the `emms` instruction to empty the MMX state after
/// MMX DSP code. The Rust port uses no MMX state (and the crate forbids
/// `unsafe`/inline asm), so it is a no-op.
fn emms_c() {}

/// `int ff_h264_field_end(H264Context *h, H264SliceContext *sl, int in_setup)`.
///
/// `sl` is unused by the C function (kept for signature fidelity).
pub fn ff_h264_field_end(h: &mut H264Context, _sl: &H264SliceContext, in_setup: i32) -> i32 {
    h.mb_y = 0;

    // C: AVCodecContext *const avctx = h->avctx;
    // C: if (in_setup || !(avctx->active_thread_type & FF_THREAD_FRAME)) {
    let active_thread_type = h.active_thread_type();
    let mut err = 0;
    if in_setup != 0 || (active_thread_type & FF_THREAD_FRAME) == 0 {
        if h.droppable == 0 {
            err = h.call_execute_ref_pic_marking();
            h.poc.prev_poc_msb = h.poc.poc_msb;
            h.poc.prev_poc_lsb = h.poc.poc_lsb;
        }
        h.poc.prev_frame_num_offset = h.poc.frame_num_offset;
        h.poc.prev_frame_num = h.poc.frame_num;
    }

    // C: if (avctx->hwaccel) { err = FF_HW_SIMPLE_CALL(avctx, end_frame); ... }
    // avctx->hwaccel is not modelled (AVCodecContext has no hwaccel field),
    // so the hardware-accelerator branch is unreachable and omitted.

    let cur_idx = h.cur_pic_ptr;
    let H264Context {
        avctx,
        dpb,
        droppable,
        picture_structure,
        first_field,
        current_slice,
        h274_apply_film_grain,
        ..
    } = h;

    // C: else if (!in_setup && cur->needs_fg && (!FIELD_PICTURE(h) || !h->first_field))
    if in_setup == 0 {
        // C dereferences cur unconditionally here (NULL would be UB).
        let idx = cur_idx.expect("h->cur_pic_ptr must be non-NULL (C dereferences it)");
        let cur = &mut dpb[idx];
        // C: (!FIELD_PICTURE(h) || !h->first_field) where
        // FIELD_PICTURE(h) = (h->picture_structure != PICT_FRAME).
        if cur.needs_fg != 0 && (*picture_structure == PICT_FRAME || *first_field == 0) {
            let sd = av_frame_get_side_data(&cur.f, frame_side_data::FILM_GRAIN_PARAMS);

            err = AVERROR_INVALIDDATA;
            if let Some(sd) = sd {
                // C casts sd->data to AVFilmGrainParams* without a size check;
                // the decoder always allocates exactly AVFilmGrainParams::SIZE.
                let params = AVFilmGrainParams::from_bytes(sd.data())
                    .expect("film grain side data is AVFilmGrainParams::SIZE bytes");
                err = match h274_apply_film_grain {
                    Some(f) => f(&mut cur.f_grain, &cur.f, &params),
                    None => AVERROR_PATCHWELCOME,
                };
            }
            if err < 0 {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_WARNING,
                    &format!(
                        "Failed synthesizing film grain, ignoring: {}\n",
                        av_err2str(err)
                    ),
                );
                // other threads may already hold a reference with needs_fg set,
                // so output the decoded picture through the grain buffer
                err = av_frame_copy(&mut cur.f_grain, &cur.f);
            }
        }
    }

    // C: if (!in_setup && !h->droppable)
    //        ff_thread_report_progress(&cur->tf, INT_MAX,
    //                                h->picture_structure == PICT_BOTTOM_FIELD);
    if in_setup == 0 && *droppable == 0 {
        let idx = cur_idx.expect("h->cur_pic_ptr must be non-NULL (C dereferences it)");
        ff_thread_report_progress(
            &dpb[idx].tf,
            i32::MAX,
            usize::from(*picture_structure == PICT_BOTTOM_FIELD),
        );
    }

    emms_c();

    *current_slice = 0;

    err
}

// ============================================================================
// Unit tests (scalar reference checks; the full C-oracle comparison lives in
// tests/oracle_video_h264_picture.rs)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::frame::{av_frame_get_buffer, av_frame_new_side_data};
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    use rustmpeg_util::refstruct::{av_refstruct_allocz, av_refstruct_exclusive};

    /// A picture with a real 16x16 YUV420P frame buffer.
    fn picture_with_frame() -> H264Picture {
        let mut pic = H264Picture::default();
        pic.f.format = AV_PIX_FMT_YUV420P;
        pic.f.width = 16;
        pic.f.height = 16;
        assert_eq!(av_frame_get_buffer(&mut pic.f, 0), 0);
        pic
    }

    fn buf_refcount(f: &AVFrame) -> usize {
        f.buf[0].as_ref().map_or(0, |b| b.ref_count())
    }

    /// Visible-pixel bytes of plane 0 (16x16, linesize-separated) — the region
    /// `av_frame_copy()` actually copies (padding is left untouched).
    fn visible_plane0(f: &AVFrame) -> Vec<u8> {
        let ls = f.linesize[0] as usize;
        let plane = f.plane(0);
        let mut out = Vec::with_capacity(16 * 16);
        for y in 0..16 {
            out.extend_from_slice(&plane[y * ls..y * ls + 16]);
        }
        out
    }

    #[test]
    fn unref_early_return_leaves_everything_untouched() {
        let mut pic = H264Picture::default();
        // f->buf[0] == NULL: C returns immediately.
        let qs = av_refstruct_allocz::<Vec<i8>>().expect("qs");
        pic.qscale_table_base = Some(qs.clone());
        pic.poc = 42;
        pic.needs_fg = 1;
        pic.f_grain.format = AV_PIX_FMT_YUV420P;
        pic.f_grain.width = 16;
        pic.f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut pic.f_grain, 0), 0);

        ff_h264_unref_picture(&mut pic);

        assert!(pic.qscale_table_base.is_some());
        // The local handle + the picture's handle: still 2 references.
        assert!(!av_refstruct_exclusive(&qs));
        assert_eq!(pic.poc, 42);
        assert_eq!(pic.needs_fg, 1);
        assert!(pic.f_grain.buf[0].is_some());
    }

    #[test]
    fn unref_releases_everything_and_zeroes_tail() {
        let mut pic = picture_with_frame();
        // Attach one of every RefStruct table + a film-grain frame.
        let qs = av_refstruct_allocz::<Vec<i8>>().expect("qs");
        let mt = av_refstruct_allocz::<Vec<u32>>().expect("mt");
        let mv0 = av_refstruct_allocz::<Vec<[i16; 2]>>().expect("mv0");
        let mv1 = av_refstruct_allocz::<Vec<[i16; 2]>>().expect("mv1");
        let ri0 = av_refstruct_allocz::<Vec<i8>>().expect("ri0");
        let ri1 = av_refstruct_allocz::<Vec<i8>>().expect("ri1");
        let pps = av_refstruct_allocz::<()>().expect("pps");
        let def = av_refstruct_allocz::<AtomicI32>().expect("def");
        let hw = av_refstruct_allocz::<()>().expect("hw");
        let prog = av_refstruct_allocz::<ThreadFrameProgress>().expect("prog");
        pic.qscale_table_base = Some(qs.clone());
        pic.qscale_table = Some(3);
        pic.mb_type_base = Some(mt.clone());
        pic.mb_type = Some(4);
        pic.motion_val_base = [Some(mv0.clone()), Some(mv1.clone())];
        pic.motion_val = [Some(5), Some(6)];
        pic.ref_index = [Some(ri0.clone()), Some(ri1.clone())];
        pic.pps = Some(pps.clone());
        pic.decode_error_flags = Some(def.clone());
        pic.hwaccel_picture_private = Some(hw.clone());
        pic.tf.progress = Some(prog.clone());
        pic.tf.owner = [None, None];
        pic.f_grain.format = AV_PIX_FMT_YUV420P;
        pic.f_grain.width = 16;
        pic.f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut pic.f_grain, 0), 0);
        // Keep a reference to every allocation so we can observe the drop.
        let f_buf = pic.f.buf[0].clone().expect("f buf");
        let fg_buf = pic.f_grain.buf[0].clone().expect("f_grain buf");

        ff_h264_unref_picture(&mut pic);

        // Frame buffers unref'd (our copy is the only one left).
        assert_eq!(f_buf.ref_count(), 1);
        assert_eq!(fg_buf.ref_count(), 1);
        assert!(pic.f.buf[0].is_none());
        assert!(pic.f_grain.buf[0].is_none());
        assert_eq!(pic.f.width, 0);
        assert_eq!(pic.f_grain.width, 0);
        // ThreadFrame cleared.
        assert!(pic.tf.progress.is_none());
        assert!(pic.tf.owner.iter().all(Option::is_none));
        // All RefStruct tables dropped (our copies are exclusive again).
        for e in [
            av_refstruct_exclusive(&qs),
            av_refstruct_exclusive(&mt),
            av_refstruct_exclusive(&mv0),
            av_refstruct_exclusive(&mv1),
            av_refstruct_exclusive(&ri0),
            av_refstruct_exclusive(&ri1),
            av_refstruct_exclusive(&pps),
            av_refstruct_exclusive(&def),
            av_refstruct_exclusive(&hw),
            av_refstruct_exclusive(&prog),
        ] {
            assert!(e);
        }
        // Tail zeroed.
        assert!(pic.qscale_table_base.is_none());
        assert!(pic.mb_type_base.is_none());
        assert!(pic.pps.is_none());
        assert!(pic.decode_error_flags.is_none());
        assert!(pic.hwaccel_picture_private.is_none());
        assert!(pic.qscale_table.is_none());
        assert!(pic.mb_type.is_none());
        assert_eq!(pic.motion_val, [None, None]);
        assert_eq!(pic.field_poc, [0, 0]);
        assert_eq!(pic.poc, 0);
        assert_eq!(pic.frame_num, 0);
        assert_eq!(pic.mmco_reset, 0);
        assert_eq!(pic.pic_id, 0);
        assert_eq!(pic.long_ref, 0);
        assert_eq!(pic.ref_poc, [[[0; 32]; 2]; 2]);
        assert_eq!(pic.ref_count, [[0; 2]; 2]);
        assert_eq!(pic.mbaff, 0);
        assert_eq!(pic.field_picture, 0);
        assert_eq!(pic.reference, 0);
        assert_eq!(pic.recovered, 0);
        assert_eq!(pic.invalid_gap, 0);
        assert_eq!(pic.sei_recovery_frame_cnt, 0);
        assert_eq!(pic.needs_fg, 0);
        assert_eq!(pic.mb_width, 0);
        assert_eq!(pic.mb_height, 0);
        assert_eq!(pic.mb_stride, 0);
        assert_eq!(pic.gray, 0);
    }

    #[test]
    fn ref_picture_copies_params_and_shares_buffers() {
        let mut src = picture_with_frame();
        src.poc = 7;
        src.frame_num = 9;
        src.mmco_reset = 1;
        src.pic_id = 11;
        src.long_ref = 1;
        src.field_poc = [3, 4];
        src.ref_poc = [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]; 2]; 2];
        src.ref_count = [[1, 2], [3, 4]];
        src.mbaff = 1;
        src.field_picture = 1;
        src.reference = DELAYED_PIC_REF;
        src.recovered = 1;
        src.gray = 0;
        src.invalid_gap = 1;
        src.sei_recovery_frame_cnt = 5;
        src.needs_fg = 0;
        src.mb_width = 2;
        src.mb_height = 2;
        src.mb_stride = 3;
        let qs = av_refstruct_allocz::<Vec<i8>>().expect("qs");
        let mt = av_refstruct_allocz::<Vec<u32>>().expect("mt");
        let mv0 = av_refstruct_allocz::<Vec<[i16; 2]>>().expect("mv0");
        let mv1 = av_refstruct_allocz::<Vec<[i16; 2]>>().expect("mv1");
        let ri0 = av_refstruct_allocz::<Vec<i8>>().expect("ri0");
        let ri1 = av_refstruct_allocz::<Vec<i8>>().expect("ri1");
        let pps = av_refstruct_allocz::<()>().expect("pps");
        let def = av_refstruct_allocz::<AtomicI32>().expect("def");
        src.qscale_table_base = Some(qs.clone());
        src.qscale_table = Some(3);
        src.mb_type_base = Some(mt.clone());
        src.mb_type = Some(4);
        src.motion_val_base = [Some(mv0.clone()), Some(mv1.clone())];
        src.motion_val = [Some(5), Some(6)];
        src.ref_index = [Some(ri0.clone()), Some(ri1.clone())];
        src.pps = Some(pps.clone());
        src.decode_error_flags = Some(def.clone());

        let mut dst = H264Picture::default();
        assert_eq!(ff_h264_ref_picture(&mut dst, &src), 0);

        // Buffers shared (refcount 2), same allocation.
        assert_eq!(buf_refcount(&dst.f), 2);
        assert_eq!(buf_refcount(&src.f), 2);
        assert!(std::ptr::eq(
            dst.f.buf[0].as_ref().unwrap().as_slice().as_ptr(),
            src.f.buf[0].as_ref().unwrap().as_slice().as_ptr()
        ));
        // Table pointers shared.
        assert!(std::ptr::eq(
            dst.qscale_table_base.as_ref().unwrap().data().as_ptr(),
            src.qscale_table_base.as_ref().unwrap().data().as_ptr()
        ));
        assert!(std::ptr::eq(
            dst.motion_val_base[0].as_ref().unwrap().data().as_ptr(),
            src.motion_val_base[0].as_ref().unwrap().data().as_ptr()
        ));
        assert!(std::ptr::eq(
            dst.ref_index[1].as_ref().unwrap().data().as_ptr(),
            src.ref_index[1].as_ref().unwrap().data().as_ptr()
        ));
        // Offsets + scalars copied.
        assert_eq!(dst.qscale_table, Some(3));
        assert_eq!(dst.mb_type, Some(4));
        assert_eq!(dst.motion_val, [Some(5), Some(6)]);
        assert_eq!(dst.field_poc, [3, 4]);
        assert_eq!(dst.poc, 7);
        assert_eq!(dst.frame_num, 9);
        assert_eq!(dst.mmco_reset, 1);
        // C quirk: h264_copy_picture_params() does NOT copy pic_id.
        assert_eq!(dst.pic_id, 0);
        assert_eq!(dst.long_ref, 1);
        assert_eq!(dst.ref_poc, src.ref_poc);
        assert_eq!(dst.ref_count, [[1, 2], [3, 4]]);
        assert_eq!(dst.mbaff, 1);
        assert_eq!(dst.field_picture, 1);
        assert_eq!(dst.reference, DELAYED_PIC_REF);
        assert_eq!(dst.recovered, 1);
        assert_eq!(dst.gray, 0);
        assert_eq!(dst.invalid_gap, 1);
        assert_eq!(dst.sei_recovery_frame_cnt, 5);
        assert_eq!(dst.needs_fg, 0);
        assert_eq!(dst.mb_width, 2);
        assert_eq!(dst.mb_height, 2);
        assert_eq!(dst.mb_stride, 3);
        // needs_fg == 0: f_grain untouched.
        assert!(dst.f_grain.buf[0].is_none());
        // src is untouched.
        assert_eq!(buf_refcount(&src.f), 2);
    }

    #[test]
    fn ref_picture_needs_fg_refs_grain_frame() {
        let mut src = picture_with_frame();
        src.needs_fg = 1;
        src.f_grain.format = AV_PIX_FMT_YUV420P;
        src.f_grain.width = 16;
        src.f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut src.f_grain, 0), 0);
        let fg_ptr = src.f_grain.buf[0].as_ref().unwrap().as_slice().as_ptr();

        let mut dst = H264Picture::default();
        assert_eq!(ff_h264_ref_picture(&mut dst, &src), 0);
        assert_eq!(buf_refcount(&dst.f_grain), 2);
        assert_eq!(
            dst.f_grain.buf[0].as_ref().unwrap().as_slice().as_ptr(),
            fg_ptr
        );
    }

    #[test]
    fn ref_picture_grain_failure_unrefs_dst() {
        let mut src = picture_with_frame();
        src.needs_fg = 1;
        // f_grain with no buffer and an invalid format: av_frame_ref() allocates
        // (src.buf[0] == NULL) and fails on the format.
        src.f_grain.format = -1;

        let mut dst = H264Picture::default();
        let ret = ff_h264_ref_picture(&mut dst, &src);
        assert_eq!(ret, rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        // goto fail -> ff_h264_unref_picture(dst): dst.f was ref'd then unref'd.
        assert!(dst.f.buf[0].is_none());
        assert!(dst.f_grain.buf[0].is_none());
    }

    #[test]
    #[should_panic(expected = "dst->f->buf[0] must be NULL")]
    fn ref_picture_asserts_dst_empty() {
        let src = picture_with_frame();
        let mut dst = picture_with_frame();
        let _ = ff_h264_ref_picture(&mut dst, &src);
    }

    #[test]
    #[should_panic(expected = "src->f->buf[0] must be non-NULL")]
    fn ref_picture_asserts_src_nonempty() {
        let src = H264Picture::default();
        let mut dst = H264Picture::default();
        let _ = ff_h264_ref_picture(&mut dst, &src);
    }

    #[test]
    fn replace_picture_empty_src_unrefs_dst() {
        let src = H264Picture::default();
        let mut dst = picture_with_frame();
        let qs = av_refstruct_allocz::<Vec<i8>>().expect("qs");
        dst.qscale_table_base = Some(qs.clone());
        dst.poc = 5;

        assert_eq!(ff_h264_replace_picture(&mut dst, &src), 0);
        assert!(dst.f.buf[0].is_none());
        assert!(dst.qscale_table_base.is_none());
        assert_eq!(dst.poc, 0);
    }

    #[test]
    fn replace_picture_shares_buffers_and_copies_params() {
        let mut src = picture_with_frame();
        src.poc = 13;
        src.needs_fg = 1;
        src.f_grain.format = AV_PIX_FMT_YUV420P;
        src.f_grain.width = 16;
        src.f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut src.f_grain, 0), 0);

        let mut dst = picture_with_frame();
        dst.poc = 99;
        // dst.f_grain already has a buffer: replace must unref it.
        dst.f_grain.format = AV_PIX_FMT_YUV420P;
        dst.f_grain.width = 16;
        dst.f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut dst.f_grain, 0), 0);
        let old_fg = dst.f_grain.buf[0].clone().expect("old fg");

        assert_eq!(ff_h264_replace_picture(&mut dst, &src), 0);
        assert_eq!(buf_refcount(&dst.f), 2);
        assert_eq!(buf_refcount(&dst.f_grain), 2);
        assert_eq!(old_fg.ref_count(), 1);
        assert_eq!(dst.poc, 13);
    }

    #[test]
    fn replace_picture_needs_fg_zero_keeps_dst_grain() {
        let mut src = picture_with_frame();
        src.needs_fg = 0;
        let mut dst = picture_with_frame();
        dst.f_grain.format = AV_PIX_FMT_YUV420P;
        dst.f_grain.width = 16;
        dst.f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut dst.f_grain, 0), 0);
        let fg = dst.f_grain.buf[0].clone().expect("fg");

        assert_eq!(ff_h264_replace_picture(&mut dst, &src), 0);
        assert_eq!(fg.ref_count(), 2);
        assert!(dst.f_grain.buf[0].is_some());
    }

    #[test]
    fn replace_picture_grain_failure_unrefs_dst() {
        let mut src = picture_with_frame();
        src.needs_fg = 1;
        src.f_grain.format = -1;
        let mut dst = picture_with_frame();

        let ret = ff_h264_replace_picture(&mut dst, &src);
        assert_eq!(ret, rustmpeg_util::error::averror(22));
        assert!(dst.f.buf[0].is_none());
        assert!(dst.f_grain.buf[0].is_none());
    }

    #[test]
    fn set_erpic_null_and_nonnull() {
        let mut dst = ERPicture {
            f: Some(AVFrame::new()),
            tf: Some(ThreadFrame::default()),
            progress: Some(()),
            motion_val: [Some(1), Some(2)],
            ref_index: [Some(3), Some(4)],
            mb_type: Some(5),
            field_picture: 1,
        };
        // NULL src: zeroed.
        ff_h264_set_erpic(&mut dst, None);
        assert!(dst.f.is_none());
        assert!(dst.tf.is_none());
        assert!(dst.progress.is_none());
        assert_eq!(dst.motion_val, [None, None]);
        assert_eq!(dst.ref_index, [None, None]);
        assert!(dst.mb_type.is_none());
        assert_eq!(dst.field_picture, 0);

        // Non-NULL src: copied.
        let mut src = picture_with_frame();
        src.motion_val = [Some(10), Some(11)];
        src.ref_index = [
            Some(av_refstruct_allocz::<Vec<i8>>().expect("ri0")),
            Some(av_refstruct_allocz::<Vec<i8>>().expect("ri1")),
        ];
        src.mb_type = Some(12);
        src.field_picture = 1;
        ff_h264_set_erpic(&mut dst, Some(&src));
        assert!(dst.f.is_some());
        assert!(!dst.f.as_ref().unwrap().plane(0).is_empty());
        assert!(dst.tf.is_some());
        assert_eq!(dst.motion_val, [Some(10), Some(11)]);
        assert_eq!(dst.ref_index, [Some(0), Some(0)]);
        assert_eq!(dst.mb_type, Some(12));
        assert_eq!(dst.field_picture, 1);
    }

    // ---- ff_h264_field_end ----

    static MARK_CALLS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    static MARK_RET: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    static FG_CALLS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    static FG_RET: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

    /// Serializes the tests that share the hook counters (C `static` state).
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mark_hook(h: &mut H264Context) -> i32 {
        MARK_CALLS.fetch_add(1, Ordering::Relaxed);
        // Touch the context to prove the hook receives it.
        h.mb_y = 77;
        MARK_RET.load(Ordering::Relaxed)
    }

    fn fg_hook(_out: &mut AVFrame, _inp: &AVFrame, _params: &AVFilmGrainParams) -> i32 {
        FG_CALLS.fetch_add(1, Ordering::Relaxed);
        FG_RET.load(Ordering::Relaxed)
    }

    fn ctx() -> (H264Context, std::sync::MutexGuard<'static, ()>) {
        let _guard = test_lock();
        // Reset the shared hook state (the lock above serializes the tests).
        MARK_CALLS.store(0, Ordering::Relaxed);
        MARK_RET.store(0, Ordering::Relaxed);
        FG_CALLS.store(0, Ordering::Relaxed);
        FG_RET.store(0, Ordering::Relaxed);
        let mut h = H264Context::default();
        // active_thread_type = 0 (no frame threading) so the marking branch runs.
        let _ = rustmpeg_util::opt::av_opt_set_int(&mut h.avctx.opts, "thread_type", 0, 0);
        h.execute_ref_pic_marking = Some(mark_hook);
        h.h274_apply_film_grain = Some(fg_hook);
        (h, _guard)
    }

    fn setup_cur(h: &mut H264Context) -> usize {
        let idx = 0usize;
        h.cur_pic_ptr = Some(idx);
        h.dpb[idx].f.format = AV_PIX_FMT_YUV420P;
        h.dpb[idx].f.width = 16;
        h.dpb[idx].f.height = 16;
        assert_eq!(av_frame_get_buffer(&mut h.dpb[idx].f, 0), 0);
        h.dpb[idx].f_grain.format = AV_PIX_FMT_YUV420P;
        h.dpb[idx].f_grain.width = 16;
        h.dpb[idx].f_grain.height = 16;
        assert_eq!(av_frame_get_buffer(&mut h.dpb[idx].f_grain, 0), 0);
        idx
    }

    #[test]
    fn field_end_in_setup_marks_and_updates_poc() {
        let (mut h, _guard) = ctx();
        MARK_CALLS.store(0, Ordering::Relaxed);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.poc.poc_msb = 100;
        h.poc.poc_lsb = 200;
        h.poc.frame_num_offset = 300;
        h.poc.frame_num = 400;
        h.current_slice = 3;
        h.mb_y = 5;
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 1);
        assert_eq!(ret, 0);
        assert_eq!(MARK_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(h.mb_y, 77); // set by the hook
        assert_eq!(h.poc.prev_poc_msb, 100);
        assert_eq!(h.poc.prev_poc_lsb, 200);
        assert_eq!(h.poc.prev_frame_num_offset, 300);
        assert_eq!(h.poc.prev_frame_num, 400);
        assert_eq!(h.current_slice, 0);
        // in_setup: no progress report.
        assert_eq!(
            h.dpb[idx]
                .tf
                .progress
                .as_ref()
                .unwrap()
                .data()
                .progress[0]
                .load(Ordering::Relaxed),
            -1
        );
    }

    #[test]
    fn field_end_frame_threading_skips_marking() {
        let (mut h, _guard) = ctx();
        MARK_CALLS.store(0, Ordering::Relaxed);
        // active_thread_type = FF_THREAD_FRAME: marking skipped when !in_setup.
        let _ = rustmpeg_util::opt::av_opt_set_int(
            &mut h.avctx.opts,
            "thread_type",
            FF_THREAD_FRAME,
            0,
        );
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.poc.poc_msb = 1;
        h.poc.poc_lsb = 2;
        h.poc.frame_num = 3;
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), 0);
        assert_eq!(MARK_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(h.poc.prev_poc_msb, 0);
        assert_eq!(h.poc.prev_poc_lsb, 0);
        assert_eq!(h.poc.prev_frame_num, 0);
        // report_progress(INT_MAX, field 0)
        assert_eq!(
            h.dpb[idx]
                .tf
                .progress
                .as_ref()
                .unwrap()
                .data()
                .progress[0]
                .load(Ordering::Relaxed),
            i32::MAX
        );
    }

    #[test]
    fn field_end_droppable_skips_marking_but_updates_frame_num() {
        let (mut h, _guard) = ctx();
        MARK_CALLS.store(0, Ordering::Relaxed);
        let idx = setup_cur(&mut h);
        h.droppable = 1;
        h.poc.frame_num = 42;
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), 0);
        assert_eq!(MARK_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(h.poc.prev_frame_num, 42);
        assert_eq!(h.poc.prev_frame_num_offset, 0);
        // droppable: no progress report.
        assert_eq!(
            h.dpb[idx]
                .tf
                .progress
                .as_ref()
                .unwrap()
                .data()
                .progress[0]
                .load(Ordering::Relaxed),
            -1
        );
    }

    #[test]
    fn field_end_film_grain_success() {
        let (mut h, _guard) = ctx();
        MARK_CALLS.store(0, Ordering::Relaxed);
        FG_CALLS.store(0, Ordering::Relaxed);
        FG_RET.store(0, Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[idx].needs_fg = 1;
        // Film grain side data.
        let sd = av_frame_new_side_data(
            &mut h.dpb[idx].f,
            frame_side_data::FILM_GRAIN_PARAMS,
            AVFilmGrainParams::SIZE,
        )
        .expect("side data");
        let params = AVFilmGrainParams {
            type_: 2,
            seed: 1234,
            width: 16,
            height: 16,
            ..AVFilmGrainParams::default()
        };
        params.write_to(sd.buf.make_mut());
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        assert_eq!(ret, 0);
        assert_eq!(FG_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(MARK_CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn field_end_film_grain_hook_error_falls_back_to_copy() {
        let (mut h, _guard) = ctx();
        FG_CALLS.store(0, Ordering::Relaxed);
        FG_RET.store(-5, Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[idx].needs_fg = 1;
        // Fill the source frame with a pattern so the copy is observable.
        for (i, b) in h.dpb[idx].f.plane_mut(0).iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let sd = av_frame_new_side_data(
            &mut h.dpb[idx].f,
            frame_side_data::FILM_GRAIN_PARAMS,
            AVFilmGrainParams::SIZE,
        )
        .expect("side data");
        AVFilmGrainParams::default().write_to(sd.buf.make_mut());
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        // The hook returned -5, so err = av_frame_copy(...) = 0.
        assert_eq!(ret, 0);
        assert_eq!(FG_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(
            visible_plane0(&h.dpb[idx].f_grain),
            visible_plane0(&h.dpb[idx].f)
        );
    }

    #[test]
    fn field_end_film_grain_no_side_data_falls_back() {
        let (mut h, _guard) = ctx();
        FG_CALLS.store(0, Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[idx].needs_fg = 1;
        // No side data: err = AVERROR_INVALIDDATA, then av_frame_copy.
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        assert_eq!(ret, 0);
        assert_eq!(FG_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(
            visible_plane0(&h.dpb[idx].f_grain),
            visible_plane0(&h.dpb[idx].f)
        );
    }

    #[test]
    fn field_end_film_grain_hook_none_patchwelcome_falls_back() {
        let (mut h, _guard) = ctx();
        h.h274_apply_film_grain = None;
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[idx].needs_fg = 1;
        let sd = av_frame_new_side_data(
            &mut h.dpb[idx].f,
            frame_side_data::FILM_GRAIN_PARAMS,
            AVFilmGrainParams::SIZE,
        )
        .expect("side data");
        AVFilmGrainParams::default().write_to(sd.buf.make_mut());
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        let ret = ff_h264_field_end(&mut h, &H264SliceContext, 0);
        assert_eq!(ret, 0);
        assert_eq!(
            visible_plane0(&h.dpb[idx].f_grain),
            visible_plane0(&h.dpb[idx].f)
        );
    }

    #[test]
    fn field_end_frame_picture_runs_grain() {
        // C: (!FIELD_PICTURE(h) || !h->first_field) — a frame picture always
        // synthesizes grain (FIELD_PICTURE is false for PICT_FRAME).
        let (mut h, _guard) = ctx();
        FG_CALLS.store(0, Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_FRAME;
        h.first_field = 1;
        h.dpb[idx].needs_fg = 1;
        let sd = av_frame_new_side_data(
            &mut h.dpb[idx].f,
            frame_side_data::FILM_GRAIN_PARAMS,
            AVFilmGrainParams::SIZE,
        )
        .expect("side data");
        AVFilmGrainParams::default().write_to(sd.buf.make_mut());
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), 0);
        assert_eq!(FG_CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn field_end_field_picture_first_field_skips_grain() {
        // A field picture only synthesizes grain on the second field
        // (!h->first_field).
        let (mut h, _guard) = ctx();
        FG_CALLS.store(0, Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_TOP_FIELD;
        h.first_field = 1;
        h.dpb[idx].needs_fg = 1;
        let sd = av_frame_new_side_data(
            &mut h.dpb[idx].f,
            frame_side_data::FILM_GRAIN_PARAMS,
            AVFilmGrainParams::SIZE,
        )
        .expect("side data");
        AVFilmGrainParams::default().write_to(sd.buf.make_mut());
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), 0);
        assert_eq!(FG_CALLS.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn field_end_field_picture_second_field_runs_grain() {
        let (mut h, _guard) = ctx();
        FG_CALLS.store(0, Ordering::Relaxed);
        h.h274_apply_film_grain = Some(fg_hook);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_BOTTOM_FIELD;
        h.first_field = 0;
        h.dpb[idx].needs_fg = 1;
        let sd = av_frame_new_side_data(
            &mut h.dpb[idx].f,
            frame_side_data::FILM_GRAIN_PARAMS,
            AVFilmGrainParams::SIZE,
        )
        .expect("side data");
        AVFilmGrainParams::default().write_to(sd.buf.make_mut());
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), 0);
        assert_eq!(FG_CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn field_end_report_progress_bottom_field() {
        let (mut h, _guard) = ctx();
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.picture_structure = PICT_BOTTOM_FIELD;
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), 0);
        let p = h.dpb[idx].tf.progress.as_ref().unwrap();
        assert_eq!(p.data().progress[0].load(Ordering::Relaxed), -1);
        assert_eq!(p.data().progress[1].load(Ordering::Relaxed), i32::MAX);
    }

    #[test]
    fn field_end_marking_error_propagates() {
        let (mut h, _guard) = ctx();
        MARK_RET.store(-11, Ordering::Relaxed);
        let idx = setup_cur(&mut h);
        h.droppable = 0;
        h.dpb[idx].tf.progress = Some(av_refstruct_allocz::<ThreadFrameProgress>().expect("p"));
        h.dpb[idx].tf.progress.as_ref().unwrap().data().init_fields();

        assert_eq!(ff_h264_field_end(&mut h, &H264SliceContext, 0), -11);
        // poc is still updated on the error path.
        assert_eq!(h.poc.prev_poc_msb, 0);
        assert_eq!(h.current_slice, 0);
    }

    // ---- thread helpers ----

    #[test]
    fn thread_ref_replace_release() {
        let mut src = picture_with_frame();
        src.needs_fg = 0;
        let prog = av_refstruct_allocz::<ThreadFrameProgress>().expect("p");
        src.tf.progress = Some(prog.clone());
        src.tf.progress.as_ref().unwrap().data().init_fields();

        let mut dst = H264Picture::default();
        let ret = ff_thread_ref_frame(&mut dst.tf, &mut dst.f, &src.tf, &src.f);
        assert_eq!(ret, 0);
        assert_eq!(buf_refcount(&dst.f), 2);
        assert!(dst.tf.progress.is_some());
        {
            let a = dst.tf.progress.as_ref().unwrap();
            let b = src.tf.progress.as_ref().unwrap();
            assert!(std::ptr::eq(a.data(), b.data()));
        }

        // replace: dst.f refers to src's buffers (av_frame_replace() refs, it
        // does not move: src keeps its reference, so the refcount is 2).
        let ret = ff_thread_replace_frame(&mut dst.tf, &mut dst.f, &src.tf, &src.f);
        assert_eq!(ret, 0);
        assert_eq!(buf_refcount(&dst.f), 2);
        assert!(src.f.buf[0].is_some());

        // release: progress dropped, dst's frame unref'd (src still holds it).
        ff_thread_release_ext_buffer(&mut dst.tf, &mut dst.f);
        assert!(dst.tf.progress.is_none());
        assert!(dst.f.buf[0].is_none());
        assert_eq!(buf_refcount(&src.f), 1);
        drop(src);
        assert!(av_refstruct_exclusive(&prog));
    }

    #[test]
    fn thread_report_await_progress() {
        let prog = av_refstruct_allocz::<ThreadFrameProgress>().expect("p");
        prog.data().init_fields();
        let tf = ThreadFrame {
            owner: [None, None],
            progress: Some(prog.clone()),
        };
        ff_thread_report_progress(&tf, 5, 0);
        assert_eq!(prog.data().progress[0].load(Ordering::Relaxed), 5);
        // Lower values have no effect.
        ff_thread_report_progress(&tf, 3, 0);
        assert_eq!(prog.data().progress[0].load(Ordering::Relaxed), 5);
        // Field 1 is independent.
        assert_eq!(prog.data().progress[1].load(Ordering::Relaxed), -1);
        ff_thread_report_progress(&tf, 7, 1);
        assert_eq!(prog.data().progress[1].load(Ordering::Relaxed), 7);
        // await returns immediately when satisfied.
        ff_thread_await_progress(&tf, 5, 0);
        ff_thread_await_progress(&tf, 7, 1);
        // NULL progress: no-op.
        let tf_null = ThreadFrame::default();
        ff_thread_report_progress(&tf_null, 1, 0);
        ff_thread_await_progress(&tf_null, 1, 0);
    }

    #[test]
    fn picture_read_views() {
        let mut pic = H264Picture::default();
        let mut qs = av_refstruct_allocz::<Vec<i8>>().expect("qs");
        let mut mt = av_refstruct_allocz::<Vec<u32>>().expect("mt");
        let mut mv = av_refstruct_allocz::<Vec<[i16; 2]>>().expect("mv");
        let mut ri = av_refstruct_allocz::<Vec<i8>>().expect("ri");
        {
            let q = qs.data_mut().expect("unique");
            q.extend_from_slice(&[1, 2, 3, 4]);
        }
        {
            let m = mt.data_mut().expect("unique");
            m.extend_from_slice(&[10, 20, 30]);
        }
        {
            let m = mv.data_mut().expect("unique");
            m.extend_from_slice(&[[1, 2], [3, 4]]);
        }
        {
            let r = ri.data_mut().expect("unique");
            r.extend_from_slice(&[7, 8]);
        }
        pic.qscale_table_base = Some(qs);
        pic.qscale_table = Some(1);
        pic.mb_type_base = Some(mt);
        pic.mb_type = Some(0);
        pic.motion_val_base = [Some(mv), None];
        pic.motion_val = [Some(0), None];
        pic.ref_index = [Some(ri), None];
        assert_eq!(pic.qscale_table_slice(), Some(&[2, 3, 4][..]));
        assert_eq!(pic.mb_type_slice(), Some(&[10, 20, 30][..]));
        assert_eq!(pic.motion_val_slice(0), Some(&[[1, 2], [3, 4]][..]));
        assert_eq!(pic.ref_index_slice(0), Some(&[7, 8][..]));
        assert!(pic.motion_val_slice(1).is_none());
        assert!(pic.ref_index_slice(1).is_none());
    }
}
