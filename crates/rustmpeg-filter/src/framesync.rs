//! `libavfilter/framesync.c` + `framesync.h` (FFmpeg release/9.1) — the
//! generic multi-input frame synchronisation helper used by the `overlay`,
//! `blend`, `streamselect`, `concat`, ... filters.
//!
//! Clean-room 1:1 port of the upstream source.  Every public function keeps
//! its C name and observable behaviour:
//!
//! * [`ff_framesync_preinit`], [`ff_framesync_init`],
//!   [`ff_framesync_configure`], [`ff_framesync_uninit`],
//!   [`ff_framesync_get_frame`], [`ff_framesync_activate`],
//!   [`ff_framesync_init_dualinput`], [`ff_framesync_dualinput_get`],
//!   [`ff_framesync_dualinput_get_writable`],
//!   [`ff_framesync_child_class_iterate`] are line-by-line ports of the
//!   `framesync.c` API.
//! * The internal helpers (`framesync_eof`, `framesync_sync_level_update`,
//!   `framesync_advance`, `framesync_pts_extrapolate`,
//!   `framesync_inject_frame`, `framesync_inject_status`,
//!   `consume_from_fifos`) are private, exactly as in C.
//! * [`ff_framesync_class`] / [`ff_framesync_options`] reproduce the
//!   `ff_framesync_class` / `framesync_options[]` metadata.
//!
//! # Mapping onto the local filter model
//!
//! The port targets [`crate::avfilter`], the crate's literal libavfilter
//! internal model (`AVFilterContext`/`AVFilterLink` behind `Rc<RefCell<_>>`,
//! `activate()` pull model, `ff_inlink_*`/`ff_filter_frame` helpers).
//!
//! * `FFFrameSync.parent` is an owned [`FilterContextRef`] clone (C stores a
//!   raw `AVFilterContext *`); the C struct is zero-initialised before
//!   [`ff_framesync_init`], so every pointer field is an `Option`.
//! * `FFFrameSync.in` is a `Vec<FFFrameSyncIn>` (C: `av_calloc`'d array).
//!   [`ff_framesync_uninit`] clears it, mirroring `av_freep`.
//! * `FFFrameSync.opaque` (`void *` in C) is `Option<Rc<dyn Any>>`: a safe
//!   type-erased back-pointer.  The C `on_event` callback receives
//!   `&mut FFFrameSync` and recovers the owner through `opaque`, exactly as
//!   upstream filters do through `fs->opaque`.
//! * `FFFrameSync.class` is an owned `AVClass` clone (C: `const AVClass *`).
//!   [`ff_framesync_class`] returns a fresh value because `AVClass` owns its
//!   option table (`Vec<AVOption>`); the C global is `const`.
//! * `ff_framesync_child_class_iterate(void **iter)` is modelled with the
//!   crate's `AVClass.child_class_iterate` callback type
//!   `fn(&mut usize) -> Option<Arc<AVClass>>`: the first call returns the
//!   class and sets the iterator non-zero, the second returns `None`
//!   (C stores the class pointer in `*iter` and returns `NULL` on re-entry).
//!
//! # Integer exactness
//!
//! All arithmetic that C performs with `-fwrapv` uses `wrapping_*` here
//! (`framesync_pts_extrapolate`'s `pts + 1`, the `pts_next - pts <
//! pts - in->pts` comparison).  Timestamp rescaling uses the crate's
//! bit-exact `av_rescale_rnd_raw` with
//! `AV_ROUND_NEAR_INF | AV_ROUND_PASS_MINMAX` (the public
//! `av_rescale_q_rnd` takes the `AvRounding` enum and cannot express the
//! `PASS_MINMAX` flag bit).  `av_gcd_q` is the literal continued-fraction
//! port from `rustmpeg_util::rational`.
//!
//! # Documented limits
//!
//! * `ff_framesync_init` keeps upstream's always-on
//!   `av_assert0(parent->nb_outputs == 1)` as a Rust `assert!`.
//! * Allocation failures (`av_calloc`/`av_frame_clone`) are not modelled
//!   (Rust `Vec` is infallible; `av_frame_clone` returns `None` on error and
//!   the `ENOMEM` path is kept).
//! * `ff_framesync_get_frame` with `get == 0` returns an owned `AVFrame`
//!   clone (C returns a borrowed pointer).  Callers must treat it as
//!   borrowed: the clone shares the frame's reference-counted buffers, so
//!   reading it is identical, but mutating it does not write through to the
//!   framesync's stored frame the way a C pointer would.
//! * Re-initialisation (`ff_framesync_init` called twice) is not guarded,
//!   exactly like upstream.

use std::any::Any;
use std::rc::Rc;
use std::sync::Arc;

use rustmpeg_util::error::{averror, AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{av_frame_clone, AVFrame};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_VERBOSE};
use rustmpeg_util::mathematics::{av_rescale_rnd_raw, AvRounding};
use rustmpeg_util::mem::{EINVAL, ENOMEM};
use rustmpeg_util::opt::{
    AVClass, AVOption, AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM, OptObject,
};
use rustmpeg_util::rational::{av_gcd_q, AVRational};
use rustmpeg_util::utils::AV_TIME_BASE;
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

use crate::avfilter::{
    ff_avfilter_link_set_in_status, ff_inlink_acknowledge_status, ff_inlink_consume_frame,
    ff_inlink_make_frame_writable, ff_inlink_request_frame, ff_inlink_set_status,
    ff_outlink_frame_wanted, ff_outlink_get_status, FilterContextRef,
};

/// `AV_TIME_BASE_Q` (`(AVRational){1, AV_TIME_BASE}`).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, AV_TIME_BASE);

// ============================================================ framesync enums

/// `enum FFFrameSyncExtMode` — `EXT_STOP`.
pub const EXT_STOP: i32 = 0;
/// `enum FFFrameSyncExtMode` — `EXT_NULL`.
pub const EXT_NULL: i32 = 1;
/// `enum FFFrameSyncExtMode` — `EXT_INFINITY`.
pub const EXT_INFINITY: i32 = 2;

/// `enum FFFrameTSSyncMode` — `TS_DEFAULT`.
pub const TS_DEFAULT: i32 = 0;
/// `enum FFFrameTSSyncMode` — `TS_NEAREST`.
pub const TS_NEAREST: i32 = 1;

/// `enum EOFAction` — `EOF_ACTION_REPEAT`.
pub const EOF_ACTION_REPEAT: i32 = 0;
/// `enum EOFAction` — `EOF_ACTION_ENDALL`.
pub const EOF_ACTION_ENDALL: i32 = 1;
/// `enum EOFAction` — `EOF_ACTION_PASS`.
pub const EOF_ACTION_PASS: i32 = 2;

/// `enum { STATE_BOF, STATE_RUN, STATE_EOF }` (framesync.c) — before first.
pub const STATE_BOF: u8 = 0;
/// `enum { STATE_BOF, STATE_RUN, STATE_EOF }` (framesync.c) — in stream.
pub const STATE_RUN: u8 = 1;
/// `enum { STATE_BOF, STATE_RUN, STATE_EOF }` (framesync.c) — after EOF.
pub const STATE_EOF: u8 = 2;

// ============================================================ FFFrameSyncIn

/// `FFFrameSyncIn` (framesync.h).
#[derive(Debug, Default, Clone)]
pub struct FFFrameSyncIn {
    /// `enum FFFrameSyncExtMode before`.
    pub before: i32,
    /// `enum FFFrameSyncExtMode after`.
    pub after: i32,
    /// `AVRational time_base`.
    pub time_base: AVRational,
    /// `AVFrame *frame`.
    pub frame: Option<AVFrame>,
    /// `AVFrame *frame_next`.
    pub frame_next: Option<AVFrame>,
    /// `int64_t pts`.
    pub pts: i64,
    /// `int64_t pts_next`.
    pub pts_next: i64,
    /// `uint8_t have_next`.
    pub have_next: u8,
    /// `uint8_t state`.
    pub state: u8,
    /// `unsigned sync`.
    pub sync: u32,
    /// `enum FFFrameTSSyncMode ts_mode`.
    pub ts_mode: i32,
}

// ============================================================ FFFrameSync

/// `FFFrameSync` (framesync.h).
///
/// The C struct is zero-initialised before [`ff_framesync_init`]; every
/// pointer field is therefore an `Option`.  `opaque` is the filter's
/// type-erased back-pointer (upstream `void *`), `on_event` the upstream
/// function pointer.
#[derive(Default)]
pub struct FFFrameSync {
    /// `const AVClass *class`.
    pub class: Option<AVClass>,
    /// `AVFilterContext *parent`.
    pub parent: Option<FilterContextRef>,
    /// `unsigned nb_in`.
    pub nb_in: u32,
    /// `AVRational time_base`.
    pub time_base: AVRational,
    /// `int64_t pts`.
    pub pts: i64,
    /// `int (*on_event)(struct FFFrameSync *fs)`.
    pub on_event: Option<fn(&mut FFFrameSync) -> i32>,
    /// `void *opaque` (type-erased filter back-pointer).
    pub opaque: Option<Rc<dyn Any>>,
    /// `unsigned in_request`.
    pub in_request: u32,
    /// `unsigned sync_level`.
    pub sync_level: u32,
    /// `uint8_t frame_ready`.
    pub frame_ready: u8,
    /// `uint8_t eof`.
    pub eof: u8,
    /// `FFFrameSyncIn *in` (C heap array; Rust `Vec`).
    pub in_: Vec<FFFrameSyncIn>,
    /// `int opt_repeatlast`.
    pub opt_repeatlast: i32,
    /// `int opt_shortest`.
    pub opt_shortest: i32,
    /// `int opt_eof_action`.
    pub opt_eof_action: i32,
    /// `int opt_ts_sync_mode`.
    pub opt_ts_sync_mode: i32,
}

impl std::fmt::Debug for FFFrameSync {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FFFrameSync")
            .field("class", &self.class)
            .field("parent", &self.parent)
            .field("nb_in", &self.nb_in)
            .field("time_base", &self.time_base)
            .field("pts", &self.pts)
            .field("on_event", &self.on_event.is_some())
            .field("opaque", &self.opaque.is_some())
            .field("in_request", &self.in_request)
            .field("sync_level", &self.sync_level)
            .field("frame_ready", &self.frame_ready)
            .field("eof", &self.eof)
            .field("in_", &self.in_)
            .field("opt_repeatlast", &self.opt_repeatlast)
            .field("opt_shortest", &self.opt_shortest)
            .field("opt_eof_action", &self.opt_eof_action)
            .field("opt_ts_sync_mode", &self.opt_ts_sync_mode)
            .finish()
    }
}

/// `framesync_name()` (framesync.c) — the `AVClass.item_name` callback.
fn framesync_name(_ptr: &OptObject) -> String {
    "framesync".to_string()
}

/// `framesync_options[]` (framesync.c) — metadata parity.
#[must_use]
pub fn ff_framesync_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    vec![
        AVOption::int(
            "eof_action",
            "Action to take when encountering EOF from secondary input ",
            core::mem::offset_of!(FFFrameSync, opt_eof_action),
            i64::from(EOF_ACTION_REPEAT),
        )
        .range(EOF_ACTION_REPEAT as f64, EOF_ACTION_PASS as f64)
        .flags_bits(flags)
        .unit("eof_action"),
        AVOption::constant(
            "repeat",
            "Repeat the previous frame.",
            "eof_action",
            i64::from(EOF_ACTION_REPEAT),
        )
        .flags_bits(flags),
        AVOption::constant(
            "endall",
            "End both streams.",
            "eof_action",
            i64::from(EOF_ACTION_ENDALL),
        )
        .flags_bits(flags),
        AVOption::constant(
            "pass",
            "Pass through the main input.",
            "eof_action",
            i64::from(EOF_ACTION_PASS),
        )
        .flags_bits(flags),
        AVOption::boolean(
            "shortest",
            "force termination when the shortest input terminates",
            core::mem::offset_of!(FFFrameSync, opt_shortest),
            0,
        )
        .flags_bits(flags),
        AVOption::boolean(
            "repeatlast",
            "extend last frame of secondary streams beyond EOF",
            core::mem::offset_of!(FFFrameSync, opt_repeatlast),
            1,
        )
        .flags_bits(flags),
        AVOption::int(
            "ts_sync_mode",
            "How strictly to sync streams based on secondary input timestamps",
            core::mem::offset_of!(FFFrameSync, opt_ts_sync_mode),
            i64::from(TS_DEFAULT),
        )
        .range(TS_DEFAULT as f64, TS_NEAREST as f64)
        .flags_bits(flags)
        .unit("ts_sync_mode"),
        AVOption::constant(
            "default",
            "Frame from secondary input with the nearest lower or equal timestamp to the primary input frame",
            "ts_sync_mode",
            i64::from(TS_DEFAULT),
        )
        .flags_bits(flags),
        AVOption::constant(
            "nearest",
            "Frame from secondary input with the absolute nearest timestamp to the primary input frame",
            "ts_sync_mode",
            i64::from(TS_NEAREST),
        )
        .flags_bits(flags),
    ]
}

/// `ff_framesync_child_class_iterate()` (framesync.c).
///
/// C: `const AVClass *ff_framesync_child_class_iterate(void **iter)` — the
/// first call stores the class pointer in `*iter` and returns it, the next
/// returns `NULL`.  The crate's `AVClass.child_class_iterate` callback type
/// is `fn(&mut usize) -> Option<Arc<AVClass>>`; the iterator is the
/// zero/non-zero state, matching the C pointer semantics.
pub fn ff_framesync_child_class_iterate(iter: &mut usize) -> Option<Arc<AVClass>> {
    if *iter != 0 {
        return None;
    }
    *iter = 1;
    Some(Arc::new(ff_framesync_class()))
}

/// `ff_framesync_class` (framesync.c) — metadata parity.
///
/// C declares `extern const AVClass ff_framesync_class`; the crate's
/// `AVClass` owns its option table, so this returns a fresh value.
#[must_use]
pub fn ff_framesync_class() -> AVClass {
    AVClass {
        class_name: "framesync",
        item_name: Some(framesync_name),
        option: ff_framesync_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: core::mem::offset_of!(FFFrameSync, parent),
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: Some(ff_framesync_child_class_iterate),
        state_flags_offset: 0,
    }
}

// ============================================================ framesync API

/// `void ff_framesync_preinit(FFFrameSync *fs)`.
///
/// `av_opt_set_defaults(fs)` is replicated by assigning the four option
/// defaults from `framesync_options[]` directly.
pub fn ff_framesync_preinit(fs: &mut FFFrameSync) {
    if fs.class.is_some() {
        return;
    }
    fs.class = Some(ff_framesync_class());
    fs.opt_eof_action = EOF_ACTION_REPEAT;
    fs.opt_shortest = 0;
    fs.opt_repeatlast = 1;
    fs.opt_ts_sync_mode = TS_DEFAULT;
}

/// `int ff_framesync_init(FFFrameSync *fs, AVFilterContext *parent, unsigned nb_in)`.
pub fn ff_framesync_init(fs: &mut FFFrameSync, parent: &FilterContextRef, nb_in: u32) -> i32 {
    /* For filters with several outputs, we will not be able to assume which
       output is relevant for ff_outlink_frame_wanted() and
       ff_outlink_set_status(). To be designed when needed. */
    assert_eq!(
        parent.borrow().nb_outputs, 1,
        "parent->nb_outputs == 1"
    );

    ff_framesync_preinit(fs);
    fs.parent = Some(parent.clone());
    fs.nb_in = nb_in;

    // fs->in = av_calloc(nb_in, sizeof(*fs->in));
    fs.in_ = vec![FFFrameSyncIn::default(); nb_in as usize];
    0
}

/// `static void framesync_eof(FFFrameSync *fs, int64_t pts)`.
fn framesync_eof(fs: &mut FFFrameSync, pts: i64) {
    fs.eof = 1;
    fs.frame_ready = 0;
    let out = {
        let ctx = fs.parent.as_ref().expect("framesync parent");
        ctx.borrow()
            .outputs
            .first()
            .and_then(|o| o.clone())
            .expect("framesync output link")
    };
    // ff_outlink_set_status() == ff_avfilter_link_set_in_status() (filters.h)
    ff_avfilter_link_set_in_status(&out, AVERROR_EOF, pts);
}

/// `static void framesync_sync_level_update(FFFrameSync *fs, int64_t eof_pts)`.
fn framesync_sync_level_update(fs: &mut FFFrameSync, eof_pts: i64) {
    let mut level: u32 = 0;

    for i in 0..fs.nb_in as usize {
        if fs.in_[i].state != STATE_EOF {
            level = level.max(fs.in_[i].sync);
        }
    }
    assert!(level <= fs.sync_level, "level <= fs->sync_level");
    if level < fs.sync_level {
        av_log(None, AV_LOG_VERBOSE, &format!("Sync level {level}\n"));
    }
    if fs.opt_ts_sync_mode > TS_DEFAULT {
        for i in 0..fs.nb_in as usize {
            if fs.in_[i].sync < level {
                fs.in_[i].ts_mode = fs.opt_ts_sync_mode;
            } else {
                fs.in_[i].ts_mode = TS_DEFAULT;
            }
        }
    }
    if level != 0 {
        fs.sync_level = level;
    } else {
        framesync_eof(fs, eof_pts);
    }
}

/// `int ff_framesync_configure(FFFrameSync *fs)`.
pub fn ff_framesync_configure(fs: &mut FFFrameSync) -> i32 {
    if fs.opt_repeatlast == 0 || fs.opt_eof_action == EOF_ACTION_PASS {
        fs.opt_repeatlast = 0;
        fs.opt_eof_action = EOF_ACTION_PASS;
    }
    if fs.opt_shortest != 0 || fs.opt_eof_action == EOF_ACTION_ENDALL {
        fs.opt_shortest = 1;
        fs.opt_eof_action = EOF_ACTION_ENDALL;
    }
    if fs.opt_repeatlast == 0 {
        for i in 1..fs.nb_in as usize {
            fs.in_[i].after = EXT_NULL;
            fs.in_[i].sync = 0;
        }
    }
    if fs.opt_shortest != 0 {
        for i in 0..fs.nb_in as usize {
            fs.in_[i].after = EXT_STOP;
        }
    }

    if fs.time_base.num == 0 {
        for i in 0..fs.nb_in as usize {
            if fs.in_[i].sync != 0 {
                if fs.time_base.num != 0 {
                    fs.time_base = av_gcd_q(
                        fs.time_base,
                        fs.in_[i].time_base,
                        AV_TIME_BASE / 2,
                        AV_TIME_BASE_Q,
                    );
                } else {
                    fs.time_base = fs.in_[i].time_base;
                }
            }
        }
        if fs.time_base.num == 0 {
            av_log(None, AV_LOG_ERROR, "Impossible to set time base\n");
            return EINVAL;
        }
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!(
                "Selected {}/{} time base\n",
                fs.time_base.num, fs.time_base.den
            ),
        );
    }

    for i in 0..fs.nb_in as usize {
        fs.in_[i].pts = AV_NOPTS_VALUE;
        fs.in_[i].pts_next = AV_NOPTS_VALUE;
    }
    fs.sync_level = u32::MAX;
    framesync_sync_level_update(fs, AV_NOPTS_VALUE);

    0
}

/// `static int framesync_advance(FFFrameSync *fs)`.
fn framesync_advance(fs: &mut FFFrameSync) -> i32 {
    while fs.frame_ready == 0 && fs.eof == 0 {
        let ret = consume_from_fifos(fs);
        if ret <= 0 {
            return ret;
        }

        let mut pts: i64 = i64::MAX;
        for i in 0..fs.nb_in as usize {
            if fs.in_[i].have_next != 0 && fs.in_[i].pts_next < pts {
                pts = fs.in_[i].pts_next;
            }
        }
        if pts == i64::MAX {
            framesync_eof(fs, AV_NOPTS_VALUE);
            break;
        }
        for i in 0..fs.nb_in as usize {
            let advance = fs.in_[i].pts_next == pts
                || (fs.in_[i].ts_mode == TS_NEAREST
                    && fs.in_[i].have_next != 0
                    && fs.in_[i].pts_next != i64::MAX
                    && fs.in_[i].pts != AV_NOPTS_VALUE
                    && fs.in_[i]
                        .pts_next
                        .wrapping_sub(pts)
                        < pts.wrapping_sub(fs.in_[i].pts))
                || (fs.in_[i].before == EXT_INFINITY && fs.in_[i].state == STATE_BOF);
            if advance {
                // av_frame_free(&fs->in[i].frame);
                // fs->in[i].frame = fs->in[i].frame_next;
                // fs->in[i].frame_next = NULL;
                let inp = &mut fs.in_[i];
                inp.frame = inp.frame_next.take();
                inp.pts = inp.pts_next;
                inp.pts_next = AV_NOPTS_VALUE;
                inp.have_next = 0;
                inp.state = if inp.frame.is_some() {
                    STATE_RUN
                } else {
                    STATE_EOF
                };
                if inp.sync == fs.sync_level && inp.frame.is_some() {
                    fs.frame_ready = 1;
                }
                if inp.state == STATE_EOF && inp.after == EXT_STOP {
                    framesync_eof(fs, AV_NOPTS_VALUE);
                }
            }
        }
        if fs.frame_ready != 0 {
            for i in 0..fs.nb_in as usize {
                if fs.in_[i].state == STATE_BOF && fs.in_[i].before == EXT_STOP {
                    fs.frame_ready = 0;
                }
            }
        }
        fs.pts = pts;
    }
    0
}

/// `static int64_t framesync_pts_extrapolate(FFFrameSync *fs, unsigned in, int64_t pts)`.
fn framesync_pts_extrapolate(_fs: &FFFrameSync, _in: u32, pts: i64) -> i64 {
    /* Possible enhancement: use the link's frame rate */
    pts.wrapping_add(1)
}

/// `av_rescale_q_rnd(a, bq, cq, rnd)` with a raw rounding mode (the
/// `PASS_MINMAX` flag bit is allowed), matching the C macro expansion.
fn av_rescale_q_rnd_raw(a: i64, bq: AVRational, cq: AVRational, rnd: i32) -> i64 {
    let b = i64::from(bq.num) * i64::from(cq.den);
    let c = i64::from(cq.num) * i64::from(bq.den);
    av_rescale_rnd_raw(a, b, c, rnd)
}

/// `static void framesync_inject_frame(FFFrameSync *fs, unsigned in, AVFrame *frame)`.
fn framesync_inject_frame(fs: &mut FFFrameSync, in_idx: u32, mut frame: AVFrame) {
    assert_eq!(fs.in_[in_idx as usize].have_next, 0, "!fs->in[in].have_next");
    // av_assert0(frame) — the frame is owned by the caller, always present.
    let pts = av_rescale_q_rnd_raw(
        frame.pts,
        fs.in_[in_idx as usize].time_base,
        fs.time_base,
        AvRounding::NearInf.as_i32() | AvRounding::PASS_MINMAX,
    );
    frame.pts = pts;
    fs.in_[in_idx as usize].frame_next = Some(frame);
    fs.in_[in_idx as usize].pts_next = pts;
    fs.in_[in_idx as usize].have_next = 1;
}

/// `static void framesync_inject_status(FFFrameSync *fs, unsigned in, int status, int64_t eof_pts)`.
fn framesync_inject_status(fs: &mut FFFrameSync, in_idx: u32, status: i32, eof_pts: i64) {
    assert_eq!(fs.in_[in_idx as usize].have_next, 0, "!fs->in[in].have_next");
    fs.in_[in_idx as usize].sync = 0;
    framesync_sync_level_update(
        fs,
        if status == AVERROR_EOF {
            eof_pts
        } else {
            AV_NOPTS_VALUE
        },
    );
    fs.in_[in_idx as usize].frame_next = None;
    fs.in_[in_idx as usize].pts_next =
        if fs.in_[in_idx as usize].state != STATE_RUN || fs.in_[in_idx as usize].after == EXT_INFINITY
        {
            i64::MAX
        } else {
            framesync_pts_extrapolate(fs, in_idx, fs.in_[in_idx as usize].pts)
        };
    fs.in_[in_idx as usize].have_next = 1;
}

/// `int ff_framesync_get_frame(FFFrameSync *fs, unsigned in, AVFrame **rframe, unsigned get)`.
pub fn ff_framesync_get_frame(
    fs: &mut FFFrameSync,
    in_idx: u32,
    rframe: &mut Option<AVFrame>,
    get: u32,
) -> i32 {
    let Some(frame) = fs.in_[in_idx as usize].frame.clone() else {
        *rframe = None;
        return 0;
    };
    if get != 0 {
        /* Find out if we need to copy the frame: is there another sync
           stream, and do we know if its current frame will outlast this one? */
        let pts_next = if fs.in_[in_idx as usize].have_next != 0 {
            fs.in_[in_idx as usize].pts_next
        } else {
            i64::MAX
        };
        let mut need_copy = false;
        for i in 0..fs.nb_in as usize {
            if i as u32 != in_idx
                && fs.in_[i].sync != 0
                && (fs.in_[i].have_next == 0 || fs.in_[i].pts_next < pts_next)
            {
                need_copy = true;
                break;
            }
        }
        if need_copy {
            match av_frame_clone(&frame) {
                Some(f) => *rframe = Some(f),
                None => return averror(ENOMEM),
            }
        } else {
            fs.in_[in_idx as usize].frame = None;
            *rframe = Some(frame);
        }
        fs.frame_ready = 0;
    } else {
        *rframe = Some(frame);
    }
    0
}

/// `void ff_framesync_uninit(FFFrameSync *fs)`.
pub fn ff_framesync_uninit(fs: &mut FFFrameSync) {
    for i in 0..fs.nb_in as usize {
        // av_frame_free(&fs->in[i].frame); av_frame_free(&fs->in[i].frame_next);
        fs.in_[i].frame = None;
        fs.in_[i].frame_next = None;
    }

    // av_freep(&fs->in);
    fs.in_.clear();
}

/// `static int consume_from_fifos(FFFrameSync *fs)`.
fn consume_from_fifos(fs: &mut FFFrameSync) -> i32 {
    let ctx = fs.parent.as_ref().expect("framesync parent").clone();
    let mut nb_active: u32 = 0;
    let mut nb_miss: u32 = 0;

    for i in 0..fs.nb_in as usize {
        if fs.in_[i].have_next != 0 || fs.in_[i].state == STATE_EOF {
            continue;
        }
        nb_active += 1;
        let inlink = ctx
            .borrow()
            .inputs
            .get(i)
            .and_then(|l| l.clone())
            .expect("framesync input link");
        let mut frame: Option<AVFrame> = None;
        let ret = ff_inlink_consume_frame(&inlink, &mut frame);
        if ret < 0 {
            return ret;
        }
        if ret != 0 {
            let f = frame.expect("frame present");
            framesync_inject_frame(fs, i as u32, f);
        } else {
            let mut status: i32 = 0;
            let mut pts: i64 = 0;
            let ret = ff_inlink_acknowledge_status(&inlink, &mut status, &mut pts);
            if ret > 0 {
                framesync_inject_status(fs, i as u32, status, pts);
            } else if ret == 0 {
                nb_miss += 1;
            }
        }
    }
    if nb_miss != 0 {
        let out0 = ctx
            .borrow()
            .outputs
            .first()
            .and_then(|o| o.clone())
            .expect("framesync output link");
        if nb_miss == nb_active && ff_outlink_frame_wanted(&out0) == 0 {
            return crate::avfilter::FFERROR_NOT_READY;
        }
        for i in 0..fs.nb_in as usize {
            if fs.in_[i].have_next == 0 && fs.in_[i].state != STATE_EOF {
                let inlink = ctx
                    .borrow()
                    .inputs
                    .get(i)
                    .and_then(|l| l.clone())
                    .expect("framesync input link");
                ff_inlink_request_frame(&inlink);
            }
        }
        return 0;
    }
    1
}

/// `int ff_framesync_activate(FFFrameSync *fs)`.
pub fn ff_framesync_activate(fs: &mut FFFrameSync) -> i32 {
    let ctx = fs.parent.as_ref().expect("framesync parent").clone();

    // FF_FILTER_FORWARD_STATUS_BACK_ALL(ctx->outputs[0], ctx)
    let out0 = ctx
        .borrow()
        .outputs
        .first()
        .and_then(|o| o.clone())
        .expect("framesync output link");
    let status = ff_outlink_get_status(&out0);
    if status != 0 {
        let nb_inputs = ctx.borrow().nb_inputs;
        for i in 0..nb_inputs as usize {
            let inlink = ctx
                .borrow()
                .inputs
                .get(i)
                .and_then(|l| l.clone())
                .expect("framesync input link");
            ff_inlink_set_status(&inlink, status);
        }
        return 0;
    }

    let ret = framesync_advance(fs);
    if ret < 0 {
        return ret;
    }
    if fs.eof != 0 || fs.frame_ready == 0 {
        return 0;
    }
    let on_event = fs.on_event.expect("framesync on_event");
    let ret = on_event(fs);
    if ret < 0 {
        return ret;
    }
    fs.frame_ready = 0;

    0
}

/// `int ff_framesync_init_dualinput(FFFrameSync *fs, AVFilterContext *parent)`.
pub fn ff_framesync_init_dualinput(fs: &mut FFFrameSync, parent: &FilterContextRef) -> i32 {
    let ret = ff_framesync_init(fs, parent, 2);
    if ret < 0 {
        return ret;
    }
    fs.in_[0].time_base = parent
        .borrow()
        .inputs
        .first()
        .and_then(|l| l.clone())
        .expect("framesync input 0")
        .borrow()
        .time_base;
    fs.in_[1].time_base = parent
        .borrow()
        .inputs
        .get(1)
        .and_then(|l| l.clone())
        .expect("framesync input 1")
        .borrow()
        .time_base;
    fs.in_[0].sync = 2;
    fs.in_[0].before = EXT_STOP;
    fs.in_[0].after = EXT_INFINITY;
    fs.in_[1].sync = 1;
    fs.in_[1].before = EXT_NULL;
    fs.in_[1].after = EXT_INFINITY;
    0
}

/// `int ff_framesync_dualinput_get(FFFrameSync *fs, AVFrame **f0, AVFrame **f1)`.
///
/// The frame returned in `f0` belongs to the caller (`get = 1` in
/// [`ff_framesync_get_frame`]) while the frame returned in `f1` is still
/// owned by the framesync structure.
pub fn ff_framesync_dualinput_get(
    fs: &mut FFFrameSync,
    f0: &mut Option<AVFrame>,
    f1: &mut Option<AVFrame>,
) -> i32 {
    let ctx = fs.parent.as_ref().expect("framesync parent").clone();
    let mut mainpic: Option<AVFrame> = None;
    let mut secondpic: Option<AVFrame> = None;

    let mut ret = ff_framesync_get_frame(fs, 0, &mut mainpic, 1);
    if ret < 0 {
        // av_frame_free(&mainpic); return ret;
        return ret;
    }
    ret = ff_framesync_get_frame(fs, 1, &mut secondpic, 0);
    if ret < 0 {
        // av_frame_free(&mainpic); return ret;
        return ret;
    }
    let mut mainpic = mainpic.expect("mainpic");
    let out_time_base = ctx
        .borrow()
        .outputs
        .first()
        .and_then(|o| o.clone())
        .expect("framesync output link")
        .borrow()
        .time_base;
    mainpic.pts = av_rescale_q(fs.pts, fs.time_base, out_time_base);
    if ctx.borrow().is_disabled != 0 {
        secondpic = None;
    }
    *f0 = Some(mainpic);
    *f1 = secondpic;
    0
}

/// `int ff_framesync_dualinput_get_writable(FFFrameSync *fs, AVFrame **f0, AVFrame **f1)`.
pub fn ff_framesync_dualinput_get_writable(
    fs: &mut FFFrameSync,
    f0: &mut Option<AVFrame>,
    f1: &mut Option<AVFrame>,
) -> i32 {
    let ret = ff_framesync_dualinput_get(fs, f0, f1);
    if ret < 0 {
        return ret;
    }
    let in0 = {
        let ctx = fs.parent.as_ref().expect("framesync parent");
        ctx.borrow()
            .inputs
            .first()
            .and_then(|l| l.clone())
            .expect("framesync input 0")
    };
    let ret = ff_inlink_make_frame_writable(&in0, f0);
    if ret < 0 {
        // av_frame_free(f0); *f1 = NULL;
        *f0 = None;
        *f1 = None;
        return ret;
    }
    0
}

// ============================================================ av_rescale_q

/// `av_rescale_q(a, bq, cq)` = `av_rescale_q_rnd(a, bq, cq, AV_ROUND_NEAR_INF)`.
#[inline]
fn av_rescale_q(a: i64, bq: AVRational, cq: AVRational) -> i64 {
    av_rescale_q_rnd_raw(a, bq, cq, AvRounding::NearInf.as_i32())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_metadata() {
        let opts = ff_framesync_options();
        assert_eq!(opts.len(), 9);
        assert_eq!(opts[0].name, "eof_action");
        assert_eq!(opts[0].offset, core::mem::offset_of!(FFFrameSync, opt_eof_action));
        assert_eq!(opts[4].name, "shortest");
        assert_eq!(opts[5].name, "repeatlast");
        assert_eq!(opts[6].name, "ts_sync_mode");
        let class = ff_framesync_class();
        assert_eq!(class.class_name, "framesync");
        assert_eq!(class.category, 7);
        assert_eq!(class.option.len(), 9);
        assert!(class.child_class_iterate.is_some());
    }

    #[test]
    fn child_class_iterate_once() {
        let mut iter: usize = 0;
        let first = ff_framesync_child_class_iterate(&mut iter);
        assert!(first.is_some());
        assert_eq!(first.unwrap().class_name, "framesync");
        assert_eq!(iter, 1);
        assert!(ff_framesync_child_class_iterate(&mut iter).is_none());
    }

    #[test]
    fn preinit_defaults() {
        let mut fs = FFFrameSync::default();
        ff_framesync_preinit(&mut fs);
        assert!(fs.class.is_some());
        assert_eq!(fs.opt_eof_action, EOF_ACTION_REPEAT);
        assert_eq!(fs.opt_shortest, 0);
        assert_eq!(fs.opt_repeatlast, 1);
        assert_eq!(fs.opt_ts_sync_mode, TS_DEFAULT);
        // idempotent: a second preinit must not reset the options
        fs.opt_repeatlast = 0;
        ff_framesync_preinit(&mut fs);
        assert_eq!(fs.opt_repeatlast, 0);
    }

    #[test]
    fn configure_repeatlast_shortest_normalisation() {
        let mut fs = FFFrameSync::default();
        ff_framesync_preinit(&mut fs);
        fs.nb_in = 3;
        fs.in_ = vec![FFFrameSyncIn::default(); 3];
        fs.in_[0].time_base = AVRational::new(1, 25);
        fs.in_[0].sync = 2;
        fs.in_[1].time_base = AVRational::new(1, 50);
        fs.in_[1].sync = 1;
        fs.in_[2].time_base = AVRational::new(1, 100);
        fs.in_[2].sync = 0;
        // repeatlast=0 -> pass, secondary inputs disabled
        fs.opt_repeatlast = 0;
        assert_eq!(ff_framesync_configure(&mut fs), 0);
        assert_eq!(fs.opt_eof_action, EOF_ACTION_PASS);
        assert_eq!(fs.in_[1].after, EXT_NULL);
        assert_eq!(fs.in_[1].sync, 0);
        assert_eq!(fs.in_[2].after, EXT_NULL);
        assert_eq!(fs.in_[2].sync, 0);
        assert_eq!(fs.time_base, AVRational::new(1, 25));
        assert_eq!(fs.sync_level, 2);
        assert_eq!(fs.in_[0].pts, AV_NOPTS_VALUE);
        assert_eq!(fs.in_[0].pts_next, AV_NOPTS_VALUE);
    }

    #[test]
    fn configure_impossible_time_base() {
        let mut fs = FFFrameSync::default();
        ff_framesync_preinit(&mut fs);
        fs.nb_in = 1;
        fs.in_ = vec![FFFrameSyncIn::default(); 1];
        // sync == 0 and no time base -> EINVAL
        assert_eq!(ff_framesync_configure(&mut fs), EINVAL);
    }

    #[test]
    fn pts_extrapolate_wraps() {
        let fs = FFFrameSync::default();
        assert_eq!(framesync_pts_extrapolate(&fs, 0, 41), 42);
        assert_eq!(framesync_pts_extrapolate(&fs, 0, i64::MAX), i64::MIN);
    }

    #[test]
    fn rescale_q_rnd_pass_minmax() {
        let tb = AVRational::new(1, 25);
        let out = AVRational::new(1, 1000);
        assert_eq!(
            av_rescale_q_rnd_raw(0, tb, out, AvRounding::NearInf.as_i32() | AvRounding::PASS_MINMAX),
            0
        );
        assert_eq!(
            av_rescale_q_rnd_raw(AV_NOPTS_VALUE, tb, out, AvRounding::NearInf.as_i32() | AvRounding::PASS_MINMAX),
            AV_NOPTS_VALUE
        );
        assert_eq!(
            av_rescale_q_rnd_raw(i64::MAX, tb, out, AvRounding::NearInf.as_i32() | AvRounding::PASS_MINMAX),
            i64::MAX
        );
        assert_eq!(av_rescale_q(25, tb, out), 1000);
    }
}
