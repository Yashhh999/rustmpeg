//! `libavfilter/f_streamselect.c` (FFmpeg release/9.1) — the `streamselect`
//! (video) and `astreamselect` (audio) filters.
//!
//! Clean-room 1:1 port of the upstream source.  The filters remap a dynamic
//! number of input streams onto a dynamic number of output streams: the
//! `inputs` option fixes the number of input pads, the `map` option (a
//! whitespace-separated list of input indexes, parsed with `strtol(..., 0)`)
//! fixes how many output pads are created and which input each output
//! forwards.  Both filters are `activate()`-driven and synchronize their
//! inputs with the generic `FFFrameSync` machinery (`framesync.c`), which is
//! ported here together with the filter because the crate's `framesync.rs`
//! module is still an empty stub and this file may not touch other files.
//!
//! # Mapping onto the local filter model
//!
//! The port targets [`crate::avfilter`], the crate's literal libavfilter
//! internal model (`AVFilterContext`/`AVFilterLink` behind
//! `Rc<RefCell<_>>`, `activate()` pull model, `ff_inlink_*`/`ff_filter_frame`
//! helpers).  Every upstream function is kept with the same name and the same
//! observable behaviour:
//!
//! * [`process_frame`], [`activate`], [`config_output`],
//!   [`parse_definition`], [`parse_mapping`], [`process_command`],
//!   [`init`], [`uninit`] are line-by-line ports of the static C functions.
//! * [`ff_framesync_preinit`], [`ff_framesync_init`],
//!   [`ff_framesync_configure`], [`ff_framesync_get_frame`],
//!   [`ff_framesync_activate`], [`ff_framesync_uninit`] are line-by-line
//!   ports of the `framesync.c` API used by the filter (the internal
//!   `framesync_advance` / `consume_from_fifos` / `framesync_inject_*` /
//!   `framesync_eof` / `framesync_sync_level_update` helpers are private).
//! * [`ff_vf_streamselect`] / [`ff_af_astreamselect`] build the `AVFilter`
//!   descriptors (`streamselect` / `astreamselect`), including the
//!   `AVOption` tables and `AVClass`es as metadata parity.
//!
//! # Private-data model (documented adaptation)
//!
//! Upstream keeps the whole `StreamSelectContext` (including the inline
//! `FFFrameSync fs`) in one `av_calloc`'d private struct addressed by
//! `AVOption.offset`, and `fs.opaque` points back at it.  The crate's
//! [`crate::avfilter`] models `priv_` as an `OptObject` (raw POD bytes + an
//! owned side map) which cannot host the `Vec`s of this context, and a
//! `RefCell` cannot be re-entered while the framesync (a field of the
//! context) is mutably borrowed.  This port therefore stores
//!
//! * `Rc<RefCell<StreamSelectContext>>` in `ctx.priv_` (the same trick as
//!   `buffersrc.rs`), and
//! * the framesync in a *separate* allocation
//!   `StreamSelectContext.fs: Rc<RefCell<FFFrameSync>>` whose
//!   `FFFrameSync.opaque` is a `Weak<RefCell<StreamSelectContext>>`
//!   back-pointer (breaking the C cycle `s <-> s->fs`).
//!
//! Consequences:
//!
//! * The `AVOption` tables / `AVClass`es are metadata parity only; offsets
//!   are computed with `offset_of!` on the Rust struct (which does not match
//!   the C layout).  Options are applied by [`streamselect_init_str`], which
//!   reuses the crate's `ff_filter_opt_parse` (identical `key=val:key=val`
//!   grammar, escaping and positional shorthand) and then applies the two
//!   known options through a real [`rustmpeg_util::opt::OptObject`] of the
//!   streamselect class (so the `inputs` integer goes through the exact
//!   `av_opt_set` expression-evaluation / range-check path) before running
//!   the filter's `init` callback, mirroring `avfilter_init_str` for this
//!   filter's options.  Generic options (`threads`, `enable`, ...) are not
//!   applied (same documented limit as `f_segment.rs`).
//! * [`streamselect_context`] is the canonical constructor: it runs
//!   `ff_filter_alloc` (which sets up the class, pads, `execute`, ...) and
//!   then installs the [`StreamSelectContext`] private object.
//! * `av_log` calls keep the exact upstream strings but pass a `None` log
//!   context (the C context is the private struct, which is not an
//!   `OptObject` here).
//! * `process_command`'s `args` is `&str`; the C `NULL`-args path
//!   (`parse_mapping(ctx, NULL)`) is reachable only by calling
//!   [`parse_mapping`] directly with `None`.
//!
//! # Integer exactness
//!
//! All arithmetic that C performs with `-fwrapv` uses `wrapping_*` here
//! (`framesync_pts_extrapolate`'s `pts + 1` and the
//! `pts_next - pts < pts - in->pts` comparison).  `strtol(map, &p, 0)` is
//! replicated by [`strtol_base0`] (glibc semantics: leading whitespace,
//! optional sign, `0x`/`0` base detection, saturation to `LONG_MAX` /
//! `LONG_MIN`, and the `int` truncation of the assigned result).  Timestamp
//! rescaling uses the crate's bit-exact `av_rescale_q` /
//! `av_rescale_rnd_raw` (the framesync inject path uses
//! `AV_ROUND_NEAR_INF | AV_ROUND_PASS_MINMAX`).
//!
//! # Documented limits
//!
//! * `ff_framesync_init` keeps upstream's always-on
//!   `av_assert0(parent->nb_outputs == 1)` as a Rust `assert!`.  Upstream
//!   release/9.1 therefore *aborts* when a multi-output `streamselect` graph
//!   is configured (the assert fires from `config_output`); the graph-level
//!   oracle only exercises single-output configurations, while the
//!   multi-output algorithm is exercised at the unit level by driving
//!   [`ff_framesync_activate`] directly (which, like the C functions, has no
//!   such assert).
//! * The graph scheduler is not exercised by this module; tests drive
//!   [`activate`] / [`ff_framesync_activate`] directly (see
//!   `tests/oracle_filter_f_streamselect.rs`).
//! * Allocation failures (`av_calloc`/`av_frame_clone`) are not modelled
//!   (Rust `Vec`/`av_frame_clone` are infallible / return `None`).
//! * Re-initialisation (`init` called twice) is not guarded, exactly like
//!   upstream.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use rustmpeg_util::error::{averror, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{av_frame_clone, AVFrame};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE};
use rustmpeg_util::mathematics::{av_rescale_q, av_rescale_rnd_raw, AvRounding};
use rustmpeg_util::opt::{
    av_opt_get, av_opt_get_int, av_opt_set, av_opt_set_defaults, AVClass, AVOption,
    AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_RUNTIME_PARAM,
    AV_OPT_FLAG_VIDEO_PARAM, AV_CLASS_STATE_INITIALIZED, AVDictionary, OptObject,
};
use rustmpeg_util::rational::{av_gcd_q, AVRational};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

use crate::avfilter::{
    ff_append_inpad_free_name, ff_append_outpad_free_name, ff_avfilter_link_set_in_status,
    ff_filter_alloc, ff_filter_frame, ff_filter_opt_parse, ff_filter_set_ready,
    ff_inlink_acknowledge_status, ff_inlink_consume_frame, ff_inlink_request_frame,
    ff_inlink_set_status, ff_outlink_frame_wanted, ff_outlink_get_status, AVFilter, AVFilterPad,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AVFILTER_FLAG_DYNAMIC_INPUTS,
    AVFILTER_FLAG_DYNAMIC_OUTPUTS, FilterContextRef, FilterLinkRef,
};

/// `AV_TIME_BASE` (libavutil/avutil.h).
const AV_TIME_BASE: i32 = 1_000_000;
/// `AV_TIME_BASE_Q` (`(AVRational){1, AV_TIME_BASE}`).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, AV_TIME_BASE);

/// `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS` (filters.h): the C macro combines
/// the SIZE and FORMAT bits; the crate exports the two bits separately.
const FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS: i32 =
    crate::avfilter::FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE
        | crate::avfilter::FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;

/// `FFERROR_NOT_READY` (filters.h).
const FFERROR_NOT_READY: i32 = rustmpeg_util::error::fferrtag(b'N', b'R', b'D', b'Y');

const ENOSYS: i32 = averror(38);
/// `AVERROR(EINVAL)` (the C `EINVAL` is the positive errno; `AVERROR`
/// negates it).
const EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = averror(12);

// ============================================================ framesync enums

/// `enum FFFrameSyncExtMode`.
pub const EXT_STOP: i32 = 0;
/// `enum FFFrameSyncExtMode`.
pub const EXT_NULL: i32 = 1;
/// `enum FFFrameSyncExtMode`.
pub const EXT_INFINITY: i32 = 2;

/// `enum FFFrameTSSyncMode`.
pub const TS_DEFAULT: i32 = 0;
/// `enum FFFrameTSSyncMode`.
pub const TS_NEAREST: i32 = 1;

/// `enum EOFAction`.
pub const EOF_ACTION_REPEAT: i32 = 0;
/// `enum EOFAction`.
pub const EOF_ACTION_ENDALL: i32 = 1;
/// `enum EOFAction`.
pub const EOF_ACTION_PASS: i32 = 2;

/// `enum { STATE_BOF, STATE_RUN, STATE_EOF }` (framesync.c).
const STATE_BOF: u8 = 0;
/// `enum { STATE_BOF, STATE_RUN, STATE_EOF }` (framesync.c).
const STATE_RUN: u8 = 1;
/// `enum { STATE_BOF, STATE_RUN, STATE_EOF }` (framesync.c).
const STATE_EOF: u8 = 2;

// ============================================================ StreamSelectContext

/// `StreamSelectContext` (f_streamselect.c).
///
/// Field order matches upstream.  `class` is kept for fidelity; the crate
/// stores the `AVClass` on the `AVFilter` (see the module docs).  `fs` is a
/// separate allocation (see the module docs); upstream has it inline.
#[derive(Debug, Default)]
pub struct StreamSelectContext {
    /// `const AVClass *class` (unused; metadata only).
    pub class: Option<AVClass>,
    /// `int nb_inputs`.
    pub nb_inputs: i32,
    /// `char *map_str` (`map` option).
    pub map_str: Option<String>,
    /// `int *map` (C heap array; `None` until `parse_mapping` succeeds).
    pub map: Option<Vec<i32>>,
    /// `int nb_map`.
    pub nb_map: i32,
    /// `int is_audio`.
    pub is_audio: i32,
    /// `int64_t *last_pts` (C heap array, zeroed like `av_calloc`).
    pub last_pts: Vec<i64>,
    /// `AVFrame **frames` (C heap array of NULLs; scratch for `process_frame`).
    pub frames: Vec<Option<AVFrame>>,
    /// `FFFrameSync fs` (separate allocation; see the module docs).
    pub fs: Rc<RefCell<FFFrameSync>>,
}

// ============================================================ priv accessors

/// The private [`StreamSelectContext`] handle stored in `ctx.priv_`.
fn priv_rc(ctx: &FilterContextRef) -> Rc<RefCell<StreamSelectContext>> {
    let c = ctx.borrow();
    c.priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<Rc<RefCell<StreamSelectContext>>>())
        .cloned()
        .expect("streamselect private data")
}

/// Short immutable borrow of the [`StreamSelectContext`] private object.
fn ss_read<T>(ctx: &FilterContextRef, f: impl FnOnce(&StreamSelectContext) -> T) -> T {
    let s = priv_rc(ctx);
    let s = s.borrow();
    f(&s)
}

/// Short mutable borrow of the [`StreamSelectContext`] private object.
fn ss_write<T>(ctx: &FilterContextRef, f: impl FnOnce(&mut StreamSelectContext) -> T) -> T {
    let s = priv_rc(ctx);
    let mut s = s.borrow_mut();
    f(&mut s)
}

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
/// `opaque` is the filter's [`StreamSelectContext`] back-pointer (upstream
/// `void *`); `on_event` is the upstream function pointer.  Both are
/// `Option` because the C struct is zero-initialised before
/// [`ff_framesync_init`].
#[derive(Debug, Default)]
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
    /// `void *opaque` (the [`StreamSelectContext`]).
    pub opaque: Option<Weak<RefCell<StreamSelectContext>>>,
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

/// `framesync_options[]` (framesync.c) — metadata parity.
#[must_use]
pub fn framesync_options() -> Vec<AVOption> {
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
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::constant(
            "endall",
            "End both streams.",
            "eof_action",
            i64::from(EOF_ACTION_ENDALL),
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::constant(
            "pass",
            "Pass through the main input.",
            "eof_action",
            i64::from(EOF_ACTION_PASS),
        )
        .range(0.0, 0.0)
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
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::constant(
            "nearest",
            "Frame from secondary input with the absolute nearest timestamp to the primary input frame",
            "ts_sync_mode",
            i64::from(TS_NEAREST),
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    ]
}

/// `ff_framesync_class` (framesync.c) — metadata parity.
#[must_use]
pub fn framesync_class() -> AVClass {
    AVClass {
        class_name: "framesync",
        item_name: None,
        option: framesync_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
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
    fs.class = Some(framesync_class());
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
                fs.in_[i].frame = fs.in_[i].frame_next.take();
                fs.in_[i].pts = fs.in_[i].pts_next;
                fs.in_[i].pts_next = AV_NOPTS_VALUE;
                fs.in_[i].have_next = 0;
                fs.in_[i].state = if fs.in_[i].frame.is_some() {
                    STATE_RUN
                } else {
                    STATE_EOF
                };
                if fs.in_[i].sync == fs.sync_level && fs.in_[i].frame.is_some() {
                    fs.frame_ready = 1;
                }
                if fs.in_[i].state == STATE_EOF && fs.in_[i].after == EXT_STOP {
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

/// `av_rescale_q_rnd(a, bq, cq, rnd)` with a raw rounding mode (PASS_MINMAX
/// flag allowed), matching the C macro expansion.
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
            framesync_pts_extrapolate(
                fs,
                in_idx,
                fs.in_[in_idx as usize].pts,
            )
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
            return FFERROR_NOT_READY;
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
    let ret = ff_outlink_get_status(&out0);
    if ret != 0 {
        let nb_inputs = ctx.borrow().nb_inputs;
        for i in 0..nb_inputs as usize {
            let inlink = ctx
                .borrow()
                .inputs
                .get(i)
                .and_then(|l| l.clone())
                .expect("framesync input link");
            ff_inlink_set_status(&inlink, ret);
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

// ============================================================ process_frame

/// `static int process_frame(FFFrameSync *fs)`.
///
/// The C code keeps the borrowed input frames in `s->frames` across the
/// event; this port uses a local `Vec` (the frames are only read within the
/// call and `ff_framesync_get_frame(..., 0)` never transfers ownership).
pub fn process_frame(fs: &mut FFFrameSync) -> i32 {
    let ctx = fs.parent.as_ref().expect("framesync parent").clone();
    let s_rc = fs
        .opaque
        .as_ref()
        .and_then(Weak::upgrade)
        .expect("streamselect opaque");
    let nb_inputs = ctx.borrow().nb_inputs;

    let mut in_frames: Vec<Option<AVFrame>> = vec![None; nb_inputs as usize];
    for i in 0..nb_inputs as usize {
        let ret = ff_framesync_get_frame(fs, i as u32, &mut in_frames[i], 0);
        if ret < 0 {
            return ret;
        }
    }

    let mut ret: i32 = 0;
    let mut have_out = false;
    let (nb_map, is_audio, map) = {
        let s = s_rc.borrow();
        (s.nb_map, s.is_audio, s.map.clone().expect("streamselect map"))
    };
    for j in 0..nb_inputs as usize {
        for i in 0..nb_map as usize {
            let outl = ctx
                .borrow()
                .outputs
                .get(i)
                .and_then(|o| o.clone())
                .expect("streamselect output link");
            if map[i] == j as i32 {
                let in_pts = in_frames[j].as_ref().expect("input frame").pts;

                if is_audio != 0
                    && s_rc.borrow().last_pts[j] == in_pts
                    && outl.borrow().frame_count_in > 0
                {
                    continue;
                }
                let mut out = av_frame_clone(in_frames[j].as_ref().expect("input frame"))
                    .expect("av_frame_clone");

                let (fs_pts, fs_tb) = (fs.pts, fs.time_base);
                let out_tb = outl.borrow().time_base;
                out.pts = av_rescale_q(fs_pts, fs_tb, out_tb);
                s_rc.borrow_mut().last_pts[j] = in_pts;
                ret = ff_filter_frame(&outl, out);
                have_out = true;
                if ret < 0 {
                    return ret;
                }
            }
        }
    }

    if !have_out {
        ff_filter_set_ready(&ctx, 100);
    }
    ret
}

// ============================================================ activate

/// `static int activate(AVFilterContext *ctx)`.
pub fn activate(ctx: &FilterContextRef) -> i32 {
    let fs = ss_read(ctx, |s| Rc::clone(&s.fs));
    let mut fs = fs.borrow_mut();
    ff_framesync_activate(&mut fs)
}

// ============================================================ config_output

/// `static int config_output(AVFilterLink *outlink)`.
pub fn config_output(outlink: &FilterLinkRef) -> i32 {
    let ctx = {
        let l = outlink.borrow();
        l.src.as_ref().and_then(|s| s.upgrade())
    }
    .expect("outlink src");
    let outlink_idx = outlink.borrow().srcpad;
    let s_rc = priv_rc(&ctx);
    let inlink_idx = {
        let s = s_rc.borrow();
        s.map.as_ref().expect("streamselect map")[outlink_idx]
    };
    let inlink = ctx
        .borrow()
        .inputs
        .get(inlink_idx as usize)
        .and_then(|l| l.clone())
        .expect("streamselect input link");

    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "config output link {outlink_idx} with settings from input link {inlink_idx}\n"
        ),
    );

    // Copy the type out first: `match outlink.borrow().type_ { .. }` would
    // hold the RefCell borrow across the arms and deadlock the borrow_mut().
    let out_type = outlink.borrow().type_;
    match out_type {
        AVMEDIA_TYPE_VIDEO => {
            let (w, h, sar, fr) = {
                let il = inlink.borrow();
                (il.w, il.h, il.sample_aspect_ratio, il.frame_rate)
            };
            let mut ol = outlink.borrow_mut();
            ol.w = w;
            ol.h = h;
            ol.sample_aspect_ratio = sar;
            ol.frame_rate = fr;
        }
        AVMEDIA_TYPE_AUDIO => {
            let (sr, nb) = {
                let il = inlink.borrow();
                (il.sample_rate, il.ch_layout.nb_channels)
            };
            let mut ol = outlink.borrow_mut();
            ol.sample_rate = sr;
            ol.ch_layout.nb_channels = nb;
        }
        _ => {}
    }

    {
        let (tb, fmt) = {
            let il = inlink.borrow();
            (il.time_base, il.format)
        };
        let mut ol = outlink.borrow_mut();
        ol.time_base = tb;
        ol.format = fmt;
    }

    // if (s->fs.opaque == s) return 0;
    {
        let s = s_rc.borrow();
        let fs = s.fs.borrow();
        let already = fs
            .opaque
            .as_ref()
            .is_some_and(|w| Weak::as_ptr(w) == Rc::as_ptr(&s_rc));
        if already {
            return 0;
        }
    }

    let fs_rc = Rc::clone(&s_rc.borrow().fs);
    let mut fs = fs_rc.borrow_mut();
    let nb_inputs = ctx.borrow().nb_inputs;
    let ret = ff_framesync_init(&mut fs, &ctx, nb_inputs as u32);
    if ret < 0 {
        return ret;
    }

    for i in 0..nb_inputs as usize {
        let tb = ctx
            .borrow()
            .inputs
            .get(i)
            .and_then(|l| l.clone())
            .expect("streamselect input link")
            .borrow()
            .time_base;
        fs.in_[i].time_base = tb;
        fs.in_[i].sync = 1;
        fs.in_[i].before = EXT_STOP;
        fs.in_[i].after = EXT_STOP;
    }
    fs.opaque = Some(Rc::downgrade(&s_rc));
    fs.on_event = Some(process_frame);

    // s->frames = av_calloc(ctx->nb_inputs, sizeof(*s->frames));
    s_rc.borrow_mut().frames = vec![None; nb_inputs as usize];

    ff_framesync_configure(&mut fs)
}

// ============================================================ parse_definition

/// `static int parse_definition(AVFilterContext *ctx, int nb_pads, int is_input, int is_audio)`.
pub fn parse_definition(
    ctx: &FilterContextRef,
    nb_pads: i32,
    is_input: i32,
    is_audio: i32,
) -> i32 {
    let padtype = if is_input != 0 { "in" } else { "out" };
    let type_ = if is_audio != 0 {
        AVMEDIA_TYPE_AUDIO
    } else {
        AVMEDIA_TYPE_VIDEO
    };

    for i in 0..nb_pads {
        // AVFilterPad pad = { 0 };
        // pad.type = is_audio ? AVMEDIA_TYPE_AUDIO : AVMEDIA_TYPE_VIDEO;
        // pad.name = av_asprintf("%sput%d", padtype, i);
        let mut pad = AVFilterPad {
            name: Some(format!("{padtype}put{i}")),
            type_,
            ..Default::default()
        };

        av_log(None, AV_LOG_DEBUG, &format!("Add {padtype} pad {}\n", pad.name.as_deref().unwrap_or_default()));

        let ret = if is_input != 0 {
            ff_append_inpad_free_name(ctx, &pad)
        } else {
            pad.config_props = Some(config_output);
            ff_append_outpad_free_name(ctx, &pad)
        };
        if ret < 0 {
            return ret;
        }
    }

    0
}

// ============================================================ parse_mapping

/// `strtol(s, &endptr, 0)` — glibc semantics.
///
/// Returns `(value, consumed)`: `value` is the saturated `long` result and
/// `consumed` is the number of bytes the end pointer advanced.  `consumed ==
/// 0` means no conversion was performed (the C end pointer is then the
/// *original* `s`, not the whitespace-skipped one).  The caller truncates
/// `value` to `int` exactly like the C assignment `const int n = strtol(...)`.
fn strtol_base0(s: &str) -> (i64, usize) {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }

    // Base detection (base 0): "0x"/"0X" + hex digit -> 16, leading "0" -> 8,
    // otherwise 10.  The leading '0' itself is an octal digit.
    let mut base: u32 = 10;
    if i < b.len() && b[i] == b'0' {
        if i + 2 < b.len()
            && (b[i + 1] == b'x' || b[i + 1] == b'X')
            && b[i + 2].is_ascii_hexdigit()
        {
            base = 16;
            i += 2;
        } else {
            base = 8;
        }
    }

    let mut v: i64 = 0;
    let mut overflow = false;
    let mut ndigits = 0usize;
    while i < b.len() {
        let d = match b[i] {
            c @ b'0'..=b'9' => u32::from(c - b'0'),
            c @ b'a'..=b'f' => u32::from(c - b'a' + 10),
            c @ b'A'..=b'F' => u32::from(c - b'A' + 10),
            _ => break,
        };
        if d >= base {
            break;
        }
        match v
            .checked_mul(i64::from(base))
            .and_then(|x| x.checked_add(i64::from(d)))
        {
            Some(x) => v = x,
            None => overflow = true,
        }
        ndigits += 1;
        i += 1;
    }

    if ndigits == 0 {
        return (0, 0);
    }
    let val = if overflow {
        if neg {
            i64::MIN
        } else {
            i64::MAX
        }
    } else if neg {
        -v
    } else {
        v
    };
    (val, i)
}

/// `static int parse_mapping(AVFilterContext *ctx, const char *map)`.
pub fn parse_mapping(ctx: &FilterContextRef, map: Option<&str>) -> i32 {
    let s_rc = priv_rc(ctx);
    let Some(map) = map else {
        av_log(None, AV_LOG_ERROR, "mapping definition is not set\n");
        return EINVAL;
    };

    let nb_inputs = s_rc.borrow().nb_inputs;
    let ctx_nb_inputs = ctx.borrow().nb_inputs as i32;
    let ctx_nb_outputs = ctx.borrow().nb_outputs as i32;

    // new_map = av_calloc(s->nb_inputs, sizeof(*new_map));
    let mut new_map: Vec<i32> = vec![0; nb_inputs.max(0) as usize];
    let mut new_nb_map: i32 = 0;

    let mut rest = map;
    loop {
        // const int n = strtol(map, &p, 0);
        let (n_long, consumed) = strtol_base0(rest);
        av_log(
            None,
            AV_LOG_DEBUG,
            &format!("n={n_long} map={rest:?}\n"),
        );
        if consumed == 0 {
            break;
        }
        rest = &rest[consumed..];
        let n = n_long as i32;

        if new_nb_map >= nb_inputs {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Unable to map more than the {nb_inputs} input pads available\n"),
            );
            return EINVAL;
        }

        if n < 0 || n >= ctx_nb_inputs {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Input stream index {n} doesn't exist (there is only {nb_inputs} input streams defined)\n"
                ),
            );
            return EINVAL;
        }

        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!("Map input stream {n} to output stream {new_nb_map}\n"),
        );
        new_map[new_nb_map as usize] = n;
        new_nb_map += 1;
    }

    if new_nb_map == 0 || new_nb_map > ctx_nb_outputs {
        av_log(None, AV_LOG_ERROR, "invalid mapping\n");
        return EINVAL;
    }

    // av_freep(&s->map);
    // s->map = new_map;
    // s->nb_map = new_nb_map;
    {
        let mut s = s_rc.borrow_mut();
        s.map = Some(new_map);
        s.nb_map = new_nb_map;
    }

    av_log(None, AV_LOG_VERBOSE, &format!("{new_nb_map} map set\n"));

    0
}

// ============================================================ process_command

/// `static int process_command(AVFilterContext *ctx, const char *cmd, const char *args, char *res, int res_len, int flags)`.
pub fn process_command(
    ctx: &FilterContextRef,
    cmd: &str,
    args: &str,
    _res: Option<&mut [u8]>,
    _res_len: i32,
    _flags: i32,
) -> i32 {
    if cmd == "map" {
        let ret = parse_mapping(ctx, Some(args));

        if ret < 0 {
            return ret;
        }
        return 0;
    }
    ENOSYS
}

// ============================================================ init / uninit

/// `static av_cold int init(AVFilterContext *ctx)`.
pub fn init(ctx: &FilterContextRef) -> i32 {
    let filter_name = ctx.borrow().filter.name;
    if filter_name == "astreamselect" {
        ss_write(ctx, |s| s.is_audio = 1);
    }

    let map_str = ss_read(ctx, |s| s.map_str.clone());
    let mut nb_outputs: i32 = 0;
    if let Some(mut map) = map_str.as_deref() {
        loop {
            let (_n, consumed) = strtol_base0(map);
            if consumed == 0 {
                break;
            }
            nb_outputs += 1;
            map = &map[consumed..];
        }
    }

    let nb_inputs = ss_read(ctx, |s| s.nb_inputs);
    // s->last_pts = av_calloc(s->nb_inputs, sizeof(*s->last_pts));
    ss_write(ctx, |s| s.last_pts = vec![0; nb_inputs.max(0) as usize]);

    let is_audio = ss_read(ctx, |s| s.is_audio);
    let ret = parse_definition(ctx, nb_inputs, 1, is_audio);
    let ret = if ret < 0 {
        ret
    } else {
        parse_definition(ctx, nb_outputs, 0, is_audio)
    };
    if ret < 0 {
        return ret;
    }

    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("Configured with {nb_inputs} inpad and {nb_outputs} outpad\n"),
    );

    parse_mapping(ctx, map_str.as_deref())
}

/// `static av_cold void uninit(AVFilterContext *ctx)`.
pub fn uninit(ctx: &FilterContextRef) {
    let s_rc = priv_rc(ctx);
    let fs_rc = Rc::clone(&s_rc.borrow().fs);
    {
        let mut s = s_rc.borrow_mut();
        // av_freep(&s->last_pts);
        s.last_pts.clear();
        // av_freep(&s->map);
        s.map = None;
        // av_freep(&s->frames);
        s.frames.clear();
    }
    // ff_framesync_uninit(&s->fs);
    let mut fs = fs_rc.borrow_mut();
    ff_framesync_uninit(&mut fs);
}

// ============================================================ AVOptions

/// `streamselect_options[]`.
#[must_use]
pub fn streamselect_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    let tflags = flags | AV_OPT_FLAG_RUNTIME_PARAM;
    vec![
        AVOption::int(
            "inputs",
            "number of input streams",
            core::mem::offset_of!(StreamSelectContext, nb_inputs),
            2,
        )
        .range(2.0, i32::MAX as f64)
        .flags_bits(flags),
        AVOption::string(
            "map",
            "input indexes to remap to outputs",
            core::mem::offset_of!(StreamSelectContext, map_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(tflags),
    ]
}

/// `streamselect_class` (`AVFILTER_DEFINE_CLASS_EXT(streamselect, "(a)streamselect", ...)`).
#[must_use]
pub fn streamselect_class() -> AVClass {
    AVClass {
        class_name: "(a)streamselect",
        item_name: None,
        option: streamselect_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

// ============================================================ FFFilter

/// `ff_vf_streamselect` (`const FFFilter ff_vf_streamselect`).
///
/// Built fresh on each call because `AVFilter` owns `Vec`s (the C object is
/// a static const).
#[must_use]
pub fn ff_vf_streamselect() -> AVFilter {
    AVFilter {
        name: "streamselect",
        description: Some("Select video streams"),
        inputs: Vec::new(),
        outputs: Vec::new(),
        priv_class: Some(streamselect_class()),
        flags: AVFILTER_FLAG_DYNAMIC_INPUTS | AVFILTER_FLAG_DYNAMIC_OUTPUTS,
        init: Some(init),
        process_command: Some(process_command),
        uninit: Some(uninit),
        activate: Some(activate),
        priv_size: core::mem::size_of::<StreamSelectContext>(),
        flags_internal: FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS,
        ..Default::default()
    }
}

/// `ff_af_astreamselect` (`const FFFilter ff_af_astreamselect`).
#[must_use]
pub fn ff_af_astreamselect() -> AVFilter {
    AVFilter {
        name: "astreamselect",
        description: Some("Select audio streams"),
        inputs: Vec::new(),
        outputs: Vec::new(),
        priv_class: Some(streamselect_class()),
        flags: AVFILTER_FLAG_DYNAMIC_INPUTS | AVFILTER_FLAG_DYNAMIC_OUTPUTS,
        init: Some(init),
        process_command: Some(process_command),
        uninit: Some(uninit),
        activate: Some(activate),
        priv_size: core::mem::size_of::<StreamSelectContext>(),
        flags_internal: 0,
        ..Default::default()
    }
}

// ============================================================ construction

/// Allocate a streamselect (`audio = false`) / astreamselect (`audio = true`)
/// filter context with a fresh [`StreamSelectContext`] private object.
///
/// This is the canonical constructor: `ff_filter_alloc` sets up the class,
/// input pads, `execute` and threading fields; the private object is then
/// replaced with the plain [`StreamSelectContext`] (see the module docs).
#[must_use]
pub fn streamselect_context(audio: bool) -> FilterContextRef {
    let filter = if audio {
        ff_af_astreamselect()
    } else {
        ff_vf_streamselect()
    };
    let ctx = ff_filter_alloc(Some(&filter), None).expect("streamselect filter alloc");
    ctx.borrow_mut().priv_ =
        Some(Box::new(Rc::new(RefCell::new(StreamSelectContext::default()))));
    ctx
}

/// `avfilter_init_str(ctx, args)` restricted to this filter's two options
/// (`inputs`, `map`).
///
/// Reuses `ff_filter_opt_parse` for the exact upstream `key=val:key=val`
/// grammar (escaping, positional shorthand), applies the known options
/// through a real [`OptObject`] of the streamselect class (so `inputs`
/// goes through the exact `av_opt_set` expression-evaluation / range-check
/// path), runs the filter's `init` callback, and only then reports unknown
/// options — the same order as `avfilter_init_dict` + `avfilter_init_str`.
/// Generic options (`threads`, `enable`, ...) are not applied (documented
/// limit, same as `f_segment.rs`).
pub fn streamselect_init_str(ctx: &FilterContextRef, args: &str) -> i32 {
    let priv_class = ctx.borrow().filter.priv_class.clone();
    let mut options: Option<AVDictionary> = None;
    let mut ret = ff_filter_opt_parse(None, priv_class.as_ref(), &mut options, args);
    if ret < 0 {
        return ret;
    }

    // av_opt_set_dict2(ctx, options, AV_OPT_SEARCH_CHILDREN): apply the known
    // options to a scratch OptObject of the private class, keep the unknown
    // ones for the final "No such option" report.
    let mut obj = OptObject::with_size(
        std::sync::Arc::new(streamselect_class()),
        core::mem::size_of::<StreamSelectContext>(),
    );
    av_opt_set_defaults(&mut obj);
    let mut unknown: Vec<String> = Vec::new();
    if let Some(dict) = options.as_ref() {
        let entries: Vec<(String, Option<String>)> = dict
            .entries()
            .iter()
            .map(|e| (e.key.clone(), e.value.clone()))
            .collect();
        for (key, value) in entries {
            match key.as_str() {
                "inputs" | "map" => {
                    let ret = av_opt_set(&mut obj, &key, value.as_deref(), 0);
                    if ret == AVERROR_OPTION_NOT_FOUND {
                        unknown.push(key);
                    } else if ret < 0 {
                        return ret;
                    }
                }
                _ => unknown.push(key),
            }
        }
    }
    let inputs = av_opt_get_int(&obj, "inputs", 0).unwrap_or(2);
    let mut map: Option<String> = None;
    let _ = av_opt_get(&obj, "map", 0, &mut map);
    {
        let s = priv_rc(ctx);
        let mut s = s.borrow_mut();
        s.nb_inputs = inputs as i32;
        s.map_str = map;
    }

    // filter->init (runs even when unknown options are present, like C).
    let init = ctx.borrow().filter.init.expect("streamselect init");
    ret = init(ctx);
    if ret < 0 {
        return ret;
    }

    if let Some(key) = unknown.first() {
        av_log(None, AV_LOG_ERROR, &format!("No such option: {key}.\n"));
        return AVERROR_OPTION_NOT_FOUND;
    }

    ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;
    ret
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strtol_edges() {
        // (value, consumed)
        let cases: &[(&str, i64, usize)] = &[
            ("0", 0, 1),
            ("1", 1, 1),
            ("  12", 12, 4),
            ("+7", 7, 2),
            ("-7", -7, 2),
            ("0x10", 16, 4),
            ("0X1f", 31, 4),
            ("010", 8, 3),
            ("08", 0, 1),
            ("0x", 0, 1),
            ("abc", 0, 0),
            ("  abc", 0, 0),
            ("+abc", 0, 0),
            ("", 0, 0),
            ("  ", 0, 0),
            ("0 1", 0, 1),
            ("9223372036854775807", i64::MAX, 19),
            ("9223372036854775808", i64::MAX, 19),
            ("-9223372036854775808", i64::MIN, 20),
            ("-9223372036854775809", i64::MIN, 20),
            ("0x7fffffffffffffff", i64::MAX, 18),
            ("0x8000000000000000", i64::MAX, 18),
            ("1 2", 1, 1),
        ];
        for &(s, v, c) in cases {
            assert_eq!(strtol_base0(s), (v, c), "strtol({s:?})");
        }
        // int truncation of the assigned result
        assert_eq!(strtol_base0("0x100000001").0 as i32, 1);
        assert_eq!(strtol_base0("4294967297").0 as i32, 1);
        assert_eq!(strtol_base0("2147483648").0 as i32, i32::MIN);
    }

    #[test]
    fn metadata() {
        let vf = ff_vf_streamselect();
        let af = ff_af_astreamselect();
        assert_eq!(vf.name, "streamselect");
        assert_eq!(vf.description, Some("Select video streams"));
        assert_eq!(
            vf.flags,
            AVFILTER_FLAG_DYNAMIC_INPUTS | AVFILTER_FLAG_DYNAMIC_OUTPUTS
        );
        assert_eq!(vf.flags_internal, FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS);
        assert_eq!(af.name, "astreamselect");
        assert_eq!(af.description, Some("Select audio streams"));
        assert_eq!(af.flags_internal, 0);
        assert_eq!(vf.inputs.len(), 0);
        assert_eq!(vf.outputs.len(), 0);
        assert_eq!(vf.priv_class.as_ref().unwrap().class_name, "(a)streamselect");
        assert_eq!(streamselect_options().len(), 2);
        assert_eq!(framesync_options().len(), 9);
        assert_eq!(framesync_class().class_name, "framesync");
    }

    #[test]
    fn init_pads_and_map() {
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map=0 1"), 0);
        let s_rc = priv_rc(&ctx);
        let s = s_rc.borrow();
        assert_eq!(s.nb_inputs, 2);
        assert_eq!(s.nb_map, 2);
        assert_eq!(s.map.as_deref(), Some(&[0, 1][..]));
        assert_eq!(s.is_audio, 0);
        assert_eq!(s.last_pts, vec![0, 0]);
        assert_eq!(s.frames.len(), 0); // config_output allocates it
        let c = ctx.borrow();
        assert_eq!(c.nb_inputs, 2);
        assert_eq!(c.nb_outputs, 2);
        assert_eq!(c.input_pads[0].name.as_deref(), Some("input0"));
        assert_eq!(c.input_pads[1].name.as_deref(), Some("input1"));
        assert_eq!(c.output_pads[0].name.as_deref(), Some("output0"));
        assert_eq!(c.output_pads[1].name.as_deref(), Some("output1"));
        assert_eq!(c.input_pads[0].type_, AVMEDIA_TYPE_VIDEO);
        assert!(c.output_pads[0].config_props.is_some());
    }

    #[test]
    fn init_audio() {
        let ctx = streamselect_context(true);
        assert_eq!(streamselect_init_str(&ctx, "inputs=3:map=2 0 1"), 0);
        let s_rc = priv_rc(&ctx);
        let s = s_rc.borrow();
        assert_eq!(s.is_audio, 1);
        assert_eq!(s.nb_inputs, 3);
        assert_eq!(s.nb_map, 3);
        assert_eq!(s.map.as_deref(), Some(&[2, 0, 1][..]));
        let c = ctx.borrow();
        assert_eq!(c.input_pads[0].type_, AVMEDIA_TYPE_AUDIO);
        assert_eq!(c.output_pads[0].type_, AVMEDIA_TYPE_AUDIO);
    }

    #[test]
    fn init_errors() {
        // no map
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2"), EINVAL);
        // empty map
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map="), EINVAL);
        // comma is not a separator: "0,1" parses as a single 0
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map=0,1"), 0);
        let s_rc = priv_rc(&ctx);
        assert_eq!(s_rc.borrow().nb_map, 1);
        // too many entries
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map=0 1 0"), EINVAL);
        // out of range
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map=2"), EINVAL);
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map=-1"), EINVAL);
        // inputs below the minimum
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=1:map=0"), EINVAL);
        // unknown option (init runs first and fails on the missing map)
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "bogus=1"), EINVAL);
        // unknown option after a valid init
        let ctx = streamselect_context(false);
        assert_eq!(
            streamselect_init_str(&ctx, "inputs=2:map=0:bogus=1"),
            AVERROR_OPTION_NOT_FOUND
        );
        // expression-valued inputs
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=1+1:map=0"), 0);
        let s_rc = priv_rc(&ctx);
        assert_eq!(s_rc.borrow().nb_inputs, 2);
        // bad expression
        let ctx = streamselect_context(false);
        assert!(streamselect_init_str(&ctx, "inputs=abc:map=0") < 0);
    }

    #[test]
    fn parse_mapping_direct() {
        let ctx = streamselect_context(false);
        {
            let mut c = ctx.borrow_mut();
            c.nb_inputs = 2;
            c.nb_outputs = 2;
        }
        ss_write(&ctx, |s| s.nb_inputs = 2);
        assert_eq!(parse_mapping(&ctx, None), EINVAL);
        assert_eq!(parse_mapping(&ctx, Some("")), EINVAL);
        assert_eq!(parse_mapping(&ctx, Some("0")), 0);
        assert_eq!(priv_rc(&ctx).borrow().nb_map, 1);
        assert_eq!(parse_mapping(&ctx, Some("1 0")), 0);
        assert_eq!(
            priv_rc(&ctx).borrow().map.as_deref(),
            Some(&[1, 0][..])
        );
        assert_eq!(parse_mapping(&ctx, Some("0 0 0")), EINVAL);
        assert_eq!(parse_mapping(&ctx, Some("abc")), EINVAL);
        assert_eq!(parse_mapping(&ctx, Some("0 abc")), 0);
        assert_eq!(priv_rc(&ctx).borrow().nb_map, 1);
        assert_eq!(parse_mapping(&ctx, Some("0x1 0x0")), 0);
        assert_eq!(
            priv_rc(&ctx).borrow().map.as_deref(),
            Some(&[1, 0][..])
        );
    }

    #[test]
    fn process_command_map() {
        let ctx = streamselect_context(false);
        assert_eq!(streamselect_init_str(&ctx, "inputs=2:map=0 1"), 0);
        assert_eq!(process_command(&ctx, "map", "1 0", None, 0, 0), 0);
        assert_eq!(
            priv_rc(&ctx).borrow().map.as_deref(),
            Some(&[1, 0][..])
        );
        assert_eq!(process_command(&ctx, "map", "bad", None, 0, 0), EINVAL);
        assert_eq!(process_command(&ctx, "bogus", "", None, 0, 0), ENOSYS);
        // failed command leaves the previous map intact
        assert_eq!(
            priv_rc(&ctx).borrow().map.as_deref(),
            Some(&[1, 0][..])
        );
    }
}
