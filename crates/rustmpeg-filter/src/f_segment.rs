//! `libavfilter/f_segment.c` (FFmpeg release/9.1) — the `segment` (video) and
//! `asegment` (audio) filters.
//!
//! Clean-room 1:1 port of the upstream source.  The filters split a single
//! input stream into a dynamic number of output streams: the split points are
//! given either as frame numbers / sample counts (`frames=` / `samples=`) or
//! as timestamps (`timestamps=`, parsed with `av_parse_time` and rescaled from
//! `AV_TIME_BASE_Q` to the input link time base in `config_input`).  A `+`
//! prefix on a split point makes it relative to the previous point.  The last
//! split point is implicitly `INT64_MAX`, so the final output always collects
//! the tail of the stream.
//!
//! # Mapping onto the local filter model
//!
//! The port targets [`crate::avfilter`], the crate's literal libavfilter
//! internal model (`AVFilterContext`/`AVFilterLink` behind
//! `Rc<RefCell<_>>`, `activate()` pull model, `ff_inlink_*`/`ff_filter_frame`
//! helpers).  Every upstream function is kept with the same name and the same
//! observable behaviour:
//!
//! * [`count_points`], [`parse_points`], [`init`], [`config_input`],
//!   [`current_segment_finished`], [`activate`], [`uninit`], [`video_init`],
//!   [`audio_init`] are line-by-line ports of the static C functions.
//! * [`ff_vf_segment`] / [`ff_af_asegment`] build the `AVFilter` descriptors
//!   (`segment` / `asegment`), including the `AVOption` tables and
//!   `AVClass`es as metadata parity.
//!
//! # Private-data model (documented adaptation)
//!
//! Upstream keeps the whole `SegmentContext` (including the heap
//! `int64_t *points` array) in one `av_calloc`'d private struct addressed by
//! `AVOption.offset`.  The crate's [`crate::avfilter`] models `priv_` as an
//! `OptObject` (raw POD bytes + an owned side map) which cannot host the
//! `Vec<i64>` points array, so this port stores a plain [`SegmentContext`]
//! in `priv_` instead (same trick as `buffersrc.rs`).  Consequences:
//!
//! * The `AVOption` tables / `AVClass`es are metadata parity only; offsets
//!   are computed with `offset_of!` on the Rust struct (which does not match
//!   the C layout).  Options are applied by [`segment_init_str`], which
//!   reuses the crate's `ff_filter_opt_parse` (identical `key=val:key=val`
//!   grammar, escaping and positional shorthand) and then calls the filter's
//!   `init` callback, mirroring `avfilter_init_str` for this filter's two
//!   string options.  Generic options (`threads`, `enable`, ...) are not
//!   applied.
//! * [`segment_context`] is the canonical constructor: it runs
//!   `ff_filter_alloc` (which sets up the class, pads, `execute`, ...) and
//!   then installs the [`SegmentContext`] private object.
//! * `av_log` calls keep the exact upstream strings but pass a `None` log
//!   context (the C context is the private struct, which is not an
//!   `OptObject` here).
//!
//! # Integer exactness
//!
//! All arithmetic that C performs with `-fwrapv` uses `wrapping_*` here
//! (`points[i] += ref`, `current_point++`, `sample_count_out - nb_samples`,
//! `frame_count_out - 1`, the point counter).  `sscanf("%" SCNd64)` is
//! replicated by [`sscanf_i64`] (leading whitespace, optional sign, digit
//! run, saturating on overflow exactly like glibc `strtoll`).  Timestamp
//! rescaling uses the crate's bit-exact `av_rescale_q`.
//!
//! # Documented limits
//!
//! * The graph scheduler is not exercised by this module; tests drive
//!   [`activate`] directly (see `tests/oracle_filter_f_segment.rs`).
//! * `uninit` clears the points `Vec`; the memory is freed with the private
//!   object anyway (no leak), mirroring `av_freep(&s->points)`.
//! * Re-initialisation (`init` called twice) is not guarded, exactly like
//!   upstream (which would leak the first points array).

use rustmpeg_util::avstring::av_strtok;use rustmpeg_util::error::{averror, AVERROR_BUG, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::opt::{
    AVClass, AVOption, AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_FILTERING_PARAM,
    AV_OPT_FLAG_VIDEO_PARAM, AVDictionary, AV_CLASS_STATE_INITIALIZED,
};
use rustmpeg_util::parseutils::av_parse_time;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

use crate::avfilter::{
    av_make_q, ff_append_outpad_free_name, ff_avfilter_link_set_in_status, ff_filter_alloc,
    ff_filter_frame, ff_filter_opt_parse, ff_inlink_acknowledge_status, ff_inlink_consume_frame,
    ff_inlink_consume_samples, ff_inlink_request_frame, ff_inlink_set_status,
    ff_outlink_frame_wanted, ff_outlink_get_status, AVFilter, AVFilterPad, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO, AVFILTER_FLAG_DYNAMIC_OUTPUTS, AVFILTER_FLAG_METADATA_ONLY,
    FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT, FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE, FilterContextRef,
    FilterLinkRef,
};

/// `AV_TIME_BASE_Q` (`(AVRational){1, AV_TIME_BASE}`).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS` (filters.h): the C macro combines
/// the SIZE and FORMAT bits; the crate exports the two bits separately.
const FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS: i32 =
    FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE | FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;

const EINVAL: i32 = averror(22);

// ============================================================ SegmentContext

/// `SegmentContext` (f_segment.c).
///
/// Field order matches upstream.  `class` is kept for fidelity; the crate
/// stores the `AVClass` on the `AVFilter` (see the module docs).
#[derive(Debug, Default)]
pub struct SegmentContext {
    /// `const AVClass *class` (unused; metadata only).
    pub class: Option<AVClass>,
    /// `char *timestamps_str` (`timestamps` option).
    pub timestamps_str: Option<String>,
    /// `char *points_str` (`frames` / `samples` option).
    pub points_str: Option<String>,
    /// `int use_timestamps`.
    pub use_timestamps: i32,
    /// `int current_point`.
    pub current_point: i32,
    /// `int nb_points`.
    pub nb_points: i32,
    /// `int64_t last_pts`.
    pub last_pts: i64,
    /// `int64_t *points` (C heap array; Rust `Vec`, zeroed like `av_calloc`).
    pub points: Vec<i64>,
}

// ============================================================ priv accessors

/// Short immutable borrow of the [`SegmentContext`] private object.
fn seg_read<T>(ctx: &FilterContextRef, f: impl FnOnce(&SegmentContext) -> T) -> T {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SegmentContext>())
        .expect("segment private data");
    f(s)
}

/// Short mutable borrow of the [`SegmentContext`] private object.
///
/// No `RefCell` borrow of `ctx` may be held across the closure: the filter
/// helpers called by [`activate`] re-enter `ctx` (e.g. `ff_inlink_set_status`
/// marks the source ready), exactly like the C code re-enters the context.
fn seg_write<T>(ctx: &FilterContextRef, f: impl FnOnce(&mut SegmentContext) -> T) -> T {
    let mut c = ctx.borrow_mut();
    let s = c
        .priv_
        .as_mut()
        .and_then(|p| p.downcast_mut::<SegmentContext>())
        .expect("segment private data");
    f(s)
}

// ============================================================== count_points

/// `static void count_points(char *item_str, int *nb_items)`.
///
/// Counts the `|` separators; `*nb_items` is left untouched for a NULL
/// `item_str` (upstream early-returns before the `*nb_items = 1` store).
pub fn count_points(item_str: Option<&str>, nb_items: &mut i32) {
    let Some(item_str) = item_str else {
        return;
    };

    *nb_items = 1;
    for &b in item_str.as_bytes() {
        if b == b'|' {
            *nb_items = nb_items.wrapping_add(1);
        }
    }
}

// ============================================================== parse_points

/// `sscanf(arg, "%" SCNd64, &v)` — glibc `strtoll` semantics: skip leading
/// whitespace, optional sign, digit run, saturate on overflow.  Returns
/// `None` when no digit was converted (matching failure / empty input).
fn sscanf_i64(s: &[u8]) -> Option<i64> {
    let mut i = 0usize;
    while i < s.len() && (s[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut v: i64 = 0;
    let mut overflow = false;
    while i < s.len() && s[i].is_ascii_digit() {
        let d = i64::from(s[i] - b'0');
        if let Some(x) = v.checked_mul(10).and_then(|x| x.checked_add(d)) {
            v = x;
        } else {
            overflow = true;
        }
        i += 1;
    }
    if i == start {
        return None;
    }
    if overflow {
        return Some(if neg { i64::MIN } else { i64::MAX });
    }
    Some(if neg { -v } else { v })
}

/// `static int parse_points(AVFilterContext *ctx, char *item_str, int nb_points, int64_t *points)`.
///
/// Splits `item_str` on `|` with `av_strtok` (in-place in C; here a
/// byte-slice tokenizer over the caller's string).  A leading `+` makes the
/// point relative to the previous one (`points[i] += ref` wraps like
/// `-fwrapv`).  In timestamp mode each token goes through `av_parse_time`
/// (duration semantics); otherwise through `sscanf("%" SCNd64)`.
pub fn parse_points(
    ctx: &FilterContextRef,
    item_str: &str,
    nb_points: i32,
    points: &mut [i64],
) -> i32 {
    let use_timestamps = seg_read(ctx, |s| s.use_timestamps);

    let mut saveptr: Option<&[u8]> = None;
    let mut p: Option<&[u8]> = Some(item_str.as_bytes());
    let mut cur: i64 = 0;
    let mut ret: i32 = 0;

    for i in 0..nb_points {
        let Some(mut arg) = av_strtok(p, b"|", &mut saveptr) else {
            return EINVAL;
        };
        p = None;
        let mut ref_: i64 = 0;
        if !arg.is_empty() && arg[0] == b'+' {
            ref_ = cur;
            arg = &arg[1..];
        }

        if use_timestamps != 0 {
            // av_parse_time writes *timeval (INT64_MIN) even on failure.
            let arg_str = String::from_utf8_lossy(arg);
            ret = av_parse_time(&mut points[i as usize], &arg_str, true);
        } else {
            // sscanf only stores on a successful conversion.
            match sscanf_i64(arg) {
                Some(v) => points[i as usize] = v,
                None => ret = EINVAL,
            }
        }

        if ret < 0 {
            let arg_str = String::from_utf8_lossy(arg);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Invalid splits supplied: {arg_str}\n"),
            );
            return ret;
        }

        cur = points[i as usize];
        points[i as usize] = points[i as usize].wrapping_add(ref_);
    }

    0
}

// ======================================================================= init

/// `static av_cold int init(AVFilterContext *ctx, enum AVMediaType type)`.
pub fn init(ctx: &FilterContextRef, type_: i32) -> i32 {
    let (timestamps_str, points_str) = seg_read(ctx, |s| {
        (s.timestamps_str.clone(), s.points_str.clone())
    });

    let split_str: String;
    if timestamps_str.is_some() && points_str.is_some() {
        av_log(None, AV_LOG_ERROR, "Both timestamps and counts supplied.\n");
        return EINVAL;
    } else if let Some(ts) = timestamps_str {
        seg_write(ctx, |s| s.use_timestamps = 1);
        split_str = ts;
    } else if let Some(ps) = points_str {
        split_str = ps;
    } else {
        av_log(
            None,
            AV_LOG_ERROR,
            "Neither timestamps nor durations nor counts supplied.\n",
        );
        return EINVAL;
    }

    let mut nb_points: i32 = 0;
    count_points(Some(&split_str), &mut nb_points);
    nb_points = nb_points.wrapping_add(1);
    seg_write(ctx, |s| s.nb_points = nb_points);

    // s->points = av_calloc(s->nb_points, sizeof(*s->points))
    seg_write(ctx, |s| s.points = vec![0i64; nb_points.max(0) as usize]);

    let mut points = seg_write(ctx, |s| std::mem::take(&mut s.points));
    let ret = parse_points(ctx, &split_str, nb_points - 1, &mut points);
    seg_write(ctx, |s| s.points = points);
    if ret < 0 {
        return ret;
    }

    seg_write(ctx, |s| {
        s.points[(s.nb_points - 1) as usize] = i64::MAX;
    });

    for i in 0..nb_points {
        // AVFilterPad pad = { 0 }; pad.type = type;
        // pad.name = av_asprintf("output%d", i);
        let pad = AVFilterPad {
            name: Some(format!("output{i}")),
            type_,
            ..Default::default()
        };
        let ret = ff_append_outpad_free_name(ctx, &pad);
        if ret < 0 {
            return ret;
        }
    }

    0
}

// ============================================================= config_input

/// `static int config_input(AVFilterLink *inlink)`.
pub fn config_input(inlink: &FilterLinkRef) -> i32 {
    let ctx = {
        let l = inlink.borrow();
        l.dst.as_ref().and_then(|d| d.upgrade())
    };
    let Some(ctx) = ctx else {
        return 0;
    };
    let tb = inlink.borrow().time_base;

    if seg_read(&ctx, |s| s.use_timestamps) != 0 {
        let nb_points = seg_read(&ctx, |s| s.nb_points);
        let mut points = seg_write(&ctx, |s| std::mem::take(&mut s.points));
        for i in 0..nb_points - 1 {
            points[i as usize] = av_rescale_q(points[i as usize], AV_TIME_BASE_Q, tb);
        }
        seg_write(&ctx, |s| s.points = points);
    }

    0
}

// ================================================== current_segment_finished

/// `static int current_segment_finished(AVFilterContext *ctx, AVFrame *frame)`.
pub fn current_segment_finished(ctx: &FilterContextRef, frame: &AVFrame) -> i32 {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SegmentContext>())
        .expect("segment private data");
    let inlink = c.inputs[0].clone().expect("segment input link");
    let inl = inlink.borrow();
    let point = s.points[s.current_point as usize];

    let ret;
    if s.use_timestamps != 0 {
        ret = i32::from(frame.pts >= point);
    } else {
        match inl.type_ {
            AVMEDIA_TYPE_VIDEO => {
                ret = i32::from(inl.frame_count_out.wrapping_sub(1) >= point);
            }
            AVMEDIA_TYPE_AUDIO => {
                ret = i32::from(
                    inl.sample_count_out.wrapping_sub(i64::from(frame.nb_samples)) >= point,
                );
            }
            _ => {
                ret = 0;
            }
        }
    }
    ret
}

// =================================================================== activate

/// `static int activate(AVFilterContext *ctx)`.
pub fn activate(ctx: &FilterContextRef) -> i32 {
    let inlink = {
        let c = ctx.borrow();
        c.inputs[0].clone().expect("segment input link")
    };

    let (current_point, nb_points) = seg_read(ctx, |s| (s.current_point, s.nb_points));
    for i in current_point..nb_points {
        // FF_FILTER_FORWARD_STATUS_BACK_ALL(ctx->outputs[i], ctx)
        let out = {
            let c = ctx.borrow();
            c.outputs[i as usize].clone().expect("segment output link")
        };
        let ret = ff_outlink_get_status(&out);
        if ret != 0 {
            let nb_inputs = ctx.borrow().nb_inputs;
            for j in 0..nb_inputs {
                let inl = ctx.borrow().inputs[j as usize]
                    .clone()
                    .expect("segment input link");
                ff_inlink_set_status(&inl, ret);
            }
            return 0;
        }
    }

    let mut frame: Option<AVFrame> = None;
    let mut ret: i32;
    // Copy the type out first: `match inlink.borrow().type_ { .. }` would
    // hold the RefCell borrow across the arms and deadlock the consume calls.
    let inlink_type = inlink.borrow().type_;
    match inlink_type {
        AVMEDIA_TYPE_VIDEO => {
            ret = ff_inlink_consume_frame(&inlink, &mut frame);
        }
        AVMEDIA_TYPE_AUDIO => {
            let mut diff = {
                let (point, sample_count_out) = {
                    let il = inlink.borrow();
                    (
                        seg_read(ctx, |s| s.points[s.current_point as usize]),
                        il.sample_count_out,
                    )
                };
                point.wrapping_sub(sample_count_out)
            };
            while diff <= 0 {
                let (current_point, last_pts) = seg_read(ctx, |s| (s.current_point, s.last_pts));
                let out = {
                    let c = ctx.borrow();
                    c.outputs[current_point as usize]
                        .clone()
                        .expect("segment output link")
                };
                // ff_outlink_set_status(ctx->outputs[s->current_point], AVERROR_EOF, s->last_pts)
                ff_avfilter_link_set_in_status(&out, AVERROR_EOF, last_pts);
                let done = seg_write(ctx, |s| {
                    s.current_point = s.current_point.wrapping_add(1);
                    s.current_point >= s.nb_points
                });
                if done {
                    return EINVAL;
                }
                diff = {
                    let (point, sample_count_out) = {
                        let il = inlink.borrow();
                        (
                            seg_read(ctx, |s| s.points[s.current_point as usize]),
                            il.sample_count_out,
                        )
                    };
                    point.wrapping_sub(sample_count_out)
                };
            }
            let max_samples: i64;
            if seg_read(ctx, |s| s.use_timestamps) != 0 {
                let (sample_rate, tb) = {
                    let il = inlink.borrow();
                    (il.sample_rate, il.time_base)
                };
                max_samples = av_rescale_q(diff, av_make_q(1, sample_rate), tb);
            } else {
                max_samples = diff.min(i64::from(i32::MAX)).max(1);
            }
            if max_samples <= 0 || max_samples > i64::from(i32::MAX) {
                ret = ff_inlink_consume_frame(&inlink, &mut frame);
            } else {
                ret = ff_inlink_consume_samples(&inlink, 1, max_samples as u32, &mut frame);
            }
        }
        _ => return AVERROR_BUG,
    }

    if ret > 0 {
        let frame_pts = frame.as_ref().expect("frame present").pts;
        seg_write(ctx, |s| s.last_pts = frame_pts);
        while current_segment_finished(ctx, frame.as_ref().expect("frame present")) != 0 {
            let current_point = seg_read(ctx, |s| s.current_point);
            let out = {
                let c = ctx.borrow();
                c.outputs[current_point as usize]
                    .clone()
                    .expect("segment output link")
            };
            // ff_outlink_set_status(ctx->outputs[s->current_point], AVERROR_EOF, frame->pts)
            ff_avfilter_link_set_in_status(&out, AVERROR_EOF, frame_pts);
            seg_write(ctx, |s| s.current_point = s.current_point.wrapping_add(1));
        }

        let current_point = seg_read(ctx, |s| s.current_point);
        if current_point >= seg_read(ctx, |s| s.nb_points) {
            drop(frame);
            return EINVAL;
        }

        let out = {
            let c = ctx.borrow();
            c.outputs[current_point as usize]
                .clone()
                .expect("segment output link")
        };
        ret = ff_filter_frame(&out, frame.take().expect("frame present"));
    }

    if ret < 0 {
        return ret;
    }

    let mut status: i32 = 0;
    let mut pts: i64 = 0;
    if ff_inlink_acknowledge_status(&inlink, &mut status, &mut pts) != 0 {
        let (current_point, nb_points) = seg_read(ctx, |s| (s.current_point, s.nb_points));
        for i in current_point..nb_points {
            let out = {
                let c = ctx.borrow();
                c.outputs[i as usize].clone().expect("segment output link")
            };
            ff_avfilter_link_set_in_status(&out, status, pts);
        }
        return 0;
    } else {
        let (current_point, nb_points) = seg_read(ctx, |s| (s.current_point, s.nb_points));
        for i in current_point..nb_points {
            let out = {
                let c = ctx.borrow();
                c.outputs[i as usize].clone().expect("segment output link")
            };
            if ff_outlink_frame_wanted(&out) != 0 {
                ff_inlink_request_frame(&inlink);
            }
        }
        return 0;
    }
}

// ==================================================================== uninit

/// `static av_cold void uninit(AVFilterContext *ctx)`.
pub fn uninit(ctx: &FilterContextRef) {
    // av_freep(&s->points): release the points array (the Vec is dropped
    // with the private object regardless; this mirrors the explicit free).
    seg_write(ctx, |s| s.points = Vec::new());
}

// ============================================================== init wrappers

/// `static av_cold int video_init(AVFilterContext *ctx)`.
pub fn video_init(ctx: &FilterContextRef) -> i32 {
    init(ctx, AVMEDIA_TYPE_VIDEO)
}

/// `static av_cold int audio_init(AVFilterContext *ctx)`.
pub fn audio_init(ctx: &FilterContextRef) -> i32 {
    init(ctx, AVMEDIA_TYPE_AUDIO)
}

// ================================================================ AVOptions

/// `segment_options[]` (`COMMON_OPTS` + `frames`).
#[must_use]
pub fn segment_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    vec![
        AVOption::string(
            "timestamps",
            "timestamps of input at which to split input",
            core::mem::offset_of!(SegmentContext, timestamps_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::string(
            "frames",
            "frames at which to split input",
            core::mem::offset_of!(SegmentContext, points_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    ]
}

/// `asegment_options[]` (`COMMON_OPTS` + `samples`).
#[must_use]
pub fn asegment_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    vec![
        AVOption::string(
            "timestamps",
            "timestamps of input at which to split input",
            core::mem::offset_of!(SegmentContext, timestamps_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::string(
            "samples",
            "samples at which to split input",
            core::mem::offset_of!(SegmentContext, points_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    ]
}

/// `segment_class` (`AVFILTER_DEFINE_CLASS(segment)`).
#[must_use]
pub fn segment_class() -> AVClass {
    AVClass {
        class_name: "segment",
        item_name: None,
        option: segment_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

/// `asegment_class` (`AVFILTER_DEFINE_CLASS(asegment)`).
#[must_use]
pub fn asegment_class() -> AVClass {
    AVClass {
        class_name: "asegment",
        item_name: None,
        option: asegment_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

// ================================================================ FFFilter

/// `ff_vf_segment` (`const FFFilter ff_vf_segment`).
///
/// Built fresh on each call because `AVFilter` owns `Vec`s (the C object is
/// a static const).
#[must_use]
pub fn ff_vf_segment() -> AVFilter {
    AVFilter {
        name: "segment",
        description: Some("Segment video stream."),
        inputs: vec![AVFilterPad {
            config_props: Some(config_input),
            ..AVFilterPad::new("default", AVMEDIA_TYPE_VIDEO)
        }],
        outputs: Vec::new(),
        priv_class: Some(segment_class()),
        flags: AVFILTER_FLAG_DYNAMIC_OUTPUTS | AVFILTER_FLAG_METADATA_ONLY,
        init: Some(video_init),
        uninit: Some(uninit),
        priv_size: core::mem::size_of::<SegmentContext>(),
        activate: Some(activate),
        flags_internal: FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS,
        ..Default::default()
    }
}

/// `ff_af_asegment` (`const FFFilter ff_af_asegment`).
#[must_use]
pub fn ff_af_asegment() -> AVFilter {
    AVFilter {
        name: "asegment",
        description: Some("Segment audio stream."),
        inputs: vec![AVFilterPad {
            config_props: Some(config_input),
            ..AVFilterPad::new("default", AVMEDIA_TYPE_AUDIO)
        }],
        outputs: Vec::new(),
        priv_class: Some(asegment_class()),
        flags: AVFILTER_FLAG_DYNAMIC_OUTPUTS | AVFILTER_FLAG_METADATA_ONLY,
        init: Some(audio_init),
        uninit: Some(uninit),
        priv_size: core::mem::size_of::<SegmentContext>(),
        flags_internal: 0,
        ..Default::default()
    }
}

// ============================================================ construction

/// Allocate a segment (`video = true`) / asegment (`video = false`) filter
/// context with a fresh [`SegmentContext`] private object.
///
/// This is the canonical constructor: `ff_filter_alloc` sets up the class,
/// input pads, `execute` and threading fields; the private object is then
/// replaced with the plain [`SegmentContext`] (see the module docs).
#[must_use]
pub fn segment_context(video: bool) -> FilterContextRef {
    let filter = if video {
        ff_vf_segment()
    } else {
        ff_af_asegment()
    };
    let ctx = ff_filter_alloc(Some(&filter), None).expect("segment filter alloc");
    ctx.borrow_mut().priv_ = Some(Box::new(SegmentContext::default()));
    ctx
}

/// `avfilter_init_str(ctx, args)` restricted to this filter's two string
/// options (`timestamps`, `frames` / `samples`).
///
/// Reuses `ff_filter_opt_parse` for the exact upstream `key=val:key=val`
/// grammar (escaping, positional shorthand against the `AVOption` table),
/// applies the known options to the [`SegmentContext`], runs the filter's
/// `init` callback, and only then reports unknown options — the same order
/// as `avfilter_init_dict` + `avfilter_init_str`.  Generic options
/// (`threads`, `enable`, ...) are not applied (documented limit).
pub fn segment_init_str(ctx: &FilterContextRef, args: &str) -> i32 {
    let priv_class = ctx.borrow().filter.priv_class.clone();
    let mut options: Option<AVDictionary> = None;
    let mut ret = ff_filter_opt_parse(None, priv_class.as_ref(), &mut options, args);
    if ret < 0 {
        return ret;
    }

    // av_opt_set_dict2: apply known options, keep the unknown ones.
    let mut unknown: Vec<String> = Vec::new();
    if let Some(dict) = options.as_ref() {
        let entries: Vec<(String, Option<String>)> = dict
            .entries()
            .iter()
            .map(|e| (e.key.clone(), e.value.clone()))
            .collect();
        for (key, value) in entries {
            match key.as_str() {
                "timestamps" => seg_write(ctx, |s| s.timestamps_str = value),
                "frames" | "samples" => seg_write(ctx, |s| s.points_str = value),
                _ => unknown.push(key),
            }
        }
    }

    // filter->init (runs even when unknown options are present, like C).
    let init = ctx.borrow().filter.init.expect("segment init");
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

// ====================================================================== tests

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;
    use crate::avfilter::{AVFilterContext, AVFilterLink};

    fn fake_ctx(use_timestamps: i32) -> FilterContextRef {
        let ctx = Rc::new(RefCell::new(AVFilterContext::default()));
        ctx.borrow_mut().priv_ = Some(Box::new(SegmentContext {
            use_timestamps,
            ..Default::default()
        }));
        ctx
    }

    #[test]
    fn count_points_basic() {
        let mut n: i32 = -1;
        count_points(None, &mut n);
        assert_eq!(n, -1, "NULL leaves nb_items untouched");
        for (s, want) in [
            ("", 1),
            ("a", 1),
            ("a|b", 2),
            ("||", 3),
            ("a|b|c", 3),
            ("|a", 2),
            ("a|", 2),
        ] {
            count_points(Some(s), &mut n);
            assert_eq!(n, want, "count_points({s:?})");
        }
    }

    #[test]
    fn parse_points_frames() {
        let ctx = fake_ctx(0);
        let mut pts = [-1i64; 4];
        assert_eq!(parse_points(&ctx, "1|+2|+3", 3, &mut pts), 0);
        assert_eq!(pts, [1, 3, 5]);
        // relative overflow wraps (-fwrapv)
        let mut pts = [0i64; 2];
        assert_eq!(
            parse_points(&ctx, "+9223372036854775807|+1", 2, &mut pts),
            0
        );
        assert_eq!(pts, [i64::MAX, i64::MIN]);
        // sscanf quirks
        let mut pts = [0i64; 1];
        assert_eq!(parse_points(&ctx, "0x10", 1, &mut pts), 0);
        assert_eq!(pts, [0]);
        // empty token -> EINVAL
        let mut pts = [0i64; 3];
        assert_eq!(parse_points(&ctx, "1||2", 3, &mut pts), averror(22));
    }

    #[test]
    fn parse_points_timestamps() {
        let ctx = fake_ctx(1);
        let mut pts = [0i64; 2];
        assert_eq!(parse_points(&ctx, "00:00:01|00:00:02", 2, &mut pts), 0);
        assert_eq!(pts, [1_000_000, 2_000_000]);
        // av_parse_time writes INT64_MIN on failure
        let mut pts = [0i64; 1];
        assert_eq!(parse_points(&ctx, "abc", 1, &mut pts), averror(22));
        assert_eq!(pts, [i64::MIN]);
    }

    #[test]
    fn init_builds_points_and_pads() {
        let ctx = segment_context(true);
        assert_eq!(segment_init_str(&ctx, "frames=2|4"), 0);
        let c = ctx.borrow();
        let s = c
            .priv_
            .as_ref()
            .and_then(|p| p.downcast_ref::<SegmentContext>())
            .unwrap();
        assert_eq!(s.nb_points, 3);
        assert_eq!(s.use_timestamps, 0);
        assert_eq!(s.points, vec![2, 4, i64::MAX]);
        assert_eq!(c.nb_outputs, 3);
        assert_eq!(c.output_pads[0].name.as_deref(), Some("output0"));
        assert_eq!(c.output_pads[0].type_, AVMEDIA_TYPE_VIDEO);
    }

    #[test]
    fn init_errors() {
        let ctx = segment_context(true);
        assert_eq!(video_init(&ctx), averror(22), "no options");
        let ctx = segment_context(true);
        assert_eq!(
            segment_init_str(&ctx, "timestamps=1:frames=2"),
            averror(22),
            "both"
        );
        let ctx = segment_context(true);
        assert_eq!(segment_init_str(&ctx, "frames=abc"), averror(22));
        let ctx = segment_context(false);
        assert_eq!(segment_init_str(&ctx, "samples=100|200"), 0);
    }

    #[test]
    fn config_input_rescales() {
        let ctx = segment_context(true);
        assert_eq!(segment_init_str(&ctx, "timestamps=40000|80000"), 0);
        let inlink = Rc::new(RefCell::new(AVFilterLink::default()));
        inlink.borrow_mut().dst = Some(Rc::downgrade(&ctx));
        inlink.borrow_mut().time_base = AVRational::new(1, 25);
        assert_eq!(config_input(&inlink), 0);
        let c = ctx.borrow();
        let s = c
            .priv_
            .as_ref()
            .and_then(|p| p.downcast_ref::<SegmentContext>())
            .unwrap();
        // 40000 s = 4e10 us -> tb 1/25: 4e10 * 25 / 1e6 = 1e6
        assert_eq!(s.points, vec![1_000_000, 2_000_000, i64::MAX]);
    }

    #[test]
    fn current_segment_finished_modes() {
        let ctx = Rc::new(RefCell::new(AVFilterContext::default()));
        ctx.borrow_mut().priv_ = Some(Box::new(SegmentContext {
            nb_points: 2,
            points: vec![5, i64::MAX],
            ..Default::default()
        }));
        let inlink = Rc::new(RefCell::new(AVFilterLink::default()));
        inlink.borrow_mut().type_ = AVMEDIA_TYPE_VIDEO;
        ctx.borrow_mut().inputs = vec![Some(inlink.clone())];
        ctx.borrow_mut().nb_inputs = 1;
        let frame = AVFrame::new();
        inlink.borrow_mut().frame_count_out = 5;
        assert_eq!(current_segment_finished(&ctx, &frame), 0);
        inlink.borrow_mut().frame_count_out = 6;
        assert_eq!(current_segment_finished(&ctx, &frame), 1);
    }

    #[test]
    fn sscanf_i64_edges() {
        assert_eq!(sscanf_i64(b"  +12  "), Some(12));
        assert_eq!(sscanf_i64(b"0x10"), Some(0));
        assert_eq!(sscanf_i64(b"1.5"), Some(1));
        assert_eq!(sscanf_i64(b"+"), None);
        assert_eq!(sscanf_i64(b""), None);
        assert_eq!(sscanf_i64(b"9223372036854775808"), Some(i64::MAX));
        assert_eq!(sscanf_i64(b"-9223372036854775809"), Some(i64::MIN));
        assert_eq!(sscanf_i64(b"-0"), Some(0));
    }

    #[test]
    fn filter_metadata() {
        let vf = ff_vf_segment();
        assert_eq!(vf.name, "segment");
        assert_eq!(vf.flags, AVFILTER_FLAG_DYNAMIC_OUTPUTS | AVFILTER_FLAG_METADATA_ONLY);
        assert_eq!(vf.flags_internal, FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS);
        assert_eq!(vf.inputs.len(), 1);
        assert_eq!(vf.outputs.len(), 0);
        assert_eq!(vf.inputs[0].type_, AVMEDIA_TYPE_VIDEO);
        let af = ff_af_asegment();
        assert_eq!(af.name, "asegment");
        assert_eq!(af.flags_internal, 0);
        assert_eq!(af.inputs[0].type_, AVMEDIA_TYPE_AUDIO);
        assert_eq!(segment_options().len(), 2);
        assert_eq!(asegment_options().len(), 2);
        assert_eq!(segment_class().class_name, "segment");
        assert_eq!(asegment_class().class_name, "asegment");
    }
}
