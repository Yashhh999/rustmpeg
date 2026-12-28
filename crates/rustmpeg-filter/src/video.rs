//! `libavfilter/video.c` (FFmpeg release/9.1) — video buffer allocation
//! helpers: the default video filter pad, the per-link frame-pool buffer
//! allocation (`ff_default_get_video_buffer2`), the hardware-frame paths
//! (`ff_hwupload_get_video_buffer`) and the destination-pad dispatch
//! (`ff_get_video_buffer`).
//!
//! # Rust model
//!
//! Upstream `AVFilterLink` is a graph-internal object: `video.c` reaches the
//! per-link frame pool through `ff_link_internal(link)->frame_pool`, the
//! destination pad's `get_buffer.video` callback through `link->dstpad`, the
//! destination filter's first output link through `link->dst->outputs[0]`,
//! and the hardware frames context through `link->hw_frames_ctx` (whose
//! `data` points at an `AVHWFramesContext`).  The crate's [`graph::Link`]
//! is a simplified negotiation record (format, dimensions, time base) with
//! no graph back-pointers, so this port bundles the video-relevant link
//! state in [`FilterLinkInternal`]:
//!
//! * `link`       — the crate's negotiated link (`format`, `w`, `h`, ...),
//! * `sample_aspect_ratio` / `colorspace` / `color_range` / `alpha_mode` /
//!   `chroma_location` — the C `AVFilterLink` fields `set_link_props()`
//!   copies onto every allocated frame (the crate's `graph::Link` does not
//!   carry them),
//! * `hw_frames_ctx` / `hw_frames_ctx_format` — C `FilterLink.hw_frames_ctx`
//!   and the `format` read through its `data` pointer,
//! * `frame_pool` — C `FilterLinkInternal.frame_pool`,
//! * `get_buffer_video` — C `link->dstpad->get_buffer.video`,
//! * `dst_output` — C `link->dst->outputs[0]` (only its `hw_frames_ctx`,
//!   frame pool, pad callback and properties are observable through
//!   `video.c`).
//!
//! The C functions keep their names and argument order; `AVFilterLink *`
//! becomes `&mut FilterLinkInternal`.
//!
//! Documented limits:
//! * `av_hwframe_get_buffer()` / `av_hwframe_get_transfer_buffer()` need a
//!   real hardware frames context; the crate's `hwcontext` module registers
//!   no backends (`av_hwdevice_ctx_alloc()` returns `None` for every type),
//!   so the hardware success paths always fail here exactly like the C code
//!   with an uninitialised context (both return `None`).  The oracle pins
//!   the failure/fallback paths only.
//! * C reads the frames-context format through the handle's `data` pointer;
//!   the Rust `hwcontext` model keeps contexts in a private registry, so
//!   the format is carried next to the handle ([`FilterLinkInternal::hw_frames_ctx_format`]).
//!   `None` (unknown) is treated as a format mismatch.
//! * `ff_null_get_video_buffer()` / `ff_hwupload_get_video_buffer()` follow
//!   `link->dst->outputs[0]` upstream; with `dst_output == None` (a NULL
//!   destination output, impossible in a configured graph) this port falls
//!   back to the same link instead of dereferencing NULL.
//! * `FF_TPRINTF_START` / `ff_tlog_link` (trace logging) are no-ops without
//!   `--enable-trace`; the crate has no trace facility.
//! * Pool buffers are zero-initialised (the reference build uses
//!   `av_buffer_allocz` because `CONFIG_MEMORY_POISONING` is 0), matching
//!   [`crate::framepool`]'s `AVBuffer::new`.
//! * `align <= 0` is not modelled: C's `FFALIGN(x, 0)` yields a NULL data
//!   pointer (and `FFALIGN(height, 0) == 0` divides by zero inside
//!   `av_image_fill_plane_sizes`), which has no safe-Rust representation
//!   (same limit as [`crate::framepool`]).
//! * The frame pool is [`crate::framepool`]'s (bit-exact `FFALIGN` bit
//!   arithmetic for non-power-of-two alignments), not
//!   `rustmpeg_util::framepool`'s.

use crate::framepool::{FFFramePool, ff_frame_pool_get, ff_frame_pool_video_reinit};
use crate::graph::{FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::buffer::AVBufferRef;
use rustmpeg_util::cpu::av_cpu_max_align;
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::hwcontext::{av_hwframe_get_buffer, av_hwframe_get_transfer_buffer};
use rustmpeg_util::rational::AVRational;

/// C `AVFrame *(*)(AVFilterLink *link, int w, int h)`: the destination
/// pad's `get_buffer.video` callback.
pub type VideoGetBufferFn = fn(&mut FilterLinkInternal, i32, i32) -> Option<AVFrame>;

/// Video-relevant subset of C `FilterLinkInternal` (avfilter_internal.h).
///
/// C embeds the public `FilterLink l` as the first member and casts
/// `AVFilterLink *` to `FilterLinkInternal *`; Rust keeps the crate's
/// simplified [`Link`] alongside the C link's property fields, the hardware
/// frames context, the per-link frame pool and the two graph back-pointers
/// `video.c` reaches.
#[derive(Debug)]
pub struct FilterLinkInternal {
    /// The crate's negotiated link (`format`, `w`, `h`, ...).
    pub link: Link,
    /// C `AVFilterLink.sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
    /// C `AVFilterLink.colorspace`.
    pub colorspace: i32,
    /// C `AVFilterLink.color_range`.
    pub color_range: i32,
    /// C `AVFilterLink.alpha_mode`.
    pub alpha_mode: i32,
    /// C `AVFilterLink.chroma_location`.
    pub chroma_location: i32,
    /// C `FilterLink.hw_frames_ctx` (`None` = software frames).
    pub hw_frames_ctx: Option<AVBufferRef>,
    /// C `((AVHWFramesContext *)hw_frames_ctx->data)->format`, the format
    /// observed through the handle (see the module docs).  `None` is
    /// treated as a format mismatch.
    pub hw_frames_ctx_format: Option<i32>,
    /// C `FilterLinkInternal.frame_pool`.
    pub frame_pool: FFFramePool,
    /// C `link->dstpad->get_buffer.video` (`None` = default handler).
    pub get_buffer_video: Option<VideoGetBufferFn>,
    /// C `link->dst->outputs[0]`: the destination filter's first output
    /// link (`None` = NULL output, see the module docs).
    pub dst_output: Option<Box<FilterLinkInternal>>,
}

impl FilterLinkInternal {
    /// Build from a crate link with every optional field empty (the C
    /// `av_mallocz(sizeof(*li))` state: zeroed properties, no hardware
    /// context, zeroed pool, no pad callback, no destination output).
    #[must_use]
    pub fn new(link: Link) -> Self {
        Self {
            link,
            sample_aspect_ratio: AVRational::default(),
            colorspace: 0,
            color_range: 0,
            alpha_mode: 0,
            chroma_location: 0,
            hw_frames_ctx: None,
            hw_frames_ctx_format: None,
            frame_pool: FFFramePool::default(),
            get_buffer_video: None,
            dst_output: None,
        }
    }
}

impl Default for FilterLinkInternal {
    /// A video link with `format = AV_PIX_FMT_NONE` (`Link::new`), like an
    /// unconfigured C link.
    fn default() -> Self {
        Self::new(Link::new(MEDIA_VIDEO))
    }
}

/// `ff_video_default_filterpad`: a one-entry `AVFilterPad` array whose only
/// entry is named `"default"` and has type `AVMEDIA_TYPE_VIDEO`.
///
/// C exposes the array (`extern const AVFilterPad ff_video_default_filterpad[1]`);
/// Rust returns the single pad (the crate's `FilterPad` owns its name).
#[must_use]
pub fn ff_video_default_filterpad() -> FilterPad {
    FilterPad::new("default", MEDIA_VIDEO)
}

/// `ff_null_get_video_buffer`: get_buffer.video() handler for filters which
/// simply pass video along.
///
/// C: `return ff_get_video_buffer(link->dst->outputs[0], w, h);`.  With
/// `dst_output == None` (a NULL destination output, impossible in a
/// configured graph) the dispatch falls back to the same link.
pub fn ff_null_get_video_buffer(li: &mut FilterLinkInternal, w: i32, h: i32) -> Option<AVFrame> {
    match li.dst_output.as_mut() {
        Some(out) => ff_get_video_buffer(out, w, h),
        None => ff_get_video_buffer(li, w, h),
    }
}

/// `set_link_props()` (static in C): copy the link's frame properties onto
/// a freshly allocated frame.
fn set_link_props(frame: &mut AVFrame, li: &FilterLinkInternal) {
    frame.sample_aspect_ratio = li.sample_aspect_ratio;
    frame.colorspace = li.colorspace;
    frame.color_range = li.color_range;
    frame.alpha_mode = li.alpha_mode;
    frame.chroma_location = li.chroma_location;
}

/// `ff_default_get_video_buffer2`: default handler for get_buffer.video()
/// for video inputs.
///
/// C: when the link carries a hardware frames context whose format matches
/// the link format, the frame is allocated by `av_hwframe_get_buffer()`;
/// otherwise the per-link [`FFFramePool`] is (re)initialised for the
/// requested geometry/alignment and a pooled frame is returned with
/// [`set_link_props`] applied.
pub fn ff_default_get_video_buffer2(
    li: &mut FilterLinkInternal,
    w: i32,
    h: i32,
    align: i32,
) -> Option<AVFrame> {
    if let Some(hw_frames_ctx) = &li.hw_frames_ctx {
        if li.hw_frames_ctx_format == Some(li.link.format) {
            let mut frame = AVFrame::new();
            // C: ret = av_hwframe_get_buffer(...); if (ret < 0) av_frame_free(&frame);
            // av_frame_free() NULLs the pointer, so the C return is NULL too.
            if av_hwframe_get_buffer(hw_frames_ctx, &mut frame, 0) < 0 {
                return None;
            }
            return Some(frame);
        }
    }

    if ff_frame_pool_video_reinit(&mut li.frame_pool, w, h, li.link.format, align) < 0 {
        return None;
    }

    let mut frame = ff_frame_pool_get(&li.frame_pool)?;
    set_link_props(&mut frame, li);
    Some(frame)
}

/// `ff_default_get_video_buffer`: default handler with the maximum
/// alignment (`av_cpu_max_align()`).
pub fn ff_default_get_video_buffer(li: &mut FilterLinkInternal, w: i32, h: i32) -> Option<AVFrame> {
    ff_default_get_video_buffer2(li, w, h, av_cpu_max_align() as i32)
}

/// `ff_hwupload_get_video_buffer`: get_buffer.video() of the input of a
/// filter that uploads software frames to the hardware frames context of
/// its output link.
///
/// C: the destination filter's output link (`link->dst->outputs[0]`) must
/// carry a `hw_frames_ctx` and the input link itself must not; the frame is
/// then allocated by `av_hwframe_get_transfer_buffer()`.  Either condition
/// failing falls back to [`ff_default_get_video_buffer`].
pub fn ff_hwupload_get_video_buffer(
    li: &mut FilterLinkInternal,
    w: i32,
    h: i32,
) -> Option<AVFrame> {
    // C: AVBufferRef *hw_frames_ctx = ff_filter_link(link->dst->outputs[0])->hw_frames_ctx;
    let out_hw_frames_ctx = li
        .dst_output
        .as_ref()
        .and_then(|out| out.hw_frames_ctx.clone());

    // C: if (!hw_frames_ctx || ff_filter_link(link)->hw_frames_ctx)
    //        return ff_default_get_video_buffer(link, w, h);
    let Some(hw_frames_ctx) = out_hw_frames_ctx else {
        return ff_default_get_video_buffer(li, w, h);
    };
    if li.hw_frames_ctx.is_some() {
        return ff_default_get_video_buffer(li, w, h);
    }

    let mut frame = AVFrame::new();
    frame.format = li.link.format;
    frame.width = w;
    frame.height = h;
    // C: if (av_hwframe_get_transfer_buffer(hw_frames_ctx, frame) < 0) {
    //        av_frame_free(&frame); return NULL; }
    if av_hwframe_get_transfer_buffer(&hw_frames_ctx, &mut frame) < 0 {
        return None;
    }

    set_link_props(&mut frame, li);
    Some(frame)
}

/// `ff_get_video_buffer`: request a picture buffer with a specific set of
/// permissions.
///
/// C: dispatch to `link->dstpad->get_buffer.video` when set, falling back
/// to [`ff_default_get_video_buffer`] when the callback is absent or
/// returned NULL.
pub fn ff_get_video_buffer(li: &mut FilterLinkInternal, w: i32, h: i32) -> Option<AVFrame> {
    let mut ret = None;

    if let Some(get_buffer) = li.get_buffer_video {
        ret = get_buffer(li, w, h);
    }

    if ret.is_none() {
        ret = ff_default_get_video_buffer(li, w, h);
    }

    ret
}
