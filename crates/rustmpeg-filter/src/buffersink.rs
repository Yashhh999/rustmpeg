//! `libavfilter/buffersink.c` (FFmpeg release/9.1) — memory buffer sink
//! filter (`buffersink` / `abuffersink`).
//!
//! Clean-room 1:1 port of the upstream source. The filter is the
//! application-facing endpoint that drains frames out of a filter graph:
//! frames are pulled with [`av_buffersink_get_frame`] /
//! [`av_buffersink_get_frame_flags`] (or [`av_buffersink_get_samples`] for
//! fixed-size audio blocks), the negotiated stream properties are read back
//! with the `av_buffersink_get_*` accessors, and the supported input formats
//! are constrained through the `pixel_formats` / `colorspaces` / ... options.
//!
//! # Mapping onto the local filter model
//!
//! This crate has no `AVFilterGraph` scheduler and no public
//! `AVFilterContext`/`AVFilterLink` types, so this module carries a small,
//! self-contained model of the pieces `buffersink.c` touches (mirroring the
//! sibling [`crate::buffersrc`] port):
//!
//! * [`AVFilterContext`] owns the [`BufferSinkContext`] private state
//!   (`priv_`) and the single input [`AVFilterLink`] (`inputs[0]`).
//! * [`AVFilterLink`] models the public link fields (`type_`, `format`,
//!   `w`/`h`, `sample_aspect_ratio`, `colorspace`/`color_range`,
//!   `sample_rate`/`ch_layout`, `time_base`, `side_data`, `alpha_mode`,
//!   `chroma_location`) plus the internal `FilterLink`/`FilterLinkInternal`
//!   state that `buffersink.c` observes through `ff_link_internal()` /
//!   `ff_filter_link()`: the frame FIFO (`fifo`), the input status
//!   (`status_in`/`status_in_pts`/`status_out`), `frame_wanted_out`/
//!   `frame_blocked_in`, `current_pts(_us)`, the frame/sample counters,
//!   `min_samples`/`max_samples`, `frame_rate`, `hw_frames_ctx` and the
//!   configured `cfg_format`/`cfg_w`/`cfg_h`.
//! * The generic-layer helpers `buffersink.c` calls are re-implemented here
//!   on the local types, literally: `ff_inlink_consume_frame`,
//!   `ff_inlink_consume_samples` (+ `take_samples`),
//!   `ff_inlink_acknowledge_status`, `ff_inlink_request_frame`,
//!   `ff_avfilter_link_set_in_status`, `ff_filter_frame`,
//!   `ff_framequeue_*`, `ff_get_audio_buffer` and `av_samples_copy`.
//! * The graph scheduler is modelled by [`AVFilterGraph`] /
//!   [`GraphFilter`] / [`ff_filter_graph_run_once`]: the sink context owns
//!   an optional `GraphRef` whose `filters` are the *source* filters in
//!   graph order, each with its `FFFilterContext.ready` counter and an
//!   activate callback. `ff_filter_graph_run_once` scans the sources then
//!   the sink (C graph order: sources first, sink last; first maximum wins)
//!   and activates the winner, exactly like `avfiltergraph.c`.
//! * `av_log` output is not modelled (the C log context is the private
//!   struct); the log calls keep the exact upstream strings and are passed a
//!   `None` context.
//!
//! # Documented limits
//!
//! * `av_assert0` (always-on) maps to `panic!`/`assert!`; `av_assert1`
//!   (debug-only) is kept as a comment where the C has it.
//! * Hardware frames are not modelled: `hw_frames_ctx` is carried as an
//!   opaque [`AVBufferRef`] (refcounted); the `AVHWFramesContext` payload is
//!   never inspected.
//! * `av_channel_layout_copy` / `av_frame_side_data_clone` allocation
//!   failures are not modelled (the Rust helpers are infallible clones).
//! * `av_buffersink_get_hw_frames_ctx` returns a borrowed `&AVBufferRef`
//!   (C hands out the raw link pointer); `av_buffersink_get_side_data`
//!   returns a slice (C hands out the `AVFrameSideData **` array).
//! * `av_buffersink_get_ch_layout` returns `Result<(), i32>`; the C
//!   `av_channel_layout_copy` can fail with `ENOMEM`, the Rust clone cannot.
//! * The graph age heap (`ff_avfilter_graph_update_heap`) is not modelled:
//!   `update_link_current_pts` still updates `current_pts`/`current_pts_us`
//!   but skips the heap bump (no heap exists in the standalone model).
//! * `ff_inlink_process_commands` (empty command queue) and the timeline
//!   `enable` expression (none) are no-ops in `consume_update`; the C
//!   `link->dst->is_disabled` update is not modelled.
//! * Frame pools (`FFFramePool`) are an allocation optimisation; a fresh
//!   frame is allocated per buffer request (observably identical).
//! * `ff_get_audio_buffer` ignores the input pad's `get_buffer.audio`
//!   callback (the sink pads carry none) and always uses
//!   `ff_default_get_audio_buffer`.
//! * The `AVOption` tables are metadata parity only: offsets are computed
//!   with `offset_of!` on the Rust struct (which does not match the C
//!   layout), and options are applied by direct field assignment, not
//!   through `av_opt_set`.
//! * `config_input_audio` / `ff_filter_frame` / `ff_avfilter_link_set_in_status`
//!   take the owning [`AVFilterContext`] instead of the bare link (the
//!   standalone link has no `dst` back-pointer); they operate on
//!   `ctx->inputs[0]`, which is the only link the C sink has.
//! * The standalone model always has the input link present; the C
//!   `av_buffersink_set_frame_size` guard `ctx->inputs && ctx->inputs[0]`
//!   (fresh, unlinked context) is therefore always true here.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use rustmpeg_util::buffer::AVBufferRef;
use rustmpeg_util::error::{averror, fferrtag, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{
    av_frame_copy_props, av_frame_get_buffer, av_frame_move_ref, av_frame_ref, AVChannelLayout,
    AVFrame, AVFrameSideData, AV_CHANNEL_ORDER_UNSPEC, AV_NUM_DATA_POINTERS,
};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::opt::{
    AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM, AVClass,
    AVOption, AVOptionType, OptDefaultValue,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, av_samples_silence_fill,
    AV_SAMPLE_FMT_NONE,
};
use rustmpeg_util::utils::av_get_time_base_q;

// ---------------------------------------------------------------- errors

const EINVAL: i32 = averror(22);
const ENOMEM: i32 = averror(12);
const EAGAIN: i32 = averror(11);

/// `FFERROR_BUFFERSRC_EMPTY` (`filters.h`: `FFERRTAG('M','P','T','Y')`).
pub const FFERROR_BUFFERSRC_EMPTY: i32 = fferrtag(b'M', b'P', b'T', b'Y');

// -------------------------------------------------------------- media type

/// `AVMEDIA_TYPE_UNKNOWN`.
pub const AVMEDIA_TYPE_UNKNOWN: i32 = -1;
/// `AVMEDIA_TYPE_VIDEO`.
pub const AVMEDIA_TYPE_VIDEO: i32 = 0;
/// `AVMEDIA_TYPE_AUDIO`.
pub const AVMEDIA_TYPE_AUDIO: i32 = 1;

// ------------------------------------------------------------------ flags

/// `AV_BUFFERSINK_FLAG_PEEK`: read the frame but keep it queued.
pub const AV_BUFFERSINK_FLAG_PEEK: i32 = 1;
/// `AV_BUFFERSINK_FLAG_NO_REQUEST`: do not request a frame from the input.
pub const AV_BUFFERSINK_FLAG_NO_REQUEST: i32 = 2;

// ------------------------------------------------------- color enums (h)

/// `AVCOL_SPC_RGB`.
pub const AVCOL_SPC_RGB: i32 = 0;
/// `AVCOL_SPC_BT709`.
pub const AVCOL_SPC_BT709: i32 = 1;
/// `AVCOL_SPC_UNSPECIFIED`.
pub const AVCOL_SPC_UNSPECIFIED: i32 = 2;
/// `AVCOL_SPC_RESERVED`.
pub const AVCOL_SPC_RESERVED: i32 = 3;
/// `AVCOL_SPC_FCC`.
pub const AVCOL_SPC_FCC: i32 = 4;
/// `AVCOL_SPC_BT470BG`.
pub const AVCOL_SPC_BT470BG: i32 = 5;
/// `AVCOL_SPC_SMPTE170M`.
pub const AVCOL_SPC_SMPTE170M: i32 = 6;
/// `AVCOL_SPC_SMPTE240M`.
pub const AVCOL_SPC_SMPTE240M: i32 = 7;
/// `AVCOL_SPC_YCGCO`.
pub const AVCOL_SPC_YCGCO: i32 = 8;
/// `AVCOL_SPC_BT2020_NCL`.
pub const AVCOL_SPC_BT2020_NCL: i32 = 9;
/// `AVCOL_SPC_BT2020_CL`.
pub const AVCOL_SPC_BT2020_CL: i32 = 10;
/// `AVCOL_SPC_SMPTE2085`.
pub const AVCOL_SPC_SMPTE2085: i32 = 11;
/// `AVCOL_SPC_CHROMA_DERIVED_NCL`.
pub const AVCOL_SPC_CHROMA_DERIVED_NCL: i32 = 12;
/// `AVCOL_SPC_CHROMA_DERIVED_CL`.
pub const AVCOL_SPC_CHROMA_DERIVED_CL: i32 = 13;
/// `AVCOL_SPC_ICTCP`.
pub const AVCOL_SPC_ICTCP: i32 = 14;
/// `AVCOL_SPC_IPT_C2`.
pub const AVCOL_SPC_IPT_C2: i32 = 15;
/// `AVCOL_SPC_YCGCO_RE`.
pub const AVCOL_SPC_YCGCO_RE: i32 = 16;
/// `AVCOL_SPC_YCGCO_RO`.
pub const AVCOL_SPC_YCGCO_RO: i32 = 17;
/// `AVCOL_SPC_NB`.
pub const AVCOL_SPC_NB: i32 = 18;

/// `AVCOL_RANGE_UNSPECIFIED`.
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
/// `AVCOL_RANGE_MPEG`.
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG`.
pub const AVCOL_RANGE_JPEG: i32 = 2;
/// `AVCOL_RANGE_NB`.
pub const AVCOL_RANGE_NB: i32 = 3;

/// `AVALPHA_MODE_UNSPECIFIED`.
pub const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
/// `AVALPHA_MODE_PREMULTIPLIED`.
pub const AVALPHA_MODE_PREMULTIPLIED: i32 = 1;
/// `AVALPHA_MODE_STRAIGHT`.
pub const AVALPHA_MODE_STRAIGHT: i32 = 2;
/// `AVALPHA_MODE_NB`.
pub const AVALPHA_MODE_NB: i32 = 3;

/// `AVCHROMA_LOC_UNSPECIFIED`.
pub const AVCHROMA_LOC_UNSPECIFIED: i32 = 0;
/// `AVCHROMA_LOC_LEFT`.
pub const AVCHROMA_LOC_LEFT: i32 = 1;
/// `AVCHROMA_LOC_CENTER`.
pub const AVCHROMA_LOC_CENTER: i32 = 2;
/// `AVCHROMA_LOC_TOPLEFT`.
pub const AVCHROMA_LOC_TOPLEFT: i32 = 3;
/// `AVCHROMA_LOC_TOP`.
pub const AVCHROMA_LOC_TOP: i32 = 4;
/// `AVCHROMA_LOC_BOTTOMLEFT`.
pub const AVCHROMA_LOC_BOTTOMLEFT: i32 = 5;
/// `AVCHROMA_LOC_BOTTOM`.
pub const AVCHROMA_LOC_BOTTOM: i32 = 6;
/// `AVCHROMA_LOC_NB`.
pub const AVCHROMA_LOC_NB: i32 = 7;

// ------------------------------------------------------- internal flags

/// `FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE` (`filters.h`).
const FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE: i32 = 1 << 1;
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT` (`filters.h`).
const FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT: i32 = 1 << 2;
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS` (`filters.h`).
const FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS: i32 =
    FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE | FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;

// ============================================================ private data

/// `BufferSinkContext` — the filter private data.
#[derive(Clone, Debug)]
pub struct BufferSinkContext {
    /// `class` (the `AVClass *`, first member for `av_opt`).
    pub class: Option<AVClass>,
    /// `warning_limit`.
    pub warning_limit: u32,
    /// `frame_size`.
    pub frame_size: u32,

    // only used for video
    /// `pixel_formats` (C array, terminator appended by [`init_video`]).
    pub pixel_formats: Vec<i32>,
    /// `nb_pixel_formats`.
    pub nb_pixel_formats: u32,
    /// `colorspaces` (C array, terminator appended by [`init_video`]).
    pub colorspaces: Vec<i32>,
    /// `nb_colorspaces`.
    pub nb_colorspaces: u32,
    /// `colorranges` (C array, terminator appended by [`init_video`]).
    pub colorranges: Vec<i32>,
    /// `nb_colorranges`.
    pub nb_colorranges: u32,
    /// `alphamodes` (C array, terminator appended by [`init_video`]).
    pub alphamodes: Vec<i32>,
    /// `nb_alphamodes`.
    pub nb_alphamodes: u32,
    /// `chromalocations` (C array, terminator appended by [`init_video`]).
    pub chromalocations: Vec<i32>,
    /// `nb_chromalocations`.
    pub nb_chromalocations: u32,

    // only used for audio
    /// `sample_formats` (C array, terminator appended by [`init_audio`]).
    pub sample_formats: Vec<i32>,
    /// `nb_sample_formats`.
    pub nb_sample_formats: u32,
    /// `samplerates` (C array, terminator appended by [`init_audio`]).
    pub samplerates: Vec<i32>,
    /// `nb_samplerates`.
    pub nb_samplerates: u32,
    /// `channel_layouts` (C array, terminator appended by [`init_audio`]).
    pub channel_layouts: Vec<AVChannelLayout>,
    /// `nb_channel_layouts`.
    pub nb_channel_layouts: u32,

    /// `peeked_frame` (C `AVFrame *`, owned by the sink between peeks).
    pub peeked_frame: Option<AVFrame>,
}

impl Default for BufferSinkContext {
    /// `av_mallocz(sizeof(BufferSinkContext))`.
    fn default() -> Self {
        Self {
            class: None,
            warning_limit: 0,
            frame_size: 0,
            pixel_formats: Vec::new(),
            nb_pixel_formats: 0,
            colorspaces: Vec::new(),
            nb_colorspaces: 0,
            colorranges: Vec::new(),
            nb_colorranges: 0,
            alphamodes: Vec::new(),
            nb_alphamodes: 0,
            chromalocations: Vec::new(),
            nb_chromalocations: 0,
            sample_formats: Vec::new(),
            nb_sample_formats: 0,
            samplerates: Vec::new(),
            nb_samplerates: 0,
            channel_layouts: Vec::new(),
            nb_channel_layouts: 0,
            peeked_frame: None,
        }
    }
}

// ============================================================ filter model

/// `AVFilterPad` (input pad descriptor).
#[derive(Clone, Copy, Debug)]
pub struct AVFilterPad {
    /// `.name`.
    pub name: &'static str,
    /// `.type` (`AVMEDIA_TYPE_*`).
    pub type_: i32,
}

/// `AVFilter` (the public filter definition).
#[derive(Clone)]
pub struct AVFilter {
    /// `.name`.
    pub name: &'static str,
    /// `.description` (`NULL_IF_CONFIG_SMALL`).
    pub description: Option<&'static str>,
    /// `.inputs`.
    pub inputs: Vec<AVFilterPad>,
    /// `.outputs`.
    pub outputs: Vec<AVFilterPad>,
    /// `.priv_class`.
    pub priv_class: AVClass,
    /// `.flags`.
    pub flags: i32,
}

/// `InitFn` — `FFFilter.init`.
pub type InitFn = fn(&mut AVFilterContext) -> Result<(), i32>;
/// `UninitFn` — `FFFilter.uninit`.
pub type UninitFn = fn(&mut AVFilterContext);
/// `ActivateFn` — `FFFilter.activate`.
pub type ActivateFn = fn(&mut AVFilterContext) -> i32;
/// `QueryFormatsFn` — `FFFilter.formats.query_func2`.
pub type QueryFormatsFn =
    fn(&AVFilterContext, &mut AVFilterFormatsConfig, &mut AVFilterFormatsConfig) -> Result<(), i32>;

/// `FFFilter` (`filters.h`): the public `AVFilter` plus the internal
/// callbacks/flags.
#[derive(Clone)]
pub struct FFFilter {
    /// `.p`.
    pub p: AVFilter,
    /// `.priv_size` (`sizeof(BufferSinkContext)`).
    pub priv_size: usize,
    /// `.nb_inputs`.
    pub nb_inputs: u32,
    /// `.nb_outputs`.
    pub nb_outputs: u32,
    /// `.init`.
    pub init: Option<InitFn>,
    /// `.uninit`.
    pub uninit: Option<UninitFn>,
    /// `.activate`.
    pub activate: Option<ActivateFn>,
    /// `.formats.query_func2`.
    pub query_formats: Option<QueryFormatsFn>,
    /// `.flags_internal`.
    pub flags_internal: i32,
}

impl std::fmt::Debug for FFFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FFFilter")
            .field("name", &self.p.name)
            .field("priv_size", &self.priv_size)
            .finish()
    }
}

/// `AVFilterFormatsConfig` (`avfilter.h`): the negotiated format lists.
///
/// The C uses refcounted `AVFilterFormats`/`AVFilterChannelLayouts` lists;
/// the Rust model keeps owned `Vec`s.
#[derive(Clone, Debug, Default)]
pub struct AVFilterFormatsConfig {
    /// Supported formats (pixel or sample).
    pub formats: Vec<i32>,
    /// Audio: supported sample rates.
    pub samplerates: Vec<i32>,
    /// Audio: supported channel layouts.
    pub channel_layouts: Vec<AVChannelLayout>,
    /// Video: supported YUV color spaces.
    pub color_spaces: Vec<i32>,
    /// Video: supported YUV color ranges.
    pub color_ranges: Vec<i32>,
    /// Video: supported alpha modes.
    pub alpha_modes: Vec<i32>,
    /// Video: supported chroma sample locations.
    pub chroma_locations: Vec<i32>,
}

// ============================================================ frame queue

/// `FFFrameQueue` (framequeue.h).
///
/// The C circular buffer of buckets is modeled with a `VecDeque`; the
/// head/tail statistics are kept bit-exactly. The `FFFrameQueueGlobal`
/// capacity accounting is not modelled (the default `max_queued` is
/// `SIZE_MAX`, so `ff_framequeue_add` never fails).
#[derive(Clone, Debug, Default)]
pub struct FFFrameQueue {
    /// `queue` (buckets).
    pub queue: VecDeque<AVFrame>,
    /// `total_frames_head`.
    pub total_frames_head: u64,
    /// `total_frames_tail`.
    pub total_frames_tail: u64,
    /// `total_samples_head`.
    pub total_samples_head: u64,
    /// `total_samples_tail`.
    pub total_samples_tail: u64,
    /// `samples_skipped`.
    pub samples_skipped: i32,
}

/// `ff_framequeue_add()`.
pub fn ff_framequeue_add(fq: &mut FFFrameQueue, frame: AVFrame) -> i32 {
    let nb_samples = frame.nb_samples as u64;
    fq.queue.push_back(frame);
    fq.total_frames_head += 1;
    fq.total_samples_head = fq.total_samples_head.wrapping_add(nb_samples);
    0
}

/// `ff_framequeue_take()`.
pub fn ff_framequeue_take(fq: &mut FFFrameQueue) -> Option<AVFrame> {
    let frame = fq.queue.pop_front()?;
    fq.total_frames_tail += 1;
    fq.total_samples_tail = fq
        .total_samples_tail
        .wrapping_add(frame.nb_samples as u64);
    fq.samples_skipped = 0;
    Some(frame)
}

/// `ff_framequeue_peek()`.
#[must_use]
pub fn ff_framequeue_peek(fq: &FFFrameQueue, idx: usize) -> Option<&AVFrame> {
    fq.queue.get(idx)
}

/// `ff_framequeue_queued_frames()`.
#[must_use]
pub fn ff_framequeue_queued_frames(fq: &FFFrameQueue) -> usize {
    fq.queue.len()
}

/// `ff_framequeue_queued_samples()`.
#[must_use]
pub fn ff_framequeue_queued_samples(fq: &FFFrameQueue) -> u64 {
    fq.total_samples_head.wrapping_sub(fq.total_samples_tail)
}

/// `ff_framequeue_skip_samples()`.
///
/// Adjusts the head frame's data pointers, timestamps and sample count after
/// `samples` samples were consumed from it. In the Rust `AVFrame` model the
/// C data pointers are plane offsets, so skipping advances `data_offset[i]`
/// (and `extended_data_offset`) by `bytes` and shrinks `linesize[0]`.
pub fn ff_framequeue_skip_samples(fq: &mut FFFrameQueue, samples: usize, time_base: AVRational) {
    let Some(frame) = fq.queue.front_mut() else {
        return;
    };
    let planar = av_sample_fmt_is_planar(frame.format);
    let planes = if planar { frame.ch_layout.nb_channels } else { 1 };
    let mut bytes = samples.wrapping_mul(av_get_bytes_per_sample(frame.format) as usize);
    if !planar {
        bytes = bytes.wrapping_mul(frame.ch_layout.nb_channels as usize);
    }
    if frame.pts != AV_NOPTS_VALUE {
        frame.pts = frame
            .pts
            .wrapping_add(av_rescale_q(
                samples as i64,
                AVRational::new(1, frame.sample_rate),
                time_base,
            ));
    }
    frame.nb_samples -= samples as i32;
    frame.linesize[0] -= bytes as i32;
    for i in 0..planes.max(0) as usize {
        if i < AV_NUM_DATA_POINTERS {
            frame.data_offset[i] += bytes;
        } else if let Some(off) = frame
            .extended_data_offset
            .get_mut(i - AV_NUM_DATA_POINTERS)
        {
            *off += bytes;
        }
    }
    fq.total_samples_tail = fq.total_samples_tail.wrapping_add(samples as u64);
    fq.samples_skipped = 1;
}

// ============================================================ graph model

/// Source-filter activate callback: pushes frames into / reports emptiness
/// of the sink's input link (the source's output link in C).
pub type SourceActivateFn = Rc<RefCell<dyn FnMut(&mut AVFilterLink) -> i32>>;

/// A source filter in the standalone graph model.
#[derive(Default)]
pub struct GraphFilter {
    /// `FFFilterContext.ready`.
    pub ready: u32,
    /// The activate callback (C `FFFilter.activate`).
    pub activate: Option<SourceActivateFn>,
}

impl std::fmt::Debug for GraphFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphFilter")
            .field("ready", &self.ready)
            .field("activate", &self.activate.is_some())
            .finish()
    }
}

/// `FFFilterGraph` subset needed by `ff_filter_graph_run_once`: the source
/// filters in graph order. The sink context owns the graph (`ctx->graph`);
/// the C graph also contains the sink as its last filter, which this model
/// scans separately (see [`ff_filter_graph_run_once`]).
#[derive(Debug, Default)]
pub struct AVFilterGraph {
    /// Source filters in graph order.
    pub filters: Vec<GraphFilter>,
}

/// `AVFilterGraph` shared-ownership handle (`ctx->graph`).
pub type GraphRef = Rc<RefCell<AVFilterGraph>>;

// ============================================================ AVFilterLink

/// `AVFilterLink` — the single input link of the sink filter.
///
/// Public fields mirror `struct AVFilterLink` (`avfilter.h`); the
/// `FilterLink`/`FilterLinkInternal` state (`status_in`, `status_out`,
/// `frame_wanted_out`, `fifo`, `cfg_*`, ...) is flattened in because the C
/// accesses it through `ff_link_internal(link)` / `ff_filter_link(link)`.
#[derive(Clone, Debug)]
pub struct AVFilterLink {
    /// `type`.
    pub type_: i32,
    /// `format`.
    pub format: i32,
    /// Video: `w`.
    pub w: i32,
    /// Video: `h`.
    pub h: i32,
    /// `sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
    /// `colorspace`.
    pub colorspace: i32,
    /// `color_range`.
    pub color_range: i32,
    /// Audio: `sample_rate`.
    pub sample_rate: i32,
    /// Audio: `ch_layout`.
    pub ch_layout: AVChannelLayout,
    /// `time_base`.
    pub time_base: AVRational,
    /// `side_data` (C: `AVFrameSideData **`).
    pub side_data: Vec<AVFrameSideData>,
    /// `nb_side_data`.
    pub nb_side_data: i32,
    /// `alpha_mode`.
    pub alpha_mode: i32,
    /// `chroma_location`.
    pub chroma_location: i32,

    // FilterLink (ff_filter_link)
    /// `current_pts`.
    pub current_pts: i64,
    /// `current_pts_us`.
    pub current_pts_us: i64,
    /// `min_samples`.
    pub min_samples: i32,
    /// `max_samples`.
    pub max_samples: i32,
    /// `frame_count_in`.
    pub frame_count_in: i64,
    /// `frame_count_out`.
    pub frame_count_out: i64,
    /// `sample_count_in`.
    pub sample_count_in: i64,
    /// `sample_count_out`.
    pub sample_count_out: i64,
    /// `frame_rate`.
    pub frame_rate: AVRational,
    /// `hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBufferRef>,

    // FilterLinkInternal (ff_link_internal)
    /// `fifo` (the frame queue).
    pub fifo: FFFrameQueue,
    /// `cfg_format`.
    pub cfg_format: i32,
    /// `cfg_w`.
    pub cfg_w: i32,
    /// `cfg_h`.
    pub cfg_h: i32,
    /// `frame_blocked_in`.
    pub frame_blocked_in: i32,
    /// `status_in`.
    pub status_in: i32,
    /// `status_in_pts`.
    pub status_in_pts: i64,
    /// `status_out`.
    pub status_out: i32,
    /// `frame_wanted_out`.
    pub frame_wanted_out: i32,
}

impl Default for AVFilterLink {
    fn default() -> Self {
        Self {
            type_: AVMEDIA_TYPE_UNKNOWN,
            format: AV_PIX_FMT_NONE,
            w: 0,
            h: 0,
            sample_aspect_ratio: AVRational::default(),
            colorspace: AVCOL_SPC_UNSPECIFIED,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            sample_rate: 0,
            ch_layout: AVChannelLayout::EMPTY,
            time_base: AVRational::default(),
            side_data: Vec::new(),
            nb_side_data: 0,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            chroma_location: AVCHROMA_LOC_UNSPECIFIED,
            current_pts: AV_NOPTS_VALUE,
            current_pts_us: AV_NOPTS_VALUE,
            min_samples: 0,
            max_samples: 0,
            frame_count_in: 0,
            frame_count_out: 0,
            sample_count_in: 0,
            sample_count_out: 0,
            frame_rate: AVRational::default(),
            hw_frames_ctx: None,
            fifo: FFFrameQueue::default(),
            cfg_format: AV_PIX_FMT_NONE,
            cfg_w: 0,
            cfg_h: 0,
            frame_blocked_in: 0,
            status_in: 0,
            status_in_pts: AV_NOPTS_VALUE,
            status_out: 0,
            frame_wanted_out: 0,
        }
    }
}

// ========================================================= AVFilterContext

/// `AVFilterContext` — the filter instance.
///
/// Only the fields `buffersink.c` touches are modelled: `filter`, `priv`,
/// `inputs`, `name`, `graph` and the internal `ready` counter.
pub struct AVFilterContext {
    /// `filter` (the `FFFilter` this is an instance of).
    pub filter: FFFilter,
    /// `priv` (the `BufferSinkContext`).
    pub priv_: BufferSinkContext,
    /// `inputs` (array of input links).
    pub inputs: Vec<AVFilterLink>,
    /// `name` (instance name, `NULL` when unset).
    pub name: Option<String>,
    /// `graph` (the `AVFilterGraph` this filter belongs to).
    pub graph: Option<GraphRef>,
    /// `FFFilterContext.ready`.
    pub ready: u32,
}

impl std::fmt::Debug for AVFilterContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVFilterContext")
            .field("filter", &self.filter)
            .field("priv_", &self.priv_)
            .field("inputs", &self.inputs)
            .field("name", &self.name)
            .field("ready", &self.ready)
            .finish()
    }
}

impl AVFilterContext {
    /// Allocate a `buffersink` (video sink) filter context.
    ///
    /// Mirrors `avfilter_graph_alloc_filter(graph, &ff_vsink_buffer, name)`:
    /// the private data is zeroed and one input link of type
    /// `AVMEDIA_TYPE_VIDEO` is created.
    #[must_use]
    pub fn new_buffersink(name: Option<&str>) -> Self {
        Self::new(ff_vsink_buffer(), name, AVMEDIA_TYPE_VIDEO)
    }

    /// Allocate an `abuffersink` (audio sink) filter context.
    #[must_use]
    pub fn new_abuffersink(name: Option<&str>) -> Self {
        Self::new(ff_asink_abuffer(), name, AVMEDIA_TYPE_AUDIO)
    }

    fn new(filter: FFFilter, name: Option<&str>, media_type: i32) -> Self {
        let mut inlink = AVFilterLink::default();
        inlink.type_ = media_type;
        Self {
            filter,
            priv_: BufferSinkContext::default(),
            inputs: vec![inlink],
            name: name.map(str::to_string),
            graph: None,
            ready: 0,
        }
    }

    /// `ctx->inputs[0]` convenience accessor.
    #[must_use]
    pub fn inlink(&self) -> &AVFilterLink {
        &self.inputs[0]
    }
}

// ====================================================== generic-layer help

/// `ff_avfilter_link_set_in_status()` (avfilter.c) on the sink's input link.
///
/// The C sets `ff_filter_set_ready(link->dst, 200)`; the destination is the
/// owning context here. `filter_unblock()` (clearing `frame_blocked_in` on
/// all outputs) is a no-op: the sink has no outputs.
pub fn ff_avfilter_link_set_in_status(ctx: &mut AVFilterContext, status: i32, pts: i64) {
    let link = &mut ctx.inputs[0];
    if link.status_in == status {
        return;
    }
    // av_assert0(!link.status_in) — always-on in C.
    link.status_in = status;
    link.status_in_pts = pts;
    link.frame_wanted_out = 0;
    link.frame_blocked_in = 0;
    ctx.ready = ctx.ready.max(200);
}

/// `update_link_current_pts()` (avfilter.c).
///
/// The graph age-heap bump (`ff_avfilter_graph_update_heap`) is not
/// modelled (no heap exists in the standalone model).
fn update_link_current_pts(link: &mut AVFilterLink, pts: i64) {
    if pts == AV_NOPTS_VALUE {
        return;
    }
    link.current_pts = pts;
    link.current_pts_us = av_rescale_q(pts, link.time_base, av_get_time_base_q());
}

/// `consume_update()` (avfilter.c).
///
/// `ff_inlink_process_commands()` (empty command queue) and the timeline
/// `enable` evaluation (no expression) are no-ops here.
fn consume_update(link: &mut AVFilterLink, frame: &AVFrame) {
    update_link_current_pts(link, frame.pts);
    link.frame_count_out += 1;
    link.sample_count_out += frame.nb_samples as i64;
}

/// `ff_inlink_acknowledge_status()` (avfilter.c).
///
/// Returns 1 when a status was acknowledged (the C returns the assigned
/// `*rstatus` value, which is non-zero, in the `status_out` shortcut branch).
fn ff_inlink_acknowledge_status(link: &mut AVFilterLink, rstatus: &mut i32, rpts: &mut i64) -> i32 {
    *rpts = link.current_pts;
    if ff_framequeue_queued_frames(&link.fifo) != 0 {
        *rstatus = 0;
        return 0;
    }
    if link.status_out != 0 {
        *rstatus = link.status_out;
        return link.status_out;
    }
    if link.status_in == 0 {
        *rstatus = 0;
        return 0;
    }
    *rstatus = link.status_in;
    link.status_out = link.status_in;
    update_link_current_pts(link, link.status_in_pts);
    *rpts = link.current_pts;
    1
}

/// `ff_inlink_check_available_samples()` (avfilter.c).
fn ff_inlink_check_available_samples(link: &AVFilterLink, min: u32) -> bool {
    let samples = ff_framequeue_queued_samples(&link.fifo);
    samples >= min as u64 || (link.status_in != 0 && samples != 0)
}

/// `samples_ready()` (avfilter.c).
fn samples_ready(link: &AVFilterLink, min: u32) -> bool {
    !link.fifo.queue.is_empty()
        && (ff_framequeue_queued_samples(&link.fifo) >= min as u64 || link.status_in != 0)
}

/// `av_samples_copy()` — copy samples between two frames.
fn av_samples_copy(
    dst: &mut AVFrame,
    src: &AVFrame,
    dst_offset: i32,
    src_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align =
        av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    let data_size = nb_samples * block_align;
    for i in 0..planes.max(0) as usize {
        let d_off = dst_offset.max(0) as usize * block_align.max(0) as usize;
        let s_off = src_offset.max(0) as usize * block_align.max(0) as usize;
        let n = data_size.max(0) as usize;
        let src_plane = src.plane(i);
        let dst_plane = dst.plane_mut(i);
        if d_off + n <= dst_plane.len() && s_off + n <= src_plane.len() {
            dst_plane[d_off..d_off + n].copy_from_slice(&src_plane[s_off..s_off + n]);
        }
    }
}

/// `av_samples_set_silence()`.
fn av_samples_set_silence(
    dst: &mut AVFrame,
    dst_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align =
        av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    let data_size = nb_samples * block_align;
    // C fills 0x80 for U8/U8P, 0x69 for DSD and 0x00 otherwise.
    let fill_char = av_samples_silence_fill(sample_fmt);
    for i in 0..planes.max(0) as usize {
        let d_off = dst_offset.max(0) as usize * block_align.max(0) as usize;
        let n = data_size.max(0) as usize;
        let dst_plane = dst.plane_mut(i);
        if d_off + n <= dst_plane.len() {
            dst_plane[d_off..d_off + n].fill(fill_char);
        }
    }
}

/// `ff_default_get_audio_buffer()` (audio.c).
///
/// Frame pools are not modelled: a fresh frame is allocated each call (the C
/// pool frame is zero-initialized, so `AVFrame::new()` matches). The C copies
/// `ch_layout` only when its order is not `UNSPEC` (otherwise the frame keeps
/// the zeroed layout); replicated here.
fn ff_default_get_audio_buffer(link: &AVFilterLink, nb_samples: i32) -> Option<AVFrame> {
    let mut frame = AVFrame::new();
    frame.format = link.format;
    frame.nb_samples = nb_samples;
    if link.ch_layout.order != AV_CHANNEL_ORDER_UNSPEC {
        frame.ch_layout = link.ch_layout.clone();
    }
    frame.sample_rate = link.sample_rate;
    if av_frame_get_buffer(&mut frame, 0) < 0 {
        return None;
    }
    av_samples_set_silence(
        &mut frame,
        0,
        nb_samples,
        link.ch_layout.nb_channels,
        link.format,
    );
    Some(frame)
}

/// `ff_get_audio_buffer()` (audio.c).
///
/// The input pad's `get_buffer.audio` callback is not modelled (the sink
/// pads carry none), so this always falls through to the default handler.
fn ff_get_audio_buffer(link: &AVFilterLink, nb_samples: i32) -> Option<AVFrame> {
    ff_default_get_audio_buffer(link, nb_samples)
}

/// `take_samples()` (avfilter.c).
fn take_samples(link: &mut AVFilterLink, min: u32, max: u32, rframe: &mut Option<AVFrame>) -> i32 {
    // av_assert1(samples_ready(li, l->min_samples));
    debug_assert!(samples_ready(link, link.min_samples as u32));
    let frame0: AVFrame = link
        .fifo
        .queue
        .front()
        .expect("samples ready")
        .clone();
    if link.fifo.samples_skipped == 0
        && frame0.nb_samples >= min as i32
        && frame0.nb_samples <= max as i32
    {
        *rframe = ff_framequeue_take(&mut link.fifo);
        return 0;
    }

    let mut nb_frames: u32 = 0;
    let mut nb_samples: u32 = 0;
    loop {
        let frame_nb = link
            .fifo
            .queue
            .get(nb_frames as usize)
            .map_or(0, |f| f.nb_samples);
        if nb_samples.wrapping_add(frame_nb as u32) > max {
            if nb_samples < min {
                nb_samples = max;
            }
            break;
        }
        nb_samples = nb_samples.wrapping_add(frame_nb as u32);
        nb_frames += 1;
        if nb_frames as usize == link.fifo.queue.len() {
            break;
        }
    }

    let Some(mut buf) = ff_get_audio_buffer(link, nb_samples as i32) else {
        return averror(ENOMEM);
    };
    let ret = av_frame_copy_props(&mut buf, &frame0);
    if ret < 0 {
        return ret;
    }

    let (channels, format) = (link.ch_layout.nb_channels, link.format);
    let mut p: u32 = 0;
    for _ in 0..nb_frames {
        let Some(frame) = ff_framequeue_take(&mut link.fifo) else {
            break;
        };
        av_samples_copy(
            &mut buf,
            &frame,
            p as i32,
            0,
            frame.nb_samples,
            channels,
            format,
        );
        p = p.wrapping_add(frame.nb_samples as u32);
    }
    if p < nb_samples {
        let n = nb_samples - p;
        if let Some(frame) = link.fifo.queue.front() {
            av_samples_copy(
                &mut buf,
                frame,
                p as i32,
                0,
                n as i32,
                channels,
                format,
            );
        }
        let time_base = link.time_base;
        ff_framequeue_skip_samples(&mut link.fifo, n as usize, time_base);
    }

    *rframe = Some(buf);
    0
}

/// `ff_inlink_consume_frame()` (avfilter.c).
fn ff_inlink_consume_frame(link: &mut AVFilterLink, rframe: &mut Option<AVFrame>) -> i32 {
    *rframe = None;
    if link.fifo.queue.is_empty() {
        return 0;
    }

    if link.fifo.samples_skipped != 0 {
        let nb = link.fifo.queue.front().expect("queued").nb_samples;
        return ff_inlink_consume_samples(link, nb as u32, nb as u32, rframe);
    }

    let frame = ff_framequeue_take(&mut link.fifo).expect("queued");
    consume_update(link, &frame);
    *rframe = Some(frame);
    1
}

/// `ff_inlink_consume_samples()` (avfilter.c).
fn ff_inlink_consume_samples(
    link: &mut AVFilterLink,
    min: u32,
    max: u32,
    rframe: &mut Option<AVFrame>,
) -> i32 {
    // av_assert1(min);
    *rframe = None;
    if !ff_inlink_check_available_samples(link, min) {
        return 0;
    }
    let mut min = min;
    if link.status_in != 0 {
        min = min.min(ff_framequeue_queued_samples(&link.fifo) as u32);
    }
    let ret = take_samples(link, min, max, rframe);
    if ret < 0 {
        return ret;
    }
    if let Some(frame) = rframe.as_ref() {
        consume_update(link, frame);
    }
    1
}

/// `ff_inlink_request_frame()` (avfilter.c) on the sink's input link.
///
/// `ff_filter_set_ready(link->src, 100)` marks the graph's first source
/// filter ready (the standalone model is a linear chain with one source).
fn ff_inlink_request_frame(ctx: &mut AVFilterContext) {
    // av_assert1(!li->status_in); av_assert1(!li->status_out);
    let (inputs, graph) = (&mut ctx.inputs, &ctx.graph);
    inputs[0].frame_wanted_out = 1;
    if let Some(graph) = graph {
        let mut g = graph.borrow_mut();
        if let Some(f) = g.filters.first_mut() {
            f.ready = f.ready.max(100);
        }
    }
}

/// `ff_filter_graph_run_once()` (avfiltergraph.c).
///
/// Scans the graph filters in order (the sources in `graph.filters`, then
/// the sink itself, which is last in C graph order) and activates the first
/// maximum-`ready` filter, resetting its counter. Returns `AVERROR(EAGAIN)`
/// when nothing is ready. The C `ff_filter_activate` maps
/// `FFERROR_NOT_READY` to 0; the sink's `activate` never returns it and the
/// model sources return their own codes directly.
fn ff_filter_graph_run_once(ctx: &mut AVFilterContext) -> i32 {
    let Some(graph) = ctx.graph.clone() else {
        return EAGAIN;
    };
    let mut best_ready = 0u32;
    let mut best: Option<usize> = None; // None = the sink context
    {
        let g = graph.borrow();
        for (i, f) in g.filters.iter().enumerate() {
            if f.ready > best_ready {
                best_ready = f.ready;
                best = Some(i);
            }
        }
    }
    if ctx.ready > best_ready {
        best = None;
    }
    if best_ready == 0 && ctx.ready == 0 {
        return EAGAIN;
    }
    match best {
        Some(i) => {
            let act = {
                let mut g = graph.borrow_mut();
                g.filters[i].ready = 0;
                g.filters[i].activate.clone()
            };
            let Some(act) = act else {
                // filter_activate_default() is not modelled for sources.
                return EAGAIN;
            };
            let link = &mut ctx.inputs[0];
            let mut act = act.borrow_mut();
            (act)(link)
        }
        None => {
            ctx.ready = 0;
            activate(ctx)
        }
    }
}

/// `ff_inlink_check_frame_params()` (avfilter.c).
fn ff_inlink_check_frame_params(link: &AVFilterLink, frame: &AVFrame, dynamic_flags: i32) -> i32 {
    if (frame.format == link.cfg_format || dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT != 0)
        && (frame.width == link.cfg_w && frame.height == link.cfg_h
            || dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE != 0)
    {
        return 0;
    }
    av_log(
        None,
        AV_LOG_ERROR,
        "Frame size or format changed without filter graph reinitialization\n",
    );
    EINVAL
}

/// `ff_filter_frame()` (avfilter.c) on the sink's input link.
///
/// This is the source-side push entry point (the standalone model of the
/// generic layer): it runs the consistency checks, the audio
/// format/layout/sample-rate checks and the audio `duration` rescale, then
/// appends the frame to the link FIFO and marks the sink ready. On error the
/// C frees the frame; Rust drops it.
///
/// The C `filter_unblock(link->dst)` (clearing `frame_blocked_in` on all
/// outputs) is a no-op: the sink has no outputs.
pub fn ff_filter_frame(ctx: &mut AVFilterContext, mut frame: AVFrame) -> Result<(), i32> {
    let dynamic_flags = ctx.filter.flags_internal;
    let link = &mut ctx.inputs[0];

    if link.type_ == AVMEDIA_TYPE_VIDEO {
        if ff_inlink_check_frame_params(link, &frame, dynamic_flags) < 0 {
            return Err(EINVAL);
        }
        // if (!(dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT) &&
        //     av_pix_fmt_desc_get(link->format)->flags & AV_PIX_FMT_FLAG_ALPHA)
        //     av_assert1(frame->alpha_mode == link->alpha_mode);  // debug only
    } else {
        if frame.format != link.format {
            av_log(None, AV_LOG_ERROR, "Format change is not supported\n");
            return Err(AVERROR_PATCHWELCOME);
        }
        if frame.ch_layout.compare(&link.ch_layout) != 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                "Channel layout change is not supported\n",
            );
            return Err(AVERROR_PATCHWELCOME);
        }
        if frame.sample_rate != link.sample_rate {
            av_log(None, AV_LOG_ERROR, "Sample rate change is not supported\n");
            return Err(AVERROR_PATCHWELCOME);
        }
        frame.duration = av_rescale_q(
            i64::from(frame.nb_samples),
            AVRational::new(1, frame.sample_rate),
            link.time_base,
        );
    }

    // li->frame_blocked_in = li->frame_wanted_out = 0; frame_count_in++,
    // sample_count_in += nb_samples, filter_unblock(), ff_framequeue_add().
    link.frame_blocked_in = 0;
    link.frame_wanted_out = 0;
    link.frame_count_in += 1;
    link.sample_count_in += frame.nb_samples as i64;
    let ret = ff_framequeue_add(&mut link.fifo, frame);
    if ret < 0 {
        // C frees the frame here; Rust dropped it on move.
        return Err(ret);
    }
    ctx.ready = ctx.ready.max(300);
    Ok(())
}

// ============================================================ buffersink API

/// `av_buffersink_get_frame()`.
pub fn av_buffersink_get_frame(ctx: &mut AVFilterContext, frame: &mut AVFrame) -> i32 {
    av_buffersink_get_frame_flags(ctx, frame, 0)
}

/// `return_or_keep_frame()` (buffersink.c).
fn return_or_keep_frame(
    buf: &mut BufferSinkContext,
    out: &mut AVFrame,
    mut in_frame: AVFrame,
    flags: i32,
) -> i32 {
    if flags & AV_BUFFERSINK_FLAG_PEEK != 0 {
        buf.peeked_frame = Some(in_frame);
        av_frame_ref(out, buf.peeked_frame.as_ref().expect("peeked"))
    } else {
        // av_assert1(out);
        buf.peeked_frame = None;
        av_frame_move_ref(out, &mut in_frame);
        // av_frame_free(&in): in_frame was reset by move_ref; drop frees the
        // (empty) frame struct.
        drop(in_frame);
        0
    }
}

/// `get_frame_internal()` (buffersink.c).
fn get_frame_internal(
    ctx: &mut AVFilterContext,
    frame: &mut AVFrame,
    flags: i32,
    samples: i32,
) -> i32 {
    let mut buffersrc_empty = 0;

    if ctx.priv_.peeked_frame.is_some() {
        let peeked = ctx
            .priv_
            .peeked_frame
            .take()
            .expect("peeked");
        return return_or_keep_frame(&mut ctx.priv_, frame, peeked, flags);
    }

    loop {
        let mut cur_frame: Option<AVFrame> = None;
        let ret = if samples != 0 {
            ff_inlink_consume_samples(
                &mut ctx.inputs[0],
                samples as u32,
                samples as u32,
                &mut cur_frame,
            )
        } else {
            ff_inlink_consume_frame(&mut ctx.inputs[0], &mut cur_frame)
        };
        if ret < 0 {
            return ret;
        } else if ret != 0 {
            /* TODO return the frame instead of copying it */
            let cur = cur_frame.expect("consumed");
            return return_or_keep_frame(&mut ctx.priv_, frame, cur, flags);
        }
        let mut status = 0i32;
        let mut pts = 0i64;
        if ff_inlink_acknowledge_status(&mut ctx.inputs[0], &mut status, &mut pts) != 0 {
            return status;
        }
        if flags & AV_BUFFERSINK_FLAG_NO_REQUEST != 0 {
            return EAGAIN;
        }
        if ctx.inputs[0].frame_wanted_out != 0 {
            let ret = ff_filter_graph_run_once(ctx);
            if ret == FFERROR_BUFFERSRC_EMPTY {
                buffersrc_empty = 1;
            } else if ret == EAGAIN {
                if buffersrc_empty != 0 {
                    return ret;
                }
                ff_inlink_request_frame(ctx);
            } else if ret < 0 {
                return ret;
            }
        } else {
            ff_inlink_request_frame(ctx);
        }
    }
}

/// `av_buffersink_get_frame_flags()`.
pub fn av_buffersink_get_frame_flags(
    ctx: &mut AVFilterContext,
    frame: &mut AVFrame,
    flags: i32,
) -> i32 {
    let min_samples = ctx.inputs[0].min_samples;
    get_frame_internal(ctx, frame, flags, min_samples)
}

/// `av_buffersink_get_samples()`.
pub fn av_buffersink_get_samples(
    ctx: &mut AVFilterContext,
    frame: &mut AVFrame,
    nb_samples: i32,
) -> i32 {
    get_frame_internal(ctx, frame, 0, nb_samples)
}

// ============================================================ init/uninit

/// `common_init` (buffersink.c).
pub fn common_init(ctx: &mut AVFilterContext) -> Result<(), i32> {
    ctx.priv_.warning_limit = 100;
    Ok(())
}

/// `TERMINATE_ARRAY` (buffersink.c): append the sentinel to an option array
/// that was allocated (C checks `if (s->arr)`). Idempotent: the C reallocs
/// to `nb + 1` and rewrites `arr[nb]`, so a second call is a no-op.
fn terminate_array_i32(arr: &mut Vec<i32>, nb: u32, val: i32) {
    if nb == 0 {
        return;
    }
    arr.truncate(nb as usize);
    arr.push(val);
}

/// `TERMINATE_ARRAY` for the channel-layout array (sentinel `{ .nb_channels = 0 }`).
fn terminate_array_channel_layouts(arr: &mut Vec<AVChannelLayout>, nb: u32, val: AVChannelLayout) {
    if nb == 0 {
        return;
    }
    arr.truncate(nb as usize);
    arr.push(val);
}

/// `init_video` (buffersink.c).
pub fn init_video(ctx: &mut AVFilterContext) -> Result<(), i32> {
    let s = &mut ctx.priv_;

    terminate_array_i32(&mut s.pixel_formats, s.nb_pixel_formats, AV_PIX_FMT_NONE);
    terminate_array_i32(&mut s.colorranges, s.nb_colorranges, -1);
    terminate_array_i32(&mut s.colorspaces, s.nb_colorspaces, -1);
    terminate_array_i32(&mut s.alphamodes, s.nb_alphamodes, -1);
    terminate_array_i32(&mut s.chromalocations, s.nb_chromalocations, -1);

    common_init(ctx)
}

/// `init_audio` (buffersink.c).
pub fn init_audio(ctx: &mut AVFilterContext) -> Result<(), i32> {
    let s = &mut ctx.priv_;

    terminate_array_i32(
        &mut s.sample_formats,
        s.nb_sample_formats,
        AV_SAMPLE_FMT_NONE,
    );
    terminate_array_i32(&mut s.samplerates, s.nb_samplerates, -1);
    terminate_array_channel_layouts(
        &mut s.channel_layouts,
        s.nb_channel_layouts,
        AVChannelLayout::EMPTY,
    );

    common_init(ctx)
}

/// `uninit` (buffersink.c).
pub fn uninit(ctx: &mut AVFilterContext) {
    let buf = &mut ctx.priv_;
    buf.peeked_frame = None; // av_frame_free(&buf->peeked_frame)
}

// ================================================================ activate

/// `activate` (buffersink.c).
pub fn activate(ctx: &mut AVFilterContext) -> i32 {
    let fifo_len = ctx.inputs[0].fifo.queue.len();
    let buf = &mut ctx.priv_;

    if buf.warning_limit != 0 && fifo_len >= buf.warning_limit as usize {
        let name = ctx
            .name
            .clone()
            .unwrap_or_else(|| ctx.filter.p.name.to_string());
        av_log(
            None,
            AV_LOG_WARNING,
            &format!(
                "{} buffers queued in {}, something may be wrong.\n",
                buf.warning_limit, name
            ),
        );
        buf.warning_limit = buf.warning_limit.wrapping_mul(10);
    }

    /* The frame is queued, the rest is up to get_frame_internal */
    0
}

/// `config_input_audio` (buffersink.c).
///
/// Takes the owning context (the standalone link has no `dst` back-pointer);
/// operates on `ctx->inputs[0]`.
pub fn config_input_audio(ctx: &mut AVFilterContext) -> i32 {
    let frame_size = ctx.priv_.frame_size;
    let l = &mut ctx.inputs[0];
    l.min_samples = frame_size as i32;
    l.max_samples = frame_size as i32;
    0
}

/// `av_buffersink_set_frame_size()`.
pub fn av_buffersink_set_frame_size(ctx: &mut AVFilterContext, frame_size: u32) {
    let buf = &mut ctx.priv_;
    buf.frame_size = frame_size;

    // if (ctx->inputs && ctx->inputs[0]) — always true in the standalone model.
    if !ctx.inputs.is_empty() {
        let l = &mut ctx.inputs[0];
        l.min_samples = frame_size as i32;
        l.max_samples = frame_size as i32;
    }
}

// ================================================================ accessors

/// `av_assert0(fffilter(ctx->filter)->activate == activate)`.
// The C compares the `activate` function pointers directly; the Rust
// equivalent is a fn-pointer comparison (same static function, so the
// address-uniqueness caveat does not apply).
#[allow(unpredictable_function_pointer_comparisons)]
fn assert_sink_activate(ctx: &AVFilterContext) {
    assert!(
        ctx.filter.activate == Some(activate),
        "av_assert0: fffilter(ctx->filter)->activate == activate"
    );
}

/// `av_buffersink_get_type()`.
#[must_use]
pub fn av_buffersink_get_type(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].type_
}

/// `av_buffersink_get_time_base()`.
#[must_use]
pub fn av_buffersink_get_time_base(ctx: &AVFilterContext) -> AVRational {
    assert_sink_activate(ctx);
    ctx.inputs[0].time_base
}

/// `av_buffersink_get_format()`.
#[must_use]
pub fn av_buffersink_get_format(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].format
}

/// `av_buffersink_get_w()`.
#[must_use]
pub fn av_buffersink_get_w(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].w
}

/// `av_buffersink_get_h()`.
#[must_use]
pub fn av_buffersink_get_h(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].h
}

/// `av_buffersink_get_sample_aspect_ratio()`.
#[must_use]
pub fn av_buffersink_get_sample_aspect_ratio(ctx: &AVFilterContext) -> AVRational {
    assert_sink_activate(ctx);
    ctx.inputs[0].sample_aspect_ratio
}

/// `av_buffersink_get_colorspace()`.
#[must_use]
pub fn av_buffersink_get_colorspace(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].colorspace
}

/// `av_buffersink_get_color_range()`.
#[must_use]
pub fn av_buffersink_get_color_range(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].color_range
}

/// `av_buffersink_get_alpha_mode()`.
#[must_use]
pub fn av_buffersink_get_alpha_mode(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].alpha_mode
}

/// `av_buffersink_get_chroma_location()`.
#[must_use]
pub fn av_buffersink_get_chroma_location(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].chroma_location
}

/// `av_buffersink_get_sample_rate()`.
#[must_use]
pub fn av_buffersink_get_sample_rate(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].sample_rate
}

/// `av_buffersink_get_frame_rate()`.
#[must_use]
pub fn av_buffersink_get_frame_rate(ctx: &AVFilterContext) -> AVRational {
    assert_sink_activate(ctx);
    ctx.inputs[0].frame_rate
}

/// `av_buffersink_get_hw_frames_ctx()`.
///
/// Returns a borrowed reference to the link's `hw_frames_ctx` (C hands out
/// the raw pointer; the caller may `av_buffer_ref` it).
#[must_use]
pub fn av_buffersink_get_hw_frames_ctx(ctx: &AVFilterContext) -> Option<&AVBufferRef> {
    assert_sink_activate(ctx);
    ctx.inputs[0].hw_frames_ctx.as_ref()
}

/// `av_buffersink_get_channels()`.
#[must_use]
pub fn av_buffersink_get_channels(ctx: &AVFilterContext) -> i32 {
    assert_sink_activate(ctx);
    ctx.inputs[0].ch_layout.nb_channels
}

/// `av_buffersink_get_ch_layout()`.
///
/// The C `av_channel_layout_copy` can fail with `ENOMEM`; the Rust clone
/// cannot.
pub fn av_buffersink_get_ch_layout(
    ctx: &AVFilterContext,
    out: &mut AVChannelLayout,
) -> Result<(), i32> {
    assert_sink_activate(ctx);
    *out = ctx.inputs[0].ch_layout.copy();
    Ok(())
}

/// `av_buffersink_get_side_data()`.
///
/// Returns the link's side-data slice (C hands out the
/// `const AVFrameSideData *const *` array) and writes the count.
#[must_use]
pub fn av_buffersink_get_side_data<'a>(
    ctx: &'a AVFilterContext,
    nb_side_data: &mut i32,
) -> &'a [AVFrameSideData] {
    assert_sink_activate(ctx);
    *nb_side_data = ctx.inputs[0].nb_side_data;
    &ctx.inputs[0].side_data
}

// ======================================================== query_formats

/// `ff_make_format_list()` (formats.c): copy the `-1`-terminated array.
fn ff_make_format_list(fmts: &[i32]) -> Vec<i32> {
    let mut v = Vec::new();
    for &f in fmts {
        if f == -1 {
            break;
        }
        v.push(f);
    }
    v
}

/// `ff_make_channel_layout_list()` (formats.c): copy the `nb_channels == 0`
/// terminated array (deep-copying each layout like `av_channel_layout_copy`).
fn ff_make_channel_layout_list(fmts: &[AVChannelLayout]) -> Vec<AVChannelLayout> {
    let mut v = Vec::new();
    for l in fmts {
        if l.nb_channels == 0 {
            break;
        }
        v.push(l.copy());
    }
    v
}

/// `SET_COMMON_FORMATS2` (formats.c) for the sink: `nb_outputs == 0`, so
/// only the single input config is written, and only when the selected list
/// is still empty (C `!cfg_in[i]->fmts`) and the media type matches.
///
/// The C macro is parameterized by the config *field name* (`formats`,
/// `color_spaces`, `samplerates`, ...); `field` selects it here.
fn ff_set_common_formats2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    fmts: Vec<i32>,
    media_type: i32,
    field: fn(&mut AVFilterFormatsConfig) -> &mut Vec<i32>,
) -> Result<(), i32> {
    let link_type = ctx.inputs[0].type_;
    let target = field(cfg_in);
    if target.is_empty() && (media_type == AVMEDIA_TYPE_UNKNOWN || link_type == media_type) {
        *target = fmts;
    }
    Ok(())
}

/// `SET_COMMON_FORMATS2` (formats.c) for the channel-layout list.
fn ff_set_common_channel_layouts2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    fmts: Vec<AVChannelLayout>,
    media_type: i32,
) -> Result<(), i32> {
    let link_type = ctx.inputs[0].type_;
    let target = &mut cfg_in.channel_layouts;
    if target.is_empty() && (media_type == AVMEDIA_TYPE_UNKNOWN || link_type == media_type) {
        *target = fmts;
    }
    Ok(())
}

/// `ff_set_pixel_formats_from_list2()` (formats.c).
fn ff_set_pixel_formats_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    pix_formats: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(pix_formats),
        AVMEDIA_TYPE_UNKNOWN,
        |c| &mut c.formats,
    )
}

/// `ff_set_sample_formats_from_list2()` (formats.c).
fn ff_set_sample_formats_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    sample_formats: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(sample_formats),
        AVMEDIA_TYPE_UNKNOWN,
        |c| &mut c.formats,
    )
}

/// `ff_set_common_color_spaces_from_list2()` (formats.c).
fn ff_set_common_color_spaces_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    color_spaces: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(color_spaces),
        AVMEDIA_TYPE_VIDEO,
        |c| &mut c.color_spaces,
    )
}

/// `ff_set_common_color_ranges_from_list2()` (formats.c).
fn ff_set_common_color_ranges_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    color_ranges: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(color_ranges),
        AVMEDIA_TYPE_VIDEO,
        |c| &mut c.color_ranges,
    )
}

/// `ff_set_common_alpha_modes_from_list2()` (formats.c).
fn ff_set_common_alpha_modes_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    alpha_modes: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(alpha_modes),
        AVMEDIA_TYPE_VIDEO,
        |c| &mut c.alpha_modes,
    )
}

/// `ff_set_common_chroma_locations_from_list2()` (formats.c).
fn ff_set_common_chroma_locations_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    chroma_locations: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(chroma_locations),
        AVMEDIA_TYPE_VIDEO,
        |c| &mut c.chroma_locations,
    )
}

/// `ff_set_common_samplerates_from_list2()` (formats.c).
fn ff_set_common_samplerates_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    samplerates: &[i32],
) -> Result<(), i32> {
    ff_set_common_formats2(
        ctx,
        cfg_in,
        ff_make_format_list(samplerates),
        AVMEDIA_TYPE_AUDIO,
        |c| &mut c.samplerates,
    )
}

/// `ff_set_common_channel_layouts_from_list2()` (formats.c).
fn ff_set_common_channel_layouts_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    channel_layouts: &[AVChannelLayout],
) -> Result<(), i32> {
    ff_set_common_channel_layouts2(
        ctx,
        cfg_in,
        ff_make_channel_layout_list(channel_layouts),
        AVMEDIA_TYPE_AUDIO,
    )
}

/// `vsink_query_formats` (buffersink.c).
pub fn vsink_query_formats(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    cfg_out: &mut AVFilterFormatsConfig,
) -> Result<(), i32> {
    let buf = &ctx.priv_;

    if buf.nb_pixel_formats != 0 {
        ff_set_pixel_formats_from_list2(ctx, cfg_in, &buf.pixel_formats)?;
    }
    if buf.nb_colorspaces != 0 {
        ff_set_common_color_spaces_from_list2(ctx, cfg_in, &buf.colorspaces)?;
    }
    if buf.nb_colorranges != 0 {
        ff_set_common_color_ranges_from_list2(ctx, cfg_in, &buf.colorranges)?;
    }
    if buf.nb_chromalocations != 0 {
        ff_set_common_chroma_locations_from_list2(ctx, cfg_in, &buf.chromalocations)?;
    }
    if buf.nb_alphamodes != 0 {
        ff_set_common_alpha_modes_from_list2(ctx, cfg_in, &buf.alphamodes)?;
    }

    let _ = cfg_out; // nb_outputs == 0: SET_COMMON_FORMATS2 writes nothing.
    Ok(())
}

/// `asink_query_formats` (buffersink.c).
pub fn asink_query_formats(
    ctx: &AVFilterContext,
    cfg_in: &mut AVFilterFormatsConfig,
    cfg_out: &mut AVFilterFormatsConfig,
) -> Result<(), i32> {
    let buf = &ctx.priv_;

    if buf.nb_sample_formats != 0 {
        ff_set_sample_formats_from_list2(ctx, cfg_in, &buf.sample_formats)?;
    }
    if buf.nb_samplerates != 0 {
        ff_set_common_samplerates_from_list2(ctx, cfg_in, &buf.samplerates)?;
    }
    if buf.nb_channel_layouts != 0 {
        ff_set_common_channel_layouts_from_list2(ctx, cfg_in, &buf.channel_layouts)?;
    }

    let _ = cfg_out; // nb_outputs == 0: SET_COMMON_FORMATS2 writes nothing.
    Ok(())
}

// ============================================================ option tables

/// `AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_AUDIO_PARAM`.
const A_FLAGS: i32 = AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_AUDIO_PARAM;
/// `AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM`.
const V_FLAGS: i32 = AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM;

fn opt(
    name: &str,
    help: &str,
    offset: usize,
    type_: AVOptionType,
    default_val: OptDefaultValue,
    min: f64,
    max: f64,
    flags: i32,
    unit: Option<&str>,
) -> AVOption {
    AVOption {
        name: name.to_string(),
        help: help.to_string(),
        offset,
        type_,
        default_val,
        min,
        max,
        flags,
        unit: unit.map(str::to_string),
    }
}

/// `AV_OPT_TYPE_* | AV_OPT_TYPE_FLAG_ARRAY`.
const fn array_type(base: AVOptionType) -> AVOptionType {
    AVOptionType(base.0 | AVOptionType::FLAG_ARRAY.0)
}

/// `buffersink_options` (buffersink.c).
pub fn buffersink_options() -> Vec<AVOption> {
    let int_max = i32::MAX as f64;
    vec![
        opt("pixel_formats", "array of supported pixel formats", core::mem::offset_of!(BufferSinkContext, pixel_formats), array_type(AVOptionType::PIXEL_FMT), OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
        opt("colorspaces", "array of supported color spaces", core::mem::offset_of!(BufferSinkContext, colorspaces), array_type(AVOptionType::INT), OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
        opt("colorranges", "array of supported color ranges", core::mem::offset_of!(BufferSinkContext, colorranges), array_type(AVOptionType::INT), OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
        opt("chromalocations", "array of supported chroma locations", core::mem::offset_of!(BufferSinkContext, chromalocations), array_type(AVOptionType::INT), OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
        opt("alphamodes", "array of supported color ranges", core::mem::offset_of!(BufferSinkContext, alphamodes), array_type(AVOptionType::INT), OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
    ]
}

/// `abuffersink_options` (buffersink.c).
pub fn abuffersink_options() -> Vec<AVOption> {
    let int_max = i32::MAX as f64;
    vec![
        opt("sample_formats", "array of supported sample formats", core::mem::offset_of!(BufferSinkContext, sample_formats), array_type(AVOptionType::SAMPLE_FMT), OptDefaultValue::Int(0), 0.0, int_max, A_FLAGS, None),
        opt("samplerates", "array of supported sample formats", core::mem::offset_of!(BufferSinkContext, samplerates), array_type(AVOptionType::INT), OptDefaultValue::Int(0), 0.0, int_max, A_FLAGS, None),
        opt("channel_layouts", "array of supported channel layouts", core::mem::offset_of!(BufferSinkContext, channel_layouts), array_type(AVOptionType::CHLAYOUT), OptDefaultValue::Str(None), 0.0, 0.0, A_FLAGS, None),
    ]
}

/// `buffersink_class` (`AVFILTER_DEFINE_CLASS(buffersink)`).
#[must_use]
pub fn buffersink_class() -> AVClass {
    AVClass {
        class_name: "buffersink",
        item_name: None,
        option: buffersink_options(),
        version: 4_002_660, // LIBAVUTIL_VERSION_INT (61.19.100)
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

/// `abuffersink_class` (`AVFILTER_DEFINE_CLASS(abuffersink)`).
#[must_use]
pub fn abuffersink_class() -> AVClass {
    AVClass {
        class_name: "abuffersink",
        item_name: None,
        option: abuffersink_options(),
        version: 4_002_660, // LIBAVUTIL_VERSION_INT (61.19.100)
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

/// `ff_vsink_buffer` (buffersink.c).
#[must_use]
pub fn ff_vsink_buffer() -> FFFilter {
    FFFilter {
        p: AVFilter {
            name: "buffersink",
            description: Some(
                "Buffer video frames, and make them available to the end of the filter graph.",
            ),
            inputs: vec![AVFilterPad {
                name: "default",
                type_: AVMEDIA_TYPE_VIDEO,
            }],
            outputs: Vec::new(),
            priv_class: buffersink_class(),
            flags: 0,
        },
        priv_size: core::mem::size_of::<BufferSinkContext>(),
        nb_inputs: 1,
        nb_outputs: 0,
        init: Some(init_video),
        uninit: Some(uninit),
        activate: Some(activate),
        query_formats: Some(vsink_query_formats),
        flags_internal: FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS,
    }
}

/// `ff_asink_abuffer` (buffersink.c).
#[must_use]
pub fn ff_asink_abuffer() -> FFFilter {
    FFFilter {
        p: AVFilter {
            name: "abuffersink",
            description: Some(
                "Buffer audio frames, and make them available to the end of the filter graph.",
            ),
            inputs: vec![AVFilterPad {
                name: "default",
                type_: AVMEDIA_TYPE_AUDIO,
            }],
            outputs: Vec::new(),
            priv_class: abuffersink_class(),
            flags: 0,
        },
        priv_size: core::mem::size_of::<BufferSinkContext>(),
        nb_inputs: 1,
        nb_outputs: 0,
        init: Some(init_audio),
        uninit: Some(uninit),
        activate: Some(activate),
        query_formats: Some(asink_query_formats),
        flags_internal: 0,
    }
}

// ================================================================ unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::error::AVERROR_EOF;
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
    use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;

    fn video_ctx() -> AVFilterContext {
        AVFilterContext::new_buffersink(Some("sink"))
    }

    fn audio_ctx() -> AVFilterContext {
        AVFilterContext::new_abuffersink(Some("sink"))
    }

    /// Wire a source whose activate always reports `FFERROR_BUFFERSRC_EMPTY`.
    fn wire_empty_source(ctx: &mut AVFilterContext) {
        let src: SourceActivateFn =
            Rc::new(RefCell::new(|_link: &mut AVFilterLink| FFERROR_BUFFERSRC_EMPTY));
        let graph = Rc::new(RefCell::new(AVFilterGraph {
            filters: vec![GraphFilter {
                ready: 0,
                activate: Some(src),
            }],
        }));
        ctx.graph = Some(graph);
    }

    fn frame_yuv(w: i32, h: i32, pts: i64) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_YUV420P;
        f.pts = pts;
        f.duration = 1;
        f.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&[0u8; 16]));
        f
    }

    #[test]
    fn init_video_terminates_arrays() {
        let mut ctx = video_ctx();
        ctx.priv_.pixel_formats = vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P];
        ctx.priv_.nb_pixel_formats = 2;
        init_video(&mut ctx).unwrap();
        assert_eq!(ctx.priv_.pixel_formats, vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_NONE]);
        assert_eq!(ctx.priv_.nb_pixel_formats, 2);
        assert_eq!(ctx.priv_.warning_limit, 100);
        // idempotent
        init_video(&mut ctx).unwrap();
        assert_eq!(ctx.priv_.pixel_formats.len(), 3);
    }

    #[test]
    fn init_audio_terminates_arrays() {
        let mut ctx = audio_ctx();
        ctx.priv_.sample_formats = vec![AV_SAMPLE_FMT_S16];
        ctx.priv_.nb_sample_formats = 1;
        ctx.priv_.channel_layouts = vec![AVChannelLayout {
            order: rustmpeg_util::frame::AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        }];
        ctx.priv_.nb_channel_layouts = 1;
        init_audio(&mut ctx).unwrap();
        assert_eq!(ctx.priv_.sample_formats, vec![AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_NONE]);
        assert_eq!(ctx.priv_.channel_layouts.len(), 2);
        assert_eq!(ctx.priv_.channel_layouts[1].nb_channels, 0);
    }

    #[test]
    fn video_peek_and_consume() {
        let mut ctx = video_ctx();
        wire_empty_source(&mut ctx);
        let l = &mut ctx.inputs[0];
        l.format = AV_PIX_FMT_YUV420P;
        l.cfg_format = AV_PIX_FMT_YUV420P;
        l.cfg_w = 16;
        l.cfg_h = 12;
        l.w = 16;
        l.h = 12;
        l.time_base = AVRational::new(1, 25);

        ff_filter_frame(&mut ctx, frame_yuv(16, 12, 7)).unwrap();
        ff_filter_frame(&mut ctx, frame_yuv(16, 12, 8)).unwrap();
        assert_eq!(ff_framequeue_queued_frames(&ctx.inputs[0].fifo), 2);

        let mut out = AVFrame::new();
        assert_eq!(av_buffersink_get_frame_flags(&mut ctx, &mut out, AV_BUFFERSINK_FLAG_PEEK), 0);
        assert_eq!(out.pts, 7);
        assert_eq!(ff_framequeue_queued_frames(&ctx.inputs[0].fifo), 1);
        assert!(ctx.priv_.peeked_frame.is_some());

        let mut out2 = AVFrame::new();
        assert_eq!(av_buffersink_get_frame(&mut ctx, &mut out2), 0);
        assert_eq!(out2.pts, 7);
        assert!(ctx.priv_.peeked_frame.is_none());
        assert_eq!(ff_framequeue_queued_frames(&ctx.inputs[0].fifo), 1);

        let mut out3 = AVFrame::new();
        assert_eq!(av_buffersink_get_frame_flags(&mut ctx, &mut out3, AV_BUFFERSINK_FLAG_NO_REQUEST), 0);
        assert_eq!(out3.pts, 8);

        let mut out4 = AVFrame::new();
        assert_eq!(av_buffersink_get_frame_flags(&mut ctx, &mut out4, AV_BUFFERSINK_FLAG_NO_REQUEST), EAGAIN);

        ff_avfilter_link_set_in_status(&mut ctx, AVERROR_EOF, 9);
        let mut out5 = AVFrame::new();
        assert_eq!(av_buffersink_get_frame(&mut ctx, &mut out5), AVERROR_EOF);
    }

    #[test]
    fn accessors_read_link() {
        let mut ctx = video_ctx();
        let l = &mut ctx.inputs[0];
        l.type_ = AVMEDIA_TYPE_VIDEO;
        l.format = AV_PIX_FMT_YUV420P;
        l.w = 32;
        l.h = 24;
        l.time_base = AVRational::new(1, 30);
        l.sample_aspect_ratio = AVRational::new(4, 3);
        l.colorspace = AVCOL_SPC_BT709;
        l.color_range = AVCOL_RANGE_JPEG;
        l.alpha_mode = AVALPHA_MODE_STRAIGHT;
        l.chroma_location = AVCHROMA_LOC_CENTER;
        l.frame_rate = AVRational::new(25, 1);
        l.sample_rate = 48000;
        l.ch_layout = AVChannelLayout {
            order: rustmpeg_util::frame::AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 2,
            mask: 3,
            map: Vec::new(),
        };
        assert_eq!(av_buffersink_get_type(&ctx), AVMEDIA_TYPE_VIDEO);
        assert_eq!(av_buffersink_get_format(&ctx), AV_PIX_FMT_YUV420P);
        assert_eq!(av_buffersink_get_w(&ctx), 32);
        assert_eq!(av_buffersink_get_h(&ctx), 24);
        assert_eq!(av_buffersink_get_time_base(&ctx), AVRational::new(1, 30));
        assert_eq!(av_buffersink_get_sample_aspect_ratio(&ctx), AVRational::new(4, 3));
        assert_eq!(av_buffersink_get_colorspace(&ctx), AVCOL_SPC_BT709);
        assert_eq!(av_buffersink_get_color_range(&ctx), AVCOL_RANGE_JPEG);
        assert_eq!(av_buffersink_get_alpha_mode(&ctx), AVALPHA_MODE_STRAIGHT);
        assert_eq!(av_buffersink_get_chroma_location(&ctx), AVCHROMA_LOC_CENTER);
        assert_eq!(av_buffersink_get_frame_rate(&ctx), AVRational::new(25, 1));
        assert_eq!(av_buffersink_get_channels(&ctx), 2);
        let mut cl = AVChannelLayout::EMPTY;
        av_buffersink_get_ch_layout(&ctx, &mut cl).unwrap();
        assert_eq!(cl.nb_channels, 2);
    }

    #[test]
    fn option_table_shape() {
        let opts = buffersink_options();
        assert_eq!(opts.len(), 5);
        assert_eq!(opts[0].name, "pixel_formats");
        assert_eq!(opts[0].type_, array_type(AVOptionType::PIXEL_FMT));
        assert_eq!(opts[1].name, "colorspaces");
        assert_eq!(opts[4].name, "alphamodes");
        let aopts = abuffersink_options();
        assert_eq!(aopts.len(), 3);
        assert_eq!(aopts[0].name, "sample_formats");
        assert_eq!(aopts[2].name, "channel_layouts");
        assert_eq!(buffersink_class().class_name, "buffersink");
        assert_eq!(abuffersink_class().class_name, "abuffersink");
        let vf = ff_vsink_buffer();
        assert_eq!(vf.p.name, "buffersink");
        assert_eq!(vf.nb_inputs, 1);
        assert_eq!(vf.nb_outputs, 0);
        assert_eq!(vf.flags_internal, FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS);
        assert_eq!(vf.p.inputs[0].type_, AVMEDIA_TYPE_VIDEO);
        let af = ff_asink_abuffer();
        assert_eq!(af.p.name, "abuffersink");
        assert_eq!(af.flags_internal, 0);
        assert_eq!(af.p.inputs[0].type_, AVMEDIA_TYPE_AUDIO);
    }
}
