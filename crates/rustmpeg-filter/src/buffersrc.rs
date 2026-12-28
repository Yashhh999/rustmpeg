//! `libavfilter/buffersrc.c` (FFmpeg release/9.1) — memory buffer source
//! filter (`buffer` / `abuffer`).
//!
//! Clean-room 1:1 port of the upstream source. The filter is the
//! application-facing endpoint that feeds frames into a filter graph:
//! frames are pushed with [`av_buffersrc_add_frame_flags`] (or the
//! [`av_buffersrc_write_frame`] / [`av_buffersrc_add_frame`] wrappers),
//! the stream is closed with [`av_buffersrc_close`], and downstream
//! consumers pull from the output link FIFO.
//!
//! # Mapping onto the local filter model
//!
//! This crate has no `AVFilterGraph` scheduler and no public
//! `AVFilterContext`/`AVFilterLink` types, so this module carries a small,
//! self-contained model of the pieces `buffersrc.c` touches:
//!
//! * [`AVFilterContext`] owns the [`BufferSourceContext`] private state
//!   (`priv_`) and the single output [`AVFilterLink`] (`outputs[0]`).
//! * [`AVFilterLink`] models the public link fields (`type_`, `format`,
//!   `w`/`h`, `sample_aspect_ratio`, `colorspace`/`color_range`,
//!   `sample_rate`/`ch_layout`, `time_base`, `side_data`, `alpha_mode`,
//!   `chroma_location`, `hw_frames_ctx`) plus the internal
//!   `FilterLinkInternal` state that `buffersrc.c` observes: the frame
//!   FIFO (`fifo`), the input status (`status_in`/`status_in_pts`),
//!   `frame_wanted_out`/`frame_blocked_in`, and the configured
//!   `cfg_format`/`cfg_w`/`cfg_h` used by `ff_filter_frame()`'s
//!   consistency check.
//! * [`ff_filter_frame`] is a local re-implementation of the
//!   `libavfilter/avfilter.c` function with the same name: it runs the
//!   `ff_inlink_check_frame_params()` consistency check (honouring the
//!   destination filter's `flags_internal`, carried as
//!   [`AVFilterLink::dst_flags_internal`]), the audio format/layout/
//!   sample-rate checks and the audio `duration` rescale, then appends
//!   the frame to the link FIFO. The graph scheduler
//!   (`ff_filter_graph_run_once`, used by `push_frame`) is not modelled:
//!   [`push_frame`] is a no-op that returns 0, exactly like a graph with
//!   no runnable filters.
//! * `av_log` output is not modelled (the C log context is the private
//!   struct, which is not an `OptObject` here); the log calls are kept
//!   with the exact upstream strings so the behaviour is faithful, but
//!   they are passed a `None` context.
//!
//! # Documented limits
//!
//! * Hardware frames are not modelled: `hw_frames_ctx` is carried as an
//!   opaque [`AVBufferRef`] (refcounted, copied on `parameters_set` and
//!   `config_props`), but the `AVHWFramesContext` payload is not
//!   inspected. `query_formats` therefore uses `pix_fmt` itself where the
//!   C would read `((AVHWFramesContext *)hw_frames_ctx->data)->sw_format`
//!   for a HWACCEL pixel format.
//! * `av_channel_layout_copy` / `av_frame_side_data_clone` allocation
//!   failures are not modelled (the Rust helpers are infallible clones).
//! * `push_frame` (`AV_BUFFERSRC_FLAG_PUSH`) does not run a graph; it
//!   returns 0. The frame still lands in the output FIFO.
//! * The `AVOption` tables are metadata parity only: offsets are computed
//!   with `offset_of!` on the Rust struct (which does not match the C
//!   layout), and options are applied by direct field assignment or
//!   [`av_buffersrc_parameters_set`], not through `av_opt_set`.
//! * `ff_filter_frame`'s video consistency check compares against
//!   `link.format`/`link.w`/`link.h` (the post-`config_props` values)
//!   instead of the graph-owned `cfg_*` fields; in the standalone model
//!   they are the same values.

use std::collections::VecDeque;

use rustmpeg_util::buffer::{av_buffer_ref, av_buffer_unref, AVBufferRef};
use rustmpeg_util::error::{averror, fferrtag, AVERROR_BUG, AVERROR_EOF, AVERROR_PATCHWELCOME};
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_clone, av_frame_move_ref, AV_CHANNEL_ORDER_NATIVE,
    AV_CHANNEL_ORDER_UNSPEC, AVChannelLayout, AVFrame, AVFrameSideData,
};
use rustmpeg_util::side_data::{av_frame_side_data_clone, av_frame_side_data_free};
use rustmpeg_util::log::{
    av_log, av_log_once, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_VERBOSE, AV_LOG_WARNING,
};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::opt::{
    AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM, AVClass, AVOption,
    AVOptionType, OptDefaultValue,
};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_FLOAT, AV_PIX_FMT_FLAG_HWACCEL,
    AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_FLAG_RGB, AV_PIX_FMT_FLAG_XYZ, AV_PIX_FMT_NONE,
    AV_PIX_FMT_YUVJ420P, AV_PIX_FMT_YUVJ444P,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{av_get_sample_fmt_name, AV_SAMPLE_FMT_NONE};
use rustmpeg_util::timestamp::av_ts_make_time_string;

// ---------------------------------------------------------------- errors

const EINVAL: i32 = averror(22);
const ENOMEM: i32 = averror(12);

/// `FFERROR_BUFFERSRC_EMPTY` (`filters.h`: `FFERRTAG('M','P','T','Y')`).
pub const FFERROR_BUFFERSRC_EMPTY: i32 = fferrtag(b'M', b'P', b'T', b'Y');

/// `AVERROR(EOF)` — the positive sentinel `1` (POSIX `EOF` is `-1`).
pub const AVERROR_POSIX_EOF: i32 = 1;

// ------------------------------------------------------------- media type

/// `AVMEDIA_TYPE_UNKNOWN`.
pub const AVMEDIA_TYPE_UNKNOWN: i32 = -1;
/// `AVMEDIA_TYPE_VIDEO`.
pub const AVMEDIA_TYPE_VIDEO: i32 = 0;
/// `AVMEDIA_TYPE_AUDIO`.
pub const AVMEDIA_TYPE_AUDIO: i32 = 1;

// ------------------------------------------------------------------ flags

/// `AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT`: do not check for format changes.
pub const AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT: i32 = 1 << 0;
/// `AV_BUFFERSRC_FLAG_PUSH`: immediately push the frame to the output.
pub const AV_BUFFERSRC_FLAG_PUSH: i32 = 1 << 2;
/// `AV_BUFFERSRC_FLAG_KEEP_REF`: keep a reference to the frame.
pub const AV_BUFFERSRC_FLAG_KEEP_REF: i32 = 1 << 3;

/// `FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE` (`filters.h`).
pub const FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE: i32 = 1 << 1;
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT` (`filters.h`).
pub const FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT: i32 = 1 << 2;
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS` (`filters.h`).
pub const FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS: i32 =
    FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE | FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;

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

// Local aliases for the yuvj formats not re-exported by rustmpeg-util.
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_YUVJ440P: i32 = 32;
const AV_PIX_FMT_YUVJ411P: i32 = 138;

// ------------------------------------------------------------- name tables

/// `av_color_space_name` (`pixdesc.c`): `NULL` for out-of-range values.
#[must_use]
pub fn av_color_space_name(space: i32) -> Option<&'static str> {
    const NAMES: [Option<&'static str>; AVCOL_SPC_NB as usize] = [
        Some("gbr"),
        Some("bt709"),
        Some("unknown"),
        Some("reserved"),
        Some("fcc"),
        Some("bt470bg"),
        Some("smpte170m"),
        Some("smpte240m"),
        Some("ycgco"),
        Some("bt2020nc"),
        Some("bt2020c"),
        Some("smpte2085"),
        Some("chroma-derived-nc"),
        Some("chroma-derived-c"),
        Some("ictcp"),
        Some("ipt-c2"),
        Some("ycgco-re"),
        Some("ycgco-ro"),
    ];
    if (0..AVCOL_SPC_NB).contains(&space) {
        NAMES[space as usize]
    } else {
        None
    }
}

/// `av_color_range_name` (`pixdesc.c`).
#[must_use]
pub fn av_color_range_name(range: i32) -> Option<&'static str> {
    const NAMES: [Option<&'static str>; AVCOL_RANGE_NB as usize] =
        [Some("unknown"), Some("tv"), Some("pc")];
    if (0..AVCOL_RANGE_NB).contains(&range) {
        NAMES[range as usize]
    } else {
        None
    }
}

/// `av_alpha_mode_name` (`pixdesc.c`).
#[must_use]
pub fn av_alpha_mode_name(mode: i32) -> Option<&'static str> {
    const NAMES: [Option<&'static str>; AVALPHA_MODE_NB as usize] =
        [Some("unspecified"), Some("premultiplied"), Some("straight")];
    if (0..AVALPHA_MODE_NB).contains(&mode) {
        NAMES[mode as usize]
    } else {
        None
    }
}

/// `av_chroma_location_name` (`pixdesc.c`).
#[must_use]
pub fn av_chroma_location_name(location: i32) -> Option<&'static str> {
    const NAMES: [Option<&'static str>; AVCHROMA_LOC_NB as usize] = [
        Some("unspecified"),
        Some("left"),
        Some("center"),
        Some("topleft"),
        Some("top"),
        Some("bottomleft"),
        Some("bottom"),
    ];
    if (0..AVCHROMA_LOC_NB).contains(&location) {
        NAMES[location as usize]
    } else {
        None
    }
}

/// `av_get_sample_fmt_name` printing `(null)` like C `printf("%s", NULL)`.
fn sample_fmt_name_or_null(fmt: i32) -> &'static str {
    av_get_sample_fmt_name(fmt).unwrap_or("(null)")
}

// ============================================================ private data

/// `BufferSourceContext` — the filter private data.
#[derive(Clone, Debug)]
pub struct BufferSourceContext {
    /// `time_base`: time base to set in the output link.
    pub time_base: AVRational,
    /// `frame_rate`: frame rate to set in the output link.
    pub frame_rate: AVRational,
    /// `nb_failed_requests`.
    pub nb_failed_requests: u32,
    /// `warning_limit`.
    pub warning_limit: u32,

    // video only
    /// `w`.
    pub w: i32,
    /// `h`.
    pub h: i32,
    /// `prev_w`.
    pub prev_w: i32,
    /// `prev_h`.
    pub prev_h: i32,
    /// `pix_fmt`.
    pub pix_fmt: i32,
    /// `prev_pix_fmt`.
    pub prev_pix_fmt: i32,
    /// `color_space`.
    pub color_space: i32,
    /// `prev_color_space`.
    pub prev_color_space: i32,
    /// `color_range`.
    pub color_range: i32,
    /// `prev_color_range`.
    pub prev_color_range: i32,
    /// `alpha_mode`.
    pub alpha_mode: i32,
    /// `prev_alpha_mode`.
    pub prev_alpha_mode: i32,
    /// `chroma_location`.
    pub chroma_location: i32,
    /// `prev_chroma_location`.
    pub prev_chroma_location: i32,
    /// `pixel_aspect`.
    pub pixel_aspect: AVRational,
    /// `hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBufferRef>,

    // audio only
    /// `sample_rate`.
    pub sample_rate: i32,
    /// `sample_fmt`.
    pub sample_fmt: i32,
    /// `channels`.
    pub channels: i32,
    /// `ch_layout`.
    pub ch_layout: AVChannelLayout,
    /// `side_data` (C: `AVFrameSideData **`).
    pub side_data: Vec<AVFrameSideData>,
    /// `nb_side_data`.
    pub nb_side_data: i32,

    /// `eof`.
    pub eof: i32,
    /// `last_pts`.
    pub last_pts: i64,
    /// `link_delta`.
    pub link_delta: i32,
    /// `prev_delta`.
    pub prev_delta: i32,
    /// `chroma_loc_warned`.
    pub chroma_loc_warned: i32,
}

impl Default for BufferSourceContext {
    fn default() -> Self {
        Self {
            time_base: AVRational::default(),
            frame_rate: AVRational::default(),
            nb_failed_requests: 0,
            warning_limit: 0,
            w: 0,
            h: 0,
            prev_w: 0,
            prev_h: 0,
            pix_fmt: AV_PIX_FMT_NONE,
            prev_pix_fmt: AV_PIX_FMT_NONE,
            color_space: AVCOL_SPC_UNSPECIFIED,
            prev_color_space: AVCOL_SPC_UNSPECIFIED,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            prev_color_range: AVCOL_RANGE_UNSPECIFIED,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            prev_alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            chroma_location: AVCHROMA_LOC_UNSPECIFIED,
            prev_chroma_location: AVCHROMA_LOC_UNSPECIFIED,
            pixel_aspect: AVRational::default(),
            hw_frames_ctx: None,
            sample_rate: 0,
            sample_fmt: AV_SAMPLE_FMT_NONE,
            channels: 0,
            ch_layout: AVChannelLayout::EMPTY,
            side_data: Vec::new(),
            nb_side_data: 0,
            eof: 0,
            last_pts: 0,
            link_delta: 0,
            prev_delta: 0,
            chroma_loc_warned: 0,
        }
    }
}

// ======================================================= AVBufferSrcParameters

/// `AVBufferSrcParameters` (`buffersrc.h`).
#[derive(Clone, Debug)]
pub struct AVBufferSrcParameters {
    /// video: pixel format, audio: sample format.
    pub format: i32,
    /// Time base for the input frame timestamps.
    pub time_base: AVRational,
    /// Video only, display dimensions.
    pub width: i32,
    /// Video only, display dimensions.
    pub height: i32,
    /// Video only, sample (pixel) aspect ratio.
    pub sample_aspect_ratio: AVRational,
    /// Video only, constant frame rate (0/0 = unknown).
    pub frame_rate: AVRational,
    /// Video with a HWACCEL pixel format only.
    pub hw_frames_ctx: Option<AVBufferRef>,
    /// Audio only, sampling rate.
    pub sample_rate: i32,
    /// Audio only, channel layout.
    pub ch_layout: AVChannelLayout,
    /// Video only, YUV colorspace.
    pub color_space: i32,
    /// Video only, YUV color range.
    pub color_range: i32,
    /// Side data (C: `AVFrameSideData **`).
    pub side_data: Vec<AVFrameSideData>,
    /// Number of side data entries.
    pub nb_side_data: i32,
    /// Video only, alpha mode.
    pub alpha_mode: i32,
    /// Video only, chroma sample location.
    pub chroma_location: i32,
}

impl Default for AVBufferSrcParameters {
    fn default() -> Self {
        Self {
            format: AV_PIX_FMT_NONE,
            time_base: AVRational::default(),
            width: 0,
            height: 0,
            sample_aspect_ratio: AVRational::default(),
            frame_rate: AVRational::default(),
            hw_frames_ctx: None,
            sample_rate: 0,
            ch_layout: AVChannelLayout::EMPTY,
            color_space: AVCOL_SPC_UNSPECIFIED,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            side_data: Vec::new(),
            nb_side_data: 0,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            chroma_location: AVCHROMA_LOC_UNSPECIFIED,
        }
    }
}

/// `av_buffersrc_parameters_alloc()`.
///
/// The C returns `NULL` on allocation failure; Rust has no such path.
#[must_use]
pub fn av_buffersrc_parameters_alloc() -> AVBufferSrcParameters {
    // av_mallocz zeroes the struct, then the four enum fields are set.
    AVBufferSrcParameters::default()
}

// ============================================================ filter model

/// `AVFilterPad` (output pad descriptor).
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
    /// `.outputs`.
    pub outputs: Vec<AVFilterPad>,
    /// `.priv_class`.
    pub priv_class: AVClass,
}

/// `FFFilter` (`filters.h`): the public `AVFilter` plus the internal
/// `priv_size`.
#[derive(Clone)]
pub struct FFFilter {
    /// `.p`.
    pub p: AVFilter,
    /// `.priv_size` (`sizeof(BufferSourceContext)`).
    pub priv_size: usize,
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
/// the Rust model keeps owned `Vec`s (a source filter's config is fresh).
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

/// `AVFilterLink` — the single output link of the source filter.
///
/// Public fields mirror `struct AVFilterLink` (`avfilter.h`); the
/// `FilterLinkInternal` state (`status_in`, `status_in_pts`,
/// `frame_wanted_out`, `frame_blocked_in`, `fifo`, `cfg_*`) is flattened
/// in because the C accesses it through `ff_link_internal(link)`.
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
    /// `hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBufferRef>,

    // FilterLinkInternal (ff_link_internal)
    /// `status_in`.
    pub status_in: i32,
    /// `status_in_pts`.
    pub status_in_pts: i64,
    /// `frame_wanted_out`.
    pub frame_wanted_out: bool,
    /// `frame_blocked_in`.
    pub frame_blocked_in: bool,
    /// `fifo` (the frame queue).
    pub fifo: VecDeque<AVFrame>,
    /// `cfg_format` (set by the graph after `config_props`).
    pub cfg_format: i32,
    /// `cfg_w`.
    pub cfg_w: i32,
    /// `cfg_h`.
    pub cfg_h: i32,
    /// `frame_rate` (the internal `FilterLink.frame_rate`).
    pub frame_rate: AVRational,
    /// Destination filter's `FFFilter.flags_internal`
    /// (C: `fffilter(link->dst->filter)->flags_internal`). 0 when the
    /// link has no destination in the standalone model; `buffersink` /
    /// `abuffersink` set `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS`.
    pub dst_flags_internal: i32,
}

impl Default for AVFilterLink {
    fn default() -> Self {
        Self {
            type_: AVMEDIA_TYPE_VIDEO,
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
            hw_frames_ctx: None,
            status_in: 0,
            status_in_pts: rustmpeg_util::error::AV_NOPTS_VALUE,
            frame_wanted_out: false,
            frame_blocked_in: false,
            fifo: VecDeque::new(),
            cfg_format: AV_PIX_FMT_NONE,
            cfg_w: 0,
            cfg_h: 0,
            frame_rate: AVRational::default(),
            dst_flags_internal: 0,
        }
    }
}

/// `AVFilterContext` — the filter instance.
///
/// Only the fields `buffersrc.c` touches are modelled: `filter`, `priv`,
/// `outputs` and `name`. The C `graph` pointer is not modelled (see
/// [`push_frame`]).
pub struct AVFilterContext {
    /// `filter` (the `FFFilter` this is an instance of).
    pub filter: FFFilter,
    /// `priv` (the `BufferSourceContext`).
    pub priv_: BufferSourceContext,
    /// `outputs` (array of output links).
    pub outputs: Vec<AVFilterLink>,
    /// `name` (instance name, `NULL` when unset).
    pub name: Option<String>,
}

impl std::fmt::Debug for AVFilterContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVFilterContext")
            .field("filter", &self.filter)
            .field("priv_", &self.priv_)
            .field("outputs", &self.outputs)
            .field("name", &self.name)
            .finish()
    }
}

impl AVFilterContext {
    /// Allocate a `buffer` (video source) filter context.
    ///
    /// Mirrors `avfilter_graph_alloc_filter(graph, &ff_vsrc_buffer, name)`:
    /// the private data is zeroed and one output link of type
    /// `AVMEDIA_TYPE_VIDEO` is created.
    #[must_use]
    pub fn new_buffer(name: Option<&str>) -> Self {
        Self::new(ff_vsrc_buffer(), name, AVMEDIA_TYPE_VIDEO)
    }

    /// Allocate an `abuffer` (audio source) filter context.
    #[must_use]
    pub fn new_abuffer(name: Option<&str>) -> Self {
        Self::new(ff_asrc_abuffer(), name, AVMEDIA_TYPE_AUDIO)
    }

    fn new(filter: FFFilter, name: Option<&str>, media_type: i32) -> Self {
        let mut out = AVFilterLink::default();
        out.type_ = media_type;
        Self {
            filter,
            priv_: BufferSourceContext::default(),
            outputs: vec![out],
            name: name.map(str::to_string),
        }
    }

    /// `ctx->outputs[0]` convenience accessor.
    #[must_use]
    pub fn outlink(&self) -> &AVFilterLink {
        &self.outputs[0]
    }
}

// ====================================================== format negotiation

/// `ff_fmt_is_regular_yuv` (`avfiltergraph.c`).
#[must_use]
pub fn ff_fmt_is_regular_yuv(fmt: i32) -> bool {
    let Some(desc) = av_pix_fmt_desc_get(fmt) else {
        return false;
    };
    if desc.nb_components < 3 {
        return false; // Grayscale is explicitly full-range in swscale
    }
    // av_assert1(!(desc->flags & AV_PIX_FMT_FLAG_HWACCEL)) — debug only.
    desc.flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_XYZ | AV_PIX_FMT_FLAG_FLOAT)
        == 0
}

/// `ff_fmt_is_forced_full_range` (`avfiltergraph.c`).
#[must_use]
pub fn ff_fmt_is_forced_full_range(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_YUVJ420P
            | AV_PIX_FMT_YUVJ422P
            | AV_PIX_FMT_YUVJ444P
            | AV_PIX_FMT_YUVJ440P
            | AV_PIX_FMT_YUVJ411P
    )
}

// ============================================================ link helpers

/// `ff_avfilter_link_set_in_status` (`avfilter.c`).
fn ff_avfilter_link_set_in_status(link: &mut AVFilterLink, status: i32, pts: i64) {
    if link.status_in == status {
        return;
    }
    // av_assert0(!li->status_in) — debug only.
    link.status_in = status;
    link.status_in_pts = pts;
    link.frame_wanted_out = false;
    link.frame_blocked_in = false;
}

/// `ff_outlink_get_status` (`avfilter.c`).
#[must_use]
fn ff_outlink_get_status(link: &AVFilterLink) -> i32 {
    link.status_in
}

/// `ff_outlink_set_status` (`filters.h`).
fn ff_outlink_set_status(link: &mut AVFilterLink, status: i32, pts: i64) {
    ff_avfilter_link_set_in_status(link, status, pts);
}

/// `ff_framequeue_queued_frames` (`framequeue.h`).
#[must_use]
fn ff_framequeue_queued_frames(fifo: &VecDeque<AVFrame>) -> usize {
    fifo.len()
}

/// `ff_inlink_check_frame_params` (`avfilter.c`) + `ff_filter_frame`
/// (`avfilter.c`) consistency checks, then the FIFO push.
///
/// The C checks against the graph-owned `li->cfg_format`/`cfg_w`/`cfg_h`
/// and honours the destination filter's `flags_internal`; the standalone
/// model carries both on the link (`cfg_*` mirrored by `config_props`,
/// `dst_flags_internal` set by the caller). On error the C frees the
/// frame; Rust drops it.
fn ff_filter_frame(link: &mut AVFilterLink, mut frame: AVFrame) -> Result<i32, i32> {
    if link.type_ == AVMEDIA_TYPE_VIDEO {
        // int dynamic_flags = fffilter(link->dst->filter)->flags_internal;
        let dynamic_flags = link.dst_flags_internal;
        let format_ok = frame.format == link.cfg_format
            || dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT != 0;
        let size_ok = (frame.width == link.cfg_w && frame.height == link.cfg_h)
            || dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE != 0;
        if !format_ok || !size_ok {
            av_log(
                None,
                AV_LOG_ERROR,
                "Frame size or format changed without filter graph reinitialization\n",
            );
            return Err(EINVAL);
        }
        // av_assert1(frame->alpha_mode == link->alpha_mode) — debug only.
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
    link.frame_blocked_in = false;
    link.frame_wanted_out = false;
    link.fifo.push_back(frame);
    Ok(0)
}

/// `push_frame` (`buffersrc.c`): run the graph until it would block.
///
/// No graph scheduler is modelled, so this is the `AVERROR(EAGAIN)`
/// immediate-exit path and always returns 0.
fn push_frame() -> Result<i32, i32> {
    Ok(0)
}

// ====================================================== param-change checks

/// `CHECK_VIDEO_PARAM_CHANGE` (`buffersrc.c`).
#[allow(clippy::too_many_arguments)]
fn check_video_param_change(
    s: &mut BufferSourceContext,
    width: i32,
    height: i32,
    format: i32,
    csp: i32,
    range: i32,
    alpha: i32,
    chromaloc: i32,
    pts: i64,
    out_time_base: AVRational,
) {
    s.link_delta = i32::from(
        s.w != width
            || s.h != height
            || s.pix_fmt != format
            || s.color_space != csp
            || s.color_range != range
            || s.alpha_mode != alpha
            || s.chroma_location != chromaloc,
    );
    s.prev_delta = i32::from(
        s.prev_w != width
            || s.prev_h != height
            || s.prev_pix_fmt != format
            || s.prev_color_space != csp
            || s.prev_color_range != range
            || s.prev_alpha_mode != alpha
            || s.prev_chroma_location != chromaloc,
    );
    if s.link_delta != 0 {
        let loglevel = if s.prev_delta != 0 {
            AV_LOG_WARNING
        } else {
            AV_LOG_DEBUG
        };
        av_log(
            None,
            loglevel,
            "Changing video frame properties on the fly is not supported by all filters.\n",
        );
        av_log(
            None,
            loglevel,
            &format!(
                "filter context - w: {} h: {} fmt: {} csp: {} range: {} alpha: {} chroma_loc: {}, incoming frame - w: {} h: {} fmt: {} csp: {} range: {} alpha: {} chroma_loc: {} pts_time: {}\n",
                s.w,
                s.h,
                s.pix_fmt,
                av_color_space_name(s.color_space).unwrap_or("(null)"),
                av_color_range_name(s.color_range).unwrap_or("(null)"),
                av_alpha_mode_name(s.alpha_mode).unwrap_or("(null)"),
                av_chroma_location_name(s.chroma_location).unwrap_or("(null)"),
                width,
                height,
                format,
                av_color_space_name(csp).unwrap_or("(null)"),
                av_color_range_name(range).unwrap_or("(null)"),
                av_alpha_mode_name(alpha).unwrap_or("(null)"),
                av_chroma_location_name(chromaloc).unwrap_or("(null)"),
                av_ts_make_time_string(pts, &out_time_base),
            ),
        );
    }
    if s.prev_delta != 0 {
        if s.link_delta == 0 {
            av_log(
                None,
                AV_LOG_VERBOSE,
                &format!(
                    "video frame properties congruent with link at pts_time: {}\n",
                    av_ts_make_time_string(pts, &out_time_base)
                ),
            );
        }
        s.prev_w = width;
        s.prev_h = height;
        s.prev_pix_fmt = format;
        s.prev_color_space = csp;
        s.prev_color_range = range;
        s.prev_alpha_mode = alpha;
        s.prev_chroma_location = chromaloc;
    }
}

/// `CHECK_AUDIO_PARAM_CHANGE` (`buffersrc.c`).
fn check_audio_param_change(
    s: &BufferSourceContext,
    srate: i32,
    layout: &AVChannelLayout,
    format: i32,
    pts: i64,
    out_time_base: AVRational,
) -> Result<(), i32> {
    if s.sample_fmt != format
        || s.sample_rate != srate
        || s.ch_layout.compare(layout) != 0
        || s.channels != layout.nb_channels
    {
        av_log(
            None,
            AV_LOG_INFO,
            &format!(
                "filter context - fmt: {} r: {} layout: {:X} ch: {}, incoming frame - fmt: {} r: {} layout: {:X} ch: {} pts_time: {}\n",
                sample_fmt_name_or_null(s.sample_fmt),
                s.sample_rate,
                if s.ch_layout.order == AV_CHANNEL_ORDER_NATIVE {
                    s.ch_layout.mask
                } else {
                    0
                },
                s.channels,
                sample_fmt_name_or_null(format),
                srate,
                if layout.order == AV_CHANNEL_ORDER_NATIVE {
                    layout.mask
                } else {
                    0
                },
                layout.nb_channels,
                av_ts_make_time_string(pts, &out_time_base),
            ),
        );
        av_log(
            None,
            AV_LOG_ERROR,
            "Changing audio frame properties on the fly is not supported.\n",
        );
        return Err(EINVAL);
    }
    Ok(())
}

// ============================================================ public API

/// `av_buffersrc_parameters_set()`.
///
/// May be called multiple times; later calls override earlier ones.
pub fn av_buffersrc_parameters_set(
    ctx: &mut AVFilterContext,
    param: &AVBufferSrcParameters,
) -> Result<i32, i32> {
    let s = &mut ctx.priv_;

    if param.time_base.num > 0 && param.time_base.den > 0 {
        s.time_base = param.time_base;
    }

    match ctx.filter.p.outputs[0].type_ {
        AVMEDIA_TYPE_VIDEO => {
            if param.format != AV_PIX_FMT_NONE {
                s.pix_fmt = param.format;
                s.prev_pix_fmt = param.format;
            }
            if param.width > 0 {
                s.w = param.width;
                s.prev_w = param.width;
            }
            if param.height > 0 {
                s.h = param.height;
                s.prev_h = param.height;
            }
            if param.sample_aspect_ratio.num > 0 && param.sample_aspect_ratio.den > 0 {
                s.pixel_aspect = param.sample_aspect_ratio;
            }
            if param.frame_rate.num > 0 && param.frame_rate.den > 0 {
                s.frame_rate = param.frame_rate;
            }
            if let Some(hw) = &param.hw_frames_ctx {
                av_buffer_unref(&mut s.hw_frames_ctx);
                s.hw_frames_ctx = av_buffer_ref(hw);
                if s.hw_frames_ctx.is_none() {
                    return Err(ENOMEM);
                }
            }
            if param.color_space != AVCOL_SPC_UNSPECIFIED {
                s.color_space = param.color_space;
                s.prev_color_space = param.color_space;
            }
            if param.color_range != AVCOL_RANGE_UNSPECIFIED {
                s.color_range = param.color_range;
                s.prev_color_range = param.color_range;
            }
            if param.alpha_mode != AVALPHA_MODE_UNSPECIFIED {
                s.alpha_mode = param.alpha_mode;
                s.prev_alpha_mode = param.alpha_mode;
            }
            if param.chroma_location != AVCHROMA_LOC_UNSPECIFIED {
                s.chroma_location = param.chroma_location;
                s.prev_chroma_location = param.chroma_location;
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            if param.format != AV_SAMPLE_FMT_NONE {
                s.sample_fmt = param.format;
            }
            if param.sample_rate > 0 {
                s.sample_rate = param.sample_rate;
            }
            if param.ch_layout.nb_channels != 0 {
                // av_channel_layout_copy(&s->ch_layout, &param->ch_layout)
                s.ch_layout = param.ch_layout.copy();
            }
        }
        _ => return Err(AVERROR_BUG),
    }

    if param.nb_side_data > 0 {
        av_frame_side_data_free(&mut s.side_data);
        s.nb_side_data = 0;
    }
    for i in 0..param.nb_side_data.max(0) as usize {
        let ret = av_frame_side_data_clone(
            &mut s.side_data,
            param.side_data.get(i),
            0,
        );
        if ret < 0 {
            av_frame_side_data_free(&mut s.side_data);
            s.nb_side_data = 0;
            return Err(ret);
        }
    }
    s.nb_side_data = s.side_data.len() as i32;

    Ok(0)
}

/// `av_buffersrc_write_frame()`: add a frame, keeping a reference.
pub fn av_buffersrc_write_frame(
    ctx: &mut AVFilterContext,
    frame: &AVFrame,
) -> Result<i32, i32> {
    av_buffersrc_add_frame_flags(ctx, Some(frame.clone()), AV_BUFFERSRC_FLAG_KEEP_REF)
}

/// `av_buffersrc_add_frame()`: add a frame, taking ownership of its refs.
pub fn av_buffersrc_add_frame(ctx: &mut AVFilterContext, frame: AVFrame) -> Result<i32, i32> {
    av_buffersrc_add_frame_flags(ctx, Some(frame), 0)
}

/// `av_buffersrc_add_frame_flags()`.
///
/// `frame == None` marks EOF (equivalent to [`av_buffersrc_close`]). The
/// Rust signature consumes the frame either way; with
/// `AV_BUFFERSRC_FLAG_KEEP_REF` the C leaves the caller's frame untouched,
/// here the caller's value is moved in and cloned instead.
pub fn av_buffersrc_add_frame_flags(
    ctx: &mut AVFilterContext,
    frame: Option<AVFrame>,
    flags: i32,
) -> Result<i32, i32> {
    ctx.priv_.nb_failed_requests = 0;

    let mut frame = match frame {
        Some(frame) => frame,
        None => {
            let last_pts = ctx.priv_.last_pts;
            return av_buffersrc_close(ctx, last_pts, flags);
        }
    };
    let s = &mut ctx.priv_;
    if s.eof != 0 {
        return Err(AVERROR_EOF);
    }

    // C signed overflow is undefined; wrapping matches two's complement.
    s.last_pts = frame.pts.wrapping_add(frame.duration);

    let refcounted = frame.buf[0].is_some();

    if flags & AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT == 0 {
        match ctx.outputs[0].type_ {
            AVMEDIA_TYPE_VIDEO => {
                let out_time_base = ctx.outputs[0].time_base;
                check_video_param_change(
                    s,
                    frame.width,
                    frame.height,
                    frame.format,
                    frame.colorspace,
                    frame.color_range,
                    frame.alpha_mode,
                    frame.chroma_location,
                    frame.pts,
                    out_time_base,
                );
            }
            AVMEDIA_TYPE_AUDIO => {
                // For layouts unknown on input but known on link after negotiation.
                if frame.ch_layout.order == AV_CHANNEL_ORDER_UNSPEC
                    && frame.ch_layout.nb_channels == s.ch_layout.nb_channels
                {
                    frame.ch_layout = s.ch_layout.copy();
                }
                let out_time_base = ctx.outputs[0].time_base;
                check_audio_param_change(
                    s,
                    frame.sample_rate,
                    &frame.ch_layout,
                    frame.format,
                    frame.pts,
                    out_time_base,
                )?;
            }
            _ => return Err(EINVAL),
        }
    }

    let copy;
    if refcounted && flags & AV_BUFFERSRC_FLAG_KEEP_REF == 0 {
        // av_frame_alloc() + av_frame_move_ref(copy, frame)
        let mut c = av_frame_alloc();
        av_frame_move_ref(&mut c, &mut frame);
        copy = c;
    } else {
        // av_frame_clone(frame)
        copy = av_frame_clone(&frame).ok_or(ENOMEM)?;
    }

    let mut copy = copy;
    if copy.colorspace == AVCOL_SPC_UNSPECIFIED {
        copy.colorspace = ctx.outputs[0].colorspace;
    }
    if copy.color_range == AVCOL_RANGE_UNSPECIFIED {
        copy.color_range = ctx.outputs[0].color_range;
    }
    if copy.alpha_mode == AVALPHA_MODE_UNSPECIFIED {
        copy.alpha_mode = ctx.outputs[0].alpha_mode;
    }
    if copy.chroma_location == AVCHROMA_LOC_UNSPECIFIED {
        copy.chroma_location = ctx.outputs[0].chroma_location;
        // The input never said where its chroma sits, so it is assumed to
        // be compatible with whatever the rest of the graph settled on.
        if copy.chroma_location != AVCHROMA_LOC_UNSPECIFIED {
            av_log_once(
                None,
                AV_LOG_WARNING,
                AV_LOG_VERBOSE,
                &mut s.chroma_loc_warned,
                &format!(
                    "Input has no chroma sample location, assuming {}\n",
                    av_chroma_location_name(copy.chroma_location).unwrap_or("(null)")
                ),
            );
        }
    }

    ff_filter_frame(&mut ctx.outputs[0], copy)?;

    if flags & AV_BUFFERSRC_FLAG_PUSH != 0 {
        push_frame()?;
    }

    if s.warning_limit != 0
        && ff_framequeue_queued_frames(&ctx.outputs[0].fifo) >= s.warning_limit as usize
    {
        let name = ctx
            .name
            .clone()
            .unwrap_or_else(|| ctx.filter.p.name.to_string());
        av_log(
            None,
            AV_LOG_WARNING,
            &format!(
                "{} buffers queued in {}, something may be wrong.\n",
                s.warning_limit, name
            ),
        );
        s.warning_limit = s.warning_limit.wrapping_mul(10);
    }

    Ok(0)
}

/// `av_buffersrc_close()`: close the buffer source after EOF.
pub fn av_buffersrc_close(
    ctx: &mut AVFilterContext,
    pts: i64,
    flags: i32,
) -> Result<i32, i32> {
    let s = &mut ctx.priv_;
    s.eof = 1;
    ff_avfilter_link_set_in_status(&mut ctx.outputs[0], AVERROR_EOF, pts);
    if flags & AV_BUFFERSRC_FLAG_PUSH != 0 {
        push_frame()?;
    }
    Ok(0)
}

/// `av_buffersrc_get_status()`: 0 or `AVERROR(EOF)` (the positive `1`
/// sentinel) once the source has been closed.
pub fn av_buffersrc_get_status(ctx: &mut AVFilterContext) -> i32 {
    let s = &mut ctx.priv_;
    if s.eof == 0 && ff_outlink_get_status(&ctx.outputs[0]) != 0 {
        s.eof = 1;
    }
    if s.eof != 0 {
        AVERROR_POSIX_EOF
    } else {
        0
    }
}

/// `av_buffersrc_get_nb_failed_requests()`.
#[must_use]
pub fn av_buffersrc_get_nb_failed_requests(ctx: &AVFilterContext) -> u32 {
    ctx.priv_.nb_failed_requests
}

// ============================================================ init/uninit

/// `common_init` (`buffersrc.c`).
pub fn common_init(ctx: &mut AVFilterContext) -> Result<i32, i32> {
    ctx.priv_.warning_limit = 100;
    Ok(0)
}

/// `init_video` (`buffersrc.c`).
pub fn init_video(ctx: &mut AVFilterContext) -> Result<i32, i32> {
    let c = &mut ctx.priv_;

    if c.pix_fmt == AV_PIX_FMT_NONE {
        av_log(None, AV_LOG_ERROR, "Unspecified pixel format\n");
        return Err(EINVAL);
    }
    if let Some(desc) = av_pix_fmt_desc_get(c.pix_fmt) {
        if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 && c.hw_frames_ctx.is_none() {
            av_log(
                None,
                AV_LOG_ERROR,
                "Setting BufferSourceContext.pix_fmt to a HW format requires hw_frames_ctx to be non-NULL!\n",
            );
            return Err(EINVAL);
        }
    }
    if c.w <= 0 || c.h <= 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Invalid size {}x{}\n", c.w, c.h),
        );
        return Err(EINVAL);
    }
    if c.time_base.q2d() <= 0.0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Invalid time base {}/{}\n",
                c.time_base.num, c.time_base.den
            ),
        );
        return Err(EINVAL);
    }

    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "w:{} h:{} pixfmt:{} tb:{}/{} fr:{}/{} sar:{}/{} csp:{} range:{} alpha:{} chroma_loc:{}\n",
            c.w,
            c.h,
            rustmpeg_util::pixfmt::av_pix_fmt_name(c.pix_fmt).unwrap_or("(null)"),
            c.time_base.num,
            c.time_base.den,
            c.frame_rate.num,
            c.frame_rate.den,
            c.pixel_aspect.num,
            c.pixel_aspect.den,
            av_color_space_name(c.color_space).unwrap_or("(null)"),
            av_color_range_name(c.color_range).unwrap_or("(null)"),
            av_alpha_mode_name(c.alpha_mode).unwrap_or("(null)"),
            av_chroma_location_name(c.chroma_location).unwrap_or("(null)"),
        ),
    );

    common_init(ctx)
}

/// `init_audio` (`buffersrc.c`).
pub fn init_audio(ctx: &mut AVFilterContext) -> Result<i32, i32> {
    let s = &mut ctx.priv_;

    if s.sample_fmt == AV_SAMPLE_FMT_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            "Sample format was not set or was invalid\n",
        );
        return Err(EINVAL);
    }

    if s.ch_layout.check() {
        let n = s.ch_layout.nb_channels;
        let buf = s.ch_layout.describe();
        if s.channels != 0 {
            if n != s.channels {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Mismatching channel count {} and layout '{}' ({} channels)\n",
                        s.channels, buf, n
                    ),
                );
                return Err(EINVAL);
            }
        }
        s.channels = n;
    } else if s.channels == 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Neither number of channels nor channel layout specified\n",
        );
        return Err(EINVAL);
    } else {
        // s->ch_layout = FF_COUNT2LAYOUT(s->channels)
        s.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: s.channels,
            mask: 0,
            map: Vec::new(),
        };
        let _buf = s.ch_layout.describe();
    }

    if s.sample_rate <= 0 {
        av_log(None, AV_LOG_ERROR, "Sample rate not set\n");
        return Err(EINVAL);
    }

    if s.time_base.num == 0 {
        s.time_base = AVRational::new(1, s.sample_rate);
    }

    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "tb:{}/{} samplefmt:{} samplerate:{} chlayout:{}\n",
            s.time_base.num,
            s.time_base.den,
            sample_fmt_name_or_null(s.sample_fmt),
            s.sample_rate,
            s.ch_layout.describe(),
        ),
    );

    common_init(ctx)
}

/// `uninit` (`buffersrc.c`).
pub fn uninit(ctx: &mut AVFilterContext) {
    let s = &mut ctx.priv_;
    av_buffer_unref(&mut s.hw_frames_ctx);
    s.ch_layout.uninit();
    av_frame_side_data_free(&mut s.side_data);
    s.nb_side_data = 0;
}

// ======================================================== query_formats

/// `query_formats` (`buffersrc.c`).
///
/// Sets the single output link's format lists. The C uses
/// `ff_set_common_*2()` which only writes a config field when it is still
/// `NULL`; the Rust model assigns the fresh lists unconditionally.
pub fn query_formats(
    ctx: &AVFilterContext,
    cfg_out: &mut AVFilterFormatsConfig,
) -> Result<i32, i32> {
    let c = &ctx.priv_;

    match ctx.outputs[0].type_ {
        AVMEDIA_TYPE_VIDEO => {
            // For HWACCEL formats the C reads the hw_frames_ctx sw_format;
            // not modelled, so pix_fmt is used (see module docs).
            let swfmt = c.pix_fmt;
            cfg_out.formats = vec![c.pix_fmt];
            // force specific colorspace/range downstream only for ordinary YUV
            if ff_fmt_is_regular_yuv(swfmt) {
                cfg_out.color_spaces = vec![c.color_space];
                if ff_fmt_is_forced_full_range(swfmt) {
                    cfg_out.color_ranges = vec![AVCOL_RANGE_JPEG];
                } else {
                    let mut ranges = vec![c.color_range];
                    if c.color_range == AVCOL_RANGE_UNSPECIFIED {
                        // allow implicitly promoting unspecified to mpeg
                        ranges.push(AVCOL_RANGE_MPEG);
                    }
                    cfg_out.color_ranges = ranges;
                }
            }
            if let Some(desc) = av_pix_fmt_desc_get(swfmt) {
                if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
                    let mut modes = vec![c.alpha_mode];
                    if c.alpha_mode == AVALPHA_MODE_UNSPECIFIED {
                        // allow implicitly promoting unspecified to straight
                        modes.push(AVALPHA_MODE_STRAIGHT);
                    }
                    cfg_out.alpha_modes = modes;
                }
                if desc.log2_chroma_w != 0 || desc.log2_chroma_h != 0 {
                    if c.chroma_location != AVCHROMA_LOC_UNSPECIFIED {
                        cfg_out.chroma_locations = vec![c.chroma_location];
                    }
                    // Untagged input places no constraint.
                }
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            cfg_out.formats = vec![c.sample_fmt];
            cfg_out.samplerates = vec![c.sample_rate];
            cfg_out.channel_layouts = vec![c.ch_layout.copy()];
        }
        _ => return Err(EINVAL),
    }

    Ok(0)
}

// ============================================================ config_props

/// `config_props` (`buffersrc.c`): the output pad's `config_props`.
pub fn config_props(
    ctx: &mut AVFilterContext,
    link: &mut AVFilterLink,
) -> Result<i32, i32> {
    let c = &mut ctx.priv_;

    match link.type_ {
        AVMEDIA_TYPE_VIDEO => {
            link.w = c.w;
            link.h = c.h;
            link.sample_aspect_ratio = c.pixel_aspect;

            if let Some(hw) = &c.hw_frames_ctx {
                link.hw_frames_ctx = av_buffer_ref(hw);
                if link.hw_frames_ctx.is_none() {
                    return Err(ENOMEM);
                }
            }
        }
        AVMEDIA_TYPE_AUDIO => {
            if c.ch_layout.nb_channels == 0 || c.ch_layout.order == AV_CHANNEL_ORDER_UNSPEC {
                c.ch_layout = link.ch_layout.copy();
            }
        }
        _ => return Err(EINVAL),
    }

    for i in 0..c.nb_side_data.max(0) as usize {
        let ret = av_frame_side_data_clone(&mut link.side_data, c.side_data.get(i), 0);
        if ret < 0 {
            av_frame_side_data_free(&mut link.side_data);
            link.nb_side_data = 0;
            return Err(ret);
        }
    }
    link.nb_side_data = link.side_data.len() as i32;

    link.time_base = c.time_base;
    link.frame_rate = c.frame_rate;
    // The graph would publish the negotiated values here; mirror them so
    // ff_filter_frame()'s consistency check sees the configured geometry.
    link.cfg_format = link.format;
    link.cfg_w = link.w;
    link.cfg_h = link.h;
    Ok(0)
}

// ================================================================ activate

/// `activate` (`buffersrc.c`).
pub fn activate(ctx: &mut AVFilterContext) -> i32 {
    let outlink = &mut ctx.outputs[0];
    let c = &mut ctx.priv_;

    if c.eof == 0 && ff_outlink_get_status(outlink) != 0 {
        c.eof = 1;
        return 0;
    }

    if c.eof != 0 {
        ff_outlink_set_status(outlink, AVERROR_EOF, c.last_pts);
        return 0;
    }
    c.nb_failed_requests += 1;
    FFERROR_BUFFERSRC_EMPTY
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

fn opt_const(
    name: &str,
    value: i64,
    min: f64,
    max: f64,
    flags: i32,
    unit: &str,
) -> AVOption {
    opt(
        name,
        "",
        0,
        AVOptionType::CONST,
        OptDefaultValue::Int(value),
        min,
        max,
        flags,
        Some(unit),
    )
}

/// `buffer_options` (`buffersrc.c`).
pub fn buffer_options() -> Vec<AVOption> {
    let int_max = i32::MAX as f64;
    let dbl_max = f64::MAX;
    vec![
        opt("width", "", core::mem::offset_of!(BufferSourceContext, w), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
        opt("video_size", "", core::mem::offset_of!(BufferSourceContext, w), AVOptionType::IMAGE_SIZE, OptDefaultValue::Int(0), 0.0, 0.0, V_FLAGS, None),
        opt("height", "", core::mem::offset_of!(BufferSourceContext, h), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, int_max, V_FLAGS, None),
        opt("pix_fmt", "", core::mem::offset_of!(BufferSourceContext, pix_fmt), AVOptionType::PIXEL_FMT, OptDefaultValue::Int(AV_PIX_FMT_NONE as i64), AV_PIX_FMT_NONE as f64, int_max, V_FLAGS, None),
        opt("sar", "sample aspect ratio", core::mem::offset_of!(BufferSourceContext, pixel_aspect), AVOptionType::RATIONAL, OptDefaultValue::Double(0.0), 0.0, dbl_max, V_FLAGS, None),
        opt("pixel_aspect", "sample aspect ratio", core::mem::offset_of!(BufferSourceContext, pixel_aspect), AVOptionType::RATIONAL, OptDefaultValue::Double(0.0), 0.0, dbl_max, V_FLAGS, None),
        opt("time_base", "", core::mem::offset_of!(BufferSourceContext, time_base), AVOptionType::RATIONAL, OptDefaultValue::Double(0.0), 0.0, dbl_max, V_FLAGS, None),
        opt("frame_rate", "", core::mem::offset_of!(BufferSourceContext, frame_rate), AVOptionType::RATIONAL, OptDefaultValue::Double(0.0), 0.0, dbl_max, V_FLAGS, None),
        opt("colorspace", "select colorspace", core::mem::offset_of!(BufferSourceContext, color_space), AVOptionType::INT, OptDefaultValue::Int(AVCOL_SPC_UNSPECIFIED as i64), 0.0, (AVCOL_SPC_NB - 1) as f64, V_FLAGS, Some("colorspace")),
        opt_const("gbr", AVCOL_SPC_RGB as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("bt709", AVCOL_SPC_BT709 as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("unknown", AVCOL_SPC_UNSPECIFIED as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("fcc", AVCOL_SPC_FCC as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("bt470bg", AVCOL_SPC_BT470BG as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("smpte170m", AVCOL_SPC_SMPTE170M as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("smpte240m", AVCOL_SPC_SMPTE240M as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("ycgco", AVCOL_SPC_YCGCO as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("ycgco-re", AVCOL_SPC_YCGCO_RE as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("ycgco-ro", AVCOL_SPC_YCGCO_RO as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("bt2020nc", AVCOL_SPC_BT2020_NCL as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("bt2020c", AVCOL_SPC_BT2020_CL as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("smpte2085", AVCOL_SPC_SMPTE2085 as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("chroma-derived-nc", AVCOL_SPC_CHROMA_DERIVED_NCL as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("chroma-derived-c", AVCOL_SPC_CHROMA_DERIVED_CL as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("ictcp", AVCOL_SPC_ICTCP as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt_const("ipt-c2", AVCOL_SPC_IPT_C2 as i64, i32::MIN as f64, i32::MAX as f64, V_FLAGS, "colorspace"),
        opt("range", "select color range", core::mem::offset_of!(BufferSourceContext, color_range), AVOptionType::INT, OptDefaultValue::Int(AVCOL_RANGE_UNSPECIFIED as i64), 0.0, (AVCOL_RANGE_NB - 1) as f64, V_FLAGS, Some("range")),
        opt_const("unspecified", AVCOL_RANGE_UNSPECIFIED as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("unknown", AVCOL_RANGE_UNSPECIFIED as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("limited", AVCOL_RANGE_MPEG as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("tv", AVCOL_RANGE_MPEG as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("mpeg", AVCOL_RANGE_MPEG as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("full", AVCOL_RANGE_JPEG as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("pc", AVCOL_RANGE_JPEG as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt_const("jpeg", AVCOL_RANGE_JPEG as i64, 0.0, 0.0, V_FLAGS, "range"),
        opt("alpha_mode", "select alpha mode", core::mem::offset_of!(BufferSourceContext, alpha_mode), AVOptionType::INT, OptDefaultValue::Int(AVALPHA_MODE_UNSPECIFIED as i64), 0.0, (AVCOL_RANGE_NB - 1) as f64, V_FLAGS, Some("alpha")),
        opt_const("unspecified", AVALPHA_MODE_UNSPECIFIED as i64, 0.0, 0.0, V_FLAGS, "alpha"),
        opt_const("unknown", AVALPHA_MODE_UNSPECIFIED as i64, 0.0, 0.0, V_FLAGS, "alpha"),
        opt_const("straight", AVALPHA_MODE_STRAIGHT as i64, 0.0, 0.0, V_FLAGS, "alpha"),
        opt_const("premultiplied", AVALPHA_MODE_PREMULTIPLIED as i64, 0.0, 0.0, V_FLAGS, "alpha"),
        opt("chroma_location", "select chroma sample location", core::mem::offset_of!(BufferSourceContext, chroma_location), AVOptionType::INT, OptDefaultValue::Int(AVCHROMA_LOC_UNSPECIFIED as i64), 0.0, (AVCHROMA_LOC_NB - 1) as f64, V_FLAGS, Some("chroma_loc")),
        opt_const("unspecified", AVCHROMA_LOC_UNSPECIFIED as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("unknown", AVCHROMA_LOC_UNSPECIFIED as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("left", AVCHROMA_LOC_LEFT as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("center", AVCHROMA_LOC_CENTER as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("topleft", AVCHROMA_LOC_TOPLEFT as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("top", AVCHROMA_LOC_TOP as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("bottomleft", AVCHROMA_LOC_BOTTOMLEFT as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
        opt_const("bottom", AVCHROMA_LOC_BOTTOM as i64, 0.0, 0.0, V_FLAGS, "chroma_loc"),
    ]
}

/// `abuffer_options` (`buffersrc.c`).
pub fn abuffer_options() -> Vec<AVOption> {
    let int_max = i32::MAX as f64;
    vec![
        opt("time_base", "", core::mem::offset_of!(BufferSourceContext, time_base), AVOptionType::RATIONAL, OptDefaultValue::Double(0.0), 0.0, int_max, A_FLAGS, None),
        opt("sample_rate", "", core::mem::offset_of!(BufferSourceContext, sample_rate), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, int_max, A_FLAGS, None),
        opt("sample_fmt", "", core::mem::offset_of!(BufferSourceContext, sample_fmt), AVOptionType::SAMPLE_FMT, OptDefaultValue::Int(AV_SAMPLE_FMT_NONE as i64), AV_SAMPLE_FMT_NONE as f64, int_max, A_FLAGS, None),
        opt("channel_layout", "", core::mem::offset_of!(BufferSourceContext, ch_layout), AVOptionType::CHLAYOUT, OptDefaultValue::Str(None), 0.0, 0.0, A_FLAGS, None),
        opt("channels", "", core::mem::offset_of!(BufferSourceContext, channels), AVOptionType::INT, OptDefaultValue::Int(0), 0.0, int_max, A_FLAGS, None),
    ]
}

/// `buffer_class` (`AVFILTER_DEFINE_CLASS(buffer)`).
#[must_use]
pub fn buffer_class() -> AVClass {
    AVClass {
        class_name: "buffer",
        item_name: None,
        option: buffer_options(),
        version: 4_002_660, // LIBAVUTIL_VERSION_INT (61.19.100)
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

/// `abuffer_class` (`AVFILTER_DEFINE_CLASS(abuffer)`).
#[must_use]
pub fn abuffer_class() -> AVClass {
    AVClass {
        class_name: "abuffer",
        item_name: None,
        option: abuffer_options(),
        version: 4_002_660, // LIBAVUTIL_VERSION_INT (61.19.100)
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

/// `ff_vsrc_buffer` (`buffersrc.c`).
#[must_use]
pub fn ff_vsrc_buffer() -> FFFilter {
    FFFilter {
        p: AVFilter {
            name: "buffer",
            description: Some(
                "Buffer video frames, and make them accessible to the filterchain.",
            ),
            outputs: vec![AVFilterPad {
                name: "default",
                type_: AVMEDIA_TYPE_VIDEO,
            }],
            priv_class: buffer_class(),
        },
        priv_size: core::mem::size_of::<BufferSourceContext>(),
    }
}

/// `ff_asrc_abuffer` (`buffersrc.c`).
#[must_use]
pub fn ff_asrc_abuffer() -> FFFilter {
    FFFilter {
        p: AVFilter {
            name: "abuffer",
            description: Some(
                "Buffer audio frames, and make them accessible to the filterchain.",
            ),
            outputs: vec![AVFilterPad {
                name: "default",
                type_: AVMEDIA_TYPE_AUDIO,
            }],
            priv_class: abuffer_class(),
        },
        priv_size: core::mem::size_of::<BufferSourceContext>(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
    use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;

    fn video_ctx() -> AVFilterContext {
        AVFilterContext::new_buffer(Some("src"))
    }

    fn audio_ctx() -> AVFilterContext {
        AVFilterContext::new_abuffer(Some("src"))
    }

    fn frame_yuv(w: i32, h: i32, pts: i64) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_YUV420P;
        f.pts = pts;
        f.duration = 1;
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&[0u8; 16]));
        f
    }

    #[test]
    fn parameters_alloc_defaults() {
        let p = av_buffersrc_parameters_alloc();
        assert_eq!(p.format, AV_PIX_FMT_NONE);
        assert_eq!(p.color_range, AVCOL_RANGE_UNSPECIFIED);
        assert_eq!(p.color_space, AVCOL_SPC_UNSPECIFIED);
        assert_eq!(p.alpha_mode, AVALPHA_MODE_UNSPECIFIED);
        assert_eq!(p.chroma_location, AVCHROMA_LOC_UNSPECIFIED);
        assert_eq!(p.nb_side_data, 0);
    }

    #[test]
    fn init_video_validation() {
        let mut ctx = video_ctx();
        assert_eq!(init_video(&mut ctx).unwrap_err(), EINVAL); // pix_fmt NONE
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        assert_eq!(init_video(&mut ctx).unwrap_err(), EINVAL); // w/h 0
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        // av_q2d(0/0) is NaN and NaN <= 0 is false, so a 0/0 time base is
        // accepted (upstream quirk; the C oracle prints init_video.tb0=0).
        init_video(&mut ctx).unwrap();
        assert_eq!(ctx.priv_.warning_limit, 100);
        ctx.priv_.time_base = AVRational::new(1, 25);
        init_video(&mut ctx).unwrap();
        assert_eq!(ctx.priv_.warning_limit, 100);
    }

    #[test]
    fn init_audio_validation() {
        let mut ctx = audio_ctx();
        assert_eq!(init_audio(&mut ctx).unwrap_err(), EINVAL); // fmt NONE
        ctx.priv_.sample_fmt = AV_SAMPLE_FMT_S16;
        assert_eq!(init_audio(&mut ctx).unwrap_err(), EINVAL); // no layout/channels
        ctx.priv_.channels = 2;
        assert_eq!(init_audio(&mut ctx).unwrap_err(), EINVAL); // rate 0
        ctx.priv_.sample_rate = 44100;
        init_audio(&mut ctx).unwrap();
        assert_eq!(ctx.priv_.time_base, AVRational::new(1, 44100));
        assert_eq!(ctx.priv_.ch_layout.order, AV_CHANNEL_ORDER_UNSPEC);
        assert_eq!(ctx.priv_.ch_layout.nb_channels, 2);
        assert_eq!(ctx.priv_.warning_limit, 100);
    }

    #[test]
    fn video_roundtrip() {
        let mut ctx = video_ctx();
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        ctx.priv_.time_base = AVRational::new(1, 25);
        init_video(&mut ctx).unwrap();
        let mut link = ctx.outlink().clone();
        link.format = AV_PIX_FMT_YUV420P;
        config_props(&mut ctx, &mut link).unwrap();
        assert_eq!(link.w, 16);
        assert_eq!(link.h, 12);
        assert_eq!(link.time_base, AVRational::new(1, 25));

        let f = frame_yuv(16, 12, 7);
        av_buffersrc_add_frame(&mut ctx, f).unwrap();
        assert_eq!(ctx.outputs[0].fifo.len(), 1);
        let out = ctx.outputs[0].fifo.pop_front().unwrap();
        assert_eq!(out.pts, 7);
        assert_eq!(out.format, AV_PIX_FMT_YUV420P);
        assert_eq!(av_buffersrc_get_status(&mut ctx), 0);
        av_buffersrc_close(&mut ctx, 8, 0).unwrap();
        assert_eq!(av_buffersrc_get_status(&mut ctx), AVERROR_POSIX_EOF);
        // A NULL frame takes the av_buffersrc_close() path (which is
        // idempotent and returns 0); the AVERROR_EOF check only applies to
        // non-NULL frames.
        assert_eq!(av_buffersrc_add_frame_flags(&mut ctx, None, 0), Ok(0));
        let f = frame_yuv(16, 12, 9);
        assert_eq!(
            av_buffersrc_add_frame_flags(&mut ctx, Some(f), 0),
            Err(AVERROR_EOF)
        );
    }

    #[test]
    fn audio_roundtrip() {
        let mut ctx = audio_ctx();
        ctx.priv_.sample_fmt = AV_SAMPLE_FMT_S16;
        ctx.priv_.sample_rate = 44100;
        ctx.priv_.channels = 2;
        ctx.priv_.time_base = AVRational::new(1, 44100);
        init_audio(&mut ctx).unwrap();
        let mut link = ctx.outlink().clone();
        link.format = AV_SAMPLE_FMT_S16;
        link.sample_rate = 44100;
        link.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 2,
            mask: 0,
            map: Vec::new(),
        };
        config_props(&mut ctx, &mut link).unwrap();

        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.sample_rate = 44100;
        f.nb_samples = 4;
        f.pts = 0;
        f.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 2,
            mask: 0,
            map: Vec::new(),
        };
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&[0u8; 16]));
        av_buffersrc_add_frame(&mut ctx, f).unwrap();
        let out = ctx.outputs[0].fifo.pop_front().unwrap();
        assert_eq!(out.nb_samples, 4);
        assert_eq!(out.duration, 4 * 44100 / 44100); // rescale(4, 1/44100, 1/44100)
    }

    #[test]
    fn query_formats_video() {
        let mut ctx = video_ctx();
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        ctx.priv_.color_space = AVCOL_SPC_BT709;
        ctx.priv_.color_range = AVCOL_RANGE_UNSPECIFIED;
        ctx.priv_.chroma_location = AVCHROMA_LOC_LEFT;
        let mut cfg = AVFilterFormatsConfig::default();
        query_formats(&ctx, &mut cfg).unwrap();
        assert_eq!(cfg.formats, vec![AV_PIX_FMT_YUV420P]);
        assert_eq!(cfg.color_spaces, vec![AVCOL_SPC_BT709]);
        assert_eq!(cfg.color_ranges, vec![AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_MPEG]);
        assert_eq!(cfg.chroma_locations, vec![AVCHROMA_LOC_LEFT]);
        assert!(cfg.alpha_modes.is_empty());

        let mut ctx = video_ctx();
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV444P;
        let mut cfg = AVFilterFormatsConfig::default();
        query_formats(&ctx, &mut cfg).unwrap();
        assert!(cfg.chroma_locations.is_empty());
    }

    #[test]
    fn activate_counts_failed_requests() {
        let mut ctx = video_ctx();
        ctx.priv_.pix_fmt = AV_PIX_FMT_YUV420P;
        ctx.priv_.w = 16;
        ctx.priv_.h = 12;
        ctx.priv_.time_base = AVRational::new(1, 25);
        init_video(&mut ctx).unwrap();
        assert_eq!(activate(&mut ctx), FFERROR_BUFFERSRC_EMPTY);
        assert_eq!(av_buffersrc_get_nb_failed_requests(&ctx), 1);
        av_buffersrc_add_frame(&mut ctx, frame_yuv(16, 12, 0)).unwrap();
        assert_eq!(av_buffersrc_get_nb_failed_requests(&ctx), 0);
        av_buffersrc_close(&mut ctx, 1, 0).unwrap();
        assert_eq!(activate(&mut ctx), 0);
        assert_eq!(ctx.outputs[0].status_in, AVERROR_EOF);
    }

    #[test]
    fn option_table_shape() {
        let opts = buffer_options();
        assert_eq!(opts[0].name, "width");
        assert_eq!(opts[0].type_, AVOptionType::INT);
        assert_eq!(opts[3].name, "pix_fmt");
        assert_eq!(opts[3].default_val, OptDefaultValue::Int(AV_PIX_FMT_NONE as i64));
        let aopts = abuffer_options();
        assert_eq!(aopts.len(), 5);
        assert_eq!(aopts[2].name, "sample_fmt");
        assert_eq!(buffer_class().class_name, "buffer");
        assert_eq!(abuffer_class().class_name, "abuffer");
        assert_eq!(ff_vsrc_buffer().p.name, "buffer");
        assert_eq!(ff_asrc_abuffer().p.name, "abuffer");
    }
}