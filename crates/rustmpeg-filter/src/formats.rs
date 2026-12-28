//! Port of `libavfilter/formats.c` (FFmpeg release/9.1) — the filter layer's
//! format negotiation core: shared format / channel-layout lists, the merge
//! algorithms (pixel formats, sample formats, sample rates, channel layouts
//! and the generic color-space/range/alpha/chroma lists), the format merger
//! tables, list construction helpers, reference counting, the
//! `ff_set_common_*` query_formats helpers and the list validity checks.
//!
//! # Model
//!
//! Upstream stores a list of supported formats as a refcounted
//! `AVFilterFormats` object and, crucially, tracks every *pointer variable*
//! (`AVFilterFormats *` lvalue, e.g. `link->outcfg.formats`) that points at
//! it in a `AVFilterFormats ***refs` array.  Merging two lists rewrites all
//! of those pointer variables at once so every link that referenced either
//! list now sees the merged list.  That "pointer to a pointer variable"
//! aliasing cannot be expressed with bare references in safe Rust, so this
//! port models each pointer variable as a shared mutable cell:
//!
//! * [`FormatsListRef`]   = `Rc<RefCell<AVFilterFormats>>` — the list object
//!   (interior mutability because merges rewrite the winner in place, and
//!   every alias of the winner must observe the rewrite).
//! * [`FormatsSlot`]      = `Rc<RefCell<Option<FormatsListRef>>>` — one
//!   `AVFilterFormats *` lvalue; `None` is the C `NULL`.
//! * `AVFilterFormats::refs` holds a [`Weak`] handle to every slot that
//!   currently points at the list, so `merge_ref` can repoint them all.
//!
//! The same scheme is used for [`AVFilterChannelLayouts`].  This is
//! observationally equivalent to the C pointer web for all well-formed
//! programs (the C code's use-after-free / double-unref paths are UB and are
//! not reproduced).
//!
//! # Literal-port notes / documented limits
//!
//! * `av_assert0` (always-on) maps to `panic!`/`assert!`; `av_assert1` /
//!   `av_assert2` are no-ops in the reference build (`ASSERT_LEVEL` is
//!   undefined, so they expand to `((void)0)`) and are dropped here too.
//! * Allocation failures (`ENOMEM`) cannot happen in Rust; the `Option`
//!   returns mirror the C `NULL` returns but are never `None` in practice.
//! * `AVFilterContext` / `AVFilterLink` / `FFFilter` are minimal
//!   self-contained stand-ins carrying only the fields `formats.c` reads
//!   (`inputs`/`outputs` link arrays with their `incfg`/`outcfg` format
//!   configs, the link media type, and the filter `formats_state` union).
//! * The `offsetof` values in the merger tables are the C build's values
//!   (see `MERGER_OFFSET_*`); `AVFilterGraph`'s `scale_sws_opts` /
//!   `aresample_swr_opts` offsets are hard-coded from the reference build.
//! * `av_log` output is passed a `None` context (the C log context is the
//!   private filter struct); the exact upstream format strings are kept.
//! * `av_channel_layout_copy` / `av_channel_layout_uninit` are the
//!   infallible Rust clones / `Default::default()` resets.
//! * The C `SET_COMMON_FORMATS` / `SET_COMMON_FORMATS2` macros use their
//!   `fmts` *parameter* as the struct field name (`link->outcfg.fmts` is
//!   macro-expanded to `link->outcfg.channel_layouts`, `...formats`, ...).
//!   Each Rust function spells out its real field.
//! * The pixel-format descriptor fields `formats.c` reads (flags,
//!   log2_chroma_w/h, nb_components) are carried in a local `PIXDESC` table
//!   derived verbatim from the 9.1 build: `rustmpeg-util`'s
//!   `pixdesc_data.rs` comes from an older commit and is missing
//!   `AV_PIX_FMT_FLAG_ALPHA` (and sometimes `AV_PIX_FMT_FLAG_RGB`) on 30
//!   GBRAP/RGBA formats, which would break bit-exact negotiation.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::error::averror;
use rustmpeg_util::frame::AVChannelLayout;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_get_sample_fmt_name, av_sample_fmt_is_planar,
};

// ---------------------------------------------------------------- errors

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = averror(12);

// ------------------------------------------------------------ media types

/// `AVMEDIA_TYPE_UNKNOWN`.
pub const AVMEDIA_TYPE_UNKNOWN: i32 = -1;
/// `AVMEDIA_TYPE_VIDEO`.
pub const AVMEDIA_TYPE_VIDEO: i32 = 0;
/// `AVMEDIA_TYPE_AUDIO`.
pub const AVMEDIA_TYPE_AUDIO: i32 = 1;
/// `AVMEDIA_TYPE_DATA`.
pub const AVMEDIA_TYPE_DATA: i32 = 2;

// -------------------------------------------------------- pixel formats

/// `AV_PIX_FMT_NONE`.
pub const AV_PIX_FMT_NONE: i32 = -1;
/// `AV_PIX_FMT_FLAG_HWACCEL`.
pub const AV_PIX_FMT_FLAG_HWACCEL: u64 = 1 << 3;
/// `AV_PIX_FMT_FLAG_PLANAR`.
pub const AV_PIX_FMT_FLAG_PLANAR: u64 = 1 << 4;
/// `AV_PIX_FMT_FLAG_ALPHA`.
pub const AV_PIX_FMT_FLAG_ALPHA: u64 = 1 << 7;
/// `FF_PIX_FMT_FLAG_SW_FLAT_SUB` (formats.h): software, non-planar,
/// sub-sampled.
pub const FF_PIX_FMT_FLAG_SW_FLAT_SUB: u64 = 1 << 24;

// ---------------------------------------------------------- sample fmt

/// `AV_SAMPLE_FMT_NONE`.
pub const AV_SAMPLE_FMT_NONE: i32 = -1;

// -------------------------------------------------------- channel order

/// `AV_CHANNEL_ORDER_UNSPEC`.
pub const AV_CHANNEL_ORDER_UNSPEC: i32 = 0;
/// `AV_CHANNEL_ORDER_NATIVE`.
pub const AV_CHANNEL_ORDER_NATIVE: i32 = 1;
/// `AV_CHANNEL_ORDER_CUSTOM`.
pub const AV_CHANNEL_ORDER_CUSTOM: i32 = 2;
/// `AV_CHANNEL_ORDER_AMBISONIC`.
pub const AV_CHANNEL_ORDER_AMBISONIC: i32 = 3;

// ---------------------------------------------------------- color space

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
/// `AVCOL_SPC_NB` (not part of the ABI).
pub const AVCOL_SPC_NB: i32 = 18;

// ---------------------------------------------------------- color range

/// `AVCOL_RANGE_UNSPECIFIED`.
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
/// `AVCOL_RANGE_MPEG`.
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG`.
pub const AVCOL_RANGE_JPEG: i32 = 2;
/// `AVCOL_RANGE_NB` (not part of the ABI).
pub const AVCOL_RANGE_NB: i32 = 3;

// ------------------------------------------------------- chroma location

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
/// `AVCHROMA_LOC_NB` (not part of the ABI).
pub const AVCHROMA_LOC_NB: i32 = 7;

// ----------------------------------------------------------- alpha mode

/// `AVALPHA_MODE_UNSPECIFIED`.
pub const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
/// `AVALPHA_MODE_PREMULTIPLIED`.
pub const AVALPHA_MODE_PREMULTIPLIED: i32 = 1;
/// `AVALPHA_MODE_STRAIGHT`.
pub const AVALPHA_MODE_STRAIGHT: i32 = 2;
/// `AVALPHA_MODE_NB` (not part of the ABI).
pub const AVALPHA_MODE_NB: i32 = 3;

// ------------------------------------------------- FFFilter formats state

/// `FF_FILTER_FORMATS_PASSTHROUGH` (filters.h `enum FilterFormatsState`).
pub const FF_FILTER_FORMATS_PASSTHROUGH: u8 = 0;
/// `FF_FILTER_FORMATS_QUERY_FUNC`.
pub const FF_FILTER_FORMATS_QUERY_FUNC: u8 = 1;
/// `FF_FILTER_FORMATS_QUERY_FUNC2`.
pub const FF_FILTER_FORMATS_QUERY_FUNC2: u8 = 2;
/// `FF_FILTER_FORMATS_PIXFMT_LIST`.
pub const FF_FILTER_FORMATS_PIXFMT_LIST: u8 = 3;
/// `FF_FILTER_FORMATS_SAMPLEFMTS_LIST`.
pub const FF_FILTER_FORMATS_SAMPLEFMTS_LIST: u8 = 4;
/// `FF_FILTER_FORMATS_SINGLE_PIXFMT`.
pub const FF_FILTER_FORMATS_SINGLE_PIXFMT: u8 = 5;
/// `FF_FILTER_FORMATS_SINGLE_SAMPLEFMT`.
pub const FF_FILTER_FORMATS_SINGLE_SAMPLEFMT: u8 = 6;

// ------------------------------------------------------ name functions

/// `av_get_pix_fmt_name()`.
#[must_use]
pub fn av_get_pix_fmt_name(fmt: i32) -> Option<&'static str> {
    av_pix_fmt_desc_get(fmt).map(|d| d.name)
}

/// `color_space_names[]` (pixdesc.c).
static COLOR_SPACE_NAMES: [&str; AVCOL_SPC_NB as usize] = [
    "gbr",         // AVCOL_SPC_RGB
    "bt709",       // AVCOL_SPC_BT709
    "unknown",     // AVCOL_SPC_UNSPECIFIED
    "reserved",    // AVCOL_SPC_RESERVED
    "fcc",         // AVCOL_SPC_FCC
    "bt470bg",     // AVCOL_SPC_BT470BG
    "smpte170m",   // AVCOL_SPC_SMPTE170M
    "smpte240m",   // AVCOL_SPC_SMPTE240M
    "ycgco",       // AVCOL_SPC_YCGCO
    "bt2020nc",    // AVCOL_SPC_BT2020_NCL
    "bt2020c",     // AVCOL_SPC_BT2020_CL
    "smpte2085",   // AVCOL_SPC_SMPTE2085
    "chroma-derived-nc", // AVCOL_SPC_CHROMA_DERIVED_NCL
    "chroma-derived-c",  // AVCOL_SPC_CHROMA_DERIVED_CL
    "ictcp",       // AVCOL_SPC_ICTCP
    "ipt-c2",      // AVCOL_SPC_IPT_C2
    "ycgco-re",    // AVCOL_SPC_YCGCO_RE
    "ycgco-ro",    // AVCOL_SPC_YCGCO_RO
];

/// `color_range_names[]` (pixdesc.c).
static COLOR_RANGE_NAMES: [&str; AVCOL_RANGE_NB as usize] = [
    "unknown", // AVCOL_RANGE_UNSPECIFIED
    "tv",      // AVCOL_RANGE_MPEG
    "pc",      // AVCOL_RANGE_JPEG
];

/// `chroma_location_names[]` (pixdesc.c).
static CHROMA_LOCATION_NAMES: [&str; AVCHROMA_LOC_NB as usize] = [
    "unspecified", // AVCHROMA_LOC_UNSPECIFIED
    "left",        // AVCHROMA_LOC_LEFT
    "center",      // AVCHROMA_LOC_CENTER
    "topleft",     // AVCHROMA_LOC_TOPLEFT
    "top",         // AVCHROMA_LOC_TOP
    "bottomleft",  // AVCHROMA_LOC_BOTTOMLEFT
    "bottom",      // AVCHROMA_LOC_BOTTOM
];

/// `alpha_mode_names[]` (pixdesc.c).
static ALPHA_MODE_NAMES: [&str; AVALPHA_MODE_NB as usize] = [
    "unspecified",   // AVALPHA_MODE_UNSPECIFIED
    "premultiplied", // AVALPHA_MODE_PREMULTIPLIED
    "straight",      // AVALPHA_MODE_STRAIGHT
];

/// `av_color_space_name()`.
#[must_use]
pub fn av_color_space_name(space: i32) -> Option<&'static str> {
    if (space as u32) < AVCOL_SPC_NB as u32 {
        Some(COLOR_SPACE_NAMES[space as usize])
    } else {
        None
    }
}

/// `av_color_range_name()`.
#[must_use]
pub fn av_color_range_name(range: i32) -> Option<&'static str> {
    if (range as u32) < AVCOL_RANGE_NB as u32 {
        Some(COLOR_RANGE_NAMES[range as usize])
    } else {
        None
    }
}

/// `av_chroma_location_name()`.
#[must_use]
pub fn av_chroma_location_name(location: i32) -> Option<&'static str> {
    if (location as u32) < AVCHROMA_LOC_NB as u32 {
        Some(CHROMA_LOCATION_NAMES[location as usize])
    } else {
        None
    }
}

/// `av_alpha_mode_name()`.
#[must_use]
pub fn av_alpha_mode_name(alpha_mode: i32) -> Option<&'static str> {
    if (alpha_mode as u32) < AVALPHA_MODE_NB as u32 {
        Some(ALPHA_MODE_NAMES[alpha_mode as usize])
    } else {
        None
    }
}

/// Pixel-format descriptor data `(flags, log2_chroma_w, log2_chroma_h,
/// nb_components)` for formats `0..AV_PIX_FMT_NB`, derived verbatim from the
/// FFmpeg 9.1 build's `libavutil/pixdesc.c` (the oracle).
///
/// `rustmpeg-util`'s `pixdesc_data.rs` is derived from an older commit and
/// is missing `AV_PIX_FMT_FLAG_ALPHA` (and sometimes `AV_PIX_FMT_FLAG_RGB`)
/// on 30 GBRAP/RGBA float/high-bit-depth formats; `formats.c`'s negotiation
/// is bit-exact against the 9.1 build, so the descriptor fields it reads are
/// carried locally.  Names are still read through
/// [`av_pix_fmt_desc_get`] (they match).
static PIXDESC: [(u32, i8, i8, i8); 270] = [
    (16, 1, 1, 3), (0, 1, 0, 3), (32, 0, 0, 3), (32, 0, 0, 3), (16, 1, 0, 3), (16, 0, 0, 3),
    (16, 2, 2, 3), (16, 2, 0, 3), (0, 0, 0, 1), (4, 0, 0, 1), (4, 0, 0, 1), (130, 0, 0, 1),
    (16, 1, 1, 3), (16, 1, 0, 3), (16, 0, 0, 3), (0, 1, 0, 3), (0, 2, 0, 3), (32, 0, 0, 3),
    (36, 0, 0, 3), (32, 0, 0, 3), (32, 0, 0, 3), (36, 0, 0, 3), (32, 0, 0, 3), (16, 1, 1, 3),
    (16, 1, 1, 3), (160, 0, 0, 4), (160, 0, 0, 4), (160, 0, 0, 4), (160, 0, 0, 4), (1, 0, 0, 1),
    (0, 0, 0, 1), (16, 0, 1, 3), (16, 0, 1, 3), (144, 1, 1, 4), (33, 0, 0, 3), (32, 0, 0, 3),
    (33, 0, 0, 3), (32, 0, 0, 3), (33, 0, 0, 3), (32, 0, 0, 3), (33, 0, 0, 3), (32, 0, 0, 3),
    (33, 0, 0, 3), (32, 0, 0, 3), (8, 1, 1, 0), (16, 1, 1, 3), (17, 1, 1, 3), (16, 1, 0, 3),
    (17, 1, 0, 3), (16, 0, 0, 3), (17, 0, 0, 3), (8, 1, 1, 0), (32, 0, 0, 3), (33, 0, 0, 3),
    (32, 0, 0, 3), (33, 0, 0, 3), (128, 0, 0, 2), (33, 0, 0, 3), (32, 0, 0, 3), (17, 1, 1, 3),
    (16, 1, 1, 3), (17, 1, 1, 3), (16, 1, 1, 3), (17, 1, 0, 3), (16, 1, 0, 3), (17, 0, 0, 3),
    (16, 0, 0, 3), (17, 0, 0, 3), (16, 0, 0, 3), (17, 1, 0, 3), (16, 1, 0, 3), (48, 0, 0, 3),
    (49, 0, 0, 3), (48, 0, 0, 3), (49, 0, 0, 3), (48, 0, 0, 3), (49, 0, 0, 3), (48, 0, 0, 3),
    (144, 1, 0, 4), (144, 0, 0, 4), (145, 1, 1, 4), (144, 1, 1, 4), (145, 1, 0, 4), (144, 1, 0, 4),
    (145, 0, 0, 4), (144, 0, 0, 4), (145, 1, 1, 4), (144, 1, 1, 4), (145, 1, 0, 4), (144, 1, 0, 4),
    (145, 0, 0, 4), (144, 0, 0, 4), (145, 1, 1, 4), (144, 1, 1, 4), (145, 1, 0, 4), (144, 1, 0, 4),
    (145, 0, 0, 4), (144, 0, 0, 4), (8, 1, 1, 0), (1024, 0, 0, 3), (1025, 0, 0, 3), (16, 1, 0, 3),
    (16, 1, 0, 3), (17, 1, 0, 3), (161, 0, 0, 4), (160, 0, 0, 4), (161, 0, 0, 4), (160, 0, 0, 4),
    (0, 1, 0, 3), (129, 0, 0, 2), (128, 0, 0, 2), (176, 0, 0, 4), (177, 0, 0, 4), (176, 0, 0, 4),
    (8, 0, 0, 0), (8, 0, 0, 0), (8, 1, 1, 0), (8, 0, 0, 0), (32, 0, 0, 3), (32, 0, 0, 3),
    (32, 0, 0, 3), (32, 0, 0, 3), (17, 1, 1, 3), (16, 1, 1, 3), (17, 1, 1, 3), (16, 1, 1, 3),
    (17, 1, 0, 3), (16, 1, 0, 3), (17, 1, 0, 3), (16, 1, 0, 3), (17, 0, 0, 3), (16, 0, 0, 3),
    (17, 0, 0, 3), (16, 0, 0, 3), (49, 0, 0, 3), (48, 0, 0, 3), (49, 0, 0, 3), (48, 0, 0, 3),
    (16, 2, 0, 3), (288, 0, 0, 3), (288, 0, 0, 3), (288, 0, 0, 3), (288, 0, 0, 3), (288, 0, 0, 3),
    (289, 0, 0, 3), (288, 0, 0, 3), (289, 0, 0, 3), (288, 0, 0, 3), (289, 0, 0, 3), (288, 0, 0, 3),
    (289, 0, 0, 3), (16, 0, 1, 3), (17, 0, 1, 3), (16, 0, 1, 3), (17, 0, 1, 3), (128, 0, 0, 4),
    (129, 0, 0, 4), (8, 0, 0, 0), (16, 1, 1, 3), (17, 1, 1, 3), (177, 0, 0, 4), (176, 0, 0, 4),
    (177, 0, 0, 4), (176, 0, 0, 4), (8, 0, 0, 0), (1, 0, 0, 1), (0, 0, 0, 1), (1, 0, 0, 1),
    (0, 0, 0, 1), (16, 1, 1, 3), (17, 1, 1, 3), (8, 0, 0, 0), (1, 0, 0, 1), (0, 0, 0, 1),
    (561, 0, 0, 3), (560, 0, 0, 3), (689, 0, 0, 4), (688, 0, 0, 4), (8, 0, 0, 0), (8, 0, 0, 0),
    (1, 0, 0, 1), (0, 0, 0, 1), (513, 0, 0, 1), (512, 0, 0, 1), (145, 1, 0, 4), (144, 1, 0, 4),
    (145, 0, 0, 4), (144, 0, 0, 4), (16, 0, 0, 3), (16, 0, 0, 3), (8, 0, 0, 0), (1, 1, 0, 3),
    (0, 1, 0, 3), (32, 0, 0, 3), (33, 0, 0, 3), (32, 0, 0, 3), (33, 0, 0, 3), (17, 1, 0, 3),
    (16, 1, 0, 3), (17, 0, 0, 3), (16, 0, 0, 3), (17, 1, 0, 3), (16, 1, 0, 3), (17, 0, 0, 3),
    (16, 0, 0, 3), (128, 0, 0, 4), (673, 0, 0, 4), (672, 0, 0, 4), (0, 0, 0, 3), (16, 1, 1, 3),
    (17, 1, 1, 3), (1, 1, 0, 3), (0, 1, 0, 3), (5, 0, 0, 3), (0, 0, 0, 3), (1, 0, 0, 3),
    (0, 0, 0, 3), (545, 0, 0, 3), (544, 0, 0, 3), (673, 0, 0, 4), (672, 0, 0, 4), (17, 1, 0, 3),
    (16, 1, 0, 3), (17, 0, 0, 3), (16, 0, 0, 3), (177, 0, 0, 4), (176, 0, 0, 4), (8, 0, 0, 0),
    (128, 0, 0, 4), (128, 0, 0, 4), (0, 0, 0, 3), (5, 0, 0, 3), (0, 0, 0, 3), (545, 0, 0, 3),
    (544, 0, 0, 3), (161, 0, 0, 4), (160, 0, 0, 4), (33, 0, 0, 3), (32, 0, 0, 3), (1, 1, 0, 3),
    (0, 1, 0, 3), (1, 0, 0, 3), (0, 0, 0, 3), (561, 0, 0, 3), (560, 0, 0, 3), (689, 0, 0, 4),
    (688, 0, 0, 4), (513, 0, 0, 1), (512, 0, 0, 1), (8, 0, 0, 0), (1, 0, 0, 1), (0, 0, 0, 1),
    (641, 0, 0, 2), (640, 0, 0, 2), (641, 0, 0, 2), (640, 0, 0, 2), (177, 0, 0, 4), (176, 0, 0, 4),
    (17, 0, 0, 3), (16, 0, 0, 3), (17, 0, 0, 3), (16, 0, 0, 3), (49, 0, 0, 3), (48, 0, 0, 3),
    (49, 0, 0, 3), (48, 0, 0, 3), (8, 0, 0, 0), (8, 0, 0, 0), (1040, 0, 0, 3), (1041, 0, 0, 3),
];

/// `av_pix_fmt_desc_get()` restricted to the fields `formats.c` reads.
fn pixdesc_get(fmt: i32) -> Option<(u32, i8, i8, i8)> {
    if (fmt as u32) < PIXDESC.len() as u32 {
        Some(PIXDESC[fmt as usize])
    } else {
        None
    }
}

// ============================================================ formats

/// The list object: `Rc<RefCell<AVFilterFormats>>`.
pub type FormatsListRef = Rc<RefCell<AVFilterFormats>>;
/// The slot cell behind a [`FormatsSlot`].
pub type FormatsSlotCell = RefCell<Option<FormatsListRef>>;
/// A shared mutable `AVFilterFormats *` lvalue (`None` = C `NULL`).
pub type FormatsSlot = Rc<FormatsSlotCell>;

/// `AVFilterFormats` (formats.h) — a shared list of media formats.
pub struct AVFilterFormats {
    /// `formats`.
    pub formats: Vec<i32>,
    /// `nb_formats`.  Always equal to `formats.len()` (the C code keeps the
    /// count and the array in sync; the invariant is maintained here by
    /// truncating / pushing).
    pub nb_formats: u32,
    /// `refcount`.
    pub refcount: u32,
    /// `refs` — one `Weak` handle per slot that points at this list.
    pub refs: Vec<Weak<FormatsSlotCell>>,
}

impl std::fmt::Debug for AVFilterFormats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVFilterFormats")
            .field("nb_formats", &self.nb_formats)
            .field("formats", &self.formats)
            .field("refcount", &self.refcount)
            .field("nrefs", &self.refs.len())
            .finish()
    }
}

/// The list object: `Rc<RefCell<AVFilterChannelLayouts>>`.
pub type ChannelLayoutsListRef = Rc<RefCell<AVFilterChannelLayouts>>;
/// The slot cell behind a [`ChannelLayoutsSlot`].
pub type ChannelLayoutsSlotCell = RefCell<Option<ChannelLayoutsListRef>>;
/// A shared mutable `AVFilterChannelLayouts *` lvalue (`None` = C `NULL`).
pub type ChannelLayoutsSlot = Rc<ChannelLayoutsSlotCell>;

/// `AVFilterChannelLayouts` (formats.h).
pub struct AVFilterChannelLayouts {
    /// `channel_layouts`.
    pub channel_layouts: Vec<AVChannelLayout>,
    /// `nb_channel_layouts`.
    pub nb_channel_layouts: i32,
    /// `all_layouts` (C `char`; only 0/1 are ever stored).
    pub all_layouts: i32,
    /// `all_counts` (C `char`; only 0/1 are ever stored).
    pub all_counts: i32,
    /// `refcount`.
    pub refcount: u32,
    /// `refs` — one `Weak` handle per slot that points at this list.
    pub refs: Vec<Weak<ChannelLayoutsSlotCell>>,
}

impl std::fmt::Debug for AVFilterChannelLayouts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVFilterChannelLayouts")
            .field("nb_channel_layouts", &self.nb_channel_layouts)
            .field("channel_layouts", &self.channel_layouts)
            .field("all_layouts", &self.all_layouts)
            .field("all_counts", &self.all_counts)
            .field("refcount", &self.refcount)
            .field("nrefs", &self.refs.len())
            .finish()
    }
}

/// `AVFilterFormatsConfig` (avfilter.h): the negotiated format lists.
///
/// Each field is a shared slot (the C struct holds bare pointers whose
/// addresses the lists track).  Cloning this struct shares the slots (C
/// struct assignment would copy the pointer values); the C code never
/// copies configs, so this is not observable.
#[repr(C)]
#[derive(Debug, Default)]
pub struct AVFilterFormatsConfig {
    /// `formats`.
    pub formats: FormatsSlot,
    /// `samplerates`.
    pub samplerates: FormatsSlot,
    /// `channel_layouts`.
    pub channel_layouts: ChannelLayoutsSlot,
    /// `color_spaces`.
    pub color_spaces: FormatsSlot,
    /// `color_ranges`.
    pub color_ranges: FormatsSlot,
    /// `alpha_modes`.
    pub alpha_modes: FormatsSlot,
    /// `chroma_locations`.
    pub chroma_locations: FormatsSlot,
}

/// `FF_FILTER_FORMATS_*` union payload (filters.h `FFFilter.formats`).
///
/// The C union is flattened: `formats_state` selects which member is read.
#[derive(Debug, Default)]
pub struct FFFilterFormats {
    /// `pixels_list` (NULL when unset).
    pub pixels_list: Option<&'static [i32]>,
    /// `samples_list` (NULL when unset).
    pub samples_list: Option<&'static [i32]>,
    /// `pix_fmt`.
    pub pix_fmt: i32,
    /// `sample_fmt`.
    pub sample_fmt: i32,
}

/// `FFFilter` (filters.h) subset: only the `formats_state` / `formats`
/// union that `ff_default_query_formats()` reads.
#[derive(Debug, Default)]
pub struct FFFilter {
    /// `formats_state`.
    pub formats_state: u8,
    /// `formats` union.
    pub formats: FFFilterFormats,
}

/// `AVFilterLink` subset: the media type and the two format configs that
/// `formats.c` touches.
#[derive(Debug, Default)]
pub struct AVFilterLink {
    /// `type`.
    pub type_: i32,
    /// `incfg`.
    pub incfg: AVFilterFormatsConfig,
    /// `outcfg`.
    pub outcfg: AVFilterFormatsConfig,
}

/// `AVFilterContext` subset: the input/output link arrays and the filter
/// definition (for `ff_default_query_formats()`).
#[derive(Debug, Default)]
pub struct AVFilterContext {
    /// `filter` (NULL only in programs that never call
    /// `ff_default_query_formats()`).
    pub filter: Option<Rc<FFFilter>>,
    /// `nb_inputs`.
    pub nb_inputs: u32,
    /// `inputs`.
    pub inputs: Vec<Option<Rc<RefCell<AVFilterLink>>>>,
    /// `nb_outputs`.
    pub nb_outputs: u32,
    /// `outputs`.
    pub outputs: Vec<Option<Rc<RefCell<AVFilterLink>>>>,
}

// ===================================================== reference helpers

/// `FIND_REF_INDEX(ref, idx)`: index of `slot` in `list.refs`, if present.
fn find_ref_index_formats(list: &AVFilterFormats, slot: &FormatsSlot) -> Option<usize> {
    let slot_weak = Rc::downgrade(slot);
    (0..list.refcount as usize).find(|&i| list.refs[i].ptr_eq(&slot_weak))
}

/// `FIND_REF_INDEX(ref, idx)` for channel-layout lists.
fn find_ref_index_channel_layouts(
    list: &AVFilterChannelLayouts,
    slot: &ChannelLayoutsSlot,
) -> Option<usize> {
    let slot_weak = Rc::downgrade(slot);
    (0..list.refcount as usize).find(|&i| list.refs[i].ptr_eq(&slot_weak))
}

/// `MERGE_REF(ret, a, fmts, type, fail_statement)` for format lists: append
/// all of `a`'s refs to `ret`, repoint every slot at `ret`, drop `a`.
fn merge_ref_formats(ret: &FormatsListRef, a: &FormatsListRef) {
    // Collect the slots first so no RefCell borrow is held while repointing.
    let a_refs: Vec<FormatsSlot> = a
        .borrow()
        .refs
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    let a_refcount = a.borrow().refcount;
    {
        let mut rb = ret.borrow_mut();
        rb.refs.reserve(a_refcount as usize);
        for slot in &a_refs {
            rb.refs.push(Rc::downgrade(slot));
            rb.refcount += 1;
        }
    }
    for slot in &a_refs {
        *slot.borrow_mut() = Some(ret.clone());
    }
    // C frees a->refs / a->formats / a; the Rc model drops a when its last
    // handle goes (the slots now point at ret).
}

/// `MERGE_REF(ret, a, channel_layouts, type, fail_statement)` for
/// channel-layout lists.
fn merge_ref_channel_layouts(ret: &ChannelLayoutsListRef, a: &ChannelLayoutsListRef) {
    let a_refs: Vec<ChannelLayoutsSlot> = a
        .borrow()
        .refs
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    let a_refcount = a.borrow().refcount;
    {
        let mut rb = ret.borrow_mut();
        rb.refs.reserve(a_refcount as usize);
        for slot in &a_refs {
            rb.refs.push(Rc::downgrade(slot));
            rb.refcount += 1;
        }
    }
    for slot in &a_refs {
        *slot.borrow_mut() = Some(ret.clone());
    }
}

// ============================================================ merging

/// `MERGE_FORMATS(a, b, fmts, nb, type, check, empty_allowed)` body.
///
/// Returns `Some(ret)` for the macro's early `return ret` paths, or `None`
/// after `MERGE_REF` ran (the caller then returns 1).
fn merge_formats_step(
    a: &mut FormatsListRef,
    b: &mut FormatsListRef,
    check: bool,
    empty_allowed: bool,
) -> Option<i32> {
    let mut skip = false;
    if empty_allowed {
        if a.borrow().nb_formats == 0 || b.borrow().nb_formats == 0 {
            if check {
                return Some(1);
            }
            if a.borrow().nb_formats == 0 {
                std::mem::swap(a, b);
            }
            skip = true;
        }
    }
    if !skip {
        let mut k = 0usize;
        let a_nb = a.borrow().nb_formats as usize;
        let b_fmts = b.borrow().formats.clone();
        for i in 0..a_nb {
            let af = a.borrow().formats[i];
            for &bf in &b_fmts {
                if af == bf {
                    if check {
                        return Some(1);
                    }
                    a.borrow_mut().formats[k] = af;
                    k += 1;
                    break;
                }
            }
        }
        // Check that there was at least one common format.  Notice that both
        // a and b are unchanged if not.
        if k == 0 {
            return Some(0);
        }
        a.borrow_mut().nb_formats = k as u32;
        a.borrow_mut().formats.truncate(k);
    }
    merge_ref_formats(a, b);
    None
}

/// `merge_formats_internal()` — the shared body of the pixel-format /
/// sample-format / generic mergers.
pub fn merge_formats_internal(
    a: &FormatsListRef,
    b: &FormatsListRef,
    media_type: i32,
    check: bool,
) -> i32 {
    if Rc::ptr_eq(a, b) {
        return 1;
    }

    /* Do not lose chroma or alpha in merging.
       It happens if both lists have formats with chroma (resp. alpha), but
       the only formats in common do not have it (e.g. YUV+gray vs.
       RGB+gray): in that case, the merging would select the gray format,
       possibly causing a lossy conversion elsewhere in the graph.
       To avoid that, pretend that there are no common formats to force the
       insertion of a conversion filter. */
    if media_type == AVMEDIA_TYPE_VIDEO {
        let mut alpha1 = 0i32;
        let mut alpha2 = 0i32;
        let mut chroma1 = 0i32;
        let mut chroma2 = 0i32;
        let a_fmts = a.borrow().formats.clone();
        let b_fmts = b.borrow().formats.clone();
        for &af in &a_fmts {
            let (a_flags, _, _, a_nbc) = pixdesc_get(af).expect("av_pix_fmt_desc_get");
            for &bf in &b_fmts {
                let (b_flags, _, _, b_nbc) = pixdesc_get(bf).expect("av_pix_fmt_desc_get");
                alpha2 |= (a_flags & b_flags & AV_PIX_FMT_FLAG_ALPHA as u32) as i32;
                chroma2 |= i32::from(a_nbc > 1 && b_nbc > 1);
                if af == bf {
                    alpha1 |= (a_flags & AV_PIX_FMT_FLAG_ALPHA as u32) as i32;
                    chroma1 |= i32::from(a_nbc > 1);
                }
            }
        }

        // If chroma or alpha can be lost through merging then do not merge
        if alpha2 > alpha1 || chroma2 > chroma1 {
            return 0;
        }
    }

    let mut a = a.clone();
    let mut b = b.clone();
    if let Some(ret) = merge_formats_step(&mut a, &mut b, check, false) {
        return ret;
    }
    1
}

/// `can_merge_pix_fmts()`.
pub fn can_merge_pix_fmts(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_formats_internal(a, b, AVMEDIA_TYPE_VIDEO, true)
}

/// `merge_pix_fmts()`.
pub fn merge_pix_fmts(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_formats_internal(a, b, AVMEDIA_TYPE_VIDEO, false)
}

/// `can_merge_sample_fmts()`.
pub fn can_merge_sample_fmts(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_formats_internal(a, b, AVMEDIA_TYPE_AUDIO, true)
}

/// `merge_sample_fmts()`.
pub fn merge_sample_fmts(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_formats_internal(a, b, AVMEDIA_TYPE_AUDIO, false)
}

/// `merge_samplerates_internal()`.
pub fn merge_samplerates_internal(
    a: &FormatsListRef,
    b: &FormatsListRef,
    check: bool,
) -> i32 {
    if Rc::ptr_eq(a, b) {
        return 1;
    }
    let mut a = a.clone();
    let mut b = b.clone();
    if let Some(ret) = merge_formats_step(&mut a, &mut b, check, true) {
        return ret;
    }
    1
}

/// `can_merge_samplerates()`.
pub fn can_merge_samplerates(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_samplerates_internal(a, b, true)
}

/// `merge_samplerates()`.
pub fn merge_samplerates(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_samplerates_internal(a, b, false)
}

/// `KNOWN(l)` / `FF_LAYOUT2COUNT(l)` (formats.h).
fn layout2count(l: &AVChannelLayout) -> i32 {
    if l.order == AV_CHANNEL_ORDER_UNSPEC {
        l.nb_channels
    } else {
        0
    }
}

/// `KNOWN(l)` (formats.h): a "real" (known-disposition) layout.
fn known(l: &AVChannelLayout) -> bool {
    layout2count(l) == 0
}

/// `FF_COUNT2LAYOUT(c)` (formats.h).
fn count2layout(c: i32) -> AVChannelLayout {
    AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: c,
        ..Default::default()
    }
}

/// `merge_channel_layouts_internal()`.
pub fn merge_channel_layouts_internal(
    a: &ChannelLayoutsListRef,
    b: &ChannelLayoutsListRef,
    check: bool,
) -> i32 {
    if Rc::ptr_eq(a, b) {
        return 1;
    }

    let mut a = a.clone();
    let mut b = b.clone();
    let mut a_all = {
        let ab = a.borrow();
        (ab.all_layouts + ab.all_counts) as u32
    };
    let mut b_all = {
        let bb = b.borrow();
        (bb.all_layouts + bb.all_counts) as u32
    };

    /* Put the most generic set in a, to avoid doing everything twice */
    if a_all < b_all {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut a_all, &mut b_all);
    }
    if a_all != 0 {
        if a_all == 1 && b_all == 0 {
            /* keep only known layouts in b; works also for b_all = 1 */
            let mut i = 0usize;
            let mut j = 0usize;
            let nb = b.borrow().nb_channel_layouts as usize;
            while i < nb {
                if known(&b.borrow().channel_layouts[i]) {
                    let old_j = j;
                    j += 1;
                    if i != old_j {
                        if check {
                            return 1;
                        }
                        let v = b.borrow().channel_layouts[i].clone();
                        b.borrow_mut().channel_layouts[j] = v;
                    }
                }
                i += 1;
            }
            /* Not optimal: the unknown layouts of b may become known after
               another merge. */
            if j == 0 {
                return 0;
            }
            b.borrow_mut().nb_channel_layouts = j as i32;
        }
        merge_ref_channel_layouts(&b, &a);
        return 1;
    }

    let ret_max = {
        let ab = a.borrow();
        let bb = b.borrow();
        (ab.nb_channel_layouts + bb.nb_channel_layouts) as usize
    };
    let _ = ret_max; // av_calloc(ret_max) — the Vec grows on demand instead
    let mut channel_layouts: Vec<AVChannelLayout> = Vec::new();
    let mut ret_nb = 0usize;

    /* a[known] intersect b[known] */
    {
        let a_nb = a.borrow().nb_channel_layouts as usize;
        let b_nb = b.borrow().nb_channel_layouts as usize;
        for i in 0..a_nb {
            if !known(&a.borrow().channel_layouts[i]) {
                continue;
            }
            for j in 0..b_nb {
                let eq = {
                    let ab = a.borrow();
                    let bb = b.borrow();
                    ab.channel_layouts[i].compare(&bb.channel_layouts[j]) == 0
                };
                if eq {
                    if check {
                        return 1;
                    }
                    let v = a.borrow().channel_layouts[i].clone();
                    channel_layouts.push(v);
                    ret_nb += 1;
                    a.borrow_mut().channel_layouts[i] = AVChannelLayout::default();
                    b.borrow_mut().channel_layouts[j] = AVChannelLayout::default();
                    break;
                }
            }
        }
    }
    /* 1st round: a[known] intersect b[generic]
       2nd round: a[generic] intersect b[known] */
    for _round in 0..2 {
        let a_nb = a.borrow().nb_channel_layouts as usize;
        let b_nb = b.borrow().nb_channel_layouts as usize;
        for i in 0..a_nb {
            let (fmt_ok, fmt_known, fmt_nb) = {
                let ab = a.borrow();
                let fmt = &ab.channel_layouts[i];
                (fmt.check(), known(fmt), fmt.nb_channels)
            };
            if !fmt_ok || !fmt_known {
                continue;
            }
            let bfmt = count2layout(fmt_nb);
            for j in 0..b_nb {
                let eq = {
                    let bb = b.borrow();
                    bb.channel_layouts[j].compare(&bfmt) == 0
                };
                if eq {
                    if check {
                        return 1;
                    }
                    let v = a.borrow().channel_layouts[i].clone();
                    channel_layouts.push(v);
                    ret_nb += 1;
                }
            }
        }
        /* 1st round: swap to prepare 2nd round; 2nd round: put it back */
        std::mem::swap(&mut a, &mut b);
    }
    /* a[generic] intersect b[generic] */
    {
        let a_nb = a.borrow().nb_channel_layouts as usize;
        let b_nb = b.borrow().nb_channel_layouts as usize;
        for i in 0..a_nb {
            if known(&a.borrow().channel_layouts[i]) {
                continue;
            }
            for j in 0..b_nb {
                let eq = {
                    let ab = a.borrow();
                    let bb = b.borrow();
                    ab.channel_layouts[i].compare(&bb.channel_layouts[j]) == 0
                };
                if eq {
                    if check {
                        return 1;
                    }
                    let v = a.borrow().channel_layouts[i].clone();
                    channel_layouts.push(v);
                    ret_nb += 1;
                }
            }
        }
    }

    if ret_nb == 0 {
        return 0;
    }

    if a.borrow().refcount > b.borrow().refcount {
        std::mem::swap(&mut a, &mut b);
    }

    merge_ref_channel_layouts(&b, &a);
    {
        let mut bb = b.borrow_mut();
        bb.channel_layouts = channel_layouts;
        bb.nb_channel_layouts = ret_nb as i32;
    }
    1
}

/// `can_merge_channel_layouts()`.
pub fn can_merge_channel_layouts(a: &ChannelLayoutsListRef, b: &ChannelLayoutsListRef) -> i32 {
    merge_channel_layouts_internal(a, b, true)
}

/// `merge_channel_layouts()`.
pub fn merge_channel_layouts(a: &ChannelLayoutsListRef, b: &ChannelLayoutsListRef) -> i32 {
    merge_channel_layouts_internal(a, b, false)
}

/// `merge_generic_internal()`.
pub fn merge_generic_internal(a: &FormatsListRef, b: &FormatsListRef, check: bool) -> i32 {
    if Rc::ptr_eq(a, b) {
        return 1;
    }
    let mut a = a.clone();
    let mut b = b.clone();
    if let Some(ret) = merge_formats_step(&mut a, &mut b, check, false) {
        return ret;
    }
    1
}

/// `can_merge_generic()`.
pub fn can_merge_generic(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_generic_internal(a, b, true)
}

/// `merge_generic()`.
pub fn merge_generic(a: &FormatsListRef, b: &FormatsListRef) -> i32 {
    merge_generic_internal(a, b, false)
}

// ============================================================ printing

/// `PRINT_NAME(enum AVSampleFormat, get_sample_fmt_name)`.
pub fn print_get_sample_fmt_name(bp: &mut AVBPrint, fmts: &AVFilterFormats) {
    for (i, &fmt) in fmts.formats.iter().take(fmts.nb_formats as usize).enumerate() {
        let name = av_get_sample_fmt_name(fmt);
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        if let Some(name) = name {
            bp.av_bprint_append_data(name.as_bytes());
        }
    }
}

/// `PRINT_NAME(enum AVPixelFormat, get_pix_fmt_name)`.
pub fn print_get_pix_fmt_name(bp: &mut AVBPrint, fmts: &AVFilterFormats) {
    for (i, &fmt) in fmts.formats.iter().take(fmts.nb_formats as usize).enumerate() {
        let name = av_get_pix_fmt_name(fmt);
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        if let Some(name) = name {
            bp.av_bprint_append_data(name.as_bytes());
        }
    }
}

/// `PRINT_NAME(enum AVColorSpace, color_space_name)`.
pub fn print_color_space_name(bp: &mut AVBPrint, fmts: &AVFilterFormats) {
    for (i, &fmt) in fmts.formats.iter().take(fmts.nb_formats as usize).enumerate() {
        let name = av_color_space_name(fmt);
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        if let Some(name) = name {
            bp.av_bprint_append_data(name.as_bytes());
        }
    }
}

/// `PRINT_NAME(enum AVColorRange, color_range_name)`.
pub fn print_color_range_name(bp: &mut AVBPrint, fmts: &AVFilterFormats) {
    for (i, &fmt) in fmts.formats.iter().take(fmts.nb_formats as usize).enumerate() {
        let name = av_color_range_name(fmt);
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        if let Some(name) = name {
            bp.av_bprint_append_data(name.as_bytes());
        }
    }
}

/// `PRINT_NAME(enum AVAlphaMode, alpha_mode_name)`.
pub fn print_alpha_mode_name(bp: &mut AVBPrint, fmts: &AVFilterFormats) {
    for (i, &fmt) in fmts.formats.iter().take(fmts.nb_formats as usize).enumerate() {
        let name = av_alpha_mode_name(fmt);
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        if let Some(name) = name {
            bp.av_bprint_append_data(name.as_bytes());
        }
    }
}

/// `PRINT_NAME(enum AVChromaLocation, chroma_location_name)`.
pub fn print_chroma_location_name(bp: &mut AVBPrint, fmts: &AVFilterFormats) {
    for (i, &fmt) in fmts.formats.iter().take(fmts.nb_formats as usize).enumerate() {
        let name = av_chroma_location_name(fmt);
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        if let Some(name) = name {
            bp.av_bprint_append_data(name.as_bytes());
        }
    }
}

/// `print_channel_layout_desc()`.
pub fn print_channel_layout_desc(bp: &mut AVBPrint, layouts: &AVFilterChannelLayouts) {
    for (i, l) in layouts
        .channel_layouts
        .iter()
        .take(layouts.nb_channel_layouts.max(0) as usize)
        .enumerate()
    {
        bp.av_bprint_chars(b' ', if i != 0 { 1 } else { 0 });
        let _ = l.describe_bprint(bp);
    }
}

/// `print_sample_rate()`.
pub fn print_sample_rate(bp: &mut AVBPrint, rates: &AVFilterFormats) {
    for (i, &rate) in rates.formats.iter().take(rates.nb_formats as usize).enumerate() {
        bp.av_bprintf(format_args!("{}{}", if i != 0 { " " } else { "" }, rate));
    }
}

// ================================================== merger / negotiation

/// A format list as seen through a merger table entry.
#[derive(Clone, Debug)]
pub enum MergerList {
    /// A pixel/sample/generic format list.
    Formats(FormatsListRef),
    /// A channel-layout list.
    ChannelLayouts(ChannelLayoutsListRef),
}

/// `AVFilterFormatsMerger` (formats.h).
///
/// The C struct stores raw function pointers over `void *`; the Rust
/// equivalent erases the list type into [`MergerList`].
pub struct AVFilterFormatsMerger {
    /// `.name`.
    pub name: &'static str,
    /// `.offset` — the C `offsetof(AVFilterFormatsConfig, field)` value.
    pub offset: u32,
    /// `.merge`.
    pub merge: fn(&MergerList, &MergerList) -> i32,
    /// `.can_merge`.
    pub can_merge: fn(&MergerList, &MergerList) -> i32,
    /// `.print_list`.
    pub print_list: fn(&mut AVBPrint, &MergerList),
    /// `.conversion_filter`.
    pub conversion_filter: Option<&'static str>,
    /// `.conversion_opts_offset`.
    pub conversion_opts_offset: u32,
}

/// `CONVERSION_FILTER_SWSCALE`'s `offsetof(AVFilterGraph, scale_sws_opts)`
/// in the reference build.
pub const MERGER_OFFSET_SCALE_SWS_OPTS: u32 = 24;
/// `CONVERSION_FILTER_ARESAMPLE`'s `offsetof(AVFilterGraph, aresample_swr_opts)`
/// in the reference build.
pub const MERGER_OFFSET_ARESAMPLE_SWR_OPTS: u32 = 56;

// C offsetof(AVFilterFormatsConfig, ...) values (LP64, 7 pointer fields).
const MERGER_OFFSET_FORMATS: u32 = 0;
const MERGER_OFFSET_SAMPLERATES: u32 = 8;
const MERGER_OFFSET_CHANNEL_LAYOUTS: u32 = 16;
const MERGER_OFFSET_COLOR_SPACES: u32 = 24;
const MERGER_OFFSET_COLOR_RANGES: u32 = 32;
const MERGER_OFFSET_ALPHA_MODES: u32 = 40;
const MERGER_OFFSET_CHROMA_LOCATIONS: u32 = 48;

fn merge_pix_fmts_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => merge_pix_fmts(a, b),
        _ => panic!("merge_pix_fmts: wrong list type"),
    }
}

fn can_merge_pix_fmts_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => can_merge_pix_fmts(a, b),
        _ => panic!("can_merge_pix_fmts: wrong list type"),
    }
}

fn merge_generic_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => merge_generic(a, b),
        _ => panic!("merge_generic: wrong list type"),
    }
}

fn can_merge_generic_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => can_merge_generic(a, b),
        _ => panic!("can_merge_generic: wrong list type"),
    }
}

fn merge_channel_layouts_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::ChannelLayouts(a), MergerList::ChannelLayouts(b)) => {
            merge_channel_layouts(a, b)
        }
        _ => panic!("merge_channel_layouts: wrong list type"),
    }
}

fn can_merge_channel_layouts_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::ChannelLayouts(a), MergerList::ChannelLayouts(b)) => {
            can_merge_channel_layouts(a, b)
        }
        _ => panic!("can_merge_channel_layouts: wrong list type"),
    }
}

fn merge_samplerates_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => merge_samplerates(a, b),
        _ => panic!("merge_samplerates: wrong list type"),
    }
}

fn can_merge_samplerates_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => can_merge_samplerates(a, b),
        _ => panic!("can_merge_samplerates: wrong list type"),
    }
}

fn merge_sample_fmts_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => merge_sample_fmts(a, b),
        _ => panic!("merge_sample_fmts: wrong list type"),
    }
}

fn can_merge_sample_fmts_ml(a: &MergerList, b: &MergerList) -> i32 {
    match (a, b) {
        (MergerList::Formats(a), MergerList::Formats(b)) => can_merge_sample_fmts(a, b),
        _ => panic!("can_merge_sample_fmts: wrong list type"),
    }
}

fn print_get_pix_fmt_name_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_get_pix_fmt_name(bp, &f.borrow()),
        _ => panic!("print_get_pix_fmt_name: wrong list type"),
    }
}

fn print_color_space_name_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_color_space_name(bp, &f.borrow()),
        _ => panic!("print_color_space_name: wrong list type"),
    }
}

fn print_color_range_name_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_color_range_name(bp, &f.borrow()),
        _ => panic!("print_color_range_name: wrong list type"),
    }
}

fn print_alpha_mode_name_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_alpha_mode_name(bp, &f.borrow()),
        _ => panic!("print_alpha_mode_name: wrong list type"),
    }
}

fn print_chroma_location_name_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_chroma_location_name(bp, &f.borrow()),
        _ => panic!("print_chroma_location_name: wrong list type"),
    }
}

fn print_channel_layout_desc_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::ChannelLayouts(f) => print_channel_layout_desc(bp, &f.borrow()),
        _ => panic!("print_channel_layout_desc: wrong list type"),
    }
}

fn print_sample_rate_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_sample_rate(bp, &f.borrow()),
        _ => panic!("print_sample_rate: wrong list type"),
    }
}

fn print_get_sample_fmt_name_ml(bp: &mut AVBPrint, fmts: &MergerList) {
    match fmts {
        MergerList::Formats(f) => print_get_sample_fmt_name(bp, &f.borrow()),
        _ => panic!("print_get_sample_fmt_name: wrong list type"),
    }
}

/// `mergers_video[]`.
static MERGERS_VIDEO: [AVFilterFormatsMerger; 5] = [
    AVFilterFormatsMerger {
        name: "Pixel formats",
        offset: MERGER_OFFSET_FORMATS,
        merge: merge_pix_fmts_ml,
        can_merge: can_merge_pix_fmts_ml,
        print_list: print_get_pix_fmt_name_ml,
        conversion_filter: Some("scale"),
        conversion_opts_offset: MERGER_OFFSET_SCALE_SWS_OPTS,
    },
    AVFilterFormatsMerger {
        name: "Color spaces",
        offset: MERGER_OFFSET_COLOR_SPACES,
        merge: merge_generic_ml,
        can_merge: can_merge_generic_ml,
        print_list: print_color_space_name_ml,
        conversion_filter: Some("scale"),
        conversion_opts_offset: MERGER_OFFSET_SCALE_SWS_OPTS,
    },
    AVFilterFormatsMerger {
        name: "Color ranges",
        offset: MERGER_OFFSET_COLOR_RANGES,
        merge: merge_generic_ml,
        can_merge: can_merge_generic_ml,
        print_list: print_color_range_name_ml,
        conversion_filter: Some("scale"),
        conversion_opts_offset: MERGER_OFFSET_SCALE_SWS_OPTS,
    },
    AVFilterFormatsMerger {
        name: "Alpha modes",
        offset: MERGER_OFFSET_ALPHA_MODES,
        merge: merge_generic_ml,
        can_merge: can_merge_generic_ml,
        print_list: print_alpha_mode_name_ml,
        conversion_filter: Some("premultiply_dynamic"),
        conversion_opts_offset: 0,
    },
    AVFilterFormatsMerger {
        name: "Chroma locations",
        offset: MERGER_OFFSET_CHROMA_LOCATIONS,
        merge: merge_generic_ml,
        can_merge: can_merge_generic_ml,
        print_list: print_chroma_location_name_ml,
        conversion_filter: Some("scale"),
        conversion_opts_offset: MERGER_OFFSET_SCALE_SWS_OPTS,
    },
];

/// `mergers_audio[]`.
static MERGERS_AUDIO: [AVFilterFormatsMerger; 3] = [
    AVFilterFormatsMerger {
        name: "Channel layouts",
        offset: MERGER_OFFSET_CHANNEL_LAYOUTS,
        merge: merge_channel_layouts_ml,
        can_merge: can_merge_channel_layouts_ml,
        print_list: print_channel_layout_desc_ml,
        conversion_filter: Some("aresample"),
        conversion_opts_offset: MERGER_OFFSET_ARESAMPLE_SWR_OPTS,
    },
    AVFilterFormatsMerger {
        name: "Sample rates",
        offset: MERGER_OFFSET_SAMPLERATES,
        merge: merge_samplerates_ml,
        can_merge: can_merge_samplerates_ml,
        print_list: print_sample_rate_ml,
        conversion_filter: Some("aresample"),
        conversion_opts_offset: MERGER_OFFSET_ARESAMPLE_SWR_OPTS,
    },
    AVFilterFormatsMerger {
        name: "Sample formats",
        offset: MERGER_OFFSET_FORMATS,
        merge: merge_sample_fmts_ml,
        can_merge: can_merge_sample_fmts_ml,
        print_list: print_get_sample_fmt_name_ml,
        conversion_filter: Some("aresample"),
        conversion_opts_offset: MERGER_OFFSET_ARESAMPLE_SWR_OPTS,
    },
];

/// `AVFilterNegotiation` (formats.h).
pub struct AVFilterNegotiation {
    /// `nb_mergers`.
    pub nb_mergers: u32,
    /// `mergers`.
    pub mergers: &'static [AVFilterFormatsMerger],
}

/// `negotiate_video`.
pub static NEGOTIATE_VIDEO: AVFilterNegotiation = AVFilterNegotiation {
    nb_mergers: MERGERS_VIDEO.len() as u32,
    mergers: &MERGERS_VIDEO,
};

/// `negotiate_audio`.
pub static NEGOTIATE_AUDIO: AVFilterNegotiation = AVFilterNegotiation {
    nb_mergers: MERGERS_AUDIO.len() as u32,
    mergers: &MERGERS_AUDIO,
};

/// `ff_filter_get_negotiation()`.
pub fn ff_filter_get_negotiation(link: &AVFilterLink) -> Option<&'static AVFilterNegotiation> {
    match link.type_ {
        AVMEDIA_TYPE_VIDEO => Some(&NEGOTIATE_VIDEO),
        AVMEDIA_TYPE_AUDIO => Some(&NEGOTIATE_AUDIO),
        _ => None,
    }
}

/// `ff_pixfmt_is_in()`.
pub fn ff_pixfmt_is_in(fmt: i32, fmts: &[i32]) -> i32 {
    for &f in fmts {
        if f == AV_PIX_FMT_NONE {
            break;
        }
        if fmt == f {
            return 1;
        }
    }
    0
}

// ==================================================== list construction

/// `MAKE_FORMAT_LIST` body: build a list from a `-1`-terminated array.
fn make_format_list_inner(fmts: &[i32]) -> FormatsListRef {
    let mut count = 0usize;
    while count < fmts.len() && fmts[count] != -1 {
        count += 1;
    }
    let mut formats = Vec::with_capacity(count);
    for &f in &fmts[..count] {
        formats.push(f);
    }
    Rc::new(RefCell::new(AVFilterFormats {
        formats,
        nb_formats: count as u32,
        refcount: 0,
        refs: Vec::new(),
    }))
}

/// `ff_make_format_list()`.
pub fn ff_make_format_list(fmts: &[i32]) -> Option<FormatsListRef> {
    Some(make_format_list_inner(fmts))
}

/// `ff_make_sample_format_list()`.
pub fn ff_make_sample_format_list(fmts: &[i32]) -> Option<FormatsListRef> {
    Some(make_format_list_inner(fmts))
}

/// `ff_make_pixel_format_list()`.
pub fn ff_make_pixel_format_list(fmts: &[i32]) -> Option<FormatsListRef> {
    Some(make_format_list_inner(fmts))
}

/// `ff_make_channel_layout_list()`.
pub fn ff_make_channel_layout_list(fmts: &[AVChannelLayout]) -> Option<ChannelLayoutsListRef> {
    let mut count = 0usize;
    while count < fmts.len() && fmts[count].nb_channels != 0 {
        count += 1;
    }
    let mut channel_layouts = Vec::with_capacity(count);
    for l in &fmts[..count] {
        channel_layouts.push(l.clone());
    }
    Some(Rc::new(RefCell::new(AVFilterChannelLayouts {
        channel_layouts,
        nb_channel_layouts: count as i32,
        all_layouts: 0,
        all_counts: 0,
        refcount: 0,
        refs: Vec::new(),
    })))
}

/// `ff_add_format()`.
pub fn ff_add_format(avff: &mut Option<FormatsListRef>, fmt: i64) -> i32 {
    if avff.is_none() {
        *avff = Some(Rc::new(RefCell::new(AVFilterFormats {
            formats: Vec::new(),
            nb_formats: 0,
            refcount: 0,
            refs: Vec::new(),
        })));
    }
    let f = avff.as_ref().unwrap();
    let mut fb = f.borrow_mut();
    fb.formats.push(fmt as i32);
    fb.nb_formats += 1;
    0
}

/// `ff_add_channel_layout()`.
pub fn ff_add_channel_layout(
    l: &mut Option<ChannelLayoutsListRef>,
    channel_layout: &AVChannelLayout,
) -> i32 {
    if l.is_none() {
        *l = Some(Rc::new(RefCell::new(AVFilterChannelLayouts {
            channel_layouts: Vec::new(),
            nb_channel_layouts: 0,
            all_layouts: 0,
            all_counts: 0,
            refcount: 0,
            refs: Vec::new(),
        })));
    }
    let list = l.as_ref().unwrap();
    let mut lb = list.borrow_mut();
    lb.channel_layouts.push(channel_layout.clone());
    lb.nb_channel_layouts += 1;
    0
}

/// `ff_make_formats_list_singleton()`.
pub fn ff_make_formats_list_singleton(fmt: i32) -> Option<FormatsListRef> {
    ff_make_format_list(&[fmt, -1])
}

/// `ff_all_formats()`.
pub fn ff_all_formats(media_type: i32) -> Option<FormatsListRef> {
    let mut ret: Option<FormatsListRef> = None;
    if media_type == AVMEDIA_TYPE_VIDEO {
        return ff_formats_pixdesc_filter(0, 0);
    } else if media_type == AVMEDIA_TYPE_AUDIO {
        let mut fmt = 0i32;
        while av_get_sample_fmt_name(fmt).is_some() {
            if ff_add_format(&mut ret, fmt as i64) < 0 {
                return None;
            }
            fmt += 1;
        }
    }
    ret
}

/// `ff_formats_pixdesc_filter()`.
pub fn ff_formats_pixdesc_filter(want: u32, rej: u32) -> Option<FormatsListRef> {
    let mut formats: Option<FormatsListRef> = None;
    loop {
        let mut nb_formats: u32 = 0;
        let mut fmt: u32 = 0;
        loop {
            let Some((desc_flags, log2_chroma_w, log2_chroma_h, _)) = pixdesc_get(fmt as i32) else {
                break;
            };
            let mut flags = desc_flags;
            if desc_flags & AV_PIX_FMT_FLAG_HWACCEL as u32 == 0
                && desc_flags & AV_PIX_FMT_FLAG_PLANAR as u32 == 0
                && (log2_chroma_w != 0 || log2_chroma_h != 0)
            {
                flags |= FF_PIX_FMT_FLAG_SW_FLAT_SUB as u32;
            }
            if flags & (want | rej) != want {
                fmt += 1;
                continue;
            }
            if let Some(f) = &formats {
                f.borrow_mut().formats[nb_formats as usize] = fmt as i32;
            }
            nb_formats += 1;
            fmt += 1;
        }
        if let Some(f) = &formats {
            assert_eq!(f.borrow().nb_formats, nb_formats);
            return formats;
        }
        let f = Rc::new(RefCell::new(AVFilterFormats {
            formats: vec![0; nb_formats as usize],
            nb_formats,
            refcount: 0,
            refs: Vec::new(),
        }));
        formats = Some(f);
    }
}

/// `ff_planar_sample_fmts()`.
pub fn ff_planar_sample_fmts() -> Option<FormatsListRef> {
    let mut ret: Option<FormatsListRef> = None;
    let mut fmt = 0i32;
    while av_get_bytes_per_sample(fmt) > 0 {
        if av_sample_fmt_is_planar(fmt) {
            if ff_add_format(&mut ret, fmt as i64) < 0 {
                return None;
            }
        }
        fmt += 1;
    }
    ret
}

/// `ff_all_samplerates()`.
pub fn ff_all_samplerates() -> Option<FormatsListRef> {
    Some(Rc::new(RefCell::new(AVFilterFormats {
        formats: Vec::new(),
        nb_formats: 0,
        refcount: 0,
        refs: Vec::new(),
    })))
}

/// `ff_all_channel_layouts()`.
pub fn ff_all_channel_layouts() -> Option<ChannelLayoutsListRef> {
    Some(Rc::new(RefCell::new(AVFilterChannelLayouts {
        channel_layouts: Vec::new(),
        nb_channel_layouts: 0,
        all_layouts: 1,
        all_counts: 0,
        refcount: 0,
        refs: Vec::new(),
    })))
}

/// `ff_all_channel_counts()`.
pub fn ff_all_channel_counts() -> Option<ChannelLayoutsListRef> {
    Some(Rc::new(RefCell::new(AVFilterChannelLayouts {
        channel_layouts: Vec::new(),
        nb_channel_layouts: 0,
        all_layouts: 1,
        all_counts: 1,
        refcount: 0,
        refs: Vec::new(),
    })))
}

/// `ff_all_color_spaces()`.
pub fn ff_all_color_spaces() -> Option<FormatsListRef> {
    let mut ret: Option<FormatsListRef> = None;
    if ff_add_format(&mut ret, AVCOL_SPC_UNSPECIFIED as i64) < 0 {
        return None;
    }
    for csp in 0..AVCOL_SPC_NB {
        if csp == AVCOL_SPC_RESERVED || csp == AVCOL_SPC_UNSPECIFIED {
            continue;
        }
        if ff_add_format(&mut ret, csp as i64) < 0 {
            return None;
        }
    }
    ret
}

/// `ff_all_color_ranges()`.
pub fn ff_all_color_ranges() -> Option<FormatsListRef> {
    let mut ret: Option<FormatsListRef> = None;
    for range in 0..AVCOL_RANGE_NB {
        if ff_add_format(&mut ret, range as i64) < 0 {
            return None;
        }
    }
    ret
}

/// `ff_all_alpha_modes()`.
pub fn ff_all_alpha_modes() -> Option<FormatsListRef> {
    let mut ret: Option<FormatsListRef> = None;
    for am in 0..AVALPHA_MODE_NB {
        if ff_add_format(&mut ret, am as i64) < 0 {
            return None;
        }
    }
    ret
}

/// `ff_all_chroma_locations()`.
pub fn ff_all_chroma_locations() -> Option<FormatsListRef> {
    let mut ret: Option<FormatsListRef> = None;
    for loc in 0..AVCHROMA_LOC_NB {
        if ff_add_format(&mut ret, loc as i64) < 0 {
            return None;
        }
    }
    ret
}

// ================================================= reference counting

/// `FORMATS_REF(f, ref, unref_fn)` for format lists.
pub fn ff_formats_ref(f: &FormatsListRef, r#ref: &FormatsSlot) -> i32 {
    {
        let mut fb = f.borrow_mut();
        fb.refs.push(Rc::downgrade(r#ref));
        fb.refcount += 1;
    }
    *r#ref.borrow_mut() = Some(f.clone());
    0
}

/// `FORMATS_REF(f, ref, unref_fn)` for channel-layout lists.
pub fn ff_channel_layouts_ref(f: &ChannelLayoutsListRef, r#ref: &ChannelLayoutsSlot) -> i32 {
    {
        let mut fb = f.borrow_mut();
        fb.refs.push(Rc::downgrade(r#ref));
        fb.refcount += 1;
    }
    *r#ref.borrow_mut() = Some(f.clone());
    0
}

/// `FORMATS_UNREF(ref, formats)`.
pub fn ff_formats_unref(r#ref: &FormatsSlot) {
    let list = {
        let rb = r#ref.borrow();
        match rb.as_ref() {
            Some(l) => l.clone(),
            None => return,
        }
    };
    let idx = find_ref_index_formats(&list.borrow(), r#ref);
    if let Some(idx) = idx {
        let mut lb = list.borrow_mut();
        lb.refs.remove(idx);
        lb.refcount -= 1;
    }
    if list.borrow().refcount == 0 {
        // FREE_LIST is a no-op for formats; the Rc model frees the list when
        // the last handle (this function's clone + any caller handles) goes.
    }
    *r#ref.borrow_mut() = None;
}

/// `FORMATS_UNREF(ref, channel_layouts)`.
pub fn ff_channel_layouts_unref(r#ref: &ChannelLayoutsSlot) {
    let list = {
        let rb = r#ref.borrow();
        match rb.as_ref() {
            Some(l) => l.clone(),
            None => return,
        }
    };
    let idx = find_ref_index_channel_layouts(&list.borrow(), r#ref);
    if let Some(idx) = idx {
        let mut lb = list.borrow_mut();
        lb.refs.remove(idx);
        lb.refcount -= 1;
    }
    if list.borrow().refcount == 0 {
        // FREE_LIST uninits each AVChannelLayout; dropping the Vec does that.
    }
    *r#ref.borrow_mut() = None;
}

/// `FORMATS_CHANGEREF(oldref, newref)` for format lists.
pub fn ff_formats_changeref(oldref: &FormatsSlot, newref: &FormatsSlot) {
    let list = {
        let rb = oldref.borrow();
        match rb.as_ref() {
            Some(l) => l.clone(),
            None => return,
        }
    };
    let idx = find_ref_index_formats(&list.borrow(), oldref);
    if let Some(idx) = idx {
        list.borrow_mut().refs[idx] = Rc::downgrade(newref);
        *newref.borrow_mut() = Some(list);
        *oldref.borrow_mut() = None;
    }
}

/// `FORMATS_CHANGEREF(oldref, newref)` for channel-layout lists.
pub fn ff_channel_layouts_changeref(oldref: &ChannelLayoutsSlot, newref: &ChannelLayoutsSlot) {
    let list = {
        let rb = oldref.borrow();
        match rb.as_ref() {
            Some(l) => l.clone(),
            None => return,
        }
    };
    let idx = find_ref_index_channel_layouts(&list.borrow(), oldref);
    if let Some(idx) = idx {
        list.borrow_mut().refs[idx] = Rc::downgrade(newref);
        *newref.borrow_mut() = Some(list);
        *oldref.borrow_mut() = None;
    }
}

// ==================================================== set_common_* helpers

/// `SET_COMMON_FORMATS(ctx, fmts, media_type, ref_fn, unref_fn)` body for
/// the `formats` field (the C macro's `fmts` parameter is the field name).
fn set_common_formats_field(
    ctx: &AVFilterContext,
    fmts: FormatsListRef,
    media_type: i32,
    field: fn(&AVFilterFormatsConfig) -> &FormatsSlot,
) -> i32 {
    for i in 0..ctx.nb_inputs as usize {
        let Some(link) = ctx.inputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let (type_, empty) = {
            let lb = link.borrow();
            (lb.type_, field(&lb.outcfg).borrow().is_none())
        };
        if empty && (media_type == AVMEDIA_TYPE_UNKNOWN || type_ == media_type) {
            let ret = ff_formats_ref(&fmts, field(&link.borrow().outcfg));
            if ret < 0 {
                return ret;
            }
        }
    }
    for i in 0..ctx.nb_outputs as usize {
        let Some(link) = ctx.outputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let (type_, empty) = {
            let lb = link.borrow();
            (lb.type_, field(&lb.incfg).borrow().is_none())
        };
        if empty && (media_type == AVMEDIA_TYPE_UNKNOWN || type_ == media_type) {
            let ret = ff_formats_ref(&fmts, field(&link.borrow().incfg));
            if ret < 0 {
                return ret;
            }
        }
    }
    if fmts.borrow().refcount == 0 {
        drop(fmts);
    }
    0
}

/// `SET_COMMON_FORMATS2(ctx, cfg_in, cfg_out, fmts, media_type, ref_fn, unref_fn)`
/// body for the `formats` field.
fn set_common_formats2_field(
    ctx: &AVFilterContext,
    fmts: FormatsListRef,
    media_type: i32,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    field: fn(&AVFilterFormatsConfig) -> &FormatsSlot,
) -> i32 {
    for i in 0..ctx.nb_inputs as usize {
        let Some(link) = ctx.inputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let type_ = link.borrow().type_;
        if field(&cfg_in[i]).borrow().is_none()
            && (media_type == AVMEDIA_TYPE_UNKNOWN || type_ == media_type)
        {
            let ret = ff_formats_ref(&fmts, field(&cfg_in[i]));
            if ret < 0 {
                return ret;
            }
        }
    }
    for i in 0..ctx.nb_outputs as usize {
        let Some(link) = ctx.outputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let type_ = link.borrow().type_;
        if field(&cfg_out[i]).borrow().is_none()
            && (media_type == AVMEDIA_TYPE_UNKNOWN || type_ == media_type)
        {
            let ret = ff_formats_ref(&fmts, field(&cfg_out[i]));
            if ret < 0 {
                return ret;
            }
        }
    }
    if fmts.borrow().refcount == 0 {
        drop(fmts);
    }
    0
}

fn cfg_formats(c: &AVFilterFormatsConfig) -> &FormatsSlot {
    &c.formats
}
fn cfg_samplerates(c: &AVFilterFormatsConfig) -> &FormatsSlot {
    &c.samplerates
}
fn cfg_color_spaces(c: &AVFilterFormatsConfig) -> &FormatsSlot {
    &c.color_spaces
}
fn cfg_color_ranges(c: &AVFilterFormatsConfig) -> &FormatsSlot {
    &c.color_ranges
}
fn cfg_alpha_modes(c: &AVFilterFormatsConfig) -> &FormatsSlot {
    &c.alpha_modes
}
fn cfg_chroma_locations(c: &AVFilterFormatsConfig) -> &FormatsSlot {
    &c.chroma_locations
}

/// `ff_set_common_channel_layouts()`.
pub fn ff_set_common_channel_layouts(
    ctx: &AVFilterContext,
    channel_layouts: ChannelLayoutsListRef,
) -> i32 {
    for i in 0..ctx.nb_inputs as usize {
        let Some(link) = ctx.inputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let (type_, empty) = {
            let lb = link.borrow();
            (lb.type_, lb.outcfg.channel_layouts.borrow().is_none())
        };
        if empty && (AVMEDIA_TYPE_AUDIO == AVMEDIA_TYPE_UNKNOWN || type_ == AVMEDIA_TYPE_AUDIO) {
            let ret = ff_channel_layouts_ref(&channel_layouts, &link.borrow().outcfg.channel_layouts);
            if ret < 0 {
                return ret;
            }
        }
    }
    for i in 0..ctx.nb_outputs as usize {
        let Some(link) = ctx.outputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let (type_, empty) = {
            let lb = link.borrow();
            (lb.type_, lb.incfg.channel_layouts.borrow().is_none())
        };
        if empty && (AVMEDIA_TYPE_AUDIO == AVMEDIA_TYPE_UNKNOWN || type_ == AVMEDIA_TYPE_AUDIO) {
            let ret = ff_channel_layouts_ref(&channel_layouts, &link.borrow().incfg.channel_layouts);
            if ret < 0 {
                return ret;
            }
        }
    }
    if channel_layouts.borrow().refcount == 0 {
        drop(channel_layouts);
    }
    0
}

/// `ff_set_common_channel_layouts_from_list()`.
pub fn ff_set_common_channel_layouts_from_list(
    ctx: &AVFilterContext,
    fmts: &[AVChannelLayout],
) -> i32 {
    match ff_make_channel_layout_list(fmts) {
        Some(l) => ff_set_common_channel_layouts(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_channel_counts()`.
pub fn ff_set_common_all_channel_counts(ctx: &AVFilterContext) -> i32 {
    match ff_all_channel_counts() {
        Some(l) => ff_set_common_channel_layouts(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_samplerates()`.
pub fn ff_set_common_samplerates(
    ctx: &AVFilterContext,
    samplerates: FormatsListRef,
) -> i32 {
    set_common_formats_field(ctx, samplerates, AVMEDIA_TYPE_AUDIO, cfg_samplerates)
}

/// `ff_set_common_samplerates_from_list()`.
pub fn ff_set_common_samplerates_from_list(ctx: &AVFilterContext, samplerates: &[i32]) -> i32 {
    match ff_make_format_list(samplerates) {
        Some(l) => ff_set_common_samplerates(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_samplerates()`.
pub fn ff_set_common_all_samplerates(ctx: &AVFilterContext) -> i32 {
    match ff_all_samplerates() {
        Some(l) => ff_set_common_samplerates(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_color_spaces()`.
pub fn ff_set_common_color_spaces(ctx: &AVFilterContext, color_spaces: FormatsListRef) -> i32 {
    set_common_formats_field(ctx, color_spaces, AVMEDIA_TYPE_VIDEO, cfg_color_spaces)
}

/// `ff_set_common_color_spaces_from_list()`.
pub fn ff_set_common_color_spaces_from_list(ctx: &AVFilterContext, color_spaces: &[i32]) -> i32 {
    match ff_make_format_list(color_spaces) {
        Some(l) => ff_set_common_color_spaces(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_color_spaces()`.
pub fn ff_set_common_all_color_spaces(ctx: &AVFilterContext) -> i32 {
    match ff_all_color_spaces() {
        Some(l) => ff_set_common_color_spaces(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_color_ranges()`.
pub fn ff_set_common_color_ranges(ctx: &AVFilterContext, color_ranges: FormatsListRef) -> i32 {
    set_common_formats_field(ctx, color_ranges, AVMEDIA_TYPE_VIDEO, cfg_color_ranges)
}

/// `ff_set_common_color_ranges_from_list()`.
pub fn ff_set_common_color_ranges_from_list(ctx: &AVFilterContext, color_ranges: &[i32]) -> i32 {
    match ff_make_format_list(color_ranges) {
        Some(l) => ff_set_common_color_ranges(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_color_ranges()`.
pub fn ff_set_common_all_color_ranges(ctx: &AVFilterContext) -> i32 {
    match ff_all_color_ranges() {
        Some(l) => ff_set_common_color_ranges(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_alpha_modes()`.
pub fn ff_set_common_alpha_modes(ctx: &AVFilterContext, alpha_modes: FormatsListRef) -> i32 {
    set_common_formats_field(ctx, alpha_modes, AVMEDIA_TYPE_VIDEO, cfg_alpha_modes)
}

/// `ff_set_common_alpha_modes_from_list()`.
pub fn ff_set_common_alpha_modes_from_list(ctx: &AVFilterContext, alpha_modes: &[i32]) -> i32 {
    match ff_make_format_list(alpha_modes) {
        Some(l) => ff_set_common_alpha_modes(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_alpha_modes()`.
pub fn ff_set_common_all_alpha_modes(ctx: &AVFilterContext) -> i32 {
    match ff_all_alpha_modes() {
        Some(l) => ff_set_common_alpha_modes(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_chroma_locations()`.
pub fn ff_set_common_chroma_locations(
    ctx: &AVFilterContext,
    chroma_locations: FormatsListRef,
) -> i32 {
    set_common_formats_field(ctx, chroma_locations, AVMEDIA_TYPE_VIDEO, cfg_chroma_locations)
}

/// `ff_set_common_chroma_locations_from_list()`.
pub fn ff_set_common_chroma_locations_from_list(
    ctx: &AVFilterContext,
    chroma_locations: &[i32],
) -> i32 {
    match ff_make_format_list(chroma_locations) {
        Some(l) => ff_set_common_chroma_locations(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_chroma_locations()`.
pub fn ff_set_common_all_chroma_locations(ctx: &AVFilterContext) -> i32 {
    match ff_all_chroma_locations() {
        Some(l) => ff_set_common_chroma_locations(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_formats()`.
pub fn ff_set_common_formats(ctx: &AVFilterContext, formats: FormatsListRef) -> i32 {
    set_common_formats_field(ctx, formats, AVMEDIA_TYPE_UNKNOWN, cfg_formats)
}

/// `ff_set_common_formats_from_list()`.
pub fn ff_set_common_formats_from_list(ctx: &AVFilterContext, fmts: &[i32]) -> i32 {
    match ff_make_format_list(fmts) {
        Some(l) => ff_set_common_formats(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_sample_formats_from_list()`.
pub fn ff_set_sample_formats_from_list(ctx: &AVFilterContext, fmts: &[i32]) -> i32 {
    match ff_make_sample_format_list(fmts) {
        Some(l) => ff_set_common_formats(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_pixel_formats_from_list()`.
pub fn ff_set_pixel_formats_from_list(ctx: &AVFilterContext, fmts: &[i32]) -> i32 {
    match ff_make_pixel_format_list(fmts) {
        Some(l) => ff_set_common_formats(ctx, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_channel_layouts2()`.
pub fn ff_set_common_channel_layouts2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    channel_layouts: ChannelLayoutsListRef,
) -> i32 {
    for i in 0..ctx.nb_inputs as usize {
        let Some(link) = ctx.inputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let type_ = link.borrow().type_;
        if cfg_in[i].channel_layouts.borrow().is_none()
            && (AVMEDIA_TYPE_AUDIO == AVMEDIA_TYPE_UNKNOWN || type_ == AVMEDIA_TYPE_AUDIO)
        {
            let ret = ff_channel_layouts_ref(&channel_layouts, &cfg_in[i].channel_layouts);
            if ret < 0 {
                return ret;
            }
        }
    }
    for i in 0..ctx.nb_outputs as usize {
        let Some(link) = ctx.outputs.get(i).and_then(Option::as_ref).cloned() else {
            continue;
        };
        let type_ = link.borrow().type_;
        if cfg_out[i].channel_layouts.borrow().is_none()
            && (AVMEDIA_TYPE_AUDIO == AVMEDIA_TYPE_UNKNOWN || type_ == AVMEDIA_TYPE_AUDIO)
        {
            let ret = ff_channel_layouts_ref(&channel_layouts, &cfg_out[i].channel_layouts);
            if ret < 0 {
                return ret;
            }
        }
    }
    if channel_layouts.borrow().refcount == 0 {
        drop(channel_layouts);
    }
    0
}

/// `ff_set_common_channel_layouts_from_list2()`.
pub fn ff_set_common_channel_layouts_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    fmts: &[AVChannelLayout],
) -> i32 {
    match ff_make_channel_layout_list(fmts) {
        Some(l) => ff_set_common_channel_layouts2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_channel_counts2()`.
pub fn ff_set_common_all_channel_counts2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
) -> i32 {
    match ff_all_channel_counts() {
        Some(l) => ff_set_common_channel_layouts2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_samplerates2()`.
pub fn ff_set_common_samplerates2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    samplerates: FormatsListRef,
) -> i32 {
    set_common_formats2_field(ctx, samplerates, AVMEDIA_TYPE_AUDIO, cfg_in, cfg_out, cfg_samplerates)
}

/// `ff_set_common_samplerates_from_list2()`.
pub fn ff_set_common_samplerates_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    samplerates: &[i32],
) -> i32 {
    match ff_make_format_list(samplerates) {
        Some(l) => ff_set_common_samplerates2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_samplerates2()`.
pub fn ff_set_common_all_samplerates2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
) -> i32 {
    match ff_all_samplerates() {
        Some(l) => ff_set_common_samplerates2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_color_spaces2()`.
pub fn ff_set_common_color_spaces2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    color_spaces: FormatsListRef,
) -> i32 {
    set_common_formats2_field(ctx, color_spaces, AVMEDIA_TYPE_VIDEO, cfg_in, cfg_out, cfg_color_spaces)
}

/// `ff_set_common_color_spaces_from_list2()`.
pub fn ff_set_common_color_spaces_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    color_spaces: &[i32],
) -> i32 {
    match ff_make_format_list(color_spaces) {
        Some(l) => ff_set_common_color_spaces2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_color_spaces2()`.
pub fn ff_set_common_all_color_spaces2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
) -> i32 {
    match ff_all_color_spaces() {
        Some(l) => ff_set_common_color_spaces2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_color_ranges2()`.
pub fn ff_set_common_color_ranges2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    color_ranges: FormatsListRef,
) -> i32 {
    set_common_formats2_field(ctx, color_ranges, AVMEDIA_TYPE_VIDEO, cfg_in, cfg_out, cfg_color_ranges)
}

/// `ff_set_common_color_ranges_from_list2()`.
pub fn ff_set_common_color_ranges_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    color_ranges: &[i32],
) -> i32 {
    match ff_make_format_list(color_ranges) {
        Some(l) => ff_set_common_color_ranges2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_color_ranges2()`.
pub fn ff_set_common_all_color_ranges2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
) -> i32 {
    match ff_all_color_ranges() {
        Some(l) => ff_set_common_color_ranges2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_alpha_modes2()`.
pub fn ff_set_common_alpha_modes2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    alpha_modes: FormatsListRef,
) -> i32 {
    set_common_formats2_field(ctx, alpha_modes, AVMEDIA_TYPE_VIDEO, cfg_in, cfg_out, cfg_alpha_modes)
}

/// `ff_set_common_alpha_modes_from_list2()`.
pub fn ff_set_common_alpha_modes_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    alpha_modes: &[i32],
) -> i32 {
    match ff_make_format_list(alpha_modes) {
        Some(l) => ff_set_common_alpha_modes2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_alpha_modes2()`.
pub fn ff_set_common_all_alpha_modes2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
) -> i32 {
    match ff_all_alpha_modes() {
        Some(l) => ff_set_common_alpha_modes2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_chroma_locations2()`.
pub fn ff_set_common_chroma_locations2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    chroma_locations: FormatsListRef,
) -> i32 {
    set_common_formats2_field(
        ctx,
        chroma_locations,
        AVMEDIA_TYPE_VIDEO,
        cfg_in,
        cfg_out,
        cfg_chroma_locations,
    )
}

/// `ff_set_common_chroma_locations_from_list2()`.
pub fn ff_set_common_chroma_locations_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    chroma_locations: &[i32],
) -> i32 {
    match ff_make_format_list(chroma_locations) {
        Some(l) => ff_set_common_chroma_locations2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_all_chroma_locations2()`.
pub fn ff_set_common_all_chroma_locations2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
) -> i32 {
    match ff_all_chroma_locations() {
        Some(l) => ff_set_common_chroma_locations2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_common_formats2()`.
pub fn ff_set_common_formats2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    formats: FormatsListRef,
) -> i32 {
    set_common_formats2_field(ctx, formats, AVMEDIA_TYPE_UNKNOWN, cfg_in, cfg_out, cfg_formats)
}

/// `ff_set_common_formats_from_list2()`.
pub fn ff_set_common_formats_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    fmts: &[i32],
) -> i32 {
    match ff_make_format_list(fmts) {
        Some(l) => ff_set_common_formats2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_sample_formats_from_list2()`.
pub fn ff_set_sample_formats_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    fmts: &[i32],
) -> i32 {
    match ff_make_sample_format_list(fmts) {
        Some(l) => ff_set_common_formats2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_set_pixel_formats_from_list2()`.
pub fn ff_set_pixel_formats_from_list2(
    ctx: &AVFilterContext,
    cfg_in: &[AVFilterFormatsConfig],
    cfg_out: &[AVFilterFormatsConfig],
    fmts: &[i32],
) -> i32 {
    match ff_make_pixel_format_list(fmts) {
        Some(l) => ff_set_common_formats2(ctx, cfg_in, cfg_out, l),
        None => ENOMEM,
    }
}

/// `ff_default_query_formats()`.
pub fn ff_default_query_formats(ctx: &AVFilterContext) -> i32 {
    let f = ctx.filter.as_ref().expect("ctx->filter");
    let (media_type, formats) = match f.formats_state {
        FF_FILTER_FORMATS_PIXFMT_LIST => (
            AVMEDIA_TYPE_VIDEO,
            ff_make_pixel_format_list(f.formats.pixels_list.unwrap_or(&[])),
        ),
        FF_FILTER_FORMATS_SAMPLEFMTS_LIST => (
            AVMEDIA_TYPE_AUDIO,
            ff_make_sample_format_list(f.formats.samples_list.unwrap_or(&[])),
        ),
        FF_FILTER_FORMATS_SINGLE_PIXFMT => (
            AVMEDIA_TYPE_VIDEO,
            ff_make_formats_list_singleton(f.formats.pix_fmt),
        ),
        FF_FILTER_FORMATS_SINGLE_SAMPLEFMT => (
            AVMEDIA_TYPE_AUDIO,
            ff_make_formats_list_singleton(f.formats.sample_fmt),
        ),
        _ => {
            // av_assert2(!"Unreachable"); av_fallthrough;
            let t = if ctx.nb_inputs != 0 {
                ctx.inputs[0].as_ref().expect("ctx->inputs[0]").borrow().type_
            } else if ctx.nb_outputs != 0 {
                ctx.outputs[0]
                    .as_ref()
                    .expect("ctx->outputs[0]")
                    .borrow()
                    .type_
            } else {
                AVMEDIA_TYPE_VIDEO
            };
            (AVMEDIA_TYPE_UNKNOWN, ff_all_formats(t))
        }
    };

    let Some(formats) = formats else {
        return ENOMEM;
    };
    let mut ret = ff_set_common_formats(ctx, formats);
    if ret < 0 {
        return ret;
    }
    if media_type != AVMEDIA_TYPE_AUDIO {
        ret = ff_set_common_all_color_spaces(ctx);
        if ret < 0 {
            return ret;
        }
        ret = ff_set_common_all_color_ranges(ctx);
        if ret < 0 {
            return ret;
        }
        ret = ff_set_common_all_alpha_modes(ctx);
        if ret < 0 {
            return ret;
        }
        ret = ff_set_common_all_chroma_locations(ctx);
        if ret < 0 {
            return ret;
        }
    }
    if media_type != AVMEDIA_TYPE_VIDEO {
        ret = ff_set_common_all_channel_counts(ctx);
        if ret < 0 {
            return ret;
        }
        ret = ff_set_common_all_samplerates(ctx);
        if ret < 0 {
            return ret;
        }
    }
    0
}

// ============================================================ checking

/// `check_list()`.
fn check_list(name: &str, fmts: Option<&FormatsListRef>) -> i32 {
    let Some(fmts) = fmts else {
        return 0;
    };
    let fmts = fmts.borrow();
    if fmts.nb_formats == 0 {
        av_log(None, AV_LOG_ERROR, &format!("Empty {name} list\n"));
        return EINVAL;
    }
    for i in 0..fmts.nb_formats as usize {
        for j in (i + 1)..fmts.nb_formats as usize {
            if fmts.formats[i] == fmts.formats[j] {
                av_log(None, AV_LOG_ERROR, &format!("Duplicated {name}\n"));
                return EINVAL;
            }
        }
    }
    0
}

/// `ff_formats_check_pixel_formats()`.
pub fn ff_formats_check_pixel_formats(fmts: Option<&FormatsListRef>) -> i32 {
    check_list("pixel format", fmts)
}

/// `ff_formats_check_sample_formats()`.
pub fn ff_formats_check_sample_formats(fmts: Option<&FormatsListRef>) -> i32 {
    check_list("sample format", fmts)
}

/// `ff_formats_check_sample_rates()`.
pub fn ff_formats_check_sample_rates(fmts: Option<&FormatsListRef>) -> i32 {
    if fmts.is_none() || fmts.unwrap().borrow().nb_formats == 0 {
        return 0;
    }
    check_list("sample rate", fmts)
}

/// `ff_formats_check_color_spaces()`.
pub fn ff_formats_check_color_spaces(fmts: Option<&FormatsListRef>) -> i32 {
    if let Some(fmts) = fmts {
        let fmts = fmts.borrow();
        for &f in fmts.formats.iter().take(fmts.nb_formats as usize) {
            if f == AVCOL_SPC_RESERVED {
                av_log(None, AV_LOG_ERROR, "Invalid color space\n");
                return EINVAL;
            }
        }
    }
    check_list("color space", fmts)
}

/// `ff_formats_check_color_ranges()`.
pub fn ff_formats_check_color_ranges(fmts: Option<&FormatsListRef>) -> i32 {
    check_list("color range", fmts)
}

/// `ff_formats_check_alpha_modes()`.
pub fn ff_formats_check_alpha_modes(fmts: Option<&FormatsListRef>) -> i32 {
    check_list("alpha mode", fmts)
}

/// `ff_formats_check_chroma_locations()`.
pub fn ff_formats_check_chroma_locations(fmts: Option<&FormatsListRef>) -> i32 {
    check_list("chroma location", fmts)
}

/// `layouts_compatible()`.
fn layouts_compatible(a: &AVChannelLayout, b: &AVChannelLayout) -> bool {
    a.compare(b) == 0
        || (known(a) && !known(b) && a.nb_channels == b.nb_channels)
        || (known(b) && !known(a) && b.nb_channels == a.nb_channels)
}

/// `ff_formats_check_channel_layouts()`.
pub fn ff_formats_check_channel_layouts(fmts: Option<&ChannelLayoutsListRef>) -> i32 {
    let Some(fmts) = fmts else {
        return 0;
    };
    let fmts = fmts.borrow();
    if fmts.all_layouts < fmts.all_counts {
        av_log(None, AV_LOG_ERROR, "Inconsistent generic list\n");
        return EINVAL;
    }
    if fmts.all_layouts == 0 && fmts.nb_channel_layouts == 0 {
        av_log(None, AV_LOG_ERROR, "Empty channel layout list\n");
        return EINVAL;
    }
    for i in 0..fmts.nb_channel_layouts.max(0) as usize {
        for j in (i + 1)..fmts.nb_channel_layouts.max(0) as usize {
            if layouts_compatible(&fmts.channel_layouts[i], &fmts.channel_layouts[j]) {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "Duplicated or redundant channel layout\n",
                );
                return EINVAL;
            }
        }
    }
    0
}
