//! `libavcodec/bitstream_filters.c` — literal port of the bitstream-filter
//! registry of `FFmpeg` release/9.1: the `av_bsf_iterate()`,
//! `av_bsf_get_by_name()` and `ff_bsf_child_class_iterate()` entry points and
//! the configure-generated `libavcodec/bsf_list.c` table they walk.
//!
//! # Upstream layout
//!
//! `bitstream_filters.c` declares every filter descriptor with
//! `extern const FFBitStreamFilter ff_<stem>_bsf;`, then
//! `#include "libavcodec/bsf_list.c"` — a configure-generated file
//! (`print_enabled_components libavcodec/bsf_list.c FFBitStreamFilter
//! bitstream_filters $BSF_LIST`) that builds
//!
//! ```c
//! static const FFBitStreamFilter * const bitstream_filters[] = {
//!     &ff_aac_adtstoasc_bsf, ... &ff_vvc_mp4toannexb_bsf,
//!     &ff_source_bsf, &ff_sink_bsf,   /* appended by configure */
//!     NULL
//! };
//! ```
//!
//! in extern-declaration order (the `BSF_LIST` sed pass over the externs),
//! filtered by `--enable-bsf`, with the two graph endpoints appended. The
//! descriptors themselves are defined in `libavcodec/bsf/*.c`.
//!
//! # Mapping onto this crate
//!
//! * The 57 descriptors are `pub static FF_*_BSF: FFBitStreamFilter` values
//!   defined here. Upstream they are `extern` declarations whose definitions
//!   live in `libavcodec/bsf/*.c`; those implementations are ported in the
//!   `rustmpeg-bsf` crate, which this crate must not depend on, so the
//!   descriptors are reproduced as registry metadata (see limits).
//! * [`FFBitStreamFilter`] is the registry-relevant subset of
//!   `bsf_internal.h`'s `FFBitStreamFilter`: the public [`AVBitStreamFilter`]
//!   (`rustmpeg_codec_core::bsf`) plus `priv_class`.
//! * [`BITSTREAM_FILTERS`] is the generated `bitstream_filters[]` array.
//! * The C `void **opaque` iteration state is a `&mut usize` holding the
//!   array index (the same convention as
//!   `rustmpeg_codec_core::bsf::av_bsf_iterate`, the `bsf.c` port's
//!   registry-based variant).
//!
//! # Documented limits
//!
//! * Only the fields the registry functions consume are ported. C's
//!   `priv_data_size` (a `sizeof` expression), the callbacks
//!   (`init`/`filter`/`close`/`flush`, graph `preinit`/`init2`/`uninit`/
//!   `activate`) and the pad arrays are not reproduced; consequently every
//!   descriptor's [`AVBitStreamFilter::create`] is `None` and
//!   `rustmpeg_codec_core::bsf::av_bsf_alloc()` returns `AVERROR_ENOTSUP`
//!   for them — instantiate the concrete filter types from `rustmpeg-bsf`
//!   instead.
//! * The private [`AVClass`] statics reproduce the exact C `class_name` and
//!   `category` but carry empty option tables (the tables are ported with the
//!   individual filters). `item_name` is `None` (C's `av_default_item_name`
//!   just returns the class name, i.e. [`AVClass::default_item_name`]).
//!   `lcevc_merge_class`'s C `child_class_iterate`
//!   (`ff_packetsync_child_class_iterate`) is not reproduced.
//! * `codec_ids` slices include the `AV_CODEC_ID_NONE` terminator exactly
//!   like the C arrays.
//! * `filter_units` / `trace_headers` use `ff_cbs_all_codec_ids`
//!   (`libavcodec/cbs_bsf.c`), a `CONFIG_CBS_*`-conditional list; the port
//!   hardcodes the all-CBS-enabled list (APV, AV1, H264, HEVC, H266, LCEVC,
//!   MJPEG, MPEG2VIDEO, VP8, VP9), matching the full release/9.1 build the
//!   oracle uses.
//!
//! # Traps
//!
//! * `av_bsf_iterate()` leaves `*opaque` untouched when it returns `NULL`
//!   (end of list); out-of-range `opaque` yields `None` here (C would read
//!   out of bounds).
//! * `av_bsf_get_by_name(NULL)` returns `NULL`. The comparison is C `strcmp`
//!   semantics: the input is truncated at the first NUL byte, so
//!   `"h264_metadata\0junk"` matches `"h264_metadata"`.
//! * `ff_bsf_child_class_iterate()` advances `*opaque` past every filter it
//!   examines (through `av_bsf_iterate()`), not just the ones it returns.
//! * Several names differ from the extern stems: `ff_dump_extradata_bsf` is
//!   `"dump_extra"`, `ff_imx_dump_header_bsf` is `"imxdump"`,
//!   `ff_mjpega_dump_header_bsf` is `"mjpegadump"`, `ff_remove_extradata_bsf`
//!   is `"remove_extra"`. `ff_h265_metadata_bsf` / `ff_h266_metadata_bsf`
//!   (files `h265_metadata.c` / `h266_metadata.c`, classes
//!   `h265_metadata_class` / `h266_metadata_class`) are `"hevc_metadata"` /
//!   `"vvc_metadata"`. `ff_source_bsf`'s private class is `buffer_class`
//!   (class name `"buffer"`); `sink`'s class has a NULL option table;
//!   `lcevc_merge`'s class has a NULL option table but a `packetsync` child
//!   class (the ffmpeg CLI prints `packetsync AVOptions:` for it).
//! * `source` / `sink` / `lcevc_merge` are graph-API filters: their codec
//!   restrictions live on the pads (`BSFILTER_INPUTS` / `BSFILTER_OUTPUTS`),
//!   so the public `.p.codec_ids` is NULL.
//!
//! # Reference
//!
//! * `libavcodec/bitstream_filters.c` (release/9.1)
//! * `libavcodec/bsf_internal.h` (`FFBitStreamFilter`)
//! * `libavcodec/bsf.h` (`AVBitStreamFilter`)
//! * configure: `find_things_extern bsf FFBitStreamFilter
//!   libavcodec/bitstream_filters.c` + `print_enabled_components
//!   libavcodec/bsf_list.c FFBitStreamFilter bitstream_filters $BSF_LIST`

// Casts mirror the C implicit conversions of the original code.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use rustmpeg_codec_core::bsf::AVBitStreamFilter;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_AHX, AV_CODEC_ID_APV, AV_CODEC_ID_AV1, AV_CODEC_ID_AVS2,
    AV_CODEC_ID_AVS3, AV_CODEC_ID_CAVS, AV_CODEC_ID_DTS, AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_EAC3,
    AV_CODEC_ID_EIA_608, AV_CODEC_ID_EVC, AV_CODEC_ID_H264, AV_CODEC_ID_H266, AV_CODEC_ID_HAP,
    AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_HEVC, AV_CODEC_ID_LCEVC, AV_CODEC_ID_MEDIA100,
    AV_CODEC_ID_MJPEG, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4,
    AV_CODEC_ID_NONE, AV_CODEC_ID_OPUS, AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_F16LE,
    AV_CODEC_ID_PCM_F24LE, AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F32LE, AV_CODEC_ID_PCM_F64BE,
    AV_CODEC_ID_PCM_F64LE, AV_CODEC_ID_PCM_MULAW, AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_S16BE,
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S24DAUD, AV_CODEC_ID_PCM_S24LE,
    AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_S64BE, AV_CODEC_ID_PCM_S64LE,
    AV_CODEC_ID_PCM_SGA, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_PCM_VIDC, AV_CODEC_ID_PRORES,
    AV_CODEC_ID_SMPTE_436M_ANC, AV_CODEC_ID_TRUEHD, AV_CODEC_ID_VC1, AV_CODEC_ID_VP8,
    AV_CODEC_ID_VP9, AV_CODEC_ID_VVC,
};
use rustmpeg_util::opt::{AVClass, class_category};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

// ===========================================================================
// FFBitStreamFilter (bsf_internal.h)
// ===========================================================================

/// `FFBitStreamFilter` (`libavcodec/bsf_internal.h`) — the registry-relevant
/// subset: the public [`AVBitStreamFilter`] plus the private class.
///
/// C embeds the public descriptor as the first member (`AVBitStreamFilter p;`)
/// followed by `priv_data_size`, the callbacks and the graph-API fields; only
/// the fields the registry functions consume are ported (see the module
/// docs).
#[derive(Clone, Copy)]
pub struct FFBitStreamFilter {
    /// C: `AVBitStreamFilter p` (the public descriptor, first member).
    pub p: AVBitStreamFilter,
    /// C: `const AVClass *priv_class` — `Some` for filters with private
    /// options, `None` for the C `NULL`.
    pub priv_class: Option<&'static AVClass>,
}

// ===========================================================================
// Private AVClass statics (C: static const AVClass <name>_class = {...})
//
// The option tables themselves live in the individual filter ports
// (rustmpeg-bsf); the registry only needs the class identity, so the
// tables are empty here (documented limit). Categories reproduce the C
// initializers: the hand-written classes set no .category (NA), while
// BSF_DEFINE_CLASS / PACKETSYNC_DEFINE_CLASS macros set BITSTREAM_FILTER.
// ===========================================================================

/// `apv_metadata_class` (C class name `apv_metadata_bsf`).
static APV_METADATA_CLASS: AVClass = AVClass {
    class_name: "apv_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `av1_metadata_class` (C class name `av1_metadata_bsf`).
static AV1_METADATA_CLASS: AVClass = AVClass {
    class_name: "av1_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `dump_extradata_class` (C class name `dump_extradata bsf`).
static DUMP_EXTRADATA_CLASS: AVClass = AVClass {
    class_name: "dump_extradata bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `dovi_rpu_class` (C class name `dovi_rpu_bsf`).
static DOVI_RPU_CLASS: AVClass = AVClass {
    class_name: "dovi_rpu_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `dovi_split_class` (C class name `dovi_split_bsf`).
static DOVI_SPLIT_CLASS: AVClass = AVClass {
    class_name: "dovi_split_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `dv_error_marker_class` (C class name `dv_error_marker`).
static DV_ERROR_MARKER_CLASS: AVClass = AVClass {
    class_name: "dv_error_marker",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `eia608_to_smpte436m_class` (C class name `eia608_to_smpte436m bitstream filter`).
static EIA608_TO_SMPTE436M_CLASS: AVClass = AVClass {
    class_name: "eia608_to_smpte436m bitstream filter",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `extract_extradata_class` (C class name `extract_extradata`).
static EXTRACT_EXTRADATA_CLASS: AVClass = AVClass {
    class_name: "extract_extradata",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `filter_units_class` (C class name `filter_units`).
static FILTER_UNITS_CLASS: AVClass = AVClass {
    class_name: "filter_units",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `h264_metadata_class` (C class name `h264_metadata_bsf`).
static H264_METADATA_CLASS: AVClass = AVClass {
    class_name: "h264_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `hapqa_extract_class` (C class name `hapqa_extract_bsf`).
static HAPQA_EXTRACT_CLASS: AVClass = AVClass {
    class_name: "hapqa_extract_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `h265_metadata_class` (C class name `h265_metadata_bsf`).
static H265_METADATA_CLASS: AVClass = AVClass {
    class_name: "h265_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `jpegapp_class` (C class name `jpegapp`).
static JPEGAPP_CLASS: AVClass = AVClass {
    class_name: "jpegapp",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `lcevc_merge_class` (C class name `lcevc_merge`).
static LCEVC_MERGE_CLASS: AVClass = AVClass {
    class_name: "lcevc_merge",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::BITSTREAM_FILTER,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `lcevc_metadata_class` (C class name `lcevc_metadata_bsf`).
static LCEVC_METADATA_CLASS: AVClass = AVClass {
    class_name: "lcevc_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `mpeg2_metadata_class` (C class name `mpeg2_metadata_bsf`).
static MPEG2_METADATA_CLASS: AVClass = AVClass {
    class_name: "mpeg2_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `noise_class` (C class name `noise`).
static NOISE_CLASS: AVClass = AVClass {
    class_name: "noise",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `opus_metadata_class` (C class name `opus_metadata_bsf`).
static OPUS_METADATA_CLASS: AVClass = AVClass {
    class_name: "opus_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `pcm_rechunk_class` (C class name `pcm_rechunk_bsf`).
static PCM_RECHUNK_CLASS: AVClass = AVClass {
    class_name: "pcm_rechunk_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `prores_metadata_class` (C class name `prores_metadata_bsf`).
static PRORES_METADATA_CLASS: AVClass = AVClass {
    class_name: "prores_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `remove_extradata_class` (C class name `remove_extradata`).
static REMOVE_EXTRADATA_CLASS: AVClass = AVClass {
    class_name: "remove_extradata",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `setts_class` (C class name `setts_bsf`).
static SETTS_CLASS: AVClass = AVClass {
    class_name: "setts_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `side_data_class` (C class name `side_data bsf`).
static SIDE_DATA_CLASS: AVClass = AVClass {
    class_name: "side_data bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `trim_class` (C class name `trim`).
static TRIM_CLASS: AVClass = AVClass {
    class_name: "trim",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `vp9_metadata_class` (C class name `vp9_metadata_bsf`).
static VP9_METADATA_CLASS: AVClass = AVClass {
    class_name: "vp9_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `h266_metadata_class` (C class name `h266_metadata_bsf`).
static H266_METADATA_CLASS: AVClass = AVClass {
    class_name: "h266_metadata_bsf",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::NA,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `buffer_class` (C class name `buffer`).
static BUFFER_CLASS: AVClass = AVClass {
    class_name: "buffer",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::BITSTREAM_FILTER,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

/// `sink_class` (C class name `sink`).
static SINK_CLASS: AVClass = AVClass {
    class_name: "sink",
    item_name: None,
    option: Vec::new(),
    version: LIBAVUTIL_VERSION_INT,
    log_level_offset_offset: 0,
    parent_log_context_offset: 0,
    category: class_category::BITSTREAM_FILTER,
    query_ranges: None,
    child_class_iterate: None,
    state_flags_offset: 0,
};

// ===========================================================================
// Filter descriptors (C: const FFBitStreamFilter ff_<name>_bsf = {...})
// ===========================================================================

/// `ff_aac_adtstoasc_bsf` (`libavcodec/bsf/aac_adtstoasc.c`).
pub static FF_AAC_ADTSTOASC_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "aac_adtstoasc",
        codec_ids: Some(&[AV_CODEC_ID_AAC, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_ahx_to_mp2_bsf` (`libavcodec/bsf/ahx_to_mp2.c`).
pub static FF_AHX_TO_MP2_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "ahx_to_mp2",
        codec_ids: Some(&[AV_CODEC_ID_AHX, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_apv_metadata_bsf` (`libavcodec/bsf/apv_metadata.c`).
pub static FF_APV_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "apv_metadata",
        codec_ids: Some(&[AV_CODEC_ID_APV, AV_CODEC_ID_NONE]),
        default_option: Some("color_primaries"),
        create: None,
    },
    priv_class: Some(&APV_METADATA_CLASS),
};

/// `ff_av1_frame_merge_bsf` (`libavcodec/bsf/av1_frame_merge.c`).
pub static FF_AV1_FRAME_MERGE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "av1_frame_merge",
        codec_ids: Some(&[AV_CODEC_ID_AV1, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_av1_frame_split_bsf` (`libavcodec/bsf/av1_frame_split.c`).
pub static FF_AV1_FRAME_SPLIT_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "av1_frame_split",
        codec_ids: Some(&[AV_CODEC_ID_AV1, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_av1_metadata_bsf` (`libavcodec/bsf/av1_metadata.c`).
pub static FF_AV1_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "av1_metadata",
        codec_ids: Some(&[AV_CODEC_ID_AV1, AV_CODEC_ID_NONE]),
        default_option: Some("td"),
        create: None,
    },
    priv_class: Some(&AV1_METADATA_CLASS),
};

/// `ff_chomp_bsf` (`libavcodec/bsf/chomp.c`).
pub static FF_CHOMP_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "chomp",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_dump_extradata_bsf` (`libavcodec/bsf/dump_extradata.c`).
pub static FF_DUMP_EXTRADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "dump_extra",
        codec_ids: None,
        default_option: Some("freq"),
        create: None,
    },
    priv_class: Some(&DUMP_EXTRADATA_CLASS),
};

/// `ff_dca_core_bsf` (`libavcodec/bsf/dca_core.c`).
pub static FF_DCA_CORE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "dca_core",
        codec_ids: Some(&[AV_CODEC_ID_DTS, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_dovi_rpu_bsf` (`libavcodec/bsf/dovi_rpu.c`).
pub static FF_DOVI_RPU_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "dovi_rpu",
        codec_ids: Some(&[AV_CODEC_ID_HEVC, AV_CODEC_ID_AV1, AV_CODEC_ID_NONE]),
        default_option: Some("strip"),
        create: None,
    },
    priv_class: Some(&DOVI_RPU_CLASS),
};

/// `ff_dovi_split_bsf` (`libavcodec/bsf/dovi_split.c`).
pub static FF_DOVI_SPLIT_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "dovi_split",
        codec_ids: Some(&[AV_CODEC_ID_HEVC, AV_CODEC_ID_NONE]),
        default_option: Some("mode"),
        create: None,
    },
    priv_class: Some(&DOVI_SPLIT_CLASS),
};

/// `ff_dts2pts_bsf` (`libavcodec/bsf/dts2pts.c`).
pub static FF_DTS2PTS_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "dts2pts",
        codec_ids: Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_dv_error_marker_bsf` (`libavcodec/bsf/dv_error_marker.c`).
pub static FF_DV_ERROR_MARKER_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "dv_error_marker",
        codec_ids: Some(&[AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_NONE]),
        default_option: Some("color"),
        create: None,
    },
    priv_class: Some(&DV_ERROR_MARKER_CLASS),
};

/// `ff_eac3_core_bsf` (`libavcodec/bsf/eac3_core.c`).
pub static FF_EAC3_CORE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "eac3_core",
        codec_ids: Some(&[AV_CODEC_ID_EAC3, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_eia608_to_smpte436m_bsf` (`libavcodec/bsf/eia608_to_smpte436m.c`).
pub static FF_EIA608_TO_SMPTE436M_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "eia608_to_smpte436m",
        codec_ids: Some(&[AV_CODEC_ID_EIA_608, AV_CODEC_ID_NONE]),
        default_option: Some("line_number"),
        create: None,
    },
    priv_class: Some(&EIA608_TO_SMPTE436M_CLASS),
};

/// `ff_evc_frame_merge_bsf` (`libavcodec/bsf/evc_frame_merge.c`).
pub static FF_EVC_FRAME_MERGE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "evc_frame_merge",
        codec_ids: Some(&[AV_CODEC_ID_EVC, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_extract_extradata_bsf` (`libavcodec/bsf/extract_extradata.c`).
pub static FF_EXTRACT_EXTRADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "extract_extradata",
        codec_ids: Some(&[
            AV_CODEC_ID_AV1,
            AV_CODEC_ID_AVS2,
            AV_CODEC_ID_AVS3,
            AV_CODEC_ID_CAVS,
            AV_CODEC_ID_H264,
            AV_CODEC_ID_HEVC,
            AV_CODEC_ID_LCEVC,
            AV_CODEC_ID_MPEG1VIDEO,
            AV_CODEC_ID_MPEG2VIDEO,
            AV_CODEC_ID_MPEG4,
            AV_CODEC_ID_VC1,
            AV_CODEC_ID_VVC,
            AV_CODEC_ID_NONE,
        ]),
        default_option: Some("remove"),
        create: None,
    },
    priv_class: Some(&EXTRACT_EXTRADATA_CLASS),
};

/// `ff_filter_units_bsf` (`libavcodec/bsf/filter_units.c`).
pub static FF_FILTER_UNITS_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "filter_units",
        codec_ids: Some(&[
            AV_CODEC_ID_APV,
            AV_CODEC_ID_AV1,
            AV_CODEC_ID_H264,
            AV_CODEC_ID_HEVC,
            AV_CODEC_ID_H266,
            AV_CODEC_ID_LCEVC,
            AV_CODEC_ID_MJPEG,
            AV_CODEC_ID_MPEG2VIDEO,
            AV_CODEC_ID_VP8,
            AV_CODEC_ID_VP9,
            AV_CODEC_ID_NONE,
        ]),
        default_option: Some("pass_types"),
        create: None,
    },
    priv_class: Some(&FILTER_UNITS_CLASS),
};

/// `ff_h264_metadata_bsf` (`libavcodec/bsf/h264_metadata.c`).
pub static FF_H264_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "h264_metadata",
        codec_ids: Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_NONE]),
        default_option: Some("aud"),
        create: None,
    },
    priv_class: Some(&H264_METADATA_CLASS),
};

/// `ff_h264_mp4toannexb_bsf` (`libavcodec/bsf/h264_mp4toannexb.c`).
pub static FF_H264_MP4TOANNEXB_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "h264_mp4toannexb",
        codec_ids: Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_h264_redundant_pps_bsf` (`libavcodec/bsf/h264_redundant_pps.c`).
pub static FF_H264_REDUNDANT_PPS_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "h264_redundant_pps",
        codec_ids: Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_hapqa_extract_bsf` (`libavcodec/bsf/hapqa_extract.c`).
pub static FF_HAPQA_EXTRACT_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "hapqa_extract",
        codec_ids: Some(&[AV_CODEC_ID_HAP, AV_CODEC_ID_NONE]),
        default_option: Some("texture"),
        create: None,
    },
    priv_class: Some(&HAPQA_EXTRACT_CLASS),
};

/// `ff_hevc_metadata_bsf` (`libavcodec/bsf/h265_metadata.c`).
pub static FF_HEVC_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "hevc_metadata",
        codec_ids: Some(&[AV_CODEC_ID_HEVC, AV_CODEC_ID_NONE]),
        default_option: Some("aud"),
        create: None,
    },
    priv_class: Some(&H265_METADATA_CLASS),
};

/// `ff_hevc_mp4toannexb_bsf` (`libavcodec/bsf/hevc_mp4toannexb.c`).
pub static FF_HEVC_MP4TOANNEXB_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "hevc_mp4toannexb",
        codec_ids: Some(&[AV_CODEC_ID_HEVC, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_imx_dump_header_bsf` (`libavcodec/bsf/imx_dump_header.c`).
pub static FF_IMX_DUMP_HEADER_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "imxdump",
        codec_ids: Some(&[AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_jpegapp_bsf` (`libavcodec/bsf/jpegapp.c`).
pub static FF_JPEGAPP_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "jpegapp",
        codec_ids: Some(&[AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE]),
        default_option: Some("sidecar"),
        create: None,
    },
    priv_class: Some(&JPEGAPP_CLASS),
};

/// `ff_lcevc_merge_bsf` (`libavcodec/bsf/lcevc_merge.c`).
pub static FF_LCEVC_MERGE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "lcevc_merge",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: Some(&LCEVC_MERGE_CLASS),
};

/// `ff_lcevc_metadata_bsf` (`libavcodec/bsf/lcevc_metadata.c`).
pub static FF_LCEVC_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "lcevc_metadata",
        codec_ids: Some(&[AV_CODEC_ID_LCEVC, AV_CODEC_ID_NONE]),
        default_option: Some("overscan_appropriate_flag"),
        create: None,
    },
    priv_class: Some(&LCEVC_METADATA_CLASS),
};

/// `ff_media100_to_mjpegb_bsf` (`libavcodec/bsf/media100_to_mjpegb.c`).
pub static FF_MEDIA100_TO_MJPEGB_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "media100_to_mjpegb",
        codec_ids: Some(&[AV_CODEC_ID_MEDIA100, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_mjpeg2jpeg_bsf` (`libavcodec/bsf/mjpeg2jpeg.c`).
pub static FF_MJPEG2JPEG_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "mjpeg2jpeg",
        codec_ids: Some(&[AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_mjpega_dump_header_bsf` (`libavcodec/bsf/mjpega_dump_header.c`).
pub static FF_MJPEGA_DUMP_HEADER_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "mjpegadump",
        codec_ids: Some(&[AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_mpeg2_metadata_bsf` (`libavcodec/bsf/mpeg2_metadata.c`).
pub static FF_MPEG2_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "mpeg2_metadata",
        codec_ids: Some(&[AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE]),
        default_option: Some("display_aspect_ratio"),
        create: None,
    },
    priv_class: Some(&MPEG2_METADATA_CLASS),
};

/// `ff_mpeg4_unpack_bframes_bsf` (`libavcodec/bsf/mpeg4_unpack_bframes.c`).
pub static FF_MPEG4_UNPACK_BFRAMES_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "mpeg4_unpack_bframes",
        codec_ids: Some(&[AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_mov2textsub_bsf` (`libavcodec/bsf/movsub.c`).
pub static FF_MOV2TEXTSUB_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "mov2textsub",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_noise_bsf` (`libavcodec/bsf/noise.c`).
pub static FF_NOISE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "noise",
        codec_ids: None,
        default_option: Some("amount"),
        create: None,
    },
    priv_class: Some(&NOISE_CLASS),
};

/// `ff_null_bsf` (`libavcodec/bsf/null.c`).
pub static FF_NULL_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "null",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_opus_metadata_bsf` (`libavcodec/bsf/opus_metadata.c`).
pub static FF_OPUS_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "opus_metadata",
        codec_ids: Some(&[AV_CODEC_ID_OPUS, AV_CODEC_ID_NONE]),
        default_option: Some("gain"),
        create: None,
    },
    priv_class: Some(&OPUS_METADATA_CLASS),
};

/// `ff_pcm_rechunk_bsf` (`libavcodec/bsf/pcm_rechunk.c`).
pub static FF_PCM_RECHUNK_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "pcm_rechunk",
        codec_ids: Some(&[
            AV_CODEC_ID_PCM_ALAW,
            AV_CODEC_ID_PCM_F16LE,
            AV_CODEC_ID_PCM_F24LE,
            AV_CODEC_ID_PCM_F32BE,
            AV_CODEC_ID_PCM_F32LE,
            AV_CODEC_ID_PCM_F64BE,
            AV_CODEC_ID_PCM_F64LE,
            AV_CODEC_ID_PCM_MULAW,
            AV_CODEC_ID_PCM_S16BE,
            AV_CODEC_ID_PCM_S16LE,
            AV_CODEC_ID_PCM_S24BE,
            AV_CODEC_ID_PCM_S24DAUD,
            AV_CODEC_ID_PCM_S24LE,
            AV_CODEC_ID_PCM_S32BE,
            AV_CODEC_ID_PCM_S32LE,
            AV_CODEC_ID_PCM_S64BE,
            AV_CODEC_ID_PCM_S64LE,
            AV_CODEC_ID_PCM_S8,
            AV_CODEC_ID_PCM_SGA,
            AV_CODEC_ID_PCM_U8,
            AV_CODEC_ID_PCM_VIDC,
            AV_CODEC_ID_NONE,
        ]),
        default_option: Some("nb_out_samples"),
        create: None,
    },
    priv_class: Some(&PCM_RECHUNK_CLASS),
};

/// `ff_pgs_frame_merge_bsf` (`libavcodec/bsf/pgs_frame_merge.c`).
pub static FF_PGS_FRAME_MERGE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "pgs_frame_merge",
        codec_ids: Some(&[AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_prores_metadata_bsf` (`libavcodec/bsf/prores_metadata.c`).
pub static FF_PRORES_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "prores_metadata",
        codec_ids: Some(&[AV_CODEC_ID_PRORES, AV_CODEC_ID_NONE]),
        default_option: Some("color_primaries"),
        create: None,
    },
    priv_class: Some(&PRORES_METADATA_CLASS),
};

/// `ff_remove_extradata_bsf` (`libavcodec/bsf/remove_extradata.c`).
pub static FF_REMOVE_EXTRADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "remove_extra",
        codec_ids: None,
        default_option: Some("freq"),
        create: None,
    },
    priv_class: Some(&REMOVE_EXTRADATA_CLASS),
};

/// `ff_setts_bsf` (`libavcodec/bsf/setts.c`).
pub static FF_SETTS_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "setts",
        codec_ids: None,
        default_option: Some("ts"),
        create: None,
    },
    priv_class: Some(&SETTS_CLASS),
};

/// `ff_side_data_bsf` (`libavcodec/bsf/side_data.c`).
pub static FF_SIDE_DATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "side_data",
        codec_ids: None,
        default_option: Some("remove"),
        create: None,
    },
    priv_class: Some(&SIDE_DATA_CLASS),
};

/// `ff_showinfo_bsf` (`libavcodec/bsf/showinfo.c`).
pub static FF_SHOWINFO_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "showinfo",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_smpte436m_to_eia608_bsf` (`libavcodec/bsf/smpte436m_to_eia608.c`).
pub static FF_SMPTE436M_TO_EIA608_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "smpte436m_to_eia608",
        codec_ids: Some(&[AV_CODEC_ID_SMPTE_436M_ANC, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_text2movsub_bsf` (`libavcodec/bsf/movsub.c`).
pub static FF_TEXT2MOVSUB_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "text2movsub",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_trace_headers_bsf` (`libavcodec/bsf/trace_headers.c`).
pub static FF_TRACE_HEADERS_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "trace_headers",
        codec_ids: Some(&[
            AV_CODEC_ID_APV,
            AV_CODEC_ID_AV1,
            AV_CODEC_ID_H264,
            AV_CODEC_ID_HEVC,
            AV_CODEC_ID_H266,
            AV_CODEC_ID_LCEVC,
            AV_CODEC_ID_MJPEG,
            AV_CODEC_ID_MPEG2VIDEO,
            AV_CODEC_ID_VP8,
            AV_CODEC_ID_VP9,
            AV_CODEC_ID_NONE,
        ]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_trim_bsf` (`libavcodec/bsf/trim.c`).
pub static FF_TRIM_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "trim",
        codec_ids: None,
        default_option: Some("start"),
        create: None,
    },
    priv_class: Some(&TRIM_CLASS),
};

/// `ff_truehd_core_bsf` (`libavcodec/bsf/truehd_core.c`).
pub static FF_TRUEHD_CORE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "truehd_core",
        codec_ids: Some(&[AV_CODEC_ID_TRUEHD, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_vp9_metadata_bsf` (`libavcodec/bsf/vp9_metadata.c`).
pub static FF_VP9_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "vp9_metadata",
        codec_ids: Some(&[AV_CODEC_ID_VP9, AV_CODEC_ID_NONE]),
        default_option: Some("color_space"),
        create: None,
    },
    priv_class: Some(&VP9_METADATA_CLASS),
};

/// `ff_vp9_raw_reorder_bsf` (`libavcodec/bsf/vp9_raw_reorder.c`).
pub static FF_VP9_RAW_REORDER_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "vp9_raw_reorder",
        codec_ids: Some(&[AV_CODEC_ID_VP9, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_vp9_superframe_bsf` (`libavcodec/bsf/vp9_superframe.c`).
pub static FF_VP9_SUPERFRAME_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "vp9_superframe",
        codec_ids: Some(&[AV_CODEC_ID_VP9, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_vp9_superframe_split_bsf` (`libavcodec/bsf/vp9_superframe_split.c`).
pub static FF_VP9_SUPERFRAME_SPLIT_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "vp9_superframe_split",
        codec_ids: Some(&[AV_CODEC_ID_VP9, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_vvc_metadata_bsf` (`libavcodec/bsf/h266_metadata.c`).
pub static FF_VVC_METADATA_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "vvc_metadata",
        codec_ids: Some(&[AV_CODEC_ID_VVC, AV_CODEC_ID_NONE]),
        default_option: Some("aud"),
        create: None,
    },
    priv_class: Some(&H266_METADATA_CLASS),
};

/// `ff_vvc_mp4toannexb_bsf` (`libavcodec/bsf/vvc_mp4toannexb.c`).
pub static FF_VVC_MP4TOANNEXB_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "vvc_mp4toannexb",
        codec_ids: Some(&[AV_CODEC_ID_VVC, AV_CODEC_ID_NONE]),
        default_option: None,
        create: None,
    },
    priv_class: None,
};

/// `ff_source_bsf` (`libavcodec/bsf/source.c`).
pub static FF_SOURCE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "source",
        codec_ids: None,
        default_option: Some("time_base"),
        create: None,
    },
    priv_class: Some(&BUFFER_CLASS),
};

/// `ff_sink_bsf` (`libavcodec/bsf/sink.c`).
pub static FF_SINK_BSF: FFBitStreamFilter = FFBitStreamFilter {
    p: AVBitStreamFilter {
        name: "sink",
        codec_ids: None,
        default_option: None,
        create: None,
    },
    priv_class: Some(&SINK_CLASS),
};

// ===========================================================================
// The generated libavcodec/bsf_list.c array
// ===========================================================================

/// The generated `libavcodec/bsf_list.c` `bitstream_filters[]` array:
/// every enabled filter in `bitstream_filters.c` extern order, then the
/// two graph endpoints `source` / `sink` appended by configure.
pub static BITSTREAM_FILTERS: &[&FFBitStreamFilter] = &[
    &FF_AAC_ADTSTOASC_BSF,
    &FF_AHX_TO_MP2_BSF,
    &FF_APV_METADATA_BSF,
    &FF_AV1_FRAME_MERGE_BSF,
    &FF_AV1_FRAME_SPLIT_BSF,
    &FF_AV1_METADATA_BSF,
    &FF_CHOMP_BSF,
    &FF_DUMP_EXTRADATA_BSF,
    &FF_DCA_CORE_BSF,
    &FF_DOVI_RPU_BSF,
    &FF_DOVI_SPLIT_BSF,
    &FF_DTS2PTS_BSF,
    &FF_DV_ERROR_MARKER_BSF,
    &FF_EAC3_CORE_BSF,
    &FF_EIA608_TO_SMPTE436M_BSF,
    &FF_EVC_FRAME_MERGE_BSF,
    &FF_EXTRACT_EXTRADATA_BSF,
    &FF_FILTER_UNITS_BSF,
    &FF_H264_METADATA_BSF,
    &FF_H264_MP4TOANNEXB_BSF,
    &FF_H264_REDUNDANT_PPS_BSF,
    &FF_HAPQA_EXTRACT_BSF,
    &FF_HEVC_METADATA_BSF,
    &FF_HEVC_MP4TOANNEXB_BSF,
    &FF_IMX_DUMP_HEADER_BSF,
    &FF_JPEGAPP_BSF,
    &FF_LCEVC_MERGE_BSF,
    &FF_LCEVC_METADATA_BSF,
    &FF_MEDIA100_TO_MJPEGB_BSF,
    &FF_MJPEG2JPEG_BSF,
    &FF_MJPEGA_DUMP_HEADER_BSF,
    &FF_MPEG2_METADATA_BSF,
    &FF_MPEG4_UNPACK_BFRAMES_BSF,
    &FF_MOV2TEXTSUB_BSF,
    &FF_NOISE_BSF,
    &FF_NULL_BSF,
    &FF_OPUS_METADATA_BSF,
    &FF_PCM_RECHUNK_BSF,
    &FF_PGS_FRAME_MERGE_BSF,
    &FF_PRORES_METADATA_BSF,
    &FF_REMOVE_EXTRADATA_BSF,
    &FF_SETTS_BSF,
    &FF_SIDE_DATA_BSF,
    &FF_SHOWINFO_BSF,
    &FF_SMPTE436M_TO_EIA608_BSF,
    &FF_TEXT2MOVSUB_BSF,
    &FF_TRACE_HEADERS_BSF,
    &FF_TRIM_BSF,
    &FF_TRUEHD_CORE_BSF,
    &FF_VP9_METADATA_BSF,
    &FF_VP9_RAW_REORDER_BSF,
    &FF_VP9_SUPERFRAME_BSF,
    &FF_VP9_SUPERFRAME_SPLIT_BSF,
    &FF_VVC_METADATA_BSF,
    &FF_VVC_MP4TOANNEXB_BSF,
    &FF_SOURCE_BSF,
    &FF_SINK_BSF,
];

// ===========================================================================
// Registry functions (bitstream_filters.c)
// ===========================================================================

/// `av_bsf_iterate()` — iterate over the registered bitstream filters.
///
/// `opaque` is the C `void **opaque` iteration state: start at `0`. Returns
/// the next descriptor, or `None` at the end of the list (leaving `*opaque`
/// untouched, exactly like C). C returns `&f->p`; here the enclosing
/// [`FFBitStreamFilter`] is returned because the local `AVBitStreamFilter`
/// carries no `priv_class` — the public descriptor is `.p`.
#[must_use]
pub fn av_bsf_iterate(opaque: &mut usize) -> Option<&'static FFBitStreamFilter> {
    let i = *opaque;
    // C: const FFBitStreamFilter *f = bitstream_filters[i];
    //    if (f) { *opaque = (void *)(i + 1); return &f->p; }
    //    return NULL;   /* opaque unchanged */
    match BITSTREAM_FILTERS.get(i).copied() {
        Some(f) => {
            *opaque = i.wrapping_add(1); // C uintptr_t arithmetic
            Some(f)
        }
        None => None,
    }
}

/// `av_bsf_get_by_name()` — look up a filter by name.
///
/// `None` models the C `NULL` name argument (returns `NULL`). The comparison
/// is C `strcmp` semantics: the input is truncated at the first NUL byte.
/// The first match wins (names are unique in the registry).
#[must_use]
pub fn av_bsf_get_by_name(name: Option<&str>) -> Option<&'static FFBitStreamFilter> {
    // C: if (!name) return NULL;
    let name = name?;
    // C: strcmp(f->name, name) — a NUL byte terminates the C string.
    let name = name.split('\0').next().unwrap_or(name);
    let mut i = 0usize;
    // C: while ((f = av_bsf_iterate(&i))) { if (!strcmp(f->name, name)) return f; }
    while let Some(f) = av_bsf_iterate(&mut i) {
        if f.p.name == name {
            return Some(f);
        }
    }
    None
}

/// `ff_bsf_child_class_iterate()` — iterate over the private classes.
///
/// Returns the [`AVClass`] of the next filter that has one
/// (`f->priv_class != NULL`), skipping the others. `*opaque` is advanced past
/// every examined filter (by [`av_bsf_iterate`]), exactly like C.
#[must_use]
pub fn ff_bsf_child_class_iterate(opaque: &mut usize) -> Option<&'static AVClass> {
    // C: while ((f = av_bsf_iterate(opaque))) { if (f->priv_class) return f->priv_class; }
    while let Some(f) = av_bsf_iterate(opaque) {
        if let Some(class) = f.priv_class {
            return Some(class);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::bsf::{
        AVBsfRegistry, av_bsf_alloc, av_bsf_get_by_name as core_get_by_name,
        av_bsf_iterate as core_iterate,
    };
    use rustmpeg_codec_core::codec_id::{
        AV_CODEC_ID_AAC, AV_CODEC_ID_AHX, AV_CODEC_ID_APV, AV_CODEC_ID_AV1, AV_CODEC_ID_AVS2,
        AV_CODEC_ID_AVS3, AV_CODEC_ID_CAVS, AV_CODEC_ID_DTS, AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_EAC3,
        AV_CODEC_ID_EIA_608, AV_CODEC_ID_EVC, AV_CODEC_ID_H264, AV_CODEC_ID_H266, AV_CODEC_ID_HAP,
        AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_HEVC, AV_CODEC_ID_LCEVC, AV_CODEC_ID_MEDIA100,
        AV_CODEC_ID_MJPEG, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4,
        AV_CODEC_ID_NONE, AV_CODEC_ID_OPUS, AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_F16LE,
        AV_CODEC_ID_PCM_F24LE, AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F32LE, AV_CODEC_ID_PCM_F64BE,
        AV_CODEC_ID_PCM_F64LE, AV_CODEC_ID_PCM_MULAW, AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_S16BE,
        AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S24DAUD,
        AV_CODEC_ID_PCM_S24LE, AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_S64BE,
        AV_CODEC_ID_PCM_S64LE, AV_CODEC_ID_PCM_SGA, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_PCM_VIDC,
        AV_CODEC_ID_PRORES, AV_CODEC_ID_SMPTE_436M_ANC, AV_CODEC_ID_TRUEHD, AV_CODEC_ID_VC1,
        AV_CODEC_ID_VP8, AV_CODEC_ID_VP9, AV_CODEC_ID_VVC,
    };

    /// The 57 registry names in `ffmpeg -bsfs` / `bsf_list.c` order.
    const EXPECTED_NAMES: &[&str] = &[
        "aac_adtstoasc",
        "ahx_to_mp2",
        "apv_metadata",
        "av1_frame_merge",
        "av1_frame_split",
        "av1_metadata",
        "chomp",
        "dump_extra",
        "dca_core",
        "dovi_rpu",
        "dovi_split",
        "dts2pts",
        "dv_error_marker",
        "eac3_core",
        "eia608_to_smpte436m",
        "evc_frame_merge",
        "extract_extradata",
        "filter_units",
        "h264_metadata",
        "h264_mp4toannexb",
        "h264_redundant_pps",
        "hapqa_extract",
        "hevc_metadata",
        "hevc_mp4toannexb",
        "imxdump",
        "jpegapp",
        "lcevc_merge",
        "lcevc_metadata",
        "media100_to_mjpegb",
        "mjpeg2jpeg",
        "mjpegadump",
        "mpeg2_metadata",
        "mpeg4_unpack_bframes",
        "mov2textsub",
        "noise",
        "null",
        "opus_metadata",
        "pcm_rechunk",
        "pgs_frame_merge",
        "prores_metadata",
        "remove_extra",
        "setts",
        "side_data",
        "showinfo",
        "smpte436m_to_eia608",
        "text2movsub",
        "trace_headers",
        "trim",
        "truehd_core",
        "vp9_metadata",
        "vp9_raw_reorder",
        "vp9_superframe",
        "vp9_superframe_split",
        "vvc_metadata",
        "vvc_mp4toannexb",
        "source",
        "sink",
    ];

    /// `(filter name, AVClass class_name, category)` for every filter with
    /// a private class, in `ff_bsf_child_class_iterate` order.
    const EXPECTED_CHILD_CLASSES: &[(&str, &str, i32)] = &[
        ("apv_metadata", "apv_metadata_bsf", 0),
        ("av1_metadata", "av1_metadata_bsf", 0),
        ("dump_extra", "dump_extradata bsf", 0),
        ("dovi_rpu", "dovi_rpu_bsf", 0),
        ("dovi_split", "dovi_split_bsf", 0),
        ("dv_error_marker", "dv_error_marker", 0),
        (
            "eia608_to_smpte436m",
            "eia608_to_smpte436m bitstream filter",
            0,
        ),
        ("extract_extradata", "extract_extradata", 0),
        ("filter_units", "filter_units", 0),
        ("h264_metadata", "h264_metadata_bsf", 0),
        ("hapqa_extract", "hapqa_extract_bsf", 0),
        ("hevc_metadata", "h265_metadata_bsf", 0),
        ("jpegapp", "jpegapp", 0),
        ("lcevc_merge", "lcevc_merge", 8),
        ("lcevc_metadata", "lcevc_metadata_bsf", 0),
        ("mpeg2_metadata", "mpeg2_metadata_bsf", 0),
        ("noise", "noise", 0),
        ("opus_metadata", "opus_metadata_bsf", 0),
        ("pcm_rechunk", "pcm_rechunk_bsf", 0),
        ("prores_metadata", "prores_metadata_bsf", 0),
        ("remove_extra", "remove_extradata", 0),
        ("setts", "setts_bsf", 0),
        ("side_data", "side_data bsf", 0),
        ("trim", "trim", 0),
        ("vp9_metadata", "vp9_metadata_bsf", 0),
        ("vvc_metadata", "h266_metadata_bsf", 0),
        ("source", "buffer", 8),
        ("sink", "sink", 8),
    ];

    #[test]
    fn iterate_walks_all_filters_in_bsf_list_order() {
        let mut opaque = 0usize;
        let mut names = Vec::new();
        while let Some(f) = av_bsf_iterate(&mut opaque) {
            names.push(f.p.name);
        }
        assert_eq!(names, EXPECTED_NAMES);
        assert_eq!(opaque, BITSTREAM_FILTERS.len());
        assert_eq!(BITSTREAM_FILTERS.len(), 57);

        // The returned pointers are the static descriptors themselves.
        let mut opaque = 0usize;
        for (i, expected) in BITSTREAM_FILTERS.iter().enumerate() {
            let f = av_bsf_iterate(&mut opaque).unwrap();
            assert!(std::ptr::eq(f, *expected), "index {i}");
        }
        assert!(av_bsf_iterate(&mut opaque).is_none());
    }

    #[test]
    fn iterate_opaque_contract() {
        // End of list: None, opaque unchanged (C leaves *opaque untouched).
        let mut opaque = BITSTREAM_FILTERS.len();
        assert!(av_bsf_iterate(&mut opaque).is_none());
        assert_eq!(opaque, BITSTREAM_FILTERS.len());
        // Out of range (C would read out of bounds; Rust yields None).
        let mut opaque = BITSTREAM_FILTERS.len() + 1000;
        assert!(av_bsf_iterate(&mut opaque).is_none());
        assert_eq!(opaque, BITSTREAM_FILTERS.len() + 1000);
        // usize::MAX: C uintptr_t would wrap only on a hit; here no hit.
        let mut opaque = usize::MAX;
        assert!(av_bsf_iterate(&mut opaque).is_none());
        assert_eq!(opaque, usize::MAX);
        // Restarting from 0 replays the whole list.
        let mut opaque = 0usize;
        assert_eq!(av_bsf_iterate(&mut opaque).unwrap().p.name, "aac_adtstoasc");
        assert_eq!(opaque, 1);
        let mut opaque = 0usize;
        assert_eq!(av_bsf_iterate(&mut opaque).unwrap().p.name, "aac_adtstoasc");
    }

    #[test]
    fn get_by_name_resolves_every_filter() {
        for (i, name) in EXPECTED_NAMES.iter().enumerate() {
            let f = av_bsf_get_by_name(Some(*name)).unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(f.p.name, *name);
            assert!(std::ptr::eq(f, BITSTREAM_FILTERS[i]), "{name}");
        }
    }

    #[test]
    fn get_by_name_edge_cases() {
        // C: if (!name) return NULL;
        assert!(av_bsf_get_by_name(None).is_none());
        assert!(av_bsf_get_by_name(Some("")).is_none());
        // Case-sensitive, no prefixes, no trailing garbage.
        assert!(av_bsf_get_by_name(Some("H264_METADATA")).is_none());
        assert!(av_bsf_get_by_name(Some("h264")).is_none());
        assert!(av_bsf_get_by_name(Some("h264_metadata ")).is_none());
        assert!(av_bsf_get_by_name(Some("h264_metadatax")).is_none());
        // strcmp NUL truncation: "h264_metadata\0junk" is "h264_metadata" to C.
        assert!(av_bsf_get_by_name(Some("h264_metadata\0junk")).is_some());
        assert!(av_bsf_get_by_name(Some("\0h264_metadata")).is_none());
        // Names that differ from the extern stems.
        assert!(av_bsf_get_by_name(Some("dump_extra")).is_some());
        assert!(av_bsf_get_by_name(Some("dump_extradata")).is_none());
        assert!(av_bsf_get_by_name(Some("imxdump")).is_some());
        assert!(av_bsf_get_by_name(Some("mjpegadump")).is_some());
        assert!(av_bsf_get_by_name(Some("remove_extra")).is_some());
        assert!(av_bsf_get_by_name(Some("hevc_metadata")).is_some());
        assert!(av_bsf_get_by_name(Some("vvc_metadata")).is_some());
    }

    #[test]
    fn child_class_iterate_walks_priv_classes() {
        let mut opaque = 0usize;
        let mut got = Vec::new();
        while let Some(class) = ff_bsf_child_class_iterate(&mut opaque) {
            // The producing filter is the one av_bsf_iterate() just passed.
            got.push((
                BITSTREAM_FILTERS[opaque - 1].p.name,
                class.class_name,
                class.category,
            ));
        }
        assert_eq!(got, EXPECTED_CHILD_CLASSES);
        assert_eq!(opaque, BITSTREAM_FILTERS.len());
    }

    #[test]
    fn child_class_iterate_opaque_contract() {
        // First priv_class is apv_metadata (index 2); indices 0,1 are skipped.
        let mut opaque = 0usize;
        let class = ff_bsf_child_class_iterate(&mut opaque).unwrap();
        assert_eq!(class.class_name, "apv_metadata_bsf");
        assert_eq!(opaque, 3); // past apv_metadata (index 2)
        // Exhaustion leaves opaque at the end.
        while ff_bsf_child_class_iterate(&mut opaque).is_some() {}
        assert_eq!(opaque, BITSTREAM_FILTERS.len());
        assert!(ff_bsf_child_class_iterate(&mut opaque).is_none());
        assert_eq!(opaque, BITSTREAM_FILTERS.len());
    }

    #[test]
    fn codec_ids_match_c_sources() {
        let ids = |name: &str| av_bsf_get_by_name(Some(name)).unwrap().p.codec_ids;
        assert_eq!(
            ids("aac_adtstoasc"),
            Some(&[AV_CODEC_ID_AAC, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("ahx_to_mp2"),
            Some(&[AV_CODEC_ID_AHX, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("dovi_rpu"),
            Some(&[AV_CODEC_ID_HEVC, AV_CODEC_ID_AV1, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("dts2pts"),
            Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_NONE][..])
        );
    }

    /// (filter name, expected `codec_ids`) for the three filters whose C
    /// tables are long enough to deserve a table-driven check.
    const LARGE_CODEC_IDS: &[(&str, &[i32])] = &[
        (
            "extract_extradata",
            &[
                AV_CODEC_ID_AV1,
                AV_CODEC_ID_AVS2,
                AV_CODEC_ID_AVS3,
                AV_CODEC_ID_CAVS,
                AV_CODEC_ID_H264,
                AV_CODEC_ID_HEVC,
                AV_CODEC_ID_LCEVC,
                AV_CODEC_ID_MPEG1VIDEO,
                AV_CODEC_ID_MPEG2VIDEO,
                AV_CODEC_ID_MPEG4,
                AV_CODEC_ID_VC1,
                AV_CODEC_ID_VVC,
                AV_CODEC_ID_NONE,
            ],
        ),
        // ff_cbs_all_codec_ids (cbs_bsf.c, all CONFIG_CBS_* enabled): H266 is
        // the C token used there (alias of VVC).
        (
            "filter_units",
            &[
                AV_CODEC_ID_APV,
                AV_CODEC_ID_AV1,
                AV_CODEC_ID_H264,
                AV_CODEC_ID_HEVC,
                AV_CODEC_ID_H266,
                AV_CODEC_ID_LCEVC,
                AV_CODEC_ID_MJPEG,
                AV_CODEC_ID_MPEG2VIDEO,
                AV_CODEC_ID_VP8,
                AV_CODEC_ID_VP9,
                AV_CODEC_ID_NONE,
            ],
        ),
        (
            "pcm_rechunk",
            &[
                AV_CODEC_ID_PCM_ALAW,
                AV_CODEC_ID_PCM_F16LE,
                AV_CODEC_ID_PCM_F24LE,
                AV_CODEC_ID_PCM_F32BE,
                AV_CODEC_ID_PCM_F32LE,
                AV_CODEC_ID_PCM_F64BE,
                AV_CODEC_ID_PCM_F64LE,
                AV_CODEC_ID_PCM_MULAW,
                AV_CODEC_ID_PCM_S16BE,
                AV_CODEC_ID_PCM_S16LE,
                AV_CODEC_ID_PCM_S24BE,
                AV_CODEC_ID_PCM_S24DAUD,
                AV_CODEC_ID_PCM_S24LE,
                AV_CODEC_ID_PCM_S32BE,
                AV_CODEC_ID_PCM_S32LE,
                AV_CODEC_ID_PCM_S64BE,
                AV_CODEC_ID_PCM_S64LE,
                AV_CODEC_ID_PCM_S8,
                AV_CODEC_ID_PCM_SGA,
                AV_CODEC_ID_PCM_U8,
                AV_CODEC_ID_PCM_VIDC,
                AV_CODEC_ID_NONE,
            ],
        ),
    ];

    #[test]
    fn codec_ids_match_c_sources_large_tables() {
        for (name, expected) in LARGE_CODEC_IDS {
            let ids = av_bsf_get_by_name(Some(*name)).unwrap().p.codec_ids;
            assert_eq!(ids, Some(*expected), "{name}");
        }
    }

    #[test]
    fn codec_ids_match_c_sources_rest() {
        let ids = |name: &str| av_bsf_get_by_name(Some(name)).unwrap().p.codec_ids;
        assert_eq!(
            ids("pgs_frame_merge"),
            Some(&[AV_CODEC_ID_HDMV_PGS_SUBTITLE, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("smpte436m_to_eia608"),
            Some(&[AV_CODEC_ID_SMPTE_436M_ANC, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("eia608_to_smpte436m"),
            Some(&[AV_CODEC_ID_EIA_608, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("dv_error_marker"),
            Some(&[AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("media100_to_mjpegb"),
            Some(&[AV_CODEC_ID_MEDIA100, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("hapqa_extract"),
            Some(&[AV_CODEC_ID_HAP, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("evc_frame_merge"),
            Some(&[AV_CODEC_ID_EVC, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("mpeg2_metadata"),
            Some(&[AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("mpeg4_unpack_bframes"),
            Some(&[AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("truehd_core"),
            Some(&[AV_CODEC_ID_TRUEHD, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("opus_metadata"),
            Some(&[AV_CODEC_ID_OPUS, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("prores_metadata"),
            Some(&[AV_CODEC_ID_PRORES, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("h264_metadata"),
            Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("vp9_metadata"),
            Some(&[AV_CODEC_ID_VP9, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("dca_core"),
            Some(&[AV_CODEC_ID_DTS, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(
            ids("eac3_core"),
            Some(&[AV_CODEC_ID_EAC3, AV_CODEC_ID_NONE][..])
        );
    }

    #[test]
    fn codec_ids_absent_for_unrestricted_filters() {
        let ids = |name: &str| av_bsf_get_by_name(Some(name)).unwrap().p.codec_ids;
        // No codec restriction (C NULL): graph filters, metadata-only filters,
        // subtitle converters, pass-throughs.
        for name in [
            "chomp",
            "dump_extra",
            "lcevc_merge",
            "mov2textsub",
            "noise",
            "null",
            "remove_extra",
            "setts",
            "side_data",
            "showinfo",
            "text2movsub",
            "trim",
            "source",
            "sink",
        ] {
            assert_eq!(ids(name), None, "{name}");
        }
    }

    #[test]
    fn default_options_match_c_first_option() {
        let fo = |name: &str| av_bsf_get_by_name(Some(name)).unwrap().p.default_option;
        // C bsf_list_append_internal(): shorthand = av_opt_next(priv_data)->name.
        assert_eq!(fo("dump_extra"), Some("freq"));
        assert_eq!(fo("h264_metadata"), Some("aud"));
        assert_eq!(fo("av1_metadata"), Some("td"));
        assert_eq!(fo("vvc_metadata"), Some("aud"));
        assert_eq!(fo("noise"), Some("amount"));
        assert_eq!(fo("setts"), Some("ts"));
        assert_eq!(fo("source"), Some("time_base"));
        assert_eq!(fo("sink"), None);
        assert_eq!(fo("lcevc_merge"), None);
        assert_eq!(fo("h264_mp4toannexb"), None);
    }

    #[test]
    fn priv_class_identity_matches_c() {
        // The hand-written C classes whose class_name is not "<stem>_bsf".
        let weird: &[(&str, &str)] = &[
            ("dump_extra", "dump_extradata bsf"),
            (
                "eia608_to_smpte436m",
                "eia608_to_smpte436m bitstream filter",
            ),
            ("side_data", "side_data bsf"),
            ("noise", "noise"),
            ("dv_error_marker", "dv_error_marker"),
            ("extract_extradata", "extract_extradata"),
            ("filter_units", "filter_units"),
            ("jpegapp", "jpegapp"),
            ("remove_extra", "remove_extradata"),
            ("trim", "trim"),
            ("hevc_metadata", "h265_metadata_bsf"),
            ("vvc_metadata", "h266_metadata_bsf"),
            ("source", "buffer"),
            ("sink", "sink"),
            ("lcevc_merge", "lcevc_merge"),
        ];
        for (name, class_name) in weird {
            let f = av_bsf_get_by_name(Some(*name)).unwrap();
            let class = f
                .priv_class
                .unwrap_or_else(|| panic!("{name} has no priv_class"));
            assert_eq!(class.class_name, *class_name, "{name}");
        }
        // Categories: the hand-written classes set no .category (NA); the
        // BSF_DEFINE_CLASS / PACKETSYNC_DEFINE_CLASS macros set BITSTREAM_FILTER.
        for (name, class_name, category) in EXPECTED_CHILD_CLASSES {
            let f = av_bsf_get_by_name(Some(*name)).unwrap();
            let class = f.priv_class.unwrap();
            assert_eq!(class.class_name, *class_name, "{name}");
            assert_eq!(class.category, *category, "{name}");
            if *category == class_category::BITSTREAM_FILTER {
                assert!(["lcevc_merge", "source", "sink"].contains(name), "{name}");
            }
        }
        // Every other filter has priv_class == NULL.
        for name in EXPECTED_NAMES {
            let f = av_bsf_get_by_name(Some(*name)).unwrap();
            let has = EXPECTED_CHILD_CLASSES.iter().any(|(n, _, _)| n == name);
            assert_eq!(f.priv_class.is_some(), has, "{name}");
        }
    }

    #[test]
    fn descriptors_have_no_factory_enotsup() {
        // Documented limit: the callbacks live in rustmpeg-bsf, so create is
        // None and av_bsf_alloc() returns AVERROR_ENOTSUP for every descriptor.
        for f in BITSTREAM_FILTERS {
            assert!(f.p.create.is_none());
            let err = av_bsf_alloc(f.p).err().unwrap();
            assert_eq!(err, rustmpeg_codec_core::bsf::AVERROR_ENOTSUP);
        }
    }

    #[test]
    fn interop_with_codec_core_registry() {
        // The codec-core framework (the bsf.c port) operates on an explicit
        // AVBsfRegistry; build one from the static table and check agreement.
        let mut reg = AVBsfRegistry::new();
        for f in BITSTREAM_FILTERS {
            reg.register(f.p);
        }
        let mut opaque = 0usize;
        let mut core_names = Vec::new();
        while let Some(f) = core_iterate(&reg, &mut opaque) {
            core_names.push(f.name);
        }
        assert_eq!(core_names, EXPECTED_NAMES);
        for name in EXPECTED_NAMES {
            let core_f = core_get_by_name(&reg, name).unwrap();
            let own_f = av_bsf_get_by_name(Some(*name)).unwrap();
            assert_eq!(core_f.name, own_f.p.name);
            assert_eq!(core_f.codec_ids, own_f.p.codec_ids);
            assert_eq!(core_f.default_option, own_f.p.default_option);
        }
        assert!(core_get_by_name(&reg, "nope").is_none());
    }
}
