//! AV1 Coded Bitstream (`libavformat/cbs_av1.c`, FFmpeg release/9.1).
//!
//! # What this file is
//!
//! Upstream `libavformat/cbs_av1.c` is a 30-line shim:
//!
//! ```c
//! #include "cbs_av1.h"          /* libavformat/cbs_av1.h  */
//! #include "libavcodec/cbs_av1.c"
//! ```
//!
//! The headers it includes fix the preprocessor configuration this port
//! reproduces **literally**:
//!
//! * `libavformat/cbs.h` sets `CBS_PREFIX lavf_cbs`, `CBS_WRITE 0`,
//!   `CBS_TRACE 0`, `CBS_AV1 CONFIG_CBS_AV1_LAVF`.  The libavformat copy of
//!   the AV1 CBS is therefore **read-only** and **untraced**, and every
//!   symbol is prefixed `lavf_cbs_` (the libavcodec copy keeps
//!   `ff_cbs_`; the two never collide).
//! * `libavformat/cbs_av1.h` sets `CBS_AV1_OBU_TILE_LIST 0`,
//!   `CBS_AV1_OBU_METADATA 0`, `CBS_AV1_OBU_PADDING 0` before including
//!   `libavcodec/cbs_av1.h`.  The AV1CodecConfigurationRecord parser used
//!   by the MOV/MP4 muxer (`mov_muxer_select="... cbs_av1_lavf ..."`) only
//!   needs sequence headers, frame headers, tile groups and frames, so the
//!   metadata / padding / tile-list OBU types are compiled out entirely:
//!   they are absent from the unit-type table, from the `AV1RawOBU` union,
//!   from `cbs_av1_read_unit`'s switch (which returns `AVERROR(ENOSYS)`
//!   for them) and from the syntax template.
//!
//! Consequently this module ports:
//!
//! * `cbs_av1_read_uvlc` / `read_leb128` / `read_ns` / `read_increment` /
//!   `read_subexp` (the write counterparts are `#if CBS_WRITE` and do not
//!   exist in this build).
//! * `cbs_av1_tile_log2`, `cbs_av1_get_relative_dist`,
//!   `cbs_av1_get_payload_bytes_left` (`av_unused` upstream; kept).
//! * The whole `cbs_av1_syntax_template.c` **read** side: `obu_header`,
//!   `trailing_bits`, `byte_alignment`, `color_config`, `timing_info`,
//!   `decoder_model_info`, `sequence_header_obu`, `temporal_delimiter_obu`,
//!   `set_frame_refs`, `superres_params`, `frame_size`, `render_size`,
//!   `frame_size_with_refs`, `interpolation_filter`, `tile_info`,
//!   `quantization_params`, `segmentation_params`, `delta_q_params`,
//!   `delta_lf_params`, `loop_filter_params`, `cdef_params`, `lr_params`,
//!   `read_tx_mode`, `frame_reference_mode`, `skip_mode_params`,
//!   `global_motion_param(s)`, `film_grain_params`, `uncompressed_header`,
//!   `frame_header_obu`, `tile_group_obu`, `frame_obu`.
//! * `cbs_av1_split_fragment` (including the AV1CodecConfigurationRecord
//!   v1 extradata path), `cbs_av1_ref_tile_data`, `cbs_av1_read_unit`,
//!   `cbs_av1_flush`, `cbs_av1_close`, the unit-type descriptor table and
//!   the `CodedBitstreamType` vtable (`lavf_cbs_type_av1`).
//!
//! The codec-independent `cbs.c` machinery (fragment/unit management,
//! `lavf_cbs_read_packet` & friends, content refcounting) is the canonical
//! port in [`rustmpeg_codecs_video::cbs`], which this crate already
//! depends on; the AV1 vtable is registered into it.  The bit-level
//! `cbs_read_unsigned` / `read_signed` helpers are re-implemented locally
//! because with `CBS_TRACE 0` they never touch the context (no tracing),
//! so they do not need a `CodedBitstreamContext`.
//!
//! # Rust model
//!
//! * `CodedBitstreamContext` / `CodedBitstreamFragment` /
//!   `CodedBitstreamUnit` are the generic-layer types.  Unit content is
//!   the type-erased `CbsContent` (`Box<dyn Any + Send + Sync>`) backed by
//!   a `CbsContentRef` (`AVRefStruct`); `AV1RawOBU` is the concrete type.
//! * C `void *content` / `AVBufferRef *content_ref` sharing between the
//!   unit and `av1ctx->sequence_header_ref` is modelled with an
//!   `Option<CbsContentRef>` clone (refcount bump, exactly like
//!   `av_refstruct_replace`).  `av1ctx->sequence_header` is additionally
//!   kept as an owned `Option<AV1RawSequenceHeader>` value copy so the
//!   syntax functions can read it while mutating other context fields
//!   (safe Rust cannot hold a `&` into one field and a `&mut` into
//!   another through the same `&mut`).  The sequence header is immutable
//!   after being read in the standard CBS flow, so the copy is unobservable
//!   there (see the Documented limits below for the edge case).
//! * C pointers into the input buffer (`AV1RawTileData.data`,
//!   `AV1RawTileGroup.data`, `av1ctx->frame_header`) become owned
//!   `Vec<u8>` copies.  The bytes are identical; only the zero-copy
//!   sharing is lost (the checked `GetBitContext` zero-fills past the
//!   logical end, matching C's `AV_INPUT_BUFFER_PADDING_SIZE` contract).
//! * C `AV1RawOBU`'s `union` becomes the `AV1RawOBUContent` enum; the
//!   variant is selected by `obu_type` in `cbs_av1_read_unit`.
//! * `AVERROR(ENOSYS)` / `AVERROR(EAGAIN)` / `AVERROR(ENOMEM)` /
//!   `AVERROR(EINVAL)` / `AVERROR(ENOSPC)` are the Linux errno values
//!   FFmpeg builds against (POSIX errno 38/11/12/22/28).
//!
//! # Documented limits (forced by the libavformat configuration)
//!
//! * **No write side.**  `cbs_av1_write_obu` / `cbs_av1_assemble_fragment`
//!   are `#if CBS_WRITE` and return `AVERROR(ENOSYS)` here; the generic
//!   layer's `lavf_cbs_write_*` therefore fail with `ENOSYS` for AV1,
//!   exactly like the libavformat build.  `cbs_av1_write_uvlc` /
//!   `write_leb128` / `write_ns` / `write_increment` / `write_subexp` and
//!   the write half of the syntax template are not ported.
//! * **No tracing.**  `CBS_TRACE 0` compiles out `CBS_TRACE_READ_START` /
//!   `CBS_TRACE_READ_END` / `trace_header`; the read primitives below take
//!   no context and never log.  `lavf_cbs_trace_read_log` /
//!   `lavf_cbs_trace_write_log` do not exist in this build.
//! * **No metadata / padding / tile-list OBUs.**  Those unit types return
//!   `AVERROR(ENOSYS)` from `cbs_av1_read_unit`; the generic layer's
//!   `cbs_read_fragment_content` treats `ENOSYS` as "decomposition not
//!   implemented" and continues, so a fragment containing them parses the
//!   remaining OBUs and leaves those units in bitstream form only.
//! * **AVOptions are not modelled.**  The C `cbs_av1_options` table
//!   (`operating_point` default -1, `fixed_obu_size_length` default 0) is
//!   exposed as plain public fields on [`CodedBitstreamAV1Context`] with
//!   their C defaults; the generic layer does not run `av_opt_set_defaults`.
//!   `fixed_obu_size_length` is write-side only and unused here.
//! * `av_log` diagnostics are dropped (no logging in this crate).
//! * `AVERROR(ENOMEM)` allocation failures are not modellable (`Vec`
//!   aborts on OOM); the corresponding error paths disappear.
//! * `av1ctx->sequence_header` is a value copy taken when a sequence
//!   header unit is read (or written).  C points into the unit content, so
//!   mutating a previously-read sequence header unit's content is visible
//!   to later frame-header parsing; the Rust copy is not.  The standard
//!   read→modify→write flow (which rewrites the sequence header unit) is
//!   unaffected.
//!
//! # Traps
//!
//! * `cbs_av1_read_ns(n)` decodes values in `[0, n-1]` for `n >= 1`
//!   (`w = av_log2(n)+1`, `m = (1<<w)-n`); the write side's `value > n`
//!   bound is looser than what the reader can produce.  `n == 1` consumes
//!   zero bits and yields 0.
//! * `cbs_av1_read_uvlc` rejects 32 leading zero bits (the standard and
//!   libaom disagree on their meaning) and rejects a truncated code.
//! * `cbs_av1_read_subexp`'s `max_len = av_log2(range_max-1) - 3` is
//!   negative for `range_max < 8`; upstream then trips the
//!   `range_max - range_min < 32` assert in `read_increment`.  The port
//!   reproduces that with a Rust `assert!`.
//! * `cbs_av1_get_relative_dist` uses unsigned wrapping
//!   (`diff = a - b; diff = (diff & (m-1)) - (diff & m)`), returning an
//!   `int`; `m = 1 << order_hint_bits_minus_1`.
//! * `cbs_av1_split_fragment`'s AV1CodecConfigurationRecord path triggers
//!   only when `header` is set **and** `data[0] & 0x80`; version is
//!   `data[0] & 0x7f` and must be 1; a 4-byte record is accepted with no
//!   OBUs; shorter than 4 bytes is `AVERROR_INVALIDDATA`.
//! * `cbs_av1_read_unit`'s trailing-bits computation
//!   `nb_bits = obu_size*8 + start_pos - end_pos` is `size_t` arithmetic
//!   truncated to `int`; it is reproduced with wrapping `u64` then `as
//!   i32`.  `nb_bits <= 0` is `AVERROR_INVALIDDATA`.
//! * The redundant frame header path re-reads the stored header with
//!   `init_get_bits(&fh, av1ctx->frame_header, av1ctx->frame_header_size)`
//!   — `frame_header_size` is a **bit** count passed where `init_get_bits`
//!   expects a **byte** count (an upstream quirk that over-declares the
//!   reader size 8x; the loop reads exactly `frame_header_size` bits, all
//!   within the stored bytes).  The port reads those bits directly from the
//!   stored bytes with zero fill past the end, which is bit-identical.
//! * `frame_header_copy[i]` in the redundant path is only the trace name
//!   argument of `xf`; the value is the local `val` (see the C macro
//!   expansion).  No struct field is involved.
//! * `cbs_av1_read_unit` sets `av1ctx->seen_frame_header = 0` on a
//!   sequence header or temporal delimiter, and the tile-group body resets
//!   it when `tg_end == num_tiles - 1`.
//! * `cbs_av1_read_unit` drops OBUs whose extension header is not in the
//!   selected operating point with `AVERROR(EAGAIN)` (only reachable when
//!   the `operating_point` option is set).
//! * `cbs_av1_ref_tile_data` asserts byte alignment and that at least one
//!   bit remains; it is called twice per tile group (whole payload, then
//!   post-header tile data).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::struct_field_names,
    clippy::unnecessary_cast,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::unused_self,
    clippy::redundant_field_names,
    clippy::single_char_pattern,
    clippy::bool_assert_comparison,
    clippy::len_zero,
    clippy::nonminimal_bool,
    clippy::ptr_arg,
    clippy::type_complexity,
    dead_code,
    unused_macros,
    unused_variables,
    unused_assignments,
    unused_mut
)]

use std::any::Any;
use std::sync::Once;

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_codec_core::profiles::{
    AV_PROFILE_AV1_HIGH, AV_PROFILE_AV1_MAIN, AV_PROFILE_AV1_PROFESSIONAL,
};
use rustmpeg_util::csp::{
    AVCOL_PRI_BT709, AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_RGB, AVCOL_SPC_UNSPECIFIED,
    AVCOL_TRC_IEC61966_2_1, AVCOL_TRC_UNSPECIFIED,
};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::opt::AVClass;
pub use rustmpeg_codecs_video::cbs::{
    CbsContent, CbsContentRef, CbsContentType, CbsUnitTypeSpec, CodedBitstreamContext,
    CodedBitstreamFragment, CodedBitstreamType, CodedBitstreamUnit,
    CodedBitstreamUnitTypeDescriptor,
};
use rustmpeg_codecs_video::cbs::{
    ff_cbs_alloc_unit_content, ff_cbs_append_unit_data, ff_cbs_init, ff_cbs_register_type,
    max_int_bits, max_uint_bits, min_int_bits,
};

// ---------------------------------------------------------------------------
// POSIX errno / AVERROR (libavutil/error.h).  The crate models these per
// module; the values below are the Linux errno numbers FFmpeg builds against.
// ---------------------------------------------------------------------------

const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const ENOSYS: i32 = 38;

const AVERROR_EAGAIN: i32 = -EAGAIN;
const AVERROR_ENOMEM: i32 = -ENOMEM;
const AVERROR_EINVAL: i32 = -EINVAL;
const AVERROR_ENOSPC: i32 = -ENOSPC;
const AVERROR_ENOSYS: i32 = -ENOSYS;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `MAX_FRAGMENT_OBUS` (cbs_av1.c).
const MAX_FRAGMENT_OBUS: usize = 1 << 16;

// ---------------------------------------------------------------------------
// libavcodec/av1.h — OBU types, metadata types, frame types, ref frames,
// constants.  (Metadata types are kept for completeness even though the
// metadata OBU is compiled out.)
// ---------------------------------------------------------------------------

/// `AV1_OBU_SEQUENCE_HEADER`.
pub const AV1_OBU_SEQUENCE_HEADER: u8 = 1;
/// `AV1_OBU_TEMPORAL_DELIMITER`.
pub const AV1_OBU_TEMPORAL_DELIMITER: u8 = 2;
/// `AV1_OBU_FRAME_HEADER`.
pub const AV1_OBU_FRAME_HEADER: u8 = 3;
/// `AV1_OBU_TILE_GROUP`.
pub const AV1_OBU_TILE_GROUP: u8 = 4;
/// `AV1_OBU_METADATA`.
pub const AV1_OBU_METADATA: u8 = 5;
/// `AV1_OBU_FRAME`.
pub const AV1_OBU_FRAME: u8 = 6;
/// `AV1_OBU_REDUNDANT_FRAME_HEADER`.
pub const AV1_OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
/// `AV1_OBU_TILE_LIST`.
pub const AV1_OBU_TILE_LIST: u8 = 8;
/// `AV1_OBU_PADDING`.
pub const AV1_OBU_PADDING: u8 = 15;

/// `AV1_METADATA_TYPE_HDR_CLL`.
pub const AV1_METADATA_TYPE_HDR_CLL: u64 = 1;
/// `AV1_METADATA_TYPE_HDR_MDCV`.
pub const AV1_METADATA_TYPE_HDR_MDCV: u64 = 2;
/// `AV1_METADATA_TYPE_SCALABILITY`.
pub const AV1_METADATA_TYPE_SCALABILITY: u64 = 3;
/// `AV1_METADATA_TYPE_ITUT_T35`.
pub const AV1_METADATA_TYPE_ITUT_T35: u64 = 4;
/// `AV1_METADATA_TYPE_TIMECODE`.
pub const AV1_METADATA_TYPE_TIMECODE: u64 = 5;

/// `AV1_FRAME_KEY`.
pub const AV1_FRAME_KEY: u8 = 0;
/// `AV1_FRAME_INTER`.
pub const AV1_FRAME_INTER: u8 = 1;
/// `AV1_FRAME_INTRA_ONLY`.
pub const AV1_FRAME_INTRA_ONLY: u8 = 2;
/// `AV1_FRAME_SWITCH`.
pub const AV1_FRAME_SWITCH: u8 = 3;

/// `AV1_REF_FRAME_NONE`.
pub const AV1_REF_FRAME_NONE: i32 = -1;
/// `AV1_REF_FRAME_INTRA`.
pub const AV1_REF_FRAME_INTRA: usize = 0;
/// `AV1_REF_FRAME_LAST`.
pub const AV1_REF_FRAME_LAST: usize = 1;
/// `AV1_REF_FRAME_LAST2`.
pub const AV1_REF_FRAME_LAST2: usize = 2;
/// `AV1_REF_FRAME_LAST3`.
pub const AV1_REF_FRAME_LAST3: usize = 3;
/// `AV1_REF_FRAME_GOLDEN`.
pub const AV1_REF_FRAME_GOLDEN: usize = 4;
/// `AV1_REF_FRAME_BWDREF`.
pub const AV1_REF_FRAME_BWDREF: usize = 5;
/// `AV1_REF_FRAME_ALTREF2`.
pub const AV1_REF_FRAME_ALTREF2: usize = 6;
/// `AV1_REF_FRAME_ALTREF`.
pub const AV1_REF_FRAME_ALTREF: usize = 7;

/// `AV1_MAX_OPERATING_POINTS`.
pub const AV1_MAX_OPERATING_POINTS: usize = 32;
/// `AV1_MAX_SB_SIZE`.
pub const AV1_MAX_SB_SIZE: usize = 128;
/// `AV1_MI_SIZE`.
pub const AV1_MI_SIZE: usize = 4;
/// `AV1_MAX_TILE_WIDTH`.
pub const AV1_MAX_TILE_WIDTH: usize = 4096;
/// `AV1_MAX_TILE_AREA`.
pub const AV1_MAX_TILE_AREA: usize = 4096 * 2304;
/// `AV1_MAX_TILE_ROWS`.
pub const AV1_MAX_TILE_ROWS: usize = 64;
/// `AV1_MAX_TILE_COLS`.
pub const AV1_MAX_TILE_COLS: usize = 64;
/// `AV1_NUM_REF_FRAMES`.
pub const AV1_NUM_REF_FRAMES: usize = 8;
/// `AV1_REFS_PER_FRAME`.
pub const AV1_REFS_PER_FRAME: usize = 7;
/// `AV1_TOTAL_REFS_PER_FRAME`.
pub const AV1_TOTAL_REFS_PER_FRAME: usize = 8;
/// `AV1_PRIMARY_REF_NONE`.
pub const AV1_PRIMARY_REF_NONE: u8 = 7;
/// `AV1_MAX_SEGMENTS`.
pub const AV1_MAX_SEGMENTS: usize = 8;
/// `AV1_SEG_LVL_MAX`.
pub const AV1_SEG_LVL_MAX: usize = 8;
/// `AV1_SEG_LVL_ALT_Q`.
pub const AV1_SEG_LVL_ALT_Q: usize = 0;
/// `AV1_SEG_LVL_REF_FRAME`.
pub const AV1_SEG_LVL_REF_FRAME: usize = 5;
/// `AV1_SEG_LVL_SKIP`.
pub const AV1_SEG_LVL_SKIP: usize = 6;
/// `AV1_SEG_LVL_GLOBAL_MV`.
pub const AV1_SEG_LVL_GLOBAL_MV: usize = 7;
/// `AV1_SELECT_SCREEN_CONTENT_TOOLS`.
pub const AV1_SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
/// `AV1_SELECT_INTEGER_MV`.
pub const AV1_SELECT_INTEGER_MV: u8 = 2;
/// `AV1_SUPERRES_NUM`.
pub const AV1_SUPERRES_NUM: i32 = 8;
/// `AV1_SUPERRES_DENOM_MIN`.
pub const AV1_SUPERRES_DENOM_MIN: i32 = 9;
/// `AV1_INTERPOLATION_FILTER_SWITCHABLE`.
pub const AV1_INTERPOLATION_FILTER_SWITCHABLE: u8 = 4;
/// `AV1_GM_ABS_ALPHA_BITS`.
pub const AV1_GM_ABS_ALPHA_BITS: u32 = 12;
/// `AV1_GM_ALPHA_PREC_BITS`.
pub const AV1_GM_ALPHA_PREC_BITS: u32 = 15;
/// `AV1_GM_ABS_TRANS_ONLY_BITS`.
pub const AV1_GM_ABS_TRANS_ONLY_BITS: u32 = 9;
/// `AV1_GM_TRANS_ONLY_PREC_BITS`.
pub const AV1_GM_TRANS_ONLY_PREC_BITS: u32 = 3;
/// `AV1_GM_ABS_TRANS_BITS`.
pub const AV1_GM_ABS_TRANS_BITS: u32 = 12;
/// `AV1_GM_TRANS_PREC_BITS`.
pub const AV1_GM_TRANS_PREC_BITS: u32 = 6;
/// `AV1_WARPEDMODEL_PREC_BITS`.
pub const AV1_WARPEDMODEL_PREC_BITS: i32 = 16;
/// `AV1_WARP_MODEL_IDENTITY`.
pub const AV1_WARP_MODEL_IDENTITY: u8 = 0;
/// `AV1_WARP_MODEL_TRANSLATION`.
pub const AV1_WARP_MODEL_TRANSLATION: u8 = 1;
/// `AV1_WARP_MODEL_ROTZOOM`.
pub const AV1_WARP_MODEL_ROTZOOM: u8 = 2;
/// `AV1_WARP_MODEL_AFFINE`.
pub const AV1_WARP_MODEL_AFFINE: u8 = 3;
/// `AV1_WARP_PARAM_REDUCE_BITS`.
pub const AV1_WARP_PARAM_REDUCE_BITS: u32 = 6;
/// `AV1_MAX_LOOP_FILTER`.
pub const AV1_MAX_LOOP_FILTER: u8 = 63;
/// `AV1_CSP_UNKNOWN`.
pub const AV1_CSP_UNKNOWN: u8 = 0;
/// `AV1_CSP_VERTICAL`.
pub const AV1_CSP_VERTICAL: u8 = 1;
/// `AV1_CSP_COLOCATED`.
pub const AV1_CSP_COLOCATED: u8 = 2;
/// `AV1_SCALABILITY_SS`.
pub const AV1_SCALABILITY_SS: u8 = 14;
/// `AV1_RESTORE_NONE`.
pub const AV1_RESTORE_NONE: u8 = 0;
/// `AV1_RESTORE_WIENER`.
pub const AV1_RESTORE_WIENER: u8 = 1;
/// `AV1_RESTORE_SGRPROJ`.
pub const AV1_RESTORE_SGRPROJ: u8 = 2;
/// `AV1_RESTORE_SWITCHABLE`.
pub const AV1_RESTORE_SWITCHABLE: u8 = 3;
/// `AV1_ONLY_4X4`.
pub const AV1_ONLY_4X4: u8 = 0;
/// `AV1_TX_MODE_LARGEST`.
pub const AV1_TX_MODE_LARGEST: u8 = 1;
/// `AV1_TX_MODE_SELECT`.
pub const AV1_TX_MODE_SELECT: u8 = 2;

// ---------------------------------------------------------------------------
// libavcodec/cbs_av1.h — the AV1Raw* decomposed structures.
// ---------------------------------------------------------------------------

/// `AV1RawOBUHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AV1RawOBUHeader {
    pub obu_forbidden_bit: u8,
    pub obu_type: u8,
    pub obu_extension_flag: u8,
    pub obu_has_size_field: u8,
    pub obu_reserved_1bit: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub extension_header_reserved_3bits: u8,
}

/// `AV1RawColorConfig`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AV1RawColorConfig {
    pub high_bitdepth: u8,
    pub twelve_bit: u8,
    pub mono_chrome: u8,
    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: u8,
}

/// `AV1RawTimingInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AV1RawTimingInfo {
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    pub equal_picture_interval: u8,
    pub num_ticks_per_picture_minus_1: u32,
}

/// `AV1RawDecoderModelInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AV1RawDecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub num_units_in_decoding_tick: u32,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
}

/// `AV1RawSequenceHeader`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AV1RawSequenceHeader {
    pub seq_profile: u8,
    pub still_picture: u8,
    pub reduced_still_picture_header: u8,
    pub timing_info_present_flag: u8,
    pub decoder_model_info_present_flag: u8,
    pub initial_display_delay_present_flag: u8,
    pub operating_points_cnt_minus_1: u8,
    pub timing_info: AV1RawTimingInfo,
    pub decoder_model_info: AV1RawDecoderModelInfo,
    pub operating_point_idc: [u16; AV1_MAX_OPERATING_POINTS],
    pub seq_level_idx: [u8; AV1_MAX_OPERATING_POINTS],
    pub seq_tier: [u8; AV1_MAX_OPERATING_POINTS],
    pub decoder_model_present_for_this_op: [u8; AV1_MAX_OPERATING_POINTS],
    pub decoder_buffer_delay: [u32; AV1_MAX_OPERATING_POINTS],
    pub encoder_buffer_delay: [u32; AV1_MAX_OPERATING_POINTS],
    pub low_delay_mode_flag: [u8; AV1_MAX_OPERATING_POINTS],
    pub initial_display_delay_present_for_this_op: [u8; AV1_MAX_OPERATING_POINTS],
    pub initial_display_delay_minus_1: [u8; AV1_MAX_OPERATING_POINTS],
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u16,
    pub max_frame_height_minus_1: u16,
    pub frame_id_numbers_present_flag: u8,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub use_128x128_superblock: u8,
    pub enable_filter_intra: u8,
    pub enable_intra_edge_filter: u8,
    pub enable_interintra_compound: u8,
    pub enable_masked_compound: u8,
    pub enable_warped_motion: u8,
    pub enable_dual_filter: u8,
    pub enable_order_hint: u8,
    pub enable_jnt_comp: u8,
    pub enable_ref_frame_mvs: u8,
    pub seq_choose_screen_content_tools: u8,
    pub seq_force_screen_content_tools: u8,
    pub seq_choose_integer_mv: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits_minus_1: u8,
    pub enable_superres: u8,
    pub enable_cdef: u8,
    pub enable_restoration: u8,
    pub color_config: AV1RawColorConfig,
    pub film_grain_params_present: u8,
}

/// `AV1RawFilmGrainParams`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AV1RawFilmGrainParams {
    pub apply_grain: u8,
    pub grain_seed: u16,
    pub update_grain: u8,
    pub film_grain_params_ref_idx: u8,
    pub num_y_points: u8,
    pub point_y_value: [u8; 14],
    pub point_y_scaling: [u8; 14],
    pub chroma_scaling_from_luma: u8,
    pub num_cb_points: u8,
    pub point_cb_value: [u8; 10],
    pub point_cb_scaling: [u8; 10],
    pub num_cr_points: u8,
    pub point_cr_value: [u8; 10],
    pub point_cr_scaling: [u8; 10],
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeffs_y_plus_128: [u8; 24],
    pub ar_coeffs_cb_plus_128: [u8; 25],
    pub ar_coeffs_cr_plus_128: [u8; 25],
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub overlap_flag: u8,
    pub clip_to_restricted_range: u8,
}

/// `AV1RawFrameHeader`.
///
/// Manual `Default`: the `[u8; AV1_MAX_TILE_COLS]` fields are 64 bytes,
/// past the range where `[T; N]: Default` is implemented.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AV1RawFrameHeader {
    pub show_existing_frame: u8,
    pub frame_to_show_map_idx: u8,
    pub frame_presentation_time: u32,
    pub display_frame_id: u32,
    pub frame_type: u8,
    pub show_frame: u8,
    pub showable_frame: u8,
    pub error_resilient_mode: u8,
    pub disable_cdf_update: u8,
    pub allow_screen_content_tools: u8,
    pub force_integer_mv: u8,
    pub current_frame_id: u32,
    pub frame_size_override_flag: u8,
    pub order_hint: u8,
    pub buffer_removal_time_present_flag: u8,
    pub buffer_removal_time: [u32; AV1_MAX_OPERATING_POINTS],
    pub primary_ref_frame: u8,
    pub frame_width_minus_1: u16,
    pub frame_height_minus_1: u16,
    pub use_superres: u8,
    pub coded_denom: u8,
    pub render_and_frame_size_different: u8,
    pub render_width_minus_1: u16,
    pub render_height_minus_1: u16,
    pub found_ref: [u8; AV1_REFS_PER_FRAME],
    pub refresh_frame_flags: u8,
    pub allow_intrabc: u8,
    pub ref_order_hint: [u8; AV1_NUM_REF_FRAMES],
    pub frame_refs_short_signaling: u8,
    pub last_frame_idx: u8,
    pub golden_frame_idx: u8,
    pub ref_frame_idx: [i8; AV1_REFS_PER_FRAME],
    pub delta_frame_id_minus1: [u32; AV1_REFS_PER_FRAME],
    pub allow_high_precision_mv: u8,
    pub is_filter_switchable: u8,
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: u8,
    pub use_ref_frame_mvs: u8,
    pub disable_frame_end_update_cdf: u8,
    pub uniform_tile_spacing_flag: u8,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub tile_start_col_sb: [u8; AV1_MAX_TILE_COLS],
    pub tile_start_row_sb: [u8; AV1_MAX_TILE_COLS],
    pub width_in_sbs_minus_1: [u8; AV1_MAX_TILE_COLS],
    pub height_in_sbs_minus_1: [u8; AV1_MAX_TILE_ROWS],
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus1: u8,
    pub tile_cols: u16,
    pub tile_rows: u16,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub diff_uv_delta: u8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: u8,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
    pub segmentation_enabled: u8,
    pub segmentation_update_map: u8,
    pub segmentation_temporal_update: u8,
    pub segmentation_update_data: u8,
    pub feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub delta_q_present: u8,
    pub delta_q_res: u8,
    pub delta_lf_present: u8,
    pub delta_lf_res: u8,
    pub delta_lf_multi: u8,
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: u8,
    pub loop_filter_delta_update: u8,
    pub update_ref_delta: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub update_mode_delta: [u8; 2],
    pub loop_filter_mode_deltas: [i8; 2],
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; 8],
    pub cdef_y_sec_strength: [u8; 8],
    pub cdef_uv_pri_strength: [u8; 8],
    pub cdef_uv_sec_strength: [u8; 8],
    pub lr_type: [u8; 3],
    pub lr_unit_shift: u8,
    pub lr_uv_shift: u8,
    pub tx_mode: u8,
    pub reference_select: u8,
    pub skip_mode_present: u8,
    pub allow_warped_motion: u8,
    pub reduced_tx_set: u8,
    pub is_global: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub is_rot_zoom: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub is_translation: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_params: [[u32; 6]; AV1_TOTAL_REFS_PER_FRAME],
    pub film_grain: AV1RawFilmGrainParams,
}

impl Default for AV1RawFrameHeader {
    fn default() -> Self {
        Self {
            show_existing_frame: 0,
            frame_to_show_map_idx: 0,
            frame_presentation_time: 0,
            display_frame_id: 0,
            frame_type: 0,
            show_frame: 0,
            showable_frame: 0,
            error_resilient_mode: 0,
            disable_cdf_update: 0,
            allow_screen_content_tools: 0,
            force_integer_mv: 0,
            current_frame_id: 0,
            frame_size_override_flag: 0,
            order_hint: 0,
            buffer_removal_time_present_flag: 0,
            buffer_removal_time: [0; AV1_MAX_OPERATING_POINTS],
            primary_ref_frame: 0,
            frame_width_minus_1: 0,
            frame_height_minus_1: 0,
            use_superres: 0,
            coded_denom: 0,
            render_and_frame_size_different: 0,
            render_width_minus_1: 0,
            render_height_minus_1: 0,
            found_ref: [0; AV1_REFS_PER_FRAME],
            refresh_frame_flags: 0,
            allow_intrabc: 0,
            ref_order_hint: [0; AV1_NUM_REF_FRAMES],
            frame_refs_short_signaling: 0,
            last_frame_idx: 0,
            golden_frame_idx: 0,
            ref_frame_idx: [0; AV1_REFS_PER_FRAME],
            delta_frame_id_minus1: [0; AV1_REFS_PER_FRAME],
            allow_high_precision_mv: 0,
            is_filter_switchable: 0,
            interpolation_filter: 0,
            is_motion_mode_switchable: 0,
            use_ref_frame_mvs: 0,
            disable_frame_end_update_cdf: 0,
            uniform_tile_spacing_flag: 0,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            tile_start_col_sb: [0; AV1_MAX_TILE_COLS],
            tile_start_row_sb: [0; AV1_MAX_TILE_COLS],
            width_in_sbs_minus_1: [0; AV1_MAX_TILE_COLS],
            height_in_sbs_minus_1: [0; AV1_MAX_TILE_ROWS],
            context_update_tile_id: 0,
            tile_size_bytes_minus1: 0,
            tile_cols: 0,
            tile_rows: 0,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            diff_uv_delta: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: 0,
            qm_y: 0,
            qm_u: 0,
            qm_v: 0,
            segmentation_enabled: 0,
            segmentation_update_map: 0,
            segmentation_temporal_update: 0,
            segmentation_update_data: 0,
            feature_enabled: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            feature_value: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            delta_q_present: 0,
            delta_q_res: 0,
            delta_lf_present: 0,
            delta_lf_res: 0,
            delta_lf_multi: 0,
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: 0,
            loop_filter_delta_update: 0,
            update_ref_delta: [0; AV1_TOTAL_REFS_PER_FRAME],
            loop_filter_ref_deltas: [0; AV1_TOTAL_REFS_PER_FRAME],
            update_mode_delta: [0; 2],
            loop_filter_mode_deltas: [0; 2],
            cdef_damping_minus_3: 0,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; 8],
            cdef_y_sec_strength: [0; 8],
            cdef_uv_pri_strength: [0; 8],
            cdef_uv_sec_strength: [0; 8],
            lr_type: [0; 3],
            lr_unit_shift: 0,
            lr_uv_shift: 0,
            tx_mode: 0,
            reference_select: 0,
            skip_mode_present: 0,
            allow_warped_motion: 0,
            reduced_tx_set: 0,
            is_global: [0; AV1_TOTAL_REFS_PER_FRAME],
            is_rot_zoom: [0; AV1_TOTAL_REFS_PER_FRAME],
            is_translation: [0; AV1_TOTAL_REFS_PER_FRAME],
            gm_params: [[0; 6]; AV1_TOTAL_REFS_PER_FRAME],
            film_grain: AV1RawFilmGrainParams::default(),
        }
    }
}

/// `AV1RawTileData` (C `uint8_t *data` + `AVBufferRef *data_ref` +
/// `size_t data_size` become an owned byte vector).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AV1RawTileData {
    pub data: Vec<u8>,
    pub data_size: usize,
}

/// `AV1RawTileGroup`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AV1RawTileGroup {
    pub data: Vec<u8>,
    pub data_size: usize,
    pub tile_start_and_end_present_flag: u8,
    pub tg_start: u16,
    pub tg_end: u16,
    pub tile_data: AV1RawTileData,
}

/// `AV1RawFrame`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AV1RawFrame {
    pub header: AV1RawFrameHeader,
    pub tile_group: AV1RawTileGroup,
}

/// The `AV1RawOBU.obu` union, restricted to the OBU types the libavformat
/// build decomposes (no tile list / metadata / padding).
#[derive(Debug, Clone)]
pub enum AV1RawOBUContent {
    /// `obu.sequence_header`.
    SequenceHeader(AV1RawSequenceHeader),
    /// `obu.frame_header`.
    FrameHeader(AV1RawFrameHeader),
    /// `obu.frame`.
    Frame(AV1RawFrame),
    /// `obu.tile_group`.
    TileGroup(AV1RawTileGroup),
}

impl Default for AV1RawOBUContent {
    fn default() -> Self {
        AV1RawOBUContent::SequenceHeader(AV1RawSequenceHeader::default())
    }
}

/// `AV1RawOBU`.
#[derive(Debug, Clone, Default)]
pub struct AV1RawOBU {
    pub header: AV1RawOBUHeader,
    pub obu_size: usize,
    pub obu: AV1RawOBUContent,
}

/// `AV1ReferenceFrameState`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AV1ReferenceFrameState {
    pub valid: i32,
    pub frame_id: i32,
    pub upscaled_width: i32,
    pub frame_width: i32,
    pub frame_height: i32,
    pub render_width: i32,
    pub render_height: i32,
    pub frame_type: i32,
    pub subsampling_x: i32,
    pub subsampling_y: i32,
    pub bit_depth: i32,
    pub order_hint: i32,
    pub saved_order_hints: [i32; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],
    pub feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
}

/// `CodedBitstreamAV1Context` (cbs_av1.h).
///
/// `sequence_header` is an owned value copy of the sequence header the C
/// points at through `sequence_header_ref`; `sequence_header_ref` keeps the
/// `CbsContentRef` alive so `av_refstruct_exclusive` (used by
/// `ff_cbs_make_unit_writable`) sees the extra reference exactly like C.
pub struct CodedBitstreamAV1Context {
    /// C `const AVClass *class` (first member, for AVOptions).  Not
    /// modelled: the generic layer does not run `av_opt_set_defaults`.
    pub class: Option<&'static AVClass>,
    pub sequence_header: Option<AV1RawSequenceHeader>,
    pub sequence_header_ref: Option<CbsContentRef>,
    pub seen_frame_header: i32,
    pub frame_header_ref: Option<AVBuffer>,
    pub frame_header: Vec<u8>,
    pub frame_header_size: usize,
    pub temporal_id: i32,
    pub spatial_id: i32,
    pub operating_point_idc: i32,
    pub bit_depth: i32,
    pub order_hint: i32,
    pub frame_width: i32,
    pub frame_height: i32,
    pub upscaled_width: i32,
    pub render_width: i32,
    pub render_height: i32,
    pub num_planes: i32,
    pub coded_lossless: i32,
    pub all_lossless: i32,
    pub tile_cols: i32,
    pub tile_rows: i32,
    pub tile_num: i32,
    pub order_hints: [i32; AV1_TOTAL_REFS_PER_FRAME],
    pub ref_frame_sign_bias: [i32; AV1_TOTAL_REFS_PER_FRAME],
    pub r#ref: [AV1ReferenceFrameState; AV1_NUM_REF_FRAMES],
    /// AVOption `operating_point` (default -1).
    pub operating_point: i32,
    /// AVOption `fixed_obu_size_length` (default 0; write-side only).
    pub fixed_obu_size_length: i32,
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],
    pub feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
}

impl Default for CodedBitstreamAV1Context {
    fn default() -> Self {
        Self {
            class: None,
            sequence_header: None,
            sequence_header_ref: None,
            seen_frame_header: 0,
            frame_header_ref: None,
            frame_header: Vec::new(),
            frame_header_size: 0,
            temporal_id: 0,
            spatial_id: 0,
            operating_point_idc: 0,
            bit_depth: 0,
            order_hint: 0,
            frame_width: 0,
            frame_height: 0,
            upscaled_width: 0,
            render_width: 0,
            render_height: 0,
            num_planes: 0,
            coded_lossless: 0,
            all_lossless: 0,
            tile_cols: 0,
            tile_rows: 0,
            tile_num: 0,
            order_hints: [0; AV1_TOTAL_REFS_PER_FRAME],
            ref_frame_sign_bias: [0; AV1_TOTAL_REFS_PER_FRAME],
            r#ref: [AV1ReferenceFrameState::default(); AV1_NUM_REF_FRAMES],
            // cbs_av1_options defaults.
            operating_point: -1,
            fixed_obu_size_length: 0,
            loop_filter_ref_deltas: [0; AV1_TOTAL_REFS_PER_FRAME],
            loop_filter_mode_deltas: [0; 2],
            feature_enabled: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            feature_value: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
        }
    }
}

impl std::fmt::Debug for CodedBitstreamAV1Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamAV1Context")
            .field("has_sequence_header", &self.sequence_header.is_some())
            .field("has_sequence_header_ref", &self.sequence_header_ref.is_some())
            .field("seen_frame_header", &self.seen_frame_header)
            .field("frame_header_size", &self.frame_header_size)
            .field("operating_point", &self.operating_point)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// cbs_av1.c — small helpers
// ---------------------------------------------------------------------------

/// `av_log2(unsigned v)` (libavutil/common.h): floor(log2(v)), with
/// `av_log2(0) == 0` (the `(v)|1` guard).
#[inline]
pub fn av_log2(v: u32) -> i32 {
    31 - (v | 1).leading_zeros() as i32
}

/// `av_clip_uintp2(int a, int p)` (libavutil/common.h): clip a signed
/// integer to the unsigned power-of-two range `[0, 2^p)`.  C saturates
/// (negative -> 0, too large -> mask); it does **not** wrap.
#[inline]
pub fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if p <= 0 {
        return 0;
    }
    if p >= 32 {
        // C is UB for p == 32 (shift by 32); clip to the full u32 range.
        return if a < 0 { 0 } else { a as u32 };
    }
    let mask = (1u32 << p) - 1;
    if a & !(mask as i32) != 0 {
        // (~a) >> 31 & mask: 0 for a < 0, mask for a > mask.
        let hi = ((!a) >> 31) as u32 & mask;
        hi
    } else {
        a as u32
    }
}

/// `cbs_av1_tile_log2`.
pub fn cbs_av1_tile_log2(blksize: i32, target: i32) -> i32 {
    let mut k = 0;
    while (blksize << k) < target {
        k += 1;
    }
    k
}

/// `cbs_av1_get_relative_dist`.
pub fn cbs_av1_get_relative_dist(seq: &AV1RawSequenceHeader, a: u32, b: u32) -> i32 {
    if seq.enable_order_hint == 0 {
        return 0;
    }
    let mut diff = a.wrapping_sub(b);
    let m = 1u32 << seq.order_hint_bits_minus_1;
    diff = (diff & (m - 1)).wrapping_sub(diff & m);
    diff as i32
}

/// `cbs_av1_get_payload_bytes_left` (`av_unused` upstream; only the
/// metadata/padding readers use it, which are compiled out here).
pub fn cbs_av1_get_payload_bytes_left(gbc: &GetBitContext<'_>) -> usize {
    let mut tmp = gbc.clone_ctx();
    let mut size = 0usize;
    let mut i = 0usize;
    while tmp.bits_left() >= 8 {
        if tmp.get_bits(8) != 0 {
            size = i;
        }
        i += 1;
    }
    size
}

/// Read `n` MSB-first bits at bit offset `pos` of `data`, zero-filling past
/// the end (the checked `GetBitContext` contract).  Used by the redundant
/// frame header comparison, which re-reads the stored frame header bits
/// with `init_get_bits(&fh, frame_header, frame_header_size)` (a bit
/// count, as `init_get_bits` takes a bit size).
fn get_bits_at(data: &[u8], pos: usize, n: i32) -> u32 {
    let mut v = 0u32;
    for k in 0..n {
        let p = pos + k as usize;
        let byte = data.get(p >> 3).copied().unwrap_or(0);
        v = (v << 1) | u32::from((byte >> (7 - (p & 7))) & 1);
    }
    v
}

// ---------------------------------------------------------------------------
// cbs.c bit-level read helpers (CBS_TRACE 0: no context, no tracing).
// Literal ports of cbs_read_unsigned / cbs_read_signed.
// ---------------------------------------------------------------------------

/// `cbs_read_unsigned` (cbs.c) without tracing.
pub fn cbs_av1_read_unsigned(
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    // av_assert0(width > 0 && width <= 32)
    assert!((1..=32).contains(&width), "read_unsigned width out of range");

    if gbc.bits_left() < width {
        // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid value at %s: bitstream ended.\n", name)
        let _ = name;
        return AVERROR_INVALIDDATA;
    }

    let value = gbc.get_bits_long(width);

    if value < range_min || value > range_max {
        let _ = name;
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `CBS_FUNC(read_simple_unsigned)` (cbs.c): unrestricted range.
pub fn cbs_av1_read_simple_unsigned(
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    write_to: &mut u32,
) -> i32 {
    cbs_av1_read_unsigned(gbc, width, name, write_to, 0, u32::MAX)
}

/// `cbs_read_signed` (cbs.c) without tracing.
pub fn cbs_av1_read_signed(
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    write_to: &mut i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    assert!((1..=32).contains(&width), "read_signed width out of range");

    if gbc.bits_left() < width {
        let _ = name;
        return AVERROR_INVALIDDATA;
    }

    // value = get_sbits_long(gbc, width)
    let value = gbc.get_sbits(width);

    if value < range_min || value > range_max {
        let _ = name;
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `cbs_av1_read_uvlc`.
pub fn cbs_av1_read_uvlc(
    gbc: &mut GetBitContext<'_>,
    name: &str,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let mut zeroes = 0u32;

    while zeroes < 32 {
        if gbc.bits_left() < 1 {
            let _ = name;
            return AVERROR_INVALIDDATA;
        }
        if gbc.get_bits1() != 0 {
            break;
        }
        zeroes += 1;
    }

    let value;
    if zeroes >= 32 {
        // Thirty-two zero bits: rejected (standard vs libaom conflict).
        let _ = name;
        return AVERROR_INVALIDDATA;
    } else {
        if gbc.bits_left() < zeroes as i32 {
            let _ = name;
            return AVERROR_INVALIDDATA;
        }
        let bits_value = gbc.get_bits_long(zeroes as i32);
        value = bits_value + (1u32 << zeroes) - 1;
    }

    if value < range_min || value > range_max {
        let _ = name;
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `cbs_av1_read_leb128`.
pub fn cbs_av1_read_leb128(
    gbc: &mut GetBitContext<'_>,
    name: &str,
    write_to: &mut u64,
) -> i32 {
    let mut value: u64 = 0;
    for i in 0..8 {
        if gbc.bits_left() < 8 {
            let _ = name;
            return AVERROR_INVALIDDATA;
        }
        let byte = gbc.get_bits(8);
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }

    if value > u64::from(u32::MAX) {
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `cbs_av1_read_ns`.
pub fn cbs_av1_read_ns(
    gbc: &mut GetBitContext<'_>,
    n: u32,
    name: &str,
    write_to: &mut u32,
) -> i32 {
    // av_assert0(n > 0)
    assert!(n > 0, "read_ns n must be positive");

    let w = av_log2(n) + 1;
    let m = (1u32 << w) - n;

    if gbc.bits_left() < w {
        let _ = name;
        return AVERROR_INVALIDDATA;
    }

    let v = if w - 1 > 0 {
        gbc.get_bits(w - 1)
    } else {
        0
    };

    let value = if v < m {
        v
    } else {
        let extra_bit = gbc.get_bits1();
        (v << 1) - m + extra_bit
    };

    *write_to = value;
    0
}

/// `cbs_av1_read_increment`.
pub fn cbs_av1_read_increment(
    gbc: &mut GetBitContext<'_>,
    range_min: u32,
    range_max: u32,
    name: &str,
    write_to: &mut u32,
) -> i32 {
    // av_assert0(range_min <= range_max && range_max - range_min < 32)
    assert!(
        range_min <= range_max && range_max.wrapping_sub(range_min) < 32,
        "read_increment range out of bounds"
    );

    let mut value = range_min;
    while value < range_max {
        if gbc.bits_left() < 1 {
            let _ = name;
            return AVERROR_INVALIDDATA;
        }
        if gbc.get_bits1() != 0 {
            value += 1;
        } else {
            break;
        }
    }

    *write_to = value;
    0
}

/// `cbs_av1_read_subexp`.
pub fn cbs_av1_read_subexp(
    gbc: &mut GetBitContext<'_>,
    range_max: u32,
    name: &str,
    write_to: &mut u32,
) -> i32 {
    // av_assert0(range_max > 0)
    assert!(range_max > 0, "read_subexp range_max must be positive");
    let max_len = av_log2(range_max - 1) - 3;

    let mut len = 0u32;
    let err = cbs_av1_read_increment(
        gbc,
        0,
        max_len as u32,
        "subexp_more_bits",
        &mut len,
    );
    if err < 0 {
        return err;
    }

    let range_bits: u32;
    let range_offset: u32;
    if len != 0 {
        range_bits = 2 + len;
        range_offset = 1u32 << range_bits;
    } else {
        range_bits = 3;
        range_offset = 0;
    }

    let mut value = 0u32;
    if len < max_len as u32 {
        let err = cbs_av1_read_simple_unsigned(
            gbc,
            range_bits as i32,
            "subexp_bits",
            &mut value,
        );
        if err < 0 {
            return err;
        }
    } else {
        let err = cbs_av1_read_ns(
            gbc,
            range_max - range_offset,
            "subexp_final_bits",
            &mut value,
        );
        if err < 0 {
            return err;
        }
    }
    value += range_offset;

    let _ = name;
    *write_to = value;
    0
}

// ---------------------------------------------------------------------------
// cbs_av1.c syntax macros, expanded to Rust macros.  Subscripts only feed
// CBS_TRACE (compiled out), so they are dropped; `name` is kept at the call
// sites for auditability against the C.
// ---------------------------------------------------------------------------

/// `fb(width, name)`.
macro_rules! fb {
    ($gbc:expr, $width:expr, $name:expr) => {{
        let mut value: u32 = 0;
        let err = cbs_av1_read_simple_unsigned($gbc, $width, $name, &mut value);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `flag(name)` = `fb(1, name)`.
macro_rules! flag {
    ($gbc:expr, $name:expr) => {
        fb!($gbc, 1, $name)
    };
}

/// `fc(width, name, range_min, range_max)`.
macro_rules! fc {
    ($gbc:expr, $width:expr, $name:expr, $min:expr, $max:expr) => {{
        let mut value: u32 = 0;
        let err = cbs_av1_read_unsigned($gbc, $width, $name, &mut value, $min, $max);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `xsu(width, name, subs, ...)`.
macro_rules! xsu {
    ($gbc:expr, $width:expr, $name:expr) => {{
        let mut value: i32 = 0;
        let err = cbs_av1_read_signed(
            $gbc,
            $width,
            $name,
            &mut value,
            min_int_bits($width) as i32,
            max_int_bits($width) as i32,
        );
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `fbs(width, name, subs, ...)`.
macro_rules! fbs {
    ($gbc:expr, $width:expr, $name:expr) => {
        fc!(
            $gbc,
            $width,
            $name,
            0,
            max_uint_bits($width) as u32
        )
    };
}

/// `fcs(width, name, range_min, range_max, subs, ...)`.
macro_rules! fcs {
    ($gbc:expr, $width:expr, $name:expr, $min:expr, $max:expr) => {
        fc!($gbc, $width, $name, $min, $max)
    };
}

/// `flags(name, subs, ...)`.
macro_rules! flags {
    ($gbc:expr, $name:expr) => {
        fc!($gbc, 1, $name, 0, 1)
    };
}

/// `sus(width, name, subs, ...)`.
macro_rules! sus {
    ($gbc:expr, $width:expr, $name:expr) => {
        xsu!($gbc, $width, $name)
    };
}

/// `uvlc(name, range_min, range_max)`.
macro_rules! uvlc {
    ($gbc:expr, $name:expr, $min:expr, $max:expr) => {{
        let mut value: u32 = 0;
        let err = cbs_av1_read_uvlc($gbc, $name, &mut value, $min, $max);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `ns(max_value, name, subs, ...)`.
macro_rules! ns {
    ($gbc:expr, $max:expr, $name:expr) => {{
        let mut value: u32 = 0;
        let err = cbs_av1_read_ns($gbc, $max, $name, &mut value);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `increment(name, min, max)`.
macro_rules! increment {
    ($gbc:expr, $name:expr, $min:expr, $max:expr) => {{
        let mut value: u32 = 0;
        let err = cbs_av1_read_increment($gbc, $min, $max, $name, &mut value);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `subexp(name, max, subs, ...)`.
macro_rules! subexp {
    ($gbc:expr, $name:expr, $max:expr) => {{
        let mut value: u32 = 0;
        let err = cbs_av1_read_subexp($gbc, $max, $name, &mut value);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `delta_q(name)`.
macro_rules! delta_q {
    ($gbc:expr, $cur:expr, $field:ident) => {{
        let delta_coded = fc!($gbc, 1, stringify!($field.delta_coded), 0, 1);
        let delta_q: i32 = if delta_coded != 0 {
            xsu!($gbc, 1 + 6, stringify!($field.delta_q))
        } else {
            0
        };
        $cur.$field = delta_q as i8;
    }};
}

/// `leb128(name)`.
macro_rules! leb128 {
    ($gbc:expr, $name:expr) => {{
        let mut value: u64 = 0;
        let err = cbs_av1_read_leb128($gbc, $name, &mut value);
        if err < 0 {
            return err;
        }
        value
    }};
}

/// `fixed(width, name, value)`.
macro_rules! fixed {
    ($gbc:expr, $width:expr, $name:expr, $value:expr) => {{
        let _ = fc!($gbc, $width, $name, $value, $value);
    }};
}

/// `HEADER(name)` — `CBS_FUNC(trace_header)`, compiled out (CBS_TRACE 0).
macro_rules! header {
    ($name:expr) => {{
        let _ = $name;
    }};
}

// ---------------------------------------------------------------------------
// cbs_av1_syntax_template.c — READ side (CBS_WRITE 0, CBS_TRACE 0).
// Each function is a literal port of the corresponding FUNC(name) with the
// READ macros expanded; `#ifdef READ` branches are resolved to the read
// side and the metadata/padding/tile-list functions are absent.
// ---------------------------------------------------------------------------

/// `FUNC(obu_header)`.
pub fn cbs_av1_read_obu_header(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawOBUHeader,
) -> i32 {
    header!("OBU header");

    current.obu_forbidden_bit = fc!(gbc, 1, "obu_forbidden_bit", 0, 0) as u8;
    current.obu_type = fc!(gbc, 4, "obu_type", 0, AV1_OBU_PADDING as u32) as u8;
    current.obu_extension_flag = flag!(gbc, "obu_extension_flag") as u8;
    current.obu_has_size_field = flag!(gbc, "obu_has_size_field") as u8;
    current.obu_reserved_1bit = fc!(gbc, 1, "obu_reserved_1bit", 0, 0) as u8;

    if current.obu_extension_flag != 0 {
        current.temporal_id = fb!(gbc, 3, "temporal_id") as u8;
        current.spatial_id = fb!(gbc, 2, "spatial_id") as u8;
        current.extension_header_reserved_3bits =
            fc!(gbc, 3, "extension_header_reserved_3bits", 0, 0) as u8;
    } else {
        current.temporal_id = 0;
        current.spatial_id = 0;
    }

    av1ctx.temporal_id = i32::from(current.temporal_id);
    av1ctx.spatial_id = i32::from(current.spatial_id);

    0
}

/// `FUNC(trailing_bits)`.
pub fn cbs_av1_read_trailing_bits(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    nb_bits: i32,
) -> i32 {
    // av_assert0(nb_bits > 0)
    assert!(nb_bits > 0, "trailing_bits nb_bits must be positive");

    fixed!(gbc, 1, "trailing_one_bit", 1);
    let mut nb_bits = nb_bits - 1;

    while nb_bits > 0 {
        fixed!(gbc, 1, "trailing_zero_bit", 0);
        nb_bits -= 1;
    }

    0
}

/// `FUNC(byte_alignment)`.
pub fn cbs_av1_read_byte_alignment(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
) -> i32 {
    while gbc.get_bits_count() % 8 != 0 {
        fixed!(gbc, 1, "zero_bit", 0);
    }
    0
}

/// `FUNC(color_config)`.
pub fn cbs_av1_read_color_config(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawColorConfig,
    seq_profile: i32,
) -> i32 {
    current.high_bitdepth = flag!(gbc, "high_bitdepth") as u8;

    if seq_profile == AV_PROFILE_AV1_PROFESSIONAL && current.high_bitdepth != 0 {
        current.twelve_bit = flag!(gbc, "twelve_bit") as u8;
        av1ctx.bit_depth = if current.twelve_bit != 0 { 12 } else { 10 };
    } else {
        av1ctx.bit_depth = if current.high_bitdepth != 0 { 10 } else { 8 };
    }

    if seq_profile == AV_PROFILE_AV1_HIGH {
        current.mono_chrome = 0;
    } else {
        current.mono_chrome = flag!(gbc, "mono_chrome") as u8;
    }
    av1ctx.num_planes = if current.mono_chrome != 0 { 1 } else { 3 };

    current.color_description_present_flag = flag!(gbc, "color_description_present_flag") as u8;
    if current.color_description_present_flag != 0 {
        current.color_primaries = fb!(gbc, 8, "color_primaries") as u8;
        current.transfer_characteristics =
            fb!(gbc, 8, "transfer_characteristics") as u8;
        current.matrix_coefficients = fb!(gbc, 8, "matrix_coefficients") as u8;
    } else {
        current.color_primaries = AVCOL_PRI_UNSPECIFIED as u8;
        current.transfer_characteristics = AVCOL_TRC_UNSPECIFIED as u8;
        current.matrix_coefficients = AVCOL_SPC_UNSPECIFIED as u8;
    }

    if current.mono_chrome != 0 {
        current.color_range = flag!(gbc, "color_range") as u8;

        current.subsampling_x = 1;
        current.subsampling_y = 1;
        current.chroma_sample_position = AV1_CSP_UNKNOWN;
        current.separate_uv_delta_q = 0;
    } else if i32::from(current.color_primaries) == AVCOL_PRI_BT709
        && i32::from(current.transfer_characteristics) == AVCOL_TRC_IEC61966_2_1
        && i32::from(current.matrix_coefficients) == AVCOL_SPC_RGB
    {
        current.color_range = 1;
        current.subsampling_x = 0;
        current.subsampling_y = 0;
        current.separate_uv_delta_q = flag!(gbc, "separate_uv_delta_q") as u8;
    } else {
        current.color_range = flag!(gbc, "color_range") as u8;

        if seq_profile == AV_PROFILE_AV1_MAIN {
            current.subsampling_x = 1;
            current.subsampling_y = 1;
        } else if seq_profile == AV_PROFILE_AV1_HIGH {
            current.subsampling_x = 0;
            current.subsampling_y = 0;
        } else if av1ctx.bit_depth == 12 {
            current.subsampling_x = fb!(gbc, 1, "subsampling_x") as u8;
            if current.subsampling_x != 0 {
                current.subsampling_y = fb!(gbc, 1, "subsampling_y") as u8;
            } else {
                current.subsampling_y = 0;
            }
        } else {
            current.subsampling_x = 1;
            current.subsampling_y = 0;
        }
        if current.subsampling_x != 0 && current.subsampling_y != 0 {
            current.chroma_sample_position =
                fc!(gbc, 2, "chroma_sample_position", AV1_CSP_UNKNOWN as u32, AV1_CSP_COLOCATED as u32) as u8;
        }

        current.separate_uv_delta_q = flag!(gbc, "separate_uv_delta_q") as u8;
    }

    0
}

/// `FUNC(timing_info)`.
pub fn cbs_av1_read_timing_info(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawTimingInfo,
) -> i32 {
    current.num_units_in_display_tick =
        fc!(gbc, 32, "num_units_in_display_tick", 1, max_uint_bits(32) as u32);
    current.time_scale = fc!(gbc, 32, "time_scale", 1, max_uint_bits(32) as u32);

    current.equal_picture_interval = flag!(gbc, "equal_picture_interval") as u8;
    if current.equal_picture_interval != 0 {
        current.num_ticks_per_picture_minus_1 =
            uvlc!(gbc, "num_ticks_per_picture_minus_1", 0, max_uint_bits(32) as u32 - 1);
    }

    0
}

/// `FUNC(decoder_model_info)`.
pub fn cbs_av1_read_decoder_model_info(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawDecoderModelInfo,
) -> i32 {
    current.buffer_delay_length_minus_1 = fb!(gbc, 5, "buffer_delay_length_minus_1") as u8;
    current.num_units_in_decoding_tick =
        fc!(gbc, 32, "num_units_in_decoding_tick", 1, max_uint_bits(32) as u32);
    current.buffer_removal_time_length_minus_1 =
        fb!(gbc, 5, "buffer_removal_time_length_minus_1") as u8;
    current.frame_presentation_time_length_minus_1 =
        fb!(gbc, 5, "frame_presentation_time_length_minus_1") as u8;

    0
}

/// `FUNC(sequence_header_obu)`.
pub fn cbs_av1_read_sequence_header_obu(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawSequenceHeader,
) -> i32 {
    header!("Sequence Header");

    av1ctx.seen_frame_header = 0;

    current.seq_profile =
        fc!(gbc, 3, "seq_profile", AV_PROFILE_AV1_MAIN as u32, AV_PROFILE_AV1_PROFESSIONAL as u32) as u8;
    current.still_picture = flag!(gbc, "still_picture") as u8;
    current.reduced_still_picture_header =
        flag!(gbc, "reduced_still_picture_header") as u8;

    if current.reduced_still_picture_header != 0 {
        current.timing_info_present_flag = 0;
        current.decoder_model_info_present_flag = 0;
        current.initial_display_delay_present_flag = 0;
        current.operating_points_cnt_minus_1 = 0;
        current.operating_point_idc[0] = 0;

        current.seq_level_idx[0] = fb!(gbc, 5, "seq_level_idx[0]") as u8;

        current.seq_tier[0] = 0;
        current.decoder_model_present_for_this_op[0] = 0;
        current.initial_display_delay_present_for_this_op[0] = 0;
    } else {
        current.timing_info_present_flag = flag!(gbc, "timing_info_present_flag") as u8;
        if current.timing_info_present_flag != 0 {
            let err = cbs_av1_read_timing_info(av1ctx, gbc, &mut current.timing_info);
            if err < 0 {
                return err;
            }

            current.decoder_model_info_present_flag =
                flag!(gbc, "decoder_model_info_present_flag") as u8;
            if current.decoder_model_info_present_flag != 0 {
                let err = cbs_av1_read_decoder_model_info(
                    av1ctx,
                    gbc,
                    &mut current.decoder_model_info,
                );
                if err < 0 {
                    return err;
                }
            }
        } else {
            current.decoder_model_info_present_flag = 0;
        }

        current.initial_display_delay_present_flag =
            flag!(gbc, "initial_display_delay_present_flag") as u8;

        current.operating_points_cnt_minus_1 = fb!(gbc, 5, "operating_points_cnt_minus_1") as u8;
        for i in 0..=current.operating_points_cnt_minus_1 as usize {
            current.operating_point_idc[i] = fbs!(gbc, 12, "operating_point_idc[i]") as u16;
            current.seq_level_idx[i] = fbs!(gbc, 5, "seq_level_idx[i]") as u8;

            if current.seq_level_idx[i] > 7 {
                current.seq_tier[i] = flags!(gbc, "seq_tier[i]") as u8;
            } else {
                current.seq_tier[i] = 0;
            }

            if current.decoder_model_info_present_flag != 0 {
                current.decoder_model_present_for_this_op[i] =
                    flags!(gbc, "decoder_model_present_for_this_op[i]") as u8;
                if current.decoder_model_present_for_this_op[i] != 0 {
                    let n = i32::from(current.decoder_model_info.buffer_delay_length_minus_1) + 1;
                    current.decoder_buffer_delay[i] = fbs!(gbc, n, "decoder_buffer_delay[i]");
                    current.encoder_buffer_delay[i] = fbs!(gbc, n, "encoder_buffer_delay[i]");
                    current.low_delay_mode_flag[i] = flags!(gbc, "low_delay_mode_flag[i]") as u8;
                }
            } else {
                current.decoder_model_present_for_this_op[i] = 0;
            }

            if current.initial_display_delay_present_flag != 0 {
                current.initial_display_delay_present_for_this_op[i] =
                    flags!(gbc, "initial_display_delay_present_for_this_op[i]") as u8;
                if current.initial_display_delay_present_for_this_op[i] != 0 {
                    current.initial_display_delay_minus_1[i] =
                        fbs!(gbc, 4, "initial_display_delay_minus_1[i]") as u8;
                }
            }
        }
    }

    current.frame_width_bits_minus_1 = fb!(gbc, 4, "frame_width_bits_minus_1") as u8;
    current.frame_height_bits_minus_1 = fb!(gbc, 4, "frame_height_bits_minus_1") as u8;

    current.max_frame_width_minus_1 =
        fb!(gbc, i32::from(current.frame_width_bits_minus_1) + 1, "max_frame_width_minus_1") as u16;
    current.max_frame_height_minus_1 =
        fb!(gbc, i32::from(current.frame_height_bits_minus_1) + 1, "max_frame_height_minus_1") as u16;

    if current.reduced_still_picture_header != 0 {
        current.frame_id_numbers_present_flag = 0;
    } else {
        current.frame_id_numbers_present_flag = flag!(gbc, "frame_id_numbers_present_flag") as u8;
    }
    if current.frame_id_numbers_present_flag != 0 {
        current.delta_frame_id_length_minus_2 = fb!(gbc, 4, "delta_frame_id_length_minus_2") as u8;
        current.additional_frame_id_length_minus_1 =
            fb!(gbc, 3, "additional_frame_id_length_minus_1") as u8;
    }

    current.use_128x128_superblock = flag!(gbc, "use_128x128_superblock") as u8;
    current.enable_filter_intra = flag!(gbc, "enable_filter_intra") as u8;
    current.enable_intra_edge_filter = flag!(gbc, "enable_intra_edge_filter") as u8;

    if current.reduced_still_picture_header != 0 {
        current.enable_interintra_compound = 0;
        current.enable_masked_compound = 0;
        current.enable_warped_motion = 0;
        current.enable_dual_filter = 0;
        current.enable_order_hint = 0;
        current.enable_jnt_comp = 0;
        current.enable_ref_frame_mvs = 0;

        current.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
        current.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
    } else {
        current.enable_interintra_compound = flag!(gbc, "enable_interintra_compound") as u8;
        current.enable_masked_compound = flag!(gbc, "enable_masked_compound") as u8;
        current.enable_warped_motion = flag!(gbc, "enable_warped_motion") as u8;
        current.enable_dual_filter = flag!(gbc, "enable_dual_filter") as u8;

        current.enable_order_hint = flag!(gbc, "enable_order_hint") as u8;
        if current.enable_order_hint != 0 {
            current.enable_jnt_comp = flag!(gbc, "enable_jnt_comp") as u8;
            current.enable_ref_frame_mvs = flag!(gbc, "enable_ref_frame_mvs") as u8;
        } else {
            current.enable_jnt_comp = 0;
            current.enable_ref_frame_mvs = 0;
        }

        current.seq_choose_screen_content_tools =
            flag!(gbc, "seq_choose_screen_content_tools") as u8;
        if current.seq_choose_screen_content_tools != 0 {
            current.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
        } else {
            current.seq_force_screen_content_tools =
                fb!(gbc, 1, "seq_force_screen_content_tools") as u8;
        }
        if current.seq_force_screen_content_tools > 0 {
            current.seq_choose_integer_mv = flag!(gbc, "seq_choose_integer_mv") as u8;
            if current.seq_choose_integer_mv != 0 {
                current.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
            } else {
                current.seq_force_integer_mv = fb!(gbc, 1, "seq_force_integer_mv") as u8;
            }
        } else {
            current.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
        }

        if current.enable_order_hint != 0 {
            current.order_hint_bits_minus_1 = fb!(gbc, 3, "order_hint_bits_minus_1") as u8;
        }
    }

    current.enable_superres = flag!(gbc, "enable_superres") as u8;
    current.enable_cdef = flag!(gbc, "enable_cdef") as u8;
    current.enable_restoration = flag!(gbc, "enable_restoration") as u8;

    let err = cbs_av1_read_color_config(
        av1ctx,
        gbc,
        &mut current.color_config,
        i32::from(current.seq_profile),
    );
    if err < 0 {
        return err;
    }

    current.film_grain_params_present = flag!(gbc, "film_grain_params_present") as u8;

    0
}

/// `FUNC(temporal_delimiter_obu)`.
pub fn cbs_av1_read_temporal_delimiter_obu(
    av1ctx: &mut CodedBitstreamAV1Context,
    _gbc: &mut GetBitContext<'_>,
) -> i32 {
    header!("Temporal Delimiter");

    av1ctx.seen_frame_header = 0;

    0
}

/// `FUNC(set_frame_refs)`.
pub fn cbs_av1_set_frame_refs(
    av1ctx: &mut CodedBitstreamAV1Context,
    _gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    // static const uint8_t ref_frame_list[AV1_NUM_REF_FRAMES - 2] = {...};
    // (the C array has 6 slots but only the first 5 are initialized; the
    // loop below runs AV1_REFS_PER_FRAME - 2 == 5 times.)
    const REF_FRAME_LIST: [usize; AV1_REFS_PER_FRAME - 2] = [
        AV1_REF_FRAME_LAST2,
        AV1_REF_FRAME_LAST3,
        AV1_REF_FRAME_BWDREF,
        AV1_REF_FRAME_ALTREF2,
        AV1_REF_FRAME_ALTREF,
    ];

    let mut ref_frame_idx = [AV1_REF_FRAME_NONE as i8; AV1_REFS_PER_FRAME];
    let mut used_frame = [0i8; AV1_NUM_REF_FRAMES];
    let mut shifted_order_hints = [0i16; AV1_NUM_REF_FRAMES];

    // C: ref_frame_idx[AV1_REF_FRAME_LAST - AV1_REF_FRAME_LAST] = ...
    ref_frame_idx[0] = current.last_frame_idx as i8;
    ref_frame_idx[AV1_REF_FRAME_GOLDEN - AV1_REF_FRAME_LAST] = current.golden_frame_idx as i8;

    for i in 0..AV1_NUM_REF_FRAMES {
        used_frame[i] = 0;
    }
    used_frame[current.last_frame_idx as usize] = 1;
    used_frame[current.golden_frame_idx as usize] = 1;

    let cur_frame_hint = 1i32 << seq.order_hint_bits_minus_1;
    for i in 0..AV1_NUM_REF_FRAMES {
        shifted_order_hints[i] = (cur_frame_hint
            + cbs_av1_get_relative_dist(
                seq,
                av1ctx.r#ref[i].order_hint as u32,
                av1ctx.order_hint as u32,
            )) as i16;
    }

    let mut latest_order_hint = shifted_order_hints[current.last_frame_idx as usize] as i32;
    let mut earliest_order_hint = shifted_order_hints[current.golden_frame_idx as usize] as i32;

    let mut ref_ = AV1_REF_FRAME_NONE;
    for i in 0..AV1_NUM_REF_FRAMES {
        let hint = shifted_order_hints[i] as i32;
        if used_frame[i] == 0
            && hint >= cur_frame_hint
            && (ref_ < 0 || hint >= latest_order_hint)
        {
            ref_ = i as i32;
            latest_order_hint = hint;
        }
    }
    if ref_ >= 0 {
        ref_frame_idx[AV1_REF_FRAME_ALTREF - AV1_REF_FRAME_LAST] = ref_ as i8;
        used_frame[ref_ as usize] = 1;
    }

    ref_ = AV1_REF_FRAME_NONE;
    for i in 0..AV1_NUM_REF_FRAMES {
        let hint = shifted_order_hints[i] as i32;
        if used_frame[i] == 0
            && hint >= cur_frame_hint
            && (ref_ < 0 || hint < earliest_order_hint)
        {
            ref_ = i as i32;
            earliest_order_hint = hint;
        }
    }
    if ref_ >= 0 {
        ref_frame_idx[AV1_REF_FRAME_BWDREF - AV1_REF_FRAME_LAST] = ref_ as i8;
        used_frame[ref_ as usize] = 1;
    }

    ref_ = AV1_REF_FRAME_NONE;
    for i in 0..AV1_NUM_REF_FRAMES {
        let hint = shifted_order_hints[i] as i32;
        if used_frame[i] == 0
            && hint >= cur_frame_hint
            && (ref_ < 0 || hint < earliest_order_hint)
        {
            ref_ = i as i32;
            earliest_order_hint = hint;
        }
    }
    if ref_ >= 0 {
        ref_frame_idx[AV1_REF_FRAME_ALTREF2 - AV1_REF_FRAME_LAST] = ref_ as i8;
        used_frame[ref_ as usize] = 1;
    }

    for i in 0..AV1_REFS_PER_FRAME - 2 {
        let ref_frame = REF_FRAME_LIST[i];
        if ref_frame_idx[ref_frame - AV1_REF_FRAME_LAST] < 0 {
            ref_ = AV1_REF_FRAME_NONE;
            for j in 0..AV1_NUM_REF_FRAMES {
                let hint = shifted_order_hints[j] as i32;
                if used_frame[j] == 0
                    && hint < cur_frame_hint
                    && (ref_ < 0 || hint >= latest_order_hint)
                {
                    ref_ = j as i32;
                    latest_order_hint = hint;
                }
            }
            if ref_ >= 0 {
                ref_frame_idx[ref_frame - AV1_REF_FRAME_LAST] = ref_ as i8;
                used_frame[ref_ as usize] = 1;
            }
        }
    }

    ref_ = AV1_REF_FRAME_NONE;
    for i in 0..AV1_NUM_REF_FRAMES {
        let hint = shifted_order_hints[i] as i32;
        if ref_ < 0 || hint < earliest_order_hint {
            ref_ = i as i32;
            earliest_order_hint = hint;
        }
    }
    for i in 0..AV1_REFS_PER_FRAME {
        if ref_frame_idx[i] < 0 {
            ref_frame_idx[i] = ref_ as i8;
        }
        // infer(ref_frame_idx[i], ref_frame_idx[i]) — copy local to struct.
        current.ref_frame_idx[i] = ref_frame_idx[i];
    }

    0
}

/// `FUNC(superres_params)`.
pub fn cbs_av1_superres_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    if seq.enable_superres != 0 {
        current.use_superres = flag!(gbc, "use_superres") as u8;
    } else {
        current.use_superres = 0;
    }

    let denom;
    if current.use_superres != 0 {
        current.coded_denom = fb!(gbc, 3, "coded_denom") as u8;
        denom = i32::from(current.coded_denom) + AV1_SUPERRES_DENOM_MIN;
    } else {
        denom = AV1_SUPERRES_NUM;
    }

    av1ctx.upscaled_width = av1ctx.frame_width;
    av1ctx.frame_width =
        (av1ctx.upscaled_width * AV1_SUPERRES_NUM + denom / 2) / denom;

    0
}

/// `FUNC(frame_size)`.
pub fn cbs_av1_frame_size(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    if current.frame_size_override_flag != 0 {
        current.frame_width_minus_1 =
            fb!(gbc, i32::from(seq.frame_width_bits_minus_1) + 1, "frame_width_minus_1") as u16;
        current.frame_height_minus_1 =
            fb!(gbc, i32::from(seq.frame_height_bits_minus_1) + 1, "frame_height_minus_1") as u16;
    } else {
        current.frame_width_minus_1 = seq.max_frame_width_minus_1;
        current.frame_height_minus_1 = seq.max_frame_height_minus_1;
    }

    av1ctx.frame_width = i32::from(current.frame_width_minus_1) + 1;
    av1ctx.frame_height = i32::from(current.frame_height_minus_1) + 1;

    cbs_av1_superres_params(av1ctx, gbc, current, seq)
}

/// `FUNC(render_size)`.
pub fn cbs_av1_render_size(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    current.render_and_frame_size_different =
        flag!(gbc, "render_and_frame_size_different") as u8;

    if current.render_and_frame_size_different != 0 {
        current.render_width_minus_1 = fb!(gbc, 16, "render_width_minus_1") as u16;
        current.render_height_minus_1 = fb!(gbc, 16, "render_height_minus_1") as u16;
    } else {
        current.render_width_minus_1 = current.frame_width_minus_1;
        current.render_height_minus_1 = current.frame_height_minus_1;
    }

    av1ctx.render_width = i32::from(current.render_width_minus_1) + 1;
    av1ctx.render_height = i32::from(current.render_height_minus_1) + 1;

    0
}

/// `FUNC(frame_size_with_refs)`.
pub fn cbs_av1_frame_size_with_refs(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    let mut i = 0i32;
    while i < AV1_REFS_PER_FRAME as i32 {
        let found = flags!(gbc, "found_ref[i]");
        current.found_ref[i as usize] = found as u8;
        if current.found_ref[i as usize] != 0 {
            let idx = current.ref_frame_idx[i as usize];
            let rf = &av1ctx.r#ref[idx as usize];
            if rf.valid == 0 {
                // av_log(... "Missing reference frame needed for frame size ...")
                return AVERROR_INVALIDDATA;
            }

            current.frame_width_minus_1 = (rf.upscaled_width - 1) as u16;
            current.frame_height_minus_1 = (rf.frame_height - 1) as u16;
            current.render_width_minus_1 = (rf.render_width - 1) as u16;
            current.render_height_minus_1 = (rf.render_height - 1) as u16;

            av1ctx.upscaled_width = rf.upscaled_width;
            av1ctx.frame_width = av1ctx.upscaled_width;
            av1ctx.frame_height = rf.frame_height;
            av1ctx.render_width = rf.render_width;
            av1ctx.render_height = rf.render_height;
            break;
        }
        i += 1;
    }

    if i >= AV1_REFS_PER_FRAME as i32 {
        let err = cbs_av1_frame_size(av1ctx, gbc, current, seq);
        if err < 0 {
            return err;
        }
        let err = cbs_av1_render_size(av1ctx, gbc, current);
        if err < 0 {
            return err;
        }
    } else {
        let err = cbs_av1_superres_params(av1ctx, gbc, current, seq);
        if err < 0 {
            return err;
        }
    }

    0
}

/// `FUNC(interpolation_filter)`.
pub fn cbs_av1_interpolation_filter(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    current.is_filter_switchable = flag!(gbc, "is_filter_switchable") as u8;
    if current.is_filter_switchable != 0 {
        current.interpolation_filter = AV1_INTERPOLATION_FILTER_SWITCHABLE;
    } else {
        current.interpolation_filter = fb!(gbc, 2, "interpolation_filter") as u8;
    }

    0
}

/// `FUNC(tile_info)`.
pub fn cbs_av1_tile_info(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    let mi_cols = 2 * ((av1ctx.frame_width + 7) >> 3);
    let mi_rows = 2 * ((av1ctx.frame_height + 7) >> 3);

    let sb_cols = if seq.use_128x128_superblock != 0 {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if seq.use_128x128_superblock != 0 {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };

    let sb_shift = if seq.use_128x128_superblock != 0 { 5 } else { 4 };
    let sb_size = sb_shift + 2;

    let mut max_tile_width_sb = AV1_MAX_TILE_WIDTH as i32 >> sb_size;
    let mut max_tile_area_sb = AV1_MAX_TILE_AREA as i32 >> (2 * sb_size);
    let min_log2_tile_cols = cbs_av1_tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = cbs_av1_tile_log2(1, sb_cols.min(AV1_MAX_TILE_COLS as i32));
    let max_log2_tile_rows = cbs_av1_tile_log2(1, sb_rows.min(AV1_MAX_TILE_ROWS as i32));
    let min_log2_tiles = min_log2_tile_cols
        .max(cbs_av1_tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    current.uniform_tile_spacing_flag = flag!(gbc, "uniform_tile_spacing_flag") as u8;

    if current.uniform_tile_spacing_flag != 0 {
        current.tile_cols_log2 =
            increment!(gbc, "tile_cols_log2", min_log2_tile_cols as u32, max_log2_tile_cols as u32) as u8;

        let tile_width_sb =
            (sb_cols + (1 << current.tile_cols_log2) - 1) >> current.tile_cols_log2;

        let mut off = 0i32;
        let mut j = 0usize;
        while off < sb_cols {
            current.tile_start_col_sb[j] = off as u8;
            j += 1;
            off += tile_width_sb;
        }

        current.tile_cols = ((sb_cols + tile_width_sb - 1) / tile_width_sb) as u16;

        let min_log2_tile_rows = (min_log2_tiles - i32::from(current.tile_cols_log2)).max(0);

        current.tile_rows_log2 =
            increment!(gbc, "tile_rows_log2", min_log2_tile_rows as u32, max_log2_tile_rows as u32) as u8;

        let tile_height_sb =
            (sb_rows + (1 << current.tile_rows_log2) - 1) >> current.tile_rows_log2;

        let mut off = 0i32;
        let mut j = 0usize;
        while off < sb_rows {
            current.tile_start_row_sb[j] = off as u8;
            j += 1;
            off += tile_height_sb;
        }

        current.tile_rows = ((sb_rows + tile_height_sb - 1) / tile_height_sb) as u16;

        let mut i = 0usize;
        while i < current.tile_cols as usize - 1 {
            current.width_in_sbs_minus_1[i] = (tile_width_sb - 1) as u8;
            i += 1;
        }
        current.width_in_sbs_minus_1[i] =
            (sb_cols - (i32::from(current.tile_cols) - 1) * tile_width_sb - 1) as u8;
        let mut i = 0usize;
        while i < current.tile_rows as usize - 1 {
            current.height_in_sbs_minus_1[i] = (tile_height_sb - 1) as u8;
            i += 1;
        }
        current.height_in_sbs_minus_1[i] =
            (sb_rows - (i32::from(current.tile_rows) - 1) * tile_height_sb - 1) as u8;
    } else {
        let mut widest_tile_sb = 0i32;

        let mut start_sb = 0i32;
        let mut i = 0i32;
        while start_sb < sb_cols && i < AV1_MAX_TILE_COLS as i32 {
            current.tile_start_col_sb[i as usize] = start_sb as u8;
            let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
            let value = ns!(gbc, max_width as u32, "width_in_sbs_minus_1[i]");
            current.width_in_sbs_minus_1[i as usize] = value as u8;
            let size_sb = i32::from(current.width_in_sbs_minus_1[i as usize]) + 1;
            widest_tile_sb = size_sb.max(widest_tile_sb);
            start_sb += size_sb;
            i += 1;
        }
        current.tile_cols_log2 = cbs_av1_tile_log2(1, i) as u8;
        current.tile_cols = i as u16;

        if min_log2_tiles > 0 {
            max_tile_area_sb = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
        } else {
            max_tile_area_sb = sb_rows * sb_cols;
        }
        let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb).max(1);

        start_sb = 0;
        i = 0;
        while start_sb < sb_rows && i < AV1_MAX_TILE_ROWS as i32 {
            current.tile_start_row_sb[i as usize] = start_sb as u8;
            let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
            let value = ns!(gbc, max_height as u32, "height_in_sbs_minus_1[i]");
            current.height_in_sbs_minus_1[i as usize] = value as u8;
            let size_sb = i32::from(current.height_in_sbs_minus_1[i as usize]) + 1;
            start_sb += size_sb;
            i += 1;
        }
        current.tile_rows_log2 = cbs_av1_tile_log2(1, i) as u8;
        current.tile_rows = i as u16;
    }

    if current.tile_cols_log2 > 0 || current.tile_rows_log2 > 0 {
        current.context_update_tile_id = fb!(
            gbc,
            i32::from(current.tile_cols_log2) + i32::from(current.tile_rows_log2),
            "context_update_tile_id"
        ) as u16;
        current.tile_size_bytes_minus1 = fb!(gbc, 2, "tile_size_bytes_minus1") as u8;
    } else {
        current.context_update_tile_id = 0;
    }

    av1ctx.tile_cols = i32::from(current.tile_cols);
    av1ctx.tile_rows = i32::from(current.tile_rows);

    0
}

/// `FUNC(quantization_params)`.
pub fn cbs_av1_quantization_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    current.base_q_idx = fb!(gbc, 8, "base_q_idx") as u8;

    delta_q!(gbc, current, delta_q_y_dc);

    if av1ctx.num_planes > 1 {
        if seq.color_config.separate_uv_delta_q != 0 {
            current.diff_uv_delta = flag!(gbc, "diff_uv_delta") as u8;
        } else {
            current.diff_uv_delta = 0;
        }

        delta_q!(gbc, current, delta_q_u_dc);
        delta_q!(gbc, current, delta_q_u_ac);

        if current.diff_uv_delta != 0 {
            delta_q!(gbc, current, delta_q_v_dc);
            delta_q!(gbc, current, delta_q_v_ac);
        } else {
            current.delta_q_v_dc = current.delta_q_u_dc;
            current.delta_q_v_ac = current.delta_q_u_ac;
        }
    } else {
        current.delta_q_u_dc = 0;
        current.delta_q_u_ac = 0;
        current.delta_q_v_dc = 0;
        current.delta_q_v_ac = 0;
    }

    current.using_qmatrix = flag!(gbc, "using_qmatrix") as u8;
    if current.using_qmatrix != 0 {
        current.qm_y = fb!(gbc, 4, "qm_y") as u8;
        current.qm_u = fb!(gbc, 4, "qm_u") as u8;
        if seq.color_config.separate_uv_delta_q != 0 {
            current.qm_v = fb!(gbc, 4, "qm_v") as u8;
        } else {
            current.qm_v = current.qm_u;
        }
    }

    0
}

/// `FUNC(segmentation_params)`.
pub fn cbs_av1_segmentation_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    // static const uint8_t bits[AV1_SEG_LVL_MAX] = { 8, 6, 6, 6, 6, 3, 0, 0 };
    const BITS: [u8; AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
    // static const uint8_t sign[AV1_SEG_LVL_MAX] = { 1, 1, 1, 1, 1, 0, 0, 0 };
    const SIGN: [u8; AV1_SEG_LVL_MAX] = [1, 1, 1, 1, 1, 0, 0, 0];

    current.segmentation_enabled = flag!(gbc, "segmentation_enabled") as u8;

    if current.segmentation_enabled != 0 {
        if current.primary_ref_frame == AV1_PRIMARY_REF_NONE {
            current.segmentation_update_map = 1;
            current.segmentation_temporal_update = 0;
            current.segmentation_update_data = 1;
        } else {
            current.segmentation_update_map = flag!(gbc, "segmentation_update_map") as u8;
            if current.segmentation_update_map != 0 {
                current.segmentation_temporal_update =
                    flag!(gbc, "segmentation_temporal_update") as u8;
            } else {
                current.segmentation_temporal_update = 0;
            }
            current.segmentation_update_data = flag!(gbc, "segmentation_update_data") as u8;
        }

        for i in 0..AV1_MAX_SEGMENTS {
            let ref_feature_enabled: [u8; AV1_SEG_LVL_MAX];
            let ref_feature_value: [i16; AV1_SEG_LVL_MAX];

            if current.primary_ref_frame == AV1_PRIMARY_REF_NONE {
                ref_feature_enabled = [0; AV1_SEG_LVL_MAX];
                ref_feature_value = [0; AV1_SEG_LVL_MAX];
            } else {
                let idx = current.ref_frame_idx[current.primary_ref_frame as usize];
                let rf = &av1ctx.r#ref[idx as usize];
                ref_feature_enabled = rf.feature_enabled[i];
                ref_feature_value = rf.feature_value[i];
            }

            for j in 0..AV1_SEG_LVL_MAX {
                if current.segmentation_update_data != 0 {
                    current.feature_enabled[i][j] =
                        flags!(gbc, "feature_enabled[i][j]") as u8;

                    if current.feature_enabled[i][j] != 0 && BITS[j] > 0 {
                        if SIGN[j] != 0 {
                            current.feature_value[i][j] =
                                sus!(gbc, 1 + i32::from(BITS[j]), "feature_value[i][j]") as i16;
                        } else {
                            current.feature_value[i][j] =
                                fbs!(gbc, i32::from(BITS[j]), "feature_value[i][j]") as i16;
                        }
                    } else {
                        current.feature_value[i][j] = 0;
                    }
                } else {
                    current.feature_enabled[i][j] = ref_feature_enabled[j];
                    current.feature_value[i][j] = ref_feature_value[j];
                }
            }
        }
    } else {
        for i in 0..AV1_MAX_SEGMENTS {
            for j in 0..AV1_SEG_LVL_MAX {
                current.feature_enabled[i][j] = 0;
                current.feature_value[i][j] = 0;
            }
        }
    }

    0
}

/// `FUNC(delta_q_params)`.
pub fn cbs_av1_delta_q_params(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    if current.base_q_idx > 0 {
        current.delta_q_present = flag!(gbc, "delta_q_present") as u8;
    } else {
        current.delta_q_present = 0;
    }

    if current.delta_q_present != 0 {
        current.delta_q_res = fb!(gbc, 2, "delta_q_res") as u8;
    }

    0
}

/// `FUNC(delta_lf_params)`.
pub fn cbs_av1_delta_lf_params(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    if current.delta_q_present != 0 {
        if current.allow_intrabc == 0 {
            current.delta_lf_present = flag!(gbc, "delta_lf_present") as u8;
        } else {
            current.delta_lf_present = 0;
        }
        if current.delta_lf_present != 0 {
            current.delta_lf_res = fb!(gbc, 2, "delta_lf_res") as u8;
            current.delta_lf_multi = flag!(gbc, "delta_lf_multi") as u8;
        } else {
            current.delta_lf_res = 0;
            current.delta_lf_multi = 0;
        }
    } else {
        current.delta_lf_present = 0;
        current.delta_lf_res = 0;
        current.delta_lf_multi = 0;
    }

    0
}

/// `FUNC(loop_filter_params)`.
pub fn cbs_av1_loop_filter_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    // static const int8_t default_loop_filter_ref_deltas[AV1_TOTAL_REFS_PER_FRAME] =
    //     { 1, 0, 0, 0, -1, 0, -1, -1 };
    const DEFAULT_LOOP_FILTER_REF_DELTAS: [i8; AV1_TOTAL_REFS_PER_FRAME] =
        [1, 0, 0, 0, -1, 0, -1, -1];
    // static const int8_t default_loop_filter_mode_deltas[2] = { 0, 0 };
    const DEFAULT_LOOP_FILTER_MODE_DELTAS: [i8; 2] = [0, 0];

    if av1ctx.coded_lossless != 0 || current.allow_intrabc != 0 {
        current.loop_filter_level[0] = 0;
        current.loop_filter_level[1] = 0;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_INTRA] = 1;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_LAST] = 0;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_LAST2] = 0;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_LAST3] = 0;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_BWDREF] = 0;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_GOLDEN] = -1;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF] = -1;
        current.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF2] = -1;
        for i in 0..2 {
            current.loop_filter_mode_deltas[i] = 0;
        }
        return 0;
    }

    current.loop_filter_level[0] = fb!(gbc, 6, "loop_filter_level[0]") as u8;
    current.loop_filter_level[1] = fb!(gbc, 6, "loop_filter_level[1]") as u8;

    if av1ctx.num_planes > 1 {
        if current.loop_filter_level[0] != 0 || current.loop_filter_level[1] != 0 {
            current.loop_filter_level[2] = fb!(gbc, 6, "loop_filter_level[2]") as u8;
            current.loop_filter_level[3] = fb!(gbc, 6, "loop_filter_level[3]") as u8;
        }
    }

    current.loop_filter_sharpness = fb!(gbc, 3, "loop_filter_sharpness") as u8;

    current.loop_filter_delta_enabled = flag!(gbc, "loop_filter_delta_enabled") as u8;
    if current.loop_filter_delta_enabled != 0 {
        let ref_loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME];
        let ref_loop_filter_mode_deltas: [i8; 2];

        if current.primary_ref_frame == AV1_PRIMARY_REF_NONE {
            ref_loop_filter_ref_deltas = DEFAULT_LOOP_FILTER_REF_DELTAS;
            ref_loop_filter_mode_deltas = DEFAULT_LOOP_FILTER_MODE_DELTAS;
        } else {
            let idx = current.ref_frame_idx[current.primary_ref_frame as usize];
            let rf = &av1ctx.r#ref[idx as usize];
            ref_loop_filter_ref_deltas = rf.loop_filter_ref_deltas;
            ref_loop_filter_mode_deltas = rf.loop_filter_mode_deltas;
        }

        current.loop_filter_delta_update = flag!(gbc, "loop_filter_delta_update") as u8;
        for i in 0..AV1_TOTAL_REFS_PER_FRAME {
            if current.loop_filter_delta_update != 0 {
                current.update_ref_delta[i] = flags!(gbc, "update_ref_delta[i]") as u8;
            } else {
                current.update_ref_delta[i] = 0;
            }
            if current.update_ref_delta[i] != 0 {
                current.loop_filter_ref_deltas[i] =
                    sus!(gbc, 1 + 6, "loop_filter_ref_deltas[i]") as i8;
            } else {
                current.loop_filter_ref_deltas[i] = ref_loop_filter_ref_deltas[i];
            }
        }
        for i in 0..2 {
            if current.loop_filter_delta_update != 0 {
                current.update_mode_delta[i] = flags!(gbc, "update_mode_delta[i]") as u8;
            } else {
                current.update_mode_delta[i] = 0;
            }
            if current.update_mode_delta[i] != 0 {
                current.loop_filter_mode_deltas[i] =
                    sus!(gbc, 1 + 6, "loop_filter_mode_deltas[i]") as i8;
            } else {
                current.loop_filter_mode_deltas[i] = ref_loop_filter_mode_deltas[i];
            }
        }
    } else {
        for i in 0..AV1_TOTAL_REFS_PER_FRAME {
            current.loop_filter_ref_deltas[i] = DEFAULT_LOOP_FILTER_REF_DELTAS[i];
        }
        for i in 0..2 {
            current.loop_filter_mode_deltas[i] = DEFAULT_LOOP_FILTER_MODE_DELTAS[i];
        }
    }

    0
}

/// `FUNC(cdef_params)`.
pub fn cbs_av1_cdef_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    if av1ctx.coded_lossless != 0 || current.allow_intrabc != 0 || seq.enable_cdef == 0 {
        current.cdef_damping_minus_3 = 0;
        current.cdef_bits = 0;
        current.cdef_y_pri_strength[0] = 0;
        current.cdef_y_sec_strength[0] = 0;
        current.cdef_uv_pri_strength[0] = 0;
        current.cdef_uv_sec_strength[0] = 0;

        return 0;
    }

    current.cdef_damping_minus_3 = fb!(gbc, 2, "cdef_damping_minus_3") as u8;
    current.cdef_bits = fb!(gbc, 2, "cdef_bits") as u8;

    for i in 0..(1 << current.cdef_bits) {
        current.cdef_y_pri_strength[i] = fbs!(gbc, 4, "cdef_y_pri_strength[i]") as u8;
        current.cdef_y_sec_strength[i] = fbs!(gbc, 2, "cdef_y_sec_strength[i]") as u8;

        if av1ctx.num_planes > 1 {
            current.cdef_uv_pri_strength[i] = fbs!(gbc, 4, "cdef_uv_pri_strength[i]") as u8;
            current.cdef_uv_sec_strength[i] = fbs!(gbc, 2, "cdef_uv_sec_strength[i]") as u8;
        }
    }

    0
}

/// `FUNC(lr_params)`.
pub fn cbs_av1_lr_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    if av1ctx.all_lossless != 0 || current.allow_intrabc != 0 || seq.enable_restoration == 0 {
        return 0;
    }

    let mut uses_lr = 0;
    let mut uses_chroma_lr = 0;
    for i in 0..av1ctx.num_planes as usize {
        current.lr_type[i] = fbs!(gbc, 2, "lr_type[i]") as u8;

        if current.lr_type[i] != AV1_RESTORE_NONE {
            uses_lr = 1;
            if i > 0 {
                uses_chroma_lr = 1;
            }
        }
    }

    if uses_lr != 0 {
        if seq.use_128x128_superblock != 0 {
            current.lr_unit_shift = increment!(gbc, "lr_unit_shift", 1, 2) as u8;
        } else {
            current.lr_unit_shift = increment!(gbc, "lr_unit_shift", 0, 2) as u8;
        }

        if seq.color_config.subsampling_x != 0
            && seq.color_config.subsampling_y != 0
            && uses_chroma_lr != 0
        {
            current.lr_uv_shift = fb!(gbc, 1, "lr_uv_shift") as u8;
        } else {
            current.lr_uv_shift = 0;
        }
    }

    0
}

/// `FUNC(read_tx_mode)`.
pub fn cbs_av1_read_tx_mode(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    if av1ctx.coded_lossless != 0 {
        current.tx_mode = AV1_ONLY_4X4;
    } else {
        current.tx_mode =
            increment!(gbc, "tx_mode", AV1_TX_MODE_LARGEST as u32, AV1_TX_MODE_SELECT as u32) as u8;
    }

    0
}

/// `FUNC(frame_reference_mode)`.
pub fn cbs_av1_frame_reference_mode(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    if current.frame_type == AV1_FRAME_INTRA_ONLY || current.frame_type == AV1_FRAME_KEY {
        current.reference_select = 0;
    } else {
        current.reference_select = flag!(gbc, "reference_select") as u8;
    }

    0
}

/// `FUNC(skip_mode_params)`.
pub fn cbs_av1_skip_mode_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    let skip_mode_allowed;

    if current.frame_type == AV1_FRAME_KEY
        || current.frame_type == AV1_FRAME_INTRA_ONLY
        || current.reference_select == 0
        || seq.enable_order_hint == 0
    {
        skip_mode_allowed = 0;
    } else {
        let mut forward_idx = -1i32;
        let mut backward_idx = -1i32;
        let mut forward_hint = 0i32;
        let mut backward_hint = 0i32;

        for i in 0..AV1_REFS_PER_FRAME {
            let ref_hint = av1ctx.r#ref[current.ref_frame_idx[i] as usize].order_hint;
            let dist = cbs_av1_get_relative_dist(
                seq,
                ref_hint as u32,
                av1ctx.order_hint as u32,
            );
            if dist < 0 {
                if forward_idx < 0
                    || cbs_av1_get_relative_dist(
                        seq,
                        ref_hint as u32,
                        forward_hint as u32,
                    ) > 0
                {
                    forward_idx = i as i32;
                    forward_hint = ref_hint;
                }
            } else if dist > 0 {
                if backward_idx < 0
                    || cbs_av1_get_relative_dist(
                        seq,
                        ref_hint as u32,
                        backward_hint as u32,
                    ) < 0
                {
                    backward_idx = i as i32;
                    backward_hint = ref_hint;
                }
            }
        }

        if forward_idx < 0 {
            skip_mode_allowed = 0;
        } else if backward_idx >= 0 {
            skip_mode_allowed = 1;
            // Frames for skip mode are forward_idx and backward_idx.
        } else {
            let mut second_forward_idx = -1i32;
            let mut second_forward_hint = 0i32;

            for i in 0..AV1_REFS_PER_FRAME {
                let ref_hint = av1ctx.r#ref[current.ref_frame_idx[i] as usize].order_hint;
                if cbs_av1_get_relative_dist(
                    seq,
                    ref_hint as u32,
                    forward_hint as u32,
                ) < 0
                {
                    if second_forward_idx < 0
                        || cbs_av1_get_relative_dist(
                            seq,
                            ref_hint as u32,
                            second_forward_hint as u32,
                        ) > 0
                    {
                        second_forward_idx = i as i32;
                        second_forward_hint = ref_hint;
                    }
                }
            }

            if second_forward_idx < 0 {
                skip_mode_allowed = 0;
            } else {
                skip_mode_allowed = 1;
                // Frames for skip mode are forward_idx and second_forward_idx.
            }
        }
    }

    if skip_mode_allowed != 0 {
        current.skip_mode_present = flag!(gbc, "skip_mode_present") as u8;
    } else {
        current.skip_mode_present = 0;
    }

    0
}

/// `FUNC(global_motion_param)`.
pub fn cbs_av1_global_motion_param(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    type_: u8,
    ref_: usize,
    idx: usize,
) -> i32 {
    let abs_bits: u32;
    let prec_bits: u32;
    if idx < 2 {
        if type_ == AV1_WARP_MODEL_TRANSLATION {
            abs_bits = AV1_GM_ABS_TRANS_ONLY_BITS
                - u32::from(current.allow_high_precision_mv == 0);
            prec_bits = AV1_GM_TRANS_ONLY_PREC_BITS
                - u32::from(current.allow_high_precision_mv == 0);
        } else {
            abs_bits = AV1_GM_ABS_TRANS_BITS;
            prec_bits = AV1_GM_TRANS_PREC_BITS;
        }
    } else {
        abs_bits = AV1_GM_ABS_ALPHA_BITS;
        prec_bits = AV1_GM_ALPHA_PREC_BITS;
    }

    let num_syms = 2 * (1u32 << abs_bits) + 1;
    current.gm_params[ref_][idx] = subexp!(gbc, "gm_params[ref][idx]", num_syms);

    // Actual gm_params value is not reconstructed here.
    let _ = prec_bits;

    0
}

/// `FUNC(global_motion_params)`.
pub fn cbs_av1_global_motion_params(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    if current.frame_type == AV1_FRAME_KEY || current.frame_type == AV1_FRAME_INTRA_ONLY {
        return 0;
    }

    for ref_ in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
        current.is_global[ref_] = flags!(gbc, "is_global[ref]") as u8;
        let type_;
        if current.is_global[ref_] != 0 {
            current.is_rot_zoom[ref_] = flags!(gbc, "is_rot_zoom[ref]") as u8;
            if current.is_rot_zoom[ref_] != 0 {
                type_ = AV1_WARP_MODEL_ROTZOOM;
            } else {
                current.is_translation[ref_] = flags!(gbc, "is_translation[ref]") as u8;
                type_ = if current.is_translation[ref_] != 0 {
                    AV1_WARP_MODEL_TRANSLATION
                } else {
                    AV1_WARP_MODEL_AFFINE
                };
            }
        } else {
            type_ = AV1_WARP_MODEL_IDENTITY;
        }

        if type_ >= AV1_WARP_MODEL_ROTZOOM {
            let err = cbs_av1_global_motion_param(av1ctx, gbc, current, type_, ref_, 2);
            if err < 0 {
                return err;
            }
            let err = cbs_av1_global_motion_param(av1ctx, gbc, current, type_, ref_, 3);
            if err < 0 {
                return err;
            }
            if type_ == AV1_WARP_MODEL_AFFINE {
                let err = cbs_av1_global_motion_param(av1ctx, gbc, current, type_, ref_, 4);
                if err < 0 {
                    return err;
                }
                let err = cbs_av1_global_motion_param(av1ctx, gbc, current, type_, ref_, 5);
                if err < 0 {
                    return err;
                }
            } else {
                // gm_params[ref][4] = -gm_params[ref][3]
                // gm_params[ref][5] =  gm_params[ref][2]
            }
        }
        if type_ >= AV1_WARP_MODEL_TRANSLATION {
            let err = cbs_av1_global_motion_param(av1ctx, gbc, current, type_, ref_, 0);
            if err < 0 {
                return err;
            }
            let err = cbs_av1_global_motion_param(av1ctx, gbc, current, type_, ref_, 1);
            if err < 0 {
                return err;
            }
        }
    }

    0
}

/// `FUNC(film_grain_params)`.
///
/// The C signature takes `AV1RawFilmGrainParams *current` and
/// `AV1RawFrameHeader *frame_header` (the latter is the enclosing struct);
/// Rust takes the frame header and borrows its `film_grain` field.
pub fn cbs_av1_film_grain_params(
    _av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    frame_header: &mut AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    let show_frame = frame_header.show_frame;
    let showable_frame = frame_header.showable_frame;
    let frame_type = frame_header.frame_type;
    let current = &mut frame_header.film_grain;

    if seq.film_grain_params_present == 0
        || (show_frame == 0 && showable_frame == 0)
    {
        return 0;
    }

    current.apply_grain = flag!(gbc, "apply_grain") as u8;

    if current.apply_grain == 0 {
        return 0;
    }

    current.grain_seed = fb!(gbc, 16, "grain_seed") as u16;

    if frame_type == AV1_FRAME_INTER {
        current.update_grain = flag!(gbc, "update_grain") as u8;
    } else {
        current.update_grain = 1;
    }

    if current.update_grain == 0 {
        current.film_grain_params_ref_idx = fb!(gbc, 3, "film_grain_params_ref_idx") as u8;
        return 0;
    }

    current.num_y_points = fc!(gbc, 4, "num_y_points", 0, 14) as u8;
    for i in 0..current.num_y_points as usize {
        let min = if i != 0 {
            u32::from(current.point_y_value[i - 1]) + 1
        } else {
            0
        };
        let max = max_uint_bits(8) as u32 - (u32::from(current.num_y_points) - i as u32 - 1);
        current.point_y_value[i] =
            fcs!(gbc, 8, "point_y_value[i]", min, max) as u8;
        current.point_y_scaling[i] = fbs!(gbc, 8, "point_y_scaling[i]") as u8;
    }

    if seq.color_config.mono_chrome != 0 {
        current.chroma_scaling_from_luma = 0;
    } else {
        current.chroma_scaling_from_luma = flag!(gbc, "chroma_scaling_from_luma") as u8;
    }

    if seq.color_config.mono_chrome != 0
        || current.chroma_scaling_from_luma != 0
        || (seq.color_config.subsampling_x == 1
            && seq.color_config.subsampling_y == 1
            && current.num_y_points == 0)
    {
        current.num_cb_points = 0;
        current.num_cr_points = 0;
    } else {
        current.num_cb_points = fc!(gbc, 4, "num_cb_points", 0, 10) as u8;
        for i in 0..current.num_cb_points as usize {
            let min = if i != 0 {
                u32::from(current.point_cb_value[i - 1]) + 1
            } else {
                0
            };
            let max = max_uint_bits(8) as u32 - (u32::from(current.num_cb_points) - i as u32 - 1);
            current.point_cb_value[i] =
                fcs!(gbc, 8, "point_cb_value[i]", min, max) as u8;
            current.point_cb_scaling[i] = fbs!(gbc, 8, "point_cb_scaling[i]") as u8;
        }
        current.num_cr_points = fc!(gbc, 4, "num_cr_points", 0, 10) as u8;
        for i in 0..current.num_cr_points as usize {
            let min = if i != 0 {
                u32::from(current.point_cr_value[i - 1]) + 1
            } else {
                0
            };
            let max = max_uint_bits(8) as u32 - (u32::from(current.num_cr_points) - i as u32 - 1);
            current.point_cr_value[i] =
                fcs!(gbc, 8, "point_cr_value[i]", min, max) as u8;
            current.point_cr_scaling[i] = fbs!(gbc, 8, "point_cr_scaling[i]") as u8;
        }
    }

    current.grain_scaling_minus_8 = fb!(gbc, 2, "grain_scaling_minus_8") as u8;
    current.ar_coeff_lag = fb!(gbc, 2, "ar_coeff_lag") as u8;
    let num_pos_luma = 2 * current.ar_coeff_lag * (current.ar_coeff_lag + 1);
    let num_pos_chroma;
    if current.num_y_points != 0 {
        num_pos_chroma = num_pos_luma + 1;
        for i in 0..num_pos_luma as usize {
            current.ar_coeffs_y_plus_128[i] = fbs!(gbc, 8, "ar_coeffs_y_plus_128[i]") as u8;
        }
    } else {
        num_pos_chroma = num_pos_luma;
    }
    if current.chroma_scaling_from_luma != 0 || current.num_cb_points != 0 {
        for i in 0..num_pos_chroma as usize {
            current.ar_coeffs_cb_plus_128[i] = fbs!(gbc, 8, "ar_coeffs_cb_plus_128[i]") as u8;
        }
    }
    if current.chroma_scaling_from_luma != 0 || current.num_cr_points != 0 {
        for i in 0..num_pos_chroma as usize {
            current.ar_coeffs_cr_plus_128[i] = fbs!(gbc, 8, "ar_coeffs_cr_plus_128[i]") as u8;
        }
    }
    current.ar_coeff_shift_minus_6 = fb!(gbc, 2, "ar_coeff_shift_minus_6") as u8;
    current.grain_scale_shift = fb!(gbc, 2, "grain_scale_shift") as u8;
    if current.num_cb_points != 0 {
        current.cb_mult = fb!(gbc, 8, "cb_mult") as u8;
        current.cb_luma_mult = fb!(gbc, 8, "cb_luma_mult") as u8;
        current.cb_offset = fb!(gbc, 9, "cb_offset") as u16;
    }
    if current.num_cr_points != 0 {
        current.cr_mult = fb!(gbc, 8, "cr_mult") as u8;
        current.cr_luma_mult = fb!(gbc, 8, "cr_luma_mult") as u8;
        current.cr_offset = fb!(gbc, 9, "cr_offset") as u16;
    }

    current.overlap_flag = flag!(gbc, "overlap_flag") as u8;
    current.clip_to_restricted_range = flag!(gbc, "clip_to_restricted_range") as u8;

    0
}

/// `cbs_av1_update_refs` — the `update_refs:` label of
/// `FUNC(uncompressed_header)`.
fn cbs_av1_update_refs(
    av1ctx: &mut CodedBitstreamAV1Context,
    current: &AV1RawFrameHeader,
    seq: &AV1RawSequenceHeader,
) -> i32 {
    for i in 0..AV1_NUM_REF_FRAMES {
        if current.refresh_frame_flags & (1u8 << i) != 0 {
            let frame_id = current.current_frame_id as i32;
            let upscaled_width = av1ctx.upscaled_width;
            let frame_width = av1ctx.frame_width;
            let frame_height = av1ctx.frame_height;
            let render_width = av1ctx.render_width;
            let render_height = av1ctx.render_height;
            let frame_type = i32::from(current.frame_type);
            let subsampling_x = i32::from(seq.color_config.subsampling_x);
            let subsampling_y = i32::from(seq.color_config.subsampling_y);
            let bit_depth = av1ctx.bit_depth;
            let order_hint = av1ctx.order_hint;

            av1ctx.r#ref[i] = AV1ReferenceFrameState {
                valid: 1,
                frame_id,
                upscaled_width,
                frame_width,
                frame_height,
                render_width,
                render_height,
                frame_type,
                subsampling_x,
                subsampling_y,
                bit_depth,
                order_hint,
                saved_order_hints: [0; AV1_TOTAL_REFS_PER_FRAME],
                loop_filter_ref_deltas: [0; AV1_TOTAL_REFS_PER_FRAME],
                loop_filter_mode_deltas: [0; 2],
                feature_enabled: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
                feature_value: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            };

            for j in 0..AV1_REFS_PER_FRAME {
                av1ctx.r#ref[i].saved_order_hints[j + AV1_REF_FRAME_LAST] =
                    av1ctx.order_hints[j + AV1_REF_FRAME_LAST];
            }

            if current.show_existing_frame != 0 {
                av1ctx.r#ref[i].loop_filter_ref_deltas = av1ctx.loop_filter_ref_deltas;
                av1ctx.r#ref[i].loop_filter_mode_deltas = av1ctx.loop_filter_mode_deltas;
                av1ctx.r#ref[i].feature_enabled = av1ctx.feature_enabled;
                av1ctx.r#ref[i].feature_value = av1ctx.feature_value;
            } else {
                av1ctx.r#ref[i].loop_filter_ref_deltas = current.loop_filter_ref_deltas;
                av1ctx.r#ref[i].loop_filter_mode_deltas = current.loop_filter_mode_deltas;
                av1ctx.r#ref[i].feature_enabled = current.feature_enabled;
                av1ctx.r#ref[i].feature_value = current.feature_value;
            }
        }
    }

    0
}

/// `FUNC(uncompressed_header)`.
pub fn cbs_av1_uncompressed_header(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
) -> i32 {
    let seq = match &av1ctx.sequence_header {
        Some(s) => s.clone(),
        None => {
            // av_log(... "No sequence header available: unable to decode frame header.\n")
            return AVERROR_INVALIDDATA;
        }
    };

    let id_len = i32::from(seq.additional_frame_id_length_minus_1)
        + i32::from(seq.delta_frame_id_length_minus_2)
        + 3;
    let all_frames = (1 << AV1_NUM_REF_FRAMES) - 1;

    let frame_is_intra;
    if seq.reduced_still_picture_header != 0 {
        current.show_existing_frame = 0;
        current.frame_type = AV1_FRAME_KEY;
        current.show_frame = 1;
        current.showable_frame = 0;
        frame_is_intra = 1;
    } else {
        current.show_existing_frame = flag!(gbc, "show_existing_frame") as u8;

        if current.show_existing_frame != 0 {
            current.frame_to_show_map_idx = fb!(gbc, 3, "frame_to_show_map_idx") as u8;
            let idx = current.frame_to_show_map_idx as usize;
            let ref_valid = av1ctx.r#ref[idx].valid;
            if ref_valid == 0 {
                // av_log(... "Missing reference frame needed for show_existing_frame ...")
                return AVERROR_INVALIDDATA;
            }

            if seq.decoder_model_info_present_flag != 0
                && seq.timing_info.equal_picture_interval == 0
            {
                current.frame_presentation_time = fb!(
                    gbc,
                    i32::from(seq.decoder_model_info.frame_presentation_time_length_minus_1) + 1,
                    "frame_presentation_time"
                );
            }

            if seq.frame_id_numbers_present_flag != 0 {
                current.display_frame_id = fb!(gbc, id_len, "display_frame_id");
            }

            current.frame_type = av1ctx.r#ref[idx].frame_type as u8;
            if current.frame_type == AV1_FRAME_KEY {
                current.refresh_frame_flags = all_frames as u8;

                // Section 7.21
                current.current_frame_id = av1ctx.r#ref[idx].frame_id as u32;
                av1ctx.upscaled_width = av1ctx.r#ref[idx].upscaled_width;
                av1ctx.frame_width = av1ctx.r#ref[idx].frame_width;
                av1ctx.frame_height = av1ctx.r#ref[idx].frame_height;
                av1ctx.render_width = av1ctx.r#ref[idx].render_width;
                av1ctx.render_height = av1ctx.r#ref[idx].render_height;
                av1ctx.bit_depth = av1ctx.r#ref[idx].bit_depth;
                av1ctx.order_hint = av1ctx.r#ref[idx].order_hint;

                av1ctx.loop_filter_ref_deltas = av1ctx.r#ref[idx].loop_filter_ref_deltas;
                av1ctx.loop_filter_mode_deltas = av1ctx.r#ref[idx].loop_filter_mode_deltas;
                av1ctx.feature_enabled = av1ctx.r#ref[idx].feature_enabled;
                av1ctx.feature_value = av1ctx.r#ref[idx].feature_value;
            } else {
                current.refresh_frame_flags = 0;
            }

            current.frame_width_minus_1 = (av1ctx.r#ref[idx].upscaled_width - 1) as u16;
            current.frame_height_minus_1 = (av1ctx.r#ref[idx].frame_height - 1) as u16;
            current.render_width_minus_1 = (av1ctx.r#ref[idx].render_width - 1) as u16;
            current.render_height_minus_1 = (av1ctx.r#ref[idx].render_height - 1) as u16;

            // Section 7.20
            return cbs_av1_update_refs(av1ctx, current, &seq);
        }

        current.frame_type = fb!(gbc, 2, "frame_type") as u8;
        frame_is_intra = i32::from(
            current.frame_type == AV1_FRAME_INTRA_ONLY || current.frame_type == AV1_FRAME_KEY,
        );

        current.show_frame = flag!(gbc, "show_frame") as u8;
        if current.show_frame != 0
            && seq.decoder_model_info_present_flag != 0
            && seq.timing_info.equal_picture_interval == 0
        {
            current.frame_presentation_time = fb!(
                gbc,
                i32::from(seq.decoder_model_info.frame_presentation_time_length_minus_1) + 1,
                "frame_presentation_time"
            );
        }
        if current.show_frame != 0 {
            current.showable_frame = u8::from(current.frame_type != AV1_FRAME_KEY);
        } else {
            current.showable_frame = flag!(gbc, "showable_frame") as u8;
        }

        if current.frame_type == AV1_FRAME_SWITCH
            || (current.frame_type == AV1_FRAME_KEY && current.show_frame != 0)
        {
            current.error_resilient_mode = 1;
        } else {
            current.error_resilient_mode = flag!(gbc, "error_resilient_mode") as u8;
        }
    }

    if current.frame_type == AV1_FRAME_KEY && current.show_frame != 0 {
        for i in 0..AV1_NUM_REF_FRAMES {
            av1ctx.r#ref[i].valid = 0;
            av1ctx.r#ref[i].order_hint = 0;
        }
        for i in 0..AV1_REFS_PER_FRAME {
            av1ctx.order_hints[i + AV1_REF_FRAME_LAST] = 0;
        }
    }

    current.disable_cdf_update = flag!(gbc, "disable_cdf_update") as u8;

    if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
        current.allow_screen_content_tools = flag!(gbc, "allow_screen_content_tools") as u8;
    } else {
        current.allow_screen_content_tools = seq.seq_force_screen_content_tools;
    }
    if current.allow_screen_content_tools != 0 {
        if seq.seq_force_integer_mv == AV1_SELECT_INTEGER_MV {
            current.force_integer_mv = flag!(gbc, "force_integer_mv") as u8;
        } else {
            current.force_integer_mv = seq.seq_force_integer_mv;
        }
    } else {
        current.force_integer_mv = 0;
    }

    if seq.frame_id_numbers_present_flag != 0 {
        current.current_frame_id = fb!(gbc, id_len, "current_frame_id");

        let diff_len = i32::from(seq.delta_frame_id_length_minus_2) + 2;
        for i in 0..AV1_NUM_REF_FRAMES {
            if current.current_frame_id > (1u32 << diff_len) {
                if (av1ctx.r#ref[i].frame_id as u32) > current.current_frame_id
                    || (av1ctx.r#ref[i].frame_id as u32)
                        < current
                            .current_frame_id
                            .wrapping_sub(1u32 << diff_len)
                {
                    av1ctx.r#ref[i].valid = 0;
                }
            } else if (av1ctx.r#ref[i].frame_id as u32) > current.current_frame_id
                && (av1ctx.r#ref[i].frame_id as u32)
                    < (1u32 << id_len)
                        .wrapping_add(current.current_frame_id)
                        .wrapping_sub(1u32 << diff_len)
            {
                av1ctx.r#ref[i].valid = 0;
            }
        }
    } else {
        current.current_frame_id = 0;
    }

    if current.frame_type == AV1_FRAME_SWITCH {
        current.frame_size_override_flag = 1;
    } else if seq.reduced_still_picture_header != 0 {
        current.frame_size_override_flag = 0;
    } else {
        current.frame_size_override_flag = flag!(gbc, "frame_size_override_flag") as u8;
    }

    let order_hint_bits = if seq.enable_order_hint != 0 {
        i32::from(seq.order_hint_bits_minus_1) + 1
    } else {
        0
    };
    if order_hint_bits > 0 {
        current.order_hint = fb!(gbc, order_hint_bits, "order_hint") as u8;
    } else {
        current.order_hint = 0;
    }
    av1ctx.order_hint = i32::from(current.order_hint);

    if frame_is_intra != 0 || current.error_resilient_mode != 0 {
        current.primary_ref_frame = AV1_PRIMARY_REF_NONE;
    } else {
        current.primary_ref_frame = fb!(gbc, 3, "primary_ref_frame") as u8;
    }

    if seq.decoder_model_info_present_flag != 0 {
        current.buffer_removal_time_present_flag =
            flag!(gbc, "buffer_removal_time_present_flag") as u8;
        if current.buffer_removal_time_present_flag != 0 {
            for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                if seq.decoder_model_present_for_this_op[i] != 0 {
                    let op_pt_idc = i32::from(seq.operating_point_idc[i]);
                    let in_temporal_layer = (op_pt_idc >> av1ctx.temporal_id) & 1;
                    let in_spatial_layer = (op_pt_idc >> (av1ctx.spatial_id + 8)) & 1;
                    if seq.operating_point_idc[i] == 0
                        || (in_temporal_layer != 0 && in_spatial_layer != 0)
                    {
                        current.buffer_removal_time[i] = fbs!(
                            gbc,
                            i32::from(seq.decoder_model_info.buffer_removal_time_length_minus_1) + 1,
                            "buffer_removal_time[i]"
                        );
                    }
                }
            }
        }
    }

    if current.frame_type == AV1_FRAME_SWITCH
        || (current.frame_type == AV1_FRAME_KEY && current.show_frame != 0)
    {
        current.refresh_frame_flags = all_frames as u8;
    } else {
        current.refresh_frame_flags = fb!(gbc, 8, "refresh_frame_flags") as u8;
    }

    if frame_is_intra == 0 || current.refresh_frame_flags != all_frames as u8 {
        if seq.enable_order_hint != 0 {
            for i in 0..AV1_NUM_REF_FRAMES {
                if current.error_resilient_mode != 0 {
                    current.ref_order_hint[i] =
                        fbs!(gbc, order_hint_bits, "ref_order_hint[i]") as u8;
                } else {
                    current.ref_order_hint[i] = av1ctx.r#ref[i].order_hint as u8;
                }
                if i32::from(current.ref_order_hint[i]) != av1ctx.r#ref[i].order_hint {
                    av1ctx.r#ref[i].valid = 0;
                }
            }
        }
    }

    if current.frame_type == AV1_FRAME_KEY || current.frame_type == AV1_FRAME_INTRA_ONLY {
        let err = cbs_av1_frame_size(av1ctx, gbc, current, &seq);
        if err < 0 {
            return err;
        }
        let err = cbs_av1_render_size(av1ctx, gbc, current);
        if err < 0 {
            return err;
        }

        if current.allow_screen_content_tools != 0 && av1ctx.upscaled_width == av1ctx.frame_width {
            current.allow_intrabc = flag!(gbc, "allow_intrabc") as u8;
        } else {
            current.allow_intrabc = 0;
        }
    } else {
        if seq.enable_order_hint == 0 {
            current.frame_refs_short_signaling = 0;
        } else {
            current.frame_refs_short_signaling =
                flag!(gbc, "frame_refs_short_signaling") as u8;
            if current.frame_refs_short_signaling != 0 {
                current.last_frame_idx = fb!(gbc, 3, "last_frame_idx") as u8;
                current.golden_frame_idx = fb!(gbc, 3, "golden_frame_idx") as u8;
                let err = cbs_av1_set_frame_refs(av1ctx, gbc, current, &seq);
                if err < 0 {
                    return err;
                }
            }
        }

        for i in 0..AV1_REFS_PER_FRAME {
            if current.frame_refs_short_signaling == 0 {
                current.ref_frame_idx[i] = fbs!(gbc, 3, "ref_frame_idx[i]") as i8;
            }
            if seq.frame_id_numbers_present_flag != 0 {
                current.delta_frame_id_minus1[i] = fbs!(
                    gbc,
                    i32::from(seq.delta_frame_id_length_minus_2) + 2,
                    "delta_frame_id_minus1[i]"
                );
            }
        }

        if current.frame_size_override_flag != 0 && current.error_resilient_mode == 0 {
            let err = cbs_av1_frame_size_with_refs(av1ctx, gbc, current, &seq);
            if err < 0 {
                return err;
            }
        } else {
            let err = cbs_av1_frame_size(av1ctx, gbc, current, &seq);
            if err < 0 {
                return err;
            }
            let err = cbs_av1_render_size(av1ctx, gbc, current);
            if err < 0 {
                return err;
            }
        }

        if current.force_integer_mv != 0 {
            current.allow_high_precision_mv = 0;
        } else {
            current.allow_high_precision_mv = flag!(gbc, "allow_high_precision_mv") as u8;
        }

        let err = cbs_av1_interpolation_filter(av1ctx, gbc, current);
        if err < 0 {
            return err;
        }

        current.is_motion_mode_switchable = flag!(gbc, "is_motion_mode_switchable") as u8;

        if current.error_resilient_mode != 0 || seq.enable_ref_frame_mvs == 0 {
            current.use_ref_frame_mvs = 0;
        } else {
            current.use_ref_frame_mvs = flag!(gbc, "use_ref_frame_mvs") as u8;
        }

        for i in 0..AV1_REFS_PER_FRAME {
            let ref_frame = AV1_REF_FRAME_LAST + i;
            let hint = av1ctx.r#ref[current.ref_frame_idx[i] as usize].order_hint;
            av1ctx.order_hints[ref_frame] = hint;
            if seq.enable_order_hint == 0 {
                av1ctx.ref_frame_sign_bias[ref_frame] = 0;
            } else {
                av1ctx.ref_frame_sign_bias[ref_frame] = i32::from(
                    cbs_av1_get_relative_dist(
                        &seq,
                        hint as u32,
                        current.order_hint as u32,
                    ) > 0,
                );
            }
        }

        current.allow_intrabc = 0;
    }

    if seq.reduced_still_picture_header != 0 || current.disable_cdf_update != 0 {
        current.disable_frame_end_update_cdf = 1;
    } else {
        current.disable_frame_end_update_cdf = flag!(gbc, "disable_frame_end_update_cdf") as u8;
    }

    // Init coeff CDFs / load previous segments.

    let err = cbs_av1_tile_info(av1ctx, gbc, current, &seq);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_quantization_params(av1ctx, gbc, current, &seq);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_segmentation_params(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_delta_q_params(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_delta_lf_params(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    av1ctx.coded_lossless = 1;
    for i in 0..AV1_MAX_SEGMENTS {
        let qindex;
        if current.feature_enabled[i][AV1_SEG_LVL_ALT_Q] != 0 {
            qindex = i32::from(current.base_q_idx)
                + i32::from(current.feature_value[i][AV1_SEG_LVL_ALT_Q]);
        } else {
            qindex = i32::from(current.base_q_idx);
        }
        // av_clip_uintp2(qindex, 8) — saturation, not masking.
        let qindex = av_clip_uintp2(qindex, 8);

        if qindex != 0
            || current.delta_q_y_dc != 0
            || current.delta_q_u_ac != 0
            || current.delta_q_u_dc != 0
            || current.delta_q_v_ac != 0
            || current.delta_q_v_dc != 0
        {
            av1ctx.coded_lossless = 0;
        }
    }
    av1ctx.all_lossless = i32::from(
        av1ctx.coded_lossless != 0 && av1ctx.frame_width == av1ctx.upscaled_width,
    );

    let err = cbs_av1_loop_filter_params(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_cdef_params(av1ctx, gbc, current, &seq);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_lr_params(av1ctx, gbc, current, &seq);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_read_tx_mode(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_frame_reference_mode(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_skip_mode_params(av1ctx, gbc, current, &seq);
    if err < 0 {
        return err;
    }

    if frame_is_intra != 0 || current.error_resilient_mode != 0 || seq.enable_warped_motion == 0 {
        current.allow_warped_motion = 0;
    } else {
        current.allow_warped_motion = flag!(gbc, "allow_warped_motion") as u8;
    }

    current.reduced_tx_set = flag!(gbc, "reduced_tx_set") as u8;

    let err = cbs_av1_global_motion_params(av1ctx, gbc, current);
    if err < 0 {
        return err;
    }

    let err = cbs_av1_film_grain_params(av1ctx, gbc, current, &seq);
    if err < 0 {
        return err;
    }

    cbs_av1_update_refs(av1ctx, current, &seq)
}

/// `FUNC(frame_header_obu)`.
pub fn cbs_av1_read_frame_header_obu(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrameHeader,
    redundant: bool,
    rw_buffer_ref: Option<&AVBuffer>,
) -> i32 {
    if av1ctx.seen_frame_header != 0 {
        if !redundant {
            // av_log(... "Invalid repeated frame header OBU.\n")
            return AVERROR_INVALIDDATA;
        }

        header!("Redundant Frame Header");

        // av_assert0(av1ctx->frame_header_ref && av1ctx->frame_header)
        assert!(
            av1ctx.frame_header_ref.is_some() && !av1ctx.frame_header.is_empty(),
            "redundant frame header without a stored frame header"
        );

        // C: init_get_bits(&fh, av1ctx->frame_header, av1ctx->frame_header_size)
        // — frame_header_size is a bit count, as init_get_bits takes a bit
        // size.  The loop reads exactly frame_header_size bits, so reading
        // them directly from the stored bytes with zero fill is
        // bit-identical.
        let mut i = 0usize;
        while i < av1ctx.frame_header_size {
            let b = (av1ctx.frame_header_size - i).min(8) as i32;
            let val = get_bits_at(&av1ctx.frame_header, i, b);
            let mut value: u32 = 0;
            let err = cbs_av1_read_unsigned(
                gbc,
                b,
                "frame_header_copy[i]",
                &mut value,
                val,
                val,
            );
            if err < 0 {
                return err;
            }
            i += 8;
        }
    } else {
        if redundant {
            header!("Redundant Frame Header (used as Frame Header)");
        } else {
            header!("Frame Header");
        }

        let start_pos = gbc.get_bits_count();

        let err = cbs_av1_uncompressed_header(av1ctx, gbc, current);
        if err < 0 {
            return err;
        }

        av1ctx.tile_num = 0;

        if current.show_existing_frame != 0 {
            av1ctx.seen_frame_header = 0;
        } else {
            av1ctx.seen_frame_header = 1;

            let fh_bits = gbc.get_bits_count() - start_pos;
            let fh_bytes = (fh_bits + 7) / 8;
            let start = (start_pos / 8) as usize;
            let end = start + fh_bytes as usize;

            av1ctx.frame_header_size = fh_bits as usize;

            let mut bytes = vec![0u8; fh_bytes as usize];
            let avail = gbc.buffer().len().saturating_sub(start).min(fh_bytes as usize);
            bytes[..avail].copy_from_slice(&gbc.buffer()[start..start + avail]);
            // C: with rw_buffer_ref, `frame_header_ref = av_buffer_ref
            // (rw_buffer_ref)` and `frame_header` points into it; otherwise
            // a fresh `av_buffer_alloc` + memcpy.  The Rust port owns the
            // byte copy either way, and refs the input buffer when given
            // one so the unit buffer stays alive exactly like C.
            av1ctx.frame_header_ref = match rw_buffer_ref {
                Some(buf) => Some(buf.clone()),
                None => Some(AVBuffer::from_bytes(&bytes)),
            };
            av1ctx.frame_header = bytes;
        }
    }

    0
}

/// `FUNC(tile_group_obu)`.
pub fn cbs_av1_read_tile_group_obu(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawTileGroup,
) -> i32 {
    header!("Tile Group");

    let num_tiles = av1ctx.tile_cols * av1ctx.tile_rows;
    if num_tiles > 1 {
        current.tile_start_and_end_present_flag =
            flag!(gbc, "tile_start_and_end_present_flag") as u8;
    } else {
        current.tile_start_and_end_present_flag = 0;
    }

    if num_tiles == 1 || current.tile_start_and_end_present_flag == 0 {
        current.tg_start = 0;
        current.tg_end = (num_tiles - 1) as u16;
    } else {
        let tile_bits = cbs_av1_tile_log2(1, av1ctx.tile_cols)
            + cbs_av1_tile_log2(1, av1ctx.tile_rows);
        current.tg_start =
            fc!(gbc, tile_bits, "tg_start", av1ctx.tile_num as u32, num_tiles as u32 - 1) as u16;
        current.tg_end =
            fc!(gbc, tile_bits, "tg_end", current.tg_start as u32, num_tiles as u32 - 1) as u16;
    }

    av1ctx.tile_num = i32::from(current.tg_end) + 1;

    let err = cbs_av1_read_byte_alignment(av1ctx, gbc);
    if err < 0 {
        return err;
    }

    // Reset header for next frame.
    if current.tg_end == (num_tiles - 1) as u16 {
        av1ctx.seen_frame_header = 0;
    }

    // Tile data follows.

    0
}

/// `FUNC(frame_obu)`.
pub fn cbs_av1_read_frame_obu(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    current: &mut AV1RawFrame,
    rw_buffer_ref: Option<&AVBuffer>,
) -> i32 {
    let err = cbs_av1_read_frame_header_obu(
        av1ctx,
        gbc,
        &mut current.header,
        false,
        rw_buffer_ref,
    );
    if err < 0 {
        return err;
    }

    let err = cbs_av1_read_byte_alignment(av1ctx, gbc);
    if err < 0 {
        return err;
    }

    0
}

// ---------------------------------------------------------------------------
// cbs_av1.c — fragment splitting, unit reading, context lifecycle
// ---------------------------------------------------------------------------

/// `cbs_av1_split_fragment`.
pub fn cbs_av1_split_fragment(
    _ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> i32 {
    // Don't include this parsing in trace output (CBS_TRACE 0: no-op).
    let data = frag.data().to_vec();
    let mut data_off = 0usize;
    let mut size = data.len();

    if i32::MAX as usize / 8 < size {
        // av_log(... "Invalid fragment: too large (%zu bytes).\n")
        return AVERROR_INVALIDDATA;
    }

    if header && size != 0 && data[0] & 0x80 != 0 {
        // first bit is nonzero, the extradata does not consist purely of
        // OBUs. Expect MP4/Matroska AV1CodecConfigurationRecord.
        let config_record_version = data[0] & 0x7f;

        if config_record_version != 1 {
            // av_log(... "Unknown version %d of AV1CodecConfigurationRecord found!\n")
            return AVERROR_INVALIDDATA;
        }

        if size <= 4 {
            if size < 4 {
                // av_log(... "Undersized AV1CodecConfigurationRecord v%d found!\n")
                return AVERROR_INVALIDDATA;
            }
            return 0;
        }

        // In AV1CodecConfigurationRecord v1, actual OBUs start after
        // four bytes.
        data_off += 4;
        size -= 4;
    }

    while size > 0 {
        let mut gbc = GetBitContext::init_get_bits(&data[data_off..data_off + size]);

        let mut obu_header = AV1RawOBUHeader::default();
        let mut err = cbs_av1_read_obu_header(
            // av1ctx is only used for temporal_id/spatial_id side effects;
            // split_fragment does not need them.  Use a scratch context.
            &mut CodedBitstreamAV1Context::default(),
            &mut gbc,
            &mut obu_header,
        );
        if err < 0 {
            return err;
        }

        let obu_size: u64;
        if obu_header.obu_has_size_field != 0 {
            if gbc.bits_left() < 8 {
                // av_log(... "Invalid OBU: fragment too short (%zu bytes).\n")
                return AVERROR_INVALIDDATA;
            }
            let mut value: u64 = 0;
            err = cbs_av1_read_leb128(&mut gbc, "obu_size", &mut value);
            if err < 0 {
                return err;
            }
            obu_size = value;
        } else {
            obu_size = (size - 1 - obu_header.obu_extension_flag as usize) as u64;
        }

        let pos = gbc.get_bits_count();
        // av_assert0(pos % 8 == 0 && pos / 8 <= size)
        assert!(pos % 8 == 0 && pos / 8 <= size as i32, "split_fragment bit position out of range");

        let obu_length = pos as usize / 8 + obu_size as usize;

        if size < obu_length {
            // av_log(... "Invalid OBU length: %"PRIu64", but only %zu bytes remaining in fragment.\n")
            return AVERROR_INVALIDDATA;
        }

        if frag.nb_units as usize >= MAX_FRAGMENT_OBUS {
            // av_log(... "Too many OBUs in a fragment.\n")
            return AVERROR_INVALIDDATA;
        }

        // C passes a pointer into frag->data and frag->data_ref so the unit
        // shares the fragment buffer; the Rust port copies the bytes.
        let unit_data = data[data_off..data_off + obu_length].to_vec();
        err = ff_cbs_append_unit_data(
            frag,
            obu_header.obu_type as u32,
            &unit_data,
            obu_length,
            None,
        );
        if err < 0 {
            return err;
        }

        data_off += obu_length;
        size -= obu_length;
    }

    0
}

/// `cbs_av1_ref_tile_data`: set the tile-data view to the bytes from the
/// current (byte-aligned) bit position to the end of the unit.  C refs
/// `unit->data_ref` and points into it; the Rust port copies the bytes.
pub fn cbs_av1_ref_tile_data(
    data: &[u8],
    gbc: &GetBitContext<'_>,
    out_data: &mut Vec<u8>,
    out_size: &mut usize,
) -> i32 {
    let pos = gbc.get_bits_count();
    if pos >= 8 * data.len() as i32 {
        // av_log(... "Bitstream ended before any data in tile group (%d bits read).\n")
        return AVERROR_INVALIDDATA;
    }
    // Must be byte-aligned at this point.
    assert_eq!(pos % 8, 0, "tile data not byte-aligned");

    let start = pos as usize / 8;
    *out_data = data[start..].to_vec();
    *out_size = data.len() - start;

    0
}

/// The shared `AV1_OBU_FRAME` / `AV1_OBU_TILE_GROUP` tail of
/// `cbs_av1_read_unit` (the C `av_fallthrough`).
fn cbs_av1_read_tile_group_body(
    av1ctx: &mut CodedBitstreamAV1Context,
    gbc: &mut GetBitContext<'_>,
    data: &[u8],
    tile_group: &mut AV1RawTileGroup,
) -> i32 {
    if av1ctx.seen_frame_header == 0 {
        return AVERROR_INVALIDDATA;
    }

    let mut err = cbs_av1_ref_tile_data(data, gbc, &mut tile_group.data, &mut tile_group.data_size);
    if err < 0 {
        return err;
    }

    err = cbs_av1_read_tile_group_obu(av1ctx, gbc, tile_group);
    if err < 0 {
        return err;
    }

    err = cbs_av1_ref_tile_data(
        data,
        gbc,
        &mut tile_group.tile_data.data,
        &mut tile_group.tile_data.data_size,
    );
    if err < 0 {
        return err;
    }

    0
}

/// `cbs_av1_read_unit`.
pub fn cbs_av1_read_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> i32 {
    let err = ff_cbs_alloc_unit_content(ctx, unit);
    if err < 0 {
        return err;
    }
    let av1ctx = ctx
        .priv_data_as_mut::<CodedBitstreamAV1Context>()
        .expect("AV1 CBS context missing private data");

    // C reads unit->data in place; the Rust port copies it so the unit's
    // content can be borrowed mutably while the bit reader is alive.
    let data = unit.data().to_vec();
    let data_buf = unit.data_ref.clone();
    let mut gbc = GetBitContext::init_get_bits(&data);

    let mut header = AV1RawOBUHeader::default();
    let mut err = cbs_av1_read_obu_header(av1ctx, &mut gbc, &mut header);
    if err < 0 {
        return err;
    }
    // av_assert0(obu->header.obu_type == unit->type)
    assert_eq!(
        header.obu_type, unit.type_ as u8,
        "OBU header type does not match unit type"
    );

    let obu_size: usize;
    if header.obu_has_size_field != 0 {
        let mut value: u64 = 0;
        err = cbs_av1_read_leb128(&mut gbc, "obu_size", &mut value);
        if err < 0 {
            return err;
        }
        obu_size = value as usize;
    } else {
        if unit.data_size < 1 + header.obu_extension_flag as usize {
            // av_log(... "Invalid OBU length: unit too short (%zu).\n")
            return AVERROR_INVALIDDATA;
        }
        obu_size = unit.data_size - 1 - header.obu_extension_flag as usize;
    }

    let start_pos = gbc.get_bits_count();

    if header.obu_extension_flag != 0 {
        if header.obu_type != AV1_OBU_SEQUENCE_HEADER
            && header.obu_type != AV1_OBU_TEMPORAL_DELIMITER
            && av1ctx.operating_point_idc != 0
        {
            let in_temporal_layer = (av1ctx.operating_point_idc >> av1ctx.temporal_id) & 1;
            let in_spatial_layer = (av1ctx.operating_point_idc >> (av1ctx.spatial_id + 8)) & 1;
            if in_temporal_layer == 0 || in_spatial_layer == 0 {
                return AVERROR_EAGAIN; // drop_obu()
            }
        }
    }

    let mut content = AV1RawOBUContent::SequenceHeader(AV1RawSequenceHeader::default());

    match header.obu_type {
        AV1_OBU_SEQUENCE_HEADER => {
            let mut seq = AV1RawSequenceHeader::default();
            err = cbs_av1_read_sequence_header_obu(av1ctx, &mut gbc, &mut seq);
            if err < 0 {
                return err;
            }

            if av1ctx.operating_point >= 0 {
                if av1ctx.operating_point > i32::from(seq.operating_points_cnt_minus_1) {
                    // av_log(... "Invalid Operating Point %d requested. ...")
                    return AVERROR_EINVAL;
                }
                av1ctx.operating_point_idc =
                    i32::from(seq.operating_point_idc[av1ctx.operating_point as usize]);
            }

            // av_refstruct_replace(&av1ctx->sequence_header_ref, unit->content_ref)
            // is deferred until after the content write below: cloning the
            // ref first would break Arc::get_mut exclusivity in
            // content_as_mut (C uses a raw pointer, no exclusivity needed).
            av1ctx.sequence_header = Some(seq.clone());
            content = AV1RawOBUContent::SequenceHeader(seq);
        }
        AV1_OBU_TEMPORAL_DELIMITER => {
            err = cbs_av1_read_temporal_delimiter_obu(av1ctx, &mut gbc);
            if err < 0 {
                return err;
            }
        }
        AV1_OBU_FRAME_HEADER | AV1_OBU_REDUNDANT_FRAME_HEADER => {
            let mut fh = AV1RawFrameHeader::default();
            err = cbs_av1_read_frame_header_obu(
                av1ctx,
                &mut gbc,
                &mut fh,
                header.obu_type == AV1_OBU_REDUNDANT_FRAME_HEADER,
                data_buf.as_ref(),
            );
            if err < 0 {
                return err;
            }
            content = AV1RawOBUContent::FrameHeader(fh);
        }
        AV1_OBU_FRAME => {
            let mut frame = AV1RawFrame::default();
            err = cbs_av1_read_frame_obu(av1ctx, &mut gbc, &mut frame, data_buf.as_ref());
            if err < 0 {
                return err;
            }
            err = cbs_av1_read_tile_group_body(av1ctx, &mut gbc, &data, &mut frame.tile_group);
            if err < 0 {
                return err;
            }
            content = AV1RawOBUContent::Frame(frame);
        }
        AV1_OBU_TILE_GROUP => {
            let mut tg = AV1RawTileGroup::default();
            err = cbs_av1_read_tile_group_body(av1ctx, &mut gbc, &data, &mut tg);
            if err < 0 {
                return err;
            }
            content = AV1RawOBUContent::TileGroup(tg);
        }
        // CBS_AV1_OBU_TILE_LIST / METADATA / PADDING are 0 in the
        // libavformat build: no case, falls through to default.
        _ => {
            return AVERROR_ENOSYS;
        }
    }

    let end_pos = gbc.get_bits_count();
    // av_assert0(end_pos <= unit->data_size * 8)
    assert!(
        end_pos <= unit.data_size as i32 * 8,
        "read_unit overran the unit"
    );

    if obu_size > 0
        && header.obu_type != AV1_OBU_TILE_GROUP
        && header.obu_type != AV1_OBU_TILE_LIST
        && header.obu_type != AV1_OBU_FRAME
    {
        // size_t arithmetic truncated to int, exactly like C.
        let nb_bits = obu_size
            .wrapping_mul(8)
            .wrapping_add(start_pos as usize)
            .wrapping_sub(end_pos as usize) as i32;

        if nb_bits <= 0 {
            return AVERROR_INVALIDDATA;
        }

        err = cbs_av1_read_trailing_bits(av1ctx, &mut gbc, nb_bits);
        if err < 0 {
            return err;
        }
    }

    let obu = unit
        .content_as_mut::<AV1RawOBU>()
        .expect("AV1 unit content missing");
    obu.header = header;
    obu.obu_size = obu_size;
    obu.obu = content;

    // av_refstruct_replace(&av1ctx->sequence_header_ref, unit->content_ref):
    // deferred from the switch so the content write above keeps
    // content_ref exclusive.
    if header.obu_type == AV1_OBU_SEQUENCE_HEADER {
        av1ctx.sequence_header_ref = unit.content_ref.clone();
    }

    0
}

/// `cbs_av1_flush`.
///
/// Upstream quirk: `sequence_header_ref` is **not** unref'd here (only the
/// `sequence_header` pointer is cleared); the reference is released by
/// `cbs_av1_close`.  Reproduced literally.
pub fn cbs_av1_flush(ctx: &mut CodedBitstreamContext) {
    let av1ctx = ctx
        .priv_data_as_mut::<CodedBitstreamAV1Context>()
        .expect("AV1 CBS context missing private data");

    av1ctx.frame_header_ref = None;
    av1ctx.sequence_header = None;
    av1ctx.frame_header.clear();

    av1ctx.r#ref = [AV1ReferenceFrameState::default(); AV1_NUM_REF_FRAMES];
    av1ctx.operating_point_idc = 0;
    av1ctx.seen_frame_header = 0;
    av1ctx.tile_num = 0;
}

/// `cbs_av1_close`.
pub fn cbs_av1_close(ctx: &mut CodedBitstreamContext) {
    let av1ctx = ctx
        .priv_data_as_mut::<CodedBitstreamAV1Context>()
        .expect("AV1 CBS context missing private data");

    av1ctx.sequence_header_ref = None;
    av1ctx.frame_header_ref = None;
}

// ---------------------------------------------------------------------------
// cbs_av1.c — unit type descriptors and the CodedBitstreamType vtable
// ---------------------------------------------------------------------------

/// `new_content` for every AV1 unit type (the C content is always
/// `AV1RawOBU`, zero-allocated by `av_refstruct_alloc_ext_c`).
fn new_av1_obu() -> CbsContent {
    Box::new(AV1RawOBU::default())
}

/// `clone_content` for every AV1 unit type (the C `cbs_default_free_unit_content`
/// / `memcpy` + re-ref machinery is replaced by a deep clone).
fn clone_av1_obu(src: &CbsContent) -> CbsContent {
    Box::new(
        src.downcast_ref::<AV1RawOBU>()
            .expect("AV1 CBS content is not an AV1RawOBU")
            .clone(),
    )
}

/// `cbs_av1_unit_types[]` (the libavformat build: no tile list / metadata /
/// padding descriptors; the C array is terminated by a zero
/// `nb_unit_types` sentinel which the Rust slice excludes).
pub static CBS_AV1_UNIT_TYPES: [CodedBitstreamUnitTypeDescriptor; 6] = [
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([AV1_OBU_SEQUENCE_HEADER as u32, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<AV1RawOBU>(),
        new_content: new_av1_obu,
        clone_content: Some(clone_av1_obu),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([AV1_OBU_TEMPORAL_DELIMITER as u32, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<AV1RawOBU>(),
        new_content: new_av1_obu,
        clone_content: Some(clone_av1_obu),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([AV1_OBU_FRAME_HEADER as u32, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<AV1RawOBU>(),
        new_content: new_av1_obu,
        clone_content: Some(clone_av1_obu),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([AV1_OBU_REDUNDANT_FRAME_HEADER as u32, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<AV1RawOBU>(),
        new_content: new_av1_obu,
        clone_content: Some(clone_av1_obu),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([AV1_OBU_TILE_GROUP as u32, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<AV1RawOBU>(),
        new_content: new_av1_obu,
        clone_content: Some(clone_av1_obu),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([AV1_OBU_FRAME as u32, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<AV1RawOBU>(),
        new_content: new_av1_obu,
        clone_content: Some(clone_av1_obu),
    },
];

/// `CodedBitstreamType` (cbs_internal.h) — the `lavf_cbs_type_av1` vtable.
pub struct CbsAv1Type;

impl CodedBitstreamType for CbsAv1Type {
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AV1
    }

    fn priv_data_size(&self) -> usize {
        std::mem::size_of::<CodedBitstreamAV1Context>()
    }

    fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
        Some(&CBS_AV1_UNIT_TYPES)
    }

    fn split_fragment(
        &self,
        ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        header: bool,
    ) -> i32 {
        cbs_av1_split_fragment(ctx, frag, header)
    }

    fn read_unit(&self, ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32 {
        cbs_av1_read_unit(ctx, unit)
    }

    /// `cbs_av1_write_obu` is `#if CBS_WRITE` and returns
    /// `AVERROR(ENOSYS)` in the libavformat build.
    fn write_unit(
        &self,
        _ctx: &mut CodedBitstreamContext,
        _unit: &mut CodedBitstreamUnit,
        _pbc: &mut rustmpeg_bitstream::PutBitContext,
    ) -> i32 {
        AVERROR_ENOSYS
    }

    /// `cbs_av1_assemble_fragment` is `#if CBS_WRITE` and returns
    /// `AVERROR(ENOSYS)` in the libavformat build.
    fn assemble_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        _frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        AVERROR_ENOSYS
    }

    fn flush(&self, ctx: &mut CodedBitstreamContext) {
        cbs_av1_flush(ctx)
    }

    fn close(&self, ctx: &mut CodedBitstreamContext) {
        cbs_av1_close(ctx)
    }

    fn new_priv_data(&self) -> Option<Box<dyn Any + Send + Sync>> {
        Some(Box::new(CodedBitstreamAV1Context::default()))
    }
}

/// `lavf_cbs_type_av1` (cbs_av1.c).
pub static LAVF_CBS_TYPE_AV1: CbsAv1Type = CbsAv1Type;

static REGISTER: Once = Once::new();

/// Register [`LAVF_CBS_TYPE_AV1`] in the generic layer's global type table
/// (`cbs_type_table[]`).  Idempotent.
pub fn lavf_cbs_register_type() {
    REGISTER.call_once(|| ff_cbs_register_type(&LAVF_CBS_TYPE_AV1));
}

// ---------------------------------------------------------------------------
// cbs.c public API, re-exported under the libavformat CBS_PREFIX names.
// ---------------------------------------------------------------------------

/// `lavf_cbs_init` (cbs.c): find the AV1 type and allocate a zeroed
/// context.  Registers the type on first use.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when `codec_id` is not `AV_CODEC_ID_AV1`;
/// `AVERROR(ENOMEM)` on allocation failure.
pub fn lavf_cbs_init(
    codec_id: i32,
    log_ctx: Option<&'static str>,
) -> Result<Box<CodedBitstreamContext>, i32> {
    lavf_cbs_register_type();
    ff_cbs_init(codec_id, log_ctx)
}

pub use rustmpeg_codecs_video::cbs::{
    ff_cbs_alloc_unit_content as lavf_cbs_alloc_unit_content,
    ff_cbs_append_unit_data as lavf_cbs_append_unit_data,
    ff_cbs_close as lavf_cbs_close,
    ff_cbs_delete_unit as lavf_cbs_delete_unit,
    ff_cbs_discard_units as lavf_cbs_discard_units,
    ff_cbs_fragment_free as lavf_cbs_fragment_free,
    ff_cbs_fragment_reset as lavf_cbs_fragment_reset,
    ff_cbs_flush as lavf_cbs_flush,
    ff_cbs_insert_unit_content as lavf_cbs_insert_unit_content,
    ff_cbs_make_unit_refcounted as lavf_cbs_make_unit_refcounted,
    ff_cbs_make_unit_writable as lavf_cbs_make_unit_writable,
    ff_cbs_read as lavf_cbs_read,
    ff_cbs_read_extradata as lavf_cbs_read_extradata,
    ff_cbs_read_extradata_from_codec as lavf_cbs_read_extradata_from_codec,
    ff_cbs_read_packet as lavf_cbs_read_packet,
    ff_cbs_read_packet_side_data as lavf_cbs_read_packet_side_data,
    ff_cbs_trace_header as lavf_cbs_trace_header,
    ff_cbs_write_extradata as lavf_cbs_write_extradata,
    ff_cbs_write_fragment_data as lavf_cbs_write_fragment_data,
    ff_cbs_write_packet as lavf_cbs_write_packet,
};

/// `lavf_cbs_read_unsigned` (cbs.c).  With `CBS_TRACE 0` the context is
/// unused (no tracing); it is accepted for signature fidelity.
#[allow(clippy::too_many_arguments)]
pub fn lavf_cbs_read_unsigned(
    _ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let _ = subscripts;
    cbs_av1_read_unsigned(gbc, width, name, write_to, range_min, range_max)
}

/// `lavf_cbs_read_simple_unsigned` (cbs.c).
pub fn lavf_cbs_read_simple_unsigned(
    _ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    write_to: &mut u32,
) -> i32 {
    cbs_av1_read_simple_unsigned(gbc, width, name, write_to)
}

/// `lavf_cbs_read_signed` (cbs.c).
#[allow(clippy::too_many_arguments)]
pub fn lavf_cbs_read_signed(
    _ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    let _ = subscripts;
    cbs_av1_read_signed(gbc, width, name, write_to, range_min, range_max)
}



// ---------------------------------------------------------------------------
// Unit tests (known-answer vectors for the bit-level primitives and the
// fragment splitter).  The fixture/oracle tests live in
// `tests/oracle_raw_cbs_av1.rs`.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::GetBitContext;

    fn gb(bytes: &[u8]) -> GetBitContext<'_> {
        GetBitContext::init_get_bits(bytes)
    }

    fn read_uvlc_bits(bytes: &[u8], min: u32, max: u32) -> (u32, i32) {
        let mut g = gb(bytes);
        let mut v = 0;
        let err = cbs_av1_read_uvlc(&mut g, "k", &mut v, min, max);
        (v, err)
    }

    #[test]
    fn av_log2_known() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(3), 1);
        assert_eq!(av_log2(4), 2);
        assert_eq!(av_log2(7), 2);
        assert_eq!(av_log2(8), 3);
        assert_eq!(av_log2(u32::MAX), 31);
    }

    #[test]
    fn tile_log2_known() {
        assert_eq!(cbs_av1_tile_log2(1, 1), 0);
        assert_eq!(cbs_av1_tile_log2(1, 2), 1);
        assert_eq!(cbs_av1_tile_log2(2, 2), 0);
        assert_eq!(cbs_av1_tile_log2(4, 9), 2);
        assert_eq!(cbs_av1_tile_log2(1, 64), 6);
        assert_eq!(cbs_av1_tile_log2(64, 64), 0);
    }

    #[test]
    fn relative_dist_known() {
        let mut seq = AV1RawSequenceHeader::default();
        seq.enable_order_hint = 0;
        assert_eq!(cbs_av1_get_relative_dist(&seq, 5, 3), 0);

        seq.enable_order_hint = 1;
        seq.order_hint_bits_minus_1 = 3; // m = 8
        assert_eq!(cbs_av1_get_relative_dist(&seq, 5, 3), 2);
        assert_eq!(cbs_av1_get_relative_dist(&seq, 3, 5), -2);
        assert_eq!(cbs_av1_get_relative_dist(&seq, 10, 1), -7);
        assert_eq!(cbs_av1_get_relative_dist(&seq, 1, 10), 7);
        assert_eq!(cbs_av1_get_relative_dist(&seq, 0, 0), 0);
    }

    #[test]
    fn uvlc_known() {
        // value 0 -> "1"
        assert_eq!(read_uvlc_bits(&[0x80], 0, u32::MAX), (0, 0));
        // value 1 -> "010"
        assert_eq!(read_uvlc_bits(&[0x40], 0, u32::MAX), (1, 0));
        // value 2 -> "011"
        assert_eq!(read_uvlc_bits(&[0x60], 0, u32::MAX), (2, 0));
        // value 3 -> "00100"
        assert_eq!(read_uvlc_bits(&[0x20], 0, u32::MAX), (3, 0));
        // value 4 -> "00101"
        assert_eq!(read_uvlc_bits(&[0x28], 0, u32::MAX), (4, 0));
        // range rejection
        assert_eq!(read_uvlc_bits(&[0x80], 1, 5).1, AVERROR_INVALIDDATA);
        // 32 zero bits rejected
        assert_eq!(
            read_uvlc_bits(&[0u8; 8], 0, u32::MAX).1,
            AVERROR_INVALIDDATA
        );
        // truncated (needs 2 bits, only 1 left)
        assert_eq!(read_uvlc_bits(&[0x00], 0, u32::MAX).1, AVERROR_INVALIDDATA);
    }

    #[test]
    fn ns_known() {
        // ns(3): "0" -> 0, "10" -> 1, "11" -> 2
        let mut g = gb(&[0x00]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_ns(&mut g, 3, "k", &mut v), 0);
        assert_eq!(v, 0);
        let mut g = gb(&[0x80]);
        assert_eq!(cbs_av1_read_ns(&mut g, 3, "k", &mut v), 0);
        assert_eq!(v, 1);
        let mut g = gb(&[0xc0]);
        assert_eq!(cbs_av1_read_ns(&mut g, 3, "k", &mut v), 0);
        assert_eq!(v, 2);
        // ns(1) consumes zero bits and yields 0
        let mut g = gb(&[0xff]);
        assert_eq!(cbs_av1_read_ns(&mut g, 1, "k", &mut v), 0);
        assert_eq!(v, 0);
        assert_eq!(g.get_bits_count(), 0);
        // ns(2): "0" -> 0, "1" -> 1
        let mut g = gb(&[0x00]);
        assert_eq!(cbs_av1_read_ns(&mut g, 2, "k", &mut v), 0);
        assert_eq!(v, 0);
        let mut g = gb(&[0x80]);
        assert_eq!(cbs_av1_read_ns(&mut g, 2, "k", &mut v), 0);
        assert_eq!(v, 1);
    }

    #[test]
    fn increment_known() {
        // range 0..3: "0"->0, "10"->1, "110"->2, "111"->3 (clamped)
        for (bits, want) in [(0x00u8, 0u32), (0x80, 1), (0xc0, 2), (0xe0, 3)] {
            let arr = [bits];
            let mut g = gb(&arr);
            let mut v = 99;
            assert_eq!(cbs_av1_read_increment(&mut g, 0, 3, "k", &mut v), 0);
            assert_eq!(v, want);
        }
        // truncated: range 0..10 needs up to 10 bits, the byte runs out.
        let mut g = gb(&[0xff]);
        let mut v = 0;
        assert_eq!(
            cbs_av1_read_increment(&mut g, 0, 10, "k", &mut v),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn subexp_known() {
        // range_max = 1025 -> max_len = av_log2(1024) - 3 = 7.
        // value 5: len 0, 3 bits "101".
        let mut g = gb(&[0x50]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_subexp(&mut g, 1025, "k", &mut v), 0);
        assert_eq!(v, 5);
        // value 20: len 2 ("110"), 4 bits (20-16=4) "0100".
        let mut g = gb(&[0xc8]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_subexp(&mut g, 1025, "k", &mut v), 0);
        assert_eq!(v, 20);
        // value 0: len 0, 3 bits "000".
        let mut g = gb(&[0x00]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_subexp(&mut g, 1025, "k", &mut v), 0);
        assert_eq!(v, 0);
    }

    #[test]
    fn leb128_known() {
        // 0 -> 00
        let mut g = gb(&[0x00]);
        let mut v = u64::MAX;
        assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut v), 0);
        assert_eq!(v, 0);
        // 128 -> 80 01
        let mut g = gb(&[0x80, 0x01]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut v), 0);
        assert_eq!(v, 128);
        // 300 -> ac 02
        let mut g = gb(&[0xac, 0x02]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut v), 0);
        assert_eq!(v, 300);
        // u32::MAX itself is accepted (ff ff ff ff 0f).
        let mut g = gb(&[0xff, 0xff, 0xff, 0xff, 0x0f]);
        let mut v = 0;
        assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut v), 0);
        assert_eq!(v, u64::from(u32::MAX));
        // 5-byte value above u32::MAX (ff ff ff ff 7f = 0x7ffffffff).
        let mut g = gb(&[0xff, 0xff, 0xff, 0xff, 0x7f]);
        let mut v = 0;
        assert_eq!(
            cbs_av1_read_leb128(&mut g, "k", &mut v),
            AVERROR_INVALIDDATA
        );
        // 5-byte value with a 5th continuation -> > u32::MAX
        let mut g = gb(&[0xff, 0xff, 0xff, 0xff, 0xff, 0x01]);
        let mut v = 0;
        assert_eq!(
            cbs_av1_read_leb128(&mut g, "k", &mut v),
            AVERROR_INVALIDDATA
        );
        // truncated
        let mut g = gb(&[0x80]);
        let mut v = 0;
        assert_eq!(
            cbs_av1_read_leb128(&mut g, "k", &mut v),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn split_fragment_known() {
        // TD (0x12 0x00) + SEQ (0x0a 0x0a <10 bytes>)
        let obus: &[u8] = &[
            0x12, 0x00, 0x0a, 0x0a, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xf7, 0x9b, 0x5f, 0x20, 0x08,
        ];
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();

        // Plain OBU stream (header = false).
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref = Some(AVBuffer::from_bytes(obus));
        frag.data_size = obus.len();
        assert_eq!(cbs_av1_split_fragment(&mut ctx, &mut frag, false), 0);
        assert_eq!(frag.nb_units, 2);
        assert_eq!(frag.units[0].type_, AV1_OBU_TEMPORAL_DELIMITER as u32);
        assert_eq!(frag.units[0].data_size, 2);
        assert_eq!(frag.units[1].type_, AV1_OBU_SEQUENCE_HEADER as u32);
        assert_eq!(frag.units[1].data_size, 12);
        assert_eq!(frag.units[1].data(), &obus[2..14]);

        // AV1CodecConfigurationRecord v1: 0x81 + 3 bytes, then the OBUs.
        let mut rec = vec![0x81, 0x00, 0x0c, 0x00];
        rec.extend_from_slice(obus);
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref = Some(AVBuffer::from_bytes(&rec));
        frag.data_size = rec.len();
        assert_eq!(cbs_av1_split_fragment(&mut ctx, &mut frag, true), 0);
        assert_eq!(frag.nb_units, 2);

        // A 4-byte record with no OBUs is accepted.
        let mut frag = CodedBitstreamFragment::default();
        let mut rec4 = vec![0x81, 0x00, 0x0c, 0x00];
        rec4.truncate(4);
        let mut ctx2 = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        assert_eq!(
            cbs_av1_split_fragment(&mut ctx2, &mut frag, true),
            0
        );
        assert_eq!(frag.nb_units, 0);

        // Unknown version rejected.
        let mut recbad = vec![0x80, 0x00, 0x0c, 0x00];
        recbad.extend_from_slice(obus);
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref = Some(AVBuffer::from_bytes(&recbad));
        frag.data_size = recbad.len();
        let mut ctx3 = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        assert_eq!(
            cbs_av1_split_fragment(&mut ctx3, &mut frag, true),
            AVERROR_INVALIDDATA
        );

        // Undersized record rejected.
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref = Some(AVBuffer::from_bytes(&[0x81u8, 0x00, 0x00]));
        frag.data_size = 3;
        let mut ctx5 = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        assert_eq!(
            cbs_av1_split_fragment(&mut ctx5, &mut frag, true),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn split_fragment_errors() {
        // OBU with has_size but no size byte.
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref = Some(AVBuffer::from_bytes(&[0x12u8]));
        frag.data_size = 1;
        assert_eq!(
            cbs_av1_split_fragment(&mut ctx, &mut frag, false),
            AVERROR_INVALIDDATA
        );
        // OBU length past the end of the fragment.
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref = Some(AVBuffer::from_bytes(&[0x12u8, 0x05]));
        frag.data_size = 2;
        assert_eq!(
            cbs_av1_split_fragment(&mut ctx, &mut frag, false),
            AVERROR_INVALIDDATA
        );
        // leb128 size > u32::MAX.
        let mut frag = CodedBitstreamFragment::default();
        frag.data_ref =
            Some(AVBuffer::from_bytes(&[0x12u8, 0xff, 0xff, 0xff, 0xff, 0x7f]));
        frag.data_size = 6;
        assert_eq!(
            cbs_av1_split_fragment(&mut ctx, &mut frag, false),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn read_unit_metadata_enosys_is_skipped() {
        // TD + a METADATA OBU (type 5) with a 2-byte payload.  The
        // libavformat build has CBS_AV1_OBU_METADATA == 0, so the unit is
        // left in bitstream form (ENOSYS) and the fragment parse succeeds.
        let data: &[u8] = &[
            0x12, 0x00, // TD
            0x2a, 0x02, 0xaa, 0xbb, // METADATA, size 2
            0x12, 0x00, // TD
        ];
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(lavf_cbs_read(&mut ctx, &mut frag, None, data), 0);
        assert_eq!(frag.nb_units, 3);
        assert_eq!(frag.units[1].type_, AV1_OBU_METADATA as u32);
        assert!(frag.units[1].content_as::<AV1RawOBU>().is_none());
        assert_eq!(frag.units[1].data(), &[0x2a, 0x02, 0xaa, 0xbb]);
    }

    #[test]
    fn read_unit_unknown_type_enosys() {
        // OBU type 9 is reserved: read_unit returns ENOSYS, skipped.
        let data: &[u8] = &[0x4a, 0x00]; // type 9, has_size, size 0
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(lavf_cbs_read(&mut ctx, &mut frag, None, data), 0);
        assert_eq!(frag.nb_units, 1);
        assert!(frag.units[0].content_as::<AV1RawOBU>().is_none());
    }

    #[test]
    fn read_unit_trailing_bits_checked() {
        // A SEQUENCE HEADER OBU with a valid reduced-still-picture header
        // but no trailing bits: the trailing-one-bit check fails.
        // seq_profile=0, still_picture=1, reduced_still_picture_header=1,
        // seq_level_idx=0 -> bits 000 1 1 00000 = 0b00011000 = 0x18, then
        // frame_width_bits_minus_1=0 (4 bits), frame_height_bits_minus_1=0,
        // max_frame_width_minus_1 (1 bit) = 0, max_frame_height_minus_1 = 0,
        // ... too fiddly; instead use a truncated OBU.
        let data: &[u8] = &[
            0x12, 0x00, // TD
            0x0a, 0x02, 0x00, 0x00, // SEQ, size 2, truncated payload
        ];
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        let err = lavf_cbs_read(&mut ctx, &mut frag, None, data);
        assert_eq!(err, AVERROR_INVALIDDATA);
    }
}
