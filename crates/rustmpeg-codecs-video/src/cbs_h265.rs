//! Coded bitstream API for H.265 / HEVC — clean-room 1:1 Rust port of
//! FFmpeg release/9.1 `libavcodec/cbs_h265.c` and everything it pulls in:
//!
//! * `cbs_h265_syntax_template.c` — the VPS/SPS/PPS/slice-header/SEI
//!   syntax-element read/write pairs (included twice by the C file, once
//!   for reading and once for writing; here each pair is generated from a
//!   single body macro so the two directions cannot diverge).
//! * `cbs_h265.h` — the `H265Raw*` decomposed structures.
//! * `cbs_h2645.c` + `h2645_parse.c` — the shared H.264/H.265 NAL splitting,
//!   RBSP unescaping, Exp-Golomb helpers and fragment assembly.
//! * `cbs_sei.c` + `cbs_sei_syntax_template.c` + `sei.h` — the SEI message
//!   layer (common payload types plus the H.265-specific ones).
//! * `cbs.c` / `cbs.h` / `cbs_internal.h` — the core CodedBitstreamContext
//!   machinery (fragment read/write, unit content management).
//!
//! The crate's `cbs.rs` / `cbs_h2645.rs` / `cbs_sei.rs` stubs are not yet
//! ported, so the required subset of that infrastructure is embedded here,
//! self-contained.  Everything is safe Rust (`#![forbid(unsafe_code)]` in
//! lib.rs): no raw pointers, no `unsafe`.
//!
//! # Ownership model (differences forced by safe Rust)
//!
//! * C `void *content` / `AVBufferRef *content_ref` become
//!   [`H265Content`], an enum of `Arc<H265Raw*>`.  A unit's content and the
//!   context's parameter-set slots (`vps[]`/`sps[]`/`pps[]`) share the same
//!   `Arc`, exactly like the C RefStruct sharing; `Arc::ptr_eq` replaces the
//!   C pointer comparisons in `cbs_h265_replace_*`.
//! * C pointers into the input buffer (`unit->data`, `slice->data`,
//!   `nal->data`, SEI `data`/`extension_data`) become owned `Vec<u8>`
//!   copies.  The bytes are identical; only sharing is lost.
//! * `H265RawExtensionData.data`, `H265RawVPS.hrd_parameters` and the SEI
//!   payload buffers are `Vec<T>` (empty == C NULL).
//! * `PutBitContext` is the crate's growable writer, so the C fixed
//!   1 MB write buffer + `AVERROR(ENOSPC)` retry loop is replaced by
//!   automatic growth; `cbs_put_bits_left()` reports a huge bound so the
//!   C overflow checks never fire spuriously.  Output bytes are identical.
//! * Trace output (`trace_enable`, trace callbacks) is accepted but not
//!   ported: `ff_cbs_trace_header` is a no-op unless `trace_enable` is set,
//!   and even then only logs the header name.  Subscript arguments of the
//!   `us`/`ubs`/`flags`/... macros are evaluated but unused (they only feed
//!   tracing).
//! * `cbs_sei.c`'s H.274-only payload types (common film-grain /
//!   display-orientation / frame-field-info / decoded-picture-hash) are
//!   not reachable for H.265 (the H.265 type table shadows them) and are
//!   omitted.  The common `SEIRawDecodedPictureHash` is likewise omitted;
//!   H.265 uses `H265RawSEIDecodedPictureHash`.
//! * `ff_cbs_h2645_write_slice_data`'s `av_assert0(temp)` (C aborts on
//!   malformed all-zero slice data) and the C NULL-dereference paths for
//!   unset write-side buffers return `AVERROR_INVALIDDATA` instead.
//!
//! # API-surface limits (safe-Rust signatures)
//!
//! * `ff_cbs_init(codec_id)` returns the context by value; C's `log_ctx`
//!   is not modelled (av_log receives `None`).
//! * `ff_cbs_read_extradata` / `ff_cbs_read_packet` / `ff_cbs_read` take
//!   `&[u8]`; the C `AVBufferRef` sharing parameter is not modelled (the
//!   fragment always owns a copy).  `ff_cbs_read_extradata_from_codec`
//!   and `ff_cbs_read_packet_side_data` (which need `AVCodecContext` /
//!   `AVPacket` side data) are not ported.
//! * `ff_cbs_write_extradata` takes `&mut Vec<u8>` (the crate's
//!   `AVCodecParameters::extradata` type); `ff_cbs_write_packet` returns
//!   the assembled `Vec<u8>` instead of filling an `AVPacket`.
//! * `ff_cbs_insert_unit_content` / `ff_cbs_append_unit_data` take owned
//!   content / data instead of `void*` + `AVBufferRef`.
//! * `ff_cbs_sei_add_message` takes a `SeiPayload` value (C: `void
//!   *payload_data`); `ff_cbs_sei_find_message` returns `(unit_index,
//!   message_index)` instead of iterating a `SEIRawMessage**`.
//! * `ff_cbs_make_unit_writable` and the SEI message-list writer do
//!   copy-on-write when the content `Arc` is shared (C mutates in place).
//! * `cbs_h265_read_nal_unit` parses an owned copy of the unit data (C
//!   parses `unit->data` in place); the unit keeps its bitstream form.
//! * VVC / LCEVC NAL-header parsing in `ff_h2645_packet_split` returns
//!   `AVERROR_ENOSYS` (this module is H.265; the H.264 header path is
//!   included because the C function is shared).
//! * `cbs_h265_discarded_nal_unit` takes `skip: i32` (C `enum AVDiscard`);
//!   the crate's `rustmpeg-codec-core` models the same constants as i64.
//!
//! # Bit-exactness
//!
//! All integer math is a literal transcription: `wrapping_*` where C wraps
//! (e.g. Exp-Golomb length accumulation), truncating `as` casts where C
//! assigns `uint32_t` to narrower struct fields, and the exact upstream
//! range checks (`AVERROR_INVALIDDATA` on out-of-range values).  The
//! read/write macro pairs are generated from one body each, so a field
//! cannot be read in one direction and written differently in the other.

#![allow(unused_macros)]
#![allow(unused_variables)]
#![allow(unused_assignments)]
#![allow(unused_mut)]
#![allow(dead_code)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::return_self_not_must_use)]

use std::sync::Arc;

use rustmpeg_bitstream::{GetBitContext, GetByteContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC};
pub use rustmpeg_util::error::{AVERROR_BUG, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::char::av_log2;
use rustmpeg_util::log::{
    av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_VERBOSE, AV_LOG_WARNING,
};

// ---------------------------------------------------------------------------
// POSIX errno / AVERROR (libavutil/error.h).  The crate models these per
// module; the values below are the Linux errno numbers FFmpeg builds against.
// ---------------------------------------------------------------------------

const ENOENT: i32 = 2;
const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const ERANGE: i32 = 34;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const ENOSYS: i32 = 38;

pub const AVERROR_ENOENT: i32 = -ENOENT;
pub const AVERROR_EAGAIN: i32 = -EAGAIN;
pub const AVERROR_ENOMEM: i32 = -ENOMEM;
pub const AVERROR_ERANGE: i32 = -ERANGE;
pub const AVERROR_EINVAL: i32 = -EINVAL;
pub const AVERROR_ENOSPC: i32 = -ENOSPC;
pub const AVERROR_ENOSYS: i32 = -ENOSYS;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

// ---------------------------------------------------------------------------
// hevc/hevc.h — NAL unit types, slice types, table bounds.
// ---------------------------------------------------------------------------

pub const HEVC_NAL_TRAIL_N: u32 = 0;
pub const HEVC_NAL_TRAIL_R: u32 = 1;
pub const HEVC_NAL_TSA_N: u32 = 2;
pub const HEVC_NAL_TSA_R: u32 = 3;
pub const HEVC_NAL_STSA_N: u32 = 4;
pub const HEVC_NAL_STSA_R: u32 = 5;
pub const HEVC_NAL_RADL_N: u32 = 6;
pub const HEVC_NAL_RADL_R: u32 = 7;
pub const HEVC_NAL_RASL_N: u32 = 8;
pub const HEVC_NAL_RASL_R: u32 = 9;
pub const HEVC_NAL_VCL_N10: u32 = 10;
pub const HEVC_NAL_VCL_R11: u32 = 11;
pub const HEVC_NAL_VCL_N12: u32 = 12;
pub const HEVC_NAL_VCL_R13: u32 = 13;
pub const HEVC_NAL_VCL_N14: u32 = 14;
pub const HEVC_NAL_VCL_R15: u32 = 15;
pub const HEVC_NAL_BLA_W_LP: u32 = 16;
pub const HEVC_NAL_BLA_W_RADL: u32 = 17;
pub const HEVC_NAL_BLA_N_LP: u32 = 18;
pub const HEVC_NAL_IDR_W_RADL: u32 = 19;
pub const HEVC_NAL_IDR_N_LP: u32 = 20;
pub const HEVC_NAL_CRA_NUT: u32 = 21;
pub const HEVC_NAL_RSV_IRAP_VCL22: u32 = 22;
pub const HEVC_NAL_RSV_IRAP_VCL23: u32 = 23;
pub const HEVC_NAL_RSV_VCL24: u32 = 24;
pub const HEVC_NAL_RSV_VCL25: u32 = 25;
pub const HEVC_NAL_RSV_VCL26: u32 = 26;
pub const HEVC_NAL_RSV_VCL27: u32 = 27;
pub const HEVC_NAL_RSV_VCL28: u32 = 28;
pub const HEVC_NAL_RSV_VCL29: u32 = 29;
pub const HEVC_NAL_RSV_VCL30: u32 = 30;
pub const HEVC_NAL_RSV_VCL31: u32 = 31;
pub const HEVC_NAL_VPS: u32 = 32;
pub const HEVC_NAL_SPS: u32 = 33;
pub const HEVC_NAL_PPS: u32 = 34;
pub const HEVC_NAL_AUD: u32 = 35;
pub const HEVC_NAL_EOS_NUT: u32 = 36;
pub const HEVC_NAL_EOB_NUT: u32 = 37;
pub const HEVC_NAL_FD_NUT: u32 = 38;
pub const HEVC_NAL_SEI_PREFIX: u32 = 39;
pub const HEVC_NAL_SEI_SUFFIX: u32 = 40;
pub const HEVC_NAL_RSV_NVCL41: u32 = 41;
pub const HEVC_NAL_RSV_NVCL42: u32 = 42;
pub const HEVC_NAL_RSV_NVCL43: u32 = 43;
pub const HEVC_NAL_RSV_NVCL44: u32 = 44;
pub const HEVC_NAL_RSV_NVCL45: u32 = 45;
pub const HEVC_NAL_RSV_NVCL46: u32 = 46;
pub const HEVC_NAL_RSV_NVCL47: u32 = 47;
pub const HEVC_NAL_UNSPEC48: u32 = 48;
pub const HEVC_NAL_UNSPEC49: u32 = 49;
pub const HEVC_NAL_UNSPEC50: u32 = 50;
pub const HEVC_NAL_UNSPEC51: u32 = 51;
pub const HEVC_NAL_UNSPEC52: u32 = 52;
pub const HEVC_NAL_UNSPEC53: u32 = 53;
pub const HEVC_NAL_UNSPEC54: u32 = 54;
pub const HEVC_NAL_UNSPEC55: u32 = 55;
pub const HEVC_NAL_UNSPEC56: u32 = 56;
pub const HEVC_NAL_UNSPEC57: u32 = 57;
pub const HEVC_NAL_UNSPEC58: u32 = 58;
pub const HEVC_NAL_UNSPEC59: u32 = 59;
pub const HEVC_NAL_UNSPEC60: u32 = 60;
pub const HEVC_NAL_UNSPEC61: u32 = 61;
pub const HEVC_NAL_UNSPEC62: u32 = 62;
pub const HEVC_NAL_UNSPEC63: u32 = 63;

pub const HEVC_SLICE_B: u32 = 0;
pub const HEVC_SLICE_P: u32 = 1;
pub const HEVC_SLICE_I: u32 = 2;

// 7.4.3.1: vps_max_layers_minus1 is in [0, 62].
const HEVC_MAX_LAYERS: i32 = 63;
// 7.4.3.1: vps_max_sub_layers_minus1 is in [0, 6].
const HEVC_MAX_SUB_LAYERS: i32 = 7;
// 7.4.3.1: vps_num_layer_sets_minus1 is in [0, 1023].
const HEVC_MAX_LAYER_SETS: i32 = 1024;
const HEVC_MAX_LAYER_ID: i32 = 63;
const HEVC_MAX_NUH_LAYER_ID: i32 = 62;
// 7.4.2.1: vps_video_parameter_set_id is u(4).
const HEVC_MAX_VPS_COUNT: i32 = 16;
// 7.4.3.2.1: sps_seq_parameter_set_id is in [0, 15].
const HEVC_MAX_SPS_COUNT: i32 = 16;
// 7.4.3.3.1: pps_pic_parameter_set_id is in [0, 63].
const HEVC_MAX_PPS_COUNT: i32 = 64;
// A.4.2: MaxDpbSize is bounded above by 16.
const HEVC_MAX_DPB_SIZE: i32 = 16;
// 7.4.3.1: vps_max_dec_pic_buffering_minus1[i] is in [0, MaxDpbSize - 1].
const HEVC_MAX_REFS: i32 = HEVC_MAX_DPB_SIZE;
// 7.4.3.2.1: num_short_term_ref_pic_sets is in [0, 64].
const HEVC_MAX_SHORT_TERM_REF_PIC_SETS: i32 = 64;
// 7.4.3.2.1: num_long_term_ref_pics_sps is in [0, 32].
const HEVC_MAX_LONG_TERM_REF_PICS: i32 = 32;
// A.3: all profiles require that CtbLog2SizeY is in [4, 6].
const HEVC_MIN_LOG2_CTB_SIZE: i32 = 4;
const HEVC_MAX_LOG2_CTB_SIZE: i32 = 6;
// E.3.2: cpb_cnt_minus1[i] is in [0, 31].
const HEVC_MAX_CPB_CNT: i32 = 32;
// A.4.1: in table A.6 the highest level allows a MaxLumaPs of 35 651 584.
const HEVC_MAX_LUMA_PS: i32 = 35651584;
// A.4.1: pic_width_in_luma_samples and pic_height_in_luma_samples are
// constrained to be not greater than sqrt(MaxLumaPs * 8).  Hence height/
// width are bounded above by sqrt(8 * 35651584) = 16888.2 samples.
const HEVC_MAX_WIDTH: i32 = 16888;
const HEVC_MAX_HEIGHT: i32 = 16888;
// A.4.1: table A.6 allows at most 22 tile rows for any level.
const HEVC_MAX_TILE_ROWS: i32 = 22;
// A.4.1: table A.6 allows at most 20 tile columns for any level.
const HEVC_MAX_TILE_COLUMNS: i32 = 20;
// A.4.2: table A.6 allows at most 600 slice segments for any level.
const HEVC_MAX_SLICE_SEGMENTS: i32 = 600;
// 7.4.7.1: upper bound of (num_tile_columns_minus1 + 1) * PicHeightInCtbsY - 1.
const HEVC_MAX_ENTRY_POINT_OFFSETS: i32 = HEVC_MAX_TILE_COLUMNS * 135;
// A.3.7: Screen content coding extensions
const HEVC_MAX_PALETTE_PREDICTOR_SIZE: i32 = 128;

// ---------------------------------------------------------------------------
// sei.h — SEI payload types (common namespace between H.264/H.265/H.266).
// ---------------------------------------------------------------------------

pub const SEI_TYPE_BUFFERING_PERIOD: i32 = 0;
pub const SEI_TYPE_PIC_TIMING: i32 = 1;
pub const SEI_TYPE_PAN_SCAN_RECT: i32 = 2;
pub const SEI_TYPE_FILLER_PAYLOAD: i32 = 3;
pub const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: i32 = 4;
pub const SEI_TYPE_USER_DATA_UNREGISTERED: i32 = 5;
pub const SEI_TYPE_RECOVERY_POINT: i32 = 6;
pub const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: i32 = 19;
pub const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: i32 = 45;
pub const SEI_TYPE_DISPLAY_ORIENTATION: i32 = 47;
pub const SEI_TYPE_ACTIVE_PARAMETER_SETS: i32 = 129;
pub const SEI_TYPE_DECODED_PICTURE_HASH: i32 = 132;
pub const SEI_TYPE_TIME_CODE: i32 = 136;
pub const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: i32 = 137;
pub const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: i32 = 144;
pub const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: i32 = 147;
pub const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: i32 = 148;
pub const SEI_TYPE_ALPHA_CHANNEL_INFO: i32 = 165;
pub const SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO: i32 = 176;

// ---------------------------------------------------------------------------
// h2645_parse.h / avcodec.h — shared flags and discard levels.
// ---------------------------------------------------------------------------

const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;
const H2645_FLAG_USE_REF: i32 = 1 << 2;

/// `MAX_MBPAIR_SIZE` (h2645_parse.h).
const MAX_MBPAIR_SIZE: i32 = 256 * 1024;

/// `MAX_FRAGMENT_SEI_MESSAGES` (cbs_sei.c).
const MAX_FRAGMENT_SEI_MESSAGES: i32 = 1024;

// enum AVDiscard (libavcodec/avcodec.h) — i32 here for C enum parity.
pub const AVDISCARD_NONE: i32 = -16;
pub const AVDISCARD_DEFAULT: i32 = 0;
pub const AVDISCARD_NONREF: i32 = 8;
pub const AVDISCARD_BIDIR: i32 = 16;
pub const AVDISCARD_NONINTRA: i32 = 24;
pub const AVDISCARD_NONKEY: i32 = 32;
pub const AVDISCARD_ALL: i32 = 48;

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------

/// `MAX_UINT_BITS(length)` (cbs_internal.h): largest unsigned value in N bits.
#[inline]
const fn max_uint_bits(length: i32) -> u32 {
    debug_assert!(length >= 0 && length <= 32);
    ((1u64 << length) - 1) as u32
}

/// `MAX_INT_BITS(length)` (cbs_internal.h): largest signed value in N bits.
#[inline]
const fn max_int_bits(length: i32) -> i32 {
    debug_assert!(length >= 1 && length <= 32);
    ((1i64 << (length - 1)) - 1) as i32
}

/// `MIN_INT_BITS(length)` (cbs_internal.h): smallest signed value in N bits.
#[inline]
const fn min_int_bits(length: i32) -> i32 {
    debug_assert!(length >= 1 && length <= 32);
    (-(1i64 << (length - 1))) as i32
}

/// `ff_ctz` (libavutil/intmath.h) for a nonzero u8.
#[inline]
fn ff_ctz_u8(v: u8) -> i32 {
    debug_assert_ne!(v, 0);
    v.trailing_zeros() as i32
}

/// `put_bits_left(pbc)` for the growable PutBitContext: the writer never
/// runs out of space, so report a bound large enough that no C overflow
/// check (`put_bits_left(pbc) < width` etc.) can fire spuriously.
#[inline]
fn cbs_put_bits_left(_pbc: &PutBitContext) -> i32 {
    i32::MAX
}

/// `av_log(ctx->log_ctx, AV_LOG_ERROR, ...)` — the Rust av_log has no
/// va_list; format the message up front.  log_ctx is not modelled (None).
macro_rules! av_log_error {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_ERROR, &format!($($arg)*))
    };
}
macro_rules! av_log_warning {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_WARNING, &format!($($arg)*))
    };
}
macro_rules! av_log_verbose {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_VERBOSE, &format!($($arg)*))
    };
}

/// `cbs_h265_pic_size_in_ctbs` (cbs_h265.c, 7.4.3.2.1).
fn cbs_h265_pic_size_in_ctbs(sps: &H265RawSPS, width: &mut u32, height: &mut u32) {
    let ctb_log2_size_y = sps.log2_min_luma_coding_block_size_minus3 as i32 + 3
        + sps.log2_diff_max_min_luma_coding_block_size as i32;
    *width = (sps.pic_width_in_luma_samples as u32).div_ceil(1u32 << ctb_log2_size_y);
    *height = (sps.pic_height_in_luma_samples as u32).div_ceil(1u32 << ctb_log2_size_y);
}

// ---------------------------------------------------------------------------
// cbs_h265.h — H265Raw* decomposed structures.  Every field is pub and
// every struct derives Default (C av_mallocz zero-init), Clone, Debug,
// PartialEq, Eq so tests can compare decomposed streams.
// ---------------------------------------------------------------------------

/// `H265RawNALUnitHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H265RawNALUnitHeader {
    pub nal_unit_type: u8,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

/// `H265RawProfileTierLevel`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawProfileTierLevel {
    pub general_profile_space: u8,
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_profile_compatibility_flag: [u8; 32],
    pub general_progressive_source_flag: u8,
    pub general_interlaced_source_flag: u8,
    pub general_non_packed_constraint_flag: u8,
    pub general_frame_only_constraint_flag: u8,
    pub general_max_12bit_constraint_flag: u8,
    pub general_max_10bit_constraint_flag: u8,
    pub general_max_8bit_constraint_flag: u8,
    pub general_max_422chroma_constraint_flag: u8,
    pub general_max_420chroma_constraint_flag: u8,
    pub general_max_monochrome_constraint_flag: u8,
    pub general_intra_constraint_flag: u8,
    pub general_one_picture_only_constraint_flag: u8,
    pub general_lower_bit_rate_constraint_flag: u8,
    pub general_max_14bit_constraint_flag: u8,
    pub general_inbld_flag: u8,
    pub general_level_idc: u8,
    pub sub_layer_profile_present_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_level_present_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_profile_space: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_tier_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_profile_idc: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_profile_compatibility_flag: [[u8; 32]; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_progressive_source_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_interlaced_source_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_non_packed_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_frame_only_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_12bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_10bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_8bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_422chroma_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_420chroma_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_monochrome_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_intra_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_one_picture_only_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_lower_bit_rate_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_max_14bit_constraint_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_inbld_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sub_layer_level_idc: [u8; HEVC_MAX_SUB_LAYERS as usize],
}

/// `H265RawSubLayerHRDParameters`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSubLayerHRDParameters {
    pub bit_rate_value_minus1: [u32; HEVC_MAX_CPB_CNT as usize],
    pub cpb_size_value_minus1: [u32; HEVC_MAX_CPB_CNT as usize],
    pub cpb_size_du_value_minus1: [u32; HEVC_MAX_CPB_CNT as usize],
    pub bit_rate_du_value_minus1: [u32; HEVC_MAX_CPB_CNT as usize],
    pub cbr_flag: [u8; HEVC_MAX_CPB_CNT as usize],
}

/// `H265RawHRDParameters`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawHRDParameters {
    pub nal_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters_present_flag: u8,
    pub sub_pic_hrd_params_present_flag: u8,
    pub tick_divisor_minus2: u8,
    pub du_cpb_removal_delay_increment_length_minus1: u8,
    pub sub_pic_cpb_params_in_pic_timing_sei_flag: u8,
    pub dpb_output_delay_du_length_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub cpb_size_du_scale: u8,
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub au_cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub fixed_pic_rate_general_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub fixed_pic_rate_within_cvs_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub elemental_duration_in_tc_minus1: [u16; HEVC_MAX_SUB_LAYERS as usize],
    pub low_delay_hrd_flag: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub cpb_cnt_minus1: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub nal_sub_layer_hrd_parameters: [H265RawSubLayerHRDParameters; HEVC_MAX_SUB_LAYERS as usize],
    pub vcl_sub_layer_hrd_parameters: [H265RawSubLayerHRDParameters; HEVC_MAX_SUB_LAYERS as usize],
}

/// `H265RawVUI`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawVUI {
    pub aspect_ratio_info_present_flag: u8,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,
    pub overscan_info_present_flag: u8,
    pub overscan_appropriate_flag: u8,
    pub video_signal_type_present_flag: u8,
    pub video_format: u8,
    pub video_full_range_flag: u8,
    pub colour_description_present_flag: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub chroma_loc_info_present_flag: u8,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub neutral_chroma_indication_flag: u8,
    pub field_seq_flag: u8,
    pub frame_field_info_present_flag: u8,
    pub default_display_window_flag: u8,
    pub def_disp_win_left_offset: u16,
    pub def_disp_win_right_offset: u16,
    pub def_disp_win_top_offset: u16,
    pub def_disp_win_bottom_offset: u16,
    pub vui_timing_info_present_flag: u8,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub vui_poc_proportional_to_timing_flag: u8,
    pub vui_num_ticks_poc_diff_one_minus1: u32,
    pub vui_hrd_parameters_present_flag: u8,
    pub hrd_parameters: H265RawHRDParameters,
    pub bitstream_restriction_flag: u8,
    pub tiles_fixed_structure_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub restricted_ref_pic_lists_flag: u8,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
}

/// `H265RawExtensionData`.  C: `uint8_t *data; AVBufferRef *data_ref;
/// size_t bit_length;` — the buffer is owned here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawExtensionData {
    pub data: Vec<u8>,
    pub bit_length: usize,
}

/// `H265RawVPS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawVPS {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub vps_video_parameter_set_id: u8,
    pub vps_base_layer_internal_flag: u8,
    pub vps_base_layer_available_flag: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: u8,
    pub profile_tier_level: H265RawProfileTierLevel,
    pub vps_sub_layer_ordering_info_present_flag: u8,
    pub vps_max_dec_pic_buffering_minus1: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub vps_max_num_reorder_pics: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub vps_max_latency_increase_plus1: [u32; HEVC_MAX_SUB_LAYERS as usize],
    pub vps_max_layer_id: u8,
    pub vps_num_layer_sets_minus1: u16,
    pub layer_id_included_flag: [[u8; HEVC_MAX_LAYERS as usize]; HEVC_MAX_LAYER_SETS as usize],
    pub vps_timing_info_present_flag: u8,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_poc_proportional_to_timing_flag: u8,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub vps_num_hrd_parameters: u16,
    pub hrd_layer_set_idx: [u16; HEVC_MAX_LAYER_SETS as usize],
    pub cprms_present_flag: [u8; HEVC_MAX_LAYER_SETS as usize],
    pub hrd_parameters: Vec<H265RawHRDParameters>,
    pub vps_extension_flag: u8,
    pub extension_data: H265RawExtensionData,
}

/// `H265RawSTRefPicSet`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSTRefPicSet {
    pub inter_ref_pic_set_prediction_flag: u8,
    pub delta_idx_minus1: u8,
    pub delta_rps_sign: u8,
    pub abs_delta_rps_minus1: u16,
    pub used_by_curr_pic_flag: [u8; HEVC_MAX_REFS as usize],
    pub use_delta_flag: [u8; HEVC_MAX_REFS as usize],
    pub num_negative_pics: u8,
    pub num_positive_pics: u8,
    pub delta_poc_s0_minus1: [u16; HEVC_MAX_REFS as usize],
    pub used_by_curr_pic_s0_flag: [u8; HEVC_MAX_REFS as usize],
    pub delta_poc_s1_minus1: [u16; HEVC_MAX_REFS as usize],
    pub used_by_curr_pic_s1_flag: [u8; HEVC_MAX_REFS as usize],
}

/// `H265RawScalingList`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawScalingList {
    pub scaling_list_pred_mode_flag: [[u8; 6]; 4],
    pub scaling_list_pred_matrix_id_delta: [[u8; 6]; 4],
    pub scaling_list_dc_coef_minus8: [[i16; 6]; 4],
    pub scaling_list_delta_coeff: [[[i8; 64]; 6]; 4],
}

/// `H265RawSPS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawSPS {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_ext_or_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: u8,
    pub profile_tier_level: H265RawProfileTierLevel,
    pub sps_seq_parameter_set_id: u8,
    pub update_rep_format_flag: u8,
    pub sps_rep_format_idx: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: u8,
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    pub conformance_window_flag: u8,
    pub conf_win_left_offset: u16,
    pub conf_win_right_offset: u16,
    pub conf_win_top_offset: u16,
    pub conf_win_bottom_offset: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_sub_layer_ordering_info_present_flag: u8,
    pub sps_max_dec_pic_buffering_minus1: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sps_max_num_reorder_pics: [u8; HEVC_MAX_SUB_LAYERS as usize],
    pub sps_max_latency_increase_plus1: [u32; HEVC_MAX_SUB_LAYERS as usize],
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled_flag: u8,
    pub sps_infer_scaling_list_flag: u8,
    pub sps_scaling_list_ref_layer_id: u8,
    pub sps_scaling_list_data_present_flag: u8,
    pub scaling_list: H265RawScalingList,
    pub amp_enabled_flag: u8,
    pub sample_adaptive_offset_enabled_flag: u8,
    pub pcm_enabled_flag: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub st_ref_pic_set: [H265RawSTRefPicSet; HEVC_MAX_SHORT_TERM_REF_PIC_SETS as usize],
    pub long_term_ref_pics_present_flag: u8,
    pub num_long_term_ref_pics_sps: u8,
    pub lt_ref_pic_poc_lsb_sps: [u16; HEVC_MAX_LONG_TERM_REF_PICS as usize],
    pub used_by_curr_pic_lt_sps_flag: [u8; HEVC_MAX_LONG_TERM_REF_PICS as usize],
    pub sps_temporal_mvp_enabled_flag: u8,
    pub strong_intra_smoothing_enabled_flag: u8,
    pub vui_parameters_present_flag: u8,
    pub vui: H265RawVUI,
    pub sps_extension_present_flag: u8,
    pub sps_range_extension_flag: u8,
    pub sps_multilayer_extension_flag: u8,
    pub sps_3d_extension_flag: u8,
    pub sps_scc_extension_flag: u8,
    pub sps_extension_4bits: u8,
    pub extension_data: H265RawExtensionData,
    // Range extension.
    pub transform_skip_rotation_enabled_flag: u8,
    pub transform_skip_context_enabled_flag: u8,
    pub implicit_rdpcm_enabled_flag: u8,
    pub explicit_rdpcm_enabled_flag: u8,
    pub extended_precision_processing_flag: u8,
    pub intra_smoothing_disabled_flag: u8,
    pub high_precision_offsets_enabled_flag: u8,
    pub persistent_rice_adaptation_enabled_flag: u8,
    pub cabac_bypass_alignment_enabled_flag: u8,
    // Screen content coding extension.
    pub sps_curr_pic_ref_enabled_flag: u8,
    pub palette_mode_enabled_flag: u8,
    pub palette_max_size: u8,
    pub delta_palette_max_predictor_size: u8,
    pub sps_palette_predictor_initializer_present_flag: u8,
    pub sps_num_palette_predictor_initializer_minus1: u8,
    pub sps_palette_predictor_initializers: [[u16; 128]; 3],
    pub motion_vector_resolution_control_idc: u8,
    pub intra_boundary_filtering_disable_flag: u8,
    // Multilayer extension.
    pub inter_view_mv_vert_constraint_flag: u8,
}

/// `H265RawPPS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawPPS {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: u8,
    pub output_flag_present_flag: u8,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled_flag: u8,
    pub cabac_init_present_flag: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub constrained_intra_pred_flag: u8,
    pub transform_skip_enabled_flag: u8,
    pub cu_qp_delta_enabled_flag: u8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: u8,
    pub weighted_pred_flag: u8,
    pub weighted_bipred_flag: u8,
    pub transquant_bypass_enabled_flag: u8,
    pub tiles_enabled_flag: u8,
    pub entropy_coding_sync_enabled_flag: u8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub uniform_spacing_flag: u8,
    pub column_width_minus1: [u16; HEVC_MAX_TILE_COLUMNS as usize],
    pub row_height_minus1: [u16; HEVC_MAX_TILE_ROWS as usize],
    pub loop_filter_across_tiles_enabled_flag: u8,
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub deblocking_filter_control_present_flag: u8,
    pub deblocking_filter_override_enabled_flag: u8,
    pub pps_deblocking_filter_disabled_flag: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub pps_scaling_list_data_present_flag: u8,
    pub scaling_list: H265RawScalingList,
    pub lists_modification_present_flag: u8,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_segment_header_extension_present_flag: u8,
    pub pps_extension_present_flag: u8,
    pub pps_range_extension_flag: u8,
    pub pps_multilayer_extension_flag: u8,
    pub pps_3d_extension_flag: u8,
    pub pps_scc_extension_flag: u8,
    pub pps_extension_4bits: u8,
    pub extension_data: H265RawExtensionData,
    // Range extension.
    pub log2_max_transform_skip_block_size_minus2: u8,
    pub cross_component_prediction_enabled_flag: u8,
    pub chroma_qp_offset_list_enabled_flag: u8,
    pub diff_cu_chroma_qp_offset_depth: u8,
    pub chroma_qp_offset_list_len_minus1: u8,
    pub cb_qp_offset_list: [i8; 6],
    pub cr_qp_offset_list: [i8; 6],
    pub log2_sao_offset_scale_luma: u8,
    pub log2_sao_offset_scale_chroma: u8,
    // Screen content coding extension.
    pub pps_curr_pic_ref_enabled_flag: u8,
    pub residual_adaptive_colour_transform_enabled_flag: u8,
    pub pps_slice_act_qp_offsets_present_flag: u8,
    pub pps_act_y_qp_offset_plus5: i8,
    pub pps_act_cb_qp_offset_plus5: i8,
    pub pps_act_cr_qp_offset_plus3: i8,
    pub pps_palette_predictor_initializer_present_flag: u8,
    pub pps_num_palette_predictor_initializer: u8,
    pub monochrome_palette_flag: u8,
    pub luma_bit_depth_entry_minus8: u8,
    pub chroma_bit_depth_entry_minus8: u8,
    pub pps_palette_predictor_initializers: [[u16; 128]; 3],
    // Multilayer extension.
    pub poc_reset_info_present_flag: u8,
    pub pps_infer_scaling_list_flag: u8,
    pub pps_scaling_list_ref_layer_id: u8,
    pub num_ref_loc_offsets: u8,
    pub ref_loc_offset_layer_id: [u8; 64],
    pub scaled_ref_layer_offset_present_flag: [u8; 64],
    pub scaled_ref_layer_left_offset: [i16; 64],
    pub scaled_ref_layer_top_offset: [i16; 64],
    pub scaled_ref_layer_right_offset: [i16; 64],
    pub scaled_ref_layer_bottom_offset: [i16; 64],
    pub ref_region_offset_present_flag: [u8; 64],
    pub ref_region_left_offset: [i16; 64],
    pub ref_region_top_offset: [i16; 64],
    pub ref_region_right_offset: [i16; 64],
    pub ref_region_bottom_offset: [i16; 64],
    pub resample_phase_set_present_flag: [u8; 64],
    pub phase_hor_luma: [u8; 64],
    pub phase_ver_luma: [u8; 64],
    pub phase_hor_chroma_plus8: [u8; 64],
    pub phase_ver_chroma_plus8: [u8; 64],
    pub colour_mapping_enabled_flag: u8,
    pub num_cm_ref_layers_minus1: u8,
    pub cm_ref_layer_id: [u8; 62],
    pub cm_octant_depth: u8,
    pub cm_y_part_num_log2: u8,
    pub luma_bit_depth_cm_input_minus8: u8,
    pub chroma_bit_depth_cm_input_minus8: u8,
    pub luma_bit_depth_cm_output_minus8: u8,
    pub chroma_bit_depth_cm_output_minus8: u8,
    pub cm_res_quant_bits: u8,
    pub cm_delta_flc_bits_minus1: u8,
    pub cm_adapt_threshold_u_delta: i16,
    pub cm_adapt_threshold_v_delta: i16,
    pub split_octant_flag: [u8; 2],
    pub coded_res_flag: [[[[u8; 4]; 2]; 2]; 12],
    pub res_coeff_q: [[[[[u8; 3]; 4]; 2]; 2]; 12],
    pub res_coeff_s: [[[[[u32; 3]; 4]; 2]; 2]; 12],
    pub res_coeff_r: [[[[[u8; 3]; 4]; 2]; 2]; 12],
}

/// `H265RawAUD`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawAUD {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub pic_type: u8,
}

/// `H265RawSliceHeader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawSliceHeader {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub first_slice_segment_in_pic_flag: u8,
    pub no_output_of_prior_pics_flag: u8,
    pub slice_pic_parameter_set_id: u8,
    pub dependent_slice_segment_flag: u8,
    pub slice_segment_address: u16,
    pub slice_reserved_flag: [u8; 8],
    pub slice_type: u8,
    pub pic_output_flag: u8,
    pub colour_plane_id: u8,
    pub slice_pic_order_cnt_lsb: u16,
    pub short_term_ref_pic_set_sps_flag: u8,
    pub short_term_ref_pic_set: H265RawSTRefPicSet,
    pub short_term_ref_pic_set_idx: u8,
    pub num_long_term_sps: u8,
    pub num_long_term_pics: u8,
    pub lt_idx_sps: [u8; HEVC_MAX_REFS as usize],
    pub poc_lsb_lt: [u8; HEVC_MAX_REFS as usize],
    pub used_by_curr_pic_lt_flag: [u8; HEVC_MAX_REFS as usize],
    pub delta_poc_msb_present_flag: [u8; HEVC_MAX_REFS as usize],
    pub delta_poc_msb_cycle_lt: [u32; HEVC_MAX_REFS as usize],
    pub slice_temporal_mvp_enabled_flag: u8,
    pub slice_sao_luma_flag: u8,
    pub slice_sao_chroma_flag: u8,
    pub num_ref_idx_active_override_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub ref_pic_list_modification_flag_l0: u8,
    pub list_entry_l0: [u8; HEVC_MAX_REFS as usize],
    pub ref_pic_list_modification_flag_l1: u8,
    pub list_entry_l1: [u8; HEVC_MAX_REFS as usize],
    pub mvd_l1_zero_flag: u8,
    pub cabac_init_flag: u8,
    pub collocated_from_l0_flag: u8,
    pub collocated_ref_idx: u8,
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub luma_weight_l0_flag: [u8; HEVC_MAX_REFS as usize],
    pub chroma_weight_l0_flag: [u8; HEVC_MAX_REFS as usize],
    pub delta_luma_weight_l0: [i8; HEVC_MAX_REFS as usize],
    pub luma_offset_l0: [i16; HEVC_MAX_REFS as usize],
    pub delta_chroma_weight_l0: [[i8; 2]; HEVC_MAX_REFS as usize],
    pub chroma_offset_l0: [[i16; 2]; HEVC_MAX_REFS as usize],
    pub luma_weight_l1_flag: [u8; HEVC_MAX_REFS as usize],
    pub chroma_weight_l1_flag: [u8; HEVC_MAX_REFS as usize],
    pub delta_luma_weight_l1: [i8; HEVC_MAX_REFS as usize],
    pub luma_offset_l1: [i16; HEVC_MAX_REFS as usize],
    pub delta_chroma_weight_l1: [[i8; 2]; HEVC_MAX_REFS as usize],
    pub chroma_offset_l1: [[i16; 2]; HEVC_MAX_REFS as usize],
    pub five_minus_max_num_merge_cand: u8,
    pub use_integer_mv_flag: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_act_y_qp_offset: i8,
    pub slice_act_cb_qp_offset: i8,
    pub slice_act_cr_qp_offset: i8,
    pub cu_chroma_qp_offset_enabled_flag: u8,
    pub deblocking_filter_override_flag: u8,
    pub slice_deblocking_filter_disabled_flag: u8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub slice_loop_filter_across_slices_enabled_flag: u8,
    pub num_entry_point_offsets: u16,
    pub offset_len_minus1: u8,
    pub entry_point_offset_minus1: [u32; HEVC_MAX_ENTRY_POINT_OFFSETS as usize],
    pub slice_segment_header_extension_length: u16,
    pub slice_segment_header_extension_data_byte: [u8; 256],
}

/// `H265RawSlice`.  C: `uint8_t *data; AVBufferRef *data_ref; size_t
/// data_size; int data_bit_start;` — the data is an owned copy of the
/// slice-data tail of the NAL unit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSlice {
    pub header: H265RawSliceHeader,
    pub data: Vec<u8>,
    pub data_size: usize,
    pub data_bit_start: i32,
}

/// `H265RawSEIBufferingPeriod`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEIBufferingPeriod {
    pub bp_seq_parameter_set_id: u8,
    pub irap_cpb_params_present_flag: u8,
    pub cpb_delay_offset: u32,
    pub dpb_delay_offset: u32,
    pub concatenation_flag: u8,
    pub au_cpb_removal_delay_delta_minus1: u32,
    pub nal_initial_cpb_removal_delay: [u32; HEVC_MAX_CPB_CNT as usize],
    pub nal_initial_cpb_removal_offset: [u32; HEVC_MAX_CPB_CNT as usize],
    pub nal_initial_alt_cpb_removal_delay: [u32; HEVC_MAX_CPB_CNT as usize],
    pub nal_initial_alt_cpb_removal_offset: [u32; HEVC_MAX_CPB_CNT as usize],
    pub vcl_initial_cpb_removal_delay: [u32; HEVC_MAX_CPB_CNT as usize],
    pub vcl_initial_cpb_removal_offset: [u32; HEVC_MAX_CPB_CNT as usize],
    pub vcl_initial_alt_cpb_removal_delay: [u32; HEVC_MAX_CPB_CNT as usize],
    pub vcl_initial_alt_cpb_removal_offset: [u32; HEVC_MAX_CPB_CNT as usize],
    pub use_alt_cpb_params_flag: u8,
}

/// `H265RawSEIPicTiming`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawSEIPicTiming {
    pub pic_struct: u8,
    pub source_scan_type: u8,
    pub duplicate_flag: u8,
    pub au_cpb_removal_delay_minus1: u32,
    pub pic_dpb_output_delay: u32,
    pub pic_dpb_output_du_delay: u32,
    pub num_decoding_units_minus1: u16,
    pub du_common_cpb_removal_delay_flag: u8,
    pub du_common_cpb_removal_delay_increment_minus1: u32,
    pub num_nalus_in_du_minus1: [u16; HEVC_MAX_SLICE_SEGMENTS as usize],
    pub du_cpb_removal_delay_increment_minus1: [u32; HEVC_MAX_SLICE_SEGMENTS as usize],
}

/// `H265RawSEIPanScanRect`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEIPanScanRect {
    pub pan_scan_rect_id: u32,
    pub pan_scan_rect_cancel_flag: u8,
    pub pan_scan_cnt_minus1: u8,
    pub pan_scan_rect_left_offset: [i32; 3],
    pub pan_scan_rect_right_offset: [i32; 3],
    pub pan_scan_rect_top_offset: [i32; 3],
    pub pan_scan_rect_bottom_offset: [i32; 3],
    pub pan_scan_rect_persistence_flag: u16,
}

/// `H265RawSEIRecoveryPoint`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEIRecoveryPoint {
    pub recovery_poc_cnt: i16,
    pub exact_match_flag: u8,
    pub broken_link_flag: u8,
}

/// `H265RawFilmGrainCharacteristics`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawFilmGrainCharacteristics {
    pub film_grain_characteristics_cancel_flag: u8,
    pub film_grain_model_id: u8,
    pub separate_colour_description_present_flag: u8,
    pub film_grain_bit_depth_luma_minus8: u8,
    pub film_grain_bit_depth_chroma_minus8: u8,
    pub film_grain_full_range_flag: u8,
    pub film_grain_colour_primaries: u8,
    pub film_grain_transfer_characteristics: u8,
    pub film_grain_matrix_coeffs: u8,
    pub blending_mode_id: u8,
    pub log2_scale_factor: u8,
    pub comp_model_present_flag: [u8; 3],
    pub num_intensity_intervals_minus1: [u8; 3],
    pub num_model_values_minus1: [u8; 3],
    pub intensity_interval_lower_bound: [[u8; 256]; 3],
    pub intensity_interval_upper_bound: [[u8; 256]; 3],
    pub comp_model_value: [[[i16; 6]; 256]; 3],
    pub film_grain_characteristics_persistence_flag: u8,
}

/// `H265RawSEIDisplayOrientation`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEIDisplayOrientation {
    pub display_orientation_cancel_flag: u8,
    pub hor_flip: u8,
    pub ver_flip: u8,
    pub anticlockwise_rotation: u16,
    pub display_orientation_repetition_period: u16,
    pub display_orientation_persistence_flag: u8,
}

/// `H265RawSEIActiveParameterSets`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H265RawSEIActiveParameterSets {
    pub active_video_parameter_set_id: u8,
    pub self_contained_cvs_flag: u8,
    pub no_parameter_set_update_flag: u8,
    pub num_sps_ids_minus1: u8,
    pub active_seq_parameter_set_id: [u8; HEVC_MAX_SPS_COUNT as usize],
    pub layer_sps_idx: [u8; HEVC_MAX_LAYERS as usize],
}

/// `H265RawSEIDecodedPictureHash`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEIDecodedPictureHash {
    pub hash_type: u8,
    pub picture_md5: [[u8; 16]; 3],
    pub picture_crc: [u16; 3],
    pub picture_checksum: [u32; 3],
}

/// `H265RawSEITimeCode`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEITimeCode {
    pub num_clock_ts: u8,
    pub clock_timestamp_flag: [u8; 3],
    pub units_field_based_flag: [u8; 3],
    pub counting_type: [u8; 3],
    pub full_timestamp_flag: [u8; 3],
    pub discontinuity_flag: [u8; 3],
    pub cnt_dropped_flag: [u8; 3],
    pub n_frames: [u16; 3],
    pub seconds_value: [u8; 3],
    pub minutes_value: [u8; 3],
    pub hours_value: [u8; 3],
    pub seconds_flag: [u8; 3],
    pub minutes_flag: [u8; 3],
    pub hours_flag: [u8; 3],
    pub time_offset_length: [u8; 3],
    pub time_offset_value: [i32; 3],
}

/// `H265RawSEIAlphaChannelInfo`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEIAlphaChannelInfo {
    pub alpha_channel_cancel_flag: u8,
    pub alpha_channel_use_idc: u8,
    pub alpha_channel_bit_depth_minus8: u8,
    pub alpha_transparent_value: u16,
    pub alpha_opaque_value: u16,
    pub alpha_channel_incr_flag: u8,
    pub alpha_channel_clip_flag: u8,
    pub alpha_channel_clip_type_flag: u8,
}

/// `H265RawSEI3DReferenceDisplaysInfo`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEI3DReferenceDisplaysInfo {
    pub prec_ref_display_width: u8,
    pub ref_viewing_distance_flag: u8,
    pub prec_ref_viewing_dist: u8,
    pub num_ref_displays_minus1: u8,
    pub left_view_id: [u16; 32],
    pub right_view_id: [u16; 32],
    pub exponent_ref_display_width: [u8; 32],
    pub mantissa_ref_display_width: [u8; 32],
    pub exponent_ref_viewing_distance: [u8; 32],
    pub mantissa_ref_viewing_distance: [u8; 32],
    pub additional_shift_present_flag: [u8; 32],
    pub num_sample_shift_plus512: [u16; 32],
    pub three_dimensional_reference_displays_extension_flag: u8,
}

/// `H265RawFiller`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawFiller {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub filler_size: u32,
}

// ---------------------------------------------------------------------------
// cbs_sei.h — SEI raw structures (common types reachable from H.265).
// ---------------------------------------------------------------------------

/// `SEIRawFillerPayload`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawFillerPayload {
    pub payload_size: u32,
}

/// `SEIRawUserDataRegistered`.  C: `uint8_t *data; uint8_t *data_ref;
/// size_t data_length;` — `data` holds the payload bytes after the country
/// code (C advances the pointer past them on read; equivalent view).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataRegistered {
    pub itu_t_t35_country_code: u8,
    pub itu_t_t35_country_code_extension_byte: u8,
    pub data: Vec<u8>,
    pub data_length: usize,
}

/// `SEIRawUserDataUnregistered`.  `data` holds the payload bytes after the
/// 16-byte UUID.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataUnregistered {
    pub uuid_iso_iec_11578: [u8; 16],
    pub data: Vec<u8>,
    pub data_length: usize,
}

/// `SEIRawFramePackingArrangement`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawFramePackingArrangement {
    pub fp_arrangement_id: u32,
    pub fp_arrangement_cancel_flag: u8,
    pub fp_arrangement_type: u8,
    pub fp_quincunx_sampling_flag: u8,
    pub fp_content_interpretation_type: u8,
    pub fp_spatial_flipping_flag: u8,
    pub fp_frame0_flipped_flag: u8,
    pub fp_field_views_flag: u8,
    pub fp_current_frame_is_frame0_flag: u8,
    pub fp_frame0_self_contained_flag: u8,
    pub fp_frame1_self_contained_flag: u8,
    pub fp_frame0_grid_position_x: u8,
    pub fp_frame0_grid_position_y: u8,
    pub fp_frame1_grid_position_x: u8,
    pub fp_frame1_grid_position_y: u8,
    pub fp_arrangement_persistence_flag: u8,
    pub fp_upsampled_aspect_ratio_flag: u8,
}

/// `SEIRawMasteringDisplayColourVolume`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawMasteringDisplayColourVolume {
    pub display_primaries_x: [u16; 3],
    pub display_primaries_y: [u16; 3],
    pub white_point_x: u16,
    pub white_point_y: u16,
    pub max_display_mastering_luminance: u32,
    pub min_display_mastering_luminance: u32,
}

/// `SEIRawContentLightLevelInfo`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawContentLightLevelInfo {
    pub max_content_light_level: u16,
    pub max_pic_average_light_level: u16,
}

/// `SEIRawAlternativeTransferCharacteristics`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawAlternativeTransferCharacteristics {
    pub preferred_transfer_characteristics: u8,
}

/// `SEIRawAmbientViewingEnvironment`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawAmbientViewingEnvironment {
    pub ambient_illuminance: u32,
    pub ambient_light_x: u16,
    pub ambient_light_y: u16,
}

/// `SEIRawMessage`.  C `void *payload` becomes [`SeiPayload`];
/// `payload_ref`/`extension_data` (RefStruct refs) are owned here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawMessage {
    pub payload_type: u32,
    pub payload_size: u32,
    pub payload: Option<SeiPayload>,
    pub extension_data: Vec<u8>,
    pub extension_bit_length: usize,
}

/// `SEIRawMessageList`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawMessageList {
    pub messages: Vec<SEIRawMessage>,
}

/// `SEIMessageState`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIMessageState {
    pub payload_type: u32,
    pub payload_size: u32,
    pub extension_present: u8,
}

/// `SEIMessageTypeDescriptor`.  The read/write function pointers of C are
/// replaced by dispatch on [`SeiPayload`]; `prefix`/`suffix` are metadata
/// only (not consulted by the H.265 read/write path, same as C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SEIMessageTypeDescriptor {
    pub type_: i32,
    pub prefix: u8,
    pub suffix: u8,
}

/// Decomposed payload of an SEI message.  The variant is determined by the
/// payload type (see [`ff_cbs_sei_find_type`]); `Unknown` holds the raw
/// bytes of a payload type with no descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeiPayload {
    Unknown(Vec<u8>),
    // H.265-specific (ff_cbs_sei_h265_types).
    BufferingPeriod(H265RawSEIBufferingPeriod),
    PicTiming(H265RawSEIPicTiming),
    PanScanRect(H265RawSEIPanScanRect),
    RecoveryPoint(H265RawSEIRecoveryPoint),
    FilmGrainCharacteristics(H265RawFilmGrainCharacteristics),
    DisplayOrientation(H265RawSEIDisplayOrientation),
    ActiveParameterSets(H265RawSEIActiveParameterSets),
    DecodedPictureHash(H265RawSEIDecodedPictureHash),
    TimeCode(H265RawSEITimeCode),
    AlphaChannelInfo(H265RawSEIAlphaChannelInfo),
    ThreeDimensionalReferenceDisplaysInfo(H265RawSEI3DReferenceDisplaysInfo),
    // Common (cbs_sei_common_types).
    FillerPayload(SEIRawFillerPayload),
    UserDataRegistered(SEIRawUserDataRegistered),
    UserDataUnregistered(SEIRawUserDataUnregistered),
    FramePackingArrangement(SEIRawFramePackingArrangement),
    MasteringDisplayColourVolume(SEIRawMasteringDisplayColourVolume),
    ContentLightLevelInfo(SEIRawContentLightLevelInfo),
    AlternativeTransferCharacteristics(SEIRawAlternativeTransferCharacteristics),
    AmbientViewingEnvironment(SEIRawAmbientViewingEnvironment),
}

impl Default for SeiPayload {
    fn default() -> Self {
        SeiPayload::Unknown(Vec::new())
    }
}

/// `H265RawSEI`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H265RawSEI {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub message_list: SEIRawMessageList,
}

// ---------------------------------------------------------------------------
// cbs.h / cbs_internal.h — core CodedBitstream types.
// ---------------------------------------------------------------------------

/// Decomposed content of a unit (C `void *content` + `void *content_ref`).
/// The unit and the context's parameter-set slots share the same `Arc`.
#[derive(Debug, Clone)]
pub enum H265Content {
    Vps(Arc<H265RawVPS>),
    Sps(Arc<H265RawSPS>),
    Pps(Arc<H265RawPPS>),
    Slice(Arc<H265RawSlice>),
    Aud(Arc<H265RawAUD>),
    Filler(Arc<H265RawFiller>),
    Sei(Arc<H265RawSEI>),
}

impl H265Content {
    /// Zero-initialized content for a unit type, or None where C's
    /// `cbs_find_unit_type_desc` returns NULL (AVERROR_ENOSYS).
    fn for_type(type_: u32) -> Option<H265Content> {
        match type_ {
            HEVC_NAL_VPS => Some(H265Content::Vps(Arc::new(H265RawVPS::default()))),
            HEVC_NAL_SPS => Some(H265Content::Sps(Arc::new(H265RawSPS::default()))),
            HEVC_NAL_PPS => Some(H265Content::Pps(Arc::new(H265RawPPS::default()))),
            HEVC_NAL_AUD => Some(H265Content::Aud(Arc::new(H265RawAUD::default()))),
            HEVC_NAL_FD_NUT => Some(H265Content::Filler(Arc::new(H265RawFiller::default()))),
            HEVC_NAL_TRAIL_N..=HEVC_NAL_RASL_R => {
                Some(H265Content::Slice(Arc::new(H265RawSlice::default())))
            }
            HEVC_NAL_BLA_W_LP..=HEVC_NAL_CRA_NUT => {
                Some(H265Content::Slice(Arc::new(H265RawSlice::default())))
            }
            HEVC_NAL_SEI_PREFIX | HEVC_NAL_SEI_SUFFIX => {
                Some(H265Content::Sei(Arc::new(H265RawSEI::default())))
            }
            _ => None,
        }
    }
}

/// `CodedBitstreamUnit` (cbs.h).  C `uint8_t *data` + `data_size` become an
/// owned `Vec<u8>`; `data_size` mirrors `data.len()`.
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamUnit {
    pub r#type: u32,
    pub data: Vec<u8>,
    pub data_size: usize,
    pub data_bit_padding: usize,
    pub content: Option<H265Content>,
}

impl CodedBitstreamUnit {
    /// Set the bitstream form (data_size mirrors data.len()).
    fn set_data(&mut self, data: Vec<u8>) {
        self.data_size = data.len();
        self.data = data;
    }
}

/// `CodedBitstreamFragment` (cbs.h).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamFragment {
    pub data: Vec<u8>,
    pub data_size: usize,
    pub data_bit_padding: usize,
    pub units: Vec<CodedBitstreamUnit>,
}

/// `CodedBitstreamH2645Context` (cbs_h2645.h).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamH2645Context {
    pub mp4: bool,
    pub nal_length_size: i32,
    pub read_packet: H2645Packet,
    pub nb_sei_messages: i32,
}

/// `CodedBitstreamH265Context` (cbs_h265.h).
#[derive(Debug, Clone)]
pub struct CodedBitstreamH265Context {
    pub common: CodedBitstreamH2645Context,
    pub vps: [Option<Arc<H265RawVPS>>; HEVC_MAX_VPS_COUNT as usize],
    pub sps: [Option<Arc<H265RawSPS>>; HEVC_MAX_SPS_COUNT as usize],
    pub pps: [Option<Arc<H265RawPPS>>; HEVC_MAX_PPS_COUNT as usize],
    pub active_vps: Option<Arc<H265RawVPS>>,
    pub active_sps: Option<Arc<H265RawSPS>>,
    pub active_pps: Option<Arc<H265RawPPS>>,
}

/// `CodedBitstreamContext` (cbs.h), H.265-specialized: the C `void
/// *priv_data` is the concrete [`CodedBitstreamH265Context`] and `codec` is
/// fixed to `ff_cbs_type_h265`.
#[derive(Debug, Default)]
pub struct CodedBitstreamContext {
    /// C `void *log_ctx` — not modelled (av_log receives None).
    pub log_ctx: Option<Box<dyn std::any::Any + Send + Sync>>,
    pub decompose_unit_types: Option<Vec<u32>>,
    pub trace_enable: bool,
    pub trace_level: i32,
    pub priv_data: CodedBitstreamH265Context,
    pub write_buffer: Vec<u8>,
    pub write_buffer_size: usize,
}

/// `CBS_CONTENT_TYPE_INTERNAL_REFS` / `CBS_CONTENT_TYPE_COMPLEX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbsContentType {
    InternalRefs,
    Complex,
}

const CBS_UNIT_TYPE_RANGE: i32 = -1;
const CBS_MAX_LIST_UNIT_TYPES: usize = 3;

/// `CodedBitstreamUnitTypeDescriptor` (cbs_internal.h), simplified: the
/// ref-offset machinery is not needed because content is a concrete enum.
#[derive(Debug, Clone, Copy)]
pub struct CodedBitstreamUnitTypeDescriptor {
    pub nb_unit_types: i32,
    pub unit_type_list: [u32; CBS_MAX_LIST_UNIT_TYPES],
    pub range_start: u32,
    pub range_end: u32,
    pub content_type: CbsContentType,
    pub content_size: usize,
}

/// `cbs_h265_unit_types[]` (cbs_h265.c).
pub static FF_CBS_H265_UNIT_TYPES: [CodedBitstreamUnitTypeDescriptor; 9] = [
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [HEVC_NAL_VPS, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawVPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [HEVC_NAL_SPS, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawSPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [HEVC_NAL_PPS, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawPPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [HEVC_NAL_AUD, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawAUD>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [HEVC_NAL_FD_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawFiller>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: CBS_UNIT_TYPE_RANGE,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: HEVC_NAL_TRAIL_N,
        range_end: HEVC_NAL_RASL_R,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawSlice>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: CBS_UNIT_TYPE_RANGE,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: HEVC_NAL_BLA_W_LP,
        range_end: HEVC_NAL_CRA_NUT,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H265RawSlice>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 2,
        unit_type_list: [HEVC_NAL_SEI_PREFIX, HEVC_NAL_SEI_SUFFIX, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::Complex,
        content_size: std::mem::size_of::<H265RawSEI>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 0,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: 0,
    },
];

/// `CodedBitstreamType` (cbs_internal.h) — the `ff_cbs_type_h265` vtable.
#[derive(Debug, Clone, Copy)]
pub struct CodedBitstreamType {
    pub codec_id: i32,
    pub priv_data_size: usize,
    pub split_fragment: fn(&mut CodedBitstreamContext, &mut CodedBitstreamFragment, bool) -> Result<(), i32>,
    pub read_unit: fn(&mut CodedBitstreamContext, &mut CodedBitstreamUnit) -> Result<(), i32>,
    pub write_unit: fn(&mut CodedBitstreamContext, &mut CodedBitstreamUnit, &mut PutBitContext) -> Result<(), i32>,
    pub discarded_unit: fn(&CodedBitstreamContext, &CodedBitstreamUnit, i32) -> bool,
    pub assemble_fragment: fn(&mut CodedBitstreamContext, &mut CodedBitstreamFragment) -> Result<(), i32>,
    pub flush: fn(&mut CodedBitstreamContext),
    pub close: fn(&mut CodedBitstreamContext),
}

// ---------------------------------------------------------------------------
// cbs.c / cbs_h2645.c — low-level syntax-element read/write helpers.
// ---------------------------------------------------------------------------

/// `ff_cbs_read_unsigned` (cbs.c).  Ranges arrive as i64 so that C's
/// uint32_t/int32_t range expressions (including `UINT32_MAX`) transcribe
/// without literal-inference ambiguity; they are truncated to the C width
/// inside, exactly like the C uint32_t parameters.
pub fn cbs_read_unsigned(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    width: i32,
    name: &str,
    range_min: i64,
    range_max: i64,
) -> Result<u32, i32> {
    debug_assert!(width > 0 && width <= 32);

    if gbc.bits_left() < width {
        av_log_error!("Invalid value at {}: bitstream ended.\n", name);
        return Err(AVERROR_INVALIDDATA);
    }

    let value = gbc.get_bits_long(width);

    let range_min = range_min as u32;
    let range_max = range_max as u32;
    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(value)
}

/// `ff_cbs_read_simple_unsigned` (cbs.c).
pub fn cbs_read_simple_unsigned(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    width: i32,
    name: &str,
) -> Result<u32, i32> {
    cbs_read_unsigned(ctx, gbc, width, name, 0, u32::MAX as i64)
}

/// `ff_cbs_write_unsigned` (cbs.c).
pub fn cbs_write_unsigned(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    value: u32,
    range_min: i64,
    range_max: i64,
) -> Result<(), i32> {
    debug_assert!(width > 0 && width <= 32);

    let range_min = range_min as u32;
    let range_max = range_max as u32;
    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    if cbs_put_bits_left(pbc) < width {
        return Err(AVERROR_ENOSPC);
    }

    pbc.put_bits63(width, value as u64);

    Ok(())
}

/// `ff_cbs_write_simple_unsigned` (cbs.c).
pub fn cbs_write_simple_unsigned(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    value: u32,
) -> Result<(), i32> {
    cbs_write_unsigned(ctx, pbc, width, name, value, 0, max_uint_bits(width) as i64)
}

/// `ff_cbs_read_signed` (cbs.c).
pub fn cbs_read_signed(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    width: i32,
    name: &str,
    range_min: i32,
    range_max: i32,
) -> Result<i32, i32> {
    debug_assert!(width > 0 && width <= 32);

    if gbc.bits_left() < width {
        av_log_error!("Invalid value at {}: bitstream ended.\n", name);
        return Err(AVERROR_INVALIDDATA);
    }

    let value = gbc.get_sbits(width);

    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(value)
}

/// `ff_cbs_write_signed` (cbs.c).
pub fn cbs_write_signed(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> Result<(), i32> {
    debug_assert!(width > 0 && width <= 32);

    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    if cbs_put_bits_left(pbc) < width {
        return Err(AVERROR_ENOSPC);
    }

    // C: put_bits63(pbc, width, zero_extend(value, width)).  zero_extend
    // masks to width bits, which put_bits63 does anyway; the cast through
    // u32 reproduces C's uint32_t parameter conversion.
    let value = value as u32 as u64;
    pbc.put_bits63(width, value);

    Ok(())
}

/// `ff_cbs_read_ue_golomb` (cbs_h2645.c).
pub fn ff_cbs_read_ue_golomb(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    name: &str,
    range_min: i64,
    range_max: i64,
) -> Result<u32, i32> {
    let max_length = gbc.bits_left().min(32);

    let leading_bits = if max_length != 0 {
        gbc.show_bits_long(max_length)
    } else {
        0
    };
    if leading_bits == 0 {
        if max_length >= 32 {
            av_log_error!(
                "Invalid ue-golomb code at {}: more than 31 zeroes.\n",
                name
            );
        } else {
            av_log_error!("Invalid ue-golomb code at {}: bitstream ended.\n", name);
        }
        return Err(AVERROR_INVALIDDATA);
    }

    let leading_zeroes = max_length - 1 - av_log2(leading_bits);
    gbc.skip_bits_long(leading_zeroes);

    if gbc.bits_left() < leading_zeroes + 1 {
        av_log_error!("Invalid ue-golomb code at {}: bitstream ended.\n", name);
        return Err(AVERROR_INVALIDDATA);
    }

    let value = gbc.get_bits_long(leading_zeroes + 1) - 1;

    let range_min = range_min as u32;
    let range_max = range_max as u32;
    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(value)
}

/// `ff_cbs_read_se_golomb` (cbs_h2645.c).
pub fn ff_cbs_read_se_golomb(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    name: &str,
    range_min: i32,
    range_max: i32,
) -> Result<i32, i32> {
    let max_length = gbc.bits_left().min(32);

    let leading_bits = if max_length != 0 {
        gbc.show_bits_long(max_length)
    } else {
        0
    };
    if leading_bits == 0 {
        if max_length >= 32 {
            av_log_error!(
                "Invalid se-golomb code at {}: more than 31 zeroes.\n",
                name
            );
        } else {
            av_log_error!("Invalid se-golomb code at {}: bitstream ended.\n", name);
        }
        return Err(AVERROR_INVALIDDATA);
    }

    let leading_zeroes = max_length - 1 - av_log2(leading_bits);
    gbc.skip_bits_long(leading_zeroes);

    if gbc.bits_left() < leading_zeroes + 1 {
        av_log_error!("Invalid se-golomb code at {}: bitstream ended.\n", name);
        return Err(AVERROR_INVALIDDATA);
    }

    let unsigned_value = gbc.get_bits_long(leading_zeroes + 1);

    let value = if unsigned_value & 1 != 0 {
        -((unsigned_value / 2) as i32)
    } else {
        (unsigned_value / 2) as i32
    };

    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(value)
}

/// `ff_cbs_write_ue_golomb` (cbs_h2645.c).
pub fn ff_cbs_write_ue_golomb(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    name: &str,
    value: u32,
    range_min: i64,
    range_max: i64,
) -> Result<(), i32> {
    let range_min = range_min as u32;
    let range_max = range_max as u32;
    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }
    debug_assert_ne!(value, u32::MAX); // av_assert0(value != UINT32_MAX)

    let len = av_log2(value.wrapping_add(1));
    if cbs_put_bits_left(pbc) < 2 * len + 1 {
        return Err(AVERROR_ENOSPC);
    }

    pbc.put_bits(len, 0);
    if len + 1 < 32 {
        pbc.put_bits(len + 1, value.wrapping_add(1) as u64);
    } else {
        pbc.put_bits32(value.wrapping_add(1));
    }

    Ok(())
}

/// `ff_cbs_write_se_golomb` (cbs_h2645.c).
pub fn ff_cbs_write_se_golomb(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    name: &str,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> Result<(), i32> {
    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }
    debug_assert_ne!(value, i32::MIN); // av_assert0(value != INT32_MIN)

    let uvalue = if value == 0 {
        0
    } else if value > 0 {
        2 * (value as u32) - 1
    } else {
        2 * ((-value) as u32)
    };

    let len = av_log2(uvalue.wrapping_add(1));
    if cbs_put_bits_left(pbc) < 2 * len + 1 {
        return Err(AVERROR_ENOSPC);
    }

    pbc.put_bits(len, 0);
    if len + 1 < 32 {
        pbc.put_bits(len + 1, uvalue.wrapping_add(1) as u64);
    } else {
        pbc.put_bits32(uvalue.wrapping_add(1));
    }

    Ok(())
}

/// `ff_cbs_trace_header` (cbs.c).  Trace output is not ported (see module
/// docs); with trace_enable set this logs the header name only.
pub fn ff_cbs_trace_header(ctx: &CodedBitstreamContext, name: &str) {
    if !ctx.trace_enable {
        return;
    }
    av_log(None, ctx.trace_level, &format!("{}\n", name));
}

/// `ff_cbs_h2645_read_more_rbsp_data` (cbs_h2645.c).
pub fn ff_cbs_h2645_read_more_rbsp_data(gbc: &GetBitContext) -> i32 {
    let bits_left = gbc.bits_left();
    if bits_left > 8 {
        return 1;
    }
    // C checks bits_left == 0; a negative count (checked-reader overread)
    // is UB upstream and treated as "no more data" here.
    if bits_left <= 0 {
        return 0;
    }
    if gbc.show_bits(bits_left) & max_uint_bits(bits_left - 1) != 0 {
        return 1;
    }
    0
}

/// `ff_cbs_h2645_payload_extension_present` (cbs_h2645.h).
pub fn ff_cbs_h2645_payload_extension_present(
    gbc: &GetBitContext,
    payload_size: u32,
    cur_pos: i32,
) -> bool {
    let bits_left = payload_size
        .wrapping_mul(8)
        .wrapping_sub(cur_pos as u32) as i32;
    bits_left > 0
        && (bits_left > 7
            || gbc.show_bits(bits_left) & max_uint_bits(bits_left - 1) != 0)
}

// ---------------------------------------------------------------------------
// Syntax-element macros.  These mirror the C macro pairs in cbs_h265.c /
// cbs_sei.c: each takes a leading `read`/`write` direction token and
// dispatches to the matching helper.  Subscript arguments (trace-only) are
// evaluated and discarded.
// ---------------------------------------------------------------------------

macro_rules! xu {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: u32 = cbs_read_unsigned($ctx, $rw, $width, $name, ($rmin) as i64, ($rmax) as i64)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: u32 = $var as u32;
        cbs_write_unsigned($ctx, $rw, $width, $name, value, ($rmin) as i64, ($rmax) as i64)?;
    }};
}

macro_rules! xue {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: u32 = ff_cbs_read_ue_golomb($ctx, $rw, $name, ($rmin) as i64, ($rmax) as i64)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: u32 = $var as u32;
        ff_cbs_write_ue_golomb($ctx, $rw, $name, value, ($rmin) as i64, ($rmax) as i64)?;
    }};
}

macro_rules! xi {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: i32 = cbs_read_signed($ctx, $rw, $width, $name, ($rmin) as i32, ($rmax) as i32)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: i32 = $var as i32;
        cbs_write_signed($ctx, $rw, $width, $name, value, ($rmin) as i32, ($rmax) as i32)?;
    }};
}

macro_rules! xse {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: i32 = ff_cbs_read_se_golomb($ctx, $rw, $name, ($rmin) as i32, ($rmax) as i32)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: i32 = $var as i32;
        ff_cbs_write_se_golomb($ctx, $rw, $name, value, ($rmin) as i32, ($rmax) as i32)?;
    }};
}

macro_rules! ub {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = cbs_read_simple_unsigned($ctx, $rw, $width, $name)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = $var as u32;
        cbs_write_simple_unsigned($ctx, $rw, $width, $name, value)?;
    }};
}

// u(width, name, range_min, range_max) == xu(..., 0, )
macro_rules! u {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xu!(read, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xu!(write, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
}

// ue(name, range_min, range_max) == xue(..., 0, )
macro_rules! ue {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xue!(read, $ctx, $rw, $name, $var, $rmin, $rmax)
    };
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xue!(write, $ctx, $rw, $name, $var, $rmin, $rmax)
    };
}

// i(width, name, range_min, range_max) == xi(..., 0, )
macro_rules! i {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xi!(read, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xi!(write, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
}

// ib(width, name) == xi(width, name, MIN_INT_BITS(width), MAX_INT_BITS(width), 0, )
macro_rules! ib {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {
        xi!(read, $ctx, $rw, ($width) as i32, $name, $var, min_int_bits(($width) as i32), max_int_bits(($width) as i32))
    };
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {
        xi!(write, $ctx, $rw, ($width) as i32, $name, $var, min_int_bits(($width) as i32), max_int_bits(($width) as i32))
    };
}

// se(name, range_min, range_max) == xse(..., 0, )
macro_rules! se {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xse!(read, $ctx, $rw, $name, $var, $rmin, $rmax)
    };
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xse!(write, $ctx, $rw, $name, $var, $rmin, $rmax)
    };
}

// flag(name) == ub(1, name)
macro_rules! flag {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr) => {
        ub!(read, $ctx, $rw, 1, $name, $var)
    };
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr) => {
        ub!(write, $ctx, $rw, 1, $name, $var)
    };
}

// us(width, name, range_min, range_max, subs, ...)
macro_rules! us {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(read, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(write, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    }};
}

// ubs(width, name, subs, ...) == xu(width, name, 0, MAX_UINT_BITS(width), subs, ...)
macro_rules! ubs {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(read, $ctx, $rw, $width, $name, $var, 0, max_uint_bits($width))
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(write, $ctx, $rw, $width, $name, $var, 0, max_uint_bits($width))
    }};
}

// flags(name, subs, ...) == xu(1, name, 0, 1, subs, ...)
macro_rules! flags {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(read, $ctx, $rw, 1, $name, $var, 0, 1)
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(write, $ctx, $rw, 1, $name, $var, 0, 1)
    }};
}

// ues(name, range_min, range_max, subs, ...)
macro_rules! ues {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xue!(read, $ctx, $rw, $name, $var, $rmin, $rmax)
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xue!(write, $ctx, $rw, $name, $var, $rmin, $rmax)
    }};
}

// is(width, name, range_min, range_max, subs, ...)
macro_rules! is {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xi!(read, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xi!(write, $ctx, $rw, $width, $name, $var, $rmin, $rmax)
    }};
}

// ibs(width, name, subs, ...) == xi(width, name, MIN_INT_BITS, MAX_INT_BITS, subs, ...)
macro_rules! ibs {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xi!(read, $ctx, $rw, ($width) as i32, $name, $var, min_int_bits(($width) as i32), max_int_bits(($width) as i32))
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xi!(write, $ctx, $rw, ($width) as i32, $name, $var, min_int_bits(($width) as i32), max_int_bits(($width) as i32))
    }};
}

// ses(name, range_min, range_max, subs, ...)
macro_rules! ses {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xse!(read, $ctx, $rw, $name, $var, $rmin, $rmax)
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xse!(write, $ctx, $rw, $name, $var, $rmin, $rmax)
    }};
}

// fixed(width, name, value)
macro_rules! fixed {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $value:expr) => {{
        let fixed_value: u32;
        xu!(read, $ctx, $rw, $width, $name, fixed_value, $value, $value);
        let _ = fixed_value;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $value:expr) => {{
        let fixed_value: u32 = $value as u32;
        xu!(write, $ctx, $rw, $width, $name, fixed_value, $value, $value);
    }};
}

// infer(name, value): read assigns; write checks equality (AVERROR_INVALIDDATA).
macro_rules! infer {
    (read, $var:expr, $value:expr) => {
        $var = $value as _;
    };
    (write, $var:expr, $value:expr) => {{
        let value: i64 = $value as i64;
        let actual: i64 = $var as i64;
        if actual != value {
            av_log_error!(
                "{} does not match inferred value: {}, but should be {}.\n",
                stringify!($var),
                actual,
                value
            );
            return Err(AVERROR_INVALIDDATA);
        }
    }};
}

// #ifdef READ / #else / #endif selection for the shared bodies.
macro_rules! if_read {
    (read, $($t:tt)*) => { $($t)* };
    (write, $($t:tt)*) => { };
}
macro_rules! if_write {
    (write, $($t:tt)*) => { $($t)* };
    (read, $($t:tt)*) => { };
}

// Sub-structure reference for the shared read/write bodies: read needs
// &mut (the field is assigned), write needs & (the field is only read).
macro_rules! mref {
    (read, $e:expr) => { &mut $e };
    (write, $e:expr) => { &$e };
}

// HEADER(name)
macro_rules! header {
    ($ctx:expr, $name:expr) => {
        ff_cbs_trace_header($ctx, $name)
    };
}

// ---------------------------------------------------------------------------
// h2645_parse.h — shared H.264/H.265 NAL parsing structures.
// ---------------------------------------------------------------------------

/// `H2645NAL`.  C `const uint8_t *data` / `raw_data` become owned
/// `Vec<u8>`; `gb` is not stored (self-referential) — the NAL header is
/// parsed from `data` on demand, and `cbs_h265_read_nal_unit` builds its
/// own `GetBitContext` exactly like C builds one from `unit->data`.
#[derive(Debug, Clone, Default)]
pub struct H2645Nal {
    pub data: Vec<u8>,
    pub size: i32,
    pub size_bits: i32,
    pub raw_size: i32,
    pub raw_data: Vec<u8>,
    pub type_: i32,
    pub ref_idc: i32,
    pub temporal_id: i32,
    pub nuh_layer_id: i32,
    pub skipped_bytes: i32,
    pub skipped_bytes_pos: Vec<i32>,
}

/// `H2645RBSP`.  C appends all unescaped NALs to one shared rbsp_buffer;
/// the Rust port gives each NAL its own buffer, so only the size
/// bookkeeping is kept (observably equivalent).
#[derive(Debug, Clone, Default)]
pub struct H2645Rbsp {
    pub rbsp_buffer: Vec<u8>,
    pub rbsp_buffer_alloc_size: i32,
    pub rbsp_buffer_size: i32,
}

/// `H2645Packet`.
#[derive(Debug, Clone, Default)]
pub struct H2645Packet {
    pub nals: Vec<H2645Nal>,
    pub rbsp: H2645Rbsp,
    pub nb_nals: i32,
    pub nals_allocated: i32,
    pub nal_buffer_size: u32,
}

// H.264 NAL types needed by ff_h2645_unit_requires_zero_byte (h264.h).
const H264_NAL_SPS: u32 = 7;
const H264_NAL_PPS: u32 = 8;

/// `get_nalsize` (h2645_parse.h).
fn get_nalsize(
    nal_length_size: i32,
    buf: &[u8],
    buf_size: i32,
    buf_index: &mut i32,
) -> Result<i32, i32> {
    let mut nalsize: i32 = 0;

    if *buf_index >= buf_size - nal_length_size {
        // the end of the buffer is reached, refill it
        return Err(AVERROR_INVALIDDATA);
    }

    for _ in 0..nal_length_size {
        nalsize = ((nalsize as u32) << 8 | buf[*buf_index as usize] as u32) as i32;
        *buf_index += 1;
    }
    if nalsize <= 0 || nalsize > buf_size - *buf_index {
        av_log_error!(
            "Invalid NAL unit size ({} > {}).\n",
            nalsize,
            buf_size - *buf_index
        );
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(nalsize)
}

/// `find_next_start_code` (h2645_parse.c).  `buf` is the remaining input
/// from the current position, `end` the number of bytes to scan.
fn find_next_start_code(buf: &[u8], end: usize) -> usize {
    let mut i = 0usize;

    if end <= 3 {
        return end;
    }

    while i + 3 < end {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// `ff_h2645_extract_rbsp` (h2645_parse.c).  The HAVE_FAST_UNALIGNED
/// word-at-a-time scan is an optimization with identical results; this is
/// the scalar reference loop, ported literally.
pub fn ff_h2645_extract_rbsp(
    src: &[u8],
    length: i32,
    rbsp: &mut H2645Rbsp,
    nal: &mut H2645Nal,
    small_padding: bool,
) -> Result<i32, i32> {
    let length = length as usize;
    let src = &src[..length];
    nal.skipped_bytes = 0;

    // STARTCODE_TEST: on 00 00 01, length = i (past the end); on 00 00 03,
    // break (escape removal starts here).
    let mut i: i32 = 0;
    let mut li = length as i32;
    while i + 1 < li {
        if src[i as usize] != 0 {
            i += 2;
            continue;
        }
        if i > 0 && src[(i - 1) as usize] == 0 {
            i -= 1;
        }
        if i + 2 < li
            && src[(i + 1) as usize] == 0
            && (src[(i + 2) as usize] == 3 || src[(i + 2) as usize] == 1)
        {
            if src[(i + 2) as usize] == 1 {
                li = i;
            }
            break;
        }
        i += 2;
    }

    if i >= li - 1 && small_padding {
        // no escaped 0
        nal.data = src.to_vec();
        nal.raw_data = src.to_vec();
        nal.size = li;
        nal.raw_size = li;
        return Ok(li);
    } else if i > li {
        i = li;
    }

    let mut dst: Vec<u8> = Vec::with_capacity(length + AV_INPUT_BUFFER_PADDING_SIZE);
    let ii = i as usize;
    dst.extend_from_slice(&src[..ii]);
    let mut si = ii;
    let li = li as usize;
    // The C `goto nsc` skips the trailing `while (si < length)` copy loop;
    // the labeled block reproduces that control flow exactly.
    'sc: {
        while si + 2 < li {
            // remove escapes (very rare 1:2^22)
            if src[si + 2] > 3 {
                dst.push(src[si]);
                si += 1;
                dst.push(src[si]);
                si += 1;
            } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
                if src[si + 2] == 3 {
                    // escape
                    dst.push(0);
                    dst.push(0);
                    si += 3;

                    nal.skipped_bytes += 1;
                    nal.skipped_bytes_pos.push((dst.len() - 1) as i32);
                    continue;
                } else {
                    // next start code
                    break 'sc;
                }
            }

            dst.push(src[si]);
            si += 1;
        }
        while si < li {
            dst.push(src[si]);
            si += 1;
        }
    }

    // nsc: memset(dst + di, 0, AV_INPUT_BUFFER_PADDING_SIZE) — the
    // GetBitContext zero-fills past the end, so no explicit padding.
    nal.size = dst.len() as i32;
    nal.data = dst;
    nal.raw_data = src.to_vec();
    nal.raw_size = si as i32;
    rbsp.rbsp_buffer_size += si as i32;

    Ok(si as i32)
}

/// `get_bit_length` (h2645_parse.c).
fn get_bit_length(nal: &H2645Nal, min_size: i32, skip_trailing_zeros: bool) -> Result<i32, i32> {
    let mut size = nal.size;
    let mut trailing_padding = 0;

    while skip_trailing_zeros && size > 0 && nal.data[(size - 1) as usize] == 0 {
        size -= 1;
    }

    if size == 0 {
        return Ok(0);
    }

    if size <= min_size {
        if nal.size < min_size {
            return Err(AVERROR_INVALIDDATA);
        }
        size = min_size;
    } else {
        let v = nal.data[(size - 1) as usize];
        /* remove the stop bit and following trailing zeros,
         * or nothing for damaged bitstreams */
        if v != 0 {
            trailing_padding = ff_ctz_u8(v) + 1;
        }
    }

    if size > i32::MAX / 8 {
        return Err(AVERROR_ERANGE);
    }
    size *= 8;

    Ok(size - trailing_padding)
}

/// `hevc_parse_nal_header` (h2645_parse.c).  C reads from `nal->gb`
/// (sized to `size_bits`); the header is 16 bits and `size_bits >= 16`
/// whenever it is called, so a context over the whole buffer is
/// equivalent.
fn hevc_parse_nal_header(nal: &mut H2645Nal) -> Result<(), i32> {
    let mut gb = GetBitContext::init_get_bits(&nal.data);

    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    nal.type_ = gb.get_bits(6) as i32;
    nal.nuh_layer_id = gb.get_bits(6) as i32;
    nal.temporal_id = gb.get_bits(3) as i32 - 1;
    if nal.temporal_id < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(())
}

/// `h264_parse_nal_header` (h2645_parse.c).
fn h264_parse_nal_header(nal: &mut H2645Nal) -> Result<(), i32> {
    let mut gb = GetBitContext::init_get_bits(&nal.data);

    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    nal.ref_idc = gb.get_bits(2) as i32;
    nal.type_ = gb.get_bits(5) as i32;

    Ok(())
}

/// `alloc_rbsp_buffer` (h2645_parse.c).  The Rust port owns each NAL's
/// data, so no shared buffer is allocated; the capacity bookkeeping is
/// kept for parity.
fn alloc_rbsp_buffer(rbsp: &mut H2645Rbsp, size: i32, _use_ref: bool) -> Result<(), i32> {
    if size > i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32 {
        return Err(AVERROR_ENOMEM);
    }
    let size = size + AV_INPUT_BUFFER_PADDING_SIZE as i32;

    if rbsp.rbsp_buffer_alloc_size >= size {
        return Ok(());
    }

    // C: size = FFMIN(size + size / 16 + 32, INT_MAX).  Widen to i64 so the
    // addition cannot overflow i32 (which would panic in debug builds) for
    // sizes near INT_MAX; the clamp is the C semantics.
    let size = (size as i64 + size as i64 / 16 + 32).min(i32::MAX as i64) as i32;
    rbsp.rbsp_buffer_alloc_size = size;
    Ok(())
}

/// `ff_h2645_packet_split` (h2645_parse.c).  VVC/LCEVC NAL headers are
/// not ported (this module is H.265; the H.264 header path is included
/// because the C function is shared).
pub fn ff_h2645_packet_split(
    pkt: &mut H2645Packet,
    buf: &[u8],
    length: i32,
    nal_length_size: i32,
    codec_id: i32,
    flags: i32,
) -> Result<(), i32> {
    let length = length as usize;
    let buf = &buf[..length];
    let mut next_avc: i32 = if flags & H2645_FLAG_IS_NALFF != 0 {
        0
    } else {
        length as i32
    };
    let padding: i32 = if flags & H2645_FLAG_SMALL_PADDING != 0 {
        0
    } else {
        MAX_MBPAIR_SIZE
    };

    alloc_rbsp_buffer(&mut pkt.rbsp, length as i32 + padding, flags & H2645_FLAG_USE_REF != 0)?;

    pkt.rbsp.rbsp_buffer_size = 0;
    pkt.nb_nals = 0;
    let mut cur: usize = 0;
    while buf.len() - cur >= 4 {
        let mut extract_length: i32 = 0;
        let mut skip_trailing_zeros = true;

        if cur as i32 == next_avc {
            let mut i: i32 = 0;
            extract_length = get_nalsize(
                nal_length_size,
                &buf[cur..],
                (buf.len() - cur) as i32,
                &mut i,
            )?;
            cur += nal_length_size as usize;

            next_avc = cur as i32 + extract_length;
        } else {
            if cur as i32 > next_avc {
                av_log_warning!("Exceeded next NALFF position, re-syncing.\n");
            }

            /* search start code */
            let buf_index = find_next_start_code(&buf[cur..], (next_avc - cur as i32) as usize);

            cur += buf_index;

            if buf.len() - cur == 0 {
                if pkt.nb_nals > 0 {
                    // No more start codes: we discarded some irrelevant
                    // bytes at the end of the packet.
                    return Ok(());
                } else {
                    av_log_error!("No start code is found.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            extract_length = ((buf.len() - cur) as i32).min(next_avc - cur as i32);

            if cur as i32 >= next_avc {
                /* skip to the start of the next NAL */
                cur += (next_avc - cur as i32).max(0) as usize;
                continue;
            }
        }

        // C av_fast_realloc + memset of the new slot.  Slots are reused
        // when a candidate NAL is skipped (nb_nals is not incremented),
        // exactly like C indexing nals[nb_nals].
        if pkt.nals.len() <= pkt.nb_nals as usize {
            pkt.nals.push(H2645Nal::default());
            let nal = pkt.nals.last_mut().unwrap();
            nal.skipped_bytes_pos =
                vec![0; (1024i32).min(extract_length / 3 + 1).max(0) as usize];
            pkt.nals_allocated = pkt.nals.len() as i32;
        }

        let consumed = {
            let nal = pkt.nals.get_mut(pkt.nb_nals as usize).unwrap();
            ff_h2645_extract_rbsp(
                &buf[cur..],
                extract_length,
                &mut pkt.rbsp,
                nal,
                flags & H2645_FLAG_SMALL_PADDING != 0,
            )?
        };

        if (flags & H2645_FLAG_IS_NALFF) != 0 && extract_length != consumed && extract_length != 0
        {
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!(
                    "NALFF: Consumed only {} bytes instead of {}\n",
                    consumed, extract_length
                ),
            );
        }

        cur += consumed as usize;

        /* see commit 3566042a0 */
        if buf.len() - cur >= 4 {
            let peek = u32::from_be_bytes([buf[cur], buf[cur + 1], buf[cur + 2], buf[cur + 3]]);
            if peek == 0x0000_01E0 {
                skip_trailing_zeros = false;
            }
        }

        let size_bits = get_bit_length(
            pkt.nals.get(pkt.nb_nals as usize).unwrap(),
            1 + (codec_id == AV_CODEC_ID_HEVC) as i32,
            skip_trailing_zeros,
        )?;
        pkt.nals.get_mut(pkt.nb_nals as usize).unwrap().size_bits = size_bits;

        if pkt.nals[pkt.nb_nals as usize].size <= 0 || size_bits <= 0 {
            continue;
        }

        // Reset type in case it contains a stale value from a previously
        // parsed NAL.
        pkt.nals.get_mut(pkt.nb_nals as usize).unwrap().type_ = 0;

        let ret = match codec_id {
            AV_CODEC_ID_HEVC => {
                hevc_parse_nal_header(pkt.nals.get_mut(pkt.nb_nals as usize).unwrap())
            }
            AV_CODEC_ID_H264 => {
                h264_parse_nal_header(pkt.nals.get_mut(pkt.nb_nals as usize).unwrap())
            }
            _ => Err(AVERROR_ENOSYS),
        };
        if codec_id == AV_CODEC_ID_HEVC
            && pkt.nals[pkt.nb_nals as usize].nuh_layer_id == 63
        {
            continue;
        }
        if let Err(e) = ret {
            av_log_warning!(
                "Failed to parse header of NALU (type {}): \"{}\". Skipping NALU.\n",
                pkt.nals[pkt.nb_nals as usize].type_,
                e
            );
            continue;
        }

        pkt.nb_nals += 1;
    }

    Ok(())
}

/// `ff_h2645_unit_requires_zero_byte` (h2645_parse.c).
pub fn ff_h2645_unit_requires_zero_byte(codec_id: i32, type_: u32, nal_unit_index: i32) -> bool {
    // Section B.1.2 in H.264, section B.2.2 in H.265, H.266.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return true;
    }
    if codec_id == AV_CODEC_ID_H264 {
        return type_ == H264_NAL_SPS || type_ == H264_NAL_PPS;
    }
    if codec_id == AV_CODEC_ID_HEVC {
        return type_ == HEVC_NAL_VPS || type_ == HEVC_NAL_SPS || type_ == HEVC_NAL_PPS;
    }
    false
}

/// `ff_h2645_packet_uninit` (h2645_parse.c).
pub fn ff_h2645_packet_uninit(pkt: &mut H2645Packet) {
    pkt.nals.clear();
    pkt.nals_allocated = 0;
    pkt.nal_buffer_size = 0;
    pkt.rbsp.rbsp_buffer.clear();
    pkt.rbsp.rbsp_buffer_alloc_size = 0;
    pkt.rbsp.rbsp_buffer_size = 0;
}

// ---------------------------------------------------------------------------
// cbs_h2645.c — shared H.264/H.265 CBS helpers.
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_fragment_add_nals` (cbs_h2645.c).  C shares the fragment
/// or RBSP buffer via AVBufferRef; the Rust port copies the NAL bytes into
/// the unit (identical content).
pub fn ff_cbs_h2645_fragment_add_nals(
    _ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    packet: &H2645Packet,
) -> Result<(), i32> {
    for nal in &packet.nals[..packet.nb_nals as usize] {
        let mut size = nal.size as usize;

        if nal.nuh_layer_id > 0 && (nal.type_ < HEVC_NAL_VPS as i32 || nal.type_ > HEVC_NAL_PPS as i32)
        {
            continue;
        }

        // Remove trailing zeroes.
        while size > 0 && nal.data[size - 1] == 0 {
            size -= 1;
        }
        if size == 0 {
            av_log_verbose!("Discarding empty 0 NAL unit\n");
            continue;
        }

        ff_cbs_append_unit_data(frag, nal.type_ as u32, nal.data[..size].to_vec())?;
    }

    Ok(())
}

/// `ff_cbs_h2645_write_slice_data` (cbs_h2645.c).
pub fn ff_cbs_h2645_write_slice_data(
    _ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    data: &[u8],
    data_size: usize,
    data_bit_start: i32,
) -> Result<(), i32> {
    let mut rest: usize = data_size - ((data_bit_start + 7) as usize / 8);
    let mut pos: usize = data_bit_start as usize / 8;

    debug_assert!(data_bit_start >= 0 && data_size > data_bit_start as usize / 8);

    if data_size + 1 > (cbs_put_bits_left(pbc) / 8) as usize {
        return Err(AVERROR_ENOSPC);
    }

    if rest == 0 {
        // goto rbsp_stop_one_bit
        let temp0 = data[pos] & (max_uint_bits(8 - data_bit_start % 8) as u8);
        // C av_assert0(temp) aborts here; the safe port returns an error.
        if temp0 == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let i0 = ff_ctz_u8(data[pos]);
        let temp = temp0.wrapping_shr(i0 as u32);
        let i = 8 - i0 - data_bit_start % 8;
        pbc.put_bits(i, temp as u64);
        if pbc.put_bits_count() % 8 != 0 {
            pbc.put_bits(8 - pbc.put_bits_count() % 8, 0);
        }
        return Ok(());
    }

    // First copy the remaining bits of the first byte.  The above check
    // ensures that we do not accidentally copy beyond the rbsp_stop_one_bit.
    if data_bit_start % 8 != 0 {
        let n = 8 - data_bit_start % 8;
        let v = data[pos] & (max_uint_bits(n) as u8);
        pbc.put_bits(n, v as u64);
        pos += 1;
    }

    if pbc.put_bits_count() % 8 == 0 {
        // If the writer is aligned at this point, memcpy can be used to
        // improve performance.  This happens normally for CABAC.
        pbc.flush_put_bits();
        pbc.put_bytes_at_ptr(&data[pos..pos + rest]);
    } else {
        // If not, we have to copy manually.
        // rbsp_stop_one_bit forces us to special-case the last byte.
        let mut temp: u8;
        let mut i: i32;

        while rest > 4 {
            let v = u32::from_be_bytes([
                data[pos],
                data[pos + 1],
                data[pos + 2],
                data[pos + 3],
            ]);
            pbc.put_bits32(v);
            rest -= 4;
            pos += 4;
        }

        while rest > 1 {
            pbc.put_bits(8, data[pos] as u64);
            rest -= 1;
            pos += 1;
        }

        // rbsp_stop_one_bit:
        temp = if rest != 0 {
            data[pos]
        } else {
            data[pos] & (max_uint_bits(8 - data_bit_start % 8) as u8)
        };
        // C av_assert0(temp) aborts here; the safe port returns an error.
        if temp == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        i = ff_ctz_u8(data[pos]);
        temp = temp.wrapping_shr(i as u32);
        i = if rest != 0 {
            8 - i
        } else {
            8 - i - data_bit_start % 8
        };
        pbc.put_bits(i, temp as u64);
        if pbc.put_bits_count() % 8 != 0 {
            pbc.put_bits(8 - pbc.put_bits_count() % 8, 0);
        }
    }

    Ok(())
}

/// `ff_cbs_h2645_assemble_fragment` (cbs_h2645.c): concatenate units with
/// Annex B start codes and emulation-prevention bytes.
pub fn ff_cbs_h2645_assemble_fragment(
    _ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for unit in &frag.units {
        // Data should already all have been written when we get here.
        debug_assert!(unit.data.len() >= unit.data_size);
    }

    let mut max_size: u64 = 0;
    for unit in &frag.units {
        // Start code + content with worst-case emulation prevention.
        max_size += 4 + (unit.data_size as u64) * 3 / 2;
    }
    if max_size > u64::MAX - AV_INPUT_BUFFER_PADDING_SIZE as u64 {
        return Err(AVERROR_ENOMEM);
    }

    // C allocates max_size + padding up front; the growable Vec avoids the
    // capacity-overflow abort on huge fragments (C would return ENOMEM).
    let mut data: Vec<u8> = Vec::new();

    for (i, unit) in frag.units.iter().enumerate() {
        if unit.data_bit_padding > 0 {
            if i < frag.units.len() - 1 {
                av_log_warning!(
                    "Probably invalid unaligned padding on non-final NAL unit.\n"
                );
            } else {
                frag.data_bit_padding = unit.data_bit_padding;
            }
        }

        if ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, unit.r#type, i as i32) {
            // zero_byte
            data.push(0);
        }
        // start_code_prefix_one_3bytes
        data.push(0);
        data.push(0);
        data.push(1);

        let mut zero_run = 0;
        for &b in &unit.data[..unit.data_size] {
            if zero_run < 2 {
                if b == 0 {
                    zero_run += 1;
                } else {
                    zero_run = 0;
                }
            } else {
                if b & !3 == 0 {
                    // emulation_prevention_three_byte
                    data.push(3);
                }
                zero_run = if b == 0 { 1 } else { 0 };
            }
            data.push(b);
        }
    }

    frag.data = data;
    frag.data_size = frag.data.len();

    Ok(())
}

// ---------------------------------------------------------------------------
// cbs_sei_syntax_template.c + cbs_sei.c — SEI payload syntax.
//
// Each payload has one body macro instantiated for read and write, exactly
// like the H.265 syntax functions.  The H.274-only common payloads
// (film-grain / display-orientation / frame-field-info / decoded-picture-
// hash) are omitted: for H.265 the codec-specific type table shadows them
// (see ff_cbs_sei_find_type).
// ---------------------------------------------------------------------------

// == Common payloads (cbs_sei_common_types) ==

macro_rules! cbs_sei_filler_payload_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        header!($ctx, "Filler Payload");
        if_read!($dir, {
            $current.payload_size = $state.payload_size;
        });
        for _ in 0..$current.payload_size {
            fixed!($dir, $ctx, $rw, 8, "ff_byte", 0xff);
        }
        Ok(())
    }};
}

/// `ff_cbs_sei_read_filler_payload`.
pub fn ff_cbs_sei_read_filler_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_filler_payload_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_filler_payload`.
pub fn ff_cbs_sei_write_filler_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_filler_payload_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_user_data_registered_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        header!($ctx, "User Data Registered ITU-T T.35");
        let mut i: usize;
        u!($dir, $ctx, $rw, 8, "itu_t_t35_country_code", $current.itu_t_t35_country_code, 0x00, 0xff);
        if $current.itu_t_t35_country_code != 0xff {
            i = 1;
        } else {
            u!($dir, $ctx, $rw, 8, "itu_t_t35_country_code_extension_byte", $current.itu_t_t35_country_code_extension_byte, 0x00, 0xff);
            i = 2;
        }
        if_read!($dir, {
            if $state.payload_size < i as u32 {
                av_log_error!("Invalid SEI user data registered payload.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            $current.data_length = ($state.payload_size - i as u32) as usize;
            // allocate(current->data_ref, state->payload_size) allocates the
            // whole payload; C then advances data past the country-code
            // bytes.  The stored view is the payload after them.
            $current.data = vec![0u8; $current.data_length];
        });
        if_write!($dir, {
            // allocate(current->data, current->data_length): NULL check.
            if $current.data.is_empty() {
                av_log_error!("data must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
        });
        for j in 0..$current.data_length {
            us!($dir, $ctx, $rw, 8, "itu_t_t35_payload_byte[]", $current.data[j], 0x00, 0xff, 1, i + j);
        }
        Ok(())
    }};
}

/// `ff_cbs_sei_read_user_data_registered`.
pub fn ff_cbs_sei_read_user_data_registered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_user_data_registered_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_user_data_registered`.
pub fn ff_cbs_sei_write_user_data_registered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_user_data_registered_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_user_data_unregistered_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        header!($ctx, "User Data Unregistered");
        if_read!($dir, {
            if $state.payload_size < 16 {
                av_log_error!("Invalid SEI user data unregistered payload.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            $current.data_length = ($state.payload_size - 16) as usize;
        });
        for i in 0..16usize {
            us!($dir, $ctx, $rw, 8, "uuid_iso_iec_11578[i]", $current.uuid_iso_iec_11578[i], 0x00, 0xff, 1, i);
        }
        if_read!($dir, {
            // allocate(current->data_ref, state->payload_size) + memcpy of
            // the UUID + data = data_ref + 16: the stored view is the
            // payload after the UUID.
            $current.data = vec![0u8; $current.data_length];
        });
        if_write!($dir, {
            // allocate(current->data, current->data_length): NULL check.
            if $current.data.is_empty() {
                av_log_error!("data must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
        });
        for i in 0..$current.data_length {
            us!($dir, $ctx, $rw, 8, "user_data_payload_byte[i]", $current.data[i], 0x00, 0xff, 1, i);
        }
        Ok(())
    }};
}

/// `ff_cbs_sei_read_user_data_unregistered`.
pub fn ff_cbs_sei_read_user_data_unregistered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_user_data_unregistered_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_user_data_unregistered`.
pub fn ff_cbs_sei_write_user_data_unregistered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_user_data_unregistered_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_frame_packing_arrangement_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Frame Packing Arrangement");
        ue!($dir, $ctx, $rw, "fp_arrangement_id", $current.fp_arrangement_id, 0, max_uint_bits(31));
        flag!($dir, $ctx, $rw, "fp_arrangement_cancel_flag", $current.fp_arrangement_cancel_flag);
        if $current.fp_arrangement_cancel_flag == 0 {
            u!($dir, $ctx, $rw, 7, "fp_arrangement_type", $current.fp_arrangement_type, 3, 5);
            flag!($dir, $ctx, $rw, "fp_quincunx_sampling_flag", $current.fp_quincunx_sampling_flag);
            u!($dir, $ctx, $rw, 6, "fp_content_interpretation_type", $current.fp_content_interpretation_type, 0, 2);
            flag!($dir, $ctx, $rw, "fp_spatial_flipping_flag", $current.fp_spatial_flipping_flag);
            flag!($dir, $ctx, $rw, "fp_frame0_flipped_flag", $current.fp_frame0_flipped_flag);
            flag!($dir, $ctx, $rw, "fp_field_views_flag", $current.fp_field_views_flag);
            flag!($dir, $ctx, $rw, "fp_current_frame_is_frame0_flag", $current.fp_current_frame_is_frame0_flag);
            flag!($dir, $ctx, $rw, "fp_frame0_self_contained_flag", $current.fp_frame0_self_contained_flag);
            flag!($dir, $ctx, $rw, "fp_frame1_self_contained_flag", $current.fp_frame1_self_contained_flag);
            if $current.fp_quincunx_sampling_flag == 0 && $current.fp_arrangement_type != 5 {
                ub!($dir, $ctx, $rw, 4, "fp_frame0_grid_position_x", $current.fp_frame0_grid_position_x);
                ub!($dir, $ctx, $rw, 4, "fp_frame0_grid_position_y", $current.fp_frame0_grid_position_y);
                ub!($dir, $ctx, $rw, 4, "fp_frame1_grid_position_x", $current.fp_frame1_grid_position_x);
                ub!($dir, $ctx, $rw, 4, "fp_frame1_grid_position_y", $current.fp_frame1_grid_position_y);
            }
            fixed!($dir, $ctx, $rw, 8, "fp_arrangement_reserved_byte", 0);
            flag!($dir, $ctx, $rw, "fp_arrangement_persistence_flag", $current.fp_arrangement_persistence_flag);
        }
        flag!($dir, $ctx, $rw, "fp_upsampled_aspect_ratio_flag", $current.fp_upsampled_aspect_ratio_flag);
        Ok(())
    }};
}

/// `ff_cbs_sei_read_frame_packing_arrangement`.
pub fn ff_cbs_sei_read_frame_packing_arrangement(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawFramePackingArrangement,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_frame_packing_arrangement_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_frame_packing_arrangement`.
pub fn ff_cbs_sei_write_frame_packing_arrangement(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFramePackingArrangement,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_frame_packing_arrangement_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_mastering_display_colour_volume_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Mastering Display Colour Volume");
        for c in 0..3usize {
            ubs!($dir, $ctx, $rw, 16, "display_primaries_x[c]", $current.display_primaries_x[c], 1, c);
            ubs!($dir, $ctx, $rw, 16, "display_primaries_y[c]", $current.display_primaries_y[c], 1, c);
        }
        ub!($dir, $ctx, $rw, 16, "white_point_x", $current.white_point_x);
        ub!($dir, $ctx, $rw, 16, "white_point_y", $current.white_point_y);
        ub!($dir, $ctx, $rw, 32, "max_display_mastering_luminance", $current.max_display_mastering_luminance);
        ub!($dir, $ctx, $rw, 32, "min_display_mastering_luminance", $current.min_display_mastering_luminance);
        Ok(())
    }};
}

/// `ff_cbs_sei_read_mastering_display_colour_volume`.
pub fn ff_cbs_sei_read_mastering_display_colour_volume(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawMasteringDisplayColourVolume,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_mastering_display_colour_volume_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_mastering_display_colour_volume`.
pub fn ff_cbs_sei_write_mastering_display_colour_volume(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawMasteringDisplayColourVolume,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_mastering_display_colour_volume_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_content_light_level_info_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Content Light Level Information");
        ub!($dir, $ctx, $rw, 16, "max_content_light_level", $current.max_content_light_level);
        ub!($dir, $ctx, $rw, 16, "max_pic_average_light_level", $current.max_pic_average_light_level);
        Ok(())
    }};
}

/// `ff_cbs_sei_read_content_light_level_info`.
pub fn ff_cbs_sei_read_content_light_level_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawContentLightLevelInfo,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_content_light_level_info_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_content_light_level_info`.
pub fn ff_cbs_sei_write_content_light_level_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawContentLightLevelInfo,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_content_light_level_info_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_alternative_transfer_characteristics_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Alternative Transfer Characteristics");
        ub!($dir, $ctx, $rw, 8, "preferred_transfer_characteristics", $current.preferred_transfer_characteristics);
        Ok(())
    }};
}

/// `ff_cbs_sei_read_alternative_transfer_characteristics`.
pub fn ff_cbs_sei_read_alternative_transfer_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawAlternativeTransferCharacteristics,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_alternative_transfer_characteristics_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_alternative_transfer_characteristics`.
pub fn ff_cbs_sei_write_alternative_transfer_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawAlternativeTransferCharacteristics,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_alternative_transfer_characteristics_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_ambient_viewing_environment_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Ambient Viewing Environment");
        // static const uint16_t max_ambient_light_value = 50000;
        u!($dir, $ctx, $rw, 32, "ambient_illuminance", $current.ambient_illuminance, 1, max_uint_bits(32));
        u!($dir, $ctx, $rw, 16, "ambient_light_x", $current.ambient_light_x, 0, 50000);
        u!($dir, $ctx, $rw, 16, "ambient_light_y", $current.ambient_light_y, 0, 50000);
        Ok(())
    }};
}

/// `ff_cbs_sei_read_ambient_viewing_environment`.
pub fn ff_cbs_sei_read_ambient_viewing_environment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawAmbientViewingEnvironment,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_ambient_viewing_environment_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_ambient_viewing_environment`.
pub fn ff_cbs_sei_write_ambient_viewing_environment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawAmbientViewingEnvironment,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_ambient_viewing_environment_body!(write, ctx, rw, current, state)
}

// == H.265-specific payloads (ff_cbs_sei_h265_types) ==

macro_rules! cbs_h265_sei_buffering_period_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let mut i: usize;
        let mut length: i32;
        let start_pos;
        if_read!($dir, {
            start_pos = $rw.get_bits_count();
        });
        if_write!($dir, {
            start_pos = 0;
        });
        let _ = start_pos;
        header!($ctx, "Buffering Period");
        ue!($dir, $ctx, $rw, "bp_seq_parameter_set_id", $current.bp_seq_parameter_set_id, 0, HEVC_MAX_SPS_COUNT - 1);
        let sps = $ctx.priv_data.sps[$current.bp_seq_parameter_set_id as usize].clone();
        let Some(sps) = sps else {
            av_log_error!("SPS id {} not available.\n", $current.bp_seq_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        $ctx.priv_data.active_sps = Some(sps.clone());
        if sps.vui_parameters_present_flag == 0 || sps.vui.vui_hrd_parameters_present_flag == 0 {
            av_log_error!("Buffering period SEI requires HRD parameters to be present in SPS.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        let hrd = &sps.vui.hrd_parameters;
        if hrd.nal_hrd_parameters_present_flag == 0 && hrd.vcl_hrd_parameters_present_flag == 0 {
            av_log_error!("Buffering period SEI requires NAL or VCL HRD parameters to be present.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        if hrd.sub_pic_hrd_params_present_flag == 0 {
            flag!($dir, $ctx, $rw, "irap_cpb_params_present_flag", $current.irap_cpb_params_present_flag);
        } else {
            infer!($dir, $current.irap_cpb_params_present_flag, 0);
        }
        if $current.irap_cpb_params_present_flag != 0 {
            length = hrd.au_cpb_removal_delay_length_minus1 as i32 + 1;
            ub!($dir, $ctx, $rw, length, "cpb_delay_offset", $current.cpb_delay_offset);
            length = hrd.dpb_output_delay_length_minus1 as i32 + 1;
            ub!($dir, $ctx, $rw, length, "dpb_delay_offset", $current.dpb_delay_offset);
        } else {
            infer!($dir, $current.cpb_delay_offset, 0);
            infer!($dir, $current.dpb_delay_offset, 0);
        }
        flag!($dir, $ctx, $rw, "concatenation_flag", $current.concatenation_flag);
        length = hrd.au_cpb_removal_delay_length_minus1 as i32 + 1;
        ub!($dir, $ctx, $rw, length, "au_cpb_removal_delay_delta_minus1", $current.au_cpb_removal_delay_delta_minus1);
        if hrd.nal_hrd_parameters_present_flag != 0 {
            for i in 0..=hrd.cpb_cnt_minus1[0] as usize {
                length = hrd.initial_cpb_removal_delay_length_minus1 as i32 + 1;
                ubs!($dir, $ctx, $rw, length, "nal_initial_cpb_removal_delay[i]", $current.nal_initial_cpb_removal_delay[i], 1, i);
                ubs!($dir, $ctx, $rw, length, "nal_initial_cpb_removal_offset[i]", $current.nal_initial_cpb_removal_offset[i], 1, i);
                if hrd.sub_pic_hrd_params_present_flag != 0 || $current.irap_cpb_params_present_flag != 0 {
                    ubs!($dir, $ctx, $rw, length, "nal_initial_alt_cpb_removal_delay[i]", $current.nal_initial_alt_cpb_removal_delay[i], 1, i);
                    ubs!($dir, $ctx, $rw, length, "nal_initial_alt_cpb_removal_offset[i]", $current.nal_initial_alt_cpb_removal_offset[i], 1, i);
                }
            }
        }
        if hrd.vcl_hrd_parameters_present_flag != 0 {
            for i in 0..=hrd.cpb_cnt_minus1[0] as usize {
                length = hrd.initial_cpb_removal_delay_length_minus1 as i32 + 1;
                ubs!($dir, $ctx, $rw, length, "vcl_initial_cpb_removal_delay[i]", $current.vcl_initial_cpb_removal_delay[i], 1, i);
                ubs!($dir, $ctx, $rw, length, "vcl_initial_cpb_removal_offset[i]", $current.vcl_initial_cpb_removal_offset[i], 1, i);
                if hrd.sub_pic_hrd_params_present_flag != 0 || $current.irap_cpb_params_present_flag != 0 {
                    ubs!($dir, $ctx, $rw, length, "vcl_initial_alt_cpb_removal_delay[i]", $current.vcl_initial_alt_cpb_removal_delay[i], 1, i);
                    ubs!($dir, $ctx, $rw, length, "vcl_initial_alt_cpb_removal_offset[i]", $current.vcl_initial_alt_cpb_removal_offset[i], 1, i);
                }
            }
        }
        if_read!($dir, {
            let end_pos = $rw.get_bits_count();
            if ff_cbs_h2645_payload_extension_present($rw, $sei.payload_size, end_pos - start_pos) {
                flag!($dir, $ctx, $rw, "use_alt_cpb_params_flag", $current.use_alt_cpb_params_flag);
            } else {
                infer!($dir, $current.use_alt_cpb_params_flag, 0);
            }
        });
        if_write!($dir, {
            // If unknown extension data exists, then use_alt_cpb_params_flag
            // is coded in the bitstream and must be written even if it's 0.
            if $current.use_alt_cpb_params_flag != 0 || $sei.extension_present != 0 {
                flag!($dir, $ctx, $rw, "use_alt_cpb_params_flag", $current.use_alt_cpb_params_flag);
                // Ensure this bit is not the last in the payload by making
                // the more_data_in_payload() check evaluate to true.
                $sei.extension_present = 1;
            }
        });
        Ok(())
    }};
}

/// `cbs_h265_read_sei_buffering_period`.
pub fn cbs_h265_read_sei_buffering_period(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIBufferingPeriod,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_buffering_period_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_buffering_period`.
pub fn cbs_h265_write_sei_buffering_period(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIBufferingPeriod,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_buffering_period_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_pic_timing_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut i: usize;
        let mut length: i32;
        header!($ctx, "Picture Timing");
        let sps = $ctx.priv_data.active_sps.clone();
        let Some(sps) = sps else {
            av_log_error!("No active SPS for pic_timing.\n");
            return Err(AVERROR_INVALIDDATA);
        };
        let expected_source_scan_type = 2
            - 2 * sps.profile_tier_level.general_interlaced_source_flag as i32
            - sps.profile_tier_level.general_progressive_source_flag as i32;
        if sps.vui.frame_field_info_present_flag != 0 {
            u!($dir, $ctx, $rw, 4, "pic_struct", $current.pic_struct, 0, 12);
            u!($dir, $ctx, $rw, 2, "source_scan_type", $current.source_scan_type,
               if expected_source_scan_type >= 0 { expected_source_scan_type } else { 0 },
               if expected_source_scan_type >= 0 { expected_source_scan_type } else { 2 });
            flag!($dir, $ctx, $rw, "duplicate_flag", $current.duplicate_flag);
        } else {
            infer!($dir, $current.pic_struct, 0);
            infer!($dir, $current.source_scan_type,
                   if expected_source_scan_type >= 0 { expected_source_scan_type } else { 2 });
            infer!($dir, $current.duplicate_flag, 0);
        }
        let hrd = if sps.vui_parameters_present_flag != 0 && sps.vui.vui_hrd_parameters_present_flag != 0 {
            Some(&sps.vui.hrd_parameters)
        } else {
            None
        };
        if let Some(hrd) = hrd {
            if hrd.nal_hrd_parameters_present_flag != 0 || hrd.vcl_hrd_parameters_present_flag != 0 {
                length = hrd.au_cpb_removal_delay_length_minus1 as i32 + 1;
                ub!($dir, $ctx, $rw, length, "au_cpb_removal_delay_minus1", $current.au_cpb_removal_delay_minus1);
                length = hrd.dpb_output_delay_length_minus1 as i32 + 1;
                ub!($dir, $ctx, $rw, length, "pic_dpb_output_delay", $current.pic_dpb_output_delay);
                if hrd.sub_pic_hrd_params_present_flag != 0 {
                    length = hrd.dpb_output_delay_du_length_minus1 as i32 + 1;
                    ub!($dir, $ctx, $rw, length, "pic_dpb_output_du_delay", $current.pic_dpb_output_du_delay);
                }
                if hrd.sub_pic_hrd_params_present_flag != 0 && hrd.sub_pic_cpb_params_in_pic_timing_sei_flag != 0 {
                    let mut pic_width_in_ctbs_y: u32 = 0;
                    let mut pic_height_in_ctbs_y: u32 = 0;
                    cbs_h265_pic_size_in_ctbs(&sps, &mut pic_width_in_ctbs_y, &mut pic_height_in_ctbs_y);
                    // D.3.3 bounds this by PicSizeInCtbsY - 1.
                    ue!($dir, $ctx, $rw, "num_decoding_units_minus1", $current.num_decoding_units_minus1, 0,
                        (pic_width_in_ctbs_y * pic_height_in_ctbs_y - 1).min(HEVC_MAX_SLICE_SEGMENTS as u32 - 1) as i64);
                    flag!($dir, $ctx, $rw, "du_common_cpb_removal_delay_flag", $current.du_common_cpb_removal_delay_flag);
                    length = hrd.du_cpb_removal_delay_increment_length_minus1 as i32 + 1;
                    if $current.du_common_cpb_removal_delay_flag != 0 {
                        ub!($dir, $ctx, $rw, length, "du_common_cpb_removal_delay_increment_minus1", $current.du_common_cpb_removal_delay_increment_minus1);
                    }
                    for i in 0..=$current.num_decoding_units_minus1 as usize {
                        ues!($dir, $ctx, $rw, "num_nalus_in_du_minus1[i]", $current.num_nalus_in_du_minus1[i], 0, HEVC_MAX_SLICE_SEGMENTS, 1, i);
                        if $current.du_common_cpb_removal_delay_flag == 0 && i < $current.num_decoding_units_minus1 as usize {
                            ubs!($dir, $ctx, $rw, length, "du_cpb_removal_delay_increment_minus1[i]", $current.du_cpb_removal_delay_increment_minus1[i], 1, i);
                        }
                    }
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_pic_timing`.
pub fn cbs_h265_read_sei_pic_timing(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIPicTiming,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_pic_timing_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_pic_timing`.
pub fn cbs_h265_write_sei_pic_timing(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIPicTiming,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_pic_timing_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_pan_scan_rect_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut i: usize;
        header!($ctx, "Pan-Scan Rectangle");
        ue!($dir, $ctx, $rw, "pan_scan_rect_id", $current.pan_scan_rect_id, 0, u32::MAX - 1);
        flag!($dir, $ctx, $rw, "pan_scan_rect_cancel_flag", $current.pan_scan_rect_cancel_flag);
        if $current.pan_scan_rect_cancel_flag == 0 {
            ue!($dir, $ctx, $rw, "pan_scan_cnt_minus1", $current.pan_scan_cnt_minus1, 0, 2);
            for i in 0..=$current.pan_scan_cnt_minus1 as usize {
                ses!($dir, $ctx, $rw, "pan_scan_rect_left_offset[i]", $current.pan_scan_rect_left_offset[i], i32::MIN + 1, i32::MAX, 1, i);
                ses!($dir, $ctx, $rw, "pan_scan_rect_right_offset[i]", $current.pan_scan_rect_right_offset[i], i32::MIN + 1, i32::MAX, 1, i);
                ses!($dir, $ctx, $rw, "pan_scan_rect_top_offset[i]", $current.pan_scan_rect_top_offset[i], i32::MIN + 1, i32::MAX, 1, i);
                ses!($dir, $ctx, $rw, "pan_scan_rect_bottom_offset[i]", $current.pan_scan_rect_bottom_offset[i], i32::MIN + 1, i32::MAX, 1, i);
            }
            flag!($dir, $ctx, $rw, "pan_scan_rect_persistence_flag", $current.pan_scan_rect_persistence_flag);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_pan_scan_rect`.
pub fn cbs_h265_read_sei_pan_scan_rect(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIPanScanRect,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_pan_scan_rect_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_pan_scan_rect`.
pub fn cbs_h265_write_sei_pan_scan_rect(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIPanScanRect,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_pan_scan_rect_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_recovery_point_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        header!($ctx, "Recovery Point");
        se!($dir, $ctx, $rw, "recovery_poc_cnt", $current.recovery_poc_cnt, -32768, 32767);
        flag!($dir, $ctx, $rw, "exact_match_flag", $current.exact_match_flag);
        flag!($dir, $ctx, $rw, "broken_link_flag", $current.broken_link_flag);
        Ok(())
    }};
}

/// `cbs_h265_read_sei_recovery_point`.
pub fn cbs_h265_read_sei_recovery_point(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIRecoveryPoint,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_recovery_point_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_recovery_point`.
pub fn cbs_h265_write_sei_recovery_point(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIRecoveryPoint,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_recovery_point_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_film_grain_characteristics_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut c: usize;
        let mut i: usize;
        let mut j: usize;
        header!($ctx, "Film Grain Characteristics");
        flag!($dir, $ctx, $rw, "film_grain_characteristics_cancel_flag", $current.film_grain_characteristics_cancel_flag);
        if $current.film_grain_characteristics_cancel_flag == 0 {
            let mut film_grain_bit_depth = [0i32; 3];
            u!($dir, $ctx, $rw, 2, "film_grain_model_id", $current.film_grain_model_id, 0, 1);
            flag!($dir, $ctx, $rw, "separate_colour_description_present_flag", $current.separate_colour_description_present_flag);
            if $current.separate_colour_description_present_flag != 0 {
                ub!($dir, $ctx, $rw, 3, "film_grain_bit_depth_luma_minus8", $current.film_grain_bit_depth_luma_minus8);
                ub!($dir, $ctx, $rw, 3, "film_grain_bit_depth_chroma_minus8", $current.film_grain_bit_depth_chroma_minus8);
                flag!($dir, $ctx, $rw, "film_grain_full_range_flag", $current.film_grain_full_range_flag);
                ub!($dir, $ctx, $rw, 8, "film_grain_colour_primaries", $current.film_grain_colour_primaries);
                ub!($dir, $ctx, $rw, 8, "film_grain_transfer_characteristics", $current.film_grain_transfer_characteristics);
                ub!($dir, $ctx, $rw, 8, "film_grain_matrix_coeffs", $current.film_grain_matrix_coeffs);
            } else {
                let sps = $ctx.priv_data.active_sps.clone();
                let Some(sps) = sps else {
                    av_log_error!("No active SPS for film_grain_characteristics.\n");
                    return Err(AVERROR_INVALIDDATA);
                };
                infer!($dir, $current.film_grain_bit_depth_luma_minus8, sps.bit_depth_luma_minus8);
                infer!($dir, $current.film_grain_bit_depth_chroma_minus8, sps.bit_depth_chroma_minus8);
                infer!($dir, $current.film_grain_full_range_flag, sps.vui.video_full_range_flag);
                infer!($dir, $current.film_grain_colour_primaries, sps.vui.colour_primaries);
                infer!($dir, $current.film_grain_transfer_characteristics, sps.vui.transfer_characteristics);
                infer!($dir, $current.film_grain_matrix_coeffs, sps.vui.matrix_coefficients);
            }
            film_grain_bit_depth[0] = $current.film_grain_bit_depth_luma_minus8 as i32 + 8;
            film_grain_bit_depth[1] = $current.film_grain_bit_depth_chroma_minus8 as i32 + 8;
            film_grain_bit_depth[2] = film_grain_bit_depth[1];
            u!($dir, $ctx, $rw, 2, "blending_mode_id", $current.blending_mode_id, 0, 1);
            ub!($dir, $ctx, $rw, 4, "log2_scale_factor", $current.log2_scale_factor);
            for c in 0..3usize {
                flags!($dir, $ctx, $rw, "comp_model_present_flag[c]", $current.comp_model_present_flag[c], 1, c);
            }
            for c in 0..3usize {
                if $current.comp_model_present_flag[c] != 0 {
                    ubs!($dir, $ctx, $rw, 8, "num_intensity_intervals_minus1[c]", $current.num_intensity_intervals_minus1[c], 1, c);
                    us!($dir, $ctx, $rw, 3, "num_model_values_minus1[c]", $current.num_model_values_minus1[c], 0, 5, 1, c);
                    for i in 0..=$current.num_intensity_intervals_minus1[c] as usize {
                        ubs!($dir, $ctx, $rw, 8, "intensity_interval_lower_bound[c][i]", $current.intensity_interval_lower_bound[c][i], 2, c, i);
                        ubs!($dir, $ctx, $rw, 8, "intensity_interval_upper_bound[c][i]", $current.intensity_interval_upper_bound[c][i], 2, c, i);
                        for j in 0..=$current.num_model_values_minus1[c] as usize {
                            ses!($dir, $ctx, $rw, "comp_model_value[c][i][j]", $current.comp_model_value[c][i][j],
                                 0 - $current.film_grain_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1)),
                                 ((1 << film_grain_bit_depth[c]) - 1) - $current.film_grain_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1)),
                                 3, c, i, j);
                        }
                    }
                }
            }
            flag!($dir, $ctx, $rw, "film_grain_characteristics_persistence_flag", $current.film_grain_characteristics_persistence_flag);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_film_grain_characteristics`.
pub fn cbs_h265_read_film_grain_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawFilmGrainCharacteristics,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_film_grain_characteristics_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_film_grain_characteristics`.
pub fn cbs_h265_write_film_grain_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawFilmGrainCharacteristics,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_film_grain_characteristics_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_display_orientation_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        header!($ctx, "Display Orientation");
        flag!($dir, $ctx, $rw, "display_orientation_cancel_flag", $current.display_orientation_cancel_flag);
        if $current.display_orientation_cancel_flag == 0 {
            flag!($dir, $ctx, $rw, "hor_flip", $current.hor_flip);
            flag!($dir, $ctx, $rw, "ver_flip", $current.ver_flip);
            ub!($dir, $ctx, $rw, 16, "anticlockwise_rotation", $current.anticlockwise_rotation);
            flag!($dir, $ctx, $rw, "display_orientation_persistence_flag", $current.display_orientation_persistence_flag);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_display_orientation`.
pub fn cbs_h265_read_sei_display_orientation(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIDisplayOrientation,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_display_orientation_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_display_orientation`.
pub fn cbs_h265_write_sei_display_orientation(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIDisplayOrientation,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_display_orientation_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_active_parameter_sets_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut i: usize;
        header!($ctx, "Active Parameter Sets");
        u!($dir, $ctx, $rw, 4, "active_video_parameter_set_id", $current.active_video_parameter_set_id, 0, HEVC_MAX_VPS_COUNT);
        let vps = $ctx.priv_data.vps[$current.active_video_parameter_set_id as usize].clone();
        let Some(vps) = vps else {
            av_log_error!("VPS id {} not available for active parameter sets.\n", $current.active_video_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        $ctx.priv_data.active_vps = Some(vps.clone());
        flag!($dir, $ctx, $rw, "self_contained_cvs_flag", $current.self_contained_cvs_flag);
        flag!($dir, $ctx, $rw, "no_parameter_set_update_flag", $current.no_parameter_set_update_flag);
        ue!($dir, $ctx, $rw, "num_sps_ids_minus1", $current.num_sps_ids_minus1, 0, HEVC_MAX_SPS_COUNT - 1);
        for i in 0..=$current.num_sps_ids_minus1 as usize {
            ues!($dir, $ctx, $rw, "active_seq_parameter_set_id[i]", $current.active_seq_parameter_set_id[i], 0, HEVC_MAX_SPS_COUNT - 1, 1, i);
        }
        for i in vps.vps_base_layer_internal_flag as usize
            ..=(62i32.min(vps.vps_max_layers_minus1 as i32)) as usize
        {
            ues!($dir, $ctx, $rw, "layer_sps_idx[i]", $current.layer_sps_idx[i], 0, $current.num_sps_ids_minus1, 1, i);
            if i == 0 {
                let idx = $current.active_seq_parameter_set_id[$current.layer_sps_idx[0] as usize];
                $ctx.priv_data.active_sps = $ctx.priv_data.sps[idx as usize].clone();
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_active_parameter_sets`.
pub fn cbs_h265_read_sei_active_parameter_sets(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIActiveParameterSets,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_active_parameter_sets_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_active_parameter_sets`.
pub fn cbs_h265_write_sei_active_parameter_sets(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIActiveParameterSets,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_active_parameter_sets_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_decoded_picture_hash_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut c: usize;
        let mut i: usize;
        header!($ctx, "Decoded Picture Hash");
        let sps = $ctx.priv_data.active_sps.clone();
        let Some(sps) = sps else {
            av_log_error!("No active SPS for decoded picture hash.\n");
            return Err(AVERROR_INVALIDDATA);
        };
        u!($dir, $ctx, $rw, 8, "hash_type", $current.hash_type, 0, 2);
        for c in 0..(if sps.chroma_format_idc == 0 { 1 } else { 3 }) {
            if $current.hash_type == 0 {
                for i in 0..16usize {
                    us!($dir, $ctx, $rw, 8, "picture_md5[c][i]", $current.picture_md5[c][i], 0x00, 0xff, 2, c, i);
                }
            } else if $current.hash_type == 1 {
                us!($dir, $ctx, $rw, 16, "picture_crc[c]", $current.picture_crc[c], 0x0000, 0xffff, 1, c);
            } else if $current.hash_type == 2 {
                us!($dir, $ctx, $rw, 32, "picture_checksum[c]", $current.picture_checksum[c], 0x00000000, 0xffffffff, 1, c);
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_decoded_picture_hash`.
pub fn cbs_h265_read_sei_decoded_picture_hash(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIDecodedPictureHash,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_decoded_picture_hash_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_decoded_picture_hash`.
pub fn cbs_h265_write_sei_decoded_picture_hash(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIDecodedPictureHash,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_decoded_picture_hash_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_time_code_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut i: usize;
        header!($ctx, "Time Code");
        u!($dir, $ctx, $rw, 2, "num_clock_ts", $current.num_clock_ts, 1, 3);
        for i in 0..$current.num_clock_ts as usize {
            flags!($dir, $ctx, $rw, "clock_timestamp_flag[i]", $current.clock_timestamp_flag[i], 1, i);
            if $current.clock_timestamp_flag[i] != 0 {
                flags!($dir, $ctx, $rw, "units_field_based_flag[i]", $current.units_field_based_flag[i], 1, i);
                us!($dir, $ctx, $rw, 5, "counting_type[i]", $current.counting_type[i], 0, 6, 1, i);
                flags!($dir, $ctx, $rw, "full_timestamp_flag[i]", $current.full_timestamp_flag[i], 1, i);
                flags!($dir, $ctx, $rw, "discontinuity_flag[i]", $current.discontinuity_flag[i], 1, i);
                flags!($dir, $ctx, $rw, "cnt_dropped_flag[i]", $current.cnt_dropped_flag[i], 1, i);
                ubs!($dir, $ctx, $rw, 9, "n_frames[i]", $current.n_frames[i], 1, i);
                if $current.full_timestamp_flag[i] != 0 {
                    us!($dir, $ctx, $rw, 6, "seconds_value[i]", $current.seconds_value[i], 0, 59, 1, i);
                    us!($dir, $ctx, $rw, 6, "minutes_value[i]", $current.minutes_value[i], 0, 59, 1, i);
                    us!($dir, $ctx, $rw, 5, "hours_value[i]", $current.hours_value[i], 0, 23, 1, i);
                } else {
                    flags!($dir, $ctx, $rw, "seconds_flag[i]", $current.seconds_flag[i], 1, i);
                    if $current.seconds_flag[i] != 0 {
                        us!($dir, $ctx, $rw, 6, "seconds_value[i]", $current.seconds_value[i], 0, 59, 1, i);
                        flags!($dir, $ctx, $rw, "minutes_flag[i]", $current.minutes_flag[i], 1, i);
                        if $current.minutes_flag[i] != 0 {
                            us!($dir, $ctx, $rw, 6, "minutes_value[i]", $current.minutes_value[i], 0, 59, 1, i);
                            flags!($dir, $ctx, $rw, "hours_flag[i]", $current.hours_flag[i], 1, i);
                            if $current.hours_flag[i] != 0 {
                                us!($dir, $ctx, $rw, 5, "hours_value[i]", $current.hours_value[i], 0, 23, 1, i);
                            }
                        }
                    }
                }
                ubs!($dir, $ctx, $rw, 5, "time_offset_length[i]", $current.time_offset_length[i], 1, i);
                if $current.time_offset_length[i] > 0 {
                    ibs!($dir, $ctx, $rw, $current.time_offset_length[i], "time_offset_value[i]", $current.time_offset_value[i], 1, i);
                } else {
                    infer!($dir, $current.time_offset_value[i], 0);
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_time_code`.
pub fn cbs_h265_read_sei_time_code(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEITimeCode,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_time_code_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_time_code`.
pub fn cbs_h265_write_sei_time_code(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEITimeCode,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_time_code_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_alpha_channel_info_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut length: i32;
        header!($ctx, "Alpha Channel Information");
        flag!($dir, $ctx, $rw, "alpha_channel_cancel_flag", $current.alpha_channel_cancel_flag);
        if $current.alpha_channel_cancel_flag == 0 {
            ub!($dir, $ctx, $rw, 3, "alpha_channel_use_idc", $current.alpha_channel_use_idc);
            ub!($dir, $ctx, $rw, 3, "alpha_channel_bit_depth_minus8", $current.alpha_channel_bit_depth_minus8);
            length = $current.alpha_channel_bit_depth_minus8 as i32 + 9;
            ub!($dir, $ctx, $rw, length, "alpha_transparent_value", $current.alpha_transparent_value);
            ub!($dir, $ctx, $rw, length, "alpha_opaque_value", $current.alpha_opaque_value);
            flag!($dir, $ctx, $rw, "alpha_channel_incr_flag", $current.alpha_channel_incr_flag);
            flag!($dir, $ctx, $rw, "alpha_channel_clip_flag", $current.alpha_channel_clip_flag);
            if $current.alpha_channel_clip_flag != 0 {
                flag!($dir, $ctx, $rw, "alpha_channel_clip_type_flag", $current.alpha_channel_clip_type_flag);
            }
        } else {
            infer!($dir, $current.alpha_channel_use_idc, 2);
            infer!($dir, $current.alpha_channel_incr_flag, 0);
            infer!($dir, $current.alpha_channel_clip_flag, 0);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sei_alpha_channel_info`.
pub fn cbs_h265_read_sei_alpha_channel_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEIAlphaChannelInfo,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_alpha_channel_info_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_alpha_channel_info`.
pub fn cbs_h265_write_sei_alpha_channel_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEIAlphaChannelInfo,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_alpha_channel_info_body!(write, ctx, rw, current, sei)
}

macro_rules! cbs_h265_sei_3d_reference_displays_info_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sei:ident) => {{
        let _ = $sei;
        let mut i: usize;
        let mut length: i32;
        header!($ctx, "Three Dimensional Reference Displays Information");
        ue!($dir, $ctx, $rw, "prec_ref_display_width", $current.prec_ref_display_width, 0, 31);
        flag!($dir, $ctx, $rw, "ref_viewing_distance_flag", $current.ref_viewing_distance_flag);
        if $current.ref_viewing_distance_flag != 0 {
            ue!($dir, $ctx, $rw, "prec_ref_viewing_dist", $current.prec_ref_viewing_dist, 0, 31);
        }
        ue!($dir, $ctx, $rw, "num_ref_displays_minus1", $current.num_ref_displays_minus1, 0, 31);
        for i in 0..=$current.num_ref_displays_minus1 as usize {
            ues!($dir, $ctx, $rw, "left_view_id[i]", $current.left_view_id[i], 0, max_uint_bits(15), 1, i);
            ues!($dir, $ctx, $rw, "right_view_id[i]", $current.right_view_id[i], 0, max_uint_bits(15), 1, i);
            us!($dir, $ctx, $rw, 6, "exponent_ref_display_width[i]", $current.exponent_ref_display_width[i], 0, 62, 1, i);
            if $current.exponent_ref_display_width[i] == 0 {
                length = (0i32).max($current.prec_ref_display_width as i32 - 30);
            } else {
                length = (0i32).max($current.exponent_ref_display_width[i] as i32 + $current.prec_ref_display_width as i32 - 31);
            }
            if length > 32 {
                av_log_error!("refDispWidthBits > 32 is not supported\n");
                return Err(AVERROR_PATCHWELCOME);
            }
            if length != 0 {
                ubs!($dir, $ctx, $rw, length, "mantissa_ref_display_width[i]", $current.mantissa_ref_display_width[i], 1, i);
            } else {
                infer!($dir, $current.mantissa_ref_display_width[i], 0);
            }
            if $current.ref_viewing_distance_flag != 0 {
                us!($dir, $ctx, $rw, 6, "exponent_ref_viewing_distance[i]", $current.exponent_ref_viewing_distance[i], 0, 62, 1, i);
                if $current.exponent_ref_viewing_distance[i] == 0 {
                    length = (0i32).max($current.prec_ref_viewing_dist as i32 - 30);
                } else {
                    length = (0i32).max($current.exponent_ref_viewing_distance[i] as i32 + $current.prec_ref_viewing_dist as i32 - 31);
                }
                if length > 32 {
                    av_log_error!("refViewDistBits > 32 is not supported\n");
                    return Err(AVERROR_PATCHWELCOME);
                }
                if length != 0 {
                    ubs!($dir, $ctx, $rw, length, "mantissa_ref_viewing_distance[i]", $current.mantissa_ref_viewing_distance[i], 1, i);
                } else {
                    infer!($dir, $current.mantissa_ref_viewing_distance[i], 0);
                }
            }
            flags!($dir, $ctx, $rw, "additional_shift_present_flag[i]", $current.additional_shift_present_flag[i], 1, i);
            if $current.additional_shift_present_flag[i] != 0 {
                us!($dir, $ctx, $rw, 10, "num_sample_shift_plus512[i]", $current.num_sample_shift_plus512[i], 0, 1023, 1, i);
            }
        }
        flag!($dir, $ctx, $rw, "three_dimensional_reference_displays_extension_flag", $current.three_dimensional_reference_displays_extension_flag);
        Ok(())
    }};
}

/// `cbs_h265_read_sei_3d_reference_displays_info`.
pub fn cbs_h265_read_sei_3d_reference_displays_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEI3DReferenceDisplaysInfo,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_3d_reference_displays_info_body!(read, ctx, rw, current, sei)
}

/// `cbs_h265_write_sei_3d_reference_displays_info`.
pub fn cbs_h265_write_sei_3d_reference_displays_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSEI3DReferenceDisplaysInfo,
    sei: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_h265_sei_3d_reference_displays_info_body!(write, ctx, rw, current, sei)
}

// ---------------------------------------------------------------------------
// cbs_sei.c — message layer.
// ---------------------------------------------------------------------------

/// `ff_cbs_sei_h265_types[]` (cbs_h265.c).  Trailing `type_ == -1` entry is
/// the `SEI_MESSAGE_TYPE_END` sentinel.
pub static FF_CBS_SEI_H265_TYPES: [SEIMessageTypeDescriptor; 12] = [
    SEIMessageTypeDescriptor { type_: SEI_TYPE_BUFFERING_PERIOD, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_PIC_TIMING, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_PAN_SCAN_RECT, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_RECOVERY_POINT, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_DISPLAY_ORIENTATION, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_ACTIVE_PARAMETER_SETS, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_DECODED_PICTURE_HASH, prefix: 0, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_TIME_CODE, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_ALPHA_CHANNEL_INFO, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: -1, prefix: 0, suffix: 0 },
];

/// `cbs_sei_common_types[]` (cbs_sei.c), minus the H.274-only entries
/// shadowed for H.265 (see module docs).
pub static CBS_SEI_COMMON_TYPES: [SEIMessageTypeDescriptor; 9] = [
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FILLER_PAYLOAD, prefix: 1, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35, prefix: 1, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_USER_DATA_UNREGISTERED, prefix: 1, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FRAME_PACKING_ARRANGEMENT, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: -1, prefix: 0, suffix: 0 },
];

/// `ff_cbs_sei_find_type` (cbs_sei.c).  H.265-only: the codec list is
/// `ff_cbs_sei_h265_types`, then the common list.
pub fn ff_cbs_sei_find_type(
    _ctx: &CodedBitstreamContext,
    payload_type: i32,
) -> Option<SEIMessageTypeDescriptor> {
    for t in FF_CBS_SEI_H265_TYPES.iter() {
        if t.type_ >= 0 && t.type_ == payload_type {
            return Some(*t);
        }
    }
    for t in CBS_SEI_COMMON_TYPES.iter() {
        if t.type_ >= 0 && t.type_ == payload_type {
            return Some(*t);
        }
    }
    None
}

/// `ff_cbs_sei_alloc_message_payload` (cbs_sei.c): zero-initialized
/// payload for a known type, or the raw-byte placeholder for unknown ones.
fn sei_alloc_payload(payload_type: u32, payload_size: u32) -> SeiPayload {
    // The SEI_TYPE_* constants are i32 (C enum); match on the cast value so
    // the constants can be used as literal patterns.
    match payload_type as i32 {
        SEI_TYPE_BUFFERING_PERIOD => SeiPayload::BufferingPeriod(H265RawSEIBufferingPeriod::default()),
        SEI_TYPE_PIC_TIMING => SeiPayload::PicTiming(H265RawSEIPicTiming::default()),
        SEI_TYPE_PAN_SCAN_RECT => SeiPayload::PanScanRect(H265RawSEIPanScanRect::default()),
        SEI_TYPE_RECOVERY_POINT => SeiPayload::RecoveryPoint(H265RawSEIRecoveryPoint::default()),
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => {
            SeiPayload::FilmGrainCharacteristics(H265RawFilmGrainCharacteristics::default())
        }
        SEI_TYPE_DISPLAY_ORIENTATION => {
            SeiPayload::DisplayOrientation(H265RawSEIDisplayOrientation::default())
        }
        SEI_TYPE_ACTIVE_PARAMETER_SETS => {
            SeiPayload::ActiveParameterSets(H265RawSEIActiveParameterSets::default())
        }
        SEI_TYPE_DECODED_PICTURE_HASH => {
            SeiPayload::DecodedPictureHash(H265RawSEIDecodedPictureHash::default())
        }
        SEI_TYPE_TIME_CODE => SeiPayload::TimeCode(H265RawSEITimeCode::default()),
        SEI_TYPE_ALPHA_CHANNEL_INFO => {
            SeiPayload::AlphaChannelInfo(H265RawSEIAlphaChannelInfo::default())
        }
        SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO => {
            SeiPayload::ThreeDimensionalReferenceDisplaysInfo(
                H265RawSEI3DReferenceDisplaysInfo::default(),
            )
        }
        SEI_TYPE_FILLER_PAYLOAD => SeiPayload::FillerPayload(SEIRawFillerPayload::default()),
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => {
            SeiPayload::UserDataRegistered(SEIRawUserDataRegistered::default())
        }
        SEI_TYPE_USER_DATA_UNREGISTERED => {
            SeiPayload::UserDataUnregistered(SEIRawUserDataUnregistered::default())
        }
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => {
            SeiPayload::FramePackingArrangement(SEIRawFramePackingArrangement::default())
        }
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => {
            SeiPayload::MasteringDisplayColourVolume(SEIRawMasteringDisplayColourVolume::default())
        }
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => {
            SeiPayload::ContentLightLevelInfo(SEIRawContentLightLevelInfo::default())
        }
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => {
            SeiPayload::AlternativeTransferCharacteristics(
                SEIRawAlternativeTransferCharacteristics::default(),
            )
        }
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => {
            SeiPayload::AmbientViewingEnvironment(SEIRawAmbientViewingEnvironment::default())
        }
        _ => SeiPayload::Unknown(vec![0u8; payload_size as usize]),
    }
}

/// Read dispatch for [`SeiPayload`] (C `desc->read`).
fn cbs_sei_read_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    payload: &mut SeiPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    match payload {
        SeiPayload::BufferingPeriod(p) => cbs_h265_read_sei_buffering_period(ctx, rw, p, state),
        SeiPayload::PicTiming(p) => cbs_h265_read_sei_pic_timing(ctx, rw, p, state),
        SeiPayload::PanScanRect(p) => cbs_h265_read_sei_pan_scan_rect(ctx, rw, p, state),
        SeiPayload::RecoveryPoint(p) => cbs_h265_read_sei_recovery_point(ctx, rw, p, state),
        SeiPayload::FilmGrainCharacteristics(p) => {
            cbs_h265_read_film_grain_characteristics(ctx, rw, p, state)
        }
        SeiPayload::DisplayOrientation(p) => cbs_h265_read_sei_display_orientation(ctx, rw, p, state),
        SeiPayload::ActiveParameterSets(p) => cbs_h265_read_sei_active_parameter_sets(ctx, rw, p, state),
        SeiPayload::DecodedPictureHash(p) => cbs_h265_read_sei_decoded_picture_hash(ctx, rw, p, state),
        SeiPayload::TimeCode(p) => cbs_h265_read_sei_time_code(ctx, rw, p, state),
        SeiPayload::AlphaChannelInfo(p) => cbs_h265_read_sei_alpha_channel_info(ctx, rw, p, state),
        SeiPayload::ThreeDimensionalReferenceDisplaysInfo(p) => {
            cbs_h265_read_sei_3d_reference_displays_info(ctx, rw, p, state)
        }
        SeiPayload::FillerPayload(p) => ff_cbs_sei_read_filler_payload(ctx, rw, p, state),
        SeiPayload::UserDataRegistered(p) => ff_cbs_sei_read_user_data_registered(ctx, rw, p, state),
        SeiPayload::UserDataUnregistered(p) => ff_cbs_sei_read_user_data_unregistered(ctx, rw, p, state),
        SeiPayload::FramePackingArrangement(p) => {
            ff_cbs_sei_read_frame_packing_arrangement(ctx, rw, p, state)
        }
        SeiPayload::MasteringDisplayColourVolume(p) => {
            ff_cbs_sei_read_mastering_display_colour_volume(ctx, rw, p, state)
        }
        SeiPayload::ContentLightLevelInfo(p) => {
            ff_cbs_sei_read_content_light_level_info(ctx, rw, p, state)
        }
        SeiPayload::AlternativeTransferCharacteristics(p) => {
            ff_cbs_sei_read_alternative_transfer_characteristics(ctx, rw, p, state)
        }
        SeiPayload::AmbientViewingEnvironment(p) => {
            ff_cbs_sei_read_ambient_viewing_environment(ctx, rw, p, state)
        }
        SeiPayload::Unknown(_) => Ok(()),
    }
}

/// Write dispatch for [`SeiPayload`] (C `desc->write`).
fn cbs_sei_write_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    payload: &mut SeiPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    match payload {
        SeiPayload::BufferingPeriod(p) => cbs_h265_write_sei_buffering_period(ctx, rw, p, state),
        SeiPayload::PicTiming(p) => cbs_h265_write_sei_pic_timing(ctx, rw, p, state),
        SeiPayload::PanScanRect(p) => cbs_h265_write_sei_pan_scan_rect(ctx, rw, p, state),
        SeiPayload::RecoveryPoint(p) => cbs_h265_write_sei_recovery_point(ctx, rw, p, state),
        SeiPayload::FilmGrainCharacteristics(p) => {
            cbs_h265_write_film_grain_characteristics(ctx, rw, p, state)
        }
        SeiPayload::DisplayOrientation(p) => cbs_h265_write_sei_display_orientation(ctx, rw, p, state),
        SeiPayload::ActiveParameterSets(p) => cbs_h265_write_sei_active_parameter_sets(ctx, rw, p, state),
        SeiPayload::DecodedPictureHash(p) => cbs_h265_write_sei_decoded_picture_hash(ctx, rw, p, state),
        SeiPayload::TimeCode(p) => cbs_h265_write_sei_time_code(ctx, rw, p, state),
        SeiPayload::AlphaChannelInfo(p) => cbs_h265_write_sei_alpha_channel_info(ctx, rw, p, state),
        SeiPayload::ThreeDimensionalReferenceDisplaysInfo(p) => {
            cbs_h265_write_sei_3d_reference_displays_info(ctx, rw, p, state)
        }
        SeiPayload::FillerPayload(p) => ff_cbs_sei_write_filler_payload(ctx, rw, p, state),
        SeiPayload::UserDataRegistered(p) => ff_cbs_sei_write_user_data_registered(ctx, rw, p, state),
        SeiPayload::UserDataUnregistered(p) => ff_cbs_sei_write_user_data_unregistered(ctx, rw, p, state),
        SeiPayload::FramePackingArrangement(p) => {
            ff_cbs_sei_write_frame_packing_arrangement(ctx, rw, p, state)
        }
        SeiPayload::MasteringDisplayColourVolume(p) => {
            ff_cbs_sei_write_mastering_display_colour_volume(ctx, rw, p, state)
        }
        SeiPayload::ContentLightLevelInfo(p) => {
            ff_cbs_sei_write_content_light_level_info(ctx, rw, p, state)
        }
        SeiPayload::AlternativeTransferCharacteristics(p) => {
            ff_cbs_sei_write_alternative_transfer_characteristics(ctx, rw, p, state)
        }
        SeiPayload::AmbientViewingEnvironment(p) => {
            ff_cbs_sei_write_ambient_viewing_environment(ctx, rw, p, state)
        }
        SeiPayload::Unknown(_) => Ok(()),
    }
}

/// `ff_cbs_sei_list_add` (cbs_sei.c).
pub fn ff_cbs_sei_list_add(list: &mut SEIRawMessageList) -> Result<(), i32> {
    // C grows the array to 2 * old_count + 1; Vec growth is equivalent.
    list.messages.push(SEIRawMessage::default());
    Ok(())
}

/// `ff_cbs_sei_free_message_list` (cbs_sei.c).
pub fn ff_cbs_sei_free_message_list(list: &mut SEIRawMessageList) {
    list.messages.clear();
}

/// `cbs_sei_get_message_list` (cbs_sei.c), H.265-only.
fn cbs_sei_get_message_list(unit: &CodedBitstreamUnit) -> Option<&SEIRawMessageList> {
    if unit.r#type != HEVC_NAL_SEI_PREFIX && unit.r#type != HEVC_NAL_SEI_SUFFIX {
        return None;
    }
    match unit.content.as_ref() {
        Some(H265Content::Sei(sei)) => Some(&sei.message_list),
        _ => None,
    }
}

fn cbs_sei_get_message_list_mut(unit: &mut CodedBitstreamUnit) -> Option<&mut SEIRawMessageList> {
    if unit.r#type != HEVC_NAL_SEI_PREFIX && unit.r#type != HEVC_NAL_SEI_SUFFIX {
        return None;
    }
    let content = unit.content.as_mut()?;
    let H265Content::Sei(sei) = content else { return None };
    // C mutates the unit content in place; ensure exclusive access (COW).
    if Arc::get_mut(sei).is_none() {
        let new = Arc::new((**sei).clone());
        *sei = new;
    }
    Some(&mut Arc::get_mut(sei).unwrap().message_list)
}

/// `ff_cbs_sei_add_message` (cbs_sei.c).  C takes `void *payload_data` /
/// `void *payload_ref`; the Rust API takes the payload value directly.
pub fn ff_cbs_sei_add_message(
    ctx: &mut CodedBitstreamContext,
    au: &mut CodedBitstreamFragment,
    prefix: bool,
    payload_type: u32,
    payload_data: SeiPayload,
) -> Result<(), i32> {
    if ff_cbs_sei_find_type(ctx, payload_type as i32).is_none() {
        return Err(AVERROR_EINVAL);
    }

    // cbs_sei_get_unit: find an existing SEI NAL unit of the right type,
    // or insert a new one before the first VCL (prefix) / after the last
    // VCL (suffix).
    let sei_type = if prefix {
        HEVC_NAL_SEI_PREFIX
    } else {
        HEVC_NAL_SEI_SUFFIX
    };
    let highest_vcl_type = HEVC_NAL_RSV_VCL31;

    let mut position = None;
    for (i, unit) in au.units.iter().enumerate() {
        if unit.r#type == sei_type {
            position = Some(i);
            break;
        }
    }
    let position = match position {
        Some(p) => p,
        None => {
            let p = if prefix {
                au.units
                    .iter()
                    .position(|u| u.r#type < highest_vcl_type)
                    .unwrap_or(au.units.len())
            } else {
                let mut p = au.units.len();
                for (i, u) in au.units.iter().enumerate().rev() {
                    if u.r#type < highest_vcl_type {
                        p = i + 1;
                        break;
                    }
                }
                p
            };
            ff_cbs_insert_unit_content(au, p as i32, sei_type, None)?;
            let unit = &mut au.units[p];
            ff_cbs_alloc_unit_content(ctx, unit)?;
            if let Some(H265Content::Sei(sei)) = unit.content.as_mut() {
                if let Some(s) = Arc::get_mut(sei) {
                    s.nal_unit_header = H265RawNALUnitHeader {
                        nal_unit_type: sei_type as u8,
                        nuh_layer_id: 0,
                        nuh_temporal_id_plus1: 1,
                    };
                }
            }
            p
        }
    };

    let list = cbs_sei_get_message_list_mut(&mut au.units[position])
        .ok_or(AVERROR_EINVAL)?;
    ff_cbs_sei_list_add(list)?;
    let message = list.messages.last_mut().unwrap();
    message.payload_type = payload_type;
    message.payload = Some(payload_data);
    Ok(())
}

/// `ff_cbs_sei_find_message` (cbs_sei.c).  `iter` holds the previous
/// `(unit_index, message_index)` match (C `SEIRawMessage **iter`); pass
/// `None` to start.  Returns the next match or `AVERROR_ENOENT`.
pub fn ff_cbs_sei_find_message(
    _ctx: &CodedBitstreamContext,
    au: &CodedBitstreamFragment,
    payload_type: u32,
    iter: &mut Option<(usize, usize)>,
) -> Result<(usize, usize), i32> {
    let mut found = false;
    for (i, unit) in au.units.iter().enumerate() {
        let Some(list) = cbs_sei_get_message_list(unit) else {
            continue;
        };
        for (j, message) in list.messages.iter().enumerate() {
            if message.payload_type == payload_type {
                if iter.is_none() || found {
                    *iter = Some((i, j));
                    return Ok((i, j));
                }
                if *iter == Some((i, j)) {
                    found = true;
                }
            }
        }
    }
    Err(AVERROR_ENOENT)
}

/// `cbs_sei_delete_message` (cbs_sei.c).
fn cbs_sei_delete_message(list: &mut SEIRawMessageList, position: usize) {
    debug_assert!(position < list.messages.len());
    list.messages.remove(position);
}

/// `ff_cbs_sei_delete_message_type` (cbs_sei.c).
pub fn ff_cbs_sei_delete_message_type(
    _ctx: &CodedBitstreamContext,
    au: &mut CodedBitstreamFragment,
    payload_type: u32,
) {
    for unit in au.units.iter_mut() {
        let Some(list) = cbs_sei_get_message_list_mut(unit) else {
            continue;
        };
        for j in (0..list.messages.len()).rev() {
            if list.messages[j].payload_type == payload_type {
                cbs_sei_delete_message(list, j);
            }
        }
    }
}

/// `ff_cbs_sei_read_message` (cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_read_message(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawMessage,
) -> Result<(), i32> {
    if ff_cbs_sei_find_type(ctx, current.payload_type as i32).is_some() {
        let mut state = SEIMessageState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        current.payload = Some(sei_alloc_payload(current.payload_type, current.payload_size));

        let start_position = rw.get_bits_count();
        cbs_sei_read_payload(ctx, rw, current.payload.as_mut().unwrap(), &mut state)?;
        let current_position = rw.get_bits_count();
        let bits_written = current_position - start_position;

        if rw.get_bits_count() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            // READ: derive extension_bit_length from the trailing bits.
            let mut tmp = *rw;
            let mut bits_left = 8 * current.payload_size as i32 - bits_written;
            if bits_left > 8 {
                tmp.skip_bits_long(bits_left - 8);
            }
            let trailing_bits = tmp.get_bits(bits_left.min(8));
            if trailing_bits == 0 {
                // The trailing bits must contain a bit_equal_to_one, so
                // they can't all be zero.
                return Err(AVERROR_INVALIDDATA);
            }
            let trailing_zero_bits = trailing_bits.trailing_zeros() as i32;
            current.extension_bit_length = (bits_left - 1 - trailing_zero_bits) as usize;

            if current.extension_bit_length > 0 {
                current.extension_data = vec![0u8; (current.extension_bit_length + 7) / 8];
                bits_left = current.extension_bit_length as i32;
                let mut i = 0usize;
                while bits_left > 0 {
                    let length = bits_left.min(8);
                    us!(read, ctx, rw, length, "reserved_payload_extension_data", current.extension_data[i], 0, max_uint_bits(length), 0);
                    bits_left -= length;
                    i += 1;
                }
            }

            fixed!(read, ctx, rw, 1, "bit_equal_to_one", 1);
            while rw.get_bits_count() % 8 != 0 {
                fixed!(read, ctx, rw, 1, "bit_equal_to_zero", 0);
            }
        }
    } else {
        current.payload = Some(SeiPayload::Unknown(vec![0u8; current.payload_size as usize]));
        let data = match current.payload.as_mut() {
            Some(SeiPayload::Unknown(d)) => d,
            _ => return Err(AVERROR_BUG),
        };
        for i in 0..current.payload_size as usize {
            us!(read, ctx, rw, 8, "payload_byte[i]", data[i], 0, 255, 1, i);
        }
    }

    Ok(())
}

/// `ff_cbs_sei_write_message` (cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_write_message(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut SEIRawMessage,
) -> Result<(), i32> {
    if ff_cbs_sei_find_type(ctx, current.payload_type as i32).is_some() {
        let mut state = SEIMessageState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        let start_position = rw.put_bits_count();
        cbs_sei_write_payload(ctx, rw, current.payload.as_mut().unwrap(), &mut state)?;
        let current_position = rw.put_bits_count();
        let bits_written = current_position - start_position;

        if rw.put_bits_count() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            if current.extension_bit_length > 0 {
                // allocate(current->extension_data, ...): NULL/length check
                // (C would dereference NULL; the safe port errors).
                if current.extension_data.len() < (current.extension_bit_length + 7) / 8 {
                    av_log_error!("extension_data must be set for writing.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut bits_left = current.extension_bit_length as i32;
                let mut i = 0usize;
                while bits_left > 0 {
                    let length = bits_left.min(8);
                    us!(write, ctx, rw, length, "reserved_payload_extension_data", current.extension_data[i], 0, max_uint_bits(length), 0);
                    bits_left -= length;
                    i += 1;
                }
            }
            fixed!(write, ctx, rw, 1, "bit_equal_to_one", 1);
            while rw.put_bits_count() % 8 != 0 {
                fixed!(write, ctx, rw, 1, "bit_equal_to_zero", 0);
            }
        }

        current.payload_size = ((rw.put_bits_count() - start_position) / 8) as u32;
    } else {
        // allocate(current->payload, current->payload_size): NULL check.
        if current.payload.is_none() {
            av_log_error!("payload must be set for writing.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        let data = match current.payload.as_mut() {
            Some(SeiPayload::Unknown(d)) => d,
            _ => {
                av_log_error!("payload type mismatch for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
        };
        if data.len() < current.payload_size as usize {
            av_log_error!("payload too short for writing.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..current.payload_size as usize {
            us!(write, ctx, rw, 8, "payload_byte[i]", data[i], 0, 255, 1, i);
        }
    }

    Ok(())
}

/// `ff_cbs_sei_read_message_list` (cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_read_message_list(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawMessageList,
    _prefix: bool,
) -> Result<(), i32> {
    loop {
        let mut payload_type: u32 = 0;
        let mut payload_size: u32 = 0;

        while rw.show_bits(8) == 0xff {
            fixed!(read, ctx, rw, 8, "ff_byte", 0xff);
            payload_type += 255;
        }
        let mut tmp: u32;
        xu!(read, ctx, rw, 8, "last_payload_type_byte", tmp, 0, 254);
        payload_type += tmp;

        while rw.show_bits(8) == 0xff {
            fixed!(read, ctx, rw, 8, "ff_byte", 0xff);
            payload_size += 255;
        }
        xu!(read, ctx, rw, 8, "last_payload_size_byte", tmp, 0, 254);
        payload_size += tmp;

        // There must be space remaining for both the payload and the
        // trailing bits on the SEI NAL unit.
        if payload_size + 1 > (rw.bits_left() / 8) as u32 {
            av_log_error!(
                "Invalid SEI message: payload_size too large ({} bytes).\n",
                payload_size
            );
            return Err(AVERROR_INVALIDDATA);
        }

        // init_get_bits(&payload_gbc, rw->buffer, get_bits_count(rw) + 8 *
        // payload_size); skip_bits_long(&payload_gbc, get_bits_count(rw));
        // The payload is byte-aligned here; a sub-slice of exactly the
        // payload bytes gives the same readable window (see module docs).
        let bit_pos = rw.get_bits_count();
        debug_assert_eq!(bit_pos % 8, 0);
        let start_byte = (bit_pos / 8) as usize;
        let end_byte = (start_byte + payload_size as usize).min(rw.buffer().len());
        let mut payload_gbc = GetBitContext::init_get_bits(&rw.buffer()[start_byte..end_byte]);

        if ctx.priv_data.common.nb_sei_messages >= MAX_FRAGMENT_SEI_MESSAGES {
            av_log_error!("Too many SEI messages in a fragment.\n");
            return Err(AVERROR_PATCHWELCOME);
        }
        ctx.priv_data.common.nb_sei_messages += 1;

        ff_cbs_sei_list_add(current)?;
        let message = current.messages.last_mut().unwrap();
        message.payload_type = payload_type;
        message.payload_size = payload_size;

        ff_cbs_sei_read_message(ctx, &mut payload_gbc, message)?;

        rw.skip_bits_long(8 * payload_size as i32);

        if ff_cbs_h2645_read_more_rbsp_data(rw) == 0 {
            break;
        }
    }
    Ok(())
}

/// `ff_cbs_sei_write_message_list` (cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_write_message_list(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut SEIRawMessageList,
    _prefix: bool,
) -> Result<(), i32> {
    for k in 0..current.messages.len() {
        // We write the payload twice in order to find the size.  Trace
        // output is switched off for the first write (trace is not ported,
        // so this is just the state save/restore).
        let start_state = rw.clone();
        for _i in 0..2 {
            *rw = start_state.clone();

            let message = &mut current.messages[k];

            let mut tmp = message.payload_type;
            while tmp >= 255 {
                fixed!(write, ctx, rw, 8, "ff_byte", 0xff);
                tmp -= 255;
            }
            xu!(write, ctx, rw, 8, "last_payload_type_byte", tmp, 0, 254);

            let mut tmp = message.payload_size;
            while tmp >= 255 {
                fixed!(write, ctx, rw, 8, "ff_byte", 0xff);
                tmp -= 255;
            }
            xu!(write, ctx, rw, 8, "last_payload_size_byte", tmp, 0, 254);

            ff_cbs_sei_write_message(ctx, rw, message)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// cbs_h265_syntax_template.c — H.265 syntax-element read/write pairs.
//
// Each function body is a macro instantiated once for `read` and once for
// `write`, so the two directions cannot diverge (the C file includes the
// template twice with different macro definitions).  `#ifdef READ` blocks
// become `if_read!`/`if_write!`.
// ---------------------------------------------------------------------------

// byte_alignment(rw): get_bits_count % 8 (read) / put_bits_count % 8 (write).
macro_rules! byte_alignment {
    (read, $rw:expr) => {
        $rw.get_bits_count() % 8
    };
    (write, $rw:expr) => {
        $rw.put_bits_count() % 8
    };
}

// Direction dispatchers: FUNC(name) in the C template expands to
// cbs_h265_read_name / cbs_h265_write_name (or the ff_cbs_sei_* exports for
// the SEI layer) depending on the inclusion direction.  These macros are
// the Rust equivalent, forwarding all arguments.
macro_rules! cbs_h265_nal_unit_header {
    (read, $($args:tt)*) => { cbs_h265_read_nal_unit_header($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_nal_unit_header($($args)*) };
}
macro_rules! cbs_h265_rbsp_trailing_bits {
    (read, $($args:tt)*) => { cbs_h265_read_rbsp_trailing_bits($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_rbsp_trailing_bits($($args)*) };
}
macro_rules! cbs_h265_byte_alignment {
    (read, $($args:tt)*) => { cbs_h265_read_byte_alignment($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_byte_alignment($($args)*) };
}
macro_rules! cbs_h265_extension_data {
    (read, $($args:tt)*) => { cbs_h265_read_extension_data($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_extension_data($($args)*) };
}
macro_rules! cbs_h265_profile_tier_level {
    (read, $($args:tt)*) => { cbs_h265_read_profile_tier_level($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_profile_tier_level($($args)*) };
}
macro_rules! cbs_h265_sub_layer_hrd_parameters {
    (read, $($args:tt)*) => { cbs_h265_read_sub_layer_hrd_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_sub_layer_hrd_parameters($($args)*) };
}
macro_rules! cbs_h265_hrd_parameters {
    (read, $($args:tt)*) => { cbs_h265_read_hrd_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_hrd_parameters($($args)*) };
}
macro_rules! cbs_h265_vui_parameters {
    (read, $($args:tt)*) => { cbs_h265_read_vui_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_vui_parameters($($args)*) };
}
macro_rules! cbs_h265_vui_parameters_default {
    (read, $($args:tt)*) => { cbs_h265_read_vui_parameters_default($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_vui_parameters_default($($args)*) };
}
macro_rules! cbs_h265_vps {
    (read, $($args:tt)*) => { cbs_h265_read_vps($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_vps($($args)*) };
}
macro_rules! cbs_h265_st_ref_pic_set {
    (read, $($args:tt)*) => { cbs_h265_read_st_ref_pic_set($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_st_ref_pic_set($($args)*) };
}
macro_rules! cbs_h265_scaling_list_data {
    (read, $($args:tt)*) => { cbs_h265_read_scaling_list_data($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_scaling_list_data($($args)*) };
}
macro_rules! cbs_h265_sps_range_extension {
    (read, $($args:tt)*) => { cbs_h265_read_sps_range_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_sps_range_extension($($args)*) };
}
macro_rules! cbs_h265_sps_scc_extension {
    (read, $($args:tt)*) => { cbs_h265_read_sps_scc_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_sps_scc_extension($($args)*) };
}
macro_rules! cbs_h265_sps_multilayer_extension {
    (read, $($args:tt)*) => { cbs_h265_read_sps_multilayer_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_sps_multilayer_extension($($args)*) };
}
macro_rules! cbs_h265_sps {
    (read, $($args:tt)*) => { cbs_h265_read_sps($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_sps($($args)*) };
}
macro_rules! cbs_h265_pps_range_extension {
    (read, $($args:tt)*) => { cbs_h265_read_pps_range_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_pps_range_extension($($args)*) };
}
macro_rules! cbs_h265_colour_mapping_octants {
    (read, $($args:tt)*) => { cbs_h265_read_colour_mapping_octants($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_colour_mapping_octants($($args)*) };
}
macro_rules! cbs_h265_colour_mapping_table {
    (read, $($args:tt)*) => { cbs_h265_read_colour_mapping_table($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_colour_mapping_table($($args)*) };
}
macro_rules! cbs_h265_pps_multilayer_extension {
    (read, $($args:tt)*) => { cbs_h265_read_pps_multilayer_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_pps_multilayer_extension($($args)*) };
}
macro_rules! cbs_h265_pps_scc_extension {
    (read, $($args:tt)*) => { cbs_h265_read_pps_scc_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_pps_scc_extension($($args)*) };
}
macro_rules! cbs_h265_pps {
    (read, $($args:tt)*) => { cbs_h265_read_pps($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_pps($($args)*) };
}
macro_rules! cbs_h265_aud {
    (read, $($args:tt)*) => { cbs_h265_read_aud($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_aud($($args)*) };
}
macro_rules! cbs_h265_ref_pic_lists_modification {
    (read, $($args:tt)*) => { cbs_h265_read_ref_pic_lists_modification($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_ref_pic_lists_modification($($args)*) };
}
macro_rules! cbs_h265_pred_weight_table {
    (read, $($args:tt)*) => { cbs_h265_read_pred_weight_table($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_pred_weight_table($($args)*) };
}
macro_rules! cbs_h265_slice_segment_header {
    (read, $($args:tt)*) => { cbs_h265_read_slice_segment_header($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_slice_segment_header($($args)*) };
}
macro_rules! cbs_h265_sei {
    (read, $($args:tt)*) => { cbs_h265_read_sei($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_sei($($args)*) };
}
macro_rules! cbs_h265_filler {
    (read, $($args:tt)*) => { cbs_h265_read_filler($($args)*) };
    (write, $($args:tt)*) => { cbs_h265_write_filler($($args)*) };
}
macro_rules! cbs_sei_message_list {
    (read, $($args:tt)*) => { ff_cbs_sei_read_message_list($($args)*) };
    (write, $($args:tt)*) => { ff_cbs_sei_write_message_list($($args)*) };
}
macro_rules! cbs_sei_message {
    (read, $($args:tt)*) => { ff_cbs_sei_read_message($($args)*) };
    (write, $($args:tt)*) => { ff_cbs_sei_write_message($($args)*) };
}

// profile_compatible(x) / sub_layer_profile_compatible(x) (cbs_h265_syntax_template.c).
macro_rules! profile_compatible {
    ($current:expr, $x:expr) => {
        ($current.general_profile_idc as usize == $x)
            || ($current.general_profile_compatibility_flag[$x] != 0)
    };
}
macro_rules! sub_layer_profile_compatible {
    ($current:expr, $i:expr, $x:expr) => {
        ($current.sub_layer_profile_idc[$i] as usize == $x)
            || ($current.sub_layer_profile_compatibility_flag[$i][$x] != 0)
    };
}

macro_rules! cbs_h265_rbsp_trailing_bits_body {
    ($dir:ident, $ctx:ident, $rw:ident) => {{
        fixed!($dir, $ctx, $rw, 1, "rbsp_stop_one_bit", 1);
        while byte_alignment!($dir, $rw) != 0 {
            fixed!($dir, $ctx, $rw, 1, "rbsp_alignment_zero_bit", 0);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_rbsp_trailing_bits`.
pub fn cbs_h265_read_rbsp_trailing_bits(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    cbs_h265_rbsp_trailing_bits_body!(read, ctx, rw)
}

/// `cbs_h265_write_rbsp_trailing_bits`.
pub fn cbs_h265_write_rbsp_trailing_bits(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
) -> Result<(), i32> {
    cbs_h265_rbsp_trailing_bits_body!(write, ctx, rw)
}

macro_rules! cbs_h265_nal_unit_header_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $expected_nal_unit_type:expr) => {{
        fixed!($dir, $ctx, $rw, 1, "forbidden_zero_bit", 0);
        if $expected_nal_unit_type >= 0 {
            u!($dir, $ctx, $rw, 6, "nal_unit_type", $current.nal_unit_type, $expected_nal_unit_type, $expected_nal_unit_type);
        } else {
            ub!($dir, $ctx, $rw, 6, "nal_unit_type", $current.nal_unit_type);
        }
        u!($dir, $ctx, $rw, 6, "nuh_layer_id", $current.nuh_layer_id, 0, 62);
        u!($dir, $ctx, $rw, 3, "nuh_temporal_id_plus1", $current.nuh_temporal_id_plus1, 1, 7);
        Ok(())
    }};
}

/// `cbs_h265_read_nal_unit_header`.
pub fn cbs_h265_read_nal_unit_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawNALUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    cbs_h265_nal_unit_header_body!(read, ctx, rw, current, expected_nal_unit_type)
}

/// `cbs_h265_write_nal_unit_header`.
pub fn cbs_h265_write_nal_unit_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawNALUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    cbs_h265_nal_unit_header_body!(write, ctx, rw, current, expected_nal_unit_type)
}

macro_rules! cbs_h265_byte_alignment_body {
    ($dir:ident, $ctx:ident, $rw:ident) => {{
        fixed!($dir, $ctx, $rw, 1, "alignment_bit_equal_to_one", 1);
        while byte_alignment!($dir, $rw) != 0 {
            fixed!($dir, $ctx, $rw, 1, "alignment_bit_equal_to_zero", 0);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_byte_alignment`.
pub fn cbs_h265_read_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    cbs_h265_byte_alignment_body!(read, ctx, rw)
}

/// `cbs_h265_write_byte_alignment`.
pub fn cbs_h265_write_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
) -> Result<(), i32> {
    cbs_h265_byte_alignment_body!(write, ctx, rw)
}

macro_rules! cbs_h265_extension_data_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        if_read!($dir, {
            let start = *$rw;
            let mut k: usize = 0;
            while ff_cbs_h2645_read_more_rbsp_data($rw) != 0 {
                $rw.skip_bits(1);
                k += 1;
            }
            $current.bit_length = k;
            if k > 0 {
                *$rw = start;
                // allocate(current->data, (current->bit_length + 7) / 8)
                $current.data = vec![0u8; (k + 7) / 8];
                for k in 0..k {
                    let mut bit: u32 = 0;
                    xu!($dir, $ctx, $rw, 1, "extension_data", bit, 0, 1);
                    $current.data[k / 8] |= (bit as u8) << (7 - k % 8);
                }
            }
        });
        if_write!($dir, {
            // C dereferences current->data without a check; the safe port
            // rejects a short buffer instead of panicking.
            if $current.bit_length > 0 && $current.data.len() < ($current.bit_length + 7) / 8 {
                av_log_error!("extension_data must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            for k in 0..$current.bit_length {
                let bit = ($current.data[k / 8] >> (7 - k % 8)) & 1;
                xu!($dir, $ctx, $rw, 1, "extension_data", bit, 0, 1);
            }
        });
        Ok(())
    }};
}

/// `cbs_h265_read_extension_data`.
pub fn cbs_h265_read_extension_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawExtensionData,
) -> Result<(), i32> {
    cbs_h265_extension_data_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_extension_data`.
pub fn cbs_h265_write_extension_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawExtensionData,
) -> Result<(), i32> {
    cbs_h265_extension_data_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_profile_tier_level_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $profile_present_flag:expr, $max_num_sub_layers_minus1:expr) => {{
        let mut i: usize;
        let mut j: usize;
        if $profile_present_flag != 0 {
            u!($dir, $ctx, $rw, 2, "general_profile_space", $current.general_profile_space, 0, 0);
            flag!($dir, $ctx, $rw, "general_tier_flag", $current.general_tier_flag);
            ub!($dir, $ctx, $rw, 5, "general_profile_idc", $current.general_profile_idc);
            for j in 0..32usize {
                flags!($dir, $ctx, $rw, "general_profile_compatibility_flag[j]", $current.general_profile_compatibility_flag[j], 1, j);
            }
            flag!($dir, $ctx, $rw, "general_progressive_source_flag", $current.general_progressive_source_flag);
            flag!($dir, $ctx, $rw, "general_interlaced_source_flag", $current.general_interlaced_source_flag);
            flag!($dir, $ctx, $rw, "general_non_packed_constraint_flag", $current.general_non_packed_constraint_flag);
            flag!($dir, $ctx, $rw, "general_frame_only_constraint_flag", $current.general_frame_only_constraint_flag);
            if profile_compatible!($current, 4)
                || profile_compatible!($current, 5)
                || profile_compatible!($current, 6)
                || profile_compatible!($current, 7)
                || profile_compatible!($current, 8)
                || profile_compatible!($current, 9)
                || profile_compatible!($current, 10)
                || profile_compatible!($current, 11)
            {
                flag!($dir, $ctx, $rw, "general_max_12bit_constraint_flag", $current.general_max_12bit_constraint_flag);
                flag!($dir, $ctx, $rw, "general_max_10bit_constraint_flag", $current.general_max_10bit_constraint_flag);
                flag!($dir, $ctx, $rw, "general_max_8bit_constraint_flag", $current.general_max_8bit_constraint_flag);
                flag!($dir, $ctx, $rw, "general_max_422chroma_constraint_flag", $current.general_max_422chroma_constraint_flag);
                flag!($dir, $ctx, $rw, "general_max_420chroma_constraint_flag", $current.general_max_420chroma_constraint_flag);
                flag!($dir, $ctx, $rw, "general_max_monochrome_constraint_flag", $current.general_max_monochrome_constraint_flag);
                flag!($dir, $ctx, $rw, "general_intra_constraint_flag", $current.general_intra_constraint_flag);
                flag!($dir, $ctx, $rw, "general_one_picture_only_constraint_flag", $current.general_one_picture_only_constraint_flag);
                flag!($dir, $ctx, $rw, "general_lower_bit_rate_constraint_flag", $current.general_lower_bit_rate_constraint_flag);
                if profile_compatible!($current, 5)
                    || profile_compatible!($current, 9)
                    || profile_compatible!($current, 10)
                    || profile_compatible!($current, 11)
                {
                    flag!($dir, $ctx, $rw, "general_max_14bit_constraint_flag", $current.general_max_14bit_constraint_flag);
                    fixed!($dir, $ctx, $rw, 24, "general_reserved_zero_33bits", 0);
                    fixed!($dir, $ctx, $rw, 9, "general_reserved_zero_33bits", 0);
                } else {
                    fixed!($dir, $ctx, $rw, 24, "general_reserved_zero_34bits", 0);
                    fixed!($dir, $ctx, $rw, 10, "general_reserved_zero_34bits", 0);
                }
            } else if profile_compatible!($current, 2) {
                fixed!($dir, $ctx, $rw, 7, "general_reserved_zero_7bits", 0);
                flag!($dir, $ctx, $rw, "general_one_picture_only_constraint_flag", $current.general_one_picture_only_constraint_flag);
                fixed!($dir, $ctx, $rw, 24, "general_reserved_zero_35bits", 0);
                fixed!($dir, $ctx, $rw, 11, "general_reserved_zero_35bits", 0);
            } else {
                fixed!($dir, $ctx, $rw, 24, "general_reserved_zero_43bits", 0);
                fixed!($dir, $ctx, $rw, 19, "general_reserved_zero_43bits", 0);
            }
            if profile_compatible!($current, 1)
                || profile_compatible!($current, 2)
                || profile_compatible!($current, 3)
                || profile_compatible!($current, 4)
                || profile_compatible!($current, 5)
                || profile_compatible!($current, 9)
                || profile_compatible!($current, 11)
            {
                flag!($dir, $ctx, $rw, "general_inbld_flag", $current.general_inbld_flag);
            } else {
                fixed!($dir, $ctx, $rw, 1, "general_reserved_zero_bit", 0);
            }
        }
        ub!($dir, $ctx, $rw, 8, "general_level_idc", $current.general_level_idc);
        for i in 0..($max_num_sub_layers_minus1).max(0) as usize {
            flags!($dir, $ctx, $rw, "sub_layer_profile_present_flag[i]", $current.sub_layer_profile_present_flag[i], 1, i);
            flags!($dir, $ctx, $rw, "sub_layer_level_present_flag[i]", $current.sub_layer_level_present_flag[i], 1, i);
        }
        if $max_num_sub_layers_minus1 > 0 {
            for i in ($max_num_sub_layers_minus1).max(0) as usize..8usize {
                fixed!($dir, $ctx, $rw, 2, "reserved_zero_2bits", 0);
            }
        }
        for i in 0..($max_num_sub_layers_minus1).max(0) as usize {
            if $current.sub_layer_profile_present_flag[i] != 0 {
                us!($dir, $ctx, $rw, 2, "sub_layer_profile_space[i]", $current.sub_layer_profile_space[i], 0, 0, 1, i);
                flags!($dir, $ctx, $rw, "sub_layer_tier_flag[i]", $current.sub_layer_tier_flag[i], 1, i);
                ubs!($dir, $ctx, $rw, 5, "sub_layer_profile_idc[i]", $current.sub_layer_profile_idc[i], 1, i);
                for j in 0..32usize {
                    flags!($dir, $ctx, $rw, "sub_layer_profile_compatibility_flag[i][j]", $current.sub_layer_profile_compatibility_flag[i][j], 2, i, j);
                }
                flags!($dir, $ctx, $rw, "sub_layer_progressive_source_flag[i]", $current.sub_layer_progressive_source_flag[i], 1, i);
                flags!($dir, $ctx, $rw, "sub_layer_interlaced_source_flag[i]", $current.sub_layer_interlaced_source_flag[i], 1, i);
                flags!($dir, $ctx, $rw, "sub_layer_non_packed_constraint_flag[i]", $current.sub_layer_non_packed_constraint_flag[i], 1, i);
                flags!($dir, $ctx, $rw, "sub_layer_frame_only_constraint_flag[i]", $current.sub_layer_frame_only_constraint_flag[i], 1, i);
                if sub_layer_profile_compatible!($current, i, 4)
                    || sub_layer_profile_compatible!($current, i, 5)
                    || sub_layer_profile_compatible!($current, i, 6)
                    || sub_layer_profile_compatible!($current, i, 7)
                    || sub_layer_profile_compatible!($current, i, 8)
                    || sub_layer_profile_compatible!($current, i, 9)
                    || sub_layer_profile_compatible!($current, i, 10)
                    || sub_layer_profile_compatible!($current, i, 11)
                {
                    flags!($dir, $ctx, $rw, "sub_layer_max_12bit_constraint_flag[i]", $current.sub_layer_max_12bit_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_max_10bit_constraint_flag[i]", $current.sub_layer_max_10bit_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_max_8bit_constraint_flag[i]", $current.sub_layer_max_8bit_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_max_422chroma_constraint_flag[i]", $current.sub_layer_max_422chroma_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_max_420chroma_constraint_flag[i]", $current.sub_layer_max_420chroma_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_max_monochrome_constraint_flag[i]", $current.sub_layer_max_monochrome_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_intra_constraint_flag[i]", $current.sub_layer_intra_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_one_picture_only_constraint_flag[i]", $current.sub_layer_one_picture_only_constraint_flag[i], 1, i);
                    flags!($dir, $ctx, $rw, "sub_layer_lower_bit_rate_constraint_flag[i]", $current.sub_layer_lower_bit_rate_constraint_flag[i], 1, i);
                    if sub_layer_profile_compatible!($current, i, 5)
                        || sub_layer_profile_compatible!($current, i, 9)
                        || sub_layer_profile_compatible!($current, i, 10)
                        || sub_layer_profile_compatible!($current, i, 11)
                    {
                        flags!($dir, $ctx, $rw, "sub_layer_max_14bit_constraint_flag[i]", $current.sub_layer_max_14bit_constraint_flag[i], 1, i);
                        fixed!($dir, $ctx, $rw, 24, "sub_layer_reserved_zero_33bits", 0);
                        fixed!($dir, $ctx, $rw, 9, "sub_layer_reserved_zero_33bits", 0);
                    } else {
                        fixed!($dir, $ctx, $rw, 24, "sub_layer_reserved_zero_34bits", 0);
                        fixed!($dir, $ctx, $rw, 10, "sub_layer_reserved_zero_34bits", 0);
                    }
                } else if sub_layer_profile_compatible!($current, i, 2) {
                    fixed!($dir, $ctx, $rw, 7, "sub_layer_reserved_zero_7bits", 0);
                    flags!($dir, $ctx, $rw, "sub_layer_one_picture_only_constraint_flag[i]", $current.sub_layer_one_picture_only_constraint_flag[i], 1, i);
                    fixed!($dir, $ctx, $rw, 24, "sub_layer_reserved_zero_43bits", 0);
                    fixed!($dir, $ctx, $rw, 11, "sub_layer_reserved_zero_43bits", 0);
                } else {
                    fixed!($dir, $ctx, $rw, 24, "sub_layer_reserved_zero_43bits", 0);
                    fixed!($dir, $ctx, $rw, 19, "sub_layer_reserved_zero_43bits", 0);
                }
                if sub_layer_profile_compatible!($current, i, 1)
                    || sub_layer_profile_compatible!($current, i, 2)
                    || sub_layer_profile_compatible!($current, i, 3)
                    || sub_layer_profile_compatible!($current, i, 4)
                    || sub_layer_profile_compatible!($current, i, 5)
                    || sub_layer_profile_compatible!($current, i, 9)
                    || sub_layer_profile_compatible!($current, i, 11)
                {
                    flags!($dir, $ctx, $rw, "sub_layer_inbld_flag[i]", $current.sub_layer_inbld_flag[i], 1, i);
                } else {
                    fixed!($dir, $ctx, $rw, 1, "sub_layer_reserved_zero_bit", 0);
                }
            }
            if $current.sub_layer_level_present_flag[i] != 0 {
                ubs!($dir, $ctx, $rw, 8, "sub_layer_level_idc[i]", $current.sub_layer_level_idc[i], 1, i);
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_profile_tier_level`.
pub fn cbs_h265_read_profile_tier_level(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawProfileTierLevel,
    profile_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    cbs_h265_profile_tier_level_body!(read, ctx, rw, current, profile_present_flag, max_num_sub_layers_minus1)
}

/// `cbs_h265_write_profile_tier_level`.
pub fn cbs_h265_write_profile_tier_level(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawProfileTierLevel,
    profile_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    cbs_h265_profile_tier_level_body!(write, ctx, rw, current, profile_present_flag, max_num_sub_layers_minus1)
}

macro_rules! cbs_h265_sub_layer_hrd_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $hrd:ident, $nal:expr, $sub_layer_id:expr) => {{
        let mut i: usize;
        let cpb_cnt_minus1 = $hrd.cpb_cnt_minus1[$sub_layer_id as usize];
        let sub_pic_hrd_params_present_flag = $hrd.sub_pic_hrd_params_present_flag;
        let current = if $nal != 0 {
            mref!($dir, $hrd.nal_sub_layer_hrd_parameters[$sub_layer_id as usize])
        } else {
            mref!($dir, $hrd.vcl_sub_layer_hrd_parameters[$sub_layer_id as usize])
        };
        for i in 0..=cpb_cnt_minus1 as usize {
            ues!($dir, $ctx, $rw, "bit_rate_value_minus1[i]", current.bit_rate_value_minus1[i], 0, u32::MAX - 1, 1, i);
            ues!($dir, $ctx, $rw, "cpb_size_value_minus1[i]", current.cpb_size_value_minus1[i], 0, u32::MAX - 1, 1, i);
            if sub_pic_hrd_params_present_flag != 0 {
                ues!($dir, $ctx, $rw, "cpb_size_du_value_minus1[i]", current.cpb_size_du_value_minus1[i], 0, u32::MAX - 1, 1, i);
                ues!($dir, $ctx, $rw, "bit_rate_du_value_minus1[i]", current.bit_rate_du_value_minus1[i], 0, u32::MAX - 1, 1, i);
            }
            flags!($dir, $ctx, $rw, "cbr_flag[i]", current.cbr_flag[i], 1, i);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_sub_layer_hrd_parameters`.
pub fn cbs_h265_read_sub_layer_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    hrd: &mut H265RawHRDParameters,
    nal: i32,
    sub_layer_id: i32,
) -> Result<(), i32> {
    cbs_h265_sub_layer_hrd_parameters_body!(read, ctx, rw, hrd, nal, sub_layer_id)
}

/// `cbs_h265_write_sub_layer_hrd_parameters`.
pub fn cbs_h265_write_sub_layer_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    hrd: &H265RawHRDParameters,
    nal: i32,
    sub_layer_id: i32,
) -> Result<(), i32> {
    cbs_h265_sub_layer_hrd_parameters_body!(write, ctx, rw, hrd, nal, sub_layer_id)
}

macro_rules! cbs_h265_hrd_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $common_inf_present_flag:expr, $max_num_sub_layers_minus1:expr) => {{
        let mut i: usize;
        if $common_inf_present_flag != 0 {
            flag!($dir, $ctx, $rw, "nal_hrd_parameters_present_flag", $current.nal_hrd_parameters_present_flag);
            flag!($dir, $ctx, $rw, "vcl_hrd_parameters_present_flag", $current.vcl_hrd_parameters_present_flag);
            if $current.nal_hrd_parameters_present_flag != 0 || $current.vcl_hrd_parameters_present_flag != 0 {
                flag!($dir, $ctx, $rw, "sub_pic_hrd_params_present_flag", $current.sub_pic_hrd_params_present_flag);
                if $current.sub_pic_hrd_params_present_flag != 0 {
                    ub!($dir, $ctx, $rw, 8, "tick_divisor_minus2", $current.tick_divisor_minus2);
                    ub!($dir, $ctx, $rw, 5, "du_cpb_removal_delay_increment_length_minus1", $current.du_cpb_removal_delay_increment_length_minus1);
                    flag!($dir, $ctx, $rw, "sub_pic_cpb_params_in_pic_timing_sei_flag", $current.sub_pic_cpb_params_in_pic_timing_sei_flag);
                    ub!($dir, $ctx, $rw, 5, "dpb_output_delay_du_length_minus1", $current.dpb_output_delay_du_length_minus1);
                }
                ub!($dir, $ctx, $rw, 4, "bit_rate_scale", $current.bit_rate_scale);
                ub!($dir, $ctx, $rw, 4, "cpb_size_scale", $current.cpb_size_scale);
                if $current.sub_pic_hrd_params_present_flag != 0 {
                    ub!($dir, $ctx, $rw, 4, "cpb_size_du_scale", $current.cpb_size_du_scale);
                }
                ub!($dir, $ctx, $rw, 5, "initial_cpb_removal_delay_length_minus1", $current.initial_cpb_removal_delay_length_minus1);
                ub!($dir, $ctx, $rw, 5, "au_cpb_removal_delay_length_minus1", $current.au_cpb_removal_delay_length_minus1);
                ub!($dir, $ctx, $rw, 5, "dpb_output_delay_length_minus1", $current.dpb_output_delay_length_minus1);
            } else {
                infer!($dir, $current.sub_pic_hrd_params_present_flag, 0);
                infer!($dir, $current.initial_cpb_removal_delay_length_minus1, 23);
                infer!($dir, $current.au_cpb_removal_delay_length_minus1, 23);
                infer!($dir, $current.dpb_output_delay_length_minus1, 23);
            }
        }
        for i in 0..=($max_num_sub_layers_minus1).max(0) as usize {
            flags!($dir, $ctx, $rw, "fixed_pic_rate_general_flag[i]", $current.fixed_pic_rate_general_flag[i], 1, i);
            if $current.fixed_pic_rate_general_flag[i] == 0 {
                flags!($dir, $ctx, $rw, "fixed_pic_rate_within_cvs_flag[i]", $current.fixed_pic_rate_within_cvs_flag[i], 1, i);
            } else {
                infer!($dir, $current.fixed_pic_rate_within_cvs_flag[i], 1);
            }
            if $current.fixed_pic_rate_within_cvs_flag[i] != 0 {
                ues!($dir, $ctx, $rw, "elemental_duration_in_tc_minus1[i]", $current.elemental_duration_in_tc_minus1[i], 0, 2047, 1, i);
                infer!($dir, $current.low_delay_hrd_flag[i], 0);
            } else {
                flags!($dir, $ctx, $rw, "low_delay_hrd_flag[i]", $current.low_delay_hrd_flag[i], 1, i);
            }
            if $current.low_delay_hrd_flag[i] == 0 {
                ues!($dir, $ctx, $rw, "cpb_cnt_minus1[i]", $current.cpb_cnt_minus1[i], 0, 31, 1, i);
            } else {
                infer!($dir, $current.cpb_cnt_minus1[i], 0);
            }
            if $current.nal_hrd_parameters_present_flag != 0 {
                cbs_h265_sub_layer_hrd_parameters!($dir, $ctx, $rw, $current, 0, i as i32)?;
            }
            if $current.vcl_hrd_parameters_present_flag != 0 {
                cbs_h265_sub_layer_hrd_parameters!($dir, $ctx, $rw, $current, 1, i as i32)?;
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_hrd_parameters`.
pub fn cbs_h265_read_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawHRDParameters,
    common_inf_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    cbs_h265_hrd_parameters_body!(read, ctx, rw, current, common_inf_present_flag, max_num_sub_layers_minus1)
}

/// `cbs_h265_write_hrd_parameters`.
pub fn cbs_h265_write_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawHRDParameters,
    common_inf_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    cbs_h265_hrd_parameters_body!(write, ctx, rw, current, common_inf_present_flag, max_num_sub_layers_minus1)
}

macro_rules! cbs_h265_vui_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sps:ident) => {{
        flag!($dir, $ctx, $rw, "aspect_ratio_info_present_flag", $current.aspect_ratio_info_present_flag);
        if $current.aspect_ratio_info_present_flag != 0 {
            ub!($dir, $ctx, $rw, 8, "aspect_ratio_idc", $current.aspect_ratio_idc);
            if $current.aspect_ratio_idc == 255 {
                ub!($dir, $ctx, $rw, 16, "sar_width", $current.sar_width);
                ub!($dir, $ctx, $rw, 16, "sar_height", $current.sar_height);
            }
        } else {
            infer!($dir, $current.aspect_ratio_idc, 0);
        }
        flag!($dir, $ctx, $rw, "overscan_info_present_flag", $current.overscan_info_present_flag);
        if $current.overscan_info_present_flag != 0 {
            flag!($dir, $ctx, $rw, "overscan_appropriate_flag", $current.overscan_appropriate_flag);
        }
        flag!($dir, $ctx, $rw, "video_signal_type_present_flag", $current.video_signal_type_present_flag);
        if $current.video_signal_type_present_flag != 0 {
            ub!($dir, $ctx, $rw, 3, "video_format", $current.video_format);
            flag!($dir, $ctx, $rw, "video_full_range_flag", $current.video_full_range_flag);
            flag!($dir, $ctx, $rw, "colour_description_present_flag", $current.colour_description_present_flag);
            if $current.colour_description_present_flag != 0 {
                ub!($dir, $ctx, $rw, 8, "colour_primaries", $current.colour_primaries);
                ub!($dir, $ctx, $rw, 8, "transfer_characteristics", $current.transfer_characteristics);
                ub!($dir, $ctx, $rw, 8, "matrix_coefficients", $current.matrix_coefficients);
            } else {
                infer!($dir, $current.colour_primaries, 2);
                infer!($dir, $current.transfer_characteristics, 2);
                infer!($dir, $current.matrix_coefficients, 2);
            }
        } else {
            infer!($dir, $current.video_format, 5);
            infer!($dir, $current.video_full_range_flag, 0);
            infer!($dir, $current.colour_primaries, 2);
            infer!($dir, $current.transfer_characteristics, 2);
            infer!($dir, $current.matrix_coefficients, 2);
        }
        flag!($dir, $ctx, $rw, "chroma_loc_info_present_flag", $current.chroma_loc_info_present_flag);
        if $current.chroma_loc_info_present_flag != 0 {
            ue!($dir, $ctx, $rw, "chroma_sample_loc_type_top_field", $current.chroma_sample_loc_type_top_field, 0, 5);
            ue!($dir, $ctx, $rw, "chroma_sample_loc_type_bottom_field", $current.chroma_sample_loc_type_bottom_field, 0, 5);
        } else {
            infer!($dir, $current.chroma_sample_loc_type_top_field, 0);
            infer!($dir, $current.chroma_sample_loc_type_bottom_field, 0);
        }
        flag!($dir, $ctx, $rw, "neutral_chroma_indication_flag", $current.neutral_chroma_indication_flag);
        flag!($dir, $ctx, $rw, "field_seq_flag", $current.field_seq_flag);
        flag!($dir, $ctx, $rw, "frame_field_info_present_flag", $current.frame_field_info_present_flag);
        flag!($dir, $ctx, $rw, "default_display_window_flag", $current.default_display_window_flag);
        if $current.default_display_window_flag != 0 {
            ue!($dir, $ctx, $rw, "def_disp_win_left_offset", $current.def_disp_win_left_offset, 0, 16384);
            ue!($dir, $ctx, $rw, "def_disp_win_right_offset", $current.def_disp_win_right_offset, 0, 16384);
            ue!($dir, $ctx, $rw, "def_disp_win_top_offset", $current.def_disp_win_top_offset, 0, 16384);
            ue!($dir, $ctx, $rw, "def_disp_win_bottom_offset", $current.def_disp_win_bottom_offset, 0, 16384);
        }
        flag!($dir, $ctx, $rw, "vui_timing_info_present_flag", $current.vui_timing_info_present_flag);
        if $current.vui_timing_info_present_flag != 0 {
            u!($dir, $ctx, $rw, 32, "vui_num_units_in_tick", $current.vui_num_units_in_tick, 1, u32::MAX);
            u!($dir, $ctx, $rw, 32, "vui_time_scale", $current.vui_time_scale, 1, u32::MAX);
            flag!($dir, $ctx, $rw, "vui_poc_proportional_to_timing_flag", $current.vui_poc_proportional_to_timing_flag);
            if $current.vui_poc_proportional_to_timing_flag != 0 {
                ue!($dir, $ctx, $rw, "vui_num_ticks_poc_diff_one_minus1", $current.vui_num_ticks_poc_diff_one_minus1, 0, u32::MAX - 1);
            }
            flag!($dir, $ctx, $rw, "vui_hrd_parameters_present_flag", $current.vui_hrd_parameters_present_flag);
            if $current.vui_hrd_parameters_present_flag != 0 {
                cbs_h265_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.hrd_parameters), 1, $sps.sps_max_sub_layers_minus1 as i32)?;
            }
        }
        flag!($dir, $ctx, $rw, "bitstream_restriction_flag", $current.bitstream_restriction_flag);
        if $current.bitstream_restriction_flag != 0 {
            flag!($dir, $ctx, $rw, "tiles_fixed_structure_flag", $current.tiles_fixed_structure_flag);
            flag!($dir, $ctx, $rw, "motion_vectors_over_pic_boundaries_flag", $current.motion_vectors_over_pic_boundaries_flag);
            flag!($dir, $ctx, $rw, "restricted_ref_pic_lists_flag", $current.restricted_ref_pic_lists_flag);
            ue!($dir, $ctx, $rw, "min_spatial_segmentation_idc", $current.min_spatial_segmentation_idc, 0, 4095);
            ue!($dir, $ctx, $rw, "max_bytes_per_pic_denom", $current.max_bytes_per_pic_denom, 0, 16);
            ue!($dir, $ctx, $rw, "max_bits_per_min_cu_denom", $current.max_bits_per_min_cu_denom, 0, 16);
            ue!($dir, $ctx, $rw, "log2_max_mv_length_horizontal", $current.log2_max_mv_length_horizontal, 0, 16);
            ue!($dir, $ctx, $rw, "log2_max_mv_length_vertical", $current.log2_max_mv_length_vertical, 0, 16);
        } else {
            infer!($dir, $current.tiles_fixed_structure_flag, 0);
            infer!($dir, $current.motion_vectors_over_pic_boundaries_flag, 1);
            infer!($dir, $current.min_spatial_segmentation_idc, 0);
            infer!($dir, $current.max_bytes_per_pic_denom, 2);
            infer!($dir, $current.max_bits_per_min_cu_denom, 1);
            infer!($dir, $current.log2_max_mv_length_horizontal, 15);
            infer!($dir, $current.log2_max_mv_length_vertical, 15);
        }
        Ok(())
    }};
}

/// `cbs_h265_read_vui_parameters`.
pub fn cbs_h265_read_vui_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawVUI,
    sps: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_vui_parameters_body!(read, ctx, rw, current, sps)
}

/// `cbs_h265_write_vui_parameters`.
pub fn cbs_h265_write_vui_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawVUI,
    sps: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_vui_parameters_body!(write, ctx, rw, current, sps)
}

macro_rules! cbs_h265_vps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        let mut j: usize;
        header!($ctx, "Video Parameter Set");
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), HEVC_NAL_VPS as i32)?;
        ub!($dir, $ctx, $rw, 4, "vps_video_parameter_set_id", $current.vps_video_parameter_set_id);
        flag!($dir, $ctx, $rw, "vps_base_layer_internal_flag", $current.vps_base_layer_internal_flag);
        flag!($dir, $ctx, $rw, "vps_base_layer_available_flag", $current.vps_base_layer_available_flag);
        u!($dir, $ctx, $rw, 6, "vps_max_layers_minus1", $current.vps_max_layers_minus1, 0, HEVC_MAX_LAYERS - 1);
        u!($dir, $ctx, $rw, 3, "vps_max_sub_layers_minus1", $current.vps_max_sub_layers_minus1, 0, HEVC_MAX_SUB_LAYERS - 1);
        flag!($dir, $ctx, $rw, "vps_temporal_id_nesting_flag", $current.vps_temporal_id_nesting_flag);
        if $current.vps_max_sub_layers_minus1 == 0 && $current.vps_temporal_id_nesting_flag != 1 {
            av_log_error!("Invalid stream: vps_temporal_id_nesting_flag must be 1 if vps_max_sub_layers_minus1 is 0.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        fixed!($dir, $ctx, $rw, 16, "vps_reserved_0xffff_16bits", 0xffff);
        let vps_max_sub_layers_minus1 = $current.vps_max_sub_layers_minus1 as i32;
        cbs_h265_profile_tier_level!($dir, $ctx, $rw, mref!($dir, $current.profile_tier_level), 1, vps_max_sub_layers_minus1)?;
        flag!($dir, $ctx, $rw, "vps_sub_layer_ordering_info_present_flag", $current.vps_sub_layer_ordering_info_present_flag);
        for i in (if $current.vps_sub_layer_ordering_info_present_flag != 0 {
            0
        } else {
            $current.vps_max_sub_layers_minus1 as usize
        })..=$current.vps_max_sub_layers_minus1 as usize {
            ues!($dir, $ctx, $rw, "vps_max_dec_pic_buffering_minus1[i]", $current.vps_max_dec_pic_buffering_minus1[i], 0, HEVC_MAX_DPB_SIZE - 1, 1, i);
            ues!($dir, $ctx, $rw, "vps_max_num_reorder_pics[i]", $current.vps_max_num_reorder_pics[i], 0, $current.vps_max_dec_pic_buffering_minus1[i], 1, i);
            ues!($dir, $ctx, $rw, "vps_max_latency_increase_plus1[i]", $current.vps_max_latency_increase_plus1[i], 0, u32::MAX - 1, 1, i);
        }
        if $current.vps_sub_layer_ordering_info_present_flag == 0 {
            for i in 0..$current.vps_max_sub_layers_minus1 as usize {
                infer!($dir, $current.vps_max_dec_pic_buffering_minus1[i], $current.vps_max_dec_pic_buffering_minus1[$current.vps_max_sub_layers_minus1 as usize]);
                infer!($dir, $current.vps_max_num_reorder_pics[i], $current.vps_max_num_reorder_pics[$current.vps_max_sub_layers_minus1 as usize]);
                infer!($dir, $current.vps_max_latency_increase_plus1[i], $current.vps_max_latency_increase_plus1[$current.vps_max_sub_layers_minus1 as usize]);
            }
        }
        u!($dir, $ctx, $rw, 6, "vps_max_layer_id", $current.vps_max_layer_id, 0, HEVC_MAX_LAYERS - 1);
        ue!($dir, $ctx, $rw, "vps_num_layer_sets_minus1", $current.vps_num_layer_sets_minus1, 0, HEVC_MAX_LAYER_SETS - 1);
        for i in 1..=$current.vps_num_layer_sets_minus1 as usize {
            for j in 0..=$current.vps_max_layer_id as usize {
                flags!($dir, $ctx, $rw, "layer_id_included_flag[i][j]", $current.layer_id_included_flag[i][j], 2, i, j);
            }
        }
        for j in 0..=$current.vps_max_layer_id as usize {
            infer!($dir, $current.layer_id_included_flag[0][j], (j == 0) as u8);
        }
        flag!($dir, $ctx, $rw, "vps_timing_info_present_flag", $current.vps_timing_info_present_flag);
        if $current.vps_timing_info_present_flag != 0 {
            u!($dir, $ctx, $rw, 32, "vps_num_units_in_tick", $current.vps_num_units_in_tick, 1, u32::MAX);
            u!($dir, $ctx, $rw, 32, "vps_time_scale", $current.vps_time_scale, 1, u32::MAX);
            flag!($dir, $ctx, $rw, "vps_poc_proportional_to_timing_flag", $current.vps_poc_proportional_to_timing_flag);
            if $current.vps_poc_proportional_to_timing_flag != 0 {
                ue!($dir, $ctx, $rw, "vps_num_ticks_poc_diff_one_minus1", $current.vps_num_ticks_poc_diff_one_minus1, 0, u32::MAX - 1);
            }
            ue!($dir, $ctx, $rw, "vps_num_hrd_parameters", $current.vps_num_hrd_parameters, 0, $current.vps_num_layer_sets_minus1 + 1);
            if_read!($dir, {
                if $current.vps_num_hrd_parameters > 0 {
                    // allocate(current->hrd_parameters, n * sizeof(*current->hrd_parameters))
                    $current.hrd_parameters = vec![H265RawHRDParameters::default(); $current.vps_num_hrd_parameters as usize];
                }
            });
            if_write!($dir, {
                // allocate(current->hrd_parameters, ...): NULL check.
                if $current.vps_num_hrd_parameters > 0 && $current.hrd_parameters.is_empty() {
                    av_log_error!("hrd_parameters must be set for writing.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
            });
            for i in 0..$current.vps_num_hrd_parameters as usize {
                ues!($dir, $ctx, $rw, "hrd_layer_set_idx[i]", $current.hrd_layer_set_idx[i], if $current.vps_base_layer_internal_flag != 0 { 0 } else { 1 }, $current.vps_num_layer_sets_minus1, 1, i);
                if i > 0 {
                    flags!($dir, $ctx, $rw, "cprms_present_flag[i]", $current.cprms_present_flag[i], 1, i);
                } else {
                    infer!($dir, $current.cprms_present_flag[0], 1);
                }
                cbs_h265_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.hrd_parameters[i]), $current.cprms_present_flag[i] as i32, $current.vps_max_sub_layers_minus1 as i32)?;
            }
        }
        flag!($dir, $ctx, $rw, "vps_extension_flag", $current.vps_extension_flag);
        if $current.vps_extension_flag != 0 {
            cbs_h265_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h265_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_vps`.
pub fn cbs_h265_read_vps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawVPS,
) -> Result<(), i32> {
    cbs_h265_vps_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_vps`.
pub fn cbs_h265_write_vps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawVPS,
) -> Result<(), i32> {
    cbs_h265_vps_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_st_ref_pic_set_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $st_rps_idx:expr, $sps:ident) => {{
        let mut i: usize;
        let mut j: usize;
        if $st_rps_idx != 0 {
            flag!($dir, $ctx, $rw, "inter_ref_pic_set_prediction_flag", $current.inter_ref_pic_set_prediction_flag);
        } else {
            infer!($dir, $current.inter_ref_pic_set_prediction_flag, 0);
        }
        if $current.inter_ref_pic_set_prediction_flag != 0 {
            let mut ref_rps_idx: u32;
            let mut num_delta_pocs: u32;
            let ref_set: &H265RawSTRefPicSet;
            let mut delta_rps: i32;
            let mut d_poc: i32;
            let mut ref_delta_poc_s0 = [0i32; HEVC_MAX_REFS as usize];
            let mut ref_delta_poc_s1 = [0i32; HEVC_MAX_REFS as usize];
            let mut delta_poc_s0 = [0i32; HEVC_MAX_REFS as usize];
            let mut delta_poc_s1 = [0i32; HEVC_MAX_REFS as usize];
            let mut used_by_curr_pic_s0 = [0u8; HEVC_MAX_REFS as usize];
            let mut used_by_curr_pic_s1 = [0u8; HEVC_MAX_REFS as usize];

            if $st_rps_idx == $sps.num_short_term_ref_pic_sets as i32 {
                ue!($dir, $ctx, $rw, "delta_idx_minus1", $current.delta_idx_minus1, 0, $st_rps_idx - 1);
            } else {
                infer!($dir, $current.delta_idx_minus1, 0);
            }

            ref_rps_idx = ($st_rps_idx - ($current.delta_idx_minus1 as i32 + 1)) as u32;
            ref_set = match $sps.st_ref_pic_set.get(ref_rps_idx as usize) {
                Some(r) => r,
                // C would read out of bounds; the safe port rejects.
                None => return Err(AVERROR_INVALIDDATA),
            };
            num_delta_pocs = ref_set.num_negative_pics as u32 + ref_set.num_positive_pics as u32;
            debug_assert!(num_delta_pocs < HEVC_MAX_DPB_SIZE as u32); // av_assert0

            flag!($dir, $ctx, $rw, "delta_rps_sign", $current.delta_rps_sign);
            ue!($dir, $ctx, $rw, "abs_delta_rps_minus1", $current.abs_delta_rps_minus1, 0, i16::MAX);
            delta_rps = (1 - 2 * $current.delta_rps_sign as i32) * ($current.abs_delta_rps_minus1 as i32 + 1);

            let mut num_ref_pics: u32 = 0;
            for j in 0..=num_delta_pocs as usize {
                flags!($dir, $ctx, $rw, "used_by_curr_pic_flag[j]", $current.used_by_curr_pic_flag[j], 1, j);
                if $current.used_by_curr_pic_flag[j] == 0 {
                    flags!($dir, $ctx, $rw, "use_delta_flag[j]", $current.use_delta_flag[j], 1, j);
                } else {
                    infer!($dir, $current.use_delta_flag[j], 1);
                }
                if $current.use_delta_flag[j] != 0 {
                    num_ref_pics += 1;
                }
            }
            if num_ref_pics >= HEVC_MAX_DPB_SIZE as u32 {
                av_log_error!("Invalid stream: short-term ref pic set {} contains too many pictures.\n", $st_rps_idx);
                return Err(AVERROR_INVALIDDATA);
            }

            // Since the stored form of an RPS here is actually the delta-step
            // form used when inter_ref_pic_set_prediction_flag is not set, we
            // need to reconstruct that here in order to be able to refer to
            // the RPS later (which is required for parsing, because we don't
            // even know what syntax elements appear without it).  Therefore,
            // this code takes the delta-step form of the reference set, turns
            // it into the delta-array form, applies the prediction process of
            // 7.4.8, converts the result back to the delta-step form, and
            // stores that as the current set for future use.

            d_poc = 0;
            for i in 0..ref_set.num_negative_pics as usize {
                d_poc -= ref_set.delta_poc_s0_minus1[i] as i32 + 1;
                ref_delta_poc_s0[i] = d_poc;
            }
            d_poc = 0;
            for i in 0..ref_set.num_positive_pics as usize {
                d_poc += ref_set.delta_poc_s1_minus1[i] as i32 + 1;
                ref_delta_poc_s1[i] = d_poc;
            }

            i = 0;
            for j in (0..ref_set.num_positive_pics as usize).rev() {
                d_poc = ref_delta_poc_s1[j] + delta_rps;
                if d_poc < 0
                    && $current.use_delta_flag[ref_set.num_negative_pics as usize + j] != 0
                {
                    delta_poc_s0[i] = d_poc;
                    used_by_curr_pic_s0[i] =
                        $current.used_by_curr_pic_flag[ref_set.num_negative_pics as usize + j];
                    i += 1;
                }
            }
            if delta_rps < 0 && $current.use_delta_flag[num_delta_pocs as usize] != 0 {
                delta_poc_s0[i] = delta_rps;
                used_by_curr_pic_s0[i] = $current.used_by_curr_pic_flag[num_delta_pocs as usize];
                i += 1;
            }
            for j in 0..ref_set.num_negative_pics as usize {
                d_poc = ref_delta_poc_s0[j] + delta_rps;
                if d_poc < 0 && $current.use_delta_flag[j] != 0 {
                    delta_poc_s0[i] = d_poc;
                    used_by_curr_pic_s0[i] = $current.used_by_curr_pic_flag[j];
                    i += 1;
                }
            }

            infer!($dir, $current.num_negative_pics, i);
            for i in 0..$current.num_negative_pics as usize {
                infer!($dir, $current.delta_poc_s0_minus1[i],
                       -(delta_poc_s0[i] - if i == 0 { 0 } else { delta_poc_s0[i - 1] }) - 1);
                infer!($dir, $current.used_by_curr_pic_s0_flag[i], used_by_curr_pic_s0[i]);
            }

            i = 0;
            for j in (0..ref_set.num_negative_pics as usize).rev() {
                d_poc = ref_delta_poc_s0[j] + delta_rps;
                if d_poc > 0 && $current.use_delta_flag[j] != 0 {
                    delta_poc_s1[i] = d_poc;
                    used_by_curr_pic_s1[i] = $current.used_by_curr_pic_flag[j];
                    i += 1;
                }
            }
            if delta_rps > 0 && $current.use_delta_flag[num_delta_pocs as usize] != 0 {
                delta_poc_s1[i] = delta_rps;
                used_by_curr_pic_s1[i] = $current.used_by_curr_pic_flag[num_delta_pocs as usize];
                i += 1;
            }
            for j in 0..ref_set.num_positive_pics as usize {
                d_poc = ref_delta_poc_s1[j] + delta_rps;
                if d_poc > 0
                    && $current.use_delta_flag[ref_set.num_negative_pics as usize + j] != 0
                {
                    delta_poc_s1[i] = d_poc;
                    used_by_curr_pic_s1[i] =
                        $current.used_by_curr_pic_flag[ref_set.num_negative_pics as usize + j];
                    i += 1;
                }
            }

            infer!($dir, $current.num_positive_pics, i);
            for i in 0..$current.num_positive_pics as usize {
                infer!($dir, $current.delta_poc_s1_minus1[i],
                       delta_poc_s1[i] - if i == 0 { 0 } else { delta_poc_s1[i - 1] } - 1);
                infer!($dir, $current.used_by_curr_pic_s1_flag[i], used_by_curr_pic_s1[i]);
            }
        } else {
            ue!($dir, $ctx, $rw, "num_negative_pics", $current.num_negative_pics, 0, 15);
            ue!($dir, $ctx, $rw, "num_positive_pics", $current.num_positive_pics, 0, 15 - $current.num_negative_pics);
            for i in 0..$current.num_negative_pics as usize {
                ues!($dir, $ctx, $rw, "delta_poc_s0_minus1[i]", $current.delta_poc_s0_minus1[i], 0, i16::MAX, 1, i);
                flags!($dir, $ctx, $rw, "used_by_curr_pic_s0_flag[i]", $current.used_by_curr_pic_s0_flag[i], 1, i);
            }
            for i in 0..$current.num_positive_pics as usize {
                ues!($dir, $ctx, $rw, "delta_poc_s1_minus1[i]", $current.delta_poc_s1_minus1[i], 0, i16::MAX, 1, i);
                flags!($dir, $ctx, $rw, "used_by_curr_pic_s1_flag[i]", $current.used_by_curr_pic_s1_flag[i], 1, i);
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_st_ref_pic_set`.
pub fn cbs_h265_read_st_ref_pic_set(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSTRefPicSet,
    st_rps_idx: i32,
    sps: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_st_ref_pic_set_body!(read, ctx, rw, current, st_rps_idx, sps)
}

/// `cbs_h265_write_st_ref_pic_set`.
pub fn cbs_h265_write_st_ref_pic_set(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSTRefPicSet,
    st_rps_idx: i32,
    sps: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_st_ref_pic_set_body!(write, ctx, rw, current, st_rps_idx, sps)
}

macro_rules! cbs_h265_scaling_list_data_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut size_id: usize;
        let mut matrix_id: usize;
        let mut n: usize;
        let mut i: usize;
        for size_id in 0..4usize {
            for matrix_id in (0..6usize).step_by(if size_id == 3 { 3 } else { 1 }) {
                flags!($dir, $ctx, $rw, "scaling_list_pred_mode_flag[sizeId][matrixId]", $current.scaling_list_pred_mode_flag[size_id][matrix_id], 2, size_id, matrix_id);
                if $current.scaling_list_pred_mode_flag[size_id][matrix_id] == 0 {
                    ues!($dir, $ctx, $rw, "scaling_list_pred_matrix_id_delta[sizeId][matrixId]", $current.scaling_list_pred_matrix_id_delta[size_id][matrix_id], 0, if size_id == 3 { matrix_id / 3 } else { matrix_id }, 2, size_id, matrix_id);
                } else {
                    n = 64usize.min(1usize << (4 + (size_id << 1)));
                    if size_id > 1 {
                        ses!($dir, $ctx, $rw, "scaling_list_dc_coef_minus8[sizeId - 2][matrixId]", $current.scaling_list_dc_coef_minus8[size_id - 2][matrix_id], -7, 247, 2, size_id - 2, matrix_id);
                    }
                    for i in 0..n {
                        ses!($dir, $ctx, $rw, "scaling_list_delta_coeff[sizeId][matrixId][i]", $current.scaling_list_delta_coeff[size_id][matrix_id][i], -128, 127, 3, size_id, matrix_id, i);
                    }
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_scaling_list_data`.
pub fn cbs_h265_read_scaling_list_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawScalingList,
) -> Result<(), i32> {
    cbs_h265_scaling_list_data_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_scaling_list_data`.
pub fn cbs_h265_write_scaling_list_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawScalingList,
) -> Result<(), i32> {
    cbs_h265_scaling_list_data_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_sps_range_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        flag!($dir, $ctx, $rw, "transform_skip_rotation_enabled_flag", $current.transform_skip_rotation_enabled_flag);
        flag!($dir, $ctx, $rw, "transform_skip_context_enabled_flag", $current.transform_skip_context_enabled_flag);
        flag!($dir, $ctx, $rw, "implicit_rdpcm_enabled_flag", $current.implicit_rdpcm_enabled_flag);
        flag!($dir, $ctx, $rw, "explicit_rdpcm_enabled_flag", $current.explicit_rdpcm_enabled_flag);
        flag!($dir, $ctx, $rw, "extended_precision_processing_flag", $current.extended_precision_processing_flag);
        flag!($dir, $ctx, $rw, "intra_smoothing_disabled_flag", $current.intra_smoothing_disabled_flag);
        flag!($dir, $ctx, $rw, "high_precision_offsets_enabled_flag", $current.high_precision_offsets_enabled_flag);
        flag!($dir, $ctx, $rw, "persistent_rice_adaptation_enabled_flag", $current.persistent_rice_adaptation_enabled_flag);
        flag!($dir, $ctx, $rw, "cabac_bypass_alignment_enabled_flag", $current.cabac_bypass_alignment_enabled_flag);
        Ok(())
    }};
}

/// `cbs_h265_read_sps_range_extension`.
pub fn cbs_h265_read_sps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_range_extension_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_sps_range_extension`.
pub fn cbs_h265_write_sps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_range_extension_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_sps_scc_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut comp: usize;
        let mut i: usize;
        flag!($dir, $ctx, $rw, "sps_curr_pic_ref_enabled_flag", $current.sps_curr_pic_ref_enabled_flag);
        flag!($dir, $ctx, $rw, "palette_mode_enabled_flag", $current.palette_mode_enabled_flag);
        if $current.palette_mode_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "palette_max_size", $current.palette_max_size, 0, 64);
            ue!($dir, $ctx, $rw, "delta_palette_max_predictor_size", $current.delta_palette_max_predictor_size, 0, 128);
            flag!($dir, $ctx, $rw, "sps_palette_predictor_initializer_present_flag", $current.sps_palette_predictor_initializer_present_flag);
            if $current.sps_palette_predictor_initializer_present_flag != 0 {
                ue!($dir, $ctx, $rw, "sps_num_palette_predictor_initializer_minus1", $current.sps_num_palette_predictor_initializer_minus1, 0, 127);
                for comp in 0..(if $current.chroma_format_idc != 0 { 3 } else { 1 }) {
                    let bit_depth = if comp == 0 {
                        $current.bit_depth_luma_minus8 as i32 + 8
                    } else {
                        $current.bit_depth_chroma_minus8 as i32 + 8
                    };
                    for i in 0..=$current.sps_num_palette_predictor_initializer_minus1 as usize {
                        ubs!($dir, $ctx, $rw, bit_depth, "sps_palette_predictor_initializers[comp][i]", $current.sps_palette_predictor_initializers[comp][i], 2, comp, i);
                    }
                }
            }
        }
        u!($dir, $ctx, $rw, 2, "motion_vector_resolution_control_idc", $current.motion_vector_resolution_control_idc, 0, 2);
        flag!($dir, $ctx, $rw, "intra_boundary_filtering_disable_flag", $current.intra_boundary_filtering_disable_flag);
        Ok(())
    }};
}

/// `cbs_h265_read_sps_scc_extension`.
pub fn cbs_h265_read_sps_scc_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_scc_extension_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_sps_scc_extension`.
pub fn cbs_h265_write_sps_scc_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_scc_extension_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_sps_multilayer_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        flag!($dir, $ctx, $rw, "inter_view_mv_vert_constraint_flag", $current.inter_view_mv_vert_constraint_flag);
        Ok(())
    }};
}

/// `cbs_h265_read_sps_multilayer_extension`.
pub fn cbs_h265_read_sps_multilayer_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_multilayer_extension_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_sps_multilayer_extension`.
pub fn cbs_h265_write_sps_multilayer_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_multilayer_extension_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_vui_parameters_default_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sps:ident) => {{
        let _ = $sps;
        infer!($dir, $current.aspect_ratio_idc, 0);
        infer!($dir, $current.video_format, 5);
        infer!($dir, $current.video_full_range_flag, 0);
        infer!($dir, $current.colour_primaries, 2);
        infer!($dir, $current.transfer_characteristics, 2);
        infer!($dir, $current.matrix_coefficients, 2);
        infer!($dir, $current.chroma_sample_loc_type_top_field, 0);
        infer!($dir, $current.chroma_sample_loc_type_bottom_field, 0);
        infer!($dir, $current.tiles_fixed_structure_flag, 0);
        infer!($dir, $current.motion_vectors_over_pic_boundaries_flag, 1);
        infer!($dir, $current.min_spatial_segmentation_idc, 0);
        infer!($dir, $current.max_bytes_per_pic_denom, 2);
        infer!($dir, $current.max_bits_per_min_cu_denom, 1);
        infer!($dir, $current.log2_max_mv_length_horizontal, 15);
        infer!($dir, $current.log2_max_mv_length_vertical, 15);
        Ok(())
    }};
}

/// `cbs_h265_read_vui_parameters_default`.
pub fn cbs_h265_read_vui_parameters_default(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawVUI,
    sps: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_vui_parameters_default_body!(read, ctx, rw, current, sps)
}

/// `cbs_h265_write_vui_parameters_default`.
pub fn cbs_h265_write_vui_parameters_default(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawVUI,
    sps: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_vui_parameters_default_body!(write, ctx, rw, current, sps)
}

macro_rules! cbs_h265_sps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        header!($ctx, "Sequence Parameter Set");
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), HEVC_NAL_SPS as i32)?;
        ub!($dir, $ctx, $rw, 4, "sps_video_parameter_set_id", $current.sps_video_parameter_set_id);
        let vps = $ctx.priv_data.vps[$current.sps_video_parameter_set_id as usize].clone();
        let Some(vps) = vps else {
            av_log_error!("VPS id {} not available.\n", $current.sps_video_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        $ctx.priv_data.active_vps = Some(vps.clone());
        if $current.nal_unit_header.nuh_layer_id == 0 {
            u!($dir, $ctx, $rw, 3, "sps_max_sub_layers_minus1", $current.sps_max_sub_layers_minus1, 0, vps.vps_max_sub_layers_minus1);
        } else {
            u!($dir, $ctx, $rw, 3, "sps_ext_or_max_sub_layers_minus1", $current.sps_ext_or_max_sub_layers_minus1, 0, HEVC_MAX_SUB_LAYERS);
            infer!($dir, $current.sps_max_sub_layers_minus1,
                   if $current.sps_ext_or_max_sub_layers_minus1 == HEVC_MAX_SUB_LAYERS as u8 {
                       vps.vps_max_sub_layers_minus1
                   } else {
                       $current.sps_ext_or_max_sub_layers_minus1
                   });
        }
        let multi_layer_ext_sps_flag = $current.nal_unit_header.nuh_layer_id != 0
            && $current.sps_ext_or_max_sub_layers_minus1 == HEVC_MAX_SUB_LAYERS as u8;
        if !multi_layer_ext_sps_flag {
            flag!($dir, $ctx, $rw, "sps_temporal_id_nesting_flag", $current.sps_temporal_id_nesting_flag);
            if vps.vps_temporal_id_nesting_flag != 0 && $current.sps_temporal_id_nesting_flag == 0 {
                av_log_error!("Invalid stream: sps_temporal_id_nesting_flag must be 1 if vps_temporal_id_nesting_flag is 1.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            if $current.sps_max_sub_layers_minus1 == 0 && $current.sps_temporal_id_nesting_flag != 1 {
                av_log_error!("Invalid stream: sps_temporal_id_nesting_flag must be 1 if sps_max_sub_layers_minus1 is 0.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            let sps_max_sub_layers_minus1 = $current.sps_max_sub_layers_minus1 as i32;
            cbs_h265_profile_tier_level!($dir, $ctx, $rw, mref!($dir, $current.profile_tier_level), 1, sps_max_sub_layers_minus1)?;
        } else {
            if $current.sps_max_sub_layers_minus1 > 0 {
                infer!($dir, $current.sps_temporal_id_nesting_flag, vps.vps_temporal_id_nesting_flag);
            } else {
                infer!($dir, $current.sps_temporal_id_nesting_flag, 1);
            }
        }
        ue!($dir, $ctx, $rw, "sps_seq_parameter_set_id", $current.sps_seq_parameter_set_id, 0, 15);
        if multi_layer_ext_sps_flag {
            flag!($dir, $ctx, $rw, "update_rep_format_flag", $current.update_rep_format_flag);
            if $current.update_rep_format_flag != 0 {
                ub!($dir, $ctx, $rw, 8, "sps_rep_format_idx", $current.sps_rep_format_idx);
            }
        } else {
            ue!($dir, $ctx, $rw, "chroma_format_idc", $current.chroma_format_idc, 0, 3);
            if $current.chroma_format_idc == 3 {
                flag!($dir, $ctx, $rw, "separate_colour_plane_flag", $current.separate_colour_plane_flag);
            } else {
                infer!($dir, $current.separate_colour_plane_flag, 0);
            }
            ue!($dir, $ctx, $rw, "pic_width_in_luma_samples", $current.pic_width_in_luma_samples, 1, HEVC_MAX_WIDTH);
            ue!($dir, $ctx, $rw, "pic_height_in_luma_samples", $current.pic_height_in_luma_samples, 1, HEVC_MAX_HEIGHT);
            flag!($dir, $ctx, $rw, "conformance_window_flag", $current.conformance_window_flag);
            if $current.conformance_window_flag != 0 {
                ue!($dir, $ctx, $rw, "conf_win_left_offset", $current.conf_win_left_offset, 0, $current.pic_width_in_luma_samples);
                ue!($dir, $ctx, $rw, "conf_win_right_offset", $current.conf_win_right_offset, 0, $current.pic_width_in_luma_samples);
                ue!($dir, $ctx, $rw, "conf_win_top_offset", $current.conf_win_top_offset, 0, $current.pic_height_in_luma_samples);
                ue!($dir, $ctx, $rw, "conf_win_bottom_offset", $current.conf_win_bottom_offset, 0, $current.pic_height_in_luma_samples);
            } else {
                infer!($dir, $current.conf_win_left_offset, 0);
                infer!($dir, $current.conf_win_right_offset, 0);
                infer!($dir, $current.conf_win_top_offset, 0);
                infer!($dir, $current.conf_win_bottom_offset, 0);
            }
            ue!($dir, $ctx, $rw, "bit_depth_luma_minus8", $current.bit_depth_luma_minus8, 0, 8);
            ue!($dir, $ctx, $rw, "bit_depth_chroma_minus8", $current.bit_depth_chroma_minus8, 0, 8);
        }
        ue!($dir, $ctx, $rw, "log2_max_pic_order_cnt_lsb_minus4", $current.log2_max_pic_order_cnt_lsb_minus4, 0, 12);
        if !multi_layer_ext_sps_flag {
            flag!($dir, $ctx, $rw, "sps_sub_layer_ordering_info_present_flag", $current.sps_sub_layer_ordering_info_present_flag);
            for i in (if $current.sps_sub_layer_ordering_info_present_flag != 0 {
                0
            } else {
                $current.sps_max_sub_layers_minus1 as usize
            })..=$current.sps_max_sub_layers_minus1 as usize {
                ues!($dir, $ctx, $rw, "sps_max_dec_pic_buffering_minus1[i]", $current.sps_max_dec_pic_buffering_minus1[i], 0, HEVC_MAX_DPB_SIZE - 1, 1, i);
                ues!($dir, $ctx, $rw, "sps_max_num_reorder_pics[i]", $current.sps_max_num_reorder_pics[i], 0, $current.sps_max_dec_pic_buffering_minus1[i], 1, i);
                ues!($dir, $ctx, $rw, "sps_max_latency_increase_plus1[i]", $current.sps_max_latency_increase_plus1[i], 0, u32::MAX - 1, 1, i);
            }
            if $current.sps_sub_layer_ordering_info_present_flag == 0 {
                for i in 0..$current.sps_max_sub_layers_minus1 as usize {
                    infer!($dir, $current.sps_max_dec_pic_buffering_minus1[i], $current.sps_max_dec_pic_buffering_minus1[$current.sps_max_sub_layers_minus1 as usize]);
                    infer!($dir, $current.sps_max_num_reorder_pics[i], $current.sps_max_num_reorder_pics[$current.sps_max_sub_layers_minus1 as usize]);
                    infer!($dir, $current.sps_max_latency_increase_plus1[i], $current.sps_max_latency_increase_plus1[$current.sps_max_sub_layers_minus1 as usize]);
                }
            }
        }
        ue!($dir, $ctx, $rw, "log2_min_luma_coding_block_size_minus3", $current.log2_min_luma_coding_block_size_minus3, 0, 3);
        let min_cb_log2_size_y = $current.log2_min_luma_coding_block_size_minus3 as u32 + 3;
        ue!($dir, $ctx, $rw, "log2_diff_max_min_luma_coding_block_size", $current.log2_diff_max_min_luma_coding_block_size, 0, 3);
        let ctb_log2_size_y = min_cb_log2_size_y + $current.log2_diff_max_min_luma_coding_block_size as u32;
        let min_cb_size_y = 1u32 << min_cb_log2_size_y;
        if $current.pic_width_in_luma_samples as u32 % min_cb_size_y != 0
            || $current.pic_height_in_luma_samples as u32 % min_cb_size_y != 0
        {
            av_log_error!("Invalid dimensions: {}x{} not divisible by MinCbSizeY = {}.\n", $current.pic_width_in_luma_samples, $current.pic_height_in_luma_samples, min_cb_size_y);
            return Err(AVERROR_INVALIDDATA);
        }
        ue!($dir, $ctx, $rw, "log2_min_luma_transform_block_size_minus2", $current.log2_min_luma_transform_block_size_minus2, 0, min_cb_log2_size_y - 3);
        let min_tb_log2_size_y = $current.log2_min_luma_transform_block_size_minus2 as u32 + 2;
        ue!($dir, $ctx, $rw, "log2_diff_max_min_luma_transform_block_size", $current.log2_diff_max_min_luma_transform_block_size, 0, ctb_log2_size_y.min(5) - min_tb_log2_size_y);
        ue!($dir, $ctx, $rw, "max_transform_hierarchy_depth_inter", $current.max_transform_hierarchy_depth_inter, 0, ctb_log2_size_y - min_tb_log2_size_y);
        ue!($dir, $ctx, $rw, "max_transform_hierarchy_depth_intra", $current.max_transform_hierarchy_depth_intra, 0, ctb_log2_size_y - min_tb_log2_size_y);
        flag!($dir, $ctx, $rw, "scaling_list_enabled_flag", $current.scaling_list_enabled_flag);
        if $current.scaling_list_enabled_flag != 0 {
            if multi_layer_ext_sps_flag {
                flag!($dir, $ctx, $rw, "sps_infer_scaling_list_flag", $current.sps_infer_scaling_list_flag);
            } else {
                infer!($dir, $current.sps_infer_scaling_list_flag, 0);
            }
            if $current.sps_infer_scaling_list_flag != 0 {
                ub!($dir, $ctx, $rw, 6, "sps_scaling_list_ref_layer_id", $current.sps_scaling_list_ref_layer_id);
            } else {
                flag!($dir, $ctx, $rw, "sps_scaling_list_data_present_flag", $current.sps_scaling_list_data_present_flag);
                if $current.sps_scaling_list_data_present_flag != 0 {
                    cbs_h265_scaling_list_data!($dir, $ctx, $rw, mref!($dir, $current.scaling_list))?;
                }
            }
        } else {
            infer!($dir, $current.sps_scaling_list_data_present_flag, 0);
        }
        flag!($dir, $ctx, $rw, "amp_enabled_flag", $current.amp_enabled_flag);
        flag!($dir, $ctx, $rw, "sample_adaptive_offset_enabled_flag", $current.sample_adaptive_offset_enabled_flag);
        flag!($dir, $ctx, $rw, "pcm_enabled_flag", $current.pcm_enabled_flag);
        if $current.pcm_enabled_flag != 0 {
            u!($dir, $ctx, $rw, 4, "pcm_sample_bit_depth_luma_minus1", $current.pcm_sample_bit_depth_luma_minus1, 0, $current.bit_depth_luma_minus8 + 8 - 1);
            u!($dir, $ctx, $rw, 4, "pcm_sample_bit_depth_chroma_minus1", $current.pcm_sample_bit_depth_chroma_minus1, 0, $current.bit_depth_chroma_minus8 + 8 - 1);
            ue!($dir, $ctx, $rw, "log2_min_pcm_luma_coding_block_size_minus3", $current.log2_min_pcm_luma_coding_block_size_minus3, min_cb_log2_size_y.min(5) - 3, ctb_log2_size_y.min(5) - 3);
            ue!($dir, $ctx, $rw, "log2_diff_max_min_pcm_luma_coding_block_size", $current.log2_diff_max_min_pcm_luma_coding_block_size, 0, ctb_log2_size_y.min(5) - ($current.log2_min_pcm_luma_coding_block_size_minus3 as u32 + 3));
            flag!($dir, $ctx, $rw, "pcm_loop_filter_disabled_flag", $current.pcm_loop_filter_disabled_flag);
        }
        ue!($dir, $ctx, $rw, "num_short_term_ref_pic_sets", $current.num_short_term_ref_pic_sets, 0, HEVC_MAX_SHORT_TERM_REF_PIC_SETS);
        for i in 0..$current.num_short_term_ref_pic_sets as usize {
            // C passes &current->st_ref_pic_set[i] and current (the SPS)
            // together.  Read fills a local element and copies it back (the
            // two borrows would otherwise conflict); write reads in place.
            if_read!($dir, {
                let mut elem = H265RawSTRefPicSet::default();
                cbs_h265_st_ref_pic_set!($dir, $ctx, $rw, &mut elem, i as i32, $current)?;
                $current.st_ref_pic_set[i] = elem;
            });
            if_write!($dir, {
                cbs_h265_st_ref_pic_set!($dir, $ctx, $rw, &$current.st_ref_pic_set[i], i as i32, $current)?;
            });
        }
        flag!($dir, $ctx, $rw, "long_term_ref_pics_present_flag", $current.long_term_ref_pics_present_flag);
        if $current.long_term_ref_pics_present_flag != 0 {
            ue!($dir, $ctx, $rw, "num_long_term_ref_pics_sps", $current.num_long_term_ref_pics_sps, 0, HEVC_MAX_LONG_TERM_REF_PICS);
            for i in 0..$current.num_long_term_ref_pics_sps as usize {
                ubs!($dir, $ctx, $rw, $current.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4, "lt_ref_pic_poc_lsb_sps[i]", $current.lt_ref_pic_poc_lsb_sps[i], 1, i);
                flags!($dir, $ctx, $rw, "used_by_curr_pic_lt_sps_flag[i]", $current.used_by_curr_pic_lt_sps_flag[i], 1, i);
            }
        }
        flag!($dir, $ctx, $rw, "sps_temporal_mvp_enabled_flag", $current.sps_temporal_mvp_enabled_flag);
        flag!($dir, $ctx, $rw, "strong_intra_smoothing_enabled_flag", $current.strong_intra_smoothing_enabled_flag);
        flag!($dir, $ctx, $rw, "vui_parameters_present_flag", $current.vui_parameters_present_flag);
        if_read!($dir, {
            let mut vui = H265RawVUI::default();
            if $current.vui_parameters_present_flag != 0 {
                cbs_h265_vui_parameters!($dir, $ctx, $rw, &mut vui, $current)?;
            } else {
                cbs_h265_vui_parameters_default!($dir, $ctx, $rw, &mut vui, $current)?;
            }
            $current.vui = vui;
        });
        if_write!($dir, {
            if $current.vui_parameters_present_flag != 0 {
                cbs_h265_vui_parameters!($dir, $ctx, $rw, &$current.vui, $current)?;
            } else {
                cbs_h265_vui_parameters_default!($dir, $ctx, $rw, &$current.vui, $current)?;
            }
        });
        flag!($dir, $ctx, $rw, "sps_extension_present_flag", $current.sps_extension_present_flag);
        if $current.sps_extension_present_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_range_extension_flag", $current.sps_range_extension_flag);
            flag!($dir, $ctx, $rw, "sps_multilayer_extension_flag", $current.sps_multilayer_extension_flag);
            flag!($dir, $ctx, $rw, "sps_3d_extension_flag", $current.sps_3d_extension_flag);
            flag!($dir, $ctx, $rw, "sps_scc_extension_flag", $current.sps_scc_extension_flag);
            ub!($dir, $ctx, $rw, 4, "sps_extension_4bits", $current.sps_extension_4bits);
        }
        if $current.sps_range_extension_flag != 0 {
            cbs_h265_sps_range_extension!($dir, $ctx, $rw, $current)?;
        }
        if $current.sps_multilayer_extension_flag != 0 {
            cbs_h265_sps_multilayer_extension!($dir, $ctx, $rw, $current)?;
        }
        if $current.sps_3d_extension_flag != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if $current.sps_scc_extension_flag != 0 {
            cbs_h265_sps_scc_extension!($dir, $ctx, $rw, $current)?;
        }
        if $current.sps_extension_4bits != 0 {
            cbs_h265_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h265_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_sps`.
pub fn cbs_h265_read_sps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_sps`.
pub fn cbs_h265_write_sps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSPS,
) -> Result<(), i32> {
    cbs_h265_sps_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_pps_range_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        let sps = $ctx.priv_data.active_sps.clone();
        // C dereferences active_sps unconditionally; write_pps/read_pps
        // always set it first.  The safe port errors if it is missing.
        let Some(sps) = sps else {
            av_log_error!("No active SPS for PPS range extension.\n");
            return Err(AVERROR_INVALIDDATA);
        };
        if $current.transform_skip_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "log2_max_transform_skip_block_size_minus2", $current.log2_max_transform_skip_block_size_minus2, 0, 3);
        }
        flag!($dir, $ctx, $rw, "cross_component_prediction_enabled_flag", $current.cross_component_prediction_enabled_flag);
        flag!($dir, $ctx, $rw, "chroma_qp_offset_list_enabled_flag", $current.chroma_qp_offset_list_enabled_flag);
        if $current.chroma_qp_offset_list_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "diff_cu_chroma_qp_offset_depth", $current.diff_cu_chroma_qp_offset_depth, 0, sps.log2_diff_max_min_luma_coding_block_size);
            ue!($dir, $ctx, $rw, "chroma_qp_offset_list_len_minus1", $current.chroma_qp_offset_list_len_minus1, 0, 5);
            for i in 0..=$current.chroma_qp_offset_list_len_minus1 as usize {
                ses!($dir, $ctx, $rw, "cb_qp_offset_list[i]", $current.cb_qp_offset_list[i], -12, 12, 1, i);
                ses!($dir, $ctx, $rw, "cr_qp_offset_list[i]", $current.cr_qp_offset_list[i], -12, 12, 1, i);
            }
        }
        ue!($dir, $ctx, $rw, "log2_sao_offset_scale_luma", $current.log2_sao_offset_scale_luma, 0, (sps.bit_depth_luma_minus8 as i32 - 2).max(0));
        ue!($dir, $ctx, $rw, "log2_sao_offset_scale_chroma", $current.log2_sao_offset_scale_chroma, 0, (sps.bit_depth_chroma_minus8 as i32 - 2).max(0));
        Ok(())
    }};
}

/// `cbs_h265_read_pps_range_extension`.
pub fn cbs_h265_read_pps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_range_extension_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_pps_range_extension`.
pub fn cbs_h265_write_pps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_range_extension_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_colour_mapping_octants_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $inp_depth:expr, $idx_y:expr, $idx_cb:expr, $idx_cr:expr, $inp_length:expr) => {{
        let mut part_num_y: u32;
        let mut cm_res_bits: i32;
        let mut idx_shift_y: u32;
        part_num_y = 1 << $current.cm_y_part_num_log2;
        debug_assert!($inp_depth <= 1); // av_assert0
        if $inp_depth < $current.cm_octant_depth as u32 {
            flags!($dir, $ctx, $rw, "split_octant_flag[inp_depth]", $current.split_octant_flag[$inp_depth as usize], 1, $inp_depth);
        } else {
            infer!($dir, $current.split_octant_flag[$inp_depth as usize], 0);
        }
        if $current.split_octant_flag[$inp_depth as usize] != 0 {
            for k in 0..2u32 {
                for m in 0..2u32 {
                    for n in 0..2u32 {
                        cbs_h265_colour_mapping_octants!($dir, $ctx, $rw, $current, $inp_depth + 1,
                            $idx_y + part_num_y * k * $inp_length / 2,
                            $idx_cb + m * $inp_length / 2,
                            $idx_cr + n * $inp_length / 2,
                            $inp_length / 2)?;
                    }
                }
            }
        } else {
            for i in 0..part_num_y {
                idx_shift_y = $idx_y + (i << ($current.cm_octant_depth - $inp_depth as u8));
                for j in 0..4u32 {
                    flags!($dir, $ctx, $rw, "coded_res_flag[idx_shift_y][idx_cb][idx_cr][j]", $current.coded_res_flag[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize], 4, idx_shift_y, $idx_cb, $idx_cr, j);
                    if $current.coded_res_flag[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize] != 0 {
                        for c in 0..3u32 {
                            ues!($dir, $ctx, $rw, "res_coeff_q[idx_shift_y][idx_cb][idx_cr][j][c]", $current.res_coeff_q[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 0, 3, 5, idx_shift_y, $idx_cb, $idx_cr, j, c);
                            cm_res_bits = (0i32).max(10 + ($current.luma_bit_depth_cm_input_minus8 as i32 + 8)
                                - ($current.luma_bit_depth_cm_output_minus8 as i32 + 8)
                                - $current.cm_res_quant_bits as i32 - ($current.cm_delta_flc_bits_minus1 as i32 + 1));
                            if cm_res_bits != 0 {
                                ubs!($dir, $ctx, $rw, cm_res_bits, "res_coeff_r[idx_shift_y][idx_cb][idx_cr][j][c]", $current.res_coeff_r[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 5, idx_shift_y, $idx_cb, $idx_cr, j, c);
                            } else {
                                infer!($dir, $current.res_coeff_r[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 0);
                            }
                            if $current.res_coeff_q[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize] != 0
                                || $current.res_coeff_r[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize] != 0
                            {
                                ub!($dir, $ctx, $rw, 1, "res_coeff_s[idx_shift_y][idx_cb][idx_cr][j][c]", $current.res_coeff_s[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize]);
                            } else {
                                infer!($dir, $current.res_coeff_s[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 0);
                            }
                        }
                    } else {
                        for c in 0..3u32 {
                            infer!($dir, $current.res_coeff_q[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 0);
                            infer!($dir, $current.res_coeff_r[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 0);
                            infer!($dir, $current.res_coeff_s[idx_shift_y as usize][$idx_cb as usize][$idx_cr as usize][j as usize][c as usize], 0);
                        }
                    }
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_colour_mapping_octants`.
pub fn cbs_h265_read_colour_mapping_octants(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawPPS,
    inp_depth: u32,
    idx_y: u32,
    idx_cb: u32,
    idx_cr: u32,
    inp_length: u32,
) -> Result<(), i32> {
    cbs_h265_colour_mapping_octants_body!(read, ctx, rw, current, inp_depth, idx_y, idx_cb, idx_cr, inp_length)
}

/// `cbs_h265_write_colour_mapping_octants`.
pub fn cbs_h265_write_colour_mapping_octants(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawPPS,
    inp_depth: u32,
    idx_y: u32,
    idx_cb: u32,
    idx_cr: u32,
    inp_length: u32,
) -> Result<(), i32> {
    cbs_h265_colour_mapping_octants_body!(write, ctx, rw, current, inp_depth, idx_y, idx_cb, idx_cr, inp_length)
}

macro_rules! cbs_h265_colour_mapping_table_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        ue!($dir, $ctx, $rw, "num_cm_ref_layers_minus1", $current.num_cm_ref_layers_minus1, 0, 61);
        for i in 0..=$current.num_cm_ref_layers_minus1 as usize {
            ubs!($dir, $ctx, $rw, 6, "cm_ref_layer_id[i]", $current.cm_ref_layer_id[i], 1, i);
        }
        u!($dir, $ctx, $rw, 2, "cm_octant_depth", $current.cm_octant_depth, 0, 1);
        u!($dir, $ctx, $rw, 2, "cm_y_part_num_log2", $current.cm_y_part_num_log2, 0, 3 - $current.cm_octant_depth);
        ue!($dir, $ctx, $rw, "luma_bit_depth_cm_input_minus8", $current.luma_bit_depth_cm_input_minus8, 0, 8);
        ue!($dir, $ctx, $rw, "chroma_bit_depth_cm_input_minus8", $current.chroma_bit_depth_cm_input_minus8, 0, 8);
        ue!($dir, $ctx, $rw, "luma_bit_depth_cm_output_minus8", $current.luma_bit_depth_cm_output_minus8, 0, 8);
        ue!($dir, $ctx, $rw, "chroma_bit_depth_cm_output_minus8", $current.chroma_bit_depth_cm_output_minus8, 0, 8);
        ub!($dir, $ctx, $rw, 2, "cm_res_quant_bits", $current.cm_res_quant_bits);
        ub!($dir, $ctx, $rw, 2, "cm_delta_flc_bits_minus1", $current.cm_delta_flc_bits_minus1);
        if $current.cm_octant_depth == 1 {
            se!($dir, $ctx, $rw, "cm_adapt_threshold_u_delta", $current.cm_adapt_threshold_u_delta, -32768, 32767);
            se!($dir, $ctx, $rw, "cm_adapt_threshold_v_delta", $current.cm_adapt_threshold_v_delta, -32768, 32767);
        } else {
            infer!($dir, $current.cm_adapt_threshold_u_delta, 0);
            infer!($dir, $current.cm_adapt_threshold_v_delta, 0);
        }
        cbs_h265_colour_mapping_octants!($dir, $ctx, $rw, $current, 0, 0, 0, 0, 1 << $current.cm_octant_depth)?;
        Ok(())
    }};
}

/// `cbs_h265_read_colour_mapping_table`.
pub fn cbs_h265_read_colour_mapping_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_colour_mapping_table_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_colour_mapping_table`.
pub fn cbs_h265_write_colour_mapping_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_colour_mapping_table_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_pps_multilayer_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        let mut offset: usize;
        let vps = $ctx.priv_data.active_vps.clone();
        flag!($dir, $ctx, $rw, "poc_reset_info_present_flag", $current.poc_reset_info_present_flag);
        flag!($dir, $ctx, $rw, "pps_infer_scaling_list_flag", $current.pps_infer_scaling_list_flag);
        if $current.pps_infer_scaling_list_flag != 0 {
            ub!($dir, $ctx, $rw, 6, "pps_scaling_list_ref_layer_id", $current.pps_scaling_list_ref_layer_id);
        }
        let Some(vps) = vps else {
            av_log_error!("VPS missing for PPS Multilayer Extension.\n");
            return Err(AVERROR_INVALIDDATA);
        };
        ue!($dir, $ctx, $rw, "num_ref_loc_offsets", $current.num_ref_loc_offsets, 0, vps.vps_max_layers_minus1);
        for i in 0..$current.num_ref_loc_offsets as usize {
            ubs!($dir, $ctx, $rw, 6, "ref_loc_offset_layer_id[i]", $current.ref_loc_offset_layer_id[i], 1, i);
            offset = $current.ref_loc_offset_layer_id[i] as usize;
            flags!($dir, $ctx, $rw, "scaled_ref_layer_offset_present_flag[i]", $current.scaled_ref_layer_offset_present_flag[i], 1, i);
            if $current.scaled_ref_layer_offset_present_flag[i] != 0 {
                ses!($dir, $ctx, $rw, "scaled_ref_layer_left_offset[offset]", $current.scaled_ref_layer_left_offset[offset], -16384, 16383, 1, offset);
                ses!($dir, $ctx, $rw, "scaled_ref_layer_top_offset[offset]", $current.scaled_ref_layer_top_offset[offset], -16384, 16383, 1, offset);
                ses!($dir, $ctx, $rw, "scaled_ref_layer_right_offset[offset]", $current.scaled_ref_layer_right_offset[offset], -16384, 16383, 1, offset);
                ses!($dir, $ctx, $rw, "scaled_ref_layer_bottom_offset[offset]", $current.scaled_ref_layer_bottom_offset[offset], -16384, 16383, 1, offset);
            } else {
                infer!($dir, $current.scaled_ref_layer_left_offset[offset], 0);
                infer!($dir, $current.scaled_ref_layer_top_offset[offset], 0);
                infer!($dir, $current.scaled_ref_layer_right_offset[offset], 0);
                infer!($dir, $current.scaled_ref_layer_bottom_offset[offset], 0);
            }
            flags!($dir, $ctx, $rw, "ref_region_offset_present_flag[i]", $current.ref_region_offset_present_flag[i], 1, i);
            if $current.ref_region_offset_present_flag[i] != 0 {
                ses!($dir, $ctx, $rw, "ref_region_left_offset[offset]", $current.ref_region_left_offset[offset], -16384, 16383, 1, offset);
                ses!($dir, $ctx, $rw, "ref_region_top_offset[offset]", $current.ref_region_top_offset[offset], -16384, 16383, 1, offset);
                ses!($dir, $ctx, $rw, "ref_region_right_offset[offset]", $current.ref_region_right_offset[offset], -16384, 16383, 1, offset);
                ses!($dir, $ctx, $rw, "ref_region_bottom_offset[offset]", $current.ref_region_bottom_offset[offset], -16384, 16383, 1, offset);
            } else {
                infer!($dir, $current.ref_region_left_offset[offset], 0);
                infer!($dir, $current.ref_region_top_offset[offset], 0);
                infer!($dir, $current.ref_region_right_offset[offset], 0);
                infer!($dir, $current.ref_region_bottom_offset[offset], 0);
            }
            flags!($dir, $ctx, $rw, "resample_phase_set_present_flag[i]", $current.resample_phase_set_present_flag[i], 1, i);
            if $current.resample_phase_set_present_flag[i] != 0 {
                ues!($dir, $ctx, $rw, "phase_hor_luma[offset]", $current.phase_hor_luma[offset], 0, 31, 1, offset);
                ues!($dir, $ctx, $rw, "phase_ver_luma[offset]", $current.phase_ver_luma[offset], 0, 31, 1, offset);
                ues!($dir, $ctx, $rw, "phase_hor_chroma_plus8[offset]", $current.phase_hor_chroma_plus8[offset], 0, 63, 1, offset);
                ues!($dir, $ctx, $rw, "phase_ver_chroma_plus8[offset]", $current.phase_ver_chroma_plus8[offset], 0, 63, 1, offset);
            } else {
                infer!($dir, $current.phase_hor_luma[offset], 0);
                infer!($dir, $current.phase_ver_luma[offset], 0);
                infer!($dir, $current.phase_hor_chroma_plus8[offset], 8);
            }
        }
        flag!($dir, $ctx, $rw, "colour_mapping_enabled_flag", $current.colour_mapping_enabled_flag);
        if $current.colour_mapping_enabled_flag != 0 {
            cbs_h265_colour_mapping_table!($dir, $ctx, $rw, $current)?;
        }
        Ok(())
    }};
}

/// `cbs_h265_read_pps_multilayer_extension`.
pub fn cbs_h265_read_pps_multilayer_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_multilayer_extension_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_pps_multilayer_extension`.
pub fn cbs_h265_write_pps_multilayer_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_multilayer_extension_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_pps_scc_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut comp: usize;
        let mut i: usize;
        flag!($dir, $ctx, $rw, "pps_curr_pic_ref_enabled_flag", $current.pps_curr_pic_ref_enabled_flag);
        flag!($dir, $ctx, $rw, "residual_adaptive_colour_transform_enabled_flag", $current.residual_adaptive_colour_transform_enabled_flag);
        if $current.residual_adaptive_colour_transform_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "pps_slice_act_qp_offsets_present_flag", $current.pps_slice_act_qp_offsets_present_flag);
            se!($dir, $ctx, $rw, "pps_act_y_qp_offset_plus5", $current.pps_act_y_qp_offset_plus5, -7, 17);
            se!($dir, $ctx, $rw, "pps_act_cb_qp_offset_plus5", $current.pps_act_cb_qp_offset_plus5, -7, 17);
            se!($dir, $ctx, $rw, "pps_act_cr_qp_offset_plus3", $current.pps_act_cr_qp_offset_plus3, -9, 15);
        } else {
            infer!($dir, $current.pps_slice_act_qp_offsets_present_flag, 0);
            infer!($dir, $current.pps_act_y_qp_offset_plus5, 0);
            infer!($dir, $current.pps_act_cb_qp_offset_plus5, 0);
            infer!($dir, $current.pps_act_cr_qp_offset_plus3, 0);
        }
        flag!($dir, $ctx, $rw, "pps_palette_predictor_initializer_present_flag", $current.pps_palette_predictor_initializer_present_flag);
        if $current.pps_palette_predictor_initializer_present_flag != 0 {
            ue!($dir, $ctx, $rw, "pps_num_palette_predictor_initializer", $current.pps_num_palette_predictor_initializer, 0, 128);
            if $current.pps_num_palette_predictor_initializer > 0 {
                flag!($dir, $ctx, $rw, "monochrome_palette_flag", $current.monochrome_palette_flag);
                ue!($dir, $ctx, $rw, "luma_bit_depth_entry_minus8", $current.luma_bit_depth_entry_minus8, 0, 8);
                if $current.monochrome_palette_flag == 0 {
                    ue!($dir, $ctx, $rw, "chroma_bit_depth_entry_minus8", $current.chroma_bit_depth_entry_minus8, 0, 8);
                }
                for comp in 0..(if $current.monochrome_palette_flag != 0 { 1 } else { 3 }) {
                    let bit_depth = if comp == 0 {
                        $current.luma_bit_depth_entry_minus8 as i32 + 8
                    } else {
                        $current.chroma_bit_depth_entry_minus8 as i32 + 8
                    };
                    for i in 0..$current.pps_num_palette_predictor_initializer as usize {
                        ubs!($dir, $ctx, $rw, bit_depth, "pps_palette_predictor_initializers[comp][i]", $current.pps_palette_predictor_initializers[comp][i], 2, comp, i);
                    }
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_pps_scc_extension`.
pub fn cbs_h265_read_pps_scc_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_scc_extension_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_pps_scc_extension`.
pub fn cbs_h265_write_pps_scc_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_scc_extension_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_pps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        header!($ctx, "Picture Parameter Set");
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), HEVC_NAL_PPS as i32)?;
        ue!($dir, $ctx, $rw, "pps_pic_parameter_set_id", $current.pps_pic_parameter_set_id, 0, 63);
        ue!($dir, $ctx, $rw, "pps_seq_parameter_set_id", $current.pps_seq_parameter_set_id, 0, 15);
        let sps = $ctx.priv_data.sps[$current.pps_seq_parameter_set_id as usize].clone();
        let Some(sps) = sps else {
            av_log_error!("SPS id {} not available.\n", $current.pps_seq_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        $ctx.priv_data.active_sps = Some(sps.clone());
        flag!($dir, $ctx, $rw, "dependent_slice_segments_enabled_flag", $current.dependent_slice_segments_enabled_flag);
        flag!($dir, $ctx, $rw, "output_flag_present_flag", $current.output_flag_present_flag);
        ub!($dir, $ctx, $rw, 3, "num_extra_slice_header_bits", $current.num_extra_slice_header_bits);
        flag!($dir, $ctx, $rw, "sign_data_hiding_enabled_flag", $current.sign_data_hiding_enabled_flag);
        flag!($dir, $ctx, $rw, "cabac_init_present_flag", $current.cabac_init_present_flag);
        ue!($dir, $ctx, $rw, "num_ref_idx_l0_default_active_minus1", $current.num_ref_idx_l0_default_active_minus1, 0, 14);
        ue!($dir, $ctx, $rw, "num_ref_idx_l1_default_active_minus1", $current.num_ref_idx_l1_default_active_minus1, 0, 14);
        se!($dir, $ctx, $rw, "init_qp_minus26", $current.init_qp_minus26, -(26 + 6 * sps.bit_depth_luma_minus8 as i32), 25);
        flag!($dir, $ctx, $rw, "constrained_intra_pred_flag", $current.constrained_intra_pred_flag);
        flag!($dir, $ctx, $rw, "transform_skip_enabled_flag", $current.transform_skip_enabled_flag);
        flag!($dir, $ctx, $rw, "cu_qp_delta_enabled_flag", $current.cu_qp_delta_enabled_flag);
        if $current.cu_qp_delta_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "diff_cu_qp_delta_depth", $current.diff_cu_qp_delta_depth, 0, sps.log2_diff_max_min_luma_coding_block_size);
        } else {
            infer!($dir, $current.diff_cu_qp_delta_depth, 0);
        }
        se!($dir, $ctx, $rw, "pps_cb_qp_offset", $current.pps_cb_qp_offset, -12, 12);
        se!($dir, $ctx, $rw, "pps_cr_qp_offset", $current.pps_cr_qp_offset, -12, 12);
        flag!($dir, $ctx, $rw, "pps_slice_chroma_qp_offsets_present_flag", $current.pps_slice_chroma_qp_offsets_present_flag);
        flag!($dir, $ctx, $rw, "weighted_pred_flag", $current.weighted_pred_flag);
        flag!($dir, $ctx, $rw, "weighted_bipred_flag", $current.weighted_bipred_flag);
        flag!($dir, $ctx, $rw, "transquant_bypass_enabled_flag", $current.transquant_bypass_enabled_flag);
        flag!($dir, $ctx, $rw, "tiles_enabled_flag", $current.tiles_enabled_flag);
        flag!($dir, $ctx, $rw, "entropy_coding_sync_enabled_flag", $current.entropy_coding_sync_enabled_flag);
        if $current.tiles_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "num_tile_columns_minus1", $current.num_tile_columns_minus1, 0, HEVC_MAX_TILE_COLUMNS);
            ue!($dir, $ctx, $rw, "num_tile_rows_minus1", $current.num_tile_rows_minus1, 0, HEVC_MAX_TILE_ROWS);
            flag!($dir, $ctx, $rw, "uniform_spacing_flag", $current.uniform_spacing_flag);
            if $current.uniform_spacing_flag == 0 {
                for i in 0..$current.num_tile_columns_minus1 as usize {
                    ues!($dir, $ctx, $rw, "column_width_minus1[i]", $current.column_width_minus1[i], 0, sps.pic_width_in_luma_samples, 1, i);
                }
                for i in 0..$current.num_tile_rows_minus1 as usize {
                    ues!($dir, $ctx, $rw, "row_height_minus1[i]", $current.row_height_minus1[i], 0, sps.pic_height_in_luma_samples, 1, i);
                }
            }
            flag!($dir, $ctx, $rw, "loop_filter_across_tiles_enabled_flag", $current.loop_filter_across_tiles_enabled_flag);
        } else {
            infer!($dir, $current.num_tile_columns_minus1, 0);
            infer!($dir, $current.num_tile_rows_minus1, 0);
        }
        flag!($dir, $ctx, $rw, "pps_loop_filter_across_slices_enabled_flag", $current.pps_loop_filter_across_slices_enabled_flag);
        flag!($dir, $ctx, $rw, "deblocking_filter_control_present_flag", $current.deblocking_filter_control_present_flag);
        if $current.deblocking_filter_control_present_flag != 0 {
            flag!($dir, $ctx, $rw, "deblocking_filter_override_enabled_flag", $current.deblocking_filter_override_enabled_flag);
            flag!($dir, $ctx, $rw, "pps_deblocking_filter_disabled_flag", $current.pps_deblocking_filter_disabled_flag);
            if $current.pps_deblocking_filter_disabled_flag == 0 {
                se!($dir, $ctx, $rw, "pps_beta_offset_div2", $current.pps_beta_offset_div2, -6, 6);
                se!($dir, $ctx, $rw, "pps_tc_offset_div2", $current.pps_tc_offset_div2, -6, 6);
            } else {
                infer!($dir, $current.pps_beta_offset_div2, 0);
                infer!($dir, $current.pps_tc_offset_div2, 0);
            }
        } else {
            infer!($dir, $current.deblocking_filter_override_enabled_flag, 0);
            infer!($dir, $current.pps_deblocking_filter_disabled_flag, 0);
            infer!($dir, $current.pps_beta_offset_div2, 0);
            infer!($dir, $current.pps_tc_offset_div2, 0);
        }
        flag!($dir, $ctx, $rw, "pps_scaling_list_data_present_flag", $current.pps_scaling_list_data_present_flag);
        if $current.pps_scaling_list_data_present_flag != 0 {
            cbs_h265_scaling_list_data!($dir, $ctx, $rw, mref!($dir, $current.scaling_list))?;
        }
        flag!($dir, $ctx, $rw, "lists_modification_present_flag", $current.lists_modification_present_flag);
        ue!($dir, $ctx, $rw, "log2_parallel_merge_level_minus2", $current.log2_parallel_merge_level_minus2, 0,
            sps.log2_min_luma_coding_block_size_minus3 as i32 + 3 + sps.log2_diff_max_min_luma_coding_block_size as i32 - 2);
        flag!($dir, $ctx, $rw, "slice_segment_header_extension_present_flag", $current.slice_segment_header_extension_present_flag);
        flag!($dir, $ctx, $rw, "pps_extension_present_flag", $current.pps_extension_present_flag);
        if $current.pps_extension_present_flag != 0 {
            flag!($dir, $ctx, $rw, "pps_range_extension_flag", $current.pps_range_extension_flag);
            flag!($dir, $ctx, $rw, "pps_multilayer_extension_flag", $current.pps_multilayer_extension_flag);
            flag!($dir, $ctx, $rw, "pps_3d_extension_flag", $current.pps_3d_extension_flag);
            flag!($dir, $ctx, $rw, "pps_scc_extension_flag", $current.pps_scc_extension_flag);
            ub!($dir, $ctx, $rw, 4, "pps_extension_4bits", $current.pps_extension_4bits);
        }
        if $current.pps_range_extension_flag != 0 {
            cbs_h265_pps_range_extension!($dir, $ctx, $rw, $current)?;
        }
        if $current.pps_multilayer_extension_flag != 0 {
            cbs_h265_pps_multilayer_extension!($dir, $ctx, $rw, $current)?;
        }
        if $current.pps_3d_extension_flag != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if $current.pps_scc_extension_flag != 0 {
            cbs_h265_pps_scc_extension!($dir, $ctx, $rw, $current)?;
        }
        if $current.pps_extension_4bits != 0 {
            cbs_h265_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h265_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_pps`.
pub fn cbs_h265_read_pps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_pps`.
pub fn cbs_h265_write_pps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawPPS,
) -> Result<(), i32> {
    cbs_h265_pps_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_aud_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        header!($ctx, "Access Unit Delimiter");
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), HEVC_NAL_AUD as i32)?;
        u!($dir, $ctx, $rw, 3, "pic_type", $current.pic_type, 0, 2);
        cbs_h265_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_aud`.
pub fn cbs_h265_read_aud(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawAUD,
) -> Result<(), i32> {
    cbs_h265_aud_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_aud`.
pub fn cbs_h265_write_aud(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawAUD,
) -> Result<(), i32> {
    cbs_h265_aud_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_ref_pic_lists_modification_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $num_pic_total_curr:expr) => {{
        let mut i: usize;
        let entry_size: i32;
        entry_size = av_log2(($num_pic_total_curr - 1) as u32) + 1;
        flag!($dir, $ctx, $rw, "ref_pic_list_modification_flag_l0", $current.ref_pic_list_modification_flag_l0);
        if $current.ref_pic_list_modification_flag_l0 != 0 {
            for i in 0..=$current.num_ref_idx_l0_active_minus1 as usize {
                us!($dir, $ctx, $rw, entry_size, "list_entry_l0[i]", $current.list_entry_l0[i], 0, $num_pic_total_curr - 1, 1, i);
            }
        }
        if $current.slice_type == HEVC_SLICE_B as u8 {
            flag!($dir, $ctx, $rw, "ref_pic_list_modification_flag_l1", $current.ref_pic_list_modification_flag_l1);
            if $current.ref_pic_list_modification_flag_l1 != 0 {
                for i in 0..=$current.num_ref_idx_l1_active_minus1 as usize {
                    us!($dir, $ctx, $rw, entry_size, "list_entry_l1[i]", $current.list_entry_l1[i], 0, $num_pic_total_curr - 1, 1, i);
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_ref_pic_lists_modification`.
pub fn cbs_h265_read_ref_pic_lists_modification(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSliceHeader,
    num_pic_total_curr: u32,
) -> Result<(), i32> {
    cbs_h265_ref_pic_lists_modification_body!(read, ctx, rw, current, num_pic_total_curr)
}

/// `cbs_h265_write_ref_pic_lists_modification`.
pub fn cbs_h265_write_ref_pic_lists_modification(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSliceHeader,
    num_pic_total_curr: u32,
) -> Result<(), i32> {
    cbs_h265_ref_pic_lists_modification_body!(write, ctx, rw, current, num_pic_total_curr)
}

macro_rules! cbs_h265_pred_weight_table_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        let mut j: usize;
        let sps = $ctx.priv_data.active_sps.clone();
        let Some(sps) = sps else {
            av_log_error!("No active SPS for pred_weight_table.\n");
            return Err(AVERROR_INVALIDDATA);
        };
        let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;
        ue!($dir, $ctx, $rw, "luma_log2_weight_denom", $current.luma_log2_weight_denom, 0, 7);
        if chroma {
            se!($dir, $ctx, $rw, "delta_chroma_log2_weight_denom", $current.delta_chroma_log2_weight_denom, -7, 7);
        } else {
            infer!($dir, $current.delta_chroma_log2_weight_denom, 0);
        }
        for i in 0..=$current.num_ref_idx_l0_active_minus1 as usize {
            // C: if (1 /* is not same POC and same layer_id */) ...
            flags!($dir, $ctx, $rw, "luma_weight_l0_flag[i]", $current.luma_weight_l0_flag[i], 1, i);
        }
        if chroma {
            for i in 0..=$current.num_ref_idx_l0_active_minus1 as usize {
                flags!($dir, $ctx, $rw, "chroma_weight_l0_flag[i]", $current.chroma_weight_l0_flag[i], 1, i);
            }
        }
        for i in 0..=$current.num_ref_idx_l0_active_minus1 as usize {
            if $current.luma_weight_l0_flag[i] != 0 {
                ses!($dir, $ctx, $rw, "delta_luma_weight_l0[i]", $current.delta_luma_weight_l0[i], -128, 127, 1, i);
                ses!($dir, $ctx, $rw, "luma_offset_l0[i]", $current.luma_offset_l0[i],
                     -(1 << (sps.bit_depth_luma_minus8 as i32 + 8 - 1)),
                     ((1 << (sps.bit_depth_luma_minus8 as i32 + 8 - 1)) - 1), 1, i);
            } else {
                infer!($dir, $current.delta_luma_weight_l0[i], 0);
                infer!($dir, $current.luma_offset_l0[i], 0);
            }
            if $current.chroma_weight_l0_flag[i] != 0 {
                for j in 0..2usize {
                    ses!($dir, $ctx, $rw, "delta_chroma_weight_l0[i][j]", $current.delta_chroma_weight_l0[i][j], -128, 127, 2, i, j);
                    ses!($dir, $ctx, $rw, "chroma_offset_l0[i][j]", $current.chroma_offset_l0[i][j],
                         -(4 << (sps.bit_depth_chroma_minus8 as i32 + 8 - 1)),
                         ((4 << (sps.bit_depth_chroma_minus8 as i32 + 8 - 1)) - 1), 2, i, j);
                }
            } else {
                for j in 0..2usize {
                    infer!($dir, $current.delta_chroma_weight_l0[i][j], 0);
                    infer!($dir, $current.chroma_offset_l0[i][j], 0);
                }
            }
        }
        if $current.slice_type == HEVC_SLICE_B as u8 {
            for i in 0..=$current.num_ref_idx_l1_active_minus1 as usize {
                flags!($dir, $ctx, $rw, "luma_weight_l1_flag[i]", $current.luma_weight_l1_flag[i], 1, i);
            }
            if chroma {
                for i in 0..=$current.num_ref_idx_l1_active_minus1 as usize {
                    flags!($dir, $ctx, $rw, "chroma_weight_l1_flag[i]", $current.chroma_weight_l1_flag[i], 1, i);
                }
            }
            for i in 0..=$current.num_ref_idx_l1_active_minus1 as usize {
                if $current.luma_weight_l1_flag[i] != 0 {
                    ses!($dir, $ctx, $rw, "delta_luma_weight_l1[i]", $current.delta_luma_weight_l1[i], -128, 127, 1, i);
                    ses!($dir, $ctx, $rw, "luma_offset_l1[i]", $current.luma_offset_l1[i],
                         -(1 << (sps.bit_depth_luma_minus8 as i32 + 8 - 1)),
                         ((1 << (sps.bit_depth_luma_minus8 as i32 + 8 - 1)) - 1), 1, i);
                } else {
                    infer!($dir, $current.delta_luma_weight_l1[i], 0);
                    infer!($dir, $current.luma_offset_l1[i], 0);
                }
                if $current.chroma_weight_l1_flag[i] != 0 {
                    for j in 0..2usize {
                        ses!($dir, $ctx, $rw, "delta_chroma_weight_l1[i][j]", $current.delta_chroma_weight_l1[i][j], -128, 127, 2, i, j);
                        ses!($dir, $ctx, $rw, "chroma_offset_l1[i][j]", $current.chroma_offset_l1[i][j],
                             -(4 << (sps.bit_depth_chroma_minus8 as i32 + 8 - 1)),
                             ((4 << (sps.bit_depth_chroma_minus8 as i32 + 8 - 1)) - 1), 2, i, j);
                    }
                } else {
                    for j in 0..2usize {
                        infer!($dir, $current.delta_chroma_weight_l1[i][j], 0);
                        infer!($dir, $current.chroma_offset_l1[i][j], 0);
                    }
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h265_read_pred_weight_table`.
pub fn cbs_h265_read_pred_weight_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSliceHeader,
) -> Result<(), i32> {
    cbs_h265_pred_weight_table_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_pred_weight_table`.
pub fn cbs_h265_write_pred_weight_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSliceHeader,
) -> Result<(), i32> {
    cbs_h265_pred_weight_table_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_slice_segment_header_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: usize;
        let mut pic_width_in_ctbs_y: u32 = 0;
        let mut pic_height_in_ctbs_y: u32 = 0;
        let mut pic_size_in_ctbs_y: u32;
        let mut num_pic_total_curr: u32 = 0;
        header!($ctx, "Slice Segment Header");
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), -1)?;
        flag!($dir, $ctx, $rw, "first_slice_segment_in_pic_flag", $current.first_slice_segment_in_pic_flag);
        if $current.nal_unit_header.nal_unit_type >= HEVC_NAL_BLA_W_LP as u8
            && $current.nal_unit_header.nal_unit_type <= HEVC_NAL_RSV_IRAP_VCL23 as u8
        {
            flag!($dir, $ctx, $rw, "no_output_of_prior_pics_flag", $current.no_output_of_prior_pics_flag);
        }
        ue!($dir, $ctx, $rw, "slice_pic_parameter_set_id", $current.slice_pic_parameter_set_id, 0, 63);
        let pps = $ctx.priv_data.pps[$current.slice_pic_parameter_set_id as usize].clone();
        let Some(pps) = pps else {
            av_log_error!("PPS id {} not available.\n", $current.slice_pic_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        $ctx.priv_data.active_pps = Some(pps.clone());
        let sps = $ctx.priv_data.sps[pps.pps_seq_parameter_set_id as usize].clone();
        let Some(sps) = sps else {
            av_log_error!("SPS id {} not available.\n", pps.pps_seq_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        $ctx.priv_data.active_sps = Some(sps.clone());
        cbs_h265_pic_size_in_ctbs(&sps, &mut pic_width_in_ctbs_y, &mut pic_height_in_ctbs_y);
        pic_size_in_ctbs_y = pic_width_in_ctbs_y * pic_height_in_ctbs_y;
        if $current.first_slice_segment_in_pic_flag == 0 {
            let address_size: i32 = av_log2(pic_size_in_ctbs_y - 1) + 1;
            if pps.dependent_slice_segments_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "dependent_slice_segment_flag", $current.dependent_slice_segment_flag);
            } else {
                infer!($dir, $current.dependent_slice_segment_flag, 0);
            }
            u!($dir, $ctx, $rw, address_size, "slice_segment_address", $current.slice_segment_address, 0, pic_size_in_ctbs_y - 1);
        } else {
            infer!($dir, $current.dependent_slice_segment_flag, 0);
        }
        if $current.dependent_slice_segment_flag == 0 {
            for i in 0..pps.num_extra_slice_header_bits as usize {
                flags!($dir, $ctx, $rw, "slice_reserved_flag[i]", $current.slice_reserved_flag[i], 1, i);
            }
            ue!($dir, $ctx, $rw, "slice_type", $current.slice_type, 0, 2);
            if pps.output_flag_present_flag != 0 {
                flag!($dir, $ctx, $rw, "pic_output_flag", $current.pic_output_flag);
            }
            if sps.separate_colour_plane_flag != 0 {
                u!($dir, $ctx, $rw, 2, "colour_plane_id", $current.colour_plane_id, 0, 2);
            }
            if $current.nal_unit_header.nal_unit_type != HEVC_NAL_IDR_W_RADL as u8
                && $current.nal_unit_header.nal_unit_type != HEVC_NAL_IDR_N_LP as u8
            {
                let mut dpb_slots_remaining: i32;
                let rps: &H265RawSTRefPicSet;
                ub!($dir, $ctx, $rw, sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4, "slice_pic_order_cnt_lsb", $current.slice_pic_order_cnt_lsb);
                flag!($dir, $ctx, $rw, "short_term_ref_pic_set_sps_flag", $current.short_term_ref_pic_set_sps_flag);
                if $current.short_term_ref_pic_set_sps_flag == 0 {
                    cbs_h265_st_ref_pic_set!($dir, $ctx, $rw, mref!($dir, $current.short_term_ref_pic_set),
                                             sps.num_short_term_ref_pic_sets as i32, &sps)?;
                    rps = &$current.short_term_ref_pic_set;
                } else if sps.num_short_term_ref_pic_sets > 1 {
                    let idx_size: i32 = av_log2(sps.num_short_term_ref_pic_sets as u32 - 1) + 1;
                    u!($dir, $ctx, $rw, idx_size, "short_term_ref_pic_set_idx", $current.short_term_ref_pic_set_idx, 0, sps.num_short_term_ref_pic_sets - 1);
                    rps = &sps.st_ref_pic_set[$current.short_term_ref_pic_set_idx as usize];
                } else {
                    infer!($dir, $current.short_term_ref_pic_set_idx, 0);
                    rps = &sps.st_ref_pic_set[0];
                }
                dpb_slots_remaining = HEVC_MAX_DPB_SIZE - 1
                    - rps.num_negative_pics as i32 - rps.num_positive_pics as i32;
                if pps.pps_curr_pic_ref_enabled_flag != 0
                    && (sps.sample_adaptive_offset_enabled_flag != 0
                        || pps.pps_deblocking_filter_disabled_flag == 0
                        || pps.deblocking_filter_override_enabled_flag != 0)
                {
                    // This picture will occupy two DPB slots.
                    if dpb_slots_remaining == 0 {
                        av_log_error!("Invalid stream: short-term ref pic set contains too many pictures to use with current picture reference enabled.\n");
                        return Err(AVERROR_INVALIDDATA);
                    }
                    dpb_slots_remaining -= 1;
                }
                num_pic_total_curr = 0;
                for i in 0..rps.num_negative_pics as usize {
                    if rps.used_by_curr_pic_s0_flag[i] != 0 {
                        num_pic_total_curr += 1;
                    }
                }
                for i in 0..rps.num_positive_pics as usize {
                    if rps.used_by_curr_pic_s1_flag[i] != 0 {
                        num_pic_total_curr += 1;
                    }
                }
                if sps.long_term_ref_pics_present_flag != 0 {
                    let mut idx_size: i32;
                    if sps.num_long_term_ref_pics_sps > 0 {
                        ue!($dir, $ctx, $rw, "num_long_term_sps", $current.num_long_term_sps, 0,
                            sps.num_long_term_ref_pics_sps.min(dpb_slots_remaining as u8));
                        idx_size = av_log2(sps.num_long_term_ref_pics_sps as u32 - 1) + 1;
                        dpb_slots_remaining -= $current.num_long_term_sps as i32;
                    } else {
                        infer!($dir, $current.num_long_term_sps, 0);
                        idx_size = 0;
                    }
                    ue!($dir, $ctx, $rw, "num_long_term_pics", $current.num_long_term_pics, 0, dpb_slots_remaining);
                    for i in 0..($current.num_long_term_sps as usize + $current.num_long_term_pics as usize) {
                        if i < $current.num_long_term_sps as usize {
                            if sps.num_long_term_ref_pics_sps > 1 {
                                us!($dir, $ctx, $rw, idx_size, "lt_idx_sps[i]", $current.lt_idx_sps[i], 0, sps.num_long_term_ref_pics_sps - 1, 1, i);
                            }
                            if sps.used_by_curr_pic_lt_sps_flag[$current.lt_idx_sps[i] as usize] != 0 {
                                num_pic_total_curr += 1;
                            }
                        } else {
                            ubs!($dir, $ctx, $rw, sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4, "poc_lsb_lt[i]", $current.poc_lsb_lt[i], 1, i);
                            flags!($dir, $ctx, $rw, "used_by_curr_pic_lt_flag[i]", $current.used_by_curr_pic_lt_flag[i], 1, i);
                            if $current.used_by_curr_pic_lt_flag[i] != 0 {
                                num_pic_total_curr += 1;
                            }
                        }
                        flags!($dir, $ctx, $rw, "delta_poc_msb_present_flag[i]", $current.delta_poc_msb_present_flag[i], 1, i);
                        if $current.delta_poc_msb_present_flag[i] != 0 {
                            ues!($dir, $ctx, $rw, "delta_poc_msb_cycle_lt[i]", $current.delta_poc_msb_cycle_lt[i], 0, u32::MAX - 1, 1, i);
                        } else {
                            infer!($dir, $current.delta_poc_msb_cycle_lt[i], 0);
                        }
                    }
                }
                if sps.sps_temporal_mvp_enabled_flag != 0 {
                    flag!($dir, $ctx, $rw, "slice_temporal_mvp_enabled_flag", $current.slice_temporal_mvp_enabled_flag);
                } else {
                    infer!($dir, $current.slice_temporal_mvp_enabled_flag, 0);
                }
                if pps.pps_curr_pic_ref_enabled_flag != 0 {
                    num_pic_total_curr += 1;
                }
            }
            if sps.sample_adaptive_offset_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "slice_sao_luma_flag", $current.slice_sao_luma_flag);
                if sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0 {
                    flag!($dir, $ctx, $rw, "slice_sao_chroma_flag", $current.slice_sao_chroma_flag);
                } else {
                    infer!($dir, $current.slice_sao_chroma_flag, 0);
                }
            } else {
                infer!($dir, $current.slice_sao_luma_flag, 0);
                infer!($dir, $current.slice_sao_chroma_flag, 0);
            }
            if $current.slice_type == HEVC_SLICE_P as u8 || $current.slice_type == HEVC_SLICE_B as u8 {
                flag!($dir, $ctx, $rw, "num_ref_idx_active_override_flag", $current.num_ref_idx_active_override_flag);
                if $current.num_ref_idx_active_override_flag != 0 {
                    ue!($dir, $ctx, $rw, "num_ref_idx_l0_active_minus1", $current.num_ref_idx_l0_active_minus1, 0, 14);
                    if $current.slice_type == HEVC_SLICE_B as u8 {
                        ue!($dir, $ctx, $rw, "num_ref_idx_l1_active_minus1", $current.num_ref_idx_l1_active_minus1, 0, 14);
                    } else {
                        infer!($dir, $current.num_ref_idx_l1_active_minus1, pps.num_ref_idx_l1_default_active_minus1);
                    }
                } else {
                    infer!($dir, $current.num_ref_idx_l0_active_minus1, pps.num_ref_idx_l0_default_active_minus1);
                    infer!($dir, $current.num_ref_idx_l1_active_minus1, pps.num_ref_idx_l1_default_active_minus1);
                }
                if pps.lists_modification_present_flag != 0 && num_pic_total_curr > 1 {
                    cbs_h265_ref_pic_lists_modification!($dir, $ctx, $rw, $current, num_pic_total_curr)?;
                }
                if $current.slice_type == HEVC_SLICE_B as u8 {
                    flag!($dir, $ctx, $rw, "mvd_l1_zero_flag", $current.mvd_l1_zero_flag);
                }
                if pps.cabac_init_present_flag != 0 {
                    flag!($dir, $ctx, $rw, "cabac_init_flag", $current.cabac_init_flag);
                } else {
                    infer!($dir, $current.cabac_init_flag, 0);
                }
                if $current.slice_temporal_mvp_enabled_flag != 0 {
                    if $current.slice_type == HEVC_SLICE_B as u8 {
                        flag!($dir, $ctx, $rw, "collocated_from_l0_flag", $current.collocated_from_l0_flag);
                    } else {
                        infer!($dir, $current.collocated_from_l0_flag, 1);
                    }
                    if $current.collocated_from_l0_flag != 0 {
                        if $current.num_ref_idx_l0_active_minus1 > 0 {
                            ue!($dir, $ctx, $rw, "collocated_ref_idx", $current.collocated_ref_idx, 0, $current.num_ref_idx_l0_active_minus1);
                        } else {
                            infer!($dir, $current.collocated_ref_idx, 0);
                        }
                    } else {
                        if $current.num_ref_idx_l1_active_minus1 > 0 {
                            ue!($dir, $ctx, $rw, "collocated_ref_idx", $current.collocated_ref_idx, 0, $current.num_ref_idx_l1_active_minus1);
                        } else {
                            infer!($dir, $current.collocated_ref_idx, 0);
                        }
                    }
                }
                if (pps.weighted_pred_flag != 0 && $current.slice_type == HEVC_SLICE_P as u8)
                    || (pps.weighted_bipred_flag != 0 && $current.slice_type == HEVC_SLICE_B as u8)
                {
                    cbs_h265_pred_weight_table!($dir, $ctx, $rw, $current)?;
                }
                ue!($dir, $ctx, $rw, "five_minus_max_num_merge_cand", $current.five_minus_max_num_merge_cand, 0, 4);
                if sps.motion_vector_resolution_control_idc == 2 {
                    flag!($dir, $ctx, $rw, "use_integer_mv_flag", $current.use_integer_mv_flag);
                } else {
                    infer!($dir, $current.use_integer_mv_flag, sps.motion_vector_resolution_control_idc);
                }
            }
            se!($dir, $ctx, $rw, "slice_qp_delta", $current.slice_qp_delta,
                -6 * sps.bit_depth_luma_minus8 as i32 - (pps.init_qp_minus26 as i32 + 26),
                51 - (pps.init_qp_minus26 as i32 + 26));
            if pps.pps_slice_chroma_qp_offsets_present_flag != 0 {
                se!($dir, $ctx, $rw, "slice_cb_qp_offset", $current.slice_cb_qp_offset, -12, 12);
                se!($dir, $ctx, $rw, "slice_cr_qp_offset", $current.slice_cr_qp_offset, -12, 12);
            } else {
                infer!($dir, $current.slice_cb_qp_offset, 0);
                infer!($dir, $current.slice_cr_qp_offset, 0);
            }
            if pps.pps_slice_act_qp_offsets_present_flag != 0 {
                se!($dir, $ctx, $rw, "slice_act_y_qp_offset", $current.slice_act_y_qp_offset,
                    -12 - (pps.pps_act_y_qp_offset_plus5 as i32 - 5),
                    12 - (pps.pps_act_y_qp_offset_plus5 as i32 - 5));
                se!($dir, $ctx, $rw, "slice_act_cb_qp_offset", $current.slice_act_cb_qp_offset,
                    -12 - (pps.pps_act_cb_qp_offset_plus5 as i32 - 5),
                    12 - (pps.pps_act_cb_qp_offset_plus5 as i32 - 5));
                se!($dir, $ctx, $rw, "slice_act_cr_qp_offset", $current.slice_act_cr_qp_offset,
                    -12 - (pps.pps_act_cr_qp_offset_plus3 as i32 - 3),
                    12 - (pps.pps_act_cr_qp_offset_plus3 as i32 - 3));
            } else {
                infer!($dir, $current.slice_act_y_qp_offset, 0);
                infer!($dir, $current.slice_act_cb_qp_offset, 0);
                infer!($dir, $current.slice_act_cr_qp_offset, 0);
            }
            if pps.chroma_qp_offset_list_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "cu_chroma_qp_offset_enabled_flag", $current.cu_chroma_qp_offset_enabled_flag);
            } else {
                infer!($dir, $current.cu_chroma_qp_offset_enabled_flag, 0);
            }
            if pps.deblocking_filter_override_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "deblocking_filter_override_flag", $current.deblocking_filter_override_flag);
            } else {
                infer!($dir, $current.deblocking_filter_override_flag, 0);
            }
            if $current.deblocking_filter_override_flag != 0 {
                flag!($dir, $ctx, $rw, "slice_deblocking_filter_disabled_flag", $current.slice_deblocking_filter_disabled_flag);
                if $current.slice_deblocking_filter_disabled_flag == 0 {
                    se!($dir, $ctx, $rw, "slice_beta_offset_div2", $current.slice_beta_offset_div2, -6, 6);
                    se!($dir, $ctx, $rw, "slice_tc_offset_div2", $current.slice_tc_offset_div2, -6, 6);
                } else {
                    infer!($dir, $current.slice_beta_offset_div2, pps.pps_beta_offset_div2);
                    infer!($dir, $current.slice_tc_offset_div2, pps.pps_tc_offset_div2);
                }
            } else {
                infer!($dir, $current.slice_deblocking_filter_disabled_flag, pps.pps_deblocking_filter_disabled_flag);
                infer!($dir, $current.slice_beta_offset_div2, pps.pps_beta_offset_div2);
                infer!($dir, $current.slice_tc_offset_div2, pps.pps_tc_offset_div2);
            }
            if pps.pps_loop_filter_across_slices_enabled_flag != 0
                && ($current.slice_sao_luma_flag != 0 || $current.slice_sao_chroma_flag != 0
                    || $current.slice_deblocking_filter_disabled_flag == 0)
            {
                flag!($dir, $ctx, $rw, "slice_loop_filter_across_slices_enabled_flag", $current.slice_loop_filter_across_slices_enabled_flag);
            } else {
                infer!($dir, $current.slice_loop_filter_across_slices_enabled_flag, pps.pps_loop_filter_across_slices_enabled_flag);
            }
        }
        if pps.tiles_enabled_flag != 0 || pps.entropy_coding_sync_enabled_flag != 0 {
            let num_entry_point_offsets_limit: u32;
            if pps.tiles_enabled_flag == 0 && pps.entropy_coding_sync_enabled_flag != 0 {
                num_entry_point_offsets_limit = pic_height_in_ctbs_y - 1;
            } else if pps.tiles_enabled_flag != 0 && pps.entropy_coding_sync_enabled_flag == 0 {
                num_entry_point_offsets_limit =
                    (pps.num_tile_columns_minus1 as u32 + 1) * (pps.num_tile_rows_minus1 as u32 + 1);
            } else {
                num_entry_point_offsets_limit =
                    (pps.num_tile_columns_minus1 as u32 + 1) * pic_height_in_ctbs_y - 1;
            }
            ue!($dir, $ctx, $rw, "num_entry_point_offsets", $current.num_entry_point_offsets, 0, num_entry_point_offsets_limit);
            if $current.num_entry_point_offsets > HEVC_MAX_ENTRY_POINT_OFFSETS as u16 {
                av_log_error!("Too many entry points: {}.\n", $current.num_entry_point_offsets);
                return Err(AVERROR_PATCHWELCOME);
            }
            if $current.num_entry_point_offsets > 0 {
                ue!($dir, $ctx, $rw, "offset_len_minus1", $current.offset_len_minus1, 0, 31);
                for i in 0..$current.num_entry_point_offsets as usize {
                    ubs!($dir, $ctx, $rw, $current.offset_len_minus1 as i32 + 1, "entry_point_offset_minus1[i]", $current.entry_point_offset_minus1[i], 1, i);
                }
            }
        }
        if pps.slice_segment_header_extension_present_flag != 0 {
            ue!($dir, $ctx, $rw, "slice_segment_header_extension_length", $current.slice_segment_header_extension_length, 0, 256);
            for i in 0..$current.slice_segment_header_extension_length as usize {
                us!($dir, $ctx, $rw, 8, "slice_segment_header_extension_data_byte[i]", $current.slice_segment_header_extension_data_byte[i], 0x00, 0xff, 1, i);
            }
        }
        cbs_h265_byte_alignment!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_slice_segment_header`.
pub fn cbs_h265_read_slice_segment_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSliceHeader,
) -> Result<(), i32> {
    cbs_h265_slice_segment_header_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_slice_segment_header`.
pub fn cbs_h265_write_slice_segment_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawSliceHeader,
) -> Result<(), i32> {
    cbs_h265_slice_segment_header_body!(write, ctx, rw, current)
}

macro_rules! cbs_h265_sei_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $prefix:expr) => {{
        if $prefix {
            header!($ctx, "Prefix Supplemental Enhancement Information");
        } else {
            header!($ctx, "Suffix Supplemental Enhancement Information");
        }
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header),
                                  if $prefix { HEVC_NAL_SEI_PREFIX as i32 } else { HEVC_NAL_SEI_SUFFIX as i32 })?;
        // The message-list writer mutates payload_size, so &mut in both
        // directions (C passes a non-const pointer).
        cbs_sei_message_list!($dir, $ctx, $rw, &mut $current.message_list, $prefix)?;
        cbs_h265_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_sei`.
pub fn cbs_h265_read_sei(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawSEI,
    prefix: bool,
) -> Result<(), i32> {
    cbs_h265_sei_body!(read, ctx, rw, current, prefix)
}

/// `cbs_h265_write_sei`.  Takes `&mut` because the message-list writer
/// updates each message's payload_size (C passes a non-const pointer).
pub fn cbs_h265_write_sei(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H265RawSEI,
    prefix: bool,
) -> Result<(), i32> {
    cbs_h265_sei_body!(write, ctx, rw, current, prefix)
}

macro_rules! cbs_h265_filler_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        header!($ctx, "Filler Data");
        cbs_h265_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), HEVC_NAL_FD_NUT as i32)?;
        if_read!($dir, {
            while $rw.show_bits(8) == 0xff {
                fixed!($dir, $ctx, $rw, 8, "ff_byte", 0xff);
                $current.filler_size += 1;
            }
        });
        if_write!($dir, {
            for _ in 0..$current.filler_size {
                fixed!($dir, $ctx, $rw, 8, "ff_byte", 0xff);
            }
        });
        cbs_h265_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h265_read_filler`.
pub fn cbs_h265_read_filler(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H265RawFiller,
) -> Result<(), i32> {
    cbs_h265_filler_body!(read, ctx, rw, current)
}

/// `cbs_h265_write_filler`.
pub fn cbs_h265_write_filler(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H265RawFiller,
) -> Result<(), i32> {
    cbs_h265_filler_body!(write, ctx, rw, current)
}

// ---------------------------------------------------------------------------
// cbs_h265.c — the H.265 CodedBitstreamType implementation.
// ---------------------------------------------------------------------------

/// `cbs_h265_split_fragment` (cbs_h265.c).  HVCC header when `header` and
/// the first byte is nonzero, Annex B / NALFF otherwise.
fn cbs_h265_split_fragment(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> Result<(), i32> {
    let codec_id = AV_CODEC_ID_HEVC;
    debug_assert!(frag.units.is_empty()); // av_assert0(frag->data && frag->nb_units == 0)
    ctx.priv_data.common.nb_sei_messages = 0;
    if frag.data_size == 0 {
        return Ok(());
    }

    if header && frag.data[0] != 0 {
        // HVCC header.  Parse from an owned copy so frag stays usable
        // (C reads frag->data through a pointer while appending units).
        ctx.priv_data.common.mp4 = true;

        let hvcc_data = frag.data.clone();
        let mut gbc = GetByteContext::init(&hvcc_data);

        if gbc.bytes_left() < 23 {
            return Err(AVERROR_INVALIDDATA);
        }

        let version = gbc.get_byte();
        if version != 1 {
            av_log_error!("Invalid HVCC header: first byte {}.\n", version);
            return Err(AVERROR_INVALIDDATA);
        }

        gbc.skip(20);
        ctx.priv_data.common.nal_length_size = ((gbc.get_byte() & 3) + 1) as i32;

        let nb_arrays = gbc.get_byte();
        for i in 0..nb_arrays {
            let nal_unit_type = gbc.get_byte() & 0x3f;
            let nb_nals = gbc.get_be16();

            let start = gbc.tell() as usize;
            for _j in 0..nb_nals {
                if gbc.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let size = gbc.get_be16();
                if gbc.bytes_left() < size as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gbc.skip(size);
            }
            let end = gbc.tell() as usize;

            let err = ff_h2645_packet_split(
                &mut ctx.priv_data.common.read_packet,
                &frag.data[start..end],
                (end - start) as i32,
                2,
                codec_id,
                H2645_FLAG_IS_NALFF | H2645_FLAG_SMALL_PADDING | H2645_FLAG_USE_REF,
            );
            if let Err(e) = err {
                av_log_error!(
                    "Failed to split HVCC array {} ({} NAL units of type {}).\n",
                    i,
                    nb_nals,
                    nal_unit_type
                );
                return Err(e);
            }
            ff_cbs_h2645_fragment_add_nals(ctx, frag, &ctx.priv_data.common.read_packet)?;
        }
    } else {
        // Annex B, or later MP4 with already-known parameters.
        let flags = (H2645_FLAG_IS_NALFF * i32::from(ctx.priv_data.common.mp4))
            | H2645_FLAG_SMALL_PADDING
            | H2645_FLAG_USE_REF;

        ff_h2645_packet_split(
            &mut ctx.priv_data.common.read_packet,
            &frag.data,
            frag.data_size as i32,
            ctx.priv_data.common.nal_length_size,
            codec_id,
            flags,
        )?;

        ff_cbs_h2645_fragment_add_nals(ctx, frag, &ctx.priv_data.common.read_packet)?;
    }

    Ok(())
}

/// `cbs_h265_replace_vps` (cbs_h265.c, via the cbs_h2645_replace_ps macro).
fn cbs_h265_replace_vps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let content = unit.content.as_ref().ok_or(AVERROR_BUG)?;
    let H265Content::Vps(vps) = content else {
        return Err(AVERROR_BUG);
    };
    let id = vps.vps_video_parameter_set_id as usize;
    // ff_cbs_make_unit_refcounted: content is always refcounted (Arc).
    let clear_active = match (&ctx.priv_data.vps[id], &ctx.priv_data.active_vps) {
        (Some(old), Some(active)) => Arc::ptr_eq(old, active),
        _ => false,
    };
    if clear_active {
        ctx.priv_data.active_vps = None;
    }
    ctx.priv_data.vps[id] = Some(vps.clone());
    Ok(())
}

/// `cbs_h265_replace_sps`.
fn cbs_h265_replace_sps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let content = unit.content.as_ref().ok_or(AVERROR_BUG)?;
    let H265Content::Sps(sps) = content else {
        return Err(AVERROR_BUG);
    };
    let id = sps.sps_seq_parameter_set_id as usize;
    let clear_active = match (&ctx.priv_data.sps[id], &ctx.priv_data.active_sps) {
        (Some(old), Some(active)) => Arc::ptr_eq(old, active),
        _ => false,
    };
    if clear_active {
        ctx.priv_data.active_sps = None;
    }
    ctx.priv_data.sps[id] = Some(sps.clone());
    Ok(())
}

/// `cbs_h265_replace_pps`.
fn cbs_h265_replace_pps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let content = unit.content.as_ref().ok_or(AVERROR_BUG)?;
    let H265Content::Pps(pps) = content else {
        return Err(AVERROR_BUG);
    };
    let id = pps.pps_pic_parameter_set_id as usize;
    let clear_active = match (&ctx.priv_data.pps[id], &ctx.priv_data.active_pps) {
        (Some(old), Some(active)) => Arc::ptr_eq(old, active),
        _ => false,
    };
    if clear_active {
        ctx.priv_data.active_pps = None;
    }
    ctx.priv_data.pps[id] = Some(pps.clone());
    Ok(())
}

/// `cbs_h265_read_nal_unit` (cbs_h265.c).
fn cbs_h265_read_nal_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    // C parses unit->data in place; the Rust port parses an owned copy so
    // the unit keeps its bitstream form.
    let data = unit.data.clone();
    let mut gbc = GetBitContext::init_get_bits(&data);

    match unit.r#type {
        HEVC_NAL_VPS => {
            let mut vps = H265RawVPS::default();
            cbs_h265_read_vps(ctx, &mut gbc, &mut vps)?;
            unit.content = Some(H265Content::Vps(Arc::new(vps)));
            cbs_h265_replace_vps(ctx, unit)?;
        }
        HEVC_NAL_SPS => {
            let mut sps = H265RawSPS::default();
            cbs_h265_read_sps(ctx, &mut gbc, &mut sps)?;
            unit.content = Some(H265Content::Sps(Arc::new(sps)));
            cbs_h265_replace_sps(ctx, unit)?;
        }
        HEVC_NAL_PPS => {
            let mut pps = H265RawPPS::default();
            cbs_h265_read_pps(ctx, &mut gbc, &mut pps)?;
            unit.content = Some(H265Content::Pps(Arc::new(pps)));
            cbs_h265_replace_pps(ctx, unit)?;
        }
        HEVC_NAL_TRAIL_N
        | HEVC_NAL_TRAIL_R
        | HEVC_NAL_TSA_N
        | HEVC_NAL_TSA_R
        | HEVC_NAL_STSA_N
        | HEVC_NAL_STSA_R
        | HEVC_NAL_RADL_N
        | HEVC_NAL_RADL_R
        | HEVC_NAL_RASL_N
        | HEVC_NAL_RASL_R
        | HEVC_NAL_BLA_W_LP
        | HEVC_NAL_BLA_W_RADL
        | HEVC_NAL_BLA_N_LP
        | HEVC_NAL_IDR_W_RADL
        | HEVC_NAL_IDR_N_LP
        | HEVC_NAL_CRA_NUT => {
            let mut slice = H265RawSlice::default();
            cbs_h265_read_slice_segment_header(ctx, &mut gbc, &mut slice.header)?;

            if ff_cbs_h2645_read_more_rbsp_data(&gbc) == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            let pos = gbc.get_bits_count();
            let byte_pos = pos as usize / 8;
            // C would form a pointer past the end and underflow data_size;
            // the safe port rejects.
            if byte_pos > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            slice.data_size = data.len() - byte_pos;
            // C: slice->data = unit->data + pos / 8 (shared buffer); owned copy here.
            slice.data = data[byte_pos..].to_vec();
            slice.data_bit_start = pos % 8;
            unit.content = Some(H265Content::Slice(Arc::new(slice)));
        }
        HEVC_NAL_AUD => {
            let mut aud = H265RawAUD::default();
            cbs_h265_read_aud(ctx, &mut gbc, &mut aud)?;
            unit.content = Some(H265Content::Aud(Arc::new(aud)));
        }
        HEVC_NAL_FD_NUT => {
            let mut filler = H265RawFiller::default();
            cbs_h265_read_filler(ctx, &mut gbc, &mut filler)?;
            unit.content = Some(H265Content::Filler(Arc::new(filler)));
        }
        HEVC_NAL_SEI_PREFIX | HEVC_NAL_SEI_SUFFIX => {
            let mut sei = H265RawSEI::default();
            cbs_h265_read_sei(ctx, &mut gbc, &mut sei, unit.r#type == HEVC_NAL_SEI_PREFIX)?;
            unit.content = Some(H265Content::Sei(Arc::new(sei)));
        }
        _ => return Err(AVERROR_ENOSYS),
    }

    Ok(())
}

/// `cbs_h265_write_nal_unit` (cbs_h265.c).
fn cbs_h265_write_nal_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    match unit.r#type {
        HEVC_NAL_VPS => {
            let H265Content::Vps(vps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h265_write_vps(ctx, pbc, vps)?;
            cbs_h265_replace_vps(ctx, unit)?;
        }
        HEVC_NAL_SPS => {
            let H265Content::Sps(sps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h265_write_sps(ctx, pbc, sps)?;
            cbs_h265_replace_sps(ctx, unit)?;
        }
        HEVC_NAL_PPS => {
            let H265Content::Pps(pps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h265_write_pps(ctx, pbc, pps)?;
            cbs_h265_replace_pps(ctx, unit)?;
        }
        HEVC_NAL_TRAIL_N
        | HEVC_NAL_TRAIL_R
        | HEVC_NAL_TSA_N
        | HEVC_NAL_TSA_R
        | HEVC_NAL_STSA_N
        | HEVC_NAL_STSA_R
        | HEVC_NAL_RADL_N
        | HEVC_NAL_RADL_R
        | HEVC_NAL_RASL_N
        | HEVC_NAL_RASL_R
        | HEVC_NAL_BLA_W_LP
        | HEVC_NAL_BLA_W_RADL
        | HEVC_NAL_BLA_N_LP
        | HEVC_NAL_IDR_W_RADL
        | HEVC_NAL_IDR_N_LP
        | HEVC_NAL_CRA_NUT => {
            let H265Content::Slice(slice) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h265_write_slice_segment_header(ctx, pbc, &slice.header)?;

            if !slice.data.is_empty() {
                ff_cbs_h2645_write_slice_data(
                    ctx,
                    pbc,
                    &slice.data,
                    slice.data_size,
                    slice.data_bit_start,
                )?;
            } else {
                // No slice data - that was just the header.
            }
        }
        HEVC_NAL_AUD => {
            let H265Content::Aud(aud) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h265_write_aud(ctx, pbc, aud)?;
        }
        HEVC_NAL_FD_NUT => {
            let H265Content::Filler(filler) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h265_write_filler(ctx, pbc, filler)?;
        }
        HEVC_NAL_SEI_PREFIX | HEVC_NAL_SEI_SUFFIX => {
            let H265Content::Sei(sei) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the message list (payload_size) during write;
            // ensure exclusive access (COW if the Arc is shared).
            if Arc::get_mut(sei).is_none() {
                let new = Arc::new((**sei).clone());
                *sei = new;
            }
            cbs_h265_write_sei(
                ctx,
                pbc,
                Arc::get_mut(sei).unwrap(),
                unit.r#type == HEVC_NAL_SEI_PREFIX,
            )?;
        }
        _ => {
            av_log_error!(
                "Write unimplemented for NAL unit type {}.\n",
                unit.r#type
            );
            return Err(AVERROR_PATCHWELCOME);
        }
    }

    Ok(())
}

/// `cbs_h265_discarded_nal_unit` (cbs_h265.c).
fn cbs_h265_discarded_nal_unit(
    _ctx: &CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
    skip: i32,
) -> bool {
    if skip <= AVDISCARD_DEFAULT {
        return false;
    }

    match unit.r#type {
        HEVC_NAL_BLA_W_LP
        | HEVC_NAL_BLA_W_RADL
        | HEVC_NAL_BLA_N_LP
        | HEVC_NAL_IDR_W_RADL
        | HEVC_NAL_IDR_N_LP
        | HEVC_NAL_CRA_NUT => {
            // IRAP slice
            if skip < AVDISCARD_ALL {
                return false;
            }
        }
        HEVC_NAL_TRAIL_R
        | HEVC_NAL_TRAIL_N
        | HEVC_NAL_TSA_N
        | HEVC_NAL_TSA_R
        | HEVC_NAL_STSA_N
        | HEVC_NAL_STSA_R
        | HEVC_NAL_RADL_N
        | HEVC_NAL_RADL_R
        | HEVC_NAL_RASL_N
        | HEVC_NAL_RASL_R => {
            // Slice
        }
        _ => {
            // Don't discard non-slice nal.
            return false;
        }
    }

    if skip >= AVDISCARD_NONKEY {
        return true;
    }

    // C casts unit->content to H265RawSliceHeader* (the header is the first
    // field of H265RawSlice); the Rust port accesses .header directly.
    let slice = match unit.content.as_ref() {
        Some(H265Content::Slice(s)) => s,
        _ => {
            av_log(
                None,
                AV_LOG_WARNING,
                "h265 slice header is null, missing decompose?\n",
            );
            return false;
        }
    };

    if skip >= AVDISCARD_NONINTRA && slice.header.slice_type != HEVC_SLICE_I as u8 {
        return true;
    }
    if skip >= AVDISCARD_BIDIR && slice.header.slice_type == HEVC_SLICE_B as u8 {
        return true;
    }

    if skip >= AVDISCARD_NONREF {
        match unit.r#type {
            HEVC_NAL_TRAIL_N
            | HEVC_NAL_TSA_N
            | HEVC_NAL_STSA_N
            | HEVC_NAL_RADL_N
            | HEVC_NAL_RASL_N
            | HEVC_NAL_VCL_N10
            | HEVC_NAL_VCL_N12
            | HEVC_NAL_VCL_N14 => {
                // non-ref
                return true;
            }
            _ => {}
        }
    }

    false
}

/// `cbs_h265_flush` (cbs_h265.c).
fn cbs_h265_flush(ctx: &mut CodedBitstreamContext) {
    let h265 = &mut ctx.priv_data;
    for slot in h265.vps.iter_mut() {
        *slot = None;
    }
    for slot in h265.sps.iter_mut() {
        *slot = None;
    }
    for slot in h265.pps.iter_mut() {
        *slot = None;
    }
    h265.active_vps = None;
    h265.active_sps = None;
    h265.active_pps = None;
}

/// `cbs_h265_close` (cbs_h265.c).
fn cbs_h265_close(ctx: &mut CodedBitstreamContext) {
    ff_h2645_packet_uninit(&mut ctx.priv_data.common.read_packet);
    let h265 = &mut ctx.priv_data;
    for slot in h265.vps.iter_mut() {
        *slot = None;
    }
    for slot in h265.sps.iter_mut() {
        *slot = None;
    }
    for slot in h265.pps.iter_mut() {
        *slot = None;
    }
}

/// `cbs_h265_free_sei` (cbs_h265.c) — the SEI content_free callback.
pub fn cbs_h265_free_sei(sei: &mut H265RawSEI) {
    ff_cbs_sei_free_message_list(&mut sei.message_list);
}

/// `ff_cbs_type_h265` (cbs_h265.c).
pub static FF_CBS_TYPE_H265: CodedBitstreamType = CodedBitstreamType {
    codec_id: AV_CODEC_ID_HEVC,
    priv_data_size: std::mem::size_of::<CodedBitstreamH265Context>(),
    split_fragment: cbs_h265_split_fragment,
    read_unit: cbs_h265_read_nal_unit,
    write_unit: cbs_h265_write_nal_unit,
    discarded_unit: cbs_h265_discarded_nal_unit,
    assemble_fragment: ff_cbs_h2645_assemble_fragment,
    flush: cbs_h265_flush,
    close: cbs_h265_close,
};

// ---------------------------------------------------------------------------
// cbs.c — core CodedBitstreamContext machinery (H.265-specialized).
// ---------------------------------------------------------------------------

const DISCARD_FLAG_KEEP_NON_VCL: i32 = 0x01;

/// `ff_cbs_init` (cbs.c).  C takes `(CodedBitstreamContext **, codec_id,
/// log_ctx)`; the Rust port returns the context and does not model
/// log_ctx.  Only AV_CODEC_ID_HEVC is supported.
pub fn ff_cbs_init(codec_id: i32) -> Result<CodedBitstreamContext, i32> {
    if codec_id != AV_CODEC_ID_HEVC {
        return Err(AVERROR_EINVAL);
    }
    Ok(CodedBitstreamContext {
        log_ctx: None,
        decompose_unit_types: None,
        trace_enable: false,
        trace_level: AV_LOG_TRACE,
        priv_data: CodedBitstreamH265Context::default(),
        write_buffer: Vec::new(),
        write_buffer_size: 0,
    })
}

/// `ff_cbs_flush` (cbs.c).
pub fn ff_cbs_flush(ctx: &mut CodedBitstreamContext) {
    cbs_h265_flush(ctx);
}

/// `ff_cbs_close` (cbs.c).  C takes `&mut *ctx` and frees it; the Rust
/// port clears the internal state (the caller drops the context).
pub fn ff_cbs_close(ctx: &mut CodedBitstreamContext) {
    cbs_h265_close(ctx);
}

/// `cbs_unit_uninit` (cbs.c).
fn cbs_unit_uninit(unit: &mut CodedBitstreamUnit) {
    unit.content = None;
    unit.data = Vec::new();
    unit.data_size = 0;
    unit.data_bit_padding = 0;
}

/// `ff_cbs_fragment_reset` (cbs.c).
pub fn ff_cbs_fragment_reset(frag: &mut CodedBitstreamFragment) {
    frag.units.clear();
    frag.data = Vec::new();
    frag.data_size = 0;
    frag.data_bit_padding = 0;
}

/// `ff_cbs_fragment_free` (cbs.c).
pub fn ff_cbs_fragment_free(frag: &mut CodedBitstreamFragment) {
    ff_cbs_fragment_reset(frag);
    frag.units = Vec::new();
}

/// `cbs_read_fragment_content` (cbs.c).
fn cbs_read_fragment_content(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for (i, unit) in frag.units.iter_mut().enumerate() {
        if let Some(types) = &ctx.decompose_unit_types {
            if !types.contains(&unit.r#type) {
                continue;
            }
        }

        unit.content = None;
        debug_assert!(!unit.data.is_empty()); // av_assert0(unit->data && unit->data_ref)

        // ctx->codec->read_unit: fixed to cbs_h265_read_nal_unit.
        let err = cbs_h265_read_nal_unit(ctx, unit);
        match err {
            Err(AVERROR_ENOSYS) => {
                av_log_verbose!(
                    "Decomposition unimplemented for unit {} (type {}).\n",
                    i,
                    unit.r#type
                );
            }
            Err(AVERROR_EAGAIN) => {
                av_log_verbose!(
                    "Skipping decomposition of unit {} (type {}).\n",
                    i,
                    unit.r#type
                );
                unit.content = None;
            }
            Err(e) => {
                av_log_error!(
                    "Failed to read unit {} (type {}): {}.\n",
                    i,
                    unit.r#type,
                    e
                );
                return Err(e);
            }
            Ok(()) => {}
        }
    }

    Ok(())
}

/// `cbs_fill_fragment_data` (cbs.c).
fn cbs_fill_fragment_data(
    frag: &mut CodedBitstreamFragment,
    data: &[u8],
    size: usize,
) -> Result<(), i32> {
    debug_assert!(frag.data.is_empty()); // av_assert0(!frag->data && !frag->data_ref)

    let mut buf = vec![0u8; size + AV_INPUT_BUFFER_PADDING_SIZE];
    buf[..size].copy_from_slice(&data[..size]);
    frag.data = buf;
    frag.data_size = size;
    Ok(())
}

/// `cbs_read_data` (cbs.c).  The C `const AVBufferRef *buf` sharing
/// parameter is not modelled: the fragment always owns a copy.
fn cbs_read_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    data: &[u8],
    size: usize,
    header: bool,
) -> Result<(), i32> {
    cbs_fill_fragment_data(frag, data, size)?;
    cbs_h265_split_fragment(ctx, frag, header)?;
    cbs_read_fragment_content(ctx, frag)
}

/// `ff_cbs_read_extradata` (cbs.c).
pub fn ff_cbs_read_extradata(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    extradata: &[u8],
) -> Result<(), i32> {
    cbs_read_data(ctx, frag, extradata, extradata.len(), true)
}

/// `ff_cbs_read_packet` (cbs.c).
pub fn ff_cbs_read_packet(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    data: &[u8],
) -> Result<(), i32> {
    cbs_read_data(ctx, frag, data, data.len(), false)
}

/// `ff_cbs_read` (cbs.c).
pub fn ff_cbs_read(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    data: &[u8],
) -> Result<(), i32> {
    cbs_read_data(ctx, frag, data, data.len(), false)
}

/// `cbs_write_unit_data` (cbs.c).  The C fixed 1 MB write buffer +
/// ENOSPC retry is replaced by the growable PutBitContext.
fn cbs_write_unit_data(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    if ctx.write_buffer_size == 0 {
        // Initial write buffer size is 1MB.
        ctx.write_buffer_size = 1024 * 1024;
    }
    let mut pbc = PutBitContext::with_capacity(ctx.write_buffer_size);

    cbs_h265_write_nal_unit(ctx, unit, &mut pbc)?;

    if pbc.put_bits_count() % 8 != 0 {
        unit.data_bit_padding = (8 - pbc.put_bits_count() % 8) as usize;
    } else {
        unit.data_bit_padding = 0;
    }

    pbc.flush_put_bits();
    let bytes = pbc.output().to_vec();
    unit.set_data(bytes);

    Ok(())
}

/// `ff_cbs_write_fragment_data` (cbs.c).
pub fn ff_cbs_write_fragment_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for unit in &mut frag.units {
        if unit.content.is_none() {
            continue;
        }

        unit.data = Vec::new();
        unit.data_size = 0;

        cbs_write_unit_data(ctx, unit)?;
    }

    frag.data = Vec::new();
    frag.data_size = 0;

    ff_cbs_h2645_assemble_fragment(ctx, frag)?;

    Ok(())
}

/// `ff_cbs_write_extradata` (cbs.c).  C takes `AVCodecParameters *par` and
/// replaces par->extradata; the Rust port takes the extradata `Vec`
/// directly (AVCodecParameters::extradata is a `Vec<u8>`).
pub fn ff_cbs_write_extradata(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    extradata: &mut Vec<u8>,
) -> Result<(), i32> {
    ff_cbs_write_fragment_data(ctx, frag)?;

    extradata.clear();
    if frag.data_size == 0 {
        return Ok(());
    }

    extradata.extend_from_slice(&frag.data[..frag.data_size]);
    Ok(())
}

/// `ff_cbs_write_packet` (cbs.c).  C fills an `AVPacket`; the Rust port
/// returns the assembled bytes (the caller builds the packet).
pub fn ff_cbs_write_packet(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<Vec<u8>, i32> {
    ff_cbs_write_fragment_data(ctx, frag)?;
    Ok(frag.data[..frag.data_size].to_vec())
}

/// `cbs_insert_unit` (cbs.c).
fn cbs_insert_unit(
    frag: &mut CodedBitstreamFragment,
    position: usize,
) -> Result<(), i32> {
    debug_assert!(position <= frag.units.len());
    frag.units.insert(position, CodedBitstreamUnit::default());
    Ok(())
}

/// `ff_cbs_insert_unit_content` (cbs.c).  C takes `void *content` /
/// `void *content_ref`; the Rust port takes the content enum (the Arc is
/// inside it).
pub fn ff_cbs_insert_unit_content(
    frag: &mut CodedBitstreamFragment,
    position: i32,
    type_: u32,
    content: Option<H265Content>,
) -> Result<(), i32> {
    let position = if position == -1 {
        frag.units.len()
    } else {
        position as usize
    };
    debug_assert!(position <= frag.units.len());

    cbs_insert_unit(frag, position)?;

    let unit = &mut frag.units[position];
    unit.r#type = type_;
    unit.content = content;

    Ok(())
}

/// `ff_cbs_append_unit_data` (cbs.c).  C takes `uint8_t *data` +
/// `AVBufferRef *data_buf`; the Rust port takes an owned `Vec<u8>`.
pub fn ff_cbs_append_unit_data(
    frag: &mut CodedBitstreamFragment,
    type_: u32,
    data: Vec<u8>,
) -> Result<(), i32> {
    let data_size = data.len();
    frag.units.push(CodedBitstreamUnit {
        r#type: type_,
        data,
        data_size,
        data_bit_padding: 0,
        content: None,
    });
    Ok(())
}

/// `ff_cbs_delete_unit` (cbs.c).
pub fn ff_cbs_delete_unit(frag: &mut CodedBitstreamFragment, position: usize) {
    debug_assert!(position < frag.units.len());
    frag.units.remove(position);
}

/// `cbs_find_unit_type_desc` (cbs.c).
fn cbs_find_unit_type_desc(type_: u32) -> Option<&'static CodedBitstreamUnitTypeDescriptor> {
    for desc in FF_CBS_H265_UNIT_TYPES.iter() {
        if desc.nb_unit_types == 0 {
            break;
        }
        if desc.nb_unit_types == CBS_UNIT_TYPE_RANGE {
            if type_ >= desc.range_start && type_ <= desc.range_end {
                return Some(desc);
            }
        } else {
            for j in 0..desc.nb_unit_types as usize {
                if desc.unit_type_list[j] == type_ {
                    return Some(desc);
                }
            }
        }
    }
    None
}

/// `ff_cbs_alloc_unit_content` (cbs.c).
pub fn ff_cbs_alloc_unit_content(
    _ctx: &CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    debug_assert!(unit.content.is_none());

    match H265Content::for_type(unit.r#type) {
        Some(content) => {
            unit.content = Some(content);
            Ok(())
        }
        None => Err(AVERROR_ENOSYS),
    }
}

/// `ff_cbs_make_unit_refcounted` (cbs.c).  Content is always refcounted
/// (Arc), so this is a no-op.
pub fn ff_cbs_make_unit_refcounted(
    _ctx: &CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    debug_assert!(unit.content.is_some());
    Ok(())
}

/// `ff_cbs_make_unit_writable` (cbs.c).  If the content Arc is shared,
/// deep-clone it (C copies the struct and re-refs the internal buffers;
/// the Rust Clone deep-copies them, which is strictly stronger).
pub fn ff_cbs_make_unit_writable(
    _ctx: &CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    debug_assert!(unit.content.is_some());
    let content = unit.content.as_mut().unwrap();
    let needs_clone = match content {
        H265Content::Vps(a) => Arc::get_mut(a).is_none(),
        H265Content::Sps(a) => Arc::get_mut(a).is_none(),
        H265Content::Pps(a) => Arc::get_mut(a).is_none(),
        H265Content::Slice(a) => Arc::get_mut(a).is_none(),
        H265Content::Aud(a) => Arc::get_mut(a).is_none(),
        H265Content::Filler(a) => Arc::get_mut(a).is_none(),
        H265Content::Sei(a) => Arc::get_mut(a).is_none(),
    };
    if needs_clone {
        let new = match content {
            H265Content::Vps(a) => H265Content::Vps(Arc::new((**a).clone())),
            H265Content::Sps(a) => H265Content::Sps(Arc::new((**a).clone())),
            H265Content::Pps(a) => H265Content::Pps(Arc::new((**a).clone())),
            H265Content::Slice(a) => H265Content::Slice(Arc::new((**a).clone())),
            H265Content::Aud(a) => H265Content::Aud(Arc::new((**a).clone())),
            H265Content::Filler(a) => H265Content::Filler(Arc::new((**a).clone())),
            H265Content::Sei(a) => H265Content::Sei(Arc::new((**a).clone())),
        };
        *content = new;
    }
    Ok(())
}

/// `ff_cbs_discard_units` (cbs.c).
pub fn ff_cbs_discard_units(
    ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    skip: i32,
    flags: i32,
) {
    for i in (0..frag.units.len()).rev() {
        if cbs_h265_discarded_nal_unit(ctx, &frag.units[i], skip) {
            // discard all units
            if flags & DISCARD_FLAG_KEEP_NON_VCL == 0 {
                ff_cbs_fragment_free(frag);
                return;
            }
            ff_cbs_delete_unit(frag, i);
        }
    }
}

// ---------------------------------------------------------------------------
// Manual Default impls (arrays larger than 32 elements have no derive).
// Generated by gen_default.py; field order matches the struct definitions.
// ---------------------------------------------------------------------------

impl Default for H265RawVPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            vps_video_parameter_set_id: Default::default(),
            vps_base_layer_internal_flag: Default::default(),
            vps_base_layer_available_flag: Default::default(),
            vps_max_layers_minus1: Default::default(),
            vps_max_sub_layers_minus1: Default::default(),
            vps_temporal_id_nesting_flag: Default::default(),
            profile_tier_level: Default::default(),
            vps_sub_layer_ordering_info_present_flag: Default::default(),
            vps_max_dec_pic_buffering_minus1: Default::default(),
            vps_max_num_reorder_pics: Default::default(),
            vps_max_latency_increase_plus1: Default::default(),
            vps_max_layer_id: Default::default(),
            vps_num_layer_sets_minus1: Default::default(),
            layer_id_included_flag: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            vps_timing_info_present_flag: Default::default(),
            vps_num_units_in_tick: Default::default(),
            vps_time_scale: Default::default(),
            vps_poc_proportional_to_timing_flag: Default::default(),
            vps_num_ticks_poc_diff_one_minus1: Default::default(),
            vps_num_hrd_parameters: Default::default(),
            hrd_layer_set_idx: std::array::from_fn(|_| Default::default()),
            cprms_present_flag: std::array::from_fn(|_| Default::default()),
            hrd_parameters: Default::default(),
            vps_extension_flag: Default::default(),
            extension_data: Default::default(),
        }
    }
}

impl Default for H265RawScalingList {
    fn default() -> Self {
        Self {
            scaling_list_pred_mode_flag: Default::default(),
            scaling_list_pred_matrix_id_delta: Default::default(),
            scaling_list_dc_coef_minus8: Default::default(),
            scaling_list_delta_coeff: std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| Default::default()))),
        }
    }
}

impl Default for H265RawSPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            sps_video_parameter_set_id: Default::default(),
            sps_max_sub_layers_minus1: Default::default(),
            sps_ext_or_max_sub_layers_minus1: Default::default(),
            sps_temporal_id_nesting_flag: Default::default(),
            profile_tier_level: Default::default(),
            sps_seq_parameter_set_id: Default::default(),
            update_rep_format_flag: Default::default(),
            sps_rep_format_idx: Default::default(),
            chroma_format_idc: Default::default(),
            separate_colour_plane_flag: Default::default(),
            pic_width_in_luma_samples: Default::default(),
            pic_height_in_luma_samples: Default::default(),
            conformance_window_flag: Default::default(),
            conf_win_left_offset: Default::default(),
            conf_win_right_offset: Default::default(),
            conf_win_top_offset: Default::default(),
            conf_win_bottom_offset: Default::default(),
            bit_depth_luma_minus8: Default::default(),
            bit_depth_chroma_minus8: Default::default(),
            log2_max_pic_order_cnt_lsb_minus4: Default::default(),
            sps_sub_layer_ordering_info_present_flag: Default::default(),
            sps_max_dec_pic_buffering_minus1: Default::default(),
            sps_max_num_reorder_pics: Default::default(),
            sps_max_latency_increase_plus1: Default::default(),
            log2_min_luma_coding_block_size_minus3: Default::default(),
            log2_diff_max_min_luma_coding_block_size: Default::default(),
            log2_min_luma_transform_block_size_minus2: Default::default(),
            log2_diff_max_min_luma_transform_block_size: Default::default(),
            max_transform_hierarchy_depth_inter: Default::default(),
            max_transform_hierarchy_depth_intra: Default::default(),
            scaling_list_enabled_flag: Default::default(),
            sps_infer_scaling_list_flag: Default::default(),
            sps_scaling_list_ref_layer_id: Default::default(),
            sps_scaling_list_data_present_flag: Default::default(),
            scaling_list: Default::default(),
            amp_enabled_flag: Default::default(),
            sample_adaptive_offset_enabled_flag: Default::default(),
            pcm_enabled_flag: Default::default(),
            pcm_sample_bit_depth_luma_minus1: Default::default(),
            pcm_sample_bit_depth_chroma_minus1: Default::default(),
            log2_min_pcm_luma_coding_block_size_minus3: Default::default(),
            log2_diff_max_min_pcm_luma_coding_block_size: Default::default(),
            pcm_loop_filter_disabled_flag: Default::default(),
            num_short_term_ref_pic_sets: Default::default(),
            st_ref_pic_set: std::array::from_fn(|_| Default::default()),
            long_term_ref_pics_present_flag: Default::default(),
            num_long_term_ref_pics_sps: Default::default(),
            lt_ref_pic_poc_lsb_sps: Default::default(),
            used_by_curr_pic_lt_sps_flag: Default::default(),
            sps_temporal_mvp_enabled_flag: Default::default(),
            strong_intra_smoothing_enabled_flag: Default::default(),
            vui_parameters_present_flag: Default::default(),
            vui: Default::default(),
            sps_extension_present_flag: Default::default(),
            sps_range_extension_flag: Default::default(),
            sps_multilayer_extension_flag: Default::default(),
            sps_3d_extension_flag: Default::default(),
            sps_scc_extension_flag: Default::default(),
            sps_extension_4bits: Default::default(),
            extension_data: Default::default(),
            transform_skip_rotation_enabled_flag: Default::default(),
            transform_skip_context_enabled_flag: Default::default(),
            implicit_rdpcm_enabled_flag: Default::default(),
            explicit_rdpcm_enabled_flag: Default::default(),
            extended_precision_processing_flag: Default::default(),
            intra_smoothing_disabled_flag: Default::default(),
            high_precision_offsets_enabled_flag: Default::default(),
            persistent_rice_adaptation_enabled_flag: Default::default(),
            cabac_bypass_alignment_enabled_flag: Default::default(),
            sps_curr_pic_ref_enabled_flag: Default::default(),
            palette_mode_enabled_flag: Default::default(),
            palette_max_size: Default::default(),
            delta_palette_max_predictor_size: Default::default(),
            sps_palette_predictor_initializer_present_flag: Default::default(),
            sps_num_palette_predictor_initializer_minus1: Default::default(),
            sps_palette_predictor_initializers: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            motion_vector_resolution_control_idc: Default::default(),
            intra_boundary_filtering_disable_flag: Default::default(),
            inter_view_mv_vert_constraint_flag: Default::default(),
        }
    }
}

impl Default for H265RawPPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            pps_pic_parameter_set_id: Default::default(),
            pps_seq_parameter_set_id: Default::default(),
            dependent_slice_segments_enabled_flag: Default::default(),
            output_flag_present_flag: Default::default(),
            num_extra_slice_header_bits: Default::default(),
            sign_data_hiding_enabled_flag: Default::default(),
            cabac_init_present_flag: Default::default(),
            num_ref_idx_l0_default_active_minus1: Default::default(),
            num_ref_idx_l1_default_active_minus1: Default::default(),
            init_qp_minus26: Default::default(),
            constrained_intra_pred_flag: Default::default(),
            transform_skip_enabled_flag: Default::default(),
            cu_qp_delta_enabled_flag: Default::default(),
            diff_cu_qp_delta_depth: Default::default(),
            pps_cb_qp_offset: Default::default(),
            pps_cr_qp_offset: Default::default(),
            pps_slice_chroma_qp_offsets_present_flag: Default::default(),
            weighted_pred_flag: Default::default(),
            weighted_bipred_flag: Default::default(),
            transquant_bypass_enabled_flag: Default::default(),
            tiles_enabled_flag: Default::default(),
            entropy_coding_sync_enabled_flag: Default::default(),
            num_tile_columns_minus1: Default::default(),
            num_tile_rows_minus1: Default::default(),
            uniform_spacing_flag: Default::default(),
            column_width_minus1: Default::default(),
            row_height_minus1: Default::default(),
            loop_filter_across_tiles_enabled_flag: Default::default(),
            pps_loop_filter_across_slices_enabled_flag: Default::default(),
            deblocking_filter_control_present_flag: Default::default(),
            deblocking_filter_override_enabled_flag: Default::default(),
            pps_deblocking_filter_disabled_flag: Default::default(),
            pps_beta_offset_div2: Default::default(),
            pps_tc_offset_div2: Default::default(),
            pps_scaling_list_data_present_flag: Default::default(),
            scaling_list: Default::default(),
            lists_modification_present_flag: Default::default(),
            log2_parallel_merge_level_minus2: Default::default(),
            slice_segment_header_extension_present_flag: Default::default(),
            pps_extension_present_flag: Default::default(),
            pps_range_extension_flag: Default::default(),
            pps_multilayer_extension_flag: Default::default(),
            pps_3d_extension_flag: Default::default(),
            pps_scc_extension_flag: Default::default(),
            pps_extension_4bits: Default::default(),
            extension_data: Default::default(),
            log2_max_transform_skip_block_size_minus2: Default::default(),
            cross_component_prediction_enabled_flag: Default::default(),
            chroma_qp_offset_list_enabled_flag: Default::default(),
            diff_cu_chroma_qp_offset_depth: Default::default(),
            chroma_qp_offset_list_len_minus1: Default::default(),
            cb_qp_offset_list: Default::default(),
            cr_qp_offset_list: Default::default(),
            log2_sao_offset_scale_luma: Default::default(),
            log2_sao_offset_scale_chroma: Default::default(),
            pps_curr_pic_ref_enabled_flag: Default::default(),
            residual_adaptive_colour_transform_enabled_flag: Default::default(),
            pps_slice_act_qp_offsets_present_flag: Default::default(),
            pps_act_y_qp_offset_plus5: Default::default(),
            pps_act_cb_qp_offset_plus5: Default::default(),
            pps_act_cr_qp_offset_plus3: Default::default(),
            pps_palette_predictor_initializer_present_flag: Default::default(),
            pps_num_palette_predictor_initializer: Default::default(),
            monochrome_palette_flag: Default::default(),
            luma_bit_depth_entry_minus8: Default::default(),
            chroma_bit_depth_entry_minus8: Default::default(),
            pps_palette_predictor_initializers: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            poc_reset_info_present_flag: Default::default(),
            pps_infer_scaling_list_flag: Default::default(),
            pps_scaling_list_ref_layer_id: Default::default(),
            num_ref_loc_offsets: Default::default(),
            ref_loc_offset_layer_id: std::array::from_fn(|_| Default::default()),
            scaled_ref_layer_offset_present_flag: std::array::from_fn(|_| Default::default()),
            scaled_ref_layer_left_offset: std::array::from_fn(|_| Default::default()),
            scaled_ref_layer_top_offset: std::array::from_fn(|_| Default::default()),
            scaled_ref_layer_right_offset: std::array::from_fn(|_| Default::default()),
            scaled_ref_layer_bottom_offset: std::array::from_fn(|_| Default::default()),
            ref_region_offset_present_flag: std::array::from_fn(|_| Default::default()),
            ref_region_left_offset: std::array::from_fn(|_| Default::default()),
            ref_region_top_offset: std::array::from_fn(|_| Default::default()),
            ref_region_right_offset: std::array::from_fn(|_| Default::default()),
            ref_region_bottom_offset: std::array::from_fn(|_| Default::default()),
            resample_phase_set_present_flag: std::array::from_fn(|_| Default::default()),
            phase_hor_luma: std::array::from_fn(|_| Default::default()),
            phase_ver_luma: std::array::from_fn(|_| Default::default()),
            phase_hor_chroma_plus8: std::array::from_fn(|_| Default::default()),
            phase_ver_chroma_plus8: std::array::from_fn(|_| Default::default()),
            colour_mapping_enabled_flag: Default::default(),
            num_cm_ref_layers_minus1: Default::default(),
            cm_ref_layer_id: std::array::from_fn(|_| Default::default()),
            cm_octant_depth: Default::default(),
            cm_y_part_num_log2: Default::default(),
            luma_bit_depth_cm_input_minus8: Default::default(),
            chroma_bit_depth_cm_input_minus8: Default::default(),
            luma_bit_depth_cm_output_minus8: Default::default(),
            chroma_bit_depth_cm_output_minus8: Default::default(),
            cm_res_quant_bits: Default::default(),
            cm_delta_flc_bits_minus1: Default::default(),
            cm_adapt_threshold_u_delta: Default::default(),
            cm_adapt_threshold_v_delta: Default::default(),
            split_octant_flag: Default::default(),
            coded_res_flag: Default::default(),
            res_coeff_q: Default::default(),
            res_coeff_s: Default::default(),
            res_coeff_r: Default::default(),
        }
    }
}

impl Default for H265RawSliceHeader {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            first_slice_segment_in_pic_flag: Default::default(),
            no_output_of_prior_pics_flag: Default::default(),
            slice_pic_parameter_set_id: Default::default(),
            dependent_slice_segment_flag: Default::default(),
            slice_segment_address: Default::default(),
            slice_reserved_flag: Default::default(),
            slice_type: Default::default(),
            pic_output_flag: Default::default(),
            colour_plane_id: Default::default(),
            slice_pic_order_cnt_lsb: Default::default(),
            short_term_ref_pic_set_sps_flag: Default::default(),
            short_term_ref_pic_set: Default::default(),
            short_term_ref_pic_set_idx: Default::default(),
            num_long_term_sps: Default::default(),
            num_long_term_pics: Default::default(),
            lt_idx_sps: Default::default(),
            poc_lsb_lt: Default::default(),
            used_by_curr_pic_lt_flag: Default::default(),
            delta_poc_msb_present_flag: Default::default(),
            delta_poc_msb_cycle_lt: Default::default(),
            slice_temporal_mvp_enabled_flag: Default::default(),
            slice_sao_luma_flag: Default::default(),
            slice_sao_chroma_flag: Default::default(),
            num_ref_idx_active_override_flag: Default::default(),
            num_ref_idx_l0_active_minus1: Default::default(),
            num_ref_idx_l1_active_minus1: Default::default(),
            ref_pic_list_modification_flag_l0: Default::default(),
            list_entry_l0: Default::default(),
            ref_pic_list_modification_flag_l1: Default::default(),
            list_entry_l1: Default::default(),
            mvd_l1_zero_flag: Default::default(),
            cabac_init_flag: Default::default(),
            collocated_from_l0_flag: Default::default(),
            collocated_ref_idx: Default::default(),
            luma_log2_weight_denom: Default::default(),
            delta_chroma_log2_weight_denom: Default::default(),
            luma_weight_l0_flag: Default::default(),
            chroma_weight_l0_flag: Default::default(),
            delta_luma_weight_l0: Default::default(),
            luma_offset_l0: Default::default(),
            delta_chroma_weight_l0: Default::default(),
            chroma_offset_l0: Default::default(),
            luma_weight_l1_flag: Default::default(),
            chroma_weight_l1_flag: Default::default(),
            delta_luma_weight_l1: Default::default(),
            luma_offset_l1: Default::default(),
            delta_chroma_weight_l1: Default::default(),
            chroma_offset_l1: Default::default(),
            five_minus_max_num_merge_cand: Default::default(),
            use_integer_mv_flag: Default::default(),
            slice_qp_delta: Default::default(),
            slice_cb_qp_offset: Default::default(),
            slice_cr_qp_offset: Default::default(),
            slice_act_y_qp_offset: Default::default(),
            slice_act_cb_qp_offset: Default::default(),
            slice_act_cr_qp_offset: Default::default(),
            cu_chroma_qp_offset_enabled_flag: Default::default(),
            deblocking_filter_override_flag: Default::default(),
            slice_deblocking_filter_disabled_flag: Default::default(),
            slice_beta_offset_div2: Default::default(),
            slice_tc_offset_div2: Default::default(),
            slice_loop_filter_across_slices_enabled_flag: Default::default(),
            num_entry_point_offsets: Default::default(),
            offset_len_minus1: Default::default(),
            entry_point_offset_minus1: std::array::from_fn(|_| Default::default()),
            slice_segment_header_extension_length: Default::default(),
            slice_segment_header_extension_data_byte: std::array::from_fn(|_| Default::default()),
        }
    }
}

impl Default for H265RawSEIPicTiming {
    fn default() -> Self {
        Self {
            pic_struct: Default::default(),
            source_scan_type: Default::default(),
            duplicate_flag: Default::default(),
            au_cpb_removal_delay_minus1: Default::default(),
            pic_dpb_output_delay: Default::default(),
            pic_dpb_output_du_delay: Default::default(),
            num_decoding_units_minus1: Default::default(),
            du_common_cpb_removal_delay_flag: Default::default(),
            du_common_cpb_removal_delay_increment_minus1: Default::default(),
            num_nalus_in_du_minus1: std::array::from_fn(|_| Default::default()),
            du_cpb_removal_delay_increment_minus1: std::array::from_fn(|_| Default::default()),
        }
    }
}

impl Default for H265RawFilmGrainCharacteristics {
    fn default() -> Self {
        Self {
            film_grain_characteristics_cancel_flag: Default::default(),
            film_grain_model_id: Default::default(),
            separate_colour_description_present_flag: Default::default(),
            film_grain_bit_depth_luma_minus8: Default::default(),
            film_grain_bit_depth_chroma_minus8: Default::default(),
            film_grain_full_range_flag: Default::default(),
            film_grain_colour_primaries: Default::default(),
            film_grain_transfer_characteristics: Default::default(),
            film_grain_matrix_coeffs: Default::default(),
            blending_mode_id: Default::default(),
            log2_scale_factor: Default::default(),
            comp_model_present_flag: Default::default(),
            num_intensity_intervals_minus1: Default::default(),
            num_model_values_minus1: Default::default(),
            intensity_interval_lower_bound: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            intensity_interval_upper_bound: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            comp_model_value: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            film_grain_characteristics_persistence_flag: Default::default(),
        }
    }
}

impl Default for H265RawSEIActiveParameterSets {
    fn default() -> Self {
        Self {
            active_video_parameter_set_id: Default::default(),
            self_contained_cvs_flag: Default::default(),
            no_parameter_set_update_flag: Default::default(),
            num_sps_ids_minus1: Default::default(),
            active_seq_parameter_set_id: Default::default(),
            layer_sps_idx: std::array::from_fn(|_| Default::default()),
        }
    }
}

impl Default for CodedBitstreamH265Context {
    fn default() -> Self {
        Self {
            common: Default::default(),
            vps: Default::default(),
            sps: Default::default(),
            pps: std::array::from_fn(|_| Default::default()),
            active_vps: Default::default(),
            active_sps: Default::default(),
            active_pps: Default::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests for the bit-exact helpers (the oracle tests live in
// tests/oracle_video_cbs_h265.rs).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_masks() {
        assert_eq!(max_uint_bits(1), 1);
        assert_eq!(max_uint_bits(8), 0xff);
        assert_eq!(max_uint_bits(32), u32::MAX);
        assert_eq!(max_int_bits(1), 0);
        assert_eq!(max_int_bits(8), 127);
        assert_eq!(max_int_bits(32), i32::MAX);
        assert_eq!(min_int_bits(1), -1);
        assert_eq!(min_int_bits(8), -128);
        assert_eq!(min_int_bits(32), i32::MIN);
    }

    #[test]
    fn pic_size_in_ctbs() {
        let mut sps = H265RawSPS::default();
        sps.pic_width_in_luma_samples = 64;
        sps.pic_height_in_luma_samples = 48;
        sps.log2_min_luma_coding_block_size_minus3 = 0;
        sps.log2_diff_max_min_luma_coding_block_size = 2; // CtbLog2SizeY = 5
        let mut w = 0;
        let mut h = 0;
        cbs_h265_pic_size_in_ctbs(&sps, &mut w, &mut h);
        assert_eq!((w, h), (2, 2));
        // Non-CTB-multiple: 66x50 with 32x32 CTBs -> 3x2.
        sps.pic_width_in_luma_samples = 66;
        sps.pic_height_in_luma_samples = 50;
        cbs_h265_pic_size_in_ctbs(&sps, &mut w, &mut h);
        assert_eq!((w, h), (3, 2));
    }

    #[test]
    fn more_rbsp_data() {
        let buf = [0u8; 1];
        let gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(ff_cbs_h2645_read_more_rbsp_data(&gb), 0);
        let buf = [0x80u8];
        let gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(ff_cbs_h2645_read_more_rbsp_data(&gb), 0);
        let buf = [0xffu8];
        let gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(ff_cbs_h2645_read_more_rbsp_data(&gb), 1);
        let buf = [0u8; 4];
        let gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(ff_cbs_h2645_read_more_rbsp_data(&gb), 1);
    }

    #[test]
    fn payload_extension_present() {
        let buf = [0x80u8];
        let gb = GetBitContext::init_get_bits(&buf);
        assert!(ff_cbs_h2645_payload_extension_present(&gb, 1, 0));
        let buf = [0x80u8];
        let gb = GetBitContext::init_get_bits(&buf);
        assert!(!ff_cbs_h2645_payload_extension_present(&gb, 1, 7));
        let buf = [0x60u8];
        let gb = GetBitContext::init_get_bits(&buf);
        assert!(ff_cbs_h2645_payload_extension_present(&gb, 1, 1));
    }

    #[test]
    fn golomb_roundtrip() {
        let mut ctx = CodedBitstreamContext::default();
        for v in 0..300u32 {
            let mut pb = PutBitContext::new();
            ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", v, 0, u32::MAX as i64).unwrap();
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            assert_eq!(
                ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", 0, u32::MAX as i64).unwrap(),
                v
            );
        }
        for v in -100..=100i32 {
            let mut pb = PutBitContext::new();
            ff_cbs_write_se_golomb(&ctx, &mut pb, "v", v, i32::MIN, i32::MAX).unwrap();
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            assert_eq!(
                ff_cbs_read_se_golomb(&ctx, &mut gb, "v", i32::MIN, i32::MAX).unwrap(),
                v
            );
        }
    }

    #[test]
    fn golomb_known_patterns() {
        let mut ctx = CodedBitstreamContext::default();
        // ue: "1"->0, "010"->1, "011"->2, "00100"->3
        let cases: &[(u8, u32)] = &[
            (0b1000_0000, 0),
            (0b0100_0000, 1),
            (0b0110_0000, 2),
            (0b0010_0000, 3),
        ];
        for &(byte, want) in cases {
            let buf = [byte];
            let mut gb = GetBitContext::init_get_bits(&buf);
            assert_eq!(
                ff_cbs_read_ue_golomb(&ctx, &mut gb, "t", 0, u32::MAX as i64).unwrap(),
                want
            );
        }
        // se: "1"->0, "010"->1, "011"->-1
        let se_cases: &[(u8, i32)] = &[(0b1000_0000, 0), (0b0100_0000, 1), (0b0110_0000, -1)];
        for &(byte, want) in se_cases {
            let buf = [byte];
            let mut gb = GetBitContext::init_get_bits(&buf);
            assert_eq!(
                ff_cbs_read_se_golomb(&ctx, &mut gb, "t", i32::MIN, i32::MAX).unwrap(),
                want
            );
        }
    }

    #[test]
    fn read_unsigned_range_and_eof() {
        let mut ctx = CodedBitstreamContext::default();
        let buf = [0xABu8];
        let mut gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(cbs_read_unsigned(&ctx, &mut gb, 4, "lo", 0, 0xf).unwrap(), 0xa);
        assert_eq!(cbs_read_unsigned(&ctx, &mut gb, 4, "hi", 0, 0xf).unwrap(), 0xb);
        // Out of range.
        let mut gb = GetBitContext::init_get_bits(&buf);
        assert_eq!(
            cbs_read_unsigned(&ctx, &mut gb, 4, "r", 0, 0x9).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Bitstream ended.
        let mut gb = GetBitContext::init_get_bits(&[0u8]);
        gb.skip_bits_long(8);
        assert_eq!(
            cbs_read_unsigned(&ctx, &mut gb, 8, "e", 0, 0xff).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn write_signed_zero_extend() {
        let mut ctx = CodedBitstreamContext::default();
        // -1 in 8 bits = 0xff; read back as signed 8 = -1.
        let mut pb = PutBitContext::new();
        cbs_write_signed(&ctx, &mut pb, 8, "s", -1, -128, 127).unwrap();
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xff]);
        let mut gb = GetBitContext::init_get_bits(pb.output());
        assert_eq!(cbs_read_signed(&ctx, &mut gb, 8, "s", -128, 127).unwrap(), -1);
    }

    #[test]
    fn extract_rbsp_emulation_prevention() {
        // 00 00 03 00 -> 00 00 00 (escape removed); 00 00 01 is a start code.
        let mut rbsp = H2645Rbsp::default();
        let mut nal = H2645Nal::default();
        // NAL data with an emulation-prevention byte, then a start code.
        let src = [0x40u8, 0x01, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x42, 0x01];
        let consumed = ff_h2645_extract_rbsp(&src, src.len() as i32, &mut rbsp, &mut nal, true).unwrap();
        assert_eq!(consumed, 6); // up to the start code
        assert_eq!(nal.data, vec![0x40, 0x01, 0x00, 0x00, 0x00]);
        assert_eq!(nal.skipped_bytes, 1);
        assert_eq!(nal.skipped_bytes_pos, vec![3]);
    }

    #[test]
    fn extract_rbsp_no_escape_fast_path() {
        let mut rbsp = H2645Rbsp::default();
        let mut nal = H2645Nal::default();
        let src = [0x40u8, 0x01, 0x0c, 0x01];
        let consumed = ff_h2645_extract_rbsp(&src, src.len() as i32, &mut rbsp, &mut nal, true).unwrap();
        assert_eq!(consumed, 4);
        assert_eq!(nal.data, src.to_vec());
        assert_eq!(nal.raw_data, src.to_vec());
    }

    #[test]
    fn assemble_fragment_emulation_prevention() {
        let mut ctx = CodedBitstreamContext::default();
        let mut frag = CodedBitstreamFragment::default();
        // A unit whose data starts 00 00 00 -> needs an emulation prevention
        // byte after the start code.
        ff_cbs_append_unit_data(&mut frag, 1, vec![0x00, 0x00, 0x00, 0x01, 0x42]).unwrap();
        ff_cbs_h2645_assemble_fragment(&mut ctx, &mut frag).unwrap();
        // start code 00 00 01, then 00 00 03 00 00 01 42 (EP inserted).
        assert_eq!(
            frag.data,
            vec![0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x01, 0x42]
        );
    }
}