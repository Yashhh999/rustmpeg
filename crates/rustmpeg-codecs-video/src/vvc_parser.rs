//! H.266 / VVC parser — clean-room 1:1 Rust port of FFmpeg release/9.1
//! `libavcodec/vvc_parser.c` and everything it pulls in:
//!
//! * `cbs_h266.c` + `cbs_h266_syntax_template.c` + `cbs_h266.h` — the VVC
//!   Coded Bitstream layer: NAL splitting, VPS/SPS/PPS/PH/slice-header
//!   decomposition and the parameter-set bookkeeping.  Only the READ
//!   direction is ported: the parser never writes bitstreams, so the write
//!   half of the C syntax template is out of scope.
//! * `cbs_h2645.c` / `h2645_parse.c` — the shared H.264/H.265/VVC NAL
//!   splitting, RBSP unescaping, Exp-Golomb helpers and fragment assembly
//!   (read-side subset, mirroring `rustmpeg-format-core::h2645_parse`).
//! * `cbs.c` / `cbs.h` / `cbs_internal.h` — the core CodedBitstreamContext
//!   machinery (fragment read, unit content management), H.266-specialized.
//! * `vvc.h` — NAL unit types, slice types, table bounds.
//! * `parser.h` / `parser_internal.h` — `ParseContext` / `ff_combine_frame`
//!   come from `rustmpeg_codec_core::parser` (already ported).
//!
//! The C files `cbs_h266.c` decompose (via `decompose_unit_types[]`) only
//! VPS/SPS/PPS/PH/AUD and the eight VCL slice types; DCI/OPI/APS/SEI units
//! are split but never decomposed, so their syntax readers are not ported
//! (they are inert in the fragment).
//!
//! # Ownership model (differences forced by safe Rust)
//!
//! * C `void *content` / `AVRefStruct *content_ref` become
//!   [`H266Content`], an enum of `Arc<H266Raw*>`.  A unit's content and the
//!   context's parameter-set slots (`vps[]`/`sps[]`/`pps[]`/`ph`) share the
//!   same `Arc` where C shares the RefStruct; `Arc::ptr_eq` replaces the C
//!   pointer comparisons in `cbs_h266_replace_*`.
//! * C pointers into the input buffer (`unit->data`, `slice->data`,
//!   `nal->data`, extension-data buffers) become owned `Vec<u8>` copies.
//!   The bytes are identical; only sharing is lost.
//! * The C `H266Raw*` arrays are `Vec<T>` pre-allocated to the C bound
//!   (`VVC_MAX_*`) so direct indexing matches C (C memsets the whole struct
//!   to zero first).  `H266RawVPS.vps_profile_tier_level` is a `Vec` that is
//!   grown to `vps_num_ptls_minus1 + 1` exactly where C allocates it.
//! * `cbs_h266_replace_sps` compares the new SPS against the stored one with
//!   Rust `PartialEq` (C uses `memcmp`, which also compares the
//!   `extension_data.data` *pointer*; the content comparison is identical
//!   whenever no SPS extension data is present, and is the only safe-Rust
//!   reading).
//! * `slice->ph` / `slice->sps` / `slice->pps` are `Option<Arc<..>>` clones
//!   of the context slots (C refs the RefStructs).  When the picture header
//!   lives inside the slice header (`sh_picture_header_in_slice_header_flag`)
//!   the context `ph` slot gets a deep copy of the slice's picture header
//!   (C makes the unit's refcounted content the backing store).
//! * `av_log` is not modelled (no logging backend in this crate; house
//!   convention, see `cbs_h265.rs`).  The error return values on the logged
//!   paths are preserved exactly.
//! * `av_assert0` aborts are `debug_assert!` / `AVERROR_INVALIDDATA`
//!   (C aborts); allocation failure is not modellable (`Vec` aborts on OOM).
//!
//! # Bit-exactness
//!
//! All integer math is a literal transcription: `wrapping_*` where C wraps
//! (e.g. the `(unsigned)max_poc_lsb` POC MSB adjustments, the `state64`
//! start-code scan), truncating `as` casts where C assigns `uint32_t` to
//! narrower struct fields, and the exact upstream range checks
//! (`AVERROR_INVALIDDATA` on out-of-range values).  The Exp-Golomb readers
//! are the same literal ports as `cbs_h265.rs`.
//!
//! # Traps
//!
//! * `find_frame_end` scans `state64` *three bytes past* the start code: the
//!   `(state64 >> 24) & 0xFFFFFF == 0x000001` test fires when `buf[i-2]` /
//!   `buf[i-1]` are the two NAL-header bytes, so `nut` is extracted from
//!   `state64 >> 11` and `sh_picture_header_in_slice_header_flag` from
//!   `buf[i] >> 7` (the first slice-header byte).  The returned frame start
//!   is `i - (code_len + 2)`.
//! * `is_au_start` returns `(nuh_layer_id <= prev_layer_id) || (poc !=
//!   prev_poc)` — the layer-id comparison is `<=`, not `<`.
//! * `get_slice_poc` follows VTM (not the spec): the MSB cycle is derived
//!   from `prev_tid0_poc` with the half-range wrap rules; the
//!   `(unsigned)max_poc_lsb` casts make the adjustments wrapping.
//! * `get_pu_info` breaks out of the unit loop at the first slice unit, so
//!   only the first slice's PH (when embedded) is used; a PH NAL unit
//!   *after* the slice is ignored.
//! * `parse_nal_units` appends the *whole* input buffer to `ctx->au` before
//!   `is_au_start` decides; the AU accumulator is only moved to `last_au`
//!   on an AU start (or on the empty-buffer flush).
//! * `vvc_parser_parse` sets `*poutbuf` even on the `is_dummy_buf` path
//!   (the empty flush input); the framework drops zero-size packets.
//! * The `PARSER_FLAG_COMPLETE_FRAMES` path skips `ff_combine_frame`
//!   entirely, so `is_dummy_buf` keeps its entry value.
//! * `cbs_h266_split_fragment` VVCC header path: `nal_length_size =
//!   ((b >> 1) & 3) + 1`, PTL record skipping, and per-array
//!   `ff_h2645_packet_split(..., 2, ...)` with `H2645_FLAG_IS_NALFF`.
//! * The SPS reader auto-creates a minimal VPS 0 when
//!   `sps_video_parameter_set_id == 0` and no VPS was seen (libvvenc emits
//!   no VPS NAL at all).
//! * `cbs_h266_read_pps` invalidates `h266->ph` when the new PPS id matches
//!   the current PH's PPS id.
//! * `ref_pic_list_struct` requires the VPS (for the layer-id / direct-ref
//!   layer counts) — an SPS with `sps_num_ref_pic_lists > 0` and no VPS
//!   fails with `AVERROR_INVALIDDATA`.
//! * `picture_header` / `slice_header` require PPS, SPS *and* VPS to be
//!   present (VPS lookup is unconditional).
//!
//! # Documented limits
//!
//! * Only the read direction of the CBS layer is ported (no write/serialize
//!   path, no `ff_cbs_write_*`).
//! * DCI/OPI/APS/SEI syntax readers are not ported (never decomposed by the
//!   parser's `decompose_unit_types`).
//! * `H266RawSlice.data` / `header_size` / `data_size` / `data_bit_start`
//!   are computed (the parser does not use them, but the C reader sets
//!   them); the slice data is an owned copy.
//! * The C `slice->ph_ref` / `pps` / `sps` RefStruct backing is not
//!   modelled (Arc clones instead).
//! * `ff_cbs_h2645_write_slice_data` / `ff_cbs_h2645_assemble_fragment`
//!   (write path) are not ported.
//! * Inputs above `INT_MAX` bytes are outside the C contract.

// Casts mirror the C implicit conversions of the original code.
#![allow(
    unused_macros,
    unused_variables,
    unused_assignments,
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unused_self,
    clippy::field_reassign_with_default
)]

use std::sync::Arc;

use rustmpeg_bitstream::{GetBitContext, GetByteContext};
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VVC;
use rustmpeg_codec_core::parser::{
    av_parser_init, ff_combine_frame, AVCodecParser, AVCodecParserContext, END_NOT_FOUND,
    PARSER_FLAG_COMPLETE_FRAMES, ParseContext, ParserImpl, ParserRegistry,
};
use rustmpeg_util::char::{av_log2, ff_ctz};
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::rational::{av_reduce, AVRational};
use rustmpeg_util::{AVPacket, AVBuffer};

// ---------------------------------------------------------------------------
// POSIX errno / AVERROR (libavutil/error.h).  The crate models these per
// module; the values below are the Linux errno numbers FFmpeg builds against.
// ---------------------------------------------------------------------------

const ENOENT: i32 = 2;
const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const ENOSYS: i32 = 38;

pub const AVERROR_ENOENT: i32 = -ENOENT;
pub const AVERROR_EAGAIN: i32 = -EAGAIN;
pub const AVERROR_ENOMEM: i32 = -ENOMEM;
pub const AVERROR_EINVAL: i32 = -EINVAL;
pub const AVERROR_ENOSPC: i32 = -ENOSPC;
pub const AVERROR_ENOSYS: i32 = -ENOSYS;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

// ---------------------------------------------------------------------------
// libavcodec/vvc.h — NAL unit types, slice types, table bounds.
// ---------------------------------------------------------------------------

pub const VVC_TRAIL_NUT: u32 = 0;
pub const VVC_STSA_NUT: u32 = 1;
pub const VVC_RADL_NUT: u32 = 2;
pub const VVC_RASL_NUT: u32 = 3;
pub const VVC_RSV_VCL_4: u32 = 4;
pub const VVC_RSV_VCL_5: u32 = 5;
pub const VVC_RSV_VCL_6: u32 = 6;
pub const VVC_IDR_W_RADL: u32 = 7;
pub const VVC_IDR_N_LP: u32 = 8;
pub const VVC_CRA_NUT: u32 = 9;
pub const VVC_GDR_NUT: u32 = 10;
pub const VVC_RSV_IRAP_11: u32 = 11;
pub const VVC_OPI_NUT: u32 = 12;
pub const VVC_DCI_NUT: u32 = 13;
pub const VVC_VPS_NUT: u32 = 14;
pub const VVC_SPS_NUT: u32 = 15;
pub const VVC_PPS_NUT: u32 = 16;
pub const VVC_PREFIX_APS_NUT: u32 = 17;
pub const VVC_SUFFIX_APS_NUT: u32 = 18;
pub const VVC_PH_NUT: u32 = 19;
pub const VVC_AUD_NUT: u32 = 20;
pub const VVC_EOS_NUT: u32 = 21;
pub const VVC_EOB_NUT: u32 = 22;
pub const VVC_PREFIX_SEI_NUT: u32 = 23;
pub const VVC_SUFFIX_SEI_NUT: u32 = 24;
pub const VVC_FD_NUT: u32 = 25;
pub const VVC_RSV_NVCL_26: u32 = 26;
pub const VVC_RSV_NVCL_27: u32 = 27;
pub const VVC_UNSPEC_28: u32 = 28;
pub const VVC_UNSPEC_29: u32 = 29;
pub const VVC_UNSPEC_30: u32 = 30;
pub const VVC_UNSPEC_31: u32 = 31;

pub const VVC_SLICE_TYPE_B: u32 = 0;
pub const VVC_SLICE_TYPE_P: u32 = 1;
pub const VVC_SLICE_TYPE_I: u32 = 2;

pub const VVC_ASP_TYPE_ALF: u32 = 0;
pub const VVC_ASP_TYPE_LMCS: u32 = 1;
pub const VVC_ASP_TYPE_SCALING: u32 = 2;

pub const VVC_MAX_SAMPLE_ARRAYS: usize = 3;
pub const VVC_MAX_LAYERS: usize = 64;
pub const VVC_MAX_SUBLAYERS: usize = 7;
pub const VVC_MAX_DCI_PTLS: usize = 16;
pub const VVC_MAX_PTLS: usize = 256;
pub const VVC_MAX_TOTAL_NUM_OLSS: usize = 257;
pub const VVC_MAX_VPS_COUNT: usize = 16;
pub const VVC_MAX_SPS_COUNT: usize = 16;
pub const VVC_MAX_PPS_COUNT: usize = 64;
pub const VVC_MAX_SUB_PROFILES: usize = 256;
pub const VVC_NUM_ALF_FILTERS: usize = 25;
pub const VVC_MAX_DPB_SIZE: usize = 16;
pub const VVC_MAX_REF_PIC_LISTS: usize = 64;
pub const VVC_MAX_REF_ENTRIES: usize = VVC_MAX_DPB_SIZE + 13;
pub const VVC_MAX_POINTS_IN_QP_TABLE: usize = 111;
pub const VVC_MAX_CPB_CNT: usize = 32;
pub const VVC_MAX_LUMA_PS: usize = 80_216_064;
pub const VVC_MAX_WIDTH: usize = 25_332;
pub const VVC_MAX_HEIGHT: usize = 25_332;
pub const VVC_MAX_TILES_PER_AU: usize = 990;
pub const VVC_MAX_TILE_ROWS: usize = VVC_MAX_TILES_PER_AU;
pub const VVC_MAX_TILE_COLUMNS: usize = 30;
pub const VVC_MAX_SLICES: usize = 1000;
pub const VVC_MAX_ENTRY_POINTS: usize = VVC_MAX_TILE_COLUMNS * 135;
pub const VVC_MAX_VBS: usize = 3;
pub const VVC_MAX_NUM_PALETTE_PREDICTOR_SIZE: usize = 63;

/// `AV_PICTURE_STRUCTURE_FRAME` (libavcodec/avcodec.h).
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;
/// `AVCOL_RANGE_MPEG` / `AVCOL_RANGE_JPEG` (libavutil/avutil.h).
pub const AVCOL_RANGE_MPEG: i32 = 1;
pub const AVCOL_RANGE_JPEG: i32 = 2;

/// `AV_PIX_FMT_YUV420P10` (= `AV_PIX_FMT_YUV420P10LE`, 62).
pub const AV_PIX_FMT_YUV420P10: i32 = 62;
/// `AV_PIX_FMT_YUV422P10` (= `AV_PIX_FMT_YUV422P10LE`, 64).
pub const AV_PIX_FMT_YUV422P10: i32 = 64;
/// `AV_PIX_FMT_YUV444P10` (= `AV_PIX_FMT_YUV444P10LE`, 68).
pub const AV_PIX_FMT_YUV444P10: i32 = 68;
/// `AV_PIX_FMT_GRAY10` (= `AV_PIX_FMT_GRAY10LE`, 168).
pub const AV_PIX_FMT_GRAY10: i32 = 168;

// ---------------------------------------------------------------------------
// h2645_parse.h flags / bounds (the NAL splitting subset).
// ---------------------------------------------------------------------------

const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;
const H2645_FLAG_USE_REF: i32 = 1 << 2;

const MAX_MBPAIR_SIZE: i32 = 256 * 1024;

/// `START_CODE` / `IS_IDR` / `IS_H266_SLICE` (vvc_parser.c).
const START_CODE: u64 = 0x000001;

/// `IS_IDR(nut)` (vvc_parser.c).
fn is_idr(nut: u32) -> bool {
    nut == VVC_IDR_W_RADL || nut == VVC_IDR_N_LP
}

/// `IS_H266_SLICE(nut)` (vvc_parser.c).
fn is_h266_slice(nut: u32) -> bool {
    nut <= VVC_RASL_NUT || (nut >= VVC_IDR_W_RADL && nut <= VVC_GDR_NUT)
}

// ---------------------------------------------------------------------------
// cbs_internal.h helpers + logging macros (av_log is not modelled).
// ---------------------------------------------------------------------------

/// `MAX_UINT_BITS(length)` (cbs_internal.h): `((uint64_t)1 << length) - 1`.
/// Lengths outside 0..=63 are UB in C; this port returns 0 / `u64::MAX`.
#[inline]
pub fn max_uint_bits(length: i32) -> u64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        u64::MAX
    } else {
        (1u64 << length) - 1
    }
}

/// `MAX_INT_BITS(length)` (cbs_internal.h): `((int64_t)1 << (length-1)) - 1`.
#[inline]
pub fn max_int_bits(length: i32) -> i64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        i64::MAX
    } else {
        (1i64 << (length - 1)) - 1
    }
}

/// `MIN_INT_BITS(length)` (cbs_internal.h): `-((int64_t)1 << (length-1))`.
#[inline]
pub fn min_int_bits(length: i32) -> i64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        i64::MIN
    } else {
        -(1i64 << (length - 1))
    }
}

/// `ff_ctz` on a byte (the C `ff_ctz(uint8_t)` promotes to int).
#[inline]
fn ff_ctz_u8(v: u8) -> i32 {
    ff_ctz(u32::from(v))
}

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
macro_rules! av_log_debug {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_DEBUG, &format!($($arg)*))
    };
}

// ---------------------------------------------------------------------------
// cbs_h266.h — the decomposed structures.
//
// C `uint8_t foo[N]` arrays become `Vec<u8>` pre-allocated to N (the C
// reader memsets the whole struct first); `Vec<T>` for the nested arrays.
// ---------------------------------------------------------------------------

/// `H266RawNALUnitHeader` (cbs_h266.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawNALUnitHeader {
    pub nuh_layer_id: u8,
    pub nal_unit_type: u8,
    pub nuh_temporal_id_plus1: u8,
    pub nuh_reserved_zero_bit: u8,
}

/// `H266GeneralConstraintsInfo` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266GeneralConstraintsInfo {
    pub gci_present_flag: u8,
    pub gci_intra_only_constraint_flag: u8,
    pub gci_all_layers_independent_constraint_flag: u8,
    pub gci_one_au_only_constraint_flag: u8,
    pub gci_sixteen_minus_max_bitdepth_constraint_idc: u8,
    pub gci_three_minus_max_chroma_format_constraint_idc: u8,
    pub gci_no_mixed_nalu_types_in_pic_constraint_flag: u8,
    pub gci_no_trail_constraint_flag: u8,
    pub gci_no_stsa_constraint_flag: u8,
    pub gci_no_rasl_constraint_flag: u8,
    pub gci_no_radl_constraint_flag: u8,
    pub gci_no_idr_constraint_flag: u8,
    pub gci_no_cra_constraint_flag: u8,
    pub gci_no_gdr_constraint_flag: u8,
    pub gci_no_aps_constraint_flag: u8,
    pub gci_no_idr_rpl_constraint_flag: u8,
    pub gci_one_tile_per_pic_constraint_flag: u8,
    pub gci_pic_header_in_slice_header_constraint_flag: u8,
    pub gci_one_slice_per_pic_constraint_flag: u8,
    pub gci_no_rectangular_slice_constraint_flag: u8,
    pub gci_one_slice_per_subpic_constraint_flag: u8,
    pub gci_no_subpic_info_constraint_flag: u8,
    pub gci_three_minus_max_log2_ctu_size_constraint_idc: u8,
    pub gci_no_partition_constraints_override_constraint_flag: u8,
    pub gci_no_mtt_constraint_flag: u8,
    pub gci_no_qtbtt_dual_tree_intra_constraint_flag: u8,
    pub gci_no_palette_constraint_flag: u8,
    pub gci_no_ibc_constraint_flag: u8,
    pub gci_no_isp_constraint_flag: u8,
    pub gci_no_mrl_constraint_flag: u8,
    pub gci_no_mip_constraint_flag: u8,
    pub gci_no_cclm_constraint_flag: u8,
    pub gci_no_ref_pic_resampling_constraint_flag: u8,
    pub gci_no_res_change_in_clvs_constraint_flag: u8,
    pub gci_no_weighted_prediction_constraint_flag: u8,
    pub gci_no_ref_wraparound_constraint_flag: u8,
    pub gci_no_temporal_mvp_constraint_flag: u8,
    pub gci_no_sbtmvp_constraint_flag: u8,
    pub gci_no_amvr_constraint_flag: u8,
    pub gci_no_bdof_constraint_flag: u8,
    pub gci_no_smvd_constraint_flag: u8,
    pub gci_no_dmvr_constraint_flag: u8,
    pub gci_no_mmvd_constraint_flag: u8,
    pub gci_no_affine_motion_constraint_flag: u8,
    pub gci_no_prof_constraint_flag: u8,
    pub gci_no_bcw_constraint_flag: u8,
    pub gci_no_ciip_constraint_flag: u8,
    pub gci_no_gpm_constraint_flag: u8,
    pub gci_no_luma_transform_size_64_constraint_flag: u8,
    pub gci_no_transform_skip_constraint_flag: u8,
    pub gci_no_bdpcm_constraint_flag: u8,
    pub gci_no_mts_constraint_flag: u8,
    pub gci_no_lfnst_constraint_flag: u8,
    pub gci_no_joint_cbcr_constraint_flag: u8,
    pub gci_no_sbt_constraint_flag: u8,
    pub gci_no_act_constraint_flag: u8,
    pub gci_no_explicit_scaling_list_constraint_flag: u8,
    pub gci_no_dep_quant_constraint_flag: u8,
    pub gci_no_sign_data_hiding_constraint_flag: u8,
    pub gci_no_cu_qp_delta_constraint_flag: u8,
    pub gci_no_chroma_qp_offset_constraint_flag: u8,
    pub gci_no_sao_constraint_flag: u8,
    pub gci_no_alf_constraint_flag: u8,
    pub gci_no_ccalf_constraint_flag: u8,
    pub gci_no_lmcs_constraint_flag: u8,
    pub gci_no_ladf_constraint_flag: u8,
    pub gci_no_virtual_boundaries_constraint_flag: u8,
    pub gci_num_additional_bits: u8,
    pub gci_reserved_bit: Vec<u8>,
    pub gci_all_rap_pictures_constraint_flag: u8,
    pub gci_no_extended_precision_processing_constraint_flag: u8,
    pub gci_no_ts_residual_coding_rice_constraint_flag: u8,
    pub gci_no_rrc_rice_extension_constraint_flag: u8,
    pub gci_no_persistent_rice_adaptation_constraint_flag: u8,
    pub gci_no_reverse_last_sig_coeff_constraint_flag: u8,
}

/// `H266RawProfileTierLevel` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawProfileTierLevel {
    pub general_profile_idc: u8,
    pub general_tier_flag: u8,
    pub general_level_idc: u8,
    pub ptl_frame_only_constraint_flag: u8,
    pub ptl_multilayer_enabled_flag: u8,
    pub general_constraints_info: H266GeneralConstraintsInfo,
    pub ptl_sublayer_level_present_flag: Vec<u8>,
    pub sublayer_level_idc: Vec<u8>,
    pub ptl_num_sub_profiles: u8,
    pub general_sub_profile_idc: Vec<u32>,
    pub ptl_reserved_zero_bit: u8,
}

/// `H266RawExtensionData` (cbs_h266.h).  C `data_ref` is not modelled (the
/// buffer is owned).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawExtensionData {
    pub data: Vec<u8>,
    pub bit_length: usize,
}

/// `H266DpbParameters` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266DpbParameters {
    pub dpb_max_dec_pic_buffering_minus1: Vec<u8>,
    pub dpb_max_num_reorder_pics: Vec<u8>,
    pub dpb_max_latency_increase_plus1: Vec<u8>,
}

/// `H266RefPicListStruct` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RefPicListStruct {
    pub num_ref_entries: u8,
    pub ltrp_in_header_flag: u8,
    pub inter_layer_ref_pic_flag: Vec<u8>,
    pub st_ref_pic_flag: Vec<u8>,
    pub abs_delta_poc_st: Vec<u8>,
    pub strp_entry_sign_flag: Vec<u8>,
    pub rpls_poc_lsb_lt: Vec<u8>,
    pub ilrp_idx: Vec<u8>,
}

/// `H266RefPicLists` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RefPicLists {
    pub rpl_sps_flag: Vec<u8>,
    pub rpl_idx: Vec<u8>,
    pub rpl_ref_list: Vec<H266RefPicListStruct>,
    pub poc_lsb_lt: Vec<Vec<u16>>,
    pub delta_poc_msb_cycle_present_flag: Vec<Vec<u8>>,
    pub delta_poc_msb_cycle_lt: Vec<Vec<u16>>,
}

/// `H266RawGeneralTimingHrdParameters` (cbs_h266.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawGeneralTimingHrdParameters {
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub general_nal_hrd_params_present_flag: u8,
    pub general_vcl_hrd_params_present_flag: u8,
    pub general_same_pic_timing_in_all_ols_flag: u8,
    pub general_du_hrd_params_present_flag: u8,
    pub tick_divisor_minus2: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub cpb_size_du_scale: u8,
    pub hrd_cpb_cnt_minus1: u8,
}

/// `H266RawSubLayerHRDParameters` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawSubLayerHRDParameters {
    pub bit_rate_value_minus1: Vec<Vec<u32>>,
    pub cpb_size_value_minus1: Vec<Vec<u32>>,
    pub cpb_size_du_value_minus1: Vec<Vec<u32>>,
    pub bit_rate_du_value_minus1: Vec<Vec<u32>>,
    pub cbr_flag: Vec<Vec<u8>>,
}

/// `H266RawOlsTimingHrdParameters` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawOlsTimingHrdParameters {
    pub fixed_pic_rate_general_flag: Vec<u8>,
    pub fixed_pic_rate_within_cvs_flag: Vec<u8>,
    pub elemental_duration_in_tc_minus1: Vec<u16>,
    pub low_delay_hrd_flag: Vec<u8>,
    pub nal_sub_layer_hrd_parameters: H266RawSubLayerHRDParameters,
    pub vcl_sub_layer_hrd_parameters: H266RawSubLayerHRDParameters,
}

/// `H266RawVUI` (cbs_h266.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawVUI {
    pub vui_progressive_source_flag: u8,
    pub vui_interlaced_source_flag: u8,
    pub vui_non_packed_constraint_flag: u8,
    pub vui_non_projected_constraint_flag: u8,
    pub vui_aspect_ratio_info_present_flag: u8,
    pub vui_aspect_ratio_constant_flag: u8,
    pub vui_aspect_ratio_idc: u8,
    pub vui_sar_width: u16,
    pub vui_sar_height: u16,
    pub vui_overscan_info_present_flag: u8,
    pub vui_overscan_appropriate_flag: u8,
    pub vui_colour_description_present_flag: u8,
    pub vui_colour_primaries: u8,
    pub vui_transfer_characteristics: u8,
    pub vui_matrix_coeffs: u8,
    pub vui_full_range_flag: u8,
    pub vui_chroma_loc_info_present_flag: u8,
    pub vui_chroma_sample_loc_type_frame: u8,
    pub vui_chroma_sample_loc_type_top_field: u8,
    pub vui_chroma_sample_loc_type_bottom_field: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawVPS` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawVPS {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub vps_video_parameter_set_id: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sublayers_minus1: u8,
    pub vps_default_ptl_dpb_hrd_max_tid_flag: u8,
    pub vps_all_independent_layers_flag: u8,
    pub vps_layer_id: Vec<u8>,
    pub vps_independent_layer_flag: Vec<u8>,
    pub vps_max_tid_ref_present_flag: Vec<u8>,
    pub vps_direct_ref_layer_flag: Vec<Vec<u8>>,
    pub vps_max_tid_il_ref_pics_plus1: Vec<Vec<u8>>,
    pub vps_each_layer_is_an_ols_flag: u8,
    pub vps_ols_mode_idc: u8,
    pub vps_num_output_layer_sets_minus2: u8,
    pub vps_ols_output_layer_flag: Vec<Vec<u8>>,
    pub vps_num_ptls_minus1: u8,
    pub vps_pt_present_flag: Vec<u8>,
    pub vps_ptl_max_tid: Vec<u8>,
    pub vps_profile_tier_level: Vec<H266RawProfileTierLevel>,
    pub vps_ols_ptl_idx: Vec<u8>,
    pub vps_num_dpb_params_minus1: u16,
    pub vps_sublayer_dpb_params_present_flag: u8,
    pub vps_dpb_max_tid: Vec<u8>,
    pub vps_dpb_params: Vec<H266DpbParameters>,
    pub vps_ols_dpb_pic_width: Vec<u16>,
    pub vps_ols_dpb_pic_height: Vec<u16>,
    pub vps_ols_dpb_chroma_format: Vec<u8>,
    pub vps_ols_dpb_bitdepth_minus8: Vec<u8>,
    pub vps_ols_dpb_params_idx: Vec<u16>,
    pub vps_timing_hrd_params_present_flag: u8,
    pub vps_general_timing_hrd_parameters: H266RawGeneralTimingHrdParameters,
    pub vps_sublayer_cpb_params_present_flag: u8,
    pub vps_num_ols_timing_hrd_params_minus1: u16,
    pub vps_hrd_max_tid: Vec<u8>,
    pub vps_ols_timing_hrd_parameters: H266RawOlsTimingHrdParameters,
    pub vps_ols_timing_hrd_idx: Vec<u8>,
    pub vps_extension_flag: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawSPS` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawSPS {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub sps_seq_parameter_set_id: u8,
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sublayers_minus1: u8,
    pub sps_chroma_format_idc: u8,
    pub sps_log2_ctu_size_minus5: u8,
    pub sps_ptl_dpb_hrd_params_present_flag: u8,
    pub profile_tier_level: H266RawProfileTierLevel,
    pub sps_gdr_enabled_flag: u8,
    pub sps_ref_pic_resampling_enabled_flag: u8,
    pub sps_res_change_in_clvs_allowed_flag: u8,
    pub sps_pic_width_max_in_luma_samples: u16,
    pub sps_pic_height_max_in_luma_samples: u16,
    pub sps_conformance_window_flag: u8,
    pub sps_conf_win_left_offset: u16,
    pub sps_conf_win_right_offset: u16,
    pub sps_conf_win_top_offset: u16,
    pub sps_conf_win_bottom_offset: u16,
    pub sps_subpic_info_present_flag: u8,
    pub sps_num_subpics_minus1: u16,
    pub sps_independent_subpics_flag: u8,
    pub sps_subpic_same_size_flag: u8,
    pub sps_subpic_ctu_top_left_x: Vec<u16>,
    pub sps_subpic_ctu_top_left_y: Vec<u16>,
    pub sps_subpic_width_minus1: Vec<u16>,
    pub sps_subpic_height_minus1: Vec<u16>,
    pub sps_subpic_treated_as_pic_flag: Vec<u8>,
    pub sps_loop_filter_across_subpic_enabled_flag: Vec<u8>,
    pub sps_subpic_id_len_minus1: u8,
    pub sps_subpic_id_mapping_explicitly_signalled_flag: u8,
    pub sps_subpic_id_mapping_present_flag: u8,
    pub sps_subpic_id: Vec<u32>,
    pub sps_bitdepth_minus8: u8,
    pub sps_entropy_coding_sync_enabled_flag: u8,
    pub sps_entry_point_offsets_present_flag: u8,
    pub sps_log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_poc_msb_cycle_flag: u8,
    pub sps_poc_msb_cycle_len_minus1: u8,
    pub sps_num_extra_ph_bytes: u8,
    pub sps_extra_ph_bit_present_flag: Vec<u8>,
    pub sps_num_extra_sh_bytes: u8,
    pub sps_extra_sh_bit_present_flag: Vec<u8>,
    pub sps_sublayer_dpb_params_flag: u8,
    pub sps_dpb_params: H266DpbParameters,
    pub sps_log2_min_luma_coding_block_size_minus2: u8,
    pub sps_partition_constraints_override_enabled_flag: u8,
    pub sps_log2_diff_min_qt_min_cb_intra_slice_luma: u8,
    pub sps_max_mtt_hierarchy_depth_intra_slice_luma: u8,
    pub sps_log2_diff_max_bt_min_qt_intra_slice_luma: u8,
    pub sps_log2_diff_max_tt_min_qt_intra_slice_luma: u8,
    pub sps_qtbtt_dual_tree_intra_flag: u8,
    pub sps_log2_diff_min_qt_min_cb_intra_slice_chroma: u8,
    pub sps_max_mtt_hierarchy_depth_intra_slice_chroma: u8,
    pub sps_log2_diff_max_bt_min_qt_intra_slice_chroma: u8,
    pub sps_log2_diff_max_tt_min_qt_intra_slice_chroma: u8,
    pub sps_log2_diff_min_qt_min_cb_inter_slice: u8,
    pub sps_max_mtt_hierarchy_depth_inter_slice: u8,
    pub sps_log2_diff_max_bt_min_qt_inter_slice: u8,
    pub sps_log2_diff_max_tt_min_qt_inter_slice: u8,
    pub sps_max_luma_transform_size_64_flag: u8,
    pub sps_transform_skip_enabled_flag: u8,
    pub sps_log2_transform_skip_max_size_minus2: u8,
    pub sps_bdpcm_enabled_flag: u8,
    pub sps_mts_enabled_flag: u8,
    pub sps_explicit_mts_intra_enabled_flag: u8,
    pub sps_explicit_mts_inter_enabled_flag: u8,
    pub sps_lfnst_enabled_flag: u8,
    pub sps_joint_cbcr_enabled_flag: u8,
    pub sps_same_qp_table_for_chroma_flag: u8,
    pub sps_qp_table_start_minus26: Vec<i8>,
    pub sps_num_points_in_qp_table_minus1: Vec<u8>,
    pub sps_delta_qp_in_val_minus1: Vec<Vec<u8>>,
    pub sps_delta_qp_diff_val: Vec<Vec<u8>>,
    pub sps_sao_enabled_flag: u8,
    pub sps_alf_enabled_flag: u8,
    pub sps_ccalf_enabled_flag: u8,
    pub sps_lmcs_enabled_flag: u8,
    pub sps_weighted_pred_flag: u8,
    pub sps_weighted_bipred_flag: u8,
    pub sps_long_term_ref_pics_flag: u8,
    pub sps_inter_layer_prediction_enabled_flag: u8,
    pub sps_idr_rpl_present_flag: u8,
    pub sps_rpl1_same_as_rpl0_flag: u8,
    pub sps_num_ref_pic_lists: Vec<u8>,
    pub sps_ref_pic_list_struct: Vec<Vec<H266RefPicListStruct>>,
    pub sps_ref_wraparound_enabled_flag: u8,
    pub sps_temporal_mvp_enabled_flag: u8,
    pub sps_sbtmvp_enabled_flag: u8,
    pub sps_amvr_enabled_flag: u8,
    pub sps_bdof_enabled_flag: u8,
    pub sps_bdof_control_present_in_ph_flag: u8,
    pub sps_smvd_enabled_flag: u8,
    pub sps_dmvr_enabled_flag: u8,
    pub sps_dmvr_control_present_in_ph_flag: u8,
    pub sps_mmvd_enabled_flag: u8,
    pub sps_mmvd_fullpel_only_enabled_flag: u8,
    pub sps_six_minus_max_num_merge_cand: u8,
    pub sps_sbt_enabled_flag: u8,
    pub sps_affine_enabled_flag: u8,
    pub sps_five_minus_max_num_subblock_merge_cand: u8,
    pub sps_6param_affine_enabled_flag: u8,
    pub sps_affine_amvr_enabled_flag: u8,
    pub sps_affine_prof_enabled_flag: u8,
    pub sps_prof_control_present_in_ph_flag: u8,
    pub sps_bcw_enabled_flag: u8,
    pub sps_ciip_enabled_flag: u8,
    pub sps_gpm_enabled_flag: u8,
    pub sps_max_num_merge_cand_minus_max_num_gpm_cand: u8,
    pub sps_log2_parallel_merge_level_minus2: u8,
    pub sps_isp_enabled_flag: u8,
    pub sps_mrl_enabled_flag: u8,
    pub sps_mip_enabled_flag: u8,
    pub sps_cclm_enabled_flag: u8,
    pub sps_chroma_horizontal_collocated_flag: u8,
    pub sps_chroma_vertical_collocated_flag: u8,
    pub sps_palette_enabled_flag: u8,
    pub sps_act_enabled_flag: u8,
    pub sps_min_qp_prime_ts: u8,
    pub sps_ibc_enabled_flag: u8,
    pub sps_six_minus_max_num_ibc_merge_cand: u8,
    pub sps_ladf_enabled_flag: u8,
    pub sps_num_ladf_intervals_minus2: u8,
    pub sps_ladf_lowest_interval_qp_offset: i8,
    pub sps_ladf_qp_offset: Vec<i8>,
    pub sps_ladf_delta_threshold_minus1: Vec<u16>,
    pub sps_explicit_scaling_list_enabled_flag: u8,
    pub sps_scaling_matrix_for_lfnst_disabled_flag: u8,
    pub sps_scaling_matrix_for_alternative_colour_space_disabled_flag: u8,
    pub sps_scaling_matrix_designated_colour_space_flag: u8,
    pub sps_dep_quant_enabled_flag: u8,
    pub sps_sign_data_hiding_enabled_flag: u8,
    pub sps_virtual_boundaries_enabled_flag: u8,
    pub sps_virtual_boundaries_present_flag: u8,
    pub sps_num_ver_virtual_boundaries: u8,
    pub sps_virtual_boundary_pos_x_minus1: Vec<u16>,
    pub sps_num_hor_virtual_boundaries: u8,
    pub sps_virtual_boundary_pos_y_minus1: Vec<u16>,
    pub sps_timing_hrd_params_present_flag: u8,
    pub sps_sublayer_cpb_params_present_flag: u8,
    pub sps_general_timing_hrd_parameters: H266RawGeneralTimingHrdParameters,
    pub sps_ols_timing_hrd_parameters: H266RawOlsTimingHrdParameters,
    pub sps_field_seq_flag: u8,
    pub sps_vui_parameters_present_flag: u8,
    pub sps_vui_payload_size_minus1: u16,
    pub vui: H266RawVUI,
    pub sps_extension_flag: u8,
    pub sps_range_extension_flag: u8,
    pub sps_extension_7bits: u8,
    pub sps_extended_precision_flag: u8,
    pub sps_ts_residual_coding_rice_present_in_sh_flag: u8,
    pub sps_rrc_rice_extension_flag: u8,
    pub sps_persistent_rice_adaptation_enabled_flag: u8,
    pub sps_reverse_last_sig_coeff_enabled_flag: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawPPS` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawPPS {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub pps_mixed_nalu_types_in_pic_flag: u8,
    pub pps_pic_width_in_luma_samples: u16,
    pub pps_pic_height_in_luma_samples: u16,
    pub pps_conformance_window_flag: u8,
    pub pps_conf_win_left_offset: u16,
    pub pps_conf_win_right_offset: u16,
    pub pps_conf_win_top_offset: u16,
    pub pps_conf_win_bottom_offset: u16,
    pub pps_scaling_window_explicit_signalling_flag: u8,
    pub pps_scaling_win_left_offset: i32,
    pub pps_scaling_win_right_offset: i32,
    pub pps_scaling_win_top_offset: i32,
    pub pps_scaling_win_bottom_offset: i32,
    pub pps_output_flag_present_flag: u8,
    pub pps_no_pic_partition_flag: u8,
    pub pps_subpic_id_mapping_present_flag: u8,
    pub pps_num_subpics_minus1: u16,
    pub pps_subpic_id_len_minus1: u8,
    pub pps_subpic_id: Vec<u16>,
    pub pps_log2_ctu_size_minus5: u8,
    pub pps_num_exp_tile_columns_minus1: u8,
    pub pps_num_exp_tile_rows_minus1: u8,
    pub pps_tile_column_width_minus1: Vec<u16>,
    pub pps_tile_row_height_minus1: Vec<u16>,
    pub pps_loop_filter_across_tiles_enabled_flag: u8,
    pub pps_rect_slice_flag: u8,
    pub pps_single_slice_per_subpic_flag: u8,
    pub pps_num_slices_in_pic_minus1: u16,
    pub pps_tile_idx_delta_present_flag: u8,
    pub pps_slice_width_in_tiles_minus1: Vec<u16>,
    pub pps_slice_height_in_tiles_minus1: Vec<u16>,
    pub pps_num_exp_slices_in_tile: Vec<u16>,
    pub pps_exp_slice_height_in_ctus_minus1: Vec<u16>,
    pub pps_tile_idx_delta_val: Vec<i16>,
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub pps_cabac_init_present_flag: u8,
    pub pps_num_ref_idx_default_active_minus1: Vec<u8>,
    pub pps_rpl1_idx_present_flag: u8,
    pub pps_weighted_pred_flag: u8,
    pub pps_weighted_bipred_flag: u8,
    pub pps_ref_wraparound_enabled_flag: u8,
    pub pps_pic_width_minus_wraparound_offset: u16,
    pub pps_init_qp_minus26: i8,
    pub pps_cu_qp_delta_enabled_flag: u8,
    pub pps_chroma_tool_offsets_present_flag: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_joint_cbcr_qp_offset_present_flag: u8,
    pub pps_joint_cbcr_qp_offset_value: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: u8,
    pub pps_cu_chroma_qp_offset_list_enabled_flag: u8,
    pub pps_chroma_qp_offset_list_len_minus1: u8,
    pub pps_cb_qp_offset_list: Vec<i8>,
    pub pps_cr_qp_offset_list: Vec<i8>,
    pub pps_joint_cbcr_qp_offset_list: Vec<i8>,
    pub pps_deblocking_filter_control_present_flag: u8,
    pub pps_deblocking_filter_override_enabled_flag: u8,
    pub pps_deblocking_filter_disabled_flag: u8,
    pub pps_dbf_info_in_ph_flag: u8,
    pub pps_luma_beta_offset_div2: i8,
    pub pps_luma_tc_offset_div2: i8,
    pub pps_cb_beta_offset_div2: i8,
    pub pps_cb_tc_offset_div2: i8,
    pub pps_cr_beta_offset_div2: i8,
    pub pps_cr_tc_offset_div2: i8,
    pub pps_rpl_info_in_ph_flag: u8,
    pub pps_sao_info_in_ph_flag: u8,
    pub pps_alf_info_in_ph_flag: u8,
    pub pps_wp_info_in_ph_flag: u8,
    pub pps_qp_delta_info_in_ph_flag: u8,
    pub pps_picture_header_extension_present_flag: u8,
    pub pps_slice_header_extension_present_flag: u8,
    pub pps_extension_flag: u8,
    pub extension_data: H266RawExtensionData,
    // calculated value;
    pub num_tile_columns: u16,
    pub num_tile_rows: u16,
    pub num_tiles_in_pic: u16,
    pub slice_height_in_ctus: Vec<u16>,
    pub num_slices_in_subpic: Vec<u16>,
    pub sub_pic_id_val: Vec<u16>,
    pub col_width_val: Vec<u16>,
    pub row_height_val: Vec<u16>,
    pub slice_top_left_tile_idx: Vec<u16>,
    pub num_slices_in_tile: Vec<u16>,
}

/// `H266RawAUD` (cbs_h266.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawAUD {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub aud_irap_or_gdr_flag: u8,
    pub aud_pic_type: u8,
}

/// `H266RawPredWeightTable` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawPredWeightTable {
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub num_l0_weights: u8,
    pub luma_weight_l0_flag: Vec<u8>,
    pub chroma_weight_l0_flag: Vec<u8>,
    pub delta_luma_weight_l0: Vec<i8>,
    pub luma_offset_l0: Vec<i8>,
    pub delta_chroma_weight_l0: Vec<Vec<i8>>,
    pub delta_chroma_offset_l0: Vec<Vec<i16>>,
    pub num_l1_weights: u8,
    pub luma_weight_l1_flag: Vec<u8>,
    pub chroma_weight_l1_flag: Vec<u8>,
    pub delta_luma_weight_l1: Vec<i8>,
    pub luma_offset_l1: Vec<i8>,
    pub delta_chroma_weight_l1: Vec<Vec<i8>>,
    pub delta_chroma_offset_l1: Vec<Vec<i16>>,
    pub num_weights_l0: u8,
    pub num_weights_l1: u8,
}

/// `H266RawPictureHeader` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawPictureHeader {
    pub ph_gdr_or_irap_pic_flag: u8,
    pub ph_non_ref_pic_flag: u8,
    pub ph_gdr_pic_flag: u8,
    pub ph_inter_slice_allowed_flag: u8,
    pub ph_intra_slice_allowed_flag: u8,
    pub ph_pic_parameter_set_id: u8,
    pub ph_pic_order_cnt_lsb: u16,
    pub ph_recovery_poc_cnt: u32,
    pub ph_extra_bit: Vec<u8>,
    pub ph_poc_msb_cycle_present_flag: u8,
    pub ph_poc_msb_cycle_val: u8,
    pub ph_alf_enabled_flag: u8,
    pub ph_num_alf_aps_ids_luma: u8,
    pub ph_alf_aps_id_luma: Vec<u8>,
    pub ph_alf_cb_enabled_flag: u8,
    pub ph_alf_cr_enabled_flag: u8,
    pub ph_alf_aps_id_chroma: u8,
    pub ph_alf_cc_cb_enabled_flag: u8,
    pub ph_alf_cc_cb_aps_id: u8,
    pub ph_alf_cc_cr_enabled_flag: u8,
    pub ph_alf_cc_cr_aps_id: u8,
    pub ph_lmcs_enabled_flag: u8,
    pub ph_lmcs_aps_id: u8,
    pub ph_chroma_residual_scale_flag: u8,
    pub ph_explicit_scaling_list_enabled_flag: u8,
    pub ph_scaling_list_aps_id: u8,
    pub ph_virtual_boundaries_present_flag: u8,
    pub ph_num_ver_virtual_boundaries: u8,
    pub ph_virtual_boundary_pos_x_minus1: Vec<u16>,
    pub ph_num_hor_virtual_boundaries: u8,
    pub ph_virtual_boundary_pos_y_minus1: Vec<u16>,
    pub ph_pic_output_flag: u8,
    pub ph_ref_pic_lists: H266RefPicLists,
    pub ph_partition_constraints_override_flag: u8,
    pub ph_log2_diff_min_qt_min_cb_intra_slice_luma: u8,
    pub ph_max_mtt_hierarchy_depth_intra_slice_luma: u8,
    pub ph_log2_diff_max_bt_min_qt_intra_slice_luma: u8,
    pub ph_log2_diff_max_tt_min_qt_intra_slice_luma: u8,
    pub ph_log2_diff_min_qt_min_cb_intra_slice_chroma: u8,
    pub ph_max_mtt_hierarchy_depth_intra_slice_chroma: u8,
    pub ph_log2_diff_max_bt_min_qt_intra_slice_chroma: u8,
    pub ph_log2_diff_max_tt_min_qt_intra_slice_chroma: u8,
    pub ph_cu_qp_delta_subdiv_intra_slice: u8,
    pub ph_cu_chroma_qp_offset_subdiv_intra_slice: u8,
    pub ph_log2_diff_min_qt_min_cb_inter_slice: u8,
    pub ph_max_mtt_hierarchy_depth_inter_slice: u8,
    pub ph_log2_diff_max_bt_min_qt_inter_slice: u8,
    pub ph_log2_diff_max_tt_min_qt_inter_slice: u8,
    pub ph_cu_qp_delta_subdiv_inter_slice: u8,
    pub ph_cu_chroma_qp_offset_subdiv_inter_slice: u8,
    pub ph_temporal_mvp_enabled_flag: u8,
    pub ph_collocated_from_l0_flag: u8,
    pub ph_collocated_ref_idx: u8,
    pub ph_mmvd_fullpel_only_flag: u8,
    pub ph_mvd_l1_zero_flag: u8,
    pub ph_bdof_disabled_flag: u8,
    pub ph_dmvr_disabled_flag: u8,
    pub ph_prof_disabled_flag: u8,
    pub ph_pred_weight_table: H266RawPredWeightTable,
    pub ph_qp_delta: i8,
    pub ph_joint_cbcr_sign_flag: u8,
    pub ph_sao_luma_enabled_flag: u8,
    pub ph_sao_chroma_enabled_flag: u8,
    pub ph_deblocking_params_present_flag: u8,
    pub ph_deblocking_filter_disabled_flag: u8,
    pub ph_luma_beta_offset_div2: i8,
    pub ph_luma_tc_offset_div2: i8,
    pub ph_cb_beta_offset_div2: i8,
    pub ph_cb_tc_offset_div2: i8,
    pub ph_cr_beta_offset_div2: i8,
    pub ph_cr_tc_offset_div2: i8,
    pub ph_extension_length: u8,
    pub ph_extension_data_byte: Vec<u8>,
}

/// `H266RawPH` (cbs_h266.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawPH {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub ph_picture_header: H266RawPictureHeader,
}

/// `H266RawSliceHeader` (cbs_h266.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawSliceHeader {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub sh_picture_header_in_slice_header_flag: u8,
    pub sh_picture_header: H266RawPictureHeader,
    pub sh_subpic_id: u16,
    pub sh_slice_address: u16,
    pub sh_extra_bit: Vec<u8>,
    pub sh_num_tiles_in_slice_minus1: u8,
    pub sh_slice_type: u8,
    pub sh_no_output_of_prior_pics_flag: u8,
    pub sh_alf_enabled_flag: u8,
    pub sh_num_alf_aps_ids_luma: u8,
    pub sh_alf_aps_id_luma: Vec<u8>,
    pub sh_alf_cb_enabled_flag: u8,
    pub sh_alf_cr_enabled_flag: u8,
    pub sh_alf_aps_id_chroma: u8,
    pub sh_alf_cc_cb_enabled_flag: u8,
    pub sh_alf_cc_cb_aps_id: u8,
    pub sh_alf_cc_cr_enabled_flag: u8,
    pub sh_alf_cc_cr_aps_id: u8,
    pub sh_lmcs_used_flag: u8,
    pub sh_explicit_scaling_list_used_flag: u8,
    pub sh_ref_pic_lists: H266RefPicLists,
    pub sh_num_ref_idx_active_override_flag: u8,
    pub sh_num_ref_idx_active_minus1: Vec<u8>,
    pub sh_cabac_init_flag: u8,
    pub sh_collocated_from_l0_flag: u8,
    pub sh_collocated_ref_idx: u8,
    pub sh_pred_weight_table: H266RawPredWeightTable,
    pub sh_qp_delta: i8,
    pub sh_cb_qp_offset: i8,
    pub sh_cr_qp_offset: i8,
    pub sh_joint_cbcr_qp_offset: i8,
    pub sh_cu_chroma_qp_offset_enabled_flag: u8,
    pub sh_sao_luma_used_flag: u8,
    pub sh_sao_chroma_used_flag: u8,
    pub sh_deblocking_params_present_flag: u8,
    pub sh_deblocking_filter_disabled_flag: u8,
    pub sh_luma_beta_offset_div2: i8,
    pub sh_luma_tc_offset_div2: i8,
    pub sh_cb_beta_offset_div2: i8,
    pub sh_cb_tc_offset_div2: i8,
    pub sh_cr_beta_offset_div2: i8,
    pub sh_cr_tc_offset_div2: i8,
    pub sh_dep_quant_used_flag: u8,
    pub sh_sign_data_hiding_used_flag: u8,
    pub sh_ts_residual_coding_disabled_flag: u8,
    pub sh_ts_residual_coding_rice_idx_minus1: u8,
    pub sh_reverse_last_sig_coeff_flag: u8,
    pub sh_slice_header_extension_length: u16,
    pub sh_slice_header_extension_data_byte: Vec<u8>,
    pub sh_entry_offset_len_minus1: u8,
    pub sh_entry_point_offset_minus1: Vec<u32>,
    // derived values
    pub curr_subpic_idx: u16,
    pub num_entry_points: u32,
    pub num_ref_idx_active: Vec<u8>,
}

/// `H266RawSlice` (cbs_h266.h).  C `data_ref` / `ph_ref` are not modelled.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawSlice {
    pub header: H266RawSliceHeader,
    pub data: Vec<u8>,
    pub header_size: usize,
    pub data_size: usize,
    pub data_bit_start: i32,
    pub sps: Option<Arc<H266RawSPS>>,
    pub pps: Option<Arc<H266RawPPS>>,
    pub ph: Option<Arc<H266RawPictureHeader>>,
}

// ---------------------------------------------------------------------------
// Manual Default impls: every C array is pre-allocated to its VVC_MAX_*
// bound (the C reader av_refstruct_allocz's the whole struct).
// ---------------------------------------------------------------------------

macro_rules! vec0 {
    ($n:expr) => {
        vec![0; $n]
    };
}
macro_rules! vec0_i8 {
    ($n:expr) => {
        vec![0i8; $n]
    };
}
macro_rules! vec0_i16 {
    ($n:expr) => {
        vec![0i16; $n]
    };
}
macro_rules! vec0_u16 {
    ($n:expr) => {
        vec![0u16; $n]
    };
}
macro_rules! vec0_u32 {
    ($n:expr) => {
        vec![0u32; $n]
    };
}
macro_rules! vec0_2d_u8 {
    ($n:expr, $m:expr) => {
        vec![vec![0u8; $m]; $n]
    };
}
macro_rules! vec0_2d_u16 {
    ($n:expr, $m:expr) => {
        vec![vec![0u16; $m]; $n]
    };
}
macro_rules! vec0_2d_u32 {
    ($n:expr, $m:expr) => {
        vec![vec![0u32; $m]; $n]
    };
}
macro_rules! vec0_2d_i8 {
    ($n:expr, $m:expr) => {
        vec![vec![0i8; $m]; $n]
    };
}
macro_rules! vec0_2d_i16 {
    ($n:expr, $m:expr) => {
        vec![vec![0i16; $m]; $n]
    };
}

impl Default for H266GeneralConstraintsInfo {
    fn default() -> Self {
        Self {
            gci_present_flag: 0,
            gci_intra_only_constraint_flag: 0,
            gci_all_layers_independent_constraint_flag: 0,
            gci_one_au_only_constraint_flag: 0,
            gci_sixteen_minus_max_bitdepth_constraint_idc: 0,
            gci_three_minus_max_chroma_format_constraint_idc: 0,
            gci_no_mixed_nalu_types_in_pic_constraint_flag: 0,
            gci_no_trail_constraint_flag: 0,
            gci_no_stsa_constraint_flag: 0,
            gci_no_rasl_constraint_flag: 0,
            gci_no_radl_constraint_flag: 0,
            gci_no_idr_constraint_flag: 0,
            gci_no_cra_constraint_flag: 0,
            gci_no_gdr_constraint_flag: 0,
            gci_no_aps_constraint_flag: 0,
            gci_no_idr_rpl_constraint_flag: 0,
            gci_one_tile_per_pic_constraint_flag: 0,
            gci_pic_header_in_slice_header_constraint_flag: 0,
            gci_one_slice_per_pic_constraint_flag: 0,
            gci_no_rectangular_slice_constraint_flag: 0,
            gci_one_slice_per_subpic_constraint_flag: 0,
            gci_no_subpic_info_constraint_flag: 0,
            gci_three_minus_max_log2_ctu_size_constraint_idc: 0,
            gci_no_partition_constraints_override_constraint_flag: 0,
            gci_no_mtt_constraint_flag: 0,
            gci_no_qtbtt_dual_tree_intra_constraint_flag: 0,
            gci_no_palette_constraint_flag: 0,
            gci_no_ibc_constraint_flag: 0,
            gci_no_isp_constraint_flag: 0,
            gci_no_mrl_constraint_flag: 0,
            gci_no_mip_constraint_flag: 0,
            gci_no_cclm_constraint_flag: 0,
            gci_no_ref_pic_resampling_constraint_flag: 0,
            gci_no_res_change_in_clvs_constraint_flag: 0,
            gci_no_weighted_prediction_constraint_flag: 0,
            gci_no_ref_wraparound_constraint_flag: 0,
            gci_no_temporal_mvp_constraint_flag: 0,
            gci_no_sbtmvp_constraint_flag: 0,
            gci_no_amvr_constraint_flag: 0,
            gci_no_bdof_constraint_flag: 0,
            gci_no_smvd_constraint_flag: 0,
            gci_no_dmvr_constraint_flag: 0,
            gci_no_mmvd_constraint_flag: 0,
            gci_no_affine_motion_constraint_flag: 0,
            gci_no_prof_constraint_flag: 0,
            gci_no_bcw_constraint_flag: 0,
            gci_no_ciip_constraint_flag: 0,
            gci_no_gpm_constraint_flag: 0,
            gci_no_luma_transform_size_64_constraint_flag: 0,
            gci_no_transform_skip_constraint_flag: 0,
            gci_no_bdpcm_constraint_flag: 0,
            gci_no_mts_constraint_flag: 0,
            gci_no_lfnst_constraint_flag: 0,
            gci_no_joint_cbcr_constraint_flag: 0,
            gci_no_sbt_constraint_flag: 0,
            gci_no_act_constraint_flag: 0,
            gci_no_explicit_scaling_list_constraint_flag: 0,
            gci_no_dep_quant_constraint_flag: 0,
            gci_no_sign_data_hiding_constraint_flag: 0,
            gci_no_cu_qp_delta_constraint_flag: 0,
            gci_no_chroma_qp_offset_constraint_flag: 0,
            gci_no_sao_constraint_flag: 0,
            gci_no_alf_constraint_flag: 0,
            gci_no_ccalf_constraint_flag: 0,
            gci_no_lmcs_constraint_flag: 0,
            gci_no_ladf_constraint_flag: 0,
            gci_no_virtual_boundaries_constraint_flag: 0,
            gci_num_additional_bits: 0,
            gci_reserved_bit: vec0!(255),
            gci_all_rap_pictures_constraint_flag: 0,
            gci_no_extended_precision_processing_constraint_flag: 0,
            gci_no_ts_residual_coding_rice_constraint_flag: 0,
            gci_no_rrc_rice_extension_constraint_flag: 0,
            gci_no_persistent_rice_adaptation_constraint_flag: 0,
            gci_no_reverse_last_sig_coeff_constraint_flag: 0,
        }
    }
}

impl Default for H266RawProfileTierLevel {
    fn default() -> Self {
        Self {
            general_profile_idc: 0,
            general_tier_flag: 0,
            general_level_idc: 0,
            ptl_frame_only_constraint_flag: 0,
            ptl_multilayer_enabled_flag: 0,
            general_constraints_info: H266GeneralConstraintsInfo::default(),
            ptl_sublayer_level_present_flag: vec0!(VVC_MAX_SUBLAYERS - 1),
            sublayer_level_idc: vec0!(VVC_MAX_SUBLAYERS - 1),
            ptl_num_sub_profiles: 0,
            general_sub_profile_idc: vec0_u32!(VVC_MAX_SUB_PROFILES),
            ptl_reserved_zero_bit: 0,
        }
    }
}

impl Default for H266DpbParameters {
    fn default() -> Self {
        Self {
            dpb_max_dec_pic_buffering_minus1: vec0!(VVC_MAX_SUBLAYERS),
            dpb_max_num_reorder_pics: vec0!(VVC_MAX_SUBLAYERS),
            dpb_max_latency_increase_plus1: vec0!(VVC_MAX_SUBLAYERS),
        }
    }
}

impl Default for H266RefPicListStruct {
    fn default() -> Self {
        Self {
            num_ref_entries: 0,
            ltrp_in_header_flag: 0,
            inter_layer_ref_pic_flag: vec0!(VVC_MAX_REF_ENTRIES),
            st_ref_pic_flag: vec0!(VVC_MAX_REF_ENTRIES),
            abs_delta_poc_st: vec0!(VVC_MAX_REF_ENTRIES),
            strp_entry_sign_flag: vec0!(VVC_MAX_REF_ENTRIES),
            rpls_poc_lsb_lt: vec0!(VVC_MAX_REF_ENTRIES),
            ilrp_idx: vec0!(VVC_MAX_REF_ENTRIES),
        }
    }
}

impl Default for H266RefPicLists {
    fn default() -> Self {
        Self {
            rpl_sps_flag: vec0!(2),
            rpl_idx: vec0!(2),
            rpl_ref_list: vec![H266RefPicListStruct::default(); 2],
            poc_lsb_lt: vec0_2d_u16!(2, VVC_MAX_REF_ENTRIES),
            delta_poc_msb_cycle_present_flag: vec0_2d_u8!(2, VVC_MAX_REF_ENTRIES),
            delta_poc_msb_cycle_lt: vec0_2d_u16!(2, VVC_MAX_REF_ENTRIES),
        }
    }
}

impl Default for H266RawSubLayerHRDParameters {
    fn default() -> Self {
        Self {
            bit_rate_value_minus1: vec0_2d_u32!(VVC_MAX_SUBLAYERS, VVC_MAX_CPB_CNT),
            cpb_size_value_minus1: vec0_2d_u32!(VVC_MAX_SUBLAYERS, VVC_MAX_CPB_CNT),
            cpb_size_du_value_minus1: vec0_2d_u32!(VVC_MAX_SUBLAYERS, VVC_MAX_CPB_CNT),
            bit_rate_du_value_minus1: vec0_2d_u32!(VVC_MAX_SUBLAYERS, VVC_MAX_CPB_CNT),
            cbr_flag: vec0_2d_u8!(VVC_MAX_SUBLAYERS, VVC_MAX_CPB_CNT),
        }
    }
}

impl Default for H266RawOlsTimingHrdParameters {
    fn default() -> Self {
        Self {
            fixed_pic_rate_general_flag: vec0!(VVC_MAX_SUBLAYERS),
            fixed_pic_rate_within_cvs_flag: vec0!(VVC_MAX_SUBLAYERS),
            elemental_duration_in_tc_minus1: vec0_u16!(VVC_MAX_SUBLAYERS),
            low_delay_hrd_flag: vec0!(VVC_MAX_SUBLAYERS),
            nal_sub_layer_hrd_parameters: H266RawSubLayerHRDParameters::default(),
            vcl_sub_layer_hrd_parameters: H266RawSubLayerHRDParameters::default(),
        }
    }
}

impl Default for H266RawVPS {
    fn default() -> Self {
        Self {
            nal_unit_header: H266RawNALUnitHeader::default(),
            vps_video_parameter_set_id: 0,
            vps_max_layers_minus1: 0,
            vps_max_sublayers_minus1: 0,
            vps_default_ptl_dpb_hrd_max_tid_flag: 0,
            vps_all_independent_layers_flag: 0,
            vps_layer_id: vec0!(VVC_MAX_LAYERS),
            vps_independent_layer_flag: vec0!(VVC_MAX_LAYERS),
            vps_max_tid_ref_present_flag: vec0!(VVC_MAX_LAYERS),
            vps_direct_ref_layer_flag: vec0_2d_u8!(VVC_MAX_LAYERS, VVC_MAX_LAYERS),
            vps_max_tid_il_ref_pics_plus1: vec0_2d_u8!(VVC_MAX_LAYERS, VVC_MAX_LAYERS - 1),
            vps_each_layer_is_an_ols_flag: 0,
            vps_ols_mode_idc: 0,
            vps_num_output_layer_sets_minus2: 0,
            vps_ols_output_layer_flag: vec0_2d_u8!(VVC_MAX_TOTAL_NUM_OLSS, VVC_MAX_LAYERS),
            vps_num_ptls_minus1: 0,
            vps_pt_present_flag: vec0!(VVC_MAX_PTLS),
            vps_ptl_max_tid: vec0!(VVC_MAX_PTLS),
            vps_profile_tier_level: Vec::new(),
            vps_ols_ptl_idx: vec0!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_num_dpb_params_minus1: 0,
            vps_sublayer_dpb_params_present_flag: 0,
            vps_dpb_max_tid: vec0!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_dpb_params: vec![H266DpbParameters::default(); VVC_MAX_TOTAL_NUM_OLSS],
            vps_ols_dpb_pic_width: vec0_u16!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_ols_dpb_pic_height: vec0_u16!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_ols_dpb_chroma_format: vec0!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_ols_dpb_bitdepth_minus8: vec0!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_ols_dpb_params_idx: vec0_u16!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_timing_hrd_params_present_flag: 0,
            vps_general_timing_hrd_parameters: H266RawGeneralTimingHrdParameters::default(),
            vps_sublayer_cpb_params_present_flag: 0,
            vps_num_ols_timing_hrd_params_minus1: 0,
            vps_hrd_max_tid: vec0!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_ols_timing_hrd_parameters: H266RawOlsTimingHrdParameters::default(),
            vps_ols_timing_hrd_idx: vec0!(VVC_MAX_TOTAL_NUM_OLSS),
            vps_extension_flag: 0,
            extension_data: H266RawExtensionData::default(),
        }
    }
}

impl Default for H266RawSPS {
    fn default() -> Self {
        Self {
            nal_unit_header: H266RawNALUnitHeader::default(),
            sps_seq_parameter_set_id: 0,
            sps_video_parameter_set_id: 0,
            sps_max_sublayers_minus1: 0,
            sps_chroma_format_idc: 0,
            sps_log2_ctu_size_minus5: 0,
            sps_ptl_dpb_hrd_params_present_flag: 0,
            profile_tier_level: H266RawProfileTierLevel::default(),
            sps_gdr_enabled_flag: 0,
            sps_ref_pic_resampling_enabled_flag: 0,
            sps_res_change_in_clvs_allowed_flag: 0,
            sps_pic_width_max_in_luma_samples: 0,
            sps_pic_height_max_in_luma_samples: 0,
            sps_conformance_window_flag: 0,
            sps_conf_win_left_offset: 0,
            sps_conf_win_right_offset: 0,
            sps_conf_win_top_offset: 0,
            sps_conf_win_bottom_offset: 0,
            sps_subpic_info_present_flag: 0,
            sps_num_subpics_minus1: 0,
            sps_independent_subpics_flag: 0,
            sps_subpic_same_size_flag: 0,
            sps_subpic_ctu_top_left_x: vec0_u16!(VVC_MAX_SLICES),
            sps_subpic_ctu_top_left_y: vec0_u16!(VVC_MAX_SLICES),
            sps_subpic_width_minus1: vec0_u16!(VVC_MAX_SLICES),
            sps_subpic_height_minus1: vec0_u16!(VVC_MAX_SLICES),
            sps_subpic_treated_as_pic_flag: vec0!(VVC_MAX_SLICES),
            sps_loop_filter_across_subpic_enabled_flag: vec0!(VVC_MAX_SLICES),
            sps_subpic_id_len_minus1: 0,
            sps_subpic_id_mapping_explicitly_signalled_flag: 0,
            sps_subpic_id_mapping_present_flag: 0,
            sps_subpic_id: vec0_u32!(VVC_MAX_SLICES),
            sps_bitdepth_minus8: 0,
            sps_entropy_coding_sync_enabled_flag: 0,
            sps_entry_point_offsets_present_flag: 0,
            sps_log2_max_pic_order_cnt_lsb_minus4: 0,
            sps_poc_msb_cycle_flag: 0,
            sps_poc_msb_cycle_len_minus1: 0,
            sps_num_extra_ph_bytes: 0,
            sps_extra_ph_bit_present_flag: vec0!(16),
            sps_num_extra_sh_bytes: 0,
            sps_extra_sh_bit_present_flag: vec0!(16),
            sps_sublayer_dpb_params_flag: 0,
            sps_dpb_params: H266DpbParameters::default(),
            sps_log2_min_luma_coding_block_size_minus2: 0,
            sps_partition_constraints_override_enabled_flag: 0,
            sps_log2_diff_min_qt_min_cb_intra_slice_luma: 0,
            sps_max_mtt_hierarchy_depth_intra_slice_luma: 0,
            sps_log2_diff_max_bt_min_qt_intra_slice_luma: 0,
            sps_log2_diff_max_tt_min_qt_intra_slice_luma: 0,
            sps_qtbtt_dual_tree_intra_flag: 0,
            sps_log2_diff_min_qt_min_cb_intra_slice_chroma: 0,
            sps_max_mtt_hierarchy_depth_intra_slice_chroma: 0,
            sps_log2_diff_max_bt_min_qt_intra_slice_chroma: 0,
            sps_log2_diff_max_tt_min_qt_intra_slice_chroma: 0,
            sps_log2_diff_min_qt_min_cb_inter_slice: 0,
            sps_max_mtt_hierarchy_depth_inter_slice: 0,
            sps_log2_diff_max_bt_min_qt_inter_slice: 0,
            sps_log2_diff_max_tt_min_qt_inter_slice: 0,
            sps_max_luma_transform_size_64_flag: 0,
            sps_transform_skip_enabled_flag: 0,
            sps_log2_transform_skip_max_size_minus2: 0,
            sps_bdpcm_enabled_flag: 0,
            sps_mts_enabled_flag: 0,
            sps_explicit_mts_intra_enabled_flag: 0,
            sps_explicit_mts_inter_enabled_flag: 0,
            sps_lfnst_enabled_flag: 0,
            sps_joint_cbcr_enabled_flag: 0,
            sps_same_qp_table_for_chroma_flag: 0,
            sps_qp_table_start_minus26: vec0_i8!(VVC_MAX_SAMPLE_ARRAYS),
            sps_num_points_in_qp_table_minus1: vec0!(VVC_MAX_SAMPLE_ARRAYS),
            sps_delta_qp_in_val_minus1: vec0_2d_u8!(VVC_MAX_SAMPLE_ARRAYS, VVC_MAX_POINTS_IN_QP_TABLE),
            sps_delta_qp_diff_val: vec0_2d_u8!(VVC_MAX_SAMPLE_ARRAYS, VVC_MAX_POINTS_IN_QP_TABLE),
            sps_sao_enabled_flag: 0,
            sps_alf_enabled_flag: 0,
            sps_ccalf_enabled_flag: 0,
            sps_lmcs_enabled_flag: 0,
            sps_weighted_pred_flag: 0,
            sps_weighted_bipred_flag: 0,
            sps_long_term_ref_pics_flag: 0,
            sps_inter_layer_prediction_enabled_flag: 0,
            sps_idr_rpl_present_flag: 0,
            sps_rpl1_same_as_rpl0_flag: 0,
            sps_num_ref_pic_lists: vec0!(2),
            sps_ref_pic_list_struct: vec![vec![H266RefPicListStruct::default(); VVC_MAX_REF_PIC_LISTS]; 2],
            sps_ref_wraparound_enabled_flag: 0,
            sps_temporal_mvp_enabled_flag: 0,
            sps_sbtmvp_enabled_flag: 0,
            sps_amvr_enabled_flag: 0,
            sps_bdof_enabled_flag: 0,
            sps_bdof_control_present_in_ph_flag: 0,
            sps_smvd_enabled_flag: 0,
            sps_dmvr_enabled_flag: 0,
            sps_dmvr_control_present_in_ph_flag: 0,
            sps_mmvd_enabled_flag: 0,
            sps_mmvd_fullpel_only_enabled_flag: 0,
            sps_six_minus_max_num_merge_cand: 0,
            sps_sbt_enabled_flag: 0,
            sps_affine_enabled_flag: 0,
            sps_five_minus_max_num_subblock_merge_cand: 0,
            sps_6param_affine_enabled_flag: 0,
            sps_affine_amvr_enabled_flag: 0,
            sps_affine_prof_enabled_flag: 0,
            sps_prof_control_present_in_ph_flag: 0,
            sps_bcw_enabled_flag: 0,
            sps_ciip_enabled_flag: 0,
            sps_gpm_enabled_flag: 0,
            sps_max_num_merge_cand_minus_max_num_gpm_cand: 0,
            sps_log2_parallel_merge_level_minus2: 0,
            sps_isp_enabled_flag: 0,
            sps_mrl_enabled_flag: 0,
            sps_mip_enabled_flag: 0,
            sps_cclm_enabled_flag: 0,
            sps_chroma_horizontal_collocated_flag: 0,
            sps_chroma_vertical_collocated_flag: 0,
            sps_palette_enabled_flag: 0,
            sps_act_enabled_flag: 0,
            sps_min_qp_prime_ts: 0,
            sps_ibc_enabled_flag: 0,
            sps_six_minus_max_num_ibc_merge_cand: 0,
            sps_ladf_enabled_flag: 0,
            sps_num_ladf_intervals_minus2: 0,
            sps_ladf_lowest_interval_qp_offset: 0,
            sps_ladf_qp_offset: vec0_i8!(4),
            sps_ladf_delta_threshold_minus1: vec0_u16!(4),
            sps_explicit_scaling_list_enabled_flag: 0,
            sps_scaling_matrix_for_lfnst_disabled_flag: 0,
            sps_scaling_matrix_for_alternative_colour_space_disabled_flag: 0,
            sps_scaling_matrix_designated_colour_space_flag: 0,
            sps_dep_quant_enabled_flag: 0,
            sps_sign_data_hiding_enabled_flag: 0,
            sps_virtual_boundaries_enabled_flag: 0,
            sps_virtual_boundaries_present_flag: 0,
            sps_num_ver_virtual_boundaries: 0,
            sps_virtual_boundary_pos_x_minus1: vec0_u16!(VVC_MAX_VBS),
            sps_num_hor_virtual_boundaries: 0,
            sps_virtual_boundary_pos_y_minus1: vec0_u16!(VVC_MAX_VBS),
            sps_timing_hrd_params_present_flag: 0,
            sps_sublayer_cpb_params_present_flag: 0,
            sps_general_timing_hrd_parameters: H266RawGeneralTimingHrdParameters::default(),
            sps_ols_timing_hrd_parameters: H266RawOlsTimingHrdParameters::default(),
            sps_field_seq_flag: 0,
            sps_vui_parameters_present_flag: 0,
            sps_vui_payload_size_minus1: 0,
            vui: H266RawVUI::default(),
            sps_extension_flag: 0,
            sps_range_extension_flag: 0,
            sps_extension_7bits: 0,
            sps_extended_precision_flag: 0,
            sps_ts_residual_coding_rice_present_in_sh_flag: 0,
            sps_rrc_rice_extension_flag: 0,
            sps_persistent_rice_adaptation_enabled_flag: 0,
            sps_reverse_last_sig_coeff_enabled_flag: 0,
            extension_data: H266RawExtensionData::default(),
        }
    }
}

impl Default for H266RawPPS {
    fn default() -> Self {
        Self {
            nal_unit_header: H266RawNALUnitHeader::default(),
            pps_pic_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            pps_mixed_nalu_types_in_pic_flag: 0,
            pps_pic_width_in_luma_samples: 0,
            pps_pic_height_in_luma_samples: 0,
            pps_conformance_window_flag: 0,
            pps_conf_win_left_offset: 0,
            pps_conf_win_right_offset: 0,
            pps_conf_win_top_offset: 0,
            pps_conf_win_bottom_offset: 0,
            pps_scaling_window_explicit_signalling_flag: 0,
            pps_scaling_win_left_offset: 0,
            pps_scaling_win_right_offset: 0,
            pps_scaling_win_top_offset: 0,
            pps_scaling_win_bottom_offset: 0,
            pps_output_flag_present_flag: 0,
            pps_no_pic_partition_flag: 0,
            pps_subpic_id_mapping_present_flag: 0,
            pps_num_subpics_minus1: 0,
            pps_subpic_id_len_minus1: 0,
            pps_subpic_id: vec0_u16!(VVC_MAX_SLICES),
            pps_log2_ctu_size_minus5: 0,
            pps_num_exp_tile_columns_minus1: 0,
            pps_num_exp_tile_rows_minus1: 0,
            pps_tile_column_width_minus1: vec0_u16!(VVC_MAX_TILE_COLUMNS),
            pps_tile_row_height_minus1: vec0_u16!(VVC_MAX_TILE_ROWS),
            pps_loop_filter_across_tiles_enabled_flag: 0,
            pps_rect_slice_flag: 0,
            pps_single_slice_per_subpic_flag: 0,
            pps_num_slices_in_pic_minus1: 0,
            pps_tile_idx_delta_present_flag: 0,
            pps_slice_width_in_tiles_minus1: vec0_u16!(VVC_MAX_SLICES),
            pps_slice_height_in_tiles_minus1: vec0_u16!(VVC_MAX_SLICES),
            pps_num_exp_slices_in_tile: vec0_u16!(VVC_MAX_SLICES),
            pps_exp_slice_height_in_ctus_minus1: vec0_u16!(VVC_MAX_SLICES),
            pps_tile_idx_delta_val: vec0_i16!(VVC_MAX_SLICES),
            pps_loop_filter_across_slices_enabled_flag: 0,
            pps_cabac_init_present_flag: 0,
            pps_num_ref_idx_default_active_minus1: vec0!(2),
            pps_rpl1_idx_present_flag: 0,
            pps_weighted_pred_flag: 0,
            pps_weighted_bipred_flag: 0,
            pps_ref_wraparound_enabled_flag: 0,
            pps_pic_width_minus_wraparound_offset: 0,
            pps_init_qp_minus26: 0,
            pps_cu_qp_delta_enabled_flag: 0,
            pps_chroma_tool_offsets_present_flag: 0,
            pps_cb_qp_offset: 0,
            pps_cr_qp_offset: 0,
            pps_joint_cbcr_qp_offset_present_flag: 0,
            pps_joint_cbcr_qp_offset_value: 0,
            pps_slice_chroma_qp_offsets_present_flag: 0,
            pps_cu_chroma_qp_offset_list_enabled_flag: 0,
            pps_chroma_qp_offset_list_len_minus1: 0,
            pps_cb_qp_offset_list: vec0_i8!(6),
            pps_cr_qp_offset_list: vec0_i8!(6),
            pps_joint_cbcr_qp_offset_list: vec0_i8!(6),
            pps_deblocking_filter_control_present_flag: 0,
            pps_deblocking_filter_override_enabled_flag: 0,
            pps_deblocking_filter_disabled_flag: 0,
            pps_dbf_info_in_ph_flag: 0,
            pps_luma_beta_offset_div2: 0,
            pps_luma_tc_offset_div2: 0,
            pps_cb_beta_offset_div2: 0,
            pps_cb_tc_offset_div2: 0,
            pps_cr_beta_offset_div2: 0,
            pps_cr_tc_offset_div2: 0,
            pps_rpl_info_in_ph_flag: 0,
            pps_sao_info_in_ph_flag: 0,
            pps_alf_info_in_ph_flag: 0,
            pps_wp_info_in_ph_flag: 0,
            pps_qp_delta_info_in_ph_flag: 0,
            pps_picture_header_extension_present_flag: 0,
            pps_slice_header_extension_present_flag: 0,
            pps_extension_flag: 0,
            extension_data: H266RawExtensionData::default(),
            num_tile_columns: 0,
            num_tile_rows: 0,
            num_tiles_in_pic: 0,
            slice_height_in_ctus: vec0_u16!(VVC_MAX_SLICES),
            num_slices_in_subpic: vec0_u16!(VVC_MAX_SLICES),
            sub_pic_id_val: vec0_u16!(VVC_MAX_SLICES),
            col_width_val: vec0_u16!(VVC_MAX_TILE_COLUMNS),
            row_height_val: vec0_u16!(VVC_MAX_TILE_ROWS),
            slice_top_left_tile_idx: vec0_u16!(VVC_MAX_SLICES),
            num_slices_in_tile: vec0_u16!(VVC_MAX_SLICES),
        }
    }
}

impl Default for H266RawPredWeightTable {
    fn default() -> Self {
        Self {
            luma_log2_weight_denom: 0,
            delta_chroma_log2_weight_denom: 0,
            num_l0_weights: 0,
            luma_weight_l0_flag: vec0!(15),
            chroma_weight_l0_flag: vec0!(15),
            delta_luma_weight_l0: vec0_i8!(15),
            luma_offset_l0: vec0_i8!(15),
            delta_chroma_weight_l0: vec0_2d_i8!(15, 2),
            delta_chroma_offset_l0: vec0_2d_i16!(15, 2),
            num_l1_weights: 0,
            luma_weight_l1_flag: vec0!(15),
            chroma_weight_l1_flag: vec0!(15),
            delta_luma_weight_l1: vec0_i8!(15),
            luma_offset_l1: vec0_i8!(15),
            delta_chroma_weight_l1: vec0_2d_i8!(15, 2),
            delta_chroma_offset_l1: vec0_2d_i16!(15, 2),
            num_weights_l0: 0,
            num_weights_l1: 0,
        }
    }
}

impl Default for H266RawPictureHeader {
    fn default() -> Self {
        Self {
            ph_gdr_or_irap_pic_flag: 0,
            ph_non_ref_pic_flag: 0,
            ph_gdr_pic_flag: 0,
            ph_inter_slice_allowed_flag: 0,
            ph_intra_slice_allowed_flag: 0,
            ph_pic_parameter_set_id: 0,
            ph_pic_order_cnt_lsb: 0,
            ph_recovery_poc_cnt: 0,
            ph_extra_bit: vec0!(16),
            ph_poc_msb_cycle_present_flag: 0,
            ph_poc_msb_cycle_val: 0,
            ph_alf_enabled_flag: 0,
            ph_num_alf_aps_ids_luma: 0,
            ph_alf_aps_id_luma: vec0!(8),
            ph_alf_cb_enabled_flag: 0,
            ph_alf_cr_enabled_flag: 0,
            ph_alf_aps_id_chroma: 0,
            ph_alf_cc_cb_enabled_flag: 0,
            ph_alf_cc_cb_aps_id: 0,
            ph_alf_cc_cr_enabled_flag: 0,
            ph_alf_cc_cr_aps_id: 0,
            ph_lmcs_enabled_flag: 0,
            ph_lmcs_aps_id: 0,
            ph_chroma_residual_scale_flag: 0,
            ph_explicit_scaling_list_enabled_flag: 0,
            ph_scaling_list_aps_id: 0,
            ph_virtual_boundaries_present_flag: 0,
            ph_num_ver_virtual_boundaries: 0,
            ph_virtual_boundary_pos_x_minus1: vec0_u16!(VVC_MAX_VBS),
            ph_num_hor_virtual_boundaries: 0,
            ph_virtual_boundary_pos_y_minus1: vec0_u16!(VVC_MAX_VBS),
            ph_pic_output_flag: 0,
            ph_ref_pic_lists: H266RefPicLists::default(),
            ph_partition_constraints_override_flag: 0,
            ph_log2_diff_min_qt_min_cb_intra_slice_luma: 0,
            ph_max_mtt_hierarchy_depth_intra_slice_luma: 0,
            ph_log2_diff_max_bt_min_qt_intra_slice_luma: 0,
            ph_log2_diff_max_tt_min_qt_intra_slice_luma: 0,
            ph_log2_diff_min_qt_min_cb_intra_slice_chroma: 0,
            ph_max_mtt_hierarchy_depth_intra_slice_chroma: 0,
            ph_log2_diff_max_bt_min_qt_intra_slice_chroma: 0,
            ph_log2_diff_max_tt_min_qt_intra_slice_chroma: 0,
            ph_cu_qp_delta_subdiv_intra_slice: 0,
            ph_cu_chroma_qp_offset_subdiv_intra_slice: 0,
            ph_log2_diff_min_qt_min_cb_inter_slice: 0,
            ph_max_mtt_hierarchy_depth_inter_slice: 0,
            ph_log2_diff_max_bt_min_qt_inter_slice: 0,
            ph_log2_diff_max_tt_min_qt_inter_slice: 0,
            ph_cu_qp_delta_subdiv_inter_slice: 0,
            ph_cu_chroma_qp_offset_subdiv_inter_slice: 0,
            ph_temporal_mvp_enabled_flag: 0,
            ph_collocated_from_l0_flag: 0,
            ph_collocated_ref_idx: 0,
            ph_mmvd_fullpel_only_flag: 0,
            ph_mvd_l1_zero_flag: 0,
            ph_bdof_disabled_flag: 0,
            ph_dmvr_disabled_flag: 0,
            ph_prof_disabled_flag: 0,
            ph_pred_weight_table: H266RawPredWeightTable::default(),
            ph_qp_delta: 0,
            ph_joint_cbcr_sign_flag: 0,
            ph_sao_luma_enabled_flag: 0,
            ph_sao_chroma_enabled_flag: 0,
            ph_deblocking_params_present_flag: 0,
            ph_deblocking_filter_disabled_flag: 0,
            ph_luma_beta_offset_div2: 0,
            ph_luma_tc_offset_div2: 0,
            ph_cb_beta_offset_div2: 0,
            ph_cb_tc_offset_div2: 0,
            ph_cr_beta_offset_div2: 0,
            ph_cr_tc_offset_div2: 0,
            ph_extension_length: 0,
            ph_extension_data_byte: vec0!(256),
        }
    }
}

impl Default for H266RawSliceHeader {
    fn default() -> Self {
        Self {
            nal_unit_header: H266RawNALUnitHeader::default(),
            sh_picture_header_in_slice_header_flag: 0,
            sh_picture_header: H266RawPictureHeader::default(),
            sh_subpic_id: 0,
            sh_slice_address: 0,
            sh_extra_bit: vec0!(16),
            sh_num_tiles_in_slice_minus1: 0,
            sh_slice_type: 0,
            sh_no_output_of_prior_pics_flag: 0,
            sh_alf_enabled_flag: 0,
            sh_num_alf_aps_ids_luma: 0,
            sh_alf_aps_id_luma: vec0!(8),
            sh_alf_cb_enabled_flag: 0,
            sh_alf_cr_enabled_flag: 0,
            sh_alf_aps_id_chroma: 0,
            sh_alf_cc_cb_enabled_flag: 0,
            sh_alf_cc_cb_aps_id: 0,
            sh_alf_cc_cr_enabled_flag: 0,
            sh_alf_cc_cr_aps_id: 0,
            sh_lmcs_used_flag: 0,
            sh_explicit_scaling_list_used_flag: 0,
            sh_ref_pic_lists: H266RefPicLists::default(),
            sh_num_ref_idx_active_override_flag: 0,
            sh_num_ref_idx_active_minus1: vec0!(2),
            sh_cabac_init_flag: 0,
            sh_collocated_from_l0_flag: 0,
            sh_collocated_ref_idx: 0,
            sh_pred_weight_table: H266RawPredWeightTable::default(),
            sh_qp_delta: 0,
            sh_cb_qp_offset: 0,
            sh_cr_qp_offset: 0,
            sh_joint_cbcr_qp_offset: 0,
            sh_cu_chroma_qp_offset_enabled_flag: 0,
            sh_sao_luma_used_flag: 0,
            sh_sao_chroma_used_flag: 0,
            sh_deblocking_params_present_flag: 0,
            sh_deblocking_filter_disabled_flag: 0,
            sh_luma_beta_offset_div2: 0,
            sh_luma_tc_offset_div2: 0,
            sh_cb_beta_offset_div2: 0,
            sh_cb_tc_offset_div2: 0,
            sh_cr_beta_offset_div2: 0,
            sh_cr_tc_offset_div2: 0,
            sh_dep_quant_used_flag: 0,
            sh_sign_data_hiding_used_flag: 0,
            sh_ts_residual_coding_disabled_flag: 0,
            sh_ts_residual_coding_rice_idx_minus1: 0,
            sh_reverse_last_sig_coeff_flag: 0,
            sh_slice_header_extension_length: 0,
            sh_slice_header_extension_data_byte: vec0!(256),
            sh_entry_offset_len_minus1: 0,
            sh_entry_point_offset_minus1: vec0_u32!(VVC_MAX_ENTRY_POINTS),
            curr_subpic_idx: 0,
            num_entry_points: 0,
            num_ref_idx_active: vec0!(2),
        }
    }
}

// ---------------------------------------------------------------------------
// cbs.h / cbs_h266.h — the content enum and the H.266-specialized context.
// ---------------------------------------------------------------------------

/// Decomposed unit content (`unit->content` / `content_ref`).  C's
/// refcounted content is an `Arc`; the parameter-set slots share it.
#[derive(Debug, Clone)]
pub enum H266Content {
    Vps(Arc<H266RawVPS>),
    Sps(Arc<H266RawSPS>),
    Pps(Arc<H266RawPPS>),
    /// A PH NAL unit's picture header (C `H266RawPH.ph_picture_header`; the
    /// NAL header is discarded — the parser never reads it).
    Ph(Arc<H266RawPictureHeader>),
    Slice(Arc<H266RawSlice>),
    Aud(Arc<H266RawAUD>),
}

impl H266Content {
    /// Zero-initialized content for a unit type, or None where C's
    /// `cbs_find_unit_type_desc` returns NULL (AVERROR_ENOSYS).  Only the
    /// types in `decompose_unit_types[]` are ever requested.
    fn for_type(type_: u32) -> Option<H266Content> {
        match type_ {
            VVC_VPS_NUT => Some(H266Content::Vps(Arc::new(H266RawVPS::default()))),
            VVC_SPS_NUT => Some(H266Content::Sps(Arc::new(H266RawSPS::default()))),
            VVC_PPS_NUT => Some(H266Content::Pps(Arc::new(H266RawPPS::default()))),
            VVC_PH_NUT => Some(H266Content::Ph(Arc::new(H266RawPictureHeader::default()))),
            VVC_AUD_NUT => Some(H266Content::Aud(Arc::new(H266RawAUD::default()))),
            VVC_TRAIL_NUT
            | VVC_STSA_NUT
            | VVC_RADL_NUT
            | VVC_RASL_NUT
            | VVC_IDR_W_RADL
            | VVC_IDR_N_LP
            | VVC_CRA_NUT
            | VVC_GDR_NUT => Some(H266Content::Slice(Arc::new(H266RawSlice::default()))),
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
    pub content: Option<H266Content>,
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

/// `CodedBitstreamH266Context` (cbs_h266.h).
#[derive(Debug, Clone)]
pub struct CodedBitstreamH266Context {
    pub common: CodedBitstreamH2645Context,
    pub vps: [Option<Arc<H266RawVPS>>; VVC_MAX_VPS_COUNT],
    pub sps: [Option<Arc<H266RawSPS>>; VVC_MAX_SPS_COUNT],
    pub pps: [Option<Arc<H266RawPPS>>; VVC_MAX_PPS_COUNT],
    pub ph: Option<Arc<H266RawPictureHeader>>,
}

impl Default for CodedBitstreamH266Context {
    fn default() -> Self {
        Self {
            common: Default::default(),
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            ph: None,
        }
    }
}

/// `CodedBitstreamContext` (cbs.h), H.266-specialized: the C `void
/// *priv_data` is the concrete [`CodedBitstreamH266Context`] and `codec` is
/// fixed to `ff_cbs_type_h266`.
#[derive(Debug, Default)]
pub struct CodedBitstreamContext {
    /// C `void *log_ctx` — not modelled (av_log receives None).
    pub log_ctx: Option<Box<dyn std::any::Any + Send + Sync>>,
    pub decompose_unit_types: Option<Vec<u32>>,
    pub trace_enable: bool,
    pub trace_level: i32,
    pub priv_data: CodedBitstreamH266Context,
    pub write_buffer: Vec<u8>,
    pub write_buffer_size: usize,
}

// ---------------------------------------------------------------------------
// cbs.c / cbs_h2645.c — low-level syntax-element read helpers.
// ---------------------------------------------------------------------------

/// `ff_cbs_read_unsigned` (cbs.c).  Ranges arrive as i64 so that C's
/// uint32_t/int32_t range expressions (including `UINT32_MAX`) transcribe
/// without literal-inference ambiguity; they are truncated to the C width
/// inside, exactly like the C uint32_t parameters.
pub fn cbs_read_unsigned(
    _ctx: &CodedBitstreamContext,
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

/// `ff_cbs_read_signed` (cbs.c).
pub fn cbs_read_signed(
    _ctx: &CodedBitstreamContext,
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

/// `ff_cbs_read_ue_golomb` (cbs_h2645.c).
pub fn ff_cbs_read_ue_golomb(
    _ctx: &CodedBitstreamContext,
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
    _ctx: &CodedBitstreamContext,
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
    if gbc.show_bits(bits_left) & max_uint_bits(bits_left - 1) as u32 != 0 {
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
            || gbc.show_bits(bits_left) & max_uint_bits(bits_left - 1) as u32 != 0)
}

// ---------------------------------------------------------------------------
// Syntax-element macros (read direction only).  Subscript arguments of the
// C `us`/`ubs`/`flags`/... macros only feed tracing and are dropped.
// ---------------------------------------------------------------------------

macro_rules! xu {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: u32 = cbs_read_unsigned($ctx, $rw, $width, $name, ($rmin) as i64, ($rmax) as i64)?;
        $var = value as _;
    }};
}

macro_rules! xue {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: u32 = ff_cbs_read_ue_golomb($ctx, $rw, $name, ($rmin) as i64, ($rmax) as i64)?;
        $var = value as _;
    }};
}

macro_rules! xi {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: i32 = cbs_read_signed($ctx, $rw, $width, $name, ($rmin) as i32, ($rmax) as i32)?;
        $var = value as _;
    }};
}

macro_rules! xse {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {{
        let value: i32 = ff_cbs_read_se_golomb($ctx, $rw, $name, ($rmin) as i32, ($rmax) as i32)?;
        $var = value as _;
    }};
}

macro_rules! ub {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = cbs_read_simple_unsigned($ctx, $rw, $width, $name)?;
        $var = value as _;
    }};
}

// u(width, name, range_min, range_max) == xu(..., 0, )
macro_rules! u {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xu!($ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
}

// ue(name, range_min, range_max) == xue(..., 0, )
macro_rules! ue {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xue!($ctx, $rw, $name, $var, $rmin, $rmax)
    };
}

// i(width, name, range_min, range_max) == xi(..., 0, )
macro_rules! i {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xi!($ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
}

// ib(width, name) == xi(width, name, MIN_INT_BITS(width), MAX_INT_BITS(width), 0, )
macro_rules! ib {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {
        xi!($ctx, $rw, ($width) as i32, $name, $var, min_int_bits(($width) as i32), max_int_bits(($width) as i32))
    };
}

// se(name, range_min, range_max) == xse(..., 0, )
macro_rules! se {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xse!($ctx, $rw, $name, $var, $rmin, $rmax)
    };
}

// flag(name) == ub(1, name)
macro_rules! flag {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr) => {
        ub!($ctx, $rw, 1, $name, $var)
    };
}

// us(width, name, range_min, range_max)
macro_rules! us {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xu!($ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
}

// ubs(width, name) == xu(width, name, 0, MAX_UINT_BITS(width))
macro_rules! ubs {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {
        xu!($ctx, $rw, $width, $name, $var, 0, max_uint_bits($width))
    };
}

// flags(name) == xu(1, name, 0, 1)
macro_rules! flags {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr) => {
        xu!($ctx, $rw, 1, $name, $var, 0, 1)
    };
}

// ues(name, range_min, range_max)
macro_rules! ues {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xue!($ctx, $rw, $name, $var, $rmin, $rmax)
    };
}

// is(width, name, range_min, range_max)
macro_rules! is {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xi!($ctx, $rw, $width, $name, $var, $rmin, $rmax)
    };
}

// ibs(width, name) == xi(width, name, MIN_INT_BITS, MAX_INT_BITS)
macro_rules! ibs {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {
        xi!($ctx, $rw, ($width) as i32, $name, $var, min_int_bits(($width) as i32), max_int_bits(($width) as i32))
    };
}

// ses(name, range_min, range_max)
macro_rules! ses {
    ($ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xse!($ctx, $rw, $name, $var, $rmin, $rmax)
    };
}

// fixed(width, name, value)
macro_rules! fixed {
    ($ctx:expr, $rw:expr, $width:expr, $name:expr, $value:expr) => {{
        let fixed_value: u32;
        xu!($ctx, $rw, $width, $name, fixed_value, $value, $value);
        let _ = fixed_value;
    }};
}

// infer(name, value): read assigns.
macro_rules! infer {
    ($var:expr, $value:expr) => {
        $var = $value as _;
    };
}

// HEADER(name)
macro_rules! header {
    ($ctx:expr, $name:expr) => {
        ff_cbs_trace_header($ctx, $name)
    };
}

// ---------------------------------------------------------------------------
// h2645_parse.h — shared H.264/H.265/VVC NAL parsing structures.
//
// Mirrors rustmpeg-format-core::h2645_parse (the project's literal port of
// h2645_parse.c), re-rooted on rustmpeg-bitstream's GetBitContext.
// ---------------------------------------------------------------------------

/// `H2645NAL` (h2645_parse.h).  C `data` / `raw_data` are owned copies.
#[derive(Debug, Clone, Default)]
pub struct H2645Nal {
    pub data: Vec<u8>,
    pub size: i32,
    pub size_bits: i32,
    pub raw_data: Vec<u8>,
    pub raw_size: i32,
    pub type_: i32,
    pub ref_idc: i32,
    pub temporal_id: i32,
    pub nuh_layer_id: i32,
    pub skipped_bytes: i32,
    pub skipped_bytes_pos_size: i32,
    pub skipped_bytes_pos: Vec<i32>,
}

/// `H2645RBSP` (h2645_parse.h).  C appends all unescaped NALs to one shared
/// rbsp_buffer; the Rust port gives each NAL its own buffer, so only the size
/// bookkeeping is kept (observably equivalent).
#[derive(Debug, Clone, Default)]
pub struct H2645Rbsp {
    pub rbsp_buffer: Vec<u8>,
    pub rbsp_buffer_alloc_size: i32,
    pub rbsp_buffer_size: i32,
}

/// `H2645Packet` (h2645_parse.h).
#[derive(Debug, Clone, Default)]
pub struct H2645Packet {
    pub nals: Vec<H2645Nal>,
    pub rbsp: H2645Rbsp,
    pub nb_nals: i32,
    pub nals_allocated: i32,
    pub nal_buffer_size: u32,
}

/// Zero-padded byte access (the C `AV_INPUT_BUFFER_PADDING_SIZE` padding).
fn at(src: &[u8], i: i64) -> u8 {
    if i < 0 {
        return 0;
    }
    src.get(i as usize).copied().unwrap_or(0)
}

/// `AV_RN64` (native unaligned 64-bit read), zero-padded past the end.
fn rn64(src: &[u8], i: i64) -> u64 {
    let mut b = [0u8; 8];
    for k in 0..8 {
        b[k] = at(src, i + k as i64);
    }
    u64::from_le_bytes(b)
}

/// `ff_h2645_extract_rbsp()` (h2645_parse.c): unescape emulation-prevention
/// bytes.  The C HAVE_FAST_UNALIGNED && HAVE_FAST_64BIT word-at-a-time path
/// (what x86 builds use).  Returns the number of raw bytes consumed (`si`).
pub fn ff_h2645_extract_rbsp(
    src: &[u8],
    length: i32,
    rbsp: &mut H2645Rbsp,
    nal: &mut H2645Nal,
    small_padding: bool,
) -> Result<i32, i32> {
    let mut length = length;
    nal.skipped_bytes = 0;

    // The C HAVE_FAST_UNALIGNED && HAVE_FAST_64BIT path.
    let mut i: i64 = 0;
    while i + 1 < i64::from(length) {
        let v = rn64(src, i);
        if ((!v & v.wrapping_sub(0x0100_0100_0100_0101)) & 0x8000_8000_8000_8080) == 0 {
            i += 9;
            continue;
        }
        // FIND_FIRST_ZERO
        if i > 0 && at(src, i) == 0 {
            i -= 1;
        }
        while at(src, i) != 0 {
            i += 1;
        }
        // STARTCODE_TEST
        if i + 2 < i64::from(length)
            && at(src, i + 1) == 0
            && (at(src, i + 2) == 3 || at(src, i + 2) == 1)
        {
            if at(src, i + 2) == 1 {
                // startcode, so we must be past the end
                length = i as i32;
            }
            break;
        }
        i -= 7;
        i += 9;
    }

    if i >= i64::from(length) - 1 && small_padding {
        // no escaped 0
        nal.data = src[..length as usize].to_vec();
        nal.raw_data = nal.data.clone();
        nal.size = length;
        nal.raw_size = length;
        return Ok(length);
    } else if i > i64::from(length) {
        i = i64::from(length);
    }

    // Ensure the rbsp buffer has room (alloc_rbsp_buffer is called by the
    // packet split; here we just grow defensively).
    let need = rbsp.rbsp_buffer_size as i64 + i + i64::from(AV_INPUT_BUFFER_PADDING_SIZE as u32);
    if need > rbsp.rbsp_buffer.len() as i64 {
        rbsp.rbsp_buffer.resize(need.max(0) as usize, 0);
    }

    let dst_off = rbsp.rbsp_buffer_size as usize;
    let i_usize = i as usize;
    rbsp.rbsp_buffer[dst_off..dst_off + i_usize].copy_from_slice(&src[..i_usize]);
    let mut di = i_usize;
    let mut si = i_usize;
    let len = length as usize;

    // The C `goto nsc` skips the tail `while (si < length)` copy when a
    // start code is found; the labeled block reproduces that.
    'nsc: {
        while si + 2 < len {
            // remove escapes (very rare 1:2^22)
            if src[si + 2] > 3 {
                rbsp.rbsp_buffer[dst_off + di] = src[si];
                di += 1;
                si += 1;
                rbsp.rbsp_buffer[dst_off + di] = src[si];
                di += 1;
                si += 1;
            } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
                if src[si + 2] == 3 {
                    // escape
                    rbsp.rbsp_buffer[dst_off + di] = 0;
                    di += 1;
                    rbsp.rbsp_buffer[dst_off + di] = 0;
                    di += 1;
                    si += 3;

                    if !nal.skipped_bytes_pos.is_empty() {
                        nal.skipped_bytes += 1;
                        if nal.skipped_bytes_pos.len() < nal.skipped_bytes as usize {
                            nal.skipped_bytes_pos_size *= 2;
                            nal.skipped_bytes_pos
                                .resize(nal.skipped_bytes_pos_size.max(0) as usize, 0);
                        }
                        nal.skipped_bytes_pos[nal.skipped_bytes as usize - 1] = di as i32 - 1;
                    }
                    continue;
                } else {
                    // next start code
                    break 'nsc;
                }
            } else {
                rbsp.rbsp_buffer[dst_off + di] = src[si];
                di += 1;
                si += 1;
            }
        }
        while si < len {
            rbsp.rbsp_buffer[dst_off + di] = src[si];
            di += 1;
            si += 1;
        }
    }

    // memset(dst + di, 0, AV_INPUT_BUFFER_PADDING_SIZE)
    let pad = AV_INPUT_BUFFER_PADDING_SIZE as usize;
    let pad_start = dst_off + di;
    let pad_end = (pad_start + pad).min(rbsp.rbsp_buffer.len());
    for b in &mut rbsp.rbsp_buffer[pad_start..pad_end] {
        *b = 0;
    }

    nal.data = rbsp.rbsp_buffer[dst_off..dst_off + di].to_vec();
    nal.size = di as i32;
    nal.raw_data = src[..si].to_vec();
    nal.raw_size = si as i32;
    rbsp.rbsp_buffer_size += si as i32;

    Ok(si as i32)
}

/// `get_bit_length()` (h2645_parse.c).
fn get_bit_length(nal: &H2645Nal, min_size: i32, skip_trailing_zeros: bool) -> Result<i32, i32> {
    let mut size = nal.size;
    let mut trailing_padding = 0;

    if skip_trailing_zeros {
        while size > 0 && nal.data[(size - 1) as usize] == 0 {
            size -= 1;
        }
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
        // remove the stop bit and following trailing zeros,
        // or nothing for damaged bitstreams
        if v != 0 {
            trailing_padding = ff_ctz_u8(v) + 1;
        }
    }

    if size > i32::MAX / 8 {
        return Err(averror(34)); // AVERROR(ERANGE)
    }
    size *= 8;

    Ok(size - trailing_padding)
}

/// `vvc_parse_nal_header()` (h2645_parse.c).
fn vvc_parse_nal_header(nal: &mut H2645Nal) -> Result<(), i32> {
    let mut gb = GetBitContext::init_get_bits(&nal.data);

    if gb.get_bits1() != 0 {
        // forbidden_zero_bit
        return Err(AVERROR_INVALIDDATA);
    }

    gb.skip_bits1(); // nuh_reserved_zero_bit

    nal.nuh_layer_id = gb.get_bits(6) as i32;
    nal.type_ = gb.get_bits(5) as i32;
    nal.temporal_id = gb.get_bits(3) as i32 - 1;
    if nal.temporal_id < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    if (nal.type_ >= VVC_IDR_W_RADL as i32 && nal.type_ <= VVC_RSV_IRAP_11 as i32)
        && nal.temporal_id != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(())
}

/// `alloc_rbsp_buffer()` (h2645_parse.c).  The `use_ref` variant is not
/// modelled; the buffer is always owned.  On failure the buffer is cleared
/// (the C `fail:` label).
fn alloc_rbsp_buffer(rbsp: &mut H2645Rbsp, size: usize, _use_ref: bool) {
    let pad = AV_INPUT_BUFFER_PADDING_SIZE as usize;
    let min_size = size;
    let mut size = size;

    if size > i32::MAX as usize - pad {
        rbsp.rbsp_buffer_alloc_size = 0;
        rbsp.rbsp_buffer.clear();
        return;
    }
    size += pad;

    if rbsp.rbsp_buffer_alloc_size >= size as i32 {
        // av_assert0(rbsp->rbsp_buffer)
        if rbsp.rbsp_buffer.len() < min_size + pad {
            rbsp.rbsp_buffer.resize(min_size + pad, 0);
        }
        for b in &mut rbsp.rbsp_buffer[min_size..min_size + pad] {
            *b = 0;
        }
        return;
    }

    size = (size + size / 16 + 32).min(i32::MAX as usize);

    rbsp.rbsp_buffer = vec![0u8; size];
    rbsp.rbsp_buffer_alloc_size = size as i32;
}

/// `get_nalsize()` (h2645_parse.h inline).
fn get_nalsize(nal_length_size: i32, buf: &[u8], buf_size: i32, buf_index: &mut i32) -> Result<i32, i32> {
    let mut nalsize: i32 = 0;

    if *buf_index >= buf_size - nal_length_size {
        // the end of the buffer is reached, refill it
        return Err(AVERROR_INVALIDDATA);
    }

    for _ in 0..nal_length_size {
        nalsize = (nalsize << 8) | i32::from(buf[*buf_index as usize]);
        *buf_index += 1;
    }
    if nalsize <= 0 || nalsize > buf_size - *buf_index {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(nalsize)
}

/// `find_next_start_code()` (h2645_parse.c).  `buf` is the search start,
/// `next_avc` the end offset relative to `buf`.
fn find_next_start_code(buf: &[u8], next_avc: i64) -> i64 {
    let mut i: i64 = 0;

    if i + 3 >= next_avc {
        return next_avc - i;
    }

    while i + 3 < next_avc {
        if at(buf, i) == 0 && at(buf, i + 1) == 0 && at(buf, i + 2) == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// The current-position slice of a `GetByteContext` (C `bc.buffer`).
fn gbc_cur<'a>(bc: &GetByteContext<'a>) -> &'a [u8] {
    let pos = bc.pos();
    &bc.buffer_start()[pos..]
}

/// `ff_h2645_packet_split()` (h2645_parse.c): split an input packet into NAL
/// units.  Returns 0 on success, `AVERROR_INVALIDDATA` / `AVERROR(ENOMEM)`
/// (not modellable).
pub fn ff_h2645_packet_split(
    pkt: &mut H2645Packet,
    buf: &[u8],
    length: i32,
    nal_length_size: i32,
    codec_id: i32,
    flags: i32,
) -> Result<(), i32> {
    let mut bc = GetByteContext::init(buf);
    let mut next_avc: i32 = if flags & H2645_FLAG_IS_NALFF != 0 {
        0
    } else {
        length
    };
    let padding: i64 = if flags & H2645_FLAG_SMALL_PADDING != 0 {
        0
    } else {
        i64::from(MAX_MBPAIR_SIZE)
    };

    alloc_rbsp_buffer(
        &mut pkt.rbsp,
        (i64::from(length) + padding) as usize,
        flags & H2645_FLAG_USE_REF != 0,
    );

    if pkt.rbsp.rbsp_buffer.is_empty() {
        return Err(AVERROR_ENOMEM);
    }

    pkt.rbsp.rbsp_buffer_size = 0;
    pkt.nb_nals = 0;
    while bc.bytes_left() >= 4 {
        let extract_length: i32;
        let mut skip_trailing_zeros = true;

        if bc.tell() == next_avc {
            let mut i = 0i32;
            extract_length = get_nalsize(
                nal_length_size,
                gbc_cur(&bc),
                bc.bytes_left(),
                &mut i,
            )?;

            bc.skip(nal_length_size as u32);

            next_avc = bc.tell() + extract_length;
        } else {
            if bc.tell() > next_avc {
                av_log_warning!("Exceeded next NALFF position, re-syncing.\n");
            }

            // search start code
            let start = bc.tell();
            let buf_index =
                find_next_start_code(&buf[start as usize..], i64::from(next_avc - start));

            bc.skip(buf_index as u32);

            if bc.bytes_left() == 0 {
                if pkt.nb_nals > 0 {
                    // No more start codes: we discarded some irrelevant
                    // bytes at the end of the packet.
                    return Ok(());
                } else {
                    av_log_error!("No start code is found.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            extract_length = bc.bytes_left().min(next_avc - bc.tell());

            if bc.tell() >= next_avc {
                // skip to the start of the next NAL
                bc.skip((next_avc - bc.tell()) as u32);
                continue;
            }
        }

        if pkt.nals_allocated < pkt.nb_nals + 1 {
            let new_size = pkt.nals_allocated + 1;

            if new_size >= i32::MAX / std::mem::size_of::<H2645Nal>() as i32 {
                return Err(AVERROR_ENOMEM);
            }

            pkt.nals.resize(new_size as usize, H2645Nal::default());

            let nal = &mut pkt.nals[pkt.nb_nals as usize];
            nal.skipped_bytes_pos_size = 1024.min(extract_length / 3 + 1);
            nal.skipped_bytes_pos = vec![0i32; nal.skipped_bytes_pos_size.max(0) as usize];

            pkt.nals_allocated = new_size;
        }

        // Split the borrow of pkt into disjoint field borrows.
        let H2645Packet {
            nals,
            rbsp,
            nb_nals,
            ..
        } = pkt;
        let nal = &mut nals[*nb_nals as usize];

        let consumed = ff_h2645_extract_rbsp(
            gbc_cur(&bc),
            extract_length,
            rbsp,
            nal,
            flags & H2645_FLAG_SMALL_PADDING != 0,
        )?;

        // (flags & H2645_FLAG_IS_NALFF) && (extract_length != consumed) && extract_length
        //   -> av_log(... "NALFF: Consumed only %d bytes instead of %d")

        bc.skip(consumed as u32);

        // see commit 3566042a0
        if bc.bytes_left() >= 4 && bc.peek_be32() == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        nal.size_bits = get_bit_length(
            nal,
            1 + i32::from(codec_id == rustmpeg_codec_core::codec_id::AV_CODEC_ID_HEVC),
            skip_trailing_zeros,
        )?;

        if nal.size <= 0 || nal.size_bits <= 0 {
            continue;
        }

        // init_get_bits(&nal->gb, nal->data, nal->size_bits): index = 0.
        // (size_bits is bounded by INT_MAX-7 by get_bit_length, so the C
        // init_get_bits validation cannot fail here.)

        // Reset type in case it contains a stale value from a previously parsed NAL
        nal.type_ = 0;

        let ret = if codec_id == AV_CODEC_ID_VVC {
            vvc_parse_nal_header(nal)
        } else {
            Err(AVERROR_ENOSYS)
        };
        if let Err(e) = ret {
            av_log_warning!(
                "Failed to parse header of NALU (type {}): \"{}\". Skipping NALU.\n",
                nal.type_,
                e
            );
            continue;
        }

        *nb_nals += 1;
    }

    Ok(())
}

/// `ff_h2645_unit_requires_zero_byte()` (h2645_parse.c).
pub fn ff_h2645_unit_requires_zero_byte(codec_id: i32, type_: u32, nal_unit_index: i32) -> bool {
    // Section B.1.2 in H.264, section B.2.2 in H.265, H.266.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return true;
    }
    if codec_id == AV_CODEC_ID_VVC {
        return type_ >= VVC_OPI_NUT && type_ <= VVC_SUFFIX_APS_NUT;
    }
    false
}

/// `ff_h2645_packet_uninit()` (h2645_parse.c).
pub fn ff_h2645_packet_uninit(pkt: &mut H2645Packet) {
    pkt.nals.clear();
    pkt.nals_allocated = 0;
    pkt.nal_buffer_size = 0;
    pkt.rbsp.rbsp_buffer.clear();
    pkt.rbsp.rbsp_buffer_alloc_size = 0;
    pkt.rbsp.rbsp_buffer_size = 0;
}

// ---------------------------------------------------------------------------
// cbs_h2645.c — shared H.264/H.265/VVC CBS helpers.
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_fragment_add_nals()` (cbs_h2645.c).  C shares the fragment
/// or RBSP buffer via AVBufferRef; the Rust port copies the NAL bytes into
/// the unit (identical content).  The HEVC layer filter does not apply to
/// VVC.
pub fn ff_cbs_h2645_fragment_add_nals(
    _ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    packet: &H2645Packet,
) -> Result<(), i32> {
    for nal in &packet.nals[..packet.nb_nals.max(0) as usize] {
        let mut size = nal.size as usize;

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

/// `ff_cbs_append_unit_data()` (cbs.c).  C takes `uint8_t *data` +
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

// ---------------------------------------------------------------------------
// cbs.c — core CodedBitstreamContext machinery (H.266-specialized).
// ---------------------------------------------------------------------------

/// `ff_cbs_init` (cbs.c).  Only AV_CODEC_ID_VVC is supported.
pub fn ff_cbs_init(codec_id: i32) -> Result<CodedBitstreamContext, i32> {
    if codec_id != AV_CODEC_ID_VVC {
        return Err(AVERROR_EINVAL);
    }
    Ok(CodedBitstreamContext {
        log_ctx: None,
        decompose_unit_types: None,
        trace_enable: false,
        trace_level: rustmpeg_util::log::AV_LOG_TRACE,
        priv_data: CodedBitstreamH266Context::default(),
        write_buffer: Vec::new(),
        write_buffer_size: 0,
    })
}

/// `cbs_h266_flush` (cbs_h266.c).
fn cbs_h266_flush(ctx: &mut CodedBitstreamContext) {
    let h266 = &mut ctx.priv_data;
    for slot in h266.vps.iter_mut() {
        *slot = None;
    }
    for slot in h266.sps.iter_mut() {
        *slot = None;
    }
    for slot in h266.pps.iter_mut() {
        *slot = None;
    }
    h266.ph = None;
}

/// `cbs_h266_close` (cbs_h266.c).
fn cbs_h266_close(ctx: &mut CodedBitstreamContext) {
    ff_h2645_packet_uninit(&mut ctx.priv_data.common.read_packet);
    cbs_h266_flush(ctx);
}

/// `ff_cbs_flush` (cbs.c).
pub fn ff_cbs_flush(ctx: &mut CodedBitstreamContext) {
    cbs_h266_flush(ctx);
}

/// `ff_cbs_close` (cbs.c).  C takes `&mut *ctx` and frees it; the Rust port
/// clears the internal state (the caller drops the context).
pub fn ff_cbs_close(ctx: &mut CodedBitstreamContext) {
    cbs_h266_close(ctx);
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

        // ctx->codec->read_unit: fixed to cbs_h266_read_nal_unit.
        let err = cbs_h266_read_nal_unit(ctx, unit);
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
    cbs_h266_split_fragment(ctx, frag, header)?;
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

/// `ff_cbs_read_extradata_from_codec` (cbs.c).
pub fn ff_cbs_read_extradata_from_codec(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    avctx: &AVCodecContext,
) -> Result<(), i32> {
    cbs_read_data(ctx, frag, avctx.extradata(), avctx.extradata().len(), true)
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

/// `cbs_find_unit_type_desc` (cbs.c).
fn cbs_find_unit_type_desc(type_: u32) -> Option<&'static ()> {
    // Only the decompose_unit_types filter matters for the parser; the C
    // descriptor table lookup is used by ff_cbs_alloc_unit_content, which
    // the Rust port replaces with H266Content::for_type.  Kept as a
    // validity check: every decomposed type has a descriptor.
    match type_ {
        VVC_VPS_NUT
        | VVC_SPS_NUT
        | VVC_PPS_NUT
        | VVC_PH_NUT
        | VVC_AUD_NUT
        | VVC_TRAIL_NUT
        | VVC_STSA_NUT
        | VVC_RADL_NUT
        | VVC_RASL_NUT
        | VVC_IDR_W_RADL
        | VVC_IDR_N_LP
        | VVC_CRA_NUT
        | VVC_GDR_NUT => Some(&()),
        _ => None,
    }
}

/// `ff_cbs_alloc_unit_content` (cbs.c).
pub fn ff_cbs_alloc_unit_content(
    _ctx: &CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    debug_assert!(unit.content.is_none());

    // av_assert0(cbs_find_unit_type_desc(unit->type))
    debug_assert!(cbs_find_unit_type_desc(unit.r#type).is_some());

    match H266Content::for_type(unit.r#type) {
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

// ---------------------------------------------------------------------------
// cbs_h266.c — fragment splitting and unit reading.
// ---------------------------------------------------------------------------

/// `cbs_h266_split_fragment` (cbs_h266.c).
fn cbs_h266_split_fragment(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> Result<(), i32> {
    let codec_id = AV_CODEC_ID_VVC;
    debug_assert!(!frag.data.is_empty() || frag.units.is_empty()); // av_assert0(frag->data && frag->nb_units == 0)
    ctx.priv_data.common.nb_sei_messages = 0;
    if frag.data_size == 0 {
        return Ok(());
    }

    if header && frag.data[0] != 0 {
        // VVCC header.
        let ptl_present_flag: i32;
        let num_arrays: i32;
        let mut b: i32;
        let mut i: i32;
        let j: i32;

        ctx.priv_data.common.mp4 = true;

        let hvcc_data = frag.data.clone();
        let mut gbc = GetByteContext::init(&hvcc_data);

        b = gbc.get_byte() as i32;
        ctx.priv_data.common.nal_length_size = ((b >> 1) & 3) + 1;
        ptl_present_flag = b & 1;

        if ptl_present_flag != 0 {
            let num_sublayers: i32;
            let num_bytes_constraint_info: i32;
            let num_sub_profiles: i32;
            num_sublayers = ((gbc.get_be16u() >> 4) & 7) as i32;
            gbc.skip(1);

            // begin VvcPTLRecord(num_sublayers);
            num_bytes_constraint_info = (gbc.get_byte() & 0x3f) as i32;
            gbc.skip((2 + num_bytes_constraint_info) as u32);
            if num_sublayers > 1 {
                let mut count_present_flags = 0;
                b = gbc.get_byte() as i32;
                i = num_sublayers - 2;
                while i >= 0 {
                    if (b >> (7 - (num_sublayers - 2 - i))) & 0x01 != 0 {
                        count_present_flags += 1;
                    }
                    i -= 1;
                }
                gbc.skip(count_present_flags as u32);
            }
            num_sub_profiles = gbc.get_byte() as i32;
            gbc.skip((num_sub_profiles * 4) as u32);
            // end VvcPTLRecord(num_sublayers);

            gbc.skip(3 * 2);
        }
        let _ = ptl_present_flag;

        num_arrays = gbc.get_byte() as i32;
        for j in 0..num_arrays {
            let start: usize;
            let end: usize;
            let nal_unit_type: i32;
            let mut num_nalus: u32 = 1;
            nal_unit_type = (gbc.get_byte() as i32) & 0x1f;
            if nal_unit_type != VVC_DCI_NUT as i32 && nal_unit_type != VVC_OPI_NUT as i32 {
                num_nalus = gbc.get_be16();
            }
            start = gbc.tell() as usize;
            i = 0;
            while i < num_nalus as i32 {
                if gbc.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let size = gbc.get_be16();
                if gbc.bytes_left() < size as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gbc.skip(size);
                i += 1;
            }
            end = gbc.tell() as usize;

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
                    "Failed to split VVCC array {} ({} NAL units of type {}).\n",
                    i,
                    num_nalus,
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

/// `cbs_h266_replace_vps` (cbs_h266.c, via the cbs_h266_replace_ps macro).
fn cbs_h266_replace_vps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let H266Content::Vps(vps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
        return Err(AVERROR_BUG);
    };
    let id = vps.vps_video_parameter_set_id as usize;
    // ff_cbs_make_unit_refcounted: content is always refcounted (Arc).
    ctx.priv_data.vps[id] = Some(vps.clone());
    Ok(())
}

/// `cbs_h266_replace_sps` (cbs_h266.c).
fn cbs_h266_replace_sps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let H266Content::Sps(sps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
        return Err(AVERROR_BUG);
    };
    let id = sps.sps_seq_parameter_set_id as usize;
    // C memcmp also compares the extension_data.data pointer; the content
    // comparison is identical whenever no SPS extension data is present.
    let changed = match &ctx.priv_data.sps[id] {
        Some(old) => !Arc::ptr_eq(old, sps) && **old != **sps,
        None => true,
    };
    if changed {
        for pps in ctx.priv_data.pps.iter_mut() {
            if let Some(p) = pps {
                if p.pps_seq_parameter_set_id as usize == id {
                    *pps = None;
                }
            }
        }
    }
    ctx.priv_data.sps[id] = Some(sps.clone());
    Ok(())
}

/// `cbs_h266_replace_pps` (cbs_h266.c, via the cbs_h266_replace_ps macro).
fn cbs_h266_replace_pps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let H266Content::Pps(pps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
        return Err(AVERROR_BUG);
    };
    let id = pps.pps_pic_parameter_set_id as usize;
    ctx.priv_data.pps[id] = Some(pps.clone());
    Ok(())
}

/// `cbs_h266_replace_ph` (cbs_h266.c).
fn cbs_h266_replace_ph(
    ctx: &mut CodedBitstreamContext,
    _unit: &CodedBitstreamUnit,
    ph: Arc<H266RawPictureHeader>,
) -> Result<(), i32> {
    // ff_cbs_make_unit_refcounted: content is always refcounted (Arc).
    ctx.priv_data.ph = Some(ph);
    Ok(())
}

/// `cbs_h266_read_nal_unit` (cbs_h266.c).
fn cbs_h266_read_nal_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    // C parses unit->data in place; the Rust port parses an owned copy so
    // the unit keeps its bitstream form.
    let data = unit.data.clone();
    let mut gbc = GetBitContext::init_get_bits(&data);

    // ff_cbs_alloc_unit_content: the content is allocated zeroed before the
    // switch (C), then filled in place.  The Rust port parses into a local
    // and stores it on success.
    match unit.r#type {
        VVC_VPS_NUT => {
            let mut vps = H266RawVPS::default();
            cbs_h266_read_vps(ctx, &mut gbc, &mut vps)?;
            unit.content = Some(H266Content::Vps(Arc::new(vps)));
            cbs_h266_replace_vps(ctx, unit)?;
        }
        VVC_SPS_NUT => {
            let mut sps = H266RawSPS::default();
            cbs_h266_read_sps(ctx, &mut gbc, &mut sps)?;
            unit.content = Some(H266Content::Sps(Arc::new(sps)));
            cbs_h266_replace_sps(ctx, unit)?;
        }
        VVC_PPS_NUT => {
            let mut pps = H266RawPPS::default();
            cbs_h266_read_pps(ctx, &mut gbc, &mut pps)?;
            unit.content = Some(H266Content::Pps(Arc::new(pps)));
            cbs_h266_replace_pps(ctx, unit)?;
        }
        VVC_PH_NUT => {
            let mut ph = H266RawPH::default();
            cbs_h266_read_ph(ctx, &mut gbc, &mut ph)?;
            let ph_inner = Arc::new(ph.ph_picture_header);
            unit.content = Some(H266Content::Ph(ph_inner.clone()));
            cbs_h266_replace_ph(ctx, unit, ph_inner)?;
        }
        VVC_TRAIL_NUT
        | VVC_STSA_NUT
        | VVC_RADL_NUT
        | VVC_RASL_NUT
        | VVC_IDR_W_RADL
        | VVC_IDR_N_LP
        | VVC_CRA_NUT
        | VVC_GDR_NUT => {
            let mut slice = H266RawSlice::default();
            cbs_h266_read_slice_header(ctx, &mut gbc, &mut slice.header)?;

            if ff_cbs_h2645_read_more_rbsp_data(&gbc) == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            let pos = gbc.get_bits_count();
            let len = data.len();
            // C would form a pointer past the end and underflow data_size;
            // the safe port rejects.
            if pos < 0 || (pos as usize) / 8 > len {
                return Err(AVERROR_INVALIDDATA);
            }

            if slice.header.sh_picture_header_in_slice_header_flag != 0 {
                cbs_h266_replace_ph(
                    ctx,
                    unit,
                    Arc::new(slice.header.sh_picture_header.clone()),
                )?;
                // slice->ph_ref = NULL (the unit content backs the PH).
            } else {
                // slice->ph_ref = av_refstruct_ref(h266->ph_ref);
            }
            // slice->ph = h266->ph; slice->pps = ref(h266->pps[...]);
            // slice->sps = ref(h266->sps[...]).  C dereferences without
            // NULL checks (slice_header guarantees the sets exist); the
            // safe port reports AVERROR_INVALIDDATA instead of crashing.
            let ph = ctx
                .priv_data
                .ph
                .clone()
                .ok_or(AVERROR_INVALIDDATA)?;
            let pps = ctx.priv_data.pps[ph.ph_pic_parameter_set_id as usize]
                .clone()
                .ok_or(AVERROR_INVALIDDATA)?;
            let sps = ctx.priv_data.sps[pps.pps_seq_parameter_set_id as usize]
                .clone()
                .ok_or(AVERROR_INVALIDDATA)?;
            slice.ph = Some(ph);
            slice.pps = Some(pps);
            slice.sps = Some(sps);

            slice.header_size = (pos / 8) as usize;
            slice.data_size = len - (pos / 8) as usize;
            // C: slice->data = unit->data + pos / 8 (shared buffer); owned
            // copy here.
            slice.data = data[(pos / 8) as usize..].to_vec();
            slice.data_bit_start = pos % 8;
            unit.content = Some(H266Content::Slice(Arc::new(slice)));
        }
        VVC_AUD_NUT => {
            let mut aud = H266RawAUD::default();
            cbs_h266_read_aud(ctx, &mut gbc, &mut aud)?;
            unit.content = Some(H266Content::Aud(Arc::new(aud)));
        }
        _ => return Err(AVERROR_ENOSYS),
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// cbs_h266_syntax_template.c — the syntax-element readers (READ only).
//
// Each function is the literal body of the C template with the READ macro
// pair; the write direction is not ported (the parser never writes).
// ---------------------------------------------------------------------------

/// `FUNC(rbsp_trailing_bits)`.
fn cbs_h266_rbsp_trailing_bits(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    fixed!(ctx, rw, 1, "rbsp_stop_one_bit", 1);
    while rw.get_bits_count() % 8 != 0 {
        fixed!(ctx, rw, 1, "rbsp_alignment_zero_bit", 0);
    }
    Ok(())
}

/// `FUNC(nal_unit_header)`.
fn cbs_h266_nal_unit_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawNALUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    fixed!(ctx, rw, 1, "forbidden_zero_bit", 0);
    flag!(ctx, rw, "nuh_reserved_zero_bit", current.nuh_reserved_zero_bit);
    u!(ctx, rw, 6, "nuh_layer_id", current.nuh_layer_id, 0, 55);

    if expected_nal_unit_type >= 0 {
        u!(ctx, rw, 5, "nal_unit_type", current.nal_unit_type, expected_nal_unit_type, expected_nal_unit_type);
    } else {
        ub!(ctx, rw, 5, "nal_unit_type", current.nal_unit_type);
    }
    u!(ctx, rw, 3, "nuh_temporal_id_plus1", current.nuh_temporal_id_plus1, 1, 7);
    Ok(())
}

/// `FUNC(byte_alignment)`.
fn cbs_h266_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    fixed!(ctx, rw, 1, "byte_alignment_bit_equal_to_one", 1);
    while rw.get_bits_count() % 8 != 0 {
        fixed!(ctx, rw, 1, "byte_alignment_bit_equal_to_zero", 0);
    }
    Ok(())
}

/// `FUNC(general_constraints_info)`.
fn cbs_h266_general_constraints_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266GeneralConstraintsInfo,
) -> Result<(), i32> {
    let num_additional_bits_used: i32;

    flag!(ctx, rw, "gci_present_flag", current.gci_present_flag);
    if current.gci_present_flag != 0 {
        /* general */
        flag!(ctx, rw, "gci_intra_only_constraint_flag", current.gci_intra_only_constraint_flag);
        flag!(ctx, rw, "gci_all_layers_independent_constraint_flag", current.gci_all_layers_independent_constraint_flag);
        flag!(ctx, rw, "gci_one_au_only_constraint_flag", current.gci_one_au_only_constraint_flag);

        /* picture format */
        u!(ctx, rw, 4, "gci_sixteen_minus_max_bitdepth_constraint_idc", current.gci_sixteen_minus_max_bitdepth_constraint_idc, 0, 8);
        ub!(ctx, rw, 2, "gci_three_minus_max_chroma_format_constraint_idc", current.gci_three_minus_max_chroma_format_constraint_idc);

        /* NAL unit type related */
        flag!(ctx, rw, "gci_no_mixed_nalu_types_in_pic_constraint_flag", current.gci_no_mixed_nalu_types_in_pic_constraint_flag);
        flag!(ctx, rw, "gci_no_trail_constraint_flag", current.gci_no_trail_constraint_flag);
        flag!(ctx, rw, "gci_no_stsa_constraint_flag", current.gci_no_stsa_constraint_flag);
        flag!(ctx, rw, "gci_no_rasl_constraint_flag", current.gci_no_rasl_constraint_flag);
        flag!(ctx, rw, "gci_no_radl_constraint_flag", current.gci_no_radl_constraint_flag);
        flag!(ctx, rw, "gci_no_idr_constraint_flag", current.gci_no_idr_constraint_flag);
        flag!(ctx, rw, "gci_no_cra_constraint_flag", current.gci_no_cra_constraint_flag);
        flag!(ctx, rw, "gci_no_gdr_constraint_flag", current.gci_no_gdr_constraint_flag);
        flag!(ctx, rw, "gci_no_aps_constraint_flag", current.gci_no_aps_constraint_flag);
        flag!(ctx, rw, "gci_no_idr_rpl_constraint_flag", current.gci_no_idr_rpl_constraint_flag);

        /* tile, slice, subpicture partitioning */
        flag!(ctx, rw, "gci_one_tile_per_pic_constraint_flag", current.gci_one_tile_per_pic_constraint_flag);
        flag!(ctx, rw, "gci_pic_header_in_slice_header_constraint_flag", current.gci_pic_header_in_slice_header_constraint_flag);
        flag!(ctx, rw, "gci_one_slice_per_pic_constraint_flag", current.gci_one_slice_per_pic_constraint_flag);
        flag!(ctx, rw, "gci_no_rectangular_slice_constraint_flag", current.gci_no_rectangular_slice_constraint_flag);
        flag!(ctx, rw, "gci_one_slice_per_subpic_constraint_flag", current.gci_one_slice_per_subpic_constraint_flag);
        flag!(ctx, rw, "gci_no_subpic_info_constraint_flag", current.gci_no_subpic_info_constraint_flag);

        /* CTU and block partitioning */
        ub!(ctx, rw, 2, "gci_three_minus_max_log2_ctu_size_constraint_idc", current.gci_three_minus_max_log2_ctu_size_constraint_idc);
        flag!(ctx, rw, "gci_no_partition_constraints_override_constraint_flag", current.gci_no_partition_constraints_override_constraint_flag);
        flag!(ctx, rw, "gci_no_mtt_constraint_flag", current.gci_no_mtt_constraint_flag);
        flag!(ctx, rw, "gci_no_qtbtt_dual_tree_intra_constraint_flag", current.gci_no_qtbtt_dual_tree_intra_constraint_flag);

        /* intra */
        flag!(ctx, rw, "gci_no_palette_constraint_flag", current.gci_no_palette_constraint_flag);
        flag!(ctx, rw, "gci_no_ibc_constraint_flag", current.gci_no_ibc_constraint_flag);
        flag!(ctx, rw, "gci_no_isp_constraint_flag", current.gci_no_isp_constraint_flag);
        flag!(ctx, rw, "gci_no_mrl_constraint_flag", current.gci_no_mrl_constraint_flag);
        flag!(ctx, rw, "gci_no_mip_constraint_flag", current.gci_no_mip_constraint_flag);
        flag!(ctx, rw, "gci_no_cclm_constraint_flag", current.gci_no_cclm_constraint_flag);

        /* inter */
        flag!(ctx, rw, "gci_no_ref_pic_resampling_constraint_flag", current.gci_no_ref_pic_resampling_constraint_flag);
        flag!(ctx, rw, "gci_no_res_change_in_clvs_constraint_flag", current.gci_no_res_change_in_clvs_constraint_flag);
        flag!(ctx, rw, "gci_no_weighted_prediction_constraint_flag", current.gci_no_weighted_prediction_constraint_flag);
        flag!(ctx, rw, "gci_no_ref_wraparound_constraint_flag", current.gci_no_ref_wraparound_constraint_flag);
        flag!(ctx, rw, "gci_no_temporal_mvp_constraint_flag", current.gci_no_temporal_mvp_constraint_flag);
        flag!(ctx, rw, "gci_no_sbtmvp_constraint_flag", current.gci_no_sbtmvp_constraint_flag);
        flag!(ctx, rw, "gci_no_amvr_constraint_flag", current.gci_no_amvr_constraint_flag);
        flag!(ctx, rw, "gci_no_bdof_constraint_flag", current.gci_no_bdof_constraint_flag);
        flag!(ctx, rw, "gci_no_smvd_constraint_flag", current.gci_no_smvd_constraint_flag);
        flag!(ctx, rw, "gci_no_dmvr_constraint_flag", current.gci_no_dmvr_constraint_flag);
        flag!(ctx, rw, "gci_no_mmvd_constraint_flag", current.gci_no_mmvd_constraint_flag);
        flag!(ctx, rw, "gci_no_affine_motion_constraint_flag", current.gci_no_affine_motion_constraint_flag);
        flag!(ctx, rw, "gci_no_prof_constraint_flag", current.gci_no_prof_constraint_flag);
        flag!(ctx, rw, "gci_no_bcw_constraint_flag", current.gci_no_bcw_constraint_flag);
        flag!(ctx, rw, "gci_no_ciip_constraint_flag", current.gci_no_ciip_constraint_flag);
        flag!(ctx, rw, "gci_no_gpm_constraint_flag", current.gci_no_gpm_constraint_flag);

        /* transform, quantization, residual */
        flag!(ctx, rw, "gci_no_luma_transform_size_64_constraint_flag", current.gci_no_luma_transform_size_64_constraint_flag);
        flag!(ctx, rw, "gci_no_transform_skip_constraint_flag", current.gci_no_transform_skip_constraint_flag);
        flag!(ctx, rw, "gci_no_bdpcm_constraint_flag", current.gci_no_bdpcm_constraint_flag);
        flag!(ctx, rw, "gci_no_mts_constraint_flag", current.gci_no_mts_constraint_flag);
        flag!(ctx, rw, "gci_no_lfnst_constraint_flag", current.gci_no_lfnst_constraint_flag);
        flag!(ctx, rw, "gci_no_joint_cbcr_constraint_flag", current.gci_no_joint_cbcr_constraint_flag);
        flag!(ctx, rw, "gci_no_sbt_constraint_flag", current.gci_no_sbt_constraint_flag);
        flag!(ctx, rw, "gci_no_act_constraint_flag", current.gci_no_act_constraint_flag);
        flag!(ctx, rw, "gci_no_explicit_scaling_list_constraint_flag", current.gci_no_explicit_scaling_list_constraint_flag);
        flag!(ctx, rw, "gci_no_dep_quant_constraint_flag", current.gci_no_dep_quant_constraint_flag);
        flag!(ctx, rw, "gci_no_sign_data_hiding_constraint_flag", current.gci_no_sign_data_hiding_constraint_flag);
        flag!(ctx, rw, "gci_no_cu_qp_delta_constraint_flag", current.gci_no_cu_qp_delta_constraint_flag);
        flag!(ctx, rw, "gci_no_chroma_qp_offset_constraint_flag", current.gci_no_chroma_qp_offset_constraint_flag);

        /* loop filter */
        flag!(ctx, rw, "gci_no_sao_constraint_flag", current.gci_no_sao_constraint_flag);
        flag!(ctx, rw, "gci_no_alf_constraint_flag", current.gci_no_alf_constraint_flag);
        flag!(ctx, rw, "gci_no_ccalf_constraint_flag", current.gci_no_ccalf_constraint_flag);
        flag!(ctx, rw, "gci_no_lmcs_constraint_flag", current.gci_no_lmcs_constraint_flag);
        flag!(ctx, rw, "gci_no_ladf_constraint_flag", current.gci_no_ladf_constraint_flag);
        flag!(ctx, rw, "gci_no_virtual_boundaries_constraint_flag", current.gci_no_virtual_boundaries_constraint_flag);
        ub!(ctx, rw, 8, "gci_num_additional_bits", current.gci_num_additional_bits);
        if current.gci_num_additional_bits > 5 {
            flag!(ctx, rw, "gci_all_rap_pictures_constraint_flag", current.gci_all_rap_pictures_constraint_flag);
            flag!(ctx, rw, "gci_no_extended_precision_processing_constraint_flag", current.gci_no_extended_precision_processing_constraint_flag);
            flag!(ctx, rw, "gci_no_ts_residual_coding_rice_constraint_flag", current.gci_no_ts_residual_coding_rice_constraint_flag);
            flag!(ctx, rw, "gci_no_rrc_rice_extension_constraint_flag", current.gci_no_rrc_rice_extension_constraint_flag);
            flag!(ctx, rw, "gci_no_persistent_rice_adaptation_constraint_flag", current.gci_no_persistent_rice_adaptation_constraint_flag);
            flag!(ctx, rw, "gci_no_reverse_last_sig_coeff_constraint_flag", current.gci_no_reverse_last_sig_coeff_constraint_flag);
            num_additional_bits_used = 6;
        } else {
            infer!(current.gci_all_rap_pictures_constraint_flag, 0);
            infer!(current.gci_no_extended_precision_processing_constraint_flag, 0);
            infer!(current.gci_no_ts_residual_coding_rice_constraint_flag, 0);
            infer!(current.gci_no_rrc_rice_extension_constraint_flag, 0);
            infer!(current.gci_no_persistent_rice_adaptation_constraint_flag, 0);
            infer!(current.gci_no_reverse_last_sig_coeff_constraint_flag, 0);
            num_additional_bits_used = 0;
        }

        let mut i = 0;
        while i < i32::from(current.gci_num_additional_bits) - num_additional_bits_used {
            flags!(ctx, rw, "gci_reserved_bit", current.gci_reserved_bit[i as usize]);
            i += 1;
        }
    }
    while rw.get_bits_count() % 8 != 0 {
        fixed!(ctx, rw, 1, "gci_alignment_zero_bit", 0);
    }
    Ok(())
}

/// `FUNC(profile_tier_level)`.
fn cbs_h266_profile_tier_level(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawProfileTierLevel,
    profile_tier_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    if profile_tier_present_flag != 0 {
        ub!(ctx, rw, 7, "general_profile_idc", current.general_profile_idc);
        flag!(ctx, rw, "general_tier_flag", current.general_tier_flag);
    }
    ub!(ctx, rw, 8, "general_level_idc", current.general_level_idc);
    flag!(ctx, rw, "ptl_frame_only_constraint_flag", current.ptl_frame_only_constraint_flag);
    flag!(ctx, rw, "ptl_multilayer_enabled_flag", current.ptl_multilayer_enabled_flag);
    if profile_tier_present_flag != 0 {
        cbs_h266_general_constraints_info(ctx, rw, &mut current.general_constraints_info)?;
    }
    let mut i = max_num_sub_layers_minus1 - 1;
    while i >= 0 {
        flags!(ctx, rw, "ptl_sublayer_level_present_flag", current.ptl_sublayer_level_present_flag[i as usize]);
        i -= 1;
    }
    while rw.get_bits_count() % 8 != 0 {
        flag!(ctx, rw, "ptl_reserved_zero_bit", current.ptl_reserved_zero_bit);
    }
    let mut i = max_num_sub_layers_minus1 - 1;
    while i >= 0 {
        if current.ptl_sublayer_level_present_flag[i as usize] != 0 {
            ubs!(ctx, rw, 8, "sublayer_level_idc", current.sublayer_level_idc[i as usize]);
        }
        i -= 1;
    }
    if profile_tier_present_flag != 0 {
        ub!(ctx, rw, 8, "ptl_num_sub_profiles", current.ptl_num_sub_profiles);
        let mut i = 0;
        while i < i32::from(current.ptl_num_sub_profiles) {
            ubs!(ctx, rw, 32, "general_sub_profile_idc", current.general_sub_profile_idc[i as usize]);
            i += 1;
        }
    }
    Ok(())
}

/// `FUNC(vui_parameters_default)`.
fn cbs_h266_vui_parameters_default(
    _ctx: &mut CodedBitstreamContext,
    _rw: &mut GetBitContext,
    current: &mut H266RawVUI,
) -> Result<(), i32> {
    // defined in D.8
    infer!(current.vui_progressive_source_flag, 0);
    infer!(current.vui_interlaced_source_flag, 0);

    infer!(current.vui_non_packed_constraint_flag, 0);
    infer!(current.vui_non_projected_constraint_flag, 0);

    infer!(current.vui_aspect_ratio_constant_flag, 0);
    infer!(current.vui_aspect_ratio_idc, 0);

    infer!(current.vui_overscan_info_present_flag, 0);

    infer!(current.vui_colour_primaries, 2);
    infer!(current.vui_transfer_characteristics, 2);
    infer!(current.vui_matrix_coeffs, 2);
    infer!(current.vui_full_range_flag, 0);

    infer!(current.vui_chroma_sample_loc_type_frame, 6);
    infer!(current.vui_chroma_sample_loc_type_top_field, 6);
    infer!(current.vui_chroma_sample_loc_type_bottom_field, 6);
    Ok(())
}

/// `FUNC(vui_parameters)`.
fn cbs_h266_vui_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVUI,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    flag!(ctx, rw, "vui_progressive_source_flag", current.vui_progressive_source_flag);
    flag!(ctx, rw, "vui_interlaced_source_flag", current.vui_interlaced_source_flag);
    flag!(ctx, rw, "vui_non_packed_constraint_flag", current.vui_non_packed_constraint_flag);
    flag!(ctx, rw, "vui_non_projected_constraint_flag", current.vui_non_projected_constraint_flag);
    flag!(ctx, rw, "vui_aspect_ratio_info_present_flag", current.vui_aspect_ratio_info_present_flag);
    if current.vui_aspect_ratio_info_present_flag != 0 {
        flag!(ctx, rw, "vui_aspect_ratio_constant_flag", current.vui_aspect_ratio_constant_flag);
        ub!(ctx, rw, 8, "vui_aspect_ratio_idc", current.vui_aspect_ratio_idc);
        if current.vui_aspect_ratio_idc == 255 {
            ub!(ctx, rw, 16, "vui_sar_width", current.vui_sar_width);
            ub!(ctx, rw, 16, "vui_sar_height", current.vui_sar_height);
        }
    } else {
        infer!(current.vui_aspect_ratio_constant_flag, 0);
        infer!(current.vui_aspect_ratio_idc, 0);
    }
    flag!(ctx, rw, "vui_overscan_info_present_flag", current.vui_overscan_info_present_flag);
    if current.vui_overscan_info_present_flag != 0 {
        flag!(ctx, rw, "vui_overscan_appropriate_flag", current.vui_overscan_appropriate_flag);
    }
    flag!(ctx, rw, "vui_colour_description_present_flag", current.vui_colour_description_present_flag);
    if current.vui_colour_description_present_flag != 0 {
        ub!(ctx, rw, 8, "vui_colour_primaries", current.vui_colour_primaries);
        av_log_debug!("vui_colour_primaries == {} \n", current.vui_colour_primaries);
        ub!(ctx, rw, 8, "vui_transfer_characteristics", current.vui_transfer_characteristics);
        av_log_debug!("vui_transfer_characteristics == {} \n", current.vui_transfer_characteristics);
        ub!(ctx, rw, 8, "vui_matrix_coeffs", current.vui_matrix_coeffs);
        av_log_debug!("vui_matrix_coeffs == {} \n", current.vui_matrix_coeffs);
        flag!(ctx, rw, "vui_full_range_flag", current.vui_full_range_flag);
    } else {
        infer!(current.vui_colour_primaries, 2);
        infer!(current.vui_transfer_characteristics, 2);
        infer!(current.vui_matrix_coeffs, 2);
        infer!(current.vui_full_range_flag, 0);
    }
    flag!(ctx, rw, "vui_chroma_loc_info_present_flag", current.vui_chroma_loc_info_present_flag);
    if chroma_format_idc != 1 && current.vui_chroma_loc_info_present_flag != 0 {
        av_log_error!(
            "chroma_format_idc == {},vui_chroma_loc_info_present_flag can't not be true",
            chroma_format_idc
        );
        return Err(AVERROR_INVALIDDATA);
    }
    if current.vui_chroma_loc_info_present_flag != 0 {
        if current.vui_progressive_source_flag != 0 && current.vui_interlaced_source_flag == 0 {
            ue!(ctx, rw, "vui_chroma_sample_loc_type_frame", current.vui_chroma_sample_loc_type_frame, 0, 6);
        } else {
            ue!(ctx, rw, "vui_chroma_sample_loc_type_top_field", current.vui_chroma_sample_loc_type_top_field, 0, 6);
            ue!(ctx, rw, "vui_chroma_sample_loc_type_bottom_field", current.vui_chroma_sample_loc_type_bottom_field, 0, 6);
        }
    } else {
        if chroma_format_idc == 1 {
            infer!(current.vui_chroma_sample_loc_type_frame, 6);
            infer!(current.vui_chroma_sample_loc_type_top_field, current.vui_chroma_sample_loc_type_frame);
            infer!(current.vui_chroma_sample_loc_type_bottom_field, current.vui_chroma_sample_loc_type_frame);
        }
    }
    Ok(())
}

/// `FUNC(payload_extension)`.
fn cbs_h266_payload_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawExtensionData,
    payload_size: u32,
    cur_pos: i32,
) -> Result<(), i32> {
    if !ff_cbs_h2645_payload_extension_present(rw, payload_size, cur_pos) {
        return Ok(());
    }

    let bits_left = 8 * payload_size as i32 - cur_pos;
    let mut tmp = *rw;
    if bits_left > 8 {
        tmp.skip_bits_long(bits_left - 8);
    }
    let mut payload_zero_bits = tmp.get_bits(bits_left.min(8));
    if payload_zero_bits == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    payload_zero_bits = ff_ctz(payload_zero_bits) as u32;
    current.bit_length = (bits_left - payload_zero_bits as i32 - 1) as usize;
    current.data = vec![0u8; (current.bit_length + 7) / 8];

    let byte_length = (current.bit_length + 7) / 8;
    for k in 0..byte_length {
        let length = (i32::try_from(current.bit_length).unwrap_or(i32::MAX) - k as i32 * 8).min(8);
        xu!(ctx, rw, length, "reserved_payload_extension_data", current.data[k], 0, max_uint_bits(length));
    }

    Ok(())
}

/// `FUNC(vui_payload)`.
fn cbs_h266_vui_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVUI,
    vui_payload_size: u16,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    let start_position = rw.get_bits_count();
    cbs_h266_vui_parameters(ctx, rw, current, chroma_format_idc)?;
    let current_position = rw.get_bits_count() - start_position;

    if current_position < 8 * i32::from(vui_payload_size) {
        cbs_h266_payload_extension(
            ctx,
            rw,
            &mut current.extension_data,
            u32::from(vui_payload_size),
            current_position,
        )?;
        fixed!(ctx, rw, 1, "vui_payload_bit_equal_to_one", 1);
        while rw.get_bits_count() % 8 != 0 {
            fixed!(ctx, rw, 1, "vui_payload_bit_equal_to_zero", 0);
        }
    }
    Ok(())
}

/// `FUNC(extension_data)`.
fn cbs_h266_extension_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawExtensionData,
) -> Result<(), i32> {
    let start = *rw;
    let mut k: usize = 0;
    while ff_cbs_h2645_read_more_rbsp_data(rw) != 0 {
        rw.skip_bits(1);
        k += 1;
    }
    current.bit_length = k;
    if k > 0 {
        *rw = start;
        current.data = vec![0u8; (current.bit_length + 7) / 8];
        for k in 0..current.bit_length {
            let bit: u32;
            xu!(ctx, rw, 1, "extension_data", bit, 0, 1);
            current.data[k / 8] |= (bit as u8) << (7 - k % 8);
        }
    }
    Ok(())
}

/// `FUNC(dpb_parameters)`.
fn cbs_h266_dpb_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266DpbParameters,
    max_sublayers_minus1: u8,
    sublayer_info_flag: u8,
) -> Result<(), i32> {
    let mut i = if sublayer_info_flag != 0 {
        0
    } else {
        i32::from(max_sublayers_minus1)
    };
    while i <= i32::from(max_sublayers_minus1) {
        ues!(ctx, rw, "dpb_max_dec_pic_buffering_minus1", current.dpb_max_dec_pic_buffering_minus1[i as usize], 0, (VVC_MAX_DPB_SIZE - 1) as i64);
        ues!(ctx, rw, "dpb_max_num_reorder_pics", current.dpb_max_num_reorder_pics[i as usize], 0, i64::from(current.dpb_max_dec_pic_buffering_minus1[i as usize]));
        ues!(ctx, rw, "dpb_max_latency_increase_plus1", current.dpb_max_latency_increase_plus1[i as usize], 0, u32::MAX as i64 - 1);
        i += 1;
    }
    Ok(())
}

/// `av_ceil_log2(x)` (libavutil/common.h): `av_log2((x-1) << 1)` for x >= 1.
#[inline]
fn av_ceil_log2(x: u32) -> i32 {
    av_log2(x.wrapping_sub(1) << 1)
}

/// `FUNC(ref_pic_list_struct)`.
fn cbs_h266_ref_pic_list_struct(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RefPicListStruct,
    list_idx: u8,
    rpls_idx: u8,
    sps: &H266RawSPS,
) -> Result<(), i32> {
    let mut general_layer_idx: i32 = -1;
    let mut num_direct_ref_layers: i32 = 0;
    let vps = ctx.priv_data.vps[sps.sps_video_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!(
                "VPS id {} not available.\n",
                sps.sps_video_parameter_set_id
            );
            AVERROR_INVALIDDATA
        })?;
    // 7.4.3.3 (29)
    let mut i: i32 = 0;
    while i <= i32::from(vps.vps_max_layers_minus1) {
        if i32::from(sps.nal_unit_header.nuh_layer_id) == i32::from(vps.vps_layer_id[i as usize]) {
            general_layer_idx = i;
            break;
        }
        i += 1;
    }
    if general_layer_idx < 0 {
        av_log_error!(
            "vps_layer_id {} not available.\n",
            sps.nal_unit_header.nuh_layer_id
        );
        return Err(AVERROR_INVALIDDATA);
    }
    // 7.4.3.3 (28)
    let mut j: i32 = 0;
    while j <= i32::from(vps.vps_max_layers_minus1) {
        if vps.vps_direct_ref_layer_flag[general_layer_idx as usize][j as usize] != 0 {
            num_direct_ref_layers += 1;
        }
        j += 1;
    }

    ue!(ctx, rw, "num_ref_entries", current.num_ref_entries, 0, VVC_MAX_REF_ENTRIES as i64);
    if sps.sps_long_term_ref_pics_flag != 0
        && rpls_idx < sps.sps_num_ref_pic_lists[list_idx as usize]
        && current.num_ref_entries > 0
    {
        flag!(ctx, rw, "ltrp_in_header_flag", current.ltrp_in_header_flag);
    }
    if sps.sps_long_term_ref_pics_flag != 0
        && rpls_idx == sps.sps_num_ref_pic_lists[list_idx as usize]
    {
        infer!(current.ltrp_in_header_flag, 1);
    }
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    while i < i32::from(current.num_ref_entries) {
        if sps.sps_inter_layer_prediction_enabled_flag != 0 {
            flags!(ctx, rw, "inter_layer_ref_pic_flag", current.inter_layer_ref_pic_flag[i as usize]);
        } else {
            infer!(current.inter_layer_ref_pic_flag[i as usize], 0);
        }

        if current.inter_layer_ref_pic_flag[i as usize] == 0 {
            if sps.sps_long_term_ref_pics_flag != 0 {
                flags!(ctx, rw, "st_ref_pic_flag", current.st_ref_pic_flag[i as usize]);
            } else {
                infer!(current.st_ref_pic_flag[i as usize], 1);
            }
            if current.st_ref_pic_flag[i as usize] != 0 {
                ues!(ctx, rw, "abs_delta_poc_st", current.abs_delta_poc_st[i as usize], 0, max_uint_bits(15));
                let abs_delta_poc_st: i32;
                if (sps.sps_weighted_pred_flag != 0 || sps.sps_weighted_bipred_flag != 0) && i != 0
                {
                    abs_delta_poc_st = i32::from(current.abs_delta_poc_st[i as usize]);
                } else {
                    abs_delta_poc_st = i32::from(current.abs_delta_poc_st[i as usize]) + 1;
                }
                if abs_delta_poc_st > 0 {
                    flags!(ctx, rw, "strp_entry_sign_flag", current.strp_entry_sign_flag[i as usize]);
                }
            } else {
                if current.ltrp_in_header_flag == 0 {
                    let bits = i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4;
                    ubs!(ctx, rw, bits, "rpls_poc_lsb_lt", current.rpls_poc_lsb_lt[j as usize]);
                    j += 1;
                }
            }
        } else {
            if num_direct_ref_layers == 0 {
                av_log_error!("num_direct_ref_layers needs > 0.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            ues!(ctx, rw, "ilrp_idx", current.ilrp_idx[i as usize], 0, (num_direct_ref_layers - 1) as i64);
        }
        i += 1;
    }
    Ok(())
}

/// `FUNC(ref_pic_lists)`.
fn cbs_h266_ref_pic_lists(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    sps: &H266RawSPS,
    pps: &H266RawPPS,
    current: &mut H266RefPicLists,
) -> Result<(), i32> {
    for i in 0..2usize {
        if sps.sps_num_ref_pic_lists[i] > 0
            && (i == 0 || (i == 1 && pps.pps_rpl1_idx_present_flag != 0))
        {
            flags!(ctx, rw, "rpl_sps_flag", current.rpl_sps_flag[i]);
        } else {
            if sps.sps_num_ref_pic_lists[i] == 0 {
                infer!(current.rpl_sps_flag[i], 0);
            } else {
                if pps.pps_rpl1_idx_present_flag == 0 && i == 1 {
                    infer!(current.rpl_sps_flag[1], current.rpl_sps_flag[0]);
                }
            }
        }
        if current.rpl_sps_flag[i] != 0 {
            if sps.sps_num_ref_pic_lists[i] > 1
                && (i == 0 || (i == 1 && pps.pps_rpl1_idx_present_flag != 0))
            {
                let bits = av_ceil_log2(u32::from(sps.sps_num_ref_pic_lists[i]));
                us!(ctx, rw, bits, "rpl_idx", current.rpl_idx[i], 0, i64::from(sps.sps_num_ref_pic_lists[i]) - 1);
            } else if sps.sps_num_ref_pic_lists[i] == 1 {
                infer!(current.rpl_idx[i], 0);
            } else if i == 1 && pps.pps_rpl1_idx_present_flag == 0 {
                infer!(current.rpl_idx[1], current.rpl_idx[0]);
            } else {
                // how to handle this? or never happpend?
                av_log_error!("can't infer the rpl_idx[i]\n");
                return Err(AVERROR_PATCHWELCOME);
            }
            current.rpl_ref_list[i] =
                sps.sps_ref_pic_list_struct[i][current.rpl_idx[i] as usize].clone();
        } else {
            cbs_h266_ref_pic_list_struct(
                ctx,
                rw,
                &mut current.rpl_ref_list[i],
                i as u8,
                sps.sps_num_ref_pic_lists[i],
                sps,
            )?;
        }

        let mut num_ltrp_entries = 0;
        for k in 0..current.rpl_ref_list[i].num_ref_entries {
            let ref_list = &current.rpl_ref_list[i];
            if ref_list.inter_layer_ref_pic_flag[k as usize] == 0
                && ref_list.st_ref_pic_flag[k as usize] == 0
            {
                num_ltrp_entries += 1;
            }
        }

        for j in 0..num_ltrp_entries {
            if current.rpl_ref_list[i].ltrp_in_header_flag != 0 {
                ubs!(ctx, rw, i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4, "poc_lsb_lt", current.poc_lsb_lt[i][j as usize]);
            }
            flags!(ctx, rw, "delta_poc_msb_cycle_present_flag", current.delta_poc_msb_cycle_present_flag[i][j as usize]);
            if current.delta_poc_msb_cycle_present_flag[i][j as usize] != 0 {
                let max = 1u32 << (32 - i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) - 4);
                ues!(ctx, rw, "delta_poc_msb_cycle_lt", current.delta_poc_msb_cycle_lt[i][j as usize], 0, max as i64);
            }
        }
    }
    Ok(())
}

/// `FUNC(general_timing_hrd_parameters)`.
fn cbs_h266_general_timing_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    ub!(ctx, rw, 32, "num_units_in_tick", current.num_units_in_tick);
    u!(ctx, rw, 32, "time_scale", current.time_scale, 1, max_uint_bits(32));
    flag!(ctx, rw, "general_nal_hrd_params_present_flag", current.general_nal_hrd_params_present_flag);
    flag!(ctx, rw, "general_vcl_hrd_params_present_flag", current.general_vcl_hrd_params_present_flag);

    if current.general_nal_hrd_params_present_flag != 0
        || current.general_vcl_hrd_params_present_flag != 0
    {
        flag!(ctx, rw, "general_same_pic_timing_in_all_ols_flag", current.general_same_pic_timing_in_all_ols_flag);
        flag!(ctx, rw, "general_du_hrd_params_present_flag", current.general_du_hrd_params_present_flag);
        if current.general_du_hrd_params_present_flag != 0 {
            ub!(ctx, rw, 8, "tick_divisor_minus2", current.tick_divisor_minus2);
        }
        ub!(ctx, rw, 4, "bit_rate_scale", current.bit_rate_scale);
        ub!(ctx, rw, 4, "cpb_size_scale", current.cpb_size_scale);
        if current.general_du_hrd_params_present_flag != 0 {
            ub!(ctx, rw, 4, "cpb_size_du_scale", current.cpb_size_du_scale);
        }
        ue!(ctx, rw, "hrd_cpb_cnt_minus1", current.hrd_cpb_cnt_minus1, 0, 31);
    } else {
        // infer general_same_pic_timing_in_all_ols_flag?
        infer!(current.general_du_hrd_params_present_flag, 0);
    }
    Ok(())
}

/// `FUNC(sublayer_hrd_parameters)`.
fn cbs_h266_sublayer_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSubLayerHRDParameters,
    sublayer_id: i32,
    general: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    let mut i = 0;
    while i <= i32::from(general.hrd_cpb_cnt_minus1) {
        ues!(ctx, rw, "bit_rate_value_minus1", current.bit_rate_value_minus1[sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1);
        ues!(ctx, rw, "cpb_size_value_minus1", current.cpb_size_value_minus1[sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1);
        if general.general_du_hrd_params_present_flag != 0 {
            ues!(ctx, rw, "cpb_size_du_value_minus1", current.cpb_size_du_value_minus1[sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1);
            ues!(ctx, rw, "bit_rate_du_value_minus1", current.bit_rate_du_value_minus1[sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1);
        }
        flags!(ctx, rw, "cbr_flag", current.cbr_flag[sublayer_id as usize][i as usize]);
        i += 1;
    }
    Ok(())
}

/// `FUNC(ols_timing_hrd_parameters)`.
fn cbs_h266_ols_timing_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawOlsTimingHrdParameters,
    first_sublayer: u8,
    max_sublayers_minus1: u8,
    general: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    let mut i = i32::from(first_sublayer);
    while i <= i32::from(max_sublayers_minus1) {
        flags!(ctx, rw, "fixed_pic_rate_general_flag", current.fixed_pic_rate_general_flag[i as usize]);
        if current.fixed_pic_rate_general_flag[i as usize] == 0 {
            flags!(ctx, rw, "fixed_pic_rate_within_cvs_flag", current.fixed_pic_rate_within_cvs_flag[i as usize]);
        } else {
            infer!(current.fixed_pic_rate_within_cvs_flag[i as usize], 1);
        }
        if current.fixed_pic_rate_within_cvs_flag[i as usize] != 0 {
            ues!(ctx, rw, "elemental_duration_in_tc_minus1", current.elemental_duration_in_tc_minus1[i as usize], 0, 2047);
            infer!(current.low_delay_hrd_flag[i as usize], 0);
        } else if (general.general_nal_hrd_params_present_flag != 0
            || general.general_vcl_hrd_params_present_flag != 0)
            && general.hrd_cpb_cnt_minus1 == 0
        {
            flags!(ctx, rw, "low_delay_hrd_flag", current.low_delay_hrd_flag[i as usize]);
        } else {
            infer!(current.low_delay_hrd_flag[i as usize], 0);
        }
        if general.general_nal_hrd_params_present_flag != 0 {
            cbs_h266_sublayer_hrd_parameters(
                ctx,
                rw,
                &mut current.nal_sub_layer_hrd_parameters,
                i,
                general,
            )?;
        }
        if general.general_vcl_hrd_params_present_flag != 0 {
            cbs_h266_sublayer_hrd_parameters(
                ctx,
                rw,
                &mut current.vcl_sub_layer_hrd_parameters,
                i,
                general,
            )?;
        }
        i += 1;
    }
    Ok(())
}

/// `AV_CEIL_RSHIFT(a, b)` (libavutil/common.h) for the non-negative values
/// used here.
#[inline]
fn av_ceil_rshift(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        (a + (1u32 << b) - 1) >> b
    }
}

/// `FUNC(vps)`.
fn cbs_h266_read_vps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVPS,
) -> Result<(), i32> {
    header!(ctx, "Video Parameter Set");

    cbs_h266_nal_unit_header(ctx, rw, &mut current.nal_unit_header, VVC_VPS_NUT as i32)?;

    u!(ctx, rw, 4, "vps_video_parameter_set_id", current.vps_video_parameter_set_id, 1, (VVC_MAX_VPS_COUNT - 1) as i64);
    ub!(ctx, rw, 6, "vps_max_layers_minus1", current.vps_max_layers_minus1);
    u!(ctx, rw, 3, "vps_max_sublayers_minus1", current.vps_max_sublayers_minus1, 0, 6);
    if current.vps_max_layers_minus1 > 0 && current.vps_max_sublayers_minus1 > 0 {
        flag!(ctx, rw, "vps_default_ptl_dpb_hrd_max_tid_flag", current.vps_default_ptl_dpb_hrd_max_tid_flag);
    } else {
        infer!(current.vps_default_ptl_dpb_hrd_max_tid_flag, 1);
    }

    if current.vps_max_layers_minus1 > 0 {
        flag!(ctx, rw, "vps_all_independent_layers_flag", current.vps_all_independent_layers_flag);
    } else {
        infer!(current.vps_all_independent_layers_flag, 1);
    }

    let mut i: i32 = 0;
    while i <= i32::from(current.vps_max_layers_minus1) {
        ubs!(ctx, rw, 6, "vps_layer_id", current.vps_layer_id[i as usize]);
        if i > 0 && current.vps_layer_id[i as usize] <= current.vps_layer_id[(i - 1) as usize] {
            av_log_error!(
                "vps_layer_id[{}]({}) should > vps_layer_id[{}]({}).\n",
                i,
                current.vps_layer_id[i as usize],
                i - 1,
                current.vps_layer_id[(i - 1) as usize]
            );
            return Err(AVERROR_INVALIDDATA);
        }
        if i > 0 && current.vps_all_independent_layers_flag == 0 {
            flags!(ctx, rw, "vps_independent_layer_flag", current.vps_independent_layer_flag[i as usize]);
            if current.vps_independent_layer_flag[i as usize] == 0 {
                flags!(ctx, rw, "vps_max_tid_ref_present_flag", current.vps_max_tid_ref_present_flag[i as usize]);
                let mut j: i32 = 0;
                while j < i {
                    flags!(ctx, rw, "vps_direct_ref_layer_flag", current.vps_direct_ref_layer_flag[i as usize][j as usize]);
                    if current.vps_max_tid_ref_present_flag[i as usize] != 0
                        && current.vps_direct_ref_layer_flag[i as usize][j as usize] != 0
                    {
                        ubs!(ctx, rw, 3, "vps_max_tid_il_ref_pics_plus1", current.vps_max_tid_il_ref_pics_plus1[i as usize][j as usize]);
                    } else {
                        infer!(current.vps_max_tid_il_ref_pics_plus1[i as usize][j as usize], current.vps_max_sublayers_minus1 + 1);
                    }
                    j += 1;
                }
            } else {
                let mut j: i32 = 0;
                while j < i {
                    infer!(current.vps_direct_ref_layer_flag[i as usize][j as usize], 0);
                    j += 1;
                }
            }
        } else {
            infer!(current.vps_independent_layer_flag[i as usize], 1);
            let mut j: i32 = 0;
            while j < i {
                infer!(current.vps_direct_ref_layer_flag[i as usize][j as usize], 0);
                j += 1;
            }
        }
        i += 1;
    }

    let mut total_num_olss: u16 = 0;
    let mut ols_mode_idc: u8 = 0;
    let mut num_multi_layer_olss: u16 = 0;
    if current.vps_max_layers_minus1 > 0 {
        if current.vps_all_independent_layers_flag != 0 {
            flag!(ctx, rw, "vps_each_layer_is_an_ols_flag", current.vps_each_layer_is_an_ols_flag);
        } else {
            infer!(current.vps_each_layer_is_an_ols_flag, 0);
        }
        if current.vps_each_layer_is_an_ols_flag == 0 {
            if current.vps_all_independent_layers_flag == 0 {
                ub!(ctx, rw, 2, "vps_ols_mode_idc", current.vps_ols_mode_idc);
            } else {
                infer!(current.vps_ols_mode_idc, 2);
            }
            if current.vps_ols_mode_idc == 2 {
                ub!(ctx, rw, 8, "vps_num_output_layer_sets_minus2", current.vps_num_output_layer_sets_minus2);
                let mut i: i32 = 1;
                while i <= i32::from(current.vps_num_output_layer_sets_minus2) + 1 {
                    let mut j: i32 = 0;
                    while j <= i32::from(current.vps_max_layers_minus1) {
                        flags!(ctx, rw, "vps_ols_output_layer_flag", current.vps_ols_output_layer_flag[i as usize][j as usize]);
                        j += 1;
                    }
                    i += 1;
                }
            }
            ols_mode_idc = current.vps_ols_mode_idc;
        } else {
            ols_mode_idc = 4;
        }
        if ols_mode_idc == 4 || ols_mode_idc == 0 || ols_mode_idc == 1 {
            total_num_olss = u16::from(current.vps_max_layers_minus1) + 1;
        } else if ols_mode_idc == 2 {
            total_num_olss = u16::from(current.vps_num_output_layer_sets_minus2) + 2;
        } else {
            av_log_error!("ols_mode_idc == 3, patch welcome");
        }
        u!(ctx, rw, 8, "vps_num_ptls_minus1", current.vps_num_ptls_minus1, 0, i64::from(total_num_olss) - 1);
    } else {
        infer!(current.vps_each_layer_is_an_ols_flag, 1);
        infer!(current.vps_num_ptls_minus1, 0);
    }

    let mut i: i32 = 0;
    while i <= i32::from(current.vps_num_ptls_minus1) {
        if i > 0 {
            flags!(ctx, rw, "vps_pt_present_flag", current.vps_pt_present_flag[i as usize]);
        } else {
            infer!(current.vps_pt_present_flag[i as usize], 1);
        }

        if current.vps_default_ptl_dpb_hrd_max_tid_flag == 0 {
            us!(ctx, rw, 3, "vps_ptl_max_tid", current.vps_ptl_max_tid[i as usize], 0, i64::from(current.vps_max_sublayers_minus1));
        } else {
            infer!(current.vps_ptl_max_tid[i as usize], current.vps_max_sublayers_minus1);
        }
        i += 1;
    }
    while rw.get_bits_count() % 8 != 0 {
        fixed!(ctx, rw, 1, "vps_ptl_alignment_zero_bit", 0);
    }

    {
        // calc NumMultiLayerOlss
        let mut dependency_flag = vec![vec![0u8; VVC_MAX_LAYERS]; VVC_MAX_LAYERS];
        let mut num_output_layers_in_ols = vec![0u16; VVC_MAX_TOTAL_NUM_OLSS];
        let mut num_sub_layers_in_layer_in_ols =
            vec![vec![0u8; VVC_MAX_TOTAL_NUM_OLSS]; VVC_MAX_TOTAL_NUM_OLSS];
        let mut output_layer_idx = vec![vec![0u8; VVC_MAX_LAYERS]; VVC_MAX_TOTAL_NUM_OLSS];
        let mut layer_included_in_ols_flag =
            vec![vec![0u8; VVC_MAX_LAYERS]; VVC_MAX_TOTAL_NUM_OLSS];
        let mut num_ref_layers = vec![0u8; VVC_MAX_LAYERS];
        let mut reference_layer_idx = vec![vec![0u8; VVC_MAX_LAYERS]; VVC_MAX_LAYERS];

        // 7.4.3.3 vps_direct_ref_layer_flag section
        let mut i: i32 = 0;
        while i <= i32::from(current.vps_max_layers_minus1) {
            let mut j: i32 = 0;
            while j <= i32::from(current.vps_max_layers_minus1) {
                dependency_flag[i as usize][j as usize] =
                    current.vps_direct_ref_layer_flag[i as usize][j as usize];
                let mut k: i32 = 0;
                while k < i {
                    if current.vps_direct_ref_layer_flag[i as usize][k as usize] != 0
                        && dependency_flag[k as usize][j as usize] != 0
                    {
                        dependency_flag[i as usize][j as usize] = 1;
                    }
                    k += 1;
                }
                j += 1;
            }
            i += 1;
        }
        let mut i: i32 = 0;
        while i <= i32::from(current.vps_max_layers_minus1) {
            let mut r: i32 = 0;
            let mut j: i32 = 0;
            while j <= i32::from(current.vps_max_layers_minus1) {
                if dependency_flag[i as usize][j as usize] != 0 {
                    reference_layer_idx[i as usize][r as usize] = j as u8;
                    r += 1;
                }
                j += 1;
            }
            num_ref_layers[i as usize] = r as u8;
            i += 1;
        }

        // 7.4.3.3 vps_ols_output_layer_flag section
        num_output_layers_in_ols[0] = 1;
        num_sub_layers_in_layer_in_ols[0][0] =
            current.vps_ptl_max_tid[current.vps_ols_ptl_idx[0] as usize] + 1;
        let mut i: i32 = 1;
        while i < i32::from(total_num_olss) {
            if ols_mode_idc == 4 || ols_mode_idc == 0 {
                num_output_layers_in_ols[i as usize] = 1;
                if current.vps_each_layer_is_an_ols_flag != 0 {
                    num_sub_layers_in_layer_in_ols[i as usize][0] =
                        current.vps_ptl_max_tid[current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                } else {
                    num_sub_layers_in_layer_in_ols[i as usize][i as usize] =
                        current.vps_ptl_max_tid[current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                    let mut k: i32 = i - 1;
                    while k >= 0 {
                        num_sub_layers_in_layer_in_ols[i as usize][k as usize] = 0;
                        let mut m: i32 = k + 1;
                        while m <= i {
                            let max_sublayer_needed = std::cmp::min(
                                num_sub_layers_in_layer_in_ols[i as usize][m as usize],
                                current.vps_max_tid_il_ref_pics_plus1[m as usize][k as usize],
                            );
                            if current.vps_direct_ref_layer_flag[m as usize][k as usize] != 0
                                && num_sub_layers_in_layer_in_ols[i as usize][k as usize]
                                    < max_sublayer_needed
                            {
                                num_sub_layers_in_layer_in_ols[i as usize][k as usize] =
                                    max_sublayer_needed;
                            }
                            m += 1;
                        }
                        k -= 1;
                    }
                }
            } else if current.vps_ols_mode_idc == 1 {
                num_output_layers_in_ols[i as usize] = u16::try_from(i + 1).unwrap();
                let mut j: i32 = 0;
                while j < i32::from(num_output_layers_in_ols[i as usize]) {
                    num_sub_layers_in_layer_in_ols[i as usize][j as usize] =
                        current.vps_ptl_max_tid[current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                    j += 1;
                }
            } else if current.vps_ols_mode_idc == 2 {
                let mut highest_included_layer: u8 = 0;
                let mut j: i32 = 0;
                while j <= i32::from(current.vps_max_layers_minus1) {
                    layer_included_in_ols_flag[i as usize][j as usize] = 0;
                    num_sub_layers_in_layer_in_ols[i as usize][j as usize] = 0;
                    j += 1;
                }
                let mut k: i32 = 0;
                let mut j: i32 = 0;
                while k <= i32::from(current.vps_max_layers_minus1) {
                    if current.vps_ols_output_layer_flag[i as usize][k as usize] != 0 {
                        layer_included_in_ols_flag[i as usize][k as usize] = 1;
                        highest_included_layer = k as u8;
                        output_layer_idx[i as usize][j as usize] = k as u8;
                        num_sub_layers_in_layer_in_ols[i as usize][k as usize] =
                            current.vps_ptl_max_tid[current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                        j += 1;
                    }
                    k += 1;
                }
                num_output_layers_in_ols[i as usize] = j as u16;
                let mut j: i32 = 0;
                while j < i32::from(num_output_layers_in_ols[i as usize]) {
                    let idx = output_layer_idx[i as usize][j as usize] as usize;
                    let mut k: i32 = 0;
                    while k < i32::from(num_ref_layers[idx]) {
                        if layer_included_in_ols_flag[i as usize]
                            [reference_layer_idx[idx][k as usize] as usize]
                            == 0
                        {
                            layer_included_in_ols_flag[i as usize]
                                [reference_layer_idx[idx][k as usize] as usize] = 1;
                        }
                        k += 1;
                    }
                    j += 1;
                }
                let mut k: i32 = i32::from(highest_included_layer) - 1;
                while k >= 0 {
                    if layer_included_in_ols_flag[i as usize][k as usize] != 0
                        && current.vps_ols_output_layer_flag[i as usize][k as usize] == 0
                    {
                        let mut m: i32 = k + 1;
                        while m <= i32::from(highest_included_layer) {
                            let max_sublayer_needed = std::cmp::min(
                                num_sub_layers_in_layer_in_ols[i as usize][m as usize],
                                current.vps_max_tid_il_ref_pics_plus1[m as usize][k as usize],
                            );
                            if current.vps_direct_ref_layer_flag[m as usize][k as usize] != 0
                                && layer_included_in_ols_flag[i as usize][m as usize] != 0
                                && num_sub_layers_in_layer_in_ols[i as usize][k as usize]
                                    < max_sublayer_needed
                            {
                                num_sub_layers_in_layer_in_ols[i as usize][k as usize] =
                                    max_sublayer_needed;
                            }
                            m += 1;
                        }
                    }
                    k -= 1;
                }
            }
            if num_output_layers_in_ols[i as usize] == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            i += 1;
        }
        let mut i: i32 = 1;
        while i < i32::from(total_num_olss) {
            let mut num_layers_in_ols: i32 = 0;
            if current.vps_each_layer_is_an_ols_flag != 0 {
                num_layers_in_ols = 1;
            } else if current.vps_ols_mode_idc == 0 || current.vps_ols_mode_idc == 1 {
                num_layers_in_ols = i + 1;
            } else if current.vps_ols_mode_idc == 2 {
                let mut k: i32 = 0;
                let mut j: i32 = 0;
                while k <= i32::from(current.vps_max_layers_minus1) {
                    if layer_included_in_ols_flag[i as usize][k as usize] != 0 {
                        j += 1;
                    }
                    k += 1;
                }
                num_layers_in_ols = j;
            }
            if num_layers_in_ols > 1 {
                num_multi_layer_olss += 1;
            }
            i += 1;
        }
        if current.vps_each_layer_is_an_ols_flag == 0 && num_multi_layer_olss == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    // allocate(current->vps_profile_tier_level, ...)
    current.vps_profile_tier_level =
        vec![H266RawProfileTierLevel::default(); i32::from(current.vps_num_ptls_minus1) as usize + 1];
    let mut i: i32 = 0;
    while i <= i32::from(current.vps_num_ptls_minus1) {
        cbs_h266_profile_tier_level(
            ctx,
            rw,
            &mut current.vps_profile_tier_level[i as usize],
            i32::from(current.vps_pt_present_flag[i as usize]),
            i32::from(current.vps_ptl_max_tid[i as usize]),
        )?;
        i += 1;
    }
    let mut i: i32 = 0;
    while i < i32::from(total_num_olss) {
        if current.vps_num_ptls_minus1 > 0
            && i32::from(current.vps_num_ptls_minus1) + 1 != i32::from(total_num_olss)
        {
            us!(ctx, rw, 8, "vps_ols_ptl_idx", current.vps_ols_ptl_idx[i as usize], 0, i64::from(current.vps_num_ptls_minus1));
        } else if current.vps_num_ptls_minus1 == 0 {
            infer!(current.vps_ols_ptl_idx[i as usize], 0);
        } else {
            infer!(current.vps_ols_ptl_idx[i as usize], i);
        }
        i += 1;
    }

    if current.vps_each_layer_is_an_ols_flag == 0 {
        let vps_num_dpb_params: u16;
        ue!(ctx, rw, "vps_num_dpb_params_minus1", current.vps_num_dpb_params_minus1, 0, i64::from(num_multi_layer_olss) - 1);
        if current.vps_each_layer_is_an_ols_flag != 0 {
            vps_num_dpb_params = 0;
        } else {
            vps_num_dpb_params = current.vps_num_dpb_params_minus1 + 1;
        }

        if current.vps_max_sublayers_minus1 > 0 {
            flag!(ctx, rw, "vps_sublayer_dpb_params_present_flag", current.vps_sublayer_dpb_params_present_flag);
        } else {
            infer!(current.vps_sublayer_dpb_params_present_flag, 0);
        }

        let mut i: i32 = 0;
        while i < i32::from(vps_num_dpb_params) {
            if current.vps_default_ptl_dpb_hrd_max_tid_flag == 0 {
                us!(ctx, rw, 3, "vps_dpb_max_tid", current.vps_dpb_max_tid[i as usize], 0, i64::from(current.vps_max_sublayers_minus1));
            } else {
                infer!(current.vps_dpb_max_tid[i as usize], current.vps_max_sublayers_minus1);
            }
            cbs_h266_dpb_parameters(
                ctx,
                rw,
                &mut current.vps_dpb_params[i as usize],
                current.vps_dpb_max_tid[i as usize],
                current.vps_sublayer_dpb_params_present_flag,
            )?;
            i += 1;
        }
        let mut i: i32 = 0;
        while i < i32::from(num_multi_layer_olss) {
            ues!(ctx, rw, "vps_ols_dpb_pic_width", current.vps_ols_dpb_pic_width[i as usize], 0, u16::MAX as i64);
            ues!(ctx, rw, "vps_ols_dpb_pic_height", current.vps_ols_dpb_pic_height[i as usize], 0, u16::MAX as i64);
            ubs!(ctx, rw, 2, "vps_ols_dpb_chroma_format", current.vps_ols_dpb_chroma_format[i as usize]);
            ues!(ctx, rw, "vps_ols_dpb_bitdepth_minus8", current.vps_ols_dpb_bitdepth_minus8[i as usize], 0, 8);
            if vps_num_dpb_params > 1 && vps_num_dpb_params != num_multi_layer_olss {
                ues!(ctx, rw, "vps_ols_dpb_params_idx", current.vps_ols_dpb_params_idx[i as usize], 0, i64::from(vps_num_dpb_params) - 1);
            } else if vps_num_dpb_params == 1 {
                infer!(current.vps_ols_dpb_params_idx[i as usize], 0);
            } else {
                infer!(current.vps_ols_dpb_params_idx[i as usize], i);
            }
            i += 1;
        }
        flag!(ctx, rw, "vps_timing_hrd_params_present_flag", current.vps_timing_hrd_params_present_flag);
        if current.vps_timing_hrd_params_present_flag != 0 {
            cbs_h266_general_timing_hrd_parameters(
                ctx,
                rw,
                &mut current.vps_general_timing_hrd_parameters,
            )?;
            if current.vps_max_sublayers_minus1 > 0 {
                flag!(ctx, rw, "vps_sublayer_cpb_params_present_flag", current.vps_sublayer_cpb_params_present_flag);
            } else {
                infer!(current.vps_sublayer_cpb_params_present_flag, 0);
            }
            ue!(ctx, rw, "vps_num_ols_timing_hrd_params_minus1", current.vps_num_ols_timing_hrd_params_minus1, 0, i64::from(num_multi_layer_olss) - 1);
            let mut i: i32 = 0;
            while i <= i32::from(current.vps_num_ols_timing_hrd_params_minus1) {
                let first_sublayer: u8;
                if current.vps_default_ptl_dpb_hrd_max_tid_flag == 0 {
                    us!(ctx, rw, 3, "vps_hrd_max_tid", current.vps_hrd_max_tid[i as usize], 0, i64::from(current.vps_max_sublayers_minus1));
                } else {
                    infer!(current.vps_hrd_max_tid[i as usize], current.vps_max_sublayers_minus1);
                }
                first_sublayer = if current.vps_sublayer_cpb_params_present_flag != 0 {
                    0
                } else {
                    current.vps_hrd_max_tid[i as usize]
                };
                cbs_h266_ols_timing_hrd_parameters(
                    ctx,
                    rw,
                    &mut current.vps_ols_timing_hrd_parameters,
                    first_sublayer,
                    current.vps_max_sublayers_minus1,
                    &current.vps_general_timing_hrd_parameters,
                )?;
                i += 1;
            }
            if current.vps_num_ols_timing_hrd_params_minus1 > 0
                && i32::from(current.vps_num_ols_timing_hrd_params_minus1) + 1
                    != i32::from(num_multi_layer_olss)
            {
                let mut i: i32 = 0;
                while i < i32::from(num_multi_layer_olss) {
                    ues!(ctx, rw, "vps_ols_timing_hrd_idx", current.vps_ols_timing_hrd_idx[i as usize], 0, i64::from(current.vps_num_ols_timing_hrd_params_minus1));
                    i += 1;
                }
            } else if current.vps_num_ols_timing_hrd_params_minus1 == 0 {
                let mut i: i32 = 0;
                while i < i32::from(num_multi_layer_olss) {
                    infer!(current.vps_ols_timing_hrd_idx[i as usize], 0);
                    i += 1;
                }
            } else {
                let mut i: i32 = 0;
                while i < i32::from(num_multi_layer_olss) {
                    infer!(current.vps_ols_timing_hrd_idx[i as usize], i);
                    i += 1;
                }
            }
        }
    }

    flag!(ctx, rw, "vps_extension_flag", current.vps_extension_flag);
    if current.vps_extension_flag != 0 {
        cbs_h266_extension_data(ctx, rw, &mut current.extension_data)?;
    }
    cbs_h266_rbsp_trailing_bits(ctx, rw)?;

    Ok(())
}

/// `FUNC(sps_range_extension)`.
fn cbs_h266_sps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSPS,
) -> Result<(), i32> {
    flag!(ctx, rw, "sps_extended_precision_flag", current.sps_extended_precision_flag);
    if current.sps_transform_skip_enabled_flag != 0 {
        flag!(ctx, rw, "sps_ts_residual_coding_rice_present_in_sh_flag", current.sps_ts_residual_coding_rice_present_in_sh_flag);
    } else {
        infer!(current.sps_ts_residual_coding_rice_present_in_sh_flag, 0);
    }
    flag!(ctx, rw, "sps_rrc_rice_extension_flag", current.sps_rrc_rice_extension_flag);
    flag!(ctx, rw, "sps_persistent_rice_adaptation_enabled_flag", current.sps_persistent_rice_adaptation_enabled_flag);
    flag!(ctx, rw, "sps_reverse_last_sig_coeff_enabled_flag", current.sps_reverse_last_sig_coeff_enabled_flag);

    Ok(())
}

/// `FUNC(sps)`.
fn cbs_h266_read_sps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSPS,
) -> Result<(), i32> {
    let h266_sub_width_c: [u8; 4] = [1, 2, 2, 1];
    let h266_sub_height_c: [u8; 4] = [1, 2, 1, 1];
    let mut max_width_minus1: i32;
    let mut max_height_minus1: i32;
    let ctb_log2_size_y: u32;
    let min_cb_log2_size_y: u32;
    let mut min_qt_log2_size_intra_y: u32;
    let mut min_qt_log2_size_inter_y: u32;
    let ctb_size_y: u32;
    let max_num_merge_cand: u32;
    let mut tmp_width_val: u32;
    let mut tmp_height_val: u32;
    let qp_bd_offset: u8;
    let sub_width_c: u8;
    let sub_height_c: u8;

    header!(ctx, "Sequence Parameter Set");

    cbs_h266_nal_unit_header(ctx, rw, &mut current.nal_unit_header, VVC_SPS_NUT as i32)?;

    ub!(ctx, rw, 4, "sps_seq_parameter_set_id", current.sps_seq_parameter_set_id);
    ub!(ctx, rw, 4, "sps_video_parameter_set_id", current.sps_video_parameter_set_id);
    if current.sps_video_parameter_set_id == 0 && ctx.priv_data.vps[0].is_none() {
        let mut vps = H266RawVPS::default();
        vps.vps_max_layers_minus1 = 0;
        vps.vps_independent_layer_flag[0] = 1;
        vps.vps_layer_id[0] = current.nal_unit_header.nuh_layer_id;
        ctx.priv_data.vps[0] = Some(Arc::new(vps));
    }

    u!(ctx, rw, 3, "sps_max_sublayers_minus1", current.sps_max_sublayers_minus1, 0, (VVC_MAX_SUBLAYERS - 1) as i64);
    u!(ctx, rw, 2, "sps_chroma_format_idc", current.sps_chroma_format_idc, 0, 3);
    sub_width_c = h266_sub_width_c[current.sps_chroma_format_idc as usize];
    sub_height_c = h266_sub_height_c[current.sps_chroma_format_idc as usize];

    u!(ctx, rw, 2, "sps_log2_ctu_size_minus5", current.sps_log2_ctu_size_minus5, 0, 3);
    ctb_log2_size_y = u32::from(current.sps_log2_ctu_size_minus5) + 5;
    ctb_size_y = 1u32 << ctb_log2_size_y;

    flag!(ctx, rw, "sps_ptl_dpb_hrd_params_present_flag", current.sps_ptl_dpb_hrd_params_present_flag);
    if current.sps_ptl_dpb_hrd_params_present_flag != 0 {
        cbs_h266_profile_tier_level(
            ctx,
            rw,
            &mut current.profile_tier_level,
            1,
            i32::from(current.sps_max_sublayers_minus1),
        )?;
    }
    flag!(ctx, rw, "sps_gdr_enabled_flag", current.sps_gdr_enabled_flag);
    flag!(ctx, rw, "sps_ref_pic_resampling_enabled_flag", current.sps_ref_pic_resampling_enabled_flag);
    if current.sps_ref_pic_resampling_enabled_flag != 0 {
        flag!(ctx, rw, "sps_res_change_in_clvs_allowed_flag", current.sps_res_change_in_clvs_allowed_flag);
    } else {
        infer!(current.sps_res_change_in_clvs_allowed_flag, 0);
    }

    ue!(ctx, rw, "sps_pic_width_max_in_luma_samples", current.sps_pic_width_max_in_luma_samples, 1, VVC_MAX_WIDTH as i64);
    ue!(ctx, rw, "sps_pic_height_max_in_luma_samples", current.sps_pic_height_max_in_luma_samples, 1, VVC_MAX_HEIGHT as i64);

    flag!(ctx, rw, "sps_conformance_window_flag", current.sps_conformance_window_flag);
    if current.sps_conformance_window_flag != 0 {
        let max_offsets_x =
            (u32::from(current.sps_pic_width_max_in_luma_samples) - 1) / u32::from(sub_width_c);
        let max_offsets_y =
            (u32::from(current.sps_pic_height_max_in_luma_samples) - 1) / u32::from(sub_height_c);
        ue!(ctx, rw, "sps_conf_win_left_offset", current.sps_conf_win_left_offset, 0, i64::from(max_offsets_x));
        ue!(ctx, rw, "sps_conf_win_right_offset", current.sps_conf_win_right_offset, 0, i64::from(max_offsets_x) - i64::from(current.sps_conf_win_left_offset));
        ue!(ctx, rw, "sps_conf_win_top_offset", current.sps_conf_win_top_offset, 0, i64::from(max_offsets_y));
        ue!(ctx, rw, "sps_conf_win_bottom_offset", current.sps_conf_win_bottom_offset, 0, i64::from(max_offsets_y) - i64::from(current.sps_conf_win_top_offset));
    } else {
        infer!(current.sps_conf_win_left_offset, 0);
        infer!(current.sps_conf_win_right_offset, 0);
        infer!(current.sps_conf_win_top_offset, 0);
        infer!(current.sps_conf_win_bottom_offset, 0);
    }

    tmp_width_val = av_ceil_rshift(
        u32::from(current.sps_pic_width_max_in_luma_samples),
        ctb_log2_size_y,
    );
    tmp_height_val = av_ceil_rshift(
        u32::from(current.sps_pic_height_max_in_luma_samples),
        ctb_log2_size_y,
    );
    max_width_minus1 = i32::try_from(tmp_width_val).unwrap() - 1;
    max_height_minus1 = i32::try_from(tmp_height_val).unwrap() - 1;

    let max_subpic_flag = i64::from(current.sps_res_change_in_clvs_allowed_flag == 0);
    u!(ctx, rw, 1, "sps_subpic_info_present_flag", current.sps_subpic_info_present_flag, 0, max_subpic_flag);
    if current.sps_subpic_info_present_flag != 0 {
        ue!(ctx, rw, "sps_num_subpics_minus1", current.sps_num_subpics_minus1, 0, (VVC_MAX_SLICES - 1) as i64);
        if current.sps_num_subpics_minus1 > 0 {
            flag!(ctx, rw, "sps_independent_subpics_flag", current.sps_independent_subpics_flag);
            flag!(ctx, rw, "sps_subpic_same_size_flag", current.sps_subpic_same_size_flag);
        }

        if current.sps_num_subpics_minus1 > 0 {
            let wlen = av_ceil_log2(tmp_width_val);
            let hlen = av_ceil_log2(tmp_height_val);
            infer!(current.sps_subpic_ctu_top_left_x[0], 0);
            infer!(current.sps_subpic_ctu_top_left_y[0], 0);
            if current.sps_pic_width_max_in_luma_samples > ctb_size_y as u16 {
                us!(ctx, rw, wlen, "sps_subpic_width_minus1", current.sps_subpic_width_minus1[0], 0, max_width_minus1 as i64);
            } else {
                infer!(current.sps_subpic_width_minus1[0], max_width_minus1);
            }
            if current.sps_pic_height_max_in_luma_samples > ctb_size_y as u16 {
                us!(ctx, rw, hlen, "sps_subpic_height_minus1", current.sps_subpic_height_minus1[0], 0, max_height_minus1 as i64);
            } else {
                infer!(current.sps_subpic_height_minus1[0], max_height_minus1);
            }
            if current.sps_independent_subpics_flag == 0 {
                flags!(ctx, rw, "sps_subpic_treated_as_pic_flag", current.sps_subpic_treated_as_pic_flag[0]);
                flags!(ctx, rw, "sps_loop_filter_across_subpic_enabled_flag", current.sps_loop_filter_across_subpic_enabled_flag[0]);
            } else {
                infer!(current.sps_subpic_treated_as_pic_flag[0], 1);
                infer!(current.sps_loop_filter_across_subpic_enabled_flag[0], 1);
            }
            let mut i: i32 = 1;
            while i <= i32::from(current.sps_num_subpics_minus1) {
                if current.sps_subpic_same_size_flag == 0 {
                    let win_right_edge = i32::from(current.sps_pic_width_max_in_luma_samples)
                        - i32::from(current.sps_conf_win_right_offset) * i32::from(sub_width_c);
                    let win_bottom_edge = i32::from(current.sps_pic_height_max_in_luma_samples)
                        - i32::from(current.sps_conf_win_bottom_offset) * i32::from(sub_height_c);
                    let win_left_edge =
                        i32::from(current.sps_conf_win_left_offset) * i32::from(sub_width_c);
                    let win_top_edge =
                        i32::from(current.sps_conf_win_top_offset) * i32::from(sub_height_c);
                    let win_left_edge_ctus =
                        av_ceil_rshift(win_left_edge as u32, ctb_log2_size_y) as i32;
                    let win_right_edge_ctus =
                        av_ceil_rshift(win_right_edge as u32, ctb_log2_size_y) as i32;
                    let win_top_edge_ctus =
                        av_ceil_rshift(win_top_edge as u32, ctb_log2_size_y) as i32;
                    let win_bottom_edge_ctus =
                        av_ceil_rshift(win_bottom_edge as u32, ctb_log2_size_y) as i32;
                    let min_width = std::cmp::max(
                        win_left_edge_ctus - i32::from(current.sps_subpic_ctu_top_left_x[i as usize]),
                        0,
                    );
                    let min_height = std::cmp::max(
                        win_top_edge_ctus - i32::from(current.sps_subpic_ctu_top_left_y[i as usize]),
                        0,
                    );

                    if current.sps_pic_width_max_in_luma_samples > ctb_size_y as u16 {
                        us!(ctx, rw, wlen, "sps_subpic_ctu_top_left_x", current.sps_subpic_ctu_top_left_x[i as usize], 0, (win_right_edge_ctus - 1) as i64);
                    } else {
                        infer!(current.sps_subpic_ctu_top_left_x[i as usize], 0);
                    }

                    if current.sps_pic_height_max_in_luma_samples > ctb_size_y as u16 {
                        us!(ctx, rw, hlen, "sps_subpic_ctu_top_left_y", current.sps_subpic_ctu_top_left_y[i as usize], 0, (win_bottom_edge_ctus - 1) as i64);
                    } else {
                        infer!(current.sps_subpic_ctu_top_left_y[i as usize], 0);
                    }

                    max_width_minus1 = i32::try_from(tmp_width_val).unwrap()
                        - i32::from(current.sps_subpic_ctu_top_left_x[i as usize])
                        - 1;
                    max_height_minus1 = i32::try_from(tmp_height_val).unwrap()
                        - i32::from(current.sps_subpic_ctu_top_left_y[i as usize])
                        - 1;

                    if i < i32::from(current.sps_num_subpics_minus1)
                        && current.sps_pic_width_max_in_luma_samples > ctb_size_y as u16
                    {
                        us!(ctx, rw, wlen, "sps_subpic_width_minus1", current.sps_subpic_width_minus1[i as usize], min_width as i64, max_width_minus1 as i64);
                    } else {
                        infer!(current.sps_subpic_width_minus1[i as usize], max_width_minus1);
                    }

                    if i < i32::from(current.sps_num_subpics_minus1)
                        && current.sps_pic_height_max_in_luma_samples > ctb_size_y as u16
                    {
                        us!(ctx, rw, hlen, "sps_subpic_height_minus1", current.sps_subpic_height_minus1[i as usize], min_height as i64, max_height_minus1 as i64);
                    } else {
                        infer!(current.sps_subpic_height_minus1[i as usize], max_height_minus1);
                    }
                } else {
                    let num_subpic_cols = i32::try_from(tmp_width_val).unwrap()
                        / (i32::from(current.sps_subpic_width_minus1[0]) + 1);
                    if tmp_width_val % (u32::from(current.sps_subpic_width_minus1[0]) + 1) != 0
                        || tmp_height_val % (u32::from(current.sps_subpic_height_minus1[0]) + 1) != 0
                        || i32::from(current.sps_num_subpics_minus1)
                            != (num_subpic_cols * i32::try_from(tmp_height_val).unwrap()
                                / (i32::from(current.sps_subpic_height_minus1[0]) + 1)
                                - 1)
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    infer!(current.sps_subpic_ctu_top_left_x[i as usize], (i % num_subpic_cols) * (i32::from(current.sps_subpic_width_minus1[0]) + 1));
                    infer!(current.sps_subpic_ctu_top_left_y[i as usize], (i / num_subpic_cols) * (i32::from(current.sps_subpic_height_minus1[0]) + 1));
                    infer!(current.sps_subpic_width_minus1[i as usize], current.sps_subpic_width_minus1[0]);
                    infer!(current.sps_subpic_height_minus1[i as usize], current.sps_subpic_height_minus1[0]);
                }
                if current.sps_independent_subpics_flag == 0 {
                    flags!(ctx, rw, "sps_subpic_treated_as_pic_flag", current.sps_subpic_treated_as_pic_flag[i as usize]);
                    flags!(ctx, rw, "sps_loop_filter_across_subpic_enabled_flag", current.sps_loop_filter_across_subpic_enabled_flag[i as usize]);
                } else {
                    infer!(current.sps_subpic_treated_as_pic_flag[i as usize], 1);
                    infer!(current.sps_loop_filter_across_subpic_enabled_flag[i as usize], 0);
                }
                i += 1;
            }
        } else {
            infer!(current.sps_subpic_ctu_top_left_x[0], 0);
            infer!(current.sps_subpic_ctu_top_left_y[0], 0);
            infer!(current.sps_subpic_width_minus1[0], max_width_minus1);
            infer!(current.sps_subpic_height_minus1[0], max_height_minus1);
        }
        ue!(ctx, rw, "sps_subpic_id_len_minus1", current.sps_subpic_id_len_minus1, 0, 15);
        if (1u32 << (u32::from(current.sps_subpic_id_len_minus1) + 1))
            < u32::from(current.sps_num_subpics_minus1) + 1
        {
            av_log_error!(
                "sps_subpic_id_len_minus1({}) is too small\n",
                current.sps_subpic_id_len_minus1
            );
            return Err(AVERROR_INVALIDDATA);
        }
        flag!(ctx, rw, "sps_subpic_id_mapping_explicitly_signalled_flag", current.sps_subpic_id_mapping_explicitly_signalled_flag);
        if current.sps_subpic_id_mapping_explicitly_signalled_flag != 0 {
            flag!(ctx, rw, "sps_subpic_id_mapping_present_flag", current.sps_subpic_id_mapping_present_flag);
            if current.sps_subpic_id_mapping_present_flag != 0 {
                let mut i: i32 = 0;
                while i <= i32::from(current.sps_num_subpics_minus1) {
                    ubs!(ctx, rw, i32::from(current.sps_subpic_id_len_minus1) + 1, "sps_subpic_id", current.sps_subpic_id[i as usize]);
                    i += 1;
                }
            }
        }
    } else {
        infer!(current.sps_num_subpics_minus1, 0);
        infer!(current.sps_independent_subpics_flag, 1);
        infer!(current.sps_subpic_same_size_flag, 0);
        infer!(current.sps_subpic_id_mapping_explicitly_signalled_flag, 0);
        infer!(current.sps_subpic_ctu_top_left_x[0], 0);
        infer!(current.sps_subpic_ctu_top_left_y[0], 0);
        infer!(current.sps_subpic_width_minus1[0], max_width_minus1);
        infer!(current.sps_subpic_height_minus1[0], max_height_minus1);
    }

    ue!(ctx, rw, "sps_bitdepth_minus8", current.sps_bitdepth_minus8, 0, 8);
    qp_bd_offset = 6 * current.sps_bitdepth_minus8;

    flag!(ctx, rw, "sps_entropy_coding_sync_enabled_flag", current.sps_entropy_coding_sync_enabled_flag);
    flag!(ctx, rw, "sps_entry_point_offsets_present_flag", current.sps_entry_point_offsets_present_flag);

    u!(ctx, rw, 4, "sps_log2_max_pic_order_cnt_lsb_minus4", current.sps_log2_max_pic_order_cnt_lsb_minus4, 0, 12);
    flag!(ctx, rw, "sps_poc_msb_cycle_flag", current.sps_poc_msb_cycle_flag);
    if current.sps_poc_msb_cycle_flag != 0 {
        ue!(ctx, rw, "sps_poc_msb_cycle_len_minus1", current.sps_poc_msb_cycle_len_minus1, 0, 32 - i64::from(current.sps_log2_max_pic_order_cnt_lsb_minus4) - 5);
    }

    u!(ctx, rw, 2, "sps_num_extra_ph_bytes", current.sps_num_extra_ph_bytes, 0, 2);
    let mut i: i32 = 0;
    while i < i32::from(current.sps_num_extra_ph_bytes) * 8 {
        flags!(ctx, rw, "sps_extra_ph_bit_present_flag", current.sps_extra_ph_bit_present_flag[i as usize]);
        i += 1;
    }

    u!(ctx, rw, 2, "sps_num_extra_sh_bytes", current.sps_num_extra_sh_bytes, 0, 2);
    let mut i: i32 = 0;
    while i < i32::from(current.sps_num_extra_sh_bytes) * 8 {
        flags!(ctx, rw, "sps_extra_sh_bit_present_flag", current.sps_extra_sh_bit_present_flag[i as usize]);
        i += 1;
    }

    if current.sps_ptl_dpb_hrd_params_present_flag != 0 {
        if current.sps_max_sublayers_minus1 > 0 {
            flag!(ctx, rw, "sps_sublayer_dpb_params_flag", current.sps_sublayer_dpb_params_flag);
        } else {
            infer!(current.sps_sublayer_dpb_params_flag, 0);
        }
        cbs_h266_dpb_parameters(
            ctx,
            rw,
            &mut current.sps_dpb_params,
            current.sps_max_sublayers_minus1,
            current.sps_sublayer_dpb_params_flag,
        )?;
    }

    ue!(ctx, rw, "sps_log2_min_luma_coding_block_size_minus2", current.sps_log2_min_luma_coding_block_size_minus2, 0, std::cmp::min(4, i32::from(current.sps_log2_ctu_size_minus5) + 3) as i64);
    min_cb_log2_size_y = u32::from(current.sps_log2_min_luma_coding_block_size_minus2) + 2;

    flag!(ctx, rw, "sps_partition_constraints_override_enabled_flag", current.sps_partition_constraints_override_enabled_flag);

    ue!(ctx, rw, "sps_log2_diff_min_qt_min_cb_intra_slice_luma", current.sps_log2_diff_min_qt_min_cb_intra_slice_luma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_cb_log2_size_y as i32) as i64);
    min_qt_log2_size_intra_y =
        u32::from(current.sps_log2_diff_min_qt_min_cb_intra_slice_luma) + min_cb_log2_size_y;

    ue!(ctx, rw, "sps_max_mtt_hierarchy_depth_intra_slice_luma", current.sps_max_mtt_hierarchy_depth_intra_slice_luma, 0, (2 * (ctb_log2_size_y as i32 - min_cb_log2_size_y as i32)) as i64);

    if current.sps_max_mtt_hierarchy_depth_intra_slice_luma != 0 {
        ue!(ctx, rw, "sps_log2_diff_max_bt_min_qt_intra_slice_luma", current.sps_log2_diff_max_bt_min_qt_intra_slice_luma, 0, (ctb_log2_size_y as i32 - min_qt_log2_size_intra_y as i32) as i64);
        ue!(ctx, rw, "sps_log2_diff_max_tt_min_qt_intra_slice_luma", current.sps_log2_diff_max_tt_min_qt_intra_slice_luma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_intra_y as i32) as i64);
    } else {
        infer!(current.sps_log2_diff_max_bt_min_qt_intra_slice_luma, 0);
        infer!(current.sps_log2_diff_max_tt_min_qt_intra_slice_luma, 0);
    }

    if current.sps_chroma_format_idc != 0 {
        flag!(ctx, rw, "sps_qtbtt_dual_tree_intra_flag", current.sps_qtbtt_dual_tree_intra_flag);
    } else {
        infer!(current.sps_qtbtt_dual_tree_intra_flag, 0);
    }

    if current.sps_qtbtt_dual_tree_intra_flag != 0 {
        ue!(ctx, rw, "sps_log2_diff_min_qt_min_cb_intra_slice_chroma", current.sps_log2_diff_min_qt_min_cb_intra_slice_chroma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_cb_log2_size_y as i32) as i64);
        ue!(ctx, rw, "sps_max_mtt_hierarchy_depth_intra_slice_chroma", current.sps_max_mtt_hierarchy_depth_intra_slice_chroma, 0, (2 * (ctb_log2_size_y as i32 - min_cb_log2_size_y as i32)) as i64);
        if current.sps_max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
            let min_qt_log2_size_intra_c = u32::from(
                current.sps_log2_diff_min_qt_min_cb_intra_slice_chroma,
            ) + min_cb_log2_size_y;
            ue!(ctx, rw, "sps_log2_diff_max_bt_min_qt_intra_slice_chroma", current.sps_log2_diff_max_bt_min_qt_intra_slice_chroma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_intra_c as i32) as i64);
            ue!(ctx, rw, "sps_log2_diff_max_tt_min_qt_intra_slice_chroma", current.sps_log2_diff_max_tt_min_qt_intra_slice_chroma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_intra_c as i32) as i64);
        }
    } else {
        infer!(current.sps_log2_diff_min_qt_min_cb_intra_slice_chroma, 0);
        infer!(current.sps_max_mtt_hierarchy_depth_intra_slice_chroma, 0);
    }
    if current.sps_max_mtt_hierarchy_depth_intra_slice_chroma == 0 {
        infer!(current.sps_log2_diff_max_bt_min_qt_intra_slice_chroma, 0);
        infer!(current.sps_log2_diff_max_tt_min_qt_intra_slice_chroma, 0);
    }

    ue!(ctx, rw, "sps_log2_diff_min_qt_min_cb_inter_slice", current.sps_log2_diff_min_qt_min_cb_inter_slice, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_cb_log2_size_y as i32) as i64);
    min_qt_log2_size_inter_y =
        u32::from(current.sps_log2_diff_min_qt_min_cb_inter_slice) + min_cb_log2_size_y;

    ue!(ctx, rw, "sps_max_mtt_hierarchy_depth_inter_slice", current.sps_max_mtt_hierarchy_depth_inter_slice, 0, (2 * (ctb_log2_size_y as i32 - min_cb_log2_size_y as i32)) as i64);
    if current.sps_max_mtt_hierarchy_depth_inter_slice != 0 {
        ue!(ctx, rw, "sps_log2_diff_max_bt_min_qt_inter_slice", current.sps_log2_diff_max_bt_min_qt_inter_slice, 0, (ctb_log2_size_y as i32 - min_qt_log2_size_inter_y as i32) as i64);
        ue!(ctx, rw, "sps_log2_diff_max_tt_min_qt_inter_slice", current.sps_log2_diff_max_tt_min_qt_inter_slice, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_inter_y as i32) as i64);
    } else {
        infer!(current.sps_log2_diff_max_bt_min_qt_inter_slice, 0);
        infer!(current.sps_log2_diff_max_tt_min_qt_inter_slice, 0);
    }

    if ctb_size_y > 32 {
        flag!(ctx, rw, "sps_max_luma_transform_size_64_flag", current.sps_max_luma_transform_size_64_flag);
    } else {
        infer!(current.sps_max_luma_transform_size_64_flag, 0);
    }

    flag!(ctx, rw, "sps_transform_skip_enabled_flag", current.sps_transform_skip_enabled_flag);
    if current.sps_transform_skip_enabled_flag != 0 {
        ue!(ctx, rw, "sps_log2_transform_skip_max_size_minus2", current.sps_log2_transform_skip_max_size_minus2, 0, 3);
        flag!(ctx, rw, "sps_bdpcm_enabled_flag", current.sps_bdpcm_enabled_flag);
    }

    flag!(ctx, rw, "sps_mts_enabled_flag", current.sps_mts_enabled_flag);
    if current.sps_mts_enabled_flag != 0 {
        flag!(ctx, rw, "sps_explicit_mts_intra_enabled_flag", current.sps_explicit_mts_intra_enabled_flag);
        flag!(ctx, rw, "sps_explicit_mts_inter_enabled_flag", current.sps_explicit_mts_inter_enabled_flag);
    } else {
        infer!(current.sps_explicit_mts_intra_enabled_flag, 0);
        infer!(current.sps_explicit_mts_inter_enabled_flag, 0);
    }

    flag!(ctx, rw, "sps_lfnst_enabled_flag", current.sps_lfnst_enabled_flag);

    if current.sps_chroma_format_idc != 0 {
        let num_qp_tables: u8;
        flag!(ctx, rw, "sps_joint_cbcr_enabled_flag", current.sps_joint_cbcr_enabled_flag);
        flag!(ctx, rw, "sps_same_qp_table_for_chroma_flag", current.sps_same_qp_table_for_chroma_flag);
        num_qp_tables = if current.sps_same_qp_table_for_chroma_flag != 0 {
            1
        } else if current.sps_joint_cbcr_enabled_flag != 0 {
            3
        } else {
            2
        };
        let mut i: i32 = 0;
        while i < i32::from(num_qp_tables) {
            ses!(ctx, rw, "sps_qp_table_start_minus26", current.sps_qp_table_start_minus26[i as usize], (-26 - i32::from(qp_bd_offset)) as i64, 36);
            ues!(ctx, rw, "sps_num_points_in_qp_table_minus1", current.sps_num_points_in_qp_table_minus1[i as usize], 0, 36 - i64::from(current.sps_qp_table_start_minus26[i as usize]));
            let mut j: i32 = 0;
            while j <= i32::from(current.sps_num_points_in_qp_table_minus1[i as usize]) {
                let max = max_uint_bits(8);
                ues!(ctx, rw, "sps_delta_qp_in_val_minus1", current.sps_delta_qp_in_val_minus1[i as usize][j as usize], 0, max as i64);
                ues!(ctx, rw, "sps_delta_qp_diff_val", current.sps_delta_qp_diff_val[i as usize][j as usize], 0, max as i64);
                j += 1;
            }
            i += 1;
        }
    } else {
        infer!(current.sps_joint_cbcr_enabled_flag, 0);
        infer!(current.sps_same_qp_table_for_chroma_flag, 0);
    }

    flag!(ctx, rw, "sps_sao_enabled_flag", current.sps_sao_enabled_flag);
    flag!(ctx, rw, "sps_alf_enabled_flag", current.sps_alf_enabled_flag);
    if current.sps_alf_enabled_flag != 0 && current.sps_chroma_format_idc != 0 {
        flag!(ctx, rw, "sps_ccalf_enabled_flag", current.sps_ccalf_enabled_flag);
    } else {
        infer!(current.sps_ccalf_enabled_flag, 0);
    }
    flag!(ctx, rw, "sps_lmcs_enabled_flag", current.sps_lmcs_enabled_flag);
    flag!(ctx, rw, "sps_weighted_pred_flag", current.sps_weighted_pred_flag);
    flag!(ctx, rw, "sps_weighted_bipred_flag", current.sps_weighted_bipred_flag);
    flag!(ctx, rw, "sps_long_term_ref_pics_flag", current.sps_long_term_ref_pics_flag);
    if current.sps_video_parameter_set_id > 0 {
        flag!(ctx, rw, "sps_inter_layer_prediction_enabled_flag", current.sps_inter_layer_prediction_enabled_flag);
    } else {
        infer!(current.sps_inter_layer_prediction_enabled_flag, 0);
    }
    flag!(ctx, rw, "sps_idr_rpl_present_flag", current.sps_idr_rpl_present_flag);
    flag!(ctx, rw, "sps_rpl1_same_as_rpl0_flag", current.sps_rpl1_same_as_rpl0_flag);

    // The RPL reader borrows the SPS immutably while the loop mutates
    // current.sps_ref_pic_list_struct; snapshot the (already fully parsed)
    // SPS fields it reads (C passes the same `current` pointer).
    let sps_snapshot = current.clone();
    let mut i: i32 = 0;
    while i < if current.sps_rpl1_same_as_rpl0_flag != 0 { 1 } else { 2 } {
        ues!(ctx, rw, "sps_num_ref_pic_lists", current.sps_num_ref_pic_lists[i as usize], 0, VVC_MAX_REF_PIC_LISTS as i64);
        let mut j: i32 = 0;
        while j < i32::from(current.sps_num_ref_pic_lists[i as usize]) {
            cbs_h266_ref_pic_list_struct(
                ctx,
                rw,
                &mut current.sps_ref_pic_list_struct[i as usize][j as usize],
                i as u8,
                j as u8,
                &sps_snapshot,
            )?;
            j += 1;
        }
        i += 1;
    }

    if current.sps_rpl1_same_as_rpl0_flag != 0 {
        current.sps_num_ref_pic_lists[1] = current.sps_num_ref_pic_lists[0];
        let mut j: i32 = 0;
        while j < i32::from(current.sps_num_ref_pic_lists[0]) {
            current.sps_ref_pic_list_struct[1][j as usize] =
                current.sps_ref_pic_list_struct[0][j as usize].clone();
            j += 1;
        }
    }

    flag!(ctx, rw, "sps_ref_wraparound_enabled_flag", current.sps_ref_wraparound_enabled_flag);

    flag!(ctx, rw, "sps_temporal_mvp_enabled_flag", current.sps_temporal_mvp_enabled_flag);
    if current.sps_temporal_mvp_enabled_flag != 0 {
        flag!(ctx, rw, "sps_sbtmvp_enabled_flag", current.sps_sbtmvp_enabled_flag);
    } else {
        infer!(current.sps_sbtmvp_enabled_flag, 0);
    }

    flag!(ctx, rw, "sps_amvr_enabled_flag", current.sps_amvr_enabled_flag);
    flag!(ctx, rw, "sps_bdof_enabled_flag", current.sps_bdof_enabled_flag);
    if current.sps_bdof_enabled_flag != 0 {
        flag!(ctx, rw, "sps_bdof_control_present_in_ph_flag", current.sps_bdof_control_present_in_ph_flag);
    } else {
        infer!(current.sps_bdof_control_present_in_ph_flag, 0);
    }

    flag!(ctx, rw, "sps_smvd_enabled_flag", current.sps_smvd_enabled_flag);
    flag!(ctx, rw, "sps_dmvr_enabled_flag", current.sps_dmvr_enabled_flag);
    if current.sps_dmvr_enabled_flag != 0 {
        flag!(ctx, rw, "sps_dmvr_control_present_in_ph_flag", current.sps_dmvr_control_present_in_ph_flag);
    } else {
        infer!(current.sps_dmvr_control_present_in_ph_flag, 0);
    }

    flag!(ctx, rw, "sps_mmvd_enabled_flag", current.sps_mmvd_enabled_flag);
    if current.sps_mmvd_enabled_flag != 0 {
        flag!(ctx, rw, "sps_mmvd_fullpel_only_enabled_flag", current.sps_mmvd_fullpel_only_enabled_flag);
    } else {
        infer!(current.sps_mmvd_fullpel_only_enabled_flag, 0);
    }

    ue!(ctx, rw, "sps_six_minus_max_num_merge_cand", current.sps_six_minus_max_num_merge_cand, 0, 5);
    max_num_merge_cand = 6 - u32::from(current.sps_six_minus_max_num_merge_cand);

    flag!(ctx, rw, "sps_sbt_enabled_flag", current.sps_sbt_enabled_flag);

    flag!(ctx, rw, "sps_affine_enabled_flag", current.sps_affine_enabled_flag);
    if current.sps_affine_enabled_flag != 0 {
        ue!(ctx, rw, "sps_five_minus_max_num_subblock_merge_cand", current.sps_five_minus_max_num_subblock_merge_cand, 0, (5 - i64::from(current.sps_sbtmvp_enabled_flag)) as i64);
        flag!(ctx, rw, "sps_6param_affine_enabled_flag", current.sps_6param_affine_enabled_flag);
        if current.sps_amvr_enabled_flag != 0 {
            flag!(ctx, rw, "sps_affine_amvr_enabled_flag", current.sps_affine_amvr_enabled_flag);
        } else {
            infer!(current.sps_affine_amvr_enabled_flag, 0);
        }
        flag!(ctx, rw, "sps_affine_prof_enabled_flag", current.sps_affine_prof_enabled_flag);
        if current.sps_affine_prof_enabled_flag != 0 {
            flag!(ctx, rw, "sps_prof_control_present_in_ph_flag", current.sps_prof_control_present_in_ph_flag);
        } else {
            infer!(current.sps_prof_control_present_in_ph_flag, 0);
        }
    } else {
        infer!(current.sps_6param_affine_enabled_flag, 0);
        infer!(current.sps_affine_amvr_enabled_flag, 0);
        infer!(current.sps_affine_prof_enabled_flag, 0);
        infer!(current.sps_prof_control_present_in_ph_flag, 0);
    }

    flag!(ctx, rw, "sps_bcw_enabled_flag", current.sps_bcw_enabled_flag);
    flag!(ctx, rw, "sps_ciip_enabled_flag", current.sps_ciip_enabled_flag);

    if max_num_merge_cand >= 2 {
        flag!(ctx, rw, "sps_gpm_enabled_flag", current.sps_gpm_enabled_flag);
        if current.sps_gpm_enabled_flag != 0 && max_num_merge_cand >= 3 {
            ue!(ctx, rw, "sps_max_num_merge_cand_minus_max_num_gpm_cand", current.sps_max_num_merge_cand_minus_max_num_gpm_cand, 0, (max_num_merge_cand - 2) as i64);
        }
    } else {
        infer!(current.sps_gpm_enabled_flag, 0);
    }

    ue!(ctx, rw, "sps_log2_parallel_merge_level_minus2", current.sps_log2_parallel_merge_level_minus2, 0, (ctb_log2_size_y - 2) as i64);

    flag!(ctx, rw, "sps_isp_enabled_flag", current.sps_isp_enabled_flag);
    flag!(ctx, rw, "sps_mrl_enabled_flag", current.sps_mrl_enabled_flag);
    flag!(ctx, rw, "sps_mip_enabled_flag", current.sps_mip_enabled_flag);

    if current.sps_chroma_format_idc != 0 {
        flag!(ctx, rw, "sps_cclm_enabled_flag", current.sps_cclm_enabled_flag);
    } else {
        infer!(current.sps_cclm_enabled_flag, 0);
    }
    if current.sps_chroma_format_idc == 1 {
        flag!(ctx, rw, "sps_chroma_horizontal_collocated_flag", current.sps_chroma_horizontal_collocated_flag);
        flag!(ctx, rw, "sps_chroma_vertical_collocated_flag", current.sps_chroma_vertical_collocated_flag);
    } else {
        infer!(current.sps_chroma_horizontal_collocated_flag, 1);
        infer!(current.sps_chroma_vertical_collocated_flag, 1);
    }

    flag!(ctx, rw, "sps_palette_enabled_flag", current.sps_palette_enabled_flag);
    if current.sps_chroma_format_idc == 3 && current.sps_max_luma_transform_size_64_flag == 0 {
        flag!(ctx, rw, "sps_act_enabled_flag", current.sps_act_enabled_flag);
    } else {
        infer!(current.sps_act_enabled_flag, 0);
    }
    if current.sps_transform_skip_enabled_flag != 0 || current.sps_palette_enabled_flag != 0 {
        ue!(ctx, rw, "sps_min_qp_prime_ts", current.sps_min_qp_prime_ts, 0, 8);
    }

    flag!(ctx, rw, "sps_ibc_enabled_flag", current.sps_ibc_enabled_flag);
    if current.sps_ibc_enabled_flag != 0 {
        ue!(ctx, rw, "sps_six_minus_max_num_ibc_merge_cand", current.sps_six_minus_max_num_ibc_merge_cand, 0, 5);
    }

    flag!(ctx, rw, "sps_ladf_enabled_flag", current.sps_ladf_enabled_flag);
    if current.sps_ladf_enabled_flag != 0 {
        ub!(ctx, rw, 2, "sps_num_ladf_intervals_minus2", current.sps_num_ladf_intervals_minus2);
        se!(ctx, rw, "sps_ladf_lowest_interval_qp_offset", current.sps_ladf_lowest_interval_qp_offset, -63, 63);
        let mut i: i32 = 0;
        while i < i32::from(current.sps_num_ladf_intervals_minus2) + 1 {
            ses!(ctx, rw, "sps_ladf_qp_offset", current.sps_ladf_qp_offset[i as usize], -63, 63);
            ues!(ctx, rw, "sps_ladf_delta_threshold_minus1", current.sps_ladf_delta_threshold_minus1[i as usize], 0, ((2u32 << (8 + i32::from(current.sps_bitdepth_minus8))) - 3) as i64);
            i += 1;
        }
    }

    flag!(ctx, rw, "sps_explicit_scaling_list_enabled_flag", current.sps_explicit_scaling_list_enabled_flag);
    if current.sps_lfnst_enabled_flag != 0 && current.sps_explicit_scaling_list_enabled_flag != 0 {
        flag!(ctx, rw, "sps_scaling_matrix_for_lfnst_disabled_flag", current.sps_scaling_matrix_for_lfnst_disabled_flag);
    }

    if current.sps_act_enabled_flag != 0 && current.sps_explicit_scaling_list_enabled_flag != 0 {
        flag!(ctx, rw, "sps_scaling_matrix_for_alternative_colour_space_disabled_flag", current.sps_scaling_matrix_for_alternative_colour_space_disabled_flag);
    } else {
        infer!(current.sps_scaling_matrix_for_alternative_colour_space_disabled_flag, 0);
    }
    if current.sps_scaling_matrix_for_alternative_colour_space_disabled_flag != 0 {
        flag!(ctx, rw, "sps_scaling_matrix_designated_colour_space_flag", current.sps_scaling_matrix_designated_colour_space_flag);
    }

    flag!(ctx, rw, "sps_dep_quant_enabled_flag", current.sps_dep_quant_enabled_flag);
    flag!(ctx, rw, "sps_sign_data_hiding_enabled_flag", current.sps_sign_data_hiding_enabled_flag);

    flag!(ctx, rw, "sps_virtual_boundaries_enabled_flag", current.sps_virtual_boundaries_enabled_flag);
    if current.sps_virtual_boundaries_enabled_flag != 0 {
        let max_vb_flag = i64::from(current.sps_res_change_in_clvs_allowed_flag == 0);
        u!(ctx, rw, 1, "sps_virtual_boundaries_present_flag", current.sps_virtual_boundaries_present_flag, 0, max_vb_flag);
        if current.sps_virtual_boundaries_present_flag != 0 {
            ue!(ctx, rw, "sps_num_ver_virtual_boundaries", current.sps_num_ver_virtual_boundaries, 0, if current.sps_pic_width_max_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
            let mut i: i32 = 0;
            while i < i32::from(current.sps_num_ver_virtual_boundaries) {
                ues!(ctx, rw, "sps_virtual_boundary_pos_x_minus1", current.sps_virtual_boundary_pos_x_minus1[i as usize], 0, ((i64::from(current.sps_pic_width_max_in_luma_samples) + 7) / 8 - 2) as i64);
                i += 1;
            }
            ue!(ctx, rw, "sps_num_hor_virtual_boundaries", current.sps_num_hor_virtual_boundaries, 0, if current.sps_pic_height_max_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
            let mut i: i32 = 0;
            while i < i32::from(current.sps_num_hor_virtual_boundaries) {
                ues!(ctx, rw, "sps_virtual_boundary_pos_y_minus1", current.sps_virtual_boundary_pos_y_minus1[i as usize], 0, ((i64::from(current.sps_pic_height_max_in_luma_samples) + 7) / 8 - 2) as i64);
                i += 1;
            }
        }
    } else {
        infer!(current.sps_virtual_boundaries_present_flag, 0);
        infer!(current.sps_num_ver_virtual_boundaries, 0);
        infer!(current.sps_num_hor_virtual_boundaries, 0);
    }

    if current.sps_ptl_dpb_hrd_params_present_flag != 0 {
        flag!(ctx, rw, "sps_timing_hrd_params_present_flag", current.sps_timing_hrd_params_present_flag);
        if current.sps_timing_hrd_params_present_flag != 0 {
            let first_sublayer: u8;
            cbs_h266_general_timing_hrd_parameters(
                ctx,
                rw,
                &mut current.sps_general_timing_hrd_parameters,
            )?;
            if current.sps_max_sublayers_minus1 > 0 {
                flag!(ctx, rw, "sps_sublayer_cpb_params_present_flag", current.sps_sublayer_cpb_params_present_flag);
            } else {
                infer!(current.sps_sublayer_cpb_params_present_flag, 0);
            }
            first_sublayer = if current.sps_sublayer_cpb_params_present_flag != 0 {
                0
            } else {
                current.sps_max_sublayers_minus1
            };
            cbs_h266_ols_timing_hrd_parameters(
                ctx,
                rw,
                &mut current.sps_ols_timing_hrd_parameters,
                first_sublayer,
                current.sps_max_sublayers_minus1,
                &current.sps_general_timing_hrd_parameters,
            )?;
        }
    }

    flag!(ctx, rw, "sps_field_seq_flag", current.sps_field_seq_flag);
    flag!(ctx, rw, "sps_vui_parameters_present_flag", current.sps_vui_parameters_present_flag);
    if current.sps_vui_parameters_present_flag != 0 {
        ue!(ctx, rw, "sps_vui_payload_size_minus1", current.sps_vui_payload_size_minus1, 0, 1023);
        while rw.get_bits_count() % 8 != 0 {
            fixed!(ctx, rw, 1, "sps_vui_alignment_zero_bit", 0);
        }
        cbs_h266_vui_payload(
            ctx,
            rw,
            &mut current.vui,
            current.sps_vui_payload_size_minus1 + 1,
            current.sps_chroma_format_idc,
        )?;
    } else {
        cbs_h266_vui_parameters_default(ctx, rw, &mut current.vui)?;
    }

    flag!(ctx, rw, "sps_extension_flag", current.sps_extension_flag);
    if current.sps_extension_flag != 0 {
        flag!(ctx, rw, "sps_range_extension_flag", current.sps_range_extension_flag);
        ub!(ctx, rw, 7, "sps_extension_7bits", current.sps_extension_7bits);

        if current.sps_range_extension_flag != 0 {
            if current.sps_bitdepth_minus8 <= 10 - 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            cbs_h266_sps_range_extension(ctx, rw, current)?;
        } else {
            infer!(current.sps_extended_precision_flag, 0);
            infer!(current.sps_ts_residual_coding_rice_present_in_sh_flag, 0);
            infer!(current.sps_rrc_rice_extension_flag, 0);
            infer!(current.sps_persistent_rice_adaptation_enabled_flag, 0);
            infer!(current.sps_reverse_last_sig_coeff_enabled_flag, 0);
        }
    } else {
        infer!(current.sps_range_extension_flag, 0);
        infer!(current.sps_extension_7bits, 0);
        infer!(current.sps_extended_precision_flag, 0);
        infer!(current.sps_ts_residual_coding_rice_present_in_sh_flag, 0);
        infer!(current.sps_rrc_rice_extension_flag, 0);
        infer!(current.sps_persistent_rice_adaptation_enabled_flag, 0);
        infer!(current.sps_reverse_last_sig_coeff_enabled_flag, 0);
    }

    if current.sps_extension_7bits != 0 {
        cbs_h266_extension_data(ctx, rw, &mut current.extension_data)?;
    }

    cbs_h266_rbsp_trailing_bits(ctx, rw)?;

    Ok(())
}

/// `FUNC(pps)`.
fn cbs_h266_read_pps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawPPS,
) -> Result<(), i32> {
    let h266_sub_width_c: [u8; 4] = [1, 2, 2, 1];
    let h266_sub_height_c: [u8; 4] = [1, 2, 1, 1];
    let sps: Arc<H266RawSPS>;
    let min_cb_size_y: u32;
    let divisor: u32;
    let ctb_size_y: u32;
    let pic_width_in_ctbs_y: u32;
    let pic_height_in_ctbs_y: u32;
    let sub_width_c: u8;
    let sub_height_c: u8;
    let qp_bd_offset: u8;

    header!(ctx, "Picture Parameter Set");

    cbs_h266_nal_unit_header(ctx, rw, &mut current.nal_unit_header, VVC_PPS_NUT as i32)?;

    ub!(ctx, rw, 6, "pps_pic_parameter_set_id", current.pps_pic_parameter_set_id);
    ub!(ctx, rw, 4, "pps_seq_parameter_set_id", current.pps_seq_parameter_set_id);
    sps = ctx.priv_data.sps[current.pps_seq_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!(
                "SPS id {} not available.\n",
                current.pps_seq_parameter_set_id
            );
            AVERROR_INVALIDDATA
        })?;

    flag!(ctx, rw, "pps_mixed_nalu_types_in_pic_flag", current.pps_mixed_nalu_types_in_pic_flag);
    ue!(ctx, rw, "pps_pic_width_in_luma_samples", current.pps_pic_width_in_luma_samples, 1, i64::from(sps.sps_pic_width_max_in_luma_samples));
    ue!(ctx, rw, "pps_pic_height_in_luma_samples", current.pps_pic_height_in_luma_samples, 1, i64::from(sps.sps_pic_height_max_in_luma_samples));

    min_cb_size_y = 1u32 << (u32::from(sps.sps_log2_min_luma_coding_block_size_minus2) + 2);
    divisor = std::cmp::max(min_cb_size_y, 8);
    if u32::from(current.pps_pic_width_in_luma_samples) % divisor != 0
        || u32::from(current.pps_pic_height_in_luma_samples) % divisor != 0
    {
        av_log_error!(
            "Invalid dimensions: {}x{} not divisible by {}, MinCbSizeY = {}.\n",
            current.pps_pic_width_in_luma_samples,
            current.pps_pic_height_in_luma_samples,
            divisor,
            min_cb_size_y
        );
        return Err(AVERROR_INVALIDDATA);
    }
    if sps.sps_res_change_in_clvs_allowed_flag == 0
        && (current.pps_pic_width_in_luma_samples != sps.sps_pic_width_max_in_luma_samples
            || current.pps_pic_height_in_luma_samples
                != sps.sps_pic_height_max_in_luma_samples)
    {
        av_log_error!(
            "Resolution change is not allowed, in max resolution ({}x{}) mismatched with pps({}x{}).\n",
            sps.sps_pic_width_max_in_luma_samples,
            sps.sps_pic_height_max_in_luma_samples,
            current.pps_pic_width_in_luma_samples,
            current.pps_pic_height_in_luma_samples
        );
        return Err(AVERROR_INVALIDDATA);
    }

    ctb_size_y = 1u32 << (u32::from(sps.sps_log2_ctu_size_minus5) + 5);
    if sps.sps_ref_wraparound_enabled_flag != 0 {
        if (ctb_size_y / min_cb_size_y + 1)
            > (u32::from(current.pps_pic_width_in_luma_samples) / min_cb_size_y - 1)
        {
            av_log_error!(
                "Invalid width({}), ctb_size_y = {}, min_cb_size_y = {}.\n",
                current.pps_pic_width_in_luma_samples,
                ctb_size_y,
                min_cb_size_y
            );
            return Err(AVERROR_INVALIDDATA);
        }
    }

    flag!(ctx, rw, "pps_conformance_window_flag", current.pps_conformance_window_flag);
    if current.pps_pic_width_in_luma_samples == sps.sps_pic_width_max_in_luma_samples
        && current.pps_pic_height_in_luma_samples == sps.sps_pic_height_max_in_luma_samples
        && current.pps_conformance_window_flag != 0
    {
        av_log_error!("Conformance window flag should not true.\n");
        return Err(AVERROR_INVALIDDATA);
    }

    sub_width_c = h266_sub_width_c[sps.sps_chroma_format_idc as usize];
    sub_height_c = h266_sub_height_c[sps.sps_chroma_format_idc as usize];
    if current.pps_conformance_window_flag != 0 {
        ue!(ctx, rw, "pps_conf_win_left_offset", current.pps_conf_win_left_offset, 0, i64::from(current.pps_pic_width_in_luma_samples));
        ue!(ctx, rw, "pps_conf_win_right_offset", current.pps_conf_win_right_offset, 0, i64::from(current.pps_pic_width_in_luma_samples));
        ue!(ctx, rw, "pps_conf_win_top_offset", current.pps_conf_win_top_offset, 0, i64::from(current.pps_pic_height_in_luma_samples));
        ue!(ctx, rw, "pps_conf_win_bottom_offset", current.pps_conf_win_bottom_offset, 0, i64::from(current.pps_pic_height_in_luma_samples));
        if u32::from(sub_width_c)
            * (u32::from(current.pps_conf_win_left_offset)
                + u32::from(current.pps_conf_win_right_offset))
            >= u32::from(current.pps_pic_width_in_luma_samples)
            || u32::from(sub_height_c)
                * (u32::from(current.pps_conf_win_top_offset)
                    + u32::from(current.pps_conf_win_bottom_offset))
                >= u32::from(current.pps_pic_height_in_luma_samples)
        {
            av_log_error!(
                "Invalid pps conformance window: ({}, {}, {}, {}), resolution is {}x{}, sub wxh is {}x{}.\n",
                current.pps_conf_win_left_offset,
                current.pps_conf_win_right_offset,
                current.pps_conf_win_top_offset,
                current.pps_conf_win_bottom_offset,
                current.pps_pic_width_in_luma_samples,
                current.pps_pic_height_in_luma_samples,
                sub_width_c,
                sub_height_c
            );
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        if current.pps_pic_width_in_luma_samples == sps.sps_pic_width_max_in_luma_samples
            && current.pps_pic_height_in_luma_samples == sps.sps_pic_height_max_in_luma_samples
        {
            infer!(current.pps_conf_win_left_offset, sps.sps_conf_win_left_offset);
            infer!(current.pps_conf_win_right_offset, sps.sps_conf_win_right_offset);
            infer!(current.pps_conf_win_top_offset, sps.sps_conf_win_top_offset);
            infer!(current.pps_conf_win_bottom_offset, sps.sps_conf_win_bottom_offset);
        } else {
            infer!(current.pps_conf_win_left_offset, 0);
            infer!(current.pps_conf_win_right_offset, 0);
            infer!(current.pps_conf_win_top_offset, 0);
            infer!(current.pps_conf_win_bottom_offset, 0);
        }
    }

    flag!(ctx, rw, "pps_scaling_window_explicit_signalling_flag", current.pps_scaling_window_explicit_signalling_flag);
    if sps.sps_ref_pic_resampling_enabled_flag == 0
        && current.pps_scaling_window_explicit_signalling_flag != 0
    {
        av_log_error!(
            "Invalid data: sps_ref_pic_resampling_enabled_flag is false, but pps_scaling_window_explicit_signalling_flag is true.\n"
        );
        return Err(AVERROR_INVALIDDATA);
    }
    if current.pps_scaling_window_explicit_signalling_flag != 0 {
        let w = i64::from(current.pps_pic_width_in_luma_samples);
        let h = i64::from(current.pps_pic_height_in_luma_samples);
        let sw = i64::from(sub_width_c);
        let sh = i64::from(sub_height_c);
        se!(ctx, rw, "pps_scaling_win_left_offset", current.pps_scaling_win_left_offset, -(w * 15 / sw), w / sw);
        se!(ctx, rw, "pps_scaling_win_right_offset", current.pps_scaling_win_right_offset, -(w * 15 / sw), w / sw);
        se!(ctx, rw, "pps_scaling_win_top_offset", current.pps_scaling_win_top_offset, -(h * 15 / sh), h / sh);
        se!(ctx, rw, "pps_scaling_win_bottom_offset", current.pps_scaling_win_bottom_offset, -(h * 15 / sh), h / sh);
        if u32::from(sub_width_c)
            * ((current.pps_scaling_win_left_offset as u32)
                .wrapping_add(current.pps_scaling_win_right_offset as u32))
            >= u32::from(current.pps_pic_width_in_luma_samples)
            || u32::from(sub_height_c)
                * ((current.pps_scaling_win_top_offset as u32)
                    .wrapping_add(current.pps_scaling_win_bottom_offset as u32))
                >= u32::from(current.pps_pic_height_in_luma_samples)
        {
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        infer!(current.pps_scaling_win_left_offset, current.pps_conf_win_left_offset);
        infer!(current.pps_scaling_win_right_offset, current.pps_conf_win_right_offset);
        infer!(current.pps_scaling_win_top_offset, current.pps_conf_win_top_offset);
        infer!(current.pps_scaling_win_bottom_offset, current.pps_conf_win_bottom_offset);
    }

    flag!(ctx, rw, "pps_output_flag_present_flag", current.pps_output_flag_present_flag);
    flag!(ctx, rw, "pps_no_pic_partition_flag", current.pps_no_pic_partition_flag);
    flag!(ctx, rw, "pps_subpic_id_mapping_present_flag", current.pps_subpic_id_mapping_present_flag);

    if current.pps_subpic_id_mapping_present_flag != 0 {
        if current.pps_no_pic_partition_flag == 0 {
            ue!(ctx, rw, "pps_num_subpics_minus1", current.pps_num_subpics_minus1, i64::from(sps.sps_num_subpics_minus1), i64::from(sps.sps_num_subpics_minus1));
        } else {
            infer!(current.pps_num_subpics_minus1, 0);
        }
        ue!(ctx, rw, "pps_subpic_id_len_minus1", current.pps_subpic_id_len_minus1, i64::from(sps.sps_subpic_id_len_minus1), i64::from(sps.sps_subpic_id_len_minus1));
        let mut i: i32 = 0;
        while i <= i32::from(current.pps_num_subpics_minus1) {
            ubs!(ctx, rw, i32::from(sps.sps_subpic_id_len_minus1) + 1, "pps_subpic_id", current.pps_subpic_id[i as usize]);
            i += 1;
        }
    }

    let mut i: i32 = 0;
    while i <= i32::from(sps.sps_num_subpics_minus1) {
        if sps.sps_subpic_id_mapping_explicitly_signalled_flag != 0 {
            current.sub_pic_id_val[i as usize] = if current.pps_subpic_id_mapping_present_flag != 0 {
                current.pps_subpic_id[i as usize]
            } else {
                sps.sps_subpic_id[i as usize] as u16
            };
        } else {
            current.sub_pic_id_val[i as usize] = i as u16;
        }
        i += 1;
    }

    pic_width_in_ctbs_y = av_ceil_rshift(
        u32::from(current.pps_pic_width_in_luma_samples),
        u32::from(sps.sps_log2_ctu_size_minus5) + 5,
    );
    pic_height_in_ctbs_y = av_ceil_rshift(
        u32::from(current.pps_pic_height_in_luma_samples),
        u32::from(sps.sps_log2_ctu_size_minus5) + 5,
    );
    if current.pps_no_pic_partition_flag == 0 {
        let mut exp_tile_width: u32 = 0;
        let mut exp_tile_height: u32 = 0;
        let mut unified_size: u32;
        let mut remaining_size: u32;

        u!(ctx, rw, 2, "pps_log2_ctu_size_minus5", current.pps_log2_ctu_size_minus5, i64::from(sps.sps_log2_ctu_size_minus5), i64::from(sps.sps_log2_ctu_size_minus5));
        ue!(ctx, rw, "pps_num_exp_tile_columns_minus1", current.pps_num_exp_tile_columns_minus1, 0, std::cmp::min(i64::from(pic_width_in_ctbs_y) - 1, VVC_MAX_TILE_COLUMNS as i64 - 1));
        ue!(ctx, rw, "pps_num_exp_tile_rows_minus1", current.pps_num_exp_tile_rows_minus1, 0, std::cmp::min(i64::from(pic_height_in_ctbs_y) - 1, VVC_MAX_TILE_ROWS as i64 - 1));

        let mut i: i32 = 0;
        while i <= i32::from(current.pps_num_exp_tile_columns_minus1) {
            ues!(ctx, rw, "pps_tile_column_width_minus1", current.pps_tile_column_width_minus1[i as usize], 0, (i64::from(pic_width_in_ctbs_y) - i64::from(exp_tile_width) - 1) as i64);
            exp_tile_width += u32::from(current.pps_tile_column_width_minus1[i as usize]) + 1;
            i += 1;
        }
        let mut i: i32 = 0;
        while i <= i32::from(current.pps_num_exp_tile_rows_minus1) {
            ues!(ctx, rw, "pps_tile_row_height_minus1", current.pps_tile_row_height_minus1[i as usize], 0, (i64::from(pic_height_in_ctbs_y) - i64::from(exp_tile_height) - 1) as i64);
            exp_tile_height += u32::from(current.pps_tile_row_height_minus1[i as usize]) + 1;
            i += 1;
        }

        remaining_size = pic_width_in_ctbs_y;
        let mut i: i32 = 0;
        while i <= i32::from(current.pps_num_exp_tile_columns_minus1) {
            if current.pps_tile_column_width_minus1[i as usize] >= remaining_size as u16 {
                av_log_error!("Tile column width({}) exceeds picture width\n", i);
                return Err(AVERROR_INVALIDDATA);
            }
            current.col_width_val[i as usize] =
                current.pps_tile_column_width_minus1[i as usize] + 1;
            remaining_size -= u32::from(current.pps_tile_column_width_minus1[i as usize]) + 1;
            i += 1;
        }
        unified_size = u32::from(current.pps_tile_column_width_minus1[(i - 1) as usize]) + 1;
        while remaining_size > 0 {
            if i == VVC_MAX_TILE_COLUMNS as i32 {
                av_log_error!(
                    "Exceeded maximum tile columns ({}) (remaining size: {})\n",
                    VVC_MAX_TILE_COLUMNS,
                    remaining_size
                );
                return Err(AVERROR_INVALIDDATA);
            }
            unified_size = std::cmp::min(remaining_size, unified_size);
            current.col_width_val[i as usize] = unified_size as u16;
            remaining_size -= unified_size;
            i += 1;
        }
        current.num_tile_columns = i as u16;

        remaining_size = pic_height_in_ctbs_y;
        let mut i: i32 = 0;
        while i <= i32::from(current.pps_num_exp_tile_rows_minus1) {
            if current.pps_tile_row_height_minus1[i as usize] >= remaining_size as u16 {
                av_log_error!("Tile row height({}) exceeds picture height\n", i);
                return Err(AVERROR_INVALIDDATA);
            }
            current.row_height_val[i as usize] =
                current.pps_tile_row_height_minus1[i as usize] + 1;
            remaining_size -= u32::from(current.pps_tile_row_height_minus1[i as usize]) + 1;
            i += 1;
        }
        unified_size = u32::from(current.pps_tile_row_height_minus1[(i - 1) as usize]) + 1;

        while remaining_size > 0 {
            if i == VVC_MAX_TILE_ROWS as i32 {
                av_log_error!(
                    "Exceeded maximum tile rows ({}) (remaining size: {})\n",
                    VVC_MAX_TILE_ROWS,
                    remaining_size
                );
                return Err(AVERROR_INVALIDDATA);
            }
            unified_size = std::cmp::min(remaining_size, unified_size);
            current.row_height_val[i as usize] = unified_size as u16;
            remaining_size -= unified_size;
            i += 1;
        }
        current.num_tile_rows = i as u16;

        current.num_tiles_in_pic = current.num_tile_columns * current.num_tile_rows;
        if current.num_tiles_in_pic > VVC_MAX_TILES_PER_AU as u16 {
            av_log_error!(
                "NumTilesInPic({}) > than VVC_MAX_TILES_PER_AU({})\n",
                current.num_tiles_in_pic,
                VVC_MAX_TILES_PER_AU
            );
            return Err(AVERROR_INVALIDDATA);
        }

        if current.num_tiles_in_pic > 1 {
            flag!(ctx, rw, "pps_loop_filter_across_tiles_enabled_flag", current.pps_loop_filter_across_tiles_enabled_flag);
            flag!(ctx, rw, "pps_rect_slice_flag", current.pps_rect_slice_flag);
        } else {
            infer!(current.pps_loop_filter_across_tiles_enabled_flag, 0);
            infer!(current.pps_rect_slice_flag, 1);
        }
        if current.pps_rect_slice_flag != 0 {
            flag!(ctx, rw, "pps_single_slice_per_subpic_flag", current.pps_single_slice_per_subpic_flag);
        } else {
            infer!(current.pps_single_slice_per_subpic_flag, 1);
        }
        if current.pps_rect_slice_flag != 0 && current.pps_single_slice_per_subpic_flag == 0 {
            let mut j: i32;
            let mut num_slices: i32 = 0;
            let mut tile_idx: u16 = 0;
            let mut tile_x: u16;
            let mut tile_y: u16;
            let mut ctu_x: u16;
            let mut ctu_y: u16;
            let mut slice_top_left_ctu_x = vec![0u16; VVC_MAX_SLICES];
            let mut slice_top_left_ctu_y = vec![0u16; VVC_MAX_SLICES];
            ue!(ctx, rw, "pps_num_slices_in_pic_minus1", current.pps_num_slices_in_pic_minus1, 0, (VVC_MAX_SLICES - 1) as i64);
            if current.pps_num_slices_in_pic_minus1 > 1 {
                flag!(ctx, rw, "pps_tile_idx_delta_present_flag", current.pps_tile_idx_delta_present_flag);
            } else {
                infer!(current.pps_tile_idx_delta_present_flag, 0);
            }
            let mut i: i32 = 0;
            while i < i32::from(current.pps_num_slices_in_pic_minus1) {
                current.slice_top_left_tile_idx[i as usize] = tile_idx;
                tile_x = tile_idx % current.num_tile_columns;
                tile_y = tile_idx / current.num_tile_columns;
                if tile_y >= current.num_tile_rows {
                    return Err(AVERROR_INVALIDDATA);
                }
                if tile_x != current.num_tile_columns - 1 {
                    ues!(ctx, rw, "pps_slice_width_in_tiles_minus1", current.pps_slice_width_in_tiles_minus1[i as usize], 0, (i64::from(current.num_tile_columns) - 1 - i64::from(tile_x)) as i64);
                } else {
                    infer!(current.pps_slice_width_in_tiles_minus1[i as usize], 0);
                }
                if tile_y != current.num_tile_rows - 1
                    && (current.pps_tile_idx_delta_present_flag != 0 || tile_x == 0)
                {
                    ues!(ctx, rw, "pps_slice_height_in_tiles_minus1", current.pps_slice_height_in_tiles_minus1[i as usize], 0, (i64::from(current.num_tile_rows) - 1 - i64::from(tile_y)) as i64);
                } else {
                    if tile_y == current.num_tile_rows - 1 {
                        infer!(current.pps_slice_height_in_tiles_minus1[i as usize], 0);
                    } else {
                        infer!(current.pps_slice_height_in_tiles_minus1[i as usize], current.pps_slice_height_in_tiles_minus1[(i - 1) as usize]);
                    }
                }

                ctu_x = 0;
                ctu_y = 0;
                j = 0;
                while j < i32::from(tile_x) {
                    ctu_x = ctu_x.wrapping_add(current.col_width_val[j as usize]);
                    j += 1;
                }
                j = 0;
                while j < i32::from(tile_y) {
                    ctu_y = ctu_y.wrapping_add(current.row_height_val[j as usize]);
                    j += 1;
                }
                if current.pps_slice_width_in_tiles_minus1[i as usize] == 0
                    && current.pps_slice_height_in_tiles_minus1[i as usize] == 0
                    && current.row_height_val[tile_y as usize] > 1
                {
                    let mut remaining_height_in_ctbs_y: i32;
                    remaining_height_in_ctbs_y = i32::from(current.row_height_val[tile_y as usize]);
                    ues!(ctx, rw, "pps_num_exp_slices_in_tile", current.pps_num_exp_slices_in_tile[i as usize], 0, (i64::from(current.row_height_val[tile_y as usize]) - 1) as i64);
                    if current.pps_num_exp_slices_in_tile[i as usize] == 0 {
                        current.num_slices_in_tile[i as usize] = 1;
                        current.slice_height_in_ctus[i as usize] =
                            current.row_height_val[tile_y as usize];
                        slice_top_left_ctu_x[i as usize] = ctu_x;
                        slice_top_left_ctu_y[i as usize] = ctu_y;
                    } else {
                        let mut slice_height_in_ctus: u16;
                        let num_uniform_slices: i32;

                        if i + i32::from(current.pps_num_exp_slices_in_tile[i as usize])
                            > i32::from(current.pps_num_slices_in_pic_minus1) + 1
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }

                        j = 0;
                        while j < i32::from(current.pps_num_exp_slices_in_tile[i as usize]) {
                            ues!(ctx, rw, "pps_exp_slice_height_in_ctus_minus1", current.pps_exp_slice_height_in_ctus_minus1[(i + j) as usize], 0, (remaining_height_in_ctbs_y - (i32::from(current.pps_num_exp_slices_in_tile[i as usize]) - j)) as i64);
                            slice_height_in_ctus =
                                current.pps_exp_slice_height_in_ctus_minus1[(i + j) as usize] + 1;

                            current.slice_height_in_ctus[(i + j) as usize] = slice_height_in_ctus;
                            slice_top_left_ctu_x[(i + j) as usize] = ctu_x;
                            slice_top_left_ctu_y[(i + j) as usize] = ctu_y;
                            ctu_y = ctu_y.wrapping_add(slice_height_in_ctus);

                            remaining_height_in_ctbs_y -= i32::from(slice_height_in_ctus);
                            j += 1;
                        }
                        let uniform_slice_height: i32 = 1
                            + if j == 0 {
                                i32::from(current.row_height_val[tile_y as usize]) - 1
                            } else {
                                i32::from(
                                    current.pps_exp_slice_height_in_ctus_minus1
                                        [(i + j - 1) as usize],
                                )
                            };

                        num_uniform_slices = (remaining_height_in_ctbs_y
                            + uniform_slice_height
                            - 1)
                            / uniform_slice_height;
                        if i + i32::from(current.pps_num_exp_slices_in_tile[i as usize])
                            + num_uniform_slices
                            > i32::from(current.pps_num_slices_in_pic_minus1) + 1
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }

                        while remaining_height_in_ctbs_y > uniform_slice_height {
                            current.slice_height_in_ctus[(i + j) as usize] =
                                uniform_slice_height as u16;
                            slice_top_left_ctu_x[(i + j) as usize] = ctu_x;
                            slice_top_left_ctu_y[(i + j) as usize] = ctu_y;
                            ctu_y = ctu_y.wrapping_add(uniform_slice_height as u16);

                            remaining_height_in_ctbs_y -= uniform_slice_height;
                            j += 1;
                        }
                        if remaining_height_in_ctbs_y > 0 {
                            current.slice_height_in_ctus[(i + j) as usize] =
                                remaining_height_in_ctbs_y as u16;
                            slice_top_left_ctu_x[(i + j) as usize] = ctu_x;
                            slice_top_left_ctu_y[(i + j) as usize] = ctu_y;
                            j += 1;
                        }
                        current.num_slices_in_tile[i as usize] = j as u16;
                    }
                    for k in 0..i32::from(current.num_slices_in_tile[i as usize]) {
                        current.slice_top_left_tile_idx[(i + k) as usize] = tile_idx;
                    }
                    i += i32::from(current.num_slices_in_tile[i as usize]) - 1;
                } else {
                    let mut height: u16 = 0;
                    infer!(current.pps_num_exp_slices_in_tile[i as usize], 0);
                    if current.pps_slice_width_in_tiles_minus1[i as usize] == 0
                        && current.pps_slice_height_in_tiles_minus1[i as usize] == 0
                    {
                        current.num_slices_in_tile[i as usize] = 1;
                    }

                    j = 0;
                    while j <= i32::from(current.pps_slice_height_in_tiles_minus1[i as usize]) {
                        height = height.wrapping_add(
                            current.row_height_val[(i32::from(tile_y) + j) as usize],
                        );
                        j += 1;
                    }
                    current.slice_height_in_ctus[i as usize] = height;

                    slice_top_left_ctu_x[i as usize] = ctu_x;
                    slice_top_left_ctu_y[i as usize] = ctu_y;
                }
                if i < i32::from(current.pps_num_slices_in_pic_minus1) {
                    if current.pps_tile_idx_delta_present_flag != 0 {
                        // Two conditions must be met:
                        // 1. −NumTilesInPic + 1 <= pps_tile_idx_delta_val[i] <= NumTilesInPic − 1
                        // 2. 0 <= tile_idx + pps_tile_idx_delta_val[i] <= NumTilesInPic − 1
                        // Combining these conditions yields: -tile_idx <= pps_tile_idx_delta_val[i] <= NumTilesInPic - 1 - tile_idx
                        ses!(ctx, rw, "pps_tile_idx_delta_val", current.pps_tile_idx_delta_val[i as usize], -(i64::from(tile_idx)), i64::from(current.num_tiles_in_pic) - 1 - i64::from(tile_idx));
                        if current.pps_tile_idx_delta_val[i as usize] == 0 {
                            av_log_error!("pps_tile_idx_delta_val[i] shall not be equal to 0.\n");
                        }
                        tile_idx = tile_idx
                            .wrapping_add(current.pps_tile_idx_delta_val[i as usize] as u16);
                    } else {
                        infer!(current.pps_tile_idx_delta_val[i as usize], 0);
                        tile_idx = tile_idx.wrapping_add(
                            current.pps_slice_width_in_tiles_minus1[i as usize] + 1,
                        );
                        if tile_idx % current.num_tile_columns == 0 {
                            tile_idx = tile_idx.wrapping_add(
                                current.pps_slice_height_in_tiles_minus1[i as usize]
                                    * current.num_tile_columns,
                            );
                        }
                    }
                }
                i += 1;
            }
            if i == i32::from(current.pps_num_slices_in_pic_minus1) {
                let mut height: u16 = 0;

                current.slice_top_left_tile_idx[i as usize] = tile_idx;
                current.num_slices_in_tile[i as usize] = 1;
                tile_x = tile_idx % current.num_tile_columns;
                tile_y = tile_idx / current.num_tile_columns;
                if tile_y >= current.num_tile_rows {
                    return Err(AVERROR_INVALIDDATA);
                }

                ctu_x = 0;
                ctu_y = 0;
                j = 0;
                while j < i32::from(tile_x) {
                    ctu_x = ctu_x.wrapping_add(current.col_width_val[j as usize]);
                    j += 1;
                }
                j = 0;
                while j < i32::from(tile_y) {
                    ctu_y = ctu_y.wrapping_add(current.row_height_val[j as usize]);
                    j += 1;
                }
                slice_top_left_ctu_x[i as usize] = ctu_x;
                slice_top_left_ctu_y[i as usize] = ctu_y;

                current.pps_slice_width_in_tiles_minus1[i as usize] =
                    current.num_tile_columns - tile_x - 1;
                current.pps_slice_height_in_tiles_minus1[i as usize] =
                    current.num_tile_rows - tile_y - 1;

                j = 0;
                while j <= i32::from(current.pps_slice_height_in_tiles_minus1[i as usize]) {
                    height = height
                        .wrapping_add(current.row_height_val[(i32::from(tile_y) + j) as usize]);
                    j += 1;
                }
                current.slice_height_in_ctus[i as usize] = height;

                infer!(current.pps_num_exp_slices_in_tile[i as usize], 0);
            }
            // now, we got all slice information, let's resolve NumSlicesInSubpic
            let mut i: i32 = 0;
            while i <= i32::from(sps.sps_num_subpics_minus1) {
                current.num_slices_in_subpic[i as usize] = 0;
                let mut j: i32 = 0;
                while j <= i32::from(current.pps_num_slices_in_pic_minus1) {
                    let pos_x: u16 = slice_top_left_ctu_x[j as usize];
                    let pos_y: u16 = slice_top_left_ctu_y[j as usize];
                    if pos_x >= sps.sps_subpic_ctu_top_left_x[i as usize]
                        && pos_x
                            < sps.sps_subpic_ctu_top_left_x[i as usize]
                                .wrapping_add(sps.sps_subpic_width_minus1[i as usize])
                                .wrapping_add(1)
                        && pos_y >= sps.sps_subpic_ctu_top_left_y[i as usize]
                        && pos_y
                            < sps.sps_subpic_ctu_top_left_y[i as usize]
                                .wrapping_add(sps.sps_subpic_height_minus1[i as usize])
                                .wrapping_add(1)
                    {
                        current.num_slices_in_subpic[i as usize] += 1;
                    }
                    j += 1;
                }
                if current.num_slices_in_subpic[i as usize] == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                num_slices += i32::from(current.num_slices_in_subpic[i as usize]);
                i += 1;
            }
            if i32::from(current.pps_num_slices_in_pic_minus1) + 1 != num_slices {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            if current.pps_no_pic_partition_flag != 0 {
                infer!(current.pps_num_slices_in_pic_minus1, 0);
            } else if current.pps_single_slice_per_subpic_flag != 0 {
                let mut i: i32 = 0;
                while i <= i32::from(sps.sps_num_subpics_minus1) {
                    current.num_slices_in_subpic[i as usize] = 1;
                    i += 1;
                }
                infer!(current.pps_num_slices_in_pic_minus1, sps.sps_num_subpics_minus1);
            }
            // else?
        }
        if current.pps_rect_slice_flag == 0
            || current.pps_single_slice_per_subpic_flag != 0
            || current.pps_num_slices_in_pic_minus1 > 0
        {
            flag!(ctx, rw, "pps_loop_filter_across_slices_enabled_flag", current.pps_loop_filter_across_slices_enabled_flag);
        } else {
            infer!(current.pps_loop_filter_across_slices_enabled_flag, 0);
        }
    } else {
        infer!(current.pps_num_exp_tile_columns_minus1, 0);
        infer!(current.pps_tile_column_width_minus1[0], pic_width_in_ctbs_y as u16 - 1);
        infer!(current.pps_num_exp_tile_rows_minus1, 0);
        infer!(current.pps_tile_row_height_minus1[0], pic_height_in_ctbs_y as u16 - 1);
        current.col_width_val[0] = pic_width_in_ctbs_y as u16;
        current.row_height_val[0] = pic_height_in_ctbs_y as u16;
        current.num_tile_columns = 1;
        current.num_tile_rows = 1;
        current.num_tiles_in_pic = 1;
    }

    flag!(ctx, rw, "pps_cabac_init_present_flag", current.pps_cabac_init_present_flag);
    let mut i: i32 = 0;
    while i < 2 {
        ues!(ctx, rw, "pps_num_ref_idx_default_active_minus1", current.pps_num_ref_idx_default_active_minus1[i as usize], 0, 14);
        i += 1;
    }
    flag!(ctx, rw, "pps_rpl1_idx_present_flag", current.pps_rpl1_idx_present_flag);
    flag!(ctx, rw, "pps_weighted_pred_flag", current.pps_weighted_pred_flag);
    flag!(ctx, rw, "pps_weighted_bipred_flag", current.pps_weighted_bipred_flag);
    flag!(ctx, rw, "pps_ref_wraparound_enabled_flag", current.pps_ref_wraparound_enabled_flag);
    if current.pps_ref_wraparound_enabled_flag != 0 {
        ue!(ctx, rw, "pps_pic_width_minus_wraparound_offset", current.pps_pic_width_minus_wraparound_offset, 0, (i64::from(current.pps_pic_width_in_luma_samples) / i64::from(min_cb_size_y)) - (i64::from(ctb_size_y) / i64::from(min_cb_size_y)) - 2);
    }

    qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
    se!(ctx, rw, "pps_init_qp_minus26", current.pps_init_qp_minus26, (-(26 + i32::from(qp_bd_offset))) as i64, 37);
    flag!(ctx, rw, "pps_cu_qp_delta_enabled_flag", current.pps_cu_qp_delta_enabled_flag);
    flag!(ctx, rw, "pps_chroma_tool_offsets_present_flag", current.pps_chroma_tool_offsets_present_flag);
    if current.pps_chroma_tool_offsets_present_flag != 0 {
        se!(ctx, rw, "pps_cb_qp_offset", current.pps_cb_qp_offset, -12, 12);
        se!(ctx, rw, "pps_cr_qp_offset", current.pps_cr_qp_offset, -12, 12);
        flag!(ctx, rw, "pps_joint_cbcr_qp_offset_present_flag", current.pps_joint_cbcr_qp_offset_present_flag);
        if current.pps_joint_cbcr_qp_offset_present_flag != 0 {
            se!(ctx, rw, "pps_joint_cbcr_qp_offset_value", current.pps_joint_cbcr_qp_offset_value, -12, 12);
        } else {
            infer!(current.pps_joint_cbcr_qp_offset_value, 0);
        }
        flag!(ctx, rw, "pps_slice_chroma_qp_offsets_present_flag", current.pps_slice_chroma_qp_offsets_present_flag);
        flag!(ctx, rw, "pps_cu_chroma_qp_offset_list_enabled_flag", current.pps_cu_chroma_qp_offset_list_enabled_flag);
        if current.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            ue!(ctx, rw, "pps_chroma_qp_offset_list_len_minus1", current.pps_chroma_qp_offset_list_len_minus1, 0, 5);
            let mut i: i32 = 0;
            while i <= i32::from(current.pps_chroma_qp_offset_list_len_minus1) {
                ses!(ctx, rw, "pps_cb_qp_offset_list", current.pps_cb_qp_offset_list[i as usize], -12, 12);
                ses!(ctx, rw, "pps_cr_qp_offset_list", current.pps_cr_qp_offset_list[i as usize], -12, 12);
                if current.pps_joint_cbcr_qp_offset_present_flag != 0 {
                    ses!(ctx, rw, "pps_joint_cbcr_qp_offset_list", current.pps_joint_cbcr_qp_offset_list[i as usize], -12, 12);
                } else {
                    infer!(current.pps_joint_cbcr_qp_offset_list[i as usize], 0);
                }
                i += 1;
            }
        }
    } else {
        infer!(current.pps_cb_qp_offset, 0);
        infer!(current.pps_cr_qp_offset, 0);
        infer!(current.pps_joint_cbcr_qp_offset_present_flag, 0);
        infer!(current.pps_joint_cbcr_qp_offset_value, 0);
        infer!(current.pps_slice_chroma_qp_offsets_present_flag, 0);
        infer!(current.pps_cu_chroma_qp_offset_list_enabled_flag, 0);
    }
    flag!(ctx, rw, "pps_deblocking_filter_control_present_flag", current.pps_deblocking_filter_control_present_flag);
    if current.pps_deblocking_filter_control_present_flag != 0 {
        flag!(ctx, rw, "pps_deblocking_filter_override_enabled_flag", current.pps_deblocking_filter_override_enabled_flag);
        flag!(ctx, rw, "pps_deblocking_filter_disabled_flag", current.pps_deblocking_filter_disabled_flag);
        if current.pps_no_pic_partition_flag == 0 && current.pps_deblocking_filter_override_enabled_flag != 0 {
            flag!(ctx, rw, "pps_dbf_info_in_ph_flag", current.pps_dbf_info_in_ph_flag);
        } else {
            infer!(current.pps_dbf_info_in_ph_flag, 0);
        }
        if current.pps_deblocking_filter_disabled_flag == 0 {
            se!(ctx, rw, "pps_luma_beta_offset_div2", current.pps_luma_beta_offset_div2, -12, 12);
            se!(ctx, rw, "pps_luma_tc_offset_div2", current.pps_luma_tc_offset_div2, -12, 12);
            if current.pps_chroma_tool_offsets_present_flag != 0 {
                se!(ctx, rw, "pps_cb_beta_offset_div2", current.pps_cb_beta_offset_div2, -12, 12);
                se!(ctx, rw, "pps_cb_tc_offset_div2", current.pps_cb_tc_offset_div2, -12, 12);
                se!(ctx, rw, "pps_cr_beta_offset_div2", current.pps_cr_beta_offset_div2, -12, 12);
                se!(ctx, rw, "pps_cr_tc_offset_div2", current.pps_cr_tc_offset_div2, -12, 12);
            } else {
                infer!(current.pps_cb_beta_offset_div2, current.pps_luma_beta_offset_div2);
                infer!(current.pps_cb_tc_offset_div2, current.pps_luma_tc_offset_div2);
                infer!(current.pps_cr_beta_offset_div2, current.pps_luma_beta_offset_div2);
                infer!(current.pps_cr_tc_offset_div2, current.pps_luma_tc_offset_div2);
            }
        } else {
            infer!(current.pps_luma_beta_offset_div2, 0);
            infer!(current.pps_luma_tc_offset_div2, 0);
            infer!(current.pps_cb_beta_offset_div2, 0);
            infer!(current.pps_cb_tc_offset_div2, 0);
            infer!(current.pps_cr_beta_offset_div2, 0);
            infer!(current.pps_cr_tc_offset_div2, 0);
        }
    } else {
        infer!(current.pps_deblocking_filter_override_enabled_flag, 0);
        infer!(current.pps_deblocking_filter_disabled_flag, 0);
        infer!(current.pps_dbf_info_in_ph_flag, 0);
        infer!(current.pps_luma_beta_offset_div2, 0);
        infer!(current.pps_luma_tc_offset_div2, 0);
        infer!(current.pps_cb_beta_offset_div2, 0);
        infer!(current.pps_cb_tc_offset_div2, 0);
        infer!(current.pps_cr_beta_offset_div2, 0);
        infer!(current.pps_cr_tc_offset_div2, 0);
    }

    if current.pps_no_pic_partition_flag == 0 {
        flag!(ctx, rw, "pps_rpl_info_in_ph_flag", current.pps_rpl_info_in_ph_flag);
        flag!(ctx, rw, "pps_sao_info_in_ph_flag", current.pps_sao_info_in_ph_flag);
        flag!(ctx, rw, "pps_alf_info_in_ph_flag", current.pps_alf_info_in_ph_flag);
        if (current.pps_weighted_pred_flag != 0 || current.pps_weighted_bipred_flag != 0)
            && current.pps_rpl_info_in_ph_flag != 0
        {
            flag!(ctx, rw, "pps_wp_info_in_ph_flag", current.pps_wp_info_in_ph_flag);
        }
        flag!(ctx, rw, "pps_qp_delta_info_in_ph_flag", current.pps_qp_delta_info_in_ph_flag);
    }
    flag!(ctx, rw, "pps_picture_header_extension_present_flag", current.pps_picture_header_extension_present_flag);
    flag!(ctx, rw, "pps_slice_header_extension_present_flag", current.pps_slice_header_extension_present_flag);

    flag!(ctx, rw, "pps_extension_flag", current.pps_extension_flag);
    if current.pps_extension_flag != 0 {
        cbs_h266_extension_data(ctx, rw, &mut current.extension_data)?;
    }

    cbs_h266_rbsp_trailing_bits(ctx, rw)?;

    if ctx.priv_data.ph.is_some()
        && ctx.priv_data.ph.as_ref().unwrap().ph_pic_parameter_set_id
            == current.pps_pic_parameter_set_id
    {
        // av_refstruct_unref(&h266->ph_ref); h266->ph = NULL;
        ctx.priv_data.ph = None;
    }
    Ok(())
}

/// `FUNC(aud)`.
fn cbs_h266_read_aud(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawAUD,
) -> Result<(), i32> {
    header!(ctx, "Access Unit Delimiter");

    cbs_h266_nal_unit_header(ctx, rw, &mut current.nal_unit_header, VVC_AUD_NUT as i32)?;

    flag!(ctx, rw, "aud_irap_or_gdr_flag", current.aud_irap_or_gdr_flag);
    u!(ctx, rw, 3, "aud_pic_type", current.aud_pic_type, 0, 2);

    cbs_h266_rbsp_trailing_bits(ctx, rw)?;
    Ok(())
}

/// `FUNC(pred_weight_table)`.
fn cbs_h266_pred_weight_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    sps: &H266RawSPS,
    pps: &H266RawPPS,
    ref_lists: &H266RefPicLists,
    num_ref_idx_active: &[u8],
    current: &mut H266RawPredWeightTable,
) -> Result<(), i32> {
    ue!(ctx, rw, "luma_log2_weight_denom", current.luma_log2_weight_denom, 0, 7);
    if sps.sps_chroma_format_idc != 0 {
        se!(ctx, rw, "delta_chroma_log2_weight_denom", current.delta_chroma_log2_weight_denom, -(i32::from(current.luma_log2_weight_denom)), 7 - i32::from(current.luma_log2_weight_denom));
    } else {
        infer!(current.delta_chroma_log2_weight_denom, 0);
    }
    if pps.pps_wp_info_in_ph_flag != 0 {
        ue!(ctx, rw, "num_l0_weights", current.num_l0_weights, 0, std::cmp::min(15, i32::from(ref_lists.rpl_ref_list[0].num_ref_entries)) as i64);
        infer!(current.num_weights_l0, current.num_l0_weights);
    } else {
        infer!(current.num_weights_l0, num_ref_idx_active[0]);
    }
    let mut i: i32 = 0;
    while i < i32::from(current.num_weights_l0) {
        flags!(ctx, rw, "luma_weight_l0_flag", current.luma_weight_l0_flag[i as usize]);
        i += 1;
    }
    if sps.sps_chroma_format_idc != 0 {
        let mut i: i32 = 0;
        while i < i32::from(current.num_weights_l0) {
            flags!(ctx, rw, "chroma_weight_l0_flag", current.chroma_weight_l0_flag[i as usize]);
            i += 1;
        }
    }
    let mut i: i32 = 0;
    while i < i32::from(current.num_weights_l0) {
        if current.luma_weight_l0_flag[i as usize] != 0 {
            ses!(ctx, rw, "delta_luma_weight_l0", current.delta_luma_weight_l0[i as usize], -128, 127);
            ses!(ctx, rw, "luma_offset_l0", current.luma_offset_l0[i as usize], -128, 127);
        } else {
            infer!(current.delta_luma_weight_l0[i as usize], 0);
            infer!(current.luma_offset_l0[i as usize], 0);
        }
        if current.chroma_weight_l0_flag[i as usize] != 0 {
            let mut j: i32 = 0;
            while j < 2 {
                ses!(ctx, rw, "delta_chroma_weight_l0", current.delta_chroma_weight_l0[i as usize][j as usize], -128, 127);
                ses!(ctx, rw, "delta_chroma_offset_l0", current.delta_chroma_offset_l0[i as usize][j as usize], -4 * 128, 4 * 127);
                j += 1;
            }
        }
        i += 1;
    }

    if pps.pps_weighted_bipred_flag != 0 && ref_lists.rpl_ref_list[1].num_ref_entries > 0 {
        if pps.pps_wp_info_in_ph_flag != 0 {
            ue!(ctx, rw, "num_l1_weights", current.num_l1_weights, 0, std::cmp::min(15, i32::from(ref_lists.rpl_ref_list[1].num_ref_entries)) as i64);
            infer!(current.num_weights_l1, current.num_l1_weights);
        } else {
            infer!(current.num_weights_l1, num_ref_idx_active[1]);
        }
    } else {
        infer!(current.num_weights_l1, 0);
    }

    let mut i: i32 = 0;
    while i < i32::from(current.num_weights_l1) {
        flags!(ctx, rw, "luma_weight_l1_flag", current.luma_weight_l1_flag[i as usize]);
        i += 1;
    }
    if sps.sps_chroma_format_idc != 0 {
        let mut i: i32 = 0;
        while i < i32::from(current.num_weights_l1) {
            flags!(ctx, rw, "chroma_weight_l1_flag", current.chroma_weight_l1_flag[i as usize]);
            i += 1;
        }
    }
    let mut i: i32 = 0;
    while i < i32::from(current.num_weights_l1) {
        if current.luma_weight_l1_flag[i as usize] != 0 {
            ses!(ctx, rw, "delta_luma_weight_l1", current.delta_luma_weight_l1[i as usize], -128, 127);
            ses!(ctx, rw, "luma_offset_l1", current.luma_offset_l1[i as usize], -128, 127);
        } else {
            infer!(current.delta_luma_weight_l1[i as usize], 0);
            infer!(current.luma_offset_l1[i as usize], 0);
        }
        if current.chroma_weight_l1_flag[i as usize] != 0 {
            let mut j: i32 = 0;
            while j < 2 {
                ses!(ctx, rw, "delta_chroma_weight_l1", current.delta_chroma_weight_l1[i as usize][j as usize], -128, 127);
                ses!(ctx, rw, "delta_chroma_offset_l1", current.delta_chroma_offset_l1[i as usize][j as usize], -4 * 128, 4 * 127);
                j += 1;
            }
        }
        i += 1;
    }
    Ok(())
}

/// `FUNC(picture_header)`.
fn cbs_h266_picture_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawPictureHeader,
) -> Result<(), i32> {
    let sps: Arc<H266RawSPS>;
    let pps: Arc<H266RawPPS>;
    let vps: Arc<H266RawVPS>;
    let mut ctb_log2_size_y: u32;
    let min_cb_log2_size_y: u32;
    let mut min_qt_log2_size_intra_y: u32 = 0;
    let mut min_qt_log2_size_inter_y: u32 = 0;
    let qp_bd_offset: u8;

    flag!(ctx, rw, "ph_gdr_or_irap_pic_flag", current.ph_gdr_or_irap_pic_flag);
    flag!(ctx, rw, "ph_non_ref_pic_flag", current.ph_non_ref_pic_flag);
    if current.ph_gdr_or_irap_pic_flag != 0 {
        flag!(ctx, rw, "ph_gdr_pic_flag", current.ph_gdr_pic_flag);
    } else {
        infer!(current.ph_gdr_pic_flag, 0);
    }
    flag!(ctx, rw, "ph_inter_slice_allowed_flag", current.ph_inter_slice_allowed_flag);
    if current.ph_inter_slice_allowed_flag != 0 {
        flag!(ctx, rw, "ph_intra_slice_allowed_flag", current.ph_intra_slice_allowed_flag);
    } else {
        infer!(current.ph_intra_slice_allowed_flag, 1);
    }
    ue!(ctx, rw, "ph_pic_parameter_set_id", current.ph_pic_parameter_set_id, 0, (VVC_MAX_PPS_COUNT - 1) as i64);
    pps = ctx.priv_data.pps[current.ph_pic_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!("PPS id {} not available.\n", current.ph_pic_parameter_set_id);
            AVERROR_INVALIDDATA
        })?;
    sps = ctx.priv_data.sps[pps.pps_seq_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!("SPS id {} not available.\n", pps.pps_seq_parameter_set_id);
            AVERROR_INVALIDDATA
        })?;
    vps = ctx.priv_data.vps[sps.sps_video_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!("VPS id {} not available.\n", sps.sps_video_parameter_set_id);
            AVERROR_INVALIDDATA
        })?;
    let _ = vps;

    ub!(ctx, rw, i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4, "ph_pic_order_cnt_lsb", current.ph_pic_order_cnt_lsb);
    if current.ph_gdr_pic_flag != 0 {
        // H.266 7.4.3.8: ph_recovery_poc_cnt shall be in [0, MaxPicOrderCntLsb - 1].
        // The range check is deferred to decode_recovery_poc().
        ue!(ctx, rw, "ph_recovery_poc_cnt", current.ph_recovery_poc_cnt, 0, u32::MAX as i64 - 1);
    }

    let mut i: i32 = 0;
    while i < i32::from(sps.sps_num_extra_ph_bytes) * 8 {
        if sps.sps_extra_ph_bit_present_flag[i as usize] != 0 {
            flags!(ctx, rw, "ph_extra_bit", current.ph_extra_bit[i as usize]);
        }
        i += 1;
    }
    if sps.sps_poc_msb_cycle_flag != 0 {
        flag!(ctx, rw, "ph_poc_msb_cycle_present_flag", current.ph_poc_msb_cycle_present_flag);
        if current.ph_poc_msb_cycle_present_flag != 0 {
            ub!(ctx, rw, i32::from(sps.sps_poc_msb_cycle_len_minus1) + 1, "ph_poc_msb_cycle_val", current.ph_poc_msb_cycle_val);
        }
    }
    if sps.sps_alf_enabled_flag != 0 && pps.pps_alf_info_in_ph_flag != 0 {
        flag!(ctx, rw, "ph_alf_enabled_flag", current.ph_alf_enabled_flag);
        if current.ph_alf_enabled_flag != 0 {
            ub!(ctx, rw, 3, "ph_num_alf_aps_ids_luma", current.ph_num_alf_aps_ids_luma);
            let mut i: i32 = 0;
            while i < i32::from(current.ph_num_alf_aps_ids_luma) {
                ubs!(ctx, rw, 3, "ph_alf_aps_id_luma", current.ph_alf_aps_id_luma[i as usize]);
                i += 1;
            }

            if sps.sps_chroma_format_idc != 0 {
                flag!(ctx, rw, "ph_alf_cb_enabled_flag", current.ph_alf_cb_enabled_flag);
                flag!(ctx, rw, "ph_alf_cr_enabled_flag", current.ph_alf_cr_enabled_flag);
            } else {
                infer!(current.ph_alf_cb_enabled_flag, 0);
                infer!(current.ph_alf_cr_enabled_flag, 0);
            }

            if current.ph_alf_cb_enabled_flag != 0 || current.ph_alf_cr_enabled_flag != 0 {
                ub!(ctx, rw, 3, "ph_alf_aps_id_chroma", current.ph_alf_aps_id_chroma);
            }

            if sps.sps_ccalf_enabled_flag != 0 {
                flag!(ctx, rw, "ph_alf_cc_cb_enabled_flag", current.ph_alf_cc_cb_enabled_flag);
                if current.ph_alf_cc_cb_enabled_flag != 0 {
                    ub!(ctx, rw, 3, "ph_alf_cc_cb_aps_id", current.ph_alf_cc_cb_aps_id);
                }
                flag!(ctx, rw, "ph_alf_cc_cr_enabled_flag", current.ph_alf_cc_cr_enabled_flag);
                if current.ph_alf_cc_cr_enabled_flag != 0 {
                    ub!(ctx, rw, 3, "ph_alf_cc_cr_aps_id", current.ph_alf_cc_cr_aps_id);
                }
            }
        }
    } else {
        infer!(current.ph_alf_enabled_flag, 0);
    }
    if sps.sps_lmcs_enabled_flag != 0 {
        flag!(ctx, rw, "ph_lmcs_enabled_flag", current.ph_lmcs_enabled_flag);
        if current.ph_lmcs_enabled_flag != 0 {
            ub!(ctx, rw, 2, "ph_lmcs_aps_id", current.ph_lmcs_aps_id);
            if sps.sps_chroma_format_idc != 0 {
                flag!(ctx, rw, "ph_chroma_residual_scale_flag", current.ph_chroma_residual_scale_flag);
            } else {
                infer!(current.ph_chroma_residual_scale_flag, 0);
            }
        }
    } else {
        infer!(current.ph_lmcs_enabled_flag, 0);
        infer!(current.ph_chroma_residual_scale_flag, 0);
    }

    if sps.sps_explicit_scaling_list_enabled_flag != 0 {
        flag!(ctx, rw, "ph_explicit_scaling_list_enabled_flag", current.ph_explicit_scaling_list_enabled_flag);
        if current.ph_explicit_scaling_list_enabled_flag != 0 {
            // todo: check the ph_scaling_list_aps_id range, when aps ready
            ub!(ctx, rw, 3, "ph_scaling_list_aps_id", current.ph_scaling_list_aps_id);
        }
    } else {
        infer!(current.ph_explicit_scaling_list_enabled_flag, 0);
    }
    if sps.sps_virtual_boundaries_enabled_flag != 0 && sps.sps_virtual_boundaries_present_flag == 0 {
        flag!(ctx, rw, "ph_virtual_boundaries_present_flag", current.ph_virtual_boundaries_present_flag);
        if current.ph_virtual_boundaries_present_flag != 0 {
            ue!(ctx, rw, "ph_num_ver_virtual_boundaries", current.ph_num_ver_virtual_boundaries, 0, if pps.pps_pic_width_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
            let mut i: i32 = 0;
            while i < i32::from(current.ph_num_ver_virtual_boundaries) {
                ues!(ctx, rw, "ph_virtual_boundary_pos_x_minus1", current.ph_virtual_boundary_pos_x_minus1[i as usize], 0, ((i64::from(pps.pps_pic_width_in_luma_samples) + 7) / 8 - 2) as i64);
                i += 1;
            }
            ue!(ctx, rw, "ph_num_hor_virtual_boundaries", current.ph_num_hor_virtual_boundaries, 0, if pps.pps_pic_height_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
            let mut i: i32 = 0;
            while i < i32::from(current.ph_num_hor_virtual_boundaries) {
                ues!(ctx, rw, "ph_virtual_boundary_pos_y_minus1", current.ph_virtual_boundary_pos_y_minus1[i as usize], 0, ((i64::from(pps.pps_pic_height_in_luma_samples) + 7) / 8 - 2) as i64);
                i += 1;
            }
        } else {
            infer!(current.ph_num_ver_virtual_boundaries, 0);
            infer!(current.ph_num_hor_virtual_boundaries, 0);
        }
    }
    if pps.pps_output_flag_present_flag != 0 && current.ph_non_ref_pic_flag == 0 {
        flag!(ctx, rw, "ph_pic_output_flag", current.ph_pic_output_flag);
    } else {
        infer!(current.ph_pic_output_flag, 1);
    }
    if pps.pps_rpl_info_in_ph_flag != 0 {
        cbs_h266_ref_pic_lists(ctx, rw, &sps, &pps, &mut current.ph_ref_pic_lists)?;
    }
    if sps.sps_partition_constraints_override_enabled_flag != 0 {
        flag!(ctx, rw, "ph_partition_constraints_override_flag", current.ph_partition_constraints_override_flag);
    } else {
        infer!(current.ph_partition_constraints_override_flag, 0);
    }

    ctb_log2_size_y = u32::from(sps.sps_log2_ctu_size_minus5) + 5;
    min_cb_log2_size_y = u32::from(sps.sps_log2_min_luma_coding_block_size_minus2) + 2;
    if current.ph_intra_slice_allowed_flag != 0 {
        if current.ph_partition_constraints_override_flag != 0 {
            ue!(ctx, rw, "ph_log2_diff_min_qt_min_cb_intra_slice_luma", current.ph_log2_diff_min_qt_min_cb_intra_slice_luma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_cb_log2_size_y as i32) as i64);
            ue!(ctx, rw, "ph_max_mtt_hierarchy_depth_intra_slice_luma", current.ph_max_mtt_hierarchy_depth_intra_slice_luma, 0, (2 * (ctb_log2_size_y as i32 - min_cb_log2_size_y as i32)) as i64);
            if current.ph_max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                min_qt_log2_size_intra_y =
                    u32::from(current.ph_log2_diff_min_qt_min_cb_intra_slice_luma) + min_cb_log2_size_y;
                ue!(ctx, rw, "ph_log2_diff_max_bt_min_qt_intra_slice_luma", current.ph_log2_diff_max_bt_min_qt_intra_slice_luma, 0, (if sps.sps_qtbtt_dual_tree_intra_flag != 0 { std::cmp::min(6, ctb_log2_size_y as i32) } else { ctb_log2_size_y as i32 } - min_qt_log2_size_intra_y as i32) as i64);
                ue!(ctx, rw, "ph_log2_diff_max_tt_min_qt_intra_slice_luma", current.ph_log2_diff_max_tt_min_qt_intra_slice_luma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_intra_y as i32) as i64);
            } else {
                infer!(current.ph_log2_diff_max_bt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_luma);
                infer!(current.ph_log2_diff_max_tt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_luma);
            }
            if sps.sps_qtbtt_dual_tree_intra_flag != 0 {
                ue!(ctx, rw, "ph_log2_diff_min_qt_min_cb_intra_slice_chroma", current.ph_log2_diff_min_qt_min_cb_intra_slice_chroma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_cb_log2_size_y as i32) as i64);
                ue!(ctx, rw, "ph_max_mtt_hierarchy_depth_intra_slice_chroma", current.ph_max_mtt_hierarchy_depth_intra_slice_chroma, 0, (2 * (ctb_log2_size_y as i32 - min_cb_log2_size_y as i32)) as i64);
                if current.ph_max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
                    let min_qt_log2_size_intra_c = u32::from(
                        current.ph_log2_diff_min_qt_min_cb_intra_slice_chroma,
                    ) + min_cb_log2_size_y;
                    ue!(ctx, rw, "ph_log2_diff_max_bt_min_qt_intra_slice_chroma", current.ph_log2_diff_max_bt_min_qt_intra_slice_chroma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_intra_c as i32) as i64);
                    ue!(ctx, rw, "ph_log2_diff_max_tt_min_qt_intra_slice_chroma", current.ph_log2_diff_max_tt_min_qt_intra_slice_chroma, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_intra_c as i32) as i64);
                } else {
                    infer!(current.ph_log2_diff_max_bt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_chroma);
                    infer!(current.ph_log2_diff_max_tt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_chroma);
                }
            }
        } else {
            infer!(current.ph_log2_diff_min_qt_min_cb_intra_slice_luma, sps.sps_log2_diff_min_qt_min_cb_intra_slice_luma);
            infer!(current.ph_max_mtt_hierarchy_depth_intra_slice_luma, sps.sps_max_mtt_hierarchy_depth_intra_slice_luma);
            infer!(current.ph_log2_diff_max_bt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_luma);
            infer!(current.ph_log2_diff_max_tt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_luma);
            infer!(current.ph_log2_diff_min_qt_min_cb_intra_slice_chroma, sps.sps_log2_diff_min_qt_min_cb_intra_slice_chroma);
            infer!(current.ph_max_mtt_hierarchy_depth_intra_slice_chroma, sps.sps_max_mtt_hierarchy_depth_intra_slice_chroma);
            infer!(current.ph_log2_diff_max_bt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_chroma);
            infer!(current.ph_log2_diff_max_tt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_chroma);
        }

        min_qt_log2_size_intra_y =
            u32::from(current.ph_log2_diff_min_qt_min_cb_intra_slice_luma) + min_cb_log2_size_y;
        if pps.pps_cu_qp_delta_enabled_flag != 0 {
            ue!(ctx, rw, "ph_cu_qp_delta_subdiv_intra_slice", current.ph_cu_qp_delta_subdiv_intra_slice, 0, (2 * (ctb_log2_size_y as i32 - min_qt_log2_size_intra_y as i32 + i32::from(current.ph_max_mtt_hierarchy_depth_intra_slice_luma))) as i64);
        } else {
            infer!(current.ph_cu_qp_delta_subdiv_intra_slice, 0);
        }

        if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            ue!(ctx, rw, "ph_cu_chroma_qp_offset_subdiv_intra_slice", current.ph_cu_chroma_qp_offset_subdiv_intra_slice, 0, (2 * (ctb_log2_size_y as i32 - min_qt_log2_size_intra_y as i32 + i32::from(current.ph_max_mtt_hierarchy_depth_intra_slice_luma))) as i64);
        } else {
            infer!(current.ph_cu_chroma_qp_offset_subdiv_intra_slice, 0);
        }
    }
    if current.ph_inter_slice_allowed_flag != 0 {
        if current.ph_partition_constraints_override_flag != 0 {
            ue!(ctx, rw, "ph_log2_diff_min_qt_min_cb_inter_slice", current.ph_log2_diff_min_qt_min_cb_inter_slice, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_cb_log2_size_y as i32) as i64);
            min_qt_log2_size_inter_y =
                u32::from(current.ph_log2_diff_min_qt_min_cb_inter_slice) + min_cb_log2_size_y;
            ue!(ctx, rw, "ph_max_mtt_hierarchy_depth_inter_slice", current.ph_max_mtt_hierarchy_depth_inter_slice, 0, (2 * (ctb_log2_size_y as i32 - min_cb_log2_size_y as i32)) as i64);
            if current.ph_max_mtt_hierarchy_depth_inter_slice != 0 {
                ue!(ctx, rw, "ph_log2_diff_max_bt_min_qt_inter_slice", current.ph_log2_diff_max_bt_min_qt_inter_slice, 0, (ctb_log2_size_y as i32 - min_qt_log2_size_inter_y as i32) as i64);
                ue!(ctx, rw, "ph_log2_diff_max_tt_min_qt_inter_slice", current.ph_log2_diff_max_tt_min_qt_inter_slice, 0, (std::cmp::min(6, ctb_log2_size_y as i32) - min_qt_log2_size_inter_y as i32) as i64);
            }
        } else {
            infer!(current.ph_log2_diff_min_qt_min_cb_inter_slice, sps.sps_log2_diff_min_qt_min_cb_inter_slice);
            min_qt_log2_size_inter_y =
                u32::from(current.ph_log2_diff_min_qt_min_cb_inter_slice) + min_cb_log2_size_y;
            infer!(current.ph_max_mtt_hierarchy_depth_inter_slice, sps.sps_max_mtt_hierarchy_depth_inter_slice);
            infer!(current.ph_log2_diff_max_bt_min_qt_inter_slice, sps.sps_log2_diff_max_bt_min_qt_inter_slice);
            infer!(current.ph_log2_diff_max_tt_min_qt_inter_slice, sps.sps_log2_diff_max_tt_min_qt_inter_slice);
        }

        if pps.pps_cu_qp_delta_enabled_flag != 0 {
            ue!(ctx, rw, "ph_cu_qp_delta_subdiv_inter_slice", current.ph_cu_qp_delta_subdiv_inter_slice, 0, (2 * (ctb_log2_size_y as i32 - min_qt_log2_size_inter_y as i32 + i32::from(current.ph_max_mtt_hierarchy_depth_inter_slice))) as i64);
        } else {
            infer!(current.ph_cu_qp_delta_subdiv_inter_slice, 0);
        }

        if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            ue!(ctx, rw, "ph_cu_chroma_qp_offset_subdiv_inter_slice", current.ph_cu_chroma_qp_offset_subdiv_inter_slice, 0, (2 * (ctb_log2_size_y as i32 - min_qt_log2_size_inter_y as i32 + i32::from(current.ph_max_mtt_hierarchy_depth_inter_slice))) as i64);
        } else {
            infer!(current.ph_cu_chroma_qp_offset_subdiv_inter_slice, 0);
        }
        if sps.sps_temporal_mvp_enabled_flag != 0 {
            flag!(ctx, rw, "ph_temporal_mvp_enabled_flag", current.ph_temporal_mvp_enabled_flag);
            if current.ph_temporal_mvp_enabled_flag != 0 && pps.pps_rpl_info_in_ph_flag != 0 {
                if current.ph_ref_pic_lists.rpl_ref_list[1].num_ref_entries > 0 {
                    flag!(ctx, rw, "ph_collocated_from_l0_flag", current.ph_collocated_from_l0_flag);
                } else {
                    infer!(current.ph_collocated_from_l0_flag, 1);
                }
                if (current.ph_collocated_from_l0_flag != 0
                    && current.ph_ref_pic_lists.rpl_ref_list[0].num_ref_entries > 1)
                    || (current.ph_collocated_from_l0_flag == 0
                        && current.ph_ref_pic_lists.rpl_ref_list[1].num_ref_entries > 1)
                {
                    let idx = if current.ph_collocated_from_l0_flag != 0 {
                        0
                    } else {
                        1
                    };
                    ue!(ctx, rw, "ph_collocated_ref_idx", current.ph_collocated_ref_idx, 0, (i32::from(current.ph_ref_pic_lists.rpl_ref_list[idx].num_ref_entries) - 1) as i64);
                } else {
                    infer!(current.ph_collocated_ref_idx, 0);
                }
            }
        }
        if sps.sps_mmvd_fullpel_only_enabled_flag != 0 {
            flag!(ctx, rw, "ph_mmvd_fullpel_only_flag", current.ph_mmvd_fullpel_only_flag);
        } else {
            infer!(current.ph_mmvd_fullpel_only_flag, 0);
        }
        if pps.pps_rpl_info_in_ph_flag == 0
            || current.ph_ref_pic_lists.rpl_ref_list[1].num_ref_entries > 0
        {
            flag!(ctx, rw, "ph_mvd_l1_zero_flag", current.ph_mvd_l1_zero_flag);
            if sps.sps_bdof_control_present_in_ph_flag != 0 {
                flag!(ctx, rw, "ph_bdof_disabled_flag", current.ph_bdof_disabled_flag);
            } else {
                if sps.sps_bdof_control_present_in_ph_flag == 0 {
                    infer!(current.ph_bdof_disabled_flag, 1 - sps.sps_bdof_enabled_flag);
                } else {
                    infer!(current.ph_bdof_disabled_flag, 1);
                }
            }
            if sps.sps_dmvr_control_present_in_ph_flag != 0 {
                flag!(ctx, rw, "ph_dmvr_disabled_flag", current.ph_dmvr_disabled_flag);
            } else {
                if sps.sps_dmvr_control_present_in_ph_flag == 0 {
                    infer!(current.ph_dmvr_disabled_flag, 1 - sps.sps_dmvr_enabled_flag);
                } else {
                    infer!(current.ph_dmvr_disabled_flag, 1);
                }
            }
        } else {
            infer!(current.ph_mvd_l1_zero_flag, 1);
        }
        if sps.sps_prof_control_present_in_ph_flag != 0 {
            flag!(ctx, rw, "ph_prof_disabled_flag", current.ph_prof_disabled_flag);
        } else {
            infer!(current.ph_prof_disabled_flag, if sps.sps_affine_prof_enabled_flag == 0 { 1 } else { 0 });
        }
        if (pps.pps_weighted_pred_flag != 0 || pps.pps_weighted_bipred_flag != 0)
            && pps.pps_wp_info_in_ph_flag != 0
        {
            // if pps->pps_wp_info_in_ph_fla == 1
            // pred_weight_table will not use num_ref_idx_active
            let num_ref_idx_active = [0u8; 2];
            cbs_h266_pred_weight_table(
                ctx,
                rw,
                &sps,
                &pps,
                &current.ph_ref_pic_lists,
                &num_ref_idx_active,
                &mut current.ph_pred_weight_table,
            )?;
        }
    }

    qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
    if pps.pps_qp_delta_info_in_ph_flag != 0 {
        se!(ctx, rw, "ph_qp_delta", current.ph_qp_delta, (-(i32::from(qp_bd_offset)) - (26 + i32::from(pps.pps_init_qp_minus26))) as i64, 63 - (26 + i32::from(pps.pps_init_qp_minus26)));
    }

    if sps.sps_joint_cbcr_enabled_flag != 0 {
        flag!(ctx, rw, "ph_joint_cbcr_sign_flag", current.ph_joint_cbcr_sign_flag);
    } else {
        infer!(current.ph_joint_cbcr_sign_flag, 0);
    }
    if sps.sps_sao_enabled_flag != 0 && pps.pps_sao_info_in_ph_flag != 0 {
        flag!(ctx, rw, "ph_sao_luma_enabled_flag", current.ph_sao_luma_enabled_flag);
        if sps.sps_chroma_format_idc != 0 {
            flag!(ctx, rw, "ph_sao_chroma_enabled_flag", current.ph_sao_chroma_enabled_flag);
        } else {
            infer!(current.ph_sao_chroma_enabled_flag, 0);
        }
    } else {
        infer!(current.ph_sao_luma_enabled_flag, 0);
        infer!(current.ph_sao_chroma_enabled_flag, 0);
    }

    if pps.pps_dbf_info_in_ph_flag != 0 {
        flag!(ctx, rw, "ph_deblocking_params_present_flag", current.ph_deblocking_params_present_flag);
    } else {
        infer!(current.ph_deblocking_params_present_flag, 0);
    }

    if current.ph_deblocking_params_present_flag != 0 {
        if pps.pps_deblocking_filter_disabled_flag == 0 {
            flag!(ctx, rw, "ph_deblocking_filter_disabled_flag", current.ph_deblocking_filter_disabled_flag);
            if current.ph_deblocking_filter_disabled_flag == 0 {
                se!(ctx, rw, "ph_luma_beta_offset_div2", current.ph_luma_beta_offset_div2, -12, 12);
                se!(ctx, rw, "ph_luma_tc_offset_div2", current.ph_luma_tc_offset_div2, -12, 12);
                if pps.pps_chroma_tool_offsets_present_flag != 0 {
                    se!(ctx, rw, "ph_cb_beta_offset_div2", current.ph_cb_beta_offset_div2, -12, 12);
                    se!(ctx, rw, "ph_cb_tc_offset_div2", current.ph_cb_tc_offset_div2, -12, 12);
                    se!(ctx, rw, "ph_cr_beta_offset_div2", current.ph_cr_beta_offset_div2, -12, 12);
                    se!(ctx, rw, "ph_cr_tc_offset_div2", current.ph_cr_tc_offset_div2, -12, 12);
                } else {
                    infer!(current.ph_cb_beta_offset_div2, current.ph_luma_beta_offset_div2);
                    infer!(current.ph_cb_tc_offset_div2, current.ph_luma_tc_offset_div2);
                    infer!(current.ph_cr_beta_offset_div2, current.ph_luma_beta_offset_div2);
                    infer!(current.ph_cr_tc_offset_div2, current.ph_luma_tc_offset_div2);
                }
            }
        } else {
            infer!(current.ph_deblocking_filter_disabled_flag, 0);
        }
    } else {
        infer!(current.ph_deblocking_filter_disabled_flag, pps.pps_deblocking_filter_disabled_flag);
        if current.ph_deblocking_filter_disabled_flag == 0 {
            infer!(current.ph_luma_beta_offset_div2, pps.pps_luma_beta_offset_div2);
            infer!(current.ph_luma_tc_offset_div2, pps.pps_luma_tc_offset_div2);
            infer!(current.ph_cb_beta_offset_div2, pps.pps_cb_beta_offset_div2);
            infer!(current.ph_cb_tc_offset_div2, pps.pps_cb_tc_offset_div2);
            infer!(current.ph_cr_beta_offset_div2, pps.pps_cr_beta_offset_div2);
            infer!(current.ph_cr_tc_offset_div2, pps.pps_cr_tc_offset_div2);
        }
    }

    if pps.pps_picture_header_extension_present_flag != 0 {
        ue!(ctx, rw, "ph_extension_length", current.ph_extension_length, 0, 256);
        let mut i: i32 = 0;
        while i < i32::from(current.ph_extension_length) {
            us!(ctx, rw, 8, "ph_extension_data_byte", current.ph_extension_data_byte[i as usize], 0x00, 0xff);
            i += 1;
        }
    }

    Ok(())
}

/// `FUNC(ph)`.
fn cbs_h266_read_ph(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawPH,
) -> Result<(), i32> {
    header!(ctx, "Picture Header");

    cbs_h266_nal_unit_header(ctx, rw, &mut current.nal_unit_header, VVC_PH_NUT as i32)?;
    cbs_h266_picture_header(ctx, rw, &mut current.ph_picture_header)?;
    cbs_h266_rbsp_trailing_bits(ctx, rw)?;
    Ok(())
}

/// `FUNC(slice_header)`.
fn cbs_h266_read_slice_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSliceHeader,
) -> Result<(), i32> {
    let sps: Arc<H266RawSPS>;
    let pps: Arc<H266RawPPS>;
    let ph: Arc<H266RawPictureHeader>;
    let ref_pic_lists: H266RefPicLists;
    let nal_unit_type: u32;
    let qp_bd_offset: u8;
    let num_slices_in_subpic: u16;

    header!(ctx, "Slice Header");

    cbs_h266_nal_unit_header(ctx, rw, &mut current.nal_unit_header, -1)?;

    flag!(ctx, rw, "sh_picture_header_in_slice_header_flag", current.sh_picture_header_in_slice_header_flag);
    if current.sh_picture_header_in_slice_header_flag != 0 {
        // 7.4.8 if sh_picture_header_in_slice_header_flag is true, we do not have a PH NAL unit
        cbs_h266_picture_header(ctx, rw, &mut current.sh_picture_header)?;
        ph = Arc::new(current.sh_picture_header.clone());
    } else {
        ph = ctx
            .priv_data
            .ph
            .clone()
            .ok_or_else(|| {
                av_log_error!("Picture header not available.\n");
                AVERROR_INVALIDDATA
            })?;
    }

    pps = ctx.priv_data.pps[ph.ph_pic_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!("PPS id {} not available.\n", ph.ph_pic_parameter_set_id);
            AVERROR_INVALIDDATA
        })?;
    sps = ctx.priv_data.sps[pps.pps_seq_parameter_set_id as usize]
        .clone()
        .ok_or_else(|| {
            av_log_error!("SPS id {} not available.\n", pps.pps_seq_parameter_set_id);
            AVERROR_INVALIDDATA
        })?;

    if sps.sps_subpic_info_present_flag != 0 {
        ub!(ctx, rw, i32::from(sps.sps_subpic_id_len_minus1) + 1, "sh_subpic_id", current.sh_subpic_id);
        let mut i: i32 = 0;
        let mut found = false;
        while i <= i32::from(sps.sps_num_subpics_minus1) {
            if pps.sub_pic_id_val[i as usize] == current.sh_subpic_id {
                current.curr_subpic_idx = i as u16;
                found = true;
                break;
            }
            i += 1;
        }
        if !found {
            av_log_error!("invalid CurrSubpicIdx {}\n", i);
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        current.curr_subpic_idx = 0;
    }

    num_slices_in_subpic = pps.num_slices_in_subpic[current.curr_subpic_idx as usize];

    if (pps.pps_rect_slice_flag != 0 && num_slices_in_subpic > 1)
        || (pps.pps_rect_slice_flag == 0 && pps.num_tiles_in_pic > 1)
    {
        let bits: u32;
        let max: u32;
        if pps.pps_rect_slice_flag == 0 {
            bits = av_ceil_log2(u32::from(pps.num_tiles_in_pic)) as u32;
            max = u32::from(pps.num_tiles_in_pic) - 1;
        } else {
            bits = av_ceil_log2(u32::from(num_slices_in_subpic)) as u32;
            max = u32::from(num_slices_in_subpic) - 1;
        }
        u!(ctx, rw, bits as i32, "sh_slice_address", current.sh_slice_address, 0, max as i64);
    } else {
        infer!(current.sh_slice_address, 0);
    }

    let mut i: i32 = 0;
    while i < i32::from(sps.sps_num_extra_sh_bytes) * 8 {
        if sps.sps_extra_sh_bit_present_flag[i as usize] != 0 {
            flags!(ctx, rw, "sh_extra_bit", current.sh_extra_bit[i as usize]);
        }
        i += 1;
    }

    if pps.pps_rect_slice_flag == 0
        && i32::from(pps.num_tiles_in_pic) - i32::from(current.sh_slice_address) > 1
    {
        ue!(ctx, rw, "sh_num_tiles_in_slice_minus1", current.sh_num_tiles_in_slice_minus1, 0, (i32::from(pps.num_tiles_in_pic) - 1 - i32::from(current.sh_slice_address)) as i64);
    } else {
        infer!(current.sh_num_tiles_in_slice_minus1, 0);
    }

    if ph.ph_inter_slice_allowed_flag != 0 {
        ue!(ctx, rw, "sh_slice_type", current.sh_slice_type, 0, 2);
    } else {
        infer!(current.sh_slice_type, 2);
    }

    nal_unit_type = u32::from(current.nal_unit_header.nal_unit_type);
    if nal_unit_type == VVC_IDR_W_RADL
        || nal_unit_type == VVC_IDR_N_LP
        || nal_unit_type == VVC_CRA_NUT
        || nal_unit_type == VVC_GDR_NUT
    {
        flag!(ctx, rw, "sh_no_output_of_prior_pics_flag", current.sh_no_output_of_prior_pics_flag);
    }

    if sps.sps_alf_enabled_flag != 0 {
        if pps.pps_alf_info_in_ph_flag == 0 {
            flag!(ctx, rw, "sh_alf_enabled_flag", current.sh_alf_enabled_flag);
            if current.sh_alf_enabled_flag != 0 {
                ub!(ctx, rw, 3, "sh_num_alf_aps_ids_luma", current.sh_num_alf_aps_ids_luma);
                let mut i: i32 = 0;
                while i < i32::from(current.sh_num_alf_aps_ids_luma) {
                    ubs!(ctx, rw, 3, "sh_alf_aps_id_luma", current.sh_alf_aps_id_luma[i as usize]);
                    i += 1;
                }

                if sps.sps_chroma_format_idc != 0 {
                    flag!(ctx, rw, "sh_alf_cb_enabled_flag", current.sh_alf_cb_enabled_flag);
                    flag!(ctx, rw, "sh_alf_cr_enabled_flag", current.sh_alf_cr_enabled_flag);
                }
                if current.sh_alf_cb_enabled_flag != 0 || current.sh_alf_cr_enabled_flag != 0 {
                    ub!(ctx, rw, 3, "sh_alf_aps_id_chroma", current.sh_alf_aps_id_chroma);
                }

                if sps.sps_ccalf_enabled_flag != 0 {
                    flag!(ctx, rw, "sh_alf_cc_cb_enabled_flag", current.sh_alf_cc_cb_enabled_flag);
                    if current.sh_alf_cc_cb_enabled_flag != 0 {
                        ub!(ctx, rw, 3, "sh_alf_cc_cb_aps_id", current.sh_alf_cc_cb_aps_id);
                    }

                    flag!(ctx, rw, "sh_alf_cc_cr_enabled_flag", current.sh_alf_cc_cr_enabled_flag);
                    if current.sh_alf_cc_cr_enabled_flag != 0 {
                        ub!(ctx, rw, 3, "sh_alf_cc_cr_aps_id", current.sh_alf_cc_cr_aps_id);
                    }
                }
            }
        } else {
            infer!(current.sh_alf_enabled_flag, ph.ph_alf_enabled_flag);
            if current.sh_alf_enabled_flag != 0 {
                infer!(current.sh_num_alf_aps_ids_luma, ph.ph_num_alf_aps_ids_luma);
                let mut i: i32 = 0;
                while i < i32::from(current.sh_num_alf_aps_ids_luma) {
                    infer!(current.sh_alf_aps_id_luma[i as usize], ph.ph_alf_aps_id_luma[i as usize]);
                    i += 1;
                }

                infer!(current.sh_alf_cb_enabled_flag, ph.ph_alf_cb_enabled_flag);
                infer!(current.sh_alf_cr_enabled_flag, ph.ph_alf_cr_enabled_flag);
                if current.sh_alf_cb_enabled_flag != 0 || current.sh_alf_cr_enabled_flag != 0 {
                    infer!(current.sh_alf_aps_id_chroma, ph.ph_alf_aps_id_chroma);
                }

                if sps.sps_ccalf_enabled_flag != 0 {
                    infer!(current.sh_alf_cc_cb_enabled_flag, ph.ph_alf_cc_cb_enabled_flag);
                    if current.sh_alf_cc_cb_enabled_flag != 0 {
                        infer!(current.sh_alf_cc_cb_aps_id, ph.ph_alf_cc_cb_aps_id);
                    }

                    infer!(current.sh_alf_cc_cr_enabled_flag, ph.ph_alf_cc_cr_enabled_flag);
                    if current.sh_alf_cc_cr_enabled_flag != 0 {
                        infer!(current.sh_alf_cc_cr_aps_id, ph.ph_alf_cc_cr_aps_id);
                    }
                }
            }
        }
    }

    if current.sh_picture_header_in_slice_header_flag != 0 {
        infer!(current.sh_lmcs_used_flag, ph.ph_lmcs_enabled_flag);
        infer!(current.sh_explicit_scaling_list_used_flag, ph.ph_explicit_scaling_list_enabled_flag);
    } else {
        if ph.ph_lmcs_enabled_flag != 0 {
            flag!(ctx, rw, "sh_lmcs_used_flag", current.sh_lmcs_used_flag);
        } else {
            infer!(current.sh_lmcs_used_flag, 0);
        }

        if ph.ph_explicit_scaling_list_enabled_flag != 0 {
            flag!(ctx, rw, "sh_explicit_scaling_list_used_flag", current.sh_explicit_scaling_list_used_flag);
        } else {
            infer!(current.sh_explicit_scaling_list_used_flag, 0);
        }
    }

    if pps.pps_rpl_info_in_ph_flag == 0
        && ((nal_unit_type != VVC_IDR_W_RADL && nal_unit_type != VVC_IDR_N_LP)
            || sps.sps_idr_rpl_present_flag != 0)
    {
        cbs_h266_ref_pic_lists(ctx, rw, &sps, &pps, &mut current.sh_ref_pic_lists)?;
        ref_pic_lists = current.sh_ref_pic_lists.clone();
    } else {
        ref_pic_lists = ph.ph_ref_pic_lists.clone();
    }
    if (current.sh_slice_type != VVC_SLICE_TYPE_I as u8
        && ref_pic_lists.rpl_ref_list[0].num_ref_entries > 1)
        || (current.sh_slice_type == VVC_SLICE_TYPE_B as u8
            && ref_pic_lists.rpl_ref_list[1].num_ref_entries > 1)
    {
        flag!(ctx, rw, "sh_num_ref_idx_active_override_flag", current.sh_num_ref_idx_active_override_flag);
        if current.sh_num_ref_idx_active_override_flag != 0 {
            let mut i: i32 = 0;
            while i < if current.sh_slice_type == VVC_SLICE_TYPE_B as u8 { 2 } else { 1 } {
                if ref_pic_lists.rpl_ref_list[i as usize].num_ref_entries > 1 {
                    ues!(ctx, rw, "sh_num_ref_idx_active_minus1", current.sh_num_ref_idx_active_minus1[i as usize], 0, 14);
                } else {
                    infer!(current.sh_num_ref_idx_active_minus1[i as usize], 0);
                }
                i += 1;
            }
        }
    } else {
        infer!(current.sh_num_ref_idx_active_override_flag, 1);
    }

    let mut i: i32 = 0;
    while i < 2 {
        if current.sh_slice_type == VVC_SLICE_TYPE_B as u8
            || (current.sh_slice_type == VVC_SLICE_TYPE_P as u8 && i == 0)
        {
            if current.sh_num_ref_idx_active_override_flag != 0 {
                current.num_ref_idx_active[i as usize] =
                    current.sh_num_ref_idx_active_minus1[i as usize] + 1;
            } else {
                current.num_ref_idx_active[i as usize] = std::cmp::min(
                    ref_pic_lists.rpl_ref_list[i as usize].num_ref_entries,
                    pps.pps_num_ref_idx_default_active_minus1[i as usize] + 1,
                );
            }

            if current.num_ref_idx_active[i as usize] == 0 {
                av_log_error!(
                    "Inter slice but no reference pictures available for RPL{}.\n",
                    i
                );
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            current.num_ref_idx_active[i as usize] = 0;
        }
        i += 1;
    }

    if current.sh_slice_type != VVC_SLICE_TYPE_I as u8 {
        if pps.pps_cabac_init_present_flag != 0 {
            flag!(ctx, rw, "sh_cabac_init_flag", current.sh_cabac_init_flag);
        } else {
            infer!(current.sh_cabac_init_flag, 0);
        }
        if ph.ph_temporal_mvp_enabled_flag != 0 {
            if pps.pps_rpl_info_in_ph_flag == 0 {
                if current.sh_slice_type == VVC_SLICE_TYPE_B as u8 {
                    flag!(ctx, rw, "sh_collocated_from_l0_flag", current.sh_collocated_from_l0_flag);
                } else {
                    infer!(current.sh_collocated_from_l0_flag, 1);
                }
                if (current.sh_collocated_from_l0_flag != 0
                    && current.num_ref_idx_active[0] > 1)
                    || (current.sh_collocated_from_l0_flag == 0
                        && current.num_ref_idx_active[1] > 1)
                {
                    let idx = if current.sh_collocated_from_l0_flag != 0 {
                        0
                    } else {
                        1
                    };
                    ue!(ctx, rw, "sh_collocated_ref_idx", current.sh_collocated_ref_idx, 0, (i32::from(current.num_ref_idx_active[idx as usize]) - 1) as i64);
                } else {
                    infer!(current.sh_collocated_ref_idx, 0);
                }
            } else {
                if current.sh_slice_type == VVC_SLICE_TYPE_B as u8 {
                    infer!(current.sh_collocated_from_l0_flag, ph.ph_collocated_from_l0_flag);
                } else {
                    infer!(current.sh_collocated_from_l0_flag, 1);
                }
                infer!(current.sh_collocated_ref_idx, ph.ph_collocated_ref_idx);
            }
        }
        if pps.pps_wp_info_in_ph_flag == 0
            && ((pps.pps_weighted_pred_flag != 0 && current.sh_slice_type == VVC_SLICE_TYPE_P as u8)
                || (pps.pps_weighted_bipred_flag != 0
                    && current.sh_slice_type == VVC_SLICE_TYPE_B as u8))
        {
            cbs_h266_pred_weight_table(
                ctx,
                rw,
                &sps,
                &pps,
                &ref_pic_lists,
                &current.num_ref_idx_active,
                &mut current.sh_pred_weight_table,
            )?;
        }
    }
    qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
    if pps.pps_qp_delta_info_in_ph_flag == 0 {
        se!(ctx, rw, "sh_qp_delta", current.sh_qp_delta, (-(i32::from(qp_bd_offset)) - (26 + i32::from(pps.pps_init_qp_minus26))) as i64, 63 - (26 + i32::from(pps.pps_init_qp_minus26)));
    }
    if pps.pps_slice_chroma_qp_offsets_present_flag != 0 {
        let mut off: i8;

        se!(ctx, rw, "sh_cb_qp_offset", current.sh_cb_qp_offset, -12, 12);
        off = pps.pps_cb_qp_offset.wrapping_add(current.sh_cb_qp_offset);
        if off < -12 || off > 12 {
            av_log_error!(
                "pps_cb_qp_offset + sh_cb_qp_offset ({}) not in range [-12, 12].\n",
                off
            );
            return Err(AVERROR_INVALIDDATA);
        }

        se!(ctx, rw, "sh_cr_qp_offset", current.sh_cr_qp_offset, -12, 12);
        off = pps.pps_cr_qp_offset.wrapping_add(current.sh_cr_qp_offset);
        if off < -12 || off > 12 {
            av_log_error!(
                "pps_cr_qp_offset + sh_cr_qp_offset ({}) not in range [-12, 12].\n",
                off
            );
            return Err(AVERROR_INVALIDDATA);
        }

        if sps.sps_joint_cbcr_enabled_flag != 0 {
            se!(ctx, rw, "sh_joint_cbcr_qp_offset", current.sh_joint_cbcr_qp_offset, -12, 12);
            off = pps
                .pps_joint_cbcr_qp_offset_value
                .wrapping_add(current.sh_joint_cbcr_qp_offset);
            if off < -12 || off > 12 {
                av_log_error!(
                    "pps_joint_cbcr_qp_offset_value + sh_joint_cbcr_qp_offset ({})not in range [-12, 12]. \n",
                    off
                );
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            infer!(current.sh_joint_cbcr_qp_offset, 0);
        }
    } else {
        infer!(current.sh_cb_qp_offset, 0);
        infer!(current.sh_cr_qp_offset, 0);
        infer!(current.sh_joint_cbcr_qp_offset, 0);
    }
    if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
        flag!(ctx, rw, "sh_cu_chroma_qp_offset_enabled_flag", current.sh_cu_chroma_qp_offset_enabled_flag);
    } else {
        infer!(current.sh_cu_chroma_qp_offset_enabled_flag, 0);
    }
    if sps.sps_sao_enabled_flag != 0 && pps.pps_sao_info_in_ph_flag == 0 {
        flag!(ctx, rw, "sh_sao_luma_used_flag", current.sh_sao_luma_used_flag);
        if sps.sps_chroma_format_idc != 0 {
            flag!(ctx, rw, "sh_sao_chroma_used_flag", current.sh_sao_chroma_used_flag);
        } else {
            infer!(current.sh_sao_chroma_used_flag, ph.ph_sao_chroma_enabled_flag);
        }
    } else {
        infer!(current.sh_sao_luma_used_flag, ph.ph_sao_luma_enabled_flag);
        infer!(current.sh_sao_chroma_used_flag, ph.ph_sao_chroma_enabled_flag);
    }

    if pps.pps_deblocking_filter_override_enabled_flag != 0 && pps.pps_dbf_info_in_ph_flag == 0 {
        flag!(ctx, rw, "sh_deblocking_params_present_flag", current.sh_deblocking_params_present_flag);
    } else {
        infer!(current.sh_deblocking_params_present_flag, 0);
    }
    if current.sh_deblocking_params_present_flag != 0 {
        if pps.pps_deblocking_filter_disabled_flag == 0 {
            flag!(ctx, rw, "sh_deblocking_filter_disabled_flag", current.sh_deblocking_filter_disabled_flag);
        } else {
            infer!(current.sh_deblocking_filter_disabled_flag, 0);
        }
        if current.sh_deblocking_filter_disabled_flag == 0 {
            se!(ctx, rw, "sh_luma_beta_offset_div2", current.sh_luma_beta_offset_div2, -12, 12);
            se!(ctx, rw, "sh_luma_tc_offset_div2", current.sh_luma_tc_offset_div2, -12, 12);
            if pps.pps_chroma_tool_offsets_present_flag != 0 {
                se!(ctx, rw, "sh_cb_beta_offset_div2", current.sh_cb_beta_offset_div2, -12, 12);
                se!(ctx, rw, "sh_cb_tc_offset_div2", current.sh_cb_tc_offset_div2, -12, 12);
                se!(ctx, rw, "sh_cr_beta_offset_div2", current.sh_cr_beta_offset_div2, -12, 12);
                se!(ctx, rw, "sh_cr_tc_offset_div2", current.sh_cr_tc_offset_div2, -12, 12);
            } else {
                infer!(current.sh_cb_beta_offset_div2, current.sh_luma_beta_offset_div2);
                infer!(current.sh_cb_tc_offset_div2, current.sh_luma_tc_offset_div2);
                infer!(current.sh_cr_beta_offset_div2, current.sh_luma_beta_offset_div2);
                infer!(current.sh_cr_tc_offset_div2, current.sh_luma_tc_offset_div2);
            }
        }
    } else {
        infer!(current.sh_deblocking_filter_disabled_flag, ph.ph_deblocking_filter_disabled_flag);
        if current.sh_deblocking_filter_disabled_flag == 0 {
            infer!(current.sh_luma_beta_offset_div2, ph.ph_luma_beta_offset_div2);
            infer!(current.sh_luma_tc_offset_div2, ph.ph_luma_tc_offset_div2);
            infer!(current.sh_cb_beta_offset_div2, ph.ph_cb_beta_offset_div2);
            infer!(current.sh_cb_tc_offset_div2, ph.ph_cb_tc_offset_div2);
            infer!(current.sh_cr_beta_offset_div2, ph.ph_cr_beta_offset_div2);
            infer!(current.sh_cr_tc_offset_div2, ph.ph_cr_tc_offset_div2);
        }
    }

    if sps.sps_dep_quant_enabled_flag != 0 {
        flag!(ctx, rw, "sh_dep_quant_used_flag", current.sh_dep_quant_used_flag);
    } else {
        infer!(current.sh_dep_quant_used_flag, 0);
    }

    if sps.sps_sign_data_hiding_enabled_flag != 0 && current.sh_dep_quant_used_flag == 0 {
        flag!(ctx, rw, "sh_sign_data_hiding_used_flag", current.sh_sign_data_hiding_used_flag);
    } else {
        infer!(current.sh_sign_data_hiding_used_flag, 0);
    }

    if sps.sps_transform_skip_enabled_flag != 0
        && current.sh_dep_quant_used_flag == 0
        && current.sh_sign_data_hiding_used_flag == 0
    {
        flag!(ctx, rw, "sh_ts_residual_coding_disabled_flag", current.sh_ts_residual_coding_disabled_flag);
    } else {
        infer!(current.sh_ts_residual_coding_disabled_flag, 0);
    }

    if current.sh_ts_residual_coding_disabled_flag == 0
        && sps.sps_ts_residual_coding_rice_present_in_sh_flag != 0
    {
        ub!(ctx, rw, 3, "sh_ts_residual_coding_rice_idx_minus1", current.sh_ts_residual_coding_rice_idx_minus1);
    } else {
        infer!(current.sh_ts_residual_coding_rice_idx_minus1, 0);
    }

    if sps.sps_reverse_last_sig_coeff_enabled_flag != 0 {
        flag!(ctx, rw, "sh_reverse_last_sig_coeff_flag", current.sh_reverse_last_sig_coeff_flag);
    } else {
        infer!(current.sh_reverse_last_sig_coeff_flag, 0);
    }

    if pps.pps_slice_header_extension_present_flag != 0 {
        ue!(ctx, rw, "sh_slice_header_extension_length", current.sh_slice_header_extension_length, 0, 256);
        let mut i: i32 = 0;
        while i < i32::from(current.sh_slice_header_extension_length) {
            us!(ctx, rw, 8, "sh_slice_header_extension_data_byte", current.sh_slice_header_extension_data_byte[i as usize], 0x00, 0xff);
            i += 1;
        }
    }

    current.num_entry_points = 0;
    if sps.sps_entry_point_offsets_present_flag != 0 {
        let entropy_sync = sps.sps_entropy_coding_sync_enabled_flag;
        let mut height: i32;
        if pps.pps_rect_slice_flag != 0 {
            let mut slice_idx: i32 = i32::from(current.sh_slice_address);
            let mut i: i32 = 0;
            while i < i32::from(current.curr_subpic_idx) {
                slice_idx += i32::from(pps.num_slices_in_subpic[i as usize]);
                i += 1;
            }
            if slice_idx > i32::from(pps.pps_num_slices_in_pic_minus1) {
                av_log_error!("Invalid slice address {}\n", slice_idx);
                return Err(AVERROR_INVALIDDATA);
            }

            if pps.pps_single_slice_per_subpic_flag != 0 {
                let width_in_ctus: i32;
                let height_in_ctus: i32;
                if sps.sps_subpic_info_present_flag != 0 {
                    width_in_ctus = i32::from(sps.sps_subpic_width_minus1[slice_idx as usize]) + 1;
                    height_in_ctus =
                        i32::from(sps.sps_subpic_height_minus1[slice_idx as usize]) + 1;
                } else {
                    let log2_ctb_size = i32::from(sps.sps_log2_ctu_size_minus5) + 5;
                    let ctb_size = 1 << log2_ctb_size;
                    width_in_ctus =
                        (i32::from(pps.pps_pic_width_in_luma_samples) + ctb_size - 1) >> log2_ctb_size;
                    height_in_ctus =
                        (i32::from(pps.pps_pic_height_in_luma_samples) + ctb_size - 1) >> log2_ctb_size;
                }

                let subpic_l = sps.sps_subpic_ctu_top_left_x[slice_idx as usize];
                let subpic_r = subpic_l.wrapping_add(width_in_ctus as u16);

                let mut ctb_x: i32 = 0;
                let mut tile_x: i32 = 0;
                while ctb_x < i32::from(subpic_l) && tile_x < i32::from(pps.num_tile_columns) {
                    ctb_x += i32::from(pps.col_width_val[tile_x as usize]);
                    tile_x += 1;
                }

                let mut width_in_tiles: i32 = 0;
                while ctb_x < i32::from(subpic_r) && tile_x < i32::from(pps.num_tile_columns) {
                    ctb_x += i32::from(pps.col_width_val[tile_x as usize]);
                    width_in_tiles += 1;
                    tile_x += 1;
                }

                if entropy_sync != 0 {
                    height = height_in_ctus;
                } else {
                    let subpic_t = sps.sps_subpic_ctu_top_left_y[slice_idx as usize];
                    let subpic_b = subpic_t.wrapping_add(height_in_ctus as u16);

                    let mut ctb_y: i32 = 0;
                    let mut tile_y: i32 = 0;
                    let mut height_in_tiles: i32;
                    while ctb_y < i32::from(subpic_t) && tile_y < i32::from(pps.num_tile_rows) {
                        ctb_y += i32::from(pps.row_height_val[tile_y as usize]);
                        tile_y += 1;
                    }

                    height_in_tiles = 0;
                    while ctb_y < i32::from(subpic_b) && tile_y < i32::from(pps.num_tile_rows) {
                        ctb_y += i32::from(pps.row_height_val[tile_y as usize]);
                        height_in_tiles += 1;
                        tile_y += 1;
                    }

                    height = height_in_tiles;
                }
                current.num_entry_points = (width_in_tiles * height) as u32;
            } else {
                let width_in_tiles =
                    i32::from(pps.pps_slice_width_in_tiles_minus1[slice_idx as usize]) + 1;

                if entropy_sync != 0 {
                    height = i32::from(pps.slice_height_in_ctus[slice_idx as usize]);
                } else {
                    height = i32::from(pps.pps_slice_height_in_tiles_minus1[slice_idx as usize]) + 1;
                }
                current.num_entry_points = (width_in_tiles * height) as u32;
            }
        } else {
            let mut tile_idx: i32 = i32::from(current.sh_slice_address);
            let end = i32::from(current.sh_slice_address)
                + i32::from(current.sh_num_tiles_in_slice_minus1);
            while tile_idx <= end {
                let tile_y = tile_idx / i32::from(pps.num_tile_columns);
                height = i32::from(pps.row_height_val[tile_y as usize]);
                current.num_entry_points += if entropy_sync != 0 { height as u32 } else { 1 };
                tile_idx += 1;
            }
        }
        current.num_entry_points -= 1;
        if current.num_entry_points > VVC_MAX_ENTRY_POINTS as u32 {
            av_log_error!(
                "Too many entry points: {}.\n",
                current.num_entry_points
            );
            return Err(AVERROR_PATCHWELCOME);
        }
        if current.num_entry_points > 0 {
            ue!(ctx, rw, "sh_entry_offset_len_minus1", current.sh_entry_offset_len_minus1, 0, 31);
            let mut i: i32 = 0;
            while i < i32::try_from(current.num_entry_points).unwrap_or(i32::MAX) {
                ubs!(ctx, rw, i32::from(current.sh_entry_offset_len_minus1) + 1, "sh_entry_point_offset_minus1", current.sh_entry_point_offset_minus1[i as usize]);
                i += 1;
            }
        }
    }
    cbs_h266_byte_alignment(ctx, rw)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// vvc_parser.c — the parser itself.
// ---------------------------------------------------------------------------

/// `decompose_unit_types[]` (vvc_parser.c): the only unit types whose
/// content is read (`cbs_read_fragment_content` skips everything else).
const DECOMPOSE_UNIT_TYPES: [u32; 13] = [
    VVC_TRAIL_NUT,
    VVC_STSA_NUT,
    VVC_RADL_NUT,
    VVC_RASL_NUT,
    VVC_IDR_W_RADL,
    VVC_IDR_N_LP,
    VVC_CRA_NUT,
    VVC_GDR_NUT,
    VVC_VPS_NUT,
    VVC_SPS_NUT,
    VVC_PPS_NUT,
    VVC_PH_NUT,
    VVC_AUD_NUT,
];

/// `PuInfo` (vvc_parser.c).  C holds raw pointers into the picture unit's
/// decomposed content; the Rust port owns `Arc` clones.
#[derive(Default)]
struct PuInfo {
    pps: Option<Arc<H266RawPPS>>,
    sps: Option<Arc<H266RawSPS>>,
    ph: Option<Arc<H266RawPictureHeader>>,
    slice: Option<Arc<H266RawSlice>>,
    pic_type: i32,
}

/// `AuDetector` (vvc_parser.c).
#[derive(Debug, Clone, Copy)]
struct AuDetector {
    prev_layer_id: u8,
    prev_tid0_poc: i32,
    prev_poc: i32,
}

/// `au_detector_init()` (vvc_parser.c).
fn au_detector_init(d: &mut AuDetector) {
    d.prev_layer_id = u8::MAX;
    d.prev_poc = i32::MAX;
    d.prev_tid0_poc = i32::MAX;
}

/// `VVCParserContext` (vvc_parser.c): the parser private state.
pub struct VVCParserContext {
    pc: ParseContext,
    cbc: CodedBitstreamContext,
    picture_unit: CodedBitstreamFragment,
    au: AVPacket,
    last_au: AVPacket,
    au_detector: AuDetector,
    parsed_extradata: bool,
}

/// `av_packet_move_ref()` (libavcodec/packet.h).  The crate's `AVPacket`
/// derives `Default` (pts/dts 0, buf None); C's `av_packet_unref` resets to
/// `AV_NOPTS_VALUE`.  The parser never reads the AU packets' timestamps, so
/// the difference is unobservable.
fn av_packet_move_ref(dst: &mut AVPacket, src: &mut AVPacket) {
    *dst = src.clone();
    *src = AVPacket::default();
}

/// `av_packet_unref()` (libavcodec/packet.h), see [`av_packet_move_ref`].
fn av_packet_unref(pkt: &mut AVPacket) {
    *pkt = AVPacket::default();
}

/// `pix_fmts_8bit[]` / `pix_fmts_10bit[]` (vvc_parser.c), indexed by
/// `sps_chroma_format_idc`.
const PIX_FMTS_8BIT: [i32; 4] = [
    AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV444P,
];
const PIX_FMTS_10BIT: [i32; 4] = [
    AV_PIX_FMT_GRAY10,
    AV_PIX_FMT_YUV420P10,
    AV_PIX_FMT_YUV422P10,
    AV_PIX_FMT_YUV444P10,
];

/// `get_format()` (vvc_parser.c).
fn get_format(sps: &H266RawSPS) -> i32 {
    match sps.sps_bitdepth_minus8 {
        0 => PIX_FMTS_8BIT[sps.sps_chroma_format_idc as usize],
        2 => PIX_FMTS_10BIT[sps.sps_chroma_format_idc as usize],
        _ => AV_PIX_FMT_NONE,
    }
}

/// `find_frame_end()` (vvc_parser.c).
///
/// The `state64` scan fires *three bytes past* the start code: when
/// `(state64 >> 24) & 0xFFFFFF == 0x000001`, `buf[i-2]` / `buf[i-1]` are the
/// two NAL-header bytes and `buf[i]` is the first payload byte.
fn find_frame_end(s: &mut VVCParserContext, buf: &[u8]) -> i32 {
    let pc = &mut s.pc;

    for i in 0..buf.len() {
        let nut: u32;
        let code_len: i32;

        pc.state64 = pc.state64.wrapping_shl(8) | u64::from(buf[i]);

        if ((pc.state64 >> 3 * 8) & 0xFFFFFF) != START_CODE {
            continue;
        }

        code_len = if ((pc.state64 >> 3 * 8) & 0xFFFFFFFF) == 0x01 {
            4
        } else {
            3
        };

        nut = ((pc.state64 >> (8 + 3)) & 0x1F) as u32;
        // 7.4.2.4.3 and 7.4.2.4.4
        if (nut >= VVC_OPI_NUT && nut <= VVC_PREFIX_APS_NUT && nut != VVC_PH_NUT)
            || nut == VVC_AUD_NUT
            || nut == VVC_PREFIX_SEI_NUT
            || nut == VVC_RSV_NVCL_26
            || nut == VVC_UNSPEC_28
            || nut == VVC_UNSPEC_29
        {
            if pc.frame_start_found != 0 {
                pc.frame_start_found = 0;
                return i as i32 - (code_len + 2);
            }
        } else if nut == VVC_PH_NUT || is_h266_slice(nut) {
            let sh_picture_header_in_slice_header_flag = buf[i] >> 7;

            if nut == VVC_PH_NUT || sh_picture_header_in_slice_header_flag != 0 {
                if pc.frame_start_found == 0 {
                    pc.frame_start_found = 1;
                } else {
                    // First slice of next frame found
                    pc.frame_start_found = 0;
                    return i as i32 - (code_len + 2);
                }
            }
        }
    }
    END_NOT_FOUND
}

/// `get_pict_type()` (vvc_parser.c).
fn get_pict_type(pu: &CodedBitstreamFragment) -> i32 {
    let mut has_p = 0;
    for unit in &pu.units {
        if is_h266_slice(unit.r#type) {
            // C casts unit->content to H266RawSlice* (non-NULL for every
            // decomposed slice unit).
            let Some(H266Content::Slice(slice)) = &unit.content else {
                continue;
            };
            let slice_type = slice.header.sh_slice_type;
            if slice_type == VVC_SLICE_TYPE_B as u8 {
                return picture_type::B;
            }
            if slice_type == VVC_SLICE_TYPE_P as u8 {
                has_p = 1;
            }
        }
    }
    if has_p != 0 {
        picture_type::P
    } else {
        picture_type::I
    }
}

/// `set_parser_ctx()` (vvc_parser.c).
fn set_parser_ctx(s: &mut AVCodecParserContext, avctx: &mut AVCodecContext, pu: &PuInfo) {
    const H266_SUB_WIDTH_C: [u8; 4] = [1, 2, 2, 1];
    const H266_SUB_HEIGHT_C: [u8; 4] = [1, 2, 1, 1];
    let sps = pu.sps.as_ref().expect("sps checked by get_pu_info");
    let pps = pu.pps.as_ref().expect("pps checked by get_pu_info");
    let nal = &pu.slice.as_ref().expect("slice checked by get_pu_info").header.nal_unit_header;

    s.pict_type = pu.pic_type;
    s.format = get_format(sps);
    s.picture_structure = AV_PICTURE_STRUCTURE_FRAME;

    s.key_frame = i32::from(
        nal.nal_unit_type == VVC_IDR_W_RADL as u8
            || nal.nal_unit_type == VVC_IDR_N_LP as u8
            || nal.nal_unit_type == VVC_CRA_NUT as u8
            || nal.nal_unit_type == VVC_GDR_NUT as u8,
    );

    s.coded_width = i32::from(pps.pps_pic_width_in_luma_samples);
    s.coded_height = i32::from(pps.pps_pic_height_in_luma_samples);
    s.width = i32::from(pps.pps_pic_width_in_luma_samples)
        - (i32::from(pps.pps_conf_win_left_offset) + i32::from(pps.pps_conf_win_right_offset))
            * i32::from(H266_SUB_WIDTH_C[sps.sps_chroma_format_idc as usize]);
    s.height = i32::from(pps.pps_pic_height_in_luma_samples)
        - (i32::from(pps.pps_conf_win_top_offset) + i32::from(pps.pps_conf_win_bottom_offset))
            * i32::from(H266_SUB_HEIGHT_C[sps.sps_chroma_format_idc as usize]);

    avctx.set_option_int(
        "profile",
        i64::from(sps.profile_tier_level.general_profile_idc),
    );
    avctx.set_option_int("level", i64::from(sps.profile_tier_level.general_level_idc));

    avctx.set_option_int("colorspace", i64::from(sps.vui.vui_matrix_coeffs));
    avctx.set_option_int(
        "color_primaries",
        i64::from(sps.vui.vui_colour_primaries),
    );
    avctx.set_option_int(
        "color_trc",
        i64::from(sps.vui.vui_transfer_characteristics),
    );
    avctx.set_option_int(
        "color_range",
        i64::from(if sps.vui.vui_full_range_flag != 0 {
            AVCOL_RANGE_JPEG
        } else {
            AVCOL_RANGE_MPEG
        }),
    );

    if sps.sps_ptl_dpb_hrd_params_present_flag != 0 && sps.sps_timing_hrd_params_present_flag != 0 {
        let num = sps.sps_general_timing_hrd_parameters.num_units_in_tick;
        let den = sps.sps_general_timing_hrd_parameters.time_scale;

        if num != 0 && den != 0 {
            // C: av_reduce(&avctx->framerate.den, &avctx->framerate.num,
            //              num, den, 1 << 30);  (outputs swapped, exactness
            //              ignored)
            let (red_num, red_den, _) = av_reduce(i64::from(num), i64::from(den), 1 << 30);
            avctx.set_framerate(AVRational::new(red_den, red_num));
        }
    }
}

/// `get_slice_poc()` (vvc_parser.c) — 8.3.1 Decoding process for picture
/// order count.
///
/// VTM did not follow the spec, and it's much simpler than spec.  We follow
/// the VTM.
fn get_slice_poc(
    d: &AuDetector,
    sps: &H266RawSPS,
    ph: &H266RawPictureHeader,
    slice: &H266RawSliceHeader,
) -> i32 {
    let max_poc_lsb: i32 = 1 << (i32::from(sps.sps_log2_max_pic_order_cnt_lsb_minus4) + 4);
    let poc_lsb: i32 = i32::from(ph.ph_pic_order_cnt_lsb);
    let poc_msb: i32;
    if is_idr(u32::from(slice.nal_unit_header.nal_unit_type)) {
        if ph.ph_poc_msb_cycle_present_flag != 0 {
            poc_msb = i32::from(ph.ph_poc_msb_cycle_val) * max_poc_lsb;
        } else {
            poc_msb = 0;
        }
    } else {
        let prev_poc = d.prev_tid0_poc;
        let prev_poc_lsb = prev_poc & (max_poc_lsb - 1);
        let prev_poc_msb = prev_poc - prev_poc_lsb;
        if ph.ph_poc_msb_cycle_present_flag != 0 {
            poc_msb = i32::from(ph.ph_poc_msb_cycle_val) * max_poc_lsb;
        } else {
            if poc_lsb < prev_poc_lsb && (prev_poc_lsb - poc_lsb) >= (max_poc_lsb / 2) {
                // C: prev_poc_msb + (unsigned)max_poc_lsb (wrapping)
                poc_msb = prev_poc_msb.wrapping_add(max_poc_lsb);
            } else if poc_lsb > prev_poc_lsb && (poc_lsb - prev_poc_lsb) > (max_poc_lsb / 2) {
                // C: prev_poc_msb - (unsigned)max_poc_lsb (wrapping)
                poc_msb = prev_poc_msb.wrapping_sub(max_poc_lsb);
            } else {
                poc_msb = prev_poc_msb;
            }
        }
    }

    poc_msb.wrapping_add(poc_lsb)
}

/// `is_au_start()` (vvc_parser.c) — 7.4.2.4.3.
fn is_au_start(s: &mut VVCParserContext, pu: &PuInfo) -> bool {
    let sps = pu.sps.as_ref().expect("sps checked by get_pu_info");
    let nal = &pu.slice.as_ref().expect("slice checked by get_pu_info").header.nal_unit_header;
    let ph = pu.ph.as_ref().expect("ph checked by get_pu_info");
    let slice = pu.slice.as_ref().expect("slice checked by get_pu_info");

    let poc = get_slice_poc(&s.au_detector, sps, ph, &slice.header);
    let d = &mut s.au_detector;

    let ret = (i32::from(nal.nuh_layer_id) <= i32::from(d.prev_layer_id)) || (poc != d.prev_poc);

    let nut = nal.nal_unit_type;
    d.prev_layer_id = nal.nuh_layer_id;
    d.prev_poc = poc;
    if nal.nuh_temporal_id_plus1 == 1
        && ph.ph_non_ref_pic_flag == 0
        && nut != VVC_RADL_NUT as u8
        && nut != VVC_RASL_NUT as u8
    {
        d.prev_tid0_poc = poc;
    }
    ret
}

/// `get_pu_info()` (vvc_parser.c).  On error the C `memset(info, 0, ...)`
/// error path resets the whole struct.
fn get_pu_info(
    info: &mut PuInfo,
    h266: &CodedBitstreamH266Context,
    pu: &CodedBitstreamFragment,
) -> i32 {
    *info = PuInfo::default();
    let ret = get_pu_info_inner(info, h266, pu);
    if ret < 0 {
        *info = PuInfo::default();
    }
    ret
}

fn get_pu_info_inner(
    info: &mut PuInfo,
    h266: &CodedBitstreamH266Context,
    pu: &CodedBitstreamFragment,
) -> i32 {
    for unit in &pu.units {
        // C: nal = pu->units[i].content; if (!nal) continue;
        // The content's nal_unit_header.nal_unit_type always equals
        // unit->type (the splitter and read_unit parse the same 2-byte NAL
        // header; slices are read with expected_nal_unit_type = -1).
        if unit.content.is_none() {
            continue;
        }
        let nal_unit_type = unit.r#type;
        if nal_unit_type == VVC_PH_NUT {
            let Some(H266Content::Ph(ph)) = &unit.content else {
                continue;
            };
            info.ph = Some(ph.clone());
        } else if is_h266_slice(nal_unit_type) {
            let Some(H266Content::Slice(slice)) = &unit.content else {
                continue;
            };
            info.slice = Some(slice.clone());
            if slice.header.sh_picture_header_in_slice_header_flag != 0 {
                info.ph = Some(Arc::new(slice.header.sh_picture_header.clone()));
            }
            if info.ph.is_none() {
                av_log_error!("can't find picture header in picture unit.\n");
                return AVERROR_INVALIDDATA;
            }
            break;
        }
    }
    if info.slice.is_none() {
        av_log_error!("can't find slice in picture unit.\n");
        return AVERROR_INVALIDDATA;
    }
    // C dereferences info->ph without a NULL check here (the slice branch
    // above guarantees it); the safe port reports AVERROR_INVALIDDATA.
    let ph = match info.ph.clone() {
        Some(ph) => ph,
        None => return AVERROR_INVALIDDATA,
    };
    info.pps = h266.pps[ph.ph_pic_parameter_set_id as usize].clone();
    if info.pps.is_none() {
        av_log_error!(
            "PPS id {} is not available.\n",
            ph.ph_pic_parameter_set_id
        );
        return AVERROR_INVALIDDATA;
    }
    let pps = info.pps.as_ref().unwrap();
    info.sps = h266.sps[pps.pps_seq_parameter_set_id as usize].clone();
    if info.sps.is_none() {
        av_log_error!(
            "SPS id {} is not available.\n",
            pps.pps_seq_parameter_set_id
        );
        return AVERROR_INVALIDDATA;
    }
    info.pic_type = get_pict_type(pu);
    0
}

/// `append_au()` (vvc_parser.c).
fn append_au(pkt: &mut AVPacket, buf: &[u8]) -> i32 {
    let offset = pkt.size();
    // av_grow_packet(pkt, buf_size) + memcpy: the crate's AVPacket owns an
    // AVBuffer pool, so the grow is a fresh buffer with the old bytes.
    let mut new_buf = Vec::with_capacity(offset + buf.len());
    new_buf.extend_from_slice(pkt.data());
    new_buf.extend_from_slice(buf);
    pkt.buf = Some(AVBuffer::from_arc(Arc::new(new_buf)));
    pkt.offset = 0;
    0
}

impl VVCParserContext {
    /// `vvc_parser_init` (`ff_cbs_init(AV_CODEC_ID_VVC)` + defaults).
    pub fn new() -> Result<Self, i32> {
        let cbc = ff_cbs_init(AV_CODEC_ID_VVC)?;
        let mut ctx = Self {
            pc: ParseContext::new(),
            cbc,
            picture_unit: CodedBitstreamFragment::default(),
            au: AVPacket::default(),
            last_au: AVPacket::default(),
            au_detector: AuDetector {
                prev_layer_id: 0,
                prev_tid0_poc: 0,
                prev_poc: 0,
            },
            parsed_extradata: false,
        };
        au_detector_init(&mut ctx.au_detector);
        ctx.cbc.decompose_unit_types = Some(DECOMPOSE_UNIT_TYPES.to_vec());
        Ok(ctx)
    }

    /// `parse_nal_units()` (vvc_parser.c).
    fn parse_nal_units(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
        buf_size: i32,
    ) -> i32 {
        let mut ret: i32;

        if buf_size == 0 {
            if self.au.size() > 0 {
                av_packet_move_ref(&mut self.last_au, &mut self.au);
                return 0;
            }
            return 1;
        }

        ret = match ff_cbs_read(&mut self.cbc, &mut self.picture_unit, buf) {
            Ok(()) => 0,
            Err(e) => {
                // av_log(avctx, AV_LOG_ERROR, "Failed to parse picture unit.\n");
                e
            }
        };
        if ret >= 0 {
            let mut info = PuInfo::default();
            ret = get_pu_info(&mut info, &self.cbc.priv_data, &self.picture_unit);
            if ret >= 0 {
                ret = append_au(&mut self.au, buf);
                if ret < 0 {
                    ret = AVERROR_ENOMEM;
                } else if is_au_start(self, &info) {
                    set_parser_ctx(s, avctx, &info);
                    av_packet_move_ref(&mut self.last_au, &mut self.au);
                    ret = 0;
                } else {
                    ret = 1; // not a completed au
                }
            }
        }
        ff_cbs_fragment_reset(&mut self.picture_unit);
        ret
    }

    /// `combine_au()` (vvc_parser.c).  Returns the C `ret` and, when it is
    /// 0, the `last_au` bytes (C sets `*buf` / `*buf_size` to them).
    fn combine_au(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
        buf_size: i32,
    ) -> (i32, Option<Vec<u8>>) {
        // ctx->cbc->log_ctx = avctx;  (logging not modelled)
        av_packet_unref(&mut self.last_au);
        let ret = self.parse_nal_units(s, avctx, buf, buf_size);
        let out = if ret == 0 {
            if self.last_au.size() > 0 {
                // *buf = ctx->last_au.data; *buf_size = ctx->last_au.size;
                (0, Some(self.last_au.data().to_vec()))
            } else {
                (1, None) // no output
            }
        } else {
            (ret, None)
        };
        // ctx->cbc->log_ctx = NULL;
        out
    }

    /// `vvc_parser_parse()` (vvc_parser.c).  Returns the C return value
    /// (`next`) and the output packet (C `*poutbuf` / `*poutbuf_size`).
    fn vvc_parser_parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> (i32, Option<AVPacket>) {
        let next: i32;
        let is_dummy_buf = buf.is_empty();
        let flush = buf.is_empty();
        let buf_size: i32 = buf.len() as i32;
        // C tracks `dummy_buf == buf` pointer identity across
        // ff_combine_frame; the Rust port tracks whether the combine
        // replaced the buffer with the ParseContext buffer.
        let mut buf_replaced = false;
        // The combined frame (C *buf/*buf_size after ff_combine_frame point
        // into pc->buffer); owned here so it outlives the combine_au call.
        let mut combined: Option<Vec<u8>> = None;

        // *poutbuf = NULL; *poutbuf_size = 0;

        if avctx.extradata_size > 0 && !self.parsed_extradata {
            self.parsed_extradata = true;

            let ret = ff_cbs_read_extradata_from_codec(&mut self.cbc, &mut self.picture_unit, avctx);
            if ret.is_err() {
                // av_log(avctx, AV_LOG_WARNING, "Failed to parse extradata.\n");
            }

            ff_cbs_fragment_reset(&mut self.picture_unit);
        }

        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf_size;
        } else {
            next = find_frame_end(self, buf);
            // if (ff_combine_frame(pc, next, &buf, &buf_size) < 0) return buf_size;
            let pc_index_before = self.pc.index;
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((-1, _)) => return (buf_size, None),
                Ok((0, Some(frame))) => {
                    if pc_index_before != 0 {
                        // C: *buf = pc->buffer (different pointer)
                        buf_replaced = true;
                    }
                    combined = Some(frame);
                }
                Ok((0, None)) => {}
                Err(_) => return (buf_size, None),
                // C only produces -1 (buffered) or 0 (frame ready).
                Ok((_, _)) => return (buf_size, None),
            }
        }

        let is_dummy_buf = is_dummy_buf && !buf_replaced;

        // The combine_au input: the combined frame or the original buffer.
        let (in_buf, in_size): (&[u8], i32) = match &combined {
            Some(f) => (f.as_slice(), f.len() as i32),
            None => (buf, buf_size),
        };

        if !is_dummy_buf {
            let (mut ret, mut out) = self.combine_au(s, avctx, in_buf, in_size);
            if ret > 0 && flush {
                let (ret2, out2) = self.combine_au(s, avctx, &[], 0);
                ret = ret2;
                out = out2;
            }
            if ret != 0 {
                return (next, None);
            }
            // *poutbuf = buf; *poutbuf_size = buf_size;  (buf is last_au).
            // AVPacket::new copies, so the packet owns the bytes.
            let out = out.unwrap_or_default();
            return (next, Some(AVPacket::new(&out)));
        }

        // *poutbuf = buf; *poutbuf_size = buf_size;
        (next, Some(AVPacket::new(buf)))
    }
}

impl Default for VVCParserContext {
    fn default() -> Self {
        Self::new().expect("vvc parser init cannot fail for AV_CODEC_ID_VVC")
    }
}

impl ParserImpl for VVCParserContext {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        Ok(self.vvc_parser_parse(s, avctx, buf))
    }

    fn close(&mut self) {
        // vvc_parser_close:
        av_packet_unref(&mut self.au);
        av_packet_unref(&mut self.last_au);
        ff_cbs_fragment_free(&mut self.picture_unit);
        ff_cbs_close(&mut self.cbc);
        // av_freep(&ctx->pc.buffer): the ParseContext buffer is dropped
        // with self.
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VVC
    }
}

/// `ff_vvc_parser` (`const FFCodecParser` in C): `PARSER_CODEC_LIST(AV_CODEC_ID_VVC)`,
/// name `vvc`, init creating a [`VVCParserContext`].
#[must_use]
pub fn vvc_parser_descriptor() -> AVCodecParser {
    AVCodecParser::new(&[AV_CODEC_ID_VVC], "vvc", vvc_parser_create)
}

fn vvc_parser_create() -> Box<dyn ParserImpl + Send> {
    Box::new(VVCParserContext::new().expect("vvc parser init cannot fail for AV_CODEC_ID_VVC"))
}

/// A [`ParserRegistry`] containing only `ff_vvc_parser`, in the place of
/// C's global `parser_list[]` for `av_parser_init(AV_CODEC_ID_VVC)`.
#[must_use]
pub fn vvc_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    registry.register(vvc_parser_descriptor());
    registry
}

/// `av_parser_init(AV_CODEC_ID_VVC)` against the VVC parser registry.
#[must_use]
pub fn vvc_parser_init() -> Option<AVCodecParserContext> {
    let registry = vvc_parser_registry();
    av_parser_init(&registry, AV_CODEC_ID_VVC)
}

// =====APPEND=====
