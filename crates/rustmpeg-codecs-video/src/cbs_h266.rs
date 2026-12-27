//! Coded bitstream API for H.266 / VVC — clean-room 1:1 Rust port of
//! FFmpeg release/9.1 `libavcodec/cbs_h266.c` and everything it pulls in:
//!
//! * `cbs_h266_syntax_template.c` — the VPS/SPS/PPS/PH/APS/slice-header/
//!   OPI/DCI/SEI syntax-element read/write pairs (included twice by the C
//!   file, once for reading and once for writing; here each pair is
//!   generated from a single body macro so the two directions cannot
//!   diverge).
//! * `cbs_h266.h` — the `H266Raw*` decomposed structures.
//! * `cbs_h2645.c` + `h2645_parse.c` — the shared H.264/H.265/H.266 NAL
//!   splitting, RBSP unescaping, Exp-Golomb helpers and fragment assembly
//!   (the VVC NAL-header path is included here).
//! * `cbs_sei.c` + `cbs_sei_syntax_template.c` + `sei.h` — the SEI message
//!   layer (the H.274 payload types reachable from VVC plus the common
//!   types).
//! * `cbs.c` / `cbs.h` / `cbs_internal.h` — the core CodedBitstreamContext
//!   machinery (fragment read/write, unit content management).
//! * `vvc.h` — NAL unit types, slice types, APS types and the `VVC_MAX_*`
//!   bounds.
//!
//! The crate's `cbs.rs` / `cbs_h2645.rs` / `cbs_sei.rs` stubs are not yet
//! ported, so the required subset of that infrastructure is embedded here,
//! self-contained (same approach as the sibling `cbs_h264.rs` /
//! `cbs_h265.rs` ports).  Everything is safe Rust (`#![forbid(unsafe_code)]`
//! in lib.rs): no raw pointers, no `unsafe`.
//!
//! # Ownership model (differences forced by safe Rust)
//!
//! * C `void *content` / `AVBufferRef *content_ref` become [`H266Content`],
//!   an enum of `Arc<H266Raw*>`.  A unit's content and the context's
//!   parameter-set slots (`vps[]`/`sps[]`/`pps[]`/`ph`) share the same
//!   `Arc`, exactly like the C RefStruct sharing; `Arc::ptr_eq` replaces the
//!   C pointer comparisons in `cbs_h266_replace_*`.
//! * C pointers into the input buffer (`unit->data`, `slice->data`,
//!   SEI `data`/`extension_data`, extension-data buffers) become owned
//!   `Vec<u8>` copies.  The bytes are identical; only sharing is lost.
//! * C `H266RawVPS.vps_profile_tier_level` (a refcounted array) becomes a
//!   `Vec<H266RawProfileTierLevel>`; `H266RawExtensionData.data` becomes a
//!   `Vec<u8>` (empty == C NULL).
//! * C `H266RawSlice.ph` / `ph_ref` / `sps` / `pps`: the C `ph` is a raw
//!   pointer *into* the refcounted content struct that backs the context's
//!   `ph_ref` (a standalone PH unit's content, or an embedded slice-header
//!   picture header).  Rust cannot express that intra-struct pointer, so
//!   the picture header is stored as its own `Arc<H266RawPictureHeader>`
//!   (a value clone) shared between the context and the slice.  The C
//!   `ph_ref` / `data_ref` / `sps` / `pps` RefStruct references become
//!   `Arc` clones; the backing structs are never mutated through these
//!   aliases, so the sharing is observably equivalent.
//! * `PutBitContext` is the crate's growable writer, so the C fixed
//!   1 MB write buffer + `AVERROR(ENOSPC)` retry loop is replaced by
//!   automatic growth; `cbs_put_bits_left()` reports a huge bound so the
//!   C overflow checks never fire spuriously.  Output bytes are identical.
//! * Trace output (`trace_enable`, trace callbacks) is accepted but not
//!   ported: `ff_cbs_trace_header` is a no-op unless `trace_enable` is set,
//!   and even then only logs the header name.  Subscript arguments of the
//!   `us`/`ubs`/`flags`/... macros are evaluated but unused (they only feed
//!   tracing).
//! * `ff_cbs_h2645_write_slice_data`'s `av_assert0(temp)` (C aborts on
//!   malformed all-zero slice data) and the C NULL-dereference paths for
//!   unset write-side buffers return `AVERROR_INVALIDDATA` instead.
//!
//! # API-surface limits (safe-Rust signatures)
//!
//! * `ff_cbs_init(codec_id)` returns the context by value; C's `log_ctx`
//!   is not modelled (av_log receives `None`).  Only `AV_CODEC_ID_VVC` is
//!   supported.
//! * `ff_cbs_read_extradata` / `ff_cbs_read_packet` / `ff_cbs_read` take
//!   `&[u8]`; the C `AVBufferRef` sharing parameter is not modelled (the
//!   fragment always owns a copy).  `ff_cbs_read_extradata_from_codec` and
//!   `ff_cbs_read_packet_side_data` (which need `AVCodecContext` /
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
//! * `cbs_h266_read_nal_unit` parses an owned copy of the unit data (C
//!   parses `unit->data` in place); the unit keeps its bitstream form.
//!
//! # Bit-exactness
//!
//! All integer math is a literal transcription: `wrapping_*` where C wraps
//! (e.g. Exp-Golomb length accumulation), truncating `as` casts where C
//! assigns `uint32_t` to narrower struct fields, and the exact upstream
//! range checks (`AVERROR_INVALIDDATA` on out-of-range values).  The
//! read/write macro pairs are generated from one body each, so a field
//! cannot be read in one direction and written differently in the other.
//!
//! # Traps
//!
//! * `cbs_h266_split_fragment`'s VVCC header has *no* version check (unlike
//!   HVCC): `nal_length_size = ((b >> 1) & 3) + 1`, `ptl_present_flag = b
//!   & 1`, and the PTL record uses `num_sublayers = (be16 >> 4) & 7`.
//! * The VVC NAL header is 2 bytes but `get_bit_length`'s `min_size` is
//!   `1 + (codec_id == AV_CODEC_ID_HEVC)` = 1 for VVC (not 2).
//! * `vvc_parse_nal_header` rejects IRAP NALs (type 7..=11) with
//!   `temporal_id != 0`; there is no `nuh_layer_id == 63` skip (that is
//!   HEVC-only).
//! * `ff_h2645_unit_requires_zero_byte` for VVC returns true for
//!   `VVC_OPI_NUT ..= VVC_SUFFIX_APS_NUT` (12..=18), not VPS/SPS/PPS.
//! * `picture_header`'s `ph_recovery_poc_cnt` range differs between READ
//!   (`UINT32_MAX - 1`) and WRITE (`(1 << (log2 + 4)) - 1`) — the C
//!   `#ifdef READ` is an `if_read!`/`if_write!` split.
//! * `pps` reuses the loop variable `i` after the tile-column loop
//!   (`pps_tile_column_width_minus1[i - 1]`) and inside the slice loop
//!   (`i += num_slices_in_tile[i] - 1`); the Rust port keeps `i` in a
//!   `while` loop to reproduce the exact iteration.
//! * `slice_header`'s `off = pps_cb_qp_offset + sh_cb_qp_offset` is assigned
//!   to `int8_t` (truncating) *before* the range check.
//! * `num_entry_points--` is a `uint32_t` decrement (wrapping if zero).
//! * `H266RawSPS`'s `sps_ref_pic_list_struct[2][64]` and the VPS OLS arrays
//!   are large; `Default` is hand-implemented with
//!   `std::array::from_fn` (arrays > 32 elements have no derive).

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
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_VVC};
pub use rustmpeg_util::error::{AVERROR_BUG, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::char::{av_log2, ceil_log2};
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
// vvc.h — NAL unit types, slice types, APS types, table bounds.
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

// 6.2 we can have 3 sample arrays
const VVC_MAX_SAMPLE_ARRAYS: usize = 3;
// 7.4.3.3 vps_max_layers_minus1 is u(6)
const VVC_MAX_LAYERS: usize = 64;
// 7.4.3.3 The value of vps_max_sublayers_minus1 shall be in the range of 0 to 6, inclusive
const VVC_MAX_SUBLAYERS: usize = 7;
// 7.3.2.1 dci_num_ptls_minus1 is u(4)
const VVC_MAX_DCI_PTLS: usize = 16;
// 7.4.3.3 vps_num_ptls_minus1 is u(8)
const VVC_MAX_PTLS: usize = 256;
// 7.4.3.3 vps_num_output_layer_sets_minus2 is u(8)
const VVC_MAX_TOTAL_NUM_OLSS: usize = 257;
// 7.3.2.3: vps_video_parameter_set_id is u(4).
const VVC_MAX_VPS_COUNT: usize = 16;
// 7.3.2.4: sps_seq_parameter_set_id is u(4)
const VVC_MAX_SPS_COUNT: usize = 16;
// 7.3.2.5: pps_pic_parameter_set_id is u(6)
const VVC_MAX_PPS_COUNT: usize = 64;
// 7.4.4.1: ptl_num_sub_profiles is u(8)
const VVC_MAX_SUB_PROFILES: usize = 256;
// 7.4.3.18: the number of different adaptive loop filters is set equal to 25.
const VVC_NUM_ALF_FILTERS: usize = 25;
// A.4.2: according to (1577), MaxDpbSize is bounded above by 2 * maxDpbPicBuf(8)
const VVC_MAX_DPB_SIZE: usize = 16;
// 7.4.3.4 sps_num_ref_pic_lists in range [0, 64]
const VVC_MAX_REF_PIC_LISTS: usize = 64;
// 7.4.11 num_ref_entries in range [0, MaxDpbSize + 13]
const VVC_MAX_REF_ENTRIES: usize = VVC_MAX_DPB_SIZE + 13;
// 7.4.3.3 sps_num_points_in_qp_table_minus1[i] in range [0, 62 + QpBdOffset]
const VVC_MAX_POINTS_IN_QP_TABLE: usize = 111;
// 7.4.6.1: hrd_cpb_cnt_minus1 is in [0, 31].
const VVC_MAX_CPB_CNT: usize = 32;
// A.4.1: the highest level allows a MaxLumaPs of 80,216,064.
const VVC_MAX_LUMA_PS: u32 = 80216064;
// A.4.1: width/height are bounded above by sqrt(8 * 80216064) = 25332.4.
const VVC_MAX_WIDTH: u32 = 25332;
const VVC_MAX_HEIGHT: u32 = 25332;
// A.4.1: table A.2 allows at most 990 tiles per AU for any level.
const VVC_MAX_TILES_PER_AU: u32 = 990;
const VVC_MAX_TILE_ROWS: usize = VVC_MAX_TILES_PER_AU as usize;
const VVC_MAX_TILE_COLUMNS: usize = 30;
// A.4.1 table A.2 allows at most 1000 slices for any level.
const VVC_MAX_SLICES: usize = 1000;
// 7.4.8: upper bound for 8K video (at most 135 32x32 Ctb rows).
const VVC_MAX_ENTRY_POINTS: u32 = VVC_MAX_TILE_COLUMNS as u32 * 135;
// {sps, ph}_num_{ver, hor}_virtual_boundaries should in [0, 3]
const VVC_MAX_VBS: usize = 3;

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
pub const SEI_TYPE_DECODED_PICTURE_HASH: i32 = 132;
pub const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: i32 = 137;
pub const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: i32 = 144;
pub const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: i32 = 147;
pub const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: i32 = 148;
pub const SEI_TYPE_FRAME_FIELD_INFO: i32 = 168;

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
macro_rules! av_log_debug {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_DEBUG, &format!($($arg)*))
    };
}


// ---------------------------------------------------------------------------
// cbs_h266.h — H266Raw* decomposed structures.  Every field is pub and
// every struct derives Default (C av_mallocz zero-init), Clone, Debug,
// PartialEq, Eq so tests can compare decomposed streams.
// ---------------------------------------------------------------------------

/// `H266RawNALUnitHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H266RawNALUnitHeader {
    pub nuh_layer_id: u8,
    pub nal_unit_type: u8,
    pub nuh_temporal_id_plus1: u8,
    pub nuh_reserved_zero_bit: u8,
}

/// `H266GeneralConstraintsInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266GeneralConstraintsInfo {
    pub gci_present_flag: u8,
    // general
    pub gci_intra_only_constraint_flag: u8,
    pub gci_all_layers_independent_constraint_flag: u8,
    pub gci_one_au_only_constraint_flag: u8,
    // picture format
    pub gci_sixteen_minus_max_bitdepth_constraint_idc: u8,
    pub gci_three_minus_max_chroma_format_constraint_idc: u8,
    // NAL unit type related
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
    // tile, slice, subpicture partitioning
    pub gci_one_tile_per_pic_constraint_flag: u8,
    pub gci_pic_header_in_slice_header_constraint_flag: u8,
    pub gci_one_slice_per_pic_constraint_flag: u8,
    pub gci_no_rectangular_slice_constraint_flag: u8,
    pub gci_one_slice_per_subpic_constraint_flag: u8,
    pub gci_no_subpic_info_constraint_flag: u8,
    // CTU and block partitioning
    pub gci_three_minus_max_log2_ctu_size_constraint_idc: u8,
    pub gci_no_partition_constraints_override_constraint_flag: u8,
    pub gci_no_mtt_constraint_flag: u8,
    pub gci_no_qtbtt_dual_tree_intra_constraint_flag: u8,
    // intra
    pub gci_no_palette_constraint_flag: u8,
    pub gci_no_ibc_constraint_flag: u8,
    pub gci_no_isp_constraint_flag: u8,
    pub gci_no_mrl_constraint_flag: u8,
    pub gci_no_mip_constraint_flag: u8,
    pub gci_no_cclm_constraint_flag: u8,
    // inter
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
    // transform, quantization, residual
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
    // loop filter
    pub gci_no_sao_constraint_flag: u8,
    pub gci_no_alf_constraint_flag: u8,
    pub gci_no_ccalf_constraint_flag: u8,
    pub gci_no_lmcs_constraint_flag: u8,
    pub gci_no_ladf_constraint_flag: u8,
    pub gci_no_virtual_boundaries_constraint_flag: u8,
    pub gci_num_additional_bits: u8,
    pub gci_reserved_bit: [u8; 255],
    pub gci_all_rap_pictures_constraint_flag: u8,
    pub gci_no_extended_precision_processing_constraint_flag: u8,
    pub gci_no_ts_residual_coding_rice_constraint_flag: u8,
    pub gci_no_rrc_rice_extension_constraint_flag: u8,
    pub gci_no_persistent_rice_adaptation_constraint_flag: u8,
    pub gci_no_reverse_last_sig_coeff_constraint_flag: u8,
}

/// `H266RawProfileTierLevel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawProfileTierLevel {
    pub general_profile_idc: u8,
    pub general_tier_flag: u8,
    pub general_level_idc: u8,
    pub ptl_frame_only_constraint_flag: u8,
    pub ptl_multilayer_enabled_flag: u8,
    pub general_constraints_info: H266GeneralConstraintsInfo,
    pub ptl_sublayer_level_present_flag: [u8; VVC_MAX_SUBLAYERS - 1],
    pub sublayer_level_idc: [u8; VVC_MAX_SUBLAYERS - 1],
    pub ptl_num_sub_profiles: u8,
    pub general_sub_profile_idc: [u32; VVC_MAX_SUB_PROFILES],
    pub ptl_reserved_zero_bit: u8,
}

/// `H266RawExtensionData`.  C: `uint8_t *data; AVBufferRef *data_ref;
/// size_t bit_length;` — the buffer is owned here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawExtensionData {
    pub data: Vec<u8>,
    pub bit_length: usize,
}

/// `H266DpbParameters`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266DpbParameters {
    pub dpb_max_dec_pic_buffering_minus1: [u8; VVC_MAX_SUBLAYERS],
    pub dpb_max_num_reorder_pics: [u8; VVC_MAX_SUBLAYERS],
    pub dpb_max_latency_increase_plus1: [u8; VVC_MAX_SUBLAYERS],
}

/// `H266RefPicListStruct`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RefPicListStruct {
    pub num_ref_entries: u8,
    pub ltrp_in_header_flag: u8,
    pub inter_layer_ref_pic_flag: [u8; VVC_MAX_REF_ENTRIES],
    pub st_ref_pic_flag: [u8; VVC_MAX_REF_ENTRIES],
    pub abs_delta_poc_st: [u8; VVC_MAX_REF_ENTRIES],
    pub strp_entry_sign_flag: [u8; VVC_MAX_REF_ENTRIES],
    pub rpls_poc_lsb_lt: [u8; VVC_MAX_REF_ENTRIES],
    pub ilrp_idx: [u8; VVC_MAX_REF_ENTRIES],
}

/// `H266RefPicLists`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RefPicLists {
    pub rpl_sps_flag: [u8; 2],
    pub rpl_idx: [u8; 2],
    pub rpl_ref_list: [H266RefPicListStruct; 2],
    pub poc_lsb_lt: [[u16; VVC_MAX_REF_ENTRIES]; 2],
    pub delta_poc_msb_cycle_present_flag: [[u8; VVC_MAX_REF_ENTRIES]; 2],
    pub delta_poc_msb_cycle_lt: [[u16; VVC_MAX_REF_ENTRIES]; 2],
}

/// `H266RawGeneralTimingHrdParameters`.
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

/// `H266RawSubLayerHRDParameters`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawSubLayerHRDParameters {
    pub bit_rate_value_minus1: [[u32; VVC_MAX_CPB_CNT]; VVC_MAX_SUBLAYERS],
    pub cpb_size_value_minus1: [[u32; VVC_MAX_CPB_CNT]; VVC_MAX_SUBLAYERS],
    pub cpb_size_du_value_minus1: [[u32; VVC_MAX_CPB_CNT]; VVC_MAX_SUBLAYERS],
    pub bit_rate_du_value_minus1: [[u32; VVC_MAX_CPB_CNT]; VVC_MAX_SUBLAYERS],
    pub cbr_flag: [[u8; VVC_MAX_CPB_CNT]; VVC_MAX_SUBLAYERS],
}

/// `H266RawOlsTimingHrdParameters`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawOlsTimingHrdParameters {
    pub fixed_pic_rate_general_flag: [u8; VVC_MAX_SUBLAYERS],
    pub fixed_pic_rate_within_cvs_flag: [u8; VVC_MAX_SUBLAYERS],
    pub elemental_duration_in_tc_minus1: [u16; VVC_MAX_SUBLAYERS],
    pub low_delay_hrd_flag: [u8; VVC_MAX_SUBLAYERS],
    pub nal_sub_layer_hrd_parameters: H266RawSubLayerHRDParameters,
    pub vcl_sub_layer_hrd_parameters: H266RawSubLayerHRDParameters,
}

/// `H266RawVUI`.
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

/// `H266RawOPI`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawOPI {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub opi_ols_info_present_flag: u8,
    pub opi_htid_info_present_flag: u8,
    pub opi_ols_idx: u16,
    pub opi_htid_plus1: u8,
    pub opi_extension_flag: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawDCI`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawDCI {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub dci_reserved_zero_4bits: u8,
    pub dci_num_ptls_minus1: u8,
    pub dci_profile_tier_level: [H266RawProfileTierLevel; VVC_MAX_DCI_PTLS],
    pub dci_extension_flag: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawVPS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawVPS {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub vps_video_parameter_set_id: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sublayers_minus1: u8,
    pub vps_default_ptl_dpb_hrd_max_tid_flag: u8,
    pub vps_all_independent_layers_flag: u8,
    pub vps_layer_id: [u8; VVC_MAX_LAYERS],
    pub vps_independent_layer_flag: [u8; VVC_MAX_LAYERS],
    pub vps_max_tid_ref_present_flag: [u8; VVC_MAX_LAYERS],
    pub vps_direct_ref_layer_flag: [[u8; VVC_MAX_LAYERS]; VVC_MAX_LAYERS],
    pub vps_max_tid_il_ref_pics_plus1: [[u8; VVC_MAX_LAYERS - 1]; VVC_MAX_LAYERS],
    pub vps_each_layer_is_an_ols_flag: u8,
    pub vps_ols_mode_idc: u8,
    pub vps_num_output_layer_sets_minus2: u8,
    pub vps_ols_output_layer_flag: [[u8; VVC_MAX_LAYERS]; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_num_ptls_minus1: u8,
    pub vps_pt_present_flag: [u8; VVC_MAX_PTLS],
    pub vps_ptl_max_tid: [u8; VVC_MAX_PTLS],
    pub vps_profile_tier_level: Vec<H266RawProfileTierLevel>,
    pub vps_ols_ptl_idx: [u8; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_num_dpb_params_minus1: u16,
    pub vps_sublayer_dpb_params_present_flag: u8,
    pub vps_dpb_max_tid: [u8; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_dpb_params: [H266DpbParameters; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_ols_dpb_pic_width: [u16; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_ols_dpb_pic_height: [u16; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_ols_dpb_chroma_format: [u8; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_ols_dpb_bitdepth_minus8: [u8; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_ols_dpb_params_idx: [u16; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_timing_hrd_params_present_flag: u8,
    pub vps_general_timing_hrd_parameters: H266RawGeneralTimingHrdParameters,
    pub vps_sublayer_cpb_params_present_flag: u8,
    pub vps_num_ols_timing_hrd_params_minus1: u16,
    pub vps_hrd_max_tid: [u8; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_ols_timing_hrd_parameters: H266RawOlsTimingHrdParameters,
    pub vps_ols_timing_hrd_idx: [u8; VVC_MAX_TOTAL_NUM_OLSS],
    pub vps_extension_flag: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawSPS`.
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
    pub sps_subpic_ctu_top_left_x: [u16; VVC_MAX_SLICES],
    pub sps_subpic_ctu_top_left_y: [u16; VVC_MAX_SLICES],
    pub sps_subpic_width_minus1: [u16; VVC_MAX_SLICES],
    pub sps_subpic_height_minus1: [u16; VVC_MAX_SLICES],
    pub sps_subpic_treated_as_pic_flag: [u8; VVC_MAX_SLICES],
    pub sps_loop_filter_across_subpic_enabled_flag: [u8; VVC_MAX_SLICES],
    pub sps_subpic_id_len_minus1: u8,
    pub sps_subpic_id_mapping_explicitly_signalled_flag: u8,
    pub sps_subpic_id_mapping_present_flag: u8,
    pub sps_subpic_id: [u32; VVC_MAX_SLICES],
    pub sps_bitdepth_minus8: u8,
    pub sps_entropy_coding_sync_enabled_flag: u8,
    pub sps_entry_point_offsets_present_flag: u8,
    pub sps_log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_poc_msb_cycle_flag: u8,
    pub sps_poc_msb_cycle_len_minus1: u8,
    pub sps_num_extra_ph_bytes: u8,
    pub sps_extra_ph_bit_present_flag: [u8; 16],
    pub sps_num_extra_sh_bytes: u8,
    pub sps_extra_sh_bit_present_flag: [u8; 16],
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
    pub sps_qp_table_start_minus26: [i8; VVC_MAX_SAMPLE_ARRAYS],
    pub sps_num_points_in_qp_table_minus1: [u8; VVC_MAX_SAMPLE_ARRAYS],
    pub sps_delta_qp_in_val_minus1: [[u8; VVC_MAX_POINTS_IN_QP_TABLE]; VVC_MAX_SAMPLE_ARRAYS],
    pub sps_delta_qp_diff_val: [[u8; VVC_MAX_POINTS_IN_QP_TABLE]; VVC_MAX_SAMPLE_ARRAYS],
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
    pub sps_num_ref_pic_lists: [u8; 2],
    pub sps_ref_pic_list_struct: [[H266RefPicListStruct; VVC_MAX_REF_PIC_LISTS]; 2],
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
    pub sps_ladf_qp_offset: [i8; 4],
    pub sps_ladf_delta_threshold_minus1: [u16; 4],
    pub sps_explicit_scaling_list_enabled_flag: u8,
    pub sps_scaling_matrix_for_lfnst_disabled_flag: u8,
    pub sps_scaling_matrix_for_alternative_colour_space_disabled_flag: u8,
    pub sps_scaling_matrix_designated_colour_space_flag: u8,
    pub sps_dep_quant_enabled_flag: u8,
    pub sps_sign_data_hiding_enabled_flag: u8,
    pub sps_virtual_boundaries_enabled_flag: u8,
    pub sps_virtual_boundaries_present_flag: u8,
    pub sps_num_ver_virtual_boundaries: u8,
    pub sps_virtual_boundary_pos_x_minus1: [u16; VVC_MAX_VBS],
    pub sps_num_hor_virtual_boundaries: u8,
    pub sps_virtual_boundary_pos_y_minus1: [u16; VVC_MAX_VBS],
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

/// `H266RawPPS`.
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
    pub pps_subpic_id: [u16; VVC_MAX_SLICES],
    pub pps_log2_ctu_size_minus5: u8,
    pub pps_num_exp_tile_columns_minus1: u8,
    pub pps_num_exp_tile_rows_minus1: u8,
    pub pps_tile_column_width_minus1: [u16; VVC_MAX_TILE_COLUMNS],
    pub pps_tile_row_height_minus1: [u16; VVC_MAX_TILE_ROWS],
    pub pps_loop_filter_across_tiles_enabled_flag: u8,
    pub pps_rect_slice_flag: u8,
    pub pps_single_slice_per_subpic_flag: u8,
    pub pps_num_slices_in_pic_minus1: u16,
    pub pps_tile_idx_delta_present_flag: u8,
    pub pps_slice_width_in_tiles_minus1: [u16; VVC_MAX_SLICES],
    pub pps_slice_height_in_tiles_minus1: [u16; VVC_MAX_SLICES],
    pub pps_num_exp_slices_in_tile: [u16; VVC_MAX_SLICES],
    pub pps_exp_slice_height_in_ctus_minus1: [u16; VVC_MAX_SLICES],
    pub pps_tile_idx_delta_val: [i16; VVC_MAX_SLICES],
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub pps_cabac_init_present_flag: u8,
    pub pps_num_ref_idx_default_active_minus1: [u8; 2],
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
    pub pps_cb_qp_offset_list: [i8; 6],
    pub pps_cr_qp_offset_list: [i8; 6],
    pub pps_joint_cbcr_qp_offset_list: [i8; 6],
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
    // calculated value
    pub num_tile_columns: u16,
    pub num_tile_rows: u16,
    pub num_tiles_in_pic: u16,
    pub slice_height_in_ctus: [u16; VVC_MAX_SLICES],
    pub num_slices_in_subpic: [u16; VVC_MAX_SLICES],
    pub sub_pic_id_val: [u16; VVC_MAX_SLICES],
    pub col_width_val: [u16; VVC_MAX_TILE_COLUMNS],
    pub row_height_val: [u16; VVC_MAX_TILE_ROWS],
    pub slice_top_left_tile_idx: [u16; VVC_MAX_SLICES],
    pub num_slices_in_tile: [u16; VVC_MAX_SLICES],
}

/// `H266RawAPS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawAPS {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub aps_params_type: u8,
    pub aps_adaptation_parameter_set_id: u8,
    pub aps_chroma_present_flag: u8,
    pub alf_luma_filter_signal_flag: u8,
    pub alf_chroma_filter_signal_flag: u8,
    pub alf_cc_cb_filter_signal_flag: u8,
    pub alf_cc_cr_filter_signal_flag: u8,
    pub alf_luma_clip_flag: u8,
    pub alf_luma_num_filters_signalled_minus1: u8,
    pub alf_luma_coeff_delta_idx: [u8; VVC_NUM_ALF_FILTERS],
    pub alf_luma_coeff_abs: [[u8; 12]; VVC_NUM_ALF_FILTERS],
    pub alf_luma_coeff_sign: [[u8; 12]; VVC_NUM_ALF_FILTERS],
    pub alf_luma_clip_idx: [[u8; 12]; VVC_NUM_ALF_FILTERS],
    pub alf_chroma_clip_flag: u8,
    pub alf_chroma_num_alt_filters_minus1: u8,
    pub alf_chroma_coeff_abs: [[u8; 6]; 8],
    pub alf_chroma_coeff_sign: [[u8; 6]; 8],
    pub alf_chroma_clip_idx: [[u8; 6]; 8],
    pub alf_cc_cb_filters_signalled_minus1: u8,
    pub alf_cc_cb_mapped_coeff_abs: [[u8; 7]; 4],
    pub alf_cc_cb_coeff_sign: [[u8; 7]; 4],
    pub alf_cc_cr_filters_signalled_minus1: u8,
    pub alf_cc_cr_mapped_coeff_abs: [[u8; 7]; 4],
    pub alf_cc_cr_coeff_sign: [[u8; 7]; 4],
    pub scaling_list_copy_mode_flag: [u8; 28],
    pub scaling_list_pred_mode_flag: [u8; 28],
    pub scaling_list_pred_id_delta: [u8; 28],
    pub scaling_list_dc_coef: [i8; 14],
    pub scaling_list_delta_coef: [[i8; 64]; 28],
    pub lmcs_min_bin_idx: u8,
    pub lmcs_delta_max_bin_idx: u8,
    pub lmcs_delta_cw_prec_minus1: u8,
    pub lmcs_delta_abs_cw: [u16; 16],
    pub lmcs_delta_sign_cw_flag: [u8; 16],
    pub lmcs_delta_abs_crs: u8,
    pub lmcs_delta_sign_crs_flag: u8,
    pub aps_extension_flag: u8,
    pub extension_data: H266RawExtensionData,
}

/// `H266RawAUD`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawAUD {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub aud_irap_or_gdr_flag: u8,
    pub aud_pic_type: u8,
}

/// `H266RawPredWeightTable`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawPredWeightTable {
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub num_l0_weights: u8,
    pub luma_weight_l0_flag: [u8; 15],
    pub chroma_weight_l0_flag: [u8; 15],
    pub delta_luma_weight_l0: [i8; 15],
    pub luma_offset_l0: [i8; 15],
    pub delta_chroma_weight_l0: [[i8; 2]; 15],
    pub delta_chroma_offset_l0: [[i16; 2]; 15],
    pub num_l1_weights: u8,
    pub luma_weight_l1_flag: [u8; 15],
    pub chroma_weight_l1_flag: [u8; 15],
    pub delta_luma_weight_l1: [i8; 15],
    pub luma_offset_l1: [i8; 15],
    pub delta_chroma_weight_l1: [[i8; 2]; 15],
    pub delta_chroma_offset_l1: [[i16; 2]; 15],
    pub num_weights_l0: u8,
    pub num_weights_l1: u8,
}

/// `H266RawPictureHeader`.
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
    pub ph_extra_bit: [u8; 16],
    pub ph_poc_msb_cycle_present_flag: u8,
    pub ph_poc_msb_cycle_val: u8,
    pub ph_alf_enabled_flag: u8,
    pub ph_num_alf_aps_ids_luma: u8,
    pub ph_alf_aps_id_luma: [u8; 8],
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
    pub ph_virtual_boundary_pos_x_minus1: [u16; VVC_MAX_VBS],
    pub ph_num_hor_virtual_boundaries: u8,
    pub ph_virtual_boundary_pos_y_minus1: [u16; VVC_MAX_VBS],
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
    pub ph_extension_data_byte: [u8; 256],
}

/// `H266RawPH`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawPH {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub ph_picture_header: H266RawPictureHeader,
}

/// `H266RawSliceHeader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H266RawSliceHeader {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub sh_picture_header_in_slice_header_flag: u8,
    pub sh_picture_header: H266RawPictureHeader,
    pub sh_subpic_id: u16,
    pub sh_slice_address: u16,
    pub sh_extra_bit: [u8; 16],
    pub sh_num_tiles_in_slice_minus1: u8,
    pub sh_slice_type: u8,
    pub sh_no_output_of_prior_pics_flag: u8,
    pub sh_alf_enabled_flag: u8,
    pub sh_num_alf_aps_ids_luma: u8,
    pub sh_alf_aps_id_luma: [u8; 8],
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
    pub sh_num_ref_idx_active_minus1: [u8; 2],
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
    pub sh_slice_header_extension_data_byte: [u8; 256],
    pub sh_entry_offset_len_minus1: u8,
    pub sh_entry_point_offset_minus1: [u32; VVC_MAX_ENTRY_POINTS as usize],
    // derived values
    pub curr_subpic_idx: u16,
    pub num_entry_points: u32,
    pub num_ref_idx_active: [u8; 2],
}

/// `H266RawSlice`.  C: `uint8_t *data; AVBufferRef *data_ref; size_t
/// data_size; int data_bit_start;` — the data is an owned copy of the
/// slice-data tail of the NAL unit.  `sps`/`pps`/`ph` are `Arc` clones of
/// the context's parameter sets (C RefStruct references).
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
// cbs_sei.h — SEI raw structures (the H.274 + common types reachable from
// VVC; see ff_cbs_sei_find_type).
// ---------------------------------------------------------------------------

/// `SEIRawFillerPayload`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawFillerPayload {
    pub payload_size: u32,
}

/// `SEIRawUserDataRegistered`.  `data` holds the payload bytes after the
/// country code (C advances the pointer past them on read; equivalent view).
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

/// `SEIRawDecodedPictureHash` (common H.274 variant).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawDecodedPictureHash {
    pub dph_sei_hash_type: u8,
    pub dph_sei_single_component_flag: u8,
    pub dph_sei_picture_md5: [[u8; 16]; 3],
    pub dph_sei_picture_crc: [u16; 3],
    pub dph_sei_picture_checksum: [u32; 3],
    pub dph_sei_reserved_zero_7bits: u8,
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

/// `SEIRawFilmGrainCharacteristics` (H.274 variant, `fg_` fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SEIRawFilmGrainCharacteristics {
    pub fg_characteristics_cancel_flag: u8,
    pub fg_model_id: u8,
    pub fg_separate_colour_description_present_flag: u8,
    pub fg_bit_depth_luma_minus8: u8,
    pub fg_bit_depth_chroma_minus8: u8,
    pub fg_full_range_flag: u8,
    pub fg_colour_primaries: u8,
    pub fg_transfer_characteristics: u8,
    pub fg_matrix_coeffs: u8,
    pub fg_blending_mode_id: u8,
    pub fg_log2_scale_factor: u8,
    pub fg_comp_model_present_flag: [u8; 3],
    pub fg_num_intensity_intervals_minus1: [u8; 3],
    pub fg_num_model_values_minus1: [u8; 3],
    pub fg_intensity_interval_lower_bound: [[u8; 256]; 3],
    pub fg_intensity_interval_upper_bound: [[u8; 256]; 3],
    pub fg_comp_model_value: [[[i16; 6]; 256]; 3],
    pub fg_characteristics_persistence_flag: u8,
}

/// `SEIRawDisplayOrientation` (H.274 variant).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawDisplayOrientation {
    pub display_orientation_cancel_flag: u8,
    pub display_orientation_persistence_flag: u8,
    pub display_orientation_transform_type: u8,
    pub display_orientation_reserved_zero_3bits: u8,
}

/// `SEIRawFrameFieldInformation`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawFrameFieldInformation {
    pub ffi_field_pic_flag: u8,
    pub ffi_bottom_field_flag: u8,
    pub ffi_pairing_indicated_flag: u8,
    pub ffi_paired_with_next_field_flag: u8,
    pub ffi_display_fields_from_frame_flag: u8,
    pub ffi_top_field_first_flag: u8,
    pub ffi_display_elemental_periods_minus1: u8,
    pub ffi_source_scan_type: u8,
    pub ffi_duplicate_flag: u8,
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
/// only (not consulted by the read/write path, same as C).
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
    // H.274 types (cbs_sei_h274_types, checked first for VVC).
    FilmGrainCharacteristics(SEIRawFilmGrainCharacteristics),
    DisplayOrientation(SEIRawDisplayOrientation),
    FrameFieldInformation(SEIRawFrameFieldInformation),
    // Common (cbs_sei_common_types).
    FillerPayload(SEIRawFillerPayload),
    UserDataRegistered(SEIRawUserDataRegistered),
    UserDataUnregistered(SEIRawUserDataUnregistered),
    FramePackingArrangement(SEIRawFramePackingArrangement),
    DecodedPictureHash(SEIRawDecodedPictureHash),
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

/// `H266RawSEI`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H266RawSEI {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub message_list: SEIRawMessageList,
}

// ---------------------------------------------------------------------------
// cbs.h / cbs_internal.h — core CodedBitstream types.
// ---------------------------------------------------------------------------

/// Decomposed content of a unit (C `void *content` + `void *content_ref`).
/// The unit and the context's parameter-set slots share the same `Arc`.
#[derive(Debug, Clone)]
pub enum H266Content {
    Dci(Arc<H266RawDCI>),
    Opi(Arc<H266RawOPI>),
    Vps(Arc<H266RawVPS>),
    Sps(Arc<H266RawSPS>),
    Pps(Arc<H266RawPPS>),
    Aps(Arc<H266RawAPS>),
    Ph(Arc<H266RawPH>),
    Aud(Arc<H266RawAUD>),
    Slice(Arc<H266RawSlice>),
    Sei(Arc<H266RawSEI>),
}

impl H266Content {
    /// Zero-initialized content for a unit type, or None where C's
    /// `cbs_find_unit_type_desc` returns NULL (AVERROR_ENOSYS).
    fn for_type(type_: u32) -> Option<H266Content> {
        match type_ {
            VVC_DCI_NUT => Some(H266Content::Dci(Arc::new(H266RawDCI::default()))),
            VVC_OPI_NUT => Some(H266Content::Opi(Arc::new(H266RawOPI::default()))),
            VVC_VPS_NUT => Some(H266Content::Vps(Arc::new(H266RawVPS::default()))),
            VVC_SPS_NUT => Some(H266Content::Sps(Arc::new(H266RawSPS::default()))),
            VVC_PPS_NUT => Some(H266Content::Pps(Arc::new(H266RawPPS::default()))),
            VVC_PREFIX_APS_NUT | VVC_SUFFIX_APS_NUT => {
                Some(H266Content::Aps(Arc::new(H266RawAPS::default())))
            }
            VVC_PH_NUT => Some(H266Content::Ph(Arc::new(H266RawPH::default()))),
            VVC_AUD_NUT => Some(H266Content::Aud(Arc::new(H266RawAUD::default()))),
            VVC_TRAIL_NUT
            | VVC_STSA_NUT
            | VVC_RADL_NUT
            | VVC_RASL_NUT
            | VVC_IDR_W_RADL
            | VVC_IDR_N_LP
            | VVC_CRA_NUT
            | VVC_GDR_NUT => Some(H266Content::Slice(Arc::new(H266RawSlice::default()))),
            VVC_PREFIX_SEI_NUT | VVC_SUFFIX_SEI_NUT => {
                Some(H266Content::Sei(Arc::new(H266RawSEI::default())))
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
            vps: Default::default(),
            sps: Default::default(),
            // VVC_MAX_PPS_COUNT = 64 > 32: no array Default derive.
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

/// `cbs_h266_unit_types[]` (cbs_h266.c).
pub static FF_CBS_H266_UNIT_TYPES: [CodedBitstreamUnitTypeDescriptor; 14] = [
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_DCI_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawDCI>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_OPI_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawOPI>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_VPS_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawVPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_SPS_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawSPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_PPS_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawPPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_PREFIX_APS_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawAPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_SUFFIX_APS_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawAPS>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_PH_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawPH>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [VVC_AUD_NUT, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<H266RawAUD>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: CBS_UNIT_TYPE_RANGE,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: VVC_TRAIL_NUT,
        range_end: VVC_RASL_NUT,
        content_type: CbsContentType::Complex,
        content_size: std::mem::size_of::<H266RawSlice>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: CBS_UNIT_TYPE_RANGE,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: VVC_IDR_W_RADL,
        range_end: VVC_IDR_N_LP,
        content_type: CbsContentType::Complex,
        content_size: std::mem::size_of::<H266RawSlice>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: CBS_UNIT_TYPE_RANGE,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: VVC_CRA_NUT,
        range_end: VVC_GDR_NUT,
        content_type: CbsContentType::Complex,
        content_size: std::mem::size_of::<H266RawSlice>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 2,
        unit_type_list: [VVC_PREFIX_SEI_NUT, VVC_SUFFIX_SEI_NUT, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::Complex,
        content_size: std::mem::size_of::<H266RawSEI>(),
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

/// `CodedBitstreamType` (cbs_internal.h) — the `ff_cbs_type_h266` vtable.
#[derive(Debug, Clone, Copy)]
pub struct CodedBitstreamType {
    pub codec_id: i32,
    pub priv_data_size: usize,
    pub split_fragment: fn(&mut CodedBitstreamContext, &mut CodedBitstreamFragment, bool) -> Result<(), i32>,
    pub read_unit: fn(&mut CodedBitstreamContext, &mut CodedBitstreamUnit) -> Result<(), i32>,
    pub write_unit: fn(&mut CodedBitstreamContext, &mut CodedBitstreamUnit, &mut PutBitContext) -> Result<(), i32>,
    /// `discarded_unit` (cbs_internal.h).  `ff_cbs_type_h266` does not set
    /// this (C leaves it NULL), so it is `None` here.
    pub discarded_unit: Option<fn(&CodedBitstreamContext, &CodedBitstreamUnit, i32) -> bool>,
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
// Syntax-element macros.  These mirror the C macro pairs in cbs_h266.c /
// cbs_sei.c: each takes a leading `read`/`write` direction token and
// dispatches to the matching helper.  Subscript arguments (trace-only) are
// evaluated and discarded.
// ---------------------------------------------------------------------------

macro_rules! xu {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: u32 = cbs_read_unsigned($ctx, $rw, ($width) as i32, $name, ($rmin) as i64, ($rmax) as i64)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: u32 = $var as u32;
        cbs_write_unsigned($ctx, $rw, ($width) as i32, $name, value, ($rmin) as i64, ($rmax) as i64)?;
    }};
}

macro_rules! xue {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: u32 = ff_cbs_read_ue_golomb($ctx, $rw, $name, ($rmin) as i64, ($rmax) as i64)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: u32 = $var as u32;
        ff_cbs_write_ue_golomb($ctx, $rw, $name, value, ($rmin) as i64, ($rmax) as i64)?;
    }};
}

macro_rules! xi {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: i32 = cbs_read_signed($ctx, $rw, $width, $name, ($rmin) as i32, ($rmax) as i32)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: i32 = $var as i32;
        cbs_write_signed($ctx, $rw, $width, $name, value, ($rmin) as i32, ($rmax) as i32)?;
    }};
}

macro_rules! xse {
    (read, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: i32 = ff_cbs_read_se_golomb($ctx, $rw, $name, ($rmin) as i32, ($rmax) as i32)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr $(, $sub:expr)*) => {{
        let _ = ($($sub),*);
        let value: i32 = $var as i32;
        ff_cbs_write_se_golomb($ctx, $rw, $name, value, ($rmin) as i32, ($rmax) as i32)?;
    }};
}

macro_rules! ub {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = cbs_read_simple_unsigned($ctx, $rw, ($width) as i32, $name)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = $var as u32;
        cbs_write_simple_unsigned($ctx, $rw, ($width) as i32, $name, value)?;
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
        xu!(read, $ctx, $rw, $width, $name, $var, 0, max_uint_bits(($width) as i32))
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        xu!(write, $ctx, $rw, $width, $name, $var, 0, max_uint_bits(($width) as i32))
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

// Sub-structure reference that is &mut in BOTH directions (used for
// ref_pic_lists, whose write path memcpys into rpl_ref_list like the C).
macro_rules! mref_mut {
    ($e:expr) => { &mut $e };
}

// HEADER(name)
macro_rules! header {
    ($ctx:expr, $name:expr) => {
        ff_cbs_trace_header($ctx, $name)
    };
}


// ---------------------------------------------------------------------------
// h2645_parse.h — shared H.264/H.265/H.266 NAL parsing structures.
// ---------------------------------------------------------------------------

/// `H2645NAL`.  C `const uint8_t *data` / `raw_data` become owned
/// `Vec<u8>`; `gb` is not stored (self-referential) — the NAL header is
/// parsed from `data` on demand, and `cbs_h266_read_nal_unit` builds its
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

/// `vvc_parse_nal_header` (h2645_parse.c).  C reads from `nal->gb`
/// (sized to `size_bits`); the header is 16 bits and `size_bits >= 16`
/// whenever it is called (min_size for VVC is 1, but a 2-byte header NAL
/// always has size_bits >= 16 after the trailing-zero strip), so a context
/// over the whole buffer is equivalent.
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

/// `hevc_parse_nal_header` (h2645_parse.c).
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

/// `ff_h2645_packet_split` (h2645_parse.c).  The VVC NAL-header path is
/// included (this module is H.266).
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
            AV_CODEC_ID_VVC => {
                vvc_parse_nal_header(pkt.nals.get_mut(pkt.nb_nals as usize).unwrap())
            }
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
        return type_ == 32 || type_ == 33 || type_ == 34; // HEVC VPS/SPS/PPS
    }
    if codec_id == AV_CODEC_ID_VVC {
        return type_ >= VVC_OPI_NUT && type_ <= VVC_SUFFIX_APS_NUT;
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
// cbs_h2645.c — shared H.264/H.265/H.266 CBS helpers.
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_fragment_add_nals` (cbs_h2645.c).  C shares the fragment
/// or RBSP buffer via AVBufferRef; the Rust port copies the NAL bytes into
/// the unit (identical content).  The `nuh_layer_id > 0` skip is HEVC-only.
pub fn ff_cbs_h2645_fragment_add_nals(
    _ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    packet: &H2645Packet,
) -> Result<(), i32> {
    for nal in &packet.nals[..packet.nb_nals as usize] {
        let mut size = nal.size as usize;

        // The C `codec_id == AV_CODEC_ID_HEVC && nal->nuh_layer_id > 0 && ...`
        // layer skip is HEVC-only; this module is H.266 (codec_id is always
        // AV_CODEC_ID_VVC), so no NAL is ever filtered here.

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

        if ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, unit.r#type, i as i32) {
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
// like the H.266 syntax functions.  For VVC, `ff_cbs_sei_find_type` checks
// `cbs_sei_h274_types` (film-grain / display-orientation / frame-field-
// information) first, then `cbs_sei_common_types`.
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

macro_rules! cbs_sei_decoded_picture_hash_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        let mut c_idx: usize;
        let mut i: usize;
        header!($ctx, "Decoded Picture Hash");
        u!($dir, $ctx, $rw, 8, "dph_sei_hash_type", $current.dph_sei_hash_type, 0, 2);
        flag!($dir, $ctx, $rw, "dph_sei_single_component_flag", $current.dph_sei_single_component_flag);
        ub!($dir, $ctx, $rw, 7, "dph_sei_reserved_zero_7bits", $current.dph_sei_reserved_zero_7bits);
        for c_idx in 0..(if $current.dph_sei_single_component_flag != 0 { 1 } else { 3 }) {
            if $current.dph_sei_hash_type == 0 {
                for i in 0..16usize {
                    us!($dir, $ctx, $rw, 8, "dph_sei_picture_md5[c_idx][i]", $current.dph_sei_picture_md5[c_idx][i], 0x00, 0xff, 2, c_idx, i);
                }
            } else if $current.dph_sei_hash_type == 1 {
                us!($dir, $ctx, $rw, 16, "dph_sei_picture_crc[c_idx]", $current.dph_sei_picture_crc[c_idx], 0x0000, 0xffff, 1, c_idx);
            } else if $current.dph_sei_hash_type == 2 {
                us!($dir, $ctx, $rw, 32, "dph_sei_picture_checksum[c_idx]", $current.dph_sei_picture_checksum[c_idx], 0x00000000, 0xffffffff, 1, c_idx);
            }
        }
        Ok(())
    }};
}

/// `ff_cbs_sei_read_decoded_picture_hash`.
pub fn ff_cbs_sei_read_decoded_picture_hash(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawDecodedPictureHash,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_decoded_picture_hash_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_decoded_picture_hash`.
pub fn ff_cbs_sei_write_decoded_picture_hash(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawDecodedPictureHash,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_decoded_picture_hash_body!(write, ctx, rw, current, state)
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

// == H.274 payloads (cbs_sei_h274_types, checked first for VVC) ==

macro_rules! cbs_sei_film_grain_characteristics_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        let mut c: usize;
        let mut i: usize;
        let mut j: usize;
        header!($ctx, "Film Grain Characteristics");
        flag!($dir, $ctx, $rw, "fg_characteristics_cancel_flag", $current.fg_characteristics_cancel_flag);
        if $current.fg_characteristics_cancel_flag == 0 {
            let mut film_grain_bit_depth = [0i32; 3];
            u!($dir, $ctx, $rw, 2, "fg_model_id", $current.fg_model_id, 0, 1);
            flag!($dir, $ctx, $rw, "fg_separate_colour_description_present_flag", $current.fg_separate_colour_description_present_flag);
            if $current.fg_separate_colour_description_present_flag != 0 {
                ub!($dir, $ctx, $rw, 3, "fg_bit_depth_luma_minus8", $current.fg_bit_depth_luma_minus8);
                ub!($dir, $ctx, $rw, 3, "fg_bit_depth_chroma_minus8", $current.fg_bit_depth_chroma_minus8);
                flag!($dir, $ctx, $rw, "fg_full_range_flag", $current.fg_full_range_flag);
                ub!($dir, $ctx, $rw, 8, "fg_colour_primaries", $current.fg_colour_primaries);
                ub!($dir, $ctx, $rw, 8, "fg_transfer_characteristics", $current.fg_transfer_characteristics);
                ub!($dir, $ctx, $rw, 8, "fg_matrix_coeffs", $current.fg_matrix_coeffs);
            }
            film_grain_bit_depth[0] = $current.fg_bit_depth_luma_minus8 as i32 + 8;
            film_grain_bit_depth[1] = $current.fg_bit_depth_chroma_minus8 as i32 + 8;
            film_grain_bit_depth[2] = film_grain_bit_depth[1];
            u!($dir, $ctx, $rw, 2, "fg_blending_mode_id", $current.fg_blending_mode_id, 0, 1);
            ub!($dir, $ctx, $rw, 4, "fg_log2_scale_factor", $current.fg_log2_scale_factor);
            for c in 0..3usize {
                flags!($dir, $ctx, $rw, "fg_comp_model_present_flag[c]", $current.fg_comp_model_present_flag[c], 1, c);
            }
            for c in 0..3usize {
                if $current.fg_comp_model_present_flag[c] != 0 {
                    ubs!($dir, $ctx, $rw, 8, "fg_num_intensity_intervals_minus1[c]", $current.fg_num_intensity_intervals_minus1[c], 1, c);
                    us!($dir, $ctx, $rw, 3, "fg_num_model_values_minus1[c]", $current.fg_num_model_values_minus1[c], 0, 5, 1, c);
                    for i in 0..=$current.fg_num_intensity_intervals_minus1[c] as usize {
                        ubs!($dir, $ctx, $rw, 8, "fg_intensity_interval_lower_bound[c][i]", $current.fg_intensity_interval_lower_bound[c][i], 2, c, i);
                        ubs!($dir, $ctx, $rw, 8, "fg_intensity_interval_upper_bound[c][i]", $current.fg_intensity_interval_upper_bound[c][i], 2, c, i);
                        for j in 0..=$current.fg_num_model_values_minus1[c] as usize {
                            ses!($dir, $ctx, $rw, "fg_comp_model_value[c][i][j]", $current.fg_comp_model_value[c][i][j],
                                 0 - $current.fg_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1)),
                                 ((1 << film_grain_bit_depth[c]) - 1) - $current.fg_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1)),
                                 3, c, i, j);
                        }
                    }
                }
            }
            flag!($dir, $ctx, $rw, "fg_characteristics_persistence_flag", $current.fg_characteristics_persistence_flag);
        }
        Ok(())
    }};
}

/// `ff_cbs_sei_read_film_grain_characteristics`.
pub fn ff_cbs_sei_read_film_grain_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawFilmGrainCharacteristics,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_film_grain_characteristics_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_film_grain_characteristics`.
pub fn ff_cbs_sei_write_film_grain_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFilmGrainCharacteristics,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_film_grain_characteristics_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_display_orientation_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Display Orientation");
        flag!($dir, $ctx, $rw, "display_orientation_cancel_flag", $current.display_orientation_cancel_flag);
        if $current.display_orientation_cancel_flag == 0 {
            flag!($dir, $ctx, $rw, "display_orientation_persistence_flag", $current.display_orientation_persistence_flag);
            u!($dir, $ctx, $rw, 3, "display_orientation_transform_type", $current.display_orientation_transform_type, 0, 7);
            ub!($dir, $ctx, $rw, 3, "display_orientation_reserved_zero_3bits", $current.display_orientation_reserved_zero_3bits);
        }
        Ok(())
    }};
}

/// `ff_cbs_sei_read_display_orientation`.
pub fn ff_cbs_sei_read_display_orientation(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawDisplayOrientation,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_display_orientation_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_display_orientation`.
pub fn ff_cbs_sei_write_display_orientation(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawDisplayOrientation,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_display_orientation_body!(write, ctx, rw, current, state)
}

macro_rules! cbs_sei_frame_field_information_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $state:ident) => {{
        let _ = $state;
        header!($ctx, "Frame-field information");
        flag!($dir, $ctx, $rw, "ffi_field_pic_flag", $current.ffi_field_pic_flag);
        if $current.ffi_field_pic_flag != 0 {
            flag!($dir, $ctx, $rw, "ffi_bottom_field_flag", $current.ffi_bottom_field_flag);
            flag!($dir, $ctx, $rw, "ffi_pairing_indicated_flag", $current.ffi_pairing_indicated_flag);
            if $current.ffi_pairing_indicated_flag != 0 {
                flag!($dir, $ctx, $rw, "ffi_paired_with_next_field_flag", $current.ffi_paired_with_next_field_flag);
            }
        } else {
            flag!($dir, $ctx, $rw, "ffi_display_fields_from_frame_flag", $current.ffi_display_fields_from_frame_flag);
            if $current.ffi_display_fields_from_frame_flag != 0 {
                flag!($dir, $ctx, $rw, "ffi_top_field_first_flag", $current.ffi_top_field_first_flag);
            }
            u!($dir, $ctx, $rw, 8, "ffi_display_elemental_periods_minus1", $current.ffi_display_elemental_periods_minus1, 0, 0xff);
        }
        u!($dir, $ctx, $rw, 2, "ffi_source_scan_type", $current.ffi_source_scan_type, 0, 3);
        flag!($dir, $ctx, $rw, "ffi_duplicate_flag", $current.ffi_duplicate_flag);
        Ok(())
    }};
}

/// `ff_cbs_sei_read_frame_field_information`.
pub fn ff_cbs_sei_read_frame_field_information(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut SEIRawFrameFieldInformation,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_frame_field_information_body!(read, ctx, rw, current, state)
}

/// `ff_cbs_sei_write_frame_field_information`.
pub fn ff_cbs_sei_write_frame_field_information(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFrameFieldInformation,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    cbs_sei_frame_field_information_body!(write, ctx, rw, current, state)
}

// ---------------------------------------------------------------------------
// cbs_sei.c — message layer.
// ---------------------------------------------------------------------------

/// `cbs_sei_h274_types[]` (cbs_sei.c).  Trailing `type_ == -1` entry is
/// the `SEI_MESSAGE_TYPE_END` sentinel.
pub static CBS_SEI_H274_TYPES: [SEIMessageTypeDescriptor; 4] = [
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_DISPLAY_ORIENTATION, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FRAME_FIELD_INFO, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: -1, prefix: 0, suffix: 0 },
];

/// `cbs_sei_common_types[]` (cbs_sei.c).
pub static CBS_SEI_COMMON_TYPES: [SEIMessageTypeDescriptor; 10] = [
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FILLER_PAYLOAD, prefix: 1, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35, prefix: 1, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_USER_DATA_UNREGISTERED, prefix: 1, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_FRAME_PACKING_ARRANGEMENT, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_DECODED_PICTURE_HASH, prefix: 0, suffix: 1 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT, prefix: 1, suffix: 0 },
    SEIMessageTypeDescriptor { type_: -1, prefix: 0, suffix: 0 },
];

/// `ff_cbs_sei_find_type` (cbs_sei.c).  VVC-only: the codec list is
/// `cbs_sei_h274_types`, then the common list.
pub fn ff_cbs_sei_find_type(
    _ctx: &CodedBitstreamContext,
    payload_type: i32,
) -> Option<SEIMessageTypeDescriptor> {
    for t in CBS_SEI_H274_TYPES.iter() {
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
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => {
            SeiPayload::FilmGrainCharacteristics(SEIRawFilmGrainCharacteristics::default())
        }
        SEI_TYPE_DISPLAY_ORIENTATION => SeiPayload::DisplayOrientation(SEIRawDisplayOrientation::default()),
        SEI_TYPE_FRAME_FIELD_INFO => SeiPayload::FrameFieldInformation(SEIRawFrameFieldInformation::default()),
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
        SEI_TYPE_DECODED_PICTURE_HASH => {
            SeiPayload::DecodedPictureHash(SEIRawDecodedPictureHash::default())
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
        SeiPayload::FilmGrainCharacteristics(p) => {
            ff_cbs_sei_read_film_grain_characteristics(ctx, rw, p, state)
        }
        SeiPayload::DisplayOrientation(p) => ff_cbs_sei_read_display_orientation(ctx, rw, p, state),
        SeiPayload::FrameFieldInformation(p) => {
            ff_cbs_sei_read_frame_field_information(ctx, rw, p, state)
        }
        SeiPayload::FillerPayload(p) => ff_cbs_sei_read_filler_payload(ctx, rw, p, state),
        SeiPayload::UserDataRegistered(p) => ff_cbs_sei_read_user_data_registered(ctx, rw, p, state),
        SeiPayload::UserDataUnregistered(p) => ff_cbs_sei_read_user_data_unregistered(ctx, rw, p, state),
        SeiPayload::FramePackingArrangement(p) => {
            ff_cbs_sei_read_frame_packing_arrangement(ctx, rw, p, state)
        }
        SeiPayload::DecodedPictureHash(p) => ff_cbs_sei_read_decoded_picture_hash(ctx, rw, p, state),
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
        SeiPayload::FilmGrainCharacteristics(p) => {
            ff_cbs_sei_write_film_grain_characteristics(ctx, rw, p, state)
        }
        SeiPayload::DisplayOrientation(p) => ff_cbs_sei_write_display_orientation(ctx, rw, p, state),
        SeiPayload::FrameFieldInformation(p) => {
            ff_cbs_sei_write_frame_field_information(ctx, rw, p, state)
        }
        SeiPayload::FillerPayload(p) => ff_cbs_sei_write_filler_payload(ctx, rw, p, state),
        SeiPayload::UserDataRegistered(p) => ff_cbs_sei_write_user_data_registered(ctx, rw, p, state),
        SeiPayload::UserDataUnregistered(p) => ff_cbs_sei_write_user_data_unregistered(ctx, rw, p, state),
        SeiPayload::FramePackingArrangement(p) => {
            ff_cbs_sei_write_frame_packing_arrangement(ctx, rw, p, state)
        }
        SeiPayload::DecodedPictureHash(p) => ff_cbs_sei_write_decoded_picture_hash(ctx, rw, p, state),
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

/// `cbs_sei_get_message_list` (cbs_sei.c), VVC-only.
fn cbs_sei_get_message_list(unit: &CodedBitstreamUnit) -> Option<&SEIRawMessageList> {
    if unit.r#type != VVC_PREFIX_SEI_NUT && unit.r#type != VVC_SUFFIX_SEI_NUT {
        return None;
    }
    match unit.content.as_ref() {
        Some(H266Content::Sei(sei)) => Some(&sei.message_list),
        _ => None,
    }
}

fn cbs_sei_get_message_list_mut(unit: &mut CodedBitstreamUnit) -> Option<&mut SEIRawMessageList> {
    if unit.r#type != VVC_PREFIX_SEI_NUT && unit.r#type != VVC_SUFFIX_SEI_NUT {
        return None;
    }
    let content = unit.content.as_mut()?;
    let H266Content::Sei(sei) = content else { return None };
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
        VVC_PREFIX_SEI_NUT
    } else {
        VVC_SUFFIX_SEI_NUT
    };
    let highest_vcl_type = VVC_RSV_IRAP_11;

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
            if let Some(H266Content::Sei(sei)) = unit.content.as_mut() {
                if let Some(s) = Arc::get_mut(sei) {
                    s.nal_unit_header = H266RawNALUnitHeader {
                        nal_unit_type: sei_type as u8,
                        nuh_layer_id: 0,
                        nuh_temporal_id_plus1: 1,
                        nuh_reserved_zero_bit: 0,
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
// cbs_h266_syntax_template.c — H.266 syntax-element read/write pairs.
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

// bit_position(rw): get_bits_count (read) / put_bits_count (write).
macro_rules! bit_position {
    (read, $rw:expr) => {
        $rw.get_bits_count()
    };
    (write, $rw:expr) => {
        $rw.put_bits_count()
    };
}

// Direction dispatchers: FUNC(name) in the C template expands to
// cbs_h266_read_name / cbs_h266_write_name (or the ff_cbs_sei_* exports for
// the SEI layer) depending on the inclusion direction.  These macros are
// the Rust equivalent, forwarding all arguments.
macro_rules! cbs_h266_nal_unit_header {
    (read, $($args:tt)*) => { cbs_h266_read_nal_unit_header($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_nal_unit_header($($args)*) };
}
macro_rules! cbs_h266_rbsp_trailing_bits {
    (read, $($args:tt)*) => { cbs_h266_read_rbsp_trailing_bits($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_rbsp_trailing_bits($($args)*) };
}
macro_rules! cbs_h266_byte_alignment {
    (read, $($args:tt)*) => { cbs_h266_read_byte_alignment($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_byte_alignment($($args)*) };
}
macro_rules! cbs_h266_general_constraints_info {
    (read, $($args:tt)*) => { cbs_h266_read_general_constraints_info($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_general_constraints_info($($args)*) };
}
macro_rules! cbs_h266_profile_tier_level {
    (read, $($args:tt)*) => { cbs_h266_read_profile_tier_level($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_profile_tier_level($($args)*) };
}
macro_rules! cbs_h266_vui_parameters {
    (read, $($args:tt)*) => { cbs_h266_read_vui_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_vui_parameters($($args)*) };
}
macro_rules! cbs_h266_vui_parameters_default {
    (read, $($args:tt)*) => { cbs_h266_read_vui_parameters_default($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_vui_parameters_default($($args)*) };
}
macro_rules! cbs_h266_payload_extension {
    (read, $($args:tt)*) => { cbs_h266_read_payload_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_payload_extension($($args)*) };
}
macro_rules! cbs_h266_vui_payload {
    (read, $($args:tt)*) => { cbs_h266_read_vui_payload($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_vui_payload($($args)*) };
}
macro_rules! cbs_h266_extension_data {
    (read, $($args:tt)*) => { cbs_h266_read_extension_data($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_extension_data($($args)*) };
}
macro_rules! cbs_h266_dpb_parameters {
    (read, $($args:tt)*) => { cbs_h266_read_dpb_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_dpb_parameters($($args)*) };
}
macro_rules! cbs_h266_ref_pic_list_struct {
    (read, $($args:tt)*) => { cbs_h266_read_ref_pic_list_struct($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_ref_pic_list_struct($($args)*) };
}
macro_rules! cbs_h266_ref_pic_lists {
    (read, $($args:tt)*) => { cbs_h266_read_ref_pic_lists($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_ref_pic_lists($($args)*) };
}
macro_rules! cbs_h266_general_timing_hrd_parameters {
    (read, $($args:tt)*) => { cbs_h266_read_general_timing_hrd_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_general_timing_hrd_parameters($($args)*) };
}
macro_rules! cbs_h266_sublayer_hrd_parameters {
    (read, $($args:tt)*) => { cbs_h266_read_sublayer_hrd_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_sublayer_hrd_parameters($($args)*) };
}
macro_rules! cbs_h266_ols_timing_hrd_parameters {
    (read, $($args:tt)*) => { cbs_h266_read_ols_timing_hrd_parameters($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_ols_timing_hrd_parameters($($args)*) };
}
macro_rules! cbs_h266_opi {
    (read, $($args:tt)*) => { cbs_h266_read_opi($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_opi($($args)*) };
}
macro_rules! cbs_h266_dci {
    (read, $($args:tt)*) => { cbs_h266_read_dci($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_dci($($args)*) };
}
macro_rules! cbs_h266_vps {
    (read, $($args:tt)*) => { cbs_h266_read_vps($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_vps($($args)*) };
}
macro_rules! cbs_h266_sps_range_extension {
    (read, $($args:tt)*) => { cbs_h266_read_sps_range_extension($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_sps_range_extension($($args)*) };
}
macro_rules! cbs_h266_sps {
    (read, $($args:tt)*) => { cbs_h266_read_sps($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_sps($($args)*) };
}
macro_rules! cbs_h266_pps {
    (read, $($args:tt)*) => { cbs_h266_read_pps($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_pps($($args)*) };
}
macro_rules! cbs_h266_alf_data {
    (read, $($args:tt)*) => { cbs_h266_read_alf_data($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_alf_data($($args)*) };
}
macro_rules! cbs_h266_lmcs_data {
    (read, $($args:tt)*) => { cbs_h266_read_lmcs_data($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_lmcs_data($($args)*) };
}
macro_rules! cbs_h266_scaling_list_data {
    (read, $($args:tt)*) => { cbs_h266_read_scaling_list_data($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_scaling_list_data($($args)*) };
}
macro_rules! cbs_h266_aps {
    (read, $($args:tt)*) => { cbs_h266_read_aps($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_aps($($args)*) };
}
macro_rules! cbs_h266_aud {
    (read, $($args:tt)*) => { cbs_h266_read_aud($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_aud($($args)*) };
}
macro_rules! cbs_h266_pred_weight_table {
    (read, $($args:tt)*) => { cbs_h266_read_pred_weight_table($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_pred_weight_table($($args)*) };
}
macro_rules! cbs_h266_picture_header {
    (read, $($args:tt)*) => { cbs_h266_read_picture_header($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_picture_header($($args)*) };
}
macro_rules! cbs_h266_ph {
    (read, $($args:tt)*) => { cbs_h266_read_ph($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_ph($($args)*) };
}
macro_rules! cbs_h266_slice_header {
    (read, $($args:tt)*) => { cbs_h266_read_slice_header($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_slice_header($($args)*) };
}
macro_rules! cbs_h266_sei {
    (read, $($args:tt)*) => { cbs_h266_read_sei($($args)*) };
    (write, $($args:tt)*) => { cbs_h266_write_sei($($args)*) };
}
macro_rules! cbs_sei_message_list {
    (read, $($args:tt)*) => { ff_cbs_sei_read_message_list($($args)*) };
    (write, $($args:tt)*) => { ff_cbs_sei_write_message_list($($args)*) };
}

macro_rules! cbs_h266_rbsp_trailing_bits_body {
    ($dir:ident, $ctx:ident, $rw:ident) => {{
        fixed!($dir, $ctx, $rw, 1, "rbsp_stop_one_bit", 1);
        while byte_alignment!($dir, $rw) != 0 {
            fixed!($dir, $ctx, $rw, 1, "rbsp_alignment_zero_bit", 0);
        }
        Ok(())
    }};
}

/// `cbs_h266_read_rbsp_trailing_bits`.
pub fn cbs_h266_read_rbsp_trailing_bits(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    cbs_h266_rbsp_trailing_bits_body!(read, ctx, rw)
}

/// `cbs_h266_write_rbsp_trailing_bits`.
pub fn cbs_h266_write_rbsp_trailing_bits(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
) -> Result<(), i32> {
    cbs_h266_rbsp_trailing_bits_body!(write, ctx, rw)
}

macro_rules! cbs_h266_nal_unit_header_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $expected_nal_unit_type:expr) => {{
        fixed!($dir, $ctx, $rw, 1, "forbidden_zero_bit", 0);
        flag!($dir, $ctx, $rw, "nuh_reserved_zero_bit", $current.nuh_reserved_zero_bit);
        u!($dir, $ctx, $rw, 6, "nuh_layer_id", $current.nuh_layer_id, 0, 55);
        if $expected_nal_unit_type >= 0 {
            u!($dir, $ctx, $rw, 5, "nal_unit_type", $current.nal_unit_type, $expected_nal_unit_type, $expected_nal_unit_type);
        } else {
            ub!($dir, $ctx, $rw, 5, "nal_unit_type", $current.nal_unit_type);
        }
        u!($dir, $ctx, $rw, 3, "nuh_temporal_id_plus1", $current.nuh_temporal_id_plus1, 1, 7);
        Ok(())
    }};
}

/// `cbs_h266_read_nal_unit_header`.
pub fn cbs_h266_read_nal_unit_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawNALUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    cbs_h266_nal_unit_header_body!(read, ctx, rw, current, expected_nal_unit_type)
}

/// `cbs_h266_write_nal_unit_header`.
pub fn cbs_h266_write_nal_unit_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawNALUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    cbs_h266_nal_unit_header_body!(write, ctx, rw, current, expected_nal_unit_type)
}

macro_rules! cbs_h266_byte_alignment_body {
    ($dir:ident, $ctx:ident, $rw:ident) => {{
        fixed!($dir, $ctx, $rw, 1, "byte_alignment_bit_equal_to_one", 1);
        while byte_alignment!($dir, $rw) != 0 {
            fixed!($dir, $ctx, $rw, 1, "byte_alignment_bit_equal_to_zero", 0);
        }
        Ok(())
    }};
}

/// `cbs_h266_read_byte_alignment`.
pub fn cbs_h266_read_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    cbs_h266_byte_alignment_body!(read, ctx, rw)
}

/// `cbs_h266_write_byte_alignment`.
pub fn cbs_h266_write_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
) -> Result<(), i32> {
    cbs_h266_byte_alignment_body!(write, ctx, rw)
}

macro_rules! cbs_h266_general_constraints_info_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let num_additional_bits_used: i32;
        flag!($dir, $ctx, $rw, "gci_present_flag", $current.gci_present_flag);
        if $current.gci_present_flag != 0 {
            /* general */
            flag!($dir, $ctx, $rw, "gci_intra_only_constraint_flag", $current.gci_intra_only_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_all_layers_independent_constraint_flag", $current.gci_all_layers_independent_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_one_au_only_constraint_flag", $current.gci_one_au_only_constraint_flag);

            /* picture format */
            u!($dir, $ctx, $rw, 4, "gci_sixteen_minus_max_bitdepth_constraint_idc", $current.gci_sixteen_minus_max_bitdepth_constraint_idc, 0, 8);
            ub!($dir, $ctx, $rw, 2, "gci_three_minus_max_chroma_format_constraint_idc", $current.gci_three_minus_max_chroma_format_constraint_idc);

            /* NAL unit type related */
            flag!($dir, $ctx, $rw, "gci_no_mixed_nalu_types_in_pic_constraint_flag", $current.gci_no_mixed_nalu_types_in_pic_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_trail_constraint_flag", $current.gci_no_trail_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_stsa_constraint_flag", $current.gci_no_stsa_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_rasl_constraint_flag", $current.gci_no_rasl_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_radl_constraint_flag", $current.gci_no_radl_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_idr_constraint_flag", $current.gci_no_idr_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_cra_constraint_flag", $current.gci_no_cra_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_gdr_constraint_flag", $current.gci_no_gdr_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_aps_constraint_flag", $current.gci_no_aps_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_idr_rpl_constraint_flag", $current.gci_no_idr_rpl_constraint_flag);

            /* tile, slice, subpicture partitioning */
            flag!($dir, $ctx, $rw, "gci_one_tile_per_pic_constraint_flag", $current.gci_one_tile_per_pic_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_pic_header_in_slice_header_constraint_flag", $current.gci_pic_header_in_slice_header_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_one_slice_per_pic_constraint_flag", $current.gci_one_slice_per_pic_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_rectangular_slice_constraint_flag", $current.gci_no_rectangular_slice_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_one_slice_per_subpic_constraint_flag", $current.gci_one_slice_per_subpic_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_subpic_info_constraint_flag", $current.gci_no_subpic_info_constraint_flag);

            /* CTU and block partitioning */
            ub!($dir, $ctx, $rw, 2, "gci_three_minus_max_log2_ctu_size_constraint_idc", $current.gci_three_minus_max_log2_ctu_size_constraint_idc);
            flag!($dir, $ctx, $rw, "gci_no_partition_constraints_override_constraint_flag", $current.gci_no_partition_constraints_override_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_mtt_constraint_flag", $current.gci_no_mtt_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_qtbtt_dual_tree_intra_constraint_flag", $current.gci_no_qtbtt_dual_tree_intra_constraint_flag);

            /* intra */
            flag!($dir, $ctx, $rw, "gci_no_palette_constraint_flag", $current.gci_no_palette_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_ibc_constraint_flag", $current.gci_no_ibc_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_isp_constraint_flag", $current.gci_no_isp_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_mrl_constraint_flag", $current.gci_no_mrl_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_mip_constraint_flag", $current.gci_no_mip_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_cclm_constraint_flag", $current.gci_no_cclm_constraint_flag);

            /* inter */
            flag!($dir, $ctx, $rw, "gci_no_ref_pic_resampling_constraint_flag", $current.gci_no_ref_pic_resampling_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_res_change_in_clvs_constraint_flag", $current.gci_no_res_change_in_clvs_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_weighted_prediction_constraint_flag", $current.gci_no_weighted_prediction_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_ref_wraparound_constraint_flag", $current.gci_no_ref_wraparound_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_temporal_mvp_constraint_flag", $current.gci_no_temporal_mvp_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_sbtmvp_constraint_flag", $current.gci_no_sbtmvp_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_amvr_constraint_flag", $current.gci_no_amvr_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_bdof_constraint_flag", $current.gci_no_bdof_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_smvd_constraint_flag", $current.gci_no_smvd_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_dmvr_constraint_flag", $current.gci_no_dmvr_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_mmvd_constraint_flag", $current.gci_no_mmvd_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_affine_motion_constraint_flag", $current.gci_no_affine_motion_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_prof_constraint_flag", $current.gci_no_prof_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_bcw_constraint_flag", $current.gci_no_bcw_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_ciip_constraint_flag", $current.gci_no_ciip_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_gpm_constraint_flag", $current.gci_no_gpm_constraint_flag);

            /* transform, quantization, residual */
            flag!($dir, $ctx, $rw, "gci_no_luma_transform_size_64_constraint_flag", $current.gci_no_luma_transform_size_64_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_transform_skip_constraint_flag", $current.gci_no_transform_skip_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_bdpcm_constraint_flag", $current.gci_no_bdpcm_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_mts_constraint_flag", $current.gci_no_mts_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_lfnst_constraint_flag", $current.gci_no_lfnst_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_joint_cbcr_constraint_flag", $current.gci_no_joint_cbcr_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_sbt_constraint_flag", $current.gci_no_sbt_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_act_constraint_flag", $current.gci_no_act_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_explicit_scaling_list_constraint_flag", $current.gci_no_explicit_scaling_list_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_dep_quant_constraint_flag", $current.gci_no_dep_quant_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_sign_data_hiding_constraint_flag", $current.gci_no_sign_data_hiding_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_cu_qp_delta_constraint_flag", $current.gci_no_cu_qp_delta_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_chroma_qp_offset_constraint_flag", $current.gci_no_chroma_qp_offset_constraint_flag);

            /* loop filter */
            flag!($dir, $ctx, $rw, "gci_no_sao_constraint_flag", $current.gci_no_sao_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_alf_constraint_flag", $current.gci_no_alf_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_ccalf_constraint_flag", $current.gci_no_ccalf_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_lmcs_constraint_flag", $current.gci_no_lmcs_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_ladf_constraint_flag", $current.gci_no_ladf_constraint_flag);
            flag!($dir, $ctx, $rw, "gci_no_virtual_boundaries_constraint_flag", $current.gci_no_virtual_boundaries_constraint_flag);
            ub!($dir, $ctx, $rw, 8, "gci_num_additional_bits", $current.gci_num_additional_bits);
            if $current.gci_num_additional_bits > 5 {
                flag!($dir, $ctx, $rw, "gci_all_rap_pictures_constraint_flag", $current.gci_all_rap_pictures_constraint_flag);
                flag!($dir, $ctx, $rw, "gci_no_extended_precision_processing_constraint_flag", $current.gci_no_extended_precision_processing_constraint_flag);
                flag!($dir, $ctx, $rw, "gci_no_ts_residual_coding_rice_constraint_flag", $current.gci_no_ts_residual_coding_rice_constraint_flag);
                flag!($dir, $ctx, $rw, "gci_no_rrc_rice_extension_constraint_flag", $current.gci_no_rrc_rice_extension_constraint_flag);
                flag!($dir, $ctx, $rw, "gci_no_persistent_rice_adaptation_constraint_flag", $current.gci_no_persistent_rice_adaptation_constraint_flag);
                flag!($dir, $ctx, $rw, "gci_no_reverse_last_sig_coeff_constraint_flag", $current.gci_no_reverse_last_sig_coeff_constraint_flag);
                num_additional_bits_used = 6;
            } else {
                infer!($dir, $current.gci_all_rap_pictures_constraint_flag, 0);
                infer!($dir, $current.gci_no_extended_precision_processing_constraint_flag, 0);
                infer!($dir, $current.gci_no_ts_residual_coding_rice_constraint_flag, 0);
                infer!($dir, $current.gci_no_rrc_rice_extension_constraint_flag, 0);
                infer!($dir, $current.gci_no_persistent_rice_adaptation_constraint_flag, 0);
                infer!($dir, $current.gci_no_reverse_last_sig_coeff_constraint_flag, 0);
                num_additional_bits_used = 0;
            }

            for i in 0..($current.gci_num_additional_bits as i32 - num_additional_bits_used) {
                flags!($dir, $ctx, $rw, "gci_reserved_bit[i]", $current.gci_reserved_bit[i as usize], 1, i);
            }
        }
        while byte_alignment!($dir, $rw) != 0 {
            fixed!($dir, $ctx, $rw, 1, "gci_alignment_zero_bit", 0);
        }
        Ok(())
    }};
}

/// `cbs_h266_read_general_constraints_info`.
pub fn cbs_h266_read_general_constraints_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266GeneralConstraintsInfo,
) -> Result<(), i32> {
    cbs_h266_general_constraints_info_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_general_constraints_info`.
pub fn cbs_h266_write_general_constraints_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266GeneralConstraintsInfo,
) -> Result<(), i32> {
    cbs_h266_general_constraints_info_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_profile_tier_level_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $profile_tier_present_flag:expr, $max_num_sub_layers_minus1:expr) => {{
        let mut i: i32;
        if $profile_tier_present_flag != 0 {
            ub!($dir, $ctx, $rw, 7, "general_profile_idc", $current.general_profile_idc);
            flag!($dir, $ctx, $rw, "general_tier_flag", $current.general_tier_flag);
        }
        ub!($dir, $ctx, $rw, 8, "general_level_idc", $current.general_level_idc);
        flag!($dir, $ctx, $rw, "ptl_frame_only_constraint_flag", $current.ptl_frame_only_constraint_flag);
        flag!($dir, $ctx, $rw, "ptl_multilayer_enabled_flag", $current.ptl_multilayer_enabled_flag);
        if $profile_tier_present_flag != 0 {
            cbs_h266_general_constraints_info!($dir, $ctx, $rw, mref!($dir, $current.general_constraints_info))?;
        }
        i = $max_num_sub_layers_minus1 - 1;
        while i >= 0 {
            flags!($dir, $ctx, $rw, "ptl_sublayer_level_present_flag[i]", $current.ptl_sublayer_level_present_flag[i as usize], 1, i);
            i -= 1;
        }
        while byte_alignment!($dir, $rw) != 0 {
            flag!($dir, $ctx, $rw, "ptl_reserved_zero_bit", $current.ptl_reserved_zero_bit);
        }
        i = $max_num_sub_layers_minus1 - 1;
        while i >= 0 {
            if $current.ptl_sublayer_level_present_flag[i as usize] != 0 {
                ubs!($dir, $ctx, $rw, 8, "sublayer_level_idc[i]", $current.sublayer_level_idc[i as usize], 1, i);
            }
            i -= 1;
        }
        if $profile_tier_present_flag != 0 {
            ub!($dir, $ctx, $rw, 8, "ptl_num_sub_profiles", $current.ptl_num_sub_profiles);
            for i in 0..$current.ptl_num_sub_profiles as usize {
                ubs!($dir, $ctx, $rw, 32, "general_sub_profile_idc[i]", $current.general_sub_profile_idc[i], 1, i);
            }
        }
        Ok(())
    }};
}

/// `cbs_h266_read_profile_tier_level`.
pub fn cbs_h266_read_profile_tier_level(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawProfileTierLevel,
    profile_tier_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    cbs_h266_profile_tier_level_body!(read, ctx, rw, current, profile_tier_present_flag, max_num_sub_layers_minus1)
}

/// `cbs_h266_write_profile_tier_level`.
pub fn cbs_h266_write_profile_tier_level(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawProfileTierLevel,
    profile_tier_present_flag: i32,
    max_num_sub_layers_minus1: i32,
) -> Result<(), i32> {
    cbs_h266_profile_tier_level_body!(write, ctx, rw, current, profile_tier_present_flag, max_num_sub_layers_minus1)
}

macro_rules! cbs_h266_vui_parameters_default_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        // defined in D.8
        infer!($dir, $current.vui_progressive_source_flag, 0);
        infer!($dir, $current.vui_interlaced_source_flag, 0);
        infer!($dir, $current.vui_non_packed_constraint_flag, 0);
        infer!($dir, $current.vui_non_projected_constraint_flag, 0);
        infer!($dir, $current.vui_aspect_ratio_constant_flag, 0);
        infer!($dir, $current.vui_aspect_ratio_idc, 0);
        infer!($dir, $current.vui_overscan_info_present_flag, 0);
        infer!($dir, $current.vui_colour_primaries, 2);
        infer!($dir, $current.vui_transfer_characteristics, 2);
        infer!($dir, $current.vui_matrix_coeffs, 2);
        infer!($dir, $current.vui_full_range_flag, 0);
        infer!($dir, $current.vui_chroma_sample_loc_type_frame, 6);
        infer!($dir, $current.vui_chroma_sample_loc_type_top_field, 6);
        infer!($dir, $current.vui_chroma_sample_loc_type_bottom_field, 6);
        Ok(())
    }};
}

/// `cbs_h266_read_vui_parameters_default`.
pub fn cbs_h266_read_vui_parameters_default(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVUI,
) -> Result<(), i32> {
    cbs_h266_vui_parameters_default_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_vui_parameters_default`.
pub fn cbs_h266_write_vui_parameters_default(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawVUI,
) -> Result<(), i32> {
    cbs_h266_vui_parameters_default_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_vui_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $chroma_format_idc:expr) => {{
        flag!($dir, $ctx, $rw, "vui_progressive_source_flag", $current.vui_progressive_source_flag);
        flag!($dir, $ctx, $rw, "vui_interlaced_source_flag", $current.vui_interlaced_source_flag);
        flag!($dir, $ctx, $rw, "vui_non_packed_constraint_flag", $current.vui_non_packed_constraint_flag);
        flag!($dir, $ctx, $rw, "vui_non_projected_constraint_flag", $current.vui_non_projected_constraint_flag);
        flag!($dir, $ctx, $rw, "vui_aspect_ratio_info_present_flag", $current.vui_aspect_ratio_info_present_flag);
        if $current.vui_aspect_ratio_info_present_flag != 0 {
            flag!($dir, $ctx, $rw, "vui_aspect_ratio_constant_flag", $current.vui_aspect_ratio_constant_flag);
            ub!($dir, $ctx, $rw, 8, "vui_aspect_ratio_idc", $current.vui_aspect_ratio_idc);
            if $current.vui_aspect_ratio_idc == 255 {
                ub!($dir, $ctx, $rw, 16, "vui_sar_width", $current.vui_sar_width);
                ub!($dir, $ctx, $rw, 16, "vui_sar_height", $current.vui_sar_height);
            }
        } else {
            infer!($dir, $current.vui_aspect_ratio_constant_flag, 0);
            infer!($dir, $current.vui_aspect_ratio_idc, 0);
        }
        flag!($dir, $ctx, $rw, "vui_overscan_info_present_flag", $current.vui_overscan_info_present_flag);
        if $current.vui_overscan_info_present_flag != 0 {
            flag!($dir, $ctx, $rw, "vui_overscan_appropriate_flag", $current.vui_overscan_appropriate_flag);
        }
        flag!($dir, $ctx, $rw, "vui_colour_description_present_flag", $current.vui_colour_description_present_flag);
        if $current.vui_colour_description_present_flag != 0 {
            ub!($dir, $ctx, $rw, 8, "vui_colour_primaries", $current.vui_colour_primaries);
            av_log_debug!("vui_colour_primaries == {} \n", $current.vui_colour_primaries);
            ub!($dir, $ctx, $rw, 8, "vui_transfer_characteristics", $current.vui_transfer_characteristics);
            av_log_debug!("vui_transfer_characteristics == {} \n", $current.vui_transfer_characteristics);
            ub!($dir, $ctx, $rw, 8, "vui_matrix_coeffs", $current.vui_matrix_coeffs);
            av_log_debug!("vui_matrix_coeffs == {} \n", $current.vui_matrix_coeffs);
            flag!($dir, $ctx, $rw, "vui_full_range_flag", $current.vui_full_range_flag);
        } else {
            infer!($dir, $current.vui_colour_primaries, 2);
            infer!($dir, $current.vui_transfer_characteristics, 2);
            infer!($dir, $current.vui_matrix_coeffs, 2);
            infer!($dir, $current.vui_full_range_flag, 0);
        }
        flag!($dir, $ctx, $rw, "vui_chroma_loc_info_present_flag", $current.vui_chroma_loc_info_present_flag);
        if $chroma_format_idc != 1 && $current.vui_chroma_loc_info_present_flag != 0 {
            av_log_error!("chroma_format_idc == {}, vui_chroma_loc_info_present_flag can't not be true", $chroma_format_idc);
            return Err(AVERROR_INVALIDDATA);
        }
        if $current.vui_chroma_loc_info_present_flag != 0 {
            if $current.vui_progressive_source_flag != 0 && $current.vui_interlaced_source_flag == 0 {
                ue!($dir, $ctx, $rw, "vui_chroma_sample_loc_type_frame", $current.vui_chroma_sample_loc_type_frame, 0, 6);
            } else {
                ue!($dir, $ctx, $rw, "vui_chroma_sample_loc_type_top_field", $current.vui_chroma_sample_loc_type_top_field, 0, 6);
                ue!($dir, $ctx, $rw, "vui_chroma_sample_loc_type_bottom_field", $current.vui_chroma_sample_loc_type_bottom_field, 0, 6);
            }
        } else {
            if $chroma_format_idc == 1 {
                infer!($dir, $current.vui_chroma_sample_loc_type_frame, 6);
                infer!($dir, $current.vui_chroma_sample_loc_type_top_field, $current.vui_chroma_sample_loc_type_frame);
                infer!($dir, $current.vui_chroma_sample_loc_type_bottom_field, $current.vui_chroma_sample_loc_type_frame);
            }
        }
        Ok(())
    }};
}

/// `cbs_h266_read_vui_parameters`.
pub fn cbs_h266_read_vui_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVUI,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    cbs_h266_vui_parameters_body!(read, ctx, rw, current, chroma_format_idc)
}

/// `cbs_h266_write_vui_parameters`.
pub fn cbs_h266_write_vui_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawVUI,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    cbs_h266_vui_parameters_body!(write, ctx, rw, current, chroma_format_idc)
}

macro_rules! cbs_h266_payload_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $payload_size:expr, $cur_pos:expr) => {{
        let mut byte_length: usize;
        let mut k: usize;
        if_read!($dir, {
            let mut bits_left: i32;
            let mut payload_zero_bits: i32;

            if !ff_cbs_h2645_payload_extension_present($rw, $payload_size, $cur_pos) {
                return Ok(());
            }

            bits_left = 8 * $payload_size as i32 - $cur_pos;
            let mut tmp = *$rw;
            if bits_left > 8 {
                tmp.skip_bits_long(bits_left - 8);
            }
            payload_zero_bits = tmp.get_bits(bits_left.min(8)) as i32;
            if payload_zero_bits == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            payload_zero_bits = ff_ctz_u8(payload_zero_bits as u8);
            $current.bit_length = (bits_left - payload_zero_bits - 1) as usize;
            // allocate(current->data, (current->bit_length + 7) / 8)
            $current.data = vec![0u8; ($current.bit_length + 7) / 8];
        });

        byte_length = ($current.bit_length + 7) / 8;
        if_write!($dir, {
            // C dereferences current->data without a check (UB if unset);
            // the safe port rejects a short buffer instead of panicking.
            if $current.data.len() < byte_length {
                av_log_error!("reserved_payload_extension_data must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
        });
        for k in 0..byte_length {
            let length = ($current.bit_length as i32 - k as i32 * 8).min(8);
            xu!($dir, $ctx, $rw, length, "reserved_payload_extension_data", $current.data[k], 0, max_uint_bits(length), 0);
        }

        Ok(())
    }};
}

/// `cbs_h266_read_payload_extension`.
pub fn cbs_h266_read_payload_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawExtensionData,
    payload_size: u32,
    cur_pos: i32,
) -> Result<(), i32> {
    cbs_h266_payload_extension_body!(read, ctx, rw, current, payload_size, cur_pos)
}

/// `cbs_h266_write_payload_extension`.
pub fn cbs_h266_write_payload_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawExtensionData,
    payload_size: u32,
    cur_pos: i32,
) -> Result<(), i32> {
    cbs_h266_payload_extension_body!(write, ctx, rw, current, payload_size, cur_pos)
}

macro_rules! cbs_h266_vui_payload_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $vui_payload_size:expr, $chroma_format_idc:expr) => {{
        let mut start_position: i32;
        let mut current_position: i32;
        start_position = bit_position!($dir, $rw);
        cbs_h266_vui_parameters!($dir, $ctx, $rw, $current, $chroma_format_idc)?;
        current_position = bit_position!($dir, $rw) - start_position;

        if current_position < 8 * $vui_payload_size as i32 {
            cbs_h266_payload_extension!($dir, $ctx, $rw, mref!($dir, $current.extension_data), $vui_payload_size as u32, current_position)?;
            fixed!($dir, $ctx, $rw, 1, "vui_payload_bit_equal_to_one", 1);
            while byte_alignment!($dir, $rw) != 0 {
                fixed!($dir, $ctx, $rw, 1, "vui_payload_bit_equal_to_zero", 0);
            }
        }
        Ok(())
    }};
}

/// `cbs_h266_read_vui_payload`.
pub fn cbs_h266_read_vui_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVUI,
    vui_payload_size: u16,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    cbs_h266_vui_payload_body!(read, ctx, rw, current, vui_payload_size, chroma_format_idc)
}

/// `cbs_h266_write_vui_payload`.
pub fn cbs_h266_write_vui_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawVUI,
    vui_payload_size: u16,
    chroma_format_idc: u8,
) -> Result<(), i32> {
    cbs_h266_vui_payload_body!(write, ctx, rw, current, vui_payload_size, chroma_format_idc)
}

macro_rules! cbs_h266_extension_data_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut k: usize;
        if_read!($dir, {
            let start = *$rw;
            let mut bit: u8;
            k = 0;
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
                    xu!($dir, $ctx, $rw, 1, "extension_data", bit, 0, 1, 0);
                    $current.data[k / 8] |= bit << (7 - k % 8);
                }
            }
        });
        if_write!($dir, {
            // C dereferences current->data without a check (UB if unset);
            // the safe port rejects a short buffer instead of panicking.
            if $current.data.len() < ($current.bit_length + 7) / 8 {
                av_log_error!("extension_data must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            for k in 0..$current.bit_length {
                let bit = ($current.data[k / 8] >> (7 - k % 8)) & 1;
                xu!($dir, $ctx, $rw, 1, "extension_data", bit, 0, 1, 0);
            }
        });
        Ok(())
    }};
}

/// `cbs_h266_read_extension_data`.
pub fn cbs_h266_read_extension_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawExtensionData,
) -> Result<(), i32> {
    cbs_h266_extension_data_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_extension_data`.
pub fn cbs_h266_write_extension_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawExtensionData,
) -> Result<(), i32> {
    cbs_h266_extension_data_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_dpb_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $max_sublayers_minus1:expr, $sublayer_info_flag:expr) => {{
        let mut i: i32;
        i = if $sublayer_info_flag != 0 { 0 } else { $max_sublayers_minus1 as i32 };
        while i <= $max_sublayers_minus1 as i32 {
            ues!($dir, $ctx, $rw, "dpb_max_dec_pic_buffering_minus1[i]", $current.dpb_max_dec_pic_buffering_minus1[i as usize], 0, VVC_MAX_DPB_SIZE as i64 - 1, 1, i);
            ues!($dir, $ctx, $rw, "dpb_max_num_reorder_pics[i]", $current.dpb_max_num_reorder_pics[i as usize], 0, $current.dpb_max_dec_pic_buffering_minus1[i as usize], 1, i);
            ues!($dir, $ctx, $rw, "dpb_max_latency_increase_plus1[i]", $current.dpb_max_latency_increase_plus1[i as usize], 0, u32::MAX as i64 - 1, 1, i);
            i += 1;
        }
        Ok(())
    }};
}

/// `cbs_h266_read_dpb_parameters`.
pub fn cbs_h266_read_dpb_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266DpbParameters,
    max_sublayers_minus1: u8,
    sublayer_info_flag: u8,
) -> Result<(), i32> {
    cbs_h266_dpb_parameters_body!(read, ctx, rw, current, max_sublayers_minus1, sublayer_info_flag)
}

/// `cbs_h266_write_dpb_parameters`.
pub fn cbs_h266_write_dpb_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266DpbParameters,
    max_sublayers_minus1: u8,
    sublayer_info_flag: u8,
) -> Result<(), i32> {
    cbs_h266_dpb_parameters_body!(write, ctx, rw, current, max_sublayers_minus1, sublayer_info_flag)
}

macro_rules! cbs_h266_ref_pic_list_struct_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $list_idx:expr, $rpls_idx:expr, $sps:expr) => {{
        let mut i: i32;
        let mut j: i32;
        let mut general_layer_idx: i32 = -1;
        let mut num_direct_ref_layers: i32 = 0;
        let h266 = &$ctx.priv_data;
        let vps = h266.vps[$sps.sps_video_parameter_set_id as usize].clone();
        let Some(vps) = vps else {
            av_log_error!("VPS id {} not available.\n", $sps.sps_video_parameter_set_id);
            return Err(AVERROR_INVALIDDATA);
        };
        // 7.4.3.3 (29)
        i = 0;
        while i <= vps.vps_max_layers_minus1 as i32 {
            if $sps.nal_unit_header.nuh_layer_id == vps.vps_layer_id[i as usize] {
                general_layer_idx = i;
                break;
            }
            i += 1;
        }
        if general_layer_idx < 0 {
            av_log_error!("vps_layer_id {} not available.\n", $sps.nal_unit_header.nuh_layer_id);
            return Err(AVERROR_INVALIDDATA);
        }
        // 7.4.3.3 (28)
        j = 0;
        while j <= vps.vps_max_layers_minus1 as i32 {
            if vps.vps_direct_ref_layer_flag[general_layer_idx as usize][j as usize] != 0 {
                num_direct_ref_layers += 1;
            }
            j += 1;
        }

        ue!($dir, $ctx, $rw, "num_ref_entries", $current.num_ref_entries, 0, VVC_MAX_REF_ENTRIES as i64);
        if $sps.sps_long_term_ref_pics_flag != 0
            && $rpls_idx < $sps.sps_num_ref_pic_lists[$list_idx as usize]
            && $current.num_ref_entries > 0
        {
            flag!($dir, $ctx, $rw, "ltrp_in_header_flag", $current.ltrp_in_header_flag);
        }
        if $sps.sps_long_term_ref_pics_flag != 0
            && $rpls_idx == $sps.sps_num_ref_pic_lists[$list_idx as usize]
        {
            infer!($dir, $current.ltrp_in_header_flag, 1);
        }
        i = 0;
        j = 0;
        while i < $current.num_ref_entries as i32 {
            if $sps.sps_inter_layer_prediction_enabled_flag != 0 {
                flags!($dir, $ctx, $rw, "inter_layer_ref_pic_flag[i]", $current.inter_layer_ref_pic_flag[i as usize], 1, i);
            } else {
                infer!($dir, $current.inter_layer_ref_pic_flag[i as usize], 0);
            }

            if $current.inter_layer_ref_pic_flag[i as usize] == 0 {
                if $sps.sps_long_term_ref_pics_flag != 0 {
                    flags!($dir, $ctx, $rw, "st_ref_pic_flag[i]", $current.st_ref_pic_flag[i as usize], 1, i);
                } else {
                    infer!($dir, $current.st_ref_pic_flag[i as usize], 1);
                }
                if $current.st_ref_pic_flag[i as usize] != 0 {
                    let mut abs_delta_poc_st: i32;
                    ues!($dir, $ctx, $rw, "abs_delta_poc_st[i]", $current.abs_delta_poc_st[i as usize], 0, max_uint_bits(15), 1, i);
                    if ($sps.sps_weighted_pred_flag != 0 || $sps.sps_weighted_bipred_flag != 0) && i != 0 {
                        abs_delta_poc_st = $current.abs_delta_poc_st[i as usize] as i32;
                    } else {
                        abs_delta_poc_st = $current.abs_delta_poc_st[i as usize] as i32 + 1;
                    }
                    if abs_delta_poc_st > 0 {
                        flags!($dir, $ctx, $rw, "strp_entry_sign_flag[i]", $current.strp_entry_sign_flag[i as usize], 1, i);
                    }
                } else {
                    if $current.ltrp_in_header_flag == 0 {
                        let bits: u8 = $sps.sps_log2_max_pic_order_cnt_lsb_minus4 + 4;
                        ubs!($dir, $ctx, $rw, bits, "rpls_poc_lsb_lt[j]", $current.rpls_poc_lsb_lt[j as usize], 1, j);
                        j += 1;
                    }
                }
            } else {
                if num_direct_ref_layers == 0 {
                    av_log_error!("num_direct_ref_layers needs > 0.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
                ues!($dir, $ctx, $rw, "ilrp_idx[i]", $current.ilrp_idx[i as usize], 0, num_direct_ref_layers as i64 - 1, 1, i);
            }
            i += 1;
        }
        Ok(())
    }};
}

/// `cbs_h266_read_ref_pic_list_struct`.
pub fn cbs_h266_read_ref_pic_list_struct(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RefPicListStruct,
    list_idx: u8,
    rpls_idx: u8,
    sps: &H266RawSPS,
) -> Result<(), i32> {
    cbs_h266_ref_pic_list_struct_body!(read, ctx, rw, current, list_idx, rpls_idx, sps)
}

/// `cbs_h266_write_ref_pic_list_struct`.
pub fn cbs_h266_write_ref_pic_list_struct(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RefPicListStruct,
    list_idx: u8,
    rpls_idx: u8,
    sps: &H266RawSPS,
) -> Result<(), i32> {
    cbs_h266_ref_pic_list_struct_body!(write, ctx, rw, current, list_idx, rpls_idx, sps)
}

macro_rules! cbs_h266_ref_pic_lists_body {
    ($dir:ident, $ctx:ident, $rw:ident, $sps:expr, $pps:expr, $current:ident) => {{
        let mut i: i32;
        let mut j: i32;
        let mut num_ltrp_entries: i32;
        for i in 0..2 {
            if $sps.sps_num_ref_pic_lists[i] > 0
                && (i == 0 || (i == 1 && $pps.pps_rpl1_idx_present_flag != 0))
            {
                flags!($dir, $ctx, $rw, "rpl_sps_flag[i]", $current.rpl_sps_flag[i], 1, i);
            } else {
                if $sps.sps_num_ref_pic_lists[i] == 0 {
                    infer!($dir, $current.rpl_sps_flag[i], 0);
                } else {
                    if $pps.pps_rpl1_idx_present_flag == 0 && i == 1 {
                        infer!($dir, $current.rpl_sps_flag[1], $current.rpl_sps_flag[0]);
                    }
                }
            }
            if $current.rpl_sps_flag[i] != 0 {
                if $sps.sps_num_ref_pic_lists[i] > 1
                    && (i == 0 || (i == 1 && $pps.pps_rpl1_idx_present_flag != 0))
                {
                    let bits: u8 = ceil_log2($sps.sps_num_ref_pic_lists[i] as u32) as u8;
                    us!($dir, $ctx, $rw, bits, "rpl_idx[i]", $current.rpl_idx[i], 0, $sps.sps_num_ref_pic_lists[i] as i64 - 1, 1, i);
                } else if $sps.sps_num_ref_pic_lists[i] == 1 {
                    infer!($dir, $current.rpl_idx[i], 0);
                } else if i == 1 && $pps.pps_rpl1_idx_present_flag == 0 {
                    infer!($dir, $current.rpl_idx[1], $current.rpl_idx[0]);
                } else {
                    // how to handle this? or never happpend?
                    av_log_error!("can't infer the rpl_idx[i]\n");
                    return Err(AVERROR_PATCHWELCOME);
                }
                // memcpy(&current->rpl_ref_list[i], &sps->sps_ref_pic_list_struct[i][current->rpl_idx[i]], sizeof(...))
                $current.rpl_ref_list[i] = $sps.sps_ref_pic_list_struct[i][$current.rpl_idx[i] as usize].clone();
            } else {
                cbs_h266_ref_pic_list_struct!($dir, $ctx, $rw, mref!($dir, $current.rpl_ref_list[i]), i as u8, $sps.sps_num_ref_pic_lists[i], $sps)?;
            }
            let ref_list = &$current.rpl_ref_list[i];

            num_ltrp_entries = 0;
            for k in 0..ref_list.num_ref_entries as usize {
                if ref_list.inter_layer_ref_pic_flag[k] == 0 {
                    if ref_list.st_ref_pic_flag[k] == 0 {
                        num_ltrp_entries += 1;
                    }
                }
            }

            for j in 0..num_ltrp_entries as usize {
                if ref_list.ltrp_in_header_flag != 0 {
                    ubs!($dir, $ctx, $rw, $sps.sps_log2_max_pic_order_cnt_lsb_minus4 + 4, "poc_lsb_lt[i][j]", $current.poc_lsb_lt[i][j], 2, i, j);
                }
                flags!($dir, $ctx, $rw, "delta_poc_msb_cycle_present_flag[i][j]", $current.delta_poc_msb_cycle_present_flag[i][j], 2, i, j);
                if $current.delta_poc_msb_cycle_present_flag[i][j] != 0 {
                    let max: u32 = 1 << (32 - $sps.sps_log2_max_pic_order_cnt_lsb_minus4 as i32 - 4);
                    ues!($dir, $ctx, $rw, "delta_poc_msb_cycle_lt[i][j]", $current.delta_poc_msb_cycle_lt[i][j], 0, max, 2, i, j);
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h266_read_ref_pic_lists`.
pub fn cbs_h266_read_ref_pic_lists(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    sps: &H266RawSPS,
    pps: &H266RawPPS,
    current: &mut H266RefPicLists,
) -> Result<(), i32> {
    cbs_h266_ref_pic_lists_body!(read, ctx, rw, sps, pps, current)
}

/// `cbs_h266_write_ref_pic_lists`.
pub fn cbs_h266_write_ref_pic_lists(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    sps: &H266RawSPS,
    pps: &H266RawPPS,
    current: &mut H266RefPicLists,
) -> Result<(), i32> {
    cbs_h266_ref_pic_lists_body!(write, ctx, rw, sps, pps, current)
}

macro_rules! cbs_h266_general_timing_hrd_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        ub!($dir, $ctx, $rw, 32, "num_units_in_tick", $current.num_units_in_tick);
        u!($dir, $ctx, $rw, 32, "time_scale", $current.time_scale, 1, max_uint_bits(32));
        flag!($dir, $ctx, $rw, "general_nal_hrd_params_present_flag", $current.general_nal_hrd_params_present_flag);
        flag!($dir, $ctx, $rw, "general_vcl_hrd_params_present_flag", $current.general_vcl_hrd_params_present_flag);

        if $current.general_nal_hrd_params_present_flag != 0 || $current.general_vcl_hrd_params_present_flag != 0 {
            flag!($dir, $ctx, $rw, "general_same_pic_timing_in_all_ols_flag", $current.general_same_pic_timing_in_all_ols_flag);
            flag!($dir, $ctx, $rw, "general_du_hrd_params_present_flag", $current.general_du_hrd_params_present_flag);
            if $current.general_du_hrd_params_present_flag != 0 {
                ub!($dir, $ctx, $rw, 8, "tick_divisor_minus2", $current.tick_divisor_minus2);
            }
            ub!($dir, $ctx, $rw, 4, "bit_rate_scale", $current.bit_rate_scale);
            ub!($dir, $ctx, $rw, 4, "cpb_size_scale", $current.cpb_size_scale);
            if $current.general_du_hrd_params_present_flag != 0 {
                ub!($dir, $ctx, $rw, 4, "cpb_size_du_scale", $current.cpb_size_du_scale);
            }
            ue!($dir, $ctx, $rw, "hrd_cpb_cnt_minus1", $current.hrd_cpb_cnt_minus1, 0, 31);
        } else {
            // infer general_same_pic_timing_in_all_ols_flag?
            infer!($dir, $current.general_du_hrd_params_present_flag, 0);
        }
        Ok(())
    }};
}

/// `cbs_h266_read_general_timing_hrd_parameters`.
pub fn cbs_h266_read_general_timing_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    cbs_h266_general_timing_hrd_parameters_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_general_timing_hrd_parameters`.
pub fn cbs_h266_write_general_timing_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    cbs_h266_general_timing_hrd_parameters_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_sublayer_hrd_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $sublayer_id:expr, $general:expr) => {{
        let mut i: i32;
        for i in 0..=$general.hrd_cpb_cnt_minus1 as i32 {
            ues!($dir, $ctx, $rw, "bit_rate_value_minus1[sublayer_id][i]", $current.bit_rate_value_minus1[$sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1, 2, $sublayer_id, i);
            ues!($dir, $ctx, $rw, "cpb_size_value_minus1[sublayer_id][i]", $current.cpb_size_value_minus1[$sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1, 2, $sublayer_id, i);
            if $general.general_du_hrd_params_present_flag != 0 {
                ues!($dir, $ctx, $rw, "cpb_size_du_value_minus1[sublayer_id][i]", $current.cpb_size_du_value_minus1[$sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1, 2, $sublayer_id, i);
                ues!($dir, $ctx, $rw, "bit_rate_du_value_minus1[sublayer_id][i]", $current.bit_rate_du_value_minus1[$sublayer_id as usize][i as usize], 0, u32::MAX as i64 - 1, 2, $sublayer_id, i);
            }
            flags!($dir, $ctx, $rw, "cbr_flag[sublayer_id][i]", $current.cbr_flag[$sublayer_id as usize][i as usize], 2, $sublayer_id, i);
        }
        Ok(())
    }};
}

/// `cbs_h266_read_sublayer_hrd_parameters`.
pub fn cbs_h266_read_sublayer_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSubLayerHRDParameters,
    sublayer_id: i32,
    general: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    cbs_h266_sublayer_hrd_parameters_body!(read, ctx, rw, current, sublayer_id, general)
}

/// `cbs_h266_write_sublayer_hrd_parameters`.
pub fn cbs_h266_write_sublayer_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawSubLayerHRDParameters,
    sublayer_id: i32,
    general: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    cbs_h266_sublayer_hrd_parameters_body!(write, ctx, rw, current, sublayer_id, general)
}

macro_rules! cbs_h266_ols_timing_hrd_parameters_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $first_sublayer:expr, $max_sublayers_minus1:expr, $general:expr) => {{
        let mut i: i32;
        for i in $first_sublayer as i32..=$max_sublayers_minus1 as i32 {
            flags!($dir, $ctx, $rw, "fixed_pic_rate_general_flag[i]", $current.fixed_pic_rate_general_flag[i as usize], 1, i);
            if $current.fixed_pic_rate_general_flag[i as usize] == 0 {
                flags!($dir, $ctx, $rw, "fixed_pic_rate_within_cvs_flag[i]", $current.fixed_pic_rate_within_cvs_flag[i as usize], 1, i);
            }
            else {
                infer!($dir, $current.fixed_pic_rate_within_cvs_flag[i as usize], 1);
            }
            if $current.fixed_pic_rate_within_cvs_flag[i as usize] != 0 {
                ues!($dir, $ctx, $rw, "elemental_duration_in_tc_minus1[i]", $current.elemental_duration_in_tc_minus1[i as usize], 0, 2047, 1, i);
                infer!($dir, $current.low_delay_hrd_flag[i as usize], 0);
            } else if ($general.general_nal_hrd_params_present_flag != 0 || $general.general_vcl_hrd_params_present_flag != 0)
                && $general.hrd_cpb_cnt_minus1 == 0
            {
                flags!($dir, $ctx, $rw, "low_delay_hrd_flag[i]", $current.low_delay_hrd_flag[i as usize], 1, i);
            } else {
                infer!($dir, $current.low_delay_hrd_flag[i as usize], 0);
            }
            if $general.general_nal_hrd_params_present_flag != 0 {
                cbs_h266_sublayer_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.nal_sub_layer_hrd_parameters), i, $general)?;
            }
            if $general.general_vcl_hrd_params_present_flag != 0 {
                cbs_h266_sublayer_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.vcl_sub_layer_hrd_parameters), i, $general)?;
            }
        }
        Ok(())
    }};
}

/// `cbs_h266_read_ols_timing_hrd_parameters`.
pub fn cbs_h266_read_ols_timing_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawOlsTimingHrdParameters,
    first_sublayer: u8,
    max_sublayers_minus1: u8,
    general: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    cbs_h266_ols_timing_hrd_parameters_body!(read, ctx, rw, current, first_sublayer, max_sublayers_minus1, general)
}

/// `cbs_h266_write_ols_timing_hrd_parameters`.
pub fn cbs_h266_write_ols_timing_hrd_parameters(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawOlsTimingHrdParameters,
    first_sublayer: u8,
    max_sublayers_minus1: u8,
    general: &H266RawGeneralTimingHrdParameters,
) -> Result<(), i32> {
    cbs_h266_ols_timing_hrd_parameters_body!(write, ctx, rw, current, first_sublayer, max_sublayers_minus1, general)
}

macro_rules! cbs_h266_opi_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        header!($ctx, "Operating point information");
        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_OPI_NUT as i32)?;
        flag!($dir, $ctx, $rw, "opi_ols_info_present_flag", $current.opi_ols_info_present_flag);
        flag!($dir, $ctx, $rw, "opi_htid_info_present_flag", $current.opi_htid_info_present_flag);
        if $current.opi_ols_info_present_flag != 0 {
            ue!($dir, $ctx, $rw, "opi_ols_idx", $current.opi_ols_idx, 0, VVC_MAX_TOTAL_NUM_OLSS as i64 - 1);
        }
        if $current.opi_htid_info_present_flag != 0 {
            ub!($dir, $ctx, $rw, 3, "opi_htid_plus1", $current.opi_htid_plus1);
        }
        flag!($dir, $ctx, $rw, "opi_extension_flag", $current.opi_extension_flag);
        if $current.opi_extension_flag != 0 {
            cbs_h266_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h266_read_opi`.
pub fn cbs_h266_read_opi(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawOPI,
) -> Result<(), i32> {
    cbs_h266_opi_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_opi`.
pub fn cbs_h266_write_opi(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawOPI,
) -> Result<(), i32> {
    cbs_h266_opi_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_dci_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        header!($ctx, "Decoding capability information");
        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_DCI_NUT as i32)?;
        ub!($dir, $ctx, $rw, 4, "dci_reserved_zero_4bits", $current.dci_reserved_zero_4bits);
        ub!($dir, $ctx, $rw, 4, "dci_num_ptls_minus1", $current.dci_num_ptls_minus1);
        for i in 0..=$current.dci_num_ptls_minus1 as i32 {
            cbs_h266_profile_tier_level!($dir, $ctx, $rw, mref!($dir, $current.dci_profile_tier_level[i as usize]), 1, 0)?;
        }
        flag!($dir, $ctx, $rw, "dci_extension_flag", $current.dci_extension_flag);
        if $current.dci_extension_flag != 0 {
            cbs_h266_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h266_read_dci`.
pub fn cbs_h266_read_dci(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawDCI,
) -> Result<(), i32> {
    cbs_h266_dci_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_dci`.
pub fn cbs_h266_write_dci(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawDCI,
) -> Result<(), i32> {
    cbs_h266_dci_body!(write, ctx, rw, current)
}


/// C `FFMIN(a, b)` for u8 (the VPS OLS derivation).
#[inline]
fn ff_min_u8(a: u8, b: u8) -> u8 {
    if a < b {
        a
    } else {
        b
    }
}

macro_rules! cbs_h266_vps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let mut j: i32;
        let mut k: i32;
        let mut total_num_olss: u16 = 0;
        let mut ols_mode_idc: u8 = 0;
        let mut num_multi_layer_olss: u16 = 0;
        let mut layer_included_in_ols_flag =
            [[0u8; VVC_MAX_LAYERS]; VVC_MAX_TOTAL_NUM_OLSS];
        let mut num_ref_layers = [0u8; VVC_MAX_LAYERS];
        let mut reference_layer_idx = [[0u8; VVC_MAX_LAYERS]; VVC_MAX_LAYERS];

        header!($ctx, "Video Parameter Set");

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_VPS_NUT as i32)?;

        u!($dir, $ctx, $rw, 4, "vps_video_parameter_set_id", $current.vps_video_parameter_set_id, 1, VVC_MAX_VPS_COUNT as i64 - 1);
        ub!($dir, $ctx, $rw, 6, "vps_max_layers_minus1", $current.vps_max_layers_minus1);
        u!($dir, $ctx, $rw, 3, "vps_max_sublayers_minus1", $current.vps_max_sublayers_minus1, 0, 6);
        if $current.vps_max_layers_minus1 > 0 && $current.vps_max_sublayers_minus1 > 0 {
            flag!($dir, $ctx, $rw, "vps_default_ptl_dpb_hrd_max_tid_flag", $current.vps_default_ptl_dpb_hrd_max_tid_flag);
        } else {
            infer!($dir, $current.vps_default_ptl_dpb_hrd_max_tid_flag, 1);
        }

        if $current.vps_max_layers_minus1 > 0 {
            flag!($dir, $ctx, $rw, "vps_all_independent_layers_flag", $current.vps_all_independent_layers_flag);
        } else {
            infer!($dir, $current.vps_all_independent_layers_flag, 1);
        }

        for i in 0..=$current.vps_max_layers_minus1 as i32 {
            ubs!($dir, $ctx, $rw, 6, "vps_layer_id[i]", $current.vps_layer_id[i as usize], 1, i);
            if i > 0 && $current.vps_layer_id[i as usize] <= $current.vps_layer_id[i as usize - 1] {
                av_log_error!(
                    "vps_layer_id[{}]({}) should > vps_layer_id[{}]({}).\n",
                    i, $current.vps_layer_id[i as usize], i - 1, $current.vps_layer_id[i as usize - 1]
                );
                return Err(AVERROR_INVALIDDATA);
            }
            if i > 0 && $current.vps_all_independent_layers_flag == 0 {
                flags!($dir, $ctx, $rw, "vps_independent_layer_flag[i]", $current.vps_independent_layer_flag[i as usize], 1, i);
                if $current.vps_independent_layer_flag[i as usize] == 0 {
                    flags!($dir, $ctx, $rw, "vps_max_tid_ref_present_flag[i]", $current.vps_max_tid_ref_present_flag[i as usize], 1, i);
                    for j in 0..i {
                        flags!($dir, $ctx, $rw, "vps_direct_ref_layer_flag[i][j]", $current.vps_direct_ref_layer_flag[i as usize][j as usize], 2, i, j);
                        if $current.vps_max_tid_ref_present_flag[i as usize] != 0
                            && $current.vps_direct_ref_layer_flag[i as usize][j as usize] != 0
                        {
                            ubs!($dir, $ctx, $rw, 3, "vps_max_tid_il_ref_pics_plus1[i][j]", $current.vps_max_tid_il_ref_pics_plus1[i as usize][j as usize], 2, i, j);
                        } else {
                            infer!($dir, $current.vps_max_tid_il_ref_pics_plus1[i as usize][j as usize], $current.vps_max_sublayers_minus1 + 1);
                        }
                    }
                } else {
                    for j in 0..i {
                        infer!($dir, $current.vps_direct_ref_layer_flag[i as usize][j as usize], 0);
                    }
                }
            } else {
                infer!($dir, $current.vps_independent_layer_flag[i as usize], 1);
                for j in 0..i {
                    infer!($dir, $current.vps_direct_ref_layer_flag[i as usize][j as usize], 0);
                }
            }
        }

        if $current.vps_max_layers_minus1 > 0 {
            if $current.vps_all_independent_layers_flag != 0 {
                flag!($dir, $ctx, $rw, "vps_each_layer_is_an_ols_flag", $current.vps_each_layer_is_an_ols_flag);
            }
            else {
                infer!($dir, $current.vps_each_layer_is_an_ols_flag, 0);
            }
            if $current.vps_each_layer_is_an_ols_flag == 0 {
                if $current.vps_all_independent_layers_flag == 0 {
                    ub!($dir, $ctx, $rw, 2, "vps_ols_mode_idc", $current.vps_ols_mode_idc);
                }
                else {
                    infer!($dir, $current.vps_ols_mode_idc, 2);
                }
                if $current.vps_ols_mode_idc == 2 {
                    ub!($dir, $ctx, $rw, 8, "vps_num_output_layer_sets_minus2", $current.vps_num_output_layer_sets_minus2);
                    for i in 1..=$current.vps_num_output_layer_sets_minus2 as i32 + 1 {
                        for j in 0..=$current.vps_max_layers_minus1 as i32 {
                            flags!($dir, $ctx, $rw, "vps_ols_output_layer_flag[i][j]", $current.vps_ols_output_layer_flag[i as usize][j as usize], 2, i, j);
                        }
                    }
                }
                ols_mode_idc = $current.vps_ols_mode_idc;
            } else {
                ols_mode_idc = 4;
            }
            if ols_mode_idc == 4 || ols_mode_idc == 0 || ols_mode_idc == 1 {
                total_num_olss = $current.vps_max_layers_minus1 as u16 + 1;
            } else if ols_mode_idc == 2 {
                total_num_olss = $current.vps_num_output_layer_sets_minus2 as u16 + 2;
            } else {
                av_log_error!("ols_mode_idc == 3, patch welcome");
            }
            u!($dir, $ctx, $rw, 8, "vps_num_ptls_minus1", $current.vps_num_ptls_minus1, 0, total_num_olss as i64 - 1);
        } else {
            infer!($dir, $current.vps_each_layer_is_an_ols_flag, 1);
            infer!($dir, $current.vps_num_ptls_minus1, 0);
        }

        for i in 0..=$current.vps_num_ptls_minus1 as i32 {
            if i > 0 {
                flags!($dir, $ctx, $rw, "vps_pt_present_flag[i]", $current.vps_pt_present_flag[i as usize], 1, i);
            } else {
                infer!($dir, $current.vps_pt_present_flag[i as usize], 1);
            }

            if $current.vps_default_ptl_dpb_hrd_max_tid_flag == 0 {
                us!($dir, $ctx, $rw, 3, "vps_ptl_max_tid[i]", $current.vps_ptl_max_tid[i as usize], 0, $current.vps_max_sublayers_minus1, 1, i);
            } else {
                infer!($dir, $current.vps_ptl_max_tid[i as usize], $current.vps_max_sublayers_minus1);
            }
        }
        while byte_alignment!($dir, $rw) != 0 {
            fixed!($dir, $ctx, $rw, 1, "vps_ptl_alignment_zero_bit", 0);
        }

        {
            // calc NumMultiLayerOlss
            let mut m: i32;
            let mut dependency_flag = [[0u8; VVC_MAX_LAYERS]; VVC_MAX_LAYERS];
            let mut num_output_layers_in_ols = [0u16; VVC_MAX_TOTAL_NUM_OLSS];
            let mut num_sub_layers_in_layer_in_ols =
                [[0u8; VVC_MAX_TOTAL_NUM_OLSS]; VVC_MAX_TOTAL_NUM_OLSS];
            let mut output_layer_idx = [[0u8; VVC_MAX_LAYERS]; VVC_MAX_TOTAL_NUM_OLSS];

            // 7.4.3.3 vps_direct_ref_layer_flag section
            for i in 0..=$current.vps_max_layers_minus1 as i32 {
                for j in 0..=$current.vps_max_layers_minus1 as i32 {
                    dependency_flag[i as usize][j as usize] =
                        $current.vps_direct_ref_layer_flag[i as usize][j as usize];
                    for k in 0..i {
                        if $current.vps_direct_ref_layer_flag[i as usize][k as usize] != 0
                            && dependency_flag[k as usize][j as usize] != 0
                        {
                            dependency_flag[i as usize][j as usize] = 1;
                        }
                    }
                }
            }
            for i in 0..=$current.vps_max_layers_minus1 as i32 {
                let mut r: i32;
                j = 0;
                r = 0;
                while j <= $current.vps_max_layers_minus1 as i32 {
                    if dependency_flag[i as usize][j as usize] != 0 {
                        reference_layer_idx[i as usize][r as usize] = j as u8;
                        r += 1;
                    }
                    j += 1;
                }
                num_ref_layers[i as usize] = r as u8;
            }

            // 7.4.3.3 vps_ols_output_layer_flag section
            num_output_layers_in_ols[0] = 1;
            num_sub_layers_in_layer_in_ols[0][0] =
                $current.vps_ptl_max_tid[$current.vps_ols_ptl_idx[0] as usize] + 1;
            for i in 1..total_num_olss as i32 {
                if ols_mode_idc == 4 || ols_mode_idc == 0 {
                    num_output_layers_in_ols[i as usize] = 1;
                    if $current.vps_each_layer_is_an_ols_flag != 0 {
                        num_sub_layers_in_layer_in_ols[i as usize][0] =
                            $current.vps_ptl_max_tid[$current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                    } else {
                        num_sub_layers_in_layer_in_ols[i as usize][i as usize] =
                            $current.vps_ptl_max_tid[$current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                        for k in (0..i).rev() {
                            num_sub_layers_in_layer_in_ols[i as usize][k as usize] = 0;
                            for m in k + 1..=i {
                                let max_sublayer_needed: u8 = ff_min_u8(
                                    num_sub_layers_in_layer_in_ols[i as usize][m as usize],
                                    $current.vps_max_tid_il_ref_pics_plus1[m as usize][k as usize],
                                );
                                if $current.vps_direct_ref_layer_flag[m as usize][k as usize] != 0
                                    && num_sub_layers_in_layer_in_ols[i as usize][k as usize] < max_sublayer_needed
                                {
                                    num_sub_layers_in_layer_in_ols[i as usize][k as usize] = max_sublayer_needed;
                                }
                            }
                        }
                    }
                } else if $current.vps_ols_mode_idc == 1 {
                    num_output_layers_in_ols[i as usize] = i as u16 + 1;
                    for j in 0..num_output_layers_in_ols[i as usize] as i32 {
                        num_sub_layers_in_layer_in_ols[i as usize][j as usize] =
                            $current.vps_ptl_max_tid[$current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                    }
                } else if $current.vps_ols_mode_idc == 2 {
                    let mut highest_included_layer: u8 = 0;
                    for j in 0..=$current.vps_max_layers_minus1 as i32 {
                        layer_included_in_ols_flag[i as usize][j as usize] = 0;
                        num_sub_layers_in_layer_in_ols[i as usize][j as usize] = 0;
                    }
                    k = 0;
                    j = 0;
                    while k <= $current.vps_max_layers_minus1 as i32 {
                        if $current.vps_ols_output_layer_flag[i as usize][k as usize] != 0 {
                            layer_included_in_ols_flag[i as usize][k as usize] = 1;
                            highest_included_layer = k as u8;
                            output_layer_idx[i as usize][j as usize] = k as u8;
                            num_sub_layers_in_layer_in_ols[i as usize][k as usize] =
                                $current.vps_ptl_max_tid[$current.vps_ols_ptl_idx[i as usize] as usize] + 1;
                            j += 1;
                        }
                        k += 1;
                    }
                    num_output_layers_in_ols[i as usize] = j as u16;
                    for j in 0..num_output_layers_in_ols[i as usize] as i32 {
                        let idx = output_layer_idx[i as usize][j as usize] as i32;
                        for k in 0..num_ref_layers[idx as usize] as i32 {
                            if layer_included_in_ols_flag[i as usize][reference_layer_idx[idx as usize][k as usize] as usize] == 0 {
                                layer_included_in_ols_flag[i as usize][reference_layer_idx[idx as usize][k as usize] as usize] = 1;
                            }
                        }
                    }
                    for k in (0..highest_included_layer as i32).rev() {
                        if layer_included_in_ols_flag[i as usize][k as usize] != 0
                            && $current.vps_ols_output_layer_flag[i as usize][k as usize] == 0
                        {
                            for m in k + 1..=highest_included_layer as i32 {
                                let max_sublayer_needed: u8 = ff_min_u8(
                                    num_sub_layers_in_layer_in_ols[i as usize][m as usize],
                                    $current.vps_max_tid_il_ref_pics_plus1[m as usize][k as usize],
                                );
                                if $current.vps_direct_ref_layer_flag[m as usize][k as usize] != 0
                                    && layer_included_in_ols_flag[i as usize][m as usize] != 0
                                    && num_sub_layers_in_layer_in_ols[i as usize][k as usize] < max_sublayer_needed
                                {
                                    num_sub_layers_in_layer_in_ols[i as usize][k as usize] = max_sublayer_needed;
                                }
                            }
                        }
                    }
                }
                if num_output_layers_in_ols[i as usize] == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            for i in 1..total_num_olss as i32 {
                let mut num_layers_in_ols: i32 = 0;
                if $current.vps_each_layer_is_an_ols_flag != 0 {
                    num_layers_in_ols = 1;
                } else if $current.vps_ols_mode_idc == 0 || $current.vps_ols_mode_idc == 1 {
                    num_layers_in_ols = i + 1;
                } else if $current.vps_ols_mode_idc == 2 {
                    k = 0;
                    j = 0;
                    while k <= $current.vps_max_layers_minus1 as i32 {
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
            }
            if $current.vps_each_layer_is_an_ols_flag == 0 && num_multi_layer_olss == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // allocate(current->vps_profile_tier_level, (current->vps_num_ptls_minus1 + 1) * sizeof(...))
        if_read!($dir, {
            $current.vps_profile_tier_level =
                vec![H266RawProfileTierLevel::default(); $current.vps_num_ptls_minus1 as usize + 1];
        });
        if_write!($dir, {
            // C allocate() in write mode is a NULL check; the safe port also
            // rejects a length mismatch (C would read out of bounds).
            if $current.vps_profile_tier_level.len() < $current.vps_num_ptls_minus1 as usize + 1 {
                av_log_error!("vps_profile_tier_level must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
        });
        for i in 0..=$current.vps_num_ptls_minus1 as i32 {
            cbs_h266_profile_tier_level!($dir, $ctx, $rw, mref!($dir, $current.vps_profile_tier_level[i as usize]), $current.vps_pt_present_flag[i as usize] as i32, $current.vps_ptl_max_tid[i as usize] as i32)?;
        }
        for i in 0..total_num_olss as i32 {
            if $current.vps_num_ptls_minus1 > 0
                && $current.vps_num_ptls_minus1 as u16 + 1 != total_num_olss
            {
                us!($dir, $ctx, $rw, 8, "vps_ols_ptl_idx[i]", $current.vps_ols_ptl_idx[i as usize], 0, $current.vps_num_ptls_minus1, 1, i);
            } else if $current.vps_num_ptls_minus1 == 0 {
                infer!($dir, $current.vps_ols_ptl_idx[i as usize], 0);
            } else {
                infer!($dir, $current.vps_ols_ptl_idx[i as usize], i);
            }
        }

        if $current.vps_each_layer_is_an_ols_flag == 0 {
            let mut vps_num_dpb_params: u16;
            ue!($dir, $ctx, $rw, "vps_num_dpb_params_minus1", $current.vps_num_dpb_params_minus1, 0, num_multi_layer_olss as i64 - 1);
            if $current.vps_each_layer_is_an_ols_flag != 0 {
                vps_num_dpb_params = 0;
            } else {
                vps_num_dpb_params = $current.vps_num_dpb_params_minus1 as u16 + 1;
            }

            if $current.vps_max_sublayers_minus1 > 0 {
                flag!($dir, $ctx, $rw, "vps_sublayer_dpb_params_present_flag", $current.vps_sublayer_dpb_params_present_flag);
            } else {
                infer!($dir, $current.vps_sublayer_dpb_params_present_flag, 0);
            }

            for i in 0..vps_num_dpb_params as i32 {
                if $current.vps_default_ptl_dpb_hrd_max_tid_flag == 0 {
                    us!($dir, $ctx, $rw, 3, "vps_dpb_max_tid[i]", $current.vps_dpb_max_tid[i as usize], 0, $current.vps_max_sublayers_minus1, 1, i);
                } else {
                    infer!($dir, $current.vps_dpb_max_tid[i as usize], $current.vps_max_sublayers_minus1);
                }
                cbs_h266_dpb_parameters!($dir, $ctx, $rw, mref!($dir, $current.vps_dpb_params[i as usize]), $current.vps_dpb_max_tid[i as usize], $current.vps_sublayer_dpb_params_present_flag)?;
            }
            for i in 0..num_multi_layer_olss as i32 {
                ues!($dir, $ctx, $rw, "vps_ols_dpb_pic_width[i]", $current.vps_ols_dpb_pic_width[i as usize], 0, u16::MAX as i64, 1, i);
                ues!($dir, $ctx, $rw, "vps_ols_dpb_pic_height[i]", $current.vps_ols_dpb_pic_height[i as usize], 0, u16::MAX as i64, 1, i);
                ubs!($dir, $ctx, $rw, 2, "vps_ols_dpb_chroma_format[i]", $current.vps_ols_dpb_chroma_format[i as usize], 1, i);
                ues!($dir, $ctx, $rw, "vps_ols_dpb_bitdepth_minus8[i]", $current.vps_ols_dpb_bitdepth_minus8[i as usize], 0, 8, 1, i);
                if vps_num_dpb_params > 1 && vps_num_dpb_params != num_multi_layer_olss {
                    ues!($dir, $ctx, $rw, "vps_ols_dpb_params_idx[i]", $current.vps_ols_dpb_params_idx[i as usize], 0, vps_num_dpb_params as i64 - 1, 1, i);
                } else if vps_num_dpb_params == 1 {
                    infer!($dir, $current.vps_ols_dpb_params_idx[i as usize], 0);
                } else {
                    infer!($dir, $current.vps_ols_dpb_params_idx[i as usize], i);
                }
            }
            flag!($dir, $ctx, $rw, "vps_timing_hrd_params_present_flag", $current.vps_timing_hrd_params_present_flag);
            if $current.vps_timing_hrd_params_present_flag != 0 {
                cbs_h266_general_timing_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.vps_general_timing_hrd_parameters))?;
                if $current.vps_max_sublayers_minus1 > 0 {
                    flag!($dir, $ctx, $rw, "vps_sublayer_cpb_params_present_flag", $current.vps_sublayer_cpb_params_present_flag);
                } else {
                    infer!($dir, $current.vps_sublayer_cpb_params_present_flag, 0);
                }
                ue!($dir, $ctx, $rw, "vps_num_ols_timing_hrd_params_minus1", $current.vps_num_ols_timing_hrd_params_minus1, 0, num_multi_layer_olss as i64 - 1);
                for i in 0..=$current.vps_num_ols_timing_hrd_params_minus1 as i32 {
                    let mut first_sublayer: u8;
                    if $current.vps_default_ptl_dpb_hrd_max_tid_flag == 0 {
                        us!($dir, $ctx, $rw, 3, "vps_hrd_max_tid[i]", $current.vps_hrd_max_tid[i as usize], 0, $current.vps_max_sublayers_minus1, 1, i);
                    } else {
                        infer!($dir, $current.vps_hrd_max_tid[i as usize], $current.vps_max_sublayers_minus1);
                    }
                    first_sublayer = if $current.vps_sublayer_cpb_params_present_flag != 0 {
                        0
                    } else {
                        $current.vps_hrd_max_tid[i as usize]
                    };
                    cbs_h266_ols_timing_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.vps_ols_timing_hrd_parameters), first_sublayer, $current.vps_max_sublayers_minus1, &$current.vps_general_timing_hrd_parameters)?;
                }
                if $current.vps_num_ols_timing_hrd_params_minus1 > 0
                    && $current.vps_num_ols_timing_hrd_params_minus1 as u16 + 1 != num_multi_layer_olss
                {
                    for i in 0..num_multi_layer_olss as i32 {
                        ues!($dir, $ctx, $rw, "vps_ols_timing_hrd_idx[i]", $current.vps_ols_timing_hrd_idx[i as usize], 0, $current.vps_num_ols_timing_hrd_params_minus1, 1, i);
                    }
                } else if $current.vps_num_ols_timing_hrd_params_minus1 == 0 {
                    for i in 0..num_multi_layer_olss as i32 {
                        infer!($dir, $current.vps_ols_timing_hrd_idx[i as usize], 0);
                    }
                } else {
                    for i in 0..num_multi_layer_olss as i32 {
                        infer!($dir, $current.vps_ols_timing_hrd_idx[i as usize], i);
                    }
                }
            }
        }

        flag!($dir, $ctx, $rw, "vps_extension_flag", $current.vps_extension_flag);
        if $current.vps_extension_flag != 0 {
            cbs_h266_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;

        Ok(())
    }};
}

/// `cbs_h266_read_vps`.
pub fn cbs_h266_read_vps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawVPS,
) -> Result<(), i32> {
    cbs_h266_vps_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_vps`.
pub fn cbs_h266_write_vps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawVPS,
) -> Result<(), i32> {
    cbs_h266_vps_body!(write, ctx, rw, current)
}


macro_rules! cbs_h266_sps_range_extension_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        flag!($dir, $ctx, $rw, "sps_extended_precision_flag", $current.sps_extended_precision_flag);
        if $current.sps_transform_skip_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_ts_residual_coding_rice_present_in_sh_flag", $current.sps_ts_residual_coding_rice_present_in_sh_flag);
        } else {
            infer!($dir, $current.sps_ts_residual_coding_rice_present_in_sh_flag, 0);
        }
        flag!($dir, $ctx, $rw, "sps_rrc_rice_extension_flag", $current.sps_rrc_rice_extension_flag);
        flag!($dir, $ctx, $rw, "sps_persistent_rice_adaptation_enabled_flag", $current.sps_persistent_rice_adaptation_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_reverse_last_sig_coeff_enabled_flag", $current.sps_reverse_last_sig_coeff_enabled_flag);
        Ok(())
    }};
}

/// `cbs_h266_read_sps_range_extension`.
pub fn cbs_h266_read_sps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSPS,
) -> Result<(), i32> {
    cbs_h266_sps_range_extension_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_sps_range_extension`.
pub fn cbs_h266_write_sps_range_extension(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawSPS,
) -> Result<(), i32> {
    cbs_h266_sps_range_extension_body!(write, ctx, rw, current)
}

/// `h266_sub_width_c[]` / `h266_sub_height_c[]` (cbs_h266_syntax_template.c).
const H266_SUB_WIDTH_C: [u8; 4] = [1, 2, 2, 1];
const H266_SUB_HEIGHT_C: [u8; 4] = [1, 2, 1, 1];

/// `AV_CEIL_RSHIFT(a, b)` (libavutil/common.h).
#[inline]
fn av_ceil_rshift(a: u32, b: u32) -> u32 {
    (a + (1u32 << b) - 1) >> b
}

/// C `FFMIN(a, b)` / `FFMAX(a, b)` (libavutil/common.h).
#[inline]
fn ff_min_i32(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
fn ff_min_i64(a: i64, b: i64) -> i64 {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
fn ff_max_i32(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}
#[inline]
fn ff_min_u32(a: u32, b: u32) -> u32 {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
fn ff_max_u32(a: u32, b: u32) -> u32 {
    if a > b {
        a
    } else {
        b
    }
}

macro_rules! cbs_h266_sps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let mut j: i32;
        let mut max_width_minus1: i32;
        let mut max_height_minus1: i32;
        let mut ctb_log2_size_y: u32;
        let mut min_cb_log2_size_y: u32;
        let mut min_qt_log2_size_intra_y: u32;
        let mut min_qt_log2_size_inter_y: u32;
        let mut ctb_size_y: u32;
        let mut max_num_merge_cand: u32;
        let mut tmp_width_val: u32;
        let mut tmp_height_val: u32;
        let mut qp_bd_offset: u8;
        let mut sub_width_c: u8;
        let mut sub_height_c: u8;

        header!($ctx, "Sequence Parameter Set");

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_SPS_NUT as i32)?;

        ub!($dir, $ctx, $rw, 4, "sps_seq_parameter_set_id", $current.sps_seq_parameter_set_id);
        ub!($dir, $ctx, $rw, 4, "sps_video_parameter_set_id", $current.sps_video_parameter_set_id);
        if $current.sps_video_parameter_set_id == 0 && $ctx.priv_data.vps[0].is_none() {
            // H266RawVPS *vps = av_refstruct_allocz(sizeof(*vps));
            let mut vps = H266RawVPS::default();
            vps.vps_max_layers_minus1 = 0;
            vps.vps_independent_layer_flag[0] = 1;
            vps.vps_layer_id[0] = $current.nal_unit_header.nuh_layer_id;
            $ctx.priv_data.vps[0] = Some(Arc::new(vps));
        }

        u!($dir, $ctx, $rw, 3, "sps_max_sublayers_minus1", $current.sps_max_sublayers_minus1, 0, VVC_MAX_SUBLAYERS as i64 - 1);
        u!($dir, $ctx, $rw, 2, "sps_chroma_format_idc", $current.sps_chroma_format_idc, 0, 3);
        sub_width_c = H266_SUB_WIDTH_C[$current.sps_chroma_format_idc as usize];
        sub_height_c = H266_SUB_HEIGHT_C[$current.sps_chroma_format_idc as usize];

        u!($dir, $ctx, $rw, 2, "sps_log2_ctu_size_minus5", $current.sps_log2_ctu_size_minus5, 0, 3);
        ctb_log2_size_y = $current.sps_log2_ctu_size_minus5 as u32 + 5;
        ctb_size_y = 1u32 << ctb_log2_size_y;

        flag!($dir, $ctx, $rw, "sps_ptl_dpb_hrd_params_present_flag", $current.sps_ptl_dpb_hrd_params_present_flag);
        if $current.sps_ptl_dpb_hrd_params_present_flag != 0 {
            cbs_h266_profile_tier_level!($dir, $ctx, $rw, mref!($dir, $current.profile_tier_level), 1, $current.sps_max_sublayers_minus1 as i32)?;
        }
        flag!($dir, $ctx, $rw, "sps_gdr_enabled_flag", $current.sps_gdr_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_ref_pic_resampling_enabled_flag", $current.sps_ref_pic_resampling_enabled_flag);
        if $current.sps_ref_pic_resampling_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_res_change_in_clvs_allowed_flag", $current.sps_res_change_in_clvs_allowed_flag);
        } else {
            infer!($dir, $current.sps_res_change_in_clvs_allowed_flag, 0);
        }

        ue!($dir, $ctx, $rw, "sps_pic_width_max_in_luma_samples", $current.sps_pic_width_max_in_luma_samples, 1, VVC_MAX_WIDTH as i64);
        ue!($dir, $ctx, $rw, "sps_pic_height_max_in_luma_samples", $current.sps_pic_height_max_in_luma_samples, 1, VVC_MAX_HEIGHT as i64);

        flag!($dir, $ctx, $rw, "sps_conformance_window_flag", $current.sps_conformance_window_flag);
        if $current.sps_conformance_window_flag != 0 {
            let max_offsets_x: u16 = ($current.sps_pic_width_max_in_luma_samples as u32 - 1).div_euclid(sub_width_c as u32) as u16;
            let max_offsets_y: u16 = ($current.sps_pic_height_max_in_luma_samples as u32 - 1).div_euclid(sub_height_c as u32) as u16;
            ue!($dir, $ctx, $rw, "sps_conf_win_left_offset", $current.sps_conf_win_left_offset, 0, max_offsets_x);
            ue!($dir, $ctx, $rw, "sps_conf_win_right_offset", $current.sps_conf_win_right_offset, 0, max_offsets_x as u32 - $current.sps_conf_win_left_offset as u32);
            ue!($dir, $ctx, $rw, "sps_conf_win_top_offset", $current.sps_conf_win_top_offset, 0, max_offsets_y);
            ue!($dir, $ctx, $rw, "sps_conf_win_bottom_offset", $current.sps_conf_win_bottom_offset, 0, max_offsets_y as u32 - $current.sps_conf_win_top_offset as u32);
        } else {
            infer!($dir, $current.sps_conf_win_left_offset, 0);
            infer!($dir, $current.sps_conf_win_right_offset, 0);
            infer!($dir, $current.sps_conf_win_top_offset, 0);
            infer!($dir, $current.sps_conf_win_bottom_offset, 0);
        }

        tmp_width_val = av_ceil_rshift($current.sps_pic_width_max_in_luma_samples as u32, ctb_log2_size_y);
        tmp_height_val = av_ceil_rshift($current.sps_pic_height_max_in_luma_samples as u32, ctb_log2_size_y);
        max_width_minus1 = tmp_width_val as i32 - 1;
        max_height_minus1 = tmp_height_val as i32 - 1;

        u!($dir, $ctx, $rw, 1, "sps_subpic_info_present_flag", $current.sps_subpic_info_present_flag, 0, !$current.sps_res_change_in_clvs_allowed_flag);
        if $current.sps_subpic_info_present_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_num_subpics_minus1", $current.sps_num_subpics_minus1, 0, VVC_MAX_SLICES as i64 - 1);
            if $current.sps_num_subpics_minus1 > 0 {
                flag!($dir, $ctx, $rw, "sps_independent_subpics_flag", $current.sps_independent_subpics_flag);
                flag!($dir, $ctx, $rw, "sps_subpic_same_size_flag", $current.sps_subpic_same_size_flag);
            }

            if $current.sps_num_subpics_minus1 > 0 {
                let wlen: i32 = ceil_log2(tmp_width_val);
                let hlen: i32 = ceil_log2(tmp_height_val);
                infer!($dir, $current.sps_subpic_ctu_top_left_x[0], 0);
                infer!($dir, $current.sps_subpic_ctu_top_left_y[0], 0);
                if $current.sps_pic_width_max_in_luma_samples as u32 > ctb_size_y {
                    us!($dir, $ctx, $rw, wlen, "sps_subpic_width_minus1[0]", $current.sps_subpic_width_minus1[0], 0, max_width_minus1, 1, 0);
                } else {
                    infer!($dir, $current.sps_subpic_width_minus1[0], max_width_minus1);
                }
                if $current.sps_pic_height_max_in_luma_samples as u32 > ctb_size_y {
                    us!($dir, $ctx, $rw, hlen, "sps_subpic_height_minus1[0]", $current.sps_subpic_height_minus1[0], 0, max_height_minus1, 1, 0);
                } else {
                    infer!($dir, $current.sps_subpic_height_minus1[0], max_height_minus1);
                }
                if $current.sps_independent_subpics_flag == 0 {
                    flags!($dir, $ctx, $rw, "sps_subpic_treated_as_pic_flag[0]", $current.sps_subpic_treated_as_pic_flag[0], 1, 0);
                    flags!($dir, $ctx, $rw, "sps_loop_filter_across_subpic_enabled_flag[0]", $current.sps_loop_filter_across_subpic_enabled_flag[0], 1, 0);
                } else {
                    infer!($dir, $current.sps_subpic_treated_as_pic_flag[0], 1);
                    infer!($dir, $current.sps_loop_filter_across_subpic_enabled_flag[0], 1);
                }
                for i in 1..=$current.sps_num_subpics_minus1 as i32 {
                    if $current.sps_subpic_same_size_flag == 0 {
                        let win_right_edge: i32 = $current.sps_pic_width_max_in_luma_samples as i32
                            - $current.sps_conf_win_right_offset as i32 * sub_width_c as i32;
                        let win_bottom_edge: i32 = $current.sps_pic_height_max_in_luma_samples as i32
                            - $current.sps_conf_win_bottom_offset as i32 * sub_height_c as i32;
                        let win_left_edge: i32 = $current.sps_conf_win_left_offset as i32 * sub_width_c as i32;
                        let win_top_edge: i32 = $current.sps_conf_win_top_offset as i32 * sub_height_c as i32;
                        let win_left_edge_ctus: i32 = av_ceil_rshift(win_left_edge as u32, ctb_log2_size_y) as i32;
                        let win_right_edge_ctus: i32 = av_ceil_rshift(win_right_edge as u32, ctb_log2_size_y) as i32;
                        let win_top_edge_ctus: i32 = av_ceil_rshift(win_top_edge as u32, ctb_log2_size_y) as i32;
                        let win_bottom_edge_ctus: i32 = av_ceil_rshift(win_bottom_edge as u32, ctb_log2_size_y) as i32;
                        let min_width: i32 = ff_max_i32(win_left_edge_ctus - $current.sps_subpic_ctu_top_left_x[i as usize] as i32, 0);
                        let min_height: i32 = ff_max_i32(win_top_edge_ctus - $current.sps_subpic_ctu_top_left_y[i as usize] as i32, 0);

                        if $current.sps_pic_width_max_in_luma_samples as u32 > ctb_size_y {
                            us!($dir, $ctx, $rw, wlen, "sps_subpic_ctu_top_left_x[i]", $current.sps_subpic_ctu_top_left_x[i as usize], 0, win_right_edge_ctus - 1, 1, i);
                        } else {
                            infer!($dir, $current.sps_subpic_ctu_top_left_x[i as usize], 0);
                        }

                        if $current.sps_pic_height_max_in_luma_samples as u32 > ctb_size_y {
                            us!($dir, $ctx, $rw, hlen, "sps_subpic_ctu_top_left_y[i]", $current.sps_subpic_ctu_top_left_y[i as usize], 0, win_bottom_edge_ctus - 1, 1, i);
                        } else {
                            infer!($dir, $current.sps_subpic_ctu_top_left_y[i as usize], 0);
                        }

                        max_width_minus1 = tmp_width_val as i32 - $current.sps_subpic_ctu_top_left_x[i as usize] as i32 - 1;
                        max_height_minus1 = tmp_height_val as i32 - $current.sps_subpic_ctu_top_left_y[i as usize] as i32 - 1;

                        if i < $current.sps_num_subpics_minus1 as i32
                            && $current.sps_pic_width_max_in_luma_samples as u32 > ctb_size_y
                        {
                            us!($dir, $ctx, $rw, wlen, "sps_subpic_width_minus1[i]", $current.sps_subpic_width_minus1[i as usize], min_width, max_width_minus1, 1, i);
                        } else {
                            infer!($dir, $current.sps_subpic_width_minus1[i as usize], max_width_minus1);
                        }

                        if i < $current.sps_num_subpics_minus1 as i32
                            && $current.sps_pic_height_max_in_luma_samples as u32 > ctb_size_y
                        {
                            us!($dir, $ctx, $rw, hlen, "sps_subpic_height_minus1[i]", $current.sps_subpic_height_minus1[i as usize], min_height, max_height_minus1, 1, i);
                        } else {
                            infer!($dir, $current.sps_subpic_height_minus1[i as usize], max_height_minus1);
                        }
                    } else {
                        let num_subpic_cols: i32 = tmp_width_val as i32
                            / ($current.sps_subpic_width_minus1[0] as i32 + 1);
                        if tmp_width_val as i32 % ($current.sps_subpic_width_minus1[0] as i32 + 1) != 0
                            || tmp_height_val as i32 % ($current.sps_subpic_height_minus1[0] as i32 + 1) != 0
                            || $current.sps_num_subpics_minus1 as i32
                                != (num_subpic_cols * tmp_height_val as i32
                                    / ($current.sps_subpic_height_minus1[0] as i32 + 1)
                                    - 1)
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        infer!($dir, $current.sps_subpic_ctu_top_left_x[i as usize], (i % num_subpic_cols) * ($current.sps_subpic_width_minus1[0] as i32 + 1));
                        infer!($dir, $current.sps_subpic_ctu_top_left_y[i as usize], (i / num_subpic_cols) * ($current.sps_subpic_height_minus1[0] as i32 + 1));
                        infer!($dir, $current.sps_subpic_width_minus1[i as usize], $current.sps_subpic_width_minus1[0]);
                        infer!($dir, $current.sps_subpic_height_minus1[i as usize], $current.sps_subpic_height_minus1[0]);
                    }
                    if $current.sps_independent_subpics_flag == 0 {
                        flags!($dir, $ctx, $rw, "sps_subpic_treated_as_pic_flag[i]", $current.sps_subpic_treated_as_pic_flag[i as usize], 1, i);
                        flags!($dir, $ctx, $rw, "sps_loop_filter_across_subpic_enabled_flag[i]", $current.sps_loop_filter_across_subpic_enabled_flag[i as usize], 1, i);
                    } else {
                        infer!($dir, $current.sps_subpic_treated_as_pic_flag[i as usize], 1);
                        infer!($dir, $current.sps_loop_filter_across_subpic_enabled_flag[i as usize], 0);
                    }
                }
            } else {
                infer!($dir, $current.sps_subpic_ctu_top_left_x[0], 0);
                infer!($dir, $current.sps_subpic_ctu_top_left_y[0], 0);
                infer!($dir, $current.sps_subpic_width_minus1[0], max_width_minus1);
                infer!($dir, $current.sps_subpic_height_minus1[0], max_height_minus1);
            }
            ue!($dir, $ctx, $rw, "sps_subpic_id_len_minus1", $current.sps_subpic_id_len_minus1, 0, 15);
            if (1i32 << ($current.sps_subpic_id_len_minus1 as i32 + 1))
                < $current.sps_num_subpics_minus1 as i32 + 1
            {
                av_log_error!("sps_subpic_id_len_minus1({}) is too small\n", $current.sps_subpic_id_len_minus1);
                return Err(AVERROR_INVALIDDATA);
            }
            flag!($dir, $ctx, $rw, "sps_subpic_id_mapping_explicitly_signalled_flag", $current.sps_subpic_id_mapping_explicitly_signalled_flag);
            if $current.sps_subpic_id_mapping_explicitly_signalled_flag != 0 {
                flag!($dir, $ctx, $rw, "sps_subpic_id_mapping_present_flag", $current.sps_subpic_id_mapping_present_flag);
                if $current.sps_subpic_id_mapping_present_flag != 0 {
                    for i in 0..=$current.sps_num_subpics_minus1 as i32 {
                        ubs!($dir, $ctx, $rw, $current.sps_subpic_id_len_minus1 + 1, "sps_subpic_id[i]", $current.sps_subpic_id[i as usize], 1, i);
                    }
                }
            }
        } else {
            infer!($dir, $current.sps_num_subpics_minus1, 0);
            infer!($dir, $current.sps_independent_subpics_flag, 1);
            infer!($dir, $current.sps_subpic_same_size_flag, 0);
            infer!($dir, $current.sps_subpic_id_mapping_explicitly_signalled_flag, 0);
            infer!($dir, $current.sps_subpic_ctu_top_left_x[0], 0);
            infer!($dir, $current.sps_subpic_ctu_top_left_y[0], 0);
            infer!($dir, $current.sps_subpic_width_minus1[0], max_width_minus1);
            infer!($dir, $current.sps_subpic_height_minus1[0], max_height_minus1);
        }

        ue!($dir, $ctx, $rw, "sps_bitdepth_minus8", $current.sps_bitdepth_minus8, 0, 8);
        qp_bd_offset = 6 * $current.sps_bitdepth_minus8;

        flag!($dir, $ctx, $rw, "sps_entropy_coding_sync_enabled_flag", $current.sps_entropy_coding_sync_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_entry_point_offsets_present_flag", $current.sps_entry_point_offsets_present_flag);

        u!($dir, $ctx, $rw, 4, "sps_log2_max_pic_order_cnt_lsb_minus4", $current.sps_log2_max_pic_order_cnt_lsb_minus4, 0, 12);
        flag!($dir, $ctx, $rw, "sps_poc_msb_cycle_flag", $current.sps_poc_msb_cycle_flag);
        if $current.sps_poc_msb_cycle_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_poc_msb_cycle_len_minus1", $current.sps_poc_msb_cycle_len_minus1, 0, 32 - $current.sps_log2_max_pic_order_cnt_lsb_minus4 as i64 - 5);
        }

        u!($dir, $ctx, $rw, 2, "sps_num_extra_ph_bytes", $current.sps_num_extra_ph_bytes, 0, 2);
        for i in 0..($current.sps_num_extra_ph_bytes as i32 * 8) {
            flags!($dir, $ctx, $rw, "sps_extra_ph_bit_present_flag[i]", $current.sps_extra_ph_bit_present_flag[i as usize], 1, i);
        }

        u!($dir, $ctx, $rw, 2, "sps_num_extra_sh_bytes", $current.sps_num_extra_sh_bytes, 0, 2);
        for i in 0..($current.sps_num_extra_sh_bytes as i32 * 8) {
            flags!($dir, $ctx, $rw, "sps_extra_sh_bit_present_flag[i]", $current.sps_extra_sh_bit_present_flag[i as usize], 1, i);
        }

        if $current.sps_ptl_dpb_hrd_params_present_flag != 0 {
            if $current.sps_max_sublayers_minus1 > 0 {
                flag!($dir, $ctx, $rw, "sps_sublayer_dpb_params_flag", $current.sps_sublayer_dpb_params_flag);
            } else {
                infer!($dir, $current.sps_sublayer_dpb_params_flag, 0);
            }
            cbs_h266_dpb_parameters!($dir, $ctx, $rw, mref!($dir, $current.sps_dpb_params), $current.sps_max_sublayers_minus1, $current.sps_sublayer_dpb_params_flag)?;
        }

        ue!($dir, $ctx, $rw, "sps_log2_min_luma_coding_block_size_minus2", $current.sps_log2_min_luma_coding_block_size_minus2, 0, ff_min_i64(4, $current.sps_log2_ctu_size_minus5 as i64 + 3));
        min_cb_log2_size_y = $current.sps_log2_min_luma_coding_block_size_minus2 as u32 + 2;

        flag!($dir, $ctx, $rw, "sps_partition_constraints_override_enabled_flag", $current.sps_partition_constraints_override_enabled_flag);

        ue!($dir, $ctx, $rw, "sps_log2_diff_min_qt_min_cb_intra_slice_luma", $current.sps_log2_diff_min_qt_min_cb_intra_slice_luma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_cb_log2_size_y as i64);
        min_qt_log2_size_intra_y = $current.sps_log2_diff_min_qt_min_cb_intra_slice_luma as u32 + min_cb_log2_size_y;

        ue!($dir, $ctx, $rw, "sps_max_mtt_hierarchy_depth_intra_slice_luma", $current.sps_max_mtt_hierarchy_depth_intra_slice_luma, 0, 2 * (ctb_log2_size_y - min_cb_log2_size_y));

        if $current.sps_max_mtt_hierarchy_depth_intra_slice_luma != 0 {
            ue!($dir, $ctx, $rw, "sps_log2_diff_max_bt_min_qt_intra_slice_luma", $current.sps_log2_diff_max_bt_min_qt_intra_slice_luma, 0, ctb_log2_size_y as i64 - min_qt_log2_size_intra_y as i64);
            ue!($dir, $ctx, $rw, "sps_log2_diff_max_tt_min_qt_intra_slice_luma", $current.sps_log2_diff_max_tt_min_qt_intra_slice_luma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_intra_y as i64);
        } else {
            infer!($dir, $current.sps_log2_diff_max_bt_min_qt_intra_slice_luma, 0);
            infer!($dir, $current.sps_log2_diff_max_tt_min_qt_intra_slice_luma, 0);
        }

        if $current.sps_chroma_format_idc != 0 {
            flag!($dir, $ctx, $rw, "sps_qtbtt_dual_tree_intra_flag", $current.sps_qtbtt_dual_tree_intra_flag);
        } else {
            infer!($dir, $current.sps_qtbtt_dual_tree_intra_flag, 0);
        }

        if $current.sps_qtbtt_dual_tree_intra_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_log2_diff_min_qt_min_cb_intra_slice_chroma", $current.sps_log2_diff_min_qt_min_cb_intra_slice_chroma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_cb_log2_size_y as i64);
            ue!($dir, $ctx, $rw, "sps_max_mtt_hierarchy_depth_intra_slice_chroma", $current.sps_max_mtt_hierarchy_depth_intra_slice_chroma, 0, 2 * (ctb_log2_size_y - min_cb_log2_size_y));
            if $current.sps_max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
                let min_qt_log2_size_intra_c: u32 = $current.sps_log2_diff_min_qt_min_cb_intra_slice_chroma as u32 + min_cb_log2_size_y;
                ue!($dir, $ctx, $rw, "sps_log2_diff_max_bt_min_qt_intra_slice_chroma", $current.sps_log2_diff_max_bt_min_qt_intra_slice_chroma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_intra_c as i64);
                ue!($dir, $ctx, $rw, "sps_log2_diff_max_tt_min_qt_intra_slice_chroma", $current.sps_log2_diff_max_tt_min_qt_intra_slice_chroma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_intra_c as i64);
            }
        } else {
            infer!($dir, $current.sps_log2_diff_min_qt_min_cb_intra_slice_chroma, 0);
            infer!($dir, $current.sps_max_mtt_hierarchy_depth_intra_slice_chroma, 0);
        }
        if $current.sps_max_mtt_hierarchy_depth_intra_slice_chroma == 0 {
            infer!($dir, $current.sps_log2_diff_max_bt_min_qt_intra_slice_chroma, 0);
            infer!($dir, $current.sps_log2_diff_max_tt_min_qt_intra_slice_chroma, 0);
        }

        ue!($dir, $ctx, $rw, "sps_log2_diff_min_qt_min_cb_inter_slice", $current.sps_log2_diff_min_qt_min_cb_inter_slice, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_cb_log2_size_y as i64);
        min_qt_log2_size_inter_y = $current.sps_log2_diff_min_qt_min_cb_inter_slice as u32 + min_cb_log2_size_y;

        ue!($dir, $ctx, $rw, "sps_max_mtt_hierarchy_depth_inter_slice", $current.sps_max_mtt_hierarchy_depth_inter_slice, 0, 2 * (ctb_log2_size_y - min_cb_log2_size_y));
        if $current.sps_max_mtt_hierarchy_depth_inter_slice != 0 {
            ue!($dir, $ctx, $rw, "sps_log2_diff_max_bt_min_qt_inter_slice", $current.sps_log2_diff_max_bt_min_qt_inter_slice, 0, ctb_log2_size_y as i64 - min_qt_log2_size_inter_y as i64);
            ue!($dir, $ctx, $rw, "sps_log2_diff_max_tt_min_qt_inter_slice", $current.sps_log2_diff_max_tt_min_qt_inter_slice, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_inter_y as i64);
        } else {
            infer!($dir, $current.sps_log2_diff_max_bt_min_qt_inter_slice, 0);
            infer!($dir, $current.sps_log2_diff_max_tt_min_qt_inter_slice, 0);
        }

        if ctb_size_y > 32 {
            flag!($dir, $ctx, $rw, "sps_max_luma_transform_size_64_flag", $current.sps_max_luma_transform_size_64_flag);
        } else {
            infer!($dir, $current.sps_max_luma_transform_size_64_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_transform_skip_enabled_flag", $current.sps_transform_skip_enabled_flag);
        if $current.sps_transform_skip_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_log2_transform_skip_max_size_minus2", $current.sps_log2_transform_skip_max_size_minus2, 0, 3);
            flag!($dir, $ctx, $rw, "sps_bdpcm_enabled_flag", $current.sps_bdpcm_enabled_flag);
        }

        flag!($dir, $ctx, $rw, "sps_mts_enabled_flag", $current.sps_mts_enabled_flag);
        if $current.sps_mts_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_explicit_mts_intra_enabled_flag", $current.sps_explicit_mts_intra_enabled_flag);
            flag!($dir, $ctx, $rw, "sps_explicit_mts_inter_enabled_flag", $current.sps_explicit_mts_inter_enabled_flag);
        } else {
            infer!($dir, $current.sps_explicit_mts_intra_enabled_flag, 0);
            infer!($dir, $current.sps_explicit_mts_inter_enabled_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_lfnst_enabled_flag", $current.sps_lfnst_enabled_flag);

        if $current.sps_chroma_format_idc != 0 {
            let mut num_qp_tables: u8;
            flag!($dir, $ctx, $rw, "sps_joint_cbcr_enabled_flag", $current.sps_joint_cbcr_enabled_flag);
            flag!($dir, $ctx, $rw, "sps_same_qp_table_for_chroma_flag", $current.sps_same_qp_table_for_chroma_flag);
            num_qp_tables = if $current.sps_same_qp_table_for_chroma_flag != 0 {
                1
            } else if $current.sps_joint_cbcr_enabled_flag != 0 {
                3
            } else {
                2
            };
            for i in 0..num_qp_tables as i32 {
                ses!($dir, $ctx, $rw, "sps_qp_table_start_minus26[i]", $current.sps_qp_table_start_minus26[i as usize], -26 - qp_bd_offset as i32, 36, 1, i);
                ues!($dir, $ctx, $rw, "sps_num_points_in_qp_table_minus1[i]", $current.sps_num_points_in_qp_table_minus1[i as usize], 0, 36 - $current.sps_qp_table_start_minus26[i as usize] as i64, 1, i);
                for j in 0..=$current.sps_num_points_in_qp_table_minus1[i as usize] as i32 {
                    let max: u32 = max_uint_bits(8);
                    ues!($dir, $ctx, $rw, "sps_delta_qp_in_val_minus1[i][j]", $current.sps_delta_qp_in_val_minus1[i as usize][j as usize], 0, max, 2, i, j);
                    ues!($dir, $ctx, $rw, "sps_delta_qp_diff_val[i][j]", $current.sps_delta_qp_diff_val[i as usize][j as usize], 0, max, 2, i, j);
                }
            }
        } else {
            infer!($dir, $current.sps_joint_cbcr_enabled_flag, 0);
            infer!($dir, $current.sps_same_qp_table_for_chroma_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_sao_enabled_flag", $current.sps_sao_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_alf_enabled_flag", $current.sps_alf_enabled_flag);
        if $current.sps_alf_enabled_flag != 0 && $current.sps_chroma_format_idc != 0 {
            flag!($dir, $ctx, $rw, "sps_ccalf_enabled_flag", $current.sps_ccalf_enabled_flag);
        } else {
            infer!($dir, $current.sps_ccalf_enabled_flag, 0);
        }
        flag!($dir, $ctx, $rw, "sps_lmcs_enabled_flag", $current.sps_lmcs_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_weighted_pred_flag", $current.sps_weighted_pred_flag);
        flag!($dir, $ctx, $rw, "sps_weighted_bipred_flag", $current.sps_weighted_bipred_flag);
        flag!($dir, $ctx, $rw, "sps_long_term_ref_pics_flag", $current.sps_long_term_ref_pics_flag);
        if $current.sps_video_parameter_set_id > 0 {
            flag!($dir, $ctx, $rw, "sps_inter_layer_prediction_enabled_flag", $current.sps_inter_layer_prediction_enabled_flag);
        } else {
            infer!($dir, $current.sps_inter_layer_prediction_enabled_flag, 0);
        }
        flag!($dir, $ctx, $rw, "sps_idr_rpl_present_flag", $current.sps_idr_rpl_present_flag);
        flag!($dir, $ctx, $rw, "sps_rpl1_same_as_rpl0_flag", $current.sps_rpl1_same_as_rpl0_flag);

        // The C passes `current` (the SPS being parsed) as the const `sps`
        // argument while mutating current->sps_ref_pic_list_struct[i][j].
        // Rust cannot hold &current (whole) and &mut current.field at once,
        // so a value clone of the SPS is used: every field ref_pic_list_struct
        // reads is already set here, and it never reads sps_ref_pic_list_struct.
        let sps_for_rpl = (*$current).clone();
        for i in 0..(if $current.sps_rpl1_same_as_rpl0_flag != 0 { 1 } else { 2 }) {
            ues!($dir, $ctx, $rw, "sps_num_ref_pic_lists[i]", $current.sps_num_ref_pic_lists[i as usize], 0, VVC_MAX_REF_PIC_LISTS as i64, 1, i);
            for j in 0..$current.sps_num_ref_pic_lists[i as usize] as i32 {
                cbs_h266_ref_pic_list_struct!($dir, $ctx, $rw, mref!($dir, $current.sps_ref_pic_list_struct[i as usize][j as usize]), i as u8, j as u8, &sps_for_rpl)?;
            }
        }

        if $current.sps_rpl1_same_as_rpl0_flag != 0 {
            $current.sps_num_ref_pic_lists[1] = $current.sps_num_ref_pic_lists[0];
            for j in 0..$current.sps_num_ref_pic_lists[0] as usize {
                $current.sps_ref_pic_list_struct[1][j] = $current.sps_ref_pic_list_struct[0][j].clone();
            }
        }

        flag!($dir, $ctx, $rw, "sps_ref_wraparound_enabled_flag", $current.sps_ref_wraparound_enabled_flag);

        flag!($dir, $ctx, $rw, "sps_temporal_mvp_enabled_flag", $current.sps_temporal_mvp_enabled_flag);
        if $current.sps_temporal_mvp_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_sbtmvp_enabled_flag", $current.sps_sbtmvp_enabled_flag);
        } else {
            infer!($dir, $current.sps_sbtmvp_enabled_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_amvr_enabled_flag", $current.sps_amvr_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_bdof_enabled_flag", $current.sps_bdof_enabled_flag);
        if $current.sps_bdof_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_bdof_control_present_in_ph_flag", $current.sps_bdof_control_present_in_ph_flag);
        } else {
            infer!($dir, $current.sps_bdof_control_present_in_ph_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_smvd_enabled_flag", $current.sps_smvd_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_dmvr_enabled_flag", $current.sps_dmvr_enabled_flag);
        if $current.sps_dmvr_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_dmvr_control_present_in_ph_flag", $current.sps_dmvr_control_present_in_ph_flag);
        } else {
            infer!($dir, $current.sps_dmvr_control_present_in_ph_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_mmvd_enabled_flag", $current.sps_mmvd_enabled_flag);
        if $current.sps_mmvd_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_mmvd_fullpel_only_enabled_flag", $current.sps_mmvd_fullpel_only_enabled_flag);
        } else {
            infer!($dir, $current.sps_mmvd_fullpel_only_enabled_flag, 0);
        }

        ue!($dir, $ctx, $rw, "sps_six_minus_max_num_merge_cand", $current.sps_six_minus_max_num_merge_cand, 0, 5);
        max_num_merge_cand = 6 - $current.sps_six_minus_max_num_merge_cand as u32;

        flag!($dir, $ctx, $rw, "sps_sbt_enabled_flag", $current.sps_sbt_enabled_flag);

        flag!($dir, $ctx, $rw, "sps_affine_enabled_flag", $current.sps_affine_enabled_flag);
        if $current.sps_affine_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_five_minus_max_num_subblock_merge_cand", $current.sps_five_minus_max_num_subblock_merge_cand, 0, 5 - $current.sps_sbtmvp_enabled_flag as i64);
            flag!($dir, $ctx, $rw, "sps_6param_affine_enabled_flag", $current.sps_6param_affine_enabled_flag);
            if $current.sps_amvr_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "sps_affine_amvr_enabled_flag", $current.sps_affine_amvr_enabled_flag);
            } else {
                infer!($dir, $current.sps_affine_amvr_enabled_flag, 0);
            }
            flag!($dir, $ctx, $rw, "sps_affine_prof_enabled_flag", $current.sps_affine_prof_enabled_flag);
            if $current.sps_affine_prof_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "sps_prof_control_present_in_ph_flag", $current.sps_prof_control_present_in_ph_flag);
            } else {
                infer!($dir, $current.sps_prof_control_present_in_ph_flag, 0);
            }
        } else {
            infer!($dir, $current.sps_6param_affine_enabled_flag, 0);
            infer!($dir, $current.sps_affine_amvr_enabled_flag, 0);
            infer!($dir, $current.sps_affine_prof_enabled_flag, 0);
            infer!($dir, $current.sps_prof_control_present_in_ph_flag, 0);
        }

        flag!($dir, $ctx, $rw, "sps_bcw_enabled_flag", $current.sps_bcw_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_ciip_enabled_flag", $current.sps_ciip_enabled_flag);

        if max_num_merge_cand >= 2 {
            flag!($dir, $ctx, $rw, "sps_gpm_enabled_flag", $current.sps_gpm_enabled_flag);
            if $current.sps_gpm_enabled_flag != 0 && max_num_merge_cand >= 3 {
                ue!($dir, $ctx, $rw, "sps_max_num_merge_cand_minus_max_num_gpm_cand", $current.sps_max_num_merge_cand_minus_max_num_gpm_cand, 0, max_num_merge_cand as i64 - 2);
            }
        } else {
            infer!($dir, $current.sps_gpm_enabled_flag, 0);
        }

        ue!($dir, $ctx, $rw, "sps_log2_parallel_merge_level_minus2", $current.sps_log2_parallel_merge_level_minus2, 0, ctb_log2_size_y as i64 - 2);

        flag!($dir, $ctx, $rw, "sps_isp_enabled_flag", $current.sps_isp_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_mrl_enabled_flag", $current.sps_mrl_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_mip_enabled_flag", $current.sps_mip_enabled_flag);

        if $current.sps_chroma_format_idc != 0 {
            flag!($dir, $ctx, $rw, "sps_cclm_enabled_flag", $current.sps_cclm_enabled_flag);
        } else {
            infer!($dir, $current.sps_cclm_enabled_flag, 0);
        }
        if $current.sps_chroma_format_idc == 1 {
            flag!($dir, $ctx, $rw, "sps_chroma_horizontal_collocated_flag", $current.sps_chroma_horizontal_collocated_flag);
            flag!($dir, $ctx, $rw, "sps_chroma_vertical_collocated_flag", $current.sps_chroma_vertical_collocated_flag);
        } else {
            infer!($dir, $current.sps_chroma_horizontal_collocated_flag, 1);
            infer!($dir, $current.sps_chroma_vertical_collocated_flag, 1);
        }

        flag!($dir, $ctx, $rw, "sps_palette_enabled_flag", $current.sps_palette_enabled_flag);
        if $current.sps_chroma_format_idc == 3 && $current.sps_max_luma_transform_size_64_flag == 0 {
            flag!($dir, $ctx, $rw, "sps_act_enabled_flag", $current.sps_act_enabled_flag);
        } else {
            infer!($dir, $current.sps_act_enabled_flag, 0);
        }
        if $current.sps_transform_skip_enabled_flag != 0 || $current.sps_palette_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_min_qp_prime_ts", $current.sps_min_qp_prime_ts, 0, 8);
        }

        flag!($dir, $ctx, $rw, "sps_ibc_enabled_flag", $current.sps_ibc_enabled_flag);
        if $current.sps_ibc_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_six_minus_max_num_ibc_merge_cand", $current.sps_six_minus_max_num_ibc_merge_cand, 0, 5);
        }

        flag!($dir, $ctx, $rw, "sps_ladf_enabled_flag", $current.sps_ladf_enabled_flag);
        if $current.sps_ladf_enabled_flag != 0 {
            ub!($dir, $ctx, $rw, 2, "sps_num_ladf_intervals_minus2", $current.sps_num_ladf_intervals_minus2);
            se!($dir, $ctx, $rw, "sps_ladf_lowest_interval_qp_offset", $current.sps_ladf_lowest_interval_qp_offset, -63, 63);
            for i in 0..=$current.sps_num_ladf_intervals_minus2 as i32 {
                ses!($dir, $ctx, $rw, "sps_ladf_qp_offset[i]", $current.sps_ladf_qp_offset[i as usize], -63, 63, 1, i);
                ues!($dir, $ctx, $rw, "sps_ladf_delta_threshold_minus1[i]", $current.sps_ladf_delta_threshold_minus1[i as usize], 0, (2u64 << (8 + $current.sps_bitdepth_minus8 as u32)) as i64 - 3, 1, i);
            }
        }

        flag!($dir, $ctx, $rw, "sps_explicit_scaling_list_enabled_flag", $current.sps_explicit_scaling_list_enabled_flag);
        if $current.sps_lfnst_enabled_flag != 0 && $current.sps_explicit_scaling_list_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_scaling_matrix_for_lfnst_disabled_flag", $current.sps_scaling_matrix_for_lfnst_disabled_flag);
        }

        if $current.sps_act_enabled_flag != 0 && $current.sps_explicit_scaling_list_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_scaling_matrix_for_alternative_colour_space_disabled_flag", $current.sps_scaling_matrix_for_alternative_colour_space_disabled_flag);
        } else {
            infer!($dir, $current.sps_scaling_matrix_for_alternative_colour_space_disabled_flag, 0);
        }
        if $current.sps_scaling_matrix_for_alternative_colour_space_disabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_scaling_matrix_designated_colour_space_flag", $current.sps_scaling_matrix_designated_colour_space_flag);
        }

        flag!($dir, $ctx, $rw, "sps_dep_quant_enabled_flag", $current.sps_dep_quant_enabled_flag);
        flag!($dir, $ctx, $rw, "sps_sign_data_hiding_enabled_flag", $current.sps_sign_data_hiding_enabled_flag);

        flag!($dir, $ctx, $rw, "sps_virtual_boundaries_enabled_flag", $current.sps_virtual_boundaries_enabled_flag);
        if $current.sps_virtual_boundaries_enabled_flag != 0 {
            u!($dir, $ctx, $rw, 1, "sps_virtual_boundaries_present_flag", $current.sps_virtual_boundaries_present_flag, 0, !$current.sps_res_change_in_clvs_allowed_flag);
            if $current.sps_virtual_boundaries_present_flag != 0 {
                ue!($dir, $ctx, $rw, "sps_num_ver_virtual_boundaries", $current.sps_num_ver_virtual_boundaries, 0, if $current.sps_pic_width_max_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
                for i in 0..$current.sps_num_ver_virtual_boundaries as i32 {
                    ues!($dir, $ctx, $rw, "sps_virtual_boundary_pos_x_minus1[i]", $current.sps_virtual_boundary_pos_x_minus1[i as usize], 0, ($current.sps_pic_width_max_in_luma_samples as i64 + 7) / 8 - 2, 1, i);
                }
                ue!($dir, $ctx, $rw, "sps_num_hor_virtual_boundaries", $current.sps_num_hor_virtual_boundaries, 0, if $current.sps_pic_height_max_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
                for i in 0..$current.sps_num_hor_virtual_boundaries as i32 {
                    ues!($dir, $ctx, $rw, "sps_virtual_boundary_pos_y_minus1[i]", $current.sps_virtual_boundary_pos_y_minus1[i as usize], 0, ($current.sps_pic_height_max_in_luma_samples as i64 + 7) / 8 - 2, 1, i);
                }
            }
        } else {
            infer!($dir, $current.sps_virtual_boundaries_present_flag, 0);
            infer!($dir, $current.sps_num_ver_virtual_boundaries, 0);
            infer!($dir, $current.sps_num_hor_virtual_boundaries, 0);
        }

        if $current.sps_ptl_dpb_hrd_params_present_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_timing_hrd_params_present_flag", $current.sps_timing_hrd_params_present_flag);
            if $current.sps_timing_hrd_params_present_flag != 0 {
                let mut first_sublayer: u8;
                cbs_h266_general_timing_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.sps_general_timing_hrd_parameters))?;
                if $current.sps_max_sublayers_minus1 > 0 {
                    flag!($dir, $ctx, $rw, "sps_sublayer_cpb_params_present_flag", $current.sps_sublayer_cpb_params_present_flag);
                } else {
                    infer!($dir, $current.sps_sublayer_cpb_params_present_flag, 0);
                }
                first_sublayer = if $current.sps_sublayer_cpb_params_present_flag != 0 {
                    0
                } else {
                    $current.sps_max_sublayers_minus1
                };
                cbs_h266_ols_timing_hrd_parameters!($dir, $ctx, $rw, mref!($dir, $current.sps_ols_timing_hrd_parameters), first_sublayer, $current.sps_max_sublayers_minus1, &$current.sps_general_timing_hrd_parameters)?;
            }
        }

        flag!($dir, $ctx, $rw, "sps_field_seq_flag", $current.sps_field_seq_flag);
        flag!($dir, $ctx, $rw, "sps_vui_parameters_present_flag", $current.sps_vui_parameters_present_flag);
        if $current.sps_vui_parameters_present_flag != 0 {
            ue!($dir, $ctx, $rw, "sps_vui_payload_size_minus1", $current.sps_vui_payload_size_minus1, 0, 1023);
            while byte_alignment!($dir, $rw) != 0 {
                fixed!($dir, $ctx, $rw, 1, "sps_vui_alignment_zero_bit", 0);
            }
            cbs_h266_vui_payload!($dir, $ctx, $rw, mref!($dir, $current.vui), $current.sps_vui_payload_size_minus1 + 1, $current.sps_chroma_format_idc)?;
        } else {
            cbs_h266_vui_parameters_default!($dir, $ctx, $rw, mref!($dir, $current.vui))?;
        }

        flag!($dir, $ctx, $rw, "sps_extension_flag", $current.sps_extension_flag);
        if $current.sps_extension_flag != 0 {
            flag!($dir, $ctx, $rw, "sps_range_extension_flag", $current.sps_range_extension_flag);
            ub!($dir, $ctx, $rw, 7, "sps_extension_7bits", $current.sps_extension_7bits);

            if $current.sps_range_extension_flag != 0 {
                if $current.sps_bitdepth_minus8 <= 10 - 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                cbs_h266_sps_range_extension!($dir, $ctx, $rw, $current)?;
            } else {
                infer!($dir, $current.sps_extended_precision_flag, 0);
                infer!($dir, $current.sps_ts_residual_coding_rice_present_in_sh_flag, 0);
                infer!($dir, $current.sps_rrc_rice_extension_flag, 0);
                infer!($dir, $current.sps_persistent_rice_adaptation_enabled_flag, 0);
                infer!($dir, $current.sps_reverse_last_sig_coeff_enabled_flag, 0);
            }
        } else {
            infer!($dir, $current.sps_range_extension_flag, 0);
            infer!($dir, $current.sps_extension_7bits, 0);
            infer!($dir, $current.sps_extended_precision_flag, 0);
            infer!($dir, $current.sps_ts_residual_coding_rice_present_in_sh_flag, 0);
            infer!($dir, $current.sps_rrc_rice_extension_flag, 0);
            infer!($dir, $current.sps_persistent_rice_adaptation_enabled_flag, 0);
            infer!($dir, $current.sps_reverse_last_sig_coeff_enabled_flag, 0);
        }

        if $current.sps_extension_7bits != 0 {
            cbs_h266_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }

        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;

        Ok(())
    }};
}

/// `cbs_h266_read_sps`.
pub fn cbs_h266_read_sps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSPS,
) -> Result<(), i32> {
    cbs_h266_sps_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_sps`.
pub fn cbs_h266_write_sps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawSPS,
) -> Result<(), i32> {
    cbs_h266_sps_body!(write, ctx, rw, current)
}


macro_rules! cbs_h266_pps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let mut sps: Option<Arc<H266RawSPS>>;
        let mut min_cb_size_y: u32;
        let mut divisor: u32;
        let mut ctb_size_y: u32;
        let mut pic_width_in_ctbs_y: u32;
        let mut pic_height_in_ctbs_y: u32;
        let mut sub_width_c: u8;
        let mut sub_height_c: u8;
        let mut qp_bd_offset: u8;

        header!($ctx, "Picture Parameter Set");

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_PPS_NUT as i32)?;

        ub!($dir, $ctx, $rw, 6, "pps_pic_parameter_set_id", $current.pps_pic_parameter_set_id);
        ub!($dir, $ctx, $rw, 4, "pps_seq_parameter_set_id", $current.pps_seq_parameter_set_id);
        sps = $ctx.priv_data.sps[$current.pps_seq_parameter_set_id as usize].clone();
        let sps = match sps {
            Some(s) => s,
            None => {
                av_log_error!("SPS id {} not available.\n", $current.pps_seq_parameter_set_id);
                return Err(AVERROR_INVALIDDATA);
            }
        };

        flag!($dir, $ctx, $rw, "pps_mixed_nalu_types_in_pic_flag", $current.pps_mixed_nalu_types_in_pic_flag);
        ue!($dir, $ctx, $rw, "pps_pic_width_in_luma_samples", $current.pps_pic_width_in_luma_samples, 1, sps.sps_pic_width_max_in_luma_samples);
        ue!($dir, $ctx, $rw, "pps_pic_height_in_luma_samples", $current.pps_pic_height_in_luma_samples, 1, sps.sps_pic_height_max_in_luma_samples);

        min_cb_size_y = 1u32 << (sps.sps_log2_min_luma_coding_block_size_minus2 as u32 + 2);
        divisor = ff_max_u32(min_cb_size_y, 8);
        if $current.pps_pic_width_in_luma_samples as u32 % divisor != 0
            || $current.pps_pic_height_in_luma_samples as u32 % divisor != 0
        {
            av_log_error!(
                "Invalid dimensions: {}x{} not divisible by {}, MinCbSizeY = {}.\n",
                $current.pps_pic_width_in_luma_samples, $current.pps_pic_height_in_luma_samples, divisor, min_cb_size_y
            );
            return Err(AVERROR_INVALIDDATA);
        }
        if sps.sps_res_change_in_clvs_allowed_flag == 0
            && ($current.pps_pic_width_in_luma_samples != sps.sps_pic_width_max_in_luma_samples
                || $current.pps_pic_height_in_luma_samples != sps.sps_pic_height_max_in_luma_samples)
        {
            av_log_error!(
                "Resolution change is not allowed, in max resolution ({}x{}) mismatched with pps({}x{}).\n",
                sps.sps_pic_width_max_in_luma_samples, sps.sps_pic_height_max_in_luma_samples,
                $current.pps_pic_width_in_luma_samples, $current.pps_pic_height_in_luma_samples
            );
            return Err(AVERROR_INVALIDDATA);
        }

        ctb_size_y = 1u32 << (sps.sps_log2_ctu_size_minus5 as u32 + 5);
        if sps.sps_ref_wraparound_enabled_flag != 0 {
            if (ctb_size_y / min_cb_size_y + 1)
                > ($current.pps_pic_width_in_luma_samples as u32 / min_cb_size_y - 1)
            {
                av_log_error!(
                    "Invalid width({}), ctb_size_y = {}, min_cb_size_y = {}.\n",
                    $current.pps_pic_width_in_luma_samples, ctb_size_y, min_cb_size_y
                );
                return Err(AVERROR_INVALIDDATA);
            }
        }

        flag!($dir, $ctx, $rw, "pps_conformance_window_flag", $current.pps_conformance_window_flag);
        if $current.pps_pic_width_in_luma_samples == sps.sps_pic_width_max_in_luma_samples
            && $current.pps_pic_height_in_luma_samples == sps.sps_pic_height_max_in_luma_samples
            && $current.pps_conformance_window_flag != 0
        {
            av_log_error!("Conformance window flag should not true.\n");
            return Err(AVERROR_INVALIDDATA);
        }

        sub_width_c = H266_SUB_WIDTH_C[sps.sps_chroma_format_idc as usize];
        sub_height_c = H266_SUB_HEIGHT_C[sps.sps_chroma_format_idc as usize];
        if $current.pps_conformance_window_flag != 0 {
            ue!($dir, $ctx, $rw, "pps_conf_win_left_offset", $current.pps_conf_win_left_offset, 0, $current.pps_pic_width_in_luma_samples);
            ue!($dir, $ctx, $rw, "pps_conf_win_right_offset", $current.pps_conf_win_right_offset, 0, $current.pps_pic_width_in_luma_samples);
            ue!($dir, $ctx, $rw, "pps_conf_win_top_offset", $current.pps_conf_win_top_offset, 0, $current.pps_pic_height_in_luma_samples);
            ue!($dir, $ctx, $rw, "pps_conf_win_bottom_offset", $current.pps_conf_win_bottom_offset, 0, $current.pps_pic_height_in_luma_samples);
            if sub_width_c as u32 * ($current.pps_conf_win_left_offset as u32 + $current.pps_conf_win_right_offset as u32) >= $current.pps_pic_width_in_luma_samples as u32
                || sub_height_c as u32 * ($current.pps_conf_win_top_offset as u32 + $current.pps_conf_win_bottom_offset as u32) >= $current.pps_pic_height_in_luma_samples as u32
            {
                av_log_error!(
                    "Invalid pps conformance window: ({}, {}, {}, {}), resolution is {}x{}, sub wxh is {}x{}.\n",
                    $current.pps_conf_win_left_offset, $current.pps_conf_win_right_offset,
                    $current.pps_conf_win_top_offset, $current.pps_conf_win_bottom_offset,
                    $current.pps_pic_width_in_luma_samples, $current.pps_pic_height_in_luma_samples,
                    sub_width_c, sub_height_c
                );
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            if $current.pps_pic_width_in_luma_samples == sps.sps_pic_width_max_in_luma_samples
                && $current.pps_pic_height_in_luma_samples == sps.sps_pic_height_max_in_luma_samples
            {
                infer!($dir, $current.pps_conf_win_left_offset, sps.sps_conf_win_left_offset);
                infer!($dir, $current.pps_conf_win_right_offset, sps.sps_conf_win_right_offset);
                infer!($dir, $current.pps_conf_win_top_offset, sps.sps_conf_win_top_offset);
                infer!($dir, $current.pps_conf_win_bottom_offset, sps.sps_conf_win_bottom_offset);
            } else {
                infer!($dir, $current.pps_conf_win_left_offset, 0);
                infer!($dir, $current.pps_conf_win_right_offset, 0);
                infer!($dir, $current.pps_conf_win_top_offset, 0);
                infer!($dir, $current.pps_conf_win_bottom_offset, 0);
            }
        }

        flag!($dir, $ctx, $rw, "pps_scaling_window_explicit_signalling_flag", $current.pps_scaling_window_explicit_signalling_flag);
        if sps.sps_ref_pic_resampling_enabled_flag == 0 && $current.pps_scaling_window_explicit_signalling_flag != 0 {
            av_log_error!("Invalid data: sps_ref_pic_resampling_enabled_flag is false, but pps_scaling_window_explicit_signalling_flag is true.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        if $current.pps_scaling_window_explicit_signalling_flag != 0 {
            se!($dir, $ctx, $rw, "pps_scaling_win_left_offset", $current.pps_scaling_win_left_offset, -($current.pps_pic_width_in_luma_samples as i32 * 15 / sub_width_c as i32), $current.pps_pic_width_in_luma_samples as i32 / sub_width_c as i32);
            se!($dir, $ctx, $rw, "pps_scaling_win_right_offset", $current.pps_scaling_win_right_offset, -($current.pps_pic_width_in_luma_samples as i32 * 15 / sub_width_c as i32), $current.pps_pic_width_in_luma_samples as i32 / sub_width_c as i32);
            se!($dir, $ctx, $rw, "pps_scaling_win_top_offset", $current.pps_scaling_win_top_offset, -($current.pps_pic_height_in_luma_samples as i32 * 15 / sub_height_c as i32), $current.pps_pic_height_in_luma_samples as i32 / sub_height_c as i32);
            se!($dir, $ctx, $rw, "pps_scaling_win_bottom_offset", $current.pps_scaling_win_bottom_offset, -($current.pps_pic_height_in_luma_samples as i32 * 15 / sub_height_c as i32), $current.pps_pic_height_in_luma_samples as i32 / sub_height_c as i32);
            if sub_width_c as u32 * ($current.pps_scaling_win_left_offset as u32 + $current.pps_scaling_win_right_offset as u32) >= $current.pps_pic_width_in_luma_samples as u32
                || sub_height_c as u32 * ($current.pps_scaling_win_top_offset as u32 + $current.pps_scaling_win_bottom_offset as u32) >= $current.pps_pic_height_in_luma_samples as u32
            {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            infer!($dir, $current.pps_scaling_win_left_offset, $current.pps_conf_win_left_offset);
            infer!($dir, $current.pps_scaling_win_right_offset, $current.pps_conf_win_right_offset);
            infer!($dir, $current.pps_scaling_win_top_offset, $current.pps_conf_win_top_offset);
            infer!($dir, $current.pps_scaling_win_bottom_offset, $current.pps_conf_win_bottom_offset);
        }

        flag!($dir, $ctx, $rw, "pps_output_flag_present_flag", $current.pps_output_flag_present_flag);
        flag!($dir, $ctx, $rw, "pps_no_pic_partition_flag", $current.pps_no_pic_partition_flag);
        flag!($dir, $ctx, $rw, "pps_subpic_id_mapping_present_flag", $current.pps_subpic_id_mapping_present_flag);

        if $current.pps_subpic_id_mapping_present_flag != 0 {
            if $current.pps_no_pic_partition_flag == 0 {
                ue!($dir, $ctx, $rw, "pps_num_subpics_minus1", $current.pps_num_subpics_minus1, sps.sps_num_subpics_minus1, sps.sps_num_subpics_minus1);
            } else {
                infer!($dir, $current.pps_num_subpics_minus1, 0);
            }
            ue!($dir, $ctx, $rw, "pps_subpic_id_len_minus1", $current.pps_subpic_id_len_minus1, sps.sps_subpic_id_len_minus1, sps.sps_subpic_id_len_minus1);
            for i in 0..=$current.pps_num_subpics_minus1 as i32 {
                ubs!($dir, $ctx, $rw, sps.sps_subpic_id_len_minus1 + 1, "pps_subpic_id[i]", $current.pps_subpic_id[i as usize], 1, i);
            }
        }

        for i in 0..=sps.sps_num_subpics_minus1 as i32 {
            if sps.sps_subpic_id_mapping_explicitly_signalled_flag != 0 {
                $current.sub_pic_id_val[i as usize] = if $current.pps_subpic_id_mapping_present_flag != 0 {
                    $current.pps_subpic_id[i as usize]
                } else {
                    sps.sps_subpic_id[i as usize] as u16
                };
            } else {
                $current.sub_pic_id_val[i as usize] = i as u16;
            }
        }

        pic_width_in_ctbs_y = av_ceil_rshift($current.pps_pic_width_in_luma_samples as u32, sps.sps_log2_ctu_size_minus5 as u32 + 5);
        pic_height_in_ctbs_y = av_ceil_rshift($current.pps_pic_height_in_luma_samples as u32, sps.sps_log2_ctu_size_minus5 as u32 + 5);
        if $current.pps_no_pic_partition_flag == 0 {
            let mut exp_tile_width: u32 = 0;
            let mut exp_tile_height: u32 = 0;
            let mut unified_size: u32;
            let mut remaining_size: u32;

            u!($dir, $ctx, $rw, 2, "pps_log2_ctu_size_minus5", $current.pps_log2_ctu_size_minus5, sps.sps_log2_ctu_size_minus5, sps.sps_log2_ctu_size_minus5);
            ue!($dir, $ctx, $rw, "pps_num_exp_tile_columns_minus1", $current.pps_num_exp_tile_columns_minus1, 0, ff_min_u32(pic_width_in_ctbs_y - 1, VVC_MAX_TILE_COLUMNS as u32 - 1));
            ue!($dir, $ctx, $rw, "pps_num_exp_tile_rows_minus1", $current.pps_num_exp_tile_rows_minus1, 0, ff_min_u32(pic_height_in_ctbs_y - 1, VVC_MAX_TILE_ROWS as u32 - 1));

            for i in 0..=$current.pps_num_exp_tile_columns_minus1 as i32 {
                ues!($dir, $ctx, $rw, "pps_tile_column_width_minus1[i]", $current.pps_tile_column_width_minus1[i as usize], 0, pic_width_in_ctbs_y as i64 - exp_tile_width as i64 - 1, 1, i);
                exp_tile_width += $current.pps_tile_column_width_minus1[i as usize] as u32 + 1;
            }
            for i in 0..=$current.pps_num_exp_tile_rows_minus1 as i32 {
                ues!($dir, $ctx, $rw, "pps_tile_row_height_minus1[i]", $current.pps_tile_row_height_minus1[i as usize], 0, pic_height_in_ctbs_y as i64 - exp_tile_height as i64 - 1, 1, i);
                exp_tile_height += $current.pps_tile_row_height_minus1[i as usize] as u32 + 1;
            }

            remaining_size = pic_width_in_ctbs_y;
            i = 0;
            while i <= $current.pps_num_exp_tile_columns_minus1 as i32 {
                if $current.pps_tile_column_width_minus1[i as usize] as u32 >= remaining_size {
                    av_log_error!("Tile column width({}) exceeds picture width\n", i);
                    return Err(AVERROR_INVALIDDATA);
                }
                $current.col_width_val[i as usize] = $current.pps_tile_column_width_minus1[i as usize] + 1;
                remaining_size -= $current.pps_tile_column_width_minus1[i as usize] as u32 + 1;
                i += 1;
            }
            // C: unified_size = current->pps_tile_column_width_minus1[i - 1] + 1;
            unified_size = $current.pps_tile_column_width_minus1[(i - 1) as usize] as u32 + 1;
            while remaining_size > 0 {
                if i == VVC_MAX_TILE_COLUMNS as i32 {
                    av_log_error!("Exceeded maximum tile columns ({}) (remaining size: {})\n", VVC_MAX_TILE_COLUMNS, remaining_size);
                    return Err(AVERROR_INVALIDDATA);
                }
                unified_size = ff_min_u32(remaining_size, unified_size);
                $current.col_width_val[i as usize] = unified_size as u16;
                remaining_size -= unified_size;
                i += 1;
            }
            $current.num_tile_columns = i as u16;

            remaining_size = pic_height_in_ctbs_y;
            i = 0;
            while i <= $current.pps_num_exp_tile_rows_minus1 as i32 {
                if $current.pps_tile_row_height_minus1[i as usize] as u32 >= remaining_size {
                    av_log_error!("Tile row height({}) exceeds picture height\n", i);
                    return Err(AVERROR_INVALIDDATA);
                }
                $current.row_height_val[i as usize] = $current.pps_tile_row_height_minus1[i as usize] + 1;
                remaining_size -= $current.pps_tile_row_height_minus1[i as usize] as u32 + 1;
                i += 1;
            }
            // C: unified_size = current->pps_tile_row_height_minus1[i - 1] + 1;
            unified_size = $current.pps_tile_row_height_minus1[(i - 1) as usize] as u32 + 1;

            while remaining_size > 0 {
                if i == VVC_MAX_TILE_ROWS as i32 {
                    av_log_error!("Exceeded maximum tile rows ({}) (remaining size: {})\n", VVC_MAX_TILE_ROWS, remaining_size);
                    return Err(AVERROR_INVALIDDATA);
                }
                unified_size = ff_min_u32(remaining_size, unified_size);
                $current.row_height_val[i as usize] = unified_size as u16;
                remaining_size -= unified_size;
                i += 1;
            }
            $current.num_tile_rows = i as u16;

            $current.num_tiles_in_pic = ($current.num_tile_columns as u32 * $current.num_tile_rows as u32) as u16;
            if $current.num_tiles_in_pic as u32 > VVC_MAX_TILES_PER_AU {
                av_log_error!("NumTilesInPic({}) > than VVC_MAX_TILES_PER_AU({})\n", $current.num_tiles_in_pic, VVC_MAX_TILES_PER_AU);
                return Err(AVERROR_INVALIDDATA);
            }

            if $current.num_tiles_in_pic > 1 {
                flag!($dir, $ctx, $rw, "pps_loop_filter_across_tiles_enabled_flag", $current.pps_loop_filter_across_tiles_enabled_flag);
                flag!($dir, $ctx, $rw, "pps_rect_slice_flag", $current.pps_rect_slice_flag);
            } else {
                infer!($dir, $current.pps_loop_filter_across_tiles_enabled_flag, 0);
                infer!($dir, $current.pps_rect_slice_flag, 1);
            }
            if $current.pps_rect_slice_flag != 0 {
                flag!($dir, $ctx, $rw, "pps_single_slice_per_subpic_flag", $current.pps_single_slice_per_subpic_flag);
            } else {
                infer!($dir, $current.pps_single_slice_per_subpic_flag, 1);
            }
            if $current.pps_rect_slice_flag != 0 && $current.pps_single_slice_per_subpic_flag == 0 {
                let mut j: i32;
                let mut num_slices: i32 = 0;
                let mut tile_idx: u16 = 0;
                let mut tile_x: u16;
                let mut tile_y: u16;
                let mut ctu_x: u16;
                let mut ctu_y: u16;
                let mut slice_top_left_ctu_x = [0u16; VVC_MAX_SLICES];
                let mut slice_top_left_ctu_y = [0u16; VVC_MAX_SLICES];
                ue!($dir, $ctx, $rw, "pps_num_slices_in_pic_minus1", $current.pps_num_slices_in_pic_minus1, 0, VVC_MAX_SLICES as i64 - 1);
                if $current.pps_num_slices_in_pic_minus1 > 1 {
                    flag!($dir, $ctx, $rw, "pps_tile_idx_delta_present_flag", $current.pps_tile_idx_delta_present_flag);
                } else {
                    infer!($dir, $current.pps_tile_idx_delta_present_flag, 0);
                }
                i = 0;
                while i < $current.pps_num_slices_in_pic_minus1 as i32 {
                    $current.slice_top_left_tile_idx[i as usize] = tile_idx;
                    tile_x = tile_idx % $current.num_tile_columns;
                    tile_y = tile_idx / $current.num_tile_columns;
                    if tile_y >= $current.num_tile_rows {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if tile_x != $current.num_tile_columns - 1 {
                        ues!($dir, $ctx, $rw, "pps_slice_width_in_tiles_minus1[i]", $current.pps_slice_width_in_tiles_minus1[i as usize], 0, $current.num_tile_columns as i64 - 1 - tile_x as i64, 1, i);
                    } else {
                        infer!($dir, $current.pps_slice_width_in_tiles_minus1[i as usize], 0);
                    }
                    if tile_y != $current.num_tile_rows - 1
                        && ($current.pps_tile_idx_delta_present_flag != 0 || tile_x == 0)
                    {
                        ues!($dir, $ctx, $rw, "pps_slice_height_in_tiles_minus1[i]", $current.pps_slice_height_in_tiles_minus1[i as usize], 0, $current.num_tile_rows as i64 - 1 - tile_y as i64, 1, i);
                    } else {
                        if tile_y == $current.num_tile_rows - 1 {
                            infer!($dir, $current.pps_slice_height_in_tiles_minus1[i as usize], 0);
                        } else {
                            infer!($dir, $current.pps_slice_height_in_tiles_minus1[i as usize], $current.pps_slice_height_in_tiles_minus1[i as usize - 1]);
                        }
                    }

                    ctu_x = 0;
                    ctu_y = 0;
                    for j in 0..tile_x as i32 {
                        ctu_x += $current.col_width_val[j as usize];
                    }
                    for j in 0..tile_y as i32 {
                        ctu_y += $current.row_height_val[j as usize];
                    }
                    if $current.pps_slice_width_in_tiles_minus1[i as usize] == 0
                        && $current.pps_slice_height_in_tiles_minus1[i as usize] == 0
                        && $current.row_height_val[tile_y as usize] > 1
                    {
                        let mut uniform_slice_height: u16;
                        let mut remaining_height_in_ctbs_y: u16;
                        remaining_height_in_ctbs_y = $current.row_height_val[tile_y as usize];
                        ues!($dir, $ctx, $rw, "pps_num_exp_slices_in_tile[i]", $current.pps_num_exp_slices_in_tile[i as usize], 0, $current.row_height_val[tile_y as usize] as i64 - 1, 1, i);
                        if $current.pps_num_exp_slices_in_tile[i as usize] == 0 {
                            $current.num_slices_in_tile[i as usize] = 1;
                            $current.slice_height_in_ctus[i as usize] = $current.row_height_val[tile_y as usize];
                            slice_top_left_ctu_x[i as usize] = ctu_x;
                            slice_top_left_ctu_y[i as usize] = ctu_y;
                        } else {
                            let mut slice_height_in_ctus: u16;
                            let mut num_uniform_slices: i32;

                            if i + $current.pps_num_exp_slices_in_tile[i as usize] as i32 > $current.pps_num_slices_in_pic_minus1 as i32 + 1 {
                                return Err(AVERROR_INVALIDDATA);
                            }

                            j = 0;
                            while j < $current.pps_num_exp_slices_in_tile[i as usize] as i32 {
                                xue!($dir, $ctx, $rw, "pps_exp_slice_height_in_ctus_minus1[i][j]", $current.pps_exp_slice_height_in_ctus_minus1[(i + j) as usize], 0, remaining_height_in_ctbs_y as i64 - ($current.pps_num_exp_slices_in_tile[i as usize] as i64 - j as i64), 2, i, j);
                                slice_height_in_ctus = $current.pps_exp_slice_height_in_ctus_minus1[(i + j) as usize] + 1;

                                $current.slice_height_in_ctus[(i + j) as usize] = slice_height_in_ctus;
                                slice_top_left_ctu_x[(i + j) as usize] = ctu_x;
                                slice_top_left_ctu_y[(i + j) as usize] = ctu_y;
                                ctu_y += slice_height_in_ctus;

                                remaining_height_in_ctbs_y -= slice_height_in_ctus;
                                j += 1;
                            }
                            uniform_slice_height = 1 + if j == 0 {
                                $current.row_height_val[tile_y as usize] - 1
                            } else {
                                $current.pps_exp_slice_height_in_ctus_minus1[(i + j - 1) as usize]
                            };

                            num_uniform_slices = (remaining_height_in_ctbs_y as i32 + uniform_slice_height as i32 - 1) / uniform_slice_height as i32;
                            if i + $current.pps_num_exp_slices_in_tile[i as usize] as i32 + num_uniform_slices > $current.pps_num_slices_in_pic_minus1 as i32 + 1 {
                                return Err(AVERROR_INVALIDDATA);
                            }

                            while remaining_height_in_ctbs_y as i32 > uniform_slice_height as i32 {
                                $current.slice_height_in_ctus[(i + j) as usize] = uniform_slice_height;
                                slice_top_left_ctu_x[(i + j) as usize] = ctu_x;
                                slice_top_left_ctu_y[(i + j) as usize] = ctu_y;
                                ctu_y += uniform_slice_height;

                                remaining_height_in_ctbs_y -= uniform_slice_height;
                                j += 1;
                            }
                            if remaining_height_in_ctbs_y > 0 {
                                $current.slice_height_in_ctus[(i + j) as usize] = remaining_height_in_ctbs_y;
                                slice_top_left_ctu_x[(i + j) as usize] = ctu_x;
                                slice_top_left_ctu_y[(i + j) as usize] = ctu_y;
                                j += 1;
                            }
                            $current.num_slices_in_tile[i as usize] = j as u16;
                        }
                        for k in 0..$current.num_slices_in_tile[i as usize] as i32 {
                            $current.slice_top_left_tile_idx[(i + k) as usize] = tile_idx;
                        }
                        i += $current.num_slices_in_tile[i as usize] as i32 - 1;
                    } else {
                        let mut height: u16 = 0;
                        infer!($dir, $current.pps_num_exp_slices_in_tile[i as usize], 0);
                        if $current.pps_slice_width_in_tiles_minus1[i as usize] == 0
                            && $current.pps_slice_height_in_tiles_minus1[i as usize] == 0
                        {
                            $current.num_slices_in_tile[i as usize] = 1;
                        }

                        for j in 0..=$current.pps_slice_height_in_tiles_minus1[i as usize] as i32 {
                            height += $current.row_height_val[(tile_y + j as u16) as usize];
                        }
                        $current.slice_height_in_ctus[i as usize] = height;

                        slice_top_left_ctu_x[i as usize] = ctu_x;
                        slice_top_left_ctu_y[i as usize] = ctu_y;
                    }
                    if i < $current.pps_num_slices_in_pic_minus1 as i32 {
                        if $current.pps_tile_idx_delta_present_flag != 0 {
                            // Two conditions must be met:
                            // 1. -NumTilesInPic + 1 <= pps_tile_idx_delta_val[i] <= NumTilesInPic - 1
                            // 2. 0 <= tile_idx + pps_tile_idx_delta_val[i] <= NumTilesInPic - 1
                            // Combining these conditions yields: -tile_idx <= pps_tile_idx_delta_val[i] <= NumTilesInPic - 1 - tile_idx
                            ses!($dir, $ctx, $rw, "pps_tile_idx_delta_val[i]", $current.pps_tile_idx_delta_val[i as usize], -(tile_idx as i32), $current.num_tiles_in_pic as i32 - 1 - tile_idx as i32, 1, i);
                            if $current.pps_tile_idx_delta_val[i as usize] == 0 {
                                av_log_error!("pps_tile_idx_delta_val[i] shall not be equal to 0.\n");
                            }
                            tile_idx = (tile_idx as i32 + $current.pps_tile_idx_delta_val[i as usize] as i32) as u16;
                        } else {
                            infer!($dir, $current.pps_tile_idx_delta_val[i as usize], 0);
                            tile_idx += $current.pps_slice_width_in_tiles_minus1[i as usize] + 1;
                            if tile_idx % $current.num_tile_columns == 0 {
                                tile_idx += $current.pps_slice_height_in_tiles_minus1[i as usize] * $current.num_tile_columns;
                            }
                        }
                    }
                    i += 1;
                }
                if i == $current.pps_num_slices_in_pic_minus1 as i32 {
                    let mut height: u16 = 0;

                    $current.slice_top_left_tile_idx[i as usize] = tile_idx;
                    $current.num_slices_in_tile[i as usize] = 1;
                    tile_x = tile_idx % $current.num_tile_columns;
                    tile_y = tile_idx / $current.num_tile_columns;
                    if tile_y >= $current.num_tile_rows {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    ctu_x = 0;
                    ctu_y = 0;
                    for j in 0..tile_x as i32 {
                        ctu_x += $current.col_width_val[j as usize];
                    }
                    for j in 0..tile_y as i32 {
                        ctu_y += $current.row_height_val[j as usize];
                    }
                    slice_top_left_ctu_x[i as usize] = ctu_x;
                    slice_top_left_ctu_y[i as usize] = ctu_y;

                    $current.pps_slice_width_in_tiles_minus1[i as usize] = $current.num_tile_columns - tile_x - 1;
                    $current.pps_slice_height_in_tiles_minus1[i as usize] = $current.num_tile_rows - tile_y - 1;

                    for j in 0..=$current.pps_slice_height_in_tiles_minus1[i as usize] as i32 {
                        height += $current.row_height_val[(tile_y + j as u16) as usize];
                    }
                    $current.slice_height_in_ctus[i as usize] = height;

                    infer!($dir, $current.pps_num_exp_slices_in_tile[i as usize], 0);
                }
                // now, we got all slice information, let's resolve NumSlicesInSubpic
                for i in 0..=sps.sps_num_subpics_minus1 as i32 {
                    $current.num_slices_in_subpic[i as usize] = 0;
                    for j in 0..=$current.pps_num_slices_in_pic_minus1 as i32 {
                        let pos_x: u16 = slice_top_left_ctu_x[j as usize];
                        let pos_y: u16 = slice_top_left_ctu_y[j as usize];
                        if pos_x >= sps.sps_subpic_ctu_top_left_x[i as usize]
                            && pos_x < sps.sps_subpic_ctu_top_left_x[i as usize] + sps.sps_subpic_width_minus1[i as usize] + 1
                            && pos_y >= sps.sps_subpic_ctu_top_left_y[i as usize]
                            && pos_y < sps.sps_subpic_ctu_top_left_y[i as usize] + sps.sps_subpic_height_minus1[i as usize] + 1
                        {
                            $current.num_slices_in_subpic[i as usize] += 1;
                        }
                    }
                    if $current.num_slices_in_subpic[i as usize] == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    num_slices += $current.num_slices_in_subpic[i as usize] as i32;
                }
                if $current.pps_num_slices_in_pic_minus1 as i32 + 1 != num_slices {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                if $current.pps_no_pic_partition_flag != 0 {
                    infer!($dir, $current.pps_num_slices_in_pic_minus1, 0);
                } else if $current.pps_single_slice_per_subpic_flag != 0 {
                    for i in 0..=sps.sps_num_subpics_minus1 as i32 {
                        $current.num_slices_in_subpic[i as usize] = 1;
                    }
                    infer!($dir, $current.pps_num_slices_in_pic_minus1, sps.sps_num_subpics_minus1);
                }
                // else?
            }
            if $current.pps_rect_slice_flag == 0
                || $current.pps_single_slice_per_subpic_flag != 0
                || $current.pps_num_slices_in_pic_minus1 > 0
            {
                flag!($dir, $ctx, $rw, "pps_loop_filter_across_slices_enabled_flag", $current.pps_loop_filter_across_slices_enabled_flag);
            } else {
                infer!($dir, $current.pps_loop_filter_across_slices_enabled_flag, 0);
            }
        } else {
            infer!($dir, $current.pps_num_exp_tile_columns_minus1, 0);
            infer!($dir, $current.pps_tile_column_width_minus1[0], pic_width_in_ctbs_y as u16 - 1);
            infer!($dir, $current.pps_num_exp_tile_rows_minus1, 0);
            infer!($dir, $current.pps_tile_row_height_minus1[0], pic_height_in_ctbs_y as u16 - 1);
            $current.col_width_val[0] = pic_width_in_ctbs_y as u16;
            $current.row_height_val[0] = pic_height_in_ctbs_y as u16;
            $current.num_tile_columns = 1;
            $current.num_tile_rows = 1;
            $current.num_tiles_in_pic = 1;
        }

        flag!($dir, $ctx, $rw, "pps_cabac_init_present_flag", $current.pps_cabac_init_present_flag);
        for i in 0..2 {
            ues!($dir, $ctx, $rw, "pps_num_ref_idx_default_active_minus1[i]", $current.pps_num_ref_idx_default_active_minus1[i], 0, 14, 1, i);
        }
        flag!($dir, $ctx, $rw, "pps_rpl1_idx_present_flag", $current.pps_rpl1_idx_present_flag);
        flag!($dir, $ctx, $rw, "pps_weighted_pred_flag", $current.pps_weighted_pred_flag);
        flag!($dir, $ctx, $rw, "pps_weighted_bipred_flag", $current.pps_weighted_bipred_flag);
        flag!($dir, $ctx, $rw, "pps_ref_wraparound_enabled_flag", $current.pps_ref_wraparound_enabled_flag);
        if $current.pps_ref_wraparound_enabled_flag != 0 {
            ue!($dir, $ctx, $rw, "pps_pic_width_minus_wraparound_offset", $current.pps_pic_width_minus_wraparound_offset, 0, ($current.pps_pic_width_in_luma_samples as i64 / min_cb_size_y as i64) - (ctb_size_y as i64 / min_cb_size_y as i64) - 2);
        }

        qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
        se!($dir, $ctx, $rw, "pps_init_qp_minus26", $current.pps_init_qp_minus26, -(26 + qp_bd_offset as i32), 37);
        flag!($dir, $ctx, $rw, "pps_cu_qp_delta_enabled_flag", $current.pps_cu_qp_delta_enabled_flag);
        flag!($dir, $ctx, $rw, "pps_chroma_tool_offsets_present_flag", $current.pps_chroma_tool_offsets_present_flag);
        if $current.pps_chroma_tool_offsets_present_flag != 0 {
            se!($dir, $ctx, $rw, "pps_cb_qp_offset", $current.pps_cb_qp_offset, -12, 12);
            se!($dir, $ctx, $rw, "pps_cr_qp_offset", $current.pps_cr_qp_offset, -12, 12);
            flag!($dir, $ctx, $rw, "pps_joint_cbcr_qp_offset_present_flag", $current.pps_joint_cbcr_qp_offset_present_flag);
            if $current.pps_joint_cbcr_qp_offset_present_flag != 0 {
                se!($dir, $ctx, $rw, "pps_joint_cbcr_qp_offset_value", $current.pps_joint_cbcr_qp_offset_value, -12, 12);
            } else {
                infer!($dir, $current.pps_joint_cbcr_qp_offset_value, 0);
            }
            flag!($dir, $ctx, $rw, "pps_slice_chroma_qp_offsets_present_flag", $current.pps_slice_chroma_qp_offsets_present_flag);
            flag!($dir, $ctx, $rw, "pps_cu_chroma_qp_offset_list_enabled_flag", $current.pps_cu_chroma_qp_offset_list_enabled_flag);
            if $current.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
                ue!($dir, $ctx, $rw, "pps_chroma_qp_offset_list_len_minus1", $current.pps_chroma_qp_offset_list_len_minus1, 0, 5);
                for i in 0..=$current.pps_chroma_qp_offset_list_len_minus1 as i32 {
                    ses!($dir, $ctx, $rw, "pps_cb_qp_offset_list[i]", $current.pps_cb_qp_offset_list[i as usize], -12, 12, 1, i);
                    ses!($dir, $ctx, $rw, "pps_cr_qp_offset_list[i]", $current.pps_cr_qp_offset_list[i as usize], -12, 12, 1, i);
                    if $current.pps_joint_cbcr_qp_offset_present_flag != 0 {
                        ses!($dir, $ctx, $rw, "pps_joint_cbcr_qp_offset_list[i]", $current.pps_joint_cbcr_qp_offset_list[i as usize], -12, 12, 1, i);
                    } else {
                        infer!($dir, $current.pps_joint_cbcr_qp_offset_list[i as usize], 0);
                    }
                }
            }
        } else {
            infer!($dir, $current.pps_cb_qp_offset, 0);
            infer!($dir, $current.pps_cr_qp_offset, 0);
            infer!($dir, $current.pps_joint_cbcr_qp_offset_present_flag, 0);
            infer!($dir, $current.pps_joint_cbcr_qp_offset_value, 0);
            infer!($dir, $current.pps_slice_chroma_qp_offsets_present_flag, 0);
            infer!($dir, $current.pps_cu_chroma_qp_offset_list_enabled_flag, 0);
        }
        flag!($dir, $ctx, $rw, "pps_deblocking_filter_control_present_flag", $current.pps_deblocking_filter_control_present_flag);
        if $current.pps_deblocking_filter_control_present_flag != 0 {
            flag!($dir, $ctx, $rw, "pps_deblocking_filter_override_enabled_flag", $current.pps_deblocking_filter_override_enabled_flag);
            flag!($dir, $ctx, $rw, "pps_deblocking_filter_disabled_flag", $current.pps_deblocking_filter_disabled_flag);
            if $current.pps_no_pic_partition_flag == 0 && $current.pps_deblocking_filter_override_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "pps_dbf_info_in_ph_flag", $current.pps_dbf_info_in_ph_flag);
            } else {
                infer!($dir, $current.pps_dbf_info_in_ph_flag, 0);
            }
            if $current.pps_deblocking_filter_disabled_flag == 0 {
                se!($dir, $ctx, $rw, "pps_luma_beta_offset_div2", $current.pps_luma_beta_offset_div2, -12, 12);
                se!($dir, $ctx, $rw, "pps_luma_tc_offset_div2", $current.pps_luma_tc_offset_div2, -12, 12);
                if $current.pps_chroma_tool_offsets_present_flag != 0 {
                    se!($dir, $ctx, $rw, "pps_cb_beta_offset_div2", $current.pps_cb_beta_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "pps_cb_tc_offset_div2", $current.pps_cb_tc_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "pps_cr_beta_offset_div2", $current.pps_cr_beta_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "pps_cr_tc_offset_div2", $current.pps_cr_tc_offset_div2, -12, 12);
                } else {
                    infer!($dir, $current.pps_cb_beta_offset_div2, $current.pps_luma_beta_offset_div2);
                    infer!($dir, $current.pps_cb_tc_offset_div2, $current.pps_luma_tc_offset_div2);
                    infer!($dir, $current.pps_cr_beta_offset_div2, $current.pps_luma_beta_offset_div2);
                    infer!($dir, $current.pps_cr_tc_offset_div2, $current.pps_luma_tc_offset_div2);
                }
            } else {
                infer!($dir, $current.pps_luma_beta_offset_div2, 0);
                infer!($dir, $current.pps_luma_tc_offset_div2, 0);
                infer!($dir, $current.pps_cb_beta_offset_div2, 0);
                infer!($dir, $current.pps_cb_tc_offset_div2, 0);
                infer!($dir, $current.pps_cr_beta_offset_div2, 0);
                infer!($dir, $current.pps_cr_tc_offset_div2, 0);
            }
        } else {
            infer!($dir, $current.pps_deblocking_filter_override_enabled_flag, 0);
            infer!($dir, $current.pps_deblocking_filter_disabled_flag, 0);
            infer!($dir, $current.pps_dbf_info_in_ph_flag, 0);
            infer!($dir, $current.pps_luma_beta_offset_div2, 0);
            infer!($dir, $current.pps_luma_tc_offset_div2, 0);
            infer!($dir, $current.pps_cb_beta_offset_div2, 0);
            infer!($dir, $current.pps_cb_tc_offset_div2, 0);
            infer!($dir, $current.pps_cr_beta_offset_div2, 0);
            infer!($dir, $current.pps_cr_tc_offset_div2, 0);
        }

        if $current.pps_no_pic_partition_flag == 0 {
            flag!($dir, $ctx, $rw, "pps_rpl_info_in_ph_flag", $current.pps_rpl_info_in_ph_flag);
            flag!($dir, $ctx, $rw, "pps_sao_info_in_ph_flag", $current.pps_sao_info_in_ph_flag);
            flag!($dir, $ctx, $rw, "pps_alf_info_in_ph_flag", $current.pps_alf_info_in_ph_flag);
            if ($current.pps_weighted_pred_flag != 0 || $current.pps_weighted_bipred_flag != 0)
                && $current.pps_rpl_info_in_ph_flag != 0
            {
                flag!($dir, $ctx, $rw, "pps_wp_info_in_ph_flag", $current.pps_wp_info_in_ph_flag);
            }
            flag!($dir, $ctx, $rw, "pps_qp_delta_info_in_ph_flag", $current.pps_qp_delta_info_in_ph_flag);
        }
        flag!($dir, $ctx, $rw, "pps_picture_header_extension_present_flag", $current.pps_picture_header_extension_present_flag);
        flag!($dir, $ctx, $rw, "pps_slice_header_extension_present_flag", $current.pps_slice_header_extension_present_flag);

        flag!($dir, $ctx, $rw, "pps_extension_flag", $current.pps_extension_flag);
        if $current.pps_extension_flag != 0 {
            cbs_h266_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }

        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;

        if $ctx.priv_data.ph.is_some()
            && $ctx.priv_data.ph.as_ref().unwrap().ph_pic_parameter_set_id == $current.pps_pic_parameter_set_id
        {
            // av_refstruct_unref(&h266->ph_ref); h266->ph = NULL;
            $ctx.priv_data.ph = None;
        }

        Ok(())
    }};
}

/// `cbs_h266_read_pps`.
pub fn cbs_h266_read_pps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawPPS,
) -> Result<(), i32> {
    cbs_h266_pps_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_pps`.
pub fn cbs_h266_write_pps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawPPS,
) -> Result<(), i32> {
    cbs_h266_pps_body!(write, ctx, rw, current)
}


macro_rules! cbs_h266_alf_data_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut j: i32;
        let mut k: i32;

        flag!($dir, $ctx, $rw, "alf_luma_filter_signal_flag", $current.alf_luma_filter_signal_flag);

        if $current.aps_chroma_present_flag != 0 {
            flag!($dir, $ctx, $rw, "alf_chroma_filter_signal_flag", $current.alf_chroma_filter_signal_flag);
            flag!($dir, $ctx, $rw, "alf_cc_cb_filter_signal_flag", $current.alf_cc_cb_filter_signal_flag);
            flag!($dir, $ctx, $rw, "alf_cc_cr_filter_signal_flag", $current.alf_cc_cr_filter_signal_flag);
        } else {
            infer!($dir, $current.alf_chroma_filter_signal_flag, 0);
            infer!($dir, $current.alf_cc_cb_filter_signal_flag, 0);
            infer!($dir, $current.alf_cc_cr_filter_signal_flag, 0);
        }

        if $current.alf_luma_filter_signal_flag != 0 {
            flag!($dir, $ctx, $rw, "alf_luma_clip_flag", $current.alf_luma_clip_flag);
            ue!($dir, $ctx, $rw, "alf_luma_num_filters_signalled_minus1", $current.alf_luma_num_filters_signalled_minus1, 0, VVC_NUM_ALF_FILTERS as i64 - 1);
            if $current.alf_luma_num_filters_signalled_minus1 > 0 {
                let bits: u32 = ceil_log2($current.alf_luma_num_filters_signalled_minus1 as u32 + 1) as u32;
                for filt_idx in 0..VVC_NUM_ALF_FILTERS as i32 {
                    us!($dir, $ctx, $rw, bits, "alf_luma_coeff_delta_idx[filt_idx]", $current.alf_luma_coeff_delta_idx[filt_idx as usize], 0, $current.alf_luma_num_filters_signalled_minus1, 1, filt_idx);
                }
            }
            for sf_idx in 0..=$current.alf_luma_num_filters_signalled_minus1 as i32 {
                for j in 0..12 {
                    ues!($dir, $ctx, $rw, "alf_luma_coeff_abs[sf_idx][j]", $current.alf_luma_coeff_abs[sf_idx as usize][j as usize], 0, 128, 2, sf_idx, j);
                    if $current.alf_luma_coeff_abs[sf_idx as usize][j as usize] != 0 {
                        ubs!($dir, $ctx, $rw, 1, "alf_luma_coeff_sign[sf_idx][j]", $current.alf_luma_coeff_sign[sf_idx as usize][j as usize], 2, sf_idx, j);
                    } else {
                        infer!($dir, $current.alf_luma_coeff_sign[sf_idx as usize][j as usize], 0);
                    }
                }
            }
        } else {
            infer!($dir, $current.alf_luma_clip_flag, 0);
            infer!($dir, $current.alf_luma_num_filters_signalled_minus1, 0);
        }
        for sf_idx in 0..=$current.alf_luma_num_filters_signalled_minus1 as i32 {
            for j in 0..12 {
                if $current.alf_luma_clip_flag != 0 {
                    ubs!($dir, $ctx, $rw, 2, "alf_luma_clip_idx[sf_idx][j]", $current.alf_luma_clip_idx[sf_idx as usize][j as usize], 2, sf_idx, j);
                } else {
                    infer!($dir, $current.alf_luma_clip_idx[sf_idx as usize][j as usize], 0);
                }
            }
        }

        if $current.alf_chroma_filter_signal_flag != 0 {
            flag!($dir, $ctx, $rw, "alf_chroma_clip_flag", $current.alf_chroma_clip_flag);
            ue!($dir, $ctx, $rw, "alf_chroma_num_alt_filters_minus1", $current.alf_chroma_num_alt_filters_minus1, 0, 7);
        } else {
            infer!($dir, $current.alf_chroma_clip_flag, 0);
            infer!($dir, $current.alf_chroma_num_alt_filters_minus1, 0);
        }
        for alt_idx in 0..=$current.alf_chroma_num_alt_filters_minus1 as i32 {
            for j in 0..6 {
                if $current.alf_chroma_filter_signal_flag != 0 {
                    ues!($dir, $ctx, $rw, "alf_chroma_coeff_abs[alt_idx][j]", $current.alf_chroma_coeff_abs[alt_idx as usize][j as usize], 0, 128, 2, alt_idx, j);
                } else {
                    infer!($dir, $current.alf_chroma_coeff_abs[alt_idx as usize][j as usize], 0);
                }
                if $current.alf_chroma_coeff_abs[alt_idx as usize][j as usize] > 0 {
                    ubs!($dir, $ctx, $rw, 1, "alf_chroma_coeff_sign[alt_idx][j]", $current.alf_chroma_coeff_sign[alt_idx as usize][j as usize], 2, alt_idx, j);
                } else {
                    infer!($dir, $current.alf_chroma_coeff_sign[alt_idx as usize][j as usize], 0);
                }
            }
            for j in 0..6 {
                if $current.alf_chroma_clip_flag != 0 {
                    ubs!($dir, $ctx, $rw, 2, "alf_chroma_clip_idx[alt_idx][j]", $current.alf_chroma_clip_idx[alt_idx as usize][j as usize], 2, alt_idx, j);
                } else {
                    infer!($dir, $current.alf_chroma_clip_idx[alt_idx as usize][j as usize], 0);
                }
            }
        }

        if $current.alf_cc_cb_filter_signal_flag != 0 {
            ue!($dir, $ctx, $rw, "alf_cc_cb_filters_signalled_minus1", $current.alf_cc_cb_filters_signalled_minus1, 0, 3);
        } else {
            infer!($dir, $current.alf_cc_cb_filters_signalled_minus1, 0);
        }
        for k in 0..=$current.alf_cc_cb_filters_signalled_minus1 as i32 {
            for j in 0..7 {
                if $current.alf_cc_cb_filter_signal_flag != 0 {
                    ubs!($dir, $ctx, $rw, 3, "alf_cc_cb_mapped_coeff_abs[k][j]", $current.alf_cc_cb_mapped_coeff_abs[k as usize][j as usize], 2, k, j);
                } else {
                    infer!($dir, $current.alf_cc_cb_mapped_coeff_abs[k as usize][j as usize], 0);
                }
                if $current.alf_cc_cb_mapped_coeff_abs[k as usize][j as usize] != 0 {
                    ubs!($dir, $ctx, $rw, 1, "alf_cc_cb_coeff_sign[k][j]", $current.alf_cc_cb_coeff_sign[k as usize][j as usize], 2, k, j);
                } else {
                    infer!($dir, $current.alf_cc_cb_coeff_sign[k as usize][j as usize], 0);
                }
            }
        }

        if $current.alf_cc_cr_filter_signal_flag != 0 {
            ue!($dir, $ctx, $rw, "alf_cc_cr_filters_signalled_minus1", $current.alf_cc_cr_filters_signalled_minus1, 0, 3);
        } else {
            infer!($dir, $current.alf_cc_cr_filters_signalled_minus1, 0);
        }
        for k in 0..$current.alf_cc_cr_filters_signalled_minus1 as i32 + 1 {
            for j in 0..7 {
                if $current.alf_cc_cr_filter_signal_flag != 0 {
                    ubs!($dir, $ctx, $rw, 3, "alf_cc_cr_mapped_coeff_abs[k][j]", $current.alf_cc_cr_mapped_coeff_abs[k as usize][j as usize], 2, k, j);
                } else {
                    infer!($dir, $current.alf_cc_cr_mapped_coeff_abs[k as usize][j as usize], 0);
                }
                if $current.alf_cc_cr_mapped_coeff_abs[k as usize][j as usize] != 0 {
                    ubs!($dir, $ctx, $rw, 1, "alf_cc_cr_coeff_sign[k][j]", $current.alf_cc_cr_coeff_sign[k as usize][j as usize], 2, k, j);
                } else {
                    infer!($dir, $current.alf_cc_cr_coeff_sign[k as usize][j as usize], 0);
                }
            }
        }

        Ok(())
    }};
}

/// `cbs_h266_read_alf_data`.
pub fn cbs_h266_read_alf_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawAPS,
) -> Result<(), i32> {
    cbs_h266_alf_data_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_alf_data`.
pub fn cbs_h266_write_alf_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawAPS,
) -> Result<(), i32> {
    cbs_h266_alf_data_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_lmcs_data_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let mut lmcs_max_bin_idx: i32;

        ue!($dir, $ctx, $rw, "lmcs_min_bin_idx", $current.lmcs_min_bin_idx, 0, 15);
        ue!($dir, $ctx, $rw, "lmcs_delta_max_bin_idx", $current.lmcs_delta_max_bin_idx, 0, 15);
        ue!($dir, $ctx, $rw, "lmcs_delta_cw_prec_minus1", $current.lmcs_delta_cw_prec_minus1, 0, 14);

        lmcs_max_bin_idx = 15 - $current.lmcs_delta_max_bin_idx as i32;

        if lmcs_max_bin_idx < $current.lmcs_min_bin_idx as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in $current.lmcs_min_bin_idx as i32..=lmcs_max_bin_idx {
            ubs!($dir, $ctx, $rw, $current.lmcs_delta_cw_prec_minus1 + 1, "lmcs_delta_abs_cw[i]", $current.lmcs_delta_abs_cw[i as usize], 1, i);
            if $current.lmcs_delta_abs_cw[i as usize] > 0 {
                flags!($dir, $ctx, $rw, "lmcs_delta_sign_cw_flag[i]", $current.lmcs_delta_sign_cw_flag[i as usize], 1, i);
            } else {
                infer!($dir, $current.lmcs_delta_sign_cw_flag[i as usize], 0);
            }
        }

        if $current.aps_chroma_present_flag != 0 {
            ub!($dir, $ctx, $rw, 3, "lmcs_delta_abs_crs", $current.lmcs_delta_abs_crs);
            if $current.lmcs_delta_abs_crs > 0 {
                flag!($dir, $ctx, $rw, "lmcs_delta_sign_crs_flag", $current.lmcs_delta_sign_crs_flag);
            } else {
                infer!($dir, $current.lmcs_delta_sign_crs_flag, 0);
            }
        } else {
            infer!($dir, $current.lmcs_delta_abs_crs, 0);
            infer!($dir, $current.lmcs_delta_sign_crs_flag, 0);
        }

        Ok(())
    }};
}

/// `cbs_h266_read_lmcs_data`.
pub fn cbs_h266_read_lmcs_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawAPS,
) -> Result<(), i32> {
    cbs_h266_lmcs_data_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_lmcs_data`.
pub fn cbs_h266_write_lmcs_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawAPS,
) -> Result<(), i32> {
    cbs_h266_lmcs_data_body!(write, ctx, rw, current)
}

/// `diag_scan_order[64][2]` (cbs_h266_syntax_template.c, 7.4.3.4).
const H266_DIAG_SCAN_ORDER: [[usize; 2]; 64] = [
    [0, 0], [0, 1], [1, 0], [0, 2], [1, 1], [2, 0], [0, 3], [1, 2],
    [2, 1], [3, 0], [0, 4], [1, 3], [2, 2], [3, 1], [4, 0], [0, 5],
    [1, 4], [2, 3], [3, 2], [4, 1], [5, 0], [0, 6], [1, 5], [2, 4],
    [3, 3], [4, 2], [5, 1], [6, 0], [0, 7], [1, 6], [2, 5], [3, 4],
    [4, 3], [5, 2], [6, 1], [7, 0], [1, 7], [2, 6], [3, 5], [4, 4],
    [5, 3], [6, 2], [7, 1], [2, 7], [3, 6], [4, 5], [5, 4], [6, 3],
    [7, 2], [3, 7], [4, 6], [5, 5], [6, 4], [7, 3], [4, 7], [5, 6],
    [6, 5], [7, 4], [5, 7], [6, 6], [7, 5], [6, 7], [7, 6], [7, 7],
];

macro_rules! cbs_h266_scaling_list_data_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        // 7.4.3.4, deriving DiagScanOrder
        for id in 0..28 {
            if $current.aps_chroma_present_flag != 0 || id % 3 == 2 || id == 27 {
                flags!($dir, $ctx, $rw, "scaling_list_copy_mode_flag[id]", $current.scaling_list_copy_mode_flag[id], 1, id);
                if $current.scaling_list_copy_mode_flag[id] == 0 {
                    flags!($dir, $ctx, $rw, "scaling_list_pred_mode_flag[id]", $current.scaling_list_pred_mode_flag[id], 1, id);
                } else {
                    infer!($dir, $current.scaling_list_pred_mode_flag[id], 0);
                }
                if ($current.scaling_list_copy_mode_flag[id] != 0
                    || $current.scaling_list_pred_mode_flag[id] != 0)
                    && id != 0
                    && id != 2
                    && id != 8
                {
                    let max_id_delta: i32 = if id < 2 {
                        id as i32
                    } else if id < 8 {
                        id as i32 - 2
                    } else {
                        id as i32 - 8
                    };
                    ues!($dir, $ctx, $rw, "scaling_list_pred_id_delta[id]", $current.scaling_list_pred_id_delta[id], 0, max_id_delta, 1, id);
                }
                if $current.scaling_list_copy_mode_flag[id] == 0 {
                    let matrix_size: i32 = if id < 2 {
                        2
                    } else if id < 8 {
                        4
                    } else {
                        8
                    };
                    if id > 13 {
                        let idx = id - 14;
                        ses!($dir, $ctx, $rw, "scaling_list_dc_coef[idx]", $current.scaling_list_dc_coef[idx as usize], -128, 127, 1, idx);
                    }
                    for i in 0..matrix_size * matrix_size {
                        let x = H266_DIAG_SCAN_ORDER[i as usize][0];
                        let y = H266_DIAG_SCAN_ORDER[i as usize][1];
                        if !(id > 25 && x >= 4 && y >= 4) {
                            ses!($dir, $ctx, $rw, "scaling_list_delta_coef[id][i]", $current.scaling_list_delta_coef[id as usize][i as usize], -128, 127, 2, id, i);
                        }
                    }
                } else if id > 13 {
                    let idx = id - 14;
                    infer!($dir, $current.scaling_list_dc_coef[idx as usize], 0);
                }
            } else {
                infer!($dir, $current.scaling_list_copy_mode_flag[id], 1);
                infer!($dir, $current.scaling_list_pred_mode_flag[id], 0);
            }
        }

        Ok(())
    }};
}

/// `cbs_h266_read_scaling_list_data`.
pub fn cbs_h266_read_scaling_list_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawAPS,
) -> Result<(), i32> {
    cbs_h266_scaling_list_data_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_scaling_list_data`.
pub fn cbs_h266_write_scaling_list_data(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawAPS,
) -> Result<(), i32> {
    cbs_h266_scaling_list_data_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_aps_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $prefix:expr) => {{
        let mut aps_id_max: i64 = max_uint_bits(5) as i64;

        if $prefix {
            header!($ctx, "Prefix Adaptation parameter set");
        } else {
            header!($ctx, "Suffix Adaptation parameter set");
        }

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), if $prefix { VVC_PREFIX_APS_NUT as i32 } else { VVC_SUFFIX_APS_NUT as i32 })?;

        ub!($dir, $ctx, $rw, 3, "aps_params_type", $current.aps_params_type);
        if $current.aps_params_type as u32 == VVC_ASP_TYPE_ALF || $current.aps_params_type as u32 == VVC_ASP_TYPE_SCALING {
            aps_id_max = 7;
        } else if $current.aps_params_type as u32 == VVC_ASP_TYPE_LMCS {
            aps_id_max = 3;
        }
        u!($dir, $ctx, $rw, 5, "aps_adaptation_parameter_set_id", $current.aps_adaptation_parameter_set_id, 0, aps_id_max);
        flag!($dir, $ctx, $rw, "aps_chroma_present_flag", $current.aps_chroma_present_flag);
        if $current.aps_params_type as u32 == VVC_ASP_TYPE_ALF {
            cbs_h266_alf_data!($dir, $ctx, $rw, $current)?;
        } else if $current.aps_params_type as u32 == VVC_ASP_TYPE_LMCS {
            cbs_h266_lmcs_data!($dir, $ctx, $rw, $current)?;
        } else if $current.aps_params_type as u32 == VVC_ASP_TYPE_SCALING {
            cbs_h266_scaling_list_data!($dir, $ctx, $rw, $current)?;
        }
        flag!($dir, $ctx, $rw, "aps_extension_flag", $current.aps_extension_flag);
        if $current.aps_extension_flag != 0 {
            cbs_h266_extension_data!($dir, $ctx, $rw, mref!($dir, $current.extension_data))?;
        }
        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;

        Ok(())
    }};
}

/// `cbs_h266_read_aps`.
pub fn cbs_h266_read_aps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawAPS,
    prefix: bool,
) -> Result<(), i32> {
    cbs_h266_aps_body!(read, ctx, rw, current, prefix)
}

/// `cbs_h266_write_aps`.
pub fn cbs_h266_write_aps(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawAPS,
    prefix: bool,
) -> Result<(), i32> {
    cbs_h266_aps_body!(write, ctx, rw, current, prefix)
}

macro_rules! cbs_h266_aud_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        header!($ctx, "Access Unit Delimiter");

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_AUD_NUT as i32)?;

        flag!($dir, $ctx, $rw, "aud_irap_or_gdr_flag", $current.aud_irap_or_gdr_flag);
        u!($dir, $ctx, $rw, 3, "aud_pic_type", $current.aud_pic_type, 0, 2);

        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h266_read_aud`.
pub fn cbs_h266_read_aud(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawAUD,
) -> Result<(), i32> {
    cbs_h266_aud_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_aud`.
pub fn cbs_h266_write_aud(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &H266RawAUD,
) -> Result<(), i32> {
    cbs_h266_aud_body!(write, ctx, rw, current)
}


macro_rules! cbs_h266_pred_weight_table_body {
    ($dir:ident, $ctx:ident, $rw:ident, $sps:expr, $pps:expr, $ref_lists:expr, $num_ref_idx_active:expr, $current:ident) => {{
        let mut i: i32;
        let mut j: i32;
        ue!($dir, $ctx, $rw, "luma_log2_weight_denom", $current.luma_log2_weight_denom, 0, 7);
        if $sps.sps_chroma_format_idc != 0 {
            se!($dir, $ctx, $rw, "delta_chroma_log2_weight_denom", $current.delta_chroma_log2_weight_denom, -($current.luma_log2_weight_denom as i32), 7 - $current.luma_log2_weight_denom as i32);
        } else {
            infer!($dir, $current.delta_chroma_log2_weight_denom, 0);
        }
        if $pps.pps_wp_info_in_ph_flag != 0 {
            ue!($dir, $ctx, $rw, "num_l0_weights", $current.num_l0_weights, 0, ff_min_u32(15, $ref_lists.rpl_ref_list[0].num_ref_entries as u32));
            infer!($dir, $current.num_weights_l0, $current.num_l0_weights);
        } else {
            infer!($dir, $current.num_weights_l0, $num_ref_idx_active[0]);
        }
        for i in 0..$current.num_weights_l0 as i32 {
            flags!($dir, $ctx, $rw, "luma_weight_l0_flag[i]", $current.luma_weight_l0_flag[i as usize], 1, i);
        }
        if $sps.sps_chroma_format_idc != 0 {
            for i in 0..$current.num_weights_l0 as i32 {
                flags!($dir, $ctx, $rw, "chroma_weight_l0_flag[i]", $current.chroma_weight_l0_flag[i as usize], 1, i);
            }
        }
        for i in 0..$current.num_weights_l0 as i32 {
            if $current.luma_weight_l0_flag[i as usize] != 0 {
                ses!($dir, $ctx, $rw, "delta_luma_weight_l0[i]", $current.delta_luma_weight_l0[i as usize], -128, 127, 1, i);
                ses!($dir, $ctx, $rw, "luma_offset_l0[i]", $current.luma_offset_l0[i as usize], -128, 127, 1, i);
            } else {
                infer!($dir, $current.delta_luma_weight_l0[i as usize], 0);
                infer!($dir, $current.luma_offset_l0[i as usize], 0);
            }
            if $current.chroma_weight_l0_flag[i as usize] != 0 {
                for j in 0..2 {
                    ses!($dir, $ctx, $rw, "delta_chroma_weight_l0[i][j]", $current.delta_chroma_weight_l0[i as usize][j as usize], -128, 127, 2, i, j);
                    ses!($dir, $ctx, $rw, "delta_chroma_offset_l0[i][j]", $current.delta_chroma_offset_l0[i as usize][j as usize], -4 * 128, 4 * 127, 2, i, j);
                }
            }
        }

        if $pps.pps_weighted_bipred_flag != 0 && $ref_lists.rpl_ref_list[1].num_ref_entries > 0 {
            if $pps.pps_wp_info_in_ph_flag != 0 {
                ue!($dir, $ctx, $rw, "num_l1_weights", $current.num_l1_weights, 0, ff_min_u32(15, $ref_lists.rpl_ref_list[1].num_ref_entries as u32));
                infer!($dir, $current.num_weights_l1, $current.num_l1_weights);
            } else {
                infer!($dir, $current.num_weights_l1, $num_ref_idx_active[1]);
            }
        } else {
            infer!($dir, $current.num_weights_l1, 0);
        }

        for i in 0..$current.num_weights_l1 as i32 {
            flags!($dir, $ctx, $rw, "luma_weight_l1_flag[i]", $current.luma_weight_l1_flag[i as usize], 1, i);
        }
        if $sps.sps_chroma_format_idc != 0 {
            for i in 0..$current.num_weights_l1 as i32 {
                flags!($dir, $ctx, $rw, "chroma_weight_l1_flag[i]", $current.chroma_weight_l1_flag[i as usize], 1, i);
            }
        }
        for i in 0..$current.num_weights_l1 as i32 {
            if $current.luma_weight_l1_flag[i as usize] != 0 {
                ses!($dir, $ctx, $rw, "delta_luma_weight_l1[i]", $current.delta_luma_weight_l1[i as usize], -128, 127, 1, i);
                ses!($dir, $ctx, $rw, "luma_offset_l1[i]", $current.luma_offset_l1[i as usize], -128, 127, 1, i);
            } else {
                infer!($dir, $current.delta_luma_weight_l1[i as usize], 0);
                infer!($dir, $current.luma_offset_l1[i as usize], 0);
            }
            if $current.chroma_weight_l1_flag[i as usize] != 0 {
                for j in 0..2 {
                    ses!($dir, $ctx, $rw, "delta_chroma_weight_l1[i][j]", $current.delta_chroma_weight_l1[i as usize][j as usize], -128, 127, 2, i, j);
                    ses!($dir, $ctx, $rw, "delta_chroma_offset_l1[i][j]", $current.delta_chroma_offset_l1[i as usize][j as usize], -4 * 128, 4 * 127, 2, i, j);
                }
            }
        }
        Ok(())
    }};
}

/// `cbs_h266_read_pred_weight_table`.
pub fn cbs_h266_read_pred_weight_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    sps: &H266RawSPS,
    pps: &H266RawPPS,
    ref_lists: &H266RefPicLists,
    num_ref_idx_active: &[u8; 2],
    current: &mut H266RawPredWeightTable,
) -> Result<(), i32> {
    cbs_h266_pred_weight_table_body!(read, ctx, rw, sps, pps, ref_lists, num_ref_idx_active, current)
}

/// `cbs_h266_write_pred_weight_table`.
pub fn cbs_h266_write_pred_weight_table(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    sps: &H266RawSPS,
    pps: &H266RawPPS,
    ref_lists: &H266RefPicLists,
    num_ref_idx_active: &[u8; 2],
    current: &H266RawPredWeightTable,
) -> Result<(), i32> {
    cbs_h266_pred_weight_table_body!(write, ctx, rw, sps, pps, ref_lists, num_ref_idx_active, current)
}

macro_rules! cbs_h266_picture_header_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let mut vps: Option<Arc<H266RawVPS>>;
        let mut sps: Option<Arc<H266RawSPS>>;
        let mut pps: Option<Arc<H266RawPPS>>;
        let mut ctb_log2_size_y: u32;
        let mut min_cb_log2_size_y: u32;
        let mut min_qt_log2_size_intra_y: u32;
        let mut min_qt_log2_size_inter_y: u32;
        let mut qp_bd_offset: u8;

        flag!($dir, $ctx, $rw, "ph_gdr_or_irap_pic_flag", $current.ph_gdr_or_irap_pic_flag);
        flag!($dir, $ctx, $rw, "ph_non_ref_pic_flag", $current.ph_non_ref_pic_flag);
        if $current.ph_gdr_or_irap_pic_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_gdr_pic_flag", $current.ph_gdr_pic_flag);
        } else {
            infer!($dir, $current.ph_gdr_pic_flag, 0);
        }
        flag!($dir, $ctx, $rw, "ph_inter_slice_allowed_flag", $current.ph_inter_slice_allowed_flag);
        if $current.ph_inter_slice_allowed_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_intra_slice_allowed_flag", $current.ph_intra_slice_allowed_flag);
        } else {
            infer!($dir, $current.ph_intra_slice_allowed_flag, 1);
        }
        ue!($dir, $ctx, $rw, "ph_pic_parameter_set_id", $current.ph_pic_parameter_set_id, 0, VVC_MAX_PPS_COUNT as i64 - 1);
        pps = $ctx.priv_data.pps[$current.ph_pic_parameter_set_id as usize].clone();
        let pps = match pps {
            Some(p) => p,
            None => {
                av_log_error!("PPS id {} not available.\n", $current.ph_pic_parameter_set_id);
                return Err(AVERROR_INVALIDDATA);
            }
        };
        sps = $ctx.priv_data.sps[pps.pps_seq_parameter_set_id as usize].clone();
        let sps = match sps {
            Some(s) => s,
            None => {
                av_log_error!("SPS id {} not available.\n", pps.pps_seq_parameter_set_id);
                return Err(AVERROR_INVALIDDATA);
            }
        };
        vps = $ctx.priv_data.vps[sps.sps_video_parameter_set_id as usize].clone();
        let vps = match vps {
            Some(v) => v,
            None => {
                av_log_error!("VPS id {} not available.\n", sps.sps_video_parameter_set_id);
                return Err(AVERROR_INVALIDDATA);
            }
        };
        let _ = vps;

        ub!($dir, $ctx, $rw, sps.sps_log2_max_pic_order_cnt_lsb_minus4 + 4, "ph_pic_order_cnt_lsb", $current.ph_pic_order_cnt_lsb);
        if $current.ph_gdr_pic_flag != 0 {
            if_read!($dir, {
                // H.266 7.4.3.8: ph_recovery_poc_cnt shall be in [0, MaxPicOrderCntLsb - 1].
                // The range check is deferred to decode_recovery_poc().
                ue!($dir, $ctx, $rw, "ph_recovery_poc_cnt", $current.ph_recovery_poc_cnt, 0, u32::MAX as i64 - 1);
            });
            if_write!($dir, {
                ue!($dir, $ctx, $rw, "ph_recovery_poc_cnt", $current.ph_recovery_poc_cnt, 0, (1i64 << (sps.sps_log2_max_pic_order_cnt_lsb_minus4 as i32 + 4)) - 1);
            });
        }

        for i in 0..sps.sps_num_extra_ph_bytes as i32 * 8 {
            if sps.sps_extra_ph_bit_present_flag[i as usize] != 0 {
                flags!($dir, $ctx, $rw, "ph_extra_bit[i]", $current.ph_extra_bit[i as usize], 1, i);
            }
        }
        if sps.sps_poc_msb_cycle_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_poc_msb_cycle_present_flag", $current.ph_poc_msb_cycle_present_flag);
            if $current.ph_poc_msb_cycle_present_flag != 0 {
                ub!($dir, $ctx, $rw, sps.sps_poc_msb_cycle_len_minus1 + 1, "ph_poc_msb_cycle_val", $current.ph_poc_msb_cycle_val);
            }
        }
        if sps.sps_alf_enabled_flag != 0 && pps.pps_alf_info_in_ph_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_alf_enabled_flag", $current.ph_alf_enabled_flag);
            if $current.ph_alf_enabled_flag != 0 {
                ub!($dir, $ctx, $rw, 3, "ph_num_alf_aps_ids_luma", $current.ph_num_alf_aps_ids_luma);
                for i in 0..$current.ph_num_alf_aps_ids_luma as i32 {
                    ubs!($dir, $ctx, $rw, 3, "ph_alf_aps_id_luma[i]", $current.ph_alf_aps_id_luma[i as usize], 1, i);
                }

                if sps.sps_chroma_format_idc != 0 {
                    flag!($dir, $ctx, $rw, "ph_alf_cb_enabled_flag", $current.ph_alf_cb_enabled_flag);
                    flag!($dir, $ctx, $rw, "ph_alf_cr_enabled_flag", $current.ph_alf_cr_enabled_flag);
                } else {
                    infer!($dir, $current.ph_alf_cb_enabled_flag, 0);
                    infer!($dir, $current.ph_alf_cr_enabled_flag, 0);
                }

                if $current.ph_alf_cb_enabled_flag != 0 || $current.ph_alf_cr_enabled_flag != 0 {
                    ub!($dir, $ctx, $rw, 3, "ph_alf_aps_id_chroma", $current.ph_alf_aps_id_chroma);
                }

                if sps.sps_ccalf_enabled_flag != 0 {
                    flag!($dir, $ctx, $rw, "ph_alf_cc_cb_enabled_flag", $current.ph_alf_cc_cb_enabled_flag);
                    if $current.ph_alf_cc_cb_enabled_flag != 0 {
                        ub!($dir, $ctx, $rw, 3, "ph_alf_cc_cb_aps_id", $current.ph_alf_cc_cb_aps_id);
                    }
                    flag!($dir, $ctx, $rw, "ph_alf_cc_cr_enabled_flag", $current.ph_alf_cc_cr_enabled_flag);
                    if $current.ph_alf_cc_cr_enabled_flag != 0 {
                        ub!($dir, $ctx, $rw, 3, "ph_alf_cc_cr_aps_id", $current.ph_alf_cc_cr_aps_id);
                    }
                }
            }
        } else {
            infer!($dir, $current.ph_alf_enabled_flag, 0);
        }
        if sps.sps_lmcs_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_lmcs_enabled_flag", $current.ph_lmcs_enabled_flag);
            if $current.ph_lmcs_enabled_flag != 0 {
                ub!($dir, $ctx, $rw, 2, "ph_lmcs_aps_id", $current.ph_lmcs_aps_id);
                if sps.sps_chroma_format_idc != 0 {
                    flag!($dir, $ctx, $rw, "ph_chroma_residual_scale_flag", $current.ph_chroma_residual_scale_flag);
                } else {
                    infer!($dir, $current.ph_chroma_residual_scale_flag, 0);
                }
            }
        } else {
            infer!($dir, $current.ph_lmcs_enabled_flag, 0);
            infer!($dir, $current.ph_chroma_residual_scale_flag, 0);
        }

        if sps.sps_explicit_scaling_list_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_explicit_scaling_list_enabled_flag", $current.ph_explicit_scaling_list_enabled_flag);
            if $current.ph_explicit_scaling_list_enabled_flag != 0 {
                // todo: check the ph_scaling_list_aps_id range, when aps ready
                ub!($dir, $ctx, $rw, 3, "ph_scaling_list_aps_id", $current.ph_scaling_list_aps_id);
            }
        } else {
            infer!($dir, $current.ph_explicit_scaling_list_enabled_flag, 0);
        }
        if sps.sps_virtual_boundaries_enabled_flag != 0 && sps.sps_virtual_boundaries_present_flag == 0 {
            flag!($dir, $ctx, $rw, "ph_virtual_boundaries_present_flag", $current.ph_virtual_boundaries_present_flag);
            if $current.ph_virtual_boundaries_present_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_num_ver_virtual_boundaries", $current.ph_num_ver_virtual_boundaries, 0, if pps.pps_pic_width_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
                for i in 0..$current.ph_num_ver_virtual_boundaries as i32 {
                    ues!($dir, $ctx, $rw, "ph_virtual_boundary_pos_x_minus1[i]", $current.ph_virtual_boundary_pos_x_minus1[i as usize], 0, (pps.pps_pic_width_in_luma_samples as i64 + 7) / 8 - 2, 1, i);
                }
                ue!($dir, $ctx, $rw, "ph_num_hor_virtual_boundaries", $current.ph_num_hor_virtual_boundaries, 0, if pps.pps_pic_height_in_luma_samples <= 8 { 0 } else { VVC_MAX_VBS as i64 });
                for i in 0..$current.ph_num_hor_virtual_boundaries as i32 {
                    ues!($dir, $ctx, $rw, "ph_virtual_boundary_pos_y_minus1[i]", $current.ph_virtual_boundary_pos_y_minus1[i as usize], 0, (pps.pps_pic_height_in_luma_samples as i64 + 7) / 8 - 2, 1, i);
                }
            } else {
                infer!($dir, $current.ph_num_ver_virtual_boundaries, 0);
                infer!($dir, $current.ph_num_hor_virtual_boundaries, 0);
            }
        }
        if pps.pps_output_flag_present_flag != 0 && $current.ph_non_ref_pic_flag == 0 {
            flag!($dir, $ctx, $rw, "ph_pic_output_flag", $current.ph_pic_output_flag);
        } else {
            infer!($dir, $current.ph_pic_output_flag, 1);
        }
        if pps.pps_rpl_info_in_ph_flag != 0 {
            cbs_h266_ref_pic_lists!($dir, $ctx, $rw, &sps, &pps, mref_mut!($current.ph_ref_pic_lists))?;
        }
        if sps.sps_partition_constraints_override_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_partition_constraints_override_flag", $current.ph_partition_constraints_override_flag);
        } else {
            infer!($dir, $current.ph_partition_constraints_override_flag, 0);
        }

        ctb_log2_size_y = sps.sps_log2_ctu_size_minus5 as u32 + 5;
        min_cb_log2_size_y = sps.sps_log2_min_luma_coding_block_size_minus2 as u32 + 2;
        if $current.ph_intra_slice_allowed_flag != 0 {
            if $current.ph_partition_constraints_override_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_log2_diff_min_qt_min_cb_intra_slice_luma", $current.ph_log2_diff_min_qt_min_cb_intra_slice_luma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_cb_log2_size_y as i64);
                ue!($dir, $ctx, $rw, "ph_max_mtt_hierarchy_depth_intra_slice_luma", $current.ph_max_mtt_hierarchy_depth_intra_slice_luma, 0, 2 * (ctb_log2_size_y - min_cb_log2_size_y));
                if $current.ph_max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                    min_qt_log2_size_intra_y = $current.ph_log2_diff_min_qt_min_cb_intra_slice_luma as u32 + min_cb_log2_size_y;
                    ue!($dir, $ctx, $rw, "ph_log2_diff_max_bt_min_qt_intra_slice_luma", $current.ph_log2_diff_max_bt_min_qt_intra_slice_luma, 0, (if sps.sps_qtbtt_dual_tree_intra_flag != 0 { ff_min_i64(6, ctb_log2_size_y as i64) } else { ctb_log2_size_y as i64 }) - min_qt_log2_size_intra_y as i64);
                    ue!($dir, $ctx, $rw, "ph_log2_diff_max_tt_min_qt_intra_slice_luma", $current.ph_log2_diff_max_tt_min_qt_intra_slice_luma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_intra_y as i64);
                } else {
                    infer!($dir, $current.ph_log2_diff_max_bt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_luma);
                    infer!($dir, $current.ph_log2_diff_max_tt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_luma);
                }
                if sps.sps_qtbtt_dual_tree_intra_flag != 0 {
                    ue!($dir, $ctx, $rw, "ph_log2_diff_min_qt_min_cb_intra_slice_chroma", $current.ph_log2_diff_min_qt_min_cb_intra_slice_chroma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_cb_log2_size_y as i64);
                    ue!($dir, $ctx, $rw, "ph_max_mtt_hierarchy_depth_intra_slice_chroma", $current.ph_max_mtt_hierarchy_depth_intra_slice_chroma, 0, 2 * (ctb_log2_size_y - min_cb_log2_size_y));
                    if $current.ph_max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
                        let min_qt_log2_size_intra_c: u32 = $current.ph_log2_diff_min_qt_min_cb_intra_slice_chroma as u32 + min_cb_log2_size_y;
                        ue!($dir, $ctx, $rw, "ph_log2_diff_max_bt_min_qt_intra_slice_chroma", $current.ph_log2_diff_max_bt_min_qt_intra_slice_chroma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_intra_c as i64);
                        ue!($dir, $ctx, $rw, "ph_log2_diff_max_tt_min_qt_intra_slice_chroma", $current.ph_log2_diff_max_tt_min_qt_intra_slice_chroma, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_intra_c as i64);
                    } else {
                        infer!($dir, $current.ph_log2_diff_max_bt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_chroma);
                        infer!($dir, $current.ph_log2_diff_max_tt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_chroma);
                    }
                }
            } else {
                infer!($dir, $current.ph_log2_diff_min_qt_min_cb_intra_slice_luma, sps.sps_log2_diff_min_qt_min_cb_intra_slice_luma);
                infer!($dir, $current.ph_max_mtt_hierarchy_depth_intra_slice_luma, sps.sps_max_mtt_hierarchy_depth_intra_slice_luma);
                infer!($dir, $current.ph_log2_diff_max_bt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_luma);
                infer!($dir, $current.ph_log2_diff_max_tt_min_qt_intra_slice_luma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_luma);
                infer!($dir, $current.ph_log2_diff_min_qt_min_cb_intra_slice_chroma, sps.sps_log2_diff_min_qt_min_cb_intra_slice_chroma);
                infer!($dir, $current.ph_max_mtt_hierarchy_depth_intra_slice_chroma, sps.sps_max_mtt_hierarchy_depth_intra_slice_chroma);
                infer!($dir, $current.ph_log2_diff_max_bt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_bt_min_qt_intra_slice_chroma);
                infer!($dir, $current.ph_log2_diff_max_tt_min_qt_intra_slice_chroma, sps.sps_log2_diff_max_tt_min_qt_intra_slice_chroma);
            }

            min_qt_log2_size_intra_y = $current.ph_log2_diff_min_qt_min_cb_intra_slice_luma as u32 + min_cb_log2_size_y;
            if pps.pps_cu_qp_delta_enabled_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_cu_qp_delta_subdiv_intra_slice", $current.ph_cu_qp_delta_subdiv_intra_slice, 0, 2 * (ctb_log2_size_y - min_qt_log2_size_intra_y + $current.ph_max_mtt_hierarchy_depth_intra_slice_luma as u32));
            } else {
                infer!($dir, $current.ph_cu_qp_delta_subdiv_intra_slice, 0);
            }

            if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_cu_chroma_qp_offset_subdiv_intra_slice", $current.ph_cu_chroma_qp_offset_subdiv_intra_slice, 0, 2 * (ctb_log2_size_y - min_qt_log2_size_intra_y + $current.ph_max_mtt_hierarchy_depth_intra_slice_luma as u32));
            } else {
                infer!($dir, $current.ph_cu_chroma_qp_offset_subdiv_intra_slice, 0);
            }
        }
        if $current.ph_inter_slice_allowed_flag != 0 {
            if $current.ph_partition_constraints_override_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_log2_diff_min_qt_min_cb_inter_slice", $current.ph_log2_diff_min_qt_min_cb_inter_slice, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_cb_log2_size_y as i64);
                min_qt_log2_size_inter_y = $current.ph_log2_diff_min_qt_min_cb_inter_slice as u32 + min_cb_log2_size_y;
                ue!($dir, $ctx, $rw, "ph_max_mtt_hierarchy_depth_inter_slice", $current.ph_max_mtt_hierarchy_depth_inter_slice, 0, 2 * (ctb_log2_size_y - min_cb_log2_size_y));
                if $current.ph_max_mtt_hierarchy_depth_inter_slice != 0 {
                    ue!($dir, $ctx, $rw, "ph_log2_diff_max_bt_min_qt_inter_slice", $current.ph_log2_diff_max_bt_min_qt_inter_slice, 0, ctb_log2_size_y as i64 - min_qt_log2_size_inter_y as i64);
                    ue!($dir, $ctx, $rw, "ph_log2_diff_max_tt_min_qt_inter_slice", $current.ph_log2_diff_max_tt_min_qt_inter_slice, 0, ff_min_i64(6, ctb_log2_size_y as i64) - min_qt_log2_size_inter_y as i64);
                }
            } else {
                infer!($dir, $current.ph_log2_diff_min_qt_min_cb_inter_slice, sps.sps_log2_diff_min_qt_min_cb_inter_slice);
                min_qt_log2_size_inter_y = $current.ph_log2_diff_min_qt_min_cb_inter_slice as u32 + min_cb_log2_size_y;
                infer!($dir, $current.ph_max_mtt_hierarchy_depth_inter_slice, sps.sps_max_mtt_hierarchy_depth_inter_slice);
                infer!($dir, $current.ph_log2_diff_max_bt_min_qt_inter_slice, sps.sps_log2_diff_max_bt_min_qt_inter_slice);
                infer!($dir, $current.ph_log2_diff_max_tt_min_qt_inter_slice, sps.sps_log2_diff_max_tt_min_qt_inter_slice);
            }

            if pps.pps_cu_qp_delta_enabled_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_cu_qp_delta_subdiv_inter_slice", $current.ph_cu_qp_delta_subdiv_inter_slice, 0, 2 * (ctb_log2_size_y - min_qt_log2_size_inter_y + $current.ph_max_mtt_hierarchy_depth_inter_slice as u32));
            } else {
                infer!($dir, $current.ph_cu_qp_delta_subdiv_inter_slice, 0);
            }

            if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
                ue!($dir, $ctx, $rw, "ph_cu_chroma_qp_offset_subdiv_inter_slice", $current.ph_cu_chroma_qp_offset_subdiv_inter_slice, 0, 2 * (ctb_log2_size_y - min_qt_log2_size_inter_y + $current.ph_max_mtt_hierarchy_depth_inter_slice as u32));
            } else {
                infer!($dir, $current.ph_cu_chroma_qp_offset_subdiv_inter_slice, 0);
            }
            if sps.sps_temporal_mvp_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "ph_temporal_mvp_enabled_flag", $current.ph_temporal_mvp_enabled_flag);
                if $current.ph_temporal_mvp_enabled_flag != 0 && pps.pps_rpl_info_in_ph_flag != 0 {
                    if $current.ph_ref_pic_lists.rpl_ref_list[1].num_ref_entries > 0 {
                        flag!($dir, $ctx, $rw, "ph_collocated_from_l0_flag", $current.ph_collocated_from_l0_flag);
                    } else {
                        infer!($dir, $current.ph_collocated_from_l0_flag, 1);
                    }
                    if ($current.ph_collocated_from_l0_flag != 0
                        && $current.ph_ref_pic_lists.rpl_ref_list[0].num_ref_entries > 1)
                        || ($current.ph_collocated_from_l0_flag == 0
                            && $current.ph_ref_pic_lists.rpl_ref_list[1].num_ref_entries > 1)
                    {
                        let idx: usize = if $current.ph_collocated_from_l0_flag != 0 { 0 } else { 1 };
                        ue!($dir, $ctx, $rw, "ph_collocated_ref_idx", $current.ph_collocated_ref_idx, 0, $current.ph_ref_pic_lists.rpl_ref_list[idx].num_ref_entries as i64 - 1);
                    } else {
                        infer!($dir, $current.ph_collocated_ref_idx, 0);
                    }
                }
            }
            if sps.sps_mmvd_fullpel_only_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "ph_mmvd_fullpel_only_flag", $current.ph_mmvd_fullpel_only_flag);
            } else {
                infer!($dir, $current.ph_mmvd_fullpel_only_flag, 0);
            }
            if pps.pps_rpl_info_in_ph_flag == 0 || $current.ph_ref_pic_lists.rpl_ref_list[1].num_ref_entries > 0 {
                flag!($dir, $ctx, $rw, "ph_mvd_l1_zero_flag", $current.ph_mvd_l1_zero_flag);
                if sps.sps_bdof_control_present_in_ph_flag != 0 {
                    flag!($dir, $ctx, $rw, "ph_bdof_disabled_flag", $current.ph_bdof_disabled_flag);
                } else {
                    if sps.sps_bdof_control_present_in_ph_flag == 0 {
                        infer!($dir, $current.ph_bdof_disabled_flag, 1 - sps.sps_bdof_enabled_flag);
                    } else {
                        infer!($dir, $current.ph_bdof_disabled_flag, 1);
                    }
                }
                if sps.sps_dmvr_control_present_in_ph_flag != 0 {
                    flag!($dir, $ctx, $rw, "ph_dmvr_disabled_flag", $current.ph_dmvr_disabled_flag);
                } else {
                    if sps.sps_dmvr_control_present_in_ph_flag == 0 {
                        infer!($dir, $current.ph_dmvr_disabled_flag, 1 - sps.sps_dmvr_enabled_flag);
                    } else {
                        infer!($dir, $current.ph_dmvr_disabled_flag, 1);
                    }
                }
            } else {
                infer!($dir, $current.ph_mvd_l1_zero_flag, 1);
            }
            if sps.sps_prof_control_present_in_ph_flag != 0 {
                flag!($dir, $ctx, $rw, "ph_prof_disabled_flag", $current.ph_prof_disabled_flag);
            } else {
                infer!($dir, $current.ph_prof_disabled_flag, !sps.sps_affine_prof_enabled_flag);
            }
            if (pps.pps_weighted_pred_flag != 0 || pps.pps_weighted_bipred_flag != 0) && pps.pps_wp_info_in_ph_flag != 0 {
                // if pps->pps_wp_info_in_ph_fla == 1
                // pred_weight_table will not use num_ref_idx_active
                let num_ref_idx_active = [0u8; 2];
                cbs_h266_pred_weight_table!($dir, $ctx, $rw, &sps, &pps, &$current.ph_ref_pic_lists, &num_ref_idx_active, mref!($dir, $current.ph_pred_weight_table))?;
            }
        }

        qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
        if pps.pps_qp_delta_info_in_ph_flag != 0 {
            se!($dir, $ctx, $rw, "ph_qp_delta", $current.ph_qp_delta, -(qp_bd_offset as i32) - (26 + pps.pps_init_qp_minus26 as i32), 63 - (26 + pps.pps_init_qp_minus26 as i32));
        }

        if sps.sps_joint_cbcr_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_joint_cbcr_sign_flag", $current.ph_joint_cbcr_sign_flag);
        } else {
            infer!($dir, $current.ph_joint_cbcr_sign_flag, 0);
        }
        if sps.sps_sao_enabled_flag != 0 && pps.pps_sao_info_in_ph_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_sao_luma_enabled_flag", $current.ph_sao_luma_enabled_flag);
            if sps.sps_chroma_format_idc != 0 {
                flag!($dir, $ctx, $rw, "ph_sao_chroma_enabled_flag", $current.ph_sao_chroma_enabled_flag);
            } else {
                infer!($dir, $current.ph_sao_chroma_enabled_flag, 0);
            }
        } else {
            infer!($dir, $current.ph_sao_luma_enabled_flag, 0);
            infer!($dir, $current.ph_sao_chroma_enabled_flag, 0);
        }

        if pps.pps_dbf_info_in_ph_flag != 0 {
            flag!($dir, $ctx, $rw, "ph_deblocking_params_present_flag", $current.ph_deblocking_params_present_flag);
        } else {
            infer!($dir, $current.ph_deblocking_params_present_flag, 0);
        }

        if $current.ph_deblocking_params_present_flag != 0 {
            if pps.pps_deblocking_filter_disabled_flag == 0 {
                flag!($dir, $ctx, $rw, "ph_deblocking_filter_disabled_flag", $current.ph_deblocking_filter_disabled_flag);
                if $current.ph_deblocking_filter_disabled_flag == 0 {
                    se!($dir, $ctx, $rw, "ph_luma_beta_offset_div2", $current.ph_luma_beta_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "ph_luma_tc_offset_div2", $current.ph_luma_tc_offset_div2, -12, 12);
                    if pps.pps_chroma_tool_offsets_present_flag != 0 {
                        se!($dir, $ctx, $rw, "ph_cb_beta_offset_div2", $current.ph_cb_beta_offset_div2, -12, 12);
                        se!($dir, $ctx, $rw, "ph_cb_tc_offset_div2", $current.ph_cb_tc_offset_div2, -12, 12);
                        se!($dir, $ctx, $rw, "ph_cr_beta_offset_div2", $current.ph_cr_beta_offset_div2, -12, 12);
                        se!($dir, $ctx, $rw, "ph_cr_tc_offset_div2", $current.ph_cr_tc_offset_div2, -12, 12);
                    } else {
                        infer!($dir, $current.ph_cb_beta_offset_div2, $current.ph_luma_beta_offset_div2);
                        infer!($dir, $current.ph_cb_tc_offset_div2, $current.ph_luma_tc_offset_div2);
                        infer!($dir, $current.ph_cr_beta_offset_div2, $current.ph_luma_beta_offset_div2);
                        infer!($dir, $current.ph_cr_tc_offset_div2, $current.ph_luma_tc_offset_div2);
                    }
                }
            } else {
                infer!($dir, $current.ph_deblocking_filter_disabled_flag, 0);
            }
        } else {
            infer!($dir, $current.ph_deblocking_filter_disabled_flag, pps.pps_deblocking_filter_disabled_flag);
            if $current.ph_deblocking_filter_disabled_flag == 0 {
                infer!($dir, $current.ph_luma_beta_offset_div2, pps.pps_luma_beta_offset_div2);
                infer!($dir, $current.ph_luma_tc_offset_div2, pps.pps_luma_tc_offset_div2);
                infer!($dir, $current.ph_cb_beta_offset_div2, pps.pps_cb_beta_offset_div2);
                infer!($dir, $current.ph_cb_tc_offset_div2, pps.pps_cb_tc_offset_div2);
                infer!($dir, $current.ph_cr_beta_offset_div2, pps.pps_cr_beta_offset_div2);
                infer!($dir, $current.ph_cr_tc_offset_div2, pps.pps_cr_tc_offset_div2);
            }
        }

        if pps.pps_picture_header_extension_present_flag != 0 {
            ue!($dir, $ctx, $rw, "ph_extension_length", $current.ph_extension_length, 0, 256);
            for i in 0..$current.ph_extension_length as i32 {
                us!($dir, $ctx, $rw, 8, "ph_extension_data_byte[i]", $current.ph_extension_data_byte[i as usize], 0x00, 0xff, 1, i);
            }
        }

        Ok(())
    }};
}

/// `cbs_h266_read_picture_header`.
pub fn cbs_h266_read_picture_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawPictureHeader,
) -> Result<(), i32> {
    cbs_h266_picture_header_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_picture_header`.
pub fn cbs_h266_write_picture_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawPictureHeader,
) -> Result<(), i32> {
    cbs_h266_picture_header_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_ph_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        header!($ctx, "Picture Header");

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), VVC_PH_NUT as i32)?;
        cbs_h266_picture_header!($dir, $ctx, $rw, mref_mut!($current.ph_picture_header))?;
        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;
        Ok(())
    }};
}

/// `cbs_h266_read_ph`.
pub fn cbs_h266_read_ph(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawPH,
) -> Result<(), i32> {
    cbs_h266_ph_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_ph`.
pub fn cbs_h266_write_ph(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawPH,
) -> Result<(), i32> {
    cbs_h266_ph_body!(write, ctx, rw, current)
}


macro_rules! cbs_h266_slice_header_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident) => {{
        let mut i: i32;
        let mut nal_unit_type: u8;
        let mut qp_bd_offset: u8;
        let mut num_slices_in_subpic: u16;

        header!($ctx, "Slice Header");

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), -1)?;

        flag!($dir, $ctx, $rw, "sh_picture_header_in_slice_header_flag", $current.sh_picture_header_in_slice_header_flag);
        // C: ph = &current->sh_picture_header (embedded) or h266->ph.  Rust
        // owns a clone so `current` can be mutated freely afterwards (the C
        // pointer aliases are read-only here).
        let ph: H266RawPictureHeader = if $current.sh_picture_header_in_slice_header_flag != 0 {
            // 7.4.8 if sh_picture_header_in_slice_header_flag is true, we do not have a PH NAL unit
            cbs_h266_picture_header!($dir, $ctx, $rw, mref_mut!($current.sh_picture_header))?;
            $current.sh_picture_header.clone()
        } else {
            match $ctx.priv_data.ph.as_ref() {
                Some(p) => p.as_ref().clone(),
                None => {
                    av_log_error!("Picture header not available.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        };

        let pps: Arc<H266RawPPS> = match $ctx.priv_data.pps[ph.ph_pic_parameter_set_id as usize].clone() {
            Some(p) => p,
            None => {
                av_log_error!("PPS id {} not available.\n", ph.ph_pic_parameter_set_id);
                return Err(AVERROR_INVALIDDATA);
            }
        };
        let sps: Arc<H266RawSPS> = match $ctx.priv_data.sps[pps.pps_seq_parameter_set_id as usize].clone() {
            Some(s) => s,
            None => {
                av_log_error!("SPS id {} not available.\n", pps.pps_seq_parameter_set_id);
                return Err(AVERROR_INVALIDDATA);
            }
        };

        if sps.sps_subpic_info_present_flag != 0 {
            ub!($dir, $ctx, $rw, sps.sps_subpic_id_len_minus1 + 1, "sh_subpic_id", $current.sh_subpic_id);
            i = 0;
            while i <= sps.sps_num_subpics_minus1 as i32 {
                if pps.sub_pic_id_val[i as usize] == $current.sh_subpic_id {
                    $current.curr_subpic_idx = i as u16;
                    break;
                }
                i += 1;
            }
            if i > sps.sps_num_subpics_minus1 as i32 {
                av_log_error!("invalid CurrSubpicIdx {}\n", i);
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            $current.curr_subpic_idx = 0;
        }

        num_slices_in_subpic = pps.num_slices_in_subpic[$current.curr_subpic_idx as usize];

        if (pps.pps_rect_slice_flag != 0 && num_slices_in_subpic > 1)
            || (pps.pps_rect_slice_flag == 0 && pps.num_tiles_in_pic > 1)
        {
            let bits: u32;
            let max: u32;
            if pps.pps_rect_slice_flag == 0 {
                bits = ceil_log2(pps.num_tiles_in_pic as u32) as u32;
                max = pps.num_tiles_in_pic as u32 - 1;
            } else {
                bits = ceil_log2(num_slices_in_subpic as u32) as u32;
                max = num_slices_in_subpic as u32 - 1;
            }
            u!($dir, $ctx, $rw, bits, "sh_slice_address", $current.sh_slice_address, 0, max);
        } else {
            infer!($dir, $current.sh_slice_address, 0);
        }

        for i in 0..sps.sps_num_extra_sh_bytes as i32 * 8 {
            if sps.sps_extra_sh_bit_present_flag[i as usize] != 0 {
                flags!($dir, $ctx, $rw, "sh_extra_bit[i]", $current.sh_extra_bit[i as usize], 1, i);
            }
        }

        if pps.pps_rect_slice_flag == 0
            && pps.num_tiles_in_pic as i32 - $current.sh_slice_address as i32 > 1
        {
            ue!($dir, $ctx, $rw, "sh_num_tiles_in_slice_minus1", $current.sh_num_tiles_in_slice_minus1, 0, pps.num_tiles_in_pic as i64 - 1 - $current.sh_slice_address as i64);
        } else {
            infer!($dir, $current.sh_num_tiles_in_slice_minus1, 0);
        }

        if ph.ph_inter_slice_allowed_flag != 0 {
            ue!($dir, $ctx, $rw, "sh_slice_type", $current.sh_slice_type, 0, 2);
        } else {
            infer!($dir, $current.sh_slice_type, 2);
        }

        nal_unit_type = $current.nal_unit_header.nal_unit_type;
        if nal_unit_type == VVC_IDR_W_RADL as u8 || nal_unit_type == VVC_IDR_N_LP as u8
            || nal_unit_type == VVC_CRA_NUT as u8 || nal_unit_type == VVC_GDR_NUT as u8
        {
            flag!($dir, $ctx, $rw, "sh_no_output_of_prior_pics_flag", $current.sh_no_output_of_prior_pics_flag);
        }

        if sps.sps_alf_enabled_flag != 0 {
            if pps.pps_alf_info_in_ph_flag == 0 {
                flag!($dir, $ctx, $rw, "sh_alf_enabled_flag", $current.sh_alf_enabled_flag);
                if $current.sh_alf_enabled_flag != 0 {
                    ub!($dir, $ctx, $rw, 3, "sh_num_alf_aps_ids_luma", $current.sh_num_alf_aps_ids_luma);
                    for i in 0..$current.sh_num_alf_aps_ids_luma as i32 {
                        ubs!($dir, $ctx, $rw, 3, "sh_alf_aps_id_luma[i]", $current.sh_alf_aps_id_luma[i as usize], 1, i);
                    }

                    if sps.sps_chroma_format_idc != 0 {
                        flag!($dir, $ctx, $rw, "sh_alf_cb_enabled_flag", $current.sh_alf_cb_enabled_flag);
                        flag!($dir, $ctx, $rw, "sh_alf_cr_enabled_flag", $current.sh_alf_cr_enabled_flag);
                    }
                    if $current.sh_alf_cb_enabled_flag != 0 || $current.sh_alf_cr_enabled_flag != 0 {
                        ub!($dir, $ctx, $rw, 3, "sh_alf_aps_id_chroma", $current.sh_alf_aps_id_chroma);
                    }

                    if sps.sps_ccalf_enabled_flag != 0 {
                        flag!($dir, $ctx, $rw, "sh_alf_cc_cb_enabled_flag", $current.sh_alf_cc_cb_enabled_flag);
                        if $current.sh_alf_cc_cb_enabled_flag != 0 {
                            ub!($dir, $ctx, $rw, 3, "sh_alf_cc_cb_aps_id", $current.sh_alf_cc_cb_aps_id);
                        }

                        flag!($dir, $ctx, $rw, "sh_alf_cc_cr_enabled_flag", $current.sh_alf_cc_cr_enabled_flag);
                        if $current.sh_alf_cc_cr_enabled_flag != 0 {
                            ub!($dir, $ctx, $rw, 3, "sh_alf_cc_cr_aps_id", $current.sh_alf_cc_cr_aps_id);
                        }
                    }
                }
            } else {
                infer!($dir, $current.sh_alf_enabled_flag, ph.ph_alf_enabled_flag);
                if $current.sh_alf_enabled_flag != 0 {
                    infer!($dir, $current.sh_num_alf_aps_ids_luma, ph.ph_num_alf_aps_ids_luma);
                    for i in 0..$current.sh_num_alf_aps_ids_luma as i32 {
                        infer!($dir, $current.sh_alf_aps_id_luma[i as usize], ph.ph_alf_aps_id_luma[i as usize]);
                    }

                    infer!($dir, $current.sh_alf_cb_enabled_flag, ph.ph_alf_cb_enabled_flag);
                    infer!($dir, $current.sh_alf_cr_enabled_flag, ph.ph_alf_cr_enabled_flag);
                    if $current.sh_alf_cb_enabled_flag != 0 || $current.sh_alf_cr_enabled_flag != 0 {
                        infer!($dir, $current.sh_alf_aps_id_chroma, ph.ph_alf_aps_id_chroma);
                    }

                    if sps.sps_ccalf_enabled_flag != 0 {
                        infer!($dir, $current.sh_alf_cc_cb_enabled_flag, ph.ph_alf_cc_cb_enabled_flag);
                        if $current.sh_alf_cc_cb_enabled_flag != 0 {
                            infer!($dir, $current.sh_alf_cc_cb_aps_id, ph.ph_alf_cc_cb_aps_id);
                        }

                        infer!($dir, $current.sh_alf_cc_cr_enabled_flag, ph.ph_alf_cc_cr_enabled_flag);
                        if $current.sh_alf_cc_cr_enabled_flag != 0 {
                            infer!($dir, $current.sh_alf_cc_cr_aps_id, ph.ph_alf_cc_cr_aps_id);
                        }
                    }
                }
            }
        }

        if $current.sh_picture_header_in_slice_header_flag != 0 {
            infer!($dir, $current.sh_lmcs_used_flag, ph.ph_lmcs_enabled_flag);
            infer!($dir, $current.sh_explicit_scaling_list_used_flag, ph.ph_explicit_scaling_list_enabled_flag);
        } else {
            if ph.ph_lmcs_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "sh_lmcs_used_flag", $current.sh_lmcs_used_flag);
            } else {
                infer!($dir, $current.sh_lmcs_used_flag, 0);
            }

            if ph.ph_explicit_scaling_list_enabled_flag != 0 {
                flag!($dir, $ctx, $rw, "sh_explicit_scaling_list_used_flag", $current.sh_explicit_scaling_list_used_flag);
            } else {
                infer!($dir, $current.sh_explicit_scaling_list_used_flag, 0);
            }
        }

        let ref_pic_lists: &H266RefPicLists = if pps.pps_rpl_info_in_ph_flag == 0
            && ((nal_unit_type != VVC_IDR_W_RADL as u8 && nal_unit_type != VVC_IDR_N_LP as u8)
                || sps.sps_idr_rpl_present_flag != 0)
        {
            cbs_h266_ref_pic_lists!($dir, $ctx, $rw, &sps, &pps, mref_mut!($current.sh_ref_pic_lists))?;
            mref_mut!($current.sh_ref_pic_lists)
        } else {
            &ph.ph_ref_pic_lists
        };
        if ($current.sh_slice_type != VVC_SLICE_TYPE_I as u8
            && ref_pic_lists.rpl_ref_list[0].num_ref_entries > 1)
            || ($current.sh_slice_type == VVC_SLICE_TYPE_B as u8
                && ref_pic_lists.rpl_ref_list[1].num_ref_entries > 1)
        {
            flag!($dir, $ctx, $rw, "sh_num_ref_idx_active_override_flag", $current.sh_num_ref_idx_active_override_flag);
            if $current.sh_num_ref_idx_active_override_flag != 0 {
                for i in 0..(if $current.sh_slice_type == VVC_SLICE_TYPE_B as u8 { 2 } else { 1 }) {
                    if ref_pic_lists.rpl_ref_list[i].num_ref_entries > 1 {
                        ues!($dir, $ctx, $rw, "sh_num_ref_idx_active_minus1[i]", $current.sh_num_ref_idx_active_minus1[i], 0, 14, 1, i);
                    } else {
                        infer!($dir, $current.sh_num_ref_idx_active_minus1[i], 0);
                    }
                }
            }
        } else {
            infer!($dir, $current.sh_num_ref_idx_active_override_flag, 1);
        }

        for i in 0..2 {
            if $current.sh_slice_type == VVC_SLICE_TYPE_B as u8
                || ($current.sh_slice_type == VVC_SLICE_TYPE_P as u8 && i == 0)
            {
                if $current.sh_num_ref_idx_active_override_flag != 0 {
                    $current.num_ref_idx_active[i] = $current.sh_num_ref_idx_active_minus1[i] + 1;
                } else {
                    $current.num_ref_idx_active[i] = ff_min_u32(
                        ref_pic_lists.rpl_ref_list[i].num_ref_entries as u32,
                        pps.pps_num_ref_idx_default_active_minus1[i] as u32 + 1,
                    ) as u8;
                }

                if $current.num_ref_idx_active[i] == 0 {
                    av_log_error!("Inter slice but no reference pictures available for RPL{}.\n", i);
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                $current.num_ref_idx_active[i] = 0;
            }
        }

        if $current.sh_slice_type != VVC_SLICE_TYPE_I as u8 {
            if pps.pps_cabac_init_present_flag != 0 {
                flag!($dir, $ctx, $rw, "sh_cabac_init_flag", $current.sh_cabac_init_flag);
            } else {
                infer!($dir, $current.sh_cabac_init_flag, 0);
            }
            if ph.ph_temporal_mvp_enabled_flag != 0 {
                if pps.pps_rpl_info_in_ph_flag == 0 {
                    if $current.sh_slice_type == VVC_SLICE_TYPE_B as u8 {
                        flag!($dir, $ctx, $rw, "sh_collocated_from_l0_flag", $current.sh_collocated_from_l0_flag);
                    } else {
                        infer!($dir, $current.sh_collocated_from_l0_flag, 1);
                    }
                    if ($current.sh_collocated_from_l0_flag != 0
                        && $current.num_ref_idx_active[0] > 1)
                        || ($current.sh_collocated_from_l0_flag == 0
                            && $current.num_ref_idx_active[1] > 1)
                    {
                        let idx: usize = if $current.sh_collocated_from_l0_flag != 0 { 0 } else { 1 };
                        ue!($dir, $ctx, $rw, "sh_collocated_ref_idx", $current.sh_collocated_ref_idx, 0, $current.num_ref_idx_active[idx] as i64 - 1);
                    } else {
                        infer!($dir, $current.sh_collocated_ref_idx, 0);
                    }
                } else {
                    if $current.sh_slice_type == VVC_SLICE_TYPE_B as u8 {
                        infer!($dir, $current.sh_collocated_from_l0_flag, ph.ph_collocated_from_l0_flag);
                    } else {
                        infer!($dir, $current.sh_collocated_from_l0_flag, 1);
                    }
                    infer!($dir, $current.sh_collocated_ref_idx, ph.ph_collocated_ref_idx);
                }
            }
            if pps.pps_wp_info_in_ph_flag == 0
                && ((pps.pps_weighted_pred_flag != 0 && $current.sh_slice_type == VVC_SLICE_TYPE_P as u8)
                    || (pps.pps_weighted_bipred_flag != 0 && $current.sh_slice_type == VVC_SLICE_TYPE_B as u8))
            {
                cbs_h266_pred_weight_table!($dir, $ctx, $rw, &sps, &pps, ref_pic_lists, &$current.num_ref_idx_active, mref!($dir, $current.sh_pred_weight_table))?;
            }
        }
        qp_bd_offset = 6 * sps.sps_bitdepth_minus8;
        if pps.pps_qp_delta_info_in_ph_flag == 0 {
            se!($dir, $ctx, $rw, "sh_qp_delta", $current.sh_qp_delta, -(qp_bd_offset as i32) - (26 + pps.pps_init_qp_minus26 as i32), 63 - (26 + pps.pps_init_qp_minus26 as i32));
        }
        if pps.pps_slice_chroma_qp_offsets_present_flag != 0 {
            let mut off: i8;

            se!($dir, $ctx, $rw, "sh_cb_qp_offset", $current.sh_cb_qp_offset, -12, 12);
            off = (pps.pps_cb_qp_offset as i32 + $current.sh_cb_qp_offset as i32) as i8;
            if off < -12 || off > 12 {
                av_log_error!("pps_cb_qp_offset + sh_cb_qp_offset ({}) not in range [-12, 12].\n", off);
                return Err(AVERROR_INVALIDDATA);
            }

            se!($dir, $ctx, $rw, "sh_cr_qp_offset", $current.sh_cr_qp_offset, -12, 12);
            off = (pps.pps_cr_qp_offset as i32 + $current.sh_cr_qp_offset as i32) as i8;
            if off < -12 || off > 12 {
                av_log_error!("pps_cr_qp_offset + sh_cr_qp_offset ({}) not in range [-12, 12].\n", off);
                return Err(AVERROR_INVALIDDATA);
            }

            if sps.sps_joint_cbcr_enabled_flag != 0 {
                se!($dir, $ctx, $rw, "sh_joint_cbcr_qp_offset", $current.sh_joint_cbcr_qp_offset, -12, 12);
                off = (pps.pps_joint_cbcr_qp_offset_value as i32 + $current.sh_joint_cbcr_qp_offset as i32) as i8;
                if off < -12 || off > 12 {
                    av_log_error!("pps_joint_cbcr_qp_offset_value + sh_joint_cbcr_qp_offset ({}) not in range [-12, 12]. \n", off);
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                infer!($dir, $current.sh_joint_cbcr_qp_offset, 0);
            }
        } else {
            infer!($dir, $current.sh_cb_qp_offset, 0);
            infer!($dir, $current.sh_cr_qp_offset, 0);
            infer!($dir, $current.sh_joint_cbcr_qp_offset, 0);
        }
        if pps.pps_cu_chroma_qp_offset_list_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sh_cu_chroma_qp_offset_enabled_flag", $current.sh_cu_chroma_qp_offset_enabled_flag);
        } else {
            infer!($dir, $current.sh_cu_chroma_qp_offset_enabled_flag, 0);
        }
        if sps.sps_sao_enabled_flag != 0 && pps.pps_sao_info_in_ph_flag == 0 {
            flag!($dir, $ctx, $rw, "sh_sao_luma_used_flag", $current.sh_sao_luma_used_flag);
            if sps.sps_chroma_format_idc != 0 {
                flag!($dir, $ctx, $rw, "sh_sao_chroma_used_flag", $current.sh_sao_chroma_used_flag);
            } else {
                infer!($dir, $current.sh_sao_chroma_used_flag, ph.ph_sao_chroma_enabled_flag);
            }
        } else {
            infer!($dir, $current.sh_sao_luma_used_flag, ph.ph_sao_luma_enabled_flag);
            infer!($dir, $current.sh_sao_chroma_used_flag, ph.ph_sao_chroma_enabled_flag);
        }

        if pps.pps_deblocking_filter_override_enabled_flag != 0 && pps.pps_dbf_info_in_ph_flag == 0 {
            flag!($dir, $ctx, $rw, "sh_deblocking_params_present_flag", $current.sh_deblocking_params_present_flag);
        } else {
            infer!($dir, $current.sh_deblocking_params_present_flag, 0);
        }
        if $current.sh_deblocking_params_present_flag != 0 {
            if pps.pps_deblocking_filter_disabled_flag == 0 {
                flag!($dir, $ctx, $rw, "sh_deblocking_filter_disabled_flag", $current.sh_deblocking_filter_disabled_flag);
            } else {
                infer!($dir, $current.sh_deblocking_filter_disabled_flag, 0);
            }
            if $current.sh_deblocking_filter_disabled_flag == 0 {
                se!($dir, $ctx, $rw, "sh_luma_beta_offset_div2", $current.sh_luma_beta_offset_div2, -12, 12);
                se!($dir, $ctx, $rw, "sh_luma_tc_offset_div2", $current.sh_luma_tc_offset_div2, -12, 12);
                if pps.pps_chroma_tool_offsets_present_flag != 0 {
                    se!($dir, $ctx, $rw, "sh_cb_beta_offset_div2", $current.sh_cb_beta_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "sh_cb_tc_offset_div2", $current.sh_cb_tc_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "sh_cr_beta_offset_div2", $current.sh_cr_beta_offset_div2, -12, 12);
                    se!($dir, $ctx, $rw, "sh_cr_tc_offset_div2", $current.sh_cr_tc_offset_div2, -12, 12);
                } else {
                    infer!($dir, $current.sh_cb_beta_offset_div2, $current.sh_luma_beta_offset_div2);
                    infer!($dir, $current.sh_cb_tc_offset_div2, $current.sh_luma_tc_offset_div2);
                    infer!($dir, $current.sh_cr_beta_offset_div2, $current.sh_luma_beta_offset_div2);
                    infer!($dir, $current.sh_cr_tc_offset_div2, $current.sh_luma_tc_offset_div2);
                }
            }
        } else {
            infer!($dir, $current.sh_deblocking_filter_disabled_flag, ph.ph_deblocking_filter_disabled_flag);
            if $current.sh_deblocking_filter_disabled_flag == 0 {
                infer!($dir, $current.sh_luma_beta_offset_div2, ph.ph_luma_beta_offset_div2);
                infer!($dir, $current.sh_luma_tc_offset_div2, ph.ph_luma_tc_offset_div2);
                infer!($dir, $current.sh_cb_beta_offset_div2, ph.ph_cb_beta_offset_div2);
                infer!($dir, $current.sh_cb_tc_offset_div2, ph.ph_cb_tc_offset_div2);
                infer!($dir, $current.sh_cr_beta_offset_div2, ph.ph_cr_beta_offset_div2);
                infer!($dir, $current.sh_cr_tc_offset_div2, ph.ph_cr_tc_offset_div2);
            }
        }

        if sps.sps_dep_quant_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sh_dep_quant_used_flag", $current.sh_dep_quant_used_flag);
        } else {
            infer!($dir, $current.sh_dep_quant_used_flag, 0);
        }

        if sps.sps_sign_data_hiding_enabled_flag != 0 && $current.sh_dep_quant_used_flag == 0 {
            flag!($dir, $ctx, $rw, "sh_sign_data_hiding_used_flag", $current.sh_sign_data_hiding_used_flag);
        } else {
            infer!($dir, $current.sh_sign_data_hiding_used_flag, 0);
        }

        if sps.sps_transform_skip_enabled_flag != 0
            && $current.sh_dep_quant_used_flag == 0
            && $current.sh_sign_data_hiding_used_flag == 0
        {
            flag!($dir, $ctx, $rw, "sh_ts_residual_coding_disabled_flag", $current.sh_ts_residual_coding_disabled_flag);
        } else {
            infer!($dir, $current.sh_ts_residual_coding_disabled_flag, 0);
        }

        if $current.sh_ts_residual_coding_disabled_flag == 0 && sps.sps_ts_residual_coding_rice_present_in_sh_flag != 0 {
            ub!($dir, $ctx, $rw, 3, "sh_ts_residual_coding_rice_idx_minus1", $current.sh_ts_residual_coding_rice_idx_minus1);
        } else {
            infer!($dir, $current.sh_ts_residual_coding_rice_idx_minus1, 0);
        }

        if sps.sps_reverse_last_sig_coeff_enabled_flag != 0 {
            flag!($dir, $ctx, $rw, "sh_reverse_last_sig_coeff_flag", $current.sh_reverse_last_sig_coeff_flag);
        } else {
            infer!($dir, $current.sh_reverse_last_sig_coeff_flag, 0);
        }

        if pps.pps_slice_header_extension_present_flag != 0 {
            ue!($dir, $ctx, $rw, "sh_slice_header_extension_length", $current.sh_slice_header_extension_length, 0, 256);
            for i in 0..$current.sh_slice_header_extension_length as i32 {
                us!($dir, $ctx, $rw, 8, "sh_slice_header_extension_data_byte[i]", $current.sh_slice_header_extension_data_byte[i as usize], 0x00, 0xff, 1, i);
            }
        }

        $current.num_entry_points = 0;
        if sps.sps_entry_point_offsets_present_flag != 0 {
            let entropy_sync: u8 = sps.sps_entropy_coding_sync_enabled_flag;
            let mut height: i32;
            if pps.pps_rect_slice_flag != 0 {
                let mut width_in_tiles: i32;
                let mut slice_idx: i32 = $current.sh_slice_address as i32;
                for i in 0..$current.curr_subpic_idx as i32 {
                    slice_idx += pps.num_slices_in_subpic[i as usize] as i32;
                }
                if slice_idx > pps.pps_num_slices_in_pic_minus1 as i32 {
                    av_log_error!("Invalid slice address {}\n", slice_idx);
                    return Err(AVERROR_INVALIDDATA);
                }

                if pps.pps_single_slice_per_subpic_flag != 0 {
                    let mut width_in_ctus: i32;
                    let mut height_in_ctus: i32;
                    if sps.sps_subpic_info_present_flag != 0 {
                        width_in_ctus = sps.sps_subpic_width_minus1[slice_idx as usize] as i32 + 1;
                        height_in_ctus = sps.sps_subpic_height_minus1[slice_idx as usize] as i32 + 1;
                    } else {
                        let log2_ctb_size: i32 = sps.sps_log2_ctu_size_minus5 as i32 + 5;
                        let ctb_size: i32 = 1 << log2_ctb_size;
                        width_in_ctus = (pps.pps_pic_width_in_luma_samples as i32 + ctb_size - 1) >> log2_ctb_size;
                        height_in_ctus = (pps.pps_pic_height_in_luma_samples as i32 + ctb_size - 1) >> log2_ctb_size;
                    }

                    let subpic_l: i32 = sps.sps_subpic_ctu_top_left_x[slice_idx as usize] as i32;
                    let subpic_r: i32 = subpic_l + width_in_ctus;

                    let mut ctb_x: i32 = 0;
                    let mut tile_x: i32 = 0;
                    while ctb_x < subpic_l && tile_x < pps.num_tile_columns as i32 {
                        ctb_x += pps.col_width_val[tile_x as usize] as i32;
                        tile_x += 1;
                    }

                    width_in_tiles = 0;
                    while ctb_x < subpic_r && tile_x < pps.num_tile_columns as i32 {
                        ctb_x += pps.col_width_val[tile_x as usize] as i32;
                        width_in_tiles += 1;
                        tile_x += 1;
                    }

                    if entropy_sync != 0 {
                        height = height_in_ctus;
                    } else {
                        let subpic_t: i32 = sps.sps_subpic_ctu_top_left_y[slice_idx as usize] as i32;
                        let subpic_b: i32 = subpic_t + height_in_ctus;

                        let mut ctb_y: i32 = 0;
                        let mut tile_y: i32 = 0;
                        let mut height_in_tiles: i32;
                        while ctb_y < subpic_t && tile_y < pps.num_tile_rows as i32 {
                            ctb_y += pps.row_height_val[tile_y as usize] as i32;
                            tile_y += 1;
                        }

                        height_in_tiles = 0;
                        while ctb_y < subpic_b && tile_y < pps.num_tile_rows as i32 {
                            ctb_y += pps.row_height_val[tile_y as usize] as i32;
                            height_in_tiles += 1;
                            tile_y += 1;
                        }

                        height = height_in_tiles;
                    }
                } else {
                    width_in_tiles = pps.pps_slice_width_in_tiles_minus1[slice_idx as usize] as i32 + 1;

                    if entropy_sync != 0 {
                        height = pps.slice_height_in_ctus[slice_idx as usize] as i32;
                    } else {
                        height = pps.pps_slice_height_in_tiles_minus1[slice_idx as usize] as i32 + 1;
                    }
                }

                $current.num_entry_points = (width_in_tiles * height) as u32;
            } else {
                let mut tile_idx: i32;
                let mut tile_y: i32;
                tile_idx = $current.sh_slice_address as i32;
                while tile_idx <= $current.sh_slice_address as i32 + $current.sh_num_tiles_in_slice_minus1 as i32 {
                    tile_y = tile_idx / pps.num_tile_columns as i32;
                    height = pps.row_height_val[tile_y as usize] as i32;
                    $current.num_entry_points += if entropy_sync != 0 { height as u32 } else { 1 };
                    tile_idx += 1;
                }
            }
            $current.num_entry_points = $current.num_entry_points.wrapping_sub(1);
            if $current.num_entry_points > VVC_MAX_ENTRY_POINTS {
                av_log_error!("Too many entry points: {}.\n", $current.num_entry_points);
                return Err(AVERROR_PATCHWELCOME);
            }
            if $current.num_entry_points > 0 {
                ue!($dir, $ctx, $rw, "sh_entry_offset_len_minus1", $current.sh_entry_offset_len_minus1, 0, 31);
                for i in 0..$current.num_entry_points as i32 {
                    ubs!($dir, $ctx, $rw, $current.sh_entry_offset_len_minus1 + 1, "sh_entry_point_offset_minus1[i]", $current.sh_entry_point_offset_minus1[i as usize], 1, i);
                }
            }
        }
        cbs_h266_byte_alignment!($dir, $ctx, $rw)?;

        Ok(())
    }};
}

/// `cbs_h266_read_slice_header`.
pub fn cbs_h266_read_slice_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSliceHeader,
) -> Result<(), i32> {
    cbs_h266_slice_header_body!(read, ctx, rw, current)
}

/// `cbs_h266_write_slice_header`.
pub fn cbs_h266_write_slice_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawSliceHeader,
) -> Result<(), i32> {
    cbs_h266_slice_header_body!(write, ctx, rw, current)
}

macro_rules! cbs_h266_sei_body {
    ($dir:ident, $ctx:ident, $rw:ident, $current:ident, $prefix:expr) => {{
        if $prefix {
            header!($ctx, "Prefix Supplemental Enhancement Information");
        } else {
            header!($ctx, "Suffix Supplemental Enhancement Information");
        }

        cbs_h266_nal_unit_header!($dir, $ctx, $rw, mref!($dir, $current.nal_unit_header), if $prefix { VVC_PREFIX_SEI_NUT as i32 } else { VVC_SUFFIX_SEI_NUT as i32 })?;

        cbs_sei_message_list!($dir, $ctx, $rw, &mut $current.message_list, $prefix)?;

        cbs_h266_rbsp_trailing_bits!($dir, $ctx, $rw)?;

        Ok(())
    }};
}

/// `cbs_h266_read_sei`.
pub fn cbs_h266_read_sei(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut H266RawSEI,
    prefix: bool,
) -> Result<(), i32> {
    cbs_h266_sei_body!(read, ctx, rw, current, prefix)
}

/// `cbs_h266_write_sei`.
pub fn cbs_h266_write_sei(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut H266RawSEI,
    prefix: bool,
) -> Result<(), i32> {
    cbs_h266_sei_body!(write, ctx, rw, current, prefix)
}


// ---------------------------------------------------------------------------
// cbs_h266.c — the H.266 CodedBitstreamType implementation.
// ---------------------------------------------------------------------------

/// `cbs_h266_split_fragment` (cbs_h266.c).  VVCC header when `header` and
/// the first byte is nonzero, Annex B / NALFF otherwise.
fn cbs_h266_split_fragment(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> Result<(), i32> {
    debug_assert!(frag.units.is_empty()); // av_assert0(frag->data && frag->nb_units == 0)
    ctx.priv_data.common.nb_sei_messages = 0;
    if frag.data_size == 0 {
        return Ok(());
    }

    if header && frag.data[0] != 0 {
        // VVCC header.
        let mut ptl_present_flag: i32;
        let mut num_arrays: i32;
        let mut b: i32;
        let mut i: i32;
        let mut j: i32;

        ctx.priv_data.common.mp4 = true;

        // C reads frag->data through a pointer while appending units; the
        // Rust port parses from an owned copy so frag stays usable.
        let frag_data = frag.data.clone();
        let mut gbc = GetByteContext::init(&frag_data);

        b = gbc.get_byte() as i32;
        ctx.priv_data.common.nal_length_size = ((b >> 1) & 3) + 1;
        ptl_present_flag = b & 1;

        if ptl_present_flag != 0 {
            let mut num_sublayers: i32;
            let mut num_bytes_constraint_info: i32;
            let mut num_sub_profiles: i32;
            num_sublayers = ((gbc.get_be16u() >> 4) & 7) as i32;
            gbc.skip(1);

            // begin VvcPTLRecord(num_sublayers);
            num_bytes_constraint_info = (gbc.get_byte() & 0x3f) as i32;
            gbc.skip(2 + num_bytes_constraint_info as u32);
            if num_sublayers > 1 {
                let mut count_present_flags: i32 = 0;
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
            gbc.skip(num_sub_profiles as u32 * 4);
            // end VvcPTLRecord(num_sublayers);

            gbc.skip(3 * 2);
        }

        num_arrays = gbc.get_byte() as i32;
        for j in 0..num_arrays {
            let mut start: usize;
            let mut end: usize;
            let mut size: u32;
            let nal_unit_type: i32 = (gbc.get_byte() & 0x1f) as i32;
            let mut num_nalus: u32 = 1;
            if nal_unit_type != VVC_DCI_NUT as i32 && nal_unit_type != VVC_OPI_NUT as i32 {
                num_nalus = gbc.get_be16();
            }

            start = gbc.tell() as usize;
            i = 0;
            while i < num_nalus as i32 {
                if gbc.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                size = gbc.get_be16();
                if gbc.bytes_left() < size as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gbc.skip(size);
                i += 1;
            }
            end = gbc.tell() as usize;

            let err = ff_h2645_packet_split(
                &mut ctx.priv_data.common.read_packet,
                &frag_data[start..end],
                (end - start) as i32,
                2,
                AV_CODEC_ID_VVC,
                H2645_FLAG_IS_NALFF | H2645_FLAG_SMALL_PADDING | H2645_FLAG_USE_REF,
            );
            if let Err(e) = err {
                av_log_error!(
                    "Failed to split VVCC array {} ({} NAL units of type {}).\n",
                    i, num_nalus, nal_unit_type
                );
                return Err(e);
            }
            ff_cbs_h2645_fragment_add_nals(ctx, frag, &ctx.priv_data.common.read_packet)?;
        }
    } else {
        // Annex B, or later MP4 with already-known parameters.
        let flags: i32 = (H2645_FLAG_IS_NALFF * i32::from(ctx.priv_data.common.mp4))
            | H2645_FLAG_SMALL_PADDING
            | H2645_FLAG_USE_REF;

        ff_h2645_packet_split(
            &mut ctx.priv_data.common.read_packet,
            &frag.data,
            frag.data_size as i32,
            ctx.priv_data.common.nal_length_size,
            AV_CODEC_ID_VVC,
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
    let content = unit.content.as_ref().ok_or(AVERROR_BUG)?;
    let H266Content::Vps(vps) = content else {
        return Err(AVERROR_BUG);
    };
    let id = vps.vps_video_parameter_set_id as usize;
    // ff_cbs_make_unit_refcounted: content is always refcounted (Arc).
    debug_assert!(unit.content.is_some());
    ctx.priv_data.vps[id] = Some(vps.clone());
    Ok(())
}

/// `cbs_h266_replace_pps` (cbs_h266.c, via the cbs_h266_replace_ps macro).
fn cbs_h266_replace_pps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let content = unit.content.as_ref().ok_or(AVERROR_BUG)?;
    let H266Content::Pps(pps) = content else {
        return Err(AVERROR_BUG);
    };
    let id = pps.pps_pic_parameter_set_id as usize;
    // ff_cbs_make_unit_refcounted: content is always refcounted (Arc).
    debug_assert!(unit.content.is_some());
    ctx.priv_data.pps[id] = Some(pps.clone());
    Ok(())
}

/// `cbs_h266_replace_sps` (cbs_h266.c).
///
/// The C `memcmp(priv->sps[id], unit->content_ref, sizeof(...))` compares
/// raw struct bytes (including pointer fields); Rust `PartialEq` compares
/// field values.  The only observable effect is whether dependent PPS slots
/// are dropped when an SPS id is redefined; value equality is the sensible
/// safe-Rust equivalent (documented deviation).
fn cbs_h266_replace_sps(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Result<(), i32> {
    let content = unit.content.as_ref().ok_or(AVERROR_BUG)?;
    let H266Content::Sps(sps) = content else {
        return Err(AVERROR_BUG);
    };
    let id = sps.sps_seq_parameter_set_id as usize;
    // ff_cbs_make_unit_refcounted: content is always refcounted (Arc).
    debug_assert!(unit.content.is_some());
    if let Some(old) = ctx.priv_data.sps[id].as_ref() {
        if old.as_ref() != sps.as_ref() {
            for pps in ctx.priv_data.pps.iter_mut() {
                if let Some(p) = pps {
                    if p.pps_seq_parameter_set_id as usize == id {
                        *pps = None;
                    }
                }
            }
        }
    }
    ctx.priv_data.sps[id] = Some(sps.clone());
    Ok(())
}

/// `cbs_h266_replace_ph` (cbs_h266.c).
///
/// C stores `ph_ref` = the unit's content_ref and `ph` = a pointer into it
/// (a standalone PH unit's `ph_picture_header`, or an embedded slice-header
/// `sh_picture_header`).  Rust stores a value-cloned `Arc<H266RawPictureHeader>`
/// (the picture header is never mutated through this alias; see module
/// docs), so the unit content refcount is not shared here.
fn cbs_h266_replace_ph(
    ctx: &mut CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
    ph: &H266RawPictureHeader,
) -> Result<(), i32> {
    // C av_assert0(unit->content_ref) holds because ff_cbs_alloc_unit_content
    // pre-allocates the content before read_unit; this port builds the
    // content locally and assigns it after the embedded-PH replace_ph call,
    // so unit.content may still be None here (slice read path).
    let _ = unit;
    ctx.priv_data.ph = Some(Arc::new(ph.clone()));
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

    match unit.r#type {
        VVC_DCI_NUT => {
            let mut dci = H266RawDCI::default();
            cbs_h266_read_dci(ctx, &mut gbc, &mut dci)?;
            unit.content = Some(H266Content::Dci(Arc::new(dci)));
        }
        VVC_OPI_NUT => {
            let mut opi = H266RawOPI::default();
            cbs_h266_read_opi(ctx, &mut gbc, &mut opi)?;
            unit.content = Some(H266Content::Opi(Arc::new(opi)));
        }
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
        VVC_PREFIX_APS_NUT | VVC_SUFFIX_APS_NUT => {
            let mut aps = H266RawAPS::default();
            cbs_h266_read_aps(ctx, &mut gbc, &mut aps, unit.r#type == VVC_PREFIX_APS_NUT)?;
            unit.content = Some(H266Content::Aps(Arc::new(aps)));
        }
        VVC_PH_NUT => {
            let mut ph = H266RawPH::default();
            cbs_h266_read_ph(ctx, &mut gbc, &mut ph)?;
            unit.content = Some(H266Content::Ph(Arc::new(ph.clone())));
            cbs_h266_replace_ph(ctx, unit, &ph.ph_picture_header)?;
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

            let pos: i32 = gbc.get_bits_count();
            let len: usize = data.len();

            if slice.header.sh_picture_header_in_slice_header_flag != 0 {
                cbs_h266_replace_ph(ctx, unit, &slice.header.sh_picture_header)?;
                // slice->ph_ref = NULL (the C ph_ref is the unit content;
                // the Rust ph is a value clone, no separate ref).
            } else {
                // slice->ph_ref = av_refstruct_ref(h266->ph_ref) — modelled
                // by the ph Arc clone below.
            }
            // slice->ph = h266->ph; slice->pps/sps = av_refstruct_ref(...).
            let ph: Arc<H266RawPictureHeader> = ctx
                .priv_data
                .ph
                .clone()
                .ok_or(AVERROR_BUG)?;
            let pps: Arc<H266RawPPS> = ctx
                .priv_data
                .pps
                .get(ph.ph_pic_parameter_set_id as usize)
                .and_then(|p| p.clone())
                .ok_or(AVERROR_BUG)?;
            let sps: Arc<H266RawSPS> = ctx
                .priv_data
                .sps
                .get(pps.pps_seq_parameter_set_id as usize)
                .and_then(|s| s.clone())
                .ok_or(AVERROR_BUG)?;
            slice.ph = Some(ph);
            slice.pps = Some(pps);
            slice.sps = Some(sps);

            let byte_pos: usize = pos as usize / 8;
            // C would form a pointer past the end and underflow data_size;
            // the safe port rejects.
            if byte_pos > len {
                return Err(AVERROR_INVALIDDATA);
            }
            slice.header_size = byte_pos;
            slice.data_size = len - byte_pos;
            // C: slice->data = unit->data + pos / 8 (shared buffer); owned copy here.
            slice.data = data[byte_pos..].to_vec();
            slice.data_bit_start = pos % 8;
            unit.content = Some(H266Content::Slice(Arc::new(slice)));
        }
        VVC_AUD_NUT => {
            let mut aud = H266RawAUD::default();
            cbs_h266_read_aud(ctx, &mut gbc, &mut aud)?;
            unit.content = Some(H266Content::Aud(Arc::new(aud)));
        }
        VVC_PREFIX_SEI_NUT | VVC_SUFFIX_SEI_NUT => {
            let mut sei = H266RawSEI::default();
            cbs_h266_read_sei(ctx, &mut gbc, &mut sei, unit.r#type == VVC_PREFIX_SEI_NUT)?;
            unit.content = Some(H266Content::Sei(Arc::new(sei)));
        }
        _ => return Err(AVERROR_ENOSYS),
    }
    Ok(())
}

/// `cbs_h266_write_nal_unit` (cbs_h266.c).
fn cbs_h266_write_nal_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    match unit.r#type {
        VVC_DCI_NUT => {
            let H266Content::Dci(dci) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h266_write_dci(ctx, pbc, dci)?;
        }
        VVC_OPI_NUT => {
            let H266Content::Opi(opi) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h266_write_opi(ctx, pbc, opi)?;
        }
        VVC_VPS_NUT => {
            let H266Content::Vps(vps) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the VPS (vps_profile_tier_level allocate check) during
            // write; ensure exclusive access (COW if the Arc is shared).
            if Arc::get_mut(vps).is_none() {
                let new = Arc::new((**vps).clone());
                *vps = new;
            }
            cbs_h266_write_vps(ctx, pbc, Arc::get_mut(vps).unwrap())?;
            cbs_h266_replace_vps(ctx, unit)?;
        }
        VVC_SPS_NUT => {
            let H266Content::Sps(sps) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the SPS (rpl1_same_as_rpl0 copy) during write;
            // ensure exclusive access (COW if the Arc is shared).
            if Arc::get_mut(sps).is_none() {
                let new = Arc::new((**sps).clone());
                *sps = new;
            }
            cbs_h266_write_sps(ctx, pbc, Arc::get_mut(sps).unwrap())?;
            cbs_h266_replace_sps(ctx, unit)?;
        }
        VVC_PPS_NUT => {
            let H266Content::Pps(pps) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the PPS (derived tile/slice values) during write;
            // ensure exclusive access (COW if the Arc is shared).
            if Arc::get_mut(pps).is_none() {
                let new = Arc::new((**pps).clone());
                *pps = new;
            }
            cbs_h266_write_pps(ctx, pbc, Arc::get_mut(pps).unwrap())?;
            cbs_h266_replace_pps(ctx, unit)?;
        }
        VVC_PREFIX_APS_NUT | VVC_SUFFIX_APS_NUT => {
            let H266Content::Aps(aps) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h266_write_aps(ctx, pbc, aps, unit.r#type == VVC_PREFIX_APS_NUT)?;
        }
        VVC_PH_NUT => {
            let H266Content::Ph(ph) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the PH (ref_pic_lists memcpy) during write; ensure
            // exclusive access (COW if the Arc is shared).
            if Arc::get_mut(ph).is_none() {
                let new = Arc::new((**ph).clone());
                *ph = new;
            }
            cbs_h266_write_ph(ctx, pbc, Arc::get_mut(ph).unwrap())?;
            // Clone so the mutable `unit.content` borrow (ph) ends before
            // cbs_h266_replace_ph takes &unit.
            let ph_picture_header = ph.ph_picture_header.clone();
            cbs_h266_replace_ph(ctx, unit, &ph_picture_header)?;
        }
        VVC_TRAIL_NUT
        | VVC_STSA_NUT
        | VVC_RADL_NUT
        | VVC_RASL_NUT
        | VVC_IDR_W_RADL
        | VVC_IDR_N_LP
        | VVC_CRA_NUT
        | VVC_GDR_NUT => {
            let H266Content::Slice(slice) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the slice header (derived values) during write;
            // ensure exclusive access (COW if the Arc is shared).
            if Arc::get_mut(slice).is_none() {
                let new = Arc::new((**slice).clone());
                *slice = new;
            }
            let slice = Arc::get_mut(slice).unwrap();
            cbs_h266_write_slice_header(ctx, pbc, &mut slice.header)?;

            if slice.header.sh_picture_header_in_slice_header_flag != 0 {
                // cbs_h266_replace_ph(ctx, unit, &slice.header.sh_picture_header)
                // inlined: `slice` is a live mutable borrow of unit.content,
                // so the `&unit` argument of replace_ph cannot be taken here.
                // replace_ph only assigns ctx.priv_data.ph (ctx is a separate
                // object), which is exactly what this does.
                ctx.priv_data.ph = Some(Arc::new(slice.header.sh_picture_header.clone()));
            }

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
        VVC_AUD_NUT => {
            let H266Content::Aud(aud) = unit.content.as_ref().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            cbs_h266_write_aud(ctx, pbc, aud)?;
        }
        VVC_PREFIX_SEI_NUT | VVC_SUFFIX_SEI_NUT => {
            let H266Content::Sei(sei) = unit.content.as_mut().ok_or(AVERROR_BUG)? else {
                return Err(AVERROR_BUG);
            };
            // C mutates the message list (payload_size) during write;
            // ensure exclusive access (COW if the Arc is shared).
            if Arc::get_mut(sei).is_none() {
                let new = Arc::new((**sei).clone());
                *sei = new;
            }
            cbs_h266_write_sei(
                ctx,
                pbc,
                Arc::get_mut(sei).unwrap(),
                unit.r#type == VVC_PREFIX_SEI_NUT,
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
    cbs_h266_flush(ctx);
    ff_h2645_packet_uninit(&mut ctx.priv_data.common.read_packet);
}

/// `cbs_h266_free_slice` (cbs_h266.c) — the slice content_free callback.
/// The Rust `Arc`/`Vec` drops replace the C RefStruct/AVBuffer unrefs.
pub fn cbs_h266_free_slice(slice: &mut H266RawSlice) {
    // av_buffer_unref(&slice->data_ref); av_refstruct_unref(&slice->sps/pps/ph_ref);
    let _ = (&mut slice.data, &mut slice.sps, &mut slice.pps, &mut slice.ph);
}

/// `cbs_h266_free_sei` (cbs_h266.c) — the SEI content_free callback.
pub fn cbs_h266_free_sei(sei: &mut H266RawSEI) {
    ff_cbs_sei_free_message_list(&mut sei.message_list);
}

/// `ff_cbs_type_h266` (cbs_h266.c).
pub static FF_CBS_TYPE_H266: CodedBitstreamType = CodedBitstreamType {
    codec_id: AV_CODEC_ID_VVC,
    priv_data_size: std::mem::size_of::<CodedBitstreamH266Context>(),
    split_fragment: cbs_h266_split_fragment,
    read_unit: cbs_h266_read_nal_unit,
    write_unit: cbs_h266_write_nal_unit,
    discarded_unit: None,
    assemble_fragment: ff_cbs_h2645_assemble_fragment,
    flush: cbs_h266_flush,
    close: cbs_h266_close,
};


// ---------------------------------------------------------------------------
// cbs.c — core CodedBitstreamContext machinery (H.266-specialized).
// ---------------------------------------------------------------------------

const DISCARD_FLAG_KEEP_NON_VCL: i32 = 0x01;

/// `ff_cbs_init` (cbs.c).  C takes `(CodedBitstreamContext **, codec_id,
/// log_ctx)`; the Rust port returns the context and does not model
/// log_ctx.  Only AV_CODEC_ID_VVC is supported.
pub fn ff_cbs_init(codec_id: i32) -> Result<CodedBitstreamContext, i32> {
    if codec_id != AV_CODEC_ID_VVC {
        return Err(AVERROR_EINVAL);
    }
    Ok(CodedBitstreamContext {
        log_ctx: None,
        decompose_unit_types: None,
        trace_enable: false,
        trace_level: AV_LOG_TRACE,
        priv_data: CodedBitstreamH266Context::default(),
        write_buffer: Vec::new(),
        write_buffer_size: 0,
    })
}

/// `ff_cbs_flush` (cbs.c).
pub fn ff_cbs_flush(ctx: &mut CodedBitstreamContext) {
    cbs_h266_flush(ctx);
}

/// `ff_cbs_close` (cbs.c).  C takes `&mut *ctx` and frees it; the Rust
/// port clears the internal state (the caller drops the context).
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

    cbs_h266_write_nal_unit(ctx, unit, &mut pbc)?;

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
    content: Option<H266Content>,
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
    for desc in FF_CBS_H266_UNIT_TYPES.iter() {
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
        H266Content::Dci(a) => Arc::get_mut(a).is_none(),
        H266Content::Opi(a) => Arc::get_mut(a).is_none(),
        H266Content::Vps(a) => Arc::get_mut(a).is_none(),
        H266Content::Sps(a) => Arc::get_mut(a).is_none(),
        H266Content::Pps(a) => Arc::get_mut(a).is_none(),
        H266Content::Aps(a) => Arc::get_mut(a).is_none(),
        H266Content::Ph(a) => Arc::get_mut(a).is_none(),
        H266Content::Aud(a) => Arc::get_mut(a).is_none(),
        H266Content::Slice(a) => Arc::get_mut(a).is_none(),
        H266Content::Sei(a) => Arc::get_mut(a).is_none(),
    };
    if needs_clone {
        let new = match content {
            H266Content::Dci(a) => H266Content::Dci(Arc::new((**a).clone())),
            H266Content::Opi(a) => H266Content::Opi(Arc::new((**a).clone())),
            H266Content::Vps(a) => H266Content::Vps(Arc::new((**a).clone())),
            H266Content::Sps(a) => H266Content::Sps(Arc::new((**a).clone())),
            H266Content::Pps(a) => H266Content::Pps(Arc::new((**a).clone())),
            H266Content::Aps(a) => H266Content::Aps(Arc::new((**a).clone())),
            H266Content::Ph(a) => H266Content::Ph(Arc::new((**a).clone())),
            H266Content::Aud(a) => H266Content::Aud(Arc::new((**a).clone())),
            H266Content::Slice(a) => H266Content::Slice(Arc::new((**a).clone())),
            H266Content::Sei(a) => H266Content::Sei(Arc::new((**a).clone())),
        };
        *content = new;
    }
    Ok(())
}

/// `ff_cbs_discard_units` (cbs.c).  `ff_cbs_type_h266` has no
/// `discarded_unit` (C NULL), so nothing is ever discarded.
pub fn ff_cbs_discard_units(
    ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    skip: i32,
    flags: i32,
) {
    let _ = (ctx, skip, flags);
    // C: if (!ctx->codec->discarded_unit) return;
    let _ = &mut frag.units;
}


// ---------------------------------------------------------------------------
// Manual Default impls (arrays larger than 32 elements have no derive).
// Generated by gen_default.py; field order matches the struct definitions.
// ---------------------------------------------------------------------------

impl Default for H266GeneralConstraintsInfo {
    fn default() -> Self {
        Self {
            gci_present_flag: Default::default(),
            gci_intra_only_constraint_flag: Default::default(),
            gci_all_layers_independent_constraint_flag: Default::default(),
            gci_one_au_only_constraint_flag: Default::default(),
            gci_sixteen_minus_max_bitdepth_constraint_idc: Default::default(),
            gci_three_minus_max_chroma_format_constraint_idc: Default::default(),
            gci_no_mixed_nalu_types_in_pic_constraint_flag: Default::default(),
            gci_no_trail_constraint_flag: Default::default(),
            gci_no_stsa_constraint_flag: Default::default(),
            gci_no_rasl_constraint_flag: Default::default(),
            gci_no_radl_constraint_flag: Default::default(),
            gci_no_idr_constraint_flag: Default::default(),
            gci_no_cra_constraint_flag: Default::default(),
            gci_no_gdr_constraint_flag: Default::default(),
            gci_no_aps_constraint_flag: Default::default(),
            gci_no_idr_rpl_constraint_flag: Default::default(),
            gci_one_tile_per_pic_constraint_flag: Default::default(),
            gci_pic_header_in_slice_header_constraint_flag: Default::default(),
            gci_one_slice_per_pic_constraint_flag: Default::default(),
            gci_no_rectangular_slice_constraint_flag: Default::default(),
            gci_one_slice_per_subpic_constraint_flag: Default::default(),
            gci_no_subpic_info_constraint_flag: Default::default(),
            gci_three_minus_max_log2_ctu_size_constraint_idc: Default::default(),
            gci_no_partition_constraints_override_constraint_flag: Default::default(),
            gci_no_mtt_constraint_flag: Default::default(),
            gci_no_qtbtt_dual_tree_intra_constraint_flag: Default::default(),
            gci_no_palette_constraint_flag: Default::default(),
            gci_no_ibc_constraint_flag: Default::default(),
            gci_no_isp_constraint_flag: Default::default(),
            gci_no_mrl_constraint_flag: Default::default(),
            gci_no_mip_constraint_flag: Default::default(),
            gci_no_cclm_constraint_flag: Default::default(),
            gci_no_ref_pic_resampling_constraint_flag: Default::default(),
            gci_no_res_change_in_clvs_constraint_flag: Default::default(),
            gci_no_weighted_prediction_constraint_flag: Default::default(),
            gci_no_ref_wraparound_constraint_flag: Default::default(),
            gci_no_temporal_mvp_constraint_flag: Default::default(),
            gci_no_sbtmvp_constraint_flag: Default::default(),
            gci_no_amvr_constraint_flag: Default::default(),
            gci_no_bdof_constraint_flag: Default::default(),
            gci_no_smvd_constraint_flag: Default::default(),
            gci_no_dmvr_constraint_flag: Default::default(),
            gci_no_mmvd_constraint_flag: Default::default(),
            gci_no_affine_motion_constraint_flag: Default::default(),
            gci_no_prof_constraint_flag: Default::default(),
            gci_no_bcw_constraint_flag: Default::default(),
            gci_no_ciip_constraint_flag: Default::default(),
            gci_no_gpm_constraint_flag: Default::default(),
            gci_no_luma_transform_size_64_constraint_flag: Default::default(),
            gci_no_transform_skip_constraint_flag: Default::default(),
            gci_no_bdpcm_constraint_flag: Default::default(),
            gci_no_mts_constraint_flag: Default::default(),
            gci_no_lfnst_constraint_flag: Default::default(),
            gci_no_joint_cbcr_constraint_flag: Default::default(),
            gci_no_sbt_constraint_flag: Default::default(),
            gci_no_act_constraint_flag: Default::default(),
            gci_no_explicit_scaling_list_constraint_flag: Default::default(),
            gci_no_dep_quant_constraint_flag: Default::default(),
            gci_no_sign_data_hiding_constraint_flag: Default::default(),
            gci_no_cu_qp_delta_constraint_flag: Default::default(),
            gci_no_chroma_qp_offset_constraint_flag: Default::default(),
            gci_no_sao_constraint_flag: Default::default(),
            gci_no_alf_constraint_flag: Default::default(),
            gci_no_ccalf_constraint_flag: Default::default(),
            gci_no_lmcs_constraint_flag: Default::default(),
            gci_no_ladf_constraint_flag: Default::default(),
            gci_no_virtual_boundaries_constraint_flag: Default::default(),
            gci_num_additional_bits: Default::default(),
            gci_reserved_bit: std::array::from_fn(|_| Default::default()),
            gci_all_rap_pictures_constraint_flag: Default::default(),
            gci_no_extended_precision_processing_constraint_flag: Default::default(),
            gci_no_ts_residual_coding_rice_constraint_flag: Default::default(),
            gci_no_rrc_rice_extension_constraint_flag: Default::default(),
            gci_no_persistent_rice_adaptation_constraint_flag: Default::default(),
            gci_no_reverse_last_sig_coeff_constraint_flag: Default::default(),
        }
    }
}

impl Default for H266RawProfileTierLevel {
    fn default() -> Self {
        Self {
            general_profile_idc: Default::default(),
            general_tier_flag: Default::default(),
            general_level_idc: Default::default(),
            ptl_frame_only_constraint_flag: Default::default(),
            ptl_multilayer_enabled_flag: Default::default(),
            general_constraints_info: Default::default(),
            ptl_sublayer_level_present_flag: std::array::from_fn(|_| Default::default()),
            sublayer_level_idc: std::array::from_fn(|_| Default::default()),
            ptl_num_sub_profiles: Default::default(),
            general_sub_profile_idc: std::array::from_fn(|_| Default::default()),
            ptl_reserved_zero_bit: Default::default(),
        }
    }
}

impl Default for H266RawVPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            vps_video_parameter_set_id: Default::default(),
            vps_max_layers_minus1: Default::default(),
            vps_max_sublayers_minus1: Default::default(),
            vps_default_ptl_dpb_hrd_max_tid_flag: Default::default(),
            vps_all_independent_layers_flag: Default::default(),
            vps_layer_id: std::array::from_fn(|_| Default::default()),
            vps_independent_layer_flag: std::array::from_fn(|_| Default::default()),
            vps_max_tid_ref_present_flag: std::array::from_fn(|_| Default::default()),
            vps_direct_ref_layer_flag: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            vps_max_tid_il_ref_pics_plus1: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            vps_each_layer_is_an_ols_flag: Default::default(),
            vps_ols_mode_idc: Default::default(),
            vps_num_output_layer_sets_minus2: Default::default(),
            vps_ols_output_layer_flag: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            vps_num_ptls_minus1: Default::default(),
            vps_pt_present_flag: std::array::from_fn(|_| Default::default()),
            vps_ptl_max_tid: std::array::from_fn(|_| Default::default()),
            vps_profile_tier_level: Default::default(),
            vps_ols_ptl_idx: std::array::from_fn(|_| Default::default()),
            vps_num_dpb_params_minus1: Default::default(),
            vps_sublayer_dpb_params_present_flag: Default::default(),
            vps_dpb_max_tid: std::array::from_fn(|_| Default::default()),
            vps_dpb_params: std::array::from_fn(|_| Default::default()),
            vps_ols_dpb_pic_width: std::array::from_fn(|_| Default::default()),
            vps_ols_dpb_pic_height: std::array::from_fn(|_| Default::default()),
            vps_ols_dpb_chroma_format: std::array::from_fn(|_| Default::default()),
            vps_ols_dpb_bitdepth_minus8: std::array::from_fn(|_| Default::default()),
            vps_ols_dpb_params_idx: std::array::from_fn(|_| Default::default()),
            vps_timing_hrd_params_present_flag: Default::default(),
            vps_general_timing_hrd_parameters: Default::default(),
            vps_sublayer_cpb_params_present_flag: Default::default(),
            vps_num_ols_timing_hrd_params_minus1: Default::default(),
            vps_hrd_max_tid: std::array::from_fn(|_| Default::default()),
            vps_ols_timing_hrd_parameters: Default::default(),
            vps_ols_timing_hrd_idx: std::array::from_fn(|_| Default::default()),
            vps_extension_flag: Default::default(),
            extension_data: Default::default(),
        }
    }
}

impl Default for H266RawSPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            sps_seq_parameter_set_id: Default::default(),
            sps_video_parameter_set_id: Default::default(),
            sps_max_sublayers_minus1: Default::default(),
            sps_chroma_format_idc: Default::default(),
            sps_log2_ctu_size_minus5: Default::default(),
            sps_ptl_dpb_hrd_params_present_flag: Default::default(),
            profile_tier_level: Default::default(),
            sps_gdr_enabled_flag: Default::default(),
            sps_ref_pic_resampling_enabled_flag: Default::default(),
            sps_res_change_in_clvs_allowed_flag: Default::default(),
            sps_pic_width_max_in_luma_samples: Default::default(),
            sps_pic_height_max_in_luma_samples: Default::default(),
            sps_conformance_window_flag: Default::default(),
            sps_conf_win_left_offset: Default::default(),
            sps_conf_win_right_offset: Default::default(),
            sps_conf_win_top_offset: Default::default(),
            sps_conf_win_bottom_offset: Default::default(),
            sps_subpic_info_present_flag: Default::default(),
            sps_num_subpics_minus1: Default::default(),
            sps_independent_subpics_flag: Default::default(),
            sps_subpic_same_size_flag: Default::default(),
            sps_subpic_ctu_top_left_x: std::array::from_fn(|_| Default::default()),
            sps_subpic_ctu_top_left_y: std::array::from_fn(|_| Default::default()),
            sps_subpic_width_minus1: std::array::from_fn(|_| Default::default()),
            sps_subpic_height_minus1: std::array::from_fn(|_| Default::default()),
            sps_subpic_treated_as_pic_flag: std::array::from_fn(|_| Default::default()),
            sps_loop_filter_across_subpic_enabled_flag: std::array::from_fn(|_| Default::default()),
            sps_subpic_id_len_minus1: Default::default(),
            sps_subpic_id_mapping_explicitly_signalled_flag: Default::default(),
            sps_subpic_id_mapping_present_flag: Default::default(),
            sps_subpic_id: std::array::from_fn(|_| Default::default()),
            sps_bitdepth_minus8: Default::default(),
            sps_entropy_coding_sync_enabled_flag: Default::default(),
            sps_entry_point_offsets_present_flag: Default::default(),
            sps_log2_max_pic_order_cnt_lsb_minus4: Default::default(),
            sps_poc_msb_cycle_flag: Default::default(),
            sps_poc_msb_cycle_len_minus1: Default::default(),
            sps_num_extra_ph_bytes: Default::default(),
            sps_extra_ph_bit_present_flag: std::array::from_fn(|_| Default::default()),
            sps_num_extra_sh_bytes: Default::default(),
            sps_extra_sh_bit_present_flag: std::array::from_fn(|_| Default::default()),
            sps_sublayer_dpb_params_flag: Default::default(),
            sps_dpb_params: Default::default(),
            sps_log2_min_luma_coding_block_size_minus2: Default::default(),
            sps_partition_constraints_override_enabled_flag: Default::default(),
            sps_log2_diff_min_qt_min_cb_intra_slice_luma: Default::default(),
            sps_max_mtt_hierarchy_depth_intra_slice_luma: Default::default(),
            sps_log2_diff_max_bt_min_qt_intra_slice_luma: Default::default(),
            sps_log2_diff_max_tt_min_qt_intra_slice_luma: Default::default(),
            sps_qtbtt_dual_tree_intra_flag: Default::default(),
            sps_log2_diff_min_qt_min_cb_intra_slice_chroma: Default::default(),
            sps_max_mtt_hierarchy_depth_intra_slice_chroma: Default::default(),
            sps_log2_diff_max_bt_min_qt_intra_slice_chroma: Default::default(),
            sps_log2_diff_max_tt_min_qt_intra_slice_chroma: Default::default(),
            sps_log2_diff_min_qt_min_cb_inter_slice: Default::default(),
            sps_max_mtt_hierarchy_depth_inter_slice: Default::default(),
            sps_log2_diff_max_bt_min_qt_inter_slice: Default::default(),
            sps_log2_diff_max_tt_min_qt_inter_slice: Default::default(),
            sps_max_luma_transform_size_64_flag: Default::default(),
            sps_transform_skip_enabled_flag: Default::default(),
            sps_log2_transform_skip_max_size_minus2: Default::default(),
            sps_bdpcm_enabled_flag: Default::default(),
            sps_mts_enabled_flag: Default::default(),
            sps_explicit_mts_intra_enabled_flag: Default::default(),
            sps_explicit_mts_inter_enabled_flag: Default::default(),
            sps_lfnst_enabled_flag: Default::default(),
            sps_joint_cbcr_enabled_flag: Default::default(),
            sps_same_qp_table_for_chroma_flag: Default::default(),
            sps_qp_table_start_minus26: std::array::from_fn(|_| Default::default()),
            sps_num_points_in_qp_table_minus1: std::array::from_fn(|_| Default::default()),
            sps_delta_qp_in_val_minus1: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            sps_delta_qp_diff_val: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            sps_sao_enabled_flag: Default::default(),
            sps_alf_enabled_flag: Default::default(),
            sps_ccalf_enabled_flag: Default::default(),
            sps_lmcs_enabled_flag: Default::default(),
            sps_weighted_pred_flag: Default::default(),
            sps_weighted_bipred_flag: Default::default(),
            sps_long_term_ref_pics_flag: Default::default(),
            sps_inter_layer_prediction_enabled_flag: Default::default(),
            sps_idr_rpl_present_flag: Default::default(),
            sps_rpl1_same_as_rpl0_flag: Default::default(),
            sps_num_ref_pic_lists: std::array::from_fn(|_| Default::default()),
            sps_ref_pic_list_struct: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            sps_ref_wraparound_enabled_flag: Default::default(),
            sps_temporal_mvp_enabled_flag: Default::default(),
            sps_sbtmvp_enabled_flag: Default::default(),
            sps_amvr_enabled_flag: Default::default(),
            sps_bdof_enabled_flag: Default::default(),
            sps_bdof_control_present_in_ph_flag: Default::default(),
            sps_smvd_enabled_flag: Default::default(),
            sps_dmvr_enabled_flag: Default::default(),
            sps_dmvr_control_present_in_ph_flag: Default::default(),
            sps_mmvd_enabled_flag: Default::default(),
            sps_mmvd_fullpel_only_enabled_flag: Default::default(),
            sps_six_minus_max_num_merge_cand: Default::default(),
            sps_sbt_enabled_flag: Default::default(),
            sps_affine_enabled_flag: Default::default(),
            sps_five_minus_max_num_subblock_merge_cand: Default::default(),
            sps_6param_affine_enabled_flag: Default::default(),
            sps_affine_amvr_enabled_flag: Default::default(),
            sps_affine_prof_enabled_flag: Default::default(),
            sps_prof_control_present_in_ph_flag: Default::default(),
            sps_bcw_enabled_flag: Default::default(),
            sps_ciip_enabled_flag: Default::default(),
            sps_gpm_enabled_flag: Default::default(),
            sps_max_num_merge_cand_minus_max_num_gpm_cand: Default::default(),
            sps_log2_parallel_merge_level_minus2: Default::default(),
            sps_isp_enabled_flag: Default::default(),
            sps_mrl_enabled_flag: Default::default(),
            sps_mip_enabled_flag: Default::default(),
            sps_cclm_enabled_flag: Default::default(),
            sps_chroma_horizontal_collocated_flag: Default::default(),
            sps_chroma_vertical_collocated_flag: Default::default(),
            sps_palette_enabled_flag: Default::default(),
            sps_act_enabled_flag: Default::default(),
            sps_min_qp_prime_ts: Default::default(),
            sps_ibc_enabled_flag: Default::default(),
            sps_six_minus_max_num_ibc_merge_cand: Default::default(),
            sps_ladf_enabled_flag: Default::default(),
            sps_num_ladf_intervals_minus2: Default::default(),
            sps_ladf_lowest_interval_qp_offset: Default::default(),
            sps_ladf_qp_offset: std::array::from_fn(|_| Default::default()),
            sps_ladf_delta_threshold_minus1: std::array::from_fn(|_| Default::default()),
            sps_explicit_scaling_list_enabled_flag: Default::default(),
            sps_scaling_matrix_for_lfnst_disabled_flag: Default::default(),
            sps_scaling_matrix_for_alternative_colour_space_disabled_flag: Default::default(),
            sps_scaling_matrix_designated_colour_space_flag: Default::default(),
            sps_dep_quant_enabled_flag: Default::default(),
            sps_sign_data_hiding_enabled_flag: Default::default(),
            sps_virtual_boundaries_enabled_flag: Default::default(),
            sps_virtual_boundaries_present_flag: Default::default(),
            sps_num_ver_virtual_boundaries: Default::default(),
            sps_virtual_boundary_pos_x_minus1: std::array::from_fn(|_| Default::default()),
            sps_num_hor_virtual_boundaries: Default::default(),
            sps_virtual_boundary_pos_y_minus1: std::array::from_fn(|_| Default::default()),
            sps_timing_hrd_params_present_flag: Default::default(),
            sps_sublayer_cpb_params_present_flag: Default::default(),
            sps_general_timing_hrd_parameters: Default::default(),
            sps_ols_timing_hrd_parameters: Default::default(),
            sps_field_seq_flag: Default::default(),
            sps_vui_parameters_present_flag: Default::default(),
            sps_vui_payload_size_minus1: Default::default(),
            vui: Default::default(),
            sps_extension_flag: Default::default(),
            sps_range_extension_flag: Default::default(),
            sps_extension_7bits: Default::default(),
            sps_extended_precision_flag: Default::default(),
            sps_ts_residual_coding_rice_present_in_sh_flag: Default::default(),
            sps_rrc_rice_extension_flag: Default::default(),
            sps_persistent_rice_adaptation_enabled_flag: Default::default(),
            sps_reverse_last_sig_coeff_enabled_flag: Default::default(),
            extension_data: Default::default(),
        }
    }
}

impl Default for H266RawPPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            pps_pic_parameter_set_id: Default::default(),
            pps_seq_parameter_set_id: Default::default(),
            pps_mixed_nalu_types_in_pic_flag: Default::default(),
            pps_pic_width_in_luma_samples: Default::default(),
            pps_pic_height_in_luma_samples: Default::default(),
            pps_conformance_window_flag: Default::default(),
            pps_conf_win_left_offset: Default::default(),
            pps_conf_win_right_offset: Default::default(),
            pps_conf_win_top_offset: Default::default(),
            pps_conf_win_bottom_offset: Default::default(),
            pps_scaling_window_explicit_signalling_flag: Default::default(),
            pps_scaling_win_left_offset: Default::default(),
            pps_scaling_win_right_offset: Default::default(),
            pps_scaling_win_top_offset: Default::default(),
            pps_scaling_win_bottom_offset: Default::default(),
            pps_output_flag_present_flag: Default::default(),
            pps_no_pic_partition_flag: Default::default(),
            pps_subpic_id_mapping_present_flag: Default::default(),
            pps_num_subpics_minus1: Default::default(),
            pps_subpic_id_len_minus1: Default::default(),
            pps_subpic_id: std::array::from_fn(|_| Default::default()),
            pps_log2_ctu_size_minus5: Default::default(),
            pps_num_exp_tile_columns_minus1: Default::default(),
            pps_num_exp_tile_rows_minus1: Default::default(),
            pps_tile_column_width_minus1: std::array::from_fn(|_| Default::default()),
            pps_tile_row_height_minus1: std::array::from_fn(|_| Default::default()),
            pps_loop_filter_across_tiles_enabled_flag: Default::default(),
            pps_rect_slice_flag: Default::default(),
            pps_single_slice_per_subpic_flag: Default::default(),
            pps_num_slices_in_pic_minus1: Default::default(),
            pps_tile_idx_delta_present_flag: Default::default(),
            pps_slice_width_in_tiles_minus1: std::array::from_fn(|_| Default::default()),
            pps_slice_height_in_tiles_minus1: std::array::from_fn(|_| Default::default()),
            pps_num_exp_slices_in_tile: std::array::from_fn(|_| Default::default()),
            pps_exp_slice_height_in_ctus_minus1: std::array::from_fn(|_| Default::default()),
            pps_tile_idx_delta_val: std::array::from_fn(|_| Default::default()),
            pps_loop_filter_across_slices_enabled_flag: Default::default(),
            pps_cabac_init_present_flag: Default::default(),
            pps_num_ref_idx_default_active_minus1: std::array::from_fn(|_| Default::default()),
            pps_rpl1_idx_present_flag: Default::default(),
            pps_weighted_pred_flag: Default::default(),
            pps_weighted_bipred_flag: Default::default(),
            pps_ref_wraparound_enabled_flag: Default::default(),
            pps_pic_width_minus_wraparound_offset: Default::default(),
            pps_init_qp_minus26: Default::default(),
            pps_cu_qp_delta_enabled_flag: Default::default(),
            pps_chroma_tool_offsets_present_flag: Default::default(),
            pps_cb_qp_offset: Default::default(),
            pps_cr_qp_offset: Default::default(),
            pps_joint_cbcr_qp_offset_present_flag: Default::default(),
            pps_joint_cbcr_qp_offset_value: Default::default(),
            pps_slice_chroma_qp_offsets_present_flag: Default::default(),
            pps_cu_chroma_qp_offset_list_enabled_flag: Default::default(),
            pps_chroma_qp_offset_list_len_minus1: Default::default(),
            pps_cb_qp_offset_list: std::array::from_fn(|_| Default::default()),
            pps_cr_qp_offset_list: std::array::from_fn(|_| Default::default()),
            pps_joint_cbcr_qp_offset_list: std::array::from_fn(|_| Default::default()),
            pps_deblocking_filter_control_present_flag: Default::default(),
            pps_deblocking_filter_override_enabled_flag: Default::default(),
            pps_deblocking_filter_disabled_flag: Default::default(),
            pps_dbf_info_in_ph_flag: Default::default(),
            pps_luma_beta_offset_div2: Default::default(),
            pps_luma_tc_offset_div2: Default::default(),
            pps_cb_beta_offset_div2: Default::default(),
            pps_cb_tc_offset_div2: Default::default(),
            pps_cr_beta_offset_div2: Default::default(),
            pps_cr_tc_offset_div2: Default::default(),
            pps_rpl_info_in_ph_flag: Default::default(),
            pps_sao_info_in_ph_flag: Default::default(),
            pps_alf_info_in_ph_flag: Default::default(),
            pps_wp_info_in_ph_flag: Default::default(),
            pps_qp_delta_info_in_ph_flag: Default::default(),
            pps_picture_header_extension_present_flag: Default::default(),
            pps_slice_header_extension_present_flag: Default::default(),
            pps_extension_flag: Default::default(),
            extension_data: Default::default(),
            num_tile_columns: Default::default(),
            num_tile_rows: Default::default(),
            num_tiles_in_pic: Default::default(),
            slice_height_in_ctus: std::array::from_fn(|_| Default::default()),
            num_slices_in_subpic: std::array::from_fn(|_| Default::default()),
            sub_pic_id_val: std::array::from_fn(|_| Default::default()),
            col_width_val: std::array::from_fn(|_| Default::default()),
            row_height_val: std::array::from_fn(|_| Default::default()),
            slice_top_left_tile_idx: std::array::from_fn(|_| Default::default()),
            num_slices_in_tile: std::array::from_fn(|_| Default::default()),
        }
    }
}

impl Default for H266RawAPS {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            aps_params_type: Default::default(),
            aps_adaptation_parameter_set_id: Default::default(),
            aps_chroma_present_flag: Default::default(),
            alf_luma_filter_signal_flag: Default::default(),
            alf_chroma_filter_signal_flag: Default::default(),
            alf_cc_cb_filter_signal_flag: Default::default(),
            alf_cc_cr_filter_signal_flag: Default::default(),
            alf_luma_clip_flag: Default::default(),
            alf_luma_num_filters_signalled_minus1: Default::default(),
            alf_luma_coeff_delta_idx: std::array::from_fn(|_| Default::default()),
            alf_luma_coeff_abs: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_luma_coeff_sign: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_luma_clip_idx: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_chroma_clip_flag: Default::default(),
            alf_chroma_num_alt_filters_minus1: Default::default(),
            alf_chroma_coeff_abs: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_chroma_coeff_sign: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_chroma_clip_idx: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_cc_cb_filters_signalled_minus1: Default::default(),
            alf_cc_cb_mapped_coeff_abs: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_cc_cb_coeff_sign: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_cc_cr_filters_signalled_minus1: Default::default(),
            alf_cc_cr_mapped_coeff_abs: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            alf_cc_cr_coeff_sign: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            scaling_list_copy_mode_flag: std::array::from_fn(|_| Default::default()),
            scaling_list_pred_mode_flag: std::array::from_fn(|_| Default::default()),
            scaling_list_pred_id_delta: std::array::from_fn(|_| Default::default()),
            scaling_list_dc_coef: std::array::from_fn(|_| Default::default()),
            scaling_list_delta_coef: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            lmcs_min_bin_idx: Default::default(),
            lmcs_delta_max_bin_idx: Default::default(),
            lmcs_delta_cw_prec_minus1: Default::default(),
            lmcs_delta_abs_cw: std::array::from_fn(|_| Default::default()),
            lmcs_delta_sign_cw_flag: std::array::from_fn(|_| Default::default()),
            lmcs_delta_abs_crs: Default::default(),
            lmcs_delta_sign_crs_flag: Default::default(),
            aps_extension_flag: Default::default(),
            extension_data: Default::default(),
        }
    }
}

impl Default for H266RawPictureHeader {
    fn default() -> Self {
        Self {
            ph_gdr_or_irap_pic_flag: Default::default(),
            ph_non_ref_pic_flag: Default::default(),
            ph_gdr_pic_flag: Default::default(),
            ph_inter_slice_allowed_flag: Default::default(),
            ph_intra_slice_allowed_flag: Default::default(),
            ph_pic_parameter_set_id: Default::default(),
            ph_pic_order_cnt_lsb: Default::default(),
            ph_recovery_poc_cnt: Default::default(),
            ph_extra_bit: std::array::from_fn(|_| Default::default()),
            ph_poc_msb_cycle_present_flag: Default::default(),
            ph_poc_msb_cycle_val: Default::default(),
            ph_alf_enabled_flag: Default::default(),
            ph_num_alf_aps_ids_luma: Default::default(),
            ph_alf_aps_id_luma: std::array::from_fn(|_| Default::default()),
            ph_alf_cb_enabled_flag: Default::default(),
            ph_alf_cr_enabled_flag: Default::default(),
            ph_alf_aps_id_chroma: Default::default(),
            ph_alf_cc_cb_enabled_flag: Default::default(),
            ph_alf_cc_cb_aps_id: Default::default(),
            ph_alf_cc_cr_enabled_flag: Default::default(),
            ph_alf_cc_cr_aps_id: Default::default(),
            ph_lmcs_enabled_flag: Default::default(),
            ph_lmcs_aps_id: Default::default(),
            ph_chroma_residual_scale_flag: Default::default(),
            ph_explicit_scaling_list_enabled_flag: Default::default(),
            ph_scaling_list_aps_id: Default::default(),
            ph_virtual_boundaries_present_flag: Default::default(),
            ph_num_ver_virtual_boundaries: Default::default(),
            ph_virtual_boundary_pos_x_minus1: std::array::from_fn(|_| Default::default()),
            ph_num_hor_virtual_boundaries: Default::default(),
            ph_virtual_boundary_pos_y_minus1: std::array::from_fn(|_| Default::default()),
            ph_pic_output_flag: Default::default(),
            ph_ref_pic_lists: Default::default(),
            ph_partition_constraints_override_flag: Default::default(),
            ph_log2_diff_min_qt_min_cb_intra_slice_luma: Default::default(),
            ph_max_mtt_hierarchy_depth_intra_slice_luma: Default::default(),
            ph_log2_diff_max_bt_min_qt_intra_slice_luma: Default::default(),
            ph_log2_diff_max_tt_min_qt_intra_slice_luma: Default::default(),
            ph_log2_diff_min_qt_min_cb_intra_slice_chroma: Default::default(),
            ph_max_mtt_hierarchy_depth_intra_slice_chroma: Default::default(),
            ph_log2_diff_max_bt_min_qt_intra_slice_chroma: Default::default(),
            ph_log2_diff_max_tt_min_qt_intra_slice_chroma: Default::default(),
            ph_cu_qp_delta_subdiv_intra_slice: Default::default(),
            ph_cu_chroma_qp_offset_subdiv_intra_slice: Default::default(),
            ph_log2_diff_min_qt_min_cb_inter_slice: Default::default(),
            ph_max_mtt_hierarchy_depth_inter_slice: Default::default(),
            ph_log2_diff_max_bt_min_qt_inter_slice: Default::default(),
            ph_log2_diff_max_tt_min_qt_inter_slice: Default::default(),
            ph_cu_qp_delta_subdiv_inter_slice: Default::default(),
            ph_cu_chroma_qp_offset_subdiv_inter_slice: Default::default(),
            ph_temporal_mvp_enabled_flag: Default::default(),
            ph_collocated_from_l0_flag: Default::default(),
            ph_collocated_ref_idx: Default::default(),
            ph_mmvd_fullpel_only_flag: Default::default(),
            ph_mvd_l1_zero_flag: Default::default(),
            ph_bdof_disabled_flag: Default::default(),
            ph_dmvr_disabled_flag: Default::default(),
            ph_prof_disabled_flag: Default::default(),
            ph_pred_weight_table: Default::default(),
            ph_qp_delta: Default::default(),
            ph_joint_cbcr_sign_flag: Default::default(),
            ph_sao_luma_enabled_flag: Default::default(),
            ph_sao_chroma_enabled_flag: Default::default(),
            ph_deblocking_params_present_flag: Default::default(),
            ph_deblocking_filter_disabled_flag: Default::default(),
            ph_luma_beta_offset_div2: Default::default(),
            ph_luma_tc_offset_div2: Default::default(),
            ph_cb_beta_offset_div2: Default::default(),
            ph_cb_tc_offset_div2: Default::default(),
            ph_cr_beta_offset_div2: Default::default(),
            ph_cr_tc_offset_div2: Default::default(),
            ph_extension_length: Default::default(),
            ph_extension_data_byte: std::array::from_fn(|_| Default::default()),
        }
    }
}

impl Default for H266RawSliceHeader {
    fn default() -> Self {
        Self {
            nal_unit_header: Default::default(),
            sh_picture_header_in_slice_header_flag: Default::default(),
            sh_picture_header: Default::default(),
            sh_subpic_id: Default::default(),
            sh_slice_address: Default::default(),
            sh_extra_bit: std::array::from_fn(|_| Default::default()),
            sh_num_tiles_in_slice_minus1: Default::default(),
            sh_slice_type: Default::default(),
            sh_no_output_of_prior_pics_flag: Default::default(),
            sh_alf_enabled_flag: Default::default(),
            sh_num_alf_aps_ids_luma: Default::default(),
            sh_alf_aps_id_luma: std::array::from_fn(|_| Default::default()),
            sh_alf_cb_enabled_flag: Default::default(),
            sh_alf_cr_enabled_flag: Default::default(),
            sh_alf_aps_id_chroma: Default::default(),
            sh_alf_cc_cb_enabled_flag: Default::default(),
            sh_alf_cc_cb_aps_id: Default::default(),
            sh_alf_cc_cr_enabled_flag: Default::default(),
            sh_alf_cc_cr_aps_id: Default::default(),
            sh_lmcs_used_flag: Default::default(),
            sh_explicit_scaling_list_used_flag: Default::default(),
            sh_ref_pic_lists: Default::default(),
            sh_num_ref_idx_active_override_flag: Default::default(),
            sh_num_ref_idx_active_minus1: std::array::from_fn(|_| Default::default()),
            sh_cabac_init_flag: Default::default(),
            sh_collocated_from_l0_flag: Default::default(),
            sh_collocated_ref_idx: Default::default(),
            sh_pred_weight_table: Default::default(),
            sh_qp_delta: Default::default(),
            sh_cb_qp_offset: Default::default(),
            sh_cr_qp_offset: Default::default(),
            sh_joint_cbcr_qp_offset: Default::default(),
            sh_cu_chroma_qp_offset_enabled_flag: Default::default(),
            sh_sao_luma_used_flag: Default::default(),
            sh_sao_chroma_used_flag: Default::default(),
            sh_deblocking_params_present_flag: Default::default(),
            sh_deblocking_filter_disabled_flag: Default::default(),
            sh_luma_beta_offset_div2: Default::default(),
            sh_luma_tc_offset_div2: Default::default(),
            sh_cb_beta_offset_div2: Default::default(),
            sh_cb_tc_offset_div2: Default::default(),
            sh_cr_beta_offset_div2: Default::default(),
            sh_cr_tc_offset_div2: Default::default(),
            sh_dep_quant_used_flag: Default::default(),
            sh_sign_data_hiding_used_flag: Default::default(),
            sh_ts_residual_coding_disabled_flag: Default::default(),
            sh_ts_residual_coding_rice_idx_minus1: Default::default(),
            sh_reverse_last_sig_coeff_flag: Default::default(),
            sh_slice_header_extension_length: Default::default(),
            sh_slice_header_extension_data_byte: std::array::from_fn(|_| Default::default()),
            sh_entry_offset_len_minus1: Default::default(),
            sh_entry_point_offset_minus1: std::array::from_fn(|_| Default::default()),
            curr_subpic_idx: Default::default(),
            num_entry_points: Default::default(),
            num_ref_idx_active: std::array::from_fn(|_| Default::default()),
        }
    }
}

impl Default for SEIRawFilmGrainCharacteristics {
    fn default() -> Self {
        Self {
            fg_characteristics_cancel_flag: Default::default(),
            fg_model_id: Default::default(),
            fg_separate_colour_description_present_flag: Default::default(),
            fg_bit_depth_luma_minus8: Default::default(),
            fg_bit_depth_chroma_minus8: Default::default(),
            fg_full_range_flag: Default::default(),
            fg_colour_primaries: Default::default(),
            fg_transfer_characteristics: Default::default(),
            fg_matrix_coeffs: Default::default(),
            fg_blending_mode_id: Default::default(),
            fg_log2_scale_factor: Default::default(),
            fg_comp_model_present_flag: std::array::from_fn(|_| Default::default()),
            fg_num_intensity_intervals_minus1: std::array::from_fn(|_| Default::default()),
            fg_num_model_values_minus1: std::array::from_fn(|_| Default::default()),
            fg_intensity_interval_lower_bound: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            fg_intensity_interval_upper_bound: std::array::from_fn(|_| std::array::from_fn(|_| Default::default())),
            fg_comp_model_value: std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| Default::default()))),
            fg_characteristics_persistence_flag: Default::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// cbs_h266.rs — unit tests.
//
// The bit-exact / external-oracle coverage lives in
// `tests/oracle_video_cbs_h266.rs`.  These are self-contained unit tests for
// the public helpers and the module vtable, run via
// `cargo test -p rustmpeg-codecs-video --lib cbs_h266`.  They need no
// fixtures: the golomb / unit-manipulation paths are exercised directly and
// a single known-good OPI NAL exercises split -> read -> write -> assemble.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn init() -> CodedBitstreamContext {
        ff_cbs_init(AV_CODEC_ID_VVC).unwrap()
    }

    #[test]
    fn init_codec_id() {
        assert!(ff_cbs_init(AV_CODEC_ID_VVC).is_ok());
        assert_eq!(ff_cbs_init(AV_CODEC_ID_HEVC).unwrap_err(), AVERROR_EINVAL);
        assert_eq!(ff_cbs_init(AV_CODEC_ID_H264).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn ue_golomb_roundtrip() {
        let ctx = init();
        let vals: [u32; 8] = [0, 1, 2, 3, 10, 100, 1000, 65535];
        let mut pbc = PutBitContext::with_capacity(256);
        for &v in &vals {
            ff_cbs_write_ue_golomb(&ctx, &mut pbc, "ue", v, 0, u32::MAX as i64).unwrap();
        }
        pbc.flush_put_bits();
        let bytes = pbc.output().to_vec();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        for &v in &vals {
            assert_eq!(
                ff_cbs_read_ue_golomb(&ctx, &mut gbc, "ue", 0, u32::MAX as i64).unwrap(),
                v
            );
        }
    }

    #[test]
    fn se_golomb_roundtrip() {
        let ctx = init();
        let vals: [i32; 9] = [0, 1, -1, 2, -2, 100, -100, 1000, -1000];
        let mut pbc = PutBitContext::with_capacity(256);
        for &v in &vals {
            ff_cbs_write_se_golomb(&ctx, &mut pbc, "se", v, i32::MIN, i32::MAX).unwrap();
        }
        pbc.flush_put_bits();
        let bytes = pbc.output().to_vec();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        for &v in &vals {
            assert_eq!(
                ff_cbs_read_se_golomb(&ctx, &mut gbc, "se", i32::MIN, i32::MAX).unwrap(),
                v
            );
        }
    }

    #[test]
    fn golomb_out_of_range_rejected() {
        let ctx = init();
        // ue(2) = '011' read with max 1 must be rejected.
        let bits = [0b01100000u8];
        let mut gbc = GetBitContext::init_get_bits(&bits);
        assert_eq!(
            ff_cbs_read_ue_golomb(&ctx, &mut gbc, "ue", 0, 1).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // se(5) read with range [-4, 4] must be rejected.
        let mut pbc = PutBitContext::with_capacity(16);
        ff_cbs_write_se_golomb(&ctx, &mut pbc, "se", 5, -10, 10).unwrap();
        pbc.flush_put_bits();
        let bytes = pbc.output().to_vec();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        assert_eq!(
            ff_cbs_read_se_golomb(&ctx, &mut gbc, "se", -4, 4).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn alloc_unit_content_types() {
        let ctx = init();
        fn alloc(ctx: &CodedBitstreamContext, type_: u32) -> Result<H266Content, i32> {
            let mut unit = CodedBitstreamUnit::default();
            unit.r#type = type_;
            ff_cbs_alloc_unit_content(ctx, &mut unit)?;
            Ok(unit.content.unwrap())
        }
        assert!(matches!(alloc(&ctx, VVC_DCI_NUT).unwrap(), H266Content::Dci(_)));
        assert!(matches!(alloc(&ctx, VVC_OPI_NUT).unwrap(), H266Content::Opi(_)));
        assert!(matches!(alloc(&ctx, VVC_VPS_NUT).unwrap(), H266Content::Vps(_)));
        assert!(matches!(alloc(&ctx, VVC_SPS_NUT).unwrap(), H266Content::Sps(_)));
        assert!(matches!(alloc(&ctx, VVC_PPS_NUT).unwrap(), H266Content::Pps(_)));
        assert!(matches!(alloc(&ctx, VVC_PREFIX_APS_NUT).unwrap(), H266Content::Aps(_)));
        assert!(matches!(alloc(&ctx, VVC_SUFFIX_APS_NUT).unwrap(), H266Content::Aps(_)));
        assert!(matches!(alloc(&ctx, VVC_PH_NUT).unwrap(), H266Content::Ph(_)));
        assert!(matches!(alloc(&ctx, VVC_AUD_NUT).unwrap(), H266Content::Aud(_)));
        assert!(matches!(alloc(&ctx, VVC_TRAIL_NUT).unwrap(), H266Content::Slice(_)));
        assert!(matches!(alloc(&ctx, VVC_IDR_W_RADL).unwrap(), H266Content::Slice(_)));
        assert!(matches!(alloc(&ctx, VVC_PREFIX_SEI_NUT).unwrap(), H266Content::Sei(_)));
        assert!(matches!(alloc(&ctx, VVC_SUFFIX_SEI_NUT).unwrap(), H266Content::Sei(_)));
        // VVC_FD_NUT (25) is not in the unit-type table.
        assert_eq!(alloc(&ctx, VVC_FD_NUT).unwrap_err(), AVERROR_ENOSYS);
    }

    #[test]
    fn fragment_unit_manipulation() {
        let _ctx = init();
        let mut frag = CodedBitstreamFragment::default();
        ff_cbs_append_unit_data(&mut frag, VVC_AUD_NUT, vec![0x00, 0xa1, 0x88]).unwrap();
        assert_eq!(frag.units.len(), 1);
        ff_cbs_insert_unit_content(&mut frag, 0, VVC_SPS_NUT, None).unwrap();
        assert_eq!(frag.units.len(), 2);
        assert_eq!(frag.units[0].r#type, VVC_SPS_NUT);
        assert!(frag.units[0].content.is_none());
        ff_cbs_delete_unit(&mut frag, 0);
        assert_eq!(frag.units.len(), 1);
        assert_eq!(frag.units[0].r#type, VVC_AUD_NUT);
    }

    #[test]
    fn make_unit_writable_cow() {
        let ctx = init();
        let mut unit = CodedBitstreamUnit::default();
        unit.r#type = VVC_SPS_NUT;
        ff_cbs_alloc_unit_content(&ctx, &mut unit).unwrap();
        // A second handle on the same content Arc (as the context slot shares
        // with the unit content on the read path).
        let mut unit2 = CodedBitstreamUnit {
            content: unit.content.clone(),
            ..Default::default()
        };
        let both = |a: &H266Content, b: &H266Content| match (a, b) {
            (H266Content::Sps(x), H266Content::Sps(y)) => std::sync::Arc::ptr_eq(x, y),
            _ => false,
        };
        assert!(both(unit.content.as_ref().unwrap(), unit2.content.as_ref().unwrap()));
        ff_cbs_make_unit_writable(&ctx, &mut unit2).unwrap();
        assert!(!both(unit.content.as_ref().unwrap(), unit2.content.as_ref().unwrap()));
    }

    #[test]
    fn type_vtable_sanity() {
        assert_eq!(FF_CBS_TYPE_H266.codec_id, AV_CODEC_ID_VVC);
        assert_eq!(
            FF_CBS_TYPE_H266.priv_data_size,
            std::mem::size_of::<CodedBitstreamH266Context>()
        );
        assert!(FF_CBS_TYPE_H266.discarded_unit.is_none());
    }

    // A minimal, known-good OPI NAL (operating point information): Annex B
    // start code + 2-byte NAL header (nut 12) + one payload byte
    // (ols_info=0, htid_info=0, extension=0, rbsp_trailing).  Exercises the
    // split -> read -> write -> assemble path at unit level.
    const OPI_NAL: &[u8] = &[0x00, 0x00, 0x00, 0x01, 0x00, 0x61, 0x10];

    #[test]
    fn opi_read_write_roundtrip() {
        let mut ctx = init();
        let mut frag = CodedBitstreamFragment::default();
        ff_cbs_read_packet(&mut ctx, &mut frag, OPI_NAL).unwrap();
        assert_eq!(frag.units.len(), 1);
        assert!(matches!(frag.units[0].content.as_ref(), Some(H266Content::Opi(_))));
        let original = frag.units[0].data.clone();
        ff_cbs_write_fragment_data(&mut ctx, &mut frag).unwrap();
        assert_eq!(&frag.data[..frag.data_size], OPI_NAL);
        // Re-read the rewritten stream: identical NAL bytes.
        let mut frag2 = CodedBitstreamFragment::default();
        ff_cbs_read_packet(&mut ctx, &mut frag2, &frag.data[..frag.data_size]).unwrap();
        assert_eq!(frag2.units[0].data, original);
    }
}
