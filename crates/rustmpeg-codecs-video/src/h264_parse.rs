//! H.264 / AVC decoder/parser shared code.
//!
//! Literal port of FFmpeg release/9.1 `libavcodec/h264_parse.c` plus the
//! header constants it exposes (`h264_parse.h`, `h264.h`, `h264pred.h`,
//! `mpegutils.h`, `h2645_parse.h`).
//!
//! # Scope / dependency note
//!
//! `h264_parse.c` calls into three sibling translation units that are separate
//! port targets in this tree (`h264_ps.c`, `h2645_parse.c`, `h2645_vui.c`).
//! Those stubs are empty at the time of this port, so the handful of helpers
//! they provide that `h264_parse.c` needs are implemented here as private
//! items, ported literally from the same release/9.1 sources:
//!
//! * `ff_h2645_packet_split` / `ff_h2645_extract_rbsp` / `get_bit_length` /
//!   `h264_parse_nal_header` (H.264 path only) from `h2645_parse.c`;
//! * `ff_h264_decode_seq_parameter_set` / `ff_h264_decode_picture_parameter_set`
//!   / `decode_vui_parameters` / `decode_hrd_parameters` /
//!   `decode_scaling_list(s)` / `ff_h2645_decode_common_vui_params` from
//!   `h264_ps.c` + `h2645_vui.c`;
//! * `av_image_check_size` from `libavutil/imgutils.c` and the colour-name
//!   validity tables from `libavutil/pixdesc.c`.
//!
//! Documented limits of those private helpers (they do not affect the seven
//! public `h264_parse.c` entry points):
//!
//! * The H.2645 splitter only implements the `AV_CODEC_ID_H264` header parse
//!   (the only codec id `ff_h264_decode_extradata` ever passes); the
//!   HEVC/VVC/LCEVC header parsers of `h2645_parse.c` are not present.
//! * The RBSP scratch buffer is allocated per NAL (`Vec<u8>`) instead of the
//!   C shared `H2645RBSP` pool; the unescaped bytes are identical.
//! * `Pps` omits the dequantisation coefficient buffers and `chroma_qp_table`
//!   (decoder-internal, computed by `h264_ps.c` but never read by
//!   `h264_parse.c` or by the extradata path).  All syntax fields and the
//!   scaling matrices are present.
//! * The SPS/PPS decoders take a small local `H264Avctx` (the `codec_tag`,
//!   `flags2`, `strict_std_compliance`, `debug` fields they read) instead of a
//!   full `AVCodecContext`; the extradata path passes the defaults.
//! * `H264ParamSets::pps` / `::sps` are stored as indices into `pps_list` /
//!   `sps_list` (the C struct holds owning `RefStruct` pointers); the
//!   parameter-set decoders do not touch them, exactly like C.
//!
//! All integer math is bit-exact two's-complement (`wrapping_*` wherever C
//! relies on wrap-around).  No `unsafe`, no external crates.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::collapsible_if,
    clippy::decimal_bitwise_operands,
    clippy::doc_markdown,
    clippy::erasing_op,
    clippy::explicit_iter_loop,
    clippy::field_reassign_with_default,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::large_stack_arrays,
    clippy::manual_range_contains,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::precedence,
    clippy::redundant_else,
    clippy::return_self_not_must_use,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    clippy::unreadable_literal,
    clippy::verbose_bit_mask
)]
#![allow(unused_assignments)]
#![allow(unused_variables)]
// C identifiers (`MB_TYPE_8x8DCT`, `DC_PRED8x8`, ...) are kept verbatim.
#![allow(non_upper_case_globals)]
// This is a 1:1 port of a C translation unit: constants / struct fields that
// are consumed by sibling units (h264_slice.c, h264dec.c) are part of the
// public surface even when h264_parse.c itself does not read them.
#![allow(dead_code)]

use rustmpeg_bitstream::golomb_tables::{
    FF_GOLOMB_VLC_LEN, FF_SE_GOLOMB_VLC_CODE, FF_UE_GOLOMB_VLC_CODE,
};
use rustmpeg_bitstream::{se_from_ue, GetBitContext};
use rustmpeg_codec_core::avcodec::AV_EF_EXPLODE;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_HEVC, AV_CODEC_ID_H264};
use rustmpeg_codec_core::profiles::{
    AV_PROFILE_H264_BASELINE, AV_PROFILE_H264_CONSTRAINED, AV_PROFILE_H264_HIGH_10,
    AV_PROFILE_H264_HIGH_422, AV_PROFILE_H264_HIGH_444_PREDICTIVE, AV_PROFILE_H264_INTRA,
};
use rustmpeg_util::csp::{
    AVCOL_PRI_RESERVED, AVCOL_PRI_RESERVED0, AVCOL_SPC_RESERVED, AVCOL_SPC_UNSPECIFIED,
    AVCOL_TRC_RESERVED, AVCOL_TRC_RESERVED0,
};
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::log::{
    av_log, av_log_once, avpriv_request_sample, avpriv_report_missing_feature, AV_LOG_DEBUG,
    AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING,
};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::rational::AVRational;

// ===========================================================================
// Constants — h264_parse.h / h264.h / h264pred.h / mpegutils.h / h2645_parse.h
// ===========================================================================

/// `PICT_TOP_FIELD` (mpegutils.h).
pub const PICT_TOP_FIELD: i32 = 1;
/// `PICT_BOTTOM_FIELD` (mpegutils.h).
pub const PICT_BOTTOM_FIELD: i32 = 2;
/// `PICT_FRAME` (mpegutils.h).
pub const PICT_FRAME: i32 = 3;

/// `MB_TYPE_REF0` = `MB_TYPE_CODEC_SPECIFIC` (h264_parse.h / mpegutils.h).
pub const MB_TYPE_REF0: u32 = 1 << 9;
/// `MB_TYPE_8x8DCT` (h264_parse.h).
pub const MB_TYPE_8x8DCT: u32 = 0x0100_0000;

/// `H264_NAL_SPS` (h264.h).
pub const H264_NAL_SPS: i32 = 7;
/// `H264_NAL_PPS` (h264.h).
pub const H264_NAL_PPS: i32 = 8;

/// `H2645_FLAG_IS_NALFF` (h2645_parse.h).
pub const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
/// `H2645_FLAG_SMALL_PADDING` (h2645_parse.h).
pub const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;

/// `MAX_SPS_COUNT` (h264_ps.h).
pub const MAX_SPS_COUNT: usize = 32;
/// `MAX_PPS_COUNT` (h264_ps.h).
pub const MAX_PPS_COUNT: usize = 256;
/// `H264_MAX_DPB_FRAMES` (h264.h).
pub const H264_MAX_DPB_FRAMES: i32 = 16;
/// `QP_MAX_NUM` (h264.h): `51 + 6*6`.
pub const QP_MAX_NUM: usize = 51 + 6 * 6;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `MAX_MBPAIR_SIZE` (h2645_parse.h).
const MAX_MBPAIR_SIZE: i64 = 256 * 1024;
/// `INT16_MAX`.
const INT16_MAX: i32 = i16::MAX as i32;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = averror(34);

/// `FF_COMPLIANCE_STRICT` (libavutil/avutil.h? libavcodec/avcodec.h).
const FF_COMPLIANCE_STRICT: i32 = -1;
/// `AV_CODEC_FLAG2_IGNORE_CROP` (avcodec.h).
const AV_CODEC_FLAG2_IGNORE_CROP: i32 = 1 << 21;
/// `FF_DEBUG_PICT_INFO` (avcodec.h).
const FF_DEBUG_PICT_INFO: i32 = 1;

/// `MIN_LOG2_MAX_FRAME_NUM` (h264_ps.c).
const MIN_LOG2_MAX_FRAME_NUM: i32 = 4;
/// `MAX_LOG2_MAX_FRAME_NUM` (h264_ps.h).
const MAX_LOG2_MAX_FRAME_NUM: i32 = 12 + 4;

/// `EXTENDED_SAR` (h2645_vui.c).
const EXTENDED_SAR: i32 = 255;

/// `AVCHROMA_LOC_UNSPECIFIED` (libavutil/pixfmt.h).
const AVCHROMA_LOC_UNSPECIFIED: i32 = 0;
/// `AVCHROMA_LOC_LEFT` (libavutil/pixfmt.h).
const AVCHROMA_LOC_LEFT: i32 = 1;

// AV_PICTURE_TYPE_* (libavutil/avutil.h)
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;
const AV_PICTURE_TYPE_SP: i32 = 7;
const AV_PICTURE_TYPE_SI: i32 = 6;

// Prediction types (h264pred.h)
const VERT_PRED: i32 = 0;
const HOR_PRED: i32 = 1;
const DC_PRED: i32 = 2;
const DIAG_DOWN_LEFT_PRED: i32 = 3;
const DIAG_DOWN_RIGHT_PRED: i32 = 4;
const VERT_RIGHT_PRED: i32 = 5;
const HOR_DOWN_PRED: i32 = 6;
const VERT_LEFT_PRED: i32 = 7;
const HOR_UP_PRED: i32 = 8;
const LEFT_DC_PRED: i32 = 9;
const TOP_DC_PRED: i32 = 10;
const DC_128_PRED: i32 = 11;
const DC_PRED8x8: i32 = 0;
const HOR_PRED8x8: i32 = 1;
const VERT_PRED8x8: i32 = 2;
const PLANE_PRED8x8: i32 = 3;
const LEFT_DC_PRED8x8: i32 = 4;
const TOP_DC_PRED8x8: i32 = 5;
const DC_128_PRED8x8: i32 = 6;
const ALZHEIMER_DC_L0T_PRED8x8: i32 = 7;

// Silence unused-constant warnings for the full h264pred.h set.
#[allow(dead_code)]
const _PRED_CONSTS: [i32; 20] = [
    VERT_PRED, HOR_PRED, DC_PRED, DIAG_DOWN_LEFT_PRED, DIAG_DOWN_RIGHT_PRED, VERT_RIGHT_PRED,
    HOR_DOWN_PRED, VERT_LEFT_PRED, HOR_UP_PRED, LEFT_DC_PRED, TOP_DC_PRED, DC_128_PRED,
    DC_PRED8x8, HOR_PRED8x8, VERT_PRED8x8, PLANE_PRED8x8, LEFT_DC_PRED8x8, TOP_DC_PRED8x8,
    DC_128_PRED8x8, ALZHEIMER_DC_L0T_PRED8x8,
];

/// `scan8[16 * 3 + 3]` (h264_parse.h).  This table must be here because
/// `scan8[constant]` must be known at compile time.
pub const SCAN8: [u8; 16 * 3 + 3] = [
    4 + 1 * 8, 5 + 1 * 8, 4 + 2 * 8, 5 + 2 * 8,
    6 + 1 * 8, 7 + 1 * 8, 6 + 2 * 8, 7 + 2 * 8,
    4 + 3 * 8, 5 + 3 * 8, 4 + 4 * 8, 5 + 4 * 8,
    6 + 3 * 8, 7 + 3 * 8, 6 + 4 * 8, 7 + 4 * 8,
    4 + 6 * 8, 5 + 6 * 8, 4 + 7 * 8, 5 + 7 * 8,
    6 + 6 * 8, 7 + 6 * 8, 6 + 7 * 8, 7 + 7 * 8,
    4 + 8 * 8, 5 + 8 * 8, 4 + 9 * 8, 5 + 9 * 8,
    6 + 8 * 8, 7 + 8 * 8, 6 + 9 * 8, 7 + 9 * 8,
    4 + 11 * 8, 5 + 11 * 8, 4 + 12 * 8, 5 + 12 * 8,
    6 + 11 * 8, 7 + 11 * 8, 6 + 12 * 8, 7 + 12 * 8,
    4 + 13 * 8, 5 + 13 * 8, 4 + 14 * 8, 5 + 14 * 8,
    6 + 13 * 8, 7 + 13 * 8, 6 + 14 * 8, 7 + 14 * 8,
    0 + 0 * 8, 0 + 5 * 8, 0 + 10 * 8,
];

// ===========================================================================
// Public types — h264_parse.h / h264_ps.h / h2645_vui.h / h2645_parse.h
// ===========================================================================

/// `H264PredWeightTable` (h264_parse.h).
#[derive(Debug, Clone)]
pub struct H264PredWeightTable {
    pub use_weight: i32,
    pub use_weight_chroma: i32,
    pub luma_log2_weight_denom: i32,
    pub chroma_log2_weight_denom: i32,
    /// 7.4.3.2 luma_weight_lX_flag
    pub luma_weight_flag: [i32; 2],
    /// 7.4.3.2 chroma_weight_lX_flag
    pub chroma_weight_flag: [i32; 2],
    // The following 2 can be changed to int8_t but that causes a 10 CPU cycles
    // speed loss (h264_parse.h comment).
    pub luma_weight: [[[i32; 2]; 2]; 48],
    pub chroma_weight: [[[[i32; 2]; 2]; 2]; 48],
    pub implicit_weight: [[[i32; 2]; 48]; 48],
}

impl Default for H264PredWeightTable {
    fn default() -> Self {
        Self {
            use_weight: 0,
            use_weight_chroma: 0,
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight_flag: [0; 2],
            chroma_weight_flag: [0; 2],
            luma_weight: [[[0; 2]; 2]; 48],
            chroma_weight: [[[[0; 2]; 2]; 2]; 48],
            implicit_weight: [[[0; 2]; 48]; 48],
        }
    }
}

/// `H264POCContext` (h264_parse.h).
///
/// The H.264 decoder initialises `prev_poc_msb = 1 << 16`,
/// `prev_poc_lsb = -1`, `prev_frame_num = -1` (h264_slice.c); [`Default`]
/// is the all-zero value, so slice callers should use [`H264PocContext::new`].
#[derive(Debug, Clone, Copy, Default)]
pub struct H264PocContext {
    pub poc_lsb: i32,
    pub poc_msb: i32,
    pub delta_poc_bottom: i32,
    pub delta_poc: [i32; 2],
    pub frame_num: i32,
    /// poc_msb of the last reference pic for POC type 0
    pub prev_poc_msb: i32,
    /// poc_lsb of the last reference pic for POC type 0
    pub prev_poc_lsb: i32,
    /// for POC type 2
    pub frame_num_offset: i32,
    /// for POC type 2
    pub prev_frame_num_offset: i32,
    /// frame_num of the last pic for POC type 1/2
    pub prev_frame_num: i32,
}

impl H264PocContext {
    /// Decoder initial values (h264_slice.c `h->poc` setup).
    #[must_use]
    pub fn new() -> Self {
        Self {
            prev_poc_msb: 1 << 16,
            prev_poc_lsb: -1,
            prev_frame_num: -1,
            ..Self::default()
        }
    }
}

/// `H2645VUI` (h2645_vui.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H2645Vui {
    pub sar: AVRational,
    pub aspect_ratio_idc: i32,
    pub aspect_ratio_info_present_flag: i32,
    pub overscan_info_present_flag: i32,
    pub overscan_appropriate_flag: i32,
    pub video_signal_type_present_flag: i32,
    pub video_format: i32,
    pub video_full_range_flag: i32,
    pub colour_description_present_flag: i32,
    pub colour_primaries: i32,
    pub transfer_characteristics: i32,
    pub matrix_coeffs: i32,
    pub chroma_loc_info_present_flag: i32,
    pub chroma_sample_loc_type_top_field: i32,
    pub chroma_sample_loc_type_bottom_field: i32,
    pub chroma_location: i32,
}

/// `SPS` (h264_ps.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    pub sps_id: u32,
    pub profile_idc: i32,
    pub level_idc: i32,
    pub chroma_format_idc: i32,
    /// qpprime_y_zero_transform_bypass_flag
    pub transform_bypass: i32,
    /// log2_max_frame_num_minus4 + 4
    pub log2_max_frame_num: i32,
    /// pic_order_cnt_type
    pub poc_type: i32,
    /// log2_max_pic_order_cnt_lsb_minus4
    pub log2_max_poc_lsb: i32,
    pub delta_pic_order_always_zero_flag: i32,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    /// num_ref_frames_in_pic_order_cnt_cycle
    pub poc_cycle_length: i32,
    pub ref_frame_count: i32,
    pub gaps_in_frame_num_allowed_flag: i32,
    /// pic_width_in_mbs_minus1 + 1
    pub mb_width: i32,
    /// (pic_height_in_map_units_minus1 + 1) * (2 - frame_mbs_only_flag)
    pub mb_height: i32,
    pub frame_mbs_only_flag: i32,
    /// mb_adaptive_frame_field_flag
    pub mb_aff: i32,
    pub direct_8x8_inference_flag: i32,
    /// frame_cropping_flag
    pub crop: i32,
    // those 4 are already in luma samples
    /// frame_cropping_rect_left_offset
    pub crop_left: u32,
    /// frame_cropping_rect_right_offset
    pub crop_right: u32,
    /// frame_cropping_rect_top_offset
    pub crop_top: u32,
    /// frame_cropping_rect_bottom_offset
    pub crop_bottom: u32,
    pub vui_parameters_present_flag: i32,
    pub vui: H2645Vui,
    pub timing_info_present_flag: i32,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate_flag: i32,
    pub offset_for_ref_frame: [i32; 256],
    pub bitstream_restriction_flag: i32,
    pub num_reorder_frames: i32,
    pub max_dec_frame_buffering: i32,
    pub scaling_matrix_present: i32,
    pub scaling_matrix_present_mask: u16,
    pub scaling_matrix4: [[u8; 16]; 6],
    pub scaling_matrix8: [[u8; 64]; 6],
    pub nal_hrd_parameters_present_flag: i32,
    pub vcl_hrd_parameters_present_flag: i32,
    pub pic_struct_present_flag: i32,
    pub time_offset_length: i32,
    /// See H.264 E.1.2
    pub cpb_cnt: i32,
    pub bit_rate_scale: i32,
    /// bit_rate_value_minus1 + 1
    pub bit_rate_value: [u32; 32],
    /// cpb_size_value_minus1 + 1
    pub cpb_size_value: [u32; 32],
    pub cpr_flag: u32,
    /// initial_cpb_removal_delay_length_minus1 + 1
    pub initial_cpb_removal_delay_length: i32,
    /// cpb_removal_delay_length_minus1 + 1
    pub cpb_removal_delay_length: i32,
    /// dpb_output_delay_length_minus1 + 1
    pub dpb_output_delay_length: i32,
    /// bit_depth_luma_minus8 + 8
    pub bit_depth_luma: i32,
    /// bit_depth_chroma_minus8 + 8
    pub bit_depth_chroma: i32,
    /// residual_colour_transform_flag
    pub residual_color_transform_flag: i32,
    /// constraint_set[0-3]_flag
    pub constraint_set_flags: i32,
    pub data: [u8; 4096],
    pub data_size: usize,
}

impl Default for Sps {
    fn default() -> Self {
        Self {
            sps_id: 0,
            profile_idc: 0,
            level_idc: 0,
            chroma_format_idc: 0,
            transform_bypass: 0,
            log2_max_frame_num: 0,
            poc_type: 0,
            log2_max_poc_lsb: 0,
            delta_pic_order_always_zero_flag: 0,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            poc_cycle_length: 0,
            ref_frame_count: 0,
            gaps_in_frame_num_allowed_flag: 0,
            mb_width: 0,
            mb_height: 0,
            frame_mbs_only_flag: 0,
            mb_aff: 0,
            direct_8x8_inference_flag: 0,
            crop: 0,
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
            vui_parameters_present_flag: 0,
            vui: H2645Vui::default(),
            timing_info_present_flag: 0,
            num_units_in_tick: 0,
            time_scale: 0,
            fixed_frame_rate_flag: 0,
            offset_for_ref_frame: [0; 256],
            bitstream_restriction_flag: 0,
            num_reorder_frames: 0,
            max_dec_frame_buffering: 0,
            scaling_matrix_present: 0,
            scaling_matrix_present_mask: 0,
            scaling_matrix4: [[0; 16]; 6],
            scaling_matrix8: [[0; 64]; 6],
            nal_hrd_parameters_present_flag: 0,
            vcl_hrd_parameters_present_flag: 0,
            pic_struct_present_flag: 0,
            time_offset_length: 0,
            cpb_cnt: 0,
            bit_rate_scale: 0,
            bit_rate_value: [0; 32],
            cpb_size_value: [0; 32],
            cpr_flag: 0,
            initial_cpb_removal_delay_length: 0,
            cpb_removal_delay_length: 0,
            dpb_output_delay_length: 0,
            bit_depth_luma: 0,
            bit_depth_chroma: 0,
            residual_color_transform_flag: 0,
            constraint_set_flags: 0,
            data: [0; 4096],
            data_size: 0,
        }
    }
}

/// `PPS` (h264_ps.h).
///
/// The dequantisation coefficient buffers / `chroma_qp_table` of the C struct
/// are decoder-internal and are not read by `h264_parse.c`; they are omitted
/// here (see the module documentation).
#[derive(Debug, Clone)]
pub struct Pps {
    pub pps_id: u32,
    pub sps_id: u32,
    /// entropy_coding_mode_flag
    pub cabac: i32,
    /// bottom_field_pic_order_in_frame_present_flag
    pub pic_order_present: i32,
    /// num_slice_groups_minus1 + 1
    pub slice_group_count: i32,
    pub mb_slice_group_map_type: i32,
    /// num_ref_idx_l0/1_active_minus1 + 1
    pub ref_count: [u32; 2],
    /// weighted_pred_flag
    pub weighted_pred: i32,
    pub weighted_bipred_idc: i32,
    /// pic_init_qp_minus26 + 26
    pub init_qp: i32,
    /// pic_init_qs_minus26 + 26
    pub init_qs: i32,
    pub chroma_qp_index_offset: [i32; 2],
    /// deblocking_filter_parameters_present_flag
    pub deblocking_filter_parameters_present: i32,
    /// constrained_intra_pred_flag
    pub constrained_intra_pred: i32,
    /// redundant_pic_cnt_present_flag
    pub redundant_pic_cnt_present: i32,
    /// transform_8x8_mode_flag
    pub transform_8x8_mode: i32,
    pub pic_scaling_matrix_present_flag: i32,
    pub pic_scaling_matrix_present_mask: u16,
    pub scaling_matrix4: [[u8; 16]; 6],
    pub scaling_matrix8: [[u8; 64]; 6],
    pub chroma_qp_diff: i32,
    pub data: [u8; 4096],
    pub data_size: usize,
}

impl Default for Pps {
    fn default() -> Self {
        Self {
            pps_id: 0,
            sps_id: 0,
            cabac: 0,
            pic_order_present: 0,
            slice_group_count: 1,
            mb_slice_group_map_type: 0,
            ref_count: [1, 1],
            weighted_pred: 0,
            weighted_bipred_idc: 0,
            init_qp: 26,
            init_qs: 26,
            chroma_qp_index_offset: [0, 0],
            deblocking_filter_parameters_present: 0,
            constrained_intra_pred: 0,
            redundant_pic_cnt_present: 0,
            transform_8x8_mode: 0,
            pic_scaling_matrix_present_flag: 0,
            pic_scaling_matrix_present_mask: 0,
            scaling_matrix4: [[16; 16]; 6],
            scaling_matrix8: [[16; 64]; 6],
            chroma_qp_diff: 0,
            data: [0; 4096],
            data_size: 0,
        }
    }
}

/// `H264ParamSets` (h264_ps.h).
///
/// `pps` / `sps` are the "currently active" parameter sets, stored as indices
/// into `pps_list` / `sps_list` (C holds owning `RefStruct` pointers).  The
/// parameter-set decoders do not assign them, exactly like C.
#[derive(Debug)]
pub struct H264ParamSets {
    pub sps_list: [Option<Box<Sps>>; MAX_SPS_COUNT],
    pub pps_list: [Option<Box<Pps>>; MAX_PPS_COUNT],
    pub pps: Option<usize>,
    pub sps: Option<usize>,
    pub overread_warning_printed: [i32; 2],
}

impl Default for H264ParamSets {
    fn default() -> Self {
        Self {
            sps_list: std::array::from_fn(|_| None),
            pps_list: std::array::from_fn(|_| None),
            pps: None,
            sps: None,
            overread_warning_printed: [0; 2],
        }
    }
}

/// `H2645NAL` (h2645_parse.h), private to the extradata path.
struct H2645Nal {
    /// Unescaped RBSP (`nal->data` / `nal->size`).
    data: Vec<u8>,
    /// Raw NAL including the header byte (`nal->raw_data` / `nal->raw_size`).
    raw_data: Vec<u8>,
    /// `nal->raw_size`.
    raw_size: i32,
    /// Size in bits of the RBSP excluding stop bit / trailing zeros (SODB).
    size_bits: i32,
    /// NAL unit type.
    type_: i32,
    /// H.264 `nal_ref_idc`.
    ref_idc: i32,
}

/// `H2645Packet` (h2645_parse.h), private to the extradata path.
struct H2645Packet {
    nals: Vec<H2645Nal>,
}

/// The subset of `AVCodecContext` read by the private SPS/PPS decoders.
#[derive(Debug, Clone, Copy, Default)]
struct H264Avctx {
    codec_tag: u32,
    flags2: i32,
    strict_std_compliance: i32,
    debug: i32,
}

// ===========================================================================
// ff_h264_pred_weight_table (h264_parse.c)
// ===========================================================================

/// `ff_h264_pred_weight_table` (h264_parse.c).
pub fn ff_h264_pred_weight_table(
    gb: &mut GetBitContext<'_>,
    sps: &Sps,
    ref_count: &[i32; 2],
    slice_type_nos: i32,
    pwt: &mut H264PredWeightTable,
    picture_structure: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let luma_def;
    let mut chroma_def = 0;
    let mut i;

    pwt.use_weight = 0;
    pwt.use_weight_chroma = 0;

    pwt.luma_log2_weight_denom = get_ue_golomb_31(gb);
    if pwt.luma_log2_weight_denom as u32 > 7 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!(
                "luma_log2_weight_denom {} is out of range\n",
                pwt.luma_log2_weight_denom
            ),
        );
        pwt.luma_log2_weight_denom = 0;
    }
    luma_def = 1 << pwt.luma_log2_weight_denom;

    if sps.chroma_format_idc != 0 {
        pwt.chroma_log2_weight_denom = get_ue_golomb_31(gb);
        if pwt.chroma_log2_weight_denom as u32 > 7 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!(
                    "chroma_log2_weight_denom {} is out of range\n",
                    pwt.chroma_log2_weight_denom
                ),
            );
            pwt.chroma_log2_weight_denom = 0;
        }
        chroma_def = 1 << pwt.chroma_log2_weight_denom;
    }

    for list in 0..2 {
        pwt.luma_weight_flag[list] = 0;
        pwt.chroma_weight_flag[list] = 0;
        i = 0;
        while i < ref_count[list] {
            let luma_weight_flag;
            let chroma_weight_flag;

            luma_weight_flag = get_bits1(gb);
            if luma_weight_flag != 0 {
                pwt.luma_weight[i as usize][list][0] = get_se_golomb(gb);
                pwt.luma_weight[i as usize][list][1] = get_se_golomb(gb);
                if (pwt.luma_weight[i as usize][list][0] as i8) as i32
                    != pwt.luma_weight[i as usize][list][0]
                    || (pwt.luma_weight[i as usize][list][1] as i8) as i32
                        != pwt.luma_weight[i as usize][list][1]
                {
                    return out_range_weight(logctx);
                }
                if pwt.luma_weight[i as usize][list][0] != luma_def
                    || pwt.luma_weight[i as usize][list][1] != 0
                {
                    pwt.use_weight = 1;
                    pwt.luma_weight_flag[list] = 1;
                }
            } else {
                pwt.luma_weight[i as usize][list][0] = luma_def;
                pwt.luma_weight[i as usize][list][1] = 0;
            }

            if sps.chroma_format_idc != 0 {
                chroma_weight_flag = get_bits1(gb);
                if chroma_weight_flag != 0 {
                    for j in 0..2 {
                        pwt.chroma_weight[i as usize][list][j][0] = get_se_golomb(gb);
                        pwt.chroma_weight[i as usize][list][j][1] = get_se_golomb(gb);
                        if (pwt.chroma_weight[i as usize][list][j][0] as i8) as i32
                            != pwt.chroma_weight[i as usize][list][j][0]
                            || (pwt.chroma_weight[i as usize][list][j][1] as i8) as i32
                                != pwt.chroma_weight[i as usize][list][j][1]
                        {
                            pwt.chroma_weight[i as usize][list][j][0] = chroma_def;
                            pwt.chroma_weight[i as usize][list][j][1] = 0;
                            return out_range_weight(logctx);
                        }
                        if pwt.chroma_weight[i as usize][list][j][0] != chroma_def
                            || pwt.chroma_weight[i as usize][list][j][1] != 0
                        {
                            pwt.use_weight_chroma = 1;
                            pwt.chroma_weight_flag[list] = 1;
                        }
                    }
                } else {
                    for j in 0..2 {
                        pwt.chroma_weight[i as usize][list][j][0] = chroma_def;
                        pwt.chroma_weight[i as usize][list][j][1] = 0;
                    }
                }
            }

            // for MBAFF
            if picture_structure == PICT_FRAME {
                let w0 = pwt.luma_weight[i as usize][list][0];
                let w1 = pwt.luma_weight[i as usize][list][1];
                pwt.luma_weight[16 + 2 * i as usize][list][0] = w0;
                pwt.luma_weight[16 + 2 * i as usize + 1][list][0] = w0;
                pwt.luma_weight[16 + 2 * i as usize][list][1] = w1;
                pwt.luma_weight[16 + 2 * i as usize + 1][list][1] = w1;
                if sps.chroma_format_idc != 0 {
                    for j in 0..2 {
                        let c0 = pwt.chroma_weight[i as usize][list][j][0];
                        let c1 = pwt.chroma_weight[i as usize][list][j][1];
                        pwt.chroma_weight[16 + 2 * i as usize][list][j][0] = c0;
                        pwt.chroma_weight[16 + 2 * i as usize + 1][list][j][0] = c0;
                        pwt.chroma_weight[16 + 2 * i as usize][list][j][1] = c1;
                        pwt.chroma_weight[16 + 2 * i as usize + 1][list][j][1] = c1;
                    }
                }
            }
            i += 1;
        }
        if slice_type_nos != AV_PICTURE_TYPE_B {
            break;
        }
    }
    pwt.use_weight = i32::from(pwt.use_weight != 0 || pwt.use_weight_chroma != 0);
    0
}

/// `out_range_weight:` label of `ff_h264_pred_weight_table`.
fn out_range_weight(logctx: Option<&OptObject>) -> i32 {
    avpriv_request_sample(logctx, "Out of range weight");
    AVERROR_INVALIDDATA
}

/// `get_ue_golomb_31` (golomb.h) on the crate `GetBitContext`.
fn get_ue_golomb_31(gb: &mut GetBitContext<'_>) -> i32 {
    rustmpeg_bitstream::get_ue_golomb_31(gb)
}

/// `get_bits1` (get_bits.h) on the crate `GetBitContext`.
fn get_bits1(gb: &mut GetBitContext<'_>) -> u32 {
    gb.get_bits1()
}

/// `get_se_golomb` (golomb.h): returns `AVERROR_INVALIDDATA` on error, like C.
fn get_se_golomb(gb: &mut GetBitContext<'_>) -> i32 {
    rustmpeg_bitstream::get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA)
}

// ===========================================================================
// ff_h264_check_intra4x4_pred_mode (h264_parse.c)
// ===========================================================================

/// `ff_h264_check_intra4x4_pred_mode` (h264_parse.c).
///
/// `pred_mode_cache` is the decoder's `int8_t intra4x4_pred_mode_cache[5 * 8]`
/// (h264dec.h); the function only touches indices `scan8[0] + i` (i < 4) and
/// `scan8[0] + 8 * i` (i < 4), i.e. 12..16 and 12,20,28,36.  Cache entries
/// must hold valid intra4x4 modes (0..=11); an out-of-range entry is treated
/// as "unavailable" (the C code would read out of bounds).
pub fn ff_h264_check_intra4x4_pred_mode(
    pred_mode_cache: &mut [i8],
    logctx: Option<&OptObject>,
    top_samples_available: i32,
    left_samples_available: i32,
) -> i32 {
    // top[pred_mode_cache[scan8[0] + i]]
    const TOP: [i8; 12] = [-1, 0, LEFT_DC_PRED as i8, -1, -1, -1, -1, -1, 0, 0, 0, 0];
    // left[pred_mode_cache[scan8[0] + 8 * i]]
    const LEFT: [i8; 12] = [
        0,
        -1,
        TOP_DC_PRED as i8,
        0,
        -1,
        -1,
        -1,
        0,
        -1,
        DC_128_PRED as i8,
        0,
        0,
    ];

    if top_samples_available & 0x8000 == 0 {
        for i in 0..4 {
            let idx = SCAN8[0] as usize + i;
            let m = pred_mode_cache[idx];
            let status = TOP.get(m as usize).copied().unwrap_or(-1);
            if status < 0 {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!(
                        "top block unavailable for requested intra mode {}\n",
                        status
                    ),
                );
                return AVERROR_INVALIDDATA;
            } else if status != 0 {
                pred_mode_cache[idx] = status;
            }
        }
    }

    if left_samples_available & 0x8888 != 0x8888 {
        const MASK: [i32; 4] = [0x8000, 0x2000, 0x80, 0x20];
        for i in 0..4 {
            if left_samples_available & MASK[i] == 0 {
                let idx = SCAN8[0] as usize + 8 * i;
                let m = pred_mode_cache[idx];
                let status = LEFT.get(m as usize).copied().unwrap_or(-1);
                if status < 0 {
                    av_log(
                        logctx,
                        AV_LOG_ERROR,
                        &format!(
                            "left block unavailable for requested intra4x4 mode {}\n",
                            status
                        ),
                    );
                    return AVERROR_INVALIDDATA;
                } else if status != 0 {
                    pred_mode_cache[idx] = status;
                }
            }
        }
    }

    0
}

// ===========================================================================
// ff_h264_check_intra_pred_mode (h264_parse.c)
// ===========================================================================

/// `ff_h264_check_intra_pred_mode` (h264_parse.c).
pub fn ff_h264_check_intra_pred_mode(
    logctx: Option<&OptObject>,
    top_samples_available: i32,
    left_samples_available: i32,
    mode: i32,
    is_chroma: i32,
) -> i32 {
    const TOP: [i8; 4] = [
        LEFT_DC_PRED8x8 as i8,
        1,
        -1,
        -1,
    ];
    const LEFT: [i8; 5] = [TOP_DC_PRED8x8 as i8, -1, 2, -1, DC_128_PRED8x8 as i8];

    let mut mode = mode;
    if mode as u32 > 3 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            "out of range intra chroma pred mode\n",
        );
        return AVERROR_INVALIDDATA;
    }

    if top_samples_available & 0x8000 == 0 {
        mode = TOP[mode as usize] as i32;
        if mode < 0 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                "top block unavailable for requested intra mode\n",
            );
            return AVERROR_INVALIDDATA;
        }
    }

    if left_samples_available & 0x8080 != 0x8080 {
        mode = LEFT[mode as usize] as i32;
        if mode < 0 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                "left block unavailable for requested intra mode\n",
            );
            return AVERROR_INVALIDDATA;
        }
        if is_chroma != 0 && left_samples_available & 0x8080 != 0 {
            // mad cow disease mode, aka MBAFF + constrained_intra_pred
            mode = ALZHEIMER_DC_L0T_PRED8x8
                + i32::from(left_samples_available & 0x8000 == 0)
                + 2 * i32::from(mode == DC_128_PRED8x8);
        }
    }

    mode
}

// ===========================================================================
// ff_h264_parse_ref_count (h264_parse.c)
// ===========================================================================

/// `ff_h264_parse_ref_count` (h264_parse.c).
pub fn ff_h264_parse_ref_count(
    plist_count: &mut i32,
    ref_count: &mut [i32; 2],
    gb: &mut GetBitContext<'_>,
    pps: &Pps,
    slice_type_nos: i32,
    picture_structure: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let list_count;
    let num_ref_idx_active_override_flag;

    // set defaults, might be overridden a few lines later
    ref_count[0] = pps.ref_count[0] as i32;
    ref_count[1] = pps.ref_count[1] as i32;

    if slice_type_nos != AV_PICTURE_TYPE_I {
        let max: [u32; 2] = if picture_structure == PICT_FRAME {
            [15, 15]
        } else {
            [31, 31]
        };

        num_ref_idx_active_override_flag = get_bits1(gb);

        if num_ref_idx_active_override_flag != 0 {
            ref_count[0] = rustmpeg_bitstream::get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) + 1;
            if slice_type_nos == AV_PICTURE_TYPE_B {
                ref_count[1] = rustmpeg_bitstream::get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) + 1;
            } else {
                // full range is spec-ok in this case, even for frames
                ref_count[1] = 1;
            }
        }

        list_count = if slice_type_nos == AV_PICTURE_TYPE_B { 2 } else { 1 };

        if ref_count[0].wrapping_sub(1) as u32 > max[0]
            || (list_count == 2 && ref_count[1].wrapping_sub(1) as u32 > max[1])
        {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!(
                    "reference overflow {} > {} or {} > {}\n",
                    ref_count[0].wrapping_sub(1) as u32,
                    max[0],
                    ref_count[1].wrapping_sub(1) as u32,
                    max[1]
                ),
            );
            ref_count[0] = 0;
            ref_count[1] = 0;
            *plist_count = 0;
            return AVERROR_INVALIDDATA;
        } else if ref_count[1].wrapping_sub(1) as u32 > max[1] {
            av_log(
                logctx,
                AV_LOG_DEBUG,
                &format!(
                    "reference overflow {} > {} \n",
                    ref_count[1].wrapping_sub(1) as u32,
                    max[1]
                ),
            );
            ref_count[1] = 0;
        }
    } else {
        list_count = 0;
        ref_count[0] = 0;
        ref_count[1] = 0;
    }

    *plist_count = list_count;

    0
}

// ===========================================================================
// ff_h264_init_poc (h264_parse.c)
// ===========================================================================

/// `ff_h264_init_poc` (h264_parse.c).
///
/// Like C, only the `pic_field_poc` entries selected by `picture_structure`
/// are written; `pic_poc` is `FFMIN` over both entries, so the caller must
/// initialise the array (the C decoder zeroes it).
pub fn ff_h264_init_poc(
    pic_field_poc: &mut [i32; 2],
    pic_poc: &mut i32,
    sps: &Sps,
    pc: &mut H264PocContext,
    picture_structure: i32,
    nal_ref_idc: i32,
) -> i32 {
    let max_frame_num = 1i64 << sps.log2_max_frame_num;
    let field_poc = [0i64; 2];

    pc.frame_num_offset = pc.prev_frame_num_offset;
    if pc.frame_num < pc.prev_frame_num {
        pc.frame_num_offset = pc.frame_num_offset.wrapping_add(max_frame_num as i32);
    }

    let mut field_poc = field_poc;
    if sps.poc_type == 0 {
        let max_poc_lsb = 1i64 << sps.log2_max_poc_lsb;
        if pc.prev_poc_lsb < 0 {
            pc.prev_poc_lsb = pc.poc_lsb;
        }

        if pc.poc_lsb < pc.prev_poc_lsb
            && pc.prev_poc_lsb.wrapping_sub(pc.poc_lsb) >= (max_poc_lsb / 2) as i32
        {
            pc.poc_msb = pc.prev_poc_msb.wrapping_add(max_poc_lsb as i32);
        } else if pc.poc_lsb > pc.prev_poc_lsb
            && pc.prev_poc_lsb.wrapping_sub(pc.poc_lsb) < -(max_poc_lsb / 2) as i32
        {
            pc.poc_msb = pc.prev_poc_msb.wrapping_sub(max_poc_lsb as i32);
        } else {
            pc.poc_msb = pc.prev_poc_msb;
        }
        // C: `pc->poc_msb + pc->poc_lsb` is *int* addition (wraps), then
        // widened to int64_t — replicate the wrap.
        let poc = pc.poc_msb.wrapping_add(pc.poc_lsb);
        field_poc[0] = poc as i64;
        field_poc[1] = field_poc[0];
        if picture_structure == PICT_FRAME {
            field_poc[1] += pc.delta_poc_bottom as i64;
        }
    } else if sps.poc_type == 1 {
        let mut abs_frame_num;
        let mut expected_delta_per_poc_cycle = 0i64;
        let mut expectedpoc;

        if sps.poc_cycle_length != 0 {
            abs_frame_num = pc.frame_num_offset.wrapping_add(pc.frame_num);
        } else {
            abs_frame_num = 0;
        }

        if nal_ref_idc == 0 && abs_frame_num > 0 {
            abs_frame_num -= 1;
        }

        let mut i = 0;
        while i < sps.poc_cycle_length {
            expected_delta_per_poc_cycle += sps.offset_for_ref_frame[i as usize] as i64;
            i += 1;
        }

        if abs_frame_num > 0 {
            let poc_cycle_cnt = (abs_frame_num - 1) / sps.poc_cycle_length;
            let frame_num_in_poc_cycle = (abs_frame_num - 1) % sps.poc_cycle_length;

            expectedpoc = poc_cycle_cnt as i64 * expected_delta_per_poc_cycle;
            let mut i = 0;
            while i <= frame_num_in_poc_cycle {
                expectedpoc += sps.offset_for_ref_frame[i as usize] as i64;
                i += 1;
            }
        } else {
            expectedpoc = 0;
        }

        if nal_ref_idc == 0 {
            expectedpoc += sps.offset_for_non_ref_pic as i64;
        }
        field_poc[0] = expectedpoc + pc.delta_poc[0] as i64;
        field_poc[1] = field_poc[0] + sps.offset_for_top_to_bottom_field as i64;

        if picture_structure == PICT_FRAME {
            field_poc[1] += pc.delta_poc[1] as i64;
        }
    } else {
        let mut poc = 2i32.wrapping_mul(pc.frame_num_offset.wrapping_add(pc.frame_num));
        if nal_ref_idc == 0 {
            poc = poc.wrapping_sub(1);
        }
        field_poc[0] = poc as i64;
        field_poc[1] = poc as i64;
    }

    if field_poc[0] != field_poc[0] as i32 as i64 || field_poc[1] != field_poc[1] as i32 as i64 {
        return AVERROR_INVALIDDATA;
    }

    if picture_structure != PICT_BOTTOM_FIELD {
        pic_field_poc[0] = field_poc[0] as i32;
    }
    if picture_structure != PICT_TOP_FIELD {
        pic_field_poc[1] = field_poc[1] as i32;
    }
    *pic_poc = ff_min(pic_field_poc[0], pic_field_poc[1]);

    0
}

/// `FFMIN` for i32.
#[inline]
const fn ff_min(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

// ===========================================================================
// ff_h264_decode_extradata (h264_parse.c) + private h2645/h264_ps helpers
// ===========================================================================

/// `ff_h264_decode_extradata` (h264_parse.c).
///
/// `data[..size]` is the extradata blob (Annex-B or avcC).  Rust guard:
/// returns `AVERROR(EINVAL)` when `size <= 0` or `size > data.len()` (C would
/// read the zero padding past the buffer).
pub fn ff_h264_decode_extradata(
    data: &[u8],
    size: i32,
    ps: &mut H264ParamSets,
    is_avc: &mut i32,
    nal_length_size: &mut i32,
    err_recognition: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    if size <= 0 || size as usize > data.len() {
        return AVERROR_EINVAL;
    }
    let size_usize = size as usize;
    let data = &data[..size_usize];

    if data[0] == 1 {
        let mut i;
        let mut cnt;
        let mut nalsize;
        let mut p = 0usize; // const uint8_t *p = data;

        *is_avc = 1;

        if size < 7 {
            av_log(logctx, AV_LOG_ERROR, &format!("avcC {} too short\n", size));
            return AVERROR_INVALIDDATA;
        }

        // Decode sps from avcC
        cnt = (data[p + 5] & 0x1f) as i32; // Number of sps
        p += 6;
        i = 0;
        while i < cnt {
            nalsize = rb16(data, p) as i32 + 2;
            if nalsize > size - p as i32 {
                return AVERROR_INVALIDDATA;
            }
            let ret = decode_extradata_ps_mp4(&data[p..], nalsize, ps, err_recognition, logctx);
            if ret < 0 {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!("Decoding sps {} from avcC failed\n", i),
                );
                return ret;
            }
            p += nalsize as usize;
            i += 1;
        }
        // Decode pps from avcC
        cnt = rb8(data, p) as i32; // Number of pps
        p += 1;
        i = 0;
        while i < cnt {
            nalsize = rb16(data, p) as i32 + 2;
            if nalsize > size - p as i32 {
                return AVERROR_INVALIDDATA;
            }
            let ret = decode_extradata_ps_mp4(&data[p..], nalsize, ps, err_recognition, logctx);
            if ret < 0 {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!("Decoding pps {} from avcC failed\n", i),
                );
                return ret;
            }
            p += nalsize as usize;
            i += 1;
        }
        // Store right nal length size that will be used to parse all other nals
        *nal_length_size = (data[4] & 0x03) as i32 + 1;
    } else {
        *is_avc = 0;
        let ret = decode_extradata_ps(data, size, ps, 0, logctx);
        if ret < 0 {
            return ret;
        }
    }
    size
}

/// `AV_RB16` over a zero-padded buffer (the C extradata buffer carries
/// `AV_INPUT_BUFFER_PADDING_SIZE` zero bytes).
fn rb16(data: &[u8], pos: usize) -> u32 {
    ((rb8(data, pos) as u32) << 8) | rb8(data, pos + 1) as u32
}

/// `AV_RB8` over a zero-padded buffer.
fn rb8(data: &[u8], pos: usize) -> u8 {
    data.get(pos).copied().unwrap_or(0)
}

/// `decode_extradata_ps` (h264_parse.c, static).
fn decode_extradata_ps(
    data: &[u8],
    size: i32,
    ps: &mut H264ParamSets,
    is_avc: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let mut pkt = H2645Packet { nals: Vec::new() };
    let flags = (H2645_FLAG_IS_NALFF * i32::from(is_avc != 0)) | H2645_FLAG_SMALL_PADDING;
    let avctx = H264Avctx::default();
    let mut i;

    let mut ret = h2645_packet_split(&mut pkt, data, size, logctx, 2, AV_CODEC_ID_H264, flags);
    if ret < 0 {
        return 0;
    }

    i = 0;
    while i < pkt.nals.len() {
        let nal = &pkt.nals[i];
        match nal.type_ {
            // C's `break` exits the switch (not the NAL loop); the labeled
            // block reproduces that.
            H264_NAL_SPS => 'sps: {
                // GetBitContext tmp_gb = nal->gb;
                let mut tmp_gb = nal_br(nal);
                ret = decode_seq_parameter_set(&mut tmp_gb, &avctx, ps, 0, logctx);
                if ret >= 0 {
                    break 'sps;
                }
                av_log(
                    logctx,
                    AV_LOG_DEBUG,
                    "SPS decoding failure, trying again with the complete NAL\n",
                );
                if nal.raw_size > 1 {
                    let raw = &nal.raw_data[1..];
                    let mut tmp_gb2 = BitReader::new(raw, (nal.raw_size - 1) * 8);
                    ret = decode_seq_parameter_set(&mut tmp_gb2, &avctx, ps, 0, logctx);
                } else {
                    ret = AVERROR_EINVAL;
                }
                if ret >= 0 {
                    break 'sps;
                }
                let mut gb3 = nal_br(nal);
                ret = decode_seq_parameter_set(&mut gb3, &avctx, ps, 1, logctx);
                if ret < 0 {
                    return ret;
                }
            }
            H264_NAL_PPS => {
                let mut gb = nal_br(nal);
                ret = decode_picture_parameter_set(&mut gb, &avctx, ps, nal.size_bits, logctx);
                if ret < 0 {
                    return ret;
                }
            }
            _ => {
                av_log(
                    logctx,
                    AV_LOG_VERBOSE,
                    &format!("Ignoring NAL type {} in extradata\n", nal.type_),
                );
            }
        }
        i += 1;
    }

    ret
}

/// Build the private `BitReader` mirroring `nal->gb` *after*
/// `h264_parse_nal_header()` consumed the 8-bit NAL header:
/// `init_get_bits(&nal->gb, nal->data, nal->size_bits)` then 8 bits skipped.
fn nal_br(nal: &H2645Nal) -> BitReader<'_> {
    let mut gb = BitReader::new(&nal.data, nal.size_bits);
    gb.skip_bits(8);
    gb
}

/// `decode_extradata_ps_mp4` (h264_parse.c, static).
///
/// There are (invalid) samples in the wild with mp4-style extradata, where
/// the parameter sets are stored unescaped (i.e. as RBSP).  This function
/// catches the parameter set decoding failure and tries again after escaping
/// it.
fn decode_extradata_ps_mp4(
    buf: &[u8],
    buf_size: i32,
    ps: &mut H264ParamSets,
    err_recognition: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let ret = decode_extradata_ps(buf, buf_size, ps, 1, logctx);
    if ret < 0 && (err_recognition as i64 & AV_EF_EXPLODE) != 0 {
        return ret;
    }
    if ret < 0 {
        av_log(
            logctx,
            AV_LOG_WARNING,
            "SPS decoding failure, trying again after escaping the NAL\n",
        );

        if buf_size / 2 >= (INT16_MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32) / 3 {
            return AVERROR_ERANGE;
        }
        let escaped_buf_size = buf_size * 3 / 2 + AV_INPUT_BUFFER_PADDING_SIZE as i32;
        let mut escaped_buf = vec![0u8; escaped_buf_size as usize];

        // bytestream2_init(&gbc, buf, buf_size);
        // bytestream2_init_writer(&pbc, escaped_buf, escaped_buf_size);
        let mut gbc_pos = 0usize;
        let mut pbc_pos = 0usize;
        let buf_len = buf_size.max(0) as usize;
        let buf_len = buf_len.min(buf.len());

        // while (bytestream2_get_bytes_left(&gbc))
        while gbc_pos < buf_len {
            let left = buf_len - gbc_pos;
            if left >= 3 && be24(buf, gbc_pos) <= 3 {
                // bytestream2_put_be24(&pbc, 3);
                put_be24(&mut escaped_buf, &mut pbc_pos, 3);
                // bytestream2_skip(&gbc, 2);
                gbc_pos += 2;
            } else {
                // bytestream2_put_byte(&pbc, bytestream2_get_byte(&gbc));
                let b = buf[gbc_pos];
                gbc_pos += 1;
                if pbc_pos < escaped_buf.len() {
                    escaped_buf[pbc_pos] = b;
                    pbc_pos += 1;
                }
            }
        }

        let escaped_buf_size = pbc_pos as i32; // bytestream2_tell_p(&pbc)
        // AV_WB16(escaped_buf, escaped_buf_size - 2);
        let sz = escaped_buf_size.wrapping_sub(2);
        if escaped_buf.len() >= 2 {
            escaped_buf[0] = (sz >> 8) as u8;
            escaped_buf[1] = sz as u8;
        }

        let _ = decode_extradata_ps(&escaped_buf, escaped_buf_size, ps, 1, logctx);
        // lorex.mp4 decodes ok even with extradata decoding failing
    }

    0
}

/// `bytestream2_peek_be24` over a zero-padded buffer.
fn be24(data: &[u8], pos: usize) -> u32 {
    ((rb8(data, pos) as u32) << 16) | ((rb8(data, pos + 1) as u32) << 8) | rb8(data, pos + 2) as u32
}

/// `bytestream2_put_be24` into a mutable buffer.
fn put_be24(buf: &mut [u8], pos: &mut usize, v: u32) {
    if *pos + 3 <= buf.len() {
        buf[*pos] = (v >> 16) as u8;
        buf[*pos + 1] = (v >> 8) as u8;
        buf[*pos + 2] = v as u8;
    }
    *pos += 3;
}

/// `ff_h264_get_profile` (h264_parse.c).
///
/// Compute profile from profile_idc and constraint_set?_flags.
pub fn ff_h264_get_profile(sps: &Sps) -> i32 {
    let mut profile = sps.profile_idc;

    match sps.profile_idc {
        AV_PROFILE_H264_BASELINE => {
            // constraint_set1_flag set to 1
            profile |= if sps.constraint_set_flags & (1 << 1) != 0 {
                AV_PROFILE_H264_CONSTRAINED
            } else {
                0
            };
        }
        AV_PROFILE_H264_HIGH_10 | AV_PROFILE_H264_HIGH_422 | AV_PROFILE_H264_HIGH_444_PREDICTIVE => {
            // constraint_set3_flag set to 1
            profile |= if sps.constraint_set_flags & (1 << 3) != 0 {
                AV_PROFILE_H264_INTRA
            } else {
                0
            };
        }
        _ => {}
    }

    profile
}

// ===========================================================================
// Private tables — h264_ps.c / h2645data.c / mathtables.c
// ===========================================================================

/// `default_scaling4[2][16]` (h264_ps.c).
const DEFAULT_SCALING4: [[u8; 16]; 2] = [
    [
        6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42,
    ],
    [
        10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34,
    ],
];

/// `default_scaling8[2][64]` (h264_ps.c).
const DEFAULT_SCALING8: [[u8; 64]; 2] = [
    [
        6, 10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29, 13, 16, 18, 23, 25, 27, 29,
        31, 16, 18, 23, 25, 27, 29, 31, 33, 18, 23, 25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33,
        36, 38, 25, 27, 29, 31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
    ],
    [
        9, 13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25, 15, 17, 19, 21, 22, 24, 25,
        27, 17, 19, 21, 22, 24, 25, 27, 28, 19, 21, 22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28,
        30, 32, 22, 24, 25, 27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
    ],
];

/// `level_max_dpb_mbs[][2]` (h264_ps.c): maximum number of MBs in the DPB
/// for a given level.
const LEVEL_MAX_DPB_MBS: [(i32, i32); 16] = [
    (10, 396),
    (11, 900),
    (12, 2376),
    (13, 2376),
    (20, 2376),
    (21, 4752),
    (22, 8100),
    (30, 8100),
    (31, 18000),
    (32, 20480),
    (40, 32768),
    (41, 32768),
    (42, 34816),
    (50, 110_400),
    (51, 184_320),
    (52, 184_320),
];

/// `ff_h2645_pixel_aspect[]` (h2645data.c).
const PIXEL_ASPECT: [(i32, i32); 17] = [
    (0, 1),
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

/// `ff_zigzag_scan` (libavcodec/mathtables.c).
const ZIGZAG_SCAN: [u8; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// ===========================================================================
// Private BitReader — exact port of the checked `GetBitContext` cache machine
// (get_bits.h) plus the Exp-Golomb readers (golomb.h), with an explicit
// logical bit size so `get_bits_left()` matches C even when the backing slice
// is longer than `size_in_bits`.
// ===========================================================================

struct BitReader<'a> {
    buffer: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> BitReader<'a> {
    /// `init_get_bits(s, buffer, size_in_bits)`.
    fn new(buffer: &'a [u8], size_in_bits: i32) -> Self {
        Self {
            buffer,
            index: 0,
            size_in_bits,
            size_in_bits_plus8: size_in_bits + 8,
        }
    }

    #[inline]
    fn get_bits_count(&self) -> i32 {
        self.index
    }

    /// `get_bits_left`.
    #[inline]
    fn get_bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    /// `get_bits_bytesize(s, round_up)`.
    #[inline]
    fn get_bits_bytesize(&self, round_up: bool) -> i32 {
        (self.size_in_bits + i32::from(round_up) * 7) >> 3
    }

    #[inline]
    fn buffer(&self) -> &'a [u8] {
        self.buffer
    }

    #[inline]
    fn byte_at(&self, i: usize) -> u8 {
        self.buffer.get(i).copied().unwrap_or(0)
    }

    /// `UPDATE_CACHE_BE_EXT(name, gb, 64, 32)`:
    /// `(uint32_t)(AV_RB64(buf + idx>>3) << (idx&7) >> (64-32))`.
    fn cache_be(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= (self.byte_at(byte_pos + k) as u64) << (56 - 8 * k);
        }
        (v << shift >> 32) as u32
    }

    /// `SKIP_COUNTER`: `index = min(size_in_bits_plus8, index + n)`.
    #[inline]
    fn skip_counter(&mut self, n: i32) {
        let next = self.index + n;
        self.index = if next < self.size_in_bits_plus8 {
            next
        } else {
            self.size_in_bits_plus8
        };
    }

    /// `show_bits(s, n)`, 1..=32.
    fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        if n == 32 {
            self.cache_be()
        } else {
            self.cache_be() >> (32 - n as u32)
        }
    }

    /// `show_bits1`.
    fn show_bits1(&self) -> u32 {
        self.show_bits(1)
    }

    /// `get_bits(s, n)`, 0..=32.
    fn get_bits(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let tmp = self.show_bits(n);
        self.skip_counter(n);
        tmp
    }

    /// `get_bits1`.
    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    /// `get_bits_long(s, n)`, 0..=32.
    fn get_bits_long(&mut self, n: i32) -> u32 {
        self.get_bits(n)
    }

    /// `skip_bits(s, n)` (clamped advance).
    fn skip_bits(&mut self, n: i32) {
        self.skip_counter(n);
    }

    /// `skip_bits1`.
    fn skip_bits1(&mut self) {
        self.skip_counter(1);
    }

    /// `get_ue_golomb_31` (golomb.h) — table-only variant.
    fn get_ue_golomb_31(&mut self) -> i32 {
        let buf = self.show_bits(32);
        let idx = (buf >> (32 - 9)) as usize;
        let len = FF_GOLOMB_VLC_LEN[idx] as i32;
        self.skip_counter(len);
        FF_UE_GOLOMB_VLC_CODE[idx] as i32
    }

    /// `get_ue_golomb` (golomb.h) — returns `AVERROR_INVALIDDATA` on error.
    fn get_ue_golomb(&mut self) -> i32 {
        let buf = self.show_bits(32);
        if buf >= 1 << 27 {
            let idx = (buf >> (32 - 9)) as usize;
            let len = FF_GOLOMB_VLC_LEN[idx] as i32;
            self.skip_counter(len);
            FF_UE_GOLOMB_VLC_CODE[idx] as i32
        } else {
            let log = 2 * rustmpeg_util::char::av_log2(buf) - 31;
            self.skip_counter(32 - log);
            if log < 7 {
                return AVERROR_INVALIDDATA;
            }
            let mut b = buf >> (log as u32);
            b -= 1;
            b as i32
        }
    }

    /// `get_ue_golomb_long` (golomb.h).
    fn get_ue_golomb_long(&mut self) -> u32 {
        let buf = self.show_bits(32);
        let log = (31 - rustmpeg_util::char::av_log2(buf)) as u32;
        self.skip_counter(log as i32);
        self.get_bits_long(log as i32 + 1).wrapping_sub(1)
    }

    /// `get_se_golomb` (golomb.h) — returns `AVERROR_INVALIDDATA` on error.
    fn get_se_golomb(&mut self) -> i32 {
        let buf = self.show_bits(32);
        if buf >= 1 << 27 {
            let idx = (buf >> (32 - 9)) as usize;
            let len = FF_GOLOMB_VLC_LEN[idx] as i32;
            self.skip_counter(len);
            FF_SE_GOLOMB_VLC_CODE[idx] as i32
        } else {
            let log = 2 * rustmpeg_util::char::av_log2(buf) - 31;
            self.skip_counter(32 - log);
            if log < 7 {
                return AVERROR_INVALIDDATA;
            }
            let mut b = buf >> (log as u32);
            b -= 1;
            se_from_ue(b)
        }
    }

    /// `get_se_golomb_long` (golomb.h):
    /// `sign = (buf&1)-1; return ((buf>>1)^sign)+1` with `buf = ue` value.
    fn get_se_golomb_long(&mut self) -> i32 {
        let buf = self.get_ue_golomb_long() as i32;
        let sign = (buf & 1) - 1;
        ((buf >> 1) ^ sign) + 1
    }
}

// ===========================================================================
// Private H.2645 NAL splitter — h2645_parse.c (H.264 path)
// ===========================================================================

/// `find_next_start_code` (h2645_parse.c).  `buf` is the current read
/// position, `remaining` the bytes until the end of the current NALFF
/// segment (`next_avc - buf` in C).
fn find_next_start_code(buf: &[u8], remaining: usize) -> usize {
    let mut i = 0usize;
    if remaining <= 3 {
        return remaining;
    }
    while i + 3 < remaining {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// `get_nalsize` (h2645_parse.h) — reads a big-endian `nal_length_size`
/// length prefix at the current position (does not advance the caller).
fn get_nalsize(nal_length_size: i32, buf: &[u8], buf_size: i32, logctx: Option<&OptObject>) -> i32 {
    if 0 >= buf_size - nal_length_size {
        // the end of the buffer is reached, refill it
        return AVERROR_INVALIDDATA;
    }
    let mut nalsize: u32 = 0;
    for i in 0..nal_length_size {
        nalsize = (nalsize << 8) | rb8(buf, i as usize) as u32;
    }
    let nalsize = nalsize as i32;
    if nalsize <= 0 || nalsize > buf_size - nal_length_size {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!(
                "Invalid NAL unit size ({} > {}).\n",
                nalsize,
                buf_size - nal_length_size
            ),
        );
        return AVERROR_INVALIDDATA;
    }
    nalsize
}

/// `ff_h2645_extract_rbsp` (h2645_parse.c), scalar scan (the SIMD/64-bit
/// scan finds the same first `00 00 (03|01)`).
///
/// Returns `(rbsp, rbsp_size, raw_size, consumed)`.  `rbsp` carries the
/// `AV_INPUT_BUFFER_PADDING_SIZE` zero tail on the slow path, like C.
fn extract_rbsp(
    src: &[u8],
    length: i32,
    small_padding: bool,
) -> (Vec<u8>, i32, i32, i32) {
    let mut length = length.max(0) as usize;
    let src = &src[..length.min(src.len())];
    let mut i = 0usize;

    // STARTCODE_TEST scan (non-HAVE_FAST_UNALIGNED loop).
    while i + 1 < length {
        if src[i] != 0 {
            i += 2;
            continue;
        }
        if i > 0 && src[i - 1] == 0 {
            i -= 1;
        }
        if i + 2 < length && src[i + 1] == 0 && (src[i + 2] == 3 || src[i + 2] == 1) {
            if src[i + 2] == 1 {
                // startcode, so we must be past the end
                length = i;
            }
            break;
        }
        i += 2;
    }

    if i >= length.saturating_sub(1) && small_padding {
        // no escaped 0
        let raw = src[..length].to_vec();
        return (raw, length as i32, length as i32, length as i32);
    } else if i > length {
        i = length;
    }

    let mut dst: Vec<u8> = Vec::with_capacity(length + AV_INPUT_BUFFER_PADDING_SIZE);
    dst.extend_from_slice(&src[..i]);
    let mut si = i;
    let mut hit_start_code = false;
    while si + 2 < length {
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
                // skipped_bytes_pos is NULL in this port
                continue;
            } else {
                // next start code: goto nsc (skips the trailing copy loop)
                hit_start_code = true;
                break;
            }
        }
        dst.push(src[si]);
        si += 1;
    }
    if !hit_start_code {
        while si < length {
            dst.push(src[si]);
            si += 1;
        }
    }
    // nsc: memset(dst + di, 0, AV_INPUT_BUFFER_PADDING_SIZE)
    let di = dst.len();
    dst.resize(di + AV_INPUT_BUFFER_PADDING_SIZE, 0);

    (dst, di as i32, si as i32, si as i32)
}

/// `get_bit_length` (h2645_parse.c).  `orig_size` is `nal->size` (the RBSP
/// size before trailing-zero trimming).
fn get_bit_length(
    data: &[u8],
    orig_size: i32,
    min_size: i32,
    skip_trailing_zeros: bool,
) -> i32 {
    let mut size = orig_size;
    let mut trailing_padding = 0i32;

    while skip_trailing_zeros && size > 0 && data[(size - 1) as usize] == 0 {
        size -= 1;
    }

    if size == 0 {
        return 0;
    }

    if size <= min_size {
        if orig_size < min_size {
            return AVERROR_INVALIDDATA;
        }
        size = min_size;
    } else {
        let v = data[(size - 1) as usize];
        // remove the stop bit and following trailing zeros, or nothing for
        // damaged bitstreams
        if v != 0 {
            trailing_padding = v.trailing_zeros() as i32 + 1;
        }
    }

    if size > i32::MAX / 8 {
        return AVERROR_ERANGE;
    }
    size * 8 - trailing_padding
}

/// `h264_parse_nal_header` (h2645_parse.c).  Returns `(type, ref_idc, ret)`.
fn h264_parse_nal_header(gb: &mut BitReader<'_>) -> (i32, i32, i32) {
    if gb.get_bits1() != 0 {
        return (0, 0, AVERROR_INVALIDDATA);
    }
    let ref_idc = gb.get_bits(2) as i32;
    let type_ = gb.get_bits(5) as i32;
    (type_, ref_idc, 0)
}

/// `ff_h2645_packet_split` (h2645_parse.c), H.264 path only.
fn h2645_packet_split(
    pkt: &mut H2645Packet,
    buf: &[u8],
    length: i32,
    logctx: Option<&OptObject>,
    nal_length_size: i32,
    codec_id: i32,
    flags: i32,
) -> i32 {
    let length_usize = length.max(0) as usize;
    let buf = &buf[..length_usize.min(buf.len())];
    let mut bc_pos = 0usize;
    let mut next_avc: i64 = if flags & H2645_FLAG_IS_NALFF != 0 {
        0
    } else {
        length as i64
    };
    pkt.nals.clear();

    while buf.len() - bc_pos >= 4 {
        let extract_length;
        let mut skip_trailing_zeros = true;

        if bc_pos as i64 == next_avc {
            let left = (buf.len() - bc_pos) as i32;
            extract_length = get_nalsize(nal_length_size, &buf[bc_pos..], left, logctx);
            if extract_length < 0 {
                return extract_length;
            }
            bc_pos = (bc_pos + nal_length_size as usize).min(buf.len());
            next_avc = bc_pos as i64 + extract_length as i64;
        } else {
            if bc_pos as i64 > next_avc {
                av_log(
                    logctx,
                    AV_LOG_WARNING,
                    "Exceeded next NALFF position, re-syncing.\n",
                );
            }

            // search start code
            let cur = &buf[bc_pos..];
            let remaining = (next_avc - bc_pos as i64).max(0) as usize;
            let buf_index = find_next_start_code(cur, remaining);
            bc_pos = (bc_pos + buf_index).min(buf.len());

            if buf.len() - bc_pos == 0 {
                if !pkt.nals.is_empty() {
                    // No more start codes: we discarded some irrelevant
                    // bytes at the end of the packet.
                    return 0;
                }
                av_log(logctx, AV_LOG_ERROR, "No start code is found.\n");
                return AVERROR_INVALIDDATA;
            }

            let left = (buf.len() - bc_pos) as i64;
            extract_length = left.min(next_avc - bc_pos as i64) as i32;

            if bc_pos as i64 >= next_avc {
                // skip to the start of the next NAL
                bc_pos = buf.len();
                continue;
            }
        }

        let start = bc_pos;
        let (data, rbsp_size, raw_size, consumed) =
            extract_rbsp(&buf[start..], extract_length, flags & H2645_FLAG_SMALL_PADDING != 0);
        if consumed < 0 {
            return consumed;
        }

        if flags & H2645_FLAG_IS_NALFF != 0 && extract_length != consumed && extract_length != 0 {
            av_log(
                logctx,
                AV_LOG_DEBUG,
                &format!(
                    "NALFF: Consumed only {} bytes instead of {}\n",
                    consumed, extract_length
                ),
            );
        }

        bc_pos = (bc_pos + consumed as usize).min(buf.len());

        // see commit 3566042a0
        if buf.len() - bc_pos >= 4 && rb32(buf, bc_pos) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        let size_bits = get_bit_length(
            &data,
            rbsp_size,
            1 + i32::from(codec_id == AV_CODEC_ID_HEVC),
            skip_trailing_zeros,
        );

        if rbsp_size <= 0 || size_bits <= 0 {
            continue;
        }

        // init_get_bits(&nal->gb, nal->data, nal->size_bits)
        let mut gb = BitReader::new(&data, size_bits);

        // Reset type in case it contains a stale value from a previously
        // parsed NAL
        let (type_, ref_idc, ret) = h264_parse_nal_header(&mut gb);
        if ret < 0 {
            av_log(
                logctx,
                AV_LOG_WARNING,
                &format!(
                    "Failed to parse header of NALU (type {}): \"{}\". Skipping NALU.\n",
                    type_,
                    rustmpeg_util::error::av_err2str(ret)
                ),
            );
            continue;
        }

        let raw_data = buf[start..(start + raw_size as usize).min(buf.len())].to_vec();
        pkt.nals.push(H2645Nal {
            data,
            raw_data,
            raw_size,
            size_bits,
            type_,
            ref_idc,
        });
    }

    0
}

/// `AV_RB32` over a zero-padded buffer.
fn rb32(data: &[u8], pos: usize) -> u32 {
    (rb8(data, pos) as u32) << 24
        | (rb8(data, pos + 1) as u32) << 16
        | (rb8(data, pos + 2) as u32) << 8
        | rb8(data, pos + 3) as u32
}

// ===========================================================================
// Private SPS/PPS/VUI decoders — h264_ps.c / h2645_vui.c
// ===========================================================================

/// `av_image_check_size` (libavutil/imgutils.c) — the
/// `av_image_check_size2(w, h, INT64_MAX, AV_PIX_FMT_NONE, 0, log_ctx)`
/// wrapper.  `AV_PIX_FMT_NONE` makes `av_image_get_linesize` return
/// `AVERROR(EINVAL)`, so `stride = 8*w + 128*8`.
fn av_image_check_size(w: i32, h: i32, logctx: Option<&OptObject>) -> i32 {
    let w = w as u32;
    let h = h as u32;
    let stride = 8i64 * w as i64 + 128 * 8;

    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i32::MAX as i64
        || stride * (h as i64 + 128) >= i32::MAX as i64
    {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("Picture size {}x{} is invalid\n", w, h),
        );
        return AVERROR_EINVAL;
    }
    0
}

/// `av_color_primaries_name` validity (libavutil/pixdesc.c): the name table
/// has entries for 0..=13 and 22 (`AVCOL_PRI_EBU3213`); 8-bit VUI values can
/// never reach the extension range.
fn color_primaries_valid(v: i32) -> bool {
    (0..=13).contains(&v) || v == 22
}

/// `av_color_transfer_name` validity (libavutil/pixdesc.c): entries 0..=18.
fn color_transfer_valid(v: i32) -> bool {
    (0..=18).contains(&v)
}

/// `av_color_space_name` validity (libavutil/pixdesc.c): entries 0..=17.
fn color_space_valid(v: i32) -> bool {
    (0..=17).contains(&v)
}

/// `ff_h2645_decode_common_vui_params` (h2645_vui.c).
fn decode_common_vui_params(
    gb: &mut BitReader<'_>,
    vui: &mut H2645Vui,
    logctx: Option<&OptObject>,
) {
    av_log(logctx, AV_LOG_DEBUG, "Decoding VUI\n");

    vui.aspect_ratio_info_present_flag = gb.get_bits1() as i32;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as i32;
        if vui.aspect_ratio_idc < PIXEL_ASPECT.len() as i32 {
            let (num, den) = PIXEL_ASPECT[vui.aspect_ratio_idc as usize];
            vui.sar = AVRational::new(num, den);
        } else if vui.aspect_ratio_idc == EXTENDED_SAR {
            vui.sar.num = gb.get_bits(16) as i32;
            vui.sar.den = gb.get_bits(16) as i32;
            if vui.sar.num == 0 || vui.sar.den == 0 {
                av_log(
                    logctx,
                    AV_LOG_WARNING,
                    &format!(
                        "Invalid SAR {}/{} in bitstream, treating as unspecified.\n",
                        vui.sar.num, vui.sar.den
                    ),
                );
                vui.sar = AVRational::new(0, 1);
            }
        } else {
            av_log(
                logctx,
                AV_LOG_WARNING,
                &format!("Unknown SAR index: {}.\n", vui.aspect_ratio_idc),
            );
        }
    } else {
        vui.sar = AVRational::new(0, 1);
    }

    vui.overscan_info_present_flag = gb.get_bits1() as i32;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = gb.get_bits1() as i32;
    }

    vui.video_signal_type_present_flag = gb.get_bits1() as i32;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = gb.get_bits(3) as i32;
        vui.video_full_range_flag = gb.get_bits1() as i32;
        vui.colour_description_present_flag = gb.get_bits1() as i32;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = gb.get_bits(8) as i32;
            vui.transfer_characteristics = gb.get_bits(8) as i32;
            vui.matrix_coeffs = gb.get_bits(8) as i32;

            // Set invalid values to "unspecified"
            if vui.colour_primaries == AVCOL_PRI_RESERVED0
                || vui.colour_primaries == AVCOL_PRI_RESERVED
                || !color_primaries_valid(vui.colour_primaries)
            {
                vui.colour_primaries = 2; // AVCOL_PRI_UNSPECIFIED
            }
            if vui.transfer_characteristics == AVCOL_TRC_RESERVED0
                || vui.transfer_characteristics == AVCOL_TRC_RESERVED
                || !color_transfer_valid(vui.transfer_characteristics)
            {
                vui.transfer_characteristics = 2; // AVCOL_TRC_UNSPECIFIED
            }
            if vui.matrix_coeffs == AVCOL_SPC_RESERVED
                || !color_space_valid(vui.matrix_coeffs)
            {
                vui.matrix_coeffs = AVCOL_SPC_UNSPECIFIED;
            }
        }
    }

    vui.chroma_loc_info_present_flag = gb.get_bits1() as i32;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = gb.get_ue_golomb_31();
        vui.chroma_sample_loc_type_bottom_field = gb.get_ue_golomb_31();
        if vui.chroma_sample_loc_type_top_field as u32 <= 5 {
            vui.chroma_location = vui.chroma_sample_loc_type_top_field + 1;
        } else {
            vui.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
        }
    } else {
        vui.chroma_location = AVCHROMA_LOC_LEFT;
    }
}

/// `decode_hrd_parameters` (h264_ps.c).
fn decode_hrd_parameters(
    gb: &mut BitReader<'_>,
    logctx: Option<&OptObject>,
    sps: &mut Sps,
) -> i32 {
    let cpb_count = gb.get_ue_golomb_31() + 1;

    if cpb_count as u32 > 32 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("cpb_count {} invalid\n", cpb_count),
        );
        return AVERROR_INVALIDDATA;
    }

    sps.cpr_flag = 0;
    sps.bit_rate_scale = gb.get_bits(4) as i32;
    gb.get_bits(4); /* cpb_size_scale */
    for i in 0..cpb_count as usize {
        sps.bit_rate_value[i] = gb.get_ue_golomb_long() + 1; /* bit_rate_value_minus1 + 1 */
        sps.cpb_size_value[i] = gb.get_ue_golomb_long() + 1; /* cpb_size_value_minus1 + 1 */
        sps.cpr_flag |= gb.get_bits1() << i;
    }
    sps.initial_cpb_removal_delay_length = gb.get_bits(5) as i32 + 1;
    sps.cpb_removal_delay_length = gb.get_bits(5) as i32 + 1;
    sps.dpb_output_delay_length = gb.get_bits(5) as i32 + 1;
    sps.time_offset_length = gb.get_bits(5) as i32;
    sps.cpb_cnt = cpb_count;
    0
}

/// `decode_vui_parameters` (h264_ps.c).
fn decode_vui_parameters(
    gb: &mut BitReader<'_>,
    avctx: &H264Avctx,
    sps: &mut Sps,
    logctx: Option<&OptObject>,
) -> i32 {
    let _ = avctx;
    decode_common_vui_params(gb, &mut sps.vui, logctx);

    if gb.show_bits1() != 0 && gb.get_bits_left() < 10 {
        av_log(
            logctx,
            AV_LOG_WARNING,
            &format!("Truncated VUI ({})\n", gb.get_bits_left()),
        );
        return 0;
    }

    sps.timing_info_present_flag = gb.get_bits1() as i32;
    if sps.timing_info_present_flag != 0 {
        let num_units_in_tick = gb.get_bits_long(32);
        let time_scale = gb.get_bits_long(32);
        if num_units_in_tick == 0 || time_scale == 0 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!(
                    "time_scale/num_units_in_tick invalid or unsupported ({}/{})\n",
                    time_scale, num_units_in_tick
                ),
            );
            sps.timing_info_present_flag = 0;
        } else {
            sps.num_units_in_tick = num_units_in_tick;
            sps.time_scale = time_scale;
        }
        sps.fixed_frame_rate_flag = gb.get_bits1() as i32;
    }

    sps.nal_hrd_parameters_present_flag = gb.get_bits1() as i32;
    if sps.nal_hrd_parameters_present_flag != 0
        && decode_hrd_parameters(gb, logctx, sps) < 0
    {
        return AVERROR_INVALIDDATA;
    }
    sps.vcl_hrd_parameters_present_flag = gb.get_bits1() as i32;
    if sps.vcl_hrd_parameters_present_flag != 0
        && decode_hrd_parameters(gb, logctx, sps) < 0
    {
        return AVERROR_INVALIDDATA;
    }
    if sps.nal_hrd_parameters_present_flag != 0 || sps.vcl_hrd_parameters_present_flag != 0 {
        gb.get_bits1(); /* low_delay_hrd_flag */
    }
    sps.pic_struct_present_flag = gb.get_bits1() as i32;
    if gb.get_bits_left() == 0 {
        return 0;
    }
    sps.bitstream_restriction_flag = gb.get_bits1() as i32;
    if sps.bitstream_restriction_flag != 0 {
        gb.get_bits1(); /* motion_vectors_over_pic_boundaries_flag */
        gb.get_ue_golomb_31(); /* max_bytes_per_pic_denom */
        gb.get_ue_golomb_31(); /* max_bits_per_mb_denom */
        gb.get_ue_golomb_31(); /* log2_max_mv_length_horizontal */
        gb.get_ue_golomb_31(); /* log2_max_mv_length_vertical */
        sps.num_reorder_frames = gb.get_ue_golomb_31();
        sps.max_dec_frame_buffering = gb.get_ue_golomb_31();

        if gb.get_bits_left() < 0 {
            sps.num_reorder_frames = 0;
            sps.bitstream_restriction_flag = 0;
        }

        if sps.num_reorder_frames as u32 > 16 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!(
                    "Clipping illegal num_reorder_frames {}\n",
                    sps.num_reorder_frames
                ),
            );
            sps.num_reorder_frames = 16;
            return AVERROR_INVALIDDATA;
        }
    }

    0
}

/// `decode_scaling_list` (h264_ps.c).
#[allow(clippy::too_many_arguments)]
fn decode_scaling_list(
    gb: &mut BitReader<'_>,
    factors: &mut [u8],
    size: usize,
    jvt_list: &[u8],
    fallback_list: &[u8],
    mask: &mut u16,
    pos: u32,
) -> i32 {
    let mut last = 8i32;
    let mut next = 8i32;
    let scan: &[u8] = if size == 16 { &ZIGZAG_SCAN } else { &ZIGZAG_DIRECT };
    let seq_scaling_list_present_flag = gb.get_bits1();
    *mask |= (seq_scaling_list_present_flag as u16) << pos;
    if seq_scaling_list_present_flag == 0 {
        /* matrix not written, we use the predicted one */
        factors[..size].copy_from_slice(&fallback_list[..size]);
    } else {
        for i in 0..size {
            if next != 0 {
                let v = gb.get_se_golomb();
                if !(-128..=127).contains(&v) {
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        &format!("delta scale {} is invalid\n", v),
                    );
                    return AVERROR_INVALIDDATA;
                }
                next = (last + v) & 0xff;
            }
            if i == 0 && next == 0 {
                /* matrix not written, we use the preset one */
                factors[..size].copy_from_slice(&jvt_list[..size]);
                break;
            }
            let v = if next != 0 { next } else { last };
            factors[scan[i] as usize] = v as u8;
            last = v as u8 as i32;
        }
    }
    0
}

/// `decode_scaling_matrices` (h264_ps.c).
///
/// The four fallback matrices are passed in by value (the caller computes
/// them from the SPS when `!is_sps`); each list is decoded into a temporary
/// and copied back so the Rust borrow checker sees disjoint access.  The C
/// code passes distinct matrices as destination and fallback, so the bytes
/// are identical.
#[allow(clippy::too_many_arguments)]
fn decode_scaling_matrices(
    gb: &mut BitReader<'_>,
    is_sps: bool,
    present_flag: i32,
    fallback4_0: &[u8; 16],
    fallback4_1: &[u8; 16],
    fallback8_0: &[u8; 64],
    fallback8_1: &[u8; 64],
    sps_chroma_format_idc: i32,
    pps_transform_8x8_mode: i32,
    mask: &mut u16,
    scaling_matrix4: &mut [[u8; 16]; 6],
    scaling_matrix8: &mut [[u8; 64]; 6],
) -> i32 {
    let mut ret = 0;
    *mask = 0;
    if present_flag != 0 {
        let mut t = [0u8; 16];
        ret |= decode_scaling_list(gb, &mut t, 16, &DEFAULT_SCALING4[0], fallback4_0, mask, 0);
        scaling_matrix4[0].copy_from_slice(&t); // Intra, Y
        let mut t = [0u8; 16];
        ret |= decode_scaling_list(gb, &mut t, 16, &DEFAULT_SCALING4[0], &scaling_matrix4[0], mask, 1);
        scaling_matrix4[1].copy_from_slice(&t); // Intra, Cr
        let mut t = [0u8; 16];
        ret |= decode_scaling_list(gb, &mut t, 16, &DEFAULT_SCALING4[0], &scaling_matrix4[1], mask, 2);
        scaling_matrix4[2].copy_from_slice(&t); // Intra, Cb
        let mut t = [0u8; 16];
        ret |= decode_scaling_list(gb, &mut t, 16, &DEFAULT_SCALING4[1], fallback4_1, mask, 3);
        scaling_matrix4[3].copy_from_slice(&t); // Inter, Y
        let mut t = [0u8; 16];
        ret |= decode_scaling_list(gb, &mut t, 16, &DEFAULT_SCALING4[1], &scaling_matrix4[3], mask, 4);
        scaling_matrix4[4].copy_from_slice(&t); // Inter, Cr
        let mut t = [0u8; 16];
        ret |= decode_scaling_list(gb, &mut t, 16, &DEFAULT_SCALING4[1], &scaling_matrix4[4], mask, 5);
        scaling_matrix4[5].copy_from_slice(&t); // Inter, Cb
        if is_sps || pps_transform_8x8_mode != 0 {
            let mut t = [0u8; 64];
            ret |= decode_scaling_list(gb, &mut t, 64, &DEFAULT_SCALING8[0], fallback8_0, mask, 6);
            scaling_matrix8[0].copy_from_slice(&t); // Intra, Y
            let mut t = [0u8; 64];
            ret |= decode_scaling_list(gb, &mut t, 64, &DEFAULT_SCALING8[1], fallback8_1, mask, 7);
            scaling_matrix8[3].copy_from_slice(&t); // Inter, Y
            if sps_chroma_format_idc == 3 {
                let mut t = [0u8; 64];
                ret |= decode_scaling_list(gb, &mut t, 64, &DEFAULT_SCALING8[0], &scaling_matrix8[0], mask, 8);
                scaling_matrix8[1].copy_from_slice(&t); // Intra, Cr
                let mut t = [0u8; 64];
                ret |= decode_scaling_list(gb, &mut t, 64, &DEFAULT_SCALING8[1], &scaling_matrix8[3], mask, 9);
                scaling_matrix8[4].copy_from_slice(&t); // Inter, Cr
                let mut t = [0u8; 64];
                ret |= decode_scaling_list(gb, &mut t, 64, &DEFAULT_SCALING8[0], &scaling_matrix8[1], mask, 10);
                scaling_matrix8[2].copy_from_slice(&t); // Intra, Cb
                let mut t = [0u8; 64];
                ret |= decode_scaling_list(gb, &mut t, 64, &DEFAULT_SCALING8[1], &scaling_matrix8[4], mask, 11);
                scaling_matrix8[5].copy_from_slice(&t); // Inter, Cb
            }
        }
        if ret == 0 {
            ret = i32::from(is_sps);
        }
    }

    ret
}

/// `ff_h264_decode_seq_parameter_set` (h264_ps.c).
fn decode_seq_parameter_set(
    gb: &mut BitReader<'_>,
    avctx: &H264Avctx,
    ps: &mut H264ParamSets,
    ignore_truncation: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let mut sps = Sps::default();
    let mut ret;

    sps.data_size = gb.get_bits_bytesize(true) as usize;
    if sps.data_size > sps.data.len() {
        av_log(logctx, AV_LOG_DEBUG, "Truncating likely oversized SPS\n");
        sps.data_size = sps.data.len();
    }
    let n = sps.data_size.min(gb.buffer().len());
    sps.data[..n].copy_from_slice(&gb.buffer()[..n]);

    // Re-add the removed stop bit (may be used by hwaccels).
    if gb.size_in_bits & 7 == 0 && sps.data_size < sps.data.len() {
        sps.data[sps.data_size] = 0x80;
        sps.data_size += 1;
    }

    let profile_idc = gb.get_bits(8) as i32;
    let mut constraint_set_flags = 0i32;
    constraint_set_flags |= (gb.get_bits1() as i32) << 0; // constraint_set0_flag
    constraint_set_flags |= (gb.get_bits1() as i32) << 1; // constraint_set1_flag
    constraint_set_flags |= (gb.get_bits1() as i32) << 2; // constraint_set2_flag
    constraint_set_flags |= (gb.get_bits1() as i32) << 3; // constraint_set3_flag
    constraint_set_flags |= (gb.get_bits1() as i32) << 4; // constraint_set4_flag
    constraint_set_flags |= (gb.get_bits1() as i32) << 5; // constraint_set5_flag
    gb.skip_bits(2); // reserved_zero_2bits
    let level_idc = gb.get_bits(8) as i32;
    let sps_id = gb.get_ue_golomb_31() as u32;

    if sps_id >= MAX_SPS_COUNT as u32 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("sps_id {} out of range\n", sps_id),
        );
        return AVERROR_INVALIDDATA;
    }

    sps.sps_id = sps_id;
    sps.time_offset_length = 24;
    sps.profile_idc = profile_idc;
    sps.constraint_set_flags = constraint_set_flags;
    sps.level_idc = level_idc;
    sps.vui.video_full_range_flag = -1;

    sps.scaling_matrix4 = [[16; 16]; 6];
    sps.scaling_matrix8 = [[16; 64]; 6];
    sps.scaling_matrix_present = 0;
    sps.vui.matrix_coeffs = AVCOL_SPC_UNSPECIFIED;

    if profile_idc == 100
        || profile_idc == 110
        || profile_idc == 122
        || profile_idc == 244
        || profile_idc == 44
        || profile_idc == 83
        || profile_idc == 86
        || profile_idc == 118
        || profile_idc == 128
        || profile_idc == 138
        || profile_idc == 144
    {
        sps.chroma_format_idc = gb.get_ue_golomb_31();
        if sps.chroma_format_idc as u32 > 3 {
            avpriv_request_sample(
                logctx,
                &format!("chroma_format_idc {}", sps.chroma_format_idc),
            );
            return AVERROR_INVALIDDATA;
        } else if sps.chroma_format_idc == 3 {
            sps.residual_color_transform_flag = gb.get_bits1() as i32;
            if sps.residual_color_transform_flag != 0 {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    "separate color planes are not supported\n",
                );
                return AVERROR_INVALIDDATA;
            }
        }
        sps.bit_depth_luma = gb.get_ue_golomb_31() + 8;
        sps.bit_depth_chroma = gb.get_ue_golomb_31() + 8;
        if sps.bit_depth_chroma != sps.bit_depth_luma {
            avpriv_request_sample(
                logctx,
                "Different chroma and luma bit depth",
            );
            return AVERROR_INVALIDDATA;
        }
        if !(8..=14).contains(&sps.bit_depth_luma) || !(8..=14).contains(&sps.bit_depth_chroma) {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!(
                    "illegal bit depth value ({}, {})\n",
                    sps.bit_depth_luma, sps.bit_depth_chroma
                ),
            );
            return AVERROR_INVALIDDATA;
        }
        sps.transform_bypass = gb.get_bits1() as i32;
        let present_flag = gb.get_bits1() as i32;
        ret = decode_scaling_matrices(
            gb,
            true,
            present_flag,
            &DEFAULT_SCALING4[0],
            &DEFAULT_SCALING4[1],
            &DEFAULT_SCALING8[0],
            &DEFAULT_SCALING8[1],
            sps.chroma_format_idc,
            0,
            &mut sps.scaling_matrix_present_mask,
            &mut sps.scaling_matrix4,
            &mut sps.scaling_matrix8,
        );
        if ret < 0 {
            return AVERROR_INVALIDDATA;
        }
        sps.scaling_matrix_present |= ret;
    } else {
        sps.chroma_format_idc = 1;
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
    }

    let log2_max_frame_num_minus4 = gb.get_ue_golomb_31();
    if log2_max_frame_num_minus4 < MIN_LOG2_MAX_FRAME_NUM - 4
        || log2_max_frame_num_minus4 > MAX_LOG2_MAX_FRAME_NUM - 4
    {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!(
                "log2_max_frame_num_minus4 out of range (0-12): {}\n",
                log2_max_frame_num_minus4
            ),
        );
        return AVERROR_INVALIDDATA;
    }
    sps.log2_max_frame_num = log2_max_frame_num_minus4 + 4;

    sps.poc_type = gb.get_ue_golomb_31();

    if sps.poc_type == 0 {
        let t = gb.get_ue_golomb_31() as u32;
        if t > 12 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!("log2_max_poc_lsb ({}) is out of range\n", t),
            );
            return AVERROR_INVALIDDATA;
        }
        sps.log2_max_poc_lsb = t as i32 + 4;
    } else if sps.poc_type == 1 {
        sps.delta_pic_order_always_zero_flag = gb.get_bits1() as i32;
        sps.offset_for_non_ref_pic = gb.get_se_golomb_long();
        sps.offset_for_top_to_bottom_field = gb.get_se_golomb_long();

        if sps.offset_for_non_ref_pic == i32::MIN
            || sps.offset_for_top_to_bottom_field == i32::MIN
        {
            av_log(
                logctx,
                AV_LOG_ERROR,
                "offset_for_non_ref_pic or offset_for_top_to_bottom_field is out of range\n",
            );
            return AVERROR_INVALIDDATA;
        }

        sps.poc_cycle_length = gb.get_ue_golomb();

        if sps.poc_cycle_length as u32 >= 256 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!("poc_cycle_length overflow {}\n", sps.poc_cycle_length),
            );
            return AVERROR_INVALIDDATA;
        }

        for i in 0..sps.poc_cycle_length as usize {
            sps.offset_for_ref_frame[i] = gb.get_se_golomb_long();
            if sps.offset_for_ref_frame[i] == i32::MIN {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    "offset_for_ref_frame is out of range\n",
                );
                return AVERROR_INVALIDDATA;
            }
        }
    } else if sps.poc_type != 2 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("illegal POC type {}\n", sps.poc_type),
        );
        return AVERROR_INVALIDDATA;
    }

    sps.ref_frame_count = gb.get_ue_golomb_31();
    if avctx.codec_tag == rustmpeg_util::error::mktag(b'S', b'M', b'V', b'2') as u32 {
        sps.ref_frame_count = ff_max(2, sps.ref_frame_count);
    }
    if sps.ref_frame_count > H264_MAX_DPB_FRAMES {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("too many reference frames {}\n", sps.ref_frame_count),
        );
        return AVERROR_INVALIDDATA;
    }
    sps.gaps_in_frame_num_allowed_flag = gb.get_bits1() as i32;
    sps.mb_width = gb.get_ue_golomb() + 1;
    sps.mb_height = gb.get_ue_golomb() + 1;

    sps.frame_mbs_only_flag = gb.get_bits1() as i32;

    if sps.mb_height as u32 >= i32::MAX as u32 / 2 {
        av_log(logctx, AV_LOG_ERROR, "height overflow\n");
        return AVERROR_INVALIDDATA;
    }
    sps.mb_height = sps.mb_height.wrapping_mul(2 - sps.frame_mbs_only_flag);

    if sps.frame_mbs_only_flag == 0 {
        sps.mb_aff = gb.get_bits1() as i32;
    } else {
        sps.mb_aff = 0;
    }

    if sps.mb_width as u32 >= i32::MAX as u32 / 16
        || sps.mb_height as u32 >= i32::MAX as u32 / 16
        || av_image_check_size(16 * sps.mb_width, 16 * sps.mb_height, logctx) != 0
    {
        av_log(logctx, AV_LOG_ERROR, "mb_width/height overflow\n");
        return AVERROR_INVALIDDATA;
    }

    sps.direct_8x8_inference_flag = gb.get_bits1() as i32;

    sps.crop = gb.get_bits1() as i32;
    if sps.crop != 0 {
        let crop_left = gb.get_ue_golomb() as u32;
        let crop_right = gb.get_ue_golomb() as u32;
        let crop_top = gb.get_ue_golomb() as u32;
        let crop_bottom = gb.get_ue_golomb() as u32;
        let width = 16 * sps.mb_width;
        let height = 16 * sps.mb_height;

        if avctx.flags2 & AV_CODEC_FLAG2_IGNORE_CROP != 0 {
            av_log(
                logctx,
                AV_LOG_DEBUG,
                &format!(
                    "discarding sps cropping, original values are l:{} r:{} t:{} b:{}\n",
                    crop_left, crop_right, crop_top, crop_bottom
                ),
            );
            sps.crop_left = 0;
            sps.crop_right = 0;
            sps.crop_top = 0;
            sps.crop_bottom = 0;
        } else {
            let vsub = i32::from(sps.chroma_format_idc == 1);
            let hsub = i32::from(sps.chroma_format_idc == 1 || sps.chroma_format_idc == 2);
            let step_x = 1 << hsub;
            let step_y = (2 - sps.frame_mbs_only_flag) << vsub;

            if crop_left > i32::MAX as u32 / 4 / step_x as u32
                || crop_right > i32::MAX as u32 / 4 / step_x as u32
                || crop_top > i32::MAX as u32 / 4 / step_y as u32
                || crop_bottom > i32::MAX as u32 / 4 / step_y as u32
                || (crop_left + crop_right) * step_x as u32 >= width as u32
                || (crop_top + crop_bottom) * step_y as u32 >= height as u32
            {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!(
                        "crop values invalid {} {} {} {} / {} {}\n",
                        crop_left, crop_right, crop_top, crop_bottom, width, height
                    ),
                );
                return AVERROR_INVALIDDATA;
            }

            sps.crop_left = crop_left * step_x as u32;
            sps.crop_right = crop_right * step_x as u32;
            sps.crop_top = crop_top * step_y as u32;
            sps.crop_bottom = crop_bottom * step_y as u32;
        }
    } else {
        sps.crop_left = 0;
        sps.crop_right = 0;
        sps.crop_top = 0;
        sps.crop_bottom = 0;
        sps.crop = 0;
    }

    /* SPS is zero-initialized; set the default unspecified SAR here so
     * ff_set_sar() gets {0,1} when VUI is absent. */
    sps.vui.sar = AVRational::new(0, 1);

    sps.vui_parameters_present_flag = gb.get_bits1() as i32;
    if sps.vui_parameters_present_flag != 0 {
        ret = decode_vui_parameters(gb, avctx, &mut sps, logctx);
        if ret < 0 {
            return AVERROR_INVALIDDATA;
        }
    }

    if gb.get_bits_left() < 0 {
        av_log_once(
            logctx,
            if ignore_truncation != 0 { AV_LOG_WARNING } else { AV_LOG_ERROR },
            AV_LOG_DEBUG,
            &mut ps.overread_warning_printed[sps.vui_parameters_present_flag as usize],
            &format!(
                "Overread {} by {} bits\n",
                if sps.vui_parameters_present_flag != 0 { "VUI" } else { "SPS" },
                -gb.get_bits_left()
            ),
        );
        if ignore_truncation == 0 {
            return AVERROR_INVALIDDATA;
        }
    }

    /* if the maximum delay is not stored in the SPS, derive it based on the
     * level */
    if sps.bitstream_restriction_flag == 0
        && (sps.ref_frame_count != 0 || avctx.strict_std_compliance >= FF_COMPLIANCE_STRICT)
    {
        sps.num_reorder_frames = H264_MAX_DPB_FRAMES - 1;
        for &(level, dpb_mbs) in LEVEL_MAX_DPB_MBS.iter() {
            if level == sps.level_idc {
                sps.num_reorder_frames = ff_min(
                    dpb_mbs / (sps.mb_width * sps.mb_height),
                    sps.num_reorder_frames,
                );
                break;
            }
        }
    }

    /* check if this is a repeat of an already parsed SPS, then keep the
     * original one.  otherwise drop all PPSes that depend on it */
    if let Some(existing) = &ps.sps_list[sps_id as usize] {
        if existing.as_ref() == &sps {
            return 0;
        }
    }
    ps.sps_list[sps_id as usize] = Some(Box::new(sps));

    0
}

/// `more_rbsp_data_in_pps` (h264_ps.c).
fn more_rbsp_data_in_pps(sps: &Sps, logctx: Option<&OptObject>) -> bool {
    let profile_idc = sps.profile_idc;

    if (profile_idc == 66 || profile_idc == 77 || profile_idc == 88)
        && sps.constraint_set_flags & 7 != 0
    {
        av_log(
            logctx,
            AV_LOG_VERBOSE,
            "Current profile doesn't provide more RBSP data in PPS, skipping\n",
        );
        return false;
    }

    true
}

/// `ff_h264_decode_picture_parameter_set` (h264_ps.c).
fn decode_picture_parameter_set(
    gb: &mut BitReader<'_>,
    _avctx: &H264Avctx,
    ps: &mut H264ParamSets,
    bit_length: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let pps_id = gb.get_ue_golomb() as u32;
    if pps_id >= MAX_PPS_COUNT as u32 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("pps_id {} out of range\n", pps_id),
        );
        return AVERROR_INVALIDDATA;
    }

    let mut pps = Pps::default();

    pps.data_size = gb.get_bits_bytesize(true) as usize;
    if pps.data_size > pps.data.len() {
        av_log(
            logctx,
            AV_LOG_DEBUG,
            &format!(
                "Truncating likely oversized PPS ({} > {})\n",
                pps.data_size,
                pps.data.len()
            ),
        );
        pps.data_size = pps.data.len();
    }
    let n = pps.data_size.min(gb.buffer().len());
    pps.data[..n].copy_from_slice(&gb.buffer()[..n]);

    // Re-add the removed stop bit (may be used by hwaccels).
    if bit_length & 7 == 0 && pps.data_size < pps.data.len() {
        pps.data[pps.data_size] = 0x80;
        pps.data_size += 1;
    }

    pps.pps_id = pps_id;
    pps.sps_id = gb.get_ue_golomb_31() as u32;
    if pps.sps_id >= MAX_SPS_COUNT as u32 || ps.sps_list[pps.sps_id as usize].is_none() {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("sps_id {} out of range\n", pps.sps_id),
        );
        return AVERROR_INVALIDDATA;
    }
    // The C code holds a RefStruct reference to the SPS; clone it so the
    // borrow of `ps` ends before `ps.pps_list` is written.
    let sps = ps.sps_list[pps.sps_id as usize].as_ref().unwrap().clone();

    if sps.bit_depth_luma > 14 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("Invalid luma bit depth={}\n", sps.bit_depth_luma),
        );
        return AVERROR_INVALIDDATA;
    } else if sps.bit_depth_luma == 11 || sps.bit_depth_luma == 13 {
        avpriv_report_missing_feature(
            logctx,
            &format!("Unimplemented luma bit depth={}", sps.bit_depth_luma),
        );
        return AVERROR_PATCHWELCOME;
    }

    pps.cabac = gb.get_bits1() as i32;
    pps.pic_order_present = gb.get_bits1() as i32;
    pps.slice_group_count = gb.get_ue_golomb() + 1;
    if pps.slice_group_count > 1 {
        pps.mb_slice_group_map_type = gb.get_ue_golomb();
        avpriv_report_missing_feature(logctx, "FMO");
        return AVERROR_PATCHWELCOME;
    }
    pps.ref_count[0] = gb.get_ue_golomb().wrapping_add(1) as u32;
    pps.ref_count[1] = gb.get_ue_golomb().wrapping_add(1) as u32;
    if pps.ref_count[0].wrapping_sub(1) > 32 - 1 || pps.ref_count[1].wrapping_sub(1) > 32 - 1 {
        av_log(
            logctx,
            AV_LOG_ERROR,
            "reference overflow (pps)\n",
        );
        return AVERROR_INVALIDDATA;
    }

    let qp_bd_offset = 6 * (sps.bit_depth_luma - 8);

    pps.weighted_pred = gb.get_bits1() as i32;
    pps.weighted_bipred_idc = gb.get_bits(2) as i32;
    pps.init_qp = gb.get_se_golomb().wrapping_add(26).wrapping_add(qp_bd_offset);
    pps.init_qs = gb.get_se_golomb().wrapping_add(26).wrapping_add(qp_bd_offset);
    pps.chroma_qp_index_offset[0] = gb.get_se_golomb();
    if pps.chroma_qp_index_offset[0] < -12 || pps.chroma_qp_index_offset[0] > 12 {
        return AVERROR_INVALIDDATA;
    }

    pps.deblocking_filter_parameters_present = gb.get_bits1() as i32;
    pps.constrained_intra_pred = gb.get_bits1() as i32;
    pps.redundant_pic_cnt_present = gb.get_bits1() as i32;

    pps.transform_8x8_mode = 0;
    pps.scaling_matrix4 = sps.scaling_matrix4;
    pps.scaling_matrix8 = sps.scaling_matrix8;

    let bits_left = bit_length - gb.get_bits_count();
    if bits_left > 0 && more_rbsp_data_in_pps(&sps, logctx) {
        pps.transform_8x8_mode = gb.get_bits1() as i32;
        pps.pic_scaling_matrix_present_flag = gb.get_bits1() as i32;
        let fallback_sps = sps.scaling_matrix_present != 0;
        let fb4_0: [u8; 16] = if fallback_sps {
            sps.scaling_matrix4[0]
        } else {
            DEFAULT_SCALING4[0]
        };
        let fb4_1: [u8; 16] = if fallback_sps {
            sps.scaling_matrix4[3]
        } else {
            DEFAULT_SCALING4[1]
        };
        let fb8_0: [u8; 64] = if fallback_sps {
            sps.scaling_matrix8[0]
        } else {
            DEFAULT_SCALING8[0]
        };
        let fb8_1: [u8; 64] = if fallback_sps {
            sps.scaling_matrix8[3]
        } else {
            DEFAULT_SCALING8[1]
        };
        let ret = decode_scaling_matrices(
            gb,
            false,
            pps.pic_scaling_matrix_present_flag,
            &fb4_0,
            &fb4_1,
            &fb8_0,
            &fb8_1,
            sps.chroma_format_idc,
            pps.transform_8x8_mode,
            &mut pps.pic_scaling_matrix_present_mask,
            &mut pps.scaling_matrix4,
            &mut pps.scaling_matrix8,
        );
        if ret < 0 {
            return ret;
        }
        // second_chroma_qp_index_offset
        pps.chroma_qp_index_offset[1] = gb.get_se_golomb();
        if pps.chroma_qp_index_offset[1] < -12 || pps.chroma_qp_index_offset[1] > 12 {
            return AVERROR_INVALIDDATA;
        }
    } else {
        pps.chroma_qp_index_offset[1] = pps.chroma_qp_index_offset[0];
    }

    // build_qp_table() / init_dequant_tables() are decoder-internal and are
    // omitted (see the module documentation).

    if pps.chroma_qp_index_offset[0] != pps.chroma_qp_index_offset[1] {
        pps.chroma_qp_diff = 1;
    }

    ps.pps_list[pps_id as usize] = Some(Box::new(pps));

    0
}

/// `FFMAX` for i32.
#[inline]
const fn ff_max(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn br(bytes: &[u8]) -> BitReader<'_> {
        BitReader::new(bytes, (bytes.len() as i32) * 8)
    }

    #[test]
    fn scan8_layout() {
        assert_eq!(SCAN8.len(), 51);
        assert_eq!(&SCAN8[0..4], &[12, 13, 20, 21]);
        assert_eq!(&SCAN8[4..8], &[14, 15, 22, 23]);
        assert_eq!(&SCAN8[8..12], &[28, 29, 36, 37]);
        assert_eq!(&SCAN8[48..51], &[0, 40, 80]);
    }

    #[test]
    fn pict_constants() {
        assert_eq!(PICT_TOP_FIELD, 1);
        assert_eq!(PICT_BOTTOM_FIELD, 2);
        assert_eq!(PICT_FRAME, 3);
    }

    #[test]
    fn bitreader_golomb() {
        // ue: 0,1,2,3,4 -> 1,010,011,00100,00101
        // concatenated: 10100110 01000010 1
        let bytes = [0b1010_0110, 0b0100_0010, 0b1000_0000];
        let mut g = br(&bytes);
        assert_eq!(g.get_ue_golomb(), 0);
        assert_eq!(g.get_ue_golomb(), 1);
        assert_eq!(g.get_ue_golomb(), 2);
        assert_eq!(g.get_ue_golomb(), 3);
        assert_eq!(g.get_ue_golomb(), 4);
        // se: 0,1,-1,2,-2 -> 1,010,011,00100,00101
        let mut g = br(&bytes);
        assert_eq!(g.get_se_golomb(), 0);
        assert_eq!(g.get_se_golomb(), 1);
        assert_eq!(g.get_se_golomb(), -1);
        assert_eq!(g.get_se_golomb(), 2);
        assert_eq!(g.get_se_golomb(), -2);
        // ue_golomb_31 table path
        let mut g = br(&bytes);
        assert_eq!(g.get_ue_golomb_31(), 0);
        // long variants (fresh readers: each consumes from bit 0)
        let mut g = br(&bytes);
        assert_eq!(g.get_ue_golomb_long(), 0);
        let mut g = br(&bytes);
        assert_eq!(g.get_se_golomb_long(), 0);
    }

    #[test]
    fn bitreader_overread_zero_fill() {
        let bytes = [0x80];
        let mut g = br(&bytes);
        assert_eq!(g.get_bits(8), 0x80);
        assert_eq!(g.get_bits_left(), 0);
        // past the end: zero fill, clamped index
        assert_eq!(g.get_bits(8), 0);
        assert!(g.get_bits_left() < 0);
    }

    #[test]
    fn get_profile_cases() {
        let cases = [
            (66, 0, 66),
            (66, 1 << 1, 66 | (1 << 9)),
            (77, 0, 77),
            (100, 0, 100),
            (110, 1 << 3, 110 | (1 << 11)),
            (122, 1 << 3, 122 | (1 << 11)),
            (244, 1 << 3, 244 | (1 << 11)),
            (44, 0, 44),
        ];
        for (idc, flags, want) in cases {
            let sps = Sps {
                profile_idc: idc,
                constraint_set_flags: flags,
                ..Sps::default()
            };
            assert_eq!(ff_h264_get_profile(&sps), want);
        }
    }

    #[test]
    fn poc_context_init() {
        let pc = H264PocContext::new();
        assert_eq!(pc.prev_poc_msb, 1 << 16);
        assert_eq!(pc.prev_poc_lsb, -1);
        assert_eq!(pc.prev_frame_num, -1);
    }

    #[test]
    fn check_intra_pred_mode_matrix() {
        // mode 0 (DC_PRED8x8), top available, left available -> 0
        assert_eq!(ff_h264_check_intra_pred_mode(None, 0x8000, 0x8080, 0, 0), 0);
        // top unavailable -> LEFT_DC_PRED8x8 (4)
        assert_eq!(ff_h264_check_intra_pred_mode(None, 0, 0x8080, 0, 0), LEFT_DC_PRED8x8);
        // top+left unavailable -> LEFT[LEFT_DC_PRED8x8] = DC_128_PRED8x8 (6)
        assert_eq!(ff_h264_check_intra_pred_mode(None, 0, 0, 0, 0), DC_128_PRED8x8);
        // chroma MBAFF path: top available, only bottom-left available
        assert_eq!(
            ff_h264_check_intra_pred_mode(None, 0x8000, 0x0080, 0, 1),
            ALZHEIMER_DC_L0T_PRED8x8 + 1
        );
        // out of range mode
        assert_eq!(
            ff_h264_check_intra_pred_mode(None, 0x8000, 0x8080, 4, 0),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn check_intra4x4_cache() {
        // All four top slots must hold a valid mode; DC_PRED maps to
        // LEFT_DC_PRED when the top row is unavailable.
        let mut cache = [DC_PRED as i8; 40];
        assert_eq!(
            ff_h264_check_intra4x4_pred_mode(&mut cache, None, 0, 0x8888),
            0
        );
        assert_eq!(cache[SCAN8[0] as usize], LEFT_DC_PRED as i8);
        // top unavailable, mode VERT_PRED -> error
        let mut cache = [DC_PRED as i8; 40];
        cache[SCAN8[0] as usize] = VERT_PRED as i8;
        assert_eq!(
            ff_h264_check_intra4x4_pred_mode(&mut cache, None, 0, 0x8888),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn parse_ref_count_i_slice() {
        let mut gb = GetBitContext::init_get_bits(&[]);
        let pps = Pps {
            ref_count: [3, 4],
            ..Pps::default()
        };
        let mut plist = -1;
        let mut rc = [-1, -1];
        assert_eq!(
            ff_h264_parse_ref_count(&mut plist, &mut rc, &mut gb, &pps, AV_PICTURE_TYPE_I, PICT_FRAME, None),
            0
        );
        assert_eq!(plist, 0);
        assert_eq!(rc, [0, 0]);
    }

    #[test]
    fn init_poc_type2() {
        let sps = Sps {
            log2_max_frame_num: 4,
            poc_type: 2,
            ..Sps::default()
        };
        // ff_h264_init_poc seeds frame_num_offset from prev_frame_num_offset.
        let mut pc = H264PocContext {
            frame_num: 5,
            prev_frame_num_offset: 2,
            ..H264PocContext::default()
        };
        let mut field = [0, 0];
        let mut poc = 0;
        assert_eq!(
            ff_h264_init_poc(&mut field, &mut poc, &sps, &mut pc, PICT_FRAME, 1),
            0
        );
        // 2 * (2 + 5) = 14
        assert_eq!(field, [14, 14]);
        assert_eq!(poc, 14);
        // nal_ref_idc == 0 -> poc - 1
        let mut pc = H264PocContext {
            frame_num: 5,
            prev_frame_num_offset: 2,
            ..H264PocContext::default()
        };
        assert_eq!(
            ff_h264_init_poc(&mut field, &mut poc, &sps, &mut pc, PICT_FRAME, 0),
            0
        );
        assert_eq!(poc, 13);
    }

    #[test]
    fn pred_weight_table_default() {
        // ue(0) luma denom, ue(0) chroma denom, luma/chroma flags 0: 1100....
        let bytes = [0b1100_0000];
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let sps = Sps {
            chroma_format_idc: 1,
            ..Sps::default()
        };
        let mut pwt = H264PredWeightTable::default();
        assert_eq!(
            ff_h264_pred_weight_table(&mut gb, &sps, &[1, 1], AV_PICTURE_TYPE_P, &mut pwt, PICT_FRAME, None),
            0
        );
        assert_eq!(pwt.luma_log2_weight_denom, 0);
        assert_eq!(pwt.chroma_log2_weight_denom, 0);
        assert_eq!(pwt.use_weight, 0);
        assert_eq!(pwt.luma_weight[0][0][0], 1);
        assert_eq!(pwt.luma_weight[0][0][1], 0);
        assert_eq!(pwt.chroma_weight[0][0][0][0], 1);
        // MBAFF copy
        assert_eq!(pwt.luma_weight[16][0][0], 1);
        assert_eq!(pwt.luma_weight[17][0][0], 1);
    }

    #[test]
    fn extradata_annexb_roundtrip() {
        // baseline SPS+PPS from the live fixture
        let annexb = hex_bytes_test("000000016742c00adc47b011000003000100000300020f1227800000000168ce0f2c80");
        let mut ps = H264ParamSets::default();
        let mut is_avc = 0;
        let mut nls = 0;
        let ret = ff_h264_decode_extradata(&annexb, annexb.len() as i32, &mut ps, &mut is_avc, &mut nls, 0, None);
        assert_eq!(ret, annexb.len() as i32);
        assert_eq!(is_avc, 0);
        let sps = ps.sps_list[0].as_ref().unwrap();
        assert_eq!(sps.profile_idc, 66);
        assert_eq!(sps.mb_width, 4);
        assert_eq!(sps.mb_height, 3);
        let pps = ps.pps_list[0].as_ref().unwrap();
        assert_eq!(pps.cabac, 0);
        assert_eq!(pps.init_qp, 23);
    }

    #[test]
    fn extradata_avcc_roundtrip() {
        let avcc = hex_bytes_test("0142c00affe100166742c00adc47b011000003000100000300020f12278001000568ce0f2c80");
        let mut ps = H264ParamSets::default();
        let mut is_avc = 0;
        let mut nls = 0;
        let ret = ff_h264_decode_extradata(&avcc, avcc.len() as i32, &mut ps, &mut is_avc, &mut nls, 0, None);
        assert_eq!(ret, avcc.len() as i32);
        assert_eq!(is_avc, 1);
        assert_eq!(nls, 4);
        assert!(ps.sps_list[0].is_some());
        assert!(ps.pps_list[0].is_some());
    }

    fn hex_bytes_test(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }
}
