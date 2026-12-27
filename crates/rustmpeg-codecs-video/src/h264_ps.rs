//! H.264 / AVC / MPEG-4 part 10 parameter set decoding.
//!
//! Literal port of FFmpeg release/9.1 `libavcodec/h264_ps.c` plus the
//! `h264_ps.h` / `h264data.c` / `h2645_vui.c` pieces it uses.
//!
//! # Integer-conversion traps
//!
//! The C code mixes `int`, `unsigned int` and `uint32_t` freely. Every
//! conversion below is spelled out with `as` / `wrapping_*` so Rust
//! semantics match two's-complement C on all inputs, including the
//! `get_ue_golomb()` error sentinel `AVERROR_INVALIDDATA`, which C assigns
//! to unsigned fields and then range-checks.
//!
//! # Documented limits
//!
//! * `GetBitContext` (rustmpeg-bitstream) always carries a byte-multiple
//!   `size_in_bits`, so the "re-add the removed stop bit" path
//!   (`!(gb->size_in_bits & 7)`) always fires. FFmpeg's decoder can pass a
//!   bit-exact `size_in_bits`; the `data` / `data_size` fields (only
//!   consumed by hardware accelerators) then differ for non-byte-aligned
//!   RBSP. All syntax-element parsing is unaffected.
//! * `av_refstruct` is modelled with `rustmpeg_util::refstruct::AVRefStruct`
//!   (an `Arc`). `PPS::sps` owns a reference; `H264ParamSets::sps` (an
//!   ordinary pointer in C) is modelled as a strong reference too.
//! * `PPS::dequant4_coeff` / `dequant8_coeff` are C pointer arrays that
//!   alias rows of `dequant4_buffer` / `dequant8_buffer`. Rust has no
//!   self-referential structs, so they are stored as row indices
//!   (`dequant8_coeff` is `Option<usize>`: `None` is the C `NULL` left by
//!   the `memset` when `transform_8x8_mode == 0`). Use [`Pps::dequant4`] /
//!   [`Pps::dequant8`].
//! * `ff_h2645_decode_common_vui_params()` (h2645_vui.c) is inlined here as
//!   `decode_common_vui_params()` because the sibling `h2645_vui` module is
//!   not ported yet.
//! * `av_image_check_size()` (imgutils.c) is inlined here as
//!   `av_image_check_size()`; the crate's `imgutils` module does not export
//!   it.
//! * `av_color_*_name()` / `AVCHROMA_LOC_*` live in
//!   `rustmpeg_util::hwcontext_videotoolbox` (the crate's pixdesc.c port).

#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]

use rustmpeg_bitstream::golomb::{
    get_se_golomb, get_se_golomb_long, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::{
    AV_CODEC_FLAG2_IGNORE_CROP, AVCodecContext, FF_COMPLIANCE_STRICT, FF_DEBUG_PICT_INFO,
};
use rustmpeg_util::csp::{
    AVCOL_PRI_RESERVED, AVCOL_PRI_RESERVED0, AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_RESERVED,
    AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_RESERVED, AVCOL_TRC_RESERVED0, AVCOL_TRC_UNSPECIFIED,
};
use rustmpeg_util::error::{averror, mktag, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::hwcontext_videotoolbox::{
    av_color_primaries_name, av_color_space_name, av_color_transfer_name, AVCHROMA_LOC_LEFT,
    AVCHROMA_LOC_UNSPECIFIED,
};
use rustmpeg_util::log::{
    av_log, av_log_once, avpriv_report_missing_feature, avpriv_request_sample, AV_LOG_DEBUG,
    AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING,
};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::refstruct::{
    av_refstruct_alloc_ext, av_refstruct_allocz, av_refstruct_ref_c, av_refstruct_unref, AVRefStruct,
};
use rustmpeg_util::AVRational;

use crate::h2645data::FF_H2645_PIXEL_ASPECT;

#[path = "h264_tables.rs"]
mod tables;
use tables::*;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);

/// `MIN_LOG2_MAX_FRAME_NUM` (h264_ps.c).
pub const MIN_LOG2_MAX_FRAME_NUM: i32 = 4;
/// `MAX_LOG2_MAX_FRAME_NUM` (h264_ps.h).
pub const MAX_LOG2_MAX_FRAME_NUM: i32 = 12 + 4;
/// `MAX_SPS_COUNT` (h264_ps.h).
pub const MAX_SPS_COUNT: usize = 32;
/// `MAX_PPS_COUNT` (h264_ps.h).
pub const MAX_PPS_COUNT: usize = 256;
/// `H264_MAX_DPB_FRAMES` (h264.h).
const H264_MAX_DPB_FRAMES: i32 = 16;
/// `sizeof(SPS::data)` / `sizeof(PPS::data)`.
const DATA_SIZE: usize = 4096;
/// `EXTENDED_SAR` (h2645_vui.c).
const EXTENDED_SAR: i32 = 255;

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
    (50, 110400),
    (51, 184320),
    (52, 184320),
];

/// `ff_h264_quant_rem6[QP_MAX_NUM + 1]` (h264data.c).
const QUANT_REM6: [u8; QP_MAX_NUM + 1] = [
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1,
    2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2,
    3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
];

/// `ff_h264_quant_div6[QP_MAX_NUM + 1]` (h264data.c).
const QUANT_DIV6: [u8; QP_MAX_NUM + 1] = [
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5,
    5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 10,
    10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13,
    14, 14, 14, 14,
];

/// `ff_h264_chroma_qp[7][QP_MAX_NUM + 1]` (h264data.c). Rows are indexed by
/// `bit_depth - 8`; the C `CHROMA_QP_TABLE_END(d)` macro expands to
/// `QP(0,d) .. QP(39,d)` with the duplicate entries of the H.264 chroma
/// QP table, zero-padded to `QP_MAX_NUM + 1`.
const CHROMA_QP: [[u8; QP_MAX_NUM + 1]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 35, 36, 37, 38, 38, 39, 40, 40, 41, 41, 42, 42, 43, 43, 43, 44, 44, 44, 45, 45, 45, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 41, 42, 43, 44, 44, 45, 46, 46, 47, 47, 48, 48, 49, 49, 49, 50, 50, 50, 51, 51, 51, 51, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 47, 48, 49, 50, 50, 51, 52, 52, 53, 53, 54, 54, 55, 55, 55, 56, 56, 56, 57, 57, 57, 57, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 53, 54, 55, 56, 56, 57, 58, 58, 59, 59, 60, 60, 61, 61, 61, 62, 62, 62, 63, 63, 63, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 59, 60, 61, 62, 62, 63, 64, 64, 65, 65, 66, 66, 67, 67, 67, 68, 68, 68, 69, 69, 69, 69, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 65, 66, 67, 68, 68, 69, 70, 70, 71, 71, 72, 72, 73, 73, 73, 74, 74, 74, 75, 75, 75, 75],
];

/// `H2645VUI` (h2645_vui.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vui {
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
    pub transform_bypass: i32,
    pub log2_max_frame_num: i32,
    pub poc_type: i32,
    pub log2_max_poc_lsb: i32,
    pub delta_pic_order_always_zero_flag: i32,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub poc_cycle_length: i32,
    pub ref_frame_count: i32,
    pub gaps_in_frame_num_allowed_flag: i32,
    pub mb_width: i32,
    pub mb_height: i32,
    pub frame_mbs_only_flag: i32,
    pub mb_aff: i32,
    pub direct_8x8_inference_flag: i32,
    pub crop: i32,
    pub crop_left: u32,
    pub crop_right: u32,
    pub crop_top: u32,
    pub crop_bottom: u32,
    pub vui_parameters_present_flag: i32,
    pub vui: Vui,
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
    pub cpb_cnt: i32,
    pub bit_rate_scale: i32,
    pub bit_rate_value: [u32; 32],
    pub cpb_size_value: [u32; 32],
    pub cpr_flag: u32,
    pub initial_cpb_removal_delay_length: i32,
    pub cpb_removal_delay_length: i32,
    pub dpb_output_delay_length: i32,
    pub bit_depth_luma: i32,
    pub bit_depth_chroma: i32,
    pub residual_color_transform_flag: i32,
    pub constraint_set_flags: i32,
    pub data: [u8; DATA_SIZE],
    pub data_size: usize,
}

impl Default for Sps {
    fn default() -> Self {
        // C: av_refstruct_allocz() zero-initialises the whole struct.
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
            vui: Vui::default(),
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
            data: [0; DATA_SIZE],
            data_size: 0,
        }
    }
}

/// `PPS` (h264_ps.h).
#[derive(Clone)]
pub struct Pps {
    pub pps_id: u32,
    pub sps_id: u32,
    pub cabac: i32,
    pub pic_order_present: i32,
    pub slice_group_count: i32,
    pub mb_slice_group_map_type: i32,
    pub ref_count: [u32; 2],
    pub weighted_pred: i32,
    pub weighted_bipred_idc: i32,
    pub init_qp: i32,
    pub init_qs: i32,
    pub chroma_qp_index_offset: [i32; 2],
    pub deblocking_filter_parameters_present: i32,
    pub constrained_intra_pred: i32,
    pub redundant_pic_cnt_present: i32,
    pub transform_8x8_mode: i32,
    pub pic_scaling_matrix_present_flag: i32,
    pub pic_scaling_matrix_present_mask: u16,
    pub scaling_matrix4: [[u8; 16]; 6],
    pub scaling_matrix8: [[u8; 64]; 6],
    pub chroma_qp_table: [[u8; QP_MAX_NUM + 1]; 2],
    pub chroma_qp_diff: i32,
    pub data: [u8; DATA_SIZE],
    pub data_size: usize,
    pub dequant4_buffer: Box<[[[u32; 16]; QP_MAX_NUM + 1]; 6]>,
    pub dequant8_buffer: Box<[[[u32; 64]; QP_MAX_NUM + 1]; 6]>,
    /// C: `uint32_t (*dequant4_coeff[6])[16]` — row index into
    /// `dequant4_buffer` (always `Some`).
    pub dequant4_coeff: [usize; 6],
    /// C: `uint32_t (*dequant8_coeff[6])[64]` — row index into
    /// `dequant8_buffer`, or `None` for the C `NULL` (no 8x8 mode).
    pub dequant8_coeff: [Option<usize>; 6],
    pub sps: Option<AVRefStruct<Sps>>,
}

impl Default for Pps {
    fn default() -> Self {
        // C: av_refstruct_alloc_ext(sizeof(*pps), 0, NULL, pps_free)
        // zero-initialises the whole struct.
        Self {
            pps_id: 0,
            sps_id: 0,
            cabac: 0,
            pic_order_present: 0,
            slice_group_count: 0,
            mb_slice_group_map_type: 0,
            ref_count: [0; 2],
            weighted_pred: 0,
            weighted_bipred_idc: 0,
            init_qp: 0,
            init_qs: 0,
            chroma_qp_index_offset: [0; 2],
            deblocking_filter_parameters_present: 0,
            constrained_intra_pred: 0,
            redundant_pic_cnt_present: 0,
            transform_8x8_mode: 0,
            pic_scaling_matrix_present_flag: 0,
            pic_scaling_matrix_present_mask: 0,
            scaling_matrix4: [[0; 16]; 6],
            scaling_matrix8: [[0; 64]; 6],
            chroma_qp_table: [[0; QP_MAX_NUM + 1]; 2],
            chroma_qp_diff: 0,
            data: [0; DATA_SIZE],
            data_size: 0,
            dequant4_buffer: Box::new([[[0; 16]; QP_MAX_NUM + 1]; 6]),
            dequant8_buffer: Box::new([[[0; 64]; QP_MAX_NUM + 1]; 6]),
            dequant4_coeff: [0; 6],
            dequant8_coeff: [None; 6],
            sps: None,
        }
    }
}

impl Pps {
    /// `pps->dequant4_coeff[i][q][x]`.
    #[must_use]
    pub fn dequant4(&self, i: usize, q: usize, x: usize) -> u32 {
        self.dequant4_buffer[self.dequant4_coeff[i]][q][x]
    }

    /// `pps->dequant8_coeff[i][q][x]`; `None` when the C pointer is `NULL`
    /// (`transform_8x8_mode == 0`).
    #[must_use]
    pub fn dequant8(&self, i: usize, q: usize, x: usize) -> Option<u32> {
        self.dequant8_coeff[i].map(|row| self.dequant8_buffer[row][q][x])
    }
}

impl std::fmt::Debug for Pps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pps")
            .field("pps_id", &self.pps_id)
            .field("sps_id", &self.sps_id)
            .field("cabac", &self.cabac)
            .field("pic_order_present", &self.pic_order_present)
            .field("slice_group_count", &self.slice_group_count)
            .field("mb_slice_group_map_type", &self.mb_slice_group_map_type)
            .field("ref_count", &self.ref_count)
            .field("weighted_pred", &self.weighted_pred)
            .field("weighted_bipred_idc", &self.weighted_bipred_idc)
            .field("init_qp", &self.init_qp)
            .field("init_qs", &self.init_qs)
            .field("chroma_qp_index_offset", &self.chroma_qp_index_offset)
            .field(
                "deblocking_filter_parameters_present",
                &self.deblocking_filter_parameters_present,
            )
            .field("constrained_intra_pred", &self.constrained_intra_pred)
            .field("redundant_pic_cnt_present", &self.redundant_pic_cnt_present)
            .field("transform_8x8_mode", &self.transform_8x8_mode)
            .field(
                "pic_scaling_matrix_present_flag",
                &self.pic_scaling_matrix_present_flag,
            )
            .field(
                "pic_scaling_matrix_present_mask",
                &self.pic_scaling_matrix_present_mask,
            )
            .field("scaling_matrix4", &self.scaling_matrix4)
            .field("scaling_matrix8", &self.scaling_matrix8)
            .field("chroma_qp_table", &self.chroma_qp_table)
            .field("chroma_qp_diff", &self.chroma_qp_diff)
            .field("data_size", &self.data_size)
            .field("dequant4_coeff", &self.dequant4_coeff)
            .field("dequant8_coeff", &self.dequant8_coeff)
            .field("sps", &self.sps.as_ref().map(AVRefStruct::data))
            .finish()
    }
}

impl PartialEq for Pps {
    fn eq(&self, other: &Self) -> bool {
        self.pps_id == other.pps_id
            && self.sps_id == other.sps_id
            && self.cabac == other.cabac
            && self.pic_order_present == other.pic_order_present
            && self.slice_group_count == other.slice_group_count
            && self.mb_slice_group_map_type == other.mb_slice_group_map_type
            && self.ref_count == other.ref_count
            && self.weighted_pred == other.weighted_pred
            && self.weighted_bipred_idc == other.weighted_bipred_idc
            && self.init_qp == other.init_qp
            && self.init_qs == other.init_qs
            && self.chroma_qp_index_offset == other.chroma_qp_index_offset
            && self.deblocking_filter_parameters_present == other.deblocking_filter_parameters_present
            && self.constrained_intra_pred == other.constrained_intra_pred
            && self.redundant_pic_cnt_present == other.redundant_pic_cnt_present
            && self.transform_8x8_mode == other.transform_8x8_mode
            && self.pic_scaling_matrix_present_flag == other.pic_scaling_matrix_present_flag
            && self.pic_scaling_matrix_present_mask == other.pic_scaling_matrix_present_mask
            && self.scaling_matrix4 == other.scaling_matrix4
            && self.scaling_matrix8 == other.scaling_matrix8
            && self.chroma_qp_table == other.chroma_qp_table
            && self.chroma_qp_diff == other.chroma_qp_diff
            && self.data == other.data
            && self.data_size == other.data_size
            && self.dequant4_buffer.as_ref() == other.dequant4_buffer.as_ref()
            && self.dequant8_buffer.as_ref() == other.dequant8_buffer.as_ref()
            && self.dequant4_coeff == other.dequant4_coeff
            && self.dequant8_coeff == other.dequant8_coeff
            && self
                .sps
                .as_ref()
                .map(AVRefStruct::data)
                == other.sps.as_ref().map(AVRefStruct::data)
    }
}

/// `H264ParamSets` (h264_ps.h).
pub struct H264ParamSets {
    pub sps_list: [Option<AVRefStruct<Sps>>; MAX_SPS_COUNT],
    pub pps_list: [Option<AVRefStruct<Pps>>; MAX_PPS_COUNT],
    pub pps: Option<AVRefStruct<Pps>>,
    pub sps: Option<AVRefStruct<Sps>>,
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

impl H264ParamSets {
    /// Zero-initialised `H264ParamSets` (C static/stack zero init).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for H264ParamSets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H264ParamSets")
            .field(
                "sps_list",
                &self
                    .sps_list
                    .iter()
                    .filter(|x| x.is_some())
                    .count(),
            )
            .field(
                "pps_list",
                &self
                    .pps_list
                    .iter()
                    .filter(|x| x.is_some())
                    .count(),
            )
            .field("pps", &self.pps.is_some())
            .field("sps", &self.sps.is_some())
            .field("overread_warning_printed", &self.overread_warning_printed)
            .finish()
    }
}

/// `av_image_check_size()` (imgutils.c): `av_image_check_size2(w, h,
/// INT64_MAX, AV_PIX_FMT_NONE, 0, logctx)`. Returns 0 on success,
/// `AVERROR(EINVAL)` on failure.
fn av_image_check_size(w: u32, h: u32, logctx: Option<&OptObject>) -> i32 {
    // av_image_get_linesize(AV_PIX_FMT_NONE, w, 0) returns AVERROR(EINVAL)
    // (no descriptor), so stride = 8LL*w.
    let stride = 8i64.wrapping_mul(w as i64).wrapping_add(128 * 8);
    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i32::MAX as i64
        || (stride as u64).wrapping_mul(h.wrapping_add(128) as u64) >= i32::MAX as u64
    {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("Picture size {w}x{h} is invalid\n"),
        );
        return averror(22);
    }
    0
}

/// `ff_h2645_decode_common_vui_params()` (h2645_vui.c).
fn decode_common_vui_params(gb: &mut GetBitContext<'_>, vui: &mut Vui, logctx: Option<&OptObject>) {
    av_log(logctx, AV_LOG_DEBUG, "Decoding VUI\n");

    vui.aspect_ratio_info_present_flag = gb.get_bits1() as i32;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as i32;
        if vui.aspect_ratio_idc < FF_H2645_PIXEL_ASPECT.len() as i32 {
            vui.sar = FF_H2645_PIXEL_ASPECT[vui.aspect_ratio_idc as usize];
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

            // Set invalid values to "unspecified".
            if vui.colour_primaries == AVCOL_PRI_RESERVED0
                || vui.colour_primaries == AVCOL_PRI_RESERVED
                || av_color_primaries_name(vui.colour_primaries).is_none()
            {
                vui.colour_primaries = AVCOL_PRI_UNSPECIFIED;
            }
            if vui.transfer_characteristics == AVCOL_TRC_RESERVED0
                || vui.transfer_characteristics == AVCOL_TRC_RESERVED
                || av_color_transfer_name(vui.transfer_characteristics).is_none()
            {
                vui.transfer_characteristics = AVCOL_TRC_UNSPECIFIED;
            }
            if vui.matrix_coeffs == AVCOL_SPC_RESERVED
                || av_color_space_name(vui.matrix_coeffs).is_none()
            {
                vui.matrix_coeffs = AVCOL_SPC_UNSPECIFIED;
            }
        }
    }

    vui.chroma_loc_info_present_flag = gb.get_bits1() as i32;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = get_ue_golomb_31(gb);
        vui.chroma_sample_loc_type_bottom_field = get_ue_golomb_31(gb);
        if vui.chroma_sample_loc_type_top_field <= 5 {
            vui.chroma_location = vui.chroma_sample_loc_type_top_field + 1;
        } else {
            vui.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
        }
    } else {
        vui.chroma_location = AVCHROMA_LOC_LEFT;
    }
}

/// `decode_hrd_parameters()` (h264_ps.c).
fn decode_hrd_parameters(
    gb: &mut GetBitContext<'_>,
    avctx: &AVCodecContext,
    sps: &mut Sps,
) -> Result<(), i32> {
    let cpb_count = get_ue_golomb_31(gb).wrapping_add(1);

    if cpb_count > 32 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("cpb_count {cpb_count} invalid\n"),
        );
        return Err(AVERROR_INVALIDDATA);
    }

    sps.cpr_flag = 0x0;
    sps.bit_rate_scale = gb.get_bits(4) as i32;
    let _ = gb.get_bits(4); /* cpb_size_scale */
    for i in 0..cpb_count as usize {
        sps.bit_rate_value[i] = get_ue_golomb_long(gb).wrapping_add(1); /* bit_rate_value_minus1 + 1 */
        sps.cpb_size_value[i] = get_ue_golomb_long(gb).wrapping_add(1); /* cpb_size_value_minus1 + 1 */
        sps.cpr_flag |= gb.get_bits1() << i as u32;
    }
    sps.initial_cpb_removal_delay_length = gb.get_bits(5) as i32 + 1;
    sps.cpb_removal_delay_length = gb.get_bits(5) as i32 + 1;
    sps.dpb_output_delay_length = gb.get_bits(5) as i32 + 1;
    sps.time_offset_length = gb.get_bits(5) as i32;
    sps.cpb_cnt = cpb_count;
    Ok(())
}

/// `decode_vui_parameters()` (h264_ps.c).
fn decode_vui_parameters(
    gb: &mut GetBitContext<'_>,
    avctx: &AVCodecContext,
    sps: &mut Sps,
) -> Result<(), i32> {
    decode_common_vui_params(gb, &mut sps.vui, Some(&avctx.opts));

    if gb.show_bits1() != 0 && gb.bits_left() < 10 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_WARNING,
            &format!("Truncated VUI ({})\n", gb.bits_left()),
        );
        return Ok(());
    }

    sps.timing_info_present_flag = gb.get_bits1() as i32;
    if sps.timing_info_present_flag != 0 {
        let num_units_in_tick = gb.get_bits_long(32);
        let time_scale = gb.get_bits_long(32);
        if num_units_in_tick == 0 || time_scale == 0 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                &format!(
                    "time_scale/num_units_in_tick invalid or unsupported ({time_scale}/{num_units_in_tick})\n"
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
        && decode_hrd_parameters(gb, avctx, sps).is_err()
    {
        return Err(AVERROR_INVALIDDATA);
    }
    sps.vcl_hrd_parameters_present_flag = gb.get_bits1() as i32;
    if sps.vcl_hrd_parameters_present_flag != 0
        && decode_hrd_parameters(gb, avctx, sps).is_err()
    {
        return Err(AVERROR_INVALIDDATA);
    }
    if sps.nal_hrd_parameters_present_flag != 0 || sps.vcl_hrd_parameters_present_flag != 0 {
        let _ = gb.get_bits1(); /* low_delay_hrd_flag */
    }
    sps.pic_struct_present_flag = gb.get_bits1() as i32;
    if gb.bits_left() == 0 {
        return Ok(());
    }
    sps.bitstream_restriction_flag = gb.get_bits1() as i32;
    if sps.bitstream_restriction_flag != 0 {
        let _ = gb.get_bits1(); /* motion_vectors_over_pic_boundaries_flag */
        let _ = get_ue_golomb_31(gb); /* max_bytes_per_pic_denom */
        let _ = get_ue_golomb_31(gb); /* max_bits_per_mb_denom */
        let _ = get_ue_golomb_31(gb); /* log2_max_mv_length_horizontal */
        let _ = get_ue_golomb_31(gb); /* log2_max_mv_length_vertical */
        sps.num_reorder_frames = get_ue_golomb_31(gb);
        sps.max_dec_frame_buffering = get_ue_golomb_31(gb);

        if gb.bits_left() < 0 {
            sps.num_reorder_frames = 0;
            sps.bitstream_restriction_flag = 0;
        }

        if sps.num_reorder_frames > 16 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                &format!(
                    "Clipping illegal num_reorder_frames {}\n",
                    sps.num_reorder_frames
                ),
            );
            sps.num_reorder_frames = 16;
            return Err(AVERROR_INVALIDDATA);
        }
    }

    Ok(())
}

/// `decode_scaling_list()` (h264_ps.c).
fn decode_scaling_list(
    gb: &mut GetBitContext<'_>,
    factors: &mut [u8],
    size: usize,
    jvt_list: &[u8],
    fallback_list: &[u8],
    mask: &mut u16,
    pos: u32,
) -> Result<(), i32> {
    let scan: &[u8] = if size == 16 {
        &ZIGZAG_SCAN
    } else {
        &ZIGZAG_DIRECT
    };
    let mut last = 8i32;
    let mut next = 8i32;
    let seq_scaling_list_present_flag = gb.get_bits1();
    *mask |= (seq_scaling_list_present_flag as u16) << pos;
    if seq_scaling_list_present_flag == 0 {
        /* matrix not written, we use the predicted one */
        factors[..size].copy_from_slice(&fallback_list[..size]);
    } else {
        for i in 0..size {
            if next != 0 {
                let v = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
                if !(-128..=127).contains(&v) {
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        &format!("delta scale {v} is invalid\n"),
                    );
                    return Err(AVERROR_INVALIDDATA);
                }
                next = (last + v) & 0xff;
            }
            if i == 0 && next == 0 {
                /* matrix not written, we use the preset one */
                factors[..size].copy_from_slice(&jvt_list[..size]);
                break;
            }
            let val = if next != 0 { next as u8 } else { last as u8 };
            factors[scan[i] as usize] = val;
            last = val as i32;
        }
    }
    Ok(())
}

/// `decode_scaling_matrices()` (h264_ps.c); returns non-zero if the
/// provided SPS scaling matrix has been filled.
#[allow(clippy::too_many_arguments)]
fn decode_scaling_matrices(
    gb: &mut GetBitContext<'_>,
    fallback_sps: bool,
    sps_m4: Option<&[[u8; 16]; 6]>,
    sps_m8: Option<&[[u8; 64]; 6]>,
    chroma_format_idc: i32,
    pps_transform_8x8: bool,
    is_sps: bool,
    present_flag: bool,
    mask: &mut u16,
    scaling_matrix4: &mut [[u8; 16]; 6],
    scaling_matrix8: &mut [[u8; 64]; 6],
) -> Result<i32, i32> {
    let fallback0: &[u8; 16] = if fallback_sps {
        &sps_m4.expect("fallback sps scaling_matrix4")[0]
    } else {
        &DEFAULT_SCALING4[0]
    };
    let fallback1: &[u8; 16] = if fallback_sps {
        &sps_m4.expect("fallback sps scaling_matrix4")[3]
    } else {
        &DEFAULT_SCALING4[1]
    };
    let fallback2: &[u8; 64] = if fallback_sps {
        &sps_m8.expect("fallback sps scaling_matrix8")[0]
    } else {
        &DEFAULT_SCALING8[0]
    };
    let fallback3: &[u8; 64] = if fallback_sps {
        &sps_m8.expect("fallback sps scaling_matrix8")[3]
    } else {
        &DEFAULT_SCALING8[1]
    };
    let mut ret = 0i32;
    *mask = 0x0;
    if present_flag {
        decode_scaling_list(
            gb,
            &mut scaling_matrix4[0],
            16,
            &DEFAULT_SCALING4[0],
            fallback0,
            mask,
            0,
        )?;
        let m0 = scaling_matrix4[0];
        decode_scaling_list(
            gb,
            &mut scaling_matrix4[1],
            16,
            &DEFAULT_SCALING4[0],
            &m0,
            mask,
            1,
        )?;
        let m1 = scaling_matrix4[1];
        decode_scaling_list(
            gb,
            &mut scaling_matrix4[2],
            16,
            &DEFAULT_SCALING4[0],
            &m1,
            mask,
            2,
        )?;
        decode_scaling_list(
            gb,
            &mut scaling_matrix4[3],
            16,
            &DEFAULT_SCALING4[1],
            fallback1,
            mask,
            3,
        )?;
        let m3 = scaling_matrix4[3];
        decode_scaling_list(
            gb,
            &mut scaling_matrix4[4],
            16,
            &DEFAULT_SCALING4[1],
            &m3,
            mask,
            4,
        )?;
        let m4 = scaling_matrix4[4];
        decode_scaling_list(
            gb,
            &mut scaling_matrix4[5],
            16,
            &DEFAULT_SCALING4[1],
            &m4,
            mask,
            5,
        )?;
        if is_sps || pps_transform_8x8 {
            decode_scaling_list(
                gb,
                &mut scaling_matrix8[0],
                64,
                &DEFAULT_SCALING8[0],
                fallback2,
                mask,
                6,
            )?;
            let e0 = scaling_matrix8[0];
            decode_scaling_list(
                gb,
                &mut scaling_matrix8[3],
                64,
                &DEFAULT_SCALING8[1],
                fallback3,
                mask,
                7,
            )?;
            if chroma_format_idc == 3 {
                let e3 = scaling_matrix8[3];
                decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[1],
                    64,
                    &DEFAULT_SCALING8[0],
                    &e0,
                    mask,
                    8,
                )?;
                let e1 = scaling_matrix8[1];
                decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[4],
                    64,
                    &DEFAULT_SCALING8[1],
                    &e3,
                    mask,
                    9,
                )?;
                let e4 = scaling_matrix8[4];
                decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[2],
                    64,
                    &DEFAULT_SCALING8[0],
                    &e1,
                    mask,
                    10,
                )?;
                decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[5],
                    64,
                    &DEFAULT_SCALING8[1],
                    &e4,
                    mask,
                    11,
                )?;
            }
        }
        if ret == 0 {
            ret = i32::from(is_sps);
        }
    }

    Ok(ret)
}

/// `init_dequant8_coeff_table()` (h264_ps.c).
fn init_dequant8_coeff_table(pps: &mut Pps, sps: &Sps) {
    let max_qp = 51 + 6 * (sps.bit_depth_luma - 8);

    for i in 0..6 {
        pps.dequant8_coeff[i] = Some(i);
        let mut j = 0;
        while j < i {
            if pps.scaling_matrix8[j] == pps.scaling_matrix8[i] {
                pps.dequant8_coeff[i] = Some(j);
                break;
            }
            j += 1;
        }
        if j < i {
            continue;
        }

        for q in 0..=max_qp as usize {
            let shift = QUANT_DIV6[q] as u32;
            let idx = QUANT_REM6[q] as usize;
            for x in 0..64 {
                let dst = (x >> 3) | ((x & 7) << 3);
                let row = pps.dequant8_coeff[i].expect("row set");
                pps.dequant8_buffer[row][q][dst] = ((DEQUANT8_COEFF_INIT[idx]
                    [DEQUANT8_COEFF_INIT_SCAN[((x >> 1) & 12) | (x & 3)] as usize]
                    as u32)
                    * pps.scaling_matrix8[i][x] as u32)
                    << shift;
            }
        }
    }
}

/// `init_dequant4_coeff_table()` (h264_ps.c).
fn init_dequant4_coeff_table(pps: &mut Pps, sps: &Sps) {
    let max_qp = 51 + 6 * (sps.bit_depth_luma - 8);
    for i in 0..6 {
        pps.dequant4_coeff[i] = i;
        let mut j = 0;
        while j < i {
            if pps.scaling_matrix4[j] == pps.scaling_matrix4[i] {
                pps.dequant4_coeff[i] = j;
                break;
            }
            j += 1;
        }
        if j < i {
            continue;
        }

        for q in 0..=max_qp as usize {
            let shift = QUANT_DIV6[q] as u32 + 2;
            let idx = QUANT_REM6[q] as usize;
            for x in 0..16 {
                let dst = (x >> 2) | ((x << 2) & 0xF);
                let row = pps.dequant4_coeff[i];
                pps.dequant4_buffer[row][q][dst] = ((DEQUANT4_COEFF_INIT[idx]
                    [(x & 1) + ((x >> 2) & 1)]
                    as u32)
                    * pps.scaling_matrix4[i][x] as u32)
                    << shift;
            }
        }
    }
}

/// `init_dequant_tables()` (h264_ps.c).
fn init_dequant_tables(pps: &mut Pps, sps: &Sps) {
    init_dequant4_coeff_table(pps, sps);
    pps.dequant8_coeff = [None; 6];

    if pps.transform_8x8_mode != 0 {
        init_dequant8_coeff_table(pps, sps);
    }
    if sps.transform_bypass != 0 {
        for i in 0..6 {
            for x in 0..16 {
                let row = pps.dequant4_coeff[i];
                pps.dequant4_buffer[row][0][x] = 1 << 6;
            }
        }
        if pps.transform_8x8_mode != 0 {
            for i in 0..6 {
                for x in 0..64 {
                    let Some(row) = pps.dequant8_coeff[i] else {
                        continue;
                    };
                    pps.dequant8_buffer[row][0][x] = 1 << 6;
                }
            }
        }
    }
}

/// `build_qp_table()` (h264_ps.c).
fn build_qp_table(pps: &mut Pps, t: usize, index: i32, depth: i32) {
    let max_qp = 51 + 6 * (depth - 8);
    for i in 0..=max_qp as usize {
        pps.chroma_qp_table[t][i] = CHROMA_QP[(depth - 8) as usize]
            [(i as i32 + index).clamp(0, max_qp) as usize];
    }
}

/// `more_rbsp_data_in_pps()` (h264_ps.c).
fn more_rbsp_data_in_pps(sps: &Sps, avctx: &AVCodecContext) -> bool {
    let profile_idc = sps.profile_idc;

    if (profile_idc == 66 || profile_idc == 77 || profile_idc == 88)
        && (sps.constraint_set_flags & 7) != 0
    {
        av_log(
            Some(&avctx.opts),
            AV_LOG_VERBOSE,
            "Current profile doesn't provide more RBSP data in PPS, skipping\n",
        );
        return false;
    }

    true
}

/// `remove_pps()` (h264_ps.c).
fn remove_pps(ps: &mut H264ParamSets, id: usize) {
    av_refstruct_unref(&mut ps.pps_list[id]);
}

/// `remove_sps()` (h264_ps.c).
fn remove_sps(ps: &mut H264ParamSets, id: usize) {
    av_refstruct_unref(&mut ps.sps_list[id]);
}

/// `ff_h264_ps_uninit()` (h264_ps.c).
pub fn ff_h264_ps_uninit(ps: &mut H264ParamSets) {
    for i in 0..MAX_SPS_COUNT {
        av_refstruct_unref(&mut ps.sps_list[i]);
    }

    for i in 0..MAX_PPS_COUNT {
        av_refstruct_unref(&mut ps.pps_list[i]);
    }

    av_refstruct_unref(&mut ps.pps);
    ps.sps = None;
}

/// `ff_h264_decode_seq_parameter_set()` (h264_ps.c).
pub fn ff_h264_decode_seq_parameter_set(
    gb: &mut GetBitContext<'_>,
    avctx: &AVCodecContext,
    ps: &mut H264ParamSets,
    ignore_truncation: bool,
) -> i32 {
    let mut sps = match av_refstruct_allocz::<Sps>() {
        Some(s) => s,
        None => return AVERROR_ENOMEM,
    };

    {
        let sps_mut = sps.data_mut().expect("fresh refstruct is unique");
        if decode_sps_body(gb, avctx, ps, ignore_truncation, sps_mut).is_err() {
            return AVERROR_INVALIDDATA;
        }
    }

    let sps_id = sps.data().sps_id as usize;
    /* check if this is a repeat of an already parsed SPS, then keep the
     * original one. otherwise drop all PPSes that depend on it. */
    if let Some(existing) = ps.sps_list[sps_id].as_ref()
        && existing.data() == sps.data()
    {
        return 0;
    }
    remove_sps(ps, sps_id);
    ps.sps_list[sps_id] = Some(sps);

    0
}

/// Body of `ff_h264_decode_seq_parameter_set()`; `sps` is zero-initialised.
fn decode_sps_body(
    gb: &mut GetBitContext<'_>,
    avctx: &AVCodecContext,
    ps: &mut H264ParamSets,
    ignore_truncation: bool,
    sps: &mut Sps,
) -> Result<(), i32> {
    let mut data_size = gb.get_bits_bytesize(true);
    if data_size > DATA_SIZE as i32 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            "Truncating likely oversized SPS\n",
        );
        data_size = DATA_SIZE as i32;
    }
    let mut data_size = data_size as usize;
    {
        let buf = gb.buffer();
        let n = data_size.min(buf.len());
        sps.data[..n].copy_from_slice(&buf[..n]);
    }

    // Re-add the removed stop bit (may be used by hwaccels).
    let size_in_bits = gb.get_bits_count() + gb.bits_left();
    if size_in_bits & 7 == 0 && data_size < DATA_SIZE {
        sps.data[data_size] = 0x80;
        data_size += 1;
    }
    sps.data_size = data_size;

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
    let sps_id = get_ue_golomb_31(gb);

    if sps_id >= MAX_SPS_COUNT as i32 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("sps_id {sps_id} out of range\n"),
        );
        return Err(AVERROR_INVALIDDATA);
    }

    sps.sps_id = sps_id as u32;
    sps.time_offset_length = 24;
    sps.profile_idc = profile_idc;
    sps.constraint_set_flags = constraint_set_flags;
    sps.level_idc = level_idc;
    sps.vui.video_full_range_flag = -1;

    for row in sps.scaling_matrix4.iter_mut() {
        row.fill(16);
    }
    for row in sps.scaling_matrix8.iter_mut() {
        row.fill(16);
    }
    sps.scaling_matrix_present = 0;
    sps.vui.matrix_coeffs = AVCOL_SPC_UNSPECIFIED;

    if matches!(
        sps.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 144
    ) {
        sps.chroma_format_idc = get_ue_golomb_31(gb);
        if sps.chroma_format_idc > 3 {
            avpriv_request_sample(
                Some(&avctx.opts),
                &format!("chroma_format_idc {}", sps.chroma_format_idc),
            );
            return Err(AVERROR_INVALIDDATA);
        } else if sps.chroma_format_idc == 3 {
            sps.residual_color_transform_flag = gb.get_bits1() as i32;
            if sps.residual_color_transform_flag != 0 {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_ERROR,
                    "separate color planes are not supported\n",
                );
                return Err(AVERROR_INVALIDDATA);
            }
        }
        sps.bit_depth_luma = get_ue_golomb_31(gb) + 8;
        sps.bit_depth_chroma = get_ue_golomb_31(gb) + 8;
        if sps.bit_depth_chroma != sps.bit_depth_luma {
            avpriv_request_sample(
                Some(&avctx.opts),
                "Different chroma and luma bit depth",
            );
            return Err(AVERROR_INVALIDDATA);
        }
        if sps.bit_depth_luma < 8
            || sps.bit_depth_luma > 14
            || sps.bit_depth_chroma < 8
            || sps.bit_depth_chroma > 14
        {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                &format!(
                    "illegal bit depth value ({}, {})\n",
                    sps.bit_depth_luma, sps.bit_depth_chroma
                ),
            );
            return Err(AVERROR_INVALIDDATA);
        }
        sps.transform_bypass = gb.get_bits1() as i32;
        let present = gb.get_bits1() != 0;
        let ret = decode_scaling_matrices(
            gb,
            false,
            None,
            None,
            sps.chroma_format_idc,
            false,
            true,
            present,
            &mut sps.scaling_matrix_present_mask,
            &mut sps.scaling_matrix4,
            &mut sps.scaling_matrix8,
        )?;
        sps.scaling_matrix_present |= ret;
    } else {
        sps.chroma_format_idc = 1;
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
    }

    let log2_max_frame_num_minus4 = get_ue_golomb_31(gb);
    if log2_max_frame_num_minus4 < MIN_LOG2_MAX_FRAME_NUM - 4
        || log2_max_frame_num_minus4 > MAX_LOG2_MAX_FRAME_NUM - 4
    {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!(
                "log2_max_frame_num_minus4 out of range (0-12): {log2_max_frame_num_minus4}\n"
            ),
        );
        return Err(AVERROR_INVALIDDATA);
    }
    sps.log2_max_frame_num = log2_max_frame_num_minus4 + 4;

    sps.poc_type = get_ue_golomb_31(gb);

    if sps.poc_type == 0 {
        let t = get_ue_golomb_31(gb);
        if t > 12 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                &format!("log2_max_poc_lsb ({t}) is out of range\n"),
            );
            return Err(AVERROR_INVALIDDATA);
        }
        sps.log2_max_poc_lsb = t + 4;
    } else if sps.poc_type == 1 {
        sps.delta_pic_order_always_zero_flag = gb.get_bits1() as i32;
        sps.offset_for_non_ref_pic = get_se_golomb_long(gb);
        sps.offset_for_top_to_bottom_field = get_se_golomb_long(gb);

        if sps.offset_for_non_ref_pic == i32::MIN
            || sps.offset_for_top_to_bottom_field == i32::MIN
        {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                "offset_for_non_ref_pic or offset_for_top_to_bottom_field is out of range\n",
            );
            return Err(AVERROR_INVALIDDATA);
        }

        sps.poc_cycle_length = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);

        if sps.poc_cycle_length as u32 >= sps.offset_for_ref_frame.len() as u32 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_ERROR,
                &format!("poc_cycle_length overflow {}\n", sps.poc_cycle_length),
            );
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..sps.poc_cycle_length.max(0) as usize {
            sps.offset_for_ref_frame[i] = get_se_golomb_long(gb);
            if sps.offset_for_ref_frame[i] == i32::MIN {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_ERROR,
                    "offset_for_ref_frame is out of range\n",
                );
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else if sps.poc_type != 2 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("illegal POC type {}\n", sps.poc_type),
        );
        return Err(AVERROR_INVALIDDATA);
    }

    sps.ref_frame_count = get_ue_golomb_31(gb);
    if avctx.codec_tag() == mktag(b'S', b'M', b'V', b'2') as u32 {
        sps.ref_frame_count = sps.ref_frame_count.max(2);
    }
    if sps.ref_frame_count > H264_MAX_DPB_FRAMES {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("too many reference frames {}\n", sps.ref_frame_count),
        );
        return Err(AVERROR_INVALIDDATA);
    }
    sps.gaps_in_frame_num_allowed_flag = gb.get_bits1() as i32;
    sps.mb_width = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) + 1;
    sps.mb_height = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) + 1;

    sps.frame_mbs_only_flag = gb.get_bits1() as i32;

    if sps.mb_height as u32 >= i32::MAX as u32 / 2 {
        av_log(Some(&avctx.opts), AV_LOG_ERROR, "height overflow\n");
        return Err(AVERROR_INVALIDDATA);
    }
    sps.mb_height *= 2 - sps.frame_mbs_only_flag;

    if sps.frame_mbs_only_flag == 0 {
        sps.mb_aff = gb.get_bits1() as i32;
    } else {
        sps.mb_aff = 0;
    }

    if sps.mb_width as u32 >= i32::MAX as u32 / 16
        || sps.mb_height as u32 >= i32::MAX as u32 / 16
        || av_image_check_size(
            sps.mb_width.wrapping_mul(16) as u32,
            sps.mb_height.wrapping_mul(16) as u32,
            Some(&avctx.opts),
        ) != 0
    {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "mb_width/height overflow\n",
        );
        return Err(AVERROR_INVALIDDATA);
    }

    sps.direct_8x8_inference_flag = gb.get_bits1() as i32;

    sps.crop = gb.get_bits1() as i32;
    if sps.crop != 0 {
        let crop_left = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;
        let crop_right = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;
        let crop_top = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;
        let crop_bottom = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;
        let width = 16 * sps.mb_width;
        let height = 16 * sps.mb_height;

        if avctx.flags2() & AV_CODEC_FLAG2_IGNORE_CROP != 0 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_DEBUG,
                &format!(
                    "discarding sps cropping, original values are l:{crop_left} r:{crop_right} t:{crop_top} b:{crop_bottom}\n"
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
                || crop_left
                    .wrapping_add(crop_right)
                    .wrapping_mul(step_x as u32)
                    >= width as u32
                || crop_top
                    .wrapping_add(crop_bottom)
                    .wrapping_mul(step_y as u32)
                    >= height as u32
            {
                av_log(
                    Some(&avctx.opts),
                    AV_LOG_ERROR,
                    &format!(
                        "crop values invalid {crop_left} {crop_right} {crop_top} {crop_bottom} / {width} {height}\n"
                    ),
                );
                return Err(AVERROR_INVALIDDATA);
            }

            sps.crop_left = crop_left.wrapping_mul(step_x as u32);
            sps.crop_right = crop_right.wrapping_mul(step_x as u32);
            sps.crop_top = crop_top.wrapping_mul(step_y as u32);
            sps.crop_bottom = crop_bottom.wrapping_mul(step_y as u32);
        }
    } else {
        sps.crop_left = 0;
        sps.crop_right = 0;
        sps.crop_top = 0;
        sps.crop_bottom = 0;
        sps.crop = 0;
    }

    /* SPS is zero-initialized; set the default unspecified SAR here so
     * ff_set_sar() gets {0,1} when VUI is absent. decode_vui_parameters()
     * overwrites it if VUI provides explicit SAR. */
    sps.vui.sar = AVRational::new(0, 1);

    sps.vui_parameters_present_flag = gb.get_bits1() as i32;
    if sps.vui_parameters_present_flag != 0 {
        decode_vui_parameters(gb, avctx, sps)?;
    }

    if gb.bits_left() < 0 {
        let idx = sps.vui_parameters_present_flag as usize;
        av_log_once(
            Some(&avctx.opts),
            if ignore_truncation {
                AV_LOG_WARNING
            } else {
                AV_LOG_ERROR
            },
            AV_LOG_DEBUG,
            &mut ps.overread_warning_printed[idx],
            &format!(
                "Overread {} by {} bits\n",
                if sps.vui_parameters_present_flag != 0 {
                    "VUI"
                } else {
                    "SPS"
                },
                -gb.bits_left()
            ),
        );
        if !ignore_truncation {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    /* if the maximum delay is not stored in the SPS, derive it based on the
     * level */
    if sps.bitstream_restriction_flag == 0
        && (sps.ref_frame_count != 0 || avctx.strict_std_compliance() >= FF_COMPLIANCE_STRICT as i32)
    {
        sps.num_reorder_frames = H264_MAX_DPB_FRAMES - 1;
        for (level, dpb_mbs) in LEVEL_MAX_DPB_MBS {
            if level == sps.level_idc {
                sps.num_reorder_frames = (dpb_mbs / sps.mb_width.wrapping_mul(sps.mb_height))
                    .min(sps.num_reorder_frames);
                break;
            }
        }
    }

    if avctx.option_int("debug") & FF_DEBUG_PICT_INFO != 0 {
        const CSP: [&str; 4] = ["Gray", "420", "422", "444"];
        let frame_type = if sps.frame_mbs_only_flag != 0 {
            "FRM"
        } else if sps.mb_aff != 0 {
            "MB-AFF"
        } else {
            "PIC-AFF"
        };
        let direct = if sps.direct_8x8_inference_flag != 0 {
            "8B8"
        } else {
            ""
        };
        let vui = if sps.vui_parameters_present_flag != 0 {
            "VUI"
        } else {
            ""
        };
        let timing_num = if sps.timing_info_present_flag != 0 {
            sps.num_units_in_tick
        } else {
            0
        };
        let timing_den = if sps.timing_info_present_flag != 0 {
            sps.time_scale
        } else {
            0
        };
        let reo = if sps.bitstream_restriction_flag != 0 {
            sps.num_reorder_frames
        } else {
            -1
        };
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            &format!(
                "sps:{} profile:{}/{} poc:{} ref:{} {}x{} {} {} crop:{}/{}/{}/{} {} {} {}/{} b{} reo:{}\n",
                sps_id,
                sps.profile_idc,
                sps.level_idc,
                sps.poc_type,
                sps.ref_frame_count,
                sps.mb_width,
                sps.mb_height,
                frame_type,
                direct,
                sps.crop_left,
                sps.crop_right,
                sps.crop_top,
                sps.crop_bottom,
                vui,
                CSP[sps.chroma_format_idc as usize],
                timing_num,
                timing_den,
                sps.bit_depth_luma,
                reo
            ),
        );
    }

    Ok(())
}

/// `ff_h264_decode_picture_parameter_set()` (h264_ps.c).
pub fn ff_h264_decode_picture_parameter_set(
    gb: &mut GetBitContext<'_>,
    avctx: &AVCodecContext,
    ps: &mut H264ParamSets,
    bit_length: i32,
) -> i32 {
    let pps_id = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;

    if pps_id >= MAX_PPS_COUNT as u32 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("pps_id {pps_id} out of range\n"),
        );
        return AVERROR_INVALIDDATA;
    }

    let mut pps = match av_refstruct_alloc_ext::<Pps>(Pps::default(), 0, None, None) {
        Some(p) => p,
        None => return AVERROR_ENOMEM,
    };

    let ret = {
        let pps_mut = pps.data_mut().expect("fresh refstruct is unique");
        decode_pps_body(gb, avctx, ps, bit_length, pps_id, pps_mut)
    };
    if let Err(ret) = ret {
        return ret;
    }

    remove_pps(ps, pps_id as usize);
    ps.pps_list[pps_id as usize] = Some(pps);

    0
}

/// Body of `ff_h264_decode_picture_parameter_set()`.
fn decode_pps_body(
    gb: &mut GetBitContext<'_>,
    avctx: &AVCodecContext,
    ps: &mut H264ParamSets,
    bit_length: i32,
    pps_id: u32,
    pps: &mut Pps,
) -> Result<(), i32> {
    let mut data_size = gb.get_bits_bytesize(true);
    if data_size > DATA_SIZE as i32 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            &format!(
                "Truncating likely oversized PPS ({} > {})\n",
                data_size, DATA_SIZE
            ),
        );
        data_size = DATA_SIZE as i32;
    }
    let mut data_size = data_size as usize;
    {
        let buf = gb.buffer();
        let n = data_size.min(buf.len());
        pps.data[..n].copy_from_slice(&buf[..n]);
    }

    // Re-add the removed stop bit (may be used by hwaccels).
    let size_in_bits = gb.get_bits_count() + gb.bits_left();
    if size_in_bits & 7 == 0 && data_size < DATA_SIZE {
        pps.data[data_size] = 0x80;
        data_size += 1;
    }
    pps.data_size = data_size;

    pps.pps_id = pps_id;
    pps.sps_id = get_ue_golomb_31(gb) as u32;
    if pps.sps_id >= MAX_SPS_COUNT as u32 || ps.sps_list[pps.sps_id as usize].is_none() {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("sps_id {} out of range\n", pps.sps_id),
        );
        return Err(AVERROR_INVALIDDATA);
    }
    let sps_struct =
        av_refstruct_ref_c(ps.sps_list[pps.sps_id as usize].as_ref().expect("sps present"));
    let sps = sps_struct.data();

    if sps.bit_depth_luma > 14 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            &format!("Invalid luma bit depth={}\n", sps.bit_depth_luma),
        );
        return Err(AVERROR_INVALIDDATA);
    } else if sps.bit_depth_luma == 11 || sps.bit_depth_luma == 13 {
        avpriv_report_missing_feature(
            Some(&avctx.opts),
            &format!("Unimplemented luma bit depth={}", sps.bit_depth_luma),
        );
        return Err(AVERROR_PATCHWELCOME);
    }

    pps.cabac = gb.get_bits1() as i32;
    pps.pic_order_present = gb.get_bits1() as i32;
    pps.slice_group_count = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) + 1;
    if pps.slice_group_count > 1 {
        pps.mb_slice_group_map_type = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        avpriv_report_missing_feature(Some(&avctx.opts), "FMO");
        return Err(AVERROR_PATCHWELCOME);
    }
    pps.ref_count[0] = (get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32).wrapping_add(1);
    pps.ref_count[1] = (get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32).wrapping_add(1);
    if pps.ref_count[0].wrapping_sub(1) > 32 - 1 || pps.ref_count[1].wrapping_sub(1) > 32 - 1 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_ERROR,
            "reference overflow (pps)\n",
        );
        return Err(AVERROR_INVALIDDATA);
    }

    let qp_bd_offset = 6 * (sps.bit_depth_luma - 8);

    pps.weighted_pred = gb.get_bits1() as i32;
    pps.weighted_bipred_idc = gb.get_bits(2) as i32;
    pps.init_qp = ((get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32)
        .wrapping_add(26)
        .wrapping_add(qp_bd_offset as u32)) as i32;
    pps.init_qs = ((get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32)
        .wrapping_add(26)
        .wrapping_add(qp_bd_offset as u32)) as i32;
    pps.chroma_qp_index_offset[0] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
    if !(-12..=12).contains(&pps.chroma_qp_index_offset[0]) {
        return Err(AVERROR_INVALIDDATA);
    }

    pps.deblocking_filter_parameters_present = gb.get_bits1() as i32;
    pps.constrained_intra_pred = gb.get_bits1() as i32;
    pps.redundant_pic_cnt_present = gb.get_bits1() as i32;

    pps.transform_8x8_mode = 0;
    pps.scaling_matrix4 = sps.scaling_matrix4;
    pps.scaling_matrix8 = sps.scaling_matrix8;

    let bits_left = bit_length - gb.get_bits_count();
    if bits_left > 0 && more_rbsp_data_in_pps(sps, avctx) {
        pps.transform_8x8_mode = gb.get_bits1() as i32;
        pps.pic_scaling_matrix_present_flag = gb.get_bits1() as i32;
        decode_scaling_matrices(
            gb,
            sps.scaling_matrix_present != 0,
            Some(&sps.scaling_matrix4),
            Some(&sps.scaling_matrix8),
            sps.chroma_format_idc,
            pps.transform_8x8_mode != 0,
            false,
            pps.pic_scaling_matrix_present_flag != 0,
            &mut pps.pic_scaling_matrix_present_mask,
            &mut pps.scaling_matrix4,
            &mut pps.scaling_matrix8,
        )?;
        // second_chroma_qp_index_offset
        pps.chroma_qp_index_offset[1] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        if !(-12..=12).contains(&pps.chroma_qp_index_offset[1]) {
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        pps.chroma_qp_index_offset[1] = pps.chroma_qp_index_offset[0];
    }

    build_qp_table(
        pps,
        0,
        pps.chroma_qp_index_offset[0],
        sps.bit_depth_luma,
    );
    build_qp_table(
        pps,
        1,
        pps.chroma_qp_index_offset[1],
        sps.bit_depth_luma,
    );

    init_dequant_tables(pps, sps);

    if pps.chroma_qp_index_offset[0] != pps.chroma_qp_index_offset[1] {
        pps.chroma_qp_diff = 1;
    }

    if avctx.option_int("debug") & FF_DEBUG_PICT_INFO != 0 {
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            &format!(
                "pps:{} sps:{} {} slice_groups:{} ref:{}/{} {} qp:{}/{}/{}/{} {} {} {} {}\n",
                pps_id,
                pps.sps_id,
                if pps.cabac != 0 { "CABAC" } else { "CAVLC" },
                pps.slice_group_count,
                pps.ref_count[0],
                pps.ref_count[1],
                if pps.weighted_pred != 0 {
                    "weighted"
                } else {
                    ""
                },
                pps.init_qp,
                pps.init_qs,
                pps.chroma_qp_index_offset[0],
                pps.chroma_qp_index_offset[1],
                if pps.deblocking_filter_parameters_present != 0 {
                    "LPAR"
                } else {
                    ""
                },
                if pps.constrained_intra_pred != 0 {
                    "CONSTR"
                } else {
                    ""
                },
                if pps.redundant_pic_cnt_present != 0 {
                    "REDU"
                } else {
                    ""
                },
                if pps.transform_8x8_mode != 0 {
                    "8x8DCT"
                } else {
                    ""
                },
            ),
        );
    }

    pps.sps = Some(sps_struct);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;

    fn avctx() -> AVCodecContext {
        avcodec_alloc_context3(None)
    }

    #[test]
    fn chroma_qp_table_matches_c() {
        // 8-bit row is the identity with the H.264 duplicate entries.
        assert_eq!(
            &CHROMA_QP[0][..52],
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37,
                37, 38, 38, 38, 39, 39, 39, 39,
            ]
        );
        // 10-bit row starts at 12 (6 * (10 - 8)).
        assert_eq!(&CHROMA_QP[2][..12], &[0; 12]);
        assert_eq!(&CHROMA_QP[2][12..64], &[12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 41, 42, 43, 44, 44, 45, 46, 46, 47, 47, 48, 48, 49, 49, 49, 50, 50, 50, 51, 51, 51, 51]);
        // 14-bit row: 36 leading zeros then the 52 chroma values ending at 75.
        assert_eq!(CHROMA_QP[6][35], 0);
        assert_eq!(CHROMA_QP[6][36], 36);
        assert_eq!(CHROMA_QP[6][87], 75);
    }

    #[test]
    fn quant_tables_match_c() {
        for (q, (&rem, &div)) in QUANT_REM6.iter().zip(QUANT_DIV6.iter()).enumerate() {
            assert_eq!(rem, (q % 6) as u8, "rem q={q}");
            assert_eq!(div, (q / 6) as u8, "div q={q}");
        }
    }

    #[test]
    fn baseline_sps_pps_roundtrip() {
        // SPS/PPS from ffmpeg 9.1 libx264 baseline (Annex B, emulation
        // prevention bytes removed).
        const SPS: &[u8] = &[
            0x67, 0x42, 0xc0, 0x0a, 0xd9, 0x04, 0x7b, 0x01, 0x10, 0x00, 0x00, 0x00, 0x10, 0x00,
            0x00, 0x00, 0xa0, 0xf1, 0x22, 0x64, 0x80, 0x00,
        ];
        const PPS: &[u8] = &[0x68, 0xcb, 0x83, 0xcb, 0x20];

        let mut ps = H264ParamSets::new();
        let avctx = avctx();
        // The NAL header byte is consumed by the NAL splitter; the SPS
        // parser sees the payload starting at profile_idc.
        let mut gb = GetBitContext::init_get_bits(&SPS[1..]);
        let ret = ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false);
        assert_eq!(ret, 0);
        let sps = ps.sps_list[0].as_ref().unwrap().data();
        assert_eq!(sps.profile_idc, 66);
        assert_eq!(sps.level_idc, 10);
        assert_eq!(sps.poc_type, 2);
        assert_eq!(sps.ref_frame_count, 3);
        assert_eq!(sps.mb_width, 4);
        assert_eq!(sps.mb_height, 3);
        assert_eq!(sps.frame_mbs_only_flag, 1);
        assert_eq!(sps.direct_8x8_inference_flag, 1);
        assert_eq!(sps.vui_parameters_present_flag, 1);
        assert_eq!(sps.vui.aspect_ratio_idc, 1);
        assert_eq!(sps.vui.sar, AVRational::new(1, 1));
        assert_eq!(sps.timing_info_present_flag, 1);
        assert_eq!(sps.num_units_in_tick, 1);
        assert_eq!(sps.time_scale, 10);
        assert_eq!(sps.bitstream_restriction_flag, 1);
        assert_eq!(sps.num_reorder_frames, 0);
        assert_eq!(sps.max_dec_frame_buffering, 3);

        let mut gb = GetBitContext::init_get_bits(&PPS[1..]);
        let ret = ff_h264_decode_picture_parameter_set(
            &mut gb,
            &avctx,
            &mut ps,
            (PPS.len() as i32 - 1) * 8,
        );
        assert_eq!(ret, 0);
        let pps = ps.pps_list[0].as_ref().unwrap().data();
        assert_eq!(pps.pps_id, 0);
        assert_eq!(pps.sps_id, 0);
        assert_eq!(pps.cabac, 0);
        assert_eq!(pps.ref_count, [3, 1]);
        assert_eq!(pps.init_qp, 23);
        assert_eq!(pps.init_qs, 26);
        assert_eq!(pps.chroma_qp_index_offset, [-2, -2]);
        assert_eq!(pps.deblocking_filter_parameters_present, 1);
        assert_eq!(pps.transform_8x8_mode, 0);
        assert!(pps.dequant8_coeff.iter().all(|x| x.is_none()));
        // dequant4_coeff[0][0][0] = dequant4_init[0][0] * scaling[0] << (div6[0]+2)
        //                       = 10 * 16 << 2 = 640.
        assert_eq!(pps.dequant4(0, 0, 0), 10u32 * 16 << 2);
        assert_eq!(pps.chroma_qp_table[0][0], 0);
        assert_eq!(pps.chroma_qp_table[0][51], 39);
    }

    #[test]
    fn invalid_sps_id_rejected() {
        // ue(32) -> sps_id out of range.
        let mut gb = GetBitContext::init_get_bits(&[0x00, 0x00, 0x00]);
        let mut ps = H264ParamSets::new();
        let avctx = avctx();
        assert_eq!(
            ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn uninit_clears_lists() {
        let mut ps = H264ParamSets::new();
        let avctx = avctx();
        const SPS: &[u8] = &[
            0x67, 0x42, 0xc0, 0x0a, 0xd9, 0x04, 0x7b, 0x01, 0x10, 0x00, 0x00, 0x00, 0x10, 0x00,
            0x00, 0x00, 0xa0, 0xf1, 0x22, 0x64, 0x80, 0x00,
        ];
        let mut gb = GetBitContext::init_get_bits(&SPS[1..]);
        assert_eq!(ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false), 0);
        assert!(ps.sps_list[0].is_some());
        ff_h264_ps_uninit(&mut ps);
        assert!(ps.sps_list.iter().all(|x| x.is_none()));
        assert!(ps.pps_list.iter().all(|x| x.is_none()));
        assert!(ps.pps.is_none());
        assert!(ps.sps.is_none());
    }
}
