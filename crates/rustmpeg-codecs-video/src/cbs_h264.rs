//! `libavcodec/cbs_h264.c` + `cbs_h264_syntax_template.c` + the H.264 parts of
//! `cbs_h2645.c` / `cbs_sei.c` / `cbs_sei_syntax_template.c` /
//! `h2645_parse.c` / `cbs.h` / `cbs_internal.h` — H.264 coded bitstream
//! syntax (FFmpeg release/9.1).
//!
//! This is a self-contained port: the sibling `cbs`, `cbs_h2645`, `cbs_h265`
//! and `cbs_bsf` modules are independent ports, so the shared machinery
//! (bitstream unit/fragment types, Exp-Golomb range-checked readers, NAL
//! splitting, RBSP extraction, SEI message lists) is inlined here exactly as
//! the C headers define it.  All integer math is bit-exact with the C.
//!
//! # Rust model
//!
//! * `CodedBitstreamH264Context` replaces `CodedBitstreamContext` +
//!   `CodedBitstreamH264Context` (the codec private data).  Parameter sets are
//!   owned `Box`es; the context stores a deep copy of the most recent SPS/PPS
//!   for each id (the C shares the refcounted struct; see "Documented limits").
//! * `CodedBitstreamUnit::data` is an owned `Vec<u8>` (the C points into the
//!   fragment buffer or the RBSP buffer).
//! * The read/write syntax template is expressed once through the [`CbsRw`]
//!   trait (the C uses the `#include`-twice macro trick).  [`CbsRw`] is
//!   implemented for [`GetBitContext`] (read) and [`PutBitContext`] (write).
//! * Errors are the exact upstream `i32` AVERROR values, returned as
//!   `Result<_, i32>`; `0` is success.
//!
//! # Documented limits
//!
//! * The context's parameter-set copies are independent of the unit content
//!   (the C shares one refcounted struct).  Mutating a unit's SPS/PPS in place
//!   is therefore not visible to the context until the next write re-replaces
//!   it; all standard read/write flows are unaffected.
//! * `ff_cbs_make_unit_refcounted` / `make_unit_writable` are no-ops: content
//!   is always owned (never a shared non-refcounted pointer).
//! * The write-side `put_bits_left < width` ENOSPC check is omitted because
//!   [`PutBitContext`] is growable (the C uses a fixed 1 MiB buffer that it
//!   reallocates on ENOSPC); in-bounds writes are byte-identical.
//! * Tracing (`ff_cbs_trace_header`) logs at `AV_LOG_TRACE` when
//!   `trace_enable` is set; the per-element trace callbacks of `cbs.c` are not
//!   ported (they only format log output).
//! * `SEIRawFramePackingArrangement` (the common/H.265 payload) is not
//!   reachable for H.264: payload type 45 resolves to the H.264-specific
//!   descriptor first, exactly as `ff_cbs_sei_find_type` does.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_util::char::{av_log2, ceil_log2};
use rustmpeg_util::error::{averror, AVERROR_BUG, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_VERBOSE, AV_LOG_WARNING};
use rustmpeg_util::AV_INPUT_BUFFER_PADDING_SIZE;

// ---------------------------------------------------------------------------
// libavcodec/defs.h / h264.h / sei.h / h2645_parse.h constants
// ---------------------------------------------------------------------------

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
pub const CBS_AV_INPUT_BUFFER_PADDING_SIZE: usize = AV_INPUT_BUFFER_PADDING_SIZE;

pub const AVERROR_ENOMEM: i32 = averror(12);
pub const AVERROR_EINVAL: i32 = averror(22);
pub const AVERROR_ENOSYS: i32 = averror(38);
pub const AVERROR_ENOSPC: i32 = averror(28);
pub const AVERROR_ERANGE: i32 = averror(34);
pub const AVERROR_EAGAIN: i32 = averror(11);
pub const AVERROR_ENOENT: i32 = averror(2);

/// `enum AVDiscard` (libavcodec/defs.h).
pub const AVDISCARD_NONE: i32 = -16;
pub const AVDISCARD_DEFAULT: i32 = 0;
pub const AVDISCARD_NONREF: i32 = 8;
pub const AVDISCARD_BIDIR: i32 = 16;
pub const AVDISCARD_NONINTRA: i32 = 24;
pub const AVDISCARD_NONKEY: i32 = 32;
pub const AVDISCARD_ALL: i32 = 48;

/// `enum` NAL unit type codes (libavcodec/h264.h, Table 7-1).
pub const H264_NAL_UNSPECIFIED: u32 = 0;
pub const H264_NAL_SLICE: u32 = 1;
pub const H264_NAL_DPA: u32 = 2;
pub const H264_NAL_DPB: u32 = 3;
pub const H264_NAL_DPC: u32 = 4;
pub const H264_NAL_IDR_SLICE: u32 = 5;
pub const H264_NAL_SEI: u32 = 6;
pub const H264_NAL_SPS: u32 = 7;
pub const H264_NAL_PPS: u32 = 8;
pub const H264_NAL_AUD: u32 = 9;
pub const H264_NAL_END_SEQUENCE: u32 = 10;
pub const H264_NAL_END_STREAM: u32 = 11;
pub const H264_NAL_FILLER_DATA: u32 = 12;
pub const H264_NAL_SPS_EXT: u32 = 13;
pub const H264_NAL_PREFIX: u32 = 14;
pub const H264_NAL_SUB_SPS: u32 = 15;
pub const H264_NAL_DPS: u32 = 16;
pub const H264_NAL_RESERVED17: u32 = 17;
pub const H264_NAL_RESERVED18: u32 = 18;
pub const H264_NAL_AUXILIARY_SLICE: u32 = 19;
pub const H264_NAL_EXTEN_SLICE: u32 = 20;
pub const H264_NAL_DEPTH_EXTEN_SLICE: u32 = 21;
pub const H264_NAL_RESERVED22: u32 = 22;
pub const H264_NAL_RESERVED23: u32 = 23;

pub const H264_MAX_SPS_COUNT: usize = 32;
pub const H264_MAX_PPS_COUNT: usize = 256;
pub const H264_MAX_DPB_FRAMES: usize = 16;
pub const H264_MAX_REFS: usize = 2 * H264_MAX_DPB_FRAMES;
pub const H264_MAX_RPLM_COUNT: usize = H264_MAX_REFS + 1;
pub const H264_MAX_MMCO_COUNT: usize = H264_MAX_REFS * 2 + 3;
pub const H264_MAX_SLICE_GROUPS: usize = 8;
pub const H264_MAX_CPB_CNT: usize = 32;
pub const H264_MAX_MB_PIC_SIZE: u32 = 139264;
pub const H264_MAX_MB_WIDTH: u32 = 1055;
pub const H264_MAX_MB_HEIGHT: u32 = 1055;
pub const H264_MAX_WIDTH: u32 = H264_MAX_MB_WIDTH * 16;
pub const H264_MAX_HEIGHT: u32 = H264_MAX_MB_HEIGHT * 16;

/// `enum SEIType` subset used by the H.264 CBS (libavcodec/sei.h).
pub const SEI_TYPE_BUFFERING_PERIOD: u32 = 0;
pub const SEI_TYPE_PIC_TIMING: u32 = 1;
pub const SEI_TYPE_PAN_SCAN_RECT: u32 = 2;
pub const SEI_TYPE_FILLER_PAYLOAD: u32 = 3;
pub const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: u32 = 4;
pub const SEI_TYPE_USER_DATA_UNREGISTERED: u32 = 5;
pub const SEI_TYPE_RECOVERY_POINT: u32 = 6;
pub const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: u32 = 19;
pub const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: u32 = 45;
pub const SEI_TYPE_DISPLAY_ORIENTATION: u32 = 47;
pub const SEI_TYPE_DECODED_PICTURE_HASH: u32 = 132;
pub const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: u32 = 137;
pub const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: u32 = 144;
pub const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: u32 = 147;
pub const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: u32 = 148;

/// `H2645_FLAG_*` (libavcodec/h2645_parse.h).
pub const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
pub const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;
pub const H2645_FLAG_USE_REF: i32 = 1 << 2;

/// `MAX_FRAGMENT_SEI_MESSAGES` (libavcodec/cbs_sei.c).
pub const MAX_FRAGMENT_SEI_MESSAGES: i32 = 1024;

/// `MAX_UINT_BITS(length)` (libavcodec/cbs_internal.h).
#[inline]
pub const fn max_uint_bits(length: i32) -> u32 {
    if length >= 32 {
        u32::MAX
    } else if length <= 0 {
        0
    } else {
        (1u32 << length) - 1
    }
}

/// `MAX_INT_BITS(length)` (libavcodec/cbs_internal.h).
#[inline]
pub const fn max_int_bits(length: i32) -> i32 {
    ((1i64 << (length - 1)) - 1) as i32
}

/// `MIN_INT_BITS(length)` (libavcodec/cbs_internal.h).
#[inline]
pub const fn min_int_bits(length: i32) -> i32 {
    (-(1i64 << (length - 1))) as i32
}

/// `ff_ctz` (libavutil/intmath.h) — count trailing zeros.
#[inline]
pub fn ff_ctz(v: u32) -> u32 {
    v.trailing_zeros()
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_h264.h — raw syntax structures (field types/order exact)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawNALUnitHeader {
    pub nal_ref_idc: u8,
    pub nal_unit_type: u8,
    pub svc_extension_flag: u8,
    pub avc_3d_extension_flag: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264RawScalingList {
    pub delta_scale: [i8; 64],
}

impl Default for H264RawScalingList {
    fn default() -> Self {
        Self { delta_scale: [0; 64] }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawHRD {
    pub cpb_cnt_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub bit_rate_value_minus1: [u32; H264_MAX_CPB_CNT],
    pub cpb_size_value_minus1: [u32; H264_MAX_CPB_CNT],
    pub cbr_flag: [u8; H264_MAX_CPB_CNT],
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub time_offset_length: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawVUI {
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
    pub timing_info_present_flag: u8,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate_flag: u8,
    pub nal_hrd_parameters_present_flag: u8,
    pub nal_hrd_parameters: H264RawHRD,
    pub vcl_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters: H264RawHRD,
    pub low_delay_hrd_flag: u8,
    pub pic_struct_present_flag: u8,
    pub bitstream_restriction_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_mb_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
    pub max_num_reorder_frames: u8,
    pub max_dec_frame_buffering: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264RawSPS {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub profile_idc: u8,
    pub constraint_set0_flag: u8,
    pub constraint_set1_flag: u8,
    pub constraint_set2_flag: u8,
    pub constraint_set3_flag: u8,
    pub constraint_set4_flag: u8,
    pub constraint_set5_flag: u8,
    pub reserved_zero_2bits: u8,
    pub level_idc: u8,
    pub seq_parameter_set_id: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub qpprime_y_zero_transform_bypass_flag: u8,
    pub seq_scaling_matrix_present_flag: u8,
    pub seq_scaling_list_present_flag: [u8; 12],
    pub scaling_list_4x4: [H264RawScalingList; 6],
    pub scaling_list_8x8: [H264RawScalingList; 6],
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: u8,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    pub offset_for_ref_frame: [i32; 256],
    pub max_num_ref_frames: u8,
    pub gaps_in_frame_num_allowed_flag: u8,
    pub pic_width_in_mbs_minus1: u16,
    pub pic_height_in_map_units_minus1: u16,
    pub frame_mbs_only_flag: u8,
    pub mb_adaptive_frame_field_flag: u8,
    pub direct_8x8_inference_flag: u8,
    pub frame_cropping_flag: u8,
    pub frame_crop_left_offset: u16,
    pub frame_crop_right_offset: u16,
    pub frame_crop_top_offset: u16,
    pub frame_crop_bottom_offset: u16,
    pub vui_parameters_present_flag: u8,
    pub vui: H264RawVUI,
}

impl Default for H264RawSPS {
    fn default() -> Self {
        Self {
            nal_unit_header: H264RawNALUnitHeader::default(),
            profile_idc: 0,
            constraint_set0_flag: 0,
            constraint_set1_flag: 0,
            constraint_set2_flag: 0,
            constraint_set3_flag: 0,
            constraint_set4_flag: 0,
            constraint_set5_flag: 0,
            reserved_zero_2bits: 0,
            level_idc: 0,
            seq_parameter_set_id: 0,
            chroma_format_idc: 0,
            separate_colour_plane_flag: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: 0,
            seq_scaling_matrix_present_flag: 0,
            seq_scaling_list_present_flag: [0; 12],
            scaling_list_4x4: [H264RawScalingList::default(); 6],
            scaling_list_8x8: [H264RawScalingList::default(); 6],
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: 0,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: [0; 256],
            max_num_ref_frames: 0,
            gaps_in_frame_num_allowed_flag: 0,
            pic_width_in_mbs_minus1: 0,
            pic_height_in_map_units_minus1: 0,
            frame_mbs_only_flag: 0,
            mb_adaptive_frame_field_flag: 0,
            direct_8x8_inference_flag: 0,
            frame_cropping_flag: 0,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: 0,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: 0,
            vui_parameters_present_flag: 0,
            vui: H264RawVUI::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSPSExtension {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub seq_parameter_set_id: u8,
    pub aux_format_idc: u8,
    pub bit_depth_aux_minus8: u8,
    pub alpha_incr_flag: u8,
    pub alpha_opaque_value: u16,
    pub alpha_transparent_value: u16,
    pub additional_extension_flag: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H264RawPPS {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    pub entropy_coding_mode_flag: u8,
    pub bottom_field_pic_order_in_frame_present_flag: u8,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub run_length_minus1: [u16; H264_MAX_SLICE_GROUPS],
    pub top_left: [u16; H264_MAX_SLICE_GROUPS],
    pub bottom_right: [u16; H264_MAX_SLICE_GROUPS],
    pub slice_group_change_direction_flag: u8,
    pub slice_group_change_rate_minus1: u16,
    pub pic_size_in_map_units_minus1: u16,
    /// C: `uint8_t *slice_group_id` (+ ref).  `None` = not set (write errors).
    pub slice_group_id: Option<Vec<u8>>,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub weighted_pred_flag: u8,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub deblocking_filter_control_present_flag: u8,
    pub constrained_intra_pred_flag: u8,
    pub more_rbsp_data: u8,
    pub redundant_pic_cnt_present_flag: u8,
    pub transform_8x8_mode_flag: u8,
    pub pic_scaling_matrix_present_flag: u8,
    pub pic_scaling_list_present_flag: [u8; 12],
    pub scaling_list_4x4: [H264RawScalingList; 6],
    pub scaling_list_8x8: [H264RawScalingList; 6],
    pub second_chroma_qp_index_offset: i8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawAUD {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub primary_pic_type: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIBufferingPeriodNal {
    pub initial_cpb_removal_delay: [u32; H264_MAX_CPB_CNT],
    pub initial_cpb_removal_delay_offset: [u32; H264_MAX_CPB_CNT],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIBufferingPeriod {
    pub seq_parameter_set_id: u8,
    pub nal: H264RawSEIBufferingPeriodNal,
    pub vcl: H264RawSEIBufferingPeriodNal,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIPicTimestamp {
    pub ct_type: u8,
    pub nuit_field_based_flag: u8,
    pub counting_type: u8,
    pub full_timestamp_flag: u8,
    pub discontinuity_flag: u8,
    pub cnt_dropped_flag: u8,
    pub n_frames: u8,
    pub seconds_flag: u8,
    pub seconds_value: u8,
    pub minutes_flag: u8,
    pub minutes_value: u8,
    pub hours_flag: u8,
    pub hours_value: u8,
    pub time_offset: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIPicTiming {
    pub cpb_removal_delay: u32,
    pub dpb_output_delay: u32,
    pub pic_struct: u8,
    pub clock_timestamp_flag: [u8; 3],
    pub timestamp: [H264RawSEIPicTimestamp; 3],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIPanScanRect {
    pub pan_scan_rect_id: u32,
    pub pan_scan_rect_cancel_flag: u8,
    pub pan_scan_cnt_minus1: u8,
    pub pan_scan_rect_left_offset: [i32; 3],
    pub pan_scan_rect_right_offset: [i32; 3],
    pub pan_scan_rect_top_offset: [i32; 3],
    pub pan_scan_rect_bottom_offset: [i32; 3],
    pub pan_scan_rect_repetition_period: u16,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIRecoveryPoint {
    pub recovery_frame_cnt: u16,
    pub exact_match_flag: u8,
    pub broken_link_flag: u8,
    pub changing_slice_group_idc: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264RawFilmGrainCharacteristics {
    pub film_grain_characteristics_cancel_flag: u8,
    pub film_grain_model_id: u8,
    pub separate_colour_description_present_flag: u8,
    pub film_grain_bit_depth_luma_minus8: u8,
    pub film_grain_bit_depth_chroma_minus8: u8,
    pub film_grain_full_range_flag: u8,
    pub film_grain_colour_primaries: u8,
    pub film_grain_transfer_characteristics: u8,
    pub film_grain_matrix_coefficients: u8,
    pub blending_mode_id: u8,
    pub log2_scale_factor: u8,
    pub comp_model_present_flag: [u8; 3],
    pub num_intensity_intervals_minus1: [u8; 3],
    pub num_model_values_minus1: [u8; 3],
    pub intensity_interval_lower_bound: [[u8; 256]; 3],
    pub intensity_interval_upper_bound: [[u8; 256]; 3],
    pub comp_model_value: [[[i16; 6]; 256]; 3],
    pub film_grain_characteristics_repetition_period: u8,
}

impl Default for H264RawFilmGrainCharacteristics {
    fn default() -> Self {
        Self {
            film_grain_characteristics_cancel_flag: 0,
            film_grain_model_id: 0,
            separate_colour_description_present_flag: 0,
            film_grain_bit_depth_luma_minus8: 0,
            film_grain_bit_depth_chroma_minus8: 0,
            film_grain_full_range_flag: 0,
            film_grain_colour_primaries: 0,
            film_grain_transfer_characteristics: 0,
            film_grain_matrix_coefficients: 0,
            blending_mode_id: 0,
            log2_scale_factor: 0,
            comp_model_present_flag: [0; 3],
            num_intensity_intervals_minus1: [0; 3],
            num_model_values_minus1: [0; 3],
            intensity_interval_lower_bound: [[0; 256]; 3],
            intensity_interval_upper_bound: [[0; 256]; 3],
            comp_model_value: [[[0; 6]; 256]; 3],
            film_grain_characteristics_repetition_period: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIFramePackingArrangement {
    pub frame_packing_arrangement_id: u32,
    pub frame_packing_arrangement_cancel_flag: u8,
    pub frame_packing_arrangement_type: u8,
    pub quincunx_sampling_flag: u8,
    pub content_interpretation_type: u8,
    pub spatial_flipping_flag: u8,
    pub frame0_flipped_flag: u8,
    pub field_views_flag: u8,
    pub current_frame_is_frame0_flag: u8,
    pub frame0_self_contained_flag: u8,
    pub frame1_self_contained_flag: u8,
    pub frame0_grid_position_x: u8,
    pub frame0_grid_position_y: u8,
    pub frame1_grid_position_x: u8,
    pub frame1_grid_position_y: u8,
    pub frame_packing_arrangement_repetition_period: u16,
    pub frame_packing_arrangement_extension_flag: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawSEIDisplayOrientation {
    pub display_orientation_cancel_flag: u8,
    pub hor_flip: u8,
    pub ver_flip: u8,
    pub anticlockwise_rotation: u16,
    pub display_orientation_repetition_period: u16,
    pub display_orientation_extension_flag: u8,
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_sei.h — SEI raw structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawFillerPayload {
    pub payload_size: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataRegistered {
    pub itu_t_t35_country_code: u8,
    pub itu_t_t35_country_code_extension_byte: u8,
    /// Payload bytes after the country-code prefix (`data_length` bytes).
    pub data: Vec<u8>,
    pub data_length: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataUnregistered {
    pub uuid_iso_iec_11578: [u8; 16],
    /// Payload bytes after the 16-byte UUID (`data_length` bytes).
    pub data: Vec<u8>,
    pub data_length: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawDecodedPictureHash {
    pub dph_sei_hash_type: u8,
    pub dph_sei_single_component_flag: u8,
    pub dph_sei_picture_md5: [[u8; 16]; 3],
    pub dph_sei_picture_crc: [u16; 3],
    pub dph_sei_picture_checksum: [u32; 3],
    pub dph_sei_reserved_zero_7bits: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawMasteringDisplayColourVolume {
    pub display_primaries_x: [u16; 3],
    pub display_primaries_y: [u16; 3],
    pub white_point_x: u16,
    pub white_point_y: u16,
    pub max_display_mastering_luminance: u32,
    pub min_display_mastering_luminance: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawContentLightLevelInfo {
    pub max_content_light_level: u16,
    pub max_pic_average_light_level: u16,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawAlternativeTransferCharacteristics {
    pub preferred_transfer_characteristics: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawAmbientViewingEnvironment {
    pub ambient_illuminance: u32,
    pub ambient_light_x: u16,
    pub ambient_light_y: u16,
}

/// `SEIMessageState` (libavcodec/cbs_sei.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIMessageState {
    pub payload_type: u32,
    pub payload_size: u32,
    pub extension_present: u8,
}

/// Decoded SEI payload (the C `void *payload` cast to the descriptor struct).
#[derive(Debug, Clone)]
pub enum SeiPayload {
    Unknown(Vec<u8>),
    Filler(SEIRawFillerPayload),
    UserDataRegistered(SEIRawUserDataRegistered),
    UserDataUnregistered(SEIRawUserDataUnregistered),
    DecodedPictureHash(SEIRawDecodedPictureHash),
    MasteringDisplayColourVolume(SEIRawMasteringDisplayColourVolume),
    ContentLightLevelInfo(SEIRawContentLightLevelInfo),
    AlternativeTransferCharacteristics(SEIRawAlternativeTransferCharacteristics),
    AmbientViewingEnvironment(SEIRawAmbientViewingEnvironment),
    BufferingPeriod(H264RawSEIBufferingPeriod),
    PicTiming(H264RawSEIPicTiming),
    PanScanRect(H264RawSEIPanScanRect),
    RecoveryPoint(H264RawSEIRecoveryPoint),
    FilmGrainCharacteristics(H264RawFilmGrainCharacteristics),
    H264FramePackingArrangement(H264RawSEIFramePackingArrangement),
    DisplayOrientation(H264RawSEIDisplayOrientation),
}

impl Default for SeiPayload {
    fn default() -> Self {
        SeiPayload::Unknown(Vec::new())
    }
}

/// `SEIRawMessage` (libavcodec/cbs_sei.h).
#[derive(Debug, Clone, Default)]
pub struct SEIRawMessage {
    pub payload_type: u32,
    pub payload_size: u32,
    pub payload: SeiPayload,
    pub extension_data: Option<Vec<u8>>,
    pub extension_bit_length: usize,
}

/// `SEIRawMessageList` (libavcodec/cbs_sei.h).
#[derive(Debug, Clone, Default)]
pub struct SEIRawMessageList {
    pub messages: Vec<SEIRawMessage>,
}

#[derive(Debug, Clone, Default)]
pub struct H264RawSEI {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub message_list: SEIRawMessageList,
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_h264.h — slice structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264RawSliceHeader {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub first_mb_in_slice: u32,
    pub slice_type: u8,
    pub pic_parameter_set_id: u8,
    pub colour_plane_id: u8,
    pub frame_num: u16,
    pub field_pic_flag: u8,
    pub bottom_field_flag: u8,
    pub idr_pic_id: u16,
    pub pic_order_cnt_lsb: u16,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub redundant_pic_cnt: u8,
    pub direct_spatial_mv_pred_flag: u8,
    pub num_ref_idx_active_override_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub ref_pic_list_modification_flag_l0: u8,
    pub ref_pic_list_modification_flag_l1: u8,
    pub rplm_l0: [H264RawRplm; H264_MAX_RPLM_COUNT],
    pub rplm_l1: [H264RawRplm; H264_MAX_RPLM_COUNT],
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    pub luma_weight_l0_flag: [u8; H264_MAX_REFS],
    pub luma_weight_l0: [i8; H264_MAX_REFS],
    pub luma_offset_l0: [i8; H264_MAX_REFS],
    pub chroma_weight_l0_flag: [u8; H264_MAX_REFS],
    pub chroma_weight_l0: [[i8; 2]; H264_MAX_REFS],
    pub chroma_offset_l0: [[i8; 2]; H264_MAX_REFS],
    pub luma_weight_l1_flag: [u8; H264_MAX_REFS],
    pub luma_weight_l1: [i8; H264_MAX_REFS],
    pub luma_offset_l1: [i8; H264_MAX_REFS],
    pub chroma_weight_l1_flag: [u8; H264_MAX_REFS],
    pub chroma_weight_l1: [[i8; 2]; H264_MAX_REFS],
    pub chroma_offset_l1: [[i8; 2]; H264_MAX_REFS],
    pub no_output_of_prior_pics_flag: u8,
    pub long_term_reference_flag: u8,
    pub adaptive_ref_pic_marking_mode_flag: u8,
    pub mmco: [H264RawMmco; H264_MAX_MMCO_COUNT],
    pub cabac_init_idc: u8,
    pub slice_qp_delta: i8,
    pub sp_for_switch_flag: u8,
    pub slice_qs_delta: i8,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_group_change_cycle: u16,
}

impl Default for H264RawSliceHeader {
    fn default() -> Self {
        Self {
            nal_unit_header: H264RawNALUnitHeader::default(),
            first_mb_in_slice: 0,
            slice_type: 0,
            pic_parameter_set_id: 0,
            colour_plane_id: 0,
            frame_num: 0,
            field_pic_flag: 0,
            bottom_field_flag: 0,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0; 2],
            redundant_pic_cnt: 0,
            direct_spatial_mv_pred_flag: 0,
            num_ref_idx_active_override_flag: 0,
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            ref_pic_list_modification_flag_l0: 0,
            ref_pic_list_modification_flag_l1: 0,
            rplm_l0: [H264RawRplm::default(); H264_MAX_RPLM_COUNT],
            rplm_l1: [H264RawRplm::default(); H264_MAX_RPLM_COUNT],
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight_l0_flag: [0; H264_MAX_REFS],
            luma_weight_l0: [0; H264_MAX_REFS],
            luma_offset_l0: [0; H264_MAX_REFS],
            chroma_weight_l0_flag: [0; H264_MAX_REFS],
            chroma_weight_l0: [[0; 2]; H264_MAX_REFS],
            chroma_offset_l0: [[0; 2]; H264_MAX_REFS],
            luma_weight_l1_flag: [0; H264_MAX_REFS],
            luma_weight_l1: [0; H264_MAX_REFS],
            luma_offset_l1: [0; H264_MAX_REFS],
            chroma_weight_l1_flag: [0; H264_MAX_REFS],
            chroma_weight_l1: [[0; 2]; H264_MAX_REFS],
            chroma_offset_l1: [[0; 2]; H264_MAX_REFS],
            no_output_of_prior_pics_flag: 0,
            long_term_reference_flag: 0,
            adaptive_ref_pic_marking_mode_flag: 0,
            mmco: [H264RawMmco::default(); H264_MAX_MMCO_COUNT],
            cabac_init_idc: 0,
            slice_qp_delta: 0,
            sp_for_switch_flag: 0,
            slice_qs_delta: 0,
            disable_deblocking_filter_idc: 0,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            slice_group_change_cycle: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawRplm {
    pub modification_of_pic_nums_idc: u8,
    pub abs_diff_pic_num_minus1: i32,
    pub long_term_pic_num: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawMmco {
    pub memory_management_control_operation: u8,
    pub difference_of_pic_nums_minus1: i32,
    pub long_term_pic_num: u8,
    pub long_term_frame_idx: u8,
    pub max_long_term_frame_idx_plus1: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H264RawSlice {
    pub header: H264RawSliceHeader,
    /// C: `uint8_t *data` (+ `data_ref`).  `None` = header only.
    pub data: Option<Vec<u8>>,
    pub data_size: usize,
    pub data_bit_start: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawFiller {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub filler_size: u32,
}

// ---------------------------------------------------------------------------
// libavcodec/cbs.h — unit / fragment / context
// ---------------------------------------------------------------------------

/// Decomposed content of a [`CodedBitstreamUnit`] (the C `void *content`).
#[derive(Debug, Clone)]
pub enum CbsUnitContent {
    Sps(Box<H264RawSPS>),
    SpsExt(Box<H264RawSPSExtension>),
    Pps(Box<H264RawPPS>),
    Slice(Box<H264RawSlice>),
    Aud(Box<H264RawAUD>),
    Sei(Box<H264RawSEI>),
    Filler(Box<H264RawFiller>),
    NalHeader(Box<H264RawNALUnitHeader>),
}

/// `CodedBitstreamUnit` (libavcodec/cbs.h).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamUnit {
    /// `type` — the NAL unit type for H.264.
    pub nal_unit_type: u32,
    /// `data` + `data_size` — owned copy of the directly-parsable bitstream.
    pub data: Option<Vec<u8>>,
    pub data_size: usize,
    /// `data_bit_padding` — bits to ignore in the final byte.
    pub data_bit_padding: usize,
    /// `content` — decomposed form (`None` if not decomposed).
    pub content: Option<CbsUnitContent>,
}

impl CodedBitstreamUnit {
    /// `ff_cbs_append_unit_data` helper: set the bitstream form.
    pub fn set_data(&mut self, data: Vec<u8>) {
        self.data_size = data.len();
        self.data = Some(data);
    }
}

/// `CodedBitstreamFragment` (libavcodec/cbs.h).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamFragment {
    pub data: Option<Vec<u8>>,
    pub data_size: usize,
    pub data_bit_padding: usize,
    pub units: Vec<CodedBitstreamUnit>,
}

/// `CodedBitstreamH2645Context` + `CodedBitstreamH264Context` (the codec
/// private data).  `sps`/`pps` hold the most recent parameter set per id.
#[derive(Debug, Clone)]
pub struct CodedBitstreamH264Context {
    /// `common.mp4` — stream is MP4 (AVCC) format.
    pub mp4: bool,
    /// `common.nal_length_size` — MP4 NAL length field size.
    pub nal_length_size: i32,
    /// `common.nb_sei_messages` — SEI messages read from the current fragment.
    pub nb_sei_messages: i32,
    /// `sps` — refstruct references in C; owned copies here.
    pub sps: [Option<Box<H264RawSPS>>; H264_MAX_SPS_COUNT],
    /// `pps` — refstruct references in C; owned copies here.
    pub pps: [Option<Box<H264RawPPS>>; H264_MAX_PPS_COUNT],
    /// `active_sps` — index into `sps` (C pointer).
    pub active_sps: Option<usize>,
    /// `active_pps` — index into `pps` (C pointer).
    pub active_pps: Option<usize>,
    /// `last_slice_nal_unit_type`.
    pub last_slice_nal_unit_type: u8,
    /// `CodedBitstreamContext::trace_enable`.
    pub trace_enable: bool,
}

impl Default for CodedBitstreamH264Context {
    fn default() -> Self {
        Self {
            mp4: false,
            nal_length_size: 0,
            nb_sei_messages: 0,
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            active_sps: None,
            active_pps: None,
            last_slice_nal_unit_type: 0,
            trace_enable: false,
        }
    }
}

impl CodedBitstreamH264Context {
    /// `ff_cbs_init(ctx, AV_CODEC_ID_H264, log_ctx)`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_cbs_trace_header` (cbs.c) — logs at `AV_LOG_TRACE` when enabled.
    pub fn trace_header(&self, name: &str) {
        if self.trace_enable {
            av_log(None, AV_LOG_TRACE, name);
            av_log(None, AV_LOG_TRACE, "\n");
        }
    }

    /// `ff_cbs_flush` → `cbs_h264_flush`.
    pub fn flush(&mut self) {
        cbs_h264_flush(self);
    }
}

// ---------------------------------------------------------------------------
// libavcodec/cbs.c + cbs_h2645.c — range-checked bitstream primitives.
//
// These are the exact bodies of ff_cbs_read_unsigned / ff_cbs_read_simple_
// unsigned / ff_cbs_read_ue_golomb / ff_cbs_read_se_golomb / ff_cbs_read_signed
// and the write counterparts.  Range checks use the upstream unsigned/signed
// comparisons; errors are AVERROR_INVALIDDATA.
// ---------------------------------------------------------------------------

/// `ff_cbs_read_unsigned` (cbs.c).
pub fn cbs_read_unsigned(
    gbc: &mut GetBitContext,
    width: i32,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    debug_assert!(width > 0 && width <= 32);
    if gbc.bits_left() < width {
        av_log(None, AV_LOG_ERROR, "Invalid value: bitstream ended.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    let value = gbc.get_bits_long(width);
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "Value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `ff_cbs_read_simple_unsigned` (cbs.c).
pub fn cbs_read_simple_unsigned(gbc: &mut GetBitContext, width: i32) -> Result<u32, i32> {
    cbs_read_unsigned(gbc, width, 0, u32::MAX)
}

/// `ff_cbs_read_ue_golomb` (cbs_h2645.c).
pub fn cbs_read_ue_golomb(
    gbc: &mut GetBitContext,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    let max_length = gbc.bits_left().min(32);
    let leading_bits = if max_length > 0 {
        gbc.show_bits_long(max_length)
    } else {
        0
    };
    if leading_bits == 0 {
        av_log(None, AV_LOG_ERROR, "Invalid ue-golomb code.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    let leading_zeroes = max_length - 1 - av_log2(leading_bits);
    gbc.skip_bits_long(leading_zeroes);
    if gbc.bits_left() < leading_zeroes + 1 {
        av_log(None, AV_LOG_ERROR, "Invalid ue-golomb code: bitstream ended.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    let value = gbc.get_bits_long(leading_zeroes + 1).wrapping_sub(1);
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "ue-golomb value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `ff_cbs_read_se_golomb` (cbs_h2645.c).
pub fn cbs_read_se_golomb(
    gbc: &mut GetBitContext,
    range_min: i32,
    range_max: i32,
) -> Result<i32, i32> {
    let max_length = gbc.bits_left().min(32);
    let leading_bits = if max_length > 0 {
        gbc.show_bits_long(max_length)
    } else {
        0
    };
    if leading_bits == 0 {
        av_log(None, AV_LOG_ERROR, "Invalid se-golomb code.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    let leading_zeroes = max_length - 1 - av_log2(leading_bits);
    gbc.skip_bits_long(leading_zeroes);
    if gbc.bits_left() < leading_zeroes + 1 {
        av_log(None, AV_LOG_ERROR, "Invalid se-golomb code: bitstream ended.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    let unsigned_value = gbc.get_bits_long(leading_zeroes + 1);
    let value = if unsigned_value & 1 != 0 {
        -((unsigned_value / 2) as i32)
    } else {
        (unsigned_value / 2) as i32
    };
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "se-golomb value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `ff_cbs_read_signed` (cbs.c).
pub fn cbs_read_signed(
    gbc: &mut GetBitContext,
    width: i32,
    range_min: i32,
    range_max: i32,
) -> Result<i32, i32> {
    debug_assert!(width > 0 && width <= 32);
    if gbc.bits_left() < width {
        av_log(None, AV_LOG_ERROR, "Invalid value: bitstream ended.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    let value = gbc.get_sbits(width);
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "Signed value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `ff_cbs_write_unsigned` (cbs.c).  The `put_bits_left` ENOSPC check is
/// omitted (growable writer; see module docs).
pub fn cbs_write_unsigned(
    pbc: &mut PutBitContext,
    width: i32,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    debug_assert!(width > 0 && width <= 32);
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "Value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    pbc.put_bits(width, value as u64);
    Ok(())
}

/// `ff_cbs_write_simple_unsigned` (cbs.c).
pub fn cbs_write_simple_unsigned(pbc: &mut PutBitContext, width: i32, value: u32) -> Result<(), i32> {
    cbs_write_unsigned(pbc, width, value, 0, max_uint_bits(width))
}

/// `ff_cbs_write_ue_golomb` (cbs_h2645.c).
pub fn cbs_write_ue_golomb(
    pbc: &mut PutBitContext,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "ue-golomb value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    debug_assert!(value != u32::MAX);
    let len = av_log2(value.wrapping_add(1));
    pbc.put_bits(len, 0);
    if len + 1 < 32 {
        pbc.put_bits(len + 1, value.wrapping_add(1) as u64);
    } else {
        pbc.put_bits32(value.wrapping_add(1));
    }
    Ok(())
}

/// `ff_cbs_write_se_golomb` (cbs_h2645.c).
pub fn cbs_write_se_golomb(
    pbc: &mut PutBitContext,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> Result<(), i32> {
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "se-golomb value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    debug_assert!(value != i32::MIN);
    let uvalue = if value == 0 {
        0
    } else if value > 0 {
        2 * (value as u32) - 1
    } else {
        2 * value.unsigned_abs()
    };
    let len = av_log2(uvalue.wrapping_add(1));
    pbc.put_bits(len, 0);
    if len + 1 < 32 {
        pbc.put_bits(len + 1, uvalue.wrapping_add(1) as u64);
    } else {
        pbc.put_bits32(uvalue.wrapping_add(1));
    }
    Ok(())
}

/// `ff_cbs_write_signed` (cbs.c).
pub fn cbs_write_signed(
    pbc: &mut PutBitContext,
    width: i32,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> Result<(), i32> {
    debug_assert!(width > 0 && width <= 32);
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "Signed value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    // C: put_bits63(pbc, width, zero_extend(value, width)); put_bits masks.
    pbc.put_bits(width, value as u32 as u64);
    Ok(())
}

// ---------------------------------------------------------------------------
// The read/write syntax template.
//
// cbs_h264.c includes cbs_h264_syntax_template.c twice with different macros
// (READ / WRITE).  Rust expresses this once: every syntax function is generic
// over CbsRw, implemented by GetBitContext (read) and PutBitContext (write).
// Field accesses go through &mut so the read impl stores the parsed value and
// the write impl serialises the current one; infer() assigns on read and
// range-checks on write, exactly like the C macros.
// ---------------------------------------------------------------------------

/// Read/write direction of the syntax template (the C `#ifdef READ`).
pub trait CbsRw {
    /// `true` for the GetBitContext (read) instantiation.
    fn read_mode(&self) -> bool;

    fn xu_u8(&mut self, f: &mut u8, width: i32, min: u32, max: u32) -> Result<(), i32>;
    fn xu_u16(&mut self, f: &mut u16, width: i32, min: u32, max: u32) -> Result<(), i32>;
    fn xu_u32(&mut self, f: &mut u32, width: i32, min: u32, max: u32) -> Result<(), i32>;
    fn xue_u8(&mut self, f: &mut u8, min: u32, max: u32) -> Result<(), i32>;
    fn xue_u16(&mut self, f: &mut u16, min: u32, max: u32) -> Result<(), i32>;
    fn xue_u32(&mut self, f: &mut u32, min: u32, max: u32) -> Result<(), i32>;
    fn xue_i16(&mut self, f: &mut i16, min: u32, max: u32) -> Result<(), i32>;
    fn xue_i32(&mut self, f: &mut i32, min: u32, max: u32) -> Result<(), i32>;
    fn xi_i8(&mut self, f: &mut i8, width: i32, min: i32, max: i32) -> Result<(), i32>;
    fn xi_i16(&mut self, f: &mut i16, width: i32, min: i32, max: i32) -> Result<(), i32>;
    fn xi_i32(&mut self, f: &mut i32, width: i32, min: i32, max: i32) -> Result<(), i32>;
    fn xse_i8(&mut self, f: &mut i8, min: i32, max: i32) -> Result<(), i32>;
    fn xse_i16(&mut self, f: &mut i16, min: i32, max: i32) -> Result<(), i32>;
    fn xse_i32(&mut self, f: &mut i32, min: i32, max: i32) -> Result<(), i32>;
    /// `fixed(width, name, value)` — consume `width` bits equal to `value`.
    fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32>;
    /// `bit_position(rw)` — `get_bits_count` / `put_bits_count`.
    fn bit_position(&self) -> i32;
    /// `more_rbsp_data(var)` — read: set `*f` from the bitstream; write: use
    /// the existing field value (C `#define more_rbsp_data(var) (var)`).
    fn more_rbsp_data(&mut self, f: &mut u8) -> Result<(), i32>;
    /// `show_bits(rw, n)` — peek without consuming (read side only).
    fn show_bits(&self, n: i32) -> u32;
    fn infer_u8(&mut self, f: &mut u8, value: u8) -> Result<(), i32>;
    fn infer_u16(&mut self, f: &mut u16, value: u16) -> Result<(), i32>;
    fn infer_u32(&mut self, f: &mut u32, value: u32) -> Result<(), i32>;
    fn infer_i8(&mut self, f: &mut i8, value: i8) -> Result<(), i32>;
    fn infer_i16(&mut self, f: &mut i16, value: i16) -> Result<(), i32>;
    fn infer_i32(&mut self, f: &mut i32, value: i32) -> Result<(), i32>;
}

impl<'a> CbsRw for GetBitContext<'a> {
    fn read_mode(&self) -> bool {
        true
    }
    fn xu_u8(&mut self, f: &mut u8, width: i32, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_unsigned(self, width, min, max)? as u8;
        Ok(())
    }
    fn xu_u16(&mut self, f: &mut u16, width: i32, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_unsigned(self, width, min, max)? as u16;
        Ok(())
    }
    fn xu_u32(&mut self, f: &mut u32, width: i32, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_unsigned(self, width, min, max)?;
        Ok(())
    }
    fn xue_u8(&mut self, f: &mut u8, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_ue_golomb(self, min, max)? as u8;
        Ok(())
    }
    fn xue_u16(&mut self, f: &mut u16, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_ue_golomb(self, min, max)? as u16;
        Ok(())
    }
    fn xue_u32(&mut self, f: &mut u32, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_ue_golomb(self, min, max)?;
        Ok(())
    }
    fn xue_i16(&mut self, f: &mut i16, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_ue_golomb(self, min, max)? as i16;
        Ok(())
    }
    fn xue_i32(&mut self, f: &mut i32, min: u32, max: u32) -> Result<(), i32> {
        *f = cbs_read_ue_golomb(self, min, max)? as i32;
        Ok(())
    }
    fn xi_i8(&mut self, f: &mut i8, width: i32, min: i32, max: i32) -> Result<(), i32> {
        *f = cbs_read_signed(self, width, min, max)? as i8;
        Ok(())
    }
    fn xi_i16(&mut self, f: &mut i16, width: i32, min: i32, max: i32) -> Result<(), i32> {
        *f = cbs_read_signed(self, width, min, max)? as i16;
        Ok(())
    }
    fn xi_i32(&mut self, f: &mut i32, width: i32, min: i32, max: i32) -> Result<(), i32> {
        *f = cbs_read_signed(self, width, min, max)?;
        Ok(())
    }
    fn xse_i8(&mut self, f: &mut i8, min: i32, max: i32) -> Result<(), i32> {
        *f = cbs_read_se_golomb(self, min, max)? as i8;
        Ok(())
    }
    fn xse_i16(&mut self, f: &mut i16, min: i32, max: i32) -> Result<(), i32> {
        *f = cbs_read_se_golomb(self, min, max)? as i16;
        Ok(())
    }
    fn xse_i32(&mut self, f: &mut i32, min: i32, max: i32) -> Result<(), i32> {
        *f = cbs_read_se_golomb(self, min, max)?;
        Ok(())
    }
    fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32> {
        cbs_read_unsigned(self, width, value, value)?;
        Ok(())
    }
    fn infer_u8(&mut self, f: &mut u8, value: u8) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
    fn infer_u16(&mut self, f: &mut u16, value: u16) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
    fn infer_u32(&mut self, f: &mut u32, value: u32) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
    fn infer_i8(&mut self, f: &mut i8, value: i8) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
    fn infer_i16(&mut self, f: &mut i16, value: i16) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
    fn infer_i32(&mut self, f: &mut i32, value: i32) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
    fn bit_position(&self) -> i32 {
        self.get_bits_count()
    }
    fn more_rbsp_data(&mut self, f: &mut u8) -> Result<(), i32> {
        *f = ff_cbs_h2645_read_more_rbsp_data(self) as u8;
        Ok(())
    }
    fn show_bits(&self, n: i32) -> u32 {
        self.show_bits(n)
    }
}

impl CbsRw for PutBitContext {
    fn read_mode(&self) -> bool {
        false
    }
    fn xu_u8(&mut self, f: &mut u8, width: i32, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_unsigned(self, width, *f as u32, min, max)
    }
    fn xu_u16(&mut self, f: &mut u16, width: i32, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_unsigned(self, width, *f as u32, min, max)
    }
    fn xu_u32(&mut self, f: &mut u32, width: i32, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_unsigned(self, width, *f, min, max)
    }
    fn xue_u8(&mut self, f: &mut u8, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_ue_golomb(self, *f as u32, min, max)
    }
    fn xue_u16(&mut self, f: &mut u16, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_ue_golomb(self, *f as u32, min, max)
    }
    fn xue_u32(&mut self, f: &mut u32, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_ue_golomb(self, *f, min, max)
    }
    fn xue_i16(&mut self, f: &mut i16, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_ue_golomb(self, *f as u32, min, max)
    }
    fn xue_i32(&mut self, f: &mut i32, min: u32, max: u32) -> Result<(), i32> {
        cbs_write_ue_golomb(self, *f as u32, min, max)
    }
    fn xi_i8(&mut self, f: &mut i8, width: i32, min: i32, max: i32) -> Result<(), i32> {
        cbs_write_signed(self, width, *f as i32, min, max)
    }
    fn xi_i16(&mut self, f: &mut i16, width: i32, min: i32, max: i32) -> Result<(), i32> {
        cbs_write_signed(self, width, *f as i32, min, max)
    }
    fn xi_i32(&mut self, f: &mut i32, width: i32, min: i32, max: i32) -> Result<(), i32> {
        cbs_write_signed(self, width, *f, min, max)
    }
    fn xse_i8(&mut self, f: &mut i8, min: i32, max: i32) -> Result<(), i32> {
        cbs_write_se_golomb(self, *f as i32, min, max)
    }
    fn xse_i16(&mut self, f: &mut i16, min: i32, max: i32) -> Result<(), i32> {
        cbs_write_se_golomb(self, *f as i32, min, max)
    }
    fn xse_i32(&mut self, f: &mut i32, min: i32, max: i32) -> Result<(), i32> {
        cbs_write_se_golomb(self, *f, min, max)
    }
    fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32> {
        cbs_write_unsigned(self, width, value, value, value)
    }
    fn infer_u8(&mut self, f: &mut u8, value: u8) -> Result<(), i32> {
        if *f != value {
            av_log(None, AV_LOG_ERROR, "infer mismatch.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
    fn infer_u16(&mut self, f: &mut u16, value: u16) -> Result<(), i32> {
        if *f != value {
            av_log(None, AV_LOG_ERROR, "infer mismatch.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
    fn infer_u32(&mut self, f: &mut u32, value: u32) -> Result<(), i32> {
        if *f != value {
            av_log(None, AV_LOG_ERROR, "infer mismatch.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
    fn infer_i8(&mut self, f: &mut i8, value: i8) -> Result<(), i32> {
        if *f != value {
            av_log(None, AV_LOG_ERROR, "infer mismatch.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
    fn infer_i16(&mut self, f: &mut i16, value: i16) -> Result<(), i32> {
        if *f != value {
            av_log(None, AV_LOG_ERROR, "infer mismatch.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
    fn infer_i32(&mut self, f: &mut i32, value: i32) -> Result<(), i32> {
        if *f != value {
            av_log(None, AV_LOG_ERROR, "infer mismatch.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
    fn bit_position(&self) -> i32 {
        self.put_bits_count()
    }
    fn more_rbsp_data(&mut self, _f: &mut u8) -> Result<(), i32> {
        Ok(())
    }
    fn show_bits(&self, _n: i32) -> u32 {
        0
    }
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_h264_syntax_template.c — the syntax functions, generic over
// CbsRw (the C includes the template twice, once per direction).
// ---------------------------------------------------------------------------

/// `FUNC(rbsp_trailing_bits)`.
pub fn rbsp_trailing_bits<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
) -> Result<(), i32> {
    let _ = h264;
    rw.fixed(1, 1)?; // rbsp_stop_one_bit
    while rw.bit_position() % 8 != 0 {
        rw.fixed(1, 0)?; // rbsp_alignment_zero_bit
    }
    Ok(())
}

/// `FUNC(nal_unit_header)`.
pub fn nal_unit_header<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawNALUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    let _ = h264;
    rw.fixed(1, 0)?; // forbidden_zero_bit
    rw.xu_u8(&mut current.nal_ref_idc, 2, 0, 3)?;
    rw.xu_u8(&mut current.nal_unit_type, 5, 0, 31)?;

    if (1u32 << (current.nal_unit_type as u32)) & valid_type_mask == 0 {
        av_log(None, AV_LOG_ERROR, "Invalid NAL unit type.\n");
        return Err(AVERROR_INVALIDDATA);
    }

    if current.nal_unit_type == 14 || current.nal_unit_type == 20 || current.nal_unit_type == 21 {
        if current.nal_unit_type != 21 {
            rw.xu_u8(&mut current.svc_extension_flag, 1, 0, 1)?;
        } else {
            rw.xu_u8(&mut current.avc_3d_extension_flag, 1, 0, 1)?;
        }

        if current.svc_extension_flag != 0 {
            av_log(None, AV_LOG_ERROR, "SVC not supported.\n");
            return Err(AVERROR_PATCHWELCOME);
        } else if current.avc_3d_extension_flag != 0 {
            av_log(None, AV_LOG_ERROR, "3DAVC not supported.\n");
            return Err(AVERROR_PATCHWELCOME);
        } else {
            av_log(None, AV_LOG_ERROR, "MVC not supported.\n");
            return Err(AVERROR_PATCHWELCOME);
        }
    }

    Ok(())
}

/// `FUNC(scaling_list)`.
pub fn scaling_list<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawScalingList,
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    let _ = h264;
    let mut scale: i32 = 8;
    for i in 0..size_of_scaling_list as usize {
        rw.xse_i8(&mut current.delta_scale[i], -128, 127)?;
        scale = (scale + current.delta_scale[i] as i32 + 256) % 256;
        if scale == 0 {
            break;
        }
    }
    Ok(())
}

/// `FUNC(hrd_parameters)`.
pub fn hrd_parameters<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawHRD,
) -> Result<(), i32> {
    let _ = h264;
    rw.xue_u8(&mut current.cpb_cnt_minus1, 0, 31)?;
    rw.xu_u8(&mut current.bit_rate_scale, 4, 0, 15)?;
    rw.xu_u8(&mut current.cpb_size_scale, 4, 0, 15)?;

    for i in 0..=current.cpb_cnt_minus1 as usize {
        rw.xue_u32(&mut current.bit_rate_value_minus1[i], 0, u32::MAX - 1)?;
        rw.xue_u32(&mut current.cpb_size_value_minus1[i], 0, u32::MAX - 1)?;
        rw.xu_u8(&mut current.cbr_flag[i], 1, 0, 1)?;
    }

    rw.xu_u8(&mut current.initial_cpb_removal_delay_length_minus1, 5, 0, 31)?;
    rw.xu_u8(&mut current.cpb_removal_delay_length_minus1, 5, 0, 31)?;
    rw.xu_u8(&mut current.dpb_output_delay_length_minus1, 5, 0, 31)?;
    rw.xu_u8(&mut current.time_offset_length, 5, 0, 31)?;
    Ok(())
}

/// `FUNC(vui_parameters)`.
pub fn vui_parameters<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawVUI,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    let _ = h264;
    rw.xu_u8(&mut current.aspect_ratio_info_present_flag, 1, 0, 1)?;
    if current.aspect_ratio_info_present_flag != 0 {
        rw.xu_u8(&mut current.aspect_ratio_idc, 8, 0, 255)?;
        if current.aspect_ratio_idc == 255 {
            rw.xu_u16(&mut current.sar_width, 16, 0, 65535)?;
            rw.xu_u16(&mut current.sar_height, 16, 0, 65535)?;
        }
    } else {
        rw.infer_u8(&mut current.aspect_ratio_idc, 0)?;
    }

    rw.xu_u8(&mut current.overscan_info_present_flag, 1, 0, 1)?;
    if current.overscan_info_present_flag != 0 {
        rw.xu_u8(&mut current.overscan_appropriate_flag, 1, 0, 1)?;
    }

    rw.xu_u8(&mut current.video_signal_type_present_flag, 1, 0, 1)?;
    if current.video_signal_type_present_flag != 0 {
        rw.xu_u8(&mut current.video_format, 3, 0, 7)?;
        rw.xu_u8(&mut current.video_full_range_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.colour_description_present_flag, 1, 0, 1)?;
        if current.colour_description_present_flag != 0 {
            rw.xu_u8(&mut current.colour_primaries, 8, 0, 255)?;
            rw.xu_u8(&mut current.transfer_characteristics, 8, 0, 255)?;
            rw.xu_u8(&mut current.matrix_coefficients, 8, 0, 255)?;
        } else {
            rw.infer_u8(&mut current.colour_primaries, 2)?;
            rw.infer_u8(&mut current.transfer_characteristics, 2)?;
            rw.infer_u8(&mut current.matrix_coefficients, 2)?;
        }
    } else {
        rw.infer_u8(&mut current.video_format, 5)?;
        rw.infer_u8(&mut current.video_full_range_flag, 0)?;
        rw.infer_u8(&mut current.colour_primaries, 2)?;
        rw.infer_u8(&mut current.transfer_characteristics, 2)?;
        rw.infer_u8(&mut current.matrix_coefficients, 2)?;
    }

    rw.xu_u8(&mut current.chroma_loc_info_present_flag, 1, 0, 1)?;
    if current.chroma_loc_info_present_flag != 0 {
        rw.xue_u8(&mut current.chroma_sample_loc_type_top_field, 0, 5)?;
        rw.xue_u8(&mut current.chroma_sample_loc_type_bottom_field, 0, 5)?;
    } else {
        rw.infer_u8(&mut current.chroma_sample_loc_type_top_field, 0)?;
        rw.infer_u8(&mut current.chroma_sample_loc_type_bottom_field, 0)?;
    }

    rw.xu_u8(&mut current.timing_info_present_flag, 1, 0, 1)?;
    if current.timing_info_present_flag != 0 {
        rw.xu_u32(&mut current.num_units_in_tick, 32, 1, u32::MAX)?;
        rw.xu_u32(&mut current.time_scale, 32, 1, u32::MAX)?;
        rw.xu_u8(&mut current.fixed_frame_rate_flag, 1, 0, 1)?;
    } else {
        rw.infer_u8(&mut current.fixed_frame_rate_flag, 0)?;
    }

    rw.xu_u8(&mut current.nal_hrd_parameters_present_flag, 1, 0, 1)?;
    if current.nal_hrd_parameters_present_flag != 0 {
        hrd_parameters(rw, h264, &mut current.nal_hrd_parameters)?;
    }

    rw.xu_u8(&mut current.vcl_hrd_parameters_present_flag, 1, 0, 1)?;
    if current.vcl_hrd_parameters_present_flag != 0 {
        hrd_parameters(rw, h264, &mut current.vcl_hrd_parameters)?;
    }

    if current.nal_hrd_parameters_present_flag != 0 || current.vcl_hrd_parameters_present_flag != 0 {
        rw.xu_u8(&mut current.low_delay_hrd_flag, 1, 0, 1)?;
    } else {
        rw.infer_u8(&mut current.low_delay_hrd_flag, 1 - current.fixed_frame_rate_flag)?;
    }

    rw.xu_u8(&mut current.pic_struct_present_flag, 1, 0, 1)?;

    rw.xu_u8(&mut current.bitstream_restriction_flag, 1, 0, 1)?;
    if current.bitstream_restriction_flag != 0 {
        rw.xu_u8(&mut current.motion_vectors_over_pic_boundaries_flag, 1, 0, 1)?;
        rw.xue_u8(&mut current.max_bytes_per_pic_denom, 0, 16)?;
        rw.xue_u8(&mut current.max_bits_per_mb_denom, 0, 16)?;
        // The current version of the standard constrains this to be in
        // [0,15], but older versions allow 16.
        rw.xue_u8(&mut current.log2_max_mv_length_horizontal, 0, 16)?;
        rw.xue_u8(&mut current.log2_max_mv_length_vertical, 0, 16)?;
        rw.xue_u8(&mut current.max_num_reorder_frames, 0, H264_MAX_DPB_FRAMES as u32)?;
        rw.xue_u8(&mut current.max_dec_frame_buffering, 0, H264_MAX_DPB_FRAMES as u32)?;
    } else {
        rw.infer_u8(&mut current.motion_vectors_over_pic_boundaries_flag, 1)?;
        rw.infer_u8(&mut current.max_bytes_per_pic_denom, 2)?;
        rw.infer_u8(&mut current.max_bits_per_mb_denom, 1)?;
        rw.infer_u8(&mut current.log2_max_mv_length_horizontal, 15)?;
        rw.infer_u8(&mut current.log2_max_mv_length_vertical, 15)?;

        if matches!(sps.profile_idc, 44 | 86 | 100 | 110 | 122 | 244) && sps.constraint_set3_flag != 0 {
            rw.infer_u8(&mut current.max_num_reorder_frames, 0)?;
            rw.infer_u8(&mut current.max_dec_frame_buffering, 0)?;
        } else {
            rw.infer_u8(&mut current.max_num_reorder_frames, H264_MAX_DPB_FRAMES as u8)?;
            rw.infer_u8(&mut current.max_dec_frame_buffering, H264_MAX_DPB_FRAMES as u8)?;
        }
    }

    Ok(())
}

/// `FUNC(vui_parameters_default)`.
pub fn vui_parameters_default<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawVUI,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    let _ = h264;
    rw.infer_u8(&mut current.aspect_ratio_idc, 0)?;

    rw.infer_u8(&mut current.video_format, 5)?;
    rw.infer_u8(&mut current.video_full_range_flag, 0)?;
    rw.infer_u8(&mut current.colour_primaries, 2)?;
    rw.infer_u8(&mut current.transfer_characteristics, 2)?;
    rw.infer_u8(&mut current.matrix_coefficients, 2)?;

    rw.infer_u8(&mut current.chroma_sample_loc_type_top_field, 0)?;
    rw.infer_u8(&mut current.chroma_sample_loc_type_bottom_field, 0)?;

    rw.infer_u8(&mut current.fixed_frame_rate_flag, 0)?;
    rw.infer_u8(&mut current.low_delay_hrd_flag, 1)?;

    rw.infer_u8(&mut current.pic_struct_present_flag, 0)?;

    rw.infer_u8(&mut current.motion_vectors_over_pic_boundaries_flag, 1)?;
    rw.infer_u8(&mut current.max_bytes_per_pic_denom, 2)?;
    rw.infer_u8(&mut current.max_bits_per_mb_denom, 1)?;
    rw.infer_u8(&mut current.log2_max_mv_length_horizontal, 15)?;
    rw.infer_u8(&mut current.log2_max_mv_length_vertical, 15)?;

    if matches!(sps.profile_idc, 44 | 86 | 100 | 110 | 122 | 244) && sps.constraint_set3_flag != 0 {
        rw.infer_u8(&mut current.max_num_reorder_frames, 0)?;
        rw.infer_u8(&mut current.max_dec_frame_buffering, 0)?;
    } else {
        rw.infer_u8(&mut current.max_num_reorder_frames, H264_MAX_DPB_FRAMES as u8)?;
        rw.infer_u8(&mut current.max_dec_frame_buffering, H264_MAX_DPB_FRAMES as u8)?;
    }

    Ok(())
}

/// `FUNC(sps)`.
pub fn sps<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSPS,
) -> Result<(), i32> {
    h264.trace_header("Sequence Parameter Set");

    nal_unit_header(rw, h264, &mut current.nal_unit_header, 1 << H264_NAL_SPS)?;

    rw.xu_u8(&mut current.profile_idc, 8, 0, 255)?;

    rw.xu_u8(&mut current.constraint_set0_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.constraint_set1_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.constraint_set2_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.constraint_set3_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.constraint_set4_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.constraint_set5_flag, 1, 0, 1)?;

    rw.xu_u8(&mut current.reserved_zero_2bits, 2, 0, 0)?;

    rw.xu_u8(&mut current.level_idc, 8, 0, 255)?;

    rw.xue_u8(&mut current.seq_parameter_set_id, 0, 31)?;

    if matches!(current.profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138) {
        rw.xue_u8(&mut current.chroma_format_idc, 0, 3)?;

        if current.chroma_format_idc == 3 {
            rw.xu_u8(&mut current.separate_colour_plane_flag, 1, 0, 1)?;
        } else {
            rw.infer_u8(&mut current.separate_colour_plane_flag, 0)?;
        }

        rw.xue_u8(&mut current.bit_depth_luma_minus8, 0, 6)?;
        rw.xue_u8(&mut current.bit_depth_chroma_minus8, 0, 6)?;

        rw.xu_u8(&mut current.qpprime_y_zero_transform_bypass_flag, 1, 0, 1)?;

        rw.xu_u8(&mut current.seq_scaling_matrix_present_flag, 1, 0, 1)?;
        if current.seq_scaling_matrix_present_flag != 0 {
            let n = if current.chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..n {
                rw.xu_u8(&mut current.seq_scaling_list_present_flag[i], 1, 0, 1)?;
                if current.seq_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        scaling_list(rw, h264, &mut current.scaling_list_4x4[i], 16)?;
                    } else {
                        scaling_list(rw, h264, &mut current.scaling_list_8x8[i - 6], 64)?;
                    }
                }
            }
        }
    } else {
        rw.infer_u8(&mut current.chroma_format_idc, if current.profile_idc == 183 { 0 } else { 1 })?;

        rw.infer_u8(&mut current.separate_colour_plane_flag, 0)?;
        rw.infer_u8(&mut current.bit_depth_luma_minus8, 0)?;
        rw.infer_u8(&mut current.bit_depth_chroma_minus8, 0)?;
    }

    rw.xue_u8(&mut current.log2_max_frame_num_minus4, 0, 12)?;
    rw.xue_u8(&mut current.pic_order_cnt_type, 0, 2)?;

    if current.pic_order_cnt_type == 0 {
        rw.xue_u8(&mut current.log2_max_pic_order_cnt_lsb_minus4, 0, 12)?;
    } else if current.pic_order_cnt_type == 1 {
        rw.xu_u8(&mut current.delta_pic_order_always_zero_flag, 1, 0, 1)?;
        rw.xse_i32(&mut current.offset_for_non_ref_pic, i32::MIN + 1, i32::MAX)?;
        rw.xse_i32(&mut current.offset_for_top_to_bottom_field, i32::MIN + 1, i32::MAX)?;
        rw.xue_u8(&mut current.num_ref_frames_in_pic_order_cnt_cycle, 0, 255)?;

        for i in 0..current.num_ref_frames_in_pic_order_cnt_cycle as usize {
            rw.xse_i32(&mut current.offset_for_ref_frame[i], i32::MIN + 1, i32::MAX)?;
        }
    }

    rw.xue_u8(&mut current.max_num_ref_frames, 0, H264_MAX_DPB_FRAMES as u32)?;
    rw.xu_u8(&mut current.gaps_in_frame_num_allowed_flag, 1, 0, 1)?;

    rw.xue_u16(&mut current.pic_width_in_mbs_minus1, 0, H264_MAX_MB_WIDTH)?;
    rw.xue_u16(&mut current.pic_height_in_map_units_minus1, 0, H264_MAX_MB_HEIGHT)?;

    rw.xu_u8(&mut current.frame_mbs_only_flag, 1, 0, 1)?;
    if current.frame_mbs_only_flag == 0 {
        rw.xu_u8(&mut current.mb_adaptive_frame_field_flag, 1, 0, 1)?;
    }

    rw.xu_u8(&mut current.direct_8x8_inference_flag, 1, 0, 1)?;

    rw.xu_u8(&mut current.frame_cropping_flag, 1, 0, 1)?;
    if current.frame_cropping_flag != 0 {
        rw.xue_u16(&mut current.frame_crop_left_offset, 0, H264_MAX_WIDTH)?;
        rw.xue_u16(&mut current.frame_crop_right_offset, 0, H264_MAX_WIDTH)?;
        rw.xue_u16(&mut current.frame_crop_top_offset, 0, H264_MAX_HEIGHT)?;
        rw.xue_u16(&mut current.frame_crop_bottom_offset, 0, H264_MAX_HEIGHT)?;
    }

    rw.xu_u8(&mut current.vui_parameters_present_flag, 1, 0, 1)?;
    // H264RawSPS is Copy; take a snapshot so vui_parameters can borrow the
    // immutable SPS while current.vui is mutated.
    let sps_snapshot = *current;
    if current.vui_parameters_present_flag != 0 {
        vui_parameters(rw, h264, &mut current.vui, &sps_snapshot)?;
    } else {
        vui_parameters_default(rw, h264, &mut current.vui, &sps_snapshot)?;
    }

    rbsp_trailing_bits(rw, h264)?;

    Ok(())
}

/// `FUNC(sps_extension)`.
pub fn sps_extension<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSPSExtension,
) -> Result<(), i32> {
    h264.trace_header("Sequence Parameter Set Extension");

    nal_unit_header(rw, h264, &mut current.nal_unit_header, 1 << H264_NAL_SPS_EXT)?;

    rw.xue_u8(&mut current.seq_parameter_set_id, 0, 31)?;

    rw.xue_u8(&mut current.aux_format_idc, 0, 3)?;

    if current.aux_format_idc != 0 {
        rw.xue_u8(&mut current.bit_depth_aux_minus8, 0, 4)?;
        rw.xu_u8(&mut current.alpha_incr_flag, 1, 0, 1)?;

        let bits = current.bit_depth_aux_minus8 as i32 + 9;
        rw.xu_u16(&mut current.alpha_opaque_value, bits, 0, max_uint_bits(bits))?;
        rw.xu_u16(&mut current.alpha_transparent_value, bits, 0, max_uint_bits(bits))?;
    }

    rw.xu_u8(&mut current.additional_extension_flag, 1, 0, 1)?;

    rbsp_trailing_bits(rw, h264)?;

    Ok(())
}

/// `FUNC(pps)`.
pub fn pps<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawPPS,
) -> Result<(), i32> {
    h264.trace_header("Picture Parameter Set");

    nal_unit_header(rw, h264, &mut current.nal_unit_header, 1 << H264_NAL_PPS)?;

    rw.xue_u8(&mut current.pic_parameter_set_id, 0, 255)?;
    rw.xue_u8(&mut current.seq_parameter_set_id, 0, 31)?;

    let sps_id = current.seq_parameter_set_id as usize;
    let sps = h264.sps[sps_id].as_ref().ok_or_else(|| {
        av_log(None, AV_LOG_ERROR, "SPS id not available.\n");
        AVERROR_INVALIDDATA
    })?;
    let sps_snapshot: H264RawSPS = **sps;

    rw.xu_u8(&mut current.entropy_coding_mode_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.bottom_field_pic_order_in_frame_present_flag, 1, 0, 1)?;

    rw.xue_u8(&mut current.num_slice_groups_minus1, 0, 7)?;
    if current.num_slice_groups_minus1 > 0 {
        let pic_size: u32 = (sps_snapshot.pic_width_in_mbs_minus1 as u32 + 1)
            * (sps_snapshot.pic_height_in_map_units_minus1 as u32 + 1);
        let nsg = current.num_slice_groups_minus1 as u32;

        rw.xue_u8(&mut current.slice_group_map_type, 0, 6)?;

        if current.slice_group_map_type == 0 {
            for i_group in 0..=current.num_slice_groups_minus1 as usize {
                rw.xue_u16(&mut current.run_length_minus1[i_group], 0, pic_size - 1)?;
            }
        } else if current.slice_group_map_type == 2 {
            for i_group in 0..current.num_slice_groups_minus1 as usize {
                rw.xue_u16(&mut current.top_left[i_group], 0, pic_size - 1)?;
                let tl = current.top_left[i_group];
                rw.xue_u16(&mut current.bottom_right[i_group], tl as u32, pic_size - 1)?;
            }
        } else if (3..=5).contains(&current.slice_group_map_type) {
            rw.xu_u8(&mut current.slice_group_change_direction_flag, 1, 0, 1)?;
            rw.xue_u16(&mut current.slice_group_change_rate_minus1, 0, pic_size - 1)?;
        } else if current.slice_group_map_type == 6 {
            rw.xue_u16(&mut current.pic_size_in_map_units_minus1, pic_size - 1, pic_size - 1)?;

            let n = current.pic_size_in_map_units_minus1 as usize + 1;
            let width = av_log2(2 * nsg + 1);
            if rw.read_mode() {
                let mut v = vec![0u8; n];
                for i in 0..n {
                    rw.xu_u8(&mut v[i], width, 0, nsg)?;
                }
                current.slice_group_id = Some(v);
            } else {
                let v = current.slice_group_id.as_mut().ok_or(AVERROR_INVALIDDATA)?;
                if v.len() < n {
                    av_log(None, AV_LOG_ERROR, "slice_group_id must be set for writing.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..n {
                    rw.xu_u8(&mut v[i], width, 0, nsg)?;
                }
            }
        }
    }

    rw.xue_u8(&mut current.num_ref_idx_l0_default_active_minus1, 0, 31)?;
    rw.xue_u8(&mut current.num_ref_idx_l1_default_active_minus1, 0, 31)?;

    rw.xu_u8(&mut current.weighted_pred_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.weighted_bipred_idc, 2, 0, 2)?;

    rw.xse_i8(&mut current.pic_init_qp_minus26, -26 - 6 * sps_snapshot.bit_depth_luma_minus8 as i32, 25)?;
    rw.xse_i8(&mut current.pic_init_qs_minus26, -26, 25)?;
    rw.xse_i8(&mut current.chroma_qp_index_offset, -12, 12)?;

    rw.xu_u8(&mut current.deblocking_filter_control_present_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.constrained_intra_pred_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.redundant_pic_cnt_present_flag, 1, 0, 1)?;

    rw.more_rbsp_data(&mut current.more_rbsp_data)?;
    if current.more_rbsp_data != 0 {
        rw.xu_u8(&mut current.transform_8x8_mode_flag, 1, 0, 1)?;

        rw.xu_u8(&mut current.pic_scaling_matrix_present_flag, 1, 0, 1)?;
        if current.pic_scaling_matrix_present_flag != 0 {
            let n = 6 + if sps_snapshot.chroma_format_idc != 3 { 2 } else { 6 }
                * current.transform_8x8_mode_flag as usize;
            for i in 0..n {
                rw.xu_u8(&mut current.pic_scaling_list_present_flag[i], 1, 0, 1)?;
                if current.pic_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        scaling_list(rw, h264, &mut current.scaling_list_4x4[i], 16)?;
                    } else {
                        scaling_list(rw, h264, &mut current.scaling_list_8x8[i - 6], 64)?;
                    }
                }
            }
        }

        rw.xse_i8(&mut current.second_chroma_qp_index_offset, -12, 12)?;
    } else {
        rw.infer_u8(&mut current.transform_8x8_mode_flag, 0)?;
        rw.infer_u8(&mut current.pic_scaling_matrix_present_flag, 0)?;
        rw.infer_i8(&mut current.second_chroma_qp_index_offset, current.chroma_qp_index_offset)?;
    }

    rbsp_trailing_bits(rw, h264)?;

    Ok(())
}

/// `SEI_FUNC(sei_buffering_period)`.
pub fn sei_buffering_period<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIBufferingPeriod,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Buffering Period");

    rw.xue_u8(&mut current.seq_parameter_set_id, 0, 31)?;

    let sps_id = current.seq_parameter_set_id as usize;
    let sps = h264.sps[sps_id].as_ref().ok_or_else(|| {
        av_log(None, AV_LOG_ERROR, "SPS id not available.\n");
        AVERROR_INVALIDDATA
    })?;
    h264.active_sps = Some(sps_id);
    let sps_snapshot: H264RawSPS = **sps;

    if sps_snapshot.vui.nal_hrd_parameters_present_flag != 0 {
        let cpb_cnt = sps_snapshot.vui.nal_hrd_parameters.cpb_cnt_minus1 as usize;
        let length = sps_snapshot.vui.nal_hrd_parameters.initial_cpb_removal_delay_length_minus1 as i32 + 1;
        for i in 0..=cpb_cnt {
            rw.xu_u32(&mut current.nal.initial_cpb_removal_delay[i], length, 1, max_uint_bits(length))?;
            rw.xu_u32(&mut current.nal.initial_cpb_removal_delay_offset[i], length, 0, max_uint_bits(length))?;
        }
    }

    if sps_snapshot.vui.vcl_hrd_parameters_present_flag != 0 {
        let cpb_cnt = sps_snapshot.vui.vcl_hrd_parameters.cpb_cnt_minus1 as usize;
        let length = sps_snapshot.vui.vcl_hrd_parameters.initial_cpb_removal_delay_length_minus1 as i32 + 1;
        for i in 0..=cpb_cnt {
            rw.xu_u32(&mut current.vcl.initial_cpb_removal_delay[i], length, 1, max_uint_bits(length))?;
            rw.xu_u32(&mut current.vcl.initial_cpb_removal_delay_offset[i], length, 0, max_uint_bits(length))?;
        }
    }

    Ok(())
}

/// `FUNC(sei_pic_timestamp)`.
pub fn sei_pic_timestamp<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIPicTimestamp,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    let _ = h264;
    rw.xu_u8(&mut current.ct_type, 2, 0, 2)?;
    rw.xu_u8(&mut current.nuit_field_based_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.counting_type, 5, 0, 6)?;
    rw.xu_u8(&mut current.full_timestamp_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.discontinuity_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.cnt_dropped_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.n_frames, 8, 0, 255)?;
    if current.full_timestamp_flag != 0 {
        rw.xu_u8(&mut current.seconds_value, 6, 0, 59)?;
        rw.xu_u8(&mut current.minutes_value, 6, 0, 59)?;
        rw.xu_u8(&mut current.hours_value, 5, 0, 23)?;
    } else {
        rw.xu_u8(&mut current.seconds_flag, 1, 0, 1)?;
        if current.seconds_flag != 0 {
            rw.xu_u8(&mut current.seconds_value, 6, 0, 59)?;
            rw.xu_u8(&mut current.minutes_flag, 1, 0, 1)?;
            if current.minutes_flag != 0 {
                rw.xu_u8(&mut current.minutes_value, 6, 0, 59)?;
                rw.xu_u8(&mut current.hours_flag, 1, 0, 1)?;
                if current.hours_flag != 0 {
                    rw.xu_u8(&mut current.hours_value, 5, 0, 23)?;
                }
            }
        }
    }

    let time_offset_length = if sps.vui.nal_hrd_parameters_present_flag != 0 {
        sps.vui.nal_hrd_parameters.time_offset_length
    } else if sps.vui.vcl_hrd_parameters_present_flag != 0 {
        sps.vui.vcl_hrd_parameters.time_offset_length
    } else {
        24
    };

    if time_offset_length > 0 {
        rw.xi_i32(&mut current.time_offset, time_offset_length as i32, min_int_bits(time_offset_length as i32), max_int_bits(time_offset_length as i32))?;
    } else {
        rw.infer_i32(&mut current.time_offset, 0)?;
    }

    Ok(())
}

/// `SEI_FUNC(sei_pic_timing)`.
pub fn sei_pic_timing<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIPicTiming,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Picture Timing");

    // sps = h264->active_sps; if (!sps) { /* unique-SPS fallback */ }
    let sps = active_sps_or_unique(h264).ok_or_else(|| {
        av_log(None, AV_LOG_ERROR, "No active SPS for pic_timing.\n");
        AVERROR_INVALIDDATA
    })?;

    if sps.vui.nal_hrd_parameters_present_flag != 0 || sps.vui.vcl_hrd_parameters_present_flag != 0 {
        let hrd = if sps.vui.nal_hrd_parameters_present_flag != 0 {
            &sps.vui.nal_hrd_parameters
        } else {
            &sps.vui.vcl_hrd_parameters
        };
        rw.xu_u32(&mut current.cpb_removal_delay, hrd.cpb_removal_delay_length_minus1 as i32 + 1, 0, max_uint_bits(hrd.cpb_removal_delay_length_minus1 as i32 + 1))?;
        rw.xu_u32(&mut current.dpb_output_delay, hrd.dpb_output_delay_length_minus1 as i32 + 1, 0, max_uint_bits(hrd.dpb_output_delay_length_minus1 as i32 + 1))?;
    }

    if sps.vui.pic_struct_present_flag != 0 {
        // static const uint8_t num_clock_ts[9] = { 1, 1, 1, 2, 2, 3, 3, 2, 3 };
        const NUM_CLOCK_TS: [usize; 9] = [1, 1, 1, 2, 2, 3, 3, 2, 3];

        rw.xu_u8(&mut current.pic_struct, 4, 0, 8)?;
        if current.pic_struct > 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..NUM_CLOCK_TS[current.pic_struct as usize] {
            rw.xu_u8(&mut current.clock_timestamp_flag[i], 1, 0, 1)?;
            if current.clock_timestamp_flag[i] != 0 {
                sei_pic_timestamp(rw, h264, &mut current.timestamp[i], &sps)?;
            }
        }
    }

    Ok(())
}

/// `h264->active_sps`, or the unique available SPS (the C fallback in
/// sei_pic_timing / film_grain_characteristics).
fn active_sps_or_unique(h264: &CodedBitstreamH264Context) -> Option<H264RawSPS> {
    if let Some(i) = h264.active_sps {
        return h264.sps[i].as_ref().map(|s| **s);
    }
    let mut k: Option<usize> = None;
    for i in 0..H264_MAX_SPS_COUNT {
        if h264.sps[i].is_some() {
            if k.is_some() {
                return None;
            }
            k = Some(i);
        }
    }
    k.and_then(|i| h264.sps[i].as_ref().map(|s| **s))
}

/// `SEI_FUNC(sei_pan_scan_rect)`.
pub fn sei_pan_scan_rect<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIPanScanRect,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    let _ = h264;
    h264.trace_header("Pan-Scan Rectangle");

    rw.xue_u32(&mut current.pan_scan_rect_id, 0, u32::MAX - 1)?;
    rw.xu_u8(&mut current.pan_scan_rect_cancel_flag, 1, 0, 1)?;

    if current.pan_scan_rect_cancel_flag == 0 {
        rw.xue_u8(&mut current.pan_scan_cnt_minus1, 0, 2)?;

        for i in 0..=current.pan_scan_cnt_minus1 as usize {
            rw.xse_i32(&mut current.pan_scan_rect_left_offset[i], i32::MIN + 1, i32::MAX)?;
            rw.xse_i32(&mut current.pan_scan_rect_right_offset[i], i32::MIN + 1, i32::MAX)?;
            rw.xse_i32(&mut current.pan_scan_rect_top_offset[i], i32::MIN + 1, i32::MAX)?;
            rw.xse_i32(&mut current.pan_scan_rect_bottom_offset[i], i32::MIN + 1, i32::MAX)?;
        }

        rw.xue_u16(&mut current.pan_scan_rect_repetition_period, 0, 16384)?;
    }

    Ok(())
}

/// `SEI_FUNC(sei_recovery_point)`.
pub fn sei_recovery_point<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIRecoveryPoint,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    let _ = h264;
    h264.trace_header("Recovery Point");

    rw.xue_u16(&mut current.recovery_frame_cnt, 0, 65535)?;
    rw.xu_u8(&mut current.exact_match_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.broken_link_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.changing_slice_group_idc, 2, 0, 2)?;

    Ok(())
}

/// `SEI_FUNC(film_grain_characteristics)` (H.264 variant).
pub fn film_grain_characteristics<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawFilmGrainCharacteristics,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Film Grain Characteristics");

    let sps = active_sps_or_unique(h264);

    rw.xu_u8(&mut current.film_grain_characteristics_cancel_flag, 1, 0, 1)?;
    if current.film_grain_characteristics_cancel_flag == 0 {
        rw.xu_u8(&mut current.film_grain_model_id, 2, 0, 1)?;
        rw.xu_u8(&mut current.separate_colour_description_present_flag, 1, 0, 1)?;
        if current.separate_colour_description_present_flag != 0 {
            rw.xu_u8(&mut current.film_grain_bit_depth_luma_minus8, 3, 0, 7)?;
            rw.xu_u8(&mut current.film_grain_bit_depth_chroma_minus8, 3, 0, 7)?;
            rw.xu_u8(&mut current.film_grain_full_range_flag, 1, 0, 1)?;
            rw.xu_u8(&mut current.film_grain_colour_primaries, 8, 0, 255)?;
            rw.xu_u8(&mut current.film_grain_transfer_characteristics, 8, 0, 255)?;
            rw.xu_u8(&mut current.film_grain_matrix_coefficients, 8, 0, 255)?;
        } else {
            let sps = sps.ok_or_else(|| {
                av_log(None, AV_LOG_ERROR, "No active SPS for film_grain_characteristics.\n");
                AVERROR_INVALIDDATA
            })?;
            rw.infer_u8(&mut current.film_grain_bit_depth_luma_minus8, sps.bit_depth_luma_minus8)?;
            rw.infer_u8(&mut current.film_grain_bit_depth_chroma_minus8, sps.bit_depth_chroma_minus8)?;
            rw.infer_u8(&mut current.film_grain_full_range_flag, sps.vui.video_full_range_flag)?;
            rw.infer_u8(&mut current.film_grain_colour_primaries, sps.vui.colour_primaries)?;
            rw.infer_u8(&mut current.film_grain_transfer_characteristics, sps.vui.transfer_characteristics)?;
            rw.infer_u8(&mut current.film_grain_matrix_coefficients, sps.vui.matrix_coefficients)?;
        }

        let film_grain_bit_depth = [
            current.film_grain_bit_depth_luma_minus8 as i32 + 8,
            current.film_grain_bit_depth_chroma_minus8 as i32 + 8,
            current.film_grain_bit_depth_chroma_minus8 as i32 + 8,
        ];

        rw.xu_u8(&mut current.blending_mode_id, 2, 0, 1)?;
        rw.xu_u8(&mut current.log2_scale_factor, 4, 0, 15)?;
        for c in 0..3 {
            rw.xu_u8(&mut current.comp_model_present_flag[c], 1, 0, 1)?;
        }
        for c in 0..3 {
            if current.comp_model_present_flag[c] != 0 {
                rw.xu_u8(&mut current.num_intensity_intervals_minus1[c], 8, 0, 255)?;
                rw.xu_u8(&mut current.num_model_values_minus1[c], 3, 0, 5)?;

                let bd = film_grain_bit_depth[c];
                let half = 1i32 << (bd - 1);
                let model_id = current.film_grain_model_id as i32;
                let value_min = 0 - model_id * half;
                let value_max = ((1i32 << bd) - 1) - model_id * half;

                for i in 0..=current.num_intensity_intervals_minus1[c] as usize {
                    rw.xu_u8(&mut current.intensity_interval_lower_bound[c][i], 8, 0, 255)?;
                    rw.xu_u8(&mut current.intensity_interval_upper_bound[c][i], 8, 0, 255)?;
                    for j in 0..=current.num_model_values_minus1[c] as usize {
                        rw.xse_i16(&mut current.comp_model_value[c][i][j], value_min, value_max)?;
                    }
                }
            }
        }
        rw.xue_u8(&mut current.film_grain_characteristics_repetition_period, 0, 16384)?;
    }

    Ok(())
}

/// `SEI_FUNC(sei_frame_packing_arrangement)` (H.264 variant).
pub fn sei_frame_packing_arrangement<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIFramePackingArrangement,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    let _ = h264;
    h264.trace_header("Frame Packing Arrangement");

    rw.xue_u32(&mut current.frame_packing_arrangement_id, 0, max_uint_bits(31))?;
    rw.xu_u8(&mut current.frame_packing_arrangement_cancel_flag, 1, 0, 1)?;
    if current.frame_packing_arrangement_cancel_flag == 0 {
        rw.xu_u8(&mut current.frame_packing_arrangement_type, 7, 0, 7)?;
        rw.xu_u8(&mut current.quincunx_sampling_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.content_interpretation_type, 6, 0, 2)?;
        rw.xu_u8(&mut current.spatial_flipping_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.frame0_flipped_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.field_views_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.current_frame_is_frame0_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.frame0_self_contained_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.frame1_self_contained_flag, 1, 0, 1)?;
        if current.quincunx_sampling_flag == 0 && current.frame_packing_arrangement_type != 5 {
            rw.xu_u8(&mut current.frame0_grid_position_x, 4, 0, 15)?;
            rw.xu_u8(&mut current.frame0_grid_position_y, 4, 0, 15)?;
            rw.xu_u8(&mut current.frame1_grid_position_x, 4, 0, 15)?;
            rw.xu_u8(&mut current.frame1_grid_position_y, 4, 0, 15)?;
        }
        rw.fixed(8, 0)?; // frame_packing_arrangement_reserved_byte
        rw.xue_u16(&mut current.frame_packing_arrangement_repetition_period, 0, 16384)?;
    }
    rw.xu_u8(&mut current.frame_packing_arrangement_extension_flag, 1, 0, 1)?;

    Ok(())
}

/// `SEI_FUNC(sei_display_orientation)`.
pub fn sei_display_orientation<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSEIDisplayOrientation,
    _sei: &mut SEIMessageState,
) -> Result<(), i32> {
    let _ = h264;
    h264.trace_header("Display Orientation");

    rw.xu_u8(&mut current.display_orientation_cancel_flag, 1, 0, 1)?;
    if current.display_orientation_cancel_flag == 0 {
        rw.xu_u8(&mut current.hor_flip, 1, 0, 1)?;
        rw.xu_u8(&mut current.ver_flip, 1, 0, 1)?;
        rw.xu_u16(&mut current.anticlockwise_rotation, 16, 0, 65535)?;
        rw.xue_u16(&mut current.display_orientation_repetition_period, 0, 16384)?;
        rw.xu_u8(&mut current.display_orientation_extension_flag, 1, 0, 1)?;
    }

    Ok(())
}

/// `FUNC(sei)` read side.  The SEI message list is not generic (it creates a
/// bounded GetBitContext sub-view), so this is concrete like the C
/// FUNC_SEI(message_list) instantiation.
pub fn cbs_h264_read_sei(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEI,
) -> Result<(), i32> {
    h264.trace_header("Supplemental Enhancement Information");

    nal_unit_header(gbc, h264, &mut current.nal_unit_header, 1 << H264_NAL_SEI)?;

    ff_cbs_sei_read_message_list(h264, gbc, &mut current.message_list, 1)?;

    rbsp_trailing_bits(gbc, h264)?;

    Ok(())
}

/// `FUNC(sei)` write side.
pub fn cbs_h264_write_sei(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEI,
) -> Result<(), i32> {
    h264.trace_header("Supplemental Enhancement Information");

    nal_unit_header(pbc, h264, &mut current.nal_unit_header, 1 << H264_NAL_SEI)?;

    ff_cbs_sei_write_message_list(h264, pbc, &mut current.message_list, 1)?;

    rbsp_trailing_bits(pbc, h264)?;

    Ok(())
}

/// `FUNC(aud)`.
pub fn aud<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawAUD,
) -> Result<(), i32> {
    h264.trace_header("Access Unit Delimiter");

    nal_unit_header(rw, h264, &mut current.nal_unit_header, 1 << H264_NAL_AUD)?;

    rw.xu_u8(&mut current.primary_pic_type, 3, 0, 7)?;

    rbsp_trailing_bits(rw, h264)?;

    Ok(())
}

/// `FUNC(ref_pic_list_modification)`.
pub fn ref_pic_list_modification<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSliceHeader,
) -> Result<(), i32> {
    let sps = match h264.active_sps {
        Some(i) => h264.sps[i].as_ref().ok_or(AVERROR_BUG)?,
        None => return Err(AVERROR_BUG),
    };
    let log2_max_frame_num_minus4 = sps.log2_max_frame_num_minus4;
    let max_num_ref_frames = sps.max_num_ref_frames;

    if current.slice_type % 5 != 2 && current.slice_type % 5 != 4 {
        rw.xu_u8(&mut current.ref_pic_list_modification_flag_l0, 1, 0, 1)?;
        if current.ref_pic_list_modification_flag_l0 != 0 {
            for i in 0..H264_MAX_RPLM_COUNT {
                rw.xue_u8(&mut current.rplm_l0[i].modification_of_pic_nums_idc, 0, 3)?;

                let mopn = current.rplm_l0[i].modification_of_pic_nums_idc;
                if mopn == 3 {
                    break;
                }

                if mopn == 0 || mopn == 1 {
                    let max = (1 + current.field_pic_flag as u32)
                        * (1u32 << (log2_max_frame_num_minus4 as u32 + 4));
                    rw.xue_i32(&mut current.rplm_l0[i].abs_diff_pic_num_minus1, 0, max)?;
                } else if mopn == 2 {
                    rw.xue_u8(&mut current.rplm_l0[i].long_term_pic_num, 0, (max_num_ref_frames - 1) as u32)?;
                }
            }
        }
    }

    if current.slice_type % 5 == 1 {
        rw.xu_u8(&mut current.ref_pic_list_modification_flag_l1, 1, 0, 1)?;
        if current.ref_pic_list_modification_flag_l1 != 0 {
            for i in 0..H264_MAX_RPLM_COUNT {
                rw.xue_u8(&mut current.rplm_l1[i].modification_of_pic_nums_idc, 0, 3)?;

                let mopn = current.rplm_l1[i].modification_of_pic_nums_idc;
                if mopn == 3 {
                    break;
                }

                if mopn == 0 || mopn == 1 {
                    let max = (1 + current.field_pic_flag as u32)
                        * (1u32 << (log2_max_frame_num_minus4 as u32 + 4));
                    rw.xue_i32(&mut current.rplm_l1[i].abs_diff_pic_num_minus1, 0, max)?;
                } else if mopn == 2 {
                    rw.xue_u8(&mut current.rplm_l1[i].long_term_pic_num, 0, (max_num_ref_frames - 1) as u32)?;
                }
            }
        }
    }

    Ok(())
}

/// `FUNC(pred_weight_table)`.
pub fn pred_weight_table<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSliceHeader,
) -> Result<(), i32> {
    let sps = match h264.active_sps {
        Some(i) => h264.sps[i].as_ref().ok_or(AVERROR_BUG)?,
        None => return Err(AVERROR_BUG),
    };
    let separate_colour_plane_flag = sps.separate_colour_plane_flag;
    let chroma_format_idc = sps.chroma_format_idc;

    rw.xue_u8(&mut current.luma_log2_weight_denom, 0, 7)?;

    let chroma = separate_colour_plane_flag == 0 && chroma_format_idc != 0;
    if chroma {
        rw.xue_u8(&mut current.chroma_log2_weight_denom, 0, 7)?;
    }

    for i in 0..=current.num_ref_idx_l0_active_minus1 as usize {
        rw.xu_u8(&mut current.luma_weight_l0_flag[i], 1, 0, 1)?;
        if current.luma_weight_l0_flag[i] != 0 {
            rw.xse_i8(&mut current.luma_weight_l0[i], -128, 127)?;
            rw.xse_i8(&mut current.luma_offset_l0[i], -128, 127)?;
        }
        if chroma {
            rw.xu_u8(&mut current.chroma_weight_l0_flag[i], 1, 0, 1)?;
            if current.chroma_weight_l0_flag[i] != 0 {
                for j in 0..2 {
                    rw.xse_i8(&mut current.chroma_weight_l0[i][j], -128, 127)?;
                    rw.xse_i8(&mut current.chroma_offset_l0[i][j], -128, 127)?;
                }
            }
        }
    }

    if current.slice_type % 5 == 1 {
        for i in 0..=current.num_ref_idx_l1_active_minus1 as usize {
            rw.xu_u8(&mut current.luma_weight_l1_flag[i], 1, 0, 1)?;
            if current.luma_weight_l1_flag[i] != 0 {
                rw.xse_i8(&mut current.luma_weight_l1[i], -128, 127)?;
                rw.xse_i8(&mut current.luma_offset_l1[i], -128, 127)?;
            }
            if chroma {
                rw.xu_u8(&mut current.chroma_weight_l1_flag[i], 1, 0, 1)?;
                if current.chroma_weight_l1_flag[i] != 0 {
                    for j in 0..2 {
                        rw.xse_i8(&mut current.chroma_weight_l1[i][j], -128, 127)?;
                        rw.xse_i8(&mut current.chroma_offset_l1[i][j], -128, 127)?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// `FUNC(dec_ref_pic_marking)`.
pub fn dec_ref_pic_marking<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSliceHeader,
    idr_pic_flag: bool,
) -> Result<(), i32> {
    let sps = match h264.active_sps {
        Some(i) => h264.sps[i].as_ref().ok_or(AVERROR_BUG)?,
        None => return Err(AVERROR_BUG),
    };
    let max_num_ref_frames = sps.max_num_ref_frames;

    if idr_pic_flag {
        rw.xu_u8(&mut current.no_output_of_prior_pics_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.long_term_reference_flag, 1, 0, 1)?;
    } else {
        rw.xu_u8(&mut current.adaptive_ref_pic_marking_mode_flag, 1, 0, 1)?;
        if current.adaptive_ref_pic_marking_mode_flag != 0 {
            let mut i = 0usize;
            while i < H264_MAX_MMCO_COUNT {
                rw.xue_u8(&mut current.mmco[i].memory_management_control_operation, 0, 6)?;

                let mmco = current.mmco[i].memory_management_control_operation;
                if mmco == 0 {
                    break;
                }

                if mmco == 1 || mmco == 3 {
                    rw.xue_i32(&mut current.mmco[i].difference_of_pic_nums_minus1, 0, i32::MAX as u32)?;
                }
                if mmco == 2 {
                    rw.xue_u8(&mut current.mmco[i].long_term_pic_num, 0, (max_num_ref_frames - 1) as u32)?;
                }
                if mmco == 3 || mmco == 6 {
                    rw.xue_u8(&mut current.mmco[i].long_term_frame_idx, 0, (max_num_ref_frames - 1) as u32)?;
                }
                if mmco == 4 {
                    rw.xue_u8(&mut current.mmco[i].max_long_term_frame_idx_plus1, 0, max_num_ref_frames as u32)?;
                }
                i += 1;
            }
            if i == H264_MAX_MMCO_COUNT {
                av_log(None, AV_LOG_ERROR, "Too many memory management control operations.\n");
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    Ok(())
}

/// `FUNC(slice_header)`.
pub fn slice_header<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawSliceHeader,
) -> Result<(), i32> {
    h264.trace_header("Slice Header");

    nal_unit_header(
        rw,
        h264,
        &mut current.nal_unit_header,
        (1 << H264_NAL_SLICE) | (1 << H264_NAL_IDR_SLICE) | (1 << H264_NAL_AUXILIARY_SLICE),
    )?;

    let idr_pic_flag = if current.nal_unit_header.nal_unit_type == H264_NAL_AUXILIARY_SLICE as u8 {
        if h264.last_slice_nal_unit_type == 0 {
            av_log(None, AV_LOG_ERROR, "Auxiliary slice is not decodable without the main picture in the same access unit.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        h264.last_slice_nal_unit_type == H264_NAL_IDR_SLICE as u8
    } else {
        current.nal_unit_header.nal_unit_type == H264_NAL_IDR_SLICE as u8
    };

    rw.xue_u32(&mut current.first_mb_in_slice, 0, H264_MAX_MB_PIC_SIZE - 1)?;
    rw.xue_u8(&mut current.slice_type, 0, 9)?;

    let slice_type_i = current.slice_type % 5 == 2;
    let slice_type_p = current.slice_type % 5 == 0;
    let slice_type_b = current.slice_type % 5 == 1;
    let slice_type_si = current.slice_type % 5 == 4;
    let slice_type_sp = current.slice_type % 5 == 3;

    if idr_pic_flag && !(slice_type_i || slice_type_si) {
        av_log(None, AV_LOG_ERROR, "Invalid slice type for IDR picture.\n");
        return Err(AVERROR_INVALIDDATA);
    }

    rw.xue_u8(&mut current.pic_parameter_set_id, 0, 255)?;

    let pps_id = current.pic_parameter_set_id as usize;
    let sps_id = {
        let pps = h264.pps[pps_id].as_ref().ok_or_else(|| {
            av_log(None, AV_LOG_ERROR, "PPS id not available.\n");
            AVERROR_INVALIDDATA
        })?;
        pps.seq_parameter_set_id as usize
    };
    if h264.sps[sps_id].is_none() {
        av_log(None, AV_LOG_ERROR, "SPS id not available.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    h264.active_pps = Some(pps_id);
    h264.active_sps = Some(sps_id);
    // Owned snapshots (PPS has a Vec; SPS is Copy) so h264 stays mutable.
    let pps = h264.pps[pps_id].as_ref().unwrap().clone();
    let sps = h264.sps[sps_id].as_ref().map(|s| **s).unwrap();

    if sps.separate_colour_plane_flag != 0 {
        rw.xu_u8(&mut current.colour_plane_id, 2, 0, 2)?;
    }

    rw.xu_u16(&mut current.frame_num, sps.log2_max_frame_num_minus4 as i32 + 4, 0, max_uint_bits(sps.log2_max_frame_num_minus4 as i32 + 4))?;

    if sps.frame_mbs_only_flag == 0 {
        rw.xu_u8(&mut current.field_pic_flag, 1, 0, 1)?;
        if current.field_pic_flag != 0 {
            rw.xu_u8(&mut current.bottom_field_flag, 1, 0, 1)?;
        } else {
            rw.infer_u8(&mut current.bottom_field_flag, 0)?;
        }
    } else {
        rw.infer_u8(&mut current.field_pic_flag, 0)?;
        rw.infer_u8(&mut current.bottom_field_flag, 0)?;
    }

    if idr_pic_flag {
        rw.xue_u16(&mut current.idr_pic_id, 0, 65535)?;
    }

    if sps.pic_order_cnt_type == 0 {
        rw.xu_u16(&mut current.pic_order_cnt_lsb, sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4, 0, max_uint_bits(sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4))?;
        if pps.bottom_field_pic_order_in_frame_present_flag != 0 && current.field_pic_flag == 0 {
            rw.xse_i32(&mut current.delta_pic_order_cnt_bottom, i32::MIN + 1, i32::MAX)?;
        }
    } else if sps.pic_order_cnt_type == 1 {
        if sps.delta_pic_order_always_zero_flag == 0 {
            rw.xse_i32(&mut current.delta_pic_order_cnt[0], i32::MIN + 1, i32::MAX)?;
            if pps.bottom_field_pic_order_in_frame_present_flag != 0 && current.field_pic_flag == 0 {
                rw.xse_i32(&mut current.delta_pic_order_cnt[1], i32::MIN + 1, i32::MAX)?;
            } else {
                rw.infer_i32(&mut current.delta_pic_order_cnt[1], 0)?;
            }
        } else {
            rw.infer_i32(&mut current.delta_pic_order_cnt[0], 0)?;
            rw.infer_i32(&mut current.delta_pic_order_cnt[1], 0)?;
        }
    }

    if pps.redundant_pic_cnt_present_flag != 0 {
        rw.xue_u8(&mut current.redundant_pic_cnt, 0, 127)?;
    } else {
        rw.infer_u8(&mut current.redundant_pic_cnt, 0)?;
    }

    if current.nal_unit_header.nal_unit_type != H264_NAL_AUXILIARY_SLICE as u8 && current.redundant_pic_cnt == 0 {
        h264.last_slice_nal_unit_type = current.nal_unit_header.nal_unit_type;
    }

    if slice_type_b {
        rw.xu_u8(&mut current.direct_spatial_mv_pred_flag, 1, 0, 1)?;
    }

    if slice_type_p || slice_type_sp || slice_type_b {
        rw.xu_u8(&mut current.num_ref_idx_active_override_flag, 1, 0, 1)?;
        if current.num_ref_idx_active_override_flag != 0 {
            rw.xue_u8(&mut current.num_ref_idx_l0_active_minus1, 0, 31)?;
            if slice_type_b {
                rw.xue_u8(&mut current.num_ref_idx_l1_active_minus1, 0, 31)?;
            }
        } else {
            rw.infer_u8(&mut current.num_ref_idx_l0_active_minus1, pps.num_ref_idx_l0_default_active_minus1)?;
            rw.infer_u8(&mut current.num_ref_idx_l1_active_minus1, pps.num_ref_idx_l1_default_active_minus1)?;
        }
    }

    if current.nal_unit_header.nal_unit_type == 20 || current.nal_unit_header.nal_unit_type == 21 {
        av_log(None, AV_LOG_ERROR, "MVC / 3DAVC not supported.\n");
        return Err(AVERROR_PATCHWELCOME);
    } else {
        ref_pic_list_modification(rw, h264, current)?;
    }

    if (pps.weighted_pred_flag != 0 && (slice_type_p || slice_type_sp))
        || (pps.weighted_bipred_idc == 1 && slice_type_b)
    {
        pred_weight_table(rw, h264, current)?;
    }

    if current.nal_unit_header.nal_ref_idc != 0 {
        dec_ref_pic_marking(rw, h264, current, idr_pic_flag)?;
    }

    if pps.entropy_coding_mode_flag != 0 && !slice_type_i && !slice_type_si {
        rw.xue_u8(&mut current.cabac_init_idc, 0, 2)?;
    }

    rw.xse_i8(&mut current.slice_qp_delta, -51 - 6 * sps.bit_depth_luma_minus8 as i32, 51 + 6 * sps.bit_depth_luma_minus8 as i32)?;
    if slice_type_sp || slice_type_si {
        if slice_type_sp {
            rw.xu_u8(&mut current.sp_for_switch_flag, 1, 0, 1)?;
        }
        rw.xse_i8(&mut current.slice_qs_delta, -51, 51)?;
    }

    if pps.deblocking_filter_control_present_flag != 0 {
        rw.xue_u8(&mut current.disable_deblocking_filter_idc, 0, 2)?;
        if current.disable_deblocking_filter_idc != 1 {
            rw.xse_i8(&mut current.slice_alpha_c0_offset_div2, -6, 6)?;
            rw.xse_i8(&mut current.slice_beta_offset_div2, -6, 6)?;
        } else {
            rw.infer_i8(&mut current.slice_alpha_c0_offset_div2, 0)?;
            rw.infer_i8(&mut current.slice_beta_offset_div2, 0)?;
        }
    } else {
        rw.infer_u8(&mut current.disable_deblocking_filter_idc, 0)?;
        rw.infer_i8(&mut current.slice_alpha_c0_offset_div2, 0)?;
        rw.infer_i8(&mut current.slice_beta_offset_div2, 0)?;
    }

    if pps.num_slice_groups_minus1 > 0 && pps.slice_group_map_type >= 3 && pps.slice_group_map_type <= 5 {
        let pic_size = (sps.pic_width_in_mbs_minus1 as u32 + 1) * (sps.pic_height_in_map_units_minus1 as u32 + 1);
        let max = (pic_size + pps.slice_group_change_rate_minus1 as u32) / (pps.slice_group_change_rate_minus1 as u32 + 1);
        let bits = ceil_log2(max + 1);

        rw.xu_u16(&mut current.slice_group_change_cycle, bits, 0, max)?;
    }

    if pps.entropy_coding_mode_flag != 0 {
        while rw.bit_position() % 8 != 0 {
            rw.fixed(1, 1)?; // cabac_alignment_one_bit
        }
    }

    Ok(())
}

/// `FUNC(filler)`.
pub fn filler<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawFiller,
) -> Result<(), i32> {
    h264.trace_header("Filler Data");

    nal_unit_header(rw, h264, &mut current.nal_unit_header, 1 << H264_NAL_FILLER_DATA)?;

    if rw.read_mode() {
        while rw.show_bits(8) == 0xff {
            rw.fixed(8, 0xff)?;
            current.filler_size += 1;
        }
    } else {
        for _ in 0..current.filler_size {
            rw.fixed(8, 0xff)?;
        }
    }

    rbsp_trailing_bits(rw, h264)?;

    Ok(())
}

/// `FUNC(end_of_sequence)`.
pub fn end_of_sequence<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawNALUnitHeader,
) -> Result<(), i32> {
    h264.trace_header("End of Sequence");

    nal_unit_header(rw, h264, current, 1 << H264_NAL_END_SEQUENCE)?;

    Ok(())
}

/// `FUNC(end_of_stream)`.
pub fn end_of_stream<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut H264RawNALUnitHeader,
) -> Result<(), i32> {
    h264.trace_header("End of Stream");

    nal_unit_header(rw, h264, current, 1 << H264_NAL_END_STREAM)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_sei_syntax_template.c — SEI payload syntax (common types;
// the H.264-specific types live in cbs_h264_syntax_template.c above).
// ---------------------------------------------------------------------------

/// `SEI_FUNC(filler_payload)`.
pub fn filler_payload<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Filler Payload");
    if rw.read_mode() {
        current.payload_size = state.payload_size;
    }
    for _ in 0..current.payload_size {
        rw.fixed(8, 0xff)?;
    }
    Ok(())
}

/// `SEI_FUNC(user_data_registered)`.
pub fn user_data_registered<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("User Data Registered ITU-T T.35");

    rw.xu_u8(&mut current.itu_t_t35_country_code, 8, 0, 255)?;
    let mut i: usize = 1;
    if current.itu_t_t35_country_code == 0xff {
        rw.xu_u8(&mut current.itu_t_t35_country_code_extension_byte, 8, 0, 255)?;
        i = 2;
    }

    if rw.read_mode() {
        if state.payload_size < i as u32 {
            av_log(None, AV_LOG_ERROR, "Invalid SEI user data registered payload.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        current.data_length = (state.payload_size - i as u32) as usize;
        current.data = vec![0u8; current.data_length];
    } else if current.data.len() < current.data_length {
        av_log(None, AV_LOG_ERROR, "data must be set for writing.\n");
        return Err(AVERROR_INVALIDDATA);
    }

    for j in 0..current.data_length {
        rw.xu_u8(&mut current.data[j], 8, 0, 255)?;
    }
    Ok(())
}

/// `SEI_FUNC(user_data_unregistered)`.
pub fn user_data_unregistered<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("User Data Unregistered");

    if rw.read_mode() {
        if state.payload_size < 16 {
            av_log(None, AV_LOG_ERROR, "Invalid SEI user data unregistered payload.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        current.data_length = (state.payload_size - 16) as usize;
    }

    for i in 0..16 {
        rw.xu_u8(&mut current.uuid_iso_iec_11578[i], 8, 0, 255)?;
    }

    if rw.read_mode() {
        current.data = vec![0u8; current.data_length];
    } else if current.data.len() < current.data_length {
        av_log(None, AV_LOG_ERROR, "data must be set for writing.\n");
        return Err(AVERROR_INVALIDDATA);
    }

    for i in 0..current.data_length {
        rw.xu_u8(&mut current.data[i], 8, 0, 255)?;
    }
    Ok(())
}

/// `SEI_FUNC(decoded_picture_hash)`.
pub fn decoded_picture_hash<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawDecodedPictureHash,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Decoded Picture Hash");

    rw.xu_u8(&mut current.dph_sei_hash_type, 8, 0, 2)?;
    rw.xu_u8(&mut current.dph_sei_single_component_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.dph_sei_reserved_zero_7bits, 7, 0, 0)?;

    for c_idx in 0..if current.dph_sei_single_component_flag != 0 { 1 } else { 3 } {
        if current.dph_sei_hash_type == 0 {
            for i in 0..16 {
                rw.xu_u8(&mut current.dph_sei_picture_md5[c_idx][i], 8, 0, 255)?;
            }
        } else if current.dph_sei_hash_type == 1 {
            rw.xu_u16(&mut current.dph_sei_picture_crc[c_idx], 16, 0, 65535)?;
        } else if current.dph_sei_hash_type == 2 {
            rw.xu_u32(&mut current.dph_sei_picture_checksum[c_idx], 32, 0, u32::MAX)?;
        }
    }
    Ok(())
}

/// `SEI_FUNC(mastering_display_colour_volume)`.
pub fn mastering_display_colour_volume<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawMasteringDisplayColourVolume,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Mastering Display Colour Volume");

    for c in 0..3 {
        rw.xu_u16(&mut current.display_primaries_x[c], 16, 0, 65535)?;
        rw.xu_u16(&mut current.display_primaries_y[c], 16, 0, 65535)?;
    }
    rw.xu_u16(&mut current.white_point_x, 16, 0, 65535)?;
    rw.xu_u16(&mut current.white_point_y, 16, 0, 65535)?;
    rw.xu_u32(&mut current.max_display_mastering_luminance, 32, 0, u32::MAX)?;
    rw.xu_u32(&mut current.min_display_mastering_luminance, 32, 0, u32::MAX)?;
    Ok(())
}

/// `SEI_FUNC(content_light_level_info)`.
pub fn content_light_level_info<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawContentLightLevelInfo,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Content Light Level Information");

    rw.xu_u16(&mut current.max_content_light_level, 16, 0, 65535)?;
    rw.xu_u16(&mut current.max_pic_average_light_level, 16, 0, 65535)?;
    Ok(())
}

/// `SEI_FUNC(alternative_transfer_characteristics)`.
pub fn alternative_transfer_characteristics<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawAlternativeTransferCharacteristics,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Alternative Transfer Characteristics");

    rw.xu_u8(&mut current.preferred_transfer_characteristics, 8, 0, 255)?;
    Ok(())
}

/// `SEI_FUNC(ambient_viewing_environment)`.
pub fn ambient_viewing_environment<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    current: &mut SEIRawAmbientViewingEnvironment,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
    h264.trace_header("Ambient Viewing Environment");

    rw.xu_u32(&mut current.ambient_illuminance, 32, 1, u32::MAX)?;
    rw.xu_u16(&mut current.ambient_light_x, 16, 0, 50000)?;
    rw.xu_u16(&mut current.ambient_light_y, 16, 0, 50000)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_sei.c — message list machinery
// ---------------------------------------------------------------------------

/// `ff_cbs_sei_find_type` for H.264: the codec-specific list first, then the
/// common list.  Returns whether `payload_type` has a known descriptor.
fn sei_find_type(payload_type: u32) -> bool {
    matches!(
        payload_type,
        SEI_TYPE_BUFFERING_PERIOD
            | SEI_TYPE_PIC_TIMING
            | SEI_TYPE_PAN_SCAN_RECT
            | SEI_TYPE_FILLER_PAYLOAD
            | SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35
            | SEI_TYPE_USER_DATA_UNREGISTERED
            | SEI_TYPE_RECOVERY_POINT
            | SEI_TYPE_FILM_GRAIN_CHARACTERISTICS
            | SEI_TYPE_FRAME_PACKING_ARRANGEMENT
            | SEI_TYPE_DISPLAY_ORIENTATION
            | SEI_TYPE_DECODED_PICTURE_HASH
            | SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME
            | SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO
            | SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS
            | SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT
    )
}

/// `ff_cbs_sei_alloc_message_payload` — zeroed payload for a known type.
fn sei_alloc_payload(payload_type: u32) -> Option<SeiPayload> {
    Some(match payload_type {
        SEI_TYPE_BUFFERING_PERIOD => SeiPayload::BufferingPeriod(H264RawSEIBufferingPeriod::default()),
        SEI_TYPE_PIC_TIMING => SeiPayload::PicTiming(H264RawSEIPicTiming::default()),
        SEI_TYPE_PAN_SCAN_RECT => SeiPayload::PanScanRect(H264RawSEIPanScanRect::default()),
        SEI_TYPE_FILLER_PAYLOAD => SeiPayload::Filler(SEIRawFillerPayload::default()),
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => {
            SeiPayload::UserDataRegistered(SEIRawUserDataRegistered::default())
        }
        SEI_TYPE_USER_DATA_UNREGISTERED => {
            SeiPayload::UserDataUnregistered(SEIRawUserDataUnregistered::default())
        }
        SEI_TYPE_RECOVERY_POINT => SeiPayload::RecoveryPoint(H264RawSEIRecoveryPoint::default()),
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => {
            SeiPayload::FilmGrainCharacteristics(H264RawFilmGrainCharacteristics::default())
        }
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => {
            SeiPayload::H264FramePackingArrangement(H264RawSEIFramePackingArrangement::default())
        }
        SEI_TYPE_DISPLAY_ORIENTATION => {
            SeiPayload::DisplayOrientation(H264RawSEIDisplayOrientation::default())
        }
        SEI_TYPE_DECODED_PICTURE_HASH => SeiPayload::DecodedPictureHash(SEIRawDecodedPictureHash::default()),
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => {
            SeiPayload::MasteringDisplayColourVolume(SEIRawMasteringDisplayColourVolume::default())
        }
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => {
            SeiPayload::ContentLightLevelInfo(SEIRawContentLightLevelInfo::default())
        }
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => SeiPayload::AlternativeTransferCharacteristics(
            SEIRawAlternativeTransferCharacteristics::default(),
        ),
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => {
            SeiPayload::AmbientViewingEnvironment(SEIRawAmbientViewingEnvironment::default())
        }
        _ => return None,
    })
}

/// Payload dispatch (the C `desc->read` / `desc->write` function pointers).
fn sei_payload_rw<R: CbsRw>(
    rw: &mut R,
    h264: &mut CodedBitstreamH264Context,
    payload: &mut SeiPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    match payload {
        SeiPayload::Filler(p) => filler_payload(rw, h264, p, state),
        SeiPayload::UserDataRegistered(p) => user_data_registered(rw, h264, p, state),
        SeiPayload::UserDataUnregistered(p) => user_data_unregistered(rw, h264, p, state),
        SeiPayload::DecodedPictureHash(p) => decoded_picture_hash(rw, h264, p, state),
        SeiPayload::MasteringDisplayColourVolume(p) => {
            mastering_display_colour_volume(rw, h264, p, state)
        }
        SeiPayload::ContentLightLevelInfo(p) => content_light_level_info(rw, h264, p, state),
        SeiPayload::AlternativeTransferCharacteristics(p) => {
            alternative_transfer_characteristics(rw, h264, p, state)
        }
        SeiPayload::AmbientViewingEnvironment(p) => ambient_viewing_environment(rw, h264, p, state),
        SeiPayload::BufferingPeriod(p) => sei_buffering_period(rw, h264, p, state),
        SeiPayload::PicTiming(p) => sei_pic_timing(rw, h264, p, state),
        SeiPayload::PanScanRect(p) => sei_pan_scan_rect(rw, h264, p, state),
        SeiPayload::RecoveryPoint(p) => sei_recovery_point(rw, h264, p, state),
        SeiPayload::FilmGrainCharacteristics(p) => film_grain_characteristics(rw, h264, p, state),
        SeiPayload::H264FramePackingArrangement(p) => sei_frame_packing_arrangement(rw, h264, p, state),
        SeiPayload::DisplayOrientation(p) => sei_display_orientation(rw, h264, p, state),
        SeiPayload::Unknown(_) => Ok(()),
    }
}

/// `ff_cbs_sei_read_message` (cbs_sei.c + cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_read_message(
    h264: &mut CodedBitstreamH264Context,
    rw: &mut GetBitContext,
    current: &mut SEIRawMessage,
) -> Result<(), i32> {
    if let Some(payload) = sei_alloc_payload(current.payload_type) {
        current.payload = payload;
        let mut state = SEIMessageState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        let start_position = rw.get_bits_count();
        sei_payload_rw(rw, h264, &mut current.payload, &mut state)?;
        let current_position = rw.get_bits_count();
        let bits_written = current_position - start_position;

        if rw.get_bits_count() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            let bits_left: u64 = (8u64 * current.payload_size as u64).wrapping_sub(bits_written as u64);
            let mut tmp = *rw;
            if bits_left > 8 {
                tmp.skip_bits_long((bits_left - 8) as i32);
            }
            let trailing_bits = tmp.get_bits(bits_left.min(8) as i32);
            if trailing_bits == 0 {
                // The trailing bits must contain a bit_equal_to_one.
                return Err(AVERROR_INVALIDDATA);
            }
            let trailing_zero_bits = ff_ctz(trailing_bits) as u64;
            current.extension_bit_length = (bits_left - 1 - trailing_zero_bits) as usize;

            if current.extension_bit_length > 0 {
                let mut data = vec![0u8; (current.extension_bit_length + 7) / 8];
                let mut bl = current.extension_bit_length;
                let mut i = 0;
                while bl > 0 {
                    let length = bl.min(8) as i32;
                    data[i] = cbs_read_unsigned(rw, length, 0, max_uint_bits(length))? as u8;
                    bl -= length as usize;
                    i += 1;
                }
                current.extension_data = Some(data);
            }

            rw.fixed(1, 1)?; // bit_equal_to_one
            while rw.get_bits_count() % 8 != 0 {
                rw.fixed(1, 0)?; // bit_equal_to_zero
            }
        }
    } else {
        let mut data = vec![0u8; current.payload_size as usize];
        for i in 0..current.payload_size as usize {
            data[i] = cbs_read_unsigned(rw, 8, 0, 255)? as u8;
        }
        current.payload = SeiPayload::Unknown(data);
    }
    Ok(())
}

/// Write the `payload_type` / `payload_size` byte pairs (the C message_list
/// write prologue).
fn sei_write_headers(pbc: &mut PutBitContext, payload_type: u32, payload_size: u32) -> Result<(), i32> {
    let mut tmp = payload_type;
    while tmp >= 255 {
        cbs_write_unsigned(pbc, 8, 0xff, 0xff, 0xff)?; // fixed(8, ff_byte, 0xff)
        tmp -= 255;
    }
    cbs_write_unsigned(pbc, 8, tmp, 0, 254)?;
    let mut tmp = payload_size;
    while tmp >= 255 {
        cbs_write_unsigned(pbc, 8, 0xff, 0xff, 0xff)?;
        tmp -= 255;
    }
    cbs_write_unsigned(pbc, 8, tmp, 0, 254)?;
    Ok(())
}

/// `ff_cbs_sei_write_message` (cbs_sei.c + cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_write_message(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut SEIRawMessage,
) -> Result<(), i32> {
    if sei_find_type(current.payload_type) {
        let mut state = SEIMessageState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        let start_position = pbc.put_bits_count();
        sei_payload_rw(pbc, h264, &mut current.payload, &mut state)?;
        let current_position = pbc.put_bits_count();
        let bits_written = current_position - start_position;

        if pbc.put_bits_count() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            if current.extension_bit_length > 0 {
                let ext = current.extension_data.as_ref().ok_or(AVERROR_INVALIDDATA)?;
                let mut bl = current.extension_bit_length;
                let mut i = 0;
                while bl > 0 {
                    let length = bl.min(8) as i32;
                    let value = ext.get(i).copied().ok_or(AVERROR_INVALIDDATA)?;
                    cbs_write_unsigned(pbc, length, value as u32, 0, max_uint_bits(length))?;
                    bl -= length as usize;
                    i += 1;
                }
            }
            cbs_write_unsigned(pbc, 1, 1, 1, 1)?; // bit_equal_to_one
            while pbc.put_bits_count() % 8 != 0 {
                cbs_write_unsigned(pbc, 1, 0, 0, 0)?; // bit_equal_to_zero
            }
        }

        current.payload_size = ((pbc.put_bits_count() - start_position) / 8) as u32;
    } else {
        let data = match &current.payload {
            SeiPayload::Unknown(d) => d,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if data.len() < current.payload_size as usize {
            av_log(None, AV_LOG_ERROR, "payload must be set for writing.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..current.payload_size as usize {
            cbs_write_unsigned(pbc, 8, data[i] as u32, 0, 255)?;
        }
    }
    Ok(())
}

/// `ff_cbs_sei_read_message_list` (cbs_sei.c + cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_read_message_list(
    h264: &mut CodedBitstreamH264Context,
    rw: &mut GetBitContext,
    current: &mut SEIRawMessageList,
    _prefix: i32,
) -> Result<(), i32> {
    loop {
        let mut payload_type: u32 = 0;
        let mut payload_size: u32 = 0;

        while rw.show_bits(8) == 0xff {
            rw.fixed(8, 0xff)?;
            payload_type = payload_type.wrapping_add(255);
        }
        let tmp = cbs_read_unsigned(rw, 8, 0, 254)?;
        payload_type = payload_type.wrapping_add(tmp);

        while rw.show_bits(8) == 0xff {
            rw.fixed(8, 0xff)?;
            payload_size = payload_size.wrapping_add(255);
        }
        let tmp = cbs_read_unsigned(rw, 8, 0, 254)?;
        payload_size = payload_size.wrapping_add(tmp);

        // There must be space remaining for both the payload and the
        // trailing bits on the SEI NAL unit.
        if payload_size.wrapping_add(1) > (rw.bits_left() / 8) as u32 {
            av_log(None, AV_LOG_ERROR, "Invalid SEI message: payload_size too large.\n");
            return Err(AVERROR_INVALIDDATA);
        }

        // init_get_bits(&payload_gbc, rw->buffer, get_bits_count(rw) + 8*payload_size);
        // skip_bits_long(&payload_gbc, get_bits_count(rw));
        // The payload starts byte-aligned, so a sub-slice of exactly
        // payload_size bytes is bit-exact with the C context (peeks are
        // masked to bits_left by the ue/se decoders).
        let start = rw.get_bits_count();
        let byte_start = (start >> 3) as usize;
        let plen = payload_size as usize;
        let mut payload_gbc = {
            let buf = rw.buffer();
            if byte_start + plen > buf.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            GetBitContext::init_get_bits(&buf[byte_start..byte_start + plen])
        };

        if h264.nb_sei_messages >= MAX_FRAGMENT_SEI_MESSAGES {
            av_log(None, AV_LOG_ERROR, "Too many SEI messages in a fragment.\n");
            return Err(AVERROR_PATCHWELCOME);
        }
        h264.nb_sei_messages += 1;

        current.messages.push(SEIRawMessage::default());
        let message = current.messages.last_mut().ok_or(AVERROR_BUG)?;
        message.payload_type = payload_type;
        message.payload_size = payload_size;

        ff_cbs_sei_read_message(h264, &mut payload_gbc, message)?;

        rw.skip_bits_long(8 * payload_size as i32);

        if !ff_cbs_h2645_read_more_rbsp_data(rw) {
            break;
        }
    }
    Ok(())
}

/// `ff_cbs_sei_write_message_list` (cbs_sei.c + cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_write_message_list(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut SEIRawMessageList,
    _prefix: i32,
) -> Result<(), i32> {
    for message in current.messages.iter_mut() {
        // We write the payload twice in order to find the size.  The C
        // restores *rw from a struct copy; PutBitContext owns its buffer so
        // we clone it (the SEI NAL is small).
        let start_state = pbc.clone();
        for _ in 0..2 {
            *pbc = start_state.clone();
            sei_write_headers(pbc, message.payload_type, message.payload_size)?;
            ff_cbs_sei_write_message(h264, pbc, message)?;
        }
    }
    Ok(())
}

/// `ff_cbs_h2645_read_more_rbsp_data` (cbs_h2645.c).
pub fn ff_cbs_h2645_read_more_rbsp_data(gbc: &GetBitContext) -> bool {
    let bits_left = gbc.bits_left();
    if bits_left > 8 {
        return true;
    }
    if bits_left == 0 {
        return false;
    }
    if gbc.show_bits(bits_left) & max_uint_bits(bits_left - 1) != 0 {
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// libavcodec/h2645_parse.c — NAL splitting / RBSP extraction (H.264 subset)
// ---------------------------------------------------------------------------

/// `H2645NAL` (h2645_parse.h) — owned form (the C points into the input or
/// the RBSP buffer).
#[derive(Debug, Clone, Default)]
pub struct H2645Nal {
    pub data: Vec<u8>,
    pub size: usize,
    pub type_: u8,
    pub ref_idc: u8,
}

/// `ff_h2645_extract_rbsp` (h2645_parse.c), scalar (`HAVE_FAST_UNALIGNED=0`)
/// loop — bit-exact with the word-at-a-time fast path.  Returns
/// (unescaped_data, consumed_input_bytes).
fn h2645_extract_rbsp(src: &[u8], small_padding: bool) -> (Vec<u8>, usize) {
    let length = src.len();
    if length == 0 {
        return (Vec::new(), 0);
    }
    let mut i: usize = 0;
    let mut length = length;
    while i + 1 < length {
        if src[i] != 0 {
            i += 2;
            continue;
        }
        if i > 0 && src[i - 1] == 0 {
            i -= 1;
        }
        // STARTCODE_TEST
        if i + 2 < length && src[i + 1] == 0 && (src[i + 2] == 3 || src[i + 2] == 1) {
            if src[i + 2] == 1 {
                // startcode, so we must be past the end
                length = i;
            }
            break;
        }
        i += 2;
    }

    if i + 1 >= length && small_padding {
        // no escaped 0
        return (src[..length].to_vec(), length);
    } else if i > length {
        i = length;
    }

    let mut dst: Vec<u8> = Vec::with_capacity(length);
    dst.extend_from_slice(&src[..i]);
    let mut si = i;
    let mut nsc = false;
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
                continue;
            } else {
                // next start code
                nsc = true;
                break;
            }
        }
        dst.push(src[si]);
        si += 1;
    }
    if !nsc {
        while si < length {
            dst.push(src[si]);
            si += 1;
        }
    }
    (dst, si)
}

/// `find_next_start_code` (h2645_parse.c).
fn find_next_start_code(buf: &[u8], pos: usize, next_avc: i32) -> i32 {
    let remaining = next_avc - pos as i32;
    if remaining <= 3 {
        return remaining;
    }
    let mut i: i32 = 0;
    while i + 3 < remaining {
        let p = pos + i as usize;
        if buf[p] == 0 && buf[p + 1] == 0 && buf[p + 2] == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// `get_bit_length` (h2645_parse.c).
fn get_bit_length(data: &[u8], min_size: i32, skip_trailing_zeros: bool) -> Result<i32, i32> {
    let mut size = data.len() as i32;
    let mut trailing_padding = 0;
    while skip_trailing_zeros && size > 0 && data[size as usize - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return Ok(0);
    }
    if size <= min_size {
        if (data.len() as i32) < min_size {
            return Err(AVERROR_INVALIDDATA);
        }
        size = min_size;
    } else {
        let v = data[size as usize - 1];
        // remove the stop bit and following trailing zeros,
        // or nothing for damaged bitstreams
        if v != 0 {
            trailing_padding = v.trailing_zeros() as i32 + 1;
        }
    }
    if size > i32::MAX / 8 {
        return Err(AVERROR_ERANGE);
    }
    Ok(size * 8 - trailing_padding)
}

/// `h264_parse_nal_header` (h2645_parse.c) — returns (nal_ref_idc, nal_unit_type).
fn h264_parse_nal_header(data: &[u8]) -> Result<(u8, u8), i32> {
    let mut gb = GetBitContext::init_get_bits(data);
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let ref_idc = gb.get_bits(2) as u8;
    let type_ = gb.get_bits(5) as u8;
    Ok((ref_idc, type_))
}

/// `ff_h2645_packet_split` (h2645_parse.c), H.264 codec_id.  The RBSP buffer
/// is not materialised: each NAL owns its unescaped copy.
pub fn h2645_packet_split(
    buf: &[u8],
    nal_length_size: i32,
    is_nalff: bool,
    small_padding: bool,
) -> Result<Vec<H2645Nal>, i32> {
    let length = buf.len() as i32;
    let mut nals: Vec<H2645Nal> = Vec::new();
    let mut bc_pos: i32 = 0;
    let mut next_avc: i32 = if is_nalff { 0 } else { length };

    while length - bc_pos >= 4 {
        let extract_length: i32;
        let mut skip_trailing_zeros = true;

        if bc_pos == next_avc {
            // get_nalsize
            if bc_pos >= length - nal_length_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut nalsize: u32 = 0;
            for _ in 0..nal_length_size {
                nalsize = (nalsize << 8) | buf[bc_pos as usize] as u32;
                bc_pos += 1;
            }
            let nalsize_i = nalsize as i32;
            if nalsize_i <= 0 || nalsize_i > length - bc_pos {
                av_log(None, AV_LOG_ERROR, "Invalid NAL unit size.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            extract_length = nalsize_i;
            next_avc = bc_pos + extract_length;
        } else {
            if bc_pos > next_avc {
                av_log(None, AV_LOG_WARNING, "Exceeded next NALFF position, re-syncing.\n");
            }
            // search start code
            let buf_index = find_next_start_code(buf, bc_pos as usize, next_avc);
            bc_pos += buf_index;

            if length - bc_pos == 0 {
                if !nals.is_empty() {
                    // No more start codes: we discarded some irrelevant
                    // bytes at the end of the packet.
                    return Ok(nals);
                } else {
                    av_log(None, AV_LOG_ERROR, "No start code is found.\n");
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            extract_length = (length - bc_pos).min(next_avc - bc_pos);

            if bc_pos >= next_avc {
                // skip to the start of the next NAL
                bc_pos += next_avc - bc_pos;
                continue;
            }
        }

        let start = bc_pos as usize;
        let end = (bc_pos + extract_length) as usize;
        let (data, consumed) = h2645_extract_rbsp(&buf[start..end], small_padding);
        bc_pos += consumed as i32;

        /* see commit 3566042a0 */
        if length - bc_pos >= 4 && peek_be32(buf, bc_pos as usize) == 0x000001E0 {
            skip_trailing_zeros = false;
        }

        let size_bits = get_bit_length(&data, 1, skip_trailing_zeros)?;
        if data.is_empty() || size_bits <= 0 {
            continue;
        }

        // Reset type in case it contains a stale value from a previously parsed NAL
        match h264_parse_nal_header(&data) {
            Ok((ref_idc, type_)) => {
                let size = data.len();
                nals.push(H2645Nal { data, size, type_, ref_idc });
            }
            Err(_) => {
                av_log(None, AV_LOG_WARNING, "Failed to parse header of NALU. Skipping NALU.\n");
            }
        }
    }
    Ok(nals)
}

/// `bytestream2_peek_be32` on a raw buffer.
fn peek_be32(buf: &[u8], pos: usize) -> u32 {
    if pos + 4 > buf.len() {
        return 0;
    }
    u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
}

/// `ff_h2645_unit_requires_zero_byte` (h2645_parse.c), H.264.
pub fn ff_h2645_unit_requires_zero_byte(nal_unit_type: u32, nal_unit_index: usize) -> bool {
    // Section B.1.2 in H.264.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return true;
    }
    nal_unit_type == H264_NAL_SPS || nal_unit_type == H264_NAL_PPS
}

/// `ff_cbs_h2645_fragment_add_nals` (cbs_h2645.c).
pub fn ff_cbs_h2645_fragment_add_nals(
    h264: &mut CodedBitstreamH264Context,
    frag: &mut CodedBitstreamFragment,
    packet: &[H2645Nal],
) -> Result<(), i32> {
    let _ = h264;
    for nal in packet {
        // Remove trailing zeroes.
        let mut size = nal.size;
        while size > 0 && nal.data[size - 1] == 0 {
            size -= 1;
        }
        if size == 0 {
            av_log(None, AV_LOG_VERBOSE, "Discarding empty 0 NAL unit\n");
            continue;
        }
        let mut unit = CodedBitstreamUnit::default();
        unit.nal_unit_type = nal.type_ as u32;
        unit.set_data(nal.data[..size].to_vec());
        frag.units.push(unit);
    }
    Ok(())
}

/// `ff_cbs_h2645_write_slice_data` (cbs_h2645.c).
pub fn ff_cbs_h2645_write_slice_data(
    pbc: &mut PutBitContext,
    data: &[u8],
    data_size: usize,
    data_bit_start: i32,
) -> Result<(), i32> {
    debug_assert!(data_bit_start >= 0 && data_size > data_bit_start as usize / 8);
    let rest = data_size - ((data_bit_start + 7) as usize) / 8;
    let mut pos = data_bit_start as usize / 8;

    if rest == 0 {
        // rbsp_stop_one_bit (no full bytes remain)
        let temp0 = data[pos] & (max_uint_bits(8 - data_bit_start % 8) as u8);
        debug_assert!(temp0 != 0);
        let i0 = data[pos].trailing_zeros() as i32;
        let temp = temp0 >> i0;
        let n = 8 - i0 - data_bit_start % 8;
        pbc.put_bits(n, temp as u64);
        if pbc.put_bits_count() % 8 != 0 {
            pbc.put_bits(8 - pbc.put_bits_count() % 8, 0);
        }
        return Ok(());
    }

    // First copy the remaining bits of the first byte
    if data_bit_start % 8 != 0 {
        let n = 8 - data_bit_start % 8;
        pbc.put_bits(n, (data[pos] & (max_uint_bits(n) as u8)) as u64);
        pos += 1;
    }

    if pbc.put_bits_count() % 8 == 0 {
        // If the writer is aligned at this point, memcpy can be used.
        pbc.flush_put_bits();
        pbc.put_bytes_at_ptr(&data[pos..pos + rest]);
    } else {
        // If not, we have to copy manually.
        let mut rest_mut = rest;
        while rest_mut > 4 {
            let v = u32::from_be_bytes([
                data[pos],
                data[pos + 1],
                data[pos + 2],
                data[pos + 3],
            ]);
            pbc.put_bits32(v);
            rest_mut -= 4;
            pos += 4;
        }
        while rest_mut > 1 {
            pbc.put_bits(8, data[pos] as u64);
            rest_mut -= 1;
            pos += 1;
        }
        // rbsp_stop_one_bit
        let temp = data[pos];
        debug_assert!(temp != 0);
        let i = temp.trailing_zeros() as i32;
        let temp = temp >> i;
        let n = 8 - i;
        pbc.put_bits(n, temp as u64);
        if pbc.put_bits_count() % 8 != 0 {
            pbc.put_bits(8 - pbc.put_bits_count() % 8, 0);
        }
    }
    Ok(())
}

/// `ff_cbs_h2645_assemble_fragment` (cbs_h2645.c).
pub fn ff_cbs_h2645_assemble_fragment(
    h264: &mut CodedBitstreamH264Context,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    let _ = h264;
    for unit in &frag.units {
        // Data should already all have been written when we get here.
        if unit.data.is_none() {
            return Err(AVERROR_BUG);
        }
    }

    let mut max_size: u64 = 0;
    for unit in &frag.units {
        // Start code + content with worst-case emulation prevention.
        max_size += 4 + (unit.data_size as u64) * 3 / 2;
    }
    if max_size > u64::MAX - AV_INPUT_BUFFER_PADDING_SIZE as u64 {
        return Err(AVERROR_ENOMEM);
    }

    let mut data: Vec<u8> = Vec::with_capacity(max_size as usize);
    for (i, unit) in frag.units.iter().enumerate() {
        if unit.data_bit_padding > 0 {
            if i < frag.units.len() - 1 {
                av_log(None, AV_LOG_WARNING, "Probably invalid unaligned padding on non-final NAL unit.\n");
            } else {
                frag.data_bit_padding = unit.data_bit_padding;
            }
        }

        if ff_h2645_unit_requires_zero_byte(unit.nal_unit_type, i) {
            // zero_byte
            data.push(0);
        }
        // start_code_prefix_one_3bytes
        data.push(0);
        data.push(0);
        data.push(1);

        let udata = unit.data.as_ref().ok_or(AVERROR_BUG)?;
        let mut zero_run = 0usize;
        for &b in &udata[..unit.data_size] {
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
                zero_run = (b == 0) as usize;
            }
            data.push(b);
        }
    }

    debug_assert!(data.len() as u64 <= max_size);
    frag.data_size = data.len();
    frag.data = Some(data);
    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_h264.c — fragment splitting, unit read/write, context hooks
// ---------------------------------------------------------------------------

/// Inner worker for [`cbs_h264_split_fragment`] (takes the fragment data as a
/// separate borrow so units can be appended to `frag`).
fn cbs_h264_split_fragment_inner(
    h264: &mut CodedBitstreamH264Context,
    frag: &mut CodedBitstreamFragment,
    data: &[u8],
    header: bool,
) -> Result<(), i32> {
    use rustmpeg_bitstream::bytestream::GetByteContext;

    if data.is_empty() {
        return Ok(());
    }

    if header && data[0] != 0 {
        // AVCC header.
        h264.mp4 = true;

        let mut gbc = GetByteContext::init(data);
        if gbc.bytes_left() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }

        let version = gbc.get_byte();
        if version != 1 {
            av_log(None, AV_LOG_ERROR, "Invalid AVCC header: first byte.\n");
            return Err(AVERROR_INVALIDDATA);
        }

        gbc.skip(3);
        h264.nal_length_size = (gbc.get_byte() as i32 & 3) + 1;

        // SPS array.
        let count = (gbc.get_byte() & 0x1f) as i32;
        let start = gbc.tell();
        for i in 0..count {
            if gbc.bytes_left() < 2 * (count - i) {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = gbc.get_be16();
            if gbc.bytes_left() < size as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            gbc.skip(size);
        }
        let end = gbc.tell();

        let nals = h2645_packet_split(&data[start as usize..end as usize], 2, true, true)?;
        ff_cbs_h2645_fragment_add_nals(h264, frag, &nals)?;

        // PPS array.
        let count = gbc.get_byte() as i32;
        let start = gbc.tell();
        for i in 0..count {
            if gbc.bytes_left() < 2 * (count - i) {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = gbc.get_be16();
            if gbc.bytes_left() < size as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
            gbc.skip(size);
        }
        let end = gbc.tell();

        let nals = h2645_packet_split(&data[start as usize..end as usize], 2, true, true)?;
        ff_cbs_h2645_fragment_add_nals(h264, frag, &nals)?;

        if gbc.bytes_left() > 0 {
            av_log(None, AV_LOG_WARNING, "bytes left at end of AVCC header.\n");
        }
    } else {
        // Annex B, or later MP4 with already-known parameters.
        let is_nalff = h264.mp4;
        let nals = h2645_packet_split(data, h264.nal_length_size, is_nalff, true)?;
        ff_cbs_h2645_fragment_add_nals(h264, frag, &nals)?;
    }

    Ok(())
}

/// `cbs_h264_split_fragment` (cbs_h264.c).
pub fn cbs_h264_split_fragment(
    h264: &mut CodedBitstreamH264Context,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> Result<(), i32> {
    debug_assert!(frag.data.is_some() && frag.units.is_empty());
    h264.nb_sei_messages = 0;
    let data = frag.data.take().ok_or(AVERROR_BUG)?;
    let res = cbs_h264_split_fragment_inner(h264, frag, &data, header);
    frag.data = Some(data);
    res
}

/// `cbs_h2645_replace_ps(SPS, sps, seq_parameter_set_id)`.
pub fn cbs_h264_replace_sps(h264: &mut CodedBitstreamH264Context, sps: Box<H264RawSPS>) {
    let id = sps.seq_parameter_set_id as usize;
    if h264.active_sps == Some(id) {
        h264.active_sps = None;
    }
    h264.sps[id] = Some(sps);
}

/// `cbs_h2645_replace_ps(PPS, pps, pic_parameter_set_id)`.
pub fn cbs_h264_replace_pps(h264: &mut CodedBitstreamH264Context, pps: Box<H264RawPPS>) {
    let id = pps.pic_parameter_set_id as usize;
    if h264.active_pps == Some(id) {
        h264.active_pps = None;
    }
    h264.pps[id] = Some(pps);
}

/// `cbs_h264_read_nal_unit` (cbs_h264.c).
pub fn cbs_h264_read_nal_unit(
    h264: &mut CodedBitstreamH264Context,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    let data = unit.data.as_ref().ok_or(AVERROR_BUG)?;
    let mut gbc = GetBitContext::init_get_bits(data);

    // ff_cbs_alloc_unit_content
    let content = match unit.nal_unit_type {
        H264_NAL_SPS => CbsUnitContent::Sps(Box::new(H264RawSPS::default())),
        H264_NAL_SPS_EXT => CbsUnitContent::SpsExt(Box::new(H264RawSPSExtension::default())),
        H264_NAL_PPS => CbsUnitContent::Pps(Box::new(H264RawPPS::default())),
        H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_AUXILIARY_SLICE => {
            CbsUnitContent::Slice(Box::new(H264RawSlice::default()))
        }
        H264_NAL_AUD => CbsUnitContent::Aud(Box::new(H264RawAUD::default())),
        H264_NAL_SEI => CbsUnitContent::Sei(Box::new(H264RawSEI::default())),
        H264_NAL_FILLER_DATA => CbsUnitContent::Filler(Box::new(H264RawFiller::default())),
        H264_NAL_END_SEQUENCE | H264_NAL_END_STREAM => {
            CbsUnitContent::NalHeader(Box::new(H264RawNALUnitHeader::default()))
        }
        _ => return Err(AVERROR_ENOSYS),
    };
    unit.content = Some(content);

    match unit.nal_unit_type {
        H264_NAL_SPS => {
            let sps = match unit.content.as_mut() {
                Some(CbsUnitContent::Sps(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_sps(h264, &mut gbc, sps)?;
        }
        H264_NAL_SPS_EXT => {
            let sps_ext = match unit.content.as_mut() {
                Some(CbsUnitContent::SpsExt(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_sps_extension(h264, &mut gbc, sps_ext)?;
        }
        H264_NAL_PPS => {
            let pps = match unit.content.as_mut() {
                Some(CbsUnitContent::Pps(p)) => &mut **p,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_pps(h264, &mut gbc, pps)?;
        }
        H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_AUXILIARY_SLICE => {
            let slice = match unit.content.as_mut() {
                Some(CbsUnitContent::Slice(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_slice_header(h264, &mut gbc, &mut slice.header)?;

            if !ff_cbs_h2645_read_more_rbsp_data(&gbc) {
                return Err(AVERROR_INVALIDDATA);
            }

            let pos = gbc.get_bits_count();
            let len = unit.data_size;
            let data = unit.data.as_ref().ok_or(AVERROR_BUG)?;

            slice.data_size = len - pos as usize / 8;
            slice.data = Some(data[pos as usize / 8..].to_vec());
            slice.data_bit_start = pos % 8;
        }
        H264_NAL_AUD => {
            let aud = match unit.content.as_mut() {
                Some(CbsUnitContent::Aud(a)) => &mut **a,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_aud(h264, &mut gbc, aud)?;
        }
        H264_NAL_SEI => {
            let sei = match unit.content.as_mut() {
                Some(CbsUnitContent::Sei(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_sei(h264, &mut gbc, sei)?;
        }
        H264_NAL_FILLER_DATA => {
            let filler = match unit.content.as_mut() {
                Some(CbsUnitContent::Filler(f)) => &mut **f,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_read_filler(h264, &mut gbc, filler)?;
        }
        H264_NAL_END_SEQUENCE | H264_NAL_END_STREAM => {
            let header = match unit.content.as_mut() {
                Some(CbsUnitContent::NalHeader(h)) => &mut **h,
                _ => return Err(AVERROR_BUG),
            };
            if unit.nal_unit_type == H264_NAL_END_SEQUENCE {
                cbs_h264_read_end_of_sequence(h264, &mut gbc, header)?;
            } else {
                cbs_h264_read_end_of_stream(h264, &mut gbc, header)?;
            }
        }
        _ => return Err(AVERROR_ENOSYS),
    }

    // cbs_h2645_replace_ps: the context stores an owned copy of the parameter
    // set (the C shares the refcounted struct; see module docs).
    match unit.nal_unit_type {
        H264_NAL_SPS => {
            let sps = match unit.content.as_ref() {
                Some(CbsUnitContent::Sps(s)) => &**s,
                _ => return Err(AVERROR_BUG),
            };
            let id = sps.seq_parameter_set_id as usize;
            if h264.active_sps == Some(id) {
                h264.active_sps = None;
            }
            h264.sps[id] = Some(Box::new(*sps));
        }
        H264_NAL_PPS => {
            let pps = match unit.content.as_ref() {
                Some(CbsUnitContent::Pps(p)) => &**p,
                _ => return Err(AVERROR_BUG),
            };
            let id = pps.pic_parameter_set_id as usize;
            if h264.active_pps == Some(id) {
                h264.active_pps = None;
            }
            h264.pps[id] = Some(Box::new(pps.clone()));
        }
        _ => {}
    }

    Ok(())
}

/// `cbs_h264_write_nal_unit` (cbs_h264.c).
pub fn cbs_h264_write_nal_unit(
    h264: &mut CodedBitstreamH264Context,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    match unit.nal_unit_type {
        H264_NAL_SPS => {
            let sps = match unit.content.as_mut() {
                Some(CbsUnitContent::Sps(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_sps(h264, pbc, sps)?;
            let sps_box = match unit.content.as_ref() {
                Some(CbsUnitContent::Sps(s)) => Box::new(**s),
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_replace_sps(h264, sps_box);
        }
        H264_NAL_SPS_EXT => {
            let sps_ext = match unit.content.as_mut() {
                Some(CbsUnitContent::SpsExt(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_sps_extension(h264, pbc, sps_ext)?;
        }
        H264_NAL_PPS => {
            let pps = match unit.content.as_mut() {
                Some(CbsUnitContent::Pps(p)) => &mut **p,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_pps(h264, pbc, pps)?;
            let pps_box = match unit.content.as_ref() {
                Some(CbsUnitContent::Pps(p)) => p.clone(),
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_replace_pps(h264, pps_box);
        }
        H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_AUXILIARY_SLICE => {
            let slice = match unit.content.as_mut() {
                Some(CbsUnitContent::Slice(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_slice_header(h264, pbc, &mut slice.header)?;

            if let Some(data) = &slice.data {
                ff_cbs_h2645_write_slice_data(pbc, data, slice.data_size, slice.data_bit_start)?;
            } else {
                // No slice data - that was just the header.
                // (Bitstream may be unaligned!)
            }
        }
        H264_NAL_AUD => {
            let aud = match unit.content.as_mut() {
                Some(CbsUnitContent::Aud(a)) => &mut **a,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_aud(h264, pbc, aud)?;
        }
        H264_NAL_SEI => {
            let sei = match unit.content.as_mut() {
                Some(CbsUnitContent::Sei(s)) => &mut **s,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_sei(h264, pbc, sei)?;
        }
        H264_NAL_FILLER_DATA => {
            let filler = match unit.content.as_mut() {
                Some(CbsUnitContent::Filler(f)) => &mut **f,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_filler(h264, pbc, filler)?;
        }
        H264_NAL_END_SEQUENCE => {
            let header = match unit.content.as_mut() {
                Some(CbsUnitContent::NalHeader(h)) => &mut **h,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_end_of_sequence(h264, pbc, header)?;
        }
        H264_NAL_END_STREAM => {
            let header = match unit.content.as_mut() {
                Some(CbsUnitContent::NalHeader(h)) => &mut **h,
                _ => return Err(AVERROR_BUG),
            };
            cbs_h264_write_end_of_stream(h264, pbc, header)?;
        }
        _ => {
            av_log(None, AV_LOG_ERROR, "Write unimplemented for NAL unit type.\n");
            return Err(AVERROR_PATCHWELCOME);
        }
    }

    Ok(())
}

/// `cbs_h264_discarded_nal_unit` (cbs_h264.c).
pub fn cbs_h264_discarded_nal_unit(
    h264: &CodedBitstreamH264Context,
    unit: &CodedBitstreamUnit,
    skip: i32,
) -> i32 {
    let _ = h264;
    if skip <= AVDISCARD_DEFAULT {
        return 0;
    }

    // keep non-VCL
    if unit.nal_unit_type != H264_NAL_SLICE
        && unit.nal_unit_type != H264_NAL_IDR_SLICE
        && unit.nal_unit_type != H264_NAL_AUXILIARY_SLICE
    {
        return 0;
    }

    if skip >= AVDISCARD_ALL {
        return 1;
    }

    if skip >= AVDISCARD_NONKEY && unit.nal_unit_type != H264_NAL_IDR_SLICE {
        return 1;
    }

    let header = match &unit.content {
        Some(CbsUnitContent::Slice(s)) => &s.header.nal_unit_header,
        _ => {
            av_log(None, AV_LOG_WARNING, "h264 nal unit header is null, missing decompose?\n");
            return 0;
        }
    };

    if skip >= AVDISCARD_NONREF && header.nal_ref_idc == 0 {
        return 1;
    }

    let slice = match &unit.content {
        Some(CbsUnitContent::Slice(s)) => &s.header,
        _ => {
            av_log(None, AV_LOG_WARNING, "h264 slice header is null, missing decompose?\n");
            return 0;
        }
    };

    let slice_type_i = slice.slice_type % 5 == 2;
    let slice_type_b = slice.slice_type % 5 == 1;
    let slice_type_si = slice.slice_type % 5 == 4;

    if skip >= AVDISCARD_BIDIR && slice_type_b {
        return 1;
    }
    if skip >= AVDISCARD_NONINTRA && !slice_type_i && !slice_type_si {
        return 1;
    }

    0
}

/// `cbs_h264_flush` (cbs_h264.c).
pub fn cbs_h264_flush(h264: &mut CodedBitstreamH264Context) {
    for i in 0..H264_MAX_SPS_COUNT {
        h264.sps[i] = None;
    }
    for i in 0..H264_MAX_PPS_COUNT {
        h264.pps[i] = None;
    }

    h264.active_sps = None;
    h264.active_pps = None;
    h264.last_slice_nal_unit_type = 0;
}

/// `cbs_h264_close` (cbs_h264.c).  The C also frees the H2645Packet; the
/// owned-Vec model has nothing to release.
pub fn cbs_h264_close(h264: &mut CodedBitstreamH264Context) {
    cbs_h264_flush(h264);
}

/// `cbs_read_fragment_content` (cbs.c) — decompose all units.  ENOSYS /
/// EAGAIN are logged and skipped, exactly as upstream.
fn cbs_read_fragment_content(
    h264: &mut CodedBitstreamH264Context,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for unit in frag.units.iter_mut() {
        // ctx->decompose_unit_types is NULL: decompose every unit.
        unit.content = None;

        debug_assert!(unit.data.is_some());

        match cbs_h264_read_nal_unit(h264, unit) {
            Ok(()) => {}
            Err(AVERROR_ENOSYS) => {
                av_log(None, AV_LOG_VERBOSE, "Decomposition unimplemented for unit.\n");
            }
            Err(AVERROR_EAGAIN) => {
                av_log(None, AV_LOG_VERBOSE, "Skipping decomposition of unit.\n");
                unit.content = None;
            }
            Err(e) => {
                av_log(None, AV_LOG_ERROR, "Failed to read unit.\n");
                return Err(e);
            }
        }
    }
    Ok(())
}

impl CodedBitstreamH264Context {
    /// `ff_cbs_read(ctx, frag, NULL, data, size)` — split + decompose.
    pub fn read(
        &mut self,
        frag: &mut CodedBitstreamFragment,
        data: &[u8],
        header: bool,
    ) -> Result<(), i32> {
        // cbs_fill_fragment_data
        frag.data = Some(data.to_vec());
        frag.data_size = data.len();
        frag.data_bit_padding = 0;

        cbs_h264_split_fragment(self, frag, header)?;

        cbs_read_fragment_content(self, frag)
    }

    /// `ff_cbs_write_fragment_data(ctx, frag)` — write all units + assemble.
    pub fn write_fragment_data(&mut self, frag: &mut CodedBitstreamFragment) -> Result<(), i32> {
        for unit in frag.units.iter_mut() {
            if unit.content.is_none() {
                continue;
            }

            unit.data = None;
            unit.data_size = 0;

            // cbs_write_unit_data (growable writer; no ENOSPC retry loop)
            let mut pbc = PutBitContext::new();
            cbs_h264_write_nal_unit(self, unit, &mut pbc)?;

            let bit_count = pbc.put_bits_count();
            unit.data_bit_padding = if bit_count % 8 != 0 {
                (8 - bit_count % 8) as usize
            } else {
                0
            };

            let bytes = pbc.finish();
            unit.data_size = bytes.len();
            unit.data = Some(bytes);
        }

        frag.data = None;
        frag.data_size = 0;
        frag.data_bit_padding = 0;

        ff_cbs_h2645_assemble_fragment(self, frag)
    }
}

// ---------------------------------------------------------------------------
// Concrete C-named entry points (the C FUNC_H264 / FUNC_SEI_EXPORT macros
// instantiate cbs_h264_read_<name> / cbs_h264_write_<name> from the shared
// template).  These wrap the generic functions with GetBitContext /
// PutBitContext.
// ---------------------------------------------------------------------------

macro_rules! cbs_rw_pair {
    ($read:ident, $write:ident, $inner:ident, $ty:ty) => {
        pub fn $read(
            h264: &mut CodedBitstreamH264Context,
            gbc: &mut GetBitContext,
            current: &mut $ty,
        ) -> Result<(), i32> {
            $inner(gbc, h264, current)
        }
        pub fn $write(
            h264: &mut CodedBitstreamH264Context,
            pbc: &mut PutBitContext,
            current: &mut $ty,
        ) -> Result<(), i32> {
            $inner(pbc, h264, current)
        }
    };
}

cbs_rw_pair!(cbs_h264_read_sps, cbs_h264_write_sps, sps, H264RawSPS);
cbs_rw_pair!(cbs_h264_read_sps_extension, cbs_h264_write_sps_extension, sps_extension, H264RawSPSExtension);
cbs_rw_pair!(cbs_h264_read_pps, cbs_h264_write_pps, pps, H264RawPPS);
cbs_rw_pair!(cbs_h264_read_aud, cbs_h264_write_aud, aud, H264RawAUD);
cbs_rw_pair!(cbs_h264_read_filler, cbs_h264_write_filler, filler, H264RawFiller);
cbs_rw_pair!(cbs_h264_read_end_of_sequence, cbs_h264_write_end_of_sequence, end_of_sequence, H264RawNALUnitHeader);
cbs_rw_pair!(cbs_h264_read_end_of_stream, cbs_h264_write_end_of_stream, end_of_stream, H264RawNALUnitHeader);
cbs_rw_pair!(cbs_h264_read_slice_header, cbs_h264_write_slice_header, slice_header, H264RawSliceHeader);
cbs_rw_pair!(cbs_h264_read_ref_pic_list_modification, cbs_h264_write_ref_pic_list_modification, ref_pic_list_modification, H264RawSliceHeader);
cbs_rw_pair!(cbs_h264_read_pred_weight_table, cbs_h264_write_pred_weight_table, pred_weight_table, H264RawSliceHeader);
cbs_rw_pair!(cbs_h264_read_hrd_parameters, cbs_h264_write_hrd_parameters, hrd_parameters, H264RawHRD);

/// `FUNC(rbsp_trailing_bits)` — no `current` argument.
pub fn cbs_h264_read_rbsp_trailing_bits(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
) -> Result<(), i32> {
    rbsp_trailing_bits(gbc, h264)
}
/// `FUNC(rbsp_trailing_bits)` write side.
pub fn cbs_h264_write_rbsp_trailing_bits(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    rbsp_trailing_bits(pbc, h264)
}

/// `FUNC(nal_unit_header)`.
pub fn cbs_h264_read_nal_unit_header(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawNALUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    nal_unit_header(gbc, h264, current, valid_type_mask)
}
/// `FUNC(nal_unit_header)` write side.
pub fn cbs_h264_write_nal_unit_header(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawNALUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    nal_unit_header(pbc, h264, current, valid_type_mask)
}

/// `FUNC(scaling_list)`.
pub fn cbs_h264_read_scaling_list_sized(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawScalingList,
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    scaling_list(gbc, h264, current, size_of_scaling_list)
}
/// `FUNC(scaling_list)` write side.
pub fn cbs_h264_write_scaling_list_sized(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawScalingList,
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    scaling_list(pbc, h264, current, size_of_scaling_list)
}

/// `FUNC(vui_parameters)`.
pub fn cbs_h264_read_vui_parameters(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawVUI,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    vui_parameters(gbc, h264, current, sps)
}
/// `FUNC(vui_parameters)` write side.
pub fn cbs_h264_write_vui_parameters(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawVUI,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    vui_parameters(pbc, h264, current, sps)
}

/// `FUNC(vui_parameters_default)`.
pub fn cbs_h264_read_vui_parameters_default(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawVUI,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    vui_parameters_default(gbc, h264, current, sps)
}
/// `FUNC(vui_parameters_default)` write side.
pub fn cbs_h264_write_vui_parameters_default(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawVUI,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    vui_parameters_default(pbc, h264, current, sps)
}

/// `SEI_FUNC(sei_buffering_period)`.
pub fn cbs_h264_read_sei_buffering_period(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIBufferingPeriod,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_buffering_period(gbc, h264, current, state)
}
/// `SEI_FUNC(sei_buffering_period)` write side.
pub fn cbs_h264_write_sei_buffering_period(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIBufferingPeriod,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_buffering_period(pbc, h264, current, state)
}

/// `FUNC(sei_pic_timestamp)`.
pub fn cbs_h264_read_sei_pic_timestamp(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIPicTimestamp,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    sei_pic_timestamp(gbc, h264, current, sps)
}
/// `FUNC(sei_pic_timestamp)` write side.
pub fn cbs_h264_write_sei_pic_timestamp(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIPicTimestamp,
    sps: &H264RawSPS,
) -> Result<(), i32> {
    sei_pic_timestamp(pbc, h264, current, sps)
}

/// `SEI_FUNC(sei_pic_timing)`.
pub fn cbs_h264_read_sei_pic_timing(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIPicTiming,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_pic_timing(gbc, h264, current, state)
}
/// `SEI_FUNC(sei_pic_timing)` write side.
pub fn cbs_h264_write_sei_pic_timing(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIPicTiming,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_pic_timing(pbc, h264, current, state)
}

/// `SEI_FUNC(sei_pan_scan_rect)`.
pub fn cbs_h264_read_sei_pan_scan_rect(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIPanScanRect,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_pan_scan_rect(gbc, h264, current, state)
}
/// `SEI_FUNC(sei_pan_scan_rect)` write side.
pub fn cbs_h264_write_sei_pan_scan_rect(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIPanScanRect,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_pan_scan_rect(pbc, h264, current, state)
}

/// `SEI_FUNC(sei_recovery_point)`.
pub fn cbs_h264_read_sei_recovery_point(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIRecoveryPoint,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_recovery_point(gbc, h264, current, state)
}
/// `SEI_FUNC(sei_recovery_point)` write side.
pub fn cbs_h264_write_sei_recovery_point(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIRecoveryPoint,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_recovery_point(pbc, h264, current, state)
}

/// `SEI_FUNC(film_grain_characteristics)` (H.264).
pub fn cbs_h264_read_film_grain_characteristics(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawFilmGrainCharacteristics,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    film_grain_characteristics(gbc, h264, current, state)
}
/// `SEI_FUNC(film_grain_characteristics)` (H.264) write side.
pub fn cbs_h264_write_film_grain_characteristics(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawFilmGrainCharacteristics,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    film_grain_characteristics(pbc, h264, current, state)
}

/// `SEI_FUNC(sei_frame_packing_arrangement)` (H.264).
pub fn cbs_h264_read_sei_frame_packing_arrangement(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIFramePackingArrangement,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_frame_packing_arrangement(gbc, h264, current, state)
}
/// `SEI_FUNC(sei_frame_packing_arrangement)` (H.264) write side.
pub fn cbs_h264_write_sei_frame_packing_arrangement(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIFramePackingArrangement,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_frame_packing_arrangement(pbc, h264, current, state)
}

/// `SEI_FUNC(sei_display_orientation)`.
pub fn cbs_h264_read_sei_display_orientation(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSEIDisplayOrientation,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_display_orientation(gbc, h264, current, state)
}
/// `SEI_FUNC(sei_display_orientation)` write side.
pub fn cbs_h264_write_sei_display_orientation(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSEIDisplayOrientation,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_display_orientation(pbc, h264, current, state)
}

/// `FUNC(dec_ref_pic_marking)`.
pub fn cbs_h264_read_dec_ref_pic_marking(
    h264: &mut CodedBitstreamH264Context,
    gbc: &mut GetBitContext,
    current: &mut H264RawSliceHeader,
    idr_pic_flag: bool,
) -> Result<(), i32> {
    dec_ref_pic_marking(gbc, h264, current, idr_pic_flag)
}
/// `FUNC(dec_ref_pic_marking)` write side.
pub fn cbs_h264_write_dec_ref_pic_marking(
    h264: &mut CodedBitstreamH264Context,
    pbc: &mut PutBitContext,
    current: &mut H264RawSliceHeader,
    idr_pic_flag: bool,
) -> Result<(), i32> {
    dec_ref_pic_marking(pbc, h264, current, idr_pic_flag)
}

// SEI payload concrete entry points (ff_cbs_sei_read_/write_<name>).
macro_rules! sei_rw_pair {
    ($read:ident, $write:ident, $inner:ident, $ty:ty) => {
        pub fn $read(
            h264: &mut CodedBitstreamH264Context,
            gbc: &mut GetBitContext,
            current: &mut $ty,
            state: &mut SEIMessageState,
        ) -> Result<(), i32> {
            $inner(gbc, h264, current, state)
        }
        pub fn $write(
            h264: &mut CodedBitstreamH264Context,
            pbc: &mut PutBitContext,
            current: &mut $ty,
            state: &mut SEIMessageState,
        ) -> Result<(), i32> {
            $inner(pbc, h264, current, state)
        }
    };
}

sei_rw_pair!(ff_cbs_sei_read_filler_payload, ff_cbs_sei_write_filler_payload, filler_payload, SEIRawFillerPayload);
sei_rw_pair!(ff_cbs_sei_read_user_data_registered, ff_cbs_sei_write_user_data_registered, user_data_registered, SEIRawUserDataRegistered);
sei_rw_pair!(ff_cbs_sei_read_user_data_unregistered, ff_cbs_sei_write_user_data_unregistered, user_data_unregistered, SEIRawUserDataUnregistered);
sei_rw_pair!(ff_cbs_sei_read_decoded_picture_hash, ff_cbs_sei_write_decoded_picture_hash, decoded_picture_hash, SEIRawDecodedPictureHash);
sei_rw_pair!(ff_cbs_sei_read_mastering_display_colour_volume, ff_cbs_sei_write_mastering_display_colour_volume, mastering_display_colour_volume, SEIRawMasteringDisplayColourVolume);
sei_rw_pair!(ff_cbs_sei_read_content_light_level_info, ff_cbs_sei_write_content_light_level_info, content_light_level_info, SEIRawContentLightLevelInfo);
sei_rw_pair!(ff_cbs_sei_read_alternative_transfer_characteristics, ff_cbs_sei_write_alternative_transfer_characteristics, alternative_transfer_characteristics, SEIRawAlternativeTransferCharacteristics);
sei_rw_pair!(ff_cbs_sei_read_ambient_viewing_environment, ff_cbs_sei_write_ambient_viewing_environment, ambient_viewing_environment, SEIRawAmbientViewingEnvironment);

// ---------------------------------------------------------------------------
// Unit tests (scalar golden vectors; the oracle test file covers full
// read/write round-trips against FFmpeg 9.1).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn read_more_rbsp_data_golden() {
        // >8 bits left -> true
        let b = [0x80u8, 0x00, 0x00, 0x00];
        let gb = GetBitContext::init_get_bits(&b);
        assert!(ff_cbs_h2645_read_more_rbsp_data(&gb));
        // exactly the stop bit (0x80) -> false
        let b = [0x80u8];
        let gb = GetBitContext::init_get_bits(&b);
        assert!(!ff_cbs_h2645_read_more_rbsp_data(&gb));
        // 0 bits left -> false
        let b = [0xFFu8];
        let mut gb = GetBitContext::init_get_bits(&b);
        gb.skip_bits(8);
        assert!(!ff_cbs_h2645_read_more_rbsp_data(&gb));
        // stop bit + nonzero alignment -> true
        let b = [0xC0u8];
        let gb = GetBitContext::init_get_bits(&b);
        assert!(ff_cbs_h2645_read_more_rbsp_data(&gb));
    }

    #[test]
    fn aud_roundtrip() {
        // AUD: 0x09 header, primary_pic_type=0 (3 bits), stop bit + 4 align.
        let data = hex("00000001 09 10");
        let mut h264 = CodedBitstreamH264Context::new();
        let mut frag = CodedBitstreamFragment::default();
        h264.read(&mut frag, &data, false).unwrap();
        assert_eq!(frag.units.len(), 1);
        assert_eq!(frag.units[0].nal_unit_type, H264_NAL_AUD);
        let aud = match &frag.units[0].content {
            Some(CbsUnitContent::Aud(a)) => a,
            _ => panic!("aud content"),
        };
        assert_eq!(aud.primary_pic_type, 0);
        assert_eq!(aud.nal_unit_header.nal_unit_type, 9);
        assert_eq!(aud.nal_unit_header.nal_ref_idc, 0);

        h264.write_fragment_data(&mut frag).unwrap();
        let out = frag.data.unwrap();
        // assemble: zero_byte (index 0) + 00 00 01 + 09 10
        assert_eq!(out, hex("00000001 09 10"));
    }

    #[test]
    fn filler_data_roundtrip() {
        let data = hex("00000001 0C FF FF 80");
        let mut h264 = CodedBitstreamH264Context::new();
        let mut frag = CodedBitstreamFragment::default();
        h264.read(&mut frag, &data, false).unwrap();
        let filler = match &frag.units[0].content {
            Some(CbsUnitContent::Filler(f)) => f,
            _ => panic!("filler content"),
        };
        assert_eq!(filler.filler_size, 2);
        h264.write_fragment_data(&mut frag).unwrap();
        assert_eq!(frag.data.unwrap(), hex("00000001 0C FF FF 80"));
    }

    #[test]
    fn end_of_sequence_stream_roundtrip() {
        let data = hex("00000001 0A 00000001 0B");
        let mut h264 = CodedBitstreamH264Context::new();
        let mut frag = CodedBitstreamFragment::default();
        h264.read(&mut frag, &data, false).unwrap();
        assert_eq!(frag.units.len(), 2);
        h264.write_fragment_data(&mut frag).unwrap();
        // assemble: first NAL gets a zero_byte (4-byte start code); the second
        // (non-SPS/PPS, index 1) gets a 3-byte start code.
        assert_eq!(frag.data.unwrap(), hex("00000001 0A 000001 0B"));
    }

    #[test]
    fn sps_extension_roundtrip() {
        let data = hex("00000001 0D D0");
        let mut h264 = CodedBitstreamH264Context::new();
        let mut frag = CodedBitstreamFragment::default();
        h264.read(&mut frag, &data, false).unwrap();
        let ext = match &frag.units[0].content {
            Some(CbsUnitContent::SpsExt(e)) => e,
            _ => panic!("sps ext content"),
        };
        assert_eq!(ext.seq_parameter_set_id, 0);
        assert_eq!(ext.aux_format_idc, 0);
        h264.write_fragment_data(&mut frag).unwrap();
        assert_eq!(frag.data.unwrap(), hex("00000001 0D D0"));
    }

    #[test]
    fn emulation_prevention_roundtrip() {
        // NAL containing 00 00 03 00 must be unescaped on read and re-escaped
        // on write.  Use a filler-data NAL whose payload includes the pattern.
        // 0C header + FF (filler) is not suitable; craft a SEI NAL instead:
        // header 06, payload_type 03 (filler), size 04, payload FF FF FF FF,
        // stop 80 -> no escapes.  Force escapes via the assemble path with a
        // synthetic unit instead.
        let mut h264 = CodedBitstreamH264Context::new();
        let mut frag = CodedBitstreamFragment::default();
        let mut unit = CodedBitstreamUnit::default();
        unit.nal_unit_type = H264_NAL_FILLER_DATA;
        unit.set_data(hex("0C FF FF 80"));
        frag.units.push(unit);
        // Write a second unit whose raw data contains 00 00 00 -> assemble
        // must insert emulation prevention.  Use an unknown NAL type with
        // content = None so write_fragment_data skips it... instead build the
        // fragment data directly through assemble.
        let mut unit2 = CodedBitstreamUnit::default();
        unit2.nal_unit_type = H264_NAL_END_SEQUENCE;
        unit2.set_data(hex("0A 00 00 00"));
        frag.units.push(unit2);
        ff_cbs_h2645_assemble_fragment(&mut h264, &mut frag).unwrap();
        let out = frag.data.unwrap();
        // unit1: zero_byte + 00 00 01 + 0C FF FF 80
        // unit2: 00 00 01 + 0A 00 00 00 -> 00 00 01 0A 00 00 03 00
        assert_eq!(
            out,
            hex("00000001 0C FF FF 80 000001 0A 00 00 03 00")
        );
    }

    #[test]
    fn discarded_nal_unit_golden() {
        let mut h264 = CodedBitstreamH264Context::new();
        let data = hex("00000001 09 10");
        let mut frag = CodedBitstreamFragment::default();
        h264.read(&mut frag, &data, false).unwrap();
        let unit = &frag.units[0];
        // non-VCL is never discarded
        assert_eq!(cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_ALL), 0);
    }

    #[test]
    fn avcc_header_split() {
        // AVCC: version 1, profile 0x42, compat 0xC0, level 0x0A,
        // nal_length_size 4 (0xFF), 1 SPS (len 5: 67 42 C0 0A D9),
        // 1 PPS (len 3: 68 CB 83).  Minimal synthetic SPS/PPS bytes are not
        // parsed here (header split only); use a valid baseline SPS/PPS from
        // the oracle fixture instead in the integration test.
        let sps = hex("67 42 C0 0A D9");
        let pps = hex("68 CB 83");
        let mut avcc = vec![1u8, 0x42, 0xC0, 0x0A, 0xFF, 0xE1];
        avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&sps);
        avcc.push(1);
        avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&pps);

        let mut h264 = CodedBitstreamH264Context::new();
        let mut frag = CodedBitstreamFragment::default();
        // The synthetic SPS is truncated (no VUI/trailing) so full decompose
        // would fail; call split_fragment directly which only splits.
        frag.data = Some(avcc.clone());
        frag.data_size = avcc.len();
        cbs_h264_split_fragment(&mut h264, &mut frag, true).unwrap();
        assert_eq!(frag.units.len(), 2);
        assert_eq!(frag.units[0].nal_unit_type, H264_NAL_SPS);
        assert_eq!(frag.units[1].nal_unit_type, H264_NAL_PPS);
        assert!(h264.mp4);
        assert_eq!(h264.nal_length_size, 4);
    }
}





