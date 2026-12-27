//! H.264 / AVC / MPEG-4 Part 10 SEI decoding - literal port of
//! `libavcodec/h264_sei.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! Every function of `h264_sei.c` is ported literally:
//!
//! * [`ff_h264_sei_uninit`] - reset the per-frame SEI state.
//! * [`ff_h264_sei_process_picture_timing`] - parse a stored picture-timing
//!   payload against an active SPS (CPB/DPB delays, `pic_struct`, timecodes).
//! * [`ff_h264_sei_decode`] - the SEI NAL RBSP message loop (payload
//!   type/size with `0xFF` continuation bytes, dispatch, truncation and
//!   overread handling).
//! * [`ff_h264_sei_stereo_mode`] - the `H2645SEIFramePacking` -> stereo mode
//!   string mapping.
//! * the four static payload decoders (`decode_picture_timing`,
//!   `decode_recovery_point`, `decode_buffering_period`,
//!   `decode_green_metadata`).
//!
//! # Dependencies ported locally
//!
//! `h264_sei.c` calls into `h2645_sei.c` (`ff_h2645_sei_reset`,
//! `ff_h2645_sei_message_decode`) and `h264_ps.h` (`SPS`,
//! `H264ParamSets`). Those modules are not yet available in this crate
//! (`h2645_sei.rs` / `h264_ps.rs` are empty stubs), so the minimal pieces
//! needed by `h264_sei.c` are defined here:
//!
//! * [`H2645SEI`] and its sub-structs, plus [`ff_h2645_sei_reset`] and
//!   [`ff_h2645_sei_message_decode`] with the self-contained payload
//!   decoders (frame packing, display orientation, alternative transfer,
//!   ambient viewing environment, mastering display, content light, film
//!   grain, unregistered user data).
//! * [`Sps`] - the subset of `h264_ps.h`'s `SPS` that `h264_sei.c` reads.
//! * [`H264ParamSets`] - only `sps_list` is consulted by
//!   `decode_buffering_period`.
//!
//! # Integer / bit-exactness notes (traps found)
//!
//! * The crate is `#![forbid(unsafe_code)]`; this is a pure safe port. The
//!   C `void *logctx` becomes `Option<&OptObject>` (the `av_log` AVClass
//!   model); `NULL` logctx is `None`.
//! * C `!x` is *logical* NOT (`0`/`1`), not bitwise `~`. Used for
//!   `present = !cancel_flag` and `present = !get_bits1()`.
//! * `bytestream2_peek_ne16` is the *native-endian* 16-bit peek (LE on
//!   x86). It is only used as a zero test (`!= 0`), which is
//!   endian-independent: it is true iff at least one of the next two bytes
//!   is non-zero (the SEI `0x0000` terminator check).
//! * `get_bits_left()` may go negative after checked-mode clamped
//!   overreads; C `get_bits_left(gb) / 8` truncates toward zero, so the
//!   byte-context length is computed with Rust's truncating `/` and then
//!   clamped to the slice.
//! * `type` and `size` accumulate `0xFF` continuation bytes. C `int`
//!   overflow is UB but wraps in practice; reproduced with
//!   `wrapping_add`. `size` is `unsigned`, so the truncation check
//!   `size > bytestream2_get_bytes_left()` converts the (non-negative)
//!   byte count to `u32`.
//! * `H264SEITimeCode.dropframe` is only ever *set* to `1` (conditionally);
//!   it is never cleared, so it persists across `process_picture_timing`
//!   calls exactly like the C struct reuse.
//! * `H264SEIPictureTiming.payload[40]` is only overwritten for
//!   `payload_size_bytes` bytes; the tail keeps its previous value (C does
//!   not zero it). `payload_size_bytes` is the authoritative length.
//! * `decode_buffering_period` indexes `initial_cpb_removal_delay[32]`
//!   with `sps->cpb_cnt`; the SPS parser guarantees `cpb_cnt <= 32`. The
//!   loop bound is clamped to `0..=32` so a hand-built `Sps` with a larger
//!   `cpb_cnt` cannot panic (C would read out of bounds - UB).
//! * `ff_h264_sei_process_picture_timing` reads `h->payload` while writing
//!   the other `H264SEIPictureTiming` fields. C relies on the fields being
//!   disjoint; safe Rust cannot hold a borrow of `h.payload` across the
//!   writes, so the (<= 40 byte) payload is copied to a stack buffer first.
//!   The decoded bits are identical.
//! * `init_get_bits8` rejects `byte_size > INT_MAX/8` and the
//!   `init_get_bits` overflow guard (`bit_size >= INT_MAX - 512`) is
//!   reproduced.
//!
//! # Documented limits
//!
//! * `ff_itut_t35_parse_payload_to_struct` is not ported (it dispatches
//!   into A53-CC / AFD / HDR / Dolby-Vision side-data builders that live
//!   elsewhere). `decode_registered_user_data` therefore parses the T.35
//!   header with the crate's [`ff_itut_t35_parse_buffer`] and retains the
//!   raw payload + country/provider codes instead of building frame side
//!   data. The return value matches the C success path (`0`).
//! * `H2645SEI` models the reference-counted `AVBufferRef` /
//!   `av_refstruct` members as owned `Vec<u8>` / `Option<Box<..>>`; the
//!   side-data attachment step (`ff_h2645_sei_to_frame`) is out of scope.
//! * `Sps` is the field subset read by `h264_sei.c`, not the full
//!   `h264_ps.h` `SPS`.

#![allow(non_camel_case_types)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::too_many_arguments)]

use std::rc::Rc;

use rustmpeg_bitstream::{get_ue_golomb_31, get_ue_golomb_long, GetBitContext, GetByteContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::itut35::{ff_itut_t35_parse_buffer, FFITUTT35};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::log::{
    av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING,
};
use rustmpeg_util::opt::OptObject;

/// `AVERROR_PS_NOT_FOUND` (`FFERRTAG(0xF8,'?','P','S')`).
pub const AVERROR_PS_NOT_FOUND: i32 =
    rustmpeg_util::error::fferrtag(0xF8, b'?', b'P', b'S');

/// `MAX_LOG2_MAX_FRAME_NUM` (`h264_ps.h`: `12 + 4`).
pub const MAX_LOG2_MAX_FRAME_NUM: i32 = 12 + 4;
/// `MAX_SPS_COUNT` (`h264_ps.h`).
pub const MAX_SPS_COUNT: usize = 32;

// ---------------------------------------------------------------------------
// `sei.h` - SEI payload type namespace (shared H.264 / H.265 / H.266).
// ---------------------------------------------------------------------------

pub const SEI_TYPE_BUFFERING_PERIOD: i32 = 0;
pub const SEI_TYPE_PIC_TIMING: i32 = 1;
pub const SEI_TYPE_PAN_SCAN_RECT: i32 = 2;
pub const SEI_TYPE_FILLER_PAYLOAD: i32 = 3;
pub const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: i32 = 4;
pub const SEI_TYPE_USER_DATA_UNREGISTERED: i32 = 5;
pub const SEI_TYPE_RECOVERY_POINT: i32 = 6;
pub const SEI_TYPE_DEC_REF_PIC_MARKING_REPETITION: i32 = 7;
pub const SEI_TYPE_SPARE_PIC: i32 = 8;
pub const SEI_TYPE_SCENE_INFO: i32 = 9;
pub const SEI_TYPE_SUB_SEQ_INFO: i32 = 10;
pub const SEI_TYPE_SUB_SEQ_LAYER_CHARACTERISTICS: i32 = 11;
pub const SEI_TYPE_SUB_SEQ_CHARACTERISTICS: i32 = 12;
pub const SEI_TYPE_FULL_FRAME_FREEZE: i32 = 13;
pub const SEI_TYPE_FULL_FRAME_FREEZE_RELEASE: i32 = 14;
pub const SEI_TYPE_FULL_FRAME_SNAPSHOT: i32 = 15;
pub const SEI_TYPE_PROGRESSIVE_REFINEMENT_SEGMENT_START: i32 = 16;
pub const SEI_TYPE_PROGRESSIVE_REFINEMENT_SEGMENT_END: i32 = 17;
pub const SEI_TYPE_MOTION_CONSTRAINED_SLICE_GROUP_SET: i32 = 18;
pub const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: i32 = 19;
pub const SEI_TYPE_DEBLOCKING_FILTER_DISPLAY_PREFERENCE: i32 = 20;
pub const SEI_TYPE_STEREO_VIDEO_INFO: i32 = 21;
pub const SEI_TYPE_POST_FILTER_HINT: i32 = 22;
pub const SEI_TYPE_TONE_MAPPING_INFO: i32 = 23;
pub const SEI_TYPE_SCALABILITY_INFO: i32 = 24;
pub const SEI_TYPE_SUB_PIC_SCALABLE_LAYER: i32 = 25;
pub const SEI_TYPE_NON_REQUIRED_LAYER_REP: i32 = 26;
pub const SEI_TYPE_PRIORITY_LAYER_INFO: i32 = 27;
pub const SEI_TYPE_LAYERS_NOT_PRESENT_4: i32 = 28;
pub const SEI_TYPE_LAYER_DEPENDENCY_CHANGE: i32 = 29;
pub const SEI_TYPE_SCALABLE_NESTING_4: i32 = 30;
pub const SEI_TYPE_BASE_LAYER_TEMPORAL_HRD: i32 = 31;
pub const SEI_TYPE_QUALITY_LAYER_INTEGRITY_CHECK: i32 = 32;
pub const SEI_TYPE_REDUNDANT_PIC_PROPERTY: i32 = 33;
pub const SEI_TYPE_TL0_DEP_REP_INDEX: i32 = 34;
pub const SEI_TYPE_TL_SWITCHING_POINT: i32 = 35;
pub const SEI_TYPE_PARALLEL_DECODING_INFO: i32 = 36;
pub const SEI_TYPE_MVC_SCALABLE_NESTING: i32 = 37;
pub const SEI_TYPE_VIEW_SCALABILITY_INFO: i32 = 38;
pub const SEI_TYPE_MULTIVIEW_SCENE_INFO_4: i32 = 39;
pub const SEI_TYPE_MULTIVIEW_ACQUISITION_INFO_4: i32 = 40;
pub const SEI_TYPE_NON_REQUIRED_VIEW_COMPONENT: i32 = 41;
pub const SEI_TYPE_VIEW_DEPENDENCY_CHANGE: i32 = 42;
pub const SEI_TYPE_OPERATION_POINTS_NOT_PRESENT: i32 = 43;
pub const SEI_TYPE_BASE_VIEW_TEMPORAL_HRD: i32 = 44;
pub const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: i32 = 45;
pub const SEI_TYPE_MULTIVIEW_VIEW_POSITION_4: i32 = 46;
pub const SEI_TYPE_DISPLAY_ORIENTATION: i32 = 47;
pub const SEI_TYPE_MVCD_SCALABLE_NESTING: i32 = 48;
pub const SEI_TYPE_MVCD_VIEW_SCALABILITY_INFO: i32 = 49;
pub const SEI_TYPE_DEPTH_REPRESENTATION_INFO_4: i32 = 50;
pub const SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO_4: i32 = 51;
pub const SEI_TYPE_DEPTH_TIMING: i32 = 52;
pub const SEI_TYPE_DEPTH_SAMPLING_INFO: i32 = 53;
pub const SEI_TYPE_CONSTRAINED_DEPTH_PARAMETER_SET_IDENTIFIER: i32 = 54;
pub const SEI_TYPE_GREEN_METADATA: i32 = 56;
pub const SEI_TYPE_STRUCTURE_OF_PICTURES_INFO: i32 = 128;
pub const SEI_TYPE_ACTIVE_PARAMETER_SETS: i32 = 129;
pub const SEI_TYPE_PARAMETER_SETS_INCLUSION_INDICATION: i32 = SEI_TYPE_ACTIVE_PARAMETER_SETS;
pub const SEI_TYPE_DECODING_UNIT_INFO: i32 = 130;
pub const SEI_TYPE_TEMPORAL_SUB_LAYER_ZERO_IDX: i32 = 131;
pub const SEI_TYPE_DECODED_PICTURE_HASH: i32 = 132;
pub const SEI_TYPE_SCALABLE_NESTING_5: i32 = 133;
pub const SEI_TYPE_REGION_REFRESH_INFO: i32 = 134;
pub const SEI_TYPE_NO_DISPLAY: i32 = 135;
pub const SEI_TYPE_TIME_CODE: i32 = 136;
pub const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: i32 = 137;
pub const SEI_TYPE_SEGMENTED_RECT_FRAME_PACKING_ARRANGEMENT: i32 = 138;
pub const SEI_TYPE_TEMPORAL_MOTION_CONSTRAINED_TILE_SETS: i32 = 139;
pub const SEI_TYPE_CHROMA_RESAMPLING_FILTER_HINT: i32 = 140;
pub const SEI_TYPE_KNEE_FUNCTION_INFO: i32 = 141;
pub const SEI_TYPE_COLOUR_REMAPPING_INFO: i32 = 142;
pub const SEI_TYPE_DEINTERLACED_FIELD_IDENTIFICATION: i32 = 143;
pub const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: i32 = 144;
pub const SEI_TYPE_DEPENDENT_RAP_INDICATION: i32 = 145;
pub const SEI_TYPE_CODED_REGION_COMPLETION: i32 = 146;
pub const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: i32 = 147;
pub const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: i32 = 148;
pub const SEI_TYPE_CONTENT_COLOUR_VOLUME: i32 = 149;
pub const SEI_TYPE_EQUIRECTANGULAR_PROJECTION: i32 = 150;
pub const SEI_TYPE_CUBEMAP_PROJECTION: i32 = 151;
pub const SEI_TYPE_FISHEYE_VIDEO_INFO: i32 = 152;
pub const SEI_TYPE_SPHERE_ROTATION: i32 = 154;
pub const SEI_TYPE_REGIONWISE_PACKING: i32 = 155;
pub const SEI_TYPE_OMNI_VIEWPORT: i32 = 156;
pub const SEI_TYPE_REGIONAL_NESTING: i32 = 157;
pub const SEI_TYPE_MCTS_EXTRACTION_INFO_SETS: i32 = 158;
pub const SEI_TYPE_MCTS_EXTRACTION_INFO_NESTING: i32 = 159;
pub const SEI_TYPE_LAYERS_NOT_PRESENT_5: i32 = 160;
pub const SEI_TYPE_INTER_LAYER_CONSTRAINED_TILE_SETS: i32 = 161;
pub const SEI_TYPE_BSP_NESTING: i32 = 162;
pub const SEI_TYPE_BSP_INITIAL_ARRIVAL_TIME: i32 = 163;
pub const SEI_TYPE_SUB_BITSTREAM_PROPERTY: i32 = 164;
pub const SEI_TYPE_ALPHA_CHANNEL_INFO: i32 = 165;
pub const SEI_TYPE_OVERLAY_INFO: i32 = 166;
pub const SEI_TYPE_TEMPORAL_MV_PREDICTION_CONSTRAINTS: i32 = 167;
pub const SEI_TYPE_FRAME_FIELD_INFO: i32 = 168;
pub const SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO: i32 = 176;
pub const SEI_TYPE_DEPTH_REPRESENTATION_INFO_5: i32 = 177;
pub const SEI_TYPE_MULTIVIEW_SCENE_INFO_5: i32 = 178;
pub const SEI_TYPE_MULTIVIEW_ACQUISITION_INFO_5: i32 = 179;
pub const SEI_TYPE_MULTIVIEW_VIEW_POSITION_5: i32 = 180;
pub const SEI_TYPE_ALTERNATIVE_DEPTH_INFO: i32 = 181;
pub const SEI_TYPE_SEI_MANIFEST: i32 = 200;
pub const SEI_TYPE_SEI_PREFIX_INDICATION: i32 = 201;
pub const SEI_TYPE_ANNOTATED_REGIONS: i32 = 202;
pub const SEI_TYPE_SUBPIC_LEVEL_INFO: i32 = 203;
pub const SEI_TYPE_SAMPLE_ASPECT_RATIO_INFO: i32 = 204;

/// `SEIFpaType` (`sei.h`): frame packing arrangement types.
pub const SEI_FPA_H264_TYPE_CHECKERBOARD: i32 = 0;
pub const SEI_FPA_H264_TYPE_INTERLEAVE_COLUMN: i32 = 1;
pub const SEI_FPA_H264_TYPE_INTERLEAVE_ROW: i32 = 2;
pub const SEI_FPA_TYPE_SIDE_BY_SIDE: i32 = 3;
pub const SEI_FPA_TYPE_TOP_BOTTOM: i32 = 4;
pub const SEI_FPA_TYPE_INTERLEAVE_TEMPORAL: i32 = 5;
pub const SEI_FPA_H264_TYPE_2D: i32 = 6;

/// `H264_SEI_PicStructType` (`h264_sei.h`).
pub const H264_SEI_PIC_STRUCT_FRAME: i32 = 0;
pub const H264_SEI_PIC_STRUCT_TOP_FIELD: i32 = 1;
pub const H264_SEI_PIC_STRUCT_BOTTOM_FIELD: i32 = 2;
pub const H264_SEI_PIC_STRUCT_TOP_BOTTOM: i32 = 3;
pub const H264_SEI_PIC_STRUCT_BOTTOM_TOP: i32 = 4;
pub const H264_SEI_PIC_STRUCT_TOP_BOTTOM_TOP: i32 = 5;
pub const H264_SEI_PIC_STRUCT_BOTTOM_TOP_BOTTOM: i32 = 6;
pub const H264_SEI_PIC_STRUCT_FRAME_DOUBLING: i32 = 7;
pub const H264_SEI_PIC_STRUCT_FRAME_TRIPLING: i32 = 8;

/// `FF_H2645_SEI_MESSAGE_HANDLED` / `FF_H2645_SEI_MESSAGE_UNHANDLED`.
pub const FF_H2645_SEI_MESSAGE_HANDLED: i32 = 0;
pub const FF_H2645_SEI_MESSAGE_UNHANDLED: i32 = 1;

/// `sei_num_clock_ts_table[9]` (`h264_sei.c`).
pub const SEI_NUM_CLOCK_TS_TABLE: [u8; 9] = [1, 1, 1, 2, 2, 3, 3, 2, 3];

// ---------------------------------------------------------------------------
// `h264_sei.h` structures.
// ---------------------------------------------------------------------------

/// `H264SEITimeCode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264SEITimeCode {
    pub full: i32,
    pub frame: i32,
    pub seconds: i32,
    pub minutes: i32,
    pub hours: i32,
    pub dropframe: i32,
}

/// `H264SEIPictureTiming`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H264SEIPictureTiming {
    /// `uint8_t payload[40]` - maximum pic_timing size per the spec is 274
    /// bits.
    pub payload: [u8; 40],
    pub payload_size_bytes: i32,
    pub present: i32,
    pub pic_struct: i32,
    /// Bit set of clock types for fields/frames in the picture timing SEI.
    pub ct_type: i32,
    pub dpb_output_delay: i32,
    pub cpb_removal_delay: i32,
    /// Maximum three timecodes in a pic_timing SEI.
    pub timecode: [H264SEITimeCode; 3],
    pub timecode_cnt: i32,
}

impl Default for H264SEIPictureTiming {
    fn default() -> Self {
        Self {
            payload: [0; 40],
            payload_size_bytes: 0,
            present: 0,
            pic_struct: 0,
            ct_type: 0,
            dpb_output_delay: 0,
            cpb_removal_delay: 0,
            timecode: std::array::from_fn(|_| H264SEITimeCode::default()),
            timecode_cnt: 0,
        }
    }
}

/// `H264SEIRecoveryPoint`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264SEIRecoveryPoint {
    /// `-1` when no recovery point SEI was found.
    pub recovery_frame_cnt: i32,
}

/// `H264SEIBufferingPeriod`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264SEIBufferingPeriod {
    pub present: i32,
    pub initial_cpb_removal_delay: [i32; 32],
}

/// `H264SEIGreenMetaData`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264SEIGreenMetaData {
    pub green_metadata_type: u8,
    pub period_type: u8,
    pub num_seconds: u16,
    pub num_pictures: u16,
    pub percent_non_zero_macroblocks: u8,
    pub percent_intra_coded_macroblocks: u8,
    pub percent_six_tap_filtering: u8,
    pub percent_alpha_point_deblocking_instance: u8,
    pub xsd_metric_type: u8,
    pub xsd_metric_value: u16,
}

// ---------------------------------------------------------------------------
// `h2645_sei.h` structures (minimal local model, see module docs).
// ---------------------------------------------------------------------------

/// `H2645SEIFramePacking`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2645SEIFramePacking {
    pub present: i32,
    pub arrangement_id: i32,
    /// `-1` if never received (H.264 only).
    pub arrangement_cancel_flag: i32,
    pub arrangement_type: i32,
    pub arrangement_repetition_period: i32,
    pub content_interpretation_type: i32,
    pub quincunx_sampling_flag: i32,
    pub current_frame_is_frame0_flag: i32,
}

/// `H2645SEIDisplayOrientation`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2645SEIDisplayOrientation {
    pub present: i32,
    pub anticlockwise_rotation: i32,
    pub hflip: i32,
    pub vflip: i32,
}

/// `H2645SEIAlternativeTransfer`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2645SEIAlternativeTransfer {
    pub present: i32,
    pub preferred_transfer_characteristics: i32,
}

/// `H2645SEIAmbientViewingEnvironment`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2645SEIAmbientViewingEnvironment {
    pub present: i32,
    pub ambient_illuminance: u32,
    pub ambient_light_x: u16,
    pub ambient_light_y: u16,
}

/// `H2645SEIMasteringDisplay`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2645SEIMasteringDisplay {
    pub present: i32,
    pub display_primaries: [[u16; 2]; 3],
    pub white_point: [u16; 2],
    pub max_luminance: u32,
    pub min_luminance: u32,
}

/// `H2645SEIContentLight`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2645SEIContentLight {
    pub present: i32,
    pub max_content_light_level: u16,
    pub max_pic_average_light_level: u16,
}

/// `H2645SEIFilmGrainCharacteristics`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H2645SEIFilmGrainCharacteristics {
    pub present: i32,
    pub model_id: i32,
    pub separate_colour_description_present_flag: i32,
    pub bit_depth_luma: i32,
    pub bit_depth_chroma: i32,
    pub full_range: i32,
    pub color_primaries: i32,
    pub transfer_characteristics: i32,
    pub matrix_coeffs: i32,
    pub blending_mode_id: i32,
    pub log2_scale_factor: i32,
    pub comp_model_present_flag: [i32; 3],
    pub num_intensity_intervals: [u16; 3],
    pub num_model_values: [u8; 3],
    pub intensity_interval_lower_bound: [[u8; 256]; 3],
    pub intensity_interval_upper_bound: [[u8; 256]; 3],
    pub comp_model_value: [[[i16; 6]; 256]; 3],
    pub repetition_period: i32,
    pub persistence_flag: i32,
}

impl Default for H2645SEIFilmGrainCharacteristics {
    fn default() -> Self {
        Self {
            present: 0,
            model_id: 0,
            separate_colour_description_present_flag: 0,
            bit_depth_luma: 0,
            bit_depth_chroma: 0,
            full_range: 0,
            color_primaries: 0,
            transfer_characteristics: 0,
            matrix_coeffs: 0,
            blending_mode_id: 0,
            log2_scale_factor: 0,
            comp_model_present_flag: [0; 3],
            num_intensity_intervals: [0; 3],
            num_model_values: [0; 3],
            intensity_interval_lower_bound: [[0; 256]; 3],
            intensity_interval_upper_bound: [[0; 256]; 3],
            comp_model_value: [[[0; 6]; 256]; 3],
            repetition_period: 0,
            persistence_flag: 0,
        }
    }
}

/// `H2645SEIUnregistered` - the C `AVBufferRef **buf_ref` array is modelled
/// as owned byte vectors.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H2645SEIUnregistered {
    pub buf_ref: Vec<Vec<u8>>,
    pub nb_buf_ref: u32,
    pub x264_build: i32,
}

/// `FFITUTT35Meta` subset: the parsed T.35 header plus the raw payload.
/// The C side-data buffers (`a53_cc`, `afd`, `lcevc`, HDR, ...) are not
/// modelled (see module docs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H2645SEIItutT35 {
    pub country_code: i32,
    pub provider_code: i32,
    pub provider_oriented_code: u32,
    pub payload: Vec<u8>,
}

/// `H2645SEI`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H2645SEI {
    pub itut_t35: H2645SEIItutT35,
    pub unregistered: H2645SEIUnregistered,
    pub frame_packing: H2645SEIFramePacking,
    pub display_orientation: H2645SEIDisplayOrientation,
    pub alternative_transfer: H2645SEIAlternativeTransfer,
    pub ambient_viewing_environment: H2645SEIAmbientViewingEnvironment,
    pub mastering_display: H2645SEIMasteringDisplay,
    pub content_light: H2645SEIContentLight,
    pub film_grain_characteristics: Option<Box<H2645SEIFilmGrainCharacteristics>>,
}

// ---------------------------------------------------------------------------
// `h264_ps.h` subset.
// ---------------------------------------------------------------------------

/// The subset of `SPS` (`h264_ps.h`) read by `h264_sei.c`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    pub nal_hrd_parameters_present_flag: i32,
    pub vcl_hrd_parameters_present_flag: i32,
    pub cpb_removal_delay_length: i32,
    pub dpb_output_delay_length: i32,
    pub pic_struct_present_flag: i32,
    /// Default `24` from `ff_h264_decode_seq_parameter_set`.
    pub time_offset_length: i32,
    pub cpb_cnt: i32,
    pub initial_cpb_removal_delay_length: i32,
}

impl Default for Sps {
    fn default() -> Self {
        Self {
            nal_hrd_parameters_present_flag: 0,
            vcl_hrd_parameters_present_flag: 0,
            cpb_removal_delay_length: 0,
            dpb_output_delay_length: 0,
            pic_struct_present_flag: 0,
            time_offset_length: 24,
            cpb_cnt: 0,
            initial_cpb_removal_delay_length: 0,
        }
    }
}

/// `H264ParamSets` - only `sps_list` is consulted by `h264_sei.c`.
#[derive(Debug, Clone)]
pub struct H264ParamSets {
    pub sps_list: [Option<Rc<Sps>>; MAX_SPS_COUNT],
}

impl Default for H264ParamSets {
    fn default() -> Self {
        Self {
            sps_list: std::array::from_fn(|_| None),
        }
    }
}

/// `H264SEIContext`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H264SEIContext {
    pub common: H2645SEI,
    pub picture_timing: H264SEIPictureTiming,
    pub recovery_point: H264SEIRecoveryPoint,
    pub buffering_period: H264SEIBufferingPeriod,
    pub green_metadata: H264SEIGreenMetaData,
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// `init_get_bits8(s, buffer, byte_size)` - returns `AVERROR_INVALIDDATA`
/// when `byte_size > INT_MAX/8` or the `init_get_bits` overflow guard
/// trips.
fn init_get_bits8(buffer: &[u8]) -> Result<GetBitContext<'_>, i32> {
    if buffer.len() > (i32::MAX / 8) as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    let bit_size = buffer.len() as i64 * 8;
    // init_get_bits: bit_size >= INT_MAX - FFMAX(7, AV_INPUT_BUFFER_PADDING_SIZE*8)
    if bit_size >= i32::MAX as i64 - 7.max(64 * 8) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(GetBitContext::init_get_bits(buffer))
}

/// `bytestream2_peek_ne16` - native-endian 16-bit peek. Only used as a
/// zero test, so endianness is immaterial, but reproduced faithfully.
fn peek_ne16(g: &GetByteContext) -> u16 {
    if cfg!(target_endian = "little") {
        g.peek_le16() as u16
    } else {
        g.peek_be16() as u16
    }
}

/// `sscanf(user_data + 16, "x264 - core %d", &build)` - returns the parsed
/// integer, or `None` when the conversion fails (`e != 1`).
fn sscanf_x264_core(s: &[u8]) -> Option<i32> {
    const PREFIX: &[u8] = b"x264 - core ";
    if !s.starts_with(PREFIX) {
        return None;
    }
    let rest = &s[PREFIX.len()..];
    let mut i = 0;
    while i < rest.len() && rest[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < rest.len() && (rest[i] == b'+' || rest[i] == b'-') {
        neg = rest[i] == b'-';
        i += 1;
    }
    let start = i;
    while i < rest.len() && rest[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    let v: i32 = std::str::from_utf8(&rest[start..i]).ok()?.parse().ok()?;
    Some(if neg { -v } else { v })
}

// ---------------------------------------------------------------------------
// `h264_sei.c`
// ---------------------------------------------------------------------------

/// `ff_h264_sei_uninit`.
pub fn ff_h264_sei_uninit(h: &mut H264SEIContext) {
    h.recovery_point.recovery_frame_cnt = -1;

    h.picture_timing.dpb_output_delay = 0;
    h.picture_timing.cpb_removal_delay = -1;

    h.picture_timing.present = 0;
    h.buffering_period.present = 0;
    h.common.frame_packing.present = 0;
    h.common.display_orientation.present = 0;

    ff_h2645_sei_reset(&mut h.common);
}

/// `ff_h264_sei_process_picture_timing`.
pub fn ff_h264_sei_process_picture_timing(
    h: &mut H264SEIPictureTiming,
    sps: &Sps,
    logctx: Option<&OptObject>,
) -> i32 {
    // init_get_bits8(&gb, h->payload, h->payload_size_bytes); av_assert1(ret >= 0)
    // The payload is copied to a stack buffer because the C reads h->payload
    // while writing the sibling fields (safe Rust cannot hold both borrows).
    let n = h
        .payload_size_bytes
        .clamp(0, h.payload.len() as i32) as usize;
    let mut payload = [0u8; 40];
    payload[..n].copy_from_slice(&h.payload[..n]);
    let mut gb = match init_get_bits8(&payload[..n]) {
        Ok(gb) => gb,
        Err(ret) => return ret,
    };

    if sps.nal_hrd_parameters_present_flag != 0 || sps.vcl_hrd_parameters_present_flag != 0 {
        h.cpb_removal_delay = gb.get_bits_long(sps.cpb_removal_delay_length) as i32;
        h.dpb_output_delay = gb.get_bits_long(sps.dpb_output_delay_length) as i32;
    }
    if sps.pic_struct_present_flag != 0 {
        h.pic_struct = gb.get_bits(4) as i32;
        h.ct_type = 0;

        if h.pic_struct > H264_SEI_PIC_STRUCT_FRAME_TRIPLING {
            return AVERROR_INVALIDDATA;
        }

        let num_clock_ts = SEI_NUM_CLOCK_TS_TABLE[h.pic_struct as usize];
        h.timecode_cnt = 0;
        for _ in 0..num_clock_ts {
            if gb.get_bits(1) != 0 {
                // clock_timestamp_flag
                let idx = h.timecode_cnt as usize;
                h.timecode_cnt += 1;
                let tc = &mut h.timecode[idx];
                h.ct_type |= 1i32 << gb.get_bits(2);
                gb.skip_bits(1); // nuit_field_based_flag
                let counting_type = gb.get_bits(5);
                let full_timestamp_flag = gb.get_bits(1);
                gb.skip_bits(1); // discontinuity_flag
                let cnt_dropped_flag = gb.get_bits(1);
                if cnt_dropped_flag != 0 && counting_type > 1 && counting_type < 7 {
                    tc.dropframe = 1;
                }
                tc.frame = gb.get_bits(8) as i32; // n_frames
                if full_timestamp_flag != 0 {
                    tc.full = 1;
                    tc.seconds = gb.get_bits(6) as i32; // seconds_value 0..59
                    tc.minutes = gb.get_bits(6) as i32; // minutes_value 0..59
                    tc.hours = gb.get_bits(5) as i32; // hours_value 0..23
                } else {
                    tc.seconds = 0;
                    tc.minutes = 0;
                    tc.hours = 0;
                    tc.full = 0;
                    if gb.get_bits(1) != 0 {
                        // seconds_flag
                        tc.seconds = gb.get_bits(6) as i32;
                        if gb.get_bits(1) != 0 {
                            // minutes_flag
                            tc.minutes = gb.get_bits(6) as i32;
                            if gb.get_bits(1) != 0 {
                                // hours_flag
                                tc.hours = gb.get_bits(5) as i32;
                            }
                        }
                    }
                }

                if sps.time_offset_length > 0 {
                    gb.skip_bits(sps.time_offset_length); // time_offset
                }
            }
        }

        av_log(
            logctx,
            AV_LOG_DEBUG,
            &format!("ct_type:{:X} pic_struct:{}\n", h.ct_type, h.pic_struct),
        );
    }

    0
}

/// `decode_picture_timing` (static).
fn decode_picture_timing(
    h: &mut H264SEIPictureTiming,
    gb: &mut GetByteContext,
    logctx: Option<&OptObject>,
) -> i32 {
    let size = gb.bytes_left();

    if size > h.payload.len() as i32 {
        av_log(logctx, AV_LOG_ERROR, "Picture timing SEI payload too large\n");
        return AVERROR_INVALIDDATA;
    }
    let n = size as usize;
    gb.get_bufferu(&mut h.payload[..n]);

    h.payload_size_bytes = size;

    h.present = 1;
    0
}

/// `decode_recovery_point` (static).
fn decode_recovery_point(
    h: &mut H264SEIRecoveryPoint,
    gb: &mut GetBitContext,
    logctx: Option<&OptObject>,
) -> i32 {
    let recovery_frame_cnt = get_ue_golomb_long(gb);

    if recovery_frame_cnt >= (1u32 << MAX_LOG2_MAX_FRAME_NUM) {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("recovery_frame_cnt {recovery_frame_cnt} is out of range\n"),
        );
        return AVERROR_INVALIDDATA;
    }

    h.recovery_frame_cnt = recovery_frame_cnt as i32;
    // 1b exact_match_flag, 1b broken_link_flag, 2b changing_slice_group_idc
    gb.skip_bits(4);

    0
}

/// `decode_buffering_period` (static).
fn decode_buffering_period(
    h: &mut H264SEIBufferingPeriod,
    gb: &mut GetBitContext,
    ps: &H264ParamSets,
    logctx: Option<&OptObject>,
) -> i32 {
    let sps_id = get_ue_golomb_31(gb);
    if sps_id > 31 || ps.sps_list[sps_id as usize].is_none() {
        av_log(
            logctx,
            AV_LOG_ERROR,
            &format!("non-existing SPS {sps_id} referenced in buffering period\n"),
        );
        return if sps_id > 31 {
            AVERROR_INVALIDDATA
        } else {
            AVERROR_PS_NOT_FOUND
        };
    }
    let sps = ps.sps_list[sps_id as usize].as_ref().unwrap();

    // NOTE: This is really so duplicated in the standard... See H.264, D.1.1
    // The SPS parser guarantees cpb_cnt <= 32; clamp so a hand-built Sps
    // cannot index initial_cpb_removal_delay out of bounds (C: UB).
    let count = sps.cpb_cnt.clamp(0, 32);
    if sps.nal_hrd_parameters_present_flag != 0 {
        for sched_sel_idx in 0..count {
            h.initial_cpb_removal_delay[sched_sel_idx as usize] =
                gb.get_bits_long(sps.initial_cpb_removal_delay_length) as i32;
            // initial_cpb_removal_delay_offset
            gb.skip_bits(sps.initial_cpb_removal_delay_length);
        }
    }
    if sps.vcl_hrd_parameters_present_flag != 0 {
        for sched_sel_idx in 0..count {
            h.initial_cpb_removal_delay[sched_sel_idx as usize] =
                gb.get_bits_long(sps.initial_cpb_removal_delay_length) as i32;
            // initial_cpb_removal_delay_offset
            gb.skip_bits(sps.initial_cpb_removal_delay_length);
        }
    }

    h.present = 1;
    0
}

/// `decode_green_metadata` (static).
fn decode_green_metadata(h: &mut H264SEIGreenMetaData, gb: &mut GetByteContext) -> i32 {
    h.green_metadata_type = gb.get_byte() as u8;

    if h.green_metadata_type == 0 {
        h.period_type = gb.get_byte() as u8;

        if h.period_type == 2 {
            h.num_seconds = gb.get_be16() as u16;
        } else if h.period_type == 3 {
            h.num_pictures = gb.get_be16() as u16;
        }

        h.percent_non_zero_macroblocks = gb.get_byte() as u8;
        h.percent_intra_coded_macroblocks = gb.get_byte() as u8;
        h.percent_six_tap_filtering = gb.get_byte() as u8;
        h.percent_alpha_point_deblocking_instance = gb.get_byte() as u8;
    } else if h.green_metadata_type == 1 {
        h.xsd_metric_type = gb.get_byte() as u8;
        h.xsd_metric_value = gb.get_be16() as u16;
    }

    0
}

/// `ff_h264_sei_decode`.
pub fn ff_h264_sei_decode(
    h: &mut H264SEIContext,
    gb: &mut GetBitContext,
    ps: &H264ParamSets,
    logctx: Option<&OptObject>,
) -> i32 {
    debug_assert_eq!(gb.get_bits_count() % 8, 0);

    // bytestream2_init(&gbyte, gb->buffer + get_bits_count(gb) / 8,
    //                  get_bits_left(gb) / 8)
    let buf: &[u8] = gb.buffer();
    let byte_pos = gb.get_bits_count() / 8;
    let nbytes = gb.bits_left() / 8; // C truncates toward zero
    let start = byte_pos.clamp(0, buf.len() as i32) as usize;
    let end = (start as i64 + nbytes as i64).clamp(start as i64, buf.len() as i64) as usize;
    let mut gbyte = GetByteContext::init(&buf[start..end]);

    let mut master_ret: i32 = 0;

    while gbyte.bytes_left() > 2 && peek_ne16(&gbyte) != 0 {
        let mut type_: i32 = 0;
        let mut size: u32 = 0;

        loop {
            if gbyte.bytes_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }
            type_ = type_.wrapping_add(gbyte.peek_byteu() as i32);
            if gbyte.get_byteu() != 255 {
                break;
            }
        }

        loop {
            if gbyte.bytes_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }
            size = size.wrapping_add(gbyte.peek_byteu());
            if gbyte.get_byteu() != 255 {
                break;
            }
        }

        if size > gbyte.bytes_left() as u32 {
            av_log(
                logctx,
                AV_LOG_ERROR,
                &format!(
                    "SEI type {type_} size {size} truncated at {}\n",
                    gbyte.bytes_left()
                ),
            );
            return AVERROR_INVALIDDATA;
        }

        let payload_start = gbyte.pos();
        let payload_len = size as usize;
        let payload = &gbyte.buffer_start()[payload_start..payload_start + payload_len];
        let mut gbyte_payload = GetByteContext::init(payload);
        let mut gb_payload = match init_get_bits8(payload) {
            Ok(gb) => gb,
            Err(ret) => return ret,
        };

        let ret: i32 = match type_ {
            SEI_TYPE_PIC_TIMING => {
                decode_picture_timing(&mut h.picture_timing, &mut gbyte_payload, logctx)
            }
            SEI_TYPE_RECOVERY_POINT => {
                decode_recovery_point(&mut h.recovery_point, &mut gb_payload, logctx)
            }
            SEI_TYPE_BUFFERING_PERIOD => decode_buffering_period(
                &mut h.buffering_period,
                &mut gb_payload,
                ps,
                logctx,
            ),
            SEI_TYPE_GREEN_METADATA => {
                decode_green_metadata(&mut h.green_metadata, &mut gbyte_payload)
            }
            _ => {
                let r = ff_h2645_sei_message_decode(
                    &mut h.common,
                    type_,
                    AV_CODEC_ID_H264,
                    &mut gb_payload,
                    &mut gbyte_payload,
                    logctx,
                );
                if r == FF_H2645_SEI_MESSAGE_UNHANDLED {
                    av_log(logctx, AV_LOG_DEBUG, &format!("unknown SEI type {type_}\n"));
                }
                r
            }
        };

        if ret < 0 && ret != AVERROR_PS_NOT_FOUND {
            return ret;
        }
        if ret < 0 {
            master_ret = ret;
        }

        if gb_payload.bits_left() < 0 {
            av_log(
                logctx,
                AV_LOG_WARNING,
                &format!(
                    "SEI type {type_} overread by {} bits\n",
                    gb_payload.bits_left().wrapping_neg()
                ),
            );
        }

        gbyte.skipu(size);
    }

    master_ret
}

/// `ff_h264_sei_stereo_mode`.
pub fn ff_h264_sei_stereo_mode(h: &H2645SEIFramePacking) -> Option<&'static str> {
    if h.arrangement_cancel_flag == 0 {
        match h.arrangement_type {
            SEI_FPA_H264_TYPE_CHECKERBOARD => Some(if h.content_interpretation_type == 2 {
                "checkerboard_rl"
            } else {
                "checkerboard_lr"
            }),
            SEI_FPA_H264_TYPE_INTERLEAVE_COLUMN => Some(if h.content_interpretation_type == 2 {
                "col_interleaved_rl"
            } else {
                "col_interleaved_lr"
            }),
            SEI_FPA_H264_TYPE_INTERLEAVE_ROW => Some(if h.content_interpretation_type == 2 {
                "row_interleaved_rl"
            } else {
                "row_interleaved_lr"
            }),
            SEI_FPA_TYPE_SIDE_BY_SIDE => Some(if h.content_interpretation_type == 2 {
                "right_left"
            } else {
                "left_right"
            }),
            SEI_FPA_TYPE_TOP_BOTTOM => Some(if h.content_interpretation_type == 2 {
                "bottom_top"
            } else {
                "top_bottom"
            }),
            SEI_FPA_TYPE_INTERLEAVE_TEMPORAL => Some(if h.content_interpretation_type == 2 {
                "block_rl"
            } else {
                "block_lr"
            }),
            SEI_FPA_H264_TYPE_2D => Some("mono"),
            _ => Some("mono"),
        }
    } else if h.arrangement_cancel_flag == 1 {
        Some("mono")
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// `h2645_sei.c` - the pieces h264_sei.c depends on (see module docs).
// ---------------------------------------------------------------------------

/// `ff_h2645_sei_reset`.
pub fn ff_h2645_sei_reset(s: &mut H2645SEI) {
    s.unregistered.buf_ref.clear();
    s.unregistered.nb_buf_ref = 0;
    s.itut_t35 = H2645SEIItutT35::default();
    s.ambient_viewing_environment.present = 0;
    s.mastering_display.present = 0;
    s.content_light.present = 0;

    s.film_grain_characteristics = None;
}

/// `ff_h2645_sei_message_decode`.
pub fn ff_h2645_sei_message_decode(
    h: &mut H2645SEI,
    type_: i32,
    codec_id: i32,
    gb: &mut GetBitContext,
    gbyte: &mut GetByteContext,
    logctx: Option<&OptObject>,
) -> i32 {
    match type_ {
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => {
            decode_registered_user_data(h, gbyte, codec_id, logctx)
        }
        SEI_TYPE_USER_DATA_UNREGISTERED => {
            decode_unregistered_user_data(&mut h.unregistered, gbyte, codec_id)
        }
        SEI_TYPE_DISPLAY_ORIENTATION => decode_display_orientation(&mut h.display_orientation, gb),
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => {
            h.film_grain_characteristics =
                Some(Box::new(H2645SEIFilmGrainCharacteristics::default()));
            decode_film_grain_characteristics(
                h.film_grain_characteristics.as_mut().unwrap(),
                codec_id,
                gb,
            )
        }
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => {
            decode_frame_packing_arrangement(&mut h.frame_packing, gb, codec_id)
        }
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => {
            decode_alternative_transfer(&mut h.alternative_transfer, gbyte)
        }
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => decode_ambient_viewing_environment(
            &mut h.ambient_viewing_environment,
            gbyte,
        ),
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => {
            decode_nal_sei_mastering_display_info(&mut h.mastering_display, gbyte)
        }
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => {
            decode_nal_sei_content_light_info(&mut h.content_light, gbyte)
        }
        _ => FF_H2645_SEI_MESSAGE_UNHANDLED,
    }
}

/// `decode_registered_user_data` (static).
fn decode_registered_user_data(
    h: &mut H2645SEI,
    gb: &mut GetByteContext,
    _codec_id: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    let mut itut_t35 = FFITUTT35::default();
    let remaining = &gb.buffer_start()[gb.pos()..];
    let ret = ff_itut_t35_parse_buffer(&mut itut_t35, remaining, gb.bytes_left() as usize, 0);
    if ret == 0 {
        av_log(
            logctx,
            AV_LOG_VERBOSE,
            &format!(
                "Unsupported User Data Registered ITU-T T35 SEI message (country_code = {}, provider_code = {})\n",
                itut_t35.country_code, itut_t35.provider_code
            ),
        );
    }
    if ret <= 0 {
        return ret;
    }
    // ff_itut_t35_parse_payload_to_struct is not ported (see module docs):
    // retain the parsed header and raw payload instead of frame side data.
    h.itut_t35.country_code = itut_t35.country_code;
    h.itut_t35.provider_code = itut_t35.provider_code;
    h.itut_t35.provider_oriented_code = itut_t35.provider_oriented_code;
    h.itut_t35.payload = itut_t35.payload.to_vec();
    0
}

/// `decode_unregistered_user_data` (static).
fn decode_unregistered_user_data(
    h: &mut H2645SEIUnregistered,
    gb: &mut GetByteContext,
    codec_id: i32,
) -> i32 {
    let size = gb.bytes_left();

    if size < 16 || size >= i32::MAX - 1 {
        return AVERROR_INVALIDDATA;
    }

    let n = size as usize;
    let mut user_data = vec![0u8; n + 1];
    gb.get_bufferu(&mut user_data[..n]);
    user_data[n] = 0;
    // C allocates size+1 bytes for the NUL terminator but records
    // buf_ref->size = size; store the logical payload only.
    h.buf_ref.push(user_data[..n].to_vec());
    h.nb_buf_ref = h.buf_ref.len() as u32;

    if codec_id == AV_CODEC_ID_H264 {
        let s = &user_data[16..n];
        if let Some(build) = sscanf_x264_core(s) {
            if build > 0 {
                h.x264_build = build;
            }
            if build == 1 && s.get(..16) == Some(&b"x264 - core 0000"[..]) {
                h.x264_build = 67;
            }
        }
    }

    0
}

/// `decode_display_orientation` (static).
fn decode_display_orientation(
    h: &mut H2645SEIDisplayOrientation,
    gb: &mut GetBitContext,
) -> i32 {
    h.present = if gb.get_bits1() != 0 { 0 } else { 1 }; // display_orientation_cancel_flag

    if h.present != 0 {
        h.hflip = gb.get_bits1() as i32; // hor_flip
        h.vflip = gb.get_bits1() as i32; // ver_flip

        h.anticlockwise_rotation = gb.get_bits(16) as i32;
        // This is followed by display_orientation_repetition_period
        // and display_orientation_extension_flag for H.264.
    }

    0
}

/// `decode_frame_packing_arrangement` (static).
fn decode_frame_packing_arrangement(
    h: &mut H2645SEIFramePacking,
    gb: &mut GetBitContext,
    codec_id: i32,
) -> i32 {
    h.arrangement_id = get_ue_golomb_long(gb) as i32;
    h.arrangement_cancel_flag = gb.get_bits1() as i32;
    h.present = if h.arrangement_cancel_flag != 0 { 0 } else { 1 };

    if h.present != 0 {
        h.arrangement_type = gb.get_bits(7) as i32;
        h.quincunx_sampling_flag = gb.get_bits1() as i32;
        h.content_interpretation_type = gb.get_bits(6) as i32;

        // spatial_flipping_flag, frame0_flipped_flag, field_views_flag
        gb.skip_bits(3);
        h.current_frame_is_frame0_flag = gb.get_bits1() as i32;
        // frame0_self_contained_flag, frame1_self_contained_flag
        gb.skip_bits(2);

        if h.quincunx_sampling_flag == 0 && h.arrangement_type != 5 {
            gb.skip_bits(16); // frame[01]_grid_position_[xy]
        }
        gb.skip_bits(8); // frame_packing_arrangement_reserved_byte
        if codec_id == AV_CODEC_ID_H264 {
            h.arrangement_repetition_period = get_ue_golomb_long(gb) as i32;
        } else {
            gb.skip_bits1(); // frame_packing_arrangement_persistence_flag
        }
    }
    // H.264: frame_packing_arrangement_extension_flag
    gb.skip_bits1();

    0
}

/// `decode_alternative_transfer` (static).
fn decode_alternative_transfer(
    s: &mut H2645SEIAlternativeTransfer,
    gb: &mut GetByteContext,
) -> i32 {
    if gb.bytes_left() < 1 {
        return AVERROR_INVALIDDATA;
    }

    s.present = 1;
    s.preferred_transfer_characteristics = gb.get_byteu() as i32;

    0
}

/// `decode_ambient_viewing_environment` (static).
fn decode_ambient_viewing_environment(
    s: &mut H2645SEIAmbientViewingEnvironment,
    gb: &mut GetByteContext,
) -> i32 {
    const MAX_AMBIENT_LIGHT_VALUE: u16 = 50000;

    if gb.bytes_left() < 8 {
        return AVERROR_INVALIDDATA;
    }

    s.ambient_illuminance = gb.get_be32u();
    if s.ambient_illuminance == 0 {
        return AVERROR_INVALIDDATA;
    }

    s.ambient_light_x = gb.get_be16u() as u16;
    if s.ambient_light_x > MAX_AMBIENT_LIGHT_VALUE {
        return AVERROR_INVALIDDATA;
    }

    s.ambient_light_y = gb.get_be16u() as u16;
    if s.ambient_light_y > MAX_AMBIENT_LIGHT_VALUE {
        return AVERROR_INVALIDDATA;
    }

    s.present = 1;

    0
}

/// `decode_film_grain_characteristics` (static).
fn decode_film_grain_characteristics(
    h: &mut H2645SEIFilmGrainCharacteristics,
    codec_id: i32,
    gb: &mut GetBitContext,
) -> i32 {
    h.present = if gb.get_bits1() != 0 { 0 } else { 1 }; // film_grain_characteristics_cancel_flag

    if h.present != 0 {
        *h = H2645SEIFilmGrainCharacteristics::default();
        h.model_id = gb.get_bits(2) as i32;
        h.separate_colour_description_present_flag = gb.get_bits1() as i32;
        if h.separate_colour_description_present_flag != 0 {
            h.bit_depth_luma = gb.get_bits(3) as i32 + 8;
            h.bit_depth_chroma = gb.get_bits(3) as i32 + 8;
            h.full_range = gb.get_bits1() as i32;
            h.color_primaries = gb.get_bits(8) as i32;
            h.transfer_characteristics = gb.get_bits(8) as i32;
            h.matrix_coeffs = gb.get_bits(8) as i32;
        }
        h.blending_mode_id = gb.get_bits(2) as i32;
        h.log2_scale_factor = gb.get_bits(4) as i32;
        for c in 0..3 {
            h.comp_model_present_flag[c] = gb.get_bits1() as i32;
        }
        for c in 0..3 {
            if h.comp_model_present_flag[c] != 0 {
                h.num_intensity_intervals[c] = gb.get_bits(8) as u16 + 1;
                h.num_model_values[c] = gb.get_bits(3) as u8 + 1;
                if h.num_model_values[c] > 6 {
                    return AVERROR_INVALIDDATA;
                }
                for i in 0..h.num_intensity_intervals[c] as usize {
                    h.intensity_interval_lower_bound[c][i] = gb.get_bits(8) as u8;
                    h.intensity_interval_upper_bound[c][i] = gb.get_bits(8) as u8;
                    for j in 0..h.num_model_values[c] as usize {
                        h.comp_model_value[c][i][j] =
                            rustmpeg_bitstream::get_se_golomb_long(gb) as i16;
                    }
                }
            }
        }
        if codec_id != AV_CODEC_ID_H264 {
            h.persistence_flag = gb.get_bits1() as i32;
        } else {
            h.repetition_period = get_ue_golomb_long(gb) as i32;
        }

        h.present = 1;
    }

    0
}

/// `decode_nal_sei_mastering_display_info` (static).
fn decode_nal_sei_mastering_display_info(
    s: &mut H2645SEIMasteringDisplay,
    gb: &mut GetByteContext,
) -> i32 {
    if gb.bytes_left() < 24 {
        return AVERROR_INVALIDDATA;
    }

    // Mastering primaries
    for i in 0..3 {
        s.display_primaries[i][0] = gb.get_be16u() as u16;
        s.display_primaries[i][1] = gb.get_be16u() as u16;
    }
    // White point (x, y)
    s.white_point[0] = gb.get_be16u() as u16;
    s.white_point[1] = gb.get_be16u() as u16;

    // Max and min luminance of mastering display
    s.max_luminance = gb.get_be32u();
    s.min_luminance = gb.get_be32u();

    // As this SEI message comes before the first frame that references it,
    // initialize the flag to 2 and decrement on IRAP access unit so it
    // persists for the coded video sequence (e.g., between two IRAPs).
    s.present = 2;

    0
}

/// `decode_nal_sei_content_light_info` (static).
fn decode_nal_sei_content_light_info(
    s: &mut H2645SEIContentLight,
    gb: &mut GetByteContext,
) -> i32 {
    if gb.bytes_left() < 4 {
        return AVERROR_INVALIDDATA;
    }

    // Max and average light levels
    s.max_content_light_level = gb.get_be16u() as u16;
    s.max_pic_average_light_level = gb.get_be16u() as u16;
    // As this SEI message comes before the first frame that references it,
    // initialize the flag to 2 and decrement on IRAP access unit so it
    // persists for the coded video sequence (e.g., between two IRAPs).
    s.present = 2;

    0
}

// ---------------------------------------------------------------------------
// Unit tests (sanity; the differential oracle lives in
// tests/oracle_video_h264_sei.rs).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sei_rbsp(bytes: &[u8]) -> GetBitContext<'_> {
        GetBitContext::init_get_bits(bytes)
    }

    #[test]
    fn stereo_mode_all_arrangements() {
        for arrangement_type in 0..=6 {
            for cit in 0..=2 {
                let fp = H2645SEIFramePacking {
                    arrangement_cancel_flag: 0,
                    arrangement_type,
                    content_interpretation_type: cit,
                    ..Default::default()
                };
                let got = ff_h264_sei_stereo_mode(&fp);
                let want = match (arrangement_type, cit) {
                    (0, 2) => "checkerboard_rl",
                    (0, _) => "checkerboard_lr",
                    (1, 2) => "col_interleaved_rl",
                    (1, _) => "col_interleaved_lr",
                    (2, 2) => "row_interleaved_rl",
                    (2, _) => "row_interleaved_lr",
                    (3, 2) => "right_left",
                    (3, _) => "left_right",
                    (4, 2) => "bottom_top",
                    (4, _) => "top_bottom",
                    (5, 2) => "block_rl",
                    (5, _) => "block_lr",
                    _ => "mono",
                };
                assert_eq!(got, Some(want), "arrangement {arrangement_type} cit {cit}");
            }
        }
        let cancel = H2645SEIFramePacking {
            arrangement_cancel_flag: 1,
            ..Default::default()
        };
        assert_eq!(ff_h264_sei_stereo_mode(&cancel), Some("mono"));
        let never = H2645SEIFramePacking {
            arrangement_cancel_flag: 2,
            ..Default::default()
        };
        assert_eq!(ff_h264_sei_stereo_mode(&never), None);
    }

    #[test]
    fn recovery_point_decode() {
        // ue(5) = 00110, exact=1, broken=0, changing=0b10 -> 00110101 0...
        let mut ctx = H264SEIContext::default();
        let ps = H264ParamSets::default();
        // SEI NAL RBSP: type 6, size 2, payload 0x35 0x00.
        let rbsp = [6u8, 2, 0x35, 0x00];
        let mut gb = sei_rbsp(&rbsp);
        let ret = ff_h264_sei_decode(&mut ctx, &mut gb, &ps, None);
        assert_eq!(ret, 0);
        assert_eq!(ctx.recovery_point.recovery_frame_cnt, 5);
    }

    #[test]
    fn pic_timing_full_timecode() {
        let mut ctx = H264SEIContext::default();
        let ps = H264ParamSets::default();
        let sps = Sps {
            pic_struct_present_flag: 1,
            time_offset_length: 0,
            ..Default::default()
        };
        // pic_struct=0 (frame), 1 clock ts: full timestamp 01:02:03
        // bits: pic_struct 0000, clock_flag 1, ct_type 00, nuit 0,
        // counting_type 00000, full_ts 1, discontinuity 0, cnt_dropped 0,
        // n_frames 00000001, seconds 000001, minutes 000010, hours 00011
        // -> 00001000 00000100 00000001 00000100 00100001 1 (0x08 04 01 04 21 80)
        let payload: [u8; 8] = [0x08, 0x04, 0x01, 0x04, 0x21, 0x80, 0, 0];
        let mut pt = H264SEIPictureTiming::default();
        pt.payload[..8].copy_from_slice(&payload);
        pt.payload_size_bytes = 6;
        let ret = ff_h264_sei_process_picture_timing(&mut pt, &sps, None);
        assert_eq!(ret, 0);
        assert_eq!(pt.pic_struct, 0);
        assert_eq!(pt.timecode_cnt, 1);
        assert_eq!(pt.timecode[0].full, 1);
        assert_eq!(pt.timecode[0].frame, 1);
        assert_eq!(pt.timecode[0].seconds, 1);
        assert_eq!(pt.timecode[0].minutes, 2);
        assert_eq!(pt.timecode[0].hours, 3);
    }

    #[test]
    fn uninit_resets_state() {
        let mut ctx = H264SEIContext::default();
        ctx.recovery_point.recovery_frame_cnt = 7;
        ctx.picture_timing.present = 1;
        ctx.picture_timing.cpb_removal_delay = 9;
        ctx.picture_timing.dpb_output_delay = 9;
        ctx.buffering_period.present = 1;
        ctx.common.frame_packing.present = 1;
        ctx.common.display_orientation.present = 1;
        ctx.common.mastering_display.present = 2;
        ff_h264_sei_uninit(&mut ctx);
        assert_eq!(ctx.recovery_point.recovery_frame_cnt, -1);
        assert_eq!(ctx.picture_timing.present, 0);
        assert_eq!(ctx.picture_timing.cpb_removal_delay, -1);
        assert_eq!(ctx.picture_timing.dpb_output_delay, 0);
        assert_eq!(ctx.buffering_period.present, 0);
        assert_eq!(ctx.common.frame_packing.present, 0);
        assert_eq!(ctx.common.display_orientation.present, 0);
        // ff_h2645_sei_reset clears mastering/content-light/ambient present.
        assert_eq!(ctx.common.mastering_display.present, 0);
    }
}
