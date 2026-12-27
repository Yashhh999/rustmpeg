//! Common H.264 and HEVC Supplementary Enhancement Information messages.
//!
//! Literal port of `libavcodec/h2645_sei.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! Every function of the C file is ported:
//!
//! * [`decode_registered_user_data`] (private) + the local
//!   [`ff_itut_t35_parse_payload_to_struct`] it calls (the sibling
//!   `rustmpeg-codec-core::itut35` port deliberately leaves this function out).
//! * [`decode_unregistered_user_data`] (private), including the x264 build
//!   number sniffing (`sscanf(user_data + 16, "x264 - core %d", ...)`).
//! * [`decode_display_orientation`], [`decode_frame_packing_arrangement`],
//!   [`decode_alternative_transfer`], [`decode_ambient_viewing_environment`],
//!   [`decode_film_grain_characteristics`],
//!   [`decode_nal_sei_mastering_display_info`],
//!   [`decode_nal_sei_content_light_info`] (all private).
//! * [`ff_h2645_sei_message_decode`], [`ff_h2645_sei_ctx_replace`],
//!   [`ff_h2645_sei_to_frame`], [`ff_h2645_sei_to_context`],
//!   [`ff_h2645_sei_reset`].
//! * The private side-data plumbing [`h2645_sei_to_side_data`],
//!   [`is_frame_packing_type_valid`] and the local
//!   [`ff_frame_new_side_data_from_buf_ext`] /
//!   [`ff_decode_mastering_display_new_ext`] /
//!   [`ff_decode_content_light_new_ext`] helpers from `decode.c`.
//!
//! # Rust model
//!
//! * The C `enum SEIType` / `enum SEIFpaType` / `enum AVCodecID` are `i32`
//!   constants (the crate convention for C enums).
//! * `IS_H264` / `IS_HEVC` / `IS_VVC` are compiled with all three SEI
//!   components enabled (`CONFIG_H264_SEI = CONFIG_HEVC_SEI = CONFIG_VVC_SEI =
//!   1`), so they reduce to `codec_id == AV_CODEC_ID_*`.
//! * `H2645SEIUnregistered.buf_ref` is a `Vec<Option<AVBufferRef>>` whose
//!   length is kept equal to `nb_buf_ref` (C: a dynamically allocated array of
//!   `AVBufferRef *` plus a count; the array is only freed by
//!   [`ff_h2645_sei_reset`]).
//! * `H2645SEI.film_grain_characteristics` is an
//!   `Option<AVRefStruct<H2645SEIFilmGrainCharacteristics>>` (C:
//!   `av_refstruct_allocz`).
//! * `void *logctx` is modelled as `Option<&OptObject>` (the crate's av_log
//!   context type); `av_log(avctx, ...)` passes `Some(&avctx.opts)`.
//! * `GetBitContext` / `GetByteContext` are the `rustmpeg-bitstream` checked
//!   readers; overreads yield zero bits / clamp to the end exactly like the C
//!   checked readers, so no input can panic.
//!
//! # Documented limits
//!
//! * **AOM AFGS1 film grain** (`ITU_T_T35_PROVIDER_CODE_AOM`): the C calls
//!   `ff_aom_parse_film_grain_sets()` (from `libavcodec/aom_film_grain.c`) and
//!   `ff_aom_attach_film_grain_sets()`. Those live in
//!   `rustmpeg-codecs-image::aom_film_grain`, which is *not* a dependency of
//!   this crate, so they are not ported here. The branch calls
//!   `ff_aom_uninit_film_grain_params()` (ported locally) and returns 0
//!   without populating any set; the attach call in [`ff_h2645_sei_to_frame`]
//!   is a no-op returning 0. A valid AFGS1 payload therefore produces no film
//!   grain side data (whereas upstream would attach up to 8 sets).
//! * **HDR Vivid** (`ITU_T_T35_PROVIDER_CODE_HDR_VIVID`): the C calls
//!   `ff_parse_itu_t_t35_to_dynamic_hdr_vivid()` (`libavcodec/dynamic_hdr_vivid.c`).
//!   The parser exists in this crate (`crate::dynamic_hdr_vivid`) but operates
//!   on a *different* `AVDynamicHDRVivid` Rust type than
//!   `rustmpeg-util::hdr_dynamic_vivid_metadata` (the two are layout-identical
//!   but not interchangeable without `unsafe`, which this crate forbids). The
//!   branch is therefore a documented no-op returning 0 (payload ignored).
//! * **Dolby Vision**: `FFITUTT35Aux.dovi` is never set (the C caller passes
//!   `{ NULL }`), so the Dolby branch always returns 0 exactly as upstream
//!   does for a NULL aux.
//! * **Frame side-data buffer ownership**: the SEI structs hold
//!   `rustmpeg_util::buffer::AVBufferRef` (the full `AVBufferRef` port), while
//!   frame side data uses `rustmpeg_util::frame::AVBuffer` (`Arc<Vec<u8>>`).
//!   Attaching a buffer to a frame copies the bytes (C transfers the
//!   reference zero-copy). The trailing NUL that C allocates for
//!   `decode_unregistered_user_data` (`av_buffer_alloc(size + 1)` then
//!   `buf_ref->size = size`) is modelled by a separate NUL-terminated copy
//!   used only for the x264 `sscanf`; the stored buffer is exactly `size`
//!   bytes, matching the C-visible payload.
//! * **`ff_h2645_sei_to_context`**: the C reads/writes
//!   `avctx->decoded_side_data` / `avctx->nb_decoded_side_data`, which the
//!   local `AVCodecContext` does not model. The decoded side-data array is
//!   passed explicitly as `&mut Vec<AVFrameSideData>`.
//! * **`side_data_pref`** (`decode.c`): the local `AVCodecContext` models no
//!   side-data preference mask (`nb_side_data_prefer_packet == 0`), so the
//!   "prefer packet side data" skip path is unreachable; an existing entry of
//!   the same type is removed and a fresh one added, exactly as the empty
//!   mask behaves upstream.
//! * **`ff_h2645_sei_to_frame` film-grain `present` update**: the C mutates
//!   `fgc->present` in place through the shared refstruct. Safe Rust cannot
//!   mutate shared `AVRefStruct` data, so when the refstruct is shared the
//!   update is copy-on-write (a private clone is modified and re-installed);
//!   with the unique refstruct that the decoder normally holds this is an
//!   in-place update, bit-identical to C.
//! * `av_reallocp_array` failure semantics (C frees the old array and NULLs
//!   the pointer) are modelled by clearing the `Vec` and returning
//!   `AVERROR(ENOMEM)`.
//!
//! # Traps
//!
//! * `decode_film_grain_characteristics` reads the cancel flag *before*
//!   `memset(h, 0, sizeof(*h))`; the memset clears the just-set `present`,
//!   which is re-set to 1 at the end. The port reproduces this ordering.
//! * `num_intensity_intervals[c] = get_bits(gb, 8) + 1` is 1..=256 (the wire
//!   value is 0..=255); the arrays are sized 256 so the loop is in bounds.
//! * `comp_model_value` is `int16_t` in C: the `get_se_golomb_long()` i32
//!   result is truncated with `as i16`.
//! * `decode_unregistered_user_data` rejects `size < 16` and
//!   `size >= INT_MAX - 1`; the x264 `sscanf` runs on `user_data + 16` (the
//!   16-byte UUID prefix), and the "core 0000" special case is dead code
//!   upstream (`build == 1` can never co-occur with a "0000" prefix) but is
//!   ported literally.
//! * Mastering display primaries are reordered `g,b,r -> r,g,b` with
//!   `mapping = {2, 0, 1}` (HEVC ordering), and `has_primaries` /
//!   `has_luminance` are accumulated with `&=` over range checks.
//! * `ff_h2645_sei_ctx_replace` unrefs the destination buffers *before*
//!   re-reading the source (C aliasing-safe because `dst != src`), and the
//!   `aom_film_grain.sets` loop uses `FF_ARRAY_ELEMS` (8).
//! * `decode_display_orientation` / `decode_frame_packing_arrangement` leave
//!   the trailing syntax elements (repetition period, extension flag) to the
//!   caller; only the fields the C reads are consumed.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::similar_names)]
#![allow(clippy::unreadable_literal)]

use rustmpeg_bitstream::bytestream::GetByteContext;
use rustmpeg_bitstream::golomb::{get_se_golomb_long, get_ue_golomb_long};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::{AVCodecContext, FF_COMPLIANCE_STRICT};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_VVC};
use rustmpeg_codec_core::itut35::{
    ff_itut_t35_parse_buffer, ITU_T_T35_COUNTRY_CODE_CN, ITU_T_T35_COUNTRY_CODE_UK,
    ITU_T_T35_COUNTRY_CODE_US, ITU_T_T35_PROVIDER_CODE_AOM, ITU_T_T35_PROVIDER_CODE_ATSC,
    ITU_T_T35_PROVIDER_CODE_DOLBY, ITU_T_T35_PROVIDER_CODE_HDR_VIVID,
    ITU_T_T35_PROVIDER_CODE_SAMSUNG, ITU_T_T35_PROVIDER_CODE_SMPTE,
    ITU_T_T35_PROVIDER_CODE_VNOVA, FFITUTT35,
};
use rustmpeg_util::ambient_viewing_environment::av_ambient_viewing_environment_alloc;
use rustmpeg_util::buffer::{
    av_buffer_alloc, av_buffer_create, av_buffer_ref, av_buffer_replace, av_buffer_unref,
    AVBufferRef,
};
use rustmpeg_util::display::{av_display_matrix_flip, av_display_rotation_set};
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA};
use rustmpeg_util::film_grain_params::{
    av_film_grain_params_create_side_data, film_grain_type, AVFilmGrainCodecParams,
    AVFilmGrainH274Params, AVFilmGrainParams,
};
use rustmpeg_util::frame::{
    av_frame_new_side_data, av_frame_new_side_data_from_buf, frame_side_data, AVBuffer, AVFrame,
    AVFrameSideData,
};
use rustmpeg_util::hdr_dynamic_metadata::{
    av_dynamic_hdr_plus_alloc, av_dynamic_hdr_plus_from_t35, av_dynamic_hdr_smpte2094_app5_alloc,
    av_dynamic_hdr_smpte2094_app5_from_t35,
};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_VERBOSE};
use rustmpeg_util::mastering_display_metadata::{
    av_content_light_metadata_alloc, av_mastering_display_metadata_alloc, AVContentLightMetadata,
    AVMasteringDisplayMetadata,
};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::refstruct::{
    av_refstruct_allocz, av_refstruct_replace, av_refstruct_unref, AVRefStruct,
};
use rustmpeg_util::side_data::{
    av_frame_side_data_add, av_frame_side_data_get, av_frame_side_data_remove,
};
use rustmpeg_util::stereo3d::{
    av_stereo3d_create_side_data, stereo3d_type, stereo3d_view, AVStereo3D,
};

use crate::atsc_a53::ff_parse_a53_cc;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);

/// Unwrap an `av_*` allocation helper (`Option<T>`) or return
/// `AVERROR(ENOMEM)`. The C allocation helpers return NULL on failure and the
/// callers map that to `AVERROR(ENOMEM)`; these functions return `i32`, so the
/// `?` operator is not available.
macro_rules! alloc_or_enomem {
    ($e:expr) => {
        match $e {
            Some(v) => v,
            None => return AVERROR_ENOMEM,
        }
    };
}

/// `MKBETAG('D', 'T', 'G', '1')` (`itut35.c`).
const MKBETAG_DTG1: u32 = 0x4454_4731;
/// `MKBETAG('G', 'A', '9', '4')` (`itut35.c`).
const MKBETAG_GA94: u32 = 0x4741_3934;

/// `FF_H2645_SEI_MESSAGE_HANDLED` (`h2645_sei.h`).
pub const FF_H2645_SEI_MESSAGE_HANDLED: i32 = 0;
/// `FF_H2645_SEI_MESSAGE_UNHANDLED` (`h2645_sei.h`).
pub const FF_H2645_SEI_MESSAGE_UNHANDLED: i32 = 1;

// ---------------------------------------------------------------------------
// libavcodec/sei.h constants
// ---------------------------------------------------------------------------

/// `SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35`.
pub const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: i32 = 4;
/// `SEI_TYPE_USER_DATA_UNREGISTERED`.
pub const SEI_TYPE_USER_DATA_UNREGISTERED: i32 = 5;
/// `SEI_TYPE_FILM_GRAIN_CHARACTERISTICS`.
pub const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: i32 = 19;
/// `SEI_TYPE_FRAME_PACKING_ARRANGEMENT`.
pub const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: i32 = 45;
/// `SEI_TYPE_DISPLAY_ORIENTATION`.
pub const SEI_TYPE_DISPLAY_ORIENTATION: i32 = 47;
/// `SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME`.
pub const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: i32 = 137;
/// `SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO`.
pub const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: i32 = 144;
/// `SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS`.
pub const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: i32 = 147;
/// `SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT`.
pub const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: i32 = 148;

/// `SEI_FPA_H264_TYPE_CHECKERBOARD`.
pub const SEI_FPA_H264_TYPE_CHECKERBOARD: i32 = 0;
/// `SEI_FPA_H264_TYPE_INTERLEAVE_COLUMN`.
pub const SEI_FPA_H264_TYPE_INTERLEAVE_COLUMN: i32 = 1;
/// `SEI_FPA_H264_TYPE_INTERLEAVE_ROW`.
pub const SEI_FPA_H264_TYPE_INTERLEAVE_ROW: i32 = 2;
/// `SEI_FPA_TYPE_SIDE_BY_SIDE`.
pub const SEI_FPA_TYPE_SIDE_BY_SIDE: i32 = 3;
/// `SEI_FPA_TYPE_TOP_BOTTOM`.
pub const SEI_FPA_TYPE_TOP_BOTTOM: i32 = 4;
/// `SEI_FPA_TYPE_INTERLEAVE_TEMPORAL`.
pub const SEI_FPA_TYPE_INTERLEAVE_TEMPORAL: i32 = 5;
/// `SEI_FPA_H264_TYPE_2D`.
pub const SEI_FPA_H264_TYPE_2D: i32 = 6;

/// `IS_H264(codec_id)` with `CONFIG_H264_SEI = CONFIG_HEVC_SEI = CONFIG_VVC_SEI = 1`.
#[inline]
fn is_h264(codec_id: i32) -> bool {
    codec_id == AV_CODEC_ID_H264
}
/// `IS_HEVC(codec_id)` with all SEI components enabled.
///
/// Defined for fidelity with the C macro (which is likewise unused inside
/// `h2645_sei.c`); kept so the three `IS_*` predicates are all present.
#[inline]
#[allow(dead_code)]
fn is_hevc(codec_id: i32) -> bool {
    codec_id == AV_CODEC_ID_HEVC
}
/// `IS_VVC(codec_id)` with all SEI components enabled.
#[inline]
fn is_vvc(codec_id: i32) -> bool {
    codec_id == AV_CODEC_ID_VVC
}

// ---------------------------------------------------------------------------
// libavcodec/h2645_sei.h / itut35.h / aom_film_grain.h / h2645_vui.h structs
// ---------------------------------------------------------------------------

/// `AVFilmGrainAFGS1Params` (`aom_film_grain.h`).
#[derive(Debug, Clone, Default)]
pub struct AVFilmGrainAFGS1Params {
    /// Whether the AFGS1 sets are enabled.
    pub enable: i32,
    /// The eight parameter sets (`AVBufferRef *sets[8]`).
    pub sets: [Option<AVBufferRef>; 8],
}

impl AVFilmGrainAFGS1Params {
    /// Zeroed, like the C `memset(s, 0, sizeof(*s))`.
    #[must_use]
    pub fn zeroed() -> Self {
        Self {
            enable: 0,
            sets: std::array::from_fn(|_| None),
        }
    }
}

/// `FFITUTT35Meta` (`itut35.h`): parsed ITU-T T.35 metadata buffers.
#[derive(Debug, Clone, Default)]
pub struct FFITUTT35Meta {
    /// Active format description (`AVBufferRef *afd`).
    pub afd: Option<AVBufferRef>,
    /// ATSC A/53 closed captions (`AVBufferRef *a53_cc`).
    pub a53_cc: Option<AVBufferRef>,
    /// LCEVC NAL data (`AVBufferRef *lcevc`).
    pub lcevc: Option<AVBufferRef>,
    /// HDR10+ (`AVBufferRef *hdr_plus`).
    pub hdr_plus: Option<AVBufferRef>,
    /// SMPTE 2094-50 App 5 (`AVBufferRef *hdr_smpte2094_app5`).
    pub hdr_smpte2094_app5: Option<AVBufferRef>,
    /// HDR Vivid (`AVBufferRef *hdr_vivid`).
    pub hdr_vivid: Option<AVBufferRef>,
    /// Dolby Vision (`AVBufferRef *dovi`).
    pub dovi: Option<AVBufferRef>,
    /// AOM AFGS1 film grain sets.
    pub aom_film_grain: AVFilmGrainAFGS1Params,
}

/// `FFITUTT35Aux` (`itut35.h`).
///
/// The only member, `DOVIContext *dovi`, is not modelled (no Dolby Vision RPU
/// parser in the dependency set). It is always `None`, matching the
/// `{ NULL }` initializer used by `decode_registered_user_data`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FFITUTT35Aux {
    /// `DOVIContext *dovi` (not modelled).
    pub dovi: Option<()>,
}

/// `H2645SEIUnregistered` (`h2645_sei.h`).
///
/// `buf_ref.len() == nb_buf_ref` is maintained as an invariant (C: a
/// dynamically allocated array of `AVBufferRef *` plus a count).
#[derive(Debug, Clone, Default)]
pub struct H2645SEIUnregistered {
    /// `AVBufferRef **buf_ref`.
    pub buf_ref: Vec<Option<AVBufferRef>>,
    /// `unsigned nb_buf_ref`.
    pub nb_buf_ref: usize,
    /// `int x264_build` (H.264 only).
    pub x264_build: i32,
}

/// `H2645SEIFramePacking` (`h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645SEIFramePacking {
    /// `int present`.
    pub present: i32,
    /// `int arrangement_id`.
    pub arrangement_id: i32,
    /// `int arrangement_cancel_flag`.
    pub arrangement_cancel_flag: i32,
    /// `SEIFpaType arrangement_type`.
    pub arrangement_type: i32,
    /// `int arrangement_repetition_period`.
    pub arrangement_repetition_period: i32,
    /// `int content_interpretation_type`.
    pub content_interpretation_type: i32,
    /// `int quincunx_sampling_flag`.
    pub quincunx_sampling_flag: i32,
    /// `int current_frame_is_frame0_flag`.
    pub current_frame_is_frame0_flag: i32,
}

/// `H2645SEIDisplayOrientation` (`h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645SEIDisplayOrientation {
    /// `int present`.
    pub present: i32,
    /// `int anticlockwise_rotation`.
    pub anticlockwise_rotation: i32,
    /// `int hflip`.
    pub hflip: i32,
    /// `int vflip`.
    pub vflip: i32,
}

/// `H2645SEIAlternativeTransfer` (`h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645SEIAlternativeTransfer {
    /// `int present`.
    pub present: i32,
    /// `int preferred_transfer_characteristics`.
    pub preferred_transfer_characteristics: i32,
}

/// `H2645SEIAmbientViewingEnvironment` (`h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645SEIAmbientViewingEnvironment {
    /// `int present`.
    pub present: i32,
    /// `uint32_t ambient_illuminance`.
    pub ambient_illuminance: u32,
    /// `uint16_t ambient_light_x`.
    pub ambient_light_x: u16,
    /// `uint16_t ambient_light_y`.
    pub ambient_light_y: u16,
}

/// `H2645SEIFilmGrainCharacteristics` (`h2645_sei.h`).
#[derive(Debug, Clone)]
pub struct H2645SEIFilmGrainCharacteristics {
    /// `int present`.
    pub present: i32,
    /// `int model_id`.
    pub model_id: i32,
    /// `int separate_colour_description_present_flag`.
    pub separate_colour_description_present_flag: i32,
    /// `int bit_depth_luma`.
    pub bit_depth_luma: i32,
    /// `int bit_depth_chroma`.
    pub bit_depth_chroma: i32,
    /// `int full_range`.
    pub full_range: i32,
    /// `int color_primaries`.
    pub color_primaries: i32,
    /// `int transfer_characteristics`.
    pub transfer_characteristics: i32,
    /// `int matrix_coeffs`.
    pub matrix_coeffs: i32,
    /// `int blending_mode_id`.
    pub blending_mode_id: i32,
    /// `int log2_scale_factor`.
    pub log2_scale_factor: i32,
    /// `int comp_model_present_flag[3]`.
    pub comp_model_present_flag: [i32; 3],
    /// `uint16_t num_intensity_intervals[3]`.
    pub num_intensity_intervals: [u16; 3],
    /// `uint8_t num_model_values[3]`.
    pub num_model_values: [u8; 3],
    /// `uint8_t intensity_interval_lower_bound[3][256]`.
    pub intensity_interval_lower_bound: [[u8; 256]; 3],
    /// `uint8_t intensity_interval_upper_bound[3][256]`.
    pub intensity_interval_upper_bound: [[u8; 256]; 3],
    /// `int16_t comp_model_value[3][256][6]`.
    pub comp_model_value: [[[i16; 6]; 256]; 3],
    /// `int repetition_period` (H.264 only).
    pub repetition_period: i32,
    /// `int persistence_flag` (HEVC/VVC).
    pub persistence_flag: i32,
}

impl Default for H2645SEIFilmGrainCharacteristics {
    /// Zeroed, like the C `memset(h, 0, sizeof(*h))` / `av_refstruct_allocz`.
    ///
    /// Manual because `[u8; 256]` / `[[i16; 6]; 256]` do not implement
    /// `Default` (Rust only derives it for arrays up to length 32).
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
            intensity_interval_lower_bound: std::array::from_fn(|_| [0; 256]),
            intensity_interval_upper_bound: std::array::from_fn(|_| [0; 256]),
            comp_model_value: std::array::from_fn(|_| std::array::from_fn(|_| [0; 6])),
            repetition_period: 0,
            persistence_flag: 0,
        }
    }
}

/// `H2645SEIMasteringDisplay` (`h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645SEIMasteringDisplay {
    /// `int present`.
    pub present: i32,
    /// `uint16_t display_primaries[3][2]`.
    pub display_primaries: [[u16; 2]; 3],
    /// `uint16_t white_point[2]`.
    pub white_point: [u16; 2],
    /// `uint32_t max_luminance`.
    pub max_luminance: u32,
    /// `uint32_t min_luminance`.
    pub min_luminance: u32,
}

/// `H2645SEIContentLight` (`h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645SEIContentLight {
    /// `int present`.
    pub present: i32,
    /// `uint16_t max_content_light_level`.
    pub max_content_light_level: u16,
    /// `uint16_t max_pic_average_light_level`.
    pub max_pic_average_light_level: u16,
}

/// `H2645SEI` (`h2645_sei.h`).
#[derive(Clone, Default)]
pub struct H2645SEI {
    /// `FFITUTT35Meta itut_t35`.
    pub itut_t35: FFITUTT35Meta,
    /// `H2645SEIUnregistered unregistered`.
    pub unregistered: H2645SEIUnregistered,
    /// `H2645SEIFramePacking frame_packing`.
    pub frame_packing: H2645SEIFramePacking,
    /// `H2645SEIDisplayOrientation display_orientation`.
    pub display_orientation: H2645SEIDisplayOrientation,
    /// `H2645SEIAlternativeTransfer alternative_transfer`.
    pub alternative_transfer: H2645SEIAlternativeTransfer,
    /// `H2645SEIAmbientViewingEnvironment ambient_viewing_environment`.
    pub ambient_viewing_environment: H2645SEIAmbientViewingEnvironment,
    /// `H2645SEIMasteringDisplay mastering_display`.
    pub mastering_display: H2645SEIMasteringDisplay,
    /// `H2645SEIContentLight content_light`.
    pub content_light: H2645SEIContentLight,
    /// `H2645SEIFilmGrainCharacteristics *film_grain_characteristics`.
    pub film_grain_characteristics: Option<AVRefStruct<H2645SEIFilmGrainCharacteristics>>,
}

impl std::fmt::Debug for H2645SEI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H2645SEI")
            .field("itut_t35", &self.itut_t35)
            .field("unregistered", &self.unregistered)
            .field("frame_packing", &self.frame_packing)
            .field("display_orientation", &self.display_orientation)
            .field("alternative_transfer", &self.alternative_transfer)
            .field("ambient_viewing_environment", &self.ambient_viewing_environment)
            .field("mastering_display", &self.mastering_display)
            .field("content_light", &self.content_light)
            .field(
                "film_grain_characteristics",
                &self.film_grain_characteristics.as_ref().map(AVRefStruct::data),
            )
            .finish()
    }
}

/// `H2645VUI` (`h2645_vui.h`): full struct (the subset read by
/// [`ff_h2645_sei_to_frame`] is the video-signal / colour-description fields).
///
/// The full VUI decoder lives in the separate `h2645_vui` port; this definition
/// is the exact C layout so the two can be bridged field-by-field.
#[derive(Debug, Clone, Copy, Default)]
pub struct H2645VUI {
    /// `AVRational sar`.
    pub sar: AVRational,
    /// `int aspect_ratio_idc`.
    pub aspect_ratio_idc: i32,
    /// `int aspect_ratio_info_present_flag`.
    pub aspect_ratio_info_present_flag: i32,
    /// `int overscan_info_present_flag`.
    pub overscan_info_present_flag: i32,
    /// `int overscan_appropriate_flag`.
    pub overscan_appropriate_flag: i32,
    /// `int video_signal_type_present_flag`.
    pub video_signal_type_present_flag: i32,
    /// `int video_format`.
    pub video_format: i32,
    /// `int video_full_range_flag`.
    pub video_full_range_flag: i32,
    /// `int colour_description_present_flag`.
    pub colour_description_present_flag: i32,
    /// `enum AVColorPrimaries colour_primaries`.
    pub colour_primaries: i32,
    /// `enum AVColorTransferCharacteristic transfer_characteristics`.
    pub transfer_characteristics: i32,
    /// `enum AVColorSpace matrix_coeffs`.
    pub matrix_coeffs: i32,
    /// `int chroma_loc_info_present_flag`.
    pub chroma_loc_info_present_flag: i32,
    /// `int chroma_sample_loc_type_top_field`.
    pub chroma_sample_loc_type_top_field: i32,
    /// `int chroma_sample_loc_type_bottom_field`.
    pub chroma_sample_loc_type_bottom_field: i32,
    /// `enum AVChromaLocation chroma_location`.
    pub chroma_location: i32,
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// `ff_aom_uninit_film_grain_params()` (`aom_film_grain.c`): unref all sets
/// and zero the struct.
fn ff_aom_uninit_film_grain_params(s: &mut AVFilmGrainAFGS1Params) {
    for set in &mut s.sets {
        av_buffer_unref(set);
    }
    *s = AVFilmGrainAFGS1Params::zeroed();
}

/// `ff_itut_t35_unref()` (`itut35.c`): unref every metadata buffer.
fn ff_itut_t35_unref(metadata: &mut FFITUTT35Meta) {
    ff_aom_uninit_film_grain_params(&mut metadata.aom_film_grain);
    av_buffer_unref(&mut metadata.afd);
    av_buffer_unref(&mut metadata.a53_cc);
    av_buffer_unref(&mut metadata.hdr_plus);
    av_buffer_unref(&mut metadata.hdr_smpte2094_app5);
    av_buffer_unref(&mut metadata.lcevc);
    av_buffer_unref(&mut metadata.dovi);
    av_buffer_unref(&mut metadata.hdr_vivid);
}

/// The remaining bytes of a `GetByteContext` (`gb->buffer` in C).
fn remaining<'a>(gb: &GetByteContext<'a>) -> &'a [u8] {
    &gb.buffer_start()[gb.pos()..]
}

/// `sscanf(s, "x264 - core %d", &build)` for the x264 user-data string.
///
/// sscanf semantics: literal characters must match, whitespace in the format
/// matches any run of input whitespace (including none), and `%d` skips
/// leading whitespace, accepts an optional sign and reads digits. Returns
/// `Some(build)` when the assignment succeeds (sscanf return value 1), else
/// `None`. An integer that does not fit `i32` yields `None` (C `sscanf`
/// overflow is undefined; real x264 build numbers are small).
fn sscanf_x264_core(s: &[u8]) -> Option<i32> {
    let fmt = b"x264 - core ";
    let mut i = 0;
    let mut fi = 0;
    while fi < fmt.len() {
        if fmt[fi] == b' ' {
            while i < s.len() && s[i].is_ascii_whitespace() {
                i += 1;
            }
            while fi < fmt.len() && fmt[fi] == b' ' {
                fi += 1;
            }
        } else {
            if i >= s.len() || s[i] != fmt[fi] {
                return None;
            }
            i += 1;
            fi += 1;
        }
    }
    // %d
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        i += 1;
    }
    let digits_start = i;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits_start {
        return None;
    }
    let num = std::str::from_utf8(&s[start..i]).ok()?;
    num.parse::<i32>().ok()
}

/// `decode_registered_user_data()` (`h2645_sei.c`).
fn decode_registered_user_data(
    h: &mut H2645SEI,
    gb: &mut GetByteContext,
    codec_id: i32,
    logctx: Option<&OptObject>,
) -> i32 {
    // The C parameter `codec_id` is unused here (the T.35 dispatch does not
    // depend on the codec); keep it for signature fidelity.
    let _ = codec_id;
    let mut itut_t35 = FFITUTT35::default();
    let aux = FFITUTT35Aux { dovi: None };

    let rest = remaining(gb);
    let ret = ff_itut_t35_parse_buffer(&mut itut_t35, rest, rest.len(), 0);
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

    ff_itut_t35_parse_payload_to_struct(&itut_t35, Some(&aux), &mut h.itut_t35, 0)
}

/// `ff_itut_t35_parse_payload_to_struct()` (`itut35.c`), local port.
///
/// The sibling `rustmpeg-codec-core::itut35` port deliberately leaves this
/// function out; it is needed by [`decode_registered_user_data`]. Every
/// branch is ported except the AOM AFGS1 and HDR Vivid parsers (see the
/// module-level "Documented limits").
fn ff_itut_t35_parse_payload_to_struct(
    itut_t35: &FFITUTT35,
    aux: Option<&FFITUTT35Aux>,
    metadata: &mut FFITUTT35Meta,
    err_recognition: i32,
) -> i32 {
    match itut_t35.country_code {
        ITU_T_T35_COUNTRY_CODE_US => match itut_t35.provider_code {
            ITU_T_T35_PROVIDER_CODE_AOM => {
                ff_aom_uninit_film_grain_params(&mut metadata.aom_film_grain);
                // Documented limit: ff_aom_parse_film_grain_sets() lives in
                // rustmpeg-codecs-image (not a dependency). Return 0 without
                // populating any set.
                let _ = err_recognition;
                0
            }
            ITU_T_T35_PROVIDER_CODE_ATSC => match itut_t35.provider_oriented_code {
                MKBETAG_DTG1 => {
                    // afd_data
                    av_buffer_unref(&mut metadata.afd);
                    let mut buf = alloc_or_enomem!(av_buffer_alloc(1));
                    let b = itut_t35.payload.first().copied().unwrap_or(0) & 0xf;
                    if let Some(dst) = buf.data_mut() {
                        dst[0] = b;
                    }
                    metadata.afd = Some(buf);
                    0
                }
                MKBETAG_GA94 => {
                    // closed captions
                    let ret = ff_parse_a53_cc(&mut metadata.a53_cc, itut_t35.payload);
                    if ret < 0 {
                        return ret;
                    }
                    0
                }
                _ => 0,
            },
            ITU_T_T35_PROVIDER_CODE_SAMSUNG => {
                let mut size = 0usize;
                let Some(mut hdr_plus) = av_dynamic_hdr_plus_alloc(Some(&mut size)) else {
                    return AVERROR_ENOMEM;
                };
                let ret = av_dynamic_hdr_plus_from_t35(Some(&mut hdr_plus), itut_t35.payload);
                if ret < 0 {
                    return ret;
                }
                av_buffer_unref(&mut metadata.hdr_plus);
                let buf =
                    alloc_or_enomem!(av_buffer_create(hdr_plus.to_bytes(), None, None, 0));
                metadata.hdr_plus = Some(buf);
                0
            }
            ITU_T_T35_PROVIDER_CODE_DOLBY => {
                // aux->dovi is always NULL (the C caller passes { NULL }).
                if aux.is_none() || aux.and_then(|a| a.dovi).is_none() {
                    return 0; // ignore
                }
                let _ = err_recognition;
                0
            }
            ITU_T_T35_PROVIDER_CODE_SMPTE => {
                let mut size = 0usize;
                let Some(mut hdr_smpte2094_app5) = av_dynamic_hdr_smpte2094_app5_alloc(Some(&mut size))
                else {
                    return AVERROR_ENOMEM;
                };
                let ret = av_dynamic_hdr_smpte2094_app5_from_t35(
                    Some(&mut hdr_smpte2094_app5),
                    itut_t35.payload,
                );
                if ret < 0 {
                    return ret;
                }
                av_buffer_unref(&mut metadata.hdr_smpte2094_app5);
                let buf = alloc_or_enomem!(av_buffer_create(
                    hdr_smpte2094_app5.to_bytes(),
                    None,
                    None,
                    0
                ));
                metadata.hdr_smpte2094_app5 = Some(buf);
                0
            }
            _ => 0,
        },
        ITU_T_T35_COUNTRY_CODE_UK => match itut_t35.provider_code {
            ITU_T_T35_PROVIDER_CODE_VNOVA => {
                av_buffer_unref(&mut metadata.lcevc);
                let mut buf = alloc_or_enomem!(av_buffer_alloc(itut_t35.payload_size));
                if let Some(dst) = buf.data_mut() {
                    dst.copy_from_slice(itut_t35.payload);
                }
                metadata.lcevc = Some(buf);
                0
            }
            _ => 0,
        },
        ITU_T_T35_COUNTRY_CODE_CN => match itut_t35.provider_code {
            ITU_T_T35_PROVIDER_CODE_HDR_VIVID => {
                // Documented limit: ff_parse_itu_t_t35_to_dynamic_hdr_vivid()
                // operates on a different (layout-identical) AVDynamicHDRVivid
                // Rust type than rustmpeg-util's; not portable without unsafe.
                let _ = err_recognition;
                0
            }
            _ => 0,
        },
        _ => 0,
    }
}

/// `decode_unregistered_user_data()` (`h2645_sei.c`).
fn decode_unregistered_user_data(
    h: &mut H2645SEIUnregistered,
    gb: &mut GetByteContext,
    codec_id: i32,
) -> i32 {
    let size = gb.bytes_left();
    if size < 16 || size >= i32::MAX - 1 {
        return AVERROR_INVALIDDATA;
    }
    let size = size as usize;

    // tmp = av_realloc_array(h->buf_ref, h->nb_buf_ref + 1, sizeof(*h->buf_ref));
    // The Vec length is kept equal to nb_buf_ref, so this is a grow-by-one.
    if h.buf_ref.try_reserve_exact(1).is_err() {
        return AVERROR_ENOMEM;
    }

    // buf_ref = av_buffer_alloc(size + 1); user_data = buf_ref->data;
    // bytestream2_get_bufferu(gb, user_data, size); user_data[size] = 0;
    // buf_ref->size = size;
    //
    // The visible payload is exactly `size` bytes (C hides the trailing NUL
    // by shrinking buf_ref->size); the NUL is kept in a separate copy for the
    // x264 sscanf below.
    let src = &gb.buffer_start()[gb.pos()..gb.pos() + size];
    let mut user_data = Vec::with_capacity(size + 1);
    user_data.extend_from_slice(src);
    user_data.push(0);

    let mut buf_ref = alloc_or_enomem!(av_buffer_alloc(size));
    if let Some(dst) = buf_ref.data_mut() {
        dst.copy_from_slice(src);
    }
    gb.skip(size as u32);

    h.buf_ref.push(Some(buf_ref));
    h.nb_buf_ref += 1;

    if is_h264(codec_id) {
        // e = sscanf(user_data + 16, "x264 - core %d", &build);
        if let Some(build) = sscanf_x264_core(&user_data[16..]) {
            if build > 0 {
                h.x264_build = build;
            }
            if build == 1 && user_data[16..].starts_with(b"x264 - core 0000") {
                h.x264_build = 67;
            }
        }
    }

    0
}

/// `decode_display_orientation()` (`h2645_sei.c`).
fn decode_display_orientation(
    h: &mut H2645SEIDisplayOrientation,
    gb: &mut GetBitContext,
) -> i32 {
    h.present = i32::from(gb.get_bits1() == 0); // display_orientation_cancel_flag

    if h.present != 0 {
        h.hflip = gb.get_bits1() as i32; // hor_flip
        h.vflip = gb.get_bits1() as i32; // ver_flip

        h.anticlockwise_rotation = gb.get_bits(16) as i32;
        // This is followed by display_orientation_repetition_period
        // and display_orientation_extension_flag for H.264
        // and by display_orientation_persistence_flag for HEVC.
    }

    0
}

/// `decode_frame_packing_arrangement()` (`h2645_sei.c`).
fn decode_frame_packing_arrangement(
    h: &mut H2645SEIFramePacking,
    gb: &mut GetBitContext,
    codec_id: i32,
) -> i32 {
    h.arrangement_id = get_ue_golomb_long(gb) as i32;
    h.arrangement_cancel_flag = gb.get_bits1() as i32;
    h.present = i32::from(h.arrangement_cancel_flag == 0);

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
        if is_h264(codec_id) {
            h.arrangement_repetition_period = get_ue_golomb_long(gb) as i32;
        } else {
            gb.skip_bits1(); // frame_packing_arrangement_persistence_flag
        }
    }
    // H.264: frame_packing_arrangement_extension_flag,
    // HEVC:  upsampled_aspect_ratio_flag
    gb.skip_bits1();

    0
}

/// `decode_alternative_transfer()` (`h2645_sei.c`).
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

/// `decode_ambient_viewing_environment()` (`h2645_sei.c`).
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

/// `decode_film_grain_characteristics()` (`h2645_sei.c`).
fn decode_film_grain_characteristics(
    h: &mut H2645SEIFilmGrainCharacteristics,
    codec_id: i32,
    gb: &mut GetBitContext,
) -> i32 {
    h.present = i32::from(gb.get_bits1() == 0); // film_grain_characteristics_cancel_flag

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
                h.num_intensity_intervals[c] = (gb.get_bits(8) + 1) as u16;
                h.num_model_values[c] = (gb.get_bits(3) + 1) as u8;
                if h.num_model_values[c] > 6 {
                    return AVERROR_INVALIDDATA;
                }
                for i in 0..h.num_intensity_intervals[c] as usize {
                    h.intensity_interval_lower_bound[c][i] = gb.get_bits(8) as u8;
                    h.intensity_interval_upper_bound[c][i] = gb.get_bits(8) as u8;
                    for j in 0..h.num_model_values[c] as usize {
                        h.comp_model_value[c][i][j] = get_se_golomb_long(gb) as i16;
                    }
                }
            }
        }
        if !is_h264(codec_id) {
            h.persistence_flag = gb.get_bits1() as i32;
        } else {
            h.repetition_period = get_ue_golomb_long(gb) as i32;
        }

        h.present = 1;
    }

    0
}

/// `decode_nal_sei_mastering_display_info()` (`h2645_sei.c`).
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
    // persists for the coded video sequence (e.g., between two IRAPs)
    s.present = 2;

    0
}

/// `decode_nal_sei_content_light_info()` (`h2645_sei.c`).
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
    // persists for the coded video sequence (e.g., between two IRAPs)
    s.present = 2;

    0
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// `ff_h2645_sei_message_decode()` (`h2645_sei.c`).
///
/// Decodes a single SEI message. `gb` must be at the start of the payload
/// (after the payload_size bytes) and byte-aligned; `gbyte` is a
/// `GetByteContext` over the same data. Returns `< 0` on error,
/// [`FF_H2645_SEI_MESSAGE_HANDLED`] or [`FF_H2645_SEI_MESSAGE_UNHANDLED`].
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
            av_refstruct_unref(&mut h.film_grain_characteristics);
            let Some(mut fgc) = av_refstruct_allocz::<H2645SEIFilmGrainCharacteristics>() else {
                return AVERROR_ENOMEM;
            };
            let ret = match fgc.data_mut() {
                Some(d) => decode_film_grain_characteristics(d, codec_id, gb),
                None => AVERROR_ENOMEM,
            };
            h.film_grain_characteristics = Some(fgc);
            ret
        }
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => {
            decode_frame_packing_arrangement(&mut h.frame_packing, gb, codec_id)
        }
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => {
            decode_alternative_transfer(&mut h.alternative_transfer, gbyte)
        }
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => {
            decode_ambient_viewing_environment(&mut h.ambient_viewing_environment, gbyte)
        }
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => {
            decode_nal_sei_mastering_display_info(&mut h.mastering_display, gbyte)
        }
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => {
            decode_nal_sei_content_light_info(&mut h.content_light, gbyte)
        }
        _ => FF_H2645_SEI_MESSAGE_UNHANDLED,
    }
}

/// `ff_h2645_sei_ctx_replace()` (`h2645_sei.c`).
///
/// Replaces the contents of `dst` with a reference-counted copy of `src`.
pub fn ff_h2645_sei_ctx_replace(dst: &mut H2645SEI, src: &H2645SEI) -> i32 {
    let ret = av_buffer_replace(&mut dst.itut_t35.a53_cc, src.itut_t35.a53_cc.as_ref());
    if ret < 0 {
        return ret;
    }

    for i in 0..dst.unregistered.nb_buf_ref {
        av_buffer_unref(&mut dst.unregistered.buf_ref[i]);
    }
    dst.unregistered.nb_buf_ref = 0;
    dst.unregistered.buf_ref.clear();

    let ret = av_buffer_replace(&mut dst.itut_t35.lcevc, src.itut_t35.lcevc.as_ref());
    if ret < 0 {
        return ret;
    }

    if src.unregistered.nb_buf_ref != 0 {
        // av_reallocp_array(&dst->unregistered.buf_ref, src->unregistered.nb_buf_ref, ...)
        // C frees the old array and allocates a zeroed one of exactly the
        // source count; on failure the old array is freed and NULL returned.
        let mut newbuf: Vec<Option<AVBufferRef>> = Vec::new();
        if newbuf.try_reserve_exact(src.unregistered.nb_buf_ref).is_err() {
            dst.unregistered.buf_ref.clear();
            return AVERROR_ENOMEM;
        }
        newbuf.resize(src.unregistered.nb_buf_ref, None);
        dst.unregistered.buf_ref = newbuf;

        for i in 0..src.unregistered.nb_buf_ref {
            let src_buf = match src.unregistered.buf_ref[i].as_ref() {
                Some(b) => b,
                None => return AVERROR_ENOMEM,
            };
            dst.unregistered.buf_ref[i] = av_buffer_ref(src_buf);
            if dst.unregistered.buf_ref[i].is_none() {
                return AVERROR_ENOMEM;
            }
            dst.unregistered.nb_buf_ref += 1;
        }
    }

    for i in 0..dst.itut_t35.aom_film_grain.sets.len() {
        let ret = av_buffer_replace(
            &mut dst.itut_t35.aom_film_grain.sets[i],
            src.itut_t35.aom_film_grain.sets[i].as_ref(),
        );
        if ret < 0 {
            return ret;
        }
    }
    dst.itut_t35.aom_film_grain.enable = src.itut_t35.aom_film_grain.enable;

    dst.alternative_transfer = src.alternative_transfer;
    dst.ambient_viewing_environment = src.ambient_viewing_environment;
    dst.mastering_display = src.mastering_display;
    dst.content_light = src.content_light;

    av_refstruct_replace(
        &mut dst.film_grain_characteristics,
        src.film_grain_characteristics.as_ref(),
    );

    0
}

/// `is_frame_packing_type_valid()` (`h2645_sei.c`).
fn is_frame_packing_type_valid(type_: i32, codec_id: i32) -> bool {
    if is_h264(codec_id) {
        type_ <= SEI_FPA_H264_TYPE_2D && type_ >= SEI_FPA_H264_TYPE_CHECKERBOARD
    } else {
        type_ <= SEI_FPA_TYPE_INTERLEAVE_TEMPORAL && type_ >= SEI_FPA_TYPE_SIDE_BY_SIDE
    }
}

/// `side_data_pref()` (`decode.c`) with an empty preference mask: remove any
/// existing entry of `type_` so a fresh one can be added.
fn side_data_pref(sd: &mut Vec<AVFrameSideData>, type_: i32) {
    if av_frame_side_data_get(sd, type_).is_some() {
        av_frame_side_data_remove(sd, type_);
    }
}

/// `ff_frame_new_side_data_from_buf_ext()` (`decode.c`), local port.
///
/// `*buf` is ALWAYS consumed (C sets it to NULL even on failure).
fn ff_frame_new_side_data_from_buf_ext(
    sd: &mut Vec<AVFrameSideData>,
    type_: i32,
    buf: &mut Option<AVBuffer>,
) -> i32 {
    side_data_pref(sd, type_);
    let ret = if av_frame_side_data_add(sd, type_, buf, 0).is_some() {
        0
    } else {
        AVERROR_ENOMEM
    };
    *buf = None; // av_buffer_unref(buf)
    ret
}

/// `ff_decode_mastering_display_new_ext()` (`decode.c`), local port.
///
/// Returns the newly-created side-data entry (the C returns a pointer to its
/// payload). With the local empty preference mask the "already present" skip
/// path is unreachable.
fn ff_decode_mastering_display_new_ext(
    sd: &mut Vec<AVFrameSideData>,
) -> Result<&mut AVFrameSideData, i32> {
    side_data_pref(sd, frame_side_data::MASTERING_DISPLAY_METADATA);

    let Some(metadata) = av_mastering_display_metadata_alloc() else {
        return Err(AVERROR_ENOMEM);
    };
    let buf = match av_buffer_create(metadata.to_bytes(), None, None, 0) {
        Some(b) => b,
        None => return Err(AVERROR_ENOMEM),
    };
    let mut buf_opt = Some(AVBuffer::from_bytes(buf.data()));
    if av_frame_side_data_add(
        sd,
        frame_side_data::MASTERING_DISPLAY_METADATA,
        &mut buf_opt,
        0,
    )
    .is_none()
    {
        return Err(AVERROR_ENOMEM);
    }
    Ok(sd.last_mut().expect("side data just added"))
}

/// `ff_decode_content_light_new_ext()` (`decode.c`), local port.
fn ff_decode_content_light_new_ext(
    sd: &mut Vec<AVFrameSideData>,
) -> Result<&mut AVFrameSideData, i32> {
    side_data_pref(sd, frame_side_data::CONTENT_LIGHT_LEVEL);

    let Some(metadata) = av_content_light_metadata_alloc(None) else {
        return Err(AVERROR_ENOMEM);
    };
    let buf = match av_buffer_create(metadata.to_bytes(), None, None, 0) {
        Some(b) => b,
        None => return Err(AVERROR_ENOMEM),
    };
    let mut buf_opt = Some(AVBuffer::from_bytes(buf.data()));
    if av_frame_side_data_add(
        sd,
        frame_side_data::CONTENT_LIGHT_LEVEL,
        &mut buf_opt,
        0,
    )
    .is_none()
    {
        return Err(AVERROR_ENOMEM);
    }
    Ok(sd.last_mut().expect("side data just added"))
}

/// `h2645_sei_to_side_data()` (`h2645_sei.c`).
fn h2645_sei_to_side_data(
    avctx: &AVCodecContext,
    sei: &mut H2645SEI,
    sd: &mut Vec<AVFrameSideData>,
) -> i32 {
    for i in 0..sei.unregistered.nb_buf_ref {
        let unreg = &mut sei.unregistered;
        if let Some(buf) = unreg.buf_ref[i].take() {
            // C: av_frame_side_data_add(sd, nb_sd, AV_FRAME_DATA_SEI_UNREGISTERED,
            //                          &unreg->buf_ref[i], 0) transfers ownership.
            // The frame side-data buffer type differs from AVBufferRef, so the
            // bytes are copied (documented limit).
            let fb = AVBuffer::from_bytes(buf.data());
            let _entry = av_frame_side_data_add(
                sd,
                frame_side_data::SEI_UNREGISTERED,
                &mut Some(fb),
                0,
            );
            // On failure C unrefs the slot; on success it is NULL. Either way
            // the slot is now empty.
        }
    }
    sei.unregistered.nb_buf_ref = 0;
    sei.unregistered.buf_ref.clear();

    if sei.ambient_viewing_environment.present != 0 {
        let env = &sei.ambient_viewing_environment;
        let mut dst_env = alloc_or_enomem!(av_ambient_viewing_environment_alloc(None));
        dst_env.ambient_illuminance = AVRational::make_q(env.ambient_illuminance as i32, 10000);
        dst_env.ambient_light_x = AVRational::make_q(env.ambient_light_x as i32, 50000);
        dst_env.ambient_light_y = AVRational::make_q(env.ambient_light_y as i32, 50000);

        let buf = alloc_or_enomem!(av_buffer_create(dst_env.to_bytes(), None, None, 0));
        let mut buf_opt = Some(AVBuffer::from_bytes(buf.data()));
        let ret = ff_frame_new_side_data_from_buf_ext(
            sd,
            frame_side_data::AMBIENT_VIEWING_ENVIRONMENT,
            &mut buf_opt,
        );
        if ret < 0 {
            return ret;
        }
    }

    if sei.mastering_display.present != 0 {
        // HEVC uses a g,b,r ordering, which we convert to a more natural r,g,b
        const MAPPING: [usize; 3] = [2, 0, 1];
        const CHROMA_DEN: i32 = 50000;
        const LUMA_DEN: i32 = 10000;

        let entry = match ff_decode_mastering_display_new_ext(sd) {
            Ok(e) => e,
            Err(ret) => return ret,
        };
        let mut metadata =
            AVMasteringDisplayMetadata::from_bytes(entry.data()).unwrap_or_default();

        metadata.has_luminance = 1;
        metadata.has_primaries = 1;

        for i in 0..3 {
            let j = MAPPING[i];
            metadata.display_primaries[i][0] =
                AVRational::make_q(sei.mastering_display.display_primaries[j][0] as i32, CHROMA_DEN);
            metadata.has_primaries &= i32::from(
                sei.mastering_display.display_primaries[j][0] >= 5
                    && sei.mastering_display.display_primaries[j][0] <= 37000,
            );

            metadata.display_primaries[i][1] =
                AVRational::make_q(sei.mastering_display.display_primaries[j][1] as i32, CHROMA_DEN);
            metadata.has_primaries &= i32::from(
                sei.mastering_display.display_primaries[j][1] >= 5
                    && sei.mastering_display.display_primaries[j][1] <= 42000,
            );
        }
        metadata.white_point[0] =
            AVRational::make_q(sei.mastering_display.white_point[0] as i32, CHROMA_DEN);
        metadata.has_primaries &= i32::from(
            sei.mastering_display.white_point[0] >= 5
                && sei.mastering_display.white_point[0] <= 37000,
        );

        metadata.white_point[1] =
            AVRational::make_q(sei.mastering_display.white_point[1] as i32, CHROMA_DEN);
        metadata.has_primaries &= i32::from(
            sei.mastering_display.white_point[1] >= 5
                && sei.mastering_display.white_point[1] <= 42000,
        );

        metadata.max_luminance =
            AVRational::make_q(sei.mastering_display.max_luminance as i32, LUMA_DEN);
        metadata.has_luminance &= i32::from(
            sei.mastering_display.max_luminance >= 50000
                && sei.mastering_display.max_luminance <= 100000000,
        );

        metadata.min_luminance =
            AVRational::make_q(sei.mastering_display.min_luminance as i32, LUMA_DEN);
        metadata.has_luminance &= i32::from(
            sei.mastering_display.min_luminance <= 50000
                && sei.mastering_display.min_luminance < sei.mastering_display.max_luminance,
        );

        /* Real (blu-ray) releases in the wild come with minimum luminance
         * values of 0.000 cd/m2, so permit this edge case */
        if avctx.strict_std_compliance() >= FF_COMPLIANCE_STRICT as i32 {
            metadata.has_luminance &= i32::from(sei.mastering_display.min_luminance >= 1);
        }

        metadata.write_to(entry.buf.make_mut());

        if metadata.has_luminance != 0 || metadata.has_primaries != 0 {
            av_log(Some(&avctx.opts), AV_LOG_DEBUG, "Mastering Display Metadata:\n");
        }
        if metadata.has_primaries != 0 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_DEBUG,
                &format!(
                    "r({:5.4},{:5.4}) g({:5.4},{:5.4}) b({:5.4} {:5.4}) wp({:5.4}, {:5.4})\n",
                    metadata.display_primaries[0][0].q2d(),
                    metadata.display_primaries[0][1].q2d(),
                    metadata.display_primaries[1][0].q2d(),
                    metadata.display_primaries[1][1].q2d(),
                    metadata.display_primaries[2][0].q2d(),
                    metadata.display_primaries[2][1].q2d(),
                    metadata.white_point[0].q2d(),
                    metadata.white_point[1].q2d()
                ),
            );
        }
        if metadata.has_luminance != 0 {
            av_log(
                Some(&avctx.opts),
                AV_LOG_DEBUG,
                &format!(
                    "min_luminance={:.6}, max_luminance={:.6}\n",
                    metadata.min_luminance.q2d(),
                    metadata.max_luminance.q2d()
                ),
            );
        }
    }

    if sei.content_light.present != 0 {
        let entry = match ff_decode_content_light_new_ext(sd) {
            Ok(e) => e,
            Err(ret) => return ret,
        };
        let mut metadata = AVContentLightMetadata::from_bytes(entry.data()).unwrap_or_default();

        metadata.max_cll = u32::from(sei.content_light.max_content_light_level);
        metadata.max_fall = u32::from(sei.content_light.max_pic_average_light_level);

        metadata.write_to(entry.buf.make_mut());

        av_log(Some(&avctx.opts), AV_LOG_DEBUG, "Content Light Level Metadata:\n");
        av_log(
            Some(&avctx.opts),
            AV_LOG_DEBUG,
            &format!(
                "MaxCLL={}, MaxFALL={}\n",
                metadata.max_cll, metadata.max_fall
            ),
        );
    }

    0
}

/// `ff_h2645_sei_to_frame()` (`h2645_sei.c`).
///
/// Attaches the decoded SEI metadata to `frame` as side data.
pub fn ff_h2645_sei_to_frame(
    frame: &mut AVFrame,
    sei: &mut H2645SEI,
    codec_id: i32,
    avctx: &AVCodecContext,
    vui: &H2645VUI,
    bit_depth_luma: u32,
    bit_depth_chroma: u32,
    seed: i32,
) -> i32 {
    let fp = &sei.frame_packing;

    if fp.present != 0
        && is_frame_packing_type_valid(fp.arrangement_type, codec_id)
        && fp.content_interpretation_type > 0
        && fp.content_interpretation_type < 3
    {
        let stereo = alloc_or_enomem!(av_stereo3d_create_side_data(frame));
        let mut stereo = AVStereo3D::from_bytes(stereo.data()).unwrap_or_default();

        stereo.type_ = match fp.arrangement_type {
            SEI_FPA_H264_TYPE_CHECKERBOARD => stereo3d_type::AV_STEREO3D_CHECKERBOARD,
            SEI_FPA_H264_TYPE_INTERLEAVE_COLUMN => stereo3d_type::AV_STEREO3D_COLUMNS,
            SEI_FPA_H264_TYPE_INTERLEAVE_ROW => stereo3d_type::AV_STEREO3D_LINES,
            SEI_FPA_TYPE_SIDE_BY_SIDE => {
                if fp.quincunx_sampling_flag != 0 {
                    stereo3d_type::AV_STEREO3D_SIDEBYSIDE_QUINCUNX
                } else {
                    stereo3d_type::AV_STEREO3D_SIDEBYSIDE
                }
            }
            SEI_FPA_TYPE_TOP_BOTTOM => stereo3d_type::AV_STEREO3D_TOPBOTTOM,
            SEI_FPA_TYPE_INTERLEAVE_TEMPORAL => stereo3d_type::AV_STEREO3D_FRAMESEQUENCE,
            SEI_FPA_H264_TYPE_2D => stereo3d_type::AV_STEREO3D_2D,
            // The C switch has no default: an out-of-range type (unreachable
            // after is_frame_packing_type_valid) leaves the zeroed side data
            // untouched, i.e. AV_STEREO3D_2D (0).
            _ => stereo3d_type::AV_STEREO3D_2D,
        };

        if fp.content_interpretation_type == 2 {
            stereo.flags = rustmpeg_util::stereo3d::AV_STEREO3D_FLAG_INVERT;
        }

        if fp.arrangement_type == SEI_FPA_TYPE_INTERLEAVE_TEMPORAL {
            if fp.current_frame_is_frame0_flag != 0 {
                stereo.view = stereo3d_view::AV_STEREO3D_VIEW_LEFT;
            } else {
                stereo.view = stereo3d_view::AV_STEREO3D_VIEW_RIGHT;
            }
        }

        // Write the modified struct back into the side-data payload.
        let sd = frame
            .side_data
            .last_mut()
            .expect("stereo3d side data just added");
        stereo.write_to(sd.buf.make_mut());
    }

    if sei.display_orientation.present != 0
        && (sei.display_orientation.anticlockwise_rotation != 0
            || sei.display_orientation.hflip != 0
            || sei.display_orientation.vflip != 0)
    {
        let o = &sei.display_orientation;
        let mut angle =
            (o.anticlockwise_rotation.wrapping_mul(360)) as f64 / (1i32 << 16) as f64;
        let rotation = alloc_or_enomem!(av_frame_new_side_data(
            frame,
            frame_side_data::DISPLAYMATRIX,
            std::mem::size_of::<i32>() * 9
        ));

        /* av_display_rotation_set() expects the angle in the clockwise
         * direction, hence the first minus.
         * The below code applies the flips after the rotation, yet
         * the H.2645 specs require flipping to be applied first.
         * Because of R O(phi) = O(-phi) R (where R is flipping around
         * an arbitatry axis and O(phi) is the proper rotation by phi)
         * we can create display matrices as desired by negating
         * the degree once for every flip applied. */
        angle = -angle
            * (1 - 2 * i32::from(o.hflip != 0)) as f64
            * (1 - 2 * i32::from(o.vflip != 0)) as f64;
        let mut matrix = [0i32; 9];
        av_display_rotation_set(&mut matrix, angle);
        av_display_matrix_flip(&mut matrix, o.hflip, o.vflip);
        let dst = rotation.buf.make_mut();
        for (i, v) in matrix.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
    }

    {
        let itut_t35 = &mut sei.itut_t35;
        if let Some(a53_cc) = itut_t35.a53_cc.take() {
            let fb = AVBuffer::from_bytes(a53_cc.data());
            if av_frame_new_side_data_from_buf(frame, frame_side_data::A53_CC, fb).is_none() {
                // C: av_buffer_unref(&itut_t35->a53_cc) — already taken.
            }
        }
    }

    let ret = h2645_sei_to_side_data(avctx, sei, &mut frame.side_data);
    if ret < 0 {
        return ret;
    }

    {
        let itut_t35 = &mut sei.itut_t35;
        if let Some(afd) = itut_t35.afd.take() {
            let fb = AVBuffer::from_bytes(afd.data());
            if av_frame_new_side_data_from_buf(frame, frame_side_data::AFD, fb).is_none() {
                // C: av_buffer_unref(&itut_t35->afd) — already taken.
            }
        }

        if let Some(lcevc) = itut_t35.lcevc.take() {
            let fb = AVBuffer::from_bytes(lcevc.data());
            let mut fb_opt = Some(fb);
            let ret = ff_frame_new_side_data_from_buf_ext(
                &mut frame.side_data,
                frame_side_data::LCEVC,
                &mut fb_opt,
            );
            if ret < 0 {
                return ret;
            }
        }
    }

    if let Some(fgc_ref) = &sei.film_grain_characteristics {
        if fgc_ref.data().present != 0 {
            let (frame_width, frame_height) = (frame.width, frame.height);
            let fgp_sd = alloc_or_enomem!(av_film_grain_params_create_side_data(frame));
            let mut fgp = alloc_or_enomem!(AVFilmGrainParams::from_bytes(fgp_sd.data()));
            let fgc = fgc_ref.data();

            fgp.type_ = film_grain_type::H274;
            let mut h274 = AVFilmGrainH274Params::default();

            fgp.seed = seed as u64;
            fgp.width = frame_width;
            fgp.height = frame_height;

            /* H.274 mandates film grain be applied to 4:4:4 frames */
            fgp.subsampling_x = 0;
            fgp.subsampling_y = 0;

            h274.model_id = fgc.model_id;
            if is_vvc(codec_id) || fgc.separate_colour_description_present_flag != 0 {
                fgp.bit_depth_luma = fgc.bit_depth_luma;
                fgp.bit_depth_chroma = fgc.bit_depth_chroma;
                fgp.color_range = fgc.full_range + 1;
                fgp.color_primaries = fgc.color_primaries;
                fgp.color_trc = fgc.transfer_characteristics;
                fgp.color_space = fgc.matrix_coeffs;
            } else {
                fgp.bit_depth_luma = bit_depth_luma as i32;
                fgp.bit_depth_chroma = bit_depth_chroma as i32;
                if vui.video_signal_type_present_flag != 0 {
                    fgp.color_range = vui.video_full_range_flag + 1;
                }
                if vui.colour_description_present_flag != 0 {
                    fgp.color_primaries = vui.colour_primaries;
                    fgp.color_trc = vui.transfer_characteristics;
                    fgp.color_space = vui.matrix_coeffs;
                }
            }
            h274.blending_mode_id = fgc.blending_mode_id;
            h274.log2_scale_factor = fgc.log2_scale_factor;

            h274.component_model_present = fgc.comp_model_present_flag;
            h274.num_intensity_intervals = fgc.num_intensity_intervals;
            h274.num_model_values = fgc.num_model_values;
            h274.intensity_interval_lower_bound = fgc.intensity_interval_lower_bound;
            h274.intensity_interval_upper_bound = fgc.intensity_interval_upper_bound;
            h274.comp_model_value = fgc.comp_model_value;

            fgp.codec = AVFilmGrainCodecParams::H274(h274);
            fgp.write_to(fgp_sd.buf.make_mut());

            // C mutates fgc->present in place; safe Rust uses copy-on-write
            // when the refstruct is shared (documented limit).
            let new_present = if is_h264(codec_id) {
                i32::from(fgc.repetition_period != 0)
            } else {
                fgc.persistence_flag
            };
            if let Some(fgc) = &mut sei.film_grain_characteristics {
                if let Some(d) = fgc.data_mut() {
                    d.present = new_present;
                } else {
                    let mut copy = fgc.data().clone();
                    copy.present = new_present;
                    let mut fresh =
                        alloc_or_enomem!(av_refstruct_allocz::<H2645SEIFilmGrainCharacteristics>());
                    if let Some(d) = fresh.data_mut() {
                        *d = copy;
                    }
                    *fgc = fresh;
                }
            }
        }
    }

    // Documented limit: ff_aom_attach_film_grain_sets() (aom_film_grain.c) is
    // not ported; the AFGS1 sets are never populated, so this is a no-op.
    // #if CONFIG_HEVC_SEI
    // ret = ff_aom_attach_film_grain_sets(&itut_t35->aom_film_grain, frame);
    // if (ret < 0) return ret;
    // #endif

    0
}

/// `ff_h2645_sei_to_context()` (`h2645_sei.c`).
///
/// Attaches the decoded SEI metadata to the codec context's decoded side data.
///
/// The C reads/writes `avctx->decoded_side_data` / `avctx->nb_decoded_side_data`,
/// which the local `AVCodecContext` does not model; the array is passed
/// explicitly as `decoded_side_data` (documented limit).
pub fn ff_h2645_sei_to_context(
    avctx: &AVCodecContext,
    sei: &mut H2645SEI,
    decoded_side_data: &mut Vec<AVFrameSideData>,
) -> i32 {
    h2645_sei_to_side_data(avctx, sei, decoded_side_data)
}

/// `ff_h2645_sei_reset()` (`h2645_sei.c`).
pub fn ff_h2645_sei_reset(s: &mut H2645SEI) {
    for i in 0..s.unregistered.nb_buf_ref {
        av_buffer_unref(&mut s.unregistered.buf_ref[i]);
    }
    s.unregistered.nb_buf_ref = 0;
    s.unregistered.buf_ref.clear(); // av_freep(&s->unregistered.buf_ref)
    ff_itut_t35_unref(&mut s.itut_t35);
    s.ambient_viewing_environment.present = 0;
    s.mastering_display.present = 0;
    s.content_light.present = 0;

    av_refstruct_unref(&mut s.film_grain_characteristics);
}

// ---------------------------------------------------------------------------
// Unit tests (run with `cargo test -p rustmpeg-codecs-video --lib h2645_sei`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::bytestream::GetByteContext;
    use rustmpeg_bitstream::reader::GetBitContext;

    /// Mastering display colour volume payload (24 bytes): r=(13250,34500),
    /// g=(7500,3000), b=(3400,1600), wp=(15635,16450), max=10000000, min=50.
    const MASTERING: [u8; 24] = [
        0x33, 0xC2, 0x86, 0xC4, 0x1D, 0x4C, 0x0B, 0xB8, 0x0D, 0x48, 0x06, 0x40, 0x3D, 0x13, 0x40,
        0x42, 0x00, 0x98, 0x96, 0x80, 0x00, 0x00, 0x00, 0x32,
    ];

    fn decode(type_: i32, payload: &[u8]) -> (i32, H2645SEI) {
        let mut sei = H2645SEI::default();
        let mut gb = GetBitContext::init_get_bits(payload);
        let mut gbyte = GetByteContext::init(payload);
        let ret = ff_h2645_sei_message_decode(
            &mut sei,
            type_,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        );
        (ret, sei)
    }

    #[test]
    fn h2645_sei_message_decode_mastering_display() {
        let (ret, sei) = decode(SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME, &MASTERING);
        assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
        let md = &sei.mastering_display;
        assert_eq!(md.present, 2);
        assert_eq!(md.display_primaries, [[13250, 34500], [7500, 3000], [3400, 1600]]);
        assert_eq!(md.white_point, [15635, 16450]);
        assert_eq!(md.max_luminance, 10000000);
        assert_eq!(md.min_luminance, 50);
    }

    #[test]
    fn h2645_sei_message_decode_ambient_errors() {
        // illuminance == 0 -> AVERROR_INVALIDDATA.
        let (ret, sei) = decode(
            SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
            &[0x00, 0x00, 0x00, 0x00, 0x3D, 0x13, 0x40, 0x42],
        );
        assert_eq!(ret, AVERROR_INVALIDDATA);
        assert_eq!(sei.ambient_viewing_environment.present, 0);
    }

    #[test]
    fn h2645_sei_message_decode_unhandled() {
        let (ret, _) = decode(0, &[0x80]);
        assert_eq!(ret, FF_H2645_SEI_MESSAGE_UNHANDLED);
    }

    #[test]
    fn h2645_sei_reset_clears_state() {
        let mut sei = H2645SEI::default();
        sei.mastering_display.present = 2;
        sei.content_light.present = 2;
        sei.ambient_viewing_environment.present = 1;
        // A 16-byte unregistered payload (the minimum accepted size).
        let payload = [0u8; 16];
        let mut gb = GetBitContext::init_get_bits(&payload);
        let mut gbyte = GetByteContext::init(&payload);
        let ret = ff_h2645_sei_message_decode(
            &mut sei,
            SEI_TYPE_USER_DATA_UNREGISTERED,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        );
        assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
        assert_eq!(sei.unregistered.nb_buf_ref, 1);
        ff_h2645_sei_reset(&mut sei);
        assert_eq!(sei.unregistered.nb_buf_ref, 0);
        assert_eq!(sei.mastering_display.present, 0);
        assert_eq!(sei.content_light.present, 0);
        assert_eq!(sei.ambient_viewing_environment.present, 0);
    }
}
