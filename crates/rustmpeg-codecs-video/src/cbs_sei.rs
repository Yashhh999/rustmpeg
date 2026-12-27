//! `libavcodec/cbs_sei.c` + `libavcodec/cbs_sei_syntax_template.c` +
//! `libavcodec/cbs_sei.h` — the codec-independent SEI (Supplemental
//! Enhancement Information) layer (FFmpeg release/9.1), ported literally.
//!
//! # Scope
//!
//! This is the canonical port of the shared SEI layer used by the H.264,
//! H.265 and H.266 CBS modules.  It provides:
//!
//! * The `SEIRaw*` decomposed structures (`cbs_sei.h`): the common payload
//!   types (filler, user-data registered/unregistered, frame-packing,
//!   decoded-picture-hash, mastering-display, content-light-level,
//!   alternative-transfer, ambient-viewing) and the H.274 payload types
//!   (film-grain, display-orientation, frame-field-info).
//! * The `SEIMessageTypeDescriptor` table model and [`ff_cbs_sei_find_type`].
//! * The message machinery: [`ff_cbs_sei_read_message`] /
//!   [`ff_cbs_sei_write_message`] / [`ff_cbs_sei_read_message_list`] /
//!   [`ff_cbs_sei_write_message_list`] (the `cbs_sei_syntax_template.c`
//!   `FUNC(message)` / `FUNC(message_list)` instantiations).
//! * The message-list management: [`ff_cbs_sei_alloc_message_payload`],
//!   [`ff_cbs_sei_list_add`], [`ff_cbs_sei_free_message_list`],
//!   [`ff_cbs_sei_add_message`], [`ff_cbs_sei_find_message`],
//!   [`ff_cbs_sei_delete_message_type`].
//! * The codec-dependent unit helpers `cbs_sei_get_unit` /
//!   `cbs_sei_get_message_list` (static in C).
//!
//! The H.264/H.265/H.266-specific SEI payload syntax (buffering-period,
//! picture-timing, pan-scan-rect, recovery-point, the codec-specific
//! film-grain/display-orientation, active-parameter-sets, time-code,
//! alpha-channel-info, 3D-reference-displays-info, ...) lives in
//! `cbs_h264.c` / `cbs_h265.c` / `cbs_h266.c` in FFmpeg and is *not*
//! reproduced here: those payloads require the codec's SPS/PPS context
//! (`CodedBitstreamH264Context` / `CodedBitstreamH265Context`).  The
//! codec-specific type tables (`ff_cbs_sei_h264_types` /
//! `ff_cbs_sei_h265_types`) are modelled by [`FF_CBS_SEI_H264_TYPES`] /
//! [`FF_CBS_SEI_H265_TYPES`] with their correct type numbers, prefix/suffix
//! flags and payload sizes; reading or writing those payloads returns
//! `AVERROR_ENOSYS` (see [`SEIRawPayload::Unsupported`]).  The common and
//! H.274 tables are fully functional.
//!
//! # Rust mapping
//!
//! * The generic CBS types are the crate's canonical [`cbs`] ones:
//!   [`CodedBitstreamContext`], [`CodedBitstreamFragment`],
//!   [`CodedBitstreamUnit`].  `ctx->codec->codec_id` is read through the
//!   `CodedBitstreamType` vtable; `ctx->priv_data` is downcast to the
//!   local [`CodedBitstreamH2645Context`] (the `nb_sei_messages` counter,
//!   exactly as C casts `ctx->priv_data` to `CodedBitstreamH2645Context *`).
//! * `void *payload` / `void *payload_ref` become the owned
//!   [`SEIRawPayload`] enum (the C payload is a heap pointer; the enum
//!   variant is the heap object).  `uint8_t *extension_data` becomes
//!   `Option<Vec<u8>>`.  `SEIRawMessageList` keeps `messages` (a `Vec` whose
//!   `len` is `nb_messages`) plus the C `nb_messages_allocated` growth
//!   counter so the geometric `2*old+1` allocation is observable.
//! * The C `SEIMessageTypeDescriptor.read` / `.write` function pointers are
//!   replaced by dispatch on the [`SEIRawPayload`] variant (the crate
//!   convention, see `cbs_h265`); the descriptor keeps `type`, `prefix`,
//!   `suffix`, `size`.
//! * The fixed-width `u`/`ub`/`ubs`/`us`/`xi`/`ibs`/`is`/`flag`/`fixed`
//!   syntax elements call [`cbs::ff_cbs_read_unsigned`] /
//!   [`cbs::ff_cbs_read_signed`] / the write counterparts directly.  The
//!   Golomb `ue`/`se` elements call [`cbs_h2645::ff_cbs_read_ue_golomb`] /
//!   [`cbs_h2645::ff_cbs_read_se_golomb`] / the write counterparts; those
//!   helpers take the `cbs_h2645` logging-only context, so a throwaway
//!   [`cbs_h2645::CodedBitstreamContext`] view is built per call (the
//!   helpers ignore the context entirely — see `cbs_h2645`).
//! * `allocate(name, size)` (READ) becomes a `Vec<u8>` of the logical
//!   payload length (the C `AV_INPUT_BUFFER_PADDING_SIZE` zero tail is not
//!   represented; the checked bit readers zero-fill past the end).  For
//!   user-data the C allocates the whole payload then advances the data
//!   pointer past the country-code / UUID prefix; the stored view is the
//!   payload *after* the prefix (bit-identical bytes).  WRITE `allocate`
//!   becomes the C NULL check (`must be set for writing`).
//! * `more_rbsp_data` is [`cbs_h2645::ff_cbs_h2645_read_more_rbsp_data`];
//!   `bit_position` / `byte_alignment` are `get_bits_count` /
//!   `put_bits_count` (mod 8).
//!
//! # Documented limits (forced by safe Rust / the crate type model)
//!
//! * The crate forbids `unsafe` (`lib.rs`), so the C pointer arithmetic
//!   (`unit->content` casts, `memcpy` of the raw SEI header) is expressed
//!   with `Any` downcasts and struct construction.
//! * `av_assert0` aborts are `assert!` / `debug_assert!` panics.
//! * `AVERROR(ENOMEM)` from allocation is not modellable (`Vec` aborts on
//!   OOM); [`ff_cbs_sei_list_add`] uses `try_reserve_exact` to return
//!   `AVERROR(ENOMEM)` like C's `av_realloc_array`.
//! * `nb_sei_messages` lives in `ctx.priv_data` (a [`CodedBitstreamH2645Context`]);
//!   the context must be set up with that private data for the message-list
//!   *read* path (C requires it too).  When it is absent the
//!   `MAX_FRAGMENT_SEI_MESSAGES` guard is skipped (logged).
//! * Codec-specific payload decomposition returns `AVERROR_ENOSYS` (see the
//!   module docs); the common and H.274 payloads are fully functional.
//! * The `payload_ref` RefStruct is not modelled separately: ownership is
//!   carried by the [`SEIRawPayload`] enum value (the C `payload` pointer
//!   aliases `payload_ref`).
//!
//! # Traps
//!
//! * `ff_cbs_sei_read_message` computes `bits_left = 8 * payload_size -
//!   bits_written` in `size_t`; when `bits_written > 8 * payload_size` (the
//!   `byte_alignment || extension_present` short-circuit) this underflows.
//!   The port uses `wrapping_sub` and clamps the peek to 8 bits, matching
//!   C's `FFMIN(bits_left, 8)` and the checked reader.
//! * `ff_cbs_sei_read_message_list` builds a sub-`GetBitContext` over the
//!   payload bytes (`init_get_bits(&payload_gbc, rw->buffer,
//!   get_bits_count + 8*payload_size)` then `skip_bits_long`).  The payload
//!   is byte-aligned, so a `GetBitContext` over the `payload_size`-byte
//!   slice is bit-exact (the same reasoning as `cbs_h264`).
//! * `ff_cbs_sei_write_message_list` writes every message *twice* to discover
//!   its size: the first pass is untraced (`trace_enable = 0`), the second
//!   is traced.  C restores `trace_enable` inside the two-iteration loop, so
//!   the second pass runs with tracing re-enabled; the port reproduces this
//!   exactly.  `PutBitContext` owns its buffer, so the C `*rw = start_state`
//!   struct copy becomes a `clone` + reassignment.
//! * `ff_cbs_sei_list_add` reproduces C's geometric growth:
//!   `nb_messages_allocated` goes 0 → 1 → 3 → 7 → 15 … (`2*old + 1`).
//! * `ff_cbs_sei_find_message` iterates units and messages and compares the
//!   `SEIRawMessage *iter` by pointer identity; the port returns
//!   `(unit_index, message_index)` and compares indices (the same
//!   semantics, see `cbs_h265`).
//! * `cbs_sei_delete_message` memmoves the tail left by one; the port uses
//!   `Vec::remove`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::module_name_repetitions
)]

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_H266};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::log::{AV_LOG_ERROR, av_log};

use crate::cbs::{
    self, CbsContent, CodedBitstreamContext, CodedBitstreamFragment, CodedBitstreamUnit,
};
use crate::cbs_h2645;

/// `AVERROR(ENOMEM)` — POSIX `ENOMEM` is 12.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)` — POSIX `EINVAL` is 22.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOENT)` — POSIX `ENOENT` is 2.
pub const AVERROR_ENOENT: i32 = averror(2);
/// `AVERROR(ENOSYS)` — POSIX `ENOSYS` is 38.
pub const AVERROR_ENOSYS: i32 = averror(38);

/// `MAX_FRAGMENT_SEI_MESSAGES` (cbs_sei.c).
pub const MAX_FRAGMENT_SEI_MESSAGES: i32 = 1024;

// ---------------------------------------------------------------------------
// libavcodec/sei.h — payload type codes (common namespace)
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
pub const SEI_TYPE_FRAME_FIELD_INFO: i32 = 168;
pub const SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO: i32 = 176;

// ---------------------------------------------------------------------------
// libavcodec/h264.h, hevc/hevc.h, vvc.h — NAL unit type codes
// ---------------------------------------------------------------------------

pub const H264_NAL_IDR_SLICE: u32 = 5;
pub const H264_NAL_SEI: u32 = 6;

pub const HEVC_NAL_RSV_VCL31: u32 = 31;
pub const HEVC_NAL_SEI_PREFIX: u32 = 39;
pub const HEVC_NAL_SEI_SUFFIX: u32 = 40;

pub const VVC_RSV_IRAP_11: u32 = 11;
pub const VVC_PREFIX_SEI_NUT: u32 = 23;
pub const VVC_SUFFIX_SEI_NUT: u32 = 24;

// ---------------------------------------------------------------------------
// cbs_internal.h — MAX_*_BITS helpers (local copies, see cbs.rs)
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

/// `ff_ctz` (libavutil/intmath.h) — count trailing zeros of a u32.
#[inline]
fn ctz32(v: u32) -> u32 {
    v.trailing_zeros()
}

/// `ctx->codec->codec_id` (0 when no codec is installed).
#[inline]
fn ctx_codec_id(ctx: &CodedBitstreamContext) -> i32 {
    ctx.codec.map_or(0, |c| c.codec_id())
}

/// `CHECK(call)` (cbs_sei.c).
macro_rules! check {
    ($e:expr) => {{
        let err = $e;
        if err < 0 {
            return err;
        }
    }};
}

// ---------------------------------------------------------------------------
// cbs_sei.h — SEIRaw* decomposed structures (common payload types)
// ---------------------------------------------------------------------------

/// `SEIRawFillerPayload`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawFillerPayload {
    pub payload_size: u32,
}

/// `SEIRawUserDataRegistered`.  C `uint8_t *data` / `data_ref` become the
/// owned `data` view (the payload bytes after the country-code prefix).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataRegistered {
    pub itu_t_t35_country_code: u8,
    pub itu_t_t35_country_code_extension_byte: u8,
    pub data: Vec<u8>,
    pub data_length: usize,
}

/// `SEIRawUserDataUnregistered`.  C `uint8_t *data` / `data_ref` become the
/// owned `data` view (the payload bytes after the 16-byte UUID).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataUnregistered {
    pub uuid_iso_iec_11578: [u8; 16],
    pub data: Vec<u8>,
    pub data_length: usize,
}

/// `SEIRawFramePackingArrangement`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

/// `SEIRawDecodedPictureHash`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawDecodedPictureHash {
    pub dph_sei_hash_type: u8,
    pub dph_sei_single_component_flag: u8,
    pub dph_sei_picture_md5: [[u8; 16]; 3],
    pub dph_sei_picture_crc: [u16; 3],
    pub dph_sei_picture_checksum: [u32; 3],
    pub dph_sei_reserved_zero_7bits: u8,
}

/// `SEIRawMasteringDisplayColourVolume`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawMasteringDisplayColourVolume {
    pub display_primaries_x: [u16; 3],
    pub display_primaries_y: [u16; 3],
    pub white_point_x: u16,
    pub white_point_y: u16,
    pub max_display_mastering_luminance: u32,
    pub min_display_mastering_luminance: u32,
}

/// `SEIRawContentLightLevelInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawContentLightLevelInfo {
    pub max_content_light_level: u16,
    pub max_pic_average_light_level: u16,
}

/// `SEIRawAlternativeTransferCharacteristics`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawAlternativeTransferCharacteristics {
    pub preferred_transfer_characteristics: u8,
}

/// `SEIRawAmbientViewingEnvironment`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawAmbientViewingEnvironment {
    pub ambient_illuminance: u32,
    pub ambient_light_x: u16,
    pub ambient_light_y: u16,
}

/// `SEIRawFilmGrainCharacteristics` (the H.274 common form).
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

impl Default for SEIRawFilmGrainCharacteristics {
    fn default() -> Self {
        Self {
            fg_characteristics_cancel_flag: 0,
            fg_model_id: 0,
            fg_separate_colour_description_present_flag: 0,
            fg_bit_depth_luma_minus8: 0,
            fg_bit_depth_chroma_minus8: 0,
            fg_full_range_flag: 0,
            fg_colour_primaries: 0,
            fg_transfer_characteristics: 0,
            fg_matrix_coeffs: 0,
            fg_blending_mode_id: 0,
            fg_log2_scale_factor: 0,
            fg_comp_model_present_flag: [0; 3],
            fg_num_intensity_intervals_minus1: [0; 3],
            fg_num_model_values_minus1: [0; 3],
            fg_intensity_interval_lower_bound: [[0; 256]; 3],
            fg_intensity_interval_upper_bound: [[0; 256]; 3],
            fg_comp_model_value: [[[0; 6]; 256]; 3],
            fg_characteristics_persistence_flag: 0,
        }
    }
}

/// `SEIRawDisplayOrientation` (the H.274 common form).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawDisplayOrientation {
    pub display_orientation_cancel_flag: u8,
    pub display_orientation_persistence_flag: u8,
    pub display_orientation_transform_type: u8,
    pub display_orientation_reserved_zero_3bits: u8,
}

/// `SEIRawFrameFieldInformation` (the H.274 common form).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

// ---------------------------------------------------------------------------
// cbs_sei.h — codec-dependent NAL headers + raw SEI containers
// ---------------------------------------------------------------------------

/// `H264RawNALUnitHeader` (cbs_h264.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H264RawNALUnitHeader {
    pub nal_ref_idc: u8,
    pub nal_unit_type: u8,
    pub svc_extension_flag: u8,
    pub avc_3d_extension_flag: u8,
}

/// `H265RawNALUnitHeader` (cbs_h265.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H265RawNALUnitHeader {
    pub nal_unit_type: u8,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

/// `H266RawNALUnitHeader` (cbs_h266.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H266RawNALUnitHeader {
    pub nuh_layer_id: u8,
    pub nal_unit_type: u8,
    pub nuh_temporal_id_plus1: u8,
    pub nuh_reserved_zero_bit: u8,
}

/// `H264RawSEI` (cbs_h264.h): the NAL header plus the message list.
#[derive(Debug, Clone, Default)]
pub struct H264RawSEI {
    pub nal_unit_header: H264RawNALUnitHeader,
    pub message_list: SEIRawMessageList,
}

/// `H265RawSEI` (cbs_h265.h).
#[derive(Debug, Clone, Default)]
pub struct H265RawSEI {
    pub nal_unit_header: H265RawNALUnitHeader,
    pub message_list: SEIRawMessageList,
}

/// `H266RawSEI` (cbs_h266.h).
#[derive(Debug, Clone, Default)]
pub struct H266RawSEI {
    pub nal_unit_header: H266RawNALUnitHeader,
    pub message_list: SEIRawMessageList,
}

// ---------------------------------------------------------------------------
// cbs_sei.h — SEIMessageState / SEIRawMessage / SEIRawMessageList /
//             SEIMessageTypeDescriptor
// ---------------------------------------------------------------------------

/// `SEIMessageState` (cbs_sei.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIMessageState {
    pub payload_type: u32,
    pub payload_size: u32,
    pub extension_present: u8,
}

/// Decomposed payload of an SEI message (the C `void *payload`).  The
/// variant is selected by the payload type (see [`ff_cbs_sei_find_type`]);
/// `Unknown` holds the raw bytes of a payload type with no descriptor.
///
/// `Unsupported` marks a codec-specific payload type (H.264/H.265 buffering
/// period, picture timing, ...) whose bitstream syntax lives in
/// `cbs_h264.c` / `cbs_h265.c` and is not decomposed by this module; reading
/// or writing it returns `AVERROR_ENOSYS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SEIRawPayload {
    /// Raw bytes of a payload type with no descriptor.
    Unknown(Vec<u8>),
    /// Codec-specific payload type that this module does not decompose.
    Unsupported,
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
    // H.274 (cbs_sei_h274_types).
    FilmGrainCharacteristics(SEIRawFilmGrainCharacteristics),
    DisplayOrientation(SEIRawDisplayOrientation),
    FrameFieldInformation(SEIRawFrameFieldInformation),
}

impl Default for SEIRawPayload {
    fn default() -> Self {
        SEIRawPayload::Unknown(Vec::new())
    }
}

/// `SEIRawMessage` (cbs_sei.h).  C `void *payload` / `payload_ref` become the
/// owned [`SEIRawPayload`]; `extension_data` is the optional extension bytes.
#[derive(Debug, Clone, Default)]
pub struct SEIRawMessage {
    pub payload_type: u32,
    pub payload_size: u32,
    pub payload: SEIRawPayload,
    pub extension_data: Option<Vec<u8>>,
    pub extension_bit_length: usize,
}

/// `SEIRawMessageList` (cbs_sei.h).  `messages.len()` is `nb_messages`;
/// `nb_messages_allocated` tracks the C geometric growth (see the module
/// docs).
#[derive(Debug, Clone, Default)]
pub struct SEIRawMessageList {
    pub messages: Vec<SEIRawMessage>,
    pub nb_messages_allocated: i32,
}

/// `SEIMessageTypeDescriptor` (cbs_sei.h).  The C `read` / `write` function
/// pointers are replaced by dispatch on the [`SEIRawPayload`] variant; the
/// descriptor keeps the metadata (`type`, `prefix`, `suffix`, `size`).
#[derive(Debug, Clone, Copy)]
pub struct SEIMessageTypeDescriptor {
    /// Payload type (`-1` terminates a C table; the Rust slices exclude it).
    pub type_: i32,
    /// Valid in a prefix SEI NAL unit (always for H.264).
    pub prefix: u8,
    /// Valid in a suffix SEI NAL unit (never for H.264).
    pub suffix: u8,
    /// Size of the decomposed structure (informational; the Rust constructor
    /// allocates the concrete type).
    pub size: usize,
}

/// `CodedBitstreamH2645Context` (cbs_h2645.h) — the `nb_sei_messages`
/// counter is the only field `cbs_sei.c` observes through `ctx->priv_data`.
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamH2645Context {
    pub nb_sei_messages: i32,
}

// ---------------------------------------------------------------------------
// Bit-level read/write helpers.
//
// The fixed-width elements call the canonical cbs.rs readers/writers (which
// take the generic CodedBitstreamContext).  The Golomb elements call the
// cbs_h2645 helpers, which take their own logging-only context; a throwaway
// view is built per call (the helpers ignore it — see cbs_h2645).
// ---------------------------------------------------------------------------

/// Build the throwaway `cbs_h2645` context for a Golomb helper call.
#[inline]
fn h2645_ctx(ctx: &CodedBitstreamContext) -> cbs_h2645::CodedBitstreamContext {
    cbs_h2645::CodedBitstreamContext::new(ctx_codec_id(ctx))
}

#[inline]
fn rd_u(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    cbs::ff_cbs_read_unsigned(ctx, gbc, width, name, subs, write_to, range_min, range_max)
}

#[inline]
fn rd_u8(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    write_to: &mut u8,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let mut value = 0u32;
    let err = cbs::ff_cbs_read_unsigned(ctx, gbc, width, name, subs, &mut value, range_min, range_max);
    if err < 0 {
        return err;
    }
    *write_to = value as u8;
    0
}

#[inline]
fn rd_u16(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    write_to: &mut u16,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let mut value = 0u32;
    let err = cbs::ff_cbs_read_unsigned(ctx, gbc, width, name, subs, &mut value, range_min, range_max);
    if err < 0 {
        return err;
    }
    *write_to = value as u16;
    0
}

#[inline]
fn rd_i(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    write_to: &mut i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    cbs::ff_cbs_read_signed(ctx, gbc, width, name, subs, write_to, range_min, range_max)
}

#[inline]
fn rd_ue(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    name: &str,
    subs: Option<&[i32]>,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let hctx = h2645_ctx(ctx);
    cbs_h2645::ff_cbs_read_ue_golomb(&hctx, gbc, name, subs, write_to, range_min, range_max)
}

#[inline]
fn rd_se(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    name: &str,
    subs: Option<&[i32]>,
    write_to: &mut i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    let hctx = h2645_ctx(ctx);
    cbs_h2645::ff_cbs_read_se_golomb(&hctx, gbc, name, subs, write_to, range_min, range_max)
}

#[inline]
fn wr_u(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    cbs::ff_cbs_write_unsigned(ctx, pbc, width, name, subs, value, range_min, range_max)
}

#[inline]
fn wr_u8(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    value: u8,
    range_min: u32,
    range_max: u32,
) -> i32 {
    cbs::ff_cbs_write_unsigned(ctx, pbc, width, name, subs, value as u32, range_min, range_max)
}

#[inline]
fn wr_u16(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    value: u16,
    range_min: u32,
    range_max: u32,
) -> i32 {
    cbs::ff_cbs_write_unsigned(ctx, pbc, width, name, subs, value as u32, range_min, range_max)
}

#[inline]
fn wr_i(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    subs: Option<&[i32]>,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    cbs::ff_cbs_write_signed(ctx, pbc, width, name, subs, value, range_min, range_max)
}

#[inline]
fn wr_ue(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    name: &str,
    subs: Option<&[i32]>,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let hctx = h2645_ctx(ctx);
    cbs_h2645::ff_cbs_write_ue_golomb(&hctx, pbc, name, subs, value, range_min, range_max)
}

#[inline]
fn wr_se(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    name: &str,
    subs: Option<&[i32]>,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    let hctx = h2645_ctx(ctx);
    cbs_h2645::ff_cbs_write_se_golomb(&hctx, pbc, name, subs, value, range_min, range_max)
}

// ---------------------------------------------------------------------------
// cbs_sei_syntax_template.c — SEI payload syntax (common + H.274 types).
//
// Each payload has a read and a write function, exactly like the C template
// instantiated for READ and WRITE.  The C macros map to the helpers above:
//   u(width,name,min,max)  -> rd_u / wr_u   (current->name)
//   ub(width,name)         -> rd_u8/rd_u16 / wr_u8/wr_u16 (range [0, 2^w-1])
//   ue(name,min,max)       -> rd_ue / wr_ue
//   i(width,name,min,max)  -> rd_i / wr_i
//   se(name,min,max)       -> rd_se / wr_se
//   flag(name)             -> u(1,name,0,1)
//   fixed(width,name,value)-> u(width,name,value,value)
// ---------------------------------------------------------------------------

/// `SEI_FUNC(filler_payload)` — read.
pub fn ff_cbs_sei_read_filler_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Filler Payload");
    current.payload_size = state.payload_size;
    for _ in 0..current.payload_size {
        let mut fixed_value = 0u32;
        check!(rd_u(ctx, rw, 8, "ff_byte", None, &mut fixed_value, 0xff, 0xff));
    }
    0
}

/// `SEI_FUNC(filler_payload)` — write.
pub fn ff_cbs_sei_write_filler_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFillerPayload,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Filler Payload");
    for _ in 0..current.payload_size {
        check!(wr_u(ctx, rw, 8, "ff_byte", None, 0xff, 0xff, 0xff));
    }
    0
}

/// `SEI_FUNC(user_data_registered)` — read.
pub fn ff_cbs_sei_read_user_data_registered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "User Data Registered ITU-T T.35");

    check!(rd_u8(ctx, rw, 8, "itu_t_t35_country_code", None, &mut current.itu_t_t35_country_code, 0x00, 0xff));
    let mut i: usize;
    if current.itu_t_t35_country_code != 0xff {
        i = 1;
    } else {
        check!(rd_u8(ctx, rw, 8, "itu_t_t35_country_code_extension_byte", None, &mut current.itu_t_t35_country_code_extension_byte, 0x00, 0xff));
        i = 2;
    }

    if state.payload_size < i as u32 {
        av_log(None, AV_LOG_ERROR, "Invalid SEI user data registered payload.\n");
        return AVERROR_INVALIDDATA;
    }
    current.data_length = (state.payload_size - i as u32) as usize;
    // allocate(current->data_ref, state->payload_size); current->data =
    // current->data_ref; then advance past the country-code bytes.  The
    // stored view is the payload after the prefix.
    current.data = vec![0u8; current.data_length];

    for j in 0..current.data_length {
        let mut value = 0u8;
        check!(rd_u8(ctx, rw, 8, "itu_t_t35_payload_byte[]", Some(&[1, (i + j) as i32]), &mut value, 0x00, 0xff));
        current.data[j] = value;
    }
    0
}

/// `SEI_FUNC(user_data_registered)` — write.
pub fn ff_cbs_sei_write_user_data_registered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawUserDataRegistered,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "User Data Registered ITU-T T.35");

    check!(wr_u8(ctx, rw, 8, "itu_t_t35_country_code", None, current.itu_t_t35_country_code, 0x00, 0xff));
    let mut i: usize;
    if current.itu_t_t35_country_code != 0xff {
        i = 1;
    } else {
        check!(wr_u8(ctx, rw, 8, "itu_t_t35_country_code_extension_byte", None, current.itu_t_t35_country_code_extension_byte, 0x00, 0xff));
        i = 2;
    }

    // allocate(current->data, current->data_length): NULL check.
    if current.data.len() < current.data_length {
        av_log(None, AV_LOG_ERROR, "data must be set for writing.\n");
        return AVERROR_INVALIDDATA;
    }
    for j in 0..current.data_length {
        check!(wr_u8(ctx, rw, 8, "itu_t_t35_payload_byte[]", Some(&[1, (i + j) as i32]), current.data[j], 0x00, 0xff));
    }
    0
}

/// `SEI_FUNC(user_data_unregistered)` — read.
pub fn ff_cbs_sei_read_user_data_unregistered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "User Data Unregistered");

    if state.payload_size < 16 {
        av_log(None, AV_LOG_ERROR, "Invalid SEI user data unregistered payload.\n");
        return AVERROR_INVALIDDATA;
    }
    current.data_length = (state.payload_size - 16) as usize;

    for i in 0..16usize {
        let mut value = 0u8;
        check!(rd_u8(ctx, rw, 8, "uuid_iso_iec_11578[i]", Some(&[1, i as i32]), &mut value, 0x00, 0xff));
        current.uuid_iso_iec_11578[i] = value;
    }

    // allocate(current->data_ref, state->payload_size) + memcpy of the UUID
    // + data = data_ref + 16: the stored view is the payload after the UUID.
    current.data = vec![0u8; current.data_length];

    for i in 0..current.data_length {
        let mut value = 0u8;
        check!(rd_u8(ctx, rw, 8, "user_data_payload_byte[i]", Some(&[1, i as i32]), &mut value, 0x00, 0xff));
        current.data[i] = value;
    }
    0
}

/// `SEI_FUNC(user_data_unregistered)` — write.
pub fn ff_cbs_sei_write_user_data_unregistered(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawUserDataUnregistered,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "User Data Unregistered");

    for i in 0..16usize {
        check!(wr_u8(ctx, rw, 8, "uuid_iso_iec_11578[i]", Some(&[1, i as i32]), current.uuid_iso_iec_11578[i], 0x00, 0xff));
    }

    // allocate(current->data, current->data_length): NULL check.
    if current.data.len() < current.data_length {
        av_log(None, AV_LOG_ERROR, "data must be set for writing.\n");
        return AVERROR_INVALIDDATA;
    }
    for i in 0..current.data_length {
        check!(wr_u8(ctx, rw, 8, "user_data_payload_byte[i]", Some(&[1, i as i32]), current.data[i], 0x00, 0xff));
    }
    0
}

/// `SEI_FUNC(frame_packing_arrangement)` — read.
pub fn ff_cbs_sei_read_frame_packing_arrangement(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawFramePackingArrangement,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Frame Packing Arrangement");

    check!(rd_ue(ctx, rw, "fp_arrangement_id", None, &mut current.fp_arrangement_id, 0, max_uint_bits(31) as u32));
    check!(rd_u8(ctx, rw, 1, "fp_arrangement_cancel_flag", None, &mut current.fp_arrangement_cancel_flag, 0, 1));
    if current.fp_arrangement_cancel_flag == 0 {
        check!(rd_u8(ctx, rw, 7, "fp_arrangement_type", None, &mut current.fp_arrangement_type, 3, 5));
        check!(rd_u8(ctx, rw, 1, "fp_quincunx_sampling_flag", None, &mut current.fp_quincunx_sampling_flag, 0, 1));
        check!(rd_u8(ctx, rw, 6, "fp_content_interpretation_type", None, &mut current.fp_content_interpretation_type, 0, 2));
        check!(rd_u8(ctx, rw, 1, "fp_spatial_flipping_flag", None, &mut current.fp_spatial_flipping_flag, 0, 1));
        check!(rd_u8(ctx, rw, 1, "fp_frame0_flipped_flag", None, &mut current.fp_frame0_flipped_flag, 0, 1));
        check!(rd_u8(ctx, rw, 1, "fp_field_views_flag", None, &mut current.fp_field_views_flag, 0, 1));
        check!(rd_u8(ctx, rw, 1, "fp_current_frame_is_frame0_flag", None, &mut current.fp_current_frame_is_frame0_flag, 0, 1));
        check!(rd_u8(ctx, rw, 1, "fp_frame0_self_contained_flag", None, &mut current.fp_frame0_self_contained_flag, 0, 1));
        check!(rd_u8(ctx, rw, 1, "fp_frame1_self_contained_flag", None, &mut current.fp_frame1_self_contained_flag, 0, 1));
        if current.fp_quincunx_sampling_flag == 0 && current.fp_arrangement_type != 5 {
            check!(rd_u8(ctx, rw, 4, "fp_frame0_grid_position_x", None, &mut current.fp_frame0_grid_position_x, 0, 15));
            check!(rd_u8(ctx, rw, 4, "fp_frame0_grid_position_y", None, &mut current.fp_frame0_grid_position_y, 0, 15));
            check!(rd_u8(ctx, rw, 4, "fp_frame1_grid_position_x", None, &mut current.fp_frame1_grid_position_x, 0, 15));
            check!(rd_u8(ctx, rw, 4, "fp_frame1_grid_position_y", None, &mut current.fp_frame1_grid_position_y, 0, 15));
        }
        let mut fixed_value = 0u32;
        check!(rd_u(ctx, rw, 8, "fp_arrangement_reserved_byte", None, &mut fixed_value, 0, 0));
        check!(rd_u8(ctx, rw, 1, "fp_arrangement_persistence_flag", None, &mut current.fp_arrangement_persistence_flag, 0, 1));
    }
    check!(rd_u8(ctx, rw, 1, "fp_upsampled_aspect_ratio_flag", None, &mut current.fp_upsampled_aspect_ratio_flag, 0, 1));
    0
}

/// `SEI_FUNC(frame_packing_arrangement)` — write.
pub fn ff_cbs_sei_write_frame_packing_arrangement(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFramePackingArrangement,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Frame Packing Arrangement");

    check!(wr_ue(ctx, rw, "fp_arrangement_id", None, current.fp_arrangement_id, 0, max_uint_bits(31) as u32));
    check!(wr_u(ctx, rw, 1, "fp_arrangement_cancel_flag", None, current.fp_arrangement_cancel_flag as u32, 0, 1));
    if current.fp_arrangement_cancel_flag == 0 {
        check!(wr_u(ctx, rw, 7, "fp_arrangement_type", None, current.fp_arrangement_type as u32, 3, 5));
        check!(wr_u(ctx, rw, 1, "fp_quincunx_sampling_flag", None, current.fp_quincunx_sampling_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 6, "fp_content_interpretation_type", None, current.fp_content_interpretation_type as u32, 0, 2));
        check!(wr_u(ctx, rw, 1, "fp_spatial_flipping_flag", None, current.fp_spatial_flipping_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "fp_frame0_flipped_flag", None, current.fp_frame0_flipped_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "fp_field_views_flag", None, current.fp_field_views_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "fp_current_frame_is_frame0_flag", None, current.fp_current_frame_is_frame0_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "fp_frame0_self_contained_flag", None, current.fp_frame0_self_contained_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "fp_frame1_self_contained_flag", None, current.fp_frame1_self_contained_flag as u32, 0, 1));
        if current.fp_quincunx_sampling_flag == 0 && current.fp_arrangement_type != 5 {
            check!(wr_u8(ctx, rw, 4, "fp_frame0_grid_position_x", None, current.fp_frame0_grid_position_x, 0, 15));
            check!(wr_u8(ctx, rw, 4, "fp_frame0_grid_position_y", None, current.fp_frame0_grid_position_y, 0, 15));
            check!(wr_u8(ctx, rw, 4, "fp_frame1_grid_position_x", None, current.fp_frame1_grid_position_x, 0, 15));
            check!(wr_u8(ctx, rw, 4, "fp_frame1_grid_position_y", None, current.fp_frame1_grid_position_y, 0, 15));
        }
        check!(wr_u(ctx, rw, 8, "fp_arrangement_reserved_byte", None, 0, 0, 0));
        check!(wr_u(ctx, rw, 1, "fp_arrangement_persistence_flag", None, current.fp_arrangement_persistence_flag as u32, 0, 1));
    }
    check!(wr_u(ctx, rw, 1, "fp_upsampled_aspect_ratio_flag", None, current.fp_upsampled_aspect_ratio_flag as u32, 0, 1));
    0
}

/// `SEI_FUNC(decoded_picture_hash)` — read.
pub fn ff_cbs_sei_read_decoded_picture_hash(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawDecodedPictureHash,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Decoded Picture Hash");

    check!(rd_u8(ctx, rw, 8, "dph_sei_hash_type", None, &mut current.dph_sei_hash_type, 0, 2));
    check!(rd_u8(ctx, rw, 1, "dph_sei_single_component_flag", None, &mut current.dph_sei_single_component_flag, 0, 1));
    check!(rd_u8(ctx, rw, 7, "dph_sei_reserved_zero_7bits", None, &mut current.dph_sei_reserved_zero_7bits, 0, 127));

    let n_components = if current.dph_sei_single_component_flag != 0 { 1 } else { 3 };
    for c_idx in 0..n_components {
        if current.dph_sei_hash_type == 0 {
            for i in 0..16usize {
                let mut value = 0u8;
                check!(rd_u8(ctx, rw, 8, "dph_sei_picture_md5[c_idx][i]", Some(&[2, c_idx as i32, i as i32]), &mut value, 0x00, 0xff));
                current.dph_sei_picture_md5[c_idx][i] = value;
            }
        } else if current.dph_sei_hash_type == 1 {
            let mut value = 0u16;
            check!(rd_u16(ctx, rw, 16, "dph_sei_picture_crc[c_idx]", Some(&[1, c_idx as i32]), &mut value, 0x0000, 0xffff));
            current.dph_sei_picture_crc[c_idx] = value;
        } else if current.dph_sei_hash_type == 2 {
            let mut value = 0u32;
            check!(rd_u(ctx, rw, 32, "dph_sei_picture_checksum[c_idx]", Some(&[1, c_idx as i32]), &mut value, 0x00000000, 0xffffffff));
            current.dph_sei_picture_checksum[c_idx] = value;
        }
    }
    0
}

/// `SEI_FUNC(decoded_picture_hash)` — write.
pub fn ff_cbs_sei_write_decoded_picture_hash(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawDecodedPictureHash,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Decoded Picture Hash");

    check!(wr_u8(ctx, rw, 8, "dph_sei_hash_type", None, current.dph_sei_hash_type, 0, 2));
    check!(wr_u(ctx, rw, 1, "dph_sei_single_component_flag", None, current.dph_sei_single_component_flag as u32, 0, 1));
    check!(wr_u8(ctx, rw, 7, "dph_sei_reserved_zero_7bits", None, current.dph_sei_reserved_zero_7bits, 0, 127));

    let n_components = if current.dph_sei_single_component_flag != 0 { 1 } else { 3 };
    for c_idx in 0..n_components {
        if current.dph_sei_hash_type == 0 {
            for i in 0..16usize {
                check!(wr_u8(ctx, rw, 8, "dph_sei_picture_md5[c_idx][i]", Some(&[2, c_idx as i32, i as i32]), current.dph_sei_picture_md5[c_idx][i], 0x00, 0xff));
            }
        } else if current.dph_sei_hash_type == 1 {
            check!(wr_u16(ctx, rw, 16, "dph_sei_picture_crc[c_idx]", Some(&[1, c_idx as i32]), current.dph_sei_picture_crc[c_idx], 0x0000, 0xffff));
        } else if current.dph_sei_hash_type == 2 {
            check!(wr_u(ctx, rw, 32, "dph_sei_picture_checksum[c_idx]", Some(&[1, c_idx as i32]), current.dph_sei_picture_checksum[c_idx], 0x00000000, 0xffffffff));
        }
    }
    0
}

/// `SEI_FUNC(mastering_display_colour_volume)` — read.
pub fn ff_cbs_sei_read_mastering_display_colour_volume(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawMasteringDisplayColourVolume,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Mastering Display Colour Volume");

    for c in 0..3usize {
        let mut value = 0u16;
        check!(rd_u16(ctx, rw, 16, "display_primaries_x[c]", Some(&[1, c as i32]), &mut value, 0, 65535));
        current.display_primaries_x[c] = value;
        let mut value = 0u16;
        check!(rd_u16(ctx, rw, 16, "display_primaries_y[c]", Some(&[1, c as i32]), &mut value, 0, 65535));
        current.display_primaries_y[c] = value;
    }
    check!(rd_u16(ctx, rw, 16, "white_point_x", None, &mut current.white_point_x, 0, 65535));
    check!(rd_u16(ctx, rw, 16, "white_point_y", None, &mut current.white_point_y, 0, 65535));
    check!(rd_u(ctx, rw, 32, "max_display_mastering_luminance", None, &mut current.max_display_mastering_luminance, 0, u32::MAX));
    check!(rd_u(ctx, rw, 32, "min_display_mastering_luminance", None, &mut current.min_display_mastering_luminance, 0, u32::MAX));
    0
}

/// `SEI_FUNC(mastering_display_colour_volume)` — write.
pub fn ff_cbs_sei_write_mastering_display_colour_volume(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawMasteringDisplayColourVolume,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Mastering Display Colour Volume");

    for c in 0..3usize {
        check!(wr_u16(ctx, rw, 16, "display_primaries_x[c]", Some(&[1, c as i32]), current.display_primaries_x[c], 0, 65535));
        check!(wr_u16(ctx, rw, 16, "display_primaries_y[c]", Some(&[1, c as i32]), current.display_primaries_y[c], 0, 65535));
    }
    check!(wr_u16(ctx, rw, 16, "white_point_x", None, current.white_point_x, 0, 65535));
    check!(wr_u16(ctx, rw, 16, "white_point_y", None, current.white_point_y, 0, 65535));
    check!(wr_u(ctx, rw, 32, "max_display_mastering_luminance", None, current.max_display_mastering_luminance, 0, u32::MAX));
    check!(wr_u(ctx, rw, 32, "min_display_mastering_luminance", None, current.min_display_mastering_luminance, 0, u32::MAX));
    0
}

/// `SEI_FUNC(content_light_level_info)` — read.
pub fn ff_cbs_sei_read_content_light_level_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawContentLightLevelInfo,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Content Light Level Information");

    check!(rd_u16(ctx, rw, 16, "max_content_light_level", None, &mut current.max_content_light_level, 0, 65535));
    check!(rd_u16(ctx, rw, 16, "max_pic_average_light_level", None, &mut current.max_pic_average_light_level, 0, 65535));
    0
}

/// `SEI_FUNC(content_light_level_info)` — write.
pub fn ff_cbs_sei_write_content_light_level_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawContentLightLevelInfo,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Content Light Level Information");

    check!(wr_u16(ctx, rw, 16, "max_content_light_level", None, current.max_content_light_level, 0, 65535));
    check!(wr_u16(ctx, rw, 16, "max_pic_average_light_level", None, current.max_pic_average_light_level, 0, 65535));
    0
}

/// `SEI_FUNC(alternative_transfer_characteristics)` — read.
pub fn ff_cbs_sei_read_alternative_transfer_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawAlternativeTransferCharacteristics,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Alternative Transfer Characteristics");

    check!(rd_u8(ctx, rw, 8, "preferred_transfer_characteristics", None, &mut current.preferred_transfer_characteristics, 0, 255));
    0
}

/// `SEI_FUNC(alternative_transfer_characteristics)` — write.
pub fn ff_cbs_sei_write_alternative_transfer_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawAlternativeTransferCharacteristics,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Alternative Transfer Characteristics");

    check!(wr_u8(ctx, rw, 8, "preferred_transfer_characteristics", None, current.preferred_transfer_characteristics, 0, 255));
    0
}

/// `SEI_FUNC(ambient_viewing_environment)` — read.
pub fn ff_cbs_sei_read_ambient_viewing_environment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawAmbientViewingEnvironment,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Ambient Viewing Environment");

    // static const uint16_t max_ambient_light_value = 50000;
    check!(rd_u(ctx, rw, 32, "ambient_illuminance", None, &mut current.ambient_illuminance, 1, u32::MAX));
    check!(rd_u16(ctx, rw, 16, "ambient_light_x", None, &mut current.ambient_light_x, 0, 50000));
    check!(rd_u16(ctx, rw, 16, "ambient_light_y", None, &mut current.ambient_light_y, 0, 50000));
    0
}

/// `SEI_FUNC(ambient_viewing_environment)` — write.
pub fn ff_cbs_sei_write_ambient_viewing_environment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawAmbientViewingEnvironment,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Ambient Viewing Environment");

    check!(wr_u(ctx, rw, 32, "ambient_illuminance", None, current.ambient_illuminance, 1, u32::MAX));
    check!(wr_u16(ctx, rw, 16, "ambient_light_x", None, current.ambient_light_x, 0, 50000));
    check!(wr_u16(ctx, rw, 16, "ambient_light_y", None, current.ambient_light_y, 0, 50000));
    0
}

/// `SEI_FUNC(film_grain_characteristics)` — read (the H.274 common form).
pub fn ff_cbs_sei_read_film_grain_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawFilmGrainCharacteristics,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Film Grain Characteristics");

    check!(rd_u8(ctx, rw, 1, "fg_characteristics_cancel_flag", None, &mut current.fg_characteristics_cancel_flag, 0, 1));
    if current.fg_characteristics_cancel_flag == 0 {
        let mut film_grain_bit_depth = [0i32; 3];
        check!(rd_u8(ctx, rw, 2, "fg_model_id", None, &mut current.fg_model_id, 0, 1));
        check!(rd_u8(ctx, rw, 1, "fg_separate_colour_description_present_flag", None, &mut current.fg_separate_colour_description_present_flag, 0, 1));
        if current.fg_separate_colour_description_present_flag != 0 {
            check!(rd_u8(ctx, rw, 3, "fg_bit_depth_luma_minus8", None, &mut current.fg_bit_depth_luma_minus8, 0, 7));
            check!(rd_u8(ctx, rw, 3, "fg_bit_depth_chroma_minus8", None, &mut current.fg_bit_depth_chroma_minus8, 0, 7));
            check!(rd_u8(ctx, rw, 1, "fg_full_range_flag", None, &mut current.fg_full_range_flag, 0, 1));
            check!(rd_u8(ctx, rw, 8, "fg_colour_primaries", None, &mut current.fg_colour_primaries, 0, 255));
            check!(rd_u8(ctx, rw, 8, "fg_transfer_characteristics", None, &mut current.fg_transfer_characteristics, 0, 255));
            check!(rd_u8(ctx, rw, 8, "fg_matrix_coeffs", None, &mut current.fg_matrix_coeffs, 0, 255));
        }

        film_grain_bit_depth[0] = current.fg_bit_depth_luma_minus8 as i32 + 8;
        film_grain_bit_depth[1] = current.fg_bit_depth_chroma_minus8 as i32 + 8;
        film_grain_bit_depth[2] = film_grain_bit_depth[1];

        check!(rd_u8(ctx, rw, 2, "fg_blending_mode_id", None, &mut current.fg_blending_mode_id, 0, 1));
        check!(rd_u8(ctx, rw, 4, "fg_log2_scale_factor", None, &mut current.fg_log2_scale_factor, 0, 15));
        for c in 0..3usize {
            check!(rd_u8(ctx, rw, 1, "fg_comp_model_present_flag[c]", Some(&[1, c as i32]), &mut current.fg_comp_model_present_flag[c], 0, 1));
        }

        for c in 0..3usize {
            if current.fg_comp_model_present_flag[c] != 0 {
                check!(rd_u8(ctx, rw, 8, "fg_num_intensity_intervals_minus1[c]", Some(&[1, c as i32]), &mut current.fg_num_intensity_intervals_minus1[c], 0, 255));
                let mut value = 0u32;
                check!(rd_u(ctx, rw, 3, "fg_num_model_values_minus1[c]", Some(&[1, c as i32]), &mut value, 0, 5));
                current.fg_num_model_values_minus1[c] = value as u8;
                for i in 0..=current.fg_num_intensity_intervals_minus1[c] as usize {
                    check!(rd_u8(ctx, rw, 8, "fg_intensity_interval_lower_bound[c][i]", Some(&[2, c as i32, i as i32]), &mut current.fg_intensity_interval_lower_bound[c][i], 0, 255));
                    check!(rd_u8(ctx, rw, 8, "fg_intensity_interval_upper_bound[c][i]", Some(&[2, c as i32, i as i32]), &mut current.fg_intensity_interval_upper_bound[c][i], 0, 255));
                    for j in 0..=current.fg_num_model_values_minus1[c] as usize {
                        let range_min = 0 - current.fg_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1));
                        let range_max = ((1 << film_grain_bit_depth[c]) - 1) - current.fg_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1));
                        let mut value = 0i32;
                        check!(rd_se(ctx, rw, "fg_comp_model_value[c][i][j]", Some(&[3, c as i32, i as i32, j as i32]), &mut value, range_min, range_max));
                        current.fg_comp_model_value[c][i][j] = value as i16;
                    }
                }
            }
        }
        check!(rd_u8(ctx, rw, 1, "fg_characteristics_persistence_flag", None, &mut current.fg_characteristics_persistence_flag, 0, 1));
    }
    0
}

/// `SEI_FUNC(film_grain_characteristics)` — write (the H.274 common form).
pub fn ff_cbs_sei_write_film_grain_characteristics(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFilmGrainCharacteristics,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Film Grain Characteristics");

    check!(wr_u(ctx, rw, 1, "fg_characteristics_cancel_flag", None, current.fg_characteristics_cancel_flag as u32, 0, 1));
    if current.fg_characteristics_cancel_flag == 0 {
        let mut film_grain_bit_depth = [0i32; 3];
        check!(wr_u(ctx, rw, 2, "fg_model_id", None, current.fg_model_id as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "fg_separate_colour_description_present_flag", None, current.fg_separate_colour_description_present_flag as u32, 0, 1));
        if current.fg_separate_colour_description_present_flag != 0 {
            check!(wr_u8(ctx, rw, 3, "fg_bit_depth_luma_minus8", None, current.fg_bit_depth_luma_minus8, 0, 7));
            check!(wr_u8(ctx, rw, 3, "fg_bit_depth_chroma_minus8", None, current.fg_bit_depth_chroma_minus8, 0, 7));
            check!(wr_u(ctx, rw, 1, "fg_full_range_flag", None, current.fg_full_range_flag as u32, 0, 1));
            check!(wr_u8(ctx, rw, 8, "fg_colour_primaries", None, current.fg_colour_primaries, 0, 255));
            check!(wr_u8(ctx, rw, 8, "fg_transfer_characteristics", None, current.fg_transfer_characteristics, 0, 255));
            check!(wr_u8(ctx, rw, 8, "fg_matrix_coeffs", None, current.fg_matrix_coeffs, 0, 255));
        }

        film_grain_bit_depth[0] = current.fg_bit_depth_luma_minus8 as i32 + 8;
        film_grain_bit_depth[1] = current.fg_bit_depth_chroma_minus8 as i32 + 8;
        film_grain_bit_depth[2] = film_grain_bit_depth[1];

        check!(wr_u(ctx, rw, 2, "fg_blending_mode_id", None, current.fg_blending_mode_id as u32, 0, 1));
        check!(wr_u8(ctx, rw, 4, "fg_log2_scale_factor", None, current.fg_log2_scale_factor, 0, 15));
        for c in 0..3usize {
            check!(wr_u(ctx, rw, 1, "fg_comp_model_present_flag[c]", Some(&[1, c as i32]), current.fg_comp_model_present_flag[c] as u32, 0, 1));
        }

        for c in 0..3usize {
            if current.fg_comp_model_present_flag[c] != 0 {
                check!(wr_u8(ctx, rw, 8, "fg_num_intensity_intervals_minus1[c]", Some(&[1, c as i32]), current.fg_num_intensity_intervals_minus1[c], 0, 255));
                check!(wr_u(ctx, rw, 3, "fg_num_model_values_minus1[c]", Some(&[1, c as i32]), current.fg_num_model_values_minus1[c] as u32, 0, 5));
                for i in 0..=current.fg_num_intensity_intervals_minus1[c] as usize {
                    check!(wr_u8(ctx, rw, 8, "fg_intensity_interval_lower_bound[c][i]", Some(&[2, c as i32, i as i32]), current.fg_intensity_interval_lower_bound[c][i], 0, 255));
                    check!(wr_u8(ctx, rw, 8, "fg_intensity_interval_upper_bound[c][i]", Some(&[2, c as i32, i as i32]), current.fg_intensity_interval_upper_bound[c][i], 0, 255));
                    for j in 0..=current.fg_num_model_values_minus1[c] as usize {
                        let range_min = 0 - current.fg_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1));
                        let range_max = ((1 << film_grain_bit_depth[c]) - 1) - current.fg_model_id as i32 * (1 << (film_grain_bit_depth[c] - 1));
                        check!(wr_se(ctx, rw, "fg_comp_model_value[c][i][j]", Some(&[3, c as i32, i as i32, j as i32]), current.fg_comp_model_value[c][i][j] as i32, range_min, range_max));
                    }
                }
            }
        }
        check!(wr_u(ctx, rw, 1, "fg_characteristics_persistence_flag", None, current.fg_characteristics_persistence_flag as u32, 0, 1));
    }
    0
}

/// `SEI_FUNC(display_orientation)` — read (the H.274 common form).
pub fn ff_cbs_sei_read_display_orientation(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawDisplayOrientation,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Display Orientation");

    check!(rd_u8(ctx, rw, 1, "display_orientation_cancel_flag", None, &mut current.display_orientation_cancel_flag, 0, 1));
    if current.display_orientation_cancel_flag == 0 {
        check!(rd_u8(ctx, rw, 1, "display_orientation_persistence_flag", None, &mut current.display_orientation_persistence_flag, 0, 1));
        check!(rd_u8(ctx, rw, 3, "display_orientation_transform_type", None, &mut current.display_orientation_transform_type, 0, 7));
        check!(rd_u8(ctx, rw, 3, "display_orientation_reserved_zero_3bits", None, &mut current.display_orientation_reserved_zero_3bits, 0, 7));
    }
    0
}

/// `SEI_FUNC(display_orientation)` — write (the H.274 common form).
pub fn ff_cbs_sei_write_display_orientation(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawDisplayOrientation,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Display Orientation");

    check!(wr_u(ctx, rw, 1, "display_orientation_cancel_flag", None, current.display_orientation_cancel_flag as u32, 0, 1));
    if current.display_orientation_cancel_flag == 0 {
        check!(wr_u(ctx, rw, 1, "display_orientation_persistence_flag", None, current.display_orientation_persistence_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 3, "display_orientation_transform_type", None, current.display_orientation_transform_type as u32, 0, 7));
        check!(wr_u8(ctx, rw, 3, "display_orientation_reserved_zero_3bits", None, current.display_orientation_reserved_zero_3bits, 0, 7));
    }
    0
}

/// `SEI_FUNC(frame_field_information)` — read (the H.274 common form).
pub fn ff_cbs_sei_read_frame_field_information(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawFrameFieldInformation,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Frame-field information");

    check!(rd_u8(ctx, rw, 1, "ffi_field_pic_flag", None, &mut current.ffi_field_pic_flag, 0, 1));
    if current.ffi_field_pic_flag != 0 {
        check!(rd_u8(ctx, rw, 1, "ffi_bottom_field_flag", None, &mut current.ffi_bottom_field_flag, 0, 1));
        check!(rd_u8(ctx, rw, 1, "ffi_pairing_indicated_flag", None, &mut current.ffi_pairing_indicated_flag, 0, 1));
        if current.ffi_pairing_indicated_flag != 0 {
            check!(rd_u8(ctx, rw, 1, "ffi_paired_with_next_field_flag", None, &mut current.ffi_paired_with_next_field_flag, 0, 1));
        }
    } else {
        check!(rd_u8(ctx, rw, 1, "ffi_display_fields_from_frame_flag", None, &mut current.ffi_display_fields_from_frame_flag, 0, 1));
        if current.ffi_display_fields_from_frame_flag != 0 {
            check!(rd_u8(ctx, rw, 1, "ffi_top_field_first_flag", None, &mut current.ffi_top_field_first_flag, 0, 1));
        }
        check!(rd_u8(ctx, rw, 8, "ffi_display_elemental_periods_minus1", None, &mut current.ffi_display_elemental_periods_minus1, 0, 0xff));
    }
    check!(rd_u8(ctx, rw, 2, "ffi_source_scan_type", None, &mut current.ffi_source_scan_type, 0, 3));
    check!(rd_u8(ctx, rw, 1, "ffi_duplicate_flag", None, &mut current.ffi_duplicate_flag, 0, 1));
    0
}

/// `SEI_FUNC(frame_field_information)` — write (the H.274 common form).
pub fn ff_cbs_sei_write_frame_field_information(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &SEIRawFrameFieldInformation,
    _state: &mut SEIMessageState,
) -> i32 {
    cbs::ff_cbs_trace_header(ctx, "Frame-field information");

    check!(wr_u(ctx, rw, 1, "ffi_field_pic_flag", None, current.ffi_field_pic_flag as u32, 0, 1));
    if current.ffi_field_pic_flag != 0 {
        check!(wr_u(ctx, rw, 1, "ffi_bottom_field_flag", None, current.ffi_bottom_field_flag as u32, 0, 1));
        check!(wr_u(ctx, rw, 1, "ffi_pairing_indicated_flag", None, current.ffi_pairing_indicated_flag as u32, 0, 1));
        if current.ffi_pairing_indicated_flag != 0 {
            check!(wr_u(ctx, rw, 1, "ffi_paired_with_next_field_flag", None, current.ffi_paired_with_next_field_flag as u32, 0, 1));
        }
    } else {
        check!(wr_u(ctx, rw, 1, "ffi_display_fields_from_frame_flag", None, current.ffi_display_fields_from_frame_flag as u32, 0, 1));
        if current.ffi_display_fields_from_frame_flag != 0 {
            check!(wr_u(ctx, rw, 1, "ffi_top_field_first_flag", None, current.ffi_top_field_first_flag as u32, 0, 1));
        }
        check!(wr_u8(ctx, rw, 8, "ffi_display_elemental_periods_minus1", None, current.ffi_display_elemental_periods_minus1, 0, 0xff));
    }
    check!(wr_u(ctx, rw, 2, "ffi_source_scan_type", None, current.ffi_source_scan_type as u32, 0, 3));
    check!(wr_u(ctx, rw, 1, "ffi_duplicate_flag", None, current.ffi_duplicate_flag as u32, 0, 1));
    0
}

/// Dispatch a read to the payload variant (the C `desc->read` function
/// pointer).  Codec-specific payloads return `AVERROR_ENOSYS`.
fn sei_payload_read(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    payload: &mut SEIRawPayload,
    state: &mut SEIMessageState,
) -> i32 {
    match payload {
        SEIRawPayload::FillerPayload(p) => ff_cbs_sei_read_filler_payload(ctx, rw, p, state),
        SEIRawPayload::UserDataRegistered(p) => {
            ff_cbs_sei_read_user_data_registered(ctx, rw, p, state)
        }
        SEIRawPayload::UserDataUnregistered(p) => {
            ff_cbs_sei_read_user_data_unregistered(ctx, rw, p, state)
        }
        SEIRawPayload::FramePackingArrangement(p) => {
            ff_cbs_sei_read_frame_packing_arrangement(ctx, rw, p, state)
        }
        SEIRawPayload::DecodedPictureHash(p) => {
            ff_cbs_sei_read_decoded_picture_hash(ctx, rw, p, state)
        }
        SEIRawPayload::MasteringDisplayColourVolume(p) => {
            ff_cbs_sei_read_mastering_display_colour_volume(ctx, rw, p, state)
        }
        SEIRawPayload::ContentLightLevelInfo(p) => {
            ff_cbs_sei_read_content_light_level_info(ctx, rw, p, state)
        }
        SEIRawPayload::AlternativeTransferCharacteristics(p) => {
            ff_cbs_sei_read_alternative_transfer_characteristics(ctx, rw, p, state)
        }
        SEIRawPayload::AmbientViewingEnvironment(p) => {
            ff_cbs_sei_read_ambient_viewing_environment(ctx, rw, p, state)
        }
        SEIRawPayload::FilmGrainCharacteristics(p) => {
            ff_cbs_sei_read_film_grain_characteristics(ctx, rw, p, state)
        }
        SEIRawPayload::DisplayOrientation(p) => {
            ff_cbs_sei_read_display_orientation(ctx, rw, p, state)
        }
        SEIRawPayload::FrameFieldInformation(p) => {
            ff_cbs_sei_read_frame_field_information(ctx, rw, p, state)
        }
        SEIRawPayload::Unknown(_) => 0,
        SEIRawPayload::Unsupported => AVERROR_ENOSYS,
    }
}

/// Dispatch a write to the payload variant (the C `desc->write` function
/// pointer).  Codec-specific payloads return `AVERROR_ENOSYS`.
fn sei_payload_write(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    payload: &mut SEIRawPayload,
    state: &mut SEIMessageState,
) -> i32 {
    match payload {
        SEIRawPayload::FillerPayload(p) => ff_cbs_sei_write_filler_payload(ctx, rw, p, state),
        SEIRawPayload::UserDataRegistered(p) => {
            ff_cbs_sei_write_user_data_registered(ctx, rw, p, state)
        }
        SEIRawPayload::UserDataUnregistered(p) => {
            ff_cbs_sei_write_user_data_unregistered(ctx, rw, p, state)
        }
        SEIRawPayload::FramePackingArrangement(p) => {
            ff_cbs_sei_write_frame_packing_arrangement(ctx, rw, p, state)
        }
        SEIRawPayload::DecodedPictureHash(p) => {
            ff_cbs_sei_write_decoded_picture_hash(ctx, rw, p, state)
        }
        SEIRawPayload::MasteringDisplayColourVolume(p) => {
            ff_cbs_sei_write_mastering_display_colour_volume(ctx, rw, p, state)
        }
        SEIRawPayload::ContentLightLevelInfo(p) => {
            ff_cbs_sei_write_content_light_level_info(ctx, rw, p, state)
        }
        SEIRawPayload::AlternativeTransferCharacteristics(p) => {
            ff_cbs_sei_write_alternative_transfer_characteristics(ctx, rw, p, state)
        }
        SEIRawPayload::AmbientViewingEnvironment(p) => {
            ff_cbs_sei_write_ambient_viewing_environment(ctx, rw, p, state)
        }
        SEIRawPayload::FilmGrainCharacteristics(p) => {
            ff_cbs_sei_write_film_grain_characteristics(ctx, rw, p, state)
        }
        SEIRawPayload::DisplayOrientation(p) => {
            ff_cbs_sei_write_display_orientation(ctx, rw, p, state)
        }
        SEIRawPayload::FrameFieldInformation(p) => {
            ff_cbs_sei_write_frame_field_information(ctx, rw, p, state)
        }
        SEIRawPayload::Unknown(_) => 0,
        SEIRawPayload::Unsupported => AVERROR_ENOSYS,
    }
}

// ---------------------------------------------------------------------------
// cbs_sei_syntax_template.c — FUNC(message) / FUNC(message_list)
// ---------------------------------------------------------------------------

/// `FUNC(message)` — read one SEI message payload into `current`.
///
/// `current.payload_type` / `payload_size` / `extension_bit_length` are
/// inputs; the payload and extension data are filled in.
pub fn ff_cbs_sei_read_message(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawMessage,
) -> i32 {
    let desc = match ff_cbs_sei_find_type(ctx, current.payload_type as i32) {
        Some(d) => d,
        None => {
            // Unknown payload type: read the raw bytes.
            let mut data = vec![0u8; current.payload_size as usize];
            for i in 0..current.payload_size as usize {
                let mut value = 0u8;
                check!(rd_u8(ctx, rw, 8, "payload_byte[i]", Some(&[1, i as i32]), &mut value, 0, 255));
                data[i] = value;
            }
            current.payload = SEIRawPayload::Unknown(data);
            return 0;
        }
    };

    // CHECK(ff_cbs_sei_alloc_message_payload(current, desc));
    check!(ff_cbs_sei_alloc_message_payload(current, desc));

    let mut state = SEIMessageState {
        payload_type: current.payload_type,
        payload_size: current.payload_size,
        extension_present: (current.extension_bit_length > 0) as u8,
    };

    let start_position = rw.get_bits_count();
    check!(sei_payload_read(ctx, rw, &mut current.payload, &mut state));
    let current_position = rw.get_bits_count();
    let bits_written = current_position - start_position;

    if rw.get_bits_count() % 8 != 0
        || state.extension_present != 0
        || bits_written < 8 * current.payload_size as i32
    {
        // GetBitContext tmp = *rw;
        let bits_left: u64 = (8u64 * current.payload_size as u64).wrapping_sub(bits_written as u64);
        let mut tmp = *rw;
        if bits_left > 8 {
            tmp.skip_bits_long((bits_left - 8) as i32);
        }
        let trailing_bits = tmp.get_bits(bits_left.min(8) as i32);
        if trailing_bits == 0 {
            // The trailing bits must contain a bit_equal_to_one.
            return AVERROR_INVALIDDATA;
        }
        let trailing_zero_bits = ctz32(trailing_bits) as u64;
        current.extension_bit_length = (bits_left - 1 - trailing_zero_bits) as usize;

        if current.extension_bit_length > 0 {
            let mut data = vec![0u8; (current.extension_bit_length + 7) / 8];
            let mut bl = current.extension_bit_length;
            let mut i = 0usize;
            while bl > 0 {
                let length = bl.min(8) as i32;
                let mut value = 0u32;
                check!(rd_u(ctx, rw, length, "reserved_payload_extension_data", None, &mut value, 0, max_uint_bits(length) as u32));
                data[i] = value as u8;
                bl -= length as usize;
                i += 1;
            }
            current.extension_data = Some(data);
        }

        let mut fixed_value = 0u32;
        check!(rd_u(ctx, rw, 1, "bit_equal_to_one", None, &mut fixed_value, 1, 1));
        while rw.get_bits_count() % 8 != 0 {
            let mut fixed_value = 0u32;
            check!(rd_u(ctx, rw, 1, "bit_equal_to_zero", None, &mut fixed_value, 0, 0));
        }
    }
    0
}

/// `FUNC(message)` — write one SEI message payload from `current`.
pub fn ff_cbs_sei_write_message(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut SEIRawMessage,
) -> i32 {
    let desc = match ff_cbs_sei_find_type(ctx, current.payload_type as i32) {
        Some(d) => d,
        None => {
            // Unknown payload type: write the raw bytes.
            let data = match &current.payload {
                SEIRawPayload::Unknown(d) => d,
                _ => {
                    av_log(None, AV_LOG_ERROR, "payload must be set for writing.\n");
                    return AVERROR_INVALIDDATA;
                }
            };
            if data.len() < current.payload_size as usize {
                av_log(None, AV_LOG_ERROR, "payload must be set for writing.\n");
                return AVERROR_INVALIDDATA;
            }
            for i in 0..current.payload_size as usize {
                check!(wr_u8(ctx, rw, 8, "payload_byte[i]", Some(&[1, i as i32]), data[i], 0, 255));
            }
            return 0;
        }
    };
    let _ = desc;

    let mut state = SEIMessageState {
        payload_type: current.payload_type,
        payload_size: current.payload_size,
        extension_present: (current.extension_bit_length > 0) as u8,
    };

    let start_position = rw.put_bits_count();
    check!(sei_payload_write(ctx, rw, &mut current.payload, &mut state));
    let current_position = rw.put_bits_count();
    let bits_written = current_position - start_position;

    if rw.put_bits_count() % 8 != 0
        || state.extension_present != 0
        || bits_written < 8 * current.payload_size as i32
    {
        if current.extension_bit_length > 0 {
            // allocate(current->extension_data, ...): NULL check.
            let ext = match &current.extension_data {
                Some(e) if e.len() >= (current.extension_bit_length + 7) / 8 => e,
                _ => {
                    av_log(None, AV_LOG_ERROR, "extension_data must be set for writing.\n");
                    return AVERROR_INVALIDDATA;
                }
            };
            let mut bl = current.extension_bit_length;
            let mut i = 0usize;
            while bl > 0 {
                let length = bl.min(8) as i32;
                let value = ext[i] as u32;
                check!(wr_u(ctx, rw, length, "reserved_payload_extension_data", None, value, 0, max_uint_bits(length) as u32));
                bl -= length as usize;
                i += 1;
            }
        }
        check!(wr_u(ctx, rw, 1, "bit_equal_to_one", None, 1, 1, 1));
        while rw.put_bits_count() % 8 != 0 {
            check!(wr_u(ctx, rw, 1, "bit_equal_to_zero", None, 0, 0, 0));
        }
    }

    current.payload_size = ((rw.put_bits_count() - start_position) / 8) as u32;
    0
}

/// `FUNC(message_list)` — read a whole SEI NAL unit's message list.
///
/// `prefix` selects the prefix/suffix NAL type (unused by the common syntax,
/// kept for fidelity).  Requires `ctx.priv_data` to be a
/// [`CodedBitstreamH2645Context`] (the `nb_sei_messages` counter).
pub fn ff_cbs_sei_read_message_list(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext<'_>,
    current: &mut SEIRawMessageList,
    _prefix: i32,
) -> i32 {
    loop {
        let mut payload_type: u32 = 0;
        let mut payload_size: u32 = 0;

        while rw.show_bits(8) == 0xff {
            let mut fixed_value = 0u32;
            check!(rd_u(ctx, rw, 8, "ff_byte", None, &mut fixed_value, 0xff, 0xff));
            payload_type = payload_type.wrapping_add(255);
        }
        let mut tmp = 0u32;
        check!(rd_u(ctx, rw, 8, "last_payload_type_byte", None, &mut tmp, 0, 254));
        payload_type = payload_type.wrapping_add(tmp);

        while rw.show_bits(8) == 0xff {
            let mut fixed_value = 0u32;
            check!(rd_u(ctx, rw, 8, "ff_byte", None, &mut fixed_value, 0xff, 0xff));
            payload_size = payload_size.wrapping_add(255);
        }
        let mut tmp = 0u32;
        check!(rd_u(ctx, rw, 8, "last_payload_size_byte", None, &mut tmp, 0, 254));
        payload_size = payload_size.wrapping_add(tmp);

        // There must be space remaining for both the payload and the
        // trailing bits on the SEI NAL unit.
        if payload_size.wrapping_add(1) > (rw.bits_left() / 8) as u32 {
            av_log(None, AV_LOG_ERROR, "Invalid SEI message: payload_size too large.\n");
            return AVERROR_INVALIDDATA;
        }

        // init_get_bits(&payload_gbc, rw->buffer, get_bits_count(rw) +
        // 8 * payload_size); skip_bits_long(&payload_gbc, get_bits_count(rw)).
        // The payload starts byte-aligned, so a GetBitContext over the
        // payload_size-byte slice is bit-exact (see cbs_h264).
        let start = rw.get_bits_count();
        let byte_start = (start >> 3) as usize;
        let plen = payload_size as usize;
        let mut payload_gbc = {
            let buf = rw.buffer();
            if byte_start + plen > buf.len() {
                return AVERROR_INVALIDDATA;
            }
            GetBitContext::init_get_bits(&buf[byte_start..byte_start + plen])
        };

        // if (h2645->nb_sei_messages++ >= MAX_FRAGMENT_SEI_MESSAGES)
        let nb = match ctx
            .priv_data
            .as_mut()
            .and_then(|p| p.downcast_mut::<CodedBitstreamH2645Context>())
        {
            Some(h2645) => {
                let old = h2645.nb_sei_messages;
                h2645.nb_sei_messages = old.wrapping_add(1);
                old
            }
            None => {
                av_log(None, AV_LOG_ERROR, "SEI message counter unavailable (priv_data is not CodedBitstreamH2645Context).\n");
                0
            }
        };
        if nb >= MAX_FRAGMENT_SEI_MESSAGES {
            av_log(None, AV_LOG_ERROR, "Too many SEI messages in a fragment.\n");
            return AVERROR_PATCHWELCOME;
        }

        check!(ff_cbs_sei_list_add(current));
        let message = current
            .messages
            .last_mut()
            .expect("ff_cbs_sei_list_add just appended a message");
        message.payload_type = payload_type;
        message.payload_size = payload_size;

        check!(ff_cbs_sei_read_message(ctx, &mut payload_gbc, message));

        rw.skip_bits_long(8 * payload_size as i32);

        if cbs_h2645::ff_cbs_h2645_read_more_rbsp_data(rw) == 0 {
            break;
        }
    }
    0
}

/// `FUNC(message_list)` — write a whole SEI NAL unit's message list.
pub fn ff_cbs_sei_write_message_list(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut SEIRawMessageList,
    _prefix: i32,
) -> i32 {
    for message in current.messages.iter_mut() {
        // We write the payload twice in order to find the size.  Trace
        // output is switched off for the first write.  C restores
        // trace_enable inside the two-iteration loop, so the second pass
        // runs with tracing re-enabled; the port reproduces this exactly.
        let trace = ctx.trace_enable;
        ctx.trace_enable = false;

        let start_state = rw.clone();
        for _ in 0..2 {
            *rw = start_state.clone();

            let mut tmp = message.payload_type;
            while tmp >= 255 {
                check!(wr_u(ctx, rw, 8, "ff_byte", None, 0xff, 0xff, 0xff));
                tmp -= 255;
            }
            check!(wr_u(ctx, rw, 8, "last_payload_type_byte", None, tmp, 0, 254));

            let mut tmp = message.payload_size;
            while tmp >= 255 {
                check!(wr_u(ctx, rw, 8, "ff_byte", None, 0xff, 0xff, 0xff));
                tmp -= 255;
            }
            check!(wr_u(ctx, rw, 8, "last_payload_size_byte", None, tmp, 0, 254));

            let err = ff_cbs_sei_write_message(ctx, rw, message);
            ctx.trace_enable = trace;
            if err < 0 {
                return err;
            }
        }
    }
    0
}

// ---------------------------------------------------------------------------
// cbs_sei.c — type tables and ff_cbs_sei_find_type
// ---------------------------------------------------------------------------

/// `cbs_sei_common_types[]` (cbs_sei.c).
pub static CBS_SEI_COMMON_TYPES: [SEIMessageTypeDescriptor; 9] = [
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FILLER_PAYLOAD,
        prefix: 1,
        suffix: 1,
        size: core::mem::size_of::<SEIRawFillerPayload>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        prefix: 1,
        suffix: 1,
        size: core::mem::size_of::<SEIRawUserDataRegistered>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_USER_DATA_UNREGISTERED,
        prefix: 1,
        suffix: 1,
        size: core::mem::size_of::<SEIRawUserDataUnregistered>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawFramePackingArrangement>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_DECODED_PICTURE_HASH,
        prefix: 0,
        suffix: 1,
        size: core::mem::size_of::<SEIRawDecodedPictureHash>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawMasteringDisplayColourVolume>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawContentLightLevelInfo>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawAlternativeTransferCharacteristics>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawAmbientViewingEnvironment>(),
    },
];

/// `cbs_sei_h274_types[]` (cbs_sei.c).
pub static CBS_SEI_H274_TYPES: [SEIMessageTypeDescriptor; 3] = [
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawFilmGrainCharacteristics>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_DISPLAY_ORIENTATION,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawDisplayOrientation>(),
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FRAME_FIELD_INFO,
        prefix: 1,
        suffix: 0,
        size: core::mem::size_of::<SEIRawFrameFieldInformation>(),
    },
];

/// `ff_cbs_sei_h264_types[]` (cbs_h264.c).  The codec-specific payload
/// syntax lives in `cbs_h264.c` (it needs the H.264 SPS/PPS context) and is
/// not decomposed by this module; the descriptors carry the correct type
/// numbers, prefix/suffix flags and payload sizes so type detection and
/// `ff_cbs_sei_add_message` behave exactly as upstream.
pub static FF_CBS_SEI_H264_TYPES: [SEIMessageTypeDescriptor; 7] = [
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_BUFFERING_PERIOD,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_PIC_TIMING,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_PAN_SCAN_RECT,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_RECOVERY_POINT,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_DISPLAY_ORIENTATION,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
];

/// `ff_cbs_sei_h265_types[]` (cbs_h265.c).  See [`FF_CBS_SEI_H264_TYPES`].
pub static FF_CBS_SEI_H265_TYPES: [SEIMessageTypeDescriptor; 11] = [
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_BUFFERING_PERIOD,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_PIC_TIMING,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_PAN_SCAN_RECT,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_RECOVERY_POINT,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_DISPLAY_ORIENTATION,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_ACTIVE_PARAMETER_SETS,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_DECODED_PICTURE_HASH,
        prefix: 0,
        suffix: 1,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_TIME_CODE,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_ALPHA_CHANNEL_INFO,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
    SEIMessageTypeDescriptor {
        type_: SEI_TYPE_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO,
        prefix: 1,
        suffix: 0,
        size: 0,
    },
];

/// `ff_cbs_sei_find_type()` (cbs_sei.c).
///
/// Searches the codec-specific table first (H.264 / H.265 / H.274-for-H.266),
/// then the common table.  Returns `None` when the payload type is unknown.
///
/// For H.264/H.265 the codec-specific descriptors shadow the common ones for
/// the overlapping type numbers (film-grain 19, frame-packing 45,
/// display-orientation 47, decoded-picture-hash 132), exactly as upstream;
/// those payloads are not decomposed by this module (see the module docs).
pub fn ff_cbs_sei_find_type(
    ctx: &CodedBitstreamContext,
    payload_type: i32,
) -> Option<&'static SEIMessageTypeDescriptor> {
    let codec_list: Option<&'static [SEIMessageTypeDescriptor]> = match ctx_codec_id(ctx) {
        AV_CODEC_ID_H264 => Some(&FF_CBS_SEI_H264_TYPES),
        AV_CODEC_ID_HEVC => Some(&FF_CBS_SEI_H265_TYPES),
        AV_CODEC_ID_H266 => Some(&CBS_SEI_H274_TYPES),
        _ => None,
    };

    if let Some(list) = codec_list {
        for desc in list {
            if desc.type_ == payload_type {
                return Some(desc);
            }
        }
    }
    for desc in CBS_SEI_COMMON_TYPES.iter() {
        if desc.type_ == payload_type {
            return Some(desc);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// cbs_sei.c — message-list management
// ---------------------------------------------------------------------------

/// `ff_cbs_sei_alloc_message_payload()` (cbs_sei.c).
///
/// Sets `message.payload` to the zeroed payload structure for `desc`.  The C
/// `av_assert0(message->payload == NULL && message->payload_ref == NULL)` is
/// an `assert!` on the default payload.
pub fn ff_cbs_sei_alloc_message_payload(
    message: &mut SEIRawMessage,
    desc: &SEIMessageTypeDescriptor,
) -> i32 {
    assert!(
        message.payload == SEIRawPayload::Unknown(Vec::new()),
        "message payload already set"
    );
    message.payload_type = desc.type_ as u32;

    message.payload = match desc.type_ {
        SEI_TYPE_FILLER_PAYLOAD => SEIRawPayload::FillerPayload(SEIRawFillerPayload::default()),
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => {
            SEIRawPayload::UserDataRegistered(SEIRawUserDataRegistered::default())
        }
        SEI_TYPE_USER_DATA_UNREGISTERED => {
            SEIRawPayload::UserDataUnregistered(SEIRawUserDataUnregistered::default())
        }
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => {
            SEIRawPayload::FramePackingArrangement(SEIRawFramePackingArrangement::default())
        }
        SEI_TYPE_DECODED_PICTURE_HASH => {
            SEIRawPayload::DecodedPictureHash(SEIRawDecodedPictureHash::default())
        }
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => SEIRawPayload::MasteringDisplayColourVolume(
            SEIRawMasteringDisplayColourVolume::default(),
        ),
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => {
            SEIRawPayload::ContentLightLevelInfo(SEIRawContentLightLevelInfo::default())
        }
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => SEIRawPayload::AlternativeTransferCharacteristics(
            SEIRawAlternativeTransferCharacteristics::default(),
        ),
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => {
            SEIRawPayload::AmbientViewingEnvironment(SEIRawAmbientViewingEnvironment::default())
        }
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => {
            SEIRawPayload::FilmGrainCharacteristics(SEIRawFilmGrainCharacteristics::default())
        }
        SEI_TYPE_DISPLAY_ORIENTATION => {
            SEIRawPayload::DisplayOrientation(SEIRawDisplayOrientation::default())
        }
        SEI_TYPE_FRAME_FIELD_INFO => {
            SEIRawPayload::FrameFieldInformation(SEIRawFrameFieldInformation::default())
        }
        // Codec-specific types (H.264/H.265): not decomposed by this module.
        _ => SEIRawPayload::Unsupported,
    };
    0
}

/// `ff_cbs_sei_list_add()` (cbs_sei.c).
///
/// Appends a zeroed message, reproducing C's geometric growth
/// (`nb_messages_allocated` goes 0 → 1 → 3 → 7 → 15 …).
///
/// # Errors
///
/// `AVERROR_ENOMEM` when the message array cannot grow.
pub fn ff_cbs_sei_list_add(list: &mut SEIRawMessageList) -> i32 {
    let old_count = list.nb_messages_allocated;
    // av_assert0(list->nb_messages <= old_count)
    assert!(
        list.messages.len() as i32 <= old_count,
        "nb_messages exceeds nb_messages_allocated"
    );
    if list.messages.len() as i32 + 1 > old_count {
        let new_count = 2 * old_count + 1;
        if list
            .messages
            .try_reserve_exact((new_count - list.messages.len() as i32) as usize)
            .is_err()
        {
            return AVERROR_ENOMEM;
        }
        list.nb_messages_allocated = new_count;
    }
    // memset(&list->messages[list->nb_messages], 0, sizeof(*messages));
    list.messages.push(SEIRawMessage::default());
    0
}

/// `ff_cbs_sei_free_message_list()` (cbs_sei.c).
///
/// The Rust `Vec` owns the messages (and their payloads); dropping it is the
/// C `av_free(list->messages)` plus the per-message `av_refstruct_unref`.
pub fn ff_cbs_sei_free_message_list(list: &mut SEIRawMessageList) {
    list.messages.clear();
    list.nb_messages_allocated = 0;
}

// ---------------------------------------------------------------------------
// cbs_sei.c — codec-dependent unit helpers (static in C)
// ---------------------------------------------------------------------------

/// `cbs_sei_get_unit()` (cbs_sei.c, static): find or insert the SEI NAL unit
/// of the right type and return it.
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an unsupported codec / prefix combination;
/// `AVERROR(ENOMEM)` when the units array cannot grow.
fn cbs_sei_get_unit<'a>(
    ctx: &CodedBitstreamContext,
    au: &'a mut CodedBitstreamFragment,
    prefix: bool,
) -> Result<&'a mut CodedBitstreamUnit, i32> {
    let codec_id = ctx_codec_id(ctx);
    let (sei_type, highest_vcl_type): (u32, u32) = match codec_id {
        AV_CODEC_ID_H264 => {
            // (We can ignore auxiliary slices because we only have prefix
            // SEI in H.264 and an auxiliary picture must always follow a
            // primary picture.)
            if !prefix {
                return Err(AVERROR_EINVAL);
            }
            (H264_NAL_SEI, H264_NAL_IDR_SLICE)
        }
        AV_CODEC_ID_HEVC => {
            if prefix {
                (HEVC_NAL_SEI_PREFIX, HEVC_NAL_RSV_VCL31)
            } else {
                (HEVC_NAL_SEI_SUFFIX, HEVC_NAL_RSV_VCL31)
            }
        }
        AV_CODEC_ID_H266 => {
            if prefix {
                (VVC_PREFIX_SEI_NUT, VVC_RSV_IRAP_11)
            } else {
                (VVC_SUFFIX_SEI_NUT, VVC_RSV_IRAP_11)
            }
        }
        _ => return Err(AVERROR_EINVAL),
    };

    // Find an existing SEI NAL unit of the right type.
    let existing = au
        .units
        .iter()
        .take(au.nb_units.max(0) as usize)
        .position(|u| u.type_ == sei_type);
    if let Some(pos) = existing {
        return Ok(&mut au.units[pos]);
    }

    // Need to add a new SEI NAL unit ...
    let position: i32 = if prefix {
        // ... before the first VCL NAL unit.
        let mut i = 0usize;
        while i < au.nb_units.max(0) as usize {
            if au.units[i].type_ < highest_vcl_type {
                break;
            }
            i += 1;
        }
        i as i32
    } else {
        // ... after the last VCL NAL unit.
        let mut i = au.nb_units as i32 - 1;
        while i >= 0 {
            if au.units[i as usize].type_ < highest_vcl_type {
                break;
            }
            i -= 1;
        }
        if i < 0 {
            // No VCL units; just put it at the end.
            au.nb_units
        } else {
            i + 1
        }
    };

    // C: ff_cbs_insert_unit_content(au, position, sei_type, NULL, NULL) then
    // ff_cbs_alloc_unit_content(ctx, unit) then memcpy of the zeroed SEI
    // header.  The Rust port inserts the concrete content directly (the
    // canonical unit stores it non-refcounted in unit.content).
    let content: CbsContent = match codec_id {
        AV_CODEC_ID_H264 => Box::new(H264RawSEI {
            nal_unit_header: H264RawNALUnitHeader {
                nal_ref_idc: 0,
                nal_unit_type: sei_type as u8,
                ..Default::default()
            },
            message_list: SEIRawMessageList::default(),
        }),
        AV_CODEC_ID_HEVC => Box::new(H265RawSEI {
            nal_unit_header: H265RawNALUnitHeader {
                nal_unit_type: sei_type as u8,
                nuh_layer_id: 0,
                nuh_temporal_id_plus1: 1,
            },
            message_list: SEIRawMessageList::default(),
        }),
        AV_CODEC_ID_H266 => Box::new(H266RawSEI {
            nal_unit_header: H266RawNALUnitHeader {
                nal_unit_type: sei_type as u8,
                nuh_layer_id: 0,
                nuh_temporal_id_plus1: 1,
                nuh_reserved_zero_bit: 0,
            },
            message_list: SEIRawMessageList::default(),
        }),
        _ => return Err(AVERROR_EINVAL),
    };
    let err = cbs::ff_cbs_insert_unit_content(au, position, sei_type, content, None);
    if err < 0 {
        return Err(err);
    }
    Ok(&mut au.units[position as usize])
}

/// `cbs_sei_get_message_list()` (cbs_sei.c, static): the message list inside
/// the codec-dependent SEI unit content (mutable form, for the writers).
///
/// # Errors
///
/// `AVERROR(EINVAL)` when the unit type is not an SEI NAL for the codec, or
/// the content is absent / of the wrong type.
fn cbs_sei_get_message_list<'a>(
    ctx: &CodedBitstreamContext,
    unit: &'a mut CodedBitstreamUnit,
) -> Result<&'a mut SEIRawMessageList, i32> {
    match ctx_codec_id(ctx) {
        AV_CODEC_ID_H264 => {
            if unit.type_ != H264_NAL_SEI {
                return Err(AVERROR_EINVAL);
            }
            let sei = unit.content_as_mut::<H264RawSEI>().ok_or(AVERROR_EINVAL)?;
            Ok(&mut sei.message_list)
        }
        AV_CODEC_ID_HEVC => {
            if unit.type_ != HEVC_NAL_SEI_PREFIX && unit.type_ != HEVC_NAL_SEI_SUFFIX {
                return Err(AVERROR_EINVAL);
            }
            let sei = unit.content_as_mut::<H265RawSEI>().ok_or(AVERROR_EINVAL)?;
            Ok(&mut sei.message_list)
        }
        AV_CODEC_ID_H266 => {
            if unit.type_ != VVC_PREFIX_SEI_NUT && unit.type_ != VVC_SUFFIX_SEI_NUT {
                return Err(AVERROR_EINVAL);
            }
            let sei = unit.content_as_mut::<H266RawSEI>().ok_or(AVERROR_EINVAL)?;
            Ok(&mut sei.message_list)
        }
        _ => Err(AVERROR_EINVAL),
    }
}

/// Immutable twin of [`cbs_sei_get_message_list`] (the C reads `unit->content`
/// without mutating it; used by `ff_cbs_sei_find_message`).
fn cbs_sei_get_message_list_ref<'a>(
    ctx: &CodedBitstreamContext,
    unit: &'a CodedBitstreamUnit,
) -> Result<&'a SEIRawMessageList, i32> {
    match ctx_codec_id(ctx) {
        AV_CODEC_ID_H264 => {
            if unit.type_ != H264_NAL_SEI {
                return Err(AVERROR_EINVAL);
            }
            let sei = unit.content_as::<H264RawSEI>().ok_or(AVERROR_EINVAL)?;
            Ok(&sei.message_list)
        }
        AV_CODEC_ID_HEVC => {
            if unit.type_ != HEVC_NAL_SEI_PREFIX && unit.type_ != HEVC_NAL_SEI_SUFFIX {
                return Err(AVERROR_EINVAL);
            }
            let sei = unit.content_as::<H265RawSEI>().ok_or(AVERROR_EINVAL)?;
            Ok(&sei.message_list)
        }
        AV_CODEC_ID_H266 => {
            if unit.type_ != VVC_PREFIX_SEI_NUT && unit.type_ != VVC_SUFFIX_SEI_NUT {
                return Err(AVERROR_EINVAL);
            }
            let sei = unit.content_as::<H266RawSEI>().ok_or(AVERROR_EINVAL)?;
            Ok(&sei.message_list)
        }
        _ => Err(AVERROR_EINVAL),
    }
}

/// `ff_cbs_sei_add_message()` (cbs_sei.c).
///
/// Adds a message to an existing SEI NAL unit or creates a new one.  The C
/// `payload_data` / `payload_ref` (a heap payload + its RefStruct) become the
/// owned [`SEIRawPayload`] value; `payload_ref` is not modelled separately.
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an unknown payload type / unsupported codec;
/// `AVERROR(ENOMEM)` when the units or message array cannot grow.
pub fn ff_cbs_sei_add_message(
    ctx: &mut CodedBitstreamContext,
    au: &mut CodedBitstreamFragment,
    prefix: bool,
    payload_type: u32,
    payload_data: SEIRawPayload,
) -> i32 {
    if ff_cbs_sei_find_type(ctx, payload_type as i32).is_none() {
        return AVERROR_EINVAL;
    }

    // Find an existing SEI unit or make a new one to add to.
    let unit = match cbs_sei_get_unit(ctx, au, prefix) {
        Ok(u) => u,
        Err(e) => return e,
    };

    // Find the message list inside the codec-dependent unit.
    let list = match cbs_sei_get_message_list(ctx, unit) {
        Ok(l) => l,
        Err(e) => return e,
    };

    // Add a new message to the message list.
    if ff_cbs_sei_list_add(list) < 0 {
        return AVERROR_ENOMEM;
    }

    let message = list
        .messages
        .last_mut()
        .expect("ff_cbs_sei_list_add just appended a message");
    message.payload_type = payload_type;
    message.payload = payload_data;
    0
}

/// `ff_cbs_sei_find_message()` (cbs_sei.c).
///
/// Iterates over messages with the given payload type.  C uses a
/// `SEIRawMessage **iter` (set to `NULL` on the first call, then the returned
/// pointer on subsequent calls); the port returns `(unit_index,
/// message_index)` and compares indices (the same semantics, see `cbs_h265`).
///
/// Returns `0` while more messages are available, `AVERROR(ENOENT)` when all
/// have been found.  On success `iter` is set to the next matching message
/// (or the first match when `*iter` is `None`).
///
/// # Errors
///
/// `AVERROR(ENOENT)` when no further matching message exists.
pub fn ff_cbs_sei_find_message(
    ctx: &CodedBitstreamContext,
    au: &CodedBitstreamFragment,
    payload_type: u32,
    iter: &mut Option<(usize, usize)>,
) -> i32 {
    let mut found = false;
    for (i, unit) in au
        .units
        .iter()
        .take(au.nb_units.max(0) as usize)
        .enumerate()
    {
        let list = match cbs_sei_get_message_list_ref(ctx, unit) {
            Ok(l) => l,
            Err(_) => continue,
        };
        for (j, message) in list.messages.iter().enumerate() {
            if message.payload_type == payload_type {
                if iter.is_none() || found {
                    *iter = Some((i, j));
                    return 0;
                }
                if *iter == Some((i, j)) {
                    found = true;
                }
            }
        }
    }
    AVERROR_ENOENT
}

/// `cbs_sei_delete_message()` (cbs_sei.c, static).
fn cbs_sei_delete_message(list: &mut SEIRawMessageList, position: usize) {
    // av_assert0(0 <= position && position < list->nb_messages)
    assert!(
        position < list.messages.len(),
        "message position out of range"
    );
    // av_refstruct_unref(&message->payload_ref); ... (the Rust Vec owns it)
    list.messages.remove(position);
}

/// `ff_cbs_sei_delete_message_type()` (cbs_sei.c).
///
/// Deletes all messages with the given payload type from the access unit.
pub fn ff_cbs_sei_delete_message_type(
    ctx: &mut CodedBitstreamContext,
    au: &mut CodedBitstreamFragment,
    payload_type: u32,
) {
    for i in 0..au.nb_units.max(0) as usize {
        let unit = &mut au.units[i];
        let list = match cbs_sei_get_message_list(ctx, unit) {
            Ok(l) => l,
            Err(_) => continue,
        };
        // cbs_sei_get_message_list borrows unit mutably; the borrow ends at
        // the close of this iteration.
        let mut j = list.messages.len() as i32 - 1;
        while j >= 0 {
            let delete = list.messages[j as usize].payload_type == payload_type;
            if delete {
                cbs_sei_delete_message(list, j as usize);
            }
            j -= 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbs::CodedBitstreamType;

    /// `MAX_UINT_BITS` / `MAX_INT_BITS` / `MIN_INT_BITS` edge cases.
    #[test]
    fn bits_helpers() {
        assert_eq!(max_uint_bits(0), 0);
        assert_eq!(max_uint_bits(1), 1);
        assert_eq!(max_uint_bits(8), 0xff);
        assert_eq!(max_uint_bits(31), 0x7fff_ffff);
        assert_eq!(max_uint_bits(32), 0xffff_ffff);
        assert_eq!(max_uint_bits(63), 0x7fff_ffff_ffff_ffff);
        assert_eq!(max_uint_bits(64), u64::MAX);
        assert_eq!(max_uint_bits(-1), 0);

        assert_eq!(max_int_bits(1), 0);
        assert_eq!(max_int_bits(8), 0x7f);
        assert_eq!(max_int_bits(32), 0x7fff_ffff);
        // (1 << 62) - 1, not i64::MAX (the >= 64 branch returns i64::MAX).
        assert_eq!(max_int_bits(63), 0x3fff_ffff_ffff_ffff);
        assert_eq!(max_int_bits(64), i64::MAX);
        assert_eq!(max_int_bits(0), 0);

        assert_eq!(min_int_bits(1), -1);
        assert_eq!(min_int_bits(8), -128);
        assert_eq!(min_int_bits(32), -0x8000_0000);
        // -(1 << 62), not i64::MIN (the >= 64 branch returns i64::MIN).
        assert_eq!(min_int_bits(63), -0x4000_0000_0000_0000);
        assert_eq!(min_int_bits(64), i64::MIN);
        assert_eq!(min_int_bits(0), 0);
    }

    #[test]
    fn ctz32_helper() {
        assert_eq!(ctz32(0), 32);
        assert_eq!(ctz32(1), 0);
        assert_eq!(ctz32(0x80), 7);
        assert_eq!(ctz32(0x100), 8);
    }

    /// The type tables carry the upstream type numbers.
    #[test]
    fn type_tables() {
        let common: Vec<i32> = CBS_SEI_COMMON_TYPES.iter().map(|d| d.type_).collect();
        assert_eq!(common, vec![3, 4, 5, 45, 132, 137, 144, 147, 148]);
        let h274: Vec<i32> = CBS_SEI_H274_TYPES.iter().map(|d| d.type_).collect();
        assert_eq!(h274, vec![19, 47, 168]);
        let h264: Vec<i32> = FF_CBS_SEI_H264_TYPES.iter().map(|d| d.type_).collect();
        assert_eq!(h264, vec![0, 1, 2, 6, 19, 45, 47]);
        let h265: Vec<i32> = FF_CBS_SEI_H265_TYPES.iter().map(|d| d.type_).collect();
        assert_eq!(h265, vec![0, 1, 2, 6, 19, 47, 129, 132, 136, 165, 176]);
    }

    struct MockType {
        codec_id: i32,
    }
    impl CodedBitstreamType for MockType {
        fn codec_id(&self) -> i32 {
            self.codec_id
        }
        fn split_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
            _header: bool,
        ) -> i32 {
            0
        }
        fn read_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
        ) -> i32 {
            0
        }
        fn write_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
            _pbc: &mut PutBitContext,
        ) -> i32 {
            0
        }
        fn assemble_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
        ) -> i32 {
            0
        }
    }

    fn ctx_for(codec_id: i32) -> CodedBitstreamContext {
        // Leak a mock type so it can live in a &'static dyn CodedBitstreamType.
        let codec: &'static dyn CodedBitstreamType =
            Box::leak(Box::new(MockType { codec_id }));
        CodedBitstreamContext {
            log_ctx: None,
            codec: Some(codec),
            priv_data: Some(Box::new(CodedBitstreamH2645Context::default())),
            decompose_unit_types: None,
            trace_enable: false,
            trace_level: 0,
            trace_read_callback: None,
            trace_write_callback: None,
            write_buffer: Vec::new(),
            write_buffer_size: 0,
        }
    }

    /// `ff_cbs_sei_find_type` codec-specific shadowing.
    #[test]
    fn find_type_shadowing() {
        let h264 = ctx_for(AV_CODEC_ID_H264);
        // H.264 table shadows film-grain / frame-packing / display-orientation.
        assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_FRAME_PACKING_ARRANGEMENT).is_some());
        assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_DISPLAY_ORIENTATION).is_some());
        assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_FILM_GRAIN_CHARACTERISTICS).is_some());
        // decoded-picture-hash is not in the H.264 table -> common.
        assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_DECODED_PICTURE_HASH).is_some());
        // frame-field-info is H.274-only -> unknown for H.264.
        assert!(ff_cbs_sei_find_type(&h264, SEI_TYPE_FRAME_FIELD_INFO).is_none());
        assert!(ff_cbs_sei_find_type(&h264, 0x7fff).is_none());

        let h266 = ctx_for(AV_CODEC_ID_H266);
        assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_FRAME_FIELD_INFO).is_some());
        assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_FILM_GRAIN_CHARACTERISTICS).is_some());
        assert!(ff_cbs_sei_find_type(&h266, SEI_TYPE_FRAME_PACKING_ARRANGEMENT).is_some());
    }
}
