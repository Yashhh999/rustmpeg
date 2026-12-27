//! `libavcodec/cbs_lcevc.c` + `cbs_lcevc_syntax_template.c` + `cbs_lcevc.h`
//! + the LCEVC-reachable parts of `cbs_sei.c` / `cbs_sei_syntax_template.c` /
//! `cbs_sei.h` / `h2645_parse.c` / `h2645_parse.h` / `cbs.h` / `cbs_internal.h`
//! (FFmpeg release/9.1), ported literally.
//!
//! # Scope
//!
//! This is a self-contained port of the LCEVC (MPEG-5 Part 2) coded bitstream
//! syntax layer: the codec-specific [`CodedBitstreamType`] hooks
//! (`cbs_lcevc_split_fragment` / `cbs_lcevc_read_nal_unit` /
//! `cbs_lcevc_write_nal_unit` / `cbs_lcevc_flush` / `cbs_lcevc_close`), the
//! process-block machinery (`ff_cbs_lcevc_*`), the syntax template
//! (`cbs_lcevc_syntax_template.c`) and the SEI message machinery reachable
//! from LCEVC additional-info blocks.  The sibling `cbs`, `cbs_h264`,
//! `cbs_h2645`, `cbs_h265`, `cbs_sei` modules are independent ports, so the
//! shared machinery (bitstream unit/fragment types, range-checked
//! Exp-Golomb readers, NAL splitting, RBSP extraction, SEI messages) is
//! inlined here exactly as the C headers define it — the house pattern of
//! `cbs_h264.rs`.
//!
//! # Rust model
//!
//! * The read/write syntax template is expressed once through the [`CbsRw`]
//!   trait (the C uses the `#include`-twice macro trick).  [`CbsRw`] is
//!   implemented for [`GetBitContext`] (read) and [`PutBitContext`] (write).
//! * C `void *content` / `void *payload` become typed enums
//!   ([`CbsUnitContent`] is not needed — the only unit content is
//!   [`LCEVCRawNAL`]; process-block payloads are [`LcevcPayload`], SEI
//!   payloads are [`SeiPayload`]).
//! * C `uint8_t *data` + `size_t data_size` + `AVBufferRef *data_ref` become
//!   an owned `Vec<u8>` plus `data_size`/`data_bit_padding` (the C pointer
//!   aliases a larger buffer; only the first `data_size` bytes are logical).
//! * Errors are the exact upstream `i32` AVERROR values, returned as
//!   `Result<_, i32>`; `0` is success.
//!
//! # Documented limits / deviations (forced by safe Rust / the crate type model)
//!
//! * **RefStruct sharing is modelled with deep copies.**  The C shares
//!   parameter sets through `av_refstruct_replace` (`lcevc->gc` into
//!   `LCEVCRawPictureConfig.gc`, `lcevc->sc/gc/pc` into
//!   `LCEVCRawEncodedData.sc/gc/pc`, block payloads into the context).  Safe
//!   Rust cannot mutate through a shared `AVRefStruct` handle, so every
//!   `av_refstruct_replace(&dst, src)` becomes a deep copy
//!   (`dst = Some(Box::new(src.clone()))`).  This is unobservable in the
//!   bitstream bytes: the shared objects are only *read* after being stored
//!   (the CBS layer never mutates a parameter set in place once it is
//!   published), and the BSF injection path (`ff_cbs_lcevc_add_process_block`)
//!   moves the payload into the block.  Same convention as `cbs_h264.rs`.
//! * **`LCEVCRawEncodedData.data` is an owned copy** of the slice into the
//!   unit buffer (the C aliases `unit->data + data_offset`); `data_offset` /
//!   `data_size` are kept for fidelity.
//! * **SEI machinery is limited to the four types reachable from LCEVC.**
//!   `cbs_lcevc_syntax_template.c`'s `sei_payload` maps LCEVC
//!   `additional_info_type` 1/2/4/5 to SEI types 137/144/4/5 and calls
//!   `ff_cbs_sei_read_message` / `ff_cbs_sei_write_message`; any other
//!   additional-info type takes the raw-byte branch.  Only those four SEI
//!   payload readers/writers are ported (the rest of `cbs_sei_common_types`
//!   is unreachable from LCEVC).
//! * **Tracing is not modelled** (`ctx->trace_enable`, the per-element trace
//!   callbacks and `ff_cbs_trace_header` logging).  Tracing never changes the
//!   bitstream; the write-side `trace_enable = 0` two-pass trick of
//!   `process_block_list` is reduced to the two-pass size computation.
//! * `av_assert0` aborts are `debug_assert!` (or `assert!` where the C
//!   contract is a hard invariant).  Allocation failure is not modellable
//!   (`Vec` aborts on OOM); the `av_max_alloc` limit is not consulted.
//! * The write-side `put_bits_left < width` `AVERROR(ENOSPC)` checks are
//!   omitted: [`PutBitContext`] is growable and can never be exhausted
//!   (house convention, see `cbs_h264.rs`).  In-bounds writes are
//!   byte-identical.
//! * `ff_cbs_lcevc_find_process_block`'s C iterator (`LCEVCRawProcessBlock
//!   **iter`, NULL on the first call) is modelled as
//!   `Option<(unit_index, block_index)>` previous-match state; the return
//!   value is the `(unit_index, block_index)` pair (the C returns the block
//!   index and writes the unit pointer out).
//!
//! # Traps (bit-exactness)
//!
//! * `LCEVCRawSequenceConfig`: the extended profile/level escape
//!   (`profile_idc == 15 || level_idc == 15`) reads the 3/4-bit extended
//!   values **into `profile_idc` / `level_idc` again**, overwriting the
//!   original 4-bit fields.  The struct's `extended_profile_idc` /
//!   `extended_level_idc` fields are dead (never written by the template).
//!   Ported literally.
//! * `LCEVCRawVUI.sar_height` is `uint8_t` in the C header while the
//!   template reads `ub(16, sar_height)`: the value is **truncated to 8
//!   bits** on read and zero-extended on write.  A stream whose
//!   `sar_height > 255` therefore does not round-trip byte-exactly (an
//!   upstream FFmpeg bug, replicated).
//! * `cbs_read_multi_byte` accumulates into `uint64_t` with a 10-iteration
//!   cap; the shift wraps mod 2^64 in C (Rust `wrapping_shl`).  A value
//!   above `UINT32_MAX` after the loop is `AVERROR_INVALIDDATA`.
//! * `cbs_write_multi_byte(0)` writes a single `0x00` byte
//!   (`av_log2(0) == 0` → `len == 1`).
//! * `process_block` / `ff_cbs_sei_read_message`: when the trailing bits of
//!   a payload are all zero the C logs "Missing alignment bits" and
//!   **returns 0** (success), skipping the extension bits and the
//!   `payload_bit_equal_to_one`.  Ported literally.
//! * `process_block_list` READ builds the per-block `GetBitContext` over the
//!   *whole* NAL buffer with bit size `get_bits_count(rw) + 8 * payload_size`
//!   and then skips `get_bits_count(rw)` bits, so `get_bits_count()` inside
//!   a block is an **absolute** NAL bit position (this is what
//!   `encoded_data.data_offset` records).  The Rust port reproduces this by
//!   initialising the sub-context over `buffer[..byte_start + payload_size]`
//!   and skipping `byte_start * 8` bits.
//! * `encoded_data` READ computes `data_size = payload_size - pos / 8` where
//!   `pos` is the number of bits consumed by the surface flags and the byte
//!   alignment; the residual slice data is copied out of the unit buffer.
//! * `filler` READ loops `while (show_bits(rw, 8) == 0xaa)`; the payload
//!   size check afterwards is `!=` (not `<`).
//! * `h2645_packet_split` for LCEVC uses `lcevc_parse_nal_header`
//!   (forbidden_zero_bit == 0, forbidden_one_bit == 1, 5-bit type) and
//!   `min_size = 1` in `get_bit_length`.
//! * `ff_cbs_h2645_assemble_fragment` only *assigns* `frag.data_bit_padding`
//!   (never clears it) when the final unit carries padding.
//!
//! # Ported functions
//!
//! * `cbs_lcevc_split_fragment` / `cbs_lcevc_read_nal_unit` /
//!   `cbs_lcevc_write_nal_unit` / `cbs_lcevc_flush` / `cbs_lcevc_close`
//! * `ff_cbs_lcevc_alloc_process_block_payload` / `ff_cbs_lcevc_list_add` /
//!   `ff_cbs_lcevc_free_process_block_list` /
//!   `ff_cbs_lcevc_add_process_block` / `ff_cbs_lcevc_find_process_block` /
//!   `ff_cbs_lcevc_delete_process_block_type` /
//!   `ff_cbs_lcevc_process_block_find_type`
//! * `cbs_read_multi_byte` / `cbs_write_multi_byte`
//! * the whole `cbs_lcevc_syntax_template.c` (byte_alignment,
//!   rbsp_trailing_bits, nal_unit_header, global_config, sequence_config,
//!   picture_config, encoded_data, sei_payload, vui_parameters,
//!   additional_info, filler, process_block, process_block_list, nal)
//! * the LCEVC-reachable `cbs_sei.c` parts (`ff_cbs_sei_read_message` /
//!   `ff_cbs_sei_write_message`, the four payload readers/writers)
//! * `ff_h2645_packet_split` / `ff_h2645_extract_rbsp` /
//!   `ff_h2645_unit_requires_zero_byte` / `ff_cbs_h2645_fragment_add_nals` /
//!   `ff_cbs_h2645_write_slice_data` / `ff_cbs_h2645_assemble_fragment`
//!   (inlined, LCEVC codec_id)
//! * the range-checked bitstream primitives (`cbs_read_unsigned`,
//!   `cbs_read_ue_golomb`, `cbs_read_se_golomb`, `cbs_read_signed`, and the
//!   write counterparts)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::module_name_repetitions
)]

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_LCEVC, AV_CODEC_ID_VVC,
};
use rustmpeg_util::char::{av_log2, ff_ctz};
use rustmpeg_util::error::{averror, AVERROR_BUG, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING};
use rustmpeg_util::AV_INPUT_BUFFER_PADDING_SIZE;

/// `AVERROR(ENOMEM)` — POSIX `ENOMEM` is 12.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)` — POSIX `EINVAL` is 22.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)` — POSIX `ENOSYS` is 38.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(ENOSPC)` — POSIX `ENOSPC` is 28.
pub const AVERROR_ENOSPC: i32 = averror(28);
/// `AVERROR(EAGAIN)` — POSIX `EAGAIN` is 11.
pub const AVERROR_EAGAIN: i32 = averror(11);
/// `AVERROR(ENOENT)` — POSIX `ENOENT` is 2.
pub const AVERROR_ENOENT: i32 = averror(2);

// ---------------------------------------------------------------------------
// libavcodec/lcevc.h — NAL unit types, payload types, additional-info types
// ---------------------------------------------------------------------------

/// `LCEVC_NON_IDR_NUT` (lcevc.h).
pub const LCEVC_NON_IDR_NUT: u32 = 28;
/// `LCEVC_IDR_NUT` (lcevc.h).
pub const LCEVC_IDR_NUT: u32 = 29;

/// `LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG` (lcevc.h).
pub const LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG: u32 = 0;
/// `LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG` (lcevc.h).
pub const LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG: u32 = 1;
/// `LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG` (lcevc.h).
pub const LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG: u32 = 2;
/// `LCEVC_PAYLOAD_TYPE_ENCODED_DATA` (lcevc.h).
pub const LCEVC_PAYLOAD_TYPE_ENCODED_DATA: u32 = 3;
/// `LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED` (lcevc.h) — *not* in the CBS
/// descriptor table, so it takes the raw-byte process-block branch.
pub const LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED: u32 = 4;
/// `LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO` (lcevc.h).
pub const LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO: u32 = 5;
/// `LCEVC_PAYLOAD_TYPE_FILLER` (lcevc.h).
pub const LCEVC_PAYLOAD_TYPE_FILLER: u32 = 6;

/// `LCEVC_ADDITIONAL_INFO_TYPE_SEI` (lcevc.h).
pub const LCEVC_ADDITIONAL_INFO_TYPE_SEI: u32 = 0;
/// `LCEVC_ADDITIONAL_INFO_TYPE_VUI` (lcevc.h).
pub const LCEVC_ADDITIONAL_INFO_TYPE_VUI: u32 = 1;

/// `H2645_FLAG_IS_NALFF` (h2645_parse.h).
pub const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
/// `H2645_FLAG_SMALL_PADDING` (h2645_parse.h).
pub const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;
/// `H2645_FLAG_USE_REF` (h2645_parse.h).
pub const H2645_FLAG_USE_REF: i32 = 1 << 2;

// NAL unit type codes (h264.h / hevc/hevc.h / vvc.h) — only the ones
// `ff_h2645_unit_requires_zero_byte` needs.
/// `H264_NAL_SPS` (h264.h).
pub const H264_NAL_SPS: u32 = 7;
/// `H264_NAL_PPS` (h264.h).
pub const H264_NAL_PPS: u32 = 8;
/// `HEVC_NAL_VPS` (hevc/hevc.h).
pub const HEVC_NAL_VPS: u32 = 32;
/// `HEVC_NAL_SPS` (hevc/hevc.h).
pub const HEVC_NAL_SPS: u32 = 33;
/// `HEVC_NAL_PPS` (hevc/hevc.h).
pub const HEVC_NAL_PPS: u32 = 34;
/// `VVC_OPI_NUT` (vvc.h).
pub const VVC_OPI_NUT: u32 = 12;
/// `VVC_SUFFIX_APS_NUT` (vvc.h).
pub const VVC_SUFFIX_APS_NUT: u32 = 18;

/// `SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35` (sei.h).
pub const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: u32 = 4;
/// `SEI_TYPE_USER_DATA_UNREGISTERED` (sei.h).
pub const SEI_TYPE_USER_DATA_UNREGISTERED: u32 = 5;
/// `SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME` (sei.h).
pub const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: u32 = 137;
/// `SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO` (sei.h).
pub const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: u32 = 144;

/// `MAX_FRAGMENT_SEI_MESSAGES` (cbs_sei.c) — kept for fidelity; the LCEVC
/// additional-info path only ever reads a single SEI message.
pub const MAX_FRAGMENT_SEI_MESSAGES: i32 = 1024;

/// `MAX_UINT_BITS(length)` (cbs_internal.h): `((uint64_t)1 << length) - 1`.
///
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

/// `ff_ctz` (intmath.h) — count trailing zeros (0 for 0, like the C
/// `__builtin_ctz` UB path; callers guard).
#[inline]
pub fn cbs_ff_ctz(v: u32) -> u32 {
    v.trailing_zeros()
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_lcevc.h — raw syntax structures (field types/order exact)
// ---------------------------------------------------------------------------

/// `LCEVCRawNALUnitHeader` (cbs_lcevc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVCRawNALUnitHeader {
    /// `nal_unit_type` (`uint8_t`).
    pub nal_unit_type: u8,
    /// `reserved_flag` (`uint16_t`).
    pub reserved_flag: u16,
}

/// `LCEVCRawSequenceConfig` (cbs_lcevc.h).
///
/// Trap: the extended profile/level escape overwrites `profile_idc` /
/// `level_idc`; `extended_profile_idc` / `extended_level_idc` are dead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVCRawSequenceConfig {
    /// `profile_idc` (`uint8_t`).
    pub profile_idc: u8,
    /// `level_idc` (`uint8_t`).
    pub level_idc: u8,
    /// `sublevel_idc` (`uint8_t`).
    pub sublevel_idc: u8,
    /// `conformance_window_flag` (`uint8_t`).
    pub conformance_window_flag: u8,
    /// `reserved_zeros_5bit` (`uint8_t`).
    pub reserved_zeros_5bit: u8,
    /// `extended_profile_idc` (`uint8_t`, dead — see the trap above).
    pub extended_profile_idc: u8,
    /// `extended_level_idc` (`uint8_t`, dead — see the trap above).
    pub extended_level_idc: u8,
    /// `reserved_zeros_1bit` (`uint8_t`).
    pub reserved_zeros_1bit: u8,
    /// `conf_win_left_offset` (`uint32_t`).
    pub conf_win_left_offset: u32,
    /// `conf_win_right_offset` (`uint32_t`).
    pub conf_win_right_offset: u32,
    /// `conf_win_top_offset` (`uint32_t`).
    pub conf_win_top_offset: u32,
    /// `conf_win_bottom_offset` (`uint32_t`).
    pub conf_win_bottom_offset: u32,
}

/// `LCEVCRawGlobalConfig` (cbs_lcevc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVCRawGlobalConfig {
    /// `processed_planes_type_flag` (`uint8_t`).
    pub processed_planes_type_flag: u8,
    /// `resolution_type` (`uint8_t`).
    pub resolution_type: u8,
    /// `transform_type` (`uint8_t`).
    pub transform_type: u8,
    /// `chroma_sampling_type` (`uint8_t`).
    pub chroma_sampling_type: u8,
    /// `base_depth_type` (`uint8_t`).
    pub base_depth_type: u8,
    /// `enhancement_depth_type` (`uint8_t`).
    pub enhancement_depth_type: u8,
    /// `temporal_step_width_modifier_signalled_flag` (`uint8_t`).
    pub temporal_step_width_modifier_signalled_flag: u8,
    /// `predicted_residual_mode_flag` (`uint8_t`).
    pub predicted_residual_mode_flag: u8,
    /// `temporal_tile_intra_signalling_enabled_flag` (`uint8_t`).
    pub temporal_tile_intra_signalling_enabled_flag: u8,
    /// `temporal_enabled_flag` (`uint8_t`).
    pub temporal_enabled_flag: u8,
    /// `upsample_type` (`uint8_t`).
    pub upsample_type: u8,
    /// `level1_filtering_signalled_flag` (`uint8_t`).
    pub level1_filtering_signalled_flag: u8,
    /// `scaling_mode_level1` (`uint8_t`).
    pub scaling_mode_level1: u8,
    /// `scaling_mode_level2` (`uint8_t`).
    pub scaling_mode_level2: u8,
    /// `tile_dimensions_type` (`uint8_t`).
    pub tile_dimensions_type: u8,
    /// `user_data_enabled` (`uint8_t`).
    pub user_data_enabled: u8,
    /// `level1_depth_flag` (`uint8_t`).
    pub level1_depth_flag: u8,
    /// `chroma_step_width_flag` (`uint8_t`).
    pub chroma_step_width_flag: u8,
    /// `planes_type` (`uint8_t`).
    pub planes_type: u8,
    /// `reserved_zeros_4bit` (`uint8_t`).
    pub reserved_zeros_4bit: u8,
    /// `temporal_step_width_modifier` (`uint8_t`).
    pub temporal_step_width_modifier: u8,
    /// `upsampler_coeff1` (`uint16_t`).
    pub upsampler_coeff1: u16,
    /// `upsampler_coeff2` (`uint16_t`).
    pub upsampler_coeff2: u16,
    /// `upsampler_coeff3` (`uint16_t`).
    pub upsampler_coeff3: u16,
    /// `upsampler_coeff4` (`uint16_t`).
    pub upsampler_coeff4: u16,
    /// `level1_filtering_first_coefficient` (`uint8_t`).
    pub level1_filtering_first_coefficient: u8,
    /// `level1_filtering_second_coefficient` (`uint8_t`).
    pub level1_filtering_second_coefficient: u8,
    /// `custom_tile_width` (`uint16_t`).
    pub custom_tile_width: u16,
    /// `custom_tile_height` (`uint16_t`).
    pub custom_tile_height: u16,
    /// `reserved_zeros_5bit` (`uint16_t`).
    pub reserved_zeros_5bit: u16,
    /// `compression_type_entropy_enabled_per_tile_flag` (`uint8_t`).
    pub compression_type_entropy_enabled_per_tile_flag: u8,
    /// `compression_type_size_per_tile` (`uint8_t`).
    pub compression_type_size_per_tile: u8,
    /// `custom_resolution_width` (`uint16_t`).
    pub custom_resolution_width: u16,
    /// `custom_resolution_height` (`uint16_t`).
    pub custom_resolution_height: u16,
    /// `chroma_step_width_multiplier` (`uint8_t`).
    pub chroma_step_width_multiplier: u8,
}

/// `LCEVCRawPictureConfig` (cbs_lcevc.h).
///
/// `gc` is the C `LCEVCRawGlobalConfig *gc` RefStruct reference; the Rust
/// port deep-copies it (see the module docs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawPictureConfig {
    /// `no_enhancement_bit_flag` (`uint8_t`).
    pub no_enhancement_bit_flag: u8,
    /// `quant_matrix_mode` (`uint8_t`).
    pub quant_matrix_mode: u8,
    /// `dequant_offset_signalled_flag` (`uint8_t`).
    pub dequant_offset_signalled_flag: u8,
    /// `picture_type_bit_flag` (`uint8_t`).
    pub picture_type_bit_flag: u8,
    /// `temporal_refresh_bit_flag` (`uint8_t`).
    pub temporal_refresh_bit_flag: u8,
    /// `step_width_sublayer1_enabled_flag` (`uint8_t`).
    pub step_width_sublayer1_enabled_flag: u8,
    /// `step_width_sublayer2` (`uint16_t`).
    pub step_width_sublayer2: u16,
    /// `dithering_control_flag` (`uint8_t`).
    pub dithering_control_flag: u8,
    /// `reserved_zeros_4bit` (`uint8_t`).
    pub reserved_zeros_4bit: u8,
    /// `temporal_signalling_present_flag` (`uint8_t`).
    pub temporal_signalling_present_flag: u8,
    /// `field_type_bit_flag` (`uint8_t`).
    pub field_type_bit_flag: u8,
    /// `reserved_zeros_7bit` (`uint8_t`).
    pub reserved_zeros_7bit: u8,
    /// `step_width_sublayer1` (`uint16_t`).
    pub step_width_sublayer1: u16,
    /// `level1_filtering_enabled_flag` (`uint8_t`).
    pub level1_filtering_enabled_flag: u8,
    /// `qm_coefficient_0[16]` (`uint8_t[16]`).
    pub qm_coefficient_0: [u8; 16],
    /// `qm_coefficient_1[16]` (`uint8_t[16]`).
    pub qm_coefficient_1: [u8; 16],
    /// `dequant_offset_mode_flag` (`uint8_t`).
    pub dequant_offset_mode_flag: u8,
    /// `dequant_offset` (`uint8_t`).
    pub dequant_offset: u8,
    /// `dithering_type` (`uint8_t`).
    pub dithering_type: u8,
    /// `reserverd_zero` (`uint8_t`, spelling from the C header).
    pub reserverd_zero: u8,
    /// `dithering_strength` (`uint8_t`).
    pub dithering_strength: u8,
    /// `reserved_zeros_5bit` (`uint8_t`).
    pub reserved_zeros_5bit: u8,
    /// `gc` (`LCEVCRawGlobalConfig *`, RefStruct reference).
    pub gc: Option<Box<LCEVCRawGlobalConfig>>,
}

/// `LCEVCRawEncodedData` (cbs_lcevc.h).
///
/// `data` is an owned copy of the C slice `unit->data + data_offset`
/// (`data_offset` / `data_size` are kept for fidelity).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawEncodedData {
    /// `nal_unit_header` (`LCEVCRawNALUnitHeader`).
    pub nal_unit_header: LCEVCRawNALUnitHeader,
    /// `surfaces_entropy_enabled_flag[3][3][16]` (`uint8_t`).
    pub surfaces_entropy_enabled_flag: [[[u8; 16]; 3]; 3],
    /// `surfaces_rle_only_flag[3][3][16]` (`uint8_t`).
    pub surfaces_rle_only_flag: [[[u8; 16]; 3]; 3],
    /// `temporal_surfaces_entropy_enabled_flag[3]` (`uint8_t`).
    pub temporal_surfaces_entropy_enabled_flag: [u8; 3],
    /// `temporal_surfaces_rle_only_flag[3]` (`uint8_t`).
    pub temporal_surfaces_rle_only_flag: [u8; 3],
    /// `data` (owned copy of the C `uint8_t *data` slice).
    pub data: Vec<u8>,
    /// `data_offset` (`ptrdiff_t`).
    pub data_offset: usize,
    /// `data_size` (`size_t`).
    pub data_size: usize,
    /// `sc` (`LCEVCRawSequenceConfig *`, RefStruct reference).
    pub sc: Option<Box<LCEVCRawSequenceConfig>>,
    /// `gc` (`LCEVCRawGlobalConfig *`, RefStruct reference).
    pub gc: Option<Box<LCEVCRawGlobalConfig>>,
    /// `pc` (`LCEVCRawPictureConfig *`, RefStruct reference).
    pub pc: Option<Box<LCEVCRawPictureConfig>>,
}

/// `LCEVCRawVUI` (cbs_lcevc.h).
///
/// Trap: `sar_height` is `uint8_t` in C while the template reads 16 bits
/// (truncated on read, zero-extended on write).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVCRawVUI {
    /// `aspect_ratio_info_present_flag` (`uint8_t`).
    pub aspect_ratio_info_present_flag: u8,
    /// `aspect_ratio_idc` (`uint8_t`).
    pub aspect_ratio_idc: u8,
    /// `sar_width` (`uint16_t`).
    pub sar_width: u16,
    /// `sar_height` (`uint8_t` — truncated, see the trap).
    pub sar_height: u8,
    /// `overscan_info_present_flag` (`uint8_t`).
    pub overscan_info_present_flag: u8,
    /// `overscan_appropriate_flag` (`uint8_t`).
    pub overscan_appropriate_flag: u8,
    /// `video_signal_type_present_flag` (`uint8_t`).
    pub video_signal_type_present_flag: u8,
    /// `video_format` (`uint8_t`).
    pub video_format: u8,
    /// `video_full_range_flag` (`uint8_t`).
    pub video_full_range_flag: u8,
    /// `colour_description_present_flag` (`uint8_t`).
    pub colour_description_present_flag: u8,
    /// `colour_primaries` (`uint8_t`).
    pub colour_primaries: u8,
    /// `transfer_characteristics` (`uint8_t`).
    pub transfer_characteristics: u8,
    /// `matrix_coefficients` (`uint8_t`).
    pub matrix_coefficients: u8,
    /// `chroma_loc_info_present_flag` (`uint8_t`).
    pub chroma_loc_info_present_flag: u8,
    /// `chroma_sample_loc_type_top_field` (`uint8_t`).
    pub chroma_sample_loc_type_top_field: u8,
    /// `chroma_sample_loc_type_bottom_field` (`uint8_t`).
    pub chroma_sample_loc_type_bottom_field: u8,
}

/// `LCEVCRawSEI` (cbs_lcevc.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawSEI {
    /// `message` (`SEIRawMessage`).
    pub message: SEIRawMessage,
    /// `payload_type` (`uint8_t`).
    pub payload_type: u8,
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
    /// `payload` / `payload_ref` (raw byte buffer for unknown SEI types).
    pub payload: Option<Vec<u8>>,
}

/// `LCEVCRawAdditionalInfo` (cbs_lcevc.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawAdditionalInfo {
    /// `additional_info_type` (`uint8_t`).
    pub additional_info_type: u8,
    /// `sei` (`LCEVCRawSEI`).
    pub sei: LCEVCRawSEI,
    /// `vui` (`LCEVCRawVUI`).
    pub vui: LCEVCRawVUI,
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
    /// `payload` / `payload_ref` (raw byte buffer).
    pub payload: Option<Vec<u8>>,
}

/// `LCEVCRawFiller` (cbs_lcevc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVCRawFiller {
    /// `filler_size` (`uint32_t`).
    pub filler_size: u32,
}

/// Process-block payload (the C `void *payload` + `void *payload_ref`).
///
/// The enum discriminates the descriptor-table dispatch; `Unknown` is the
/// raw-byte branch for payload types outside the table (e.g.
/// `LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum LcevcPayload {
    /// No payload (zeroed block).
    #[default]
    None,
    /// `LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG`.
    SequenceConfig(LCEVCRawSequenceConfig),
    /// `LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG`.
    GlobalConfig(LCEVCRawGlobalConfig),
    /// `LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG`.
    PictureConfig(LCEVCRawPictureConfig),
    /// `LCEVC_PAYLOAD_TYPE_ENCODED_DATA`.
    EncodedData(LCEVCRawEncodedData),
    /// `LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO`.
    AdditionalInfo(LCEVCRawAdditionalInfo),
    /// `LCEVC_PAYLOAD_TYPE_FILLER`.
    Filler(LCEVCRawFiller),
    /// Unknown payload type: `payload_size` raw bytes.
    Unknown(Vec<u8>),
}

/// `LCEVCRawProcessBlock` (cbs_lcevc.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawProcessBlock {
    /// `payload_type` (`uint32_t`).
    pub payload_type: u32,
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
    /// `payload` / `payload_ref`.
    pub payload: LcevcPayload,
    /// `extension_data` (`uint8_t *`, RefStruct reference).
    pub extension_data: Option<Vec<u8>>,
    /// `extension_bit_length` (`size_t`).
    pub extension_bit_length: usize,
}

/// `LCEVCRawProcessBlockList` (cbs_lcevc.h).
///
/// `nb_blocks` / `nb_blocks_allocated` follow the C geometric growth
/// (0 → 1 → 3 → 7 → 15 …); the Rust `Vec` keeps `len == nb_blocks`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawProcessBlockList {
    /// `blocks` (`LCEVCRawProcessBlock *`).
    pub blocks: Vec<LCEVCRawProcessBlock>,
    /// `nb_blocks` (`int`).
    pub nb_blocks: i32,
    /// `nb_blocks_allocated` (`int`).
    pub nb_blocks_allocated: i32,
}

/// `LCEVCRawNAL` (cbs_lcevc.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LCEVCRawNAL {
    /// `nal_unit_header` (`LCEVCRawNALUnitHeader`).
    pub nal_unit_header: LCEVCRawNALUnitHeader,
    /// `process_block_list` (`LCEVCRawProcessBlockList`).
    pub process_block_list: LCEVCRawProcessBlockList,
}

/// `LCEVCProcessBlockState` (cbs_lcevc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVCProcessBlockState {
    /// `payload_type` (`uint32_t`).
    pub payload_type: u32,
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
    /// `extension_present` (`uint8_t`).
    pub extension_present: u8,
}

/// `LCEVCProcessBlockTypeDescriptor` (cbs_lcevc.h).
///
/// The C carries `read` / `write` function pointers; the Rust dispatch is a
/// `match` on [`LcevcPayload`] in [`process_block`].
#[derive(Debug, Clone, Copy)]
pub struct LCEVCProcessBlockTypeDescriptor {
    /// `payload_type` (`int`, -1 ends the C array).
    pub payload_type: i32,
    /// `payload_size` (`size_t`, `sizeof` the decomposed structure).
    pub payload_size: usize,
}

/// `cbs_lcevc_process_block_types[]` (cbs_lcevc.c) — the descriptor table.
pub static CBS_LCEVC_PROCESS_BLOCK_TYPES: [LCEVCProcessBlockTypeDescriptor; 6] = [
    LCEVCProcessBlockTypeDescriptor {
        payload_type: LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG as i32,
        payload_size: core::mem::size_of::<LCEVCRawSequenceConfig>(),
    },
    LCEVCProcessBlockTypeDescriptor {
        payload_type: LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG as i32,
        payload_size: core::mem::size_of::<LCEVCRawGlobalConfig>(),
    },
    LCEVCProcessBlockTypeDescriptor {
        payload_type: LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG as i32,
        payload_size: core::mem::size_of::<LCEVCRawPictureConfig>(),
    },
    LCEVCProcessBlockTypeDescriptor {
        payload_type: LCEVC_PAYLOAD_TYPE_ENCODED_DATA as i32,
        payload_size: core::mem::size_of::<LCEVCRawEncodedData>(),
    },
    LCEVCProcessBlockTypeDescriptor {
        payload_type: LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO as i32,
        payload_size: core::mem::size_of::<LCEVCRawAdditionalInfo>(),
    },
    LCEVCProcessBlockTypeDescriptor {
        payload_type: LCEVC_PAYLOAD_TYPE_FILLER as i32,
        payload_size: core::mem::size_of::<LCEVCRawFiller>(),
    },
];

/// `CodedBitstreamLCEVCContext` (cbs_lcevc.h).
///
/// The C embeds a `CodedBitstreamH2645Context common`; the Rust port flattens
/// the two fields LCEVC observes (`mp4`, `nal_length_size`) and drops the
/// transient `read_packet` (only used inside `split_fragment`).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamLCEVCContext {
    /// `common.mp4` — set when the fragment came from an LVCC header.
    pub mp4: bool,
    /// `common.nal_length_size`.
    pub nal_length_size: i32,
    /// `dithering_control_flag` (`int`).
    pub dithering_control_flag: i32,
    /// `sc` (`LCEVCRawSequenceConfig *`, RefStruct reference).
    pub sc: Option<Box<LCEVCRawSequenceConfig>>,
    /// `gc` (`LCEVCRawGlobalConfig *`, RefStruct reference).
    pub gc: Option<Box<LCEVCRawGlobalConfig>>,
    /// `pc` (`LCEVCRawPictureConfig *`, RefStruct reference).
    pub pc: Option<Box<LCEVCRawPictureConfig>>,
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_sei.h — the SEI structures reachable from LCEVC
// ---------------------------------------------------------------------------

/// `SEIRawFillerPayload` (cbs_sei.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawFillerPayload {
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
}

/// `SEIRawUserDataRegistered` (cbs_sei.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataRegistered {
    /// `itu_t_t35_country_code` (`uint8_t`).
    pub itu_t_t35_country_code: u8,
    /// `itu_t_t35_country_code_extension_byte` (`uint8_t`).
    pub itu_t_t35_country_code_extension_byte: u8,
    /// `data` (owned copy of the C `uint8_t *data` slice).
    pub data: Vec<u8>,
    /// `data_length` (`size_t`).
    pub data_length: usize,
}

/// `SEIRawUserDataUnregistered` (cbs_sei.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawUserDataUnregistered {
    /// `uuid_iso_iec_11578[16]` (`uint8_t[16]`).
    pub uuid_iso_iec_11578: [u8; 16],
    /// `data` (owned copy of the C `uint8_t *data` slice).
    pub data: Vec<u8>,
    /// `data_length` (`size_t`).
    pub data_length: usize,
}

/// `SEIRawMasteringDisplayColourVolume` (cbs_sei.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawMasteringDisplayColourVolume {
    /// `display_primaries_x[3]` (`uint16_t[3]`).
    pub display_primaries_x: [u16; 3],
    /// `display_primaries_y[3]` (`uint16_t[3]`).
    pub display_primaries_y: [u16; 3],
    /// `white_point_x` (`uint16_t`).
    pub white_point_x: u16,
    /// `white_point_y` (`uint16_t`).
    pub white_point_y: u16,
    /// `max_display_mastering_luminance` (`uint32_t`).
    pub max_display_mastering_luminance: u32,
    /// `min_display_mastering_luminance` (`uint32_t`).
    pub min_display_mastering_luminance: u32,
}

/// `SEIRawContentLightLevelInfo` (cbs_sei.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIRawContentLightLevelInfo {
    /// `max_content_light_level` (`uint16_t`).
    pub max_content_light_level: u16,
    /// `max_pic_average_light_level` (`uint16_t`).
    pub max_pic_average_light_level: u16,
}

/// SEI message payload (the C `void *payload` + `void *payload_ref`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SeiPayload {
    /// No payload (zeroed message).
    #[default]
    None,
    /// `SEI_TYPE_FILLER_PAYLOAD`.
    Filler(SEIRawFillerPayload),
    /// `SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35`.
    UserDataRegistered(SEIRawUserDataRegistered),
    /// `SEI_TYPE_USER_DATA_UNREGISTERED`.
    UserDataUnregistered(SEIRawUserDataUnregistered),
    /// `SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME`.
    MasteringDisplayColourVolume(SEIRawMasteringDisplayColourVolume),
    /// `SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO`.
    ContentLightLevelInfo(SEIRawContentLightLevelInfo),
    /// Unknown SEI type: `payload_size` raw bytes.
    Unknown(Vec<u8>),
}

/// `SEIRawMessage` (cbs_sei.h).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SEIRawMessage {
    /// `payload_type` (`uint32_t`).
    pub payload_type: u32,
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
    /// `payload` / `payload_ref`.
    pub payload: SeiPayload,
    /// `extension_data` (`uint8_t *`, RefStruct reference).
    pub extension_data: Option<Vec<u8>>,
    /// `extension_bit_length` (`size_t`).
    pub extension_bit_length: usize,
}

/// `SEIMessageState` (cbs_sei.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SEIMessageState {
    /// `payload_type` (`uint32_t`).
    pub payload_type: u32,
    /// `payload_size` (`uint32_t`).
    pub payload_size: u32,
    /// `extension_present` (`uint8_t`).
    pub extension_present: u8,
}

// ---------------------------------------------------------------------------
// libavcodec/cbs.h / cbs_internal.h — the framework types LCEVC observes
// ---------------------------------------------------------------------------

/// `CodedBitstreamUnit` (cbs.h) — LCEVC form.
///
/// The C `uint8_t *data` + `size_t data_size` + `AVBufferRef *data_ref`
/// become an owned `Vec<u8>` plus `data_size` / `data_bit_padding`.
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamUnit {
    /// Codec-specific type of this unit (`type`).
    pub type_: u32,
    /// Unit data (`data`); `data[..data_size]` is the logical view.
    pub data: Vec<u8>,
    /// Number of meaningful bytes (`data_size`).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte (`data_bit_padding`).
    pub data_bit_padding: usize,
    /// Decomposed form (`content`); only `LCEVCRawNAL` for IDR/NON_IDR.
    pub content: Option<Box<LCEVCRawNAL>>,
}

/// `CodedBitstreamFragment` (cbs.h) — LCEVC form.
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamFragment {
    /// Fragment data (`data`); `data[..data_size]` is the logical view.
    pub data: Vec<u8>,
    /// Number of meaningful bytes (`data_size`).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte (`data_bit_padding`).
    pub data_bit_padding: usize,
    /// Number of units (`nb_units`).
    pub nb_units: i32,
    /// Number of allocated unit slots (`nb_units_allocated`); follows the C
    /// geometric growth (0 → 1 → 3 → 7 → 15 …).
    pub nb_units_allocated: i32,
    /// The units array (`units`); the first `nb_units` are valid.
    pub units: Vec<CodedBitstreamUnit>,
}

// ---------------------------------------------------------------------------
// libavcodec/cbs.c + cbs_h2645.c — range-checked bitstream primitives
// ---------------------------------------------------------------------------

/// `ff_cbs_read_unsigned` (cbs.c).
pub fn cbs_read_unsigned(
    gbc: &mut GetBitContext,
    width: i32,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    debug_assert!((1..=32).contains(&width));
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
    debug_assert!((1..=32).contains(&width));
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
    debug_assert!((1..=32).contains(&width));
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "Value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    pbc.put_bits(width, u64::from(value));
    Ok(())
}

/// `ff_cbs_write_simple_unsigned` (cbs.c).
pub fn cbs_write_simple_unsigned(
    pbc: &mut PutBitContext,
    width: i32,
    value: u32,
) -> Result<(), i32> {
    cbs_write_unsigned(pbc, width, value, 0, max_uint_bits(width) as u32)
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
        pbc.put_bits(len + 1, u64::from(value.wrapping_add(1)));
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
        pbc.put_bits(len + 1, u64::from(uvalue.wrapping_add(1)));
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
    debug_assert!((1..=32).contains(&width));
    if value < range_min || value > range_max {
        av_log(None, AV_LOG_ERROR, "Signed value out of range.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    pbc.put_bits(width, u64::from(value as u32));
    Ok(())
}

/// `cbs_read_multi_byte` (cbs_lcevc.c).
///
/// The C accumulates into `uint64_t` (shift wraps mod 2^64) with a
/// 10-iteration cap; a final value above `UINT32_MAX` is
/// `AVERROR_INVALIDDATA`.
pub fn cbs_read_multi_byte(gbc: &mut GetBitContext, write_to: &mut u32) -> i32 {
    let mut value: u64 = 0;
    for _ in 0..10 {
        if gbc.bits_left() < 8 {
            av_log(None, AV_LOG_ERROR, "Invalid multi byte: bitstream ended.\n");
            return AVERROR_INVALIDDATA;
        }
        let byte = gbc.get_bits(8);
        value = value.wrapping_shl(7) | u64::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            break;
        }
    }
    if value > u64::from(u32::MAX) {
        return AVERROR_INVALIDDATA;
    }
    *write_to = value as u32;
    0
}

/// `cbs_write_multi_byte` (cbs_lcevc.c).
///
/// `av_log2(0) == 0` → `len == 1`, so value 0 writes a single `0x00`.
pub fn cbs_write_multi_byte(pbc: &mut PutBitContext, value: u32) -> i32 {
    let len = (av_log2(value) + 7) / 7;
    for i in (0..len).rev() {
        let mut byte = (value >> (7 * i)) & 0x7f;
        if i > 0 {
            byte |= 0x80;
        }
        pbc.put_bits(8, u64::from(byte));
    }
    0
}

/// `ff_cbs_h2645_read_more_rbsp_data` (cbs_h2645.c).
pub fn ff_cbs_h2645_read_more_rbsp_data(gbc: &GetBitContext) -> i32 {
    let bits_left = gbc.bits_left();
    if bits_left > 8 {
        return 1;
    }
    if bits_left == 0 {
        return 0;
    }
    if gbc.show_bits(bits_left) & max_uint_bits(bits_left - 1) as u32 != 0 {
        return 1;
    }
    0
}

// ---------------------------------------------------------------------------
// The read/write syntax template.
//
// cbs_lcevc.c includes cbs_lcevc_syntax_template.c twice with different
// macros (READ / WRITE).  Rust expresses this once: every syntax function is
// generic over CbsRw, implemented by GetBitContext (read) and PutBitContext
// (write).  Field accesses go through &mut so the read impl stores the parsed
// value and the write impl serialises the current one; infer() assigns on
// read and range-checks on write, exactly like the C macros.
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
    fn xi_i8(&mut self, f: &mut i8, width: i32, min: i32, max: i32) -> Result<(), i32>;
    fn xi_i16(&mut self, f: &mut i16, width: i32, min: i32, max: i32) -> Result<(), i32>;
    fn xi_i32(&mut self, f: &mut i32, width: i32, min: i32, max: i32) -> Result<(), i32>;
    fn xse_i8(&mut self, f: &mut i8, min: i32, max: i32) -> Result<(), i32>;
    fn xse_i16(&mut self, f: &mut i16, min: i32, max: i32) -> Result<(), i32>;
    fn xse_i32(&mut self, f: &mut i32, min: i32, max: i32) -> Result<(), i32>;
    /// `xmb(name, var)` — the multi-byte (7-bit continuation) integer.
    fn xmb_u32(&mut self, f: &mut u32) -> Result<(), i32>;
    /// `fixed(width, name, value)` — consume `width` bits equal to `value`.
    fn fixed(&mut self, width: i32, value: u32) -> Result<(), i32>;
    /// `bit_position(rw)` — `get_bits_count` / `put_bits_count`.
    fn bit_position(&self) -> i32;
    /// `show_bits(rw, n)` — peek without consuming (read side only).
    fn show_bits(&self, n: i32) -> u32;
    fn infer_u8(&mut self, f: &mut u8, value: u8) -> Result<(), i32>;
    fn infer_u16(&mut self, f: &mut u16, value: u16) -> Result<(), i32>;
    fn infer_u32(&mut self, f: &mut u32, value: u32) -> Result<(), i32>;
    fn infer_i8(&mut self, f: &mut i8, value: i8) -> Result<(), i32>;
    fn infer_i16(&mut self, f: &mut i16, value: i16) -> Result<(), i32>;
    fn infer_i32(&mut self, f: &mut i32, value: i32) -> Result<(), i32>;

    // --- LCEVC-specific extensions (the C #ifdef READ / #ifdef WRITE split) ---

    /// `GetBitContext tmp = *rw` / `PutBitContext start_state = *rw`.
    fn clone_ctx(&self) -> Self;
    /// `skip_bits_long` (read) / no-op (write).
    fn skip_bits_long(&mut self, n: i32);
    /// `get_bits` (read) / 0 (write).
    fn get_bits_u32(&mut self, n: i32) -> u32;
    /// `ff_cbs_h2645_write_slice_data` (write) / `AVERROR_BUG` (read).
    fn write_slice_data(
        &mut self,
        data: &[u8],
        data_size: usize,
        data_bit_start: i32,
    ) -> Result<(), i32>;
    /// `FUNC(process_block_list)` — the per-direction dispatch (the C
    /// `#ifdef READ` / `#ifdef WRITE` bodies differ structurally: the read
    /// side builds a sub-`GetBitContext` per block).
    fn process_block_list(
        &mut self,
        lcevc: &mut CodedBitstreamLCEVCContext,
        list: &mut LCEVCRawProcessBlockList,
        nal_unit_type: u32,
    ) -> Result<(), i32>;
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
    fn xmb_u32(&mut self, f: &mut u32) -> Result<(), i32> {
        if cbs_read_multi_byte(self, f) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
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
    fn show_bits(&self, n: i32) -> u32 {
        GetBitContext::show_bits(self, n)
    }
    fn clone_ctx(&self) -> Self {
        *self
    }
    fn skip_bits_long(&mut self, n: i32) {
        GetBitContext::skip_bits_long(self, n);
    }
    fn get_bits_u32(&mut self, n: i32) -> u32 {
        GetBitContext::get_bits(self, n)
    }
    fn write_slice_data(
        &mut self,
        _data: &[u8],
        _data_size: usize,
        _data_bit_start: i32,
    ) -> Result<(), i32> {
        Err(AVERROR_BUG)
    }
    fn process_block_list(
        &mut self,
        lcevc: &mut CodedBitstreamLCEVCContext,
        list: &mut LCEVCRawProcessBlockList,
        nal_unit_type: u32,
    ) -> Result<(), i32> {
        process_block_list_read(lcevc, self, list, nal_unit_type)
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
    fn xmb_u32(&mut self, f: &mut u32) -> Result<(), i32> {
        if cbs_write_multi_byte(self, *f) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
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
    fn show_bits(&self, _n: i32) -> u32 {
        0
    }
    fn clone_ctx(&self) -> Self {
        self.clone()
    }
    fn skip_bits_long(&mut self, _n: i32) {}
    fn get_bits_u32(&mut self, _n: i32) -> u32 {
        0
    }
    fn write_slice_data(
        &mut self,
        data: &[u8],
        data_size: usize,
        data_bit_start: i32,
    ) -> Result<(), i32> {
        ff_cbs_h2645_write_slice_data(self, data, data_size, data_bit_start)
    }
    fn process_block_list(
        &mut self,
        lcevc: &mut CodedBitstreamLCEVCContext,
        list: &mut LCEVCRawProcessBlockList,
        nal_unit_type: u32,
    ) -> Result<(), i32> {
        process_block_list_write(lcevc, self, list, nal_unit_type)
    }
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_sei_syntax_template.c — the four SEI payloads reachable
// from LCEVC additional-info blocks.
// ---------------------------------------------------------------------------

/// `SEI_FUNC(filler_payload)` (cbs_sei_syntax_template.c).
pub fn sei_filler_payload<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    if rw.read_mode() {
        current.payload_size = state.payload_size;
    }
    for _ in 0..current.payload_size {
        rw.fixed(8, 0xff)?; // ff_byte
    }
    Ok(())
}

/// `SEI_FUNC(user_data_registered)` (cbs_sei_syntax_template.c).
pub fn sei_user_data_registered<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    rw.xu_u8(&mut current.itu_t_t35_country_code, 8, 0, 255)?;
    let i: usize = if current.itu_t_t35_country_code != 0xff {
        1
    } else {
        rw.xu_u8(
            &mut current.itu_t_t35_country_code_extension_byte,
            8,
            0,
            255,
        )?;
        2
    };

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
        rw.xu_u8(&mut current.data[j], 8, 0, 255)?; // itu_t_t35_payload_byte
    }
    Ok(())
}

/// `SEI_FUNC(user_data_unregistered)` (cbs_sei_syntax_template.c).
pub fn sei_user_data_unregistered<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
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
        rw.xu_u8(&mut current.data[i], 8, 0, 255)?; // user_data_payload_byte
    }
    Ok(())
}

/// `SEI_FUNC(mastering_display_colour_volume)` (cbs_sei_syntax_template.c).
pub fn sei_mastering_display_colour_volume<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawMasteringDisplayColourVolume,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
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

/// `SEI_FUNC(content_light_level_info)` (cbs_sei_syntax_template.c).
pub fn sei_content_light_level_info<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawContentLightLevelInfo,
    _state: &mut SEIMessageState,
) -> Result<(), i32> {
    rw.xu_u16(&mut current.max_content_light_level, 16, 0, 65535)?;
    rw.xu_u16(&mut current.max_pic_average_light_level, 16, 0, 65535)?;
    Ok(())
}

/// `ff_cbs_sei_find_type` for the LCEVC codec_id: the codec-specific lists
/// are empty (H.264/H.265/H.266 only), so only the common types are
/// searched — and only the four reachable from LCEVC are ported.
fn sei_find_type(payload_type: u32) -> bool {
    matches!(
        payload_type,
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35
            | SEI_TYPE_USER_DATA_UNREGISTERED
            | SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME
            | SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO
    )
}

/// `ff_cbs_sei_alloc_message_payload` — zeroed payload for a known type.
fn sei_alloc_payload(payload_type: u32) -> SeiPayload {
    match payload_type {
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => {
            SeiPayload::UserDataRegistered(SEIRawUserDataRegistered::default())
        }
        SEI_TYPE_USER_DATA_UNREGISTERED => {
            SeiPayload::UserDataUnregistered(SEIRawUserDataUnregistered::default())
        }
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => {
            SeiPayload::MasteringDisplayColourVolume(
                SEIRawMasteringDisplayColourVolume::default(),
            )
        }
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => {
            SeiPayload::ContentLightLevelInfo(SEIRawContentLightLevelInfo::default())
        }
        _ => SeiPayload::None,
    }
}

/// Payload dispatch (the C `desc->read` / `desc->write` function pointers).
fn sei_payload_rw<R: CbsRw>(
    rw: &mut R,
    payload: &mut SeiPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    match payload {
        SeiPayload::Filler(p) => sei_filler_payload(rw, p, state),
        SeiPayload::UserDataRegistered(p) => sei_user_data_registered(rw, p, state),
        SeiPayload::UserDataUnregistered(p) => sei_user_data_unregistered(rw, p, state),
        SeiPayload::MasteringDisplayColourVolume(p) => {
            sei_mastering_display_colour_volume(rw, p, state)
        }
        SeiPayload::ContentLightLevelInfo(p) => sei_content_light_level_info(rw, p, state),
        SeiPayload::None | SeiPayload::Unknown(_) => Ok(()),
    }
}

/// `ff_cbs_sei_read_message` (cbs_sei.c + cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_read_message<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawMessage,
) -> Result<(), i32> {
    if sei_find_type(current.payload_type) {
        current.payload = sei_alloc_payload(current.payload_type);
        let mut state = SEIMessageState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        let start_position = rw.bit_position();
        sei_payload_rw(rw, &mut current.payload, &mut state)?;
        let current_position = rw.bit_position();
        let bits_written = current_position - start_position;

        if rw.bit_position() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            // C: size_t bits_left = 8 * current->payload_size - bits_written;
            // (uint32_t arithmetic, then widened)
            let bits_left: u64 = u64::from(
                8u32
                    .wrapping_mul(current.payload_size)
                    .wrapping_sub(bits_written as u32),
            );
            let mut tmp = rw.clone_ctx();
            if bits_left > 8 {
                tmp.skip_bits_long((bits_left - 8) as i32);
            }
            let trailing_bits = tmp.get_bits_u32(bits_left.min(8) as i32);
            if trailing_bits == 0 {
                // The trailing bits must contain a bit_equal_to_one.
                return Err(AVERROR_INVALIDDATA);
            }
            let trailing_zero_bits = cbs_ff_ctz(trailing_bits) as u64;
            current.extension_bit_length = (bits_left - 1 - trailing_zero_bits) as usize;

            if current.extension_bit_length > 0 {
                current.extension_data =
                    Some(vec![0u8; (current.extension_bit_length + 7) / 8]);
                let data = current
                    .extension_data
                    .as_mut()
                    .ok_or(AVERROR_INVALIDDATA)?;
                let mut bl = current.extension_bit_length;
                let mut i = 0;
                while bl > 0 {
                    let length = bl.min(8) as i32;
                    rw.xu_u8(
                        &mut data[i],
                        length,
                        0,
                        max_uint_bits(length) as u32,
                    )?; // reserved_payload_extension_data
                    bl -= length as usize;
                    i += 1;
                }
            }

            rw.fixed(1, 1)?; // bit_equal_to_one
            while rw.bit_position() % 8 != 0 {
                rw.fixed(1, 0)?; // bit_equal_to_zero
            }
        }
    } else {
        let mut data = vec![0u8; current.payload_size as usize];
        for i in 0..current.payload_size as usize {
            rw.xu_u8(&mut data[i], 8, 0, 255)?; // payload_byte
        }
        current.payload = SeiPayload::Unknown(data);
    }
    Ok(())
}

/// `ff_cbs_sei_write_message` (cbs_sei.c + cbs_sei_syntax_template.c).
pub fn ff_cbs_sei_write_message<R: CbsRw>(
    rw: &mut R,
    current: &mut SEIRawMessage,
) -> Result<(), i32> {
    if sei_find_type(current.payload_type) {
        let mut state = SEIMessageState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        let start_position = rw.bit_position();
        sei_payload_rw(rw, &mut current.payload, &mut state)?;
        let current_position = rw.bit_position();
        let bits_written = current_position - start_position;

        if rw.bit_position() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            if current.extension_bit_length > 0 {
                let ext = current
                    .extension_data
                    .as_ref()
                    .ok_or(AVERROR_INVALIDDATA)?;
                let mut bl = current.extension_bit_length;
                let mut i = 0;
                while bl > 0 {
                    let length = bl.min(8) as i32;
                    let value = ext.get(i).copied().ok_or(AVERROR_INVALIDDATA)?;
                    let mut v = value;
                    rw.xu_u8(&mut v, length, 0, max_uint_bits(length) as u32)?;
                    bl -= length as usize;
                    i += 1;
                }
            }
            rw.fixed(1, 1)?; // bit_equal_to_one
            while rw.bit_position() % 8 != 0 {
                rw.fixed(1, 0)?; // bit_equal_to_zero
            }
        }

        current.payload_size = ((rw.bit_position() - start_position) / 8) as u32;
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
            let mut v = data[i];
            rw.xu_u8(&mut v, 8, 0, 255)?; // payload_byte
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_lcevc_syntax_template.c — the LCEVC syntax functions
// ---------------------------------------------------------------------------

/// `FUNC(byte_alignment)` — ISO/IEC 23094-2:2021/FDAM 1:2023(E) 7.3.12.
pub fn byte_alignment<R: CbsRw>(rw: &mut R) -> Result<(), i32> {
    while rw.bit_position() % 8 != 0 {
        rw.fixed(1, 0)?; // alignment_bit_equal_to_zero
    }
    Ok(())
}

/// `FUNC(rbsp_trailing_bits)`.
pub fn rbsp_trailing_bits<R: CbsRw>(rw: &mut R) -> Result<(), i32> {
    rw.fixed(1, 1)?; // rbsp_stop_one_bit
    while rw.bit_position() % 8 != 0 {
        rw.fixed(1, 0)?; // rbsp_alignment_zero_bit
    }
    Ok(())
}

/// `FUNC(nal_unit_header)`.
pub fn nal_unit_header<R: CbsRw>(
    rw: &mut R,
    current: &mut LCEVCRawNALUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    rw.fixed(1, 0)?; // forbidden_zero_bit
    rw.fixed(1, 1)?; // forbidden_one_bit
    rw.xu_u8(&mut current.nal_unit_type, 5, 0, 31)?;

    if (1u32 << current.nal_unit_type) & valid_type_mask == 0 {
        av_log(None, AV_LOG_ERROR, "Invalid NAL unit type.\n");
        return Err(AVERROR_INVALIDDATA);
    }

    rw.xu_u16(&mut current.reserved_flag, 9, 0, 511)?;
    Ok(())
}

/// `LCEVC_BLOCK_FUNC(global_config)`.
pub fn global_config<R: CbsRw>(
    rw: &mut R,
    lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawGlobalConfig,
    _state: &mut LCEVCProcessBlockState,
    _nal_unit_type: u32,
) -> Result<(), i32> {
    rw.xu_u8(&mut current.processed_planes_type_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.resolution_type, 6, 0, 63)?;
    rw.xu_u8(&mut current.transform_type, 1, 0, 1)?;
    rw.xu_u8(&mut current.chroma_sampling_type, 2, 0, 3)?;
    rw.xu_u8(&mut current.base_depth_type, 2, 0, 3)?;
    rw.xu_u8(&mut current.enhancement_depth_type, 2, 0, 3)?;
    rw.xu_u8(
        &mut current.temporal_step_width_modifier_signalled_flag,
        1,
        0,
        1,
    )?;
    rw.xu_u8(&mut current.predicted_residual_mode_flag, 1, 0, 1)?;
    rw.xu_u8(
        &mut current.temporal_tile_intra_signalling_enabled_flag,
        1,
        0,
        1,
    )?;
    rw.xu_u8(&mut current.temporal_enabled_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.upsample_type, 3, 0, 7)?;
    rw.xu_u8(&mut current.level1_filtering_signalled_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.scaling_mode_level1, 2, 0, 3)?;
    rw.xu_u8(&mut current.scaling_mode_level2, 2, 0, 3)?;
    rw.xu_u8(&mut current.tile_dimensions_type, 2, 0, 3)?;
    rw.xu_u8(&mut current.user_data_enabled, 2, 0, 3)?;
    rw.xu_u8(&mut current.level1_depth_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.chroma_step_width_flag, 1, 0, 1)?;

    if current.processed_planes_type_flag != 0 {
        rw.xu_u8(&mut current.planes_type, 4, 0, 15)?;
        rw.xu_u8(&mut current.reserved_zeros_4bit, 4, 0, 15)?;
    } else {
        rw.infer_u8(&mut current.planes_type, 0)?;
    }

    if current.temporal_step_width_modifier_signalled_flag != 0 {
        rw.xu_u8(&mut current.temporal_step_width_modifier, 8, 0, 255)?;
    }

    if current.upsample_type == 4 {
        rw.xu_u16(&mut current.upsampler_coeff1, 16, 0, 65535)?;
        rw.xu_u16(&mut current.upsampler_coeff2, 16, 0, 65535)?;
        rw.xu_u16(&mut current.upsampler_coeff3, 16, 0, 65535)?;
        rw.xu_u16(&mut current.upsampler_coeff4, 16, 0, 65535)?;
    }

    if current.level1_filtering_signalled_flag != 0 {
        rw.xu_u8(
            &mut current.level1_filtering_first_coefficient,
            4,
            0,
            15,
        )?;
        rw.xu_u8(
            &mut current.level1_filtering_second_coefficient,
            4,
            0,
            15,
        )?;
    }

    if current.tile_dimensions_type > 0 {
        if current.tile_dimensions_type == 3 {
            rw.xu_u16(&mut current.custom_tile_width, 16, 0, 65535)?;
            rw.xu_u16(&mut current.custom_tile_height, 16, 0, 65535)?;
        }
        rw.xu_u16(&mut current.reserved_zeros_5bit, 5, 0, 31)?;
        rw.xu_u8(
            &mut current.compression_type_entropy_enabled_per_tile_flag,
            1,
            0,
            1,
        )?;
        rw.xu_u8(&mut current.compression_type_size_per_tile, 2, 0, 3)?;
    }

    if current.resolution_type == 63 {
        rw.xu_u16(&mut current.custom_resolution_width, 16, 0, 65535)?;
        rw.xu_u16(&mut current.custom_resolution_height, 16, 0, 65535)?;
    }
    if current.chroma_step_width_flag != 0 {
        rw.xu_u8(&mut current.chroma_step_width_multiplier, 8, 0, 255)?;
    } else {
        rw.infer_u8(&mut current.chroma_step_width_multiplier, 64)?;
    }

    // av_refstruct_replace(&lcevc->gc, current) — deep copy (module docs).
    lcevc.gc = Some(Box::new(*current));
    Ok(())
}

/// `LCEVC_BLOCK_FUNC(sequence_config)`.
///
/// Trap: the extended profile/level escape overwrites `profile_idc` /
/// `level_idc` (the C template reads into them again); the
/// `extended_*` struct fields are dead.
pub fn sequence_config<R: CbsRw>(
    rw: &mut R,
    lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawSequenceConfig,
    _state: &mut LCEVCProcessBlockState,
    _nal_unit_type: u32,
) -> Result<(), i32> {
    rw.xu_u8(&mut current.profile_idc, 4, 0, 15)?;
    rw.xu_u8(&mut current.level_idc, 4, 0, 15)?;
    rw.xu_u8(&mut current.sublevel_idc, 2, 0, 3)?;
    rw.xu_u8(&mut current.conformance_window_flag, 1, 0, 1)?;
    rw.xu_u8(&mut current.reserved_zeros_5bit, 5, 0, 31)?;

    if current.profile_idc == 15 || current.level_idc == 15 {
        rw.xu_u8(&mut current.profile_idc, 3, 0, 7)?;
        rw.xu_u8(&mut current.level_idc, 4, 0, 15)?;
        rw.xu_u8(&mut current.reserved_zeros_1bit, 1, 0, 1)?;
    }
    if current.conformance_window_flag == 1 {
        rw.xmb_u32(&mut current.conf_win_left_offset)?;
        rw.xmb_u32(&mut current.conf_win_right_offset)?;
        rw.xmb_u32(&mut current.conf_win_top_offset)?;
        rw.xmb_u32(&mut current.conf_win_bottom_offset)?;
    }

    // av_refstruct_replace(&lcevc->sc, current) — deep copy.
    lcevc.sc = Some(Box::new(*current));
    Ok(())
}

/// `LCEVC_BLOCK_FUNC(picture_config)`.
pub fn picture_config<R: CbsRw>(
    rw: &mut R,
    lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawPictureConfig,
    _state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    // if (!lcevc->gc) return AVERROR_INVALIDDATA;
    let (transform_type, temporal_enabled_flag) = match &lcevc.gc {
        Some(gc) => (gc.transform_type, gc.temporal_enabled_flag),
        None => return Err(AVERROR_INVALIDDATA),
    };

    rw.xu_u8(&mut current.no_enhancement_bit_flag, 1, 0, 1)?;
    if current.no_enhancement_bit_flag == 0 {
        rw.xu_u8(&mut current.quant_matrix_mode, 3, 0, 7)?;
        rw.xu_u8(&mut current.dequant_offset_signalled_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.picture_type_bit_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.temporal_refresh_bit_flag, 1, 0, 1)?;
        rw.xu_u8(
            &mut current.step_width_sublayer1_enabled_flag,
            1,
            0,
            1,
        )?;
        rw.xu_u16(&mut current.step_width_sublayer2, 15, 0, 32767)?;
        rw.xu_u8(&mut current.dithering_control_flag, 1, 0, 1)?;
        lcevc.dithering_control_flag = i32::from(current.dithering_control_flag);
        // infer(temporal_signalling_present_flag,
        //        lcevc->gc->temporal_enabled_flag && !current->temporal_refresh_bit_flag)
        let temporal_signalling = u8::from(temporal_enabled_flag != 0 && current.temporal_refresh_bit_flag == 0);
        rw.infer_u8(&mut current.temporal_signalling_present_flag, temporal_signalling)?;
    } else {
        rw.infer_u8(&mut current.quant_matrix_mode, 0)?;
        rw.infer_u8(&mut current.dequant_offset_signalled_flag, 0)?;
        rw.xu_u8(&mut current.reserved_zeros_4bit, 4, 0, 15)?;
        rw.xu_u8(&mut current.picture_type_bit_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.temporal_refresh_bit_flag, 1, 0, 1)?;
        rw.infer_u8(&mut current.step_width_sublayer1_enabled_flag, 0)?;
        // infer(dithering_control_flag, nal_unit_type == LCEVC_IDR_NUT
        //                                 ? 0 : lcevc->dithering_control_flag)
        let dithering = if nal_unit_type == LCEVC_IDR_NUT {
            0
        } else {
            lcevc.dithering_control_flag as u8
        };
        rw.infer_u8(&mut current.dithering_control_flag, dithering)?;
        lcevc.dithering_control_flag = i32::from(current.dithering_control_flag);
        rw.xu_u8(&mut current.temporal_signalling_present_flag, 1, 0, 1)?;
    }

    if current.picture_type_bit_flag == 1 {
        rw.xu_u8(&mut current.field_type_bit_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.reserved_zeros_7bit, 7, 0, 127)?;
    }

    if current.step_width_sublayer1_enabled_flag == 1 {
        rw.xu_u16(&mut current.step_width_sublayer1, 15, 0, 32767)?;
        rw.xu_u8(&mut current.level1_filtering_enabled_flag, 1, 0, 1)?;
    } else {
        rw.infer_u8(&mut current.level1_filtering_enabled_flag, 0)?;
    }

    let nlayers = if transform_type != 0 { 16 } else { 4 };
    if current.quant_matrix_mode == 2 || current.quant_matrix_mode == 3 || current.quant_matrix_mode == 5 {
        for layer_idx in 0..nlayers {
            rw.xu_u8(&mut current.qm_coefficient_0[layer_idx], 8, 0, 255)?;
        }
    }
    if current.quant_matrix_mode == 4 || current.quant_matrix_mode == 5 {
        for layer_idx in 0..nlayers {
            rw.xu_u8(&mut current.qm_coefficient_1[layer_idx], 8, 0, 255)?;
        }
    }

    if current.dequant_offset_signalled_flag != 0 {
        rw.xu_u8(&mut current.dequant_offset_mode_flag, 1, 0, 1)?;
        rw.xu_u8(&mut current.dequant_offset, 7, 0, 127)?;
    }

    if current.dithering_control_flag == 1 {
        rw.xu_u8(&mut current.dithering_type, 2, 0, 3)?;
        rw.xu_u8(&mut current.reserverd_zero, 1, 0, 1)?;
        if current.dithering_type != 0 {
            rw.xu_u8(&mut current.dithering_strength, 5, 0, 31)?;
        } else {
            rw.xu_u8(&mut current.reserved_zeros_5bit, 5, 0, 31)?;
        }
    }

    // av_refstruct_replace(&lcevc->pc, current) / (&current->gc, lcevc->gc)
    // — deep copies.
    lcevc.pc = Some(Box::new(current.clone()));
    current.gc = lcevc.gc.clone();
    Ok(())
}

/// `LCEVC_BLOCK_FUNC(encoded_data)`.
pub fn encoded_data<R: CbsRw>(
    rw: &mut R,
    lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawEncodedData,
    state: &mut LCEVCProcessBlockState,
    _nal_unit_type: u32,
) -> Result<(), i32> {
    // if (!lcevc->gc || !lcevc->pc) return AVERROR_INVALIDDATA;
    let (gc_planes_type, gc_transform_type, pc_no_enh, pc_temporal) =
        match (&lcevc.gc, &lcevc.pc) {
            (Some(gc), Some(pc)) => (
                gc.planes_type,
                gc.transform_type,
                pc.no_enhancement_bit_flag,
                pc.temporal_signalling_present_flag,
            ),
            _ => return Err(AVERROR_INVALIDDATA),
        };

    // #ifdef READ: int start = get_bits_count(rw);
    let start = if rw.read_mode() {
        Some(rw.bit_position())
    } else {
        None
    };

    let nplanes = if gc_planes_type != 0 { 3 } else { 1 };
    let nlayers = if gc_transform_type != 0 { 16 } else { 4 };
    for plane_idx in 0..nplanes {
        if pc_no_enh == 0 {
            for level_idx in 1..=2 {
                for layer_idx in 0..nlayers {
                    rw.xu_u8(
                        &mut current.surfaces_entropy_enabled_flag[plane_idx][level_idx][layer_idx],
                        1,
                        0,
                        1,
                    )?;
                    rw.xu_u8(
                        &mut current.surfaces_rle_only_flag[plane_idx][level_idx][layer_idx],
                        1,
                        0,
                        1,
                    )?;
                }
            }
        }
        if pc_temporal == 1 {
            rw.xu_u8(
                &mut current.temporal_surfaces_entropy_enabled_flag[plane_idx],
                1,
                0,
                1,
            )?;
            rw.xu_u8(
                &mut current.temporal_surfaces_rle_only_flag[plane_idx],
                1,
                0,
                1,
            )?;
        }
    }

    byte_alignment(rw)?;

    if let Some(start) = start {
        // #ifdef READ
        let pos = rw.bit_position() - start;
        let len = state.payload_size;

        // The process block is size-delimited and may contain only chunk
        // flags, with no residual data when all chunks are empty.
        current.data_offset = (rw.bit_position() / 8) as usize;
        current.data_size = (len as i32 - pos / 8) as usize;
        rw.skip_bits_long(current.data_size.wrapping_mul(8) as i32);
    } else {
        // #else (WRITE)
        if current.data_size != 0 {
            rw.write_slice_data(&current.data, current.data_size, 0)?;
        }
    }

    // av_refstruct_replace(&current->sc/gc/pc, lcevc->sc/gc/pc) — deep copies.
    current.sc = lcevc.sc.clone();
    current.gc = lcevc.gc.clone();
    current.pc = lcevc.pc.clone();
    Ok(())
}

/// `FUNC(sei_payload)` — the LCEVC additional-info SEI wrapper.
///
/// Maps LCEVC `additional_info_type` 1/2/4/5 to SEI types 137/144/4/5 and
/// delegates to [`ff_cbs_sei_read_message`] / [`ff_cbs_sei_write_message`].
pub fn sei_payload<R: CbsRw>(
    rw: &mut R,
    current: &mut LCEVCRawSEI,
    payload_size: i32,
) -> Result<(), i32> {
    let message = &mut current.message;

    rw.xu_u8(&mut current.payload_type, 8, 0, 255)?;

    let sei_type = match current.payload_type {
        1 => SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
        2 => SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
        4 => SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        5 => SEI_TYPE_USER_DATA_UNREGISTERED,
        _ => {
            // Unknown SEI type: raw payload bytes.
            if rw.read_mode() {
                current.payload_size = payload_size as u32;
                current.payload = Some(vec![0u8; current.payload_size as usize]);
            } else if current.payload.is_none() {
                av_log(None, AV_LOG_ERROR, "payload must be set for writing.\n");
                return Err(AVERROR_INVALIDDATA);
            }
            let ps = current.payload_size as usize;
            let data = current.payload.as_mut().ok_or(AVERROR_BUG)?;
            for i in 0..ps {
                rw.xu_u8(&mut data[i], 8, 0, 255)?; // reserved_sei_message_payload_byte
            }
            return Ok(());
        }
    };

    message.payload_type = sei_type;
    message.payload_size = payload_size as u32;

    if rw.read_mode() {
        ff_cbs_sei_read_message(rw, message)?;
    } else {
        ff_cbs_sei_write_message(rw, message)?;
    }

    Ok(())
}

/// `FUNC(vui_parameters)`.
///
/// Trap: `sar_height` is `uint8_t` in C; `ub(16, sar_height)` truncates.
pub fn vui_parameters<R: CbsRw>(
    rw: &mut R,
    current: &mut LCEVCRawVUI,
) -> Result<(), i32> {
    rw.xu_u8(&mut current.aspect_ratio_info_present_flag, 1, 0, 1)?;
    if current.aspect_ratio_info_present_flag != 0 {
        rw.xu_u8(&mut current.aspect_ratio_idc, 8, 0, 255)?;

        if current.aspect_ratio_idc == 255 {
            rw.xu_u16(&mut current.sar_width, 16, 0, 65535)?;
            // TRAP: sar_height is uint8_t in the C struct (truncated).
            rw.xu_u8(&mut current.sar_height, 16, 0, 65535)?;
        }
    } else {
        rw.infer_u8(&mut current.aspect_ratio_idc, 0)?;
    }

    rw.xu_u8(&mut current.overscan_info_present_flag, 1, 0, 1)?;
    if current.overscan_info_present_flag != 0 {
        rw.xu_u8(&mut current.overscan_appropriate_flag, 1, 0, 1)?;
    } else {
        rw.infer_u8(&mut current.overscan_appropriate_flag, 0)?;
    }

    rw.xu_u8(&mut current.video_signal_type_present_flag, 1, 0, 1)?;
    if current.video_signal_type_present_flag != 0 {
        rw.xu_u8(&mut current.video_format, 3, 0, 5)?;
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
        rw.infer_u8(&mut current.colour_description_present_flag, 0)?;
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

    Ok(())
}

/// `LCEVC_BLOCK_FUNC(additional_info)`.
pub fn additional_info<R: CbsRw>(
    rw: &mut R,
    _lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawAdditionalInfo,
    state: &mut LCEVCProcessBlockState,
    _nal_unit_type: u32,
) -> Result<(), i32> {
    rw.xu_u8(&mut current.additional_info_type, 8, 0, 255)?;

    if current.additional_info_type == LCEVC_ADDITIONAL_INFO_TYPE_SEI as u8 {
        // CHECK(FUNC(sei_payload)(ctx, rw, &current->sei, state->payload_size - 2));
        sei_payload(rw, &mut current.sei, state.payload_size.wrapping_sub(2) as i32)?;
    } else if current.additional_info_type == LCEVC_ADDITIONAL_INFO_TYPE_VUI as u8 {
        vui_parameters(rw, &mut current.vui)?;
    } else {
        // Unknown additional-info type: raw payload bytes.
        if rw.read_mode() {
            current.payload_size = state.payload_size.wrapping_sub(1);
            current.payload = Some(vec![0u8; current.payload_size as usize]);
        } else if current.payload.is_none() {
            av_log(None, AV_LOG_ERROR, "payload must be set for writing.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        let ps = current.payload_size as usize;
        let data = current.payload.as_mut().ok_or(AVERROR_BUG)?;
        for i in 0..ps {
            rw.xu_u8(&mut data[i], 8, 0, 255)?; // additional_info_byte
        }
    }

    Ok(())
}

/// `LCEVC_BLOCK_FUNC(filler)`.
pub fn filler<R: CbsRw>(
    rw: &mut R,
    _lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawFiller,
    state: &mut LCEVCProcessBlockState,
    _nal_unit_type: u32,
) -> Result<(), i32> {
    if rw.read_mode() {
        while rw.show_bits(8) == 0xaa {
            rw.fixed(8, 0xaa)?; // filler_byte
            current.filler_size = current.filler_size.wrapping_add(1);
        }
        if state.payload_size != current.filler_size {
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        for _ in 0..current.filler_size {
            rw.fixed(8, 0xaa)?; // filler_byte
        }
    }
    Ok(())
}

/// `FUNC(process_block)` — generic over the direction.
pub fn process_block<R: CbsRw>(
    rw: &mut R,
    lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawProcessBlock,
    nal_unit_type: u32,
) -> Result<(), i32> {
    if let Some(desc) = ff_cbs_lcevc_process_block_find_type(current.payload_type) {
        let mut state = LCEVCProcessBlockState {
            payload_type: current.payload_type,
            payload_size: current.payload_size,
            extension_present: (current.extension_bit_length > 0) as u8,
        };

        // #ifdef READ: CHECK(ff_cbs_lcevc_alloc_process_block_payload(current, desc));
        if rw.read_mode() {
            ff_cbs_lcevc_alloc_process_block_payload(current, desc);
        }

        let start_position = rw.bit_position();

        match &mut current.payload {
            LcevcPayload::SequenceConfig(p) => {
                sequence_config(rw, lcevc, p, &mut state, nal_unit_type)?
            }
            LcevcPayload::GlobalConfig(p) => {
                global_config(rw, lcevc, p, &mut state, nal_unit_type)?
            }
            LcevcPayload::PictureConfig(p) => {
                picture_config(rw, lcevc, p, &mut state, nal_unit_type)?
            }
            LcevcPayload::EncodedData(p) => {
                encoded_data(rw, lcevc, p, &mut state, nal_unit_type)?
            }
            LcevcPayload::AdditionalInfo(p) => {
                additional_info(rw, lcevc, p, &mut state, nal_unit_type)?
            }
            LcevcPayload::Filler(p) => filler(rw, lcevc, p, &mut state, nal_unit_type)?,
            LcevcPayload::None | LcevcPayload::Unknown(_) => return Err(AVERROR_BUG),
        }

        let current_position = rw.bit_position();
        let bits_written = current_position - start_position;

        if rw.bit_position() % 8 != 0
            || state.extension_present != 0
            || bits_written < 8 * current.payload_size as i32
        {
            if rw.read_mode() {
                // #ifdef READ: compute the extension bit length from the
                // trailing bits of the size-delimited payload.
                let bits_left: u64 = u64::from(
                    8u32
                        .wrapping_mul(current.payload_size)
                        .wrapping_sub(bits_written as u32),
                );
                let mut tmp = rw.clone_ctx();
                if bits_left > 8 {
                    tmp.skip_bits_long((bits_left - 8) as i32);
                }
                let trailing_bits = tmp.get_bits_u32(bits_left.min(8) as i32);
                if trailing_bits == 0 {
                    // The trailing bits must contain a payload_bit_equal_to_one,
                    // so they can't all be zero.  Don't error out as encodings
                    // following a faulty specification syntax trigger this.
                    av_log(
                        None,
                        AV_LOG_DEBUG,
                        "Missing alignment bits in Process Block\n",
                    );
                    return Ok(());
                }
                let trailing_zero_bits = cbs_ff_ctz(trailing_bits) as u64;
                current.extension_bit_length = (bits_left - 1 - trailing_zero_bits) as usize;
            }

            if current.extension_bit_length > 0 {
                if rw.read_mode() {
                    current.extension_data =
                        Some(vec![0u8; (current.extension_bit_length + 7) / 8]);
                }
                let data = current
                    .extension_data
                    .as_mut()
                    .ok_or(AVERROR_INVALIDDATA)?;
                let mut bits_left = current.extension_bit_length;
                let mut i = 0;
                while bits_left > 0 {
                    let length = bits_left.min(8) as i32;
                    rw.xu_u8(
                        &mut data[i],
                        length,
                        0,
                        max_uint_bits(length) as u32,
                    )?; // reserved_payload_extension_data
                    bits_left -= length as usize;
                    i += 1;
                }
            }

            rw.fixed(1, 1)?; // payload_bit_equal_to_one
            while rw.bit_position() % 8 != 0 {
                rw.fixed(1, 0)?; // payload_bit_equal_to_zero
            }
        }

        // #ifdef WRITE
        if !rw.read_mode() {
            current.payload_size = ((rw.bit_position() - start_position) / 8) as u32;
        }
    } else {
        // Unknown payload type: raw bytes.
        if rw.read_mode() {
            current.payload = LcevcPayload::Unknown(vec![0u8; current.payload_size as usize]);
        } else if !matches!(current.payload, LcevcPayload::Unknown(_)) {
            av_log(None, AV_LOG_ERROR, "payload must be set for writing.\n");
            return Err(AVERROR_INVALIDDATA);
        }
        let ps = current.payload_size as usize;
        let data = match &mut current.payload {
            LcevcPayload::Unknown(d) => d,
            _ => return Err(AVERROR_BUG),
        };
        for i in 0..ps {
            rw.xu_u8(&mut data[i], 8, 0, 255)?; // payload_byte
        }
    }

    Ok(())
}

/// `FUNC(process_block_list)` — READ direction.
///
/// The per-block `GetBitContext` is built over the whole NAL buffer with bit
/// size `get_bits_count(rw) + 8 * payload_size` and then skipped to the
/// current position, so `get_bits_count()` inside a block is an absolute NAL
/// bit position (the Rust port initialises over
/// `buffer[..byte_start + payload_size]` and skips `byte_start * 8`).
pub fn process_block_list_read(
    lcevc: &mut CodedBitstreamLCEVCContext,
    rw: &mut GetBitContext,
    current: &mut LCEVCRawProcessBlockList,
    nal_unit_type: u32,
) -> Result<(), i32> {
    loop {
        let payload_size_type: u32;
        let payload_type: u32;
        let mut payload_size: u32;
        let mut tmp: u32;

        // HEADER("Process Block");
        tmp = 0;
        rw.xu_u32(&mut tmp, 3, 0, max_uint_bits(3) as u32)?;
        payload_size_type = tmp;
        tmp = 0;
        rw.xu_u32(&mut tmp, 5, 0, max_uint_bits(5) as u32)?;
        payload_type = tmp;

        if payload_size_type == 6 {
            av_log(None, AV_LOG_ERROR, "payload_size_type == 6\n");
            return Err(AVERROR_INVALIDDATA);
        }

        payload_size = payload_size_type;
        if payload_size_type == 7 {
            rw.xmb_u32(&mut payload_size)?;
        }

        // There must be space remaining for the payload.
        if payload_size > (rw.bits_left() / 8) as u32 {
            av_log(
                None,
                AV_LOG_ERROR,
                "Invalid process block: payload_size too large.\n",
            );
            return Err(AVERROR_INVALIDDATA);
        }

        let start = rw.get_bits_count();
        let byte_start = (start >> 3) as usize;
        let plen = payload_size as usize;
        let buf = rw.buffer();
        if byte_start + plen > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut payload_gbc = GetBitContext::init_get_bits(&buf[..byte_start + plen]);
        payload_gbc.skip_bits_long(start);

        ff_cbs_lcevc_list_add(current, -1)?;
        let k = current.nb_blocks - 1;
        {
            let block = &mut current.blocks[k as usize];
            block.payload_type = payload_type;
            block.payload_size = payload_size;

            process_block(&mut payload_gbc, lcevc, block, nal_unit_type)?;
        }

        rw.skip_bits_long(8 * payload_size as i32);

        if ff_cbs_h2645_read_more_rbsp_data(rw) == 0 {
            break;
        }
    }
    Ok(())
}

/// `FUNC(process_block_list)` — WRITE direction.
///
/// Each block is written twice to find its size (the C copies the
/// `PutBitContext` struct; the Rust writer owns its buffer so it is cloned).
/// The C switches `ctx->trace_enable` off for the first pass; tracing is not
/// modelled (module docs).
pub fn process_block_list_write(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawProcessBlockList,
    nal_unit_type: u32,
) -> Result<(), i32> {
    for k in 0..current.nb_blocks {
        let block = &mut current.blocks[k as usize];

        let start_state = pbc.clone();
        for _ in 0..2 {
            *pbc = start_state.clone();

            let mut tmp = block.payload_size.min(7);
            if tmp == 6 {
                tmp = 7;
            }
            pbc.xu_u32(&mut tmp, 3, 0, 7)?;
            let mut pt = block.payload_type;
            pbc.xu_u32(&mut pt, 5, 0, max_uint_bits(5) as u32)?;

            if tmp == 7 {
                let mut ps = block.payload_size;
                pbc.xmb_u32(&mut ps)?;
            }

            process_block(pbc, lcevc, block, nal_unit_type)?;
        }
    }
    Ok(())
}

/// `FUNC(nal)`.
pub fn nal<R: CbsRw>(
    rw: &mut R,
    lcevc: &mut CodedBitstreamLCEVCContext,
    current: &mut LCEVCRawNAL,
    nal_unit_type: u32,
) -> Result<(), i32> {
    if nal_unit_type == LCEVC_NON_IDR_NUT {
        // HEADER("Non IDR");
    } else {
        // HEADER("IDR");
    }

    nal_unit_header(
        rw,
        &mut current.nal_unit_header,
        (1u32 << LCEVC_IDR_NUT) | (1u32 << LCEVC_NON_IDR_NUT),
    )?;

    rw.process_block_list(
        lcevc,
        &mut current.process_block_list,
        u32::from(current.nal_unit_header.nal_unit_type),
    )?;

    rbsp_trailing_bits(rw)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/h2645_parse.c — NAL splitting / RBSP extraction (LCEVC)
// ---------------------------------------------------------------------------

/// `H2645NAL` (h2645_parse.h) — owned form (the C points into the input or
/// the RBSP buffer).
#[derive(Debug, Clone, Default)]
pub struct H2645Nal {
    /// Unescaped NAL data (`data`).
    pub data: Vec<u8>,
    /// `size` (bytes of `data`).
    pub size: usize,
    /// NAL unit type (`type`).
    pub type_: u8,
}

/// `ff_h2645_extract_rbsp` (h2645_parse.c), scalar (`HAVE_FAST_UNALIGNED=0`)
/// loop — bit-exact with the word-at-a-time fast path.  Returns
/// `(unescaped_data, consumed_input_bytes)`.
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
        return Err(averror(34)); // AVERROR(ERANGE)
    }
    Ok(size * 8 - trailing_padding)
}

/// `lcevc_parse_nal_header` (h2645_parse.c).
///
/// forbidden_zero_bit == 0, forbidden_one_bit == 1, 5-bit type.  Only the
/// first byte is read (7 bits), so the C's `size_bits`-limited context and
/// the Rust full-data context agree.
fn lcevc_parse_nal_header(data: &[u8]) -> Result<u8, i32> {
    let mut gb = GetBitContext::init_get_bits(data);
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits1() != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let type_ = gb.get_bits(5) as u8;
    Ok(type_)
}

/// `bytestream2_peek_be32` on a raw buffer.
fn peek_be32(buf: &[u8], pos: usize) -> u32 {
    if pos + 4 > buf.len() {
        return 0;
    }
    u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
}

/// `ff_h2645_packet_split` (h2645_parse.c), LCEVC codec_id.  The RBSP buffer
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
            // get_nalsize (h2645_parse.h)
            if bc_pos >= length - nal_length_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut nalsize: u32 = 0;
            for _ in 0..nal_length_size {
                nalsize = nalsize.wrapping_shl(8) | u32::from(buf[bc_pos as usize]);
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
        if length - bc_pos >= 4 && peek_be32(buf, bc_pos as usize) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        let size_bits = get_bit_length(&data, 1, skip_trailing_zeros)?;
        if data.is_empty() || size_bits <= 0 {
            continue;
        }

        // Reset type in case it contains a stale value from a previously parsed NAL
        match lcevc_parse_nal_header(&data) {
            Ok(type_) => {
                let size = data.len();
                nals.push(H2645Nal { data, size, type_ });
            }
            Err(_) => {
                av_log(None, AV_LOG_WARNING, "Failed to parse header of NALU. Skipping NALU.\n");
            }
        }
    }
    Ok(nals)
}

/// `ff_h2645_unit_requires_zero_byte` (h2645_parse.c).
pub fn ff_h2645_unit_requires_zero_byte(codec_id: i32, type_: u32, nal_unit_index: i32) -> i32 {
    // Section B.1.2 in H.264, section B.2.2 in H.265, H.266.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return 1;
    }
    if codec_id == AV_CODEC_ID_H264 {
        return i32::from(type_ == H264_NAL_SPS || type_ == H264_NAL_PPS);
    }
    if codec_id == AV_CODEC_ID_HEVC {
        return i32::from(
            type_ == HEVC_NAL_VPS || type_ == HEVC_NAL_SPS || type_ == HEVC_NAL_PPS,
        );
    }
    if codec_id == AV_CODEC_ID_VVC {
        return i32::from(type_ >= VVC_OPI_NUT && type_ <= VVC_SUFFIX_APS_NUT);
    }
    0
}

/// `ff_cbs_h2645_fragment_add_nals` (cbs_h2645.c).
///
/// Requires `nal.size >= 0` and `nal.data.len() >= nal.size` (guaranteed by
/// the splitter).
pub fn ff_cbs_h2645_fragment_add_nals(
    frag: &mut CodedBitstreamFragment,
    packet: &[H2645Nal],
) -> Result<(), i32> {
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

        // cbs_insert_unit_data(frag, type, data, size, NULL, frag->nb_units)
        cbs_insert_unit(frag, frag.nb_units)?;
        let unit = &mut frag.units[frag.nb_units as usize - 1];
        unit.type_ = nal.type_ as u32;
        unit.data = nal.data[..size].to_vec();
        unit.data_size = size;
    }
    Ok(())
}

/// `cbs_insert_unit` (cbs.c): make room for a zeroed unit at `position`.
///
/// The C geometric growth (`nb_units * 2 + 1`) is reproduced in
/// `nb_units_allocated`; the Rust `Vec` grows automatically.
fn cbs_insert_unit(frag: &mut CodedBitstreamFragment, position: i32) -> Result<(), i32> {
    debug_assert!(position >= 0 && position <= frag.nb_units);
    if frag.nb_units >= frag.nb_units_allocated {
        frag.nb_units_allocated = 2 * frag.nb_units_allocated + 1;
    }
    frag.units
        .insert(position as usize, CodedBitstreamUnit::default());
    frag.nb_units += 1;
    Ok(())
}

/// `ff_cbs_h2645_write_slice_data` (cbs_h2645.c).
///
/// Requires `data_bit_start >= 0 && data_size > data_bit_start / 8` and
/// that the slice data ends with a non-zero `rbsp_stop_one_bit` byte (C
/// asserts both).
pub fn ff_cbs_h2645_write_slice_data(
    pbc: &mut PutBitContext,
    data: &[u8],
    data_size: usize,
    data_bit_start: i32,
) -> Result<(), i32> {
    debug_assert!(data_bit_start >= 0 && data_size > (data_bit_start / 8) as usize);
    let bs = i64::from(data_bit_start);
    let mut rest = data_size - ((bs + 7) / 8) as usize;
    let mut pos = (bs / 8) as usize;

    if rest == 0 {
        // goto rbsp_stop_one_bit
        write_slice_data_stop_bit(pbc, data, pos, rest, data_bit_start);
        return Ok(());
    }

    // First copy the remaining bits of the first byte.
    if data_bit_start % 8 != 0 {
        let n = 8 - data_bit_start % 8;
        pbc.put_bits(n, u64::from(data[pos]) & max_uint_bits(n));
        pos += 1;
    }

    if pbc.put_bits_count() % 8 == 0 {
        // If the writer is aligned at this point, memcpy can be used.
        pbc.flush_put_bits();
        pbc.put_bytes_at_ptr(&data[pos..pos + rest]);
    } else {
        // If not, we have to copy manually. rbsp_stop_one_bit forces us to
        // special-case the last byte.
        while rest > 4 {
            let v = u32::from_be_bytes([
                data[pos],
                data[pos + 1],
                data[pos + 2],
                data[pos + 3],
            ]);
            pbc.put_bits32(v);
            pos += 4;
            rest -= 4;
        }
        while rest > 1 {
            pbc.put_bits(8, u64::from(data[pos]));
            pos += 1;
            rest -= 1;
        }
        write_slice_data_stop_bit(pbc, data, pos, rest, data_bit_start);
    }
    Ok(())
}

/// The `rbsp_stop_one_bit:` label of `ff_cbs_h2645_write_slice_data`.
fn write_slice_data_stop_bit(
    pbc: &mut PutBitContext,
    data: &[u8],
    pos: usize,
    rest: usize,
    data_bit_start: i32,
) {
    let mut temp = if rest != 0 {
        data[pos]
    } else {
        (u64::from(data[pos]) & max_uint_bits(8 - data_bit_start % 8)) as u8
    };
    debug_assert!(temp != 0, "slice data must end with rbsp_stop_one_bit");
    let mut i = ff_ctz(u32::from(data[pos]));
    temp = u32::from(temp).wrapping_shr(i as u32) as u8;
    i = if rest != 0 {
        8 - i
    } else {
        8 - i - data_bit_start % 8
    };
    pbc.put_bits(i, u64::from(temp));
    if pbc.put_bits_count() % 8 != 0 {
        pbc.put_bits(8 - pbc.put_bits_count() % 8, 0);
    }
}

/// `ff_cbs_h2645_assemble_fragment` (cbs_h2645.c).
pub fn ff_cbs_h2645_assemble_fragment(
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for unit in &frag.units {
        debug_assert!(unit.data_size <= unit.data.len());
    }

    let mut max_size: u64 = 0;
    for unit in &frag.units {
        // C: max_size += 4 + frag->units[i].data_size * UINT64_C(3) / 2;
        let data_size = unit.data_size as u64;
        max_size = max_size.wrapping_add(4 + data_size.wrapping_mul(3) / 2);
    }
    if max_size > u64::MAX - AV_INPUT_BUFFER_PADDING_SIZE as u64 {
        return Err(AVERROR_ENOMEM);
    }

    let mut data: Vec<u8> = Vec::new();
    for (i, unit) in frag.units.iter().enumerate() {
        if unit.data_bit_padding > 0 {
            if i < frag.units.len() - 1 {
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "Probably invalid unaligned padding on non-final NAL unit.\n",
                );
            } else {
                // NB: the C only assigns here — frag->data_bit_padding is
                // NOT cleared when no unit carries padding.
                frag.data_bit_padding = unit.data_bit_padding;
            }
        }

        // zero_byte + start_code_prefix_one_3bytes
        if ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_LCEVC, unit.type_, i as i32) != 0 {
            data.push(0);
        }
        data.push(0);
        data.push(0);
        data.push(1);

        let mut zero_run: i32 = 0;
        for &b in &unit.data[..unit.data_size] {
            if zero_run < 2 {
                if b == 0 {
                    zero_run += 1;
                } else {
                    zero_run = 0;
                }
            } else {
                if (b & !3) == 0 {
                    // emulation_prevention_three_byte
                    data.push(3);
                }
                zero_run = i32::from(b == 0);
            }
            data.push(b);
        }
    }

    debug_assert!(data.len() as u64 <= max_size);
    frag.data = data;
    frag.data_size = frag.data.len();
    Ok(())
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_lcevc.c — process-block machinery
// ---------------------------------------------------------------------------

/// `ff_cbs_lcevc_process_block_find_type` (cbs_lcevc.c).
pub fn ff_cbs_lcevc_process_block_find_type(
    payload_type: u32,
) -> Option<&'static LCEVCProcessBlockTypeDescriptor> {
    CBS_LCEVC_PROCESS_BLOCK_TYPES
        .iter()
        .find(|d| d.payload_type == payload_type as i32)
}

/// `ff_cbs_lcevc_alloc_process_block_payload` (cbs_lcevc.c).
///
/// C zero-allocates the payload (`av_refstruct_alloc_ext`); the Rust port
/// uses `Default`.  The C asserts `payload == NULL && payload_ref == NULL`.
pub fn ff_cbs_lcevc_alloc_process_block_payload(
    block: &mut LCEVCRawProcessBlock,
    desc: &LCEVCProcessBlockTypeDescriptor,
) {
    debug_assert!(matches!(block.payload, LcevcPayload::None));
    block.payload_type = desc.payload_type as u32;
    block.payload = match desc.payload_type {
        x if x == LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG as i32 => {
            LcevcPayload::SequenceConfig(LCEVCRawSequenceConfig::default())
        }
        x if x == LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG as i32 => {
            LcevcPayload::GlobalConfig(LCEVCRawGlobalConfig::default())
        }
        x if x == LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG as i32 => {
            LcevcPayload::PictureConfig(LCEVCRawPictureConfig::default())
        }
        x if x == LCEVC_PAYLOAD_TYPE_ENCODED_DATA as i32 => {
            LcevcPayload::EncodedData(LCEVCRawEncodedData::default())
        }
        x if x == LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO as i32 => {
            LcevcPayload::AdditionalInfo(LCEVCRawAdditionalInfo::default())
        }
        x if x == LCEVC_PAYLOAD_TYPE_FILLER as i32 => {
            LcevcPayload::Filler(LCEVCRawFiller::default())
        }
        _ => LcevcPayload::None,
    };
}

/// `ff_cbs_lcevc_list_add` (cbs_lcevc.c).
///
/// The C geometric growth (`nb_blocks_allocated = 2 * old + 1`) is
/// reproduced; the Rust `Vec` keeps `len == nb_blocks`.
pub fn ff_cbs_lcevc_list_add(
    list: &mut LCEVCRawProcessBlockList,
    position: i32,
) -> Result<(), i32> {
    let mut position = position;
    if position == -1 {
        position = list.nb_blocks;
    }
    debug_assert!(position >= 0 && position <= list.nb_blocks);

    if list.nb_blocks >= list.nb_blocks_allocated {
        list.nb_blocks_allocated = 2 * list.nb_blocks_allocated + 1;
    }
    list.blocks
        .insert(position as usize, LCEVCRawProcessBlock::default());
    list.nb_blocks += 1;
    Ok(())
}

/// `ff_cbs_lcevc_free_process_block_list` (cbs_lcevc.c).
pub fn ff_cbs_lcevc_free_process_block_list(list: &mut LCEVCRawProcessBlockList) {
    // Dropping the Vec drops the blocks (and their payloads / extension
    // data), which is the C av_refstruct_unref + av_free.
    list.blocks.clear();
    list.nb_blocks = 0;
}

/// `cbs_lcevc_get_process_block_list` (cbs_lcevc.c) — immutable form.
fn cbs_lcevc_get_process_block_list_ref(
    unit: &CodedBitstreamUnit,
) -> Result<&LCEVCRawProcessBlockList, i32> {
    if unit.type_ != LCEVC_NON_IDR_NUT && unit.type_ != LCEVC_IDR_NUT {
        return Err(AVERROR_EINVAL);
    }
    let nal = unit.content.as_ref().ok_or(AVERROR_EINVAL)?;
    Ok(&nal.process_block_list)
}

/// `cbs_lcevc_get_process_block_list` (cbs_lcevc.c) — mutable form.
fn cbs_lcevc_get_process_block_list_mut(
    unit: &mut CodedBitstreamUnit,
) -> Result<&mut LCEVCRawProcessBlockList, i32> {
    if unit.type_ != LCEVC_NON_IDR_NUT && unit.type_ != LCEVC_IDR_NUT {
        return Err(AVERROR_EINVAL);
    }
    let nal = unit.content.as_mut().ok_or(AVERROR_EINVAL)?;
    Ok(&mut nal.process_block_list)
}

/// `ff_cbs_lcevc_add_process_block` (cbs_lcevc.c).
///
/// The C takes `void *payload_data` / `void *payload_ref`; the Rust port
/// moves the typed payload into the block (the C's non-refcounted pointer
/// ownership).  `payload_ref` is dropped (deep-copy model, module docs).
pub fn ff_cbs_lcevc_add_process_block(
    _ctx: &CodedBitstreamLCEVCContext,
    unit: &mut CodedBitstreamUnit,
    position: i32,
    payload_type: u32,
    payload_data: LcevcPayload,
) -> Result<(), i32> {
    // desc = ff_cbs_lcevc_process_block_find_type(ctx, payload_type);
    if ff_cbs_lcevc_process_block_find_type(payload_type).is_none() {
        return Err(AVERROR_EINVAL);
    }

    // Find the block list inside the codec-dependent unit.
    let list = cbs_lcevc_get_process_block_list_mut(unit)?;

    let mut position = position;
    if position == -1 {
        position = list.nb_blocks;
    }

    // Add a new block to the message list.
    ff_cbs_lcevc_list_add(list, position)?;

    let block = &mut list.blocks[position as usize];
    block.payload_type = payload_type;
    block.payload = payload_data;

    Ok(())
}

/// `ff_cbs_lcevc_find_process_block` (cbs_lcevc.c).
///
/// The C iterates with a `LCEVCRawProcessBlock **iter` (NULL on the first
/// call) and returns the block index; the Rust port models the iterator
/// state as the `(unit_index, block_index)` of the previous match and
/// returns the `(unit_index, block_index)` pair.
pub fn ff_cbs_lcevc_find_process_block(
    au: &CodedBitstreamFragment,
    payload_type: u32,
    iter: &mut Option<(usize, usize)>,
) -> Result<(usize, usize), i32> {
    let mut found = false;
    for (i, unit) in au.units.iter().enumerate() {
        if unit.content.is_none() {
            continue;
        }
        let list = match cbs_lcevc_get_process_block_list_ref(unit) {
            Ok(l) => l,
            Err(_) => continue,
        };

        for (j, block) in list.blocks.iter().enumerate() {
            if block.payload_type == payload_type {
                if iter.is_none() || found {
                    *iter = Some((i, j));
                    return Ok((i, j));
                }
                if Some((i, j)) == *iter {
                    found = true;
                }
            }
        }
    }
    Err(AVERROR_ENOENT)
}

/// `cbs_lcevc_delete_process_block` (cbs_lcevc.c).
fn cbs_lcevc_delete_process_block(
    list: &mut LCEVCRawProcessBlockList,
    position: i32,
) {
    debug_assert!(0 <= position && position < list.nb_blocks);
    list.blocks.remove(position as usize);
    list.nb_blocks -= 1;
}

/// `ff_cbs_lcevc_delete_process_block_type` (cbs_lcevc.c).
pub fn ff_cbs_lcevc_delete_process_block_type(
    _ctx: &CodedBitstreamLCEVCContext,
    au: &mut CodedBitstreamFragment,
    payload_type: u32,
) {
    for unit in au.units.iter_mut() {
        let list = match cbs_lcevc_get_process_block_list_mut(unit) {
            Ok(l) => l,
            Err(_) => continue,
        };

        for j in (0..list.nb_blocks).rev() {
            if list.blocks[j as usize].payload_type == payload_type {
                cbs_lcevc_delete_process_block(list, j);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// libavcodec/cbs_lcevc.c — fragment splitting, unit read/write, context hooks
// ---------------------------------------------------------------------------

/// `cbs_lcevc_split_fragment` (cbs_lcevc.c).
pub fn cbs_lcevc_split_fragment(
    ctx: &mut CodedBitstreamLCEVCContext,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> Result<(), i32> {
    use rustmpeg_bitstream::bytestream::GetByteContext;

    debug_assert!(frag.nb_units == 0);
    if frag.data_size == 0 {
        return Ok(());
    }

    if header && frag.data[0] != 0 {
        // LVCC header.
        ctx.mp4 = true;

        let mut gbc = GetByteContext::init(&frag.data);
        if gbc.bytes_left() < 14 {
            return Err(AVERROR_INVALIDDATA);
        }

        let version = gbc.get_byte();
        if version != 1 {
            av_log(None, AV_LOG_ERROR, "Invalid LVCC header: first byte.\n");
            return Err(AVERROR_INVALIDDATA);
        }

        gbc.skip(3);
        ctx.nal_length_size = ((gbc.get_byte() >> 6) + 1) as i32;

        gbc.skip(9);
        let nb_arrays = gbc.get_byte();

        // Phase 1: walk the arrays and record each array's byte range (the
        // C splits each array in place; the Rust borrow checker forbids the
        // immutable `gbc` borrow of frag.data across the mutable
        // fragment_add_nals call).
        let mut ranges: Vec<(i32, i32)> = Vec::new();
        for _i in 0..nb_arrays {
            let _nal_unit_type = gbc.get_byte() & 0x3f;
            let nb_nals = gbc.get_be16();

            let start = gbc.tell();
            for _ in 0..nb_nals {
                if gbc.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let size = gbc.get_be16();
                if gbc.bytes_left() < size as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                gbc.skip(size);
            }
            let end = gbc.tell();
            ranges.push((start, end));
        }

        // Phase 2: split each array and append its NAL units.
        for (start, end) in ranges {
            let nals = {
                let slice = &frag.data[start as usize..end as usize];
                h2645_packet_split(slice, 2, true, true)?
            };
            ff_cbs_h2645_fragment_add_nals(frag, &nals)?;
        }
    } else {
        // Annex B, or later MP4 with already-known parameters.
        let nals = h2645_packet_split(
            &frag.data,
            ctx.nal_length_size,
            ctx.mp4,
            true,
        )?;
        ff_cbs_h2645_fragment_add_nals(frag, &nals)?;
    }

    Ok(())
}

/// `cbs_lcevc_read_nal_unit` (cbs_lcevc.c).
pub fn cbs_lcevc_read_nal_unit(
    ctx: &mut CodedBitstreamLCEVCContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    let mut gbc = GetBitContext::init_get_bits(&unit.data);

    // ff_cbs_alloc_unit_content: the only LCEVC descriptor covers
    // LCEVC_NON_IDR_NUT / LCEVC_IDR_NUT; other types are ENOSYS.
    if unit.type_ != LCEVC_NON_IDR_NUT && unit.type_ != LCEVC_IDR_NUT {
        return Err(AVERROR_ENOSYS);
    }
    unit.content = Some(Box::new(LCEVCRawNAL::default()));

    match unit.type_ {
        LCEVC_NON_IDR_NUT | LCEVC_IDR_NUT => {
            let nal = unit.content.as_mut().ok_or(AVERROR_BUG)?;
            cbs_lcevc_read_nal(ctx, &mut gbc, nal, unit.type_)?;

            let block_list = &mut nal.process_block_list;
            for i in 0..block_list.nb_blocks {
                let block = &mut block_list.blocks[i as usize];
                if block.payload_type != LCEVC_PAYLOAD_TYPE_ENCODED_DATA {
                    continue;
                }
                let slice = match &mut block.payload {
                    LcevcPayload::EncodedData(s) => s,
                    _ => return Err(AVERROR_BUG),
                };
                // slice->data_ref = av_buffer_ref(unit->data_ref);
                // slice->data = unit->data + slice->data_offset;
                let off = slice.data_offset;
                let sz = slice.data_size;
                if off.saturating_add(sz) > unit.data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                slice.data = unit.data[off..off + sz].to_vec();
            }
        }
        _ => return Err(AVERROR_ENOSYS),
    }

    Ok(())
}

/// `cbs_lcevc_write_nal_unit` (cbs_lcevc.c).
pub fn cbs_lcevc_write_nal_unit(
    ctx: &mut CodedBitstreamLCEVCContext,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    match unit.type_ {
        LCEVC_NON_IDR_NUT | LCEVC_IDR_NUT => {
            let nal = unit.content.as_mut().ok_or(AVERROR_BUG)?;
            cbs_lcevc_write_nal(ctx, pbc, nal, unit.type_)?;
        }
        _ => {
            av_log(None, AV_LOG_ERROR, "Write unimplemented for NAL unit type.\n");
            return Err(AVERROR_PATCHWELCOME);
        }
    }
    Ok(())
}

/// `cbs_lcevc_flush` (cbs_lcevc.c).
pub fn cbs_lcevc_flush(ctx: &mut CodedBitstreamLCEVCContext) {
    ctx.sc = None;
    ctx.gc = None;
    ctx.pc = None;
}

/// `cbs_lcevc_close` (cbs_lcevc.c).
pub fn cbs_lcevc_close(ctx: &mut CodedBitstreamLCEVCContext) {
    cbs_lcevc_flush(ctx);
    // ff_h2645_packet_uninit(&lcevc->common.read_packet) — the owned model
    // has nothing to release.
}

/// `cbs_lcevc_free_nal` (cbs_lcevc.c) — the content `Drop` equivalent.
pub fn cbs_lcevc_free_nal(nal: &mut LCEVCRawNAL) {
    ff_cbs_lcevc_free_process_block_list(&mut nal.process_block_list);
}

/// `cbs_read_fragment_content` (cbs.c) — decompose all units.  ENOSYS /
/// EAGAIN are logged and skipped, exactly as upstream.
fn cbs_read_fragment_content(
    ctx: &mut CodedBitstreamLCEVCContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for unit in frag.units.iter_mut() {
        // ctx->decompose_unit_types is NULL: decompose every unit.
        unit.content = None;

        debug_assert!(unit.data_size <= unit.data.len());

        match cbs_lcevc_read_nal_unit(ctx, unit) {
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

impl CodedBitstreamLCEVCContext {
    /// Rust convenience constructor (the C side is `ff_cbs_init` +
    /// `av_mallocz(priv_data_size)`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_cbs_read(ctx, frag, NULL, data, size)` — split + decompose.
    pub fn read(
        &mut self,
        frag: &mut CodedBitstreamFragment,
        data: &[u8],
        header: bool,
    ) -> Result<(), i32> {
        // cbs_fill_fragment_data
        frag.data = data.to_vec();
        frag.data_size = data.len();
        frag.data_bit_padding = 0;

        cbs_lcevc_split_fragment(self, frag, header)?;

        cbs_read_fragment_content(self, frag)
    }

    /// `ff_cbs_read_extradata(ctx, frag, par)` — the LVCC header path.
    pub fn read_extradata(
        &mut self,
        frag: &mut CodedBitstreamFragment,
        extradata: &[u8],
    ) -> Result<(), i32> {
        self.read(frag, extradata, true)
    }

    /// `ff_cbs_write_fragment_data(ctx, frag)` — write all units + assemble.
    pub fn write_fragment_data(
        &mut self,
        frag: &mut CodedBitstreamFragment,
    ) -> Result<(), i32> {
        for unit in frag.units.iter_mut() {
            if unit.content.is_none() {
                continue;
            }

            unit.data = Vec::new();
            unit.data_size = 0;

            // cbs_write_unit_data (growable writer; no ENOSPC retry loop)
            let mut pbc = PutBitContext::new();
            cbs_lcevc_write_nal_unit(self, unit, &mut pbc)?;

            let bit_count = pbc.put_bits_count();
            unit.data_bit_padding = if bit_count % 8 != 0 {
                (8 - bit_count % 8) as usize
            } else {
                0
            };

            let bytes = pbc.finish();
            unit.data_size = bytes.len();
            unit.data = bytes;
        }

        frag.data = Vec::new();
        frag.data_size = 0;
        frag.data_bit_padding = 0;

        ff_cbs_h2645_assemble_fragment(frag)
    }

    /// `ff_cbs_write_extradata(ctx, par, frag)`.
    pub fn write_extradata(
        &mut self,
        frag: &mut CodedBitstreamFragment,
    ) -> Result<Vec<u8>, i32> {
        self.write_fragment_data(frag)?;
        Ok(frag.data.clone())
    }
}

// ---------------------------------------------------------------------------
// Concrete C-named entry points (the C FUNC_LCEVC / FUNC_SEI macros
// instantiate cbs_lcevc_read_<name> / cbs_lcevc_write_<name> from the shared
// template).  These wrap the generic functions with GetBitContext /
// PutBitContext.
// ---------------------------------------------------------------------------

/// `FUNC(byte_alignment)` — no `current` argument.
pub fn cbs_lcevc_read_byte_alignment(
    gbc: &mut GetBitContext,
) -> Result<(), i32> {
    byte_alignment(gbc)
}
/// `FUNC(byte_alignment)` write side.
pub fn cbs_lcevc_write_byte_alignment(
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    byte_alignment(pbc)
}

/// `FUNC(rbsp_trailing_bits)` — no `current` argument.
pub fn cbs_lcevc_read_rbsp_trailing_bits(
    gbc: &mut GetBitContext,
) -> Result<(), i32> {
    rbsp_trailing_bits(gbc)
}
/// `FUNC(rbsp_trailing_bits)` write side.
pub fn cbs_lcevc_write_rbsp_trailing_bits(
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    rbsp_trailing_bits(pbc)
}

/// `FUNC(nal_unit_header)`.
pub fn cbs_lcevc_read_nal_unit_header(
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawNALUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    nal_unit_header(gbc, current, valid_type_mask)
}
/// `FUNC(nal_unit_header)` write side.
pub fn cbs_lcevc_write_nal_unit_header(
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawNALUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    nal_unit_header(pbc, current, valid_type_mask)
}

/// `LCEVC_BLOCK_FUNC(global_config)`.
pub fn cbs_lcevc_read_global_config(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawGlobalConfig,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    global_config(gbc, lcevc, current, state, nal_unit_type)
}
/// `LCEVC_BLOCK_FUNC(global_config)` write side.
pub fn cbs_lcevc_write_global_config(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawGlobalConfig,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    global_config(pbc, lcevc, current, state, nal_unit_type)
}

/// `LCEVC_BLOCK_FUNC(sequence_config)`.
pub fn cbs_lcevc_read_sequence_config(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawSequenceConfig,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    sequence_config(gbc, lcevc, current, state, nal_unit_type)
}
/// `LCEVC_BLOCK_FUNC(sequence_config)` write side.
pub fn cbs_lcevc_write_sequence_config(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawSequenceConfig,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    sequence_config(pbc, lcevc, current, state, nal_unit_type)
}

/// `LCEVC_BLOCK_FUNC(picture_config)`.
pub fn cbs_lcevc_read_picture_config(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawPictureConfig,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    picture_config(gbc, lcevc, current, state, nal_unit_type)
}
/// `LCEVC_BLOCK_FUNC(picture_config)` write side.
pub fn cbs_lcevc_write_picture_config(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawPictureConfig,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    picture_config(pbc, lcevc, current, state, nal_unit_type)
}

/// `LCEVC_BLOCK_FUNC(encoded_data)`.
pub fn cbs_lcevc_read_encoded_data(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawEncodedData,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    encoded_data(gbc, lcevc, current, state, nal_unit_type)
}
/// `LCEVC_BLOCK_FUNC(encoded_data)` write side.
pub fn cbs_lcevc_write_encoded_data(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawEncodedData,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    encoded_data(pbc, lcevc, current, state, nal_unit_type)
}

/// `FUNC(sei_payload)`.
pub fn cbs_lcevc_read_sei_payload(
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawSEI,
    payload_size: i32,
) -> Result<(), i32> {
    sei_payload(gbc, current, payload_size)
}
/// `FUNC(sei_payload)` write side.
pub fn cbs_lcevc_write_sei_payload(
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawSEI,
    payload_size: i32,
) -> Result<(), i32> {
    sei_payload(pbc, current, payload_size)
}

/// `FUNC(vui_parameters)`.
pub fn cbs_lcevc_read_vui_parameters(
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawVUI,
) -> Result<(), i32> {
    vui_parameters(gbc, current)
}
/// `FUNC(vui_parameters)` write side.
pub fn cbs_lcevc_write_vui_parameters(
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawVUI,
) -> Result<(), i32> {
    vui_parameters(pbc, current)
}

/// `LCEVC_BLOCK_FUNC(additional_info)`.
pub fn cbs_lcevc_read_additional_info(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawAdditionalInfo,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    additional_info(gbc, lcevc, current, state, nal_unit_type)
}
/// `LCEVC_BLOCK_FUNC(additional_info)` write side.
pub fn cbs_lcevc_write_additional_info(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawAdditionalInfo,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    additional_info(pbc, lcevc, current, state, nal_unit_type)
}

/// `LCEVC_BLOCK_FUNC(filler)`.
pub fn cbs_lcevc_read_filler(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawFiller,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    filler(gbc, lcevc, current, state, nal_unit_type)
}
/// `LCEVC_BLOCK_FUNC(filler)` write side.
pub fn cbs_lcevc_write_filler(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawFiller,
    state: &mut LCEVCProcessBlockState,
    nal_unit_type: u32,
) -> Result<(), i32> {
    filler(pbc, lcevc, current, state, nal_unit_type)
}

/// `FUNC(process_block)`.
pub fn cbs_lcevc_read_process_block(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawProcessBlock,
    nal_unit_type: u32,
) -> Result<(), i32> {
    process_block(gbc, lcevc, current, nal_unit_type)
}
/// `FUNC(process_block)` write side.
pub fn cbs_lcevc_write_process_block(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawProcessBlock,
    nal_unit_type: u32,
) -> Result<(), i32> {
    process_block(pbc, lcevc, current, nal_unit_type)
}

/// `FUNC(process_block_list)`.
pub fn cbs_lcevc_read_process_block_list(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawProcessBlockList,
    nal_unit_type: u32,
) -> Result<(), i32> {
    process_block_list_read(lcevc, gbc, current, nal_unit_type)
}
/// `FUNC(process_block_list)` write side.
pub fn cbs_lcevc_write_process_block_list(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawProcessBlockList,
    nal_unit_type: u32,
) -> Result<(), i32> {
    process_block_list_write(lcevc, pbc, current, nal_unit_type)
}

/// `FUNC(nal)`.
pub fn cbs_lcevc_read_nal(
    lcevc: &mut CodedBitstreamLCEVCContext,
    gbc: &mut GetBitContext,
    current: &mut LCEVCRawNAL,
    nal_unit_type: u32,
) -> Result<(), i32> {
    nal(gbc, lcevc, current, nal_unit_type)
}
/// `FUNC(nal)` write side.
pub fn cbs_lcevc_write_nal(
    lcevc: &mut CodedBitstreamLCEVCContext,
    pbc: &mut PutBitContext,
    current: &mut LCEVCRawNAL,
    nal_unit_type: u32,
) -> Result<(), i32> {
    nal(pbc, lcevc, current, nal_unit_type)
}

/// `SEI_FUNC(filler_payload)`.
pub fn ff_cbs_sei_read_filler_payload(
    gbc: &mut GetBitContext,
    current: &mut SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_filler_payload(gbc, current, state)
}
/// `SEI_FUNC(filler_payload)` write side.
pub fn ff_cbs_sei_write_filler_payload(
    pbc: &mut PutBitContext,
    current: &mut SEIRawFillerPayload,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_filler_payload(pbc, current, state)
}

/// `SEI_FUNC(user_data_registered)`.
pub fn ff_cbs_sei_read_user_data_registered(
    gbc: &mut GetBitContext,
    current: &mut SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_user_data_registered(gbc, current, state)
}
/// `SEI_FUNC(user_data_registered)` write side.
pub fn ff_cbs_sei_write_user_data_registered(
    pbc: &mut PutBitContext,
    current: &mut SEIRawUserDataRegistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_user_data_registered(pbc, current, state)
}

/// `SEI_FUNC(user_data_unregistered)`.
pub fn ff_cbs_sei_read_user_data_unregistered(
    gbc: &mut GetBitContext,
    current: &mut SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_user_data_unregistered(gbc, current, state)
}
/// `SEI_FUNC(user_data_unregistered)` write side.
pub fn ff_cbs_sei_write_user_data_unregistered(
    pbc: &mut PutBitContext,
    current: &mut SEIRawUserDataUnregistered,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_user_data_unregistered(pbc, current, state)
}

/// `SEI_FUNC(mastering_display_colour_volume)`.
pub fn ff_cbs_sei_read_mastering_display_colour_volume(
    gbc: &mut GetBitContext,
    current: &mut SEIRawMasteringDisplayColourVolume,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_mastering_display_colour_volume(gbc, current, state)
}
/// `SEI_FUNC(mastering_display_colour_volume)` write side.
pub fn ff_cbs_sei_write_mastering_display_colour_volume(
    pbc: &mut PutBitContext,
    current: &mut SEIRawMasteringDisplayColourVolume,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_mastering_display_colour_volume(pbc, current, state)
}

/// `SEI_FUNC(content_light_level_info)`.
pub fn ff_cbs_sei_read_content_light_level_info(
    gbc: &mut GetBitContext,
    current: &mut SEIRawContentLightLevelInfo,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_content_light_level_info(gbc, current, state)
}
/// `SEI_FUNC(content_light_level_info)` write side.
pub fn ff_cbs_sei_write_content_light_level_info(
    pbc: &mut PutBitContext,
    current: &mut SEIRawContentLightLevelInfo,
    state: &mut SEIMessageState,
) -> Result<(), i32> {
    sei_content_light_level_info(pbc, current, state)
}

// ---------------------------------------------------------------------------
// Unit tests (scalar golden vectors; the oracle test file covers full
// read/write round-trips against FFmpeg 9.1).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn hex_str(b: &[u8]) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        for &x in b {
            write!(s, "{x:02x}").unwrap();
        }
        s
    }

    fn write_bytes(f: impl FnOnce(&mut PutBitContext)) -> Vec<u8> {
        let mut pb = PutBitContext::new();
        f(&mut pb);
        let count = pb.put_bits_count();
        pb.flush_put_bits();
        assert_eq!(pb.put_bits_count(), count + (8 - count % 8) % 8);
        pb.output().to_vec()
    }

    // --- max_uint_bits / multi-byte ---

    #[test]
    fn max_uint_bits_golden() {
        assert_eq!(max_uint_bits(0), 0);
        assert_eq!(max_uint_bits(1), 1);
        assert_eq!(max_uint_bits(3), 7);
        assert_eq!(max_uint_bits(5), 31);
        assert_eq!(max_uint_bits(8), 255);
        assert_eq!(max_uint_bits(16), 0xffff);
        assert_eq!(max_uint_bits(32), 0xffff_ffff);
        assert_eq!(max_uint_bits(63), u64::MAX >> 1);
        assert_eq!(max_uint_bits(64), u64::MAX);
        assert_eq!(max_uint_bits(-1), 0);
    }

    #[test]
    fn multi_byte_roundtrip() {
        // cbs_write_multi_byte(0) writes a single 0x00 (av_log2(0) == 0).
        let mut pb = PutBitContext::new();
        assert_eq!(cbs_write_multi_byte(&mut pb, 0), 0);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0x00]);

        let values: &[u32] = &[
            0, 1, 0x7f, 0x80, 0x81, 0x3fff, 0x4000, 0x4001, 0x1fffff, 0x200000,
            0xffffff, 0x1000000, 0x0fffffff, 0x10000000, 0x7fffffff, 0x80000000,
            0xffffffff,
        ];
        for &v in values {
            let mut pb = PutBitContext::new();
            assert_eq!(cbs_write_multi_byte(&mut pb, v), 0);
            let bits = pb.put_bits_count();
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let mut out = 0u32;
            assert_eq!(cbs_read_multi_byte(&mut gb, &mut out), 0, "mb({v})");
            assert_eq!(out, v, "mb({v})");
            assert_eq!(gb.get_bits_count(), bits, "mb({v}) consumed");
        }
    }

    #[test]
    fn multi_byte_read_errors() {
        // 10 continuation bytes with nonzero low bits: the loop cap is
        // reached with the high bit still set and the accumulated value
        // overflows u32 (127 * (128^10 - 1) / 127 = 2^70 - 1 mod 2^64).
        let mut gb = GetBitContext::init_get_bits(&[0xffu8; 10]);
        let mut out = 0u32;
        assert_eq!(cbs_read_multi_byte(&mut gb, &mut out), AVERROR_INVALIDDATA);
        // Bitstream ended mid-sequence.
        let mut gb = GetBitContext::init_get_bits(&[0x80]);
        let mut out = 0u32;
        assert_eq!(cbs_read_multi_byte(&mut gb, &mut out), AVERROR_INVALIDDATA);
        // 10 continuation bytes of 0x80 accumulate to 0 (all low 7 bits zero)
        // and are accepted (the C loop cap is not an error by itself).
        let mut gb = GetBitContext::init_get_bits(&[0x80u8; 10]);
        let mut out = 0u32;
        assert_eq!(cbs_read_multi_byte(&mut gb, &mut out), 0);
        assert_eq!(out, 0);
    }

    // --- nal_unit_header ---

    #[test]
    fn nal_unit_header_roundtrip() {
        let valid_mask = (1 << LCEVC_IDR_NUT) | (1 << LCEVC_NON_IDR_NUT);
        for nut in [LCEVC_NON_IDR_NUT, LCEVC_IDR_NUT] {
            let mut hdr = LCEVCRawNALUnitHeader {
                nal_unit_type: nut as u8,
                reserved_flag: 0,
            };
            let bytes = write_bytes(|pb| {
                cbs_lcevc_write_nal_unit_header(pb, &mut hdr, valid_mask).unwrap();
            });
            assert_eq!(bytes.len(), 2);
            // forbidden_zero_bit=0, forbidden_one_bit=1, 5-bit type, 9 reserved.
            let want0 = match nut {
                LCEVC_NON_IDR_NUT => 0x78,
                LCEVC_IDR_NUT => 0x7a,
                _ => unreachable!(),
            };
            assert_eq!(bytes[0], want0);
            assert_eq!(bytes[1], 0);
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let mut out = LCEVCRawNALUnitHeader::default();
            cbs_lcevc_read_nal_unit_header(&mut gb, &mut out, valid_mask).unwrap();
            assert_eq!(out.nal_unit_type, nut as u8);
            assert_eq!(out.reserved_flag, 0);
        }
        // Invalid type.
        let mut hdr = LCEVCRawNALUnitHeader {
            nal_unit_type: 0,
            reserved_flag: 0,
        };
        let bytes = write_bytes(|pb| {
            pb.put_bits(1, 0);
            pb.put_bits(1, 1);
            pb.put_bits(5, 3);
            pb.put_bits(9, 0);
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawNALUnitHeader::default();
        assert_eq!(
            cbs_lcevc_read_nal_unit_header(&mut gb, &mut out, valid_mask),
            Err(AVERROR_INVALIDDATA)
        );
        let _ = hdr;
    }

    // --- sequence_config ---

    #[test]
    fn sequence_config_roundtrip() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut sc = LCEVCRawSequenceConfig {
            profile_idc: 1,
            level_idc: 2,
            sublevel_idc: 3,
            conformance_window_flag: 0,
            reserved_zeros_5bit: 0,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_sequence_config(&mut lcevc, pb, &mut sc, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        assert_eq!(hex_str(&bytes), "12c0");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawSequenceConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_sequence_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out, sc);
        assert_eq!(priv2.sc, Some(Box::new(sc)));
    }

    #[test]
    fn sequence_config_extended_profile() {
        // The extended profile/level escape (profile_idc == 15 || level_idc
        // == 15) reads the 3/4-bit values into profile_idc/level_idc again,
        // overwriting the 4-bit fields.  The write side cannot produce the
        // trap (a 4-bit profile_idc of 15 fails the 3-bit range check), so
        // hand-craft the bitstream:
        //   1111 1111 00 0 00000 | 111 1111 0 | (24 bits, no pad)
        //   profile=15 level=15 sub=0 conf=0 rsv=0 | prof=7 lev=15 rsv1=0
        let bytes = hex_bytes("ff00fe");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawSequenceConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_sequence_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        // The extended escape overwrote profile_idc (3 bits) and level_idc
        // (4 bits); extended_profile_idc/extended_level_idc are dead.
        assert_eq!(out.profile_idc, 7);
        assert_eq!(out.level_idc, 15);
        assert_eq!(out.extended_profile_idc, 0);
        assert_eq!(out.extended_level_idc, 0);

        // A valid escape round-trip: level_idc == 15 triggers the escape,
        // profile_idc (3 bits) must be <= 7.
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut sc = LCEVCRawSequenceConfig {
            profile_idc: 5,
            level_idc: 15,
            sublevel_idc: 0,
            conformance_window_flag: 0,
            reserved_zeros_5bit: 0,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_sequence_config(&mut lcevc, pb, &mut sc, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawSequenceConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_sequence_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out, sc);
    }

    #[test]
    fn sequence_config_conformance_window() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut sc = LCEVCRawSequenceConfig {
            profile_idc: 1,
            level_idc: 1,
            sublevel_idc: 0,
            conformance_window_flag: 1,
            reserved_zeros_5bit: 0,
            conf_win_left_offset: 1,
            conf_win_right_offset: 128,
            conf_win_top_offset: 16384,
            conf_win_bottom_offset: 0,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_sequence_config(&mut lcevc, pb, &mut sc, &mut st, LCEVC_NON_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawSequenceConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_sequence_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_NON_IDR_NUT)
            .unwrap();
        assert_eq!(out.conf_win_left_offset, 1);
        assert_eq!(out.conf_win_right_offset, 128);
        assert_eq!(out.conf_win_top_offset, 16384);
        assert_eq!(out.conf_win_bottom_offset, 0);
    }

    // --- global_config ---

    #[test]
    fn global_config_roundtrip_minimal() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        // chroma_step_width_flag == 0 infers chroma_step_width_multiplier = 64
        // on both read and write (the write-side infer range-checks it).
        let mut gc = LCEVCRawGlobalConfig {
            chroma_step_width_multiplier: 64,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_global_config(&mut lcevc, pb, &mut gc, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawGlobalConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_global_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out, gc);
        assert_eq!(out.chroma_step_width_multiplier, 64);
        assert_eq!(priv2.gc, Some(Box::new(gc)));
    }

    #[test]
    fn global_config_roundtrip_full() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut gc = LCEVCRawGlobalConfig {
            processed_planes_type_flag: 1,
            resolution_type: 63,
            transform_type: 1,
            chroma_sampling_type: 3,
            base_depth_type: 2,
            enhancement_depth_type: 1,
            temporal_step_width_modifier_signalled_flag: 1,
            predicted_residual_mode_flag: 1,
            temporal_tile_intra_signalling_enabled_flag: 1,
            temporal_enabled_flag: 1,
            upsample_type: 4,
            level1_filtering_signalled_flag: 1,
            scaling_mode_level1: 3,
            scaling_mode_level2: 2,
            tile_dimensions_type: 3,
            user_data_enabled: 1,
            level1_depth_flag: 1,
            chroma_step_width_flag: 1,
            planes_type: 5,
            reserved_zeros_4bit: 0,
            temporal_step_width_modifier: 0xaa,
            upsampler_coeff1: 0x1234,
            upsampler_coeff2: 0x5678,
            upsampler_coeff3: 0x9abc,
            upsampler_coeff4: 0xdef0,
            level1_filtering_first_coefficient: 7,
            level1_filtering_second_coefficient: 8,
            custom_tile_width: 1920,
            custom_tile_height: 1080,
            reserved_zeros_5bit: 0,
            compression_type_entropy_enabled_per_tile_flag: 1,
            compression_type_size_per_tile: 2,
            custom_resolution_width: 3840,
            custom_resolution_height: 2160,
            chroma_step_width_multiplier: 100,
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_global_config(&mut lcevc, pb, &mut gc, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawGlobalConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_global_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out, gc);
    }

    // --- picture_config ---

    #[test]
    fn picture_config_roundtrip() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        lcevc.gc = Some(Box::new(LCEVCRawGlobalConfig {
            transform_type: 1,
            temporal_enabled_flag: 1,
            ..Default::default()
        }));
        let mut pc = LCEVCRawPictureConfig {
            no_enhancement_bit_flag: 0,
            quant_matrix_mode: 5,
            dequant_offset_signalled_flag: 1,
            picture_type_bit_flag: 1,
            temporal_refresh_bit_flag: 0,
            step_width_sublayer1_enabled_flag: 1,
            step_width_sublayer2: 0x1234,
            dithering_control_flag: 1,
            field_type_bit_flag: 1,
            reserved_zeros_7bit: 0,
            step_width_sublayer1: 0x5678,
            level1_filtering_enabled_flag: 1,
            qm_coefficient_0: [0x11; 16],
            qm_coefficient_1: [0x22; 16],
            dequant_offset_mode_flag: 1,
            dequant_offset: 0x55,
            dithering_type: 1,
            reserverd_zero: 0,
            dithering_strength: 0x15,
            // infer(temporal_signalling_present_flag,
            //        temporal_enabled_flag && !temporal_refresh_bit_flag) = 1
            temporal_signalling_present_flag: 1,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_picture_config(&mut lcevc, pb, &mut pc, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawPictureConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        priv2.gc = Some(Box::new(LCEVCRawGlobalConfig {
            transform_type: 1,
            temporal_enabled_flag: 1,
            ..Default::default()
        }));
        cbs_lcevc_read_picture_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out, pc);
        assert_eq!(out.temporal_signalling_present_flag, 1);
        assert!(out.gc.is_some());
    }

    #[test]
    fn picture_config_no_enhancement() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        lcevc.gc = Some(Box::new(LCEVCRawGlobalConfig::default()));
        lcevc.dithering_control_flag = 1;
        let mut pc = LCEVCRawPictureConfig {
            no_enhancement_bit_flag: 1,
            reserved_zeros_4bit: 0,
            picture_type_bit_flag: 0,
            temporal_refresh_bit_flag: 1,
            temporal_signalling_present_flag: 1,
            // infer(dithering_control_flag, nal_unit_type == IDR ? 0
            // : lcevc.dithering_control_flag) = 1 (NON_IDR)
            dithering_control_flag: 1,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState::default();
            cbs_lcevc_write_picture_config(&mut lcevc, pb, &mut pc, &mut st, LCEVC_NON_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawPictureConfig::default();
        let mut st = LCEVCProcessBlockState::default();
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        priv2.gc = Some(Box::new(LCEVCRawGlobalConfig::default()));
        priv2.dithering_control_flag = 1;
        cbs_lcevc_read_picture_config(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_NON_IDR_NUT)
            .unwrap();
        assert_eq!(out, pc);
        // infer(dithering_control_flag, nal_unit_type == IDR ? 0 : lcevc)
        assert_eq!(out.dithering_control_flag, 1);
    }

    #[test]
    fn picture_config_requires_global_config() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut pc = LCEVCRawPictureConfig::default();
        let mut pb = PutBitContext::new();
        let mut st = LCEVCProcessBlockState::default();
        assert_eq!(
            cbs_lcevc_write_picture_config(&mut lcevc, &mut pb, &mut pc, &mut st, LCEVC_IDR_NUT),
            Err(AVERROR_INVALIDDATA)
        );
        let bytes = [0u8; 4];
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawPictureConfig::default();
        assert_eq!(
            cbs_lcevc_read_picture_config(&mut lcevc, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT),
            Err(AVERROR_INVALIDDATA)
        );
    }

    // --- vui / additional_info / filler ---

    #[test]
    fn vui_parameters_roundtrip() {
        let mut vui = LCEVCRawVUI {
            aspect_ratio_info_present_flag: 1,
            aspect_ratio_idc: 255,
            sar_width: 1,
            sar_height: 1,
            overscan_info_present_flag: 1,
            overscan_appropriate_flag: 1,
            video_signal_type_present_flag: 1,
            video_format: 5,
            video_full_range_flag: 1,
            colour_description_present_flag: 1,
            colour_primaries: 1,
            transfer_characteristics: 2,
            matrix_coefficients: 3,
            chroma_loc_info_present_flag: 1,
            chroma_sample_loc_type_top_field: 2,
            chroma_sample_loc_type_bottom_field: 3,
        };
        let bytes = write_bytes(|pb| {
            cbs_lcevc_write_vui_parameters(pb, &mut vui).unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawVUI::default();
        cbs_lcevc_read_vui_parameters(&mut gb, &mut out).unwrap();
        assert_eq!(out, vui);
    }

    #[test]
    fn vui_sar_height_truncation() {
        // Trap: sar_height is uint8_t in C; ub(16) truncates on read.
        // The flags are all 0, so the write side infers video_format = 5,
        // colour_primaries / transfer_characteristics / matrix_coefficients
        // = 2 (the struct must carry those inferred values).
        let mut vui = LCEVCRawVUI {
            aspect_ratio_info_present_flag: 1,
            aspect_ratio_idc: 255,
            sar_width: 0x1234,
            sar_height: 0x56,
            video_format: 5,
            colour_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            cbs_lcevc_write_vui_parameters(pb, &mut vui).unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawVUI::default();
        cbs_lcevc_read_vui_parameters(&mut gb, &mut out).unwrap();
        assert_eq!(out.sar_width, 0x1234);
        assert_eq!(out.sar_height, 0x56);

        // A stream with sar_height > 255 truncates to the low byte.
        let mut pb = PutBitContext::new();
        pb.put_bits(1, 1); // aspect_ratio_info_present_flag
        pb.put_bits(8, 255); // aspect_ratio_idc
        pb.put_bits(16, 0x1234); // sar_width
        pb.put_bits(16, 0xabcd); // sar_height (truncated to 0xcd)
        let bytes = pb.finish();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawVUI::default();
        cbs_lcevc_read_vui_parameters(&mut gb, &mut out).unwrap();
        assert_eq!(out.sar_width, 0x1234);
        assert_eq!(out.sar_height, 0xcd);
    }

    #[test]
    fn additional_info_vui_roundtrip() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut ai = LCEVCRawAdditionalInfo {
            additional_info_type: LCEVC_ADDITIONAL_INFO_TYPE_VUI as u8,
            vui: LCEVCRawVUI {
                video_signal_type_present_flag: 1,
                video_format: 5,
                colour_description_present_flag: 1,
                colour_primaries: 9,
                ..Default::default()
            },
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState {
                payload_type: LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO,
                payload_size: 0,
                extension_present: 0,
            };
            cbs_lcevc_write_additional_info(&mut lcevc, pb, &mut ai, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawAdditionalInfo::default();
        let mut st = LCEVCProcessBlockState {
            payload_type: LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO,
            payload_size: (bytes.len() as u32).wrapping_sub(1),
            extension_present: 0,
        };
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_additional_info(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out.additional_info_type, LCEVC_ADDITIONAL_INFO_TYPE_VUI as u8);
        assert_eq!(out.vui.video_format, 5);
        assert_eq!(out.vui.colour_primaries, 9);
    }

    #[test]
    fn additional_info_raw_roundtrip() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let payload = vec![0xde, 0xad, 0xbe, 0xef];
        let mut ai = LCEVCRawAdditionalInfo {
            additional_info_type: 7,
            payload_size: payload.len() as u32,
            payload: Some(payload.clone()),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState {
                payload_type: LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO,
                payload_size: (payload.len() as u32).wrapping_add(1),
                extension_present: 0,
            };
            cbs_lcevc_write_additional_info(&mut lcevc, pb, &mut ai, &mut st, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawAdditionalInfo::default();
        let mut st = LCEVCProcessBlockState {
            payload_type: LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO,
            payload_size: (payload.len() as u32).wrapping_add(1),
            extension_present: 0,
        };
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_additional_info(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out.additional_info_type, 7);
        assert_eq!(out.payload, Some(payload));
    }

    #[test]
    fn filler_roundtrip() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut f = LCEVCRawFiller { filler_size: 3 };
        let bytes = write_bytes(|pb| {
            let mut st = LCEVCProcessBlockState {
                payload_type: LCEVC_PAYLOAD_TYPE_FILLER,
                payload_size: 3,
                extension_present: 0,
            };
            cbs_lcevc_write_filler(&mut lcevc, pb, &mut f, &mut st, LCEVC_IDR_NUT).unwrap();
        });
        assert_eq!(hex_str(&bytes), "aaaaaa");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawFiller::default();
        let mut st = LCEVCProcessBlockState {
            payload_type: LCEVC_PAYLOAD_TYPE_FILLER,
            payload_size: 3,
            extension_present: 0,
        };
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        cbs_lcevc_read_filler(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT).unwrap();
        assert_eq!(out.filler_size, 3);
    }

    #[test]
    fn filler_size_mismatch() {
        let bytes = [0xaa, 0xaa, 0x80];
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawFiller::default();
        let mut st = LCEVCProcessBlockState {
            payload_type: LCEVC_PAYLOAD_TYPE_FILLER,
            payload_size: 3,
            extension_present: 0,
        };
        let mut priv2 = CodedBitstreamLCEVCContext::new();
        assert_eq!(
            cbs_lcevc_read_filler(&mut priv2, &mut gb, &mut out, &mut st, LCEVC_IDR_NUT),
            Err(AVERROR_INVALIDDATA)
        );
    }

    // --- SEI payloads ---

    #[test]
    fn sei_content_light_level_roundtrip() {
        let mut msg = SEIRawMessage {
            payload_type: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
            payload_size: 4,
            payload: SeiPayload::ContentLightLevelInfo(SEIRawContentLightLevelInfo {
                max_content_light_level: 0x1234,
                max_pic_average_light_level: 0x5678,
            }),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            ff_cbs_sei_write_message(pb, &mut msg).unwrap();
        });
        // 4 bytes: 0x1234 0x5678
        assert_eq!(hex_str(&bytes), "12345678");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = SEIRawMessage {
            payload_type: SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
            payload_size: 4,
            ..Default::default()
        };
        ff_cbs_sei_read_message(&mut gb, &mut out).unwrap();
        match &out.payload {
            SeiPayload::ContentLightLevelInfo(cll) => {
                assert_eq!(cll.max_content_light_level, 0x1234);
                assert_eq!(cll.max_pic_average_light_level, 0x5678);
            }
            _ => panic!("payload"),
        }
    }

    #[test]
    fn sei_mastering_display_roundtrip() {
        let mut msg = SEIRawMessage {
            payload_type: SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
            payload_size: 24,
            payload: SeiPayload::MasteringDisplayColourVolume(
                SEIRawMasteringDisplayColourVolume {
                    display_primaries_x: [1, 2, 3],
                    display_primaries_y: [4, 5, 6],
                    white_point_x: 7,
                    white_point_y: 8,
                    max_display_mastering_luminance: 0x1234_5678,
                    min_display_mastering_luminance: 0x9abc_def0,
                },
            ),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            ff_cbs_sei_write_message(pb, &mut msg).unwrap();
        });
        assert_eq!(bytes.len(), 24);
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = SEIRawMessage {
            payload_type: SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
            payload_size: 24,
            ..Default::default()
        };
        ff_cbs_sei_read_message(&mut gb, &mut out).unwrap();
        match &out.payload {
            SeiPayload::MasteringDisplayColourVolume(mdcv) => {
                assert_eq!(mdcv.display_primaries_x, [1, 2, 3]);
                assert_eq!(mdcv.display_primaries_y, [4, 5, 6]);
                assert_eq!(mdcv.white_point_x, 7);
                assert_eq!(mdcv.white_point_y, 8);
                assert_eq!(mdcv.max_display_mastering_luminance, 0x1234_5678);
                assert_eq!(mdcv.min_display_mastering_luminance, 0x9abc_def0);
            }
            _ => panic!("payload"),
        }
    }

    #[test]
    fn sei_user_data_registered_roundtrip() {
        let mut msg = SEIRawMessage {
            payload_type: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
            payload_size: 5,
            payload: SeiPayload::UserDataRegistered(SEIRawUserDataRegistered {
                itu_t_t35_country_code: 0,
                data: vec![1, 2, 3, 4],
                data_length: 4,
                ..Default::default()
            }),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            ff_cbs_sei_write_message(pb, &mut msg).unwrap();
        });
        // country code 0 + 4 payload bytes (payload_size 5)
        assert_eq!(bytes.len(), 5);
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = SEIRawMessage {
            payload_type: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
            payload_size: 5,
            ..Default::default()
        };
        ff_cbs_sei_read_message(&mut gb, &mut out).unwrap();
        match &out.payload {
            SeiPayload::UserDataRegistered(udr) => {
                assert_eq!(udr.itu_t_t35_country_code, 0);
                assert_eq!(udr.data_length, 4);
                assert_eq!(udr.data, vec![1, 2, 3, 4]);
            }
            _ => panic!("payload"),
        }
    }

    #[test]
    fn sei_user_data_registered_ff_country() {
        // country code 0xff adds the extension byte (i = 2).
        let mut msg = SEIRawMessage {
            payload_type: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
            payload_size: 4,
            payload: SeiPayload::UserDataRegistered(SEIRawUserDataRegistered {
                itu_t_t35_country_code: 0xff,
                itu_t_t35_country_code_extension_byte: 0x42,
                data: vec![0xde, 0xad],
                data_length: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            ff_cbs_sei_write_message(pb, &mut msg).unwrap();
        });
        assert_eq!(hex_str(&bytes), "ff42dead");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = SEIRawMessage {
            payload_type: SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
            payload_size: 4,
            ..Default::default()
        };
        ff_cbs_sei_read_message(&mut gb, &mut out).unwrap();
        match &out.payload {
            SeiPayload::UserDataRegistered(udr) => {
                assert_eq!(udr.itu_t_t35_country_code, 0xff);
                assert_eq!(udr.itu_t_t35_country_code_extension_byte, 0x42);
                assert_eq!(udr.data_length, 2);
                assert_eq!(udr.data, vec![0xde, 0xad]);
            }
            _ => panic!("payload"),
        }
    }

    #[test]
    fn sei_user_data_unregistered_roundtrip() {
        let mut msg = SEIRawMessage {
            payload_type: SEI_TYPE_USER_DATA_UNREGISTERED,
            payload_size: 20,
            payload: SeiPayload::UserDataUnregistered(SEIRawUserDataUnregistered {
                uuid_iso_iec_11578: [0xaa; 16],
                data: vec![1, 2, 3, 4],
                data_length: 4,
                ..Default::default()
            }),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            ff_cbs_sei_write_message(pb, &mut msg).unwrap();
        });
        assert_eq!(bytes.len(), 20);
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = SEIRawMessage {
            payload_type: SEI_TYPE_USER_DATA_UNREGISTERED,
            payload_size: 20,
            ..Default::default()
        };
        ff_cbs_sei_read_message(&mut gb, &mut out).unwrap();
        match &out.payload {
            SeiPayload::UserDataUnregistered(udu) => {
                assert_eq!(udu.uuid_iso_iec_11578, [0xaa; 16]);
                assert_eq!(udu.data_length, 4);
                assert_eq!(udu.data, vec![1, 2, 3, 4]);
            }
            _ => panic!("payload"),
        }
    }

    #[test]
    fn sei_unknown_raw_roundtrip() {
        let mut msg = SEIRawMessage {
            payload_type: 99,
            payload_size: 3,
            payload: SeiPayload::Unknown(vec![1, 2, 3]),
            ..Default::default()
        };
        let bytes = write_bytes(|pb| {
            ff_cbs_sei_write_message(pb, &mut msg).unwrap();
        });
        assert_eq!(hex_str(&bytes), "010203");
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = SEIRawMessage {
            payload_type: 99,
            payload_size: 3,
            ..Default::default()
        };
        ff_cbs_sei_read_message(&mut gb, &mut out).unwrap();
        assert_eq!(out.payload, SeiPayload::Unknown(vec![1, 2, 3]));
    }

    // --- process_block_list / nal ---

    #[test]
    fn process_block_list_roundtrip() {
        let mut list = LCEVCRawProcessBlockList::default();
        // Block 0: sequence_config, 2 bytes.
        ff_cbs_lcevc_list_add(&mut list, -1).unwrap();
        list.blocks[0].payload_type = LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG;
        list.blocks[0].payload_size = 2;
        list.blocks[0].payload = LcevcPayload::SequenceConfig(LCEVCRawSequenceConfig {
            profile_idc: 1,
            level_idc: 1,
            ..Default::default()
        });
        // Block 1: filler, 2 bytes.
        ff_cbs_lcevc_list_add(&mut list, -1).unwrap();
        list.blocks[1].payload_type = LCEVC_PAYLOAD_TYPE_FILLER;
        list.blocks[1].payload_size = 2;
        list.blocks[1].payload = LcevcPayload::Filler(LCEVCRawFiller { filler_size: 2 });

        let mut priv_w = CodedBitstreamLCEVCContext::new();
        let bytes = write_bytes(|pb| {
            cbs_lcevc_write_process_block_list(
                &mut priv_w,
                pb,
                &mut list,
                LCEVC_IDR_NUT,
            )
            .unwrap();
        });

        let mut priv_r = CodedBitstreamLCEVCContext::new();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawProcessBlockList::default();
        cbs_lcevc_read_process_block_list(
            &mut priv_r,
            &mut gb,
            &mut out,
            LCEVC_IDR_NUT,
        )
        .unwrap();
        assert_eq!(out.nb_blocks, 2);
        assert_eq!(out.blocks[0].payload_type, LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG);
        assert_eq!(out.blocks[0].payload_size, 2);
        assert_eq!(
            out.blocks[0].payload,
            LcevcPayload::SequenceConfig(LCEVCRawSequenceConfig {
                profile_idc: 1,
                level_idc: 1,
                ..Default::default()
            })
        );
        assert_eq!(out.blocks[1].payload_type, LCEVC_PAYLOAD_TYPE_FILLER);
        assert_eq!(out.blocks[1].payload_size, 2);
        assert_eq!(
            out.blocks[1].payload,
            LcevcPayload::Filler(LCEVCRawFiller { filler_size: 2 })
        );
        assert_eq!(priv_r.sc, Some(Box::new(LCEVCRawSequenceConfig {
            profile_idc: 1,
            level_idc: 1,
            ..Default::default()
        })));
    }

    #[test]
    fn process_block_unknown_type_roundtrip() {
        // LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED (4) is not in the
        // descriptor table -> raw bytes.
        let mut list = LCEVCRawProcessBlockList::default();
        ff_cbs_lcevc_list_add(&mut list, -1).unwrap();
        list.blocks[0].payload_type = LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED;
        list.blocks[0].payload_size = 4;
        list.blocks[0].payload = LcevcPayload::Unknown(vec![0x11, 0x22, 0x33, 0x44]);

        let mut priv_w = CodedBitstreamLCEVCContext::new();
        let bytes = write_bytes(|pb| {
            cbs_lcevc_write_process_block_list(&mut priv_w, pb, &mut list, LCEVC_IDR_NUT)
                .unwrap();
        });
        let mut priv_r = CodedBitstreamLCEVCContext::new();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawProcessBlockList::default();
        cbs_lcevc_read_process_block_list(&mut priv_r, &mut gb, &mut out, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out.nb_blocks, 1);
        assert_eq!(out.blocks[0].payload_type, LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED);
        assert_eq!(out.blocks[0].payload_size, 4);
        assert_eq!(
            out.blocks[0].payload,
            LcevcPayload::Unknown(vec![0x11, 0x22, 0x33, 0x44])
        );
    }

    #[test]
    fn process_block_extension_bits_roundtrip() {
        // A picture_config payload whose written size is smaller than the
        // size-delimited payload: the slack carries extension bits.
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        lcevc.gc = Some(Box::new(LCEVCRawGlobalConfig::default()));
        let mut pc = LCEVCRawPictureConfig {
            no_enhancement_bit_flag: 1,
            reserved_zeros_4bit: 0,
            picture_type_bit_flag: 0,
            temporal_refresh_bit_flag: 0,
            temporal_signalling_present_flag: 0,
            ..Default::default()
        };
        // Write the payload once to find its natural size.
        let mut pb = PutBitContext::new();
        let mut st = LCEVCProcessBlockState {
            payload_type: LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG,
            payload_size: 0,
            extension_present: 0,
        };
        cbs_lcevc_write_picture_config(&mut lcevc, &mut pb, &mut pc, &mut st, LCEVC_IDR_NUT)
            .unwrap();
        let natural_bits = pb.put_bits_count();
        let natural_bytes = ((natural_bits + 7) / 8) as u32;
        // Build a block with a larger size delimiter (extension present).
        let mut list = LCEVCRawProcessBlockList::default();
        ff_cbs_lcevc_list_add(&mut list, -1).unwrap();
        list.blocks[0].payload_type = LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG;
        list.blocks[0].payload_size = natural_bytes + 1;
        list.blocks[0].payload = LcevcPayload::PictureConfig(pc.clone());
        // 7 extension bits + the payload_bit_equal_to_one stop bit fill the
        // extra byte (8 + 7 + 1 = 16 bits = 2 bytes).
        list.blocks[0].extension_bit_length = 7;
        list.blocks[0].extension_data = Some(vec![0x25]);

        let mut priv_w = CodedBitstreamLCEVCContext::new();
        priv_w.gc = Some(Box::new(LCEVCRawGlobalConfig::default()));
        let bytes = write_bytes(|pb| {
            cbs_lcevc_write_process_block_list(&mut priv_w, pb, &mut list, LCEVC_IDR_NUT)
                .unwrap();
        });

        let mut priv_r = CodedBitstreamLCEVCContext::new();
        priv_r.gc = Some(Box::new(LCEVCRawGlobalConfig::default()));
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawProcessBlockList::default();
        cbs_lcevc_read_process_block_list(&mut priv_r, &mut gb, &mut out, LCEVC_IDR_NUT)
            .unwrap();
        assert_eq!(out.nb_blocks, 1);
        assert_eq!(out.blocks[0].payload_size, natural_bytes + 1);
        assert_eq!(out.blocks[0].extension_bit_length, 7);
        assert_eq!(out.blocks[0].extension_data, Some(vec![0x25]));
    }

    #[test]
    fn nal_roundtrip_idr() {
        let mut nal = LCEVCRawNAL::default();
        nal.nal_unit_header = LCEVCRawNALUnitHeader {
            nal_unit_type: LCEVC_IDR_NUT as u8,
            reserved_flag: 0,
        };
        ff_cbs_lcevc_list_add(&mut nal.process_block_list, -1).unwrap();
        nal.process_block_list.blocks[0].payload_type = LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG;
        nal.process_block_list.blocks[0].payload_size = 2;
        nal.process_block_list.blocks[0].payload = LcevcPayload::SequenceConfig(
            LCEVCRawSequenceConfig {
                profile_idc: 1,
                level_idc: 1,
                ..Default::default()
            },
        );

        let mut priv_w = CodedBitstreamLCEVCContext::new();
        let bytes = write_bytes(|pb| {
            cbs_lcevc_write_nal(&mut priv_w, pb, &mut nal, LCEVC_IDR_NUT).unwrap();
        });
        // 2-byte NAL header + 1-byte block header + 2-byte payload + 1-byte
        // rbsp_trailing_bits = 6 bytes.
        assert_eq!(bytes.len(), 6);
        assert_eq!(bytes[0], 0x7a);
        assert_eq!(bytes[1], 0x00);
        assert_eq!(bytes[5], 0x80);

        let mut priv_r = CodedBitstreamLCEVCContext::new();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = LCEVCRawNAL::default();
        cbs_lcevc_read_nal(&mut priv_r, &mut gb, &mut out, LCEVC_IDR_NUT).unwrap();
        assert_eq!(out.nal_unit_header.nal_unit_type, LCEVC_IDR_NUT as u8);
        assert_eq!(out.process_block_list.nb_blocks, 1);
        assert_eq!(
            out.process_block_list.blocks[0].payload,
            LcevcPayload::SequenceConfig(LCEVCRawSequenceConfig {
                profile_idc: 1,
                level_idc: 1,
                ..Default::default()
            })
        );
        assert_eq!(gb.get_bits_count(), bytes.len() as i32 * 8);
    }

    // --- split / assemble ---

    #[test]
    fn split_annex_b_roundtrip() {
        // 00 00 00 01 7A 00 20 11 00 80 (IDR + sequence_config).
        let data = hex_bytes("000000017a0040110080");
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut frag = CodedBitstreamFragment::default();
        lcevc.read(&mut frag, &data, false).unwrap();
        assert_eq!(frag.nb_units, 1);
        assert_eq!(frag.units[0].type_, LCEVC_IDR_NUT);
        assert!(frag.units[0].content.is_some());
        lcevc.write_fragment_data(&mut frag).unwrap();
        assert_eq!(frag.data, data);
    }

    #[test]
    fn split_lvcc_header() {
        // LVCC header: version=1, profile=1, level=1, chroma=0, nal_size=0xff,
        // width=16, height=16, 0xff, 1 array (IDR, 1 NAL of 6 bytes).
        let nal = hex_bytes("7a0040110080");
        let mut lvcc = vec![
            1, 1, 1, 0, 0xff, 0, 0, 0, 16, 0, 0, 0, 16, 0xff, 1,
        ];
        lvcc.push(LCEVC_IDR_NUT as u8);
        lvcc.push(0);
        lvcc.push(1);
        lvcc.push(0);
        lvcc.push(nal.len() as u8);
        lvcc.extend_from_slice(&nal);
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut frag = CodedBitstreamFragment::default();
        lcevc.read(&mut frag, &lvcc, true).unwrap();
        assert!(lcevc.mp4);
        assert_eq!(lcevc.nal_length_size, 4);
        assert_eq!(frag.nb_units, 1);
        assert_eq!(frag.units[0].type_, LCEVC_IDR_NUT);
        // Write back: the context is now in MP4 mode, so the fragment is
        // assembled as Annex B (assemble_fragment always writes start codes).
        lcevc.write_fragment_data(&mut frag).unwrap();
        assert_eq!(frag.data, hex_bytes("000000017a0040110080"));
    }

    #[test]
    fn split_lvcc_bad_version() {
        let data = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(
            lcevc.read(&mut frag, &data, true),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn split_empty_fragment() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut frag = CodedBitstreamFragment::default();
        lcevc.read(&mut frag, &[], false).unwrap();
        assert_eq!(frag.nb_units, 0);
    }

    #[test]
    fn assemble_emulation_prevention() {
        // A NAL whose payload contains four consecutive zero bytes must gain
        // one emulation_prevention_three_byte on reassembly:
        //   7A 00 00 00 00 80  ->  7A 00 00 03 00 00 80
        let data = hex_bytes("000000017a0000000080");
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut frag = CodedBitstreamFragment::default();
        // The NAL is invalid syntax, but split only parses the header; use a
        // raw unit instead.
        let _ = lcevc.read(&mut frag, &data, false);
        let mut frag2 = CodedBitstreamFragment::default();
        frag2.units.push(CodedBitstreamUnit {
            type_: LCEVC_IDR_NUT,
            data: hex_bytes("7a0000000080"),
            data_size: 6,
            data_bit_padding: 0,
            content: None,
        });
        frag2.nb_units = 1;
        ff_cbs_h2645_assemble_fragment(&mut frag2).unwrap();
        // 00 00 00 01 | 7A 00 00 03 00 00 80
        assert_eq!(
            frag2.data,
            hex_bytes("000000017a000003000080")
        );
    }

    #[test]
    fn list_add_geometric_growth() {
        let mut list = LCEVCRawProcessBlockList::default();
        let mut expected_alloc = 0i32;
        for i in 0..20 {
            ff_cbs_lcevc_list_add(&mut list, -1).unwrap();
            if i == 0 || (i as i32) >= expected_alloc {
                expected_alloc = 2 * expected_alloc + 1;
            }
            assert_eq!(list.nb_blocks, i + 1);
            assert_eq!(list.nb_blocks_allocated, expected_alloc);
        }
        // Insert in the middle.
        ff_cbs_lcevc_list_add(&mut list, 5).unwrap();
        assert_eq!(list.nb_blocks, 21);
        assert_eq!(list.blocks[5].payload_type, 0);
    }

    #[test]
    fn find_and_delete_process_block() {
        let mut lcevc = CodedBitstreamLCEVCContext::new();
        let mut frag = CodedBitstreamFragment::default();
        let data = hex_bytes("000000017a0040110080");
        lcevc.read(&mut frag, &data, false).unwrap();

        let mut iter = None;
        let (unit_idx, block_idx) =
            ff_cbs_lcevc_find_process_block(&frag, LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &mut iter)
                .unwrap();
        assert_eq!((unit_idx, block_idx), (0, 0));
        assert_eq!(iter, Some((0, 0)));
        assert_eq!(
            ff_cbs_lcevc_find_process_block(&frag, LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &mut iter),
            Err(AVERROR_ENOENT)
        );

        // Add an additional-info block after the sequence config.
        let ai = LcevcPayload::AdditionalInfo(LCEVCRawAdditionalInfo {
            additional_info_type: LCEVC_ADDITIONAL_INFO_TYPE_VUI as u8,
            ..Default::default()
        });
        ff_cbs_lcevc_add_process_block(&lcevc, &mut frag.units[0], 1, LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO, ai).unwrap();
        assert_eq!(frag.units[0].content.as_ref().unwrap().process_block_list.nb_blocks, 2);

        // Delete all filler blocks (none here).
        ff_cbs_lcevc_delete_process_block_type(&lcevc, &mut frag, LCEVC_PAYLOAD_TYPE_FILLER);
        assert_eq!(frag.units[0].content.as_ref().unwrap().process_block_list.nb_blocks, 2);

        // Delete the additional-info block.
        ff_cbs_lcevc_delete_process_block_type(&lcevc, &mut frag, LCEVC_PAYLOAD_TYPE_ADDITIONAL_INFO);
        assert_eq!(frag.units[0].content.as_ref().unwrap().process_block_list.nb_blocks, 1);
    }

    #[test]
    fn h2645_packet_split_golden() {
        // Two NALs, 4-byte start codes.  The RBSP extractor keeps the byte
        // before the next start code (the first NAL's trailing zero); the
        // trailing-zero strip happens in ff_cbs_h2645_fragment_add_nals.
        let data = hex_bytes("000000017a004011008000000001780040110080");
        let nals = h2645_packet_split(&data, 0, false, true).unwrap();
        assert_eq!(nals.len(), 2);
        assert_eq!(nals[0].type_, LCEVC_IDR_NUT as u8);
        assert_eq!(nals[0].data, hex_bytes("7a004011008000"));
        assert_eq!(nals[0].size, 7);
        assert_eq!(nals[1].type_, LCEVC_NON_IDR_NUT as u8);
        assert_eq!(nals[1].data, hex_bytes("780040110080"));
        // Length-prefixed (NALFF), 2-byte sizes.
        let mut lp = Vec::new();
        for nal in &nals {
            lp.push((nal.data.len() >> 8) as u8);
            lp.push(nal.data.len() as u8);
            lp.extend_from_slice(&nal.data);
        }
        let nals2 = h2645_packet_split(&lp, 2, true, true).unwrap();
        assert_eq!(nals2.len(), 2);
        assert_eq!(nals2[0].data, nals[0].data);
        assert_eq!(nals2[1].data, nals[1].data);
    }

    #[test]
    fn h2645_extract_rbsp_golden() {
        // No escape -> fast path (small_padding).
        let (d, c) = h2645_extract_rbsp(&[0x7a, 0x00, 0x80], true);
        assert_eq!(d, vec![0x7a, 0x00, 0x80]);
        assert_eq!(c, 3);
        // Emulation prevention 00 00 03 01 -> 00 00 01.
        let (d, c) = h2645_extract_rbsp(&[0x7a, 0x00, 0x00, 0x03, 0x01, 0x80], false);
        assert_eq!(d, vec![0x7a, 0x00, 0x00, 0x01, 0x80]);
        assert_eq!(c, 6);
    }

    #[test]
    fn write_slice_data_golden() {
        // Aligned copy path.
        let mut pb = PutBitContext::new();
        ff_cbs_h2645_write_slice_data(&mut pb, &[0x11, 0x22, 0x80], 3, 0).unwrap();
        let bytes = pb.finish();
        assert_eq!(bytes, vec![0x11, 0x22, 0x80]);
        // Unaligned start (data_bit_start = 3): copy the remaining 5 bits of
        // the first byte (0xf8 & 0x1f = 0x18 = 11000), then 0x00, then the
        // stop bit of 0x80 (1 bit) + 2 pad bits -> 11000 00000000 1 00.
        let mut pb = PutBitContext::new();
        ff_cbs_h2645_write_slice_data(&mut pb, &[0xf8, 0x00, 0x80], 3, 3).unwrap();
        let bytes = pb.finish();
        assert_eq!(bytes, vec![0xc0, 0x04]);
    }
}
