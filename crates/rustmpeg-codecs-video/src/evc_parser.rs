//! EVC format parser — literal port of `libavcodec/evc_parser.c` (FFmpeg
//! release/9.1), plus the shared EVC parameter-set / slice-header readers it
//! drives: `libavcodec/evc_ps.c` (`ff_evc_parse_sps` / `ff_evc_parse_pps` /
//! `ff_evc_ps_free`), `libavcodec/evc_parse.c` (`ff_evc_parse_slice_header` /
//! `ff_evc_derive_poc`) and the inline `evc_read_nal_unit_length` of
//! `libavcodec/evc_parse.h`.
//!
//! # Coverage
//!
//! * [`evc_parser_descriptor`] / [`evc_parser_init`]: the `ff_evc_parser`
//!   descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_EVC)`, name "evc"), usable
//!   through `rustmpeg_codec_core::parser::av_parser_parse2`.
//! * [`EvcParser::evc_parse`] (`evc_parse`): the whole-buffer access-unit
//!   parse — the NAL-unit length-prefix walk, SPS/PPS/slice-header parsing
//!   and the `AVCodecParserContext` side info (coded/visible dimensions,
//!   `pict_type`, `key_frame`, `format`, `output_picture_number`,
//!   `picture_structure`) plus the `AVCodecContext` writes (`profile`,
//!   `framerate`).
//! * [`EvcParser::decode_extradata`] (`decode_extradata`): the evcC
//!   (ISO/IEC 14496-15:2021 12.3.3.2) decoder configuration record parse,
//!   run once before the first access unit.
//! * The full SPS/PPS/VUI/HRD/RPL syntax readers (7.3.2.1 / 7.3.2.2 /
//!   E.2.1 / E.2.2 / 7.3.7), the slice header reader (7.3.2.6) and both
//!   POC derivation paths (8.3.1).
//!
//! # Representation notes (same algorithm, Rust containers)
//!
//! * `EVCParserContext { EVCParamSets ps; EVCParserPoc poc; int
//!   parsed_extradata; }` becomes [`EvcParser`]. `EVCParamSets` is a
//!   `sps[16]` / `pps[64]` array of owning pointers in C; here it is
//!   `Vec<Option<EvcParserSps>>` / `Vec<Option<EvcParserPps>>` (NULL ==
//!   None). `av_mallocz` zero-init == `Default`.
//! * `av_log()` output is omitted (the parser has no log callback in the
//!   local model); every C error path is preserved.
//! * `av_assert0(sps && pps)` after a successful slice-header parse is
//!   unreachable (the slice-header reader already rejects missing parameter
//!   sets); it is kept as a defensive `AVERROR_INVALIDDATA`.
//! * `init_get_bits8`'s `byte_size > INT_MAX / 8` rejection is kept.
//! * The C reads `avctx->extradata` once into a local pointer; the Rust port
//!   copies the bytes so the `&mut AVCodecContext` can be handed to
//!   `parse_nal_unit` (extradata is never mutated while parsing).
//!
//! # Traps (bit-exactness notes)
//!
//! * **No frame splitting.** Unlike most parsers, `evc_parse` never calls
//!   `ff_combine_frame` / `find_frame_end`: the whole input buffer is one
//!   access unit. It returns `buf_size` and outputs the whole buffer (or
//!   nothing, on any parse error). The EVC demuxer (`libavformat/evcdec.c`)
//!   groups access units with the `evc_frame_merge` BSF and drives the
//!   parser with `PARSER_FLAG_COMPLETE_FRAMES`.
//! * `parse_nal_units`'s `int nalu_size = evc_read_nal_unit_length(...)`
//!   truncates the `uint32_t` length to `int`: a length above INT_MAX wraps
//!   negative, passes the signed `data_size < nalu_size` check, and is then
//!   rejected by `parse_nal_unit`'s `buf_size <= 0` guard. Reproduced with
//!   `as i32`.
//! * Many `EVCParserSPS` / `EVCParserPPS` fields are `uint8_t` / `uint16_t`
//!   in C; the value is truncated *before* the range check (e.g.
//!   `num_ref_pic_list_in_sps`, `num_points_in_qp_table_minus1`,
//!   `tile_id_len_minus1`, `cpb_cnt_minus1`,
//!   `chroma_sample_loc_type_top/bottom_field`,
//!   `num_ref_idx_default_active_minus1`, `additional_lt_poc_lsb_len`,
//!   `pps_seq_parameter_set_id`). Reproduced with `as u8` / `as u16`.
//! * `get_ue_golomb` returns a negative error code on the `log < 7` path; C
//!   assigns it to `unsigned` fields, so the value becomes a huge unsigned
//!   that the callers' range checks reject. Reproduced with `Err(e) => e as
//!   u32`.
//! * `av_reduce(&avctx->framerate.den, &avctx->framerate.num, num, den,
//!   1 << 30)` swaps the outputs: `framerate = den/num` reduced, i.e.
//!   `time_scale / num_units_in_tick`. Reproduced by assigning the reduced
//!   denominator to `num` and the numerator to `den`.
//! * The visible-size crop subtraction is `uint32_t` arithmetic in C
//!   (`pic_width_in_luma_samples - crop_left - crop_right`); it wraps. The
//!   result converts to `int` (two's complement). Reproduced with
//!   `wrapping_sub`.
//! * `s->format` is derived from `bit_depth_chroma_minus8 + 8` (not the luma
//!   depth) and only 8/9/10/12/14/16 map to a pixel format; every other
//!   depth leaves `AV_PIX_FMT_NONE`. `chroma_format_idc` indexes the tables
//!   directly; the SPS reader guarantees `<= 3`.
//! * `evc_parse` resets only `picture_structure` and `key_frame` (to 0).
//!   `pict_type` / `width` / `height` / `format` / `output_picture_number`
//!   are written only when a slice NAL is parsed; a packet without a slice
//!   keeps the previous values (`av_parser_init` leaves `pict_type = I`).
//! * `decode_extradata`'s return value is ignored and `parsed_extradata` is
//!   set even when it fails; the evcC `nalu_length_field_size` is validated
//!   (1/2/4) but never used — the elementary-stream walk always uses 4-byte
//!   prefixes.
//! * The sub-GOP POC path computes `PocOffset` in `f64`
//!   (`(int)(SubGopLength * ((2.0 * DocOffset + 1) / (1 << tid) - 2))`),
//!   truncation toward zero.
//! * `ff_evc_derive_poc` / slice-header errors propagate verbatim from
//!   `parse_nal_unit`, but `parse_nal_units` flattens every negative return
//!   to `AVERROR_INVALIDDATA`, and `evc_parse` flattens that to "no output,
//!   consume everything".
//! * The POC accumulators (`PicOrderCntVal`, `prevPicOrderCntVal`) use
//!   wrapping `i32` arithmetic: C `int` overflow is UB but wraps on every
//!   supported platform.
//!
//! # Documented limits
//!
//! * `av_log()` diagnostics are not reproduced (no log callback).
//! * The C `av_assert0` aborts are defensive errors (see above).
//! * `evc_read_nal_unit_length` zero-fills bytes past the slice end instead
//!   of reading out of bounds (C relies on the caller's `bits_size`
//!   contract; every in-tree caller honours it).
//! * Extradata longer than the local `Vec` (an inconsistent
//!   `extradata_size` > `extradata.len()`) is clamped; C would read out of
//!   bounds.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    // The syntax readers mirror the C `for (i = 0; i < n; i++)` loops
    // index-by-index; the range form is the literal port.
    clippy::needless_range_loop,
    // `let mut sps = EvcParserSps::default(); sps.field = ...` is the C
    // `sps = av_mallocz(...); sps->field = ...` structure.
    clippy::field_reassign_with_default,
    // The C `if (x < A || x > B)` range checks are kept verbatim.
    clippy::manual_range_contains,
    // The C `ret = f(...); if (ret < 0) { av_log(...); return ret; }`
    // error paths are kept verbatim (the av_log comment sits in the block).
    clippy::question_mark,
    // The C `int ExpectedTemporalId;` / `int PocOffset;` late initializations
    // are kept verbatim.
    clippy::late_init,
    // The C nested `if (type is PS) { if (parse fails) ... }` is kept verbatim.
    clippy::collapsible_if,
    // Dead `= 0` initializers in the C `int flag = 0; if/else if/else`
    // chains (the else covers the remaining case).
    unused_assignments
)]

use rustmpeg_bitstream::bytestream::GetByteContext;
use rustmpeg_bitstream::golomb::{
    get_se_golomb_long, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_EVC;
use rustmpeg_codec_core::parser::{
    av_parser_init, AVCodecParser, AVCodecParserContext, ParserImpl, ParserRegistry,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{av_log2, av_reduce, AVRational, AVERROR_INVALIDDATA, AVPacket};

/// `AV_PICTURE_STRUCTURE_FRAME` (`libavutil/avutil.h`).
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;

// AVPixelFormat values not re-exported by `rustmpeg_util::pixfmt` (the
// numbers are the stable FFmpeg enum values; the C `AV_PIX_FMT_*` native
// aliases are little-endian on this platform, like `apv_parser.rs`).
const AV_PIX_FMT_GRAY9: i32 = 173; // AV_PIX_FMT_GRAY9LE
const AV_PIX_FMT_GRAY10: i32 = 168; // AV_PIX_FMT_GRAY10LE
const AV_PIX_FMT_GRAY12: i32 = 166; // AV_PIX_FMT_GRAY12LE
const AV_PIX_FMT_GRAY14: i32 = 181; // AV_PIX_FMT_GRAY14LE
const AV_PIX_FMT_YUV420P9: i32 = 60; // AV_PIX_FMT_YUV420P9LE
const AV_PIX_FMT_YUV420P12: i32 = 123; // AV_PIX_FMT_YUV420P12LE
const AV_PIX_FMT_YUV420P14: i32 = 125; // AV_PIX_FMT_YUV420P14LE
const AV_PIX_FMT_YUV420P16: i32 = 45; // AV_PIX_FMT_YUV420P16LE
const AV_PIX_FMT_YUV422P9: i32 = 70; // AV_PIX_FMT_YUV422P9LE
const AV_PIX_FMT_YUV422P12: i32 = 127; // AV_PIX_FMT_YUV422P12LE
const AV_PIX_FMT_YUV422P14: i32 = 129; // AV_PIX_FMT_YUV422P14LE
const AV_PIX_FMT_YUV422P16: i32 = 47; // AV_PIX_FMT_YUV422P16LE
const AV_PIX_FMT_YUV444P9: i32 = 66; // AV_PIX_FMT_YUV444P9LE
const AV_PIX_FMT_YUV444P12: i32 = 131; // AV_PIX_FMT_YUV444P12LE
const AV_PIX_FMT_YUV444P14: i32 = 133; // AV_PIX_FMT_YUV444P14LE
const AV_PIX_FMT_YUV444P16: i32 = 49; // AV_PIX_FMT_YUV444P16LE

// ===========================================================================
// evc.h
// ===========================================================================

/// `EVC_NALU_LENGTH_PREFIX_SIZE` (4 bytes).
pub const EVC_NALU_LENGTH_PREFIX_SIZE: i32 = 4;
/// `EVC_NALU_HEADER_SIZE` (2 bytes).
pub const EVC_NALU_HEADER_SIZE: i32 = 2;

// enum EVCNALUnitType (@see ISO_IEC_23094-1_2020, 7.4.2.2 Table 4).
/// `EVC_NOIDR_NUT` — coded slice of a non-IDR picture.
pub const EVC_NOIDR_NUT: i32 = 0;
/// `EVC_IDR_NUT` — coded slice of an IDR picture.
pub const EVC_IDR_NUT: i32 = 1;
/// `EVC_SPS_NUT` — sequence parameter set.
pub const EVC_SPS_NUT: i32 = 24;
/// `EVC_PPS_NUT` — picture parameter set.
pub const EVC_PPS_NUT: i32 = 25;
/// `EVC_APS_NUT` — adaptation parameter set.
pub const EVC_APS_NUT: i32 = 26;
/// `EVC_FD_NUT` — filler data.
pub const EVC_FD_NUT: i32 = 27;
/// `EVC_SEI_NUT` — supplemental enhancement information.
pub const EVC_SEI_NUT: i32 = 28;
/// `EVC_UNSPEC_NUT62` — the last unspecified NAL unit type.
pub const EVC_UNSPEC_NUT62: i32 = 62;

// enum EVCSliceType (@see ISO_IEC_23094-1_2020 7.4.5).
/// `EVC_SLICE_TYPE_B`.
pub const EVC_SLICE_TYPE_B: i32 = 0;
/// `EVC_SLICE_TYPE_P`.
pub const EVC_SLICE_TYPE_P: i32 = 1;
/// `EVC_SLICE_TYPE_I`.
pub const EVC_SLICE_TYPE_I: i32 = 2;

// enum { ... } (evc.h)
/// `EVC_MAX_SPS_COUNT` (7.4.3.1: sps_seq_parameter_set_id in [0, 15]).
pub const EVC_MAX_SPS_COUNT: usize = 16;
/// `EVC_MAX_PPS_COUNT` (7.4.3.2: pps_pic_parameter_set_id in [0, 63]).
pub const EVC_MAX_PPS_COUNT: usize = 64;
/// `EVC_MAX_APS_COUNT` (7.4.3.3: adaptational_parameter_set_id in [0, 31]).
pub const EVC_MAX_APS_COUNT: usize = 32;
/// `EVC_MAX_SH_COUNT` (7.4.5: slice_pic_parameter_set_id in [0, 63]).
pub const EVC_MAX_SH_COUNT: usize = 64;
/// `EVC_MAX_CPB_CNT` (E.3.2: cpb_cnt_minus1 in [0, 31]).
pub const EVC_MAX_CPB_CNT: usize = 32;
/// `EVC_MAX_LUMA_PS` (A.4.1).
pub const EVC_MAX_LUMA_PS: u32 = 35_651_584;
/// `EVC_MAX_NUM_REF_PICS`.
pub const EVC_MAX_NUM_REF_PICS: usize = 21;
/// `EVC_MAX_NUM_RPLS`.
pub const EVC_MAX_NUM_RPLS: usize = 64;
/// `EVC_MAX_WIDTH` (A.4.1).
pub const EVC_MAX_WIDTH: u32 = 16_888;
/// `EVC_MAX_HEIGHT` (A.4.1).
pub const EVC_MAX_HEIGHT: u32 = 16_888;
/// `EVC_MAX_TILE_ROWS` (A.4.1).
pub const EVC_MAX_TILE_ROWS: usize = 22;
/// `EVC_MAX_TILE_COLUMNS` (A.4.1).
pub const EVC_MAX_TILE_COLUMNS: usize = 20;
/// `EVC_MAX_SLICE_SEGMENTS` (A.4.1).
pub const EVC_MAX_SLICE_SEGMENTS: usize = 600;

/// `EVC_MAX_QP_TABLE_SIZE` (`evc_ps.h`).
pub const EVC_MAX_QP_TABLE_SIZE: usize = 58;
/// `NUM_CPB` (`evc_ps.h`).
pub const NUM_CPB: usize = 32;
/// `NUM_CHROMA_FORMATS` (`evc_parser.c`, @see ISO_IEC_23094-1 6.2 table 2).
pub const NUM_CHROMA_FORMATS: usize = 4;

/// `pix_fmts_8bit` (`evc_parser.c`).
pub const PIX_FMTS_8BIT: [i32; NUM_CHROMA_FORMATS] = [
    AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV444P,
];
/// `pix_fmts_9bit` (`evc_parser.c`).
pub const PIX_FMTS_9BIT: [i32; NUM_CHROMA_FORMATS] = [
    AV_PIX_FMT_GRAY9,
    AV_PIX_FMT_YUV420P9,
    AV_PIX_FMT_YUV422P9,
    AV_PIX_FMT_YUV444P9,
];
/// `pix_fmts_10bit` (`evc_parser.c`).
pub const PIX_FMTS_10BIT: [i32; NUM_CHROMA_FORMATS] = [
    AV_PIX_FMT_GRAY10,
    AV_PIX_FMT_YUV420P10LE,
    AV_PIX_FMT_YUV422P10LE,
    AV_PIX_FMT_YUV444P10LE,
];
/// `pix_fmts_12bit` (`evc_parser.c`).
pub const PIX_FMTS_12BIT: [i32; NUM_CHROMA_FORMATS] = [
    AV_PIX_FMT_GRAY12,
    AV_PIX_FMT_YUV420P12,
    AV_PIX_FMT_YUV422P12,
    AV_PIX_FMT_YUV444P12,
];
/// `pix_fmts_14bit` (`evc_parser.c`).
pub const PIX_FMTS_14BIT: [i32; NUM_CHROMA_FORMATS] = [
    AV_PIX_FMT_GRAY14,
    AV_PIX_FMT_YUV420P14,
    AV_PIX_FMT_YUV422P14,
    AV_PIX_FMT_YUV444P14,
];
/// `pix_fmts_16bit` (`evc_parser.c`).
pub const PIX_FMTS_16BIT: [i32; NUM_CHROMA_FORMATS] = [
    AV_PIX_FMT_GRAY16LE,
    AV_PIX_FMT_YUV420P16,
    AV_PIX_FMT_YUV422P16,
    AV_PIX_FMT_YUV444P16,
];

/// `evc_read_nal_unit_length` (`evc_parse.h`, inline).
///
/// Big-endian 32-bit NAL unit length. Returns 0 (and logs) when
/// `bits_size < EVC_NALU_LENGTH_PREFIX_SIZE`. Bytes past the slice end read
/// as 0 instead of out of bounds (C relies on the caller's contract).
#[must_use]
pub fn evc_read_nal_unit_length(bits: &[u8], bits_size: i32) -> u32 {
    if bits_size < EVC_NALU_LENGTH_PREFIX_SIZE {
        // av_log(logctx, AV_LOG_ERROR, "Can't read NAL unit length\n");
        return 0;
    }

    u32::from_be_bytes([
        bits.first().copied().unwrap_or(0),
        bits.get(1).copied().unwrap_or(0),
        bits.get(2).copied().unwrap_or(0),
        bits.get(3).copied().unwrap_or(0),
    ])
}

// ===========================================================================
// evc_ps.h
// ===========================================================================

/// `RefPicListStruct` (`evc_ps.h`).
#[derive(Clone, Debug, Default)]
pub struct EvcRefPicListStruct {
    pub ref_pic_num: u32,
    pub ref_pics: [u32; EVC_MAX_NUM_REF_PICS],
}

/// `ChromaQpTable` (`evc_ps.h`).
#[derive(Clone, Debug)]
pub struct EvcChromaQpTable {
    pub chroma_qp_table_present_flag: u8,
    pub same_qp_table_for_chroma: u8,
    pub global_offset_flag: u8,
    pub num_points_in_qp_table_minus1: [u8; 2],
    pub delta_qp_in_val_minus1: [[u8; EVC_MAX_QP_TABLE_SIZE]; 2],
    pub delta_qp_out_val: [[i32; EVC_MAX_QP_TABLE_SIZE]; 2],
}

impl Default for EvcChromaQpTable {
    fn default() -> Self {
        Self {
            chroma_qp_table_present_flag: 0,
            same_qp_table_for_chroma: 0,
            global_offset_flag: 0,
            num_points_in_qp_table_minus1: [0; 2],
            delta_qp_in_val_minus1: [[0; EVC_MAX_QP_TABLE_SIZE]; 2],
            delta_qp_out_val: [[0; EVC_MAX_QP_TABLE_SIZE]; 2],
        }
    }
}

/// `HRDParameters` (`evc_ps.h`).
#[derive(Clone, Debug)]
pub struct EvcHrdParameters {
    pub cpb_cnt_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub bit_rate_value_minus1: [u32; NUM_CPB],
    pub cpb_size_value_minus1: [u32; NUM_CPB],
    pub cbr_flag: [u8; NUM_CPB],
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub time_offset_length: u8,
}

impl Default for EvcHrdParameters {
    fn default() -> Self {
        Self {
            cpb_cnt_minus1: 0,
            bit_rate_scale: 0,
            cpb_size_scale: 0,
            bit_rate_value_minus1: [0; NUM_CPB],
            cpb_size_value_minus1: [0; NUM_CPB],
            cbr_flag: [0; NUM_CPB],
            initial_cpb_removal_delay_length_minus1: 0,
            cpb_removal_delay_length_minus1: 0,
            dpb_output_delay_length_minus1: 0,
            time_offset_length: 0,
        }
    }
}

/// `VUIParameters` (`evc_ps.h`).
#[derive(Clone, Debug, Default)]
pub struct EvcVuiParameters {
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
    pub timing_info_present_flag: u8,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_pic_rate_flag: u8,
    pub nal_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters_present_flag: u8,
    pub low_delay_hrd_flag: u8,
    pub pic_struct_present_flag: u8,
    pub bitstream_restriction_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_mb_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
    pub num_reorder_pics: u32,
    pub max_dec_pic_buffering: u32,
    pub hrd_parameters: EvcHrdParameters,
}

/// `EVCParserSPS` (`evc_ps.h`).
#[derive(Clone, Debug)]
pub struct EvcParserSps {
    pub sps_seq_parameter_set_id: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u8,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,

    pub sps_btt_flag: u8,
    pub log2_ctu_size_minus2: u32,
    pub log2_min_cb_size_minus2: u32,
    pub log2_diff_ctu_max_14_cb_size: u32,
    pub log2_diff_ctu_max_tt_cb_size: u32,
    pub log2_diff_min_cb_min_tt_cb_size_minus2: u32,

    pub sps_suco_flag: u8,
    pub log2_diff_ctu_size_max_suco_cb_size: u32,
    pub log2_diff_max_suco_min_suco_cb_size: u32,

    pub sps_admvp_flag: u8,
    pub sps_affine_flag: u8,
    pub sps_amvr_flag: u8,
    pub sps_dmvr_flag: u8,
    pub sps_mmvd_flag: u8,
    pub sps_hmvp_flag: u8,

    pub sps_eipd_flag: u8,
    pub sps_ibc_flag: u8,
    pub log2_max_ibc_cand_size_minus2: u32,

    pub sps_cm_init_flag: u8,
    pub sps_adcc_flag: u8,

    pub sps_iqt_flag: u8,
    pub sps_ats_flag: u8,

    pub sps_addb_flag: u8,
    pub sps_alf_flag: u8,
    pub sps_htdf_flag: u8,
    pub sps_rpl_flag: u8,
    pub sps_pocs_flag: u8,
    pub sps_dquant_flag: u8,
    pub sps_dra_flag: u8,

    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub log2_sub_gop_length: u32,
    pub log2_ref_pic_gap_length: u32,

    pub max_num_tid0_ref_pics: u8,

    pub sps_max_dec_pic_buffering_minus1: u32,
    pub long_term_ref_pic_flag: u8,
    pub rpl1_same_as_rpl0_flag: u8,
    pub num_ref_pic_list_in_sps: [u8; 2],
    pub rpls: [[EvcRefPicListStruct; EVC_MAX_NUM_RPLS]; 2],

    pub picture_cropping_flag: u8,
    pub picture_crop_left_offset: u32,
    pub picture_crop_right_offset: u32,
    pub picture_crop_top_offset: u32,
    pub picture_crop_bottom_offset: u32,

    pub chroma_qp_table_struct: EvcChromaQpTable,

    pub vui_parameters_present_flag: u8,
    pub vui_parameters: EvcVuiParameters,
}

impl Default for EvcParserSps {
    fn default() -> Self {
        Self {
            sps_seq_parameter_set_id: 0,
            profile_idc: 0,
            level_idc: 0,
            chroma_format_idc: 0,
            pic_width_in_luma_samples: 0,
            pic_height_in_luma_samples: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            sps_btt_flag: 0,
            log2_ctu_size_minus2: 0,
            log2_min_cb_size_minus2: 0,
            log2_diff_ctu_max_14_cb_size: 0,
            log2_diff_ctu_max_tt_cb_size: 0,
            log2_diff_min_cb_min_tt_cb_size_minus2: 0,
            sps_suco_flag: 0,
            log2_diff_ctu_size_max_suco_cb_size: 0,
            log2_diff_max_suco_min_suco_cb_size: 0,
            sps_admvp_flag: 0,
            sps_affine_flag: 0,
            sps_amvr_flag: 0,
            sps_dmvr_flag: 0,
            sps_mmvd_flag: 0,
            sps_hmvp_flag: 0,
            sps_eipd_flag: 0,
            sps_ibc_flag: 0,
            log2_max_ibc_cand_size_minus2: 0,
            sps_cm_init_flag: 0,
            sps_adcc_flag: 0,
            sps_iqt_flag: 0,
            sps_ats_flag: 0,
            sps_addb_flag: 0,
            sps_alf_flag: 0,
            sps_htdf_flag: 0,
            sps_rpl_flag: 0,
            sps_pocs_flag: 0,
            sps_dquant_flag: 0,
            sps_dra_flag: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            log2_sub_gop_length: 0,
            log2_ref_pic_gap_length: 0,
            max_num_tid0_ref_pics: 0,
            sps_max_dec_pic_buffering_minus1: 0,
            long_term_ref_pic_flag: 0,
            rpl1_same_as_rpl0_flag: 0,
            num_ref_pic_list_in_sps: [0; 2],
            rpls: std::array::from_fn(|_| std::array::from_fn(|_| EvcRefPicListStruct::default())),
            picture_cropping_flag: 0,
            picture_crop_left_offset: 0,
            picture_crop_right_offset: 0,
            picture_crop_top_offset: 0,
            picture_crop_bottom_offset: 0,
            chroma_qp_table_struct: EvcChromaQpTable::default(),
            vui_parameters_present_flag: 0,
            vui_parameters: EvcVuiParameters::default(),
        }
    }
}

/// `EVCParserPPS` (`evc_ps.h`).
#[derive(Clone, Debug, Default)]
pub struct EvcParserPps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub num_ref_idx_default_active_minus1: [u8; 2],
    pub additional_lt_poc_lsb_len: u8,
    pub rpl1_idx_present_flag: u8,
    pub single_tile_in_pic_flag: u8,
    pub num_tile_columns_minus1: u32,
    pub num_tile_rows_minus1: u32,
    pub uniform_tile_spacing_flag: u8,
    pub tile_column_width_minus1: [u32; EVC_MAX_TILE_COLUMNS],
    pub tile_row_height_minus1: [u32; EVC_MAX_TILE_ROWS],
    pub loop_filter_across_tiles_enabled_flag: u8,
    pub tile_offset_len_minus1: u32,
    pub tile_id_len_minus1: u8,
    pub explicit_tile_id_flag: u8,
    pub tile_id_val: [[u32; EVC_MAX_TILE_COLUMNS]; EVC_MAX_TILE_ROWS],
    pub pic_dra_enabled_flag: u8,
    pub pic_dra_aps_id: u8,
    pub arbitrary_slice_present_flag: u8,
    pub constrained_intra_pred_flag: u8,
    pub cu_qp_delta_enabled_flag: u8,
    pub log2_cu_qp_delta_area_minus6: u32,
}

/// `EVCParamSets` (`evc_ps.h`): the SPS/PPS arrays. C keeps owning pointers
/// (NULL = absent); the Rust port keeps `Option`s.
#[derive(Clone, Debug)]
pub struct EvcParamSets {
    pub sps: Vec<Option<EvcParserSps>>,
    pub pps: Vec<Option<EvcParserPps>>,
}

impl Default for EvcParamSets {
    fn default() -> Self {
        Self {
            sps: vec![None; EVC_MAX_SPS_COUNT],
            pps: vec![None; EVC_MAX_PPS_COUNT],
        }
    }
}

impl EvcParamSets {
    /// `ff_evc_ps_free`.
    pub fn free(&mut self) {
        self.sps.fill(None);
        self.pps.fill(None);
    }

    /// `ps->sps[id]` (NULL-safe).
    #[must_use]
    pub fn sps(&self, id: usize) -> Option<&EvcParserSps> {
        self.sps.get(id).and_then(Option::as_ref)
    }

    /// `ps->pps[id]` (NULL-safe).
    #[must_use]
    pub fn pps(&self, id: usize) -> Option<&EvcParserPps> {
        self.pps.get(id).and_then(Option::as_ref)
    }
}

// ===========================================================================
// evc_ps.c
// ===========================================================================

/// `get_ue_golomb` as the C `unsigned` assignment: the negative error code
/// becomes a huge unsigned value which the callers' range checks reject.
fn ue_as_u32(gb: &mut GetBitContext) -> u32 {
    match get_ue_golomb(gb) {
        Ok(v) => v as u32,
        Err(e) => e as u32,
    }
}

/// `ref_pic_list_struct` (7.3.7).
fn ref_pic_list_struct(
    max_dec_pic_buffering_minus1: u32,
    gb: &mut GetBitContext,
    rpl: &mut EvcRefPicListStruct,
) -> Result<(), i32> {
    let mut strp_entry_sign_flag: u32 = 0;
    rpl.ref_pic_num = get_ue_golomb_long(gb);

    if rpl.ref_pic_num > max_dec_pic_buffering_minus1 {
        return Err(AVERROR_INVALIDDATA);
    }

    if rpl.ref_pic_num > 0 {
        let delta_poc_st = get_ue_golomb_long(gb);

        rpl.ref_pics[0] = delta_poc_st;
        if rpl.ref_pics[0] != 0 {
            strp_entry_sign_flag = gb.get_bits(1);

            // rpl->ref_pics[0] *= 1 - (strp_entry_sign_flag << 1);
            rpl.ref_pics[0] = rpl
                .ref_pics[0]
                .wrapping_mul(1u32.wrapping_sub(strp_entry_sign_flag << 1));
        }
    }

    for i in 1..rpl.ref_pic_num as usize {
        let delta_poc_st = get_ue_golomb_long(gb);
        if delta_poc_st != 0 {
            strp_entry_sign_flag = gb.get_bits(1);
        }
        rpl.ref_pics[i] = rpl.ref_pics[i - 1]
            .wrapping_add(delta_poc_st.wrapping_mul(1u32.wrapping_sub(strp_entry_sign_flag << 1)));
    }

    Ok(())
}

/// `hrd_parameters` (E.2.2).
fn hrd_parameters(gb: &mut GetBitContext, hrd: &mut EvcHrdParameters) -> Result<(), i32> {
    hrd.cpb_cnt_minus1 = get_ue_golomb_31(gb) as u8;
    if hrd.cpb_cnt_minus1 as usize >= NUM_CPB {
        return Err(AVERROR_INVALIDDATA);
    }

    hrd.bit_rate_scale = gb.get_bits(4) as u8;
    hrd.cpb_size_scale = gb.get_bits(4) as u8;
    for sched_sel_idx in 0..=hrd.cpb_cnt_minus1 as usize {
        hrd.bit_rate_value_minus1[sched_sel_idx] = get_ue_golomb_long(gb);
        hrd.cpb_size_value_minus1[sched_sel_idx] = get_ue_golomb_long(gb);
        hrd.cbr_flag[sched_sel_idx] = gb.get_bits(1) as u8;
    }
    hrd.initial_cpb_removal_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.cpb_removal_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.dpb_output_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.time_offset_length = gb.get_bits(5) as u8;

    Ok(())
}

/// `vui_parameters` (E.2.1).
fn vui_parameters(gb: &mut GetBitContext, vui: &mut EvcVuiParameters) -> Result<(), i32> {
    const EXTENDED_SAR: u8 = 255;

    vui.aspect_ratio_info_present_flag = gb.get_bits(1) as u8;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as u8;
        if vui.aspect_ratio_idc == EXTENDED_SAR {
            vui.sar_width = gb.get_bits(16) as u16;
            vui.sar_height = gb.get_bits(16) as u16;
        }
    }
    vui.overscan_info_present_flag = gb.get_bits(1) as u8;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = gb.get_bits(1) as u8;
    }
    vui.video_signal_type_present_flag = gb.get_bits(1) as u8;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = gb.get_bits(3) as u8;
        vui.video_full_range_flag = gb.get_bits(1) as u8;
        vui.colour_description_present_flag = gb.get_bits(1) as u8;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = gb.get_bits(8) as u8;
            vui.transfer_characteristics = gb.get_bits(8) as u8;
            vui.matrix_coefficients = gb.get_bits(8) as u8;
        }
    }
    vui.chroma_loc_info_present_flag = gb.get_bits(1) as u8;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = get_ue_golomb_31(gb) as u8;
        vui.chroma_sample_loc_type_bottom_field = get_ue_golomb_31(gb) as u8;
    }
    vui.neutral_chroma_indication_flag = gb.get_bits(1) as u8;

    vui.field_seq_flag = gb.get_bits(1) as u8;

    vui.timing_info_present_flag = gb.get_bits(1) as u8;
    if vui.timing_info_present_flag != 0 {
        vui.num_units_in_tick = gb.get_bits_long(32);
        vui.time_scale = gb.get_bits_long(32);
        vui.fixed_pic_rate_flag = gb.get_bits(1) as u8;
    }
    vui.nal_hrd_parameters_present_flag = gb.get_bits(1) as u8;
    if vui.nal_hrd_parameters_present_flag != 0 {
        hrd_parameters(gb, &mut vui.hrd_parameters)?;
    }

    vui.vcl_hrd_parameters_present_flag = gb.get_bits(1) as u8;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        hrd_parameters(gb, &mut vui.hrd_parameters)?;
    }
    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        vui.low_delay_hrd_flag = gb.get_bits(1) as u8;
    }
    vui.pic_struct_present_flag = gb.get_bits(1) as u8;
    vui.bitstream_restriction_flag = gb.get_bits(1) as u8;
    if vui.bitstream_restriction_flag != 0 {
        vui.motion_vectors_over_pic_boundaries_flag = gb.get_bits(1) as u8;
        vui.max_bytes_per_pic_denom = get_ue_golomb_31(gb) as u8;
        vui.max_bits_per_mb_denom = get_ue_golomb_31(gb) as u8;
        vui.log2_max_mv_length_horizontal = get_ue_golomb_31(gb) as u8;
        vui.log2_max_mv_length_vertical = get_ue_golomb_31(gb) as u8;
        vui.num_reorder_pics = get_ue_golomb_long(gb);
        vui.max_dec_pic_buffering = get_ue_golomb_long(gb);
    }

    Ok(())
}

/// `ff_evc_parse_sps` (7.3.2.1).
pub fn ff_evc_parse_sps(gb: &mut GetBitContext, ps: &mut EvcParamSets) -> Result<(), i32> {
    let sps_seq_parameter_set_id = ue_as_u32(gb);
    if sps_seq_parameter_set_id as usize >= EVC_MAX_SPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut sps = EvcParserSps::default();
    sps.sps_seq_parameter_set_id = sps_seq_parameter_set_id as u8;

    // the Baseline profile is indicated by profile_idc equal to 0
    // the Main profile is indicated by profile_idc equal to 1
    sps.profile_idc = gb.get_bits(8) as u8;

    sps.level_idc = gb.get_bits(8) as u8;

    gb.skip_bits_long(32); // toolset_idc_h
    gb.skip_bits_long(32); // toolset_idc_l

    // 0 - monochrome
    // 1 - 4:2:0
    // 2 - 4:2:2
    // 3 - 4:4:4
    sps.chroma_format_idc = get_ue_golomb_31(gb) as u8;
    if sps.chroma_format_idc > 3 {
        return Err(AVERROR_INVALIDDATA);
    }

    sps.pic_width_in_luma_samples = get_ue_golomb_long(gb);
    sps.pic_height_in_luma_samples = get_ue_golomb_long(gb);

    sps.bit_depth_luma_minus8 = get_ue_golomb_31(gb) as u8;
    sps.bit_depth_chroma_minus8 = get_ue_golomb_31(gb) as u8;

    sps.sps_btt_flag = gb.get_bits1() as u8;
    if sps.sps_btt_flag != 0 {
        sps.log2_ctu_size_minus2 = get_ue_golomb_long(gb);
        sps.log2_min_cb_size_minus2 = get_ue_golomb_long(gb);
        sps.log2_diff_ctu_max_14_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_ctu_max_tt_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_min_cb_min_tt_cb_size_minus2 = get_ue_golomb_long(gb);
    }

    sps.sps_suco_flag = gb.get_bits1() as u8;
    if sps.sps_suco_flag != 0 {
        sps.log2_diff_ctu_size_max_suco_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_max_suco_min_suco_cb_size = get_ue_golomb_long(gb);
    }

    sps.sps_admvp_flag = gb.get_bits1() as u8;
    if sps.sps_admvp_flag != 0 {
        sps.sps_affine_flag = gb.get_bits1() as u8;
        sps.sps_amvr_flag = gb.get_bits1() as u8;
        sps.sps_dmvr_flag = gb.get_bits1() as u8;
        sps.sps_mmvd_flag = gb.get_bits1() as u8;
        sps.sps_hmvp_flag = gb.get_bits1() as u8;
    }

    sps.sps_eipd_flag = gb.get_bits1() as u8;
    if sps.sps_eipd_flag != 0 {
        sps.sps_ibc_flag = gb.get_bits1() as u8;
        if sps.sps_ibc_flag != 0 {
            sps.log2_max_ibc_cand_size_minus2 = ue_as_u32(gb);
        }
    }

    sps.sps_cm_init_flag = gb.get_bits1() as u8;
    if sps.sps_cm_init_flag != 0 {
        sps.sps_adcc_flag = gb.get_bits1() as u8;
    }

    sps.sps_iqt_flag = gb.get_bits1() as u8;
    if sps.sps_iqt_flag != 0 {
        sps.sps_ats_flag = gb.get_bits1() as u8;
    }

    sps.sps_addb_flag = gb.get_bits1() as u8;
    sps.sps_alf_flag = gb.get_bits1() as u8;
    sps.sps_htdf_flag = gb.get_bits1() as u8;
    sps.sps_rpl_flag = gb.get_bits1() as u8;
    sps.sps_pocs_flag = gb.get_bits1() as u8;
    sps.sps_dquant_flag = gb.get_bits1() as u8;
    sps.sps_dra_flag = gb.get_bits1() as u8;

    if sps.sps_pocs_flag != 0 {
        sps.log2_max_pic_order_cnt_lsb_minus4 = ue_as_u32(gb);
        if sps.log2_max_pic_order_cnt_lsb_minus4 > 12 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    if sps.sps_pocs_flag == 0 || sps.sps_rpl_flag == 0 {
        sps.log2_sub_gop_length = ue_as_u32(gb);
        if sps.log2_sub_gop_length > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        if sps.log2_sub_gop_length == 0 {
            sps.log2_ref_pic_gap_length = ue_as_u32(gb);
        }
    }

    if sps.sps_rpl_flag == 0 {
        sps.max_num_tid0_ref_pics = get_ue_golomb_31(gb) as u8;
    } else {
        sps.sps_max_dec_pic_buffering_minus1 = get_ue_golomb_long(gb);
        if sps.sps_max_dec_pic_buffering_minus1 > 16 - 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        sps.long_term_ref_pic_flag = gb.get_bits1() as u8;
        sps.rpl1_same_as_rpl0_flag = gb.get_bits1() as u8;
        sps.num_ref_pic_list_in_sps[0] = ue_as_u32(gb) as u8;

        if sps.num_ref_pic_list_in_sps[0] as usize >= EVC_MAX_NUM_RPLS {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..sps.num_ref_pic_list_in_sps[0] as usize {
            ref_pic_list_struct(
                sps.sps_max_dec_pic_buffering_minus1,
                gb,
                &mut sps.rpls[0][i],
            )?;
        }

        if sps.rpl1_same_as_rpl0_flag == 0 {
            sps.num_ref_pic_list_in_sps[1] = ue_as_u32(gb) as u8;
            if sps.num_ref_pic_list_in_sps[1] as usize >= EVC_MAX_NUM_RPLS {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..sps.num_ref_pic_list_in_sps[1] as usize {
                ref_pic_list_struct(
                    sps.sps_max_dec_pic_buffering_minus1,
                    gb,
                    &mut sps.rpls[1][i],
                )?;
            }
        }
    }

    sps.picture_cropping_flag = gb.get_bits1() as u8;

    if sps.picture_cropping_flag != 0 {
        sps.picture_crop_left_offset = get_ue_golomb_long(gb);
        sps.picture_crop_right_offset = get_ue_golomb_long(gb);
        sps.picture_crop_top_offset = get_ue_golomb_long(gb);
        sps.picture_crop_bottom_offset = get_ue_golomb_long(gb);
    }

    if sps.chroma_format_idc != 0 {
        sps.chroma_qp_table_struct.chroma_qp_table_present_flag = gb.get_bits1() as u8;

        if sps.chroma_qp_table_struct.chroma_qp_table_present_flag != 0 {
            sps.chroma_qp_table_struct.same_qp_table_for_chroma = gb.get_bits1() as u8;
            sps.chroma_qp_table_struct.global_offset_flag = gb.get_bits1() as u8;
            let n = if sps.chroma_qp_table_struct.same_qp_table_for_chroma != 0 {
                1
            } else {
                2
            };
            for i in 0..n {
                sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] = ue_as_u32(gb) as u8;
                if sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] as usize
                    >= EVC_MAX_QP_TABLE_SIZE
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                for j in 0..=sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] as usize {
                    sps.chroma_qp_table_struct.delta_qp_in_val_minus1[i][j] = gb.get_bits(6) as u8;
                    sps.chroma_qp_table_struct.delta_qp_out_val[i][j] = get_se_golomb_long(gb);
                }
            }
        }
    }

    sps.vui_parameters_present_flag = gb.get_bits1() as u8;
    if sps.vui_parameters_present_flag != 0 {
        vui_parameters(gb, &mut sps.vui_parameters)?;
    }

    // @note
    // If necessary, add the missing fields to the EVCParserSPS structure
    // and then extend parser implementation

    let sps_id = sps.sps_seq_parameter_set_id as usize;
    ps.sps[sps_id] = Some(sps);

    Ok(())
}

/// `ff_evc_parse_pps` (7.3.2.2).
pub fn ff_evc_parse_pps(gb: &mut GetBitContext, ps: &mut EvcParamSets) -> Result<(), i32> {
    let pps_pic_parameter_set_id = ue_as_u32(gb);
    if pps_pic_parameter_set_id as usize >= EVC_MAX_PPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut pps = EvcParserPps::default();
    pps.pps_pic_parameter_set_id = pps_pic_parameter_set_id as u8;

    pps.pps_seq_parameter_set_id = ue_as_u32(gb) as u8;
    if pps.pps_seq_parameter_set_id as usize >= EVC_MAX_SPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    pps.num_ref_idx_default_active_minus1[0] = ue_as_u32(gb) as u8;
    pps.num_ref_idx_default_active_minus1[1] = ue_as_u32(gb) as u8;
    pps.additional_lt_poc_lsb_len = ue_as_u32(gb) as u8;
    pps.rpl1_idx_present_flag = gb.get_bits1() as u8;
    pps.single_tile_in_pic_flag = gb.get_bits1() as u8;

    if pps.single_tile_in_pic_flag == 0 {
        pps.num_tile_columns_minus1 = ue_as_u32(gb);
        pps.num_tile_rows_minus1 = ue_as_u32(gb);
        if pps.num_tile_columns_minus1 as usize >= EVC_MAX_TILE_COLUMNS
            || pps.num_tile_rows_minus1 as usize >= EVC_MAX_TILE_ROWS
        {
            return Err(AVERROR_INVALIDDATA);
        }
        pps.uniform_tile_spacing_flag = gb.get_bits1() as u8;

        if pps.uniform_tile_spacing_flag == 0 {
            for i in 0..pps.num_tile_columns_minus1 as usize {
                pps.tile_column_width_minus1[i] = ue_as_u32(gb);
            }
            for i in 0..pps.num_tile_rows_minus1 as usize {
                pps.tile_row_height_minus1[i] = ue_as_u32(gb);
            }
        }
        pps.loop_filter_across_tiles_enabled_flag = gb.get_bits1() as u8;
        pps.tile_offset_len_minus1 = ue_as_u32(gb);
    }

    pps.tile_id_len_minus1 = ue_as_u32(gb) as u8;
    if pps.tile_id_len_minus1 > 15 {
        return Err(AVERROR_INVALIDDATA);
    }
    pps.explicit_tile_id_flag = gb.get_bits1() as u8;

    if pps.explicit_tile_id_flag != 0 {
        for i in 0..=pps.num_tile_rows_minus1 as usize {
            for j in 0..=pps.num_tile_columns_minus1 as usize {
                pps.tile_id_val[i][j] = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1);
            }
        }
    }

    pps.pic_dra_enabled_flag = 0;
    pps.pic_dra_enabled_flag = gb.get_bits1() as u8;

    if pps.pic_dra_enabled_flag != 0 {
        pps.pic_dra_aps_id = gb.get_bits(5) as u8;
    }

    pps.arbitrary_slice_present_flag = gb.get_bits1() as u8;
    pps.constrained_intra_pred_flag = gb.get_bits1() as u8;
    pps.cu_qp_delta_enabled_flag = gb.get_bits1() as u8;

    if pps.cu_qp_delta_enabled_flag != 0 {
        pps.log2_cu_qp_delta_area_minus6 = ue_as_u32(gb);
    }

    let pps_id = pps.pps_pic_parameter_set_id as usize;
    ps.pps[pps_id] = Some(pps);

    Ok(())
}

// ===========================================================================
// evc_parse.h / evc_parse.c
// ===========================================================================

/// `EVCParserSliceHeader` (`evc_parse.h`): the slice header fields the
/// parser needs. The C struct does not reflect the entire slice header RBSP
/// layout; fields it does not keep are parsed and discarded.
#[derive(Clone, Copy, Debug)]
pub struct EvcParserSliceHeader {
    pub slice_pic_parameter_set_id: u8,
    pub single_tile_in_slice_flag: u8,
    pub first_tile_id: u8,
    pub arbitrary_slice_flag: u8,
    pub last_tile_id: u8,
    pub num_remaining_tiles_in_slice_minus1: u32,
    pub delta_tile_id_minus1: [u16; EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS],
    pub slice_type: u8,
    pub no_output_of_prior_pics_flag: u8,
    pub mmvd_group_enable_flag: u8,
    pub slice_alf_enabled_flag: u8,
    pub slice_alf_luma_aps_id: u8,
    pub slice_alf_map_flag: u8,
    pub slice_alf_chroma_idc: u8,
    pub slice_alf_chroma_aps_id: u8,
    pub slice_alf_chroma_map_flag: u8,
    pub slice_alf_chroma2_aps_id: u8,
    pub slice_alf_chroma2_map_flag: u8,
    pub slice_pic_order_cnt_lsb: u16,
}

impl Default for EvcParserSliceHeader {
    fn default() -> Self {
        Self {
            slice_pic_parameter_set_id: 0,
            single_tile_in_slice_flag: 0,
            first_tile_id: 0,
            arbitrary_slice_flag: 0,
            last_tile_id: 0,
            num_remaining_tiles_in_slice_minus1: 0,
            delta_tile_id_minus1: [0; EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS],
            slice_type: 0,
            no_output_of_prior_pics_flag: 0,
            mmvd_group_enable_flag: 0,
            slice_alf_enabled_flag: 0,
            slice_alf_luma_aps_id: 0,
            slice_alf_map_flag: 0,
            slice_alf_chroma_idc: 0,
            slice_alf_chroma_aps_id: 0,
            slice_alf_chroma_map_flag: 0,
            slice_alf_chroma2_aps_id: 0,
            slice_alf_chroma2_map_flag: 0,
            slice_pic_order_cnt_lsb: 0,
        }
    }
}

/// `EVCParserPoc` (`evc_parse.h`): picture order count of the current
/// picture plus the derivation state.
#[derive(Clone, Copy, Debug, Default)]
pub struct EvcParserPoc {
    pub pic_order_cnt_val: i32,
    pub prev_pic_order_cnt_val: i32,
    pub doc_offset: i32,
}

/// `ff_evc_parse_slice_header` (7.3.2.6).
pub fn ff_evc_parse_slice_header(
    gb: &mut GetBitContext,
    sh: &mut EvcParserSliceHeader,
    ps: &EvcParamSets,
    nalu_type: i32,
) -> Result<(), i32> {
    let slice_pic_parameter_set_id = get_ue_golomb_31(gb) as u32;

    if slice_pic_parameter_set_id as usize >= EVC_MAX_PPS_COUNT {
        return Err(AVERROR_INVALIDDATA);
    }

    let Some(pps) = ps.pps(slice_pic_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };

    let Some(sps) = ps.sps(pps.pps_seq_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };

    *sh = EvcParserSliceHeader::default();
    sh.slice_pic_parameter_set_id = slice_pic_parameter_set_id as u8;

    if pps.single_tile_in_pic_flag == 0 {
        sh.single_tile_in_slice_flag = gb.get_bits1() as u8;
        sh.first_tile_id = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1) as u8;
    } else {
        sh.single_tile_in_slice_flag = 1;
    }

    if sh.single_tile_in_slice_flag == 0 {
        if pps.arbitrary_slice_present_flag != 0 {
            sh.arbitrary_slice_flag = gb.get_bits1() as u8;
        }

        if sh.arbitrary_slice_flag == 0 {
            sh.last_tile_id = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1) as u8;
        } else {
            let num_remaining_tiles_in_slice_minus1 = get_ue_golomb_long(gb);
            if num_remaining_tiles_in_slice_minus1
                > (EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS) as u32 - 2
            {
                return Err(AVERROR_INVALIDDATA);
            }

            let num_tiles_in_slice = num_remaining_tiles_in_slice_minus1 + 2;
            sh.num_remaining_tiles_in_slice_minus1 = num_remaining_tiles_in_slice_minus1;
            for i in 0..num_tiles_in_slice as usize - 1 {
                sh.delta_tile_id_minus1[i] = get_ue_golomb_long(gb) as u16;
            }
        }
    }

    sh.slice_type = get_ue_golomb_31(gb) as u8;

    if nalu_type == EVC_IDR_NUT {
        sh.no_output_of_prior_pics_flag = gb.get_bits1() as u8;
    }

    if sps.sps_mmvd_flag != 0
        && (sh.slice_type == EVC_SLICE_TYPE_B as u8 || sh.slice_type == EVC_SLICE_TYPE_P as u8)
    {
        sh.mmvd_group_enable_flag = gb.get_bits1() as u8;
    } else {
        sh.mmvd_group_enable_flag = 0;
    }

    if sps.sps_alf_flag != 0 {
        let chroma_array_type = sps.chroma_format_idc;

        sh.slice_alf_enabled_flag = gb.get_bits1() as u8;

        if sh.slice_alf_enabled_flag != 0 {
            sh.slice_alf_luma_aps_id = gb.get_bits(5) as u8;
            sh.slice_alf_map_flag = gb.get_bits1() as u8;
            sh.slice_alf_chroma_idc = gb.get_bits(2) as u8;

            if (chroma_array_type == 1 || chroma_array_type == 2) && sh.slice_alf_chroma_idc > 0 {
                sh.slice_alf_chroma_aps_id = gb.get_bits(5) as u8;
            }
        }
        if chroma_array_type == 3 {
            let mut slice_chroma_alf_enabled_flag = 0;
            let mut slice_chroma2_alf_enabled_flag = 0;

            if sh.slice_alf_chroma_idc == 1 {
                // @see ISO_IEC_23094-1 (7.4.5)
                slice_chroma_alf_enabled_flag = 1;
                slice_chroma2_alf_enabled_flag = 0;
            } else if sh.slice_alf_chroma_idc == 2 {
                slice_chroma_alf_enabled_flag = 0;
                slice_chroma2_alf_enabled_flag = 1;
            } else if sh.slice_alf_chroma_idc == 3 {
                slice_chroma_alf_enabled_flag = 1;
                slice_chroma2_alf_enabled_flag = 1;
            } else {
                slice_chroma_alf_enabled_flag = 0;
                slice_chroma2_alf_enabled_flag = 0;
            }

            if sh.slice_alf_enabled_flag == 0 {
                sh.slice_alf_chroma_idc = gb.get_bits(2) as u8;
            }

            if slice_chroma_alf_enabled_flag != 0 {
                sh.slice_alf_chroma_aps_id = gb.get_bits(5) as u8;
                sh.slice_alf_chroma_map_flag = gb.get_bits1() as u8;
            }

            if slice_chroma2_alf_enabled_flag != 0 {
                sh.slice_alf_chroma2_aps_id = gb.get_bits(5) as u8;
                sh.slice_alf_chroma2_map_flag = gb.get_bits1() as u8;
            }
        }
    }

    if nalu_type != EVC_IDR_NUT && sps.sps_pocs_flag != 0 {
        sh.slice_pic_order_cnt_lsb =
            gb.get_bits(sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4) as u16;
    }

    // @note
    // If necessary, add the missing fields to the EVCParserSliceHeader
    // structure and then extend parser implementation

    Ok(())
}

/// `ff_evc_derive_poc` (8.3.1).
pub fn ff_evc_derive_poc(
    ps: &EvcParamSets,
    sh: &EvcParserSliceHeader,
    poc: &mut EvcParserPoc,
    nalu_type: i32,
    tid: u32,
) -> Result<(), i32> {
    let Some(pps) = ps.pps(sh.slice_pic_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };
    let Some(sps) = ps.sps(pps.pps_seq_parameter_set_id as usize) else {
        return Err(AVERROR_INVALIDDATA);
    };

    if sps.sps_pocs_flag != 0 {
        let pic_order_cnt_msb: i32;
        poc.prev_pic_order_cnt_val = poc.pic_order_cnt_val;

        if nalu_type == EVC_IDR_NUT {
            pic_order_cnt_msb = 0;
        } else {
            let max_pic_order_cnt_lsb = 1i32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
            let prev_pic_order_cnt_lsb = poc.pic_order_cnt_val & (max_pic_order_cnt_lsb - 1);
            let prev_pic_order_cnt_msb = poc.pic_order_cnt_val - prev_pic_order_cnt_lsb;

            let lsb = i32::from(sh.slice_pic_order_cnt_lsb);
            if (lsb < prev_pic_order_cnt_lsb)
                && ((prev_pic_order_cnt_lsb - lsb) >= (max_pic_order_cnt_lsb / 2))
            {
                pic_order_cnt_msb = prev_pic_order_cnt_msb + max_pic_order_cnt_lsb;
            } else if (lsb > prev_pic_order_cnt_lsb)
                && ((lsb - prev_pic_order_cnt_lsb) > (max_pic_order_cnt_lsb / 2))
            {
                pic_order_cnt_msb = prev_pic_order_cnt_msb - max_pic_order_cnt_lsb;
            } else {
                pic_order_cnt_msb = prev_pic_order_cnt_msb;
            }
        }
        poc.pic_order_cnt_val =
            pic_order_cnt_msb.wrapping_add(i32::from(sh.slice_pic_order_cnt_lsb));
    } else if nalu_type == EVC_IDR_NUT {
        poc.pic_order_cnt_val = 0;
        poc.doc_offset = -1;
    } else {
        let sub_gop_length = 1i32 << sps.log2_sub_gop_length;

        if tid > (if sub_gop_length > 1 {
            1 + av_log2((sub_gop_length - 1) as u32)
        } else {
            0
        }) as u32
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if tid == 0 {
            poc.pic_order_cnt_val = poc.prev_pic_order_cnt_val.wrapping_add(sub_gop_length);
            poc.doc_offset = 0;
            poc.prev_pic_order_cnt_val = poc.pic_order_cnt_val;
        } else {
            let mut expected_temporal_id;
            let poc_offset;
            let prev_doc_offset = poc.doc_offset;

            poc.doc_offset = (prev_doc_offset + 1) % sub_gop_length;
            if poc.doc_offset == 0 {
                poc.prev_pic_order_cnt_val = poc.prev_pic_order_cnt_val.wrapping_add(sub_gop_length);
                expected_temporal_id = 0;
            } else {
                expected_temporal_id = 1 + av_log2(poc.doc_offset as u32);
            }

            while tid != expected_temporal_id as u32 {
                poc.doc_offset = (poc.doc_offset + 1) % sub_gop_length;
                if poc.doc_offset == 0 {
                    expected_temporal_id = 0;
                } else {
                    expected_temporal_id = 1 + av_log2(poc.doc_offset as u32);
                }
            }
            // C: (int)(SubGopLength * ((2.0 * DocOffset + 1) / (1 << tid) - 2))
            poc_offset = (f64::from(sub_gop_length)
                * ((2.0 * f64::from(poc.doc_offset) + 1.0) / f64::from(1u32 << tid) - 2.0))
                as i32;
            poc.pic_order_cnt_val = poc.prev_pic_order_cnt_val.wrapping_add(poc_offset);
        }
    }

    Ok(())
}

// ===========================================================================
// evc_parser.c
// ===========================================================================

/// `EVCParserContext` (`evc_parser.c`): the parser private state.
#[derive(Debug, Default)]
pub struct EvcParser {
    ps: EvcParamSets,
    poc: EvcParserPoc,
    parsed_extradata: bool,
}

impl EvcParser {
    /// `av_parser_init(AV_CODEC_ID_EVC)` state (C `av_mallocz` of the
    /// private context).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `parse_nal_unit` (`evc_parser.c`). `buf_size` is the C `int`; the
    /// callers guarantee `0 < buf_size <= buf.len()`.
    fn parse_nal_unit(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
        buf_size: i32,
    ) -> Result<(), i32> {
        if buf_size <= 0 {
            // av_log(avctx, AV_LOG_ERROR, "Invalid NAL unit size: (%d)\n", buf_size);
            return Err(AVERROR_INVALIDDATA);
        }

        // init_get_bits8(&gb, buf, buf_size): byte_size > INT_MAX / 8 is
        // rejected (the checked reader would wrap size_in_bits).
        if buf_size > i32::MAX / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        // The callers guarantee buf_size <= buf.len(); clamp defensively so
        // a direct call cannot read out of bounds (C would).
        let buf = &buf[..(buf_size as usize).min(buf.len())];
        let mut gb = GetBitContext::init_get_bits(buf);

        // @see ISO_IEC_23094-1_2020, 7.4.2.2 NAL unit header semantic
        // (Table 4 - NAL unit type codes and NAL unit type classes)
        // @see enum EVCNALUnitType in evc.h
        if gb.get_bits1() != 0 {
            // forbidden_zero_bit
            // av_log(avctx, AV_LOG_ERROR, "Invalid NAL unit header\n");
            return Err(AVERROR_INVALIDDATA);
        }

        let nalu_type = gb.get_bits(6) as i32 - 1;
        if nalu_type < EVC_NOIDR_NUT || nalu_type > EVC_UNSPEC_NUT62 {
            // av_log(avctx, AV_LOG_ERROR, "Invalid NAL unit type: (%d)\n", nalu_type);
            return Err(AVERROR_INVALIDDATA);
        }

        let tid = gb.get_bits(3);
        gb.skip_bits(5); // nuh_reserved_zero_5bits
        gb.skip_bits1(); // nuh_extension_flag

        match nalu_type {
            EVC_SPS_NUT => {
                if let Err(ret) = ff_evc_parse_sps(&mut gb, &mut self.ps) {
                    // av_log(avctx, AV_LOG_ERROR, "SPS parsing error\n");
                    return Err(ret);
                }
            }
            EVC_PPS_NUT => {
                if let Err(ret) = ff_evc_parse_pps(&mut gb, &mut self.ps) {
                    // av_log(avctx, AV_LOG_ERROR, "PPS parsing error\n");
                    return Err(ret);
                }
            }
            EVC_IDR_NUT | EVC_NOIDR_NUT => {
                // Coded slice of a IDR or non-IDR picture
                let mut sh = EvcParserSliceHeader::default();

                if let Err(ret) =
                    ff_evc_parse_slice_header(&mut gb, &mut sh, &self.ps, nalu_type)
                {
                    // av_log(avctx, AV_LOG_ERROR, "Slice header parsing error\n");
                    return Err(ret);
                }

                let Some(pps) = self.ps.pps(sh.slice_pic_parameter_set_id as usize) else {
                    // av_assert0(pps) — unreachable: the slice header reader
                    // rejects a missing PPS.
                    return Err(AVERROR_INVALIDDATA);
                };
                let Some(sps) = self.ps.sps(pps.pps_seq_parameter_set_id as usize) else {
                    // av_assert0(sps) — unreachable: the slice header reader
                    // rejects a missing SPS.
                    return Err(AVERROR_INVALIDDATA);
                };

                s.coded_width = sps.pic_width_in_luma_samples as i32;
                s.coded_height = sps.pic_height_in_luma_samples as i32;

                if sps.picture_cropping_flag != 0 {
                    // C: uint32_t arithmetic (wraps); the result converts
                    // to int (two's complement).
                    s.width = sps
                        .pic_width_in_luma_samples
                        .wrapping_sub(sps.picture_crop_left_offset)
                        .wrapping_sub(sps.picture_crop_right_offset) as i32;
                    s.height = sps
                        .pic_height_in_luma_samples
                        .wrapping_sub(sps.picture_crop_top_offset)
                        .wrapping_sub(sps.picture_crop_bottom_offset) as i32;
                } else {
                    s.width = sps.pic_width_in_luma_samples as i32;
                    s.height = sps.pic_height_in_luma_samples as i32;
                }

                s.pict_type = match i32::from(sh.slice_type) {
                    EVC_SLICE_TYPE_B => picture_type::B,
                    EVC_SLICE_TYPE_P => picture_type::P,
                    EVC_SLICE_TYPE_I => picture_type::I,
                    _ => picture_type::NONE,
                };

                avctx.set_option_int("profile", i64::from(sps.profile_idc));

                if sps.vui_parameters_present_flag != 0
                    && sps.vui_parameters.timing_info_present_flag != 0
                {
                    let num = i64::from(sps.vui_parameters.num_units_in_tick);
                    let den = i64::from(sps.vui_parameters.time_scale);
                    if num != 0 && den != 0 {
                        // av_reduce(&avctx->framerate.den, &avctx->framerate.num,
                        //           num, den, 1 << 30): dst_num -> framerate.den,
                        // dst_den -> framerate.num, i.e. framerate = den/num.
                        let (rnum, rden, _) = av_reduce(num, den, 1 << 30);
                        avctx.set_framerate(AVRational::new(rden, rnum));
                    }
                } else {
                    avctx.framerate = AVRational::new(0, 1);
                }

                let bit_depth = i32::from(sps.bit_depth_chroma_minus8) + 8;
                s.format = AV_PIX_FMT_NONE;
                s.format = match bit_depth {
                    8 => PIX_FMTS_8BIT[sps.chroma_format_idc as usize],
                    9 => PIX_FMTS_9BIT[sps.chroma_format_idc as usize],
                    10 => PIX_FMTS_10BIT[sps.chroma_format_idc as usize],
                    12 => PIX_FMTS_12BIT[sps.chroma_format_idc as usize],
                    14 => PIX_FMTS_14BIT[sps.chroma_format_idc as usize],
                    16 => PIX_FMTS_16BIT[sps.chroma_format_idc as usize],
                    _ => AV_PIX_FMT_NONE,
                };

                s.key_frame = i32::from(nalu_type == EVC_IDR_NUT);

                // POC (picture order count of the current picture) derivation
                // @see ISO/IEC_23094-1:2020(E) 8.3.1 Decoding process for picture order count
                if let Err(ret) =
                    ff_evc_derive_poc(&self.ps, &sh, &mut self.poc, nalu_type, tid)
                {
                    return Err(ret);
                }

                s.output_picture_number = self.poc.pic_order_cnt_val;
            }
            // EVC_SEI_NUT / EVC_APS_NUT / EVC_FD_NUT / default: break
            _ => {}
        }

        Ok(())
    }

    /// `parse_nal_units` (`evc_parser.c`).
    fn parse_nal_units(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
        buf_size: i32,
    ) -> Result<(), i32> {
        let mut data = buf;
        let mut data_size = buf_size;

        while data_size > 0 {
            // Buffer size is not enough for buffer to store NAL unit
            // 4-bytes prefix (length)
            if data_size < EVC_NALU_LENGTH_PREFIX_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }

            // C: int nalu_size = evc_read_nal_unit_length(...): the uint32_t
            // length truncates to int; values above INT_MAX wrap negative,
            // pass the signed check below and are rejected by
            // parse_nal_unit's buf_size <= 0 guard.
            let nalu_size = evc_read_nal_unit_length(data, data_size) as i32;

            data = &data[EVC_NALU_LENGTH_PREFIX_SIZE as usize..];
            data_size -= EVC_NALU_LENGTH_PREFIX_SIZE;

            if data_size < nalu_size {
                return Err(AVERROR_INVALIDDATA);
            }

            if self
                .parse_nal_unit(s, avctx, data, nalu_size)
                .is_err()
            {
                // av_log(avctx, AV_LOG_ERROR, "Parsing of NAL unit failed\n");
                return Err(AVERROR_INVALIDDATA);
            }

            data = &data[nalu_size as usize..];
            data_size -= nalu_size;
        }
        Ok(())
    }

    /// `decode_extradata` (`evc_parser.c`): decodes NAL units from evcC
    /// (EVCDecoderConfigurationRecord, @see ISO/IEC 14496-15:2021
    /// 12.3.3.3.2). The return value is ignored by `evc_parse`.
    fn decode_extradata(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
    ) -> i32 {
        // The C reads avctx->extradata once into a local pointer; copy the
        // bytes so the &mut AVCodecContext can be handed to parse_nal_unit
        // (extradata is never mutated while parsing). avctx.extradata()
        // clamps to extradata_size (C would read out of bounds for an
        // inconsistent size).
        let size = avctx.extradata_size;
        let data = avctx.extradata().to_vec();
        // C: `int ret = 0;` ... `return ret;` (never modified).
        let ret: i32 = 0;
        let mut gb = GetByteContext::init(&data);

        if data.is_empty() || size <= 0 {
            return -1;
        }

        // extradata is encoded as evcC format.
        if data[0] == 1 {
            if gb.bytes_left() < 18 {
                // av_log(avctx, AV_LOG_ERROR, "evcC %d too short\n", size);
                return AVERROR_INVALIDDATA;
            }

            gb.skip(16);

            // @see ISO/IEC 14496-15:2021 12.3.3.3: LengthSizeMinusOne plus 1
            // indicates the length in bytes of the NALUnitLength field ...
            // one of 0, 1, or 3 -> 1, 2, or 4 bytes.
            let nalu_length_field_size = (gb.get_byte() & 3) + 1;
            if nalu_length_field_size != 1
                && nalu_length_field_size != 2
                && nalu_length_field_size != 4
            {
                // av_log(avctx, AV_LOG_ERROR, "The length in bytes of the NALUnitLenght field in a EVC video stream has unsupported value of %d\n", nalu_length_field_size);
                return AVERROR_INVALIDDATA;
            }

            let num_of_arrays = gb.get_byte();

            /* Decode nal units from evcC. */
            for _ in 0..num_of_arrays {
                // NAL_unit_type ... restricted to SPS, PPS, APS, or SEI.
                let nal_unit_type = gb.get_byte() & 0x3f;
                let num_nalus = gb.get_be16();

                for _ in 0..num_nalus {
                    let nal_unit_length = gb.get_be16();

                    if gb.bytes_left() < nal_unit_length as i32 {
                        // av_log(avctx, AV_LOG_ERROR, "Invalid NAL unit size in extradata.\n");
                        return AVERROR_INVALIDDATA;
                    }

                    if nal_unit_type == EVC_SPS_NUT as u32
                        || nal_unit_type == EVC_PPS_NUT as u32
                        || nal_unit_type == EVC_APS_NUT as u32
                        || nal_unit_type == EVC_SEI_NUT as u32
                    {
                        if self
                            .parse_nal_unit(s, avctx, &data[gb.pos()..], nal_unit_length as i32)
                            .is_err()
                        {
                            // av_log(avctx, AV_LOG_ERROR, "Parsing of NAL unit failed\n");
                            return AVERROR_INVALIDDATA;
                        }
                    }

                    gb.skip(nal_unit_length);
                }
            }
        } else {
            return -1;
        }

        ret
    }

    /// `evc_parse` (`evc_parser.c`): the whole-buffer access-unit parse.
    ///
    /// Returns the C `(index, *poutbuf)` pair: the index is always
    /// `buf_size`; the packet is the whole input buffer, or `None` when any
    /// NAL unit fails to parse (C sets `*poutbuf = NULL`).
    pub fn evc_parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> (i32, Option<AVPacket>) {
        let buf_size = buf.len() as i32;

        s.picture_structure = AV_PICTURE_STRUCTURE_FRAME;
        s.key_frame = 0;

        if !avctx.extradata.is_empty() && !self.parsed_extradata {
            self.decode_extradata(s, avctx);
            self.parsed_extradata = true;
        }

        let next = buf_size;

        if self
            .parse_nal_units(s, avctx, buf, buf_size)
            .is_err()
        {
            // *poutbuf = NULL; *poutbuf_size = 0;
            return (buf_size, None);
        }

        // poutbuf contains just one Access Unit
        // *poutbuf = buf; *poutbuf_size = buf_size;
        (next, Some(AVPacket::new(buf)))
    }
}

impl ParserImpl for EvcParser {
    /// `evc_parse` (`evc_parser.c`).
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        Ok(self.evc_parse(s, avctx, buf))
    }

    /// `evc_parser_close` (`evc_parser.c`): `ff_evc_ps_free(&ctx->ps)`.
    fn close(&mut self) {
        self.ps.free();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_EVC
    }
}

/// The `ff_evc_parser` descriptor (`libavcodec/evc_parser.c`):
/// `PARSER_CODEC_LIST(AV_CODEC_ID_EVC)`, name "evc", init creating an
/// [`EvcParser`].
#[must_use]
pub fn evc_parser_descriptor() -> AVCodecParser {
    AVCodecParser::new(&[AV_CODEC_ID_EVC], "evc", || Box::new(EvcParser::new()))
}

/// A [`ParserRegistry`] containing only `ff_evc_parser`, in the place of
/// C's global `parser_list[]` for `av_parser_init(AV_CODEC_ID_EVC)`.
#[must_use]
pub fn evc_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    registry.register(evc_parser_descriptor());
    registry
}

/// `av_parser_init(AV_CODEC_ID_EVC)` against the EVC parser registry.
#[must_use]
pub fn evc_parser_init() -> Option<AVCodecParserContext> {
    let registry = evc_parser_registry();
    av_parser_init(&registry, AV_CODEC_ID_EVC)
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE};
    use rustmpeg_codec_core::parser::av_parser_parse2;

    /// Minimal big-endian bit writer for the synthetic NAL units.
    struct BitWriter {
        bits: Vec<u8>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn put(&mut self, val: u32, n: u32) {
            for i in (0..n).rev() {
                self.bits.push(((val >> i) & 1) as u8);
            }
        }

        fn put_ue(&mut self, v: u32) {
            let code_num = v.wrapping_add(1);
            let log2 = 31 - code_num.leading_zeros();
            for _ in 0..log2 {
                self.bits.push(0);
            }
            self.put(code_num, log2 + 1);
        }

        fn bytes(&mut self) -> Vec<u8> {
            while !self.bits.len().is_multiple_of(8) {
                self.bits.push(0);
            }
            let mut out = Vec::new();
            for ch in self.bits.chunks(8) {
                let mut b = 0u8;
                for &bit in ch {
                    b = (b << 1) | bit;
                }
                out.push(b);
            }
            out
        }
    }

    /// NAL unit header: forbidden_zero_bit(1) = 0, nal_unit_type(6) =
    /// `nalu_type + 1`, tid(3), reserved(5), extension_flag(1).
    fn nal_header(w: &mut BitWriter, nalu_type: u32, tid: u32) {
        w.put(0, 1);
        w.put(nalu_type + 1, 6);
        w.put(tid, 3);
        w.put(0, 5);
        w.put(0, 1);
    }

    /// A length-prefixed NAL unit (4-byte BE prefix).
    fn length_prefixed(nal: &[u8]) -> Vec<u8> {
        let mut v = Vec::with_capacity(nal.len() + 4);
        v.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        v.extend_from_slice(nal);
        v
    }

    /// Synthetic SPS: profile/level, 4:2:0, `width`x`height`, 8-bit,
    /// sps_pocs_flag = 1 with log2_max_pic_order_cnt_lsb_minus4 = 4,
    /// sps_rpl_flag = 0, no cropping, no VUI.
    fn synth_sps(profile: u32, width: u32, height: u32, bit_depth_minus8: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        nal_header(&mut w, EVC_SPS_NUT as u32, 0);
        w.put_ue(0); // sps_seq_parameter_set_id
        w.put(profile, 8);
        w.put(0, 8); // level_idc
        w.put(0, 32); // toolset_idc_h
        w.put(0, 32); // toolset_idc_l
        w.put_ue(1); // chroma_format_idc = 4:2:0
        w.put_ue(width);
        w.put_ue(height);
        w.put_ue(bit_depth_minus8); // bit_depth_luma_minus8
        w.put_ue(bit_depth_minus8); // bit_depth_chroma_minus8
        w.put(0, 1); // sps_btt_flag
        w.put(0, 1); // sps_suco_flag
        w.put(0, 1); // sps_admvp_flag
        w.put(0, 1); // sps_eipd_flag
        w.put(0, 1); // sps_cm_init_flag
        w.put(0, 1); // sps_iqt_flag
        w.put(0, 1); // sps_addb_flag
        w.put(0, 1); // sps_alf_flag
        w.put(0, 1); // sps_htdf_flag
        w.put(0, 1); // sps_rpl_flag
        w.put(1, 1); // sps_pocs_flag
        w.put(0, 1); // sps_dquant_flag
        w.put(0, 1); // sps_dra_flag
        w.put_ue(4); // log2_max_pic_order_cnt_lsb_minus4
        // sps_rpl_flag == 0:
        w.put_ue(0); // log2_sub_gop_length = 0
        w.put_ue(0); // log2_ref_pic_gap_length
        w.put_ue(1); // max_num_tid0_ref_pics
        w.put(0, 1); // picture_cropping_flag
        w.put(0, 1); // chroma_qp_table_present_flag (chroma != 0)
        w.put(0, 1); // vui_parameters_present_flag
        w.bytes()
    }

    /// Synthetic PPS: single tile, no DRA, no constrained intra, no CU QP
    /// delta.
    fn synth_pps() -> Vec<u8> {
        let mut w = BitWriter::new();
        nal_header(&mut w, EVC_PPS_NUT as u32, 0);
        w.put_ue(0); // pps_pic_parameter_set_id
        w.put_ue(0); // pps_seq_parameter_set_id
        w.put_ue(0); // num_ref_idx_default_active_minus1[0]
        w.put_ue(0); // num_ref_idx_default_active_minus1[1]
        w.put_ue(0); // additional_lt_poc_lsb_len
        w.put(0, 1); // rpl1_idx_present_flag
        w.put(1, 1); // single_tile_in_pic_flag
        w.put_ue(0); // tile_id_len_minus1
        w.put(0, 1); // explicit_tile_id_flag
        w.put(0, 1); // pic_dra_enabled_flag
        w.put(0, 1); // arbitrary_slice_present_flag
        w.put(0, 1); // constrained_intra_pred_flag
        w.put(0, 1); // cu_qp_delta_enabled_flag
        w.bytes()
    }

    /// Synthetic slice: slice_type `t`, POC lsb `lsb` (when pocs).
    fn synth_slice(nalu_type: u32, slice_type: u32, lsb: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        nal_header(&mut w, nalu_type, 0);
        w.put_ue(0); // slice_pic_parameter_set_id
        // single_tile_in_pic_flag == 1 -> single_tile_in_slice_flag = 1
        w.put_ue(slice_type); // slice_type
        if nalu_type == EVC_IDR_NUT as u32 {
            w.put(0, 1); // no_output_of_prior_pics_flag
        }
        // sps_pocs_flag == 1, non-IDR: slice_pic_order_cnt_lsb u(8)
        if nalu_type != EVC_IDR_NUT as u32 {
            w.put(lsb, 8);
        }
        w.bytes()
    }

    fn ctx() -> (AVCodecParserContext, AVCodecContext) {
        let s = evc_parser_init().expect("evc parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_EVC;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        (s, avctx)
    }

    #[test]
    fn descriptor_matches_c() {
        let d = evc_parser_descriptor();
        assert_eq!(d.name, "evc");
        assert!(d.handles(AV_CODEC_ID_EVC));
        assert_eq!(d.codec_ids[0], AV_CODEC_ID_EVC);
        assert_eq!(d.codec_ids[1], AV_CODEC_ID_NONE);
        assert_eq!(d.codec_ids[6], AV_CODEC_ID_NONE);
        let p = EvcParser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_EVC);
        assert_eq!(evc_parser_init().unwrap().parser.unwrap().name, "evc");
    }

    #[test]
    fn read_nal_unit_length() {
        assert_eq!(evc_read_nal_unit_length(&[0, 0, 0, 0x14], 4), 20);
        assert_eq!(evc_read_nal_unit_length(&[0xff, 0xff, 0xff, 0xff], 4), u32::MAX);
        assert_eq!(evc_read_nal_unit_length(&[1, 2, 3], 3), 0);
        assert_eq!(evc_read_nal_unit_length(&[], 0), 0);
        // zero-fill past the slice end (documented limit)
        assert_eq!(evc_read_nal_unit_length(&[0, 0], 4), 0);
    }

    #[test]
    fn sps_pps_field_parse() {
        let mut ps = EvcParamSets::default();
        let sps = synth_sps(1, 64, 48, 0);
        // ff_evc_parse_sps reads the RBSP after the 16-bit NAL unit header.
        let mut gb = GetBitContext::init_get_bits(&sps[2..]);
        ff_evc_parse_sps(&mut gb, &mut ps).expect("sps");
        let sps = ps.sps(0).expect("sps 0");
        assert_eq!(sps.profile_idc, 1);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.pic_width_in_luma_samples, 64);
        assert_eq!(sps.pic_height_in_luma_samples, 48);
        assert_eq!(sps.bit_depth_luma_minus8, 0);
        assert_eq!(sps.bit_depth_chroma_minus8, 0);
        assert_eq!(sps.sps_pocs_flag, 1);
        assert_eq!(sps.log2_max_pic_order_cnt_lsb_minus4, 4);
        assert_eq!(sps.sps_rpl_flag, 0);
        assert_eq!(sps.log2_sub_gop_length, 0);
        assert_eq!(sps.max_num_tid0_ref_pics, 1);
        assert_eq!(sps.vui_parameters_present_flag, 0);

        let pps = synth_pps();
        let mut gb = GetBitContext::init_get_bits(&pps[2..]);
        ff_evc_parse_pps(&mut gb, &mut ps).expect("pps");
        let pps = ps.pps(0).expect("pps 0");
        assert_eq!(pps.pps_seq_parameter_set_id, 0);
        assert_eq!(pps.single_tile_in_pic_flag, 1);
        assert_eq!(pps.tile_id_len_minus1, 0);

        ps.free();
        assert!(ps.sps(0).is_none());
        assert!(ps.pps(0).is_none());
    }

    #[test]
    fn slice_header_and_poc() {
        let mut ps = EvcParamSets::default();
        let sps = synth_sps(1, 64, 48, 0);
        let mut gb = GetBitContext::init_get_bits(&sps[2..]);
        ff_evc_parse_sps(&mut gb, &mut ps).unwrap();
        let pps = synth_pps();
        let mut gb = GetBitContext::init_get_bits(&pps[2..]);
        ff_evc_parse_pps(&mut gb, &mut ps).unwrap();

        // IDR: no POC lsb read, POC = 0.
        let idr = synth_slice(EVC_IDR_NUT as u32, EVC_SLICE_TYPE_I as u32, 0);
        let mut gb = GetBitContext::init_get_bits(&idr[2..]);
        let mut sh = EvcParserSliceHeader::default();
        ff_evc_parse_slice_header(&mut gb, &mut sh, &ps, EVC_IDR_NUT).unwrap();
        assert_eq!(sh.slice_type, EVC_SLICE_TYPE_I as u8);
        assert_eq!(sh.no_output_of_prior_pics_flag, 0);
        let mut poc = EvcParserPoc::default();
        ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_IDR_NUT, 0).unwrap();
        assert_eq!(poc.pic_order_cnt_val, 0);
        // The pocs path never touches DocOffset (only the sub-GOP path sets
        // it, to -1 at IDR); it stays at the zero-init value.
        assert_eq!(poc.doc_offset, 0);

        // non-IDR: lsb 1 -> POC 1 (msb 0 + lsb).
        let sl = synth_slice(EVC_NOIDR_NUT as u32, EVC_SLICE_TYPE_P as u32, 1);
        let mut gb = GetBitContext::init_get_bits(&sl[2..]);
        let mut sh = EvcParserSliceHeader::default();
        ff_evc_parse_slice_header(&mut gb, &mut sh, &ps, EVC_NOIDR_NUT).unwrap();
        assert_eq!(sh.slice_type, EVC_SLICE_TYPE_P as u8);
        assert_eq!(sh.slice_pic_order_cnt_lsb, 1);
        ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_NOIDR_NUT, 0).unwrap();
        assert_eq!(poc.pic_order_cnt_val, 1);
        assert_eq!(poc.prev_pic_order_cnt_val, 0);
    }

    #[test]
    fn poc_sub_gop_path() {
        // sps_pocs_flag = 0, log2_sub_gop_length = 2 (SubGopLength 4):
        // tid 0 -> POC 4; tid 1 -> DocOffset 1 -> PocOffset 4*(3/2-2) = -2;
        // tid 2 -> DocOffset 2 -> 4*(5/4-2) = -3; tid 3 -> DocOffset 3 ->
        // 4*(7/8-2) = -5 (f64 truncation toward zero).
        let mut w = BitWriter::new();
        nal_header(&mut w, EVC_SPS_NUT as u32, 0);
        w.put_ue(0);
        w.put(1, 8);
        w.put(0, 8);
        w.put(0, 32);
        w.put(0, 32);
        w.put_ue(1);
        w.put_ue(64);
        w.put_ue(48);
        w.put_ue(0);
        w.put_ue(0);
        // sps_btt_flag .. sps_dra_flag (13 single-bit flags)
        w.put(0, 1); // sps_btt_flag
        w.put(0, 1); // sps_suco_flag
        w.put(0, 1); // sps_admvp_flag
        w.put(0, 1); // sps_eipd_flag
        w.put(0, 1); // sps_cm_init_flag
        w.put(0, 1); // sps_iqt_flag
        w.put(0, 1); // sps_addb_flag
        w.put(0, 1); // sps_alf_flag
        w.put(0, 1); // sps_htdf_flag
        w.put(0, 1); // sps_rpl_flag = 0
        w.put(0, 1); // sps_pocs_flag = 0
        w.put(0, 1); // sps_dquant_flag
        w.put(0, 1); // sps_dra_flag
        w.put_ue(2); // log2_sub_gop_length = 2
        w.put_ue(1); // max_num_tid0_ref_pics
        w.put(0, 1); // picture_cropping_flag
        w.put(0, 1); // chroma_qp_table_present_flag
        w.put(0, 1); // vui_parameters_present_flag
        let sps = w.bytes();

        let mut ps = EvcParamSets::default();
        let mut gb = GetBitContext::init_get_bits(&sps[2..]);
        ff_evc_parse_sps(&mut gb, &mut ps).unwrap();
        let pps = synth_pps();
        let mut gb = GetBitContext::init_get_bits(&pps[2..]);
        ff_evc_parse_pps(&mut gb, &mut ps).unwrap();

        let mut poc = EvcParserPoc::default();
        // IDR first (tid 0): POC 0, DocOffset -1.
        let idr = synth_slice(EVC_IDR_NUT as u32, EVC_SLICE_TYPE_I as u32, 0);
        let mut gb = GetBitContext::init_get_bits(&idr[2..]);
        let mut sh = EvcParserSliceHeader::default();
        ff_evc_parse_slice_header(&mut gb, &mut sh, &ps, EVC_IDR_NUT).unwrap();
        ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_IDR_NUT, 0).unwrap();
        assert_eq!(poc.pic_order_cnt_val, 0);
        assert_eq!(poc.doc_offset, -1);

        // tid 0 non-IDR: POC = 0 + 4 = 4, DocOffset 0.
        let sl = synth_slice(EVC_NOIDR_NUT as u32, EVC_SLICE_TYPE_P as u32, 0);
        let mut gb = GetBitContext::init_get_bits(&sl[2..]);
        let mut sh = EvcParserSliceHeader::default();
        ff_evc_parse_slice_header(&mut gb, &mut sh, &ps, EVC_NOIDR_NUT).unwrap();
        ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_NOIDR_NUT, 0).unwrap();
        assert_eq!(poc.pic_order_cnt_val, 4);
        assert_eq!(poc.doc_offset, 0);

        // tid 1: DocOffset 1, PocOffset -2 -> POC 2.
        ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_NOIDR_NUT, 1).unwrap();
        assert_eq!(poc.pic_order_cnt_val, 2);
        assert_eq!(poc.doc_offset, 1);
        // tid 2: DocOffset 2, PocOffset -3 -> POC 1.
        ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_NOIDR_NUT, 2).unwrap();
        assert_eq!(poc.pic_order_cnt_val, 1);
        assert_eq!(poc.doc_offset, 2);
        // tid 3 > 1 + av_log2(SubGopLength - 1) = 1 + av_log2(3) = 2 -> error.
        assert_eq!(
            ff_evc_derive_poc(&ps, &sh, &mut poc, EVC_NOIDR_NUT, 3),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn parse_end_to_end() {
        let mut stream = Vec::new();
        stream.extend_from_slice(&length_prefixed(&synth_sps(1, 64, 48, 0)));
        stream.extend_from_slice(&length_prefixed(&synth_pps()));
        stream.extend_from_slice(&length_prefixed(&synth_slice(
            EVC_IDR_NUT as u32,
            EVC_SLICE_TYPE_I as u32,
            0,
        )));

        let (mut s, mut avctx) = ctx();
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
        assert_eq!(index, stream.len() as i32);
        let pkt = pkt.expect("packet");
        assert_eq!(pkt.data(), &stream[..]);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!((s.width, s.height), (64, 48));
        assert_eq!((s.coded_width, s.coded_height), (64, 48));
        assert_eq!(s.format, AV_PIX_FMT_YUV420P);
        assert_eq!(s.output_picture_number, 0);
        assert_eq!(avctx.profile(), 1);
        assert_eq!(avctx.framerate(), AVRational::new(0, 1));
    }

    #[test]
    fn parse_errors_consume_everything() {
        let (mut s, mut avctx) = ctx();
        // 4-byte prefix claiming more bytes than present.
        let bad = [0u8, 0, 0, 0x10, 1, 2, 3];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
        assert_eq!(index, bad.len() as i32);
        assert!(pkt.is_none());
        // trailing garbage shorter than the prefix
        let (mut s, mut avctx) = ctx();
        let bad = [1u8, 2, 3];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
        assert_eq!(index, bad.len() as i32);
        assert!(pkt.is_none());
        // forbidden_zero_bit set
        let (mut s, mut avctx) = ctx();
        let bad = [0u8, 0, 0, 1, 0x80];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &bad, 0, 0, 0).unwrap();
        assert_eq!(index, 5);
        assert!(pkt.is_none());
        // empty buffer: no NAL units, success, empty packet (filtered out by
        // av_parser_parse2).
        let (mut s, mut avctx) = ctx();
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).unwrap();
        assert_eq!(index, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn no_slice_keeps_previous_side_info() {
        let mut stream = Vec::new();
        stream.extend_from_slice(&length_prefixed(&synth_sps(1, 64, 48, 0)));
        stream.extend_from_slice(&length_prefixed(&synth_pps()));
        stream.extend_from_slice(&length_prefixed(&synth_slice(
            EVC_IDR_NUT as u32,
            EVC_SLICE_TYPE_I as u32,
            0,
        )));
        // A second packet with only an SPS NAL: no slice -> side info kept.
        let mut second = Vec::new();
        second.extend_from_slice(&length_prefixed(&synth_sps(1, 32, 32, 0)));

        let (mut s, mut avctx) = ctx();
        let (_, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
        assert!(pkt.is_some());
        assert_eq!(s.pict_type, picture_type::I);
        let (_, pkt) = av_parser_parse2(&mut s, &mut avctx, &second, 0, 0, 0).unwrap();
        assert!(pkt.is_some());
        // pict_type / width / height / format / output_picture_number keep
        // the previous slice's values (only key_frame is reset to 0).
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!((s.width, s.height), (64, 48));
        assert_eq!(s.format, AV_PIX_FMT_YUV420P);
        assert_eq!(s.output_picture_number, 0);
        assert_eq!(s.key_frame, 0);
    }

    #[test]
    fn extradata_evcc() {
        // evcC: version 1, profile 1, level 0, toolset 0/0, chroma/bitdepth
        // 0, 64x48, lengthSizeMinusOne 3, 1 array (SPS) with 1 NAL.
        let sps = synth_sps(1, 64, 48, 0);
        let mut evcc = Vec::new();
        evcc.push(1); // configurationVersion
        evcc.push(1); // profile_idc
        evcc.push(0); // level_idc
        evcc.extend_from_slice(&0u32.to_be_bytes()); // toolset_idc_h
        evcc.extend_from_slice(&0u32.to_be_bytes()); // toolset_idc_l
        evcc.push(0); // chroma_format_idc(2) + bit depths(3+3)
        evcc.extend_from_slice(&64u16.to_be_bytes());
        evcc.extend_from_slice(&48u16.to_be_bytes());
        evcc.push(3); // lengthSizeMinusOne = 3 -> 4 bytes
        evcc.push(1); // numOfArrays
        evcc.push(EVC_SPS_NUT as u8); // array_completeness(1) + reserved(1) + type(6)
        evcc.extend_from_slice(&1u16.to_be_bytes()); // numNalus
        evcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        evcc.extend_from_slice(&sps);

        let mut stream = Vec::new();
        stream.extend_from_slice(&length_prefixed(&synth_pps()));
        stream.extend_from_slice(&length_prefixed(&synth_slice(
            EVC_IDR_NUT as u32,
            EVC_SLICE_TYPE_I as u32,
            0,
        )));

        let (mut s, mut avctx) = ctx();
        avctx.extradata = evcc;
        avctx.extradata_size = avctx.extradata.len() as i32;
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
        assert_eq!(index, stream.len() as i32);
        assert!(pkt.is_some());
        // The SPS came from extradata; the slice resolves the parameter sets.
        assert_eq!(s.key_frame, 1);
        assert_eq!((s.width, s.height), (64, 48));
    }

    #[test]
    fn extradata_evcc_bad_length_size() {
        let (mut s, mut avctx) = ctx();
        let mut evcc = vec![1u8; 18];
        evcc[16] = 2; // lengthSizeMinusOne = 2 -> 3 bytes: unsupported
        avctx.extradata = evcc;
        avctx.extradata_size = avctx.extradata.len() as i32;
        let stream = [0u8; 0];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
        // decode_extradata's error is ignored; parsed_extradata is set.
        assert_eq!(index, 0);
        assert!(pkt.is_none());
        // Second call must not re-run decode_extradata (no panic either way).
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0).unwrap();
        assert_eq!(index, 0);
        assert!(pkt.is_none());
    }
}
