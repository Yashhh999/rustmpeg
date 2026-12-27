//! H.26L/H.264/AVC/JVT/14496-10 parser â€” literal port of
//! `libavcodec/h264_parser.c` (FFmpeg release/9.1).
//!
//! The parser splits an Annex-B (or length-prefixed AVC) elementary stream
//! into access units with the `h264_find_frame_end` state machine and
//! [`ff_combine_frame`], then decodes the first slice header of each unit to
//! fill `AVCodecParserContext` / `AVCodecContext`:
//!
//! * `key_frame`, `pict_type`, `repeat_pict`, `picture_structure`,
//!   `field_order`, `output_picture_number` (POC), `width`/`height`/
//!   `coded_width`/`coded_height`, `format`, `dts_sync_point` /
//!   `dts_ref_dts_delta` / `pts_dts_delta` (SEI pic-timing / buffering
//!   period);
//! * `avctx->profile`, `avctx->level`, `avctx->framerate` (VUI timing info,
//!   with the x264 `time_scale * 2` heuristic).
//!
//! # Scope
//!
//! `h264_parser.c` pulls in a large amount of FFmpeg infrastructure. The
//! sibling modules it includes (`h264_ps.rs`, `h264_sei.rs`, `h2645_parse.rs`,
//! `h264_parse.rs`, `h264_picture.rs`) are empty stubs in this workspace, so
//! the exact subsets used by the parser are ported here, self-contained:
//!
//! * `h264_ps.c`: SPS / PPS / VUI / HRD / scaling-list decoding,
//!   `ff_h264_decode_extradata`, `ff_h264_get_profile`, `ff_h264_ps_uninit`.
//!   The dequant / chroma-QP table builders are *not* ported: they consume no
//!   bits and no field they write is read by the parser.
//! * `h264_sei.c` + `h2645_sei.c`: SEI payload loop and the payload decoders
//!   for buffering period (0), picture timing (1), user data unregistered
//!   (5, x264 build), recovery point (6), film grain (19), frame packing
//!   (45), display orientation (47), green metadata (56), mastering display
//!   (137), content light (144), alternative transfer (147), ambient viewing
//!   environment (148). ITU-T T.35 (4) parses the country/provider header
//!   (its return value drives the SEI error path) but the payload metadata
//!   buffers are not retained.
//! * `h2645_parse.c`: `ff_h2645_extract_rbsp`, `ff_h2645_packet_split`,
//!   `get_nalsize`, `get_bit_length`, `find_next_start_code`,
//!   `h264_parse_nal_header`.
//! * `h264_parse.c`: `ff_h264_parse_ref_count`, `ff_h264_pred_weight_table`,
//!   `ff_h264_init_poc`.
//! * `h264data.c`: `ff_h264_golomb_to_pict_type`.
//! * `startcode.c` / `utils.c`: `ff_startcode_find_candidate_c` (already in
//!   [`crate::startcode`]) and `avpriv_find_start_code`.
//! * `imgutils.c`: `av_image_check_size` (the `AV_PIX_FMT_NONE` path).
//!
//! # Traps (bit-exactness notes)
//!
//! * `#define UNCHECKED_BITSTREAM_READER 1` in the C file: the C parser uses
//!   the *unchecked* bit reader. This crate's [`GetBitContext`] is the
//!   checked reader (index clamps at `size_in_bits_plus8`, overread reads
//!   zero). For well-formed streams the two agree; for truncated streams the
//!   checked reader is the project-wide canonical semantics (see
//!   `.rustmpeg/contexts/ctx_bitstream.md`).
//! * `parse_nal_units` passes `nal.size_bits` to
//!   `ff_h264_decode_picture_parameter_set`, but `nal` is zero-initialized
//!   and `ff_h2645_extract_rbsp` does **not** set `size_bits` (only
//!   `ff_h2645_packet_split` does). The PPS therefore always decodes with
//!   `bit_length == 0`, which disables the `more_rbsp_data_in_pps` tail
//!   (transform_8x8_mode / second chroma_qp_index_offset). This is literal C
//!   behavior, not a porting bug.
//! * `h264_find_frame_end` accumulates slice-header bytes in
//!   `parse_history[6]` and decodes `first_mb_in_slice` with
//!   `get_ue_golomb_long` over the *full 6-byte array* while
//!   `size_in_bits = 8 * parse_history_count`. Bytes past the count are stale
//!   from previous iterations and are visible to the 32-bit peek in C. The
//!   port keeps the full array (see [`H264Parser::find_frame_end`]) and
//!   computes `get_bits_left` as `8 * count - index` by hand.
//! * `state > 13` is clamped to 7 at entry; `state ^= 5` maps 2->7, 1->4,
//!   0->5; `state >>= 1` maps 2->1, 1->0, 0->0. The frame-end return is
//!   `i - (state & 5)`.
//! * `pc->state = -1` / `state = -1` are `uint32_t` / `int` assignments of
//!   `-1`; the start-code state is `u32::MAX`.
//! * `avpriv_find_start_code` returns `FFMIN(p, end)` and stores
//!   `AV_RB32(FFMIN(p, end) - 4)`; `find_start_code` subtracts one more.
//! * The x264 build heuristic: `x264_build < 44U` is an *unsigned* compare,
//!   so the initial `-1` (0xFFFFFFFF) does not double `time_scale`.
//! * `sps->num_units_in_tick * 2` is an unsigned 32-bit multiply (wraps).
//! * `av_reduce(&framerate.den, &framerate.num, num_units_in_tick * 2, den,
//!   1 << 30)` swaps num/den on purpose (frame rate = den/num).
//! * `p->picture_structure` uses the internal `PICT_*` constants
//!   (TOP=1, BOTTOM=2, FRAME=3), which coincide with
//!   `AV_PICTURE_STRUCTURE_*` (TOP=1, BOTTOM=2, FRAME=3).
//! * `s->width = coded_width - (crop_right + crop_left)`; crops are already
//!   in luma samples (scaled by `step_x`/`step_y` during SPS parsing).
//! * `ff_h264_init_poc` writes `field_poc[0]`/`field_poc[1]` only when the
//!   picture structure is not the opposite field; the other slot stays
//!   `INT_MAX`. `output_picture_number = FFMIN(field_poc[0], field_poc[1])`.
//! * `scan_mmco_reset` returns 0/1 (MMCO_END/MMCO_RESET) or a negative
//!   AVERROR; `got_reset` resets the POC `prev_` state.
//! * `av_fallthrough` from `H264_NAL_IDR_SLICE` into the slice case keeps
//!   `nal.type == H264_NAL_IDR_SLICE` for the `idr_pic_id` read.
//! * The `q264` shortcut: a buffer starting with `"Q264"` returns 0 without
//!   parsing any NAL.
//! * `ff_combine_frame`'s overread path re-feeds the tail of the buffer to
//!   `h264_find_frame_end` to update the state machine.
//!
//! # Documented limits
//!
//! * `av_log` / `avpriv_request_sample` / `av_log_once` / `av_assert*` are
//!   dropped (no logging facility in this crate); they have no effect on
//!   parser state. `av_assert1(pc->last_index + next >= 0)` is a debug
//!   assertion in C; the port clamps the slice defensively.
//! * Allocation failures (`AVERROR(ENOMEM)`, `AVERROR(ERANGE)`) abort in
//!   Rust; the C NULL checks are not representable.
//! * `GetBitContext` does not expose the exact SODB bit length
//!   (`init_get_bits(data, size_bits)`), only byte lengths. In the extradata
//!   path the NAL bit reader is reconstructed from the unescaped bytes with
//!   `skip_bits(8)` (the NAL header) and a byte-rounded `size_in_bits`. The
//!   only observable difference is the SPS `data`/`data_size` stop-bit
//!   re-add and the VUI/SPS overread check, which are off by up to 7 bits on
//!   truncated extradata. `sps->data` is never read by the parser.
//! * ITU-T T.35 payload metadata (AOM film grain, A53 CC, HDR10+, Dolby
//!   Vision, SMPTE 2094, HDR Vivid, LCEVC) is not retained; the parser never
//!   reads it. `ff_itut_t35_parse_payload_to_struct` returns 0 (success)
//!   unconditionally, so a malformed metadata payload that C would reject
//!   does not abort the SEI loop early.
//! * The C `av_fast_padded_malloc` slack (`size + size/16 + 32`) is modeled
//!   by an exact `buf_size + AV_INPUT_BUFFER_PADDING_SIZE` zeroed Vec.
//! * `parse_history` writes are bounds-guarded (the C invariant
//!   `parse_history_count <= 5` at the write site is preserved).
//!
//! # Public API
//!
//! [`H264Parser`] is the [`ParserImpl`] (C private data). The
//! [`FF_H264_PARSER`] descriptor / [`h264_parser_registry`] /
//! [`h264_parser_init`] mirror the C `ff_h264_parser` registration.

// Casts mirror the C implicit conversions of the original code (int /
// unsigned / uint32_t / size_t). The C parser relies on two's-complement
// wrapping in several places; the port uses explicit wrapping_*.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::similar_names
)]
// Literal port: every C struct field / constant is kept for fidelity even
// when the parser never reads it (e.g. the SEI metadata buffers, the
// H264PredWeightTable weights, the HRD fields). They are part of the ported
// surface, not dead code.
#![allow(dead_code)]

use std::sync::Arc;

use rustmpeg_bitstream::{
    get_se_golomb, get_se_golomb_long, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
    GetBitContext,
};
use rustmpeg_codec_core::avcodec::{
    AV_CODEC_FLAG2_IGNORE_CROP, AV_EF_EXPLODE, AVCodecContext, FF_COMPLIANCE_STRICT,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::parser::{
    av_parser_init, ff_combine_frame, AVCodecParser, AVCodecParserContext, END_NOT_FOUND,
    PARSER_FLAG_COMPLETE_FRAMES, PARSER_FLAG_ONCE, ParseContext, ParserImpl, ParserRegistry,
};
pub use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::rational::{av_mul_q, av_reduce, AVRational};
use rustmpeg_util::{
    averror, av_rescale, av_sat_add64, av_sat_sub64, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AV_INPUT_BUFFER_PADDING_SIZE, AV_NOPTS_VALUE, AVPacket,
};

use crate::startcode::ff_startcode_find_candidate_c;

/// `ff_zigzag_scan` (libavcodec/mathtables.c). Defined locally: the
/// `h264_tables` module is not declared in `lib.rs` (and this file must not
/// touch it), so the two tables the scaling-list decoder needs are copied
/// here verbatim.
const ZIGZAG_SCAN: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// ============================================================================
// Constants (h264.h, h264_ps.h, h264_sei.h, sei.h, h264_parse.h, mpegutils.h,
// avcodec.h, pixfmt.h)
// ============================================================================

/// `H264_NAL_*` (`libavcodec/h264.h`). The C `nal->type` is an `int`.
pub const H264_NAL_SLICE: i32 = 1;
pub const H264_NAL_DPA: i32 = 2;
pub const H264_NAL_IDR_SLICE: i32 = 5;
pub const H264_NAL_SEI: i32 = 6;
pub const H264_NAL_SPS: i32 = 7;
pub const H264_NAL_PPS: i32 = 8;
pub const H264_NAL_AUD: i32 = 9;

/// `H264_MAX_SPS_COUNT` / `H264_MAX_PPS_COUNT` / `H264_MAX_DPB_FRAMES`.
const H264_MAX_SPS_COUNT: usize = 32;
const H264_MAX_PPS_COUNT: usize = 256;
const H264_MAX_DPB_FRAMES: i32 = 16;
/// `H264_MAX_MMCO_COUNT = H264_MAX_REFS * 2 + 3` (H264_MAX_REFS = 32).
const H264_MAX_MMCO_COUNT: i32 = 67;
/// `QP_MAX_NUM = 51 + 6 * 6`.
const QP_MAX_NUM: i32 = 87;

/// `MAX_SPS_COUNT` / `MAX_PPS_COUNT` / `MAX_LOG2_MAX_FRAME_NUM`
/// (`libavcodec/h264_ps.h`).
const MAX_SPS_COUNT: usize = 32;
const MAX_PPS_COUNT: usize = 256;
const MAX_LOG2_MAX_FRAME_NUM: i32 = 16;
const MIN_LOG2_MAX_FRAME_NUM: i32 = 4;

/// `MMCOOpcode` (`libavcodec/h264_parse.h`).
const MMCO_END: i32 = 0;
const MMCO_SHORT2UNUSED: i32 = 1;
const MMCO_LONG2UNUSED: i32 = 2;
const MMCO_SHORT2LONG: i32 = 3;
const MMCO_SET_MAX_LONG: i32 = 4;
const MMCO_RESET: i32 = 5;
const MMCO_LONG: i32 = 6;

/// `PICT_*` (`libavcodec/mpegutils.h`): TOP_FIELD=1, BOTTOM_FIELD=2,
/// FRAME=3 (same values as `AV_PICTURE_STRUCTURE_*`).
const PICT_TOP_FIELD: i32 = 1;
const PICT_BOTTOM_FIELD: i32 = 2;
const PICT_FRAME: i32 = 3;

/// `AV_PICTURE_STRUCTURE_*` (`libavcodec/avcodec.h`).
pub const AV_PICTURE_STRUCTURE_UNKNOWN: i32 = 0;
pub const AV_PICTURE_STRUCTURE_TOP_FIELD: i32 = 1;
pub const AV_PICTURE_STRUCTURE_BOTTOM_FIELD: i32 = 2;
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;

/// `AVFieldOrder` (`libavcodec/avcodec.h`), as i32 for
/// `AVCodecParserContext::field_order`.
pub const AV_FIELD_UNKNOWN: i32 = 0;
pub const AV_FIELD_PROGRESSIVE: i32 = 1;
pub const AV_FIELD_TT: i32 = 2;
pub const AV_FIELD_BB: i32 = 3;
pub const AV_FIELD_TB: i32 = 4;
pub const AV_FIELD_BT: i32 = 5;

/// `H264_SEI_PicStructType` (`libavcodec/h264_sei.h`).
const H264_SEI_PIC_STRUCT_FRAME: i32 = 0;
const H264_SEI_PIC_STRUCT_TOP_FIELD: i32 = 1;
const H264_SEI_PIC_STRUCT_BOTTOM_FIELD: i32 = 2;
const H264_SEI_PIC_STRUCT_TOP_BOTTOM: i32 = 3;
const H264_SEI_PIC_STRUCT_BOTTOM_TOP: i32 = 4;
const H264_SEI_PIC_STRUCT_TOP_BOTTOM_TOP: i32 = 5;
const H264_SEI_PIC_STRUCT_BOTTOM_TOP_BOTTOM: i32 = 6;
const H264_SEI_PIC_STRUCT_FRAME_DOUBLING: i32 = 7;
const H264_SEI_PIC_STRUCT_FRAME_TRIPLING: i32 = 8;

/// `SEIType` (`libavcodec/sei.h`), the values handled by the parser.
const SEI_TYPE_BUFFERING_PERIOD: i32 = 0;
const SEI_TYPE_PIC_TIMING: i32 = 1;
const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: i32 = 4;
const SEI_TYPE_USER_DATA_UNREGISTERED: i32 = 5;
const SEI_TYPE_RECOVERY_POINT: i32 = 6;
const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: i32 = 19;
const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: i32 = 45;
const SEI_TYPE_DISPLAY_ORIENTATION: i32 = 47;
const SEI_TYPE_GREEN_METADATA: i32 = 56;
const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: i32 = 137;
const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: i32 = 144;
const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: i32 = 147;
const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: i32 = 148;

/// `SEIFpaType` (`libavcodec/sei.h`).
const SEI_FPA_H264_TYPE_CHECKERBOARD: i32 = 0;
const SEI_FPA_H264_TYPE_2D: i32 = 6;

/// `FF_H2645_SEI_MESSAGE_*` (`libavcodec/h2645_sei.h`).
const FF_H2645_SEI_MESSAGE_HANDLED: i32 = 0;
const FF_H2645_SEI_MESSAGE_UNHANDLED: i32 = 1;

/// `AVERROR_PS_NOT_FOUND = FFERRTAG(0xF8, '?', 'P', 'S')`
/// (`libavcodec/h264_sei.c`).
const AVERROR_PS_NOT_FOUND: i32 = rustmpeg_util::fferrtag(0xF8, b'?', b'P', b'S');

/// `AV_PICTURE_TYPE_*` (`libavutil/avutil.h`).
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;

/// `ff_h264_golomb_to_pict_type[5]` (`libavcodec/h264data.c`):
/// `{ P, B, I, SP, SI }`.
pub const FF_H264_GOLOMB_TO_PICT_TYPE: [i32; 5] = [
    AV_PICTURE_TYPE_P,
    AV_PICTURE_TYPE_B,
    AV_PICTURE_TYPE_I,
    6, // AV_PICTURE_TYPE_SP
    5, // AV_PICTURE_TYPE_SI
];

/// `AV_PIX_FMT_YUV420P9` & friends: the native-endian aliases
/// (`AV_PIX_FMT_NE(be, le)`) on a little-endian host, i.e. the `*LE` enum
/// values from `libavutil/pixfmt.h`. The crate's `pixfmt` module only defines
/// the 10-bit `*LE` constants, so the 9-bit ones are spelled out here.
pub const AV_PIX_FMT_YUV420P9: i32 = 60; // AV_PIX_FMT_YUV420P9LE
pub const AV_PIX_FMT_YUV422P9: i32 = 70; // AV_PIX_FMT_YUV422P9LE
pub const AV_PIX_FMT_YUV444P9: i32 = 66; // AV_PIX_FMT_YUV444P9LE
pub const AV_PIX_FMT_YUV420P10: i32 = 62; // AV_PIX_FMT_YUV420P10LE
pub const AV_PIX_FMT_YUV422P10: i32 = 64; // AV_PIX_FMT_YUV422P10LE
pub const AV_PIX_FMT_YUV444P10: i32 = 68; // AV_PIX_FMT_YUV444P10LE

/// `sei_num_clock_ts_table[9]` (`libavcodec/h264_sei.c`).
const SEI_NUM_CLOCK_TS_TABLE: [usize; 9] = [1, 1, 1, 2, 2, 3, 3, 2, 3];

/// `ff_h2645_pixel_aspect[17]` (`libavcodec/h2645data.c`).
const H2645_PIXEL_ASPECT: [AVRational; 17] = [
    AVRational::new(0, 1),
    AVRational::new(1, 1),
    AVRational::new(12, 11),
    AVRational::new(10, 11),
    AVRational::new(16, 11),
    AVRational::new(40, 33),
    AVRational::new(24, 11),
    AVRational::new(20, 11),
    AVRational::new(32, 11),
    AVRational::new(80, 33),
    AVRational::new(18, 11),
    AVRational::new(15, 11),
    AVRational::new(64, 33),
    AVRational::new(160, 99),
    AVRational::new(4, 3),
    AVRational::new(3, 2),
    AVRational::new(2, 1),
];

/// `level_max_dpb_mbs[][2]` (`libavcodec/h264_ps.c`).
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

/// `default_scaling4[2][16]` (`libavcodec/h264_ps.c`).
const DEFAULT_SCALING4: [[u8; 16]; 2] = [
    [
        6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42,
    ],
    [
        10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34,
    ],
];

/// `default_scaling8[2][64]` (`libavcodec/h264_ps.c`).
const DEFAULT_SCALING8: [[u8; 64]; 2] = [
    [
        6, 10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29, 13,
        16, 18, 23, 25, 27, 29, 31, 16, 18, 23, 25, 27, 29, 31, 33, 18, 23,
        25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33, 36, 38, 25, 27, 29,
        31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
    ],
    [
        9, 13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25, 15,
        17, 19, 21, 22, 24, 25, 27, 17, 19, 21, 22, 24, 25, 27, 28, 19, 21,
        22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28, 30, 32, 22, 24, 25,
        27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
    ],
];

// ============================================================================
// Structs
// ============================================================================

/// `H2645VUI` (`libavcodec/h2645_vui.h`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct H2645Vui {
    sar: AVRational,
    aspect_ratio_idc: i32,
    aspect_ratio_info_present_flag: i32,
    overscan_info_present_flag: i32,
    overscan_appropriate_flag: i32,
    video_signal_type_present_flag: i32,
    video_format: i32,
    video_full_range_flag: i32,
    colour_description_present_flag: i32,
    colour_primaries: i32,
    transfer_characteristics: i32,
    matrix_coeffs: i32,
    chroma_loc_info_present_flag: i32,
    chroma_sample_loc_type_top_field: i32,
    chroma_sample_loc_type_bottom_field: i32,
    chroma_location: i32,
}

/// `SPS` (`libavcodec/h264_ps.h`). Every field is kept: the SPS repeat
/// check is a `memcmp` of the whole struct.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Sps {
    sps_id: u32,
    profile_idc: i32,
    level_idc: i32,
    chroma_format_idc: i32,
    transform_bypass: i32,
    log2_max_frame_num: i32,
    poc_type: i32,
    log2_max_poc_lsb: i32,
    delta_pic_order_always_zero_flag: i32,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom_field: i32,
    poc_cycle_length: i32,
    ref_frame_count: i32,
    gaps_in_frame_num_allowed_flag: i32,
    mb_width: i32,
    mb_height: i32,
    frame_mbs_only_flag: i32,
    mb_aff: i32,
    direct_8x8_inference_flag: i32,
    crop: i32,
    crop_left: u32,
    crop_right: u32,
    crop_top: u32,
    crop_bottom: u32,
    vui_parameters_present_flag: i32,
    vui: H2645Vui,
    timing_info_present_flag: i32,
    num_units_in_tick: u32,
    time_scale: u32,
    fixed_frame_rate_flag: i32,
    offset_for_ref_frame: [i32; 256],
    bitstream_restriction_flag: i32,
    num_reorder_frames: i32,
    max_dec_frame_buffering: i32,
    scaling_matrix_present: i32,
    scaling_matrix_present_mask: u16,
    scaling_matrix4: [[u8; 16]; 6],
    scaling_matrix8: [[u8; 64]; 6],
    nal_hrd_parameters_present_flag: i32,
    vcl_hrd_parameters_present_flag: i32,
    pic_struct_present_flag: i32,
    time_offset_length: i32,
    cpb_cnt: i32,
    bit_rate_scale: i32,
    bit_rate_value: [u32; 32],
    cpb_size_value: [u32; 32],
    cpr_flag: u32,
    initial_cpb_removal_delay_length: i32,
    cpb_removal_delay_length: i32,
    dpb_output_delay_length: i32,
    bit_depth_luma: i32,
    bit_depth_chroma: i32,
    residual_color_transform_flag: i32,
    constraint_set_flags: i32,
    data: [u8; 4096],
    data_size: usize,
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

/// `PPS` (`libavcodec/h264_ps.h`). The dequant / chroma-QP tables are
/// omitted (no bit consumption, never read by the parser).
#[derive(Debug, Clone)]
struct Pps {
    pps_id: u32,
    sps_id: u32,
    cabac: i32,
    pic_order_present: i32,
    slice_group_count: i32,
    mb_slice_group_map_type: i32,
    ref_count: [u32; 2],
    weighted_pred: i32,
    weighted_bipred_idc: i32,
    init_qp: i32,
    init_qs: i32,
    chroma_qp_index_offset: [i32; 2],
    deblocking_filter_parameters_present: i32,
    constrained_intra_pred: i32,
    redundant_pic_cnt_present: i32,
    transform_8x8_mode: i32,
    pic_scaling_matrix_present_flag: i32,
    pic_scaling_matrix_present_mask: u16,
    scaling_matrix4: [[u8; 16]; 6],
    scaling_matrix8: [[u8; 64]; 6],
    chroma_qp_diff: i32,
    data: [u8; 4096],
    data_size: usize,
    /// `const SPS *sps` (RefStruct reference).
    sps: Option<Arc<Sps>>,
}

impl Default for Pps {
    fn default() -> Self {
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
            chroma_qp_diff: 0,
            data: [0; 4096],
            data_size: 0,
            sps: None,
        }
    }
}

/// `H264ParamSets` (`libavcodec/h264_ps.h`).
#[derive(Debug)]
struct H264ParamSets {
    sps_list: [Option<Arc<Sps>>; MAX_SPS_COUNT],
    pps_list: [Option<Arc<Pps>>; MAX_PPS_COUNT],
    pps: Option<Arc<Pps>>,
    sps: Option<Arc<Sps>>,
    overread_warning_printed: [i32; 2],
}

impl Default for H264ParamSets {
    fn default() -> Self {
        Self::new()
    }
}

impl H264ParamSets {
    fn new() -> Self {
        Self {
            sps_list: std::array::from_fn(|_| None),
            pps_list: std::array::from_fn(|_| None),
            pps: None,
            sps: None,
            overread_warning_printed: [0; 2],
        }
    }
}

/// `H264POCContext` (`libavcodec/h264_parse.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H264PocContext {
    poc_lsb: i32,
    poc_msb: i32,
    delta_poc_bottom: i32,
    delta_poc: [i32; 2],
    frame_num: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    frame_num_offset: i32,
    prev_frame_num_offset: i32,
    prev_frame_num: i32,
}

/// `H264PredWeightTable` (`libavcodec/h264_parse.h`). Only used by
/// `scan_mmco_reset` for its bit consumption; the weights are never read.
#[derive(Debug, Clone)]
struct H264PredWeightTable {
    use_weight: i32,
    use_weight_chroma: i32,
    luma_log2_weight_denom: i32,
    chroma_log2_weight_denom: i32,
    luma_weight_flag: [i32; 2],
    chroma_weight_flag: [i32; 2],
    luma_weight: [[[i32; 2]; 2]; 48],
    chroma_weight: [[[[i32; 2]; 2]; 2]; 48],
    implicit_weight: [[[i32; 2]; 48]; 48],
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
            luma_weight: std::array::from_fn(|_| std::array::from_fn(|_| [0; 2])),
            chroma_weight: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| [0; 2]))
            }),
            implicit_weight: std::array::from_fn(|_| std::array::from_fn(|_| [0; 2])),
        }
    }
}

/// `H264SEITimeCode` (`libavcodec/h264_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H264SeiTimeCode {
    full: i32,
    frame: i32,
    seconds: i32,
    minutes: i32,
    hours: i32,
    dropframe: i32,
}

/// `H264SEIPictureTiming` (`libavcodec/h264_sei.h`).
#[derive(Debug, Clone)]
struct H264SeiPictureTiming {
    payload: [u8; 40],
    payload_size_bytes: i32,
    present: i32,
    pic_struct: i32,
    ct_type: i32,
    dpb_output_delay: i32,
    cpb_removal_delay: i32,
    timecode: [H264SeiTimeCode; 3],
    timecode_cnt: i32,
}

impl Default for H264SeiPictureTiming {
    fn default() -> Self {
        Self {
            payload: [0; 40],
            payload_size_bytes: 0,
            present: 0,
            pic_struct: 0,
            ct_type: 0,
            dpb_output_delay: 0,
            cpb_removal_delay: 0,
            timecode: [H264SeiTimeCode::default(); 3],
            timecode_cnt: 0,
        }
    }
}

/// `H264SEIRecoveryPoint` (`libavcodec/h264_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H264SeiRecoveryPoint {
    recovery_frame_cnt: i32,
}

/// `H264SEIBufferingPeriod` (`libavcodec/h264_sei.h`).
#[derive(Debug, Clone, Default)]
struct H264SeiBufferingPeriod {
    present: i32,
    initial_cpb_removal_delay: [i32; 32],
}

/// `H264SEIGreenMetaData` (`libavcodec/h264_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H264SeiGreenMetaData {
    green_metadata_type: u8,
    period_type: u8,
    num_seconds: u16,
    num_pictures: u16,
    percent_non_zero_macroblocks: u8,
    percent_intra_coded_macroblocks: u8,
    percent_six_tap_filtering: u8,
    percent_alpha_point_deblocking_instance: u8,
    xsd_metric_type: u8,
    xsd_metric_value: u16,
}

/// `H2645SEIUnregistered` (`libavcodec/h2645_sei.h`). The user-data buffers
/// are retained (the parser only reads `x264_build`).
#[derive(Debug, Clone, Default)]
struct H2645SeiUnregistered {
    buf_ref: Vec<Vec<u8>>,
    nb_buf_ref: usize,
    x264_build: i32,
}

/// `H2645SEIFramePacking` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H2645SeiFramePacking {
    present: i32,
    arrangement_id: i32,
    arrangement_cancel_flag: i32,
    arrangement_type: i32,
    arrangement_repetition_period: i32,
    content_interpretation_type: i32,
    quincunx_sampling_flag: i32,
    current_frame_is_frame0_flag: i32,
}

/// `H2645SEIDisplayOrientation` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H2645SeiDisplayOrientation {
    present: i32,
    anticlockwise_rotation: i32,
    hflip: i32,
    vflip: i32,
}

/// `H2645SEIAlternativeTransfer` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H2645SeiAlternativeTransfer {
    present: i32,
    preferred_transfer_characteristics: i32,
}

/// `H2645SEIAmbientViewingEnvironment` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H2645SeiAmbientViewingEnvironment {
    present: i32,
    ambient_illuminance: u32,
    ambient_light_x: u16,
    ambient_light_y: u16,
}

/// `H2645SEIMasteringDisplay` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H2645SeiMasteringDisplay {
    present: i32,
    display_primaries: [[u16; 2]; 3],
    white_point: [u16; 2],
    max_luminance: u32,
    min_luminance: u32,
}

/// `H2645SEIContentLight` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Copy, Default)]
struct H2645SeiContentLight {
    present: i32,
    max_content_light_level: u16,
    max_pic_average_light_level: u16,
}

/// `H2645SEIFilmGrainCharacteristics` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone)]
struct H2645SeiFilmGrainCharacteristics {
    present: i32,
    model_id: i32,
    separate_colour_description_present_flag: i32,
    bit_depth_luma: i32,
    bit_depth_chroma: i32,
    full_range: i32,
    color_primaries: i32,
    transfer_characteristics: i32,
    matrix_coeffs: i32,
    blending_mode_id: i32,
    log2_scale_factor: i32,
    comp_model_present_flag: [i32; 3],
    num_intensity_intervals: [u16; 3],
    num_model_values: [u8; 3],
    intensity_interval_lower_bound: [[u8; 256]; 3],
    intensity_interval_upper_bound: [[u8; 256]; 3],
    comp_model_value: [[[i16; 6]; 256]; 3],
    repetition_period: i32,
    persistence_flag: i32,
}

impl Default for H2645SeiFilmGrainCharacteristics {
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
            comp_model_value: std::array::from_fn(|_| std::array::from_fn(|_| [0i16; 6])),
            repetition_period: 0,
            persistence_flag: 0,
        }
    }
}

/// `FFITUTT35Meta` (`libavcodec/itut35.h`). The parser never reads the
/// metadata buffers; they are kept for structural fidelity only.
#[derive(Debug, Clone, Default)]
struct ItutT35Meta {
    afd: Option<Vec<u8>>,
    a53_cc: Option<Vec<u8>>,
    lcevc: Option<Vec<u8>>,
    hdr_plus: Option<Vec<u8>>,
    hdr_smpte2094_app5: Option<Vec<u8>>,
    hdr_vivid: Option<Vec<u8>>,
    dovi: Option<Vec<u8>>,
}

/// `FFITUTT35` (`libavcodec/itut35.h`), the parsed header fields.
#[derive(Debug, Clone, Copy, Default)]
struct ItutT35 {
    country_code: i32,
    provider_code: i32,
    provider_oriented_code: u32,
    payload_size: usize,
}

/// `H2645SEI` (`libavcodec/h2645_sei.h`).
#[derive(Debug, Clone, Default)]
struct H2645Sei {
    itut_t35: ItutT35Meta,
    unregistered: H2645SeiUnregistered,
    frame_packing: H2645SeiFramePacking,
    display_orientation: H2645SeiDisplayOrientation,
    alternative_transfer: H2645SeiAlternativeTransfer,
    ambient_viewing_environment: H2645SeiAmbientViewingEnvironment,
    mastering_display: H2645SeiMasteringDisplay,
    content_light: H2645SeiContentLight,
    film_grain_characteristics: Option<Box<H2645SeiFilmGrainCharacteristics>>,
}

/// `H264SEIContext` (`libavcodec/h264_sei.h`).
#[derive(Debug, Clone, Default)]
struct H264SeiContext {
    common: H2645Sei,
    picture_timing: H264SeiPictureTiming,
    recovery_point: H264SeiRecoveryPoint,
    buffering_period: H264SeiBufferingPeriod,
    green_metadata: H264SeiGreenMetaData,
}

/// `H2645RBSP` (`libavcodec/h2645_parse.h`).
#[derive(Debug, Clone, Default)]
struct H2645Rbsp {
    rbsp_buffer: Vec<u8>,
    rbsp_buffer_alloc_size: i32,
    rbsp_buffer_size: i32,
}

/// `H2645NAL` (`libavcodec/h2645_parse.h`). `gb` is not stored (it would be
/// self-referential); callers rebuild it from `data`.
#[derive(Debug, Clone, Default)]
struct H2645Nal {
    data: Vec<u8>,
    size: i32,
    size_bits: i32,
    raw_data: Vec<u8>,
    raw_size: i32,
    nal_type: i32,
    ref_idc: i32,
    skipped_bytes: i32,
}

/// `H2645Packet` (`libavcodec/h2645_parse.h`).
#[derive(Debug, Clone, Default)]
struct H2645Packet {
    nals: Vec<H2645Nal>,
    rbsp: H2645Rbsp,
}

/// `H264ParseContext` (`libavcodec/h264_parser.c`). The C `H264DSPContext`
/// is not stored: the only field the parser uses is
/// `startcode_find_candidate`, which `ff_h264dsp_init` binds to
/// `ff_startcode_find_candidate_c` ([`ff_startcode_find_candidate_c`]).
pub struct H264Parser {
    pc: ParseContext,
    ps: H264ParamSets,
    poc: H264PocContext,
    sei: H264SeiContext,
    is_avc: i32,
    nal_length_size: i32,
    got_first: i32,
    picture_structure: i32,
    parse_history: [u8; 6],
    parse_history_count: i32,
    parse_last_mb: i32,
    reference_dts: i64,
    last_frame_num: i32,
    last_picture_structure: i32,
}

impl Default for H264Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Parser {
    /// `av_parser_init(AV_CODEC_ID_H264)` private data (C `init`).
    #[must_use]
    pub fn new() -> Self {
        let mut p = Self {
            pc: ParseContext::new(),
            ps: H264ParamSets::new(),
            poc: H264PocContext::default(),
            sei: H264SeiContext::default(),
            is_avc: 0,
            nal_length_size: 0,
            got_first: 0,
            picture_structure: 0,
            parse_history: [0; 6],
            parse_history_count: 0,
            parse_last_mb: 0,
            reference_dts: AV_NOPTS_VALUE,
            last_frame_num: i32::MAX,
            last_picture_structure: 0,
        };
        p.init();
        p
    }

    /// C `init`: `reference_dts = AV_NOPTS_VALUE`,
    /// `last_frame_num = INT_MAX`, `ff_h264dsp_init(&h264dsp, 8, 1)`.
    fn init(&mut self) {
        self.reference_dts = AV_NOPTS_VALUE;
        self.last_frame_num = i32::MAX;
    }

    /// The `ff_h264_parser` descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_H264)`,
    /// `.init = init`, `.parse = h264_parse`, `.close = h264_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        FF_H264_PARSER
    }

    /// A [`ParserRegistry`] containing only `ff_h264_parser`.
    #[must_use]
    pub fn registry() -> ParserRegistry {
        h264_parser_registry()
    }

    /// `find_start_code` (`h264_parser.c`).
    fn find_start_code(buf: &[u8], buf_size: i32, buf_index: i32, next_avc: i32) -> i32 {
        let mut state: u32 = u32::MAX; // C: uint32_t state = -1
        let start = buf_index.max(0) as usize;
        let end = next_avc.saturating_add(1).max(0) as usize;
        // C: avpriv_find_start_code(buf + buf_index, buf + next_avc + 1,
        //     &state) - buf - 1   (the return is an absolute index).
        let pos = avpriv_find_start_code(buf, start, end, &mut state);
        let buf_index = pos as i32 - 1;
        buf_index.min(buf_size)
    }

    /// `h264_find_frame_end` (`h264_parser.c`).
    fn find_frame_end(&mut self, buf: &[u8], buf_size: i32) -> i32 {
        let pc = &mut self.pc;
        let mut next_avc: i32 = if self.is_avc != 0 { 0 } else { buf_size };
        let mut state: u32 = pc.state;
        if state > 13 {
            state = 7;
        }

        let mut i: i32 = 0;
        let mut found = false;
        'frame: while i < buf_size {
            if i >= next_avc {
                let mut nalsize: i64 = 0;
                i = next_avc;
                for _ in 0..self.nal_length_size {
                    nalsize = (nalsize << 8) | i64::from(byte_at(buf, i));
                    i += 1;
                }
                if nalsize == 0 || nalsize > i64::from(buf_size - i) {
                    return buf_size;
                }
                next_avc = i + nalsize as i32;
                state = 5;
            }

            if state == 7 {
                // p->h264dsp.startcode_find_candidate(buf + i, next_avc - i)
                let start = i.max(0) as usize;
                let end = next_avc.max(i).max(0) as usize;
                i += ff_startcode_find_candidate_c(&buf[start..end.min(buf.len())]);
                if i < next_avc {
                    state = 2;
                }
            } else if state <= 2 {
                let b = byte_at(buf, i);
                if b == 1 {
                    state ^= 5; // 2->7, 1->4, 0->5
                } else if b != 0 {
                    state = 7;
                } else {
                    state >>= 1; // 2->1, 1->0, 0->0
                }
            } else if state <= 5 {
                let nalu_type = i32::from(byte_at(buf, i)) & 0x1F;
                if nalu_type == H264_NAL_SEI
                    || nalu_type == H264_NAL_SPS
                    || nalu_type == H264_NAL_PPS
                    || nalu_type == H264_NAL_AUD
                {
                    if pc.frame_start_found != 0 {
                        i += 1;
                        found = true;
                        break 'frame;
                    }
                } else if nalu_type == H264_NAL_SLICE
                    || nalu_type == H264_NAL_DPA
                    || nalu_type == H264_NAL_IDR_SLICE
                {
                    state += 8;
                    i += 1;
                    continue;
                }
                state = 7;
            } else {
                let last_mb = self.parse_last_mb as u32;
                let hist_idx = self.parse_history_count as usize;
                // C invariant: parse_history_count <= 5 here (the reset below
                // fires as soon as it reaches 6), so the write is in bounds.
                if hist_idx < 6 {
                    self.parse_history[hist_idx] = byte_at(buf, i);
                }
                self.parse_history_count += 1;

                // C: init_get_bits(&gb, p->parse_history, 8 * count) â€” the
                // buffer is the FULL 6-byte array (stale bytes past `count`
                // are visible to the 32-bit peek); get_bits_left is computed
                // by hand as 8 * count - index.
                let history = self.parse_history;
                let mut gb = GetBitContext::init_get_bits(&history);
                let mb = get_ue_golomb_long(&mut gb);
                let bits_left = 8 * self.parse_history_count - gb.get_bits_count();
                if bits_left > 0 || self.parse_history_count > 5 {
                    self.parse_last_mb = mb as i32;
                    if pc.frame_start_found != 0 {
                        if mb <= last_mb {
                            i -= self.parse_history_count - 1;
                            self.parse_history_count = 0;
                            found = true;
                            break 'frame;
                        }
                    } else {
                        pc.frame_start_found = 1;
                    }
                    self.parse_history_count = 0;
                    state = 7;
                }
            }
            i += 1;
        }

        if found {
            pc.state = 7;
            pc.frame_start_found = 0;
            if self.is_avc != 0 {
                return next_avc;
            }
            return i - (state & 5) as i32;
        }
        pc.state = state;
        if self.is_avc != 0 {
            return next_avc;
        }
        END_NOT_FOUND
    }
}

// ============================================================================
// startcode.c / utils.c
// ============================================================================

/// `byte_at(buf, i)` â€” C reads with `AV_INPUT_BUFFER_PADDING_SIZE` zero
/// padding; out-of-range (and negative) indices read as 0.
#[inline]
fn byte_at(buf: &[u8], i: i32) -> u8 {
    if i >= 0 {
        buf.get(i as usize).copied().unwrap_or(0)
    } else {
        0
    }
}

/// `avpriv_find_start_code` (`libavcodec/utils.c`). `start`/`end` are
/// indices into `buf`; `end` may exceed `buf.len()` (the C end pointer is
/// `buf + next_avc + 1`, one past the logical buffer). Returns
/// `FFMIN(p, end)` and stores `AV_RB32(FFMIN(p, end) - 4)` in `state`.
fn avpriv_find_start_code(buf: &[u8], start: usize, end: usize, state: &mut u32) -> usize {
    if start >= end {
        return end;
    }
    let mut p = start;
    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        *state = tmp.wrapping_add(u32::from(byte_at(buf, p as i32)));
        p += 1;
        if tmp == 0x100 || p == end {
            return p;
        }
    }
    while p < end {
        let p1 = byte_at(buf, p as i32 - 1);
        let p2 = byte_at(buf, p as i32 - 2);
        let p3 = byte_at(buf, p as i32 - 3);
        if p1 > 1 {
            p += 3;
        } else if p2 != 0 {
            p += 2;
        } else if p3 | p1.wrapping_sub(1) != 0 {
            p += 1;
        } else {
            p += 1;
            break;
        }
    }
    let ret = p.min(end);
    let mut v: u32 = 0;
    for k in 0..4 {
        v = (v << 8) | u32::from(byte_at(buf, ret as i32 - 4 + k as i32));
    }
    *state = v;
    ret
}

// ============================================================================
// h264_parse.c
// ============================================================================

/// `ff_h264_parse_ref_count` (`libavcodec/h264_parse.c`).
fn ff_h264_parse_ref_count(
    plist_count: &mut i32,
    ref_count: &mut [i32; 2],
    gb: &mut GetBitContext,
    pps: &Pps,
    slice_type_nos: i32,
    picture_structure: i32,
) -> i32 {
    let list_count: i32;
    ref_count[0] = pps.ref_count[0] as i32;
    ref_count[1] = pps.ref_count[1] as i32;

    if slice_type_nos != AV_PICTURE_TYPE_I {
        let max0: u32 = if picture_structure == PICT_FRAME { 15 } else { 31 };
        let max1: u32 = max0;

        let num_ref_idx_active_override_flag = gb.get_bits1();
        if num_ref_idx_active_override_flag != 0 {
            ref_count[0] = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1);
            if slice_type_nos == AV_PICTURE_TYPE_B {
                ref_count[1] = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1);
            } else {
                // full range is spec-ok in this case, even for frames
                ref_count[1] = 1;
            }
        }

        list_count = if slice_type_nos == AV_PICTURE_TYPE_B { 2 } else { 1 };

        if ref_count[0].wrapping_sub(1) as u32 > max0
            || (list_count == 2 && ref_count[1].wrapping_sub(1) as u32 > max1)
        {
            ref_count[0] = 0;
            ref_count[1] = 0;
            *plist_count = 0;
            return AVERROR_INVALIDDATA;
        } else if ref_count[1].wrapping_sub(1) as u32 > max1 {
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

/// `ff_h264_pred_weight_table` (`libavcodec/h264_parse.c`).
fn ff_h264_pred_weight_table(
    gb: &mut GetBitContext,
    sps: &Sps,
    ref_count: &[i32; 2],
    slice_type_nos: i32,
    pwt: &mut H264PredWeightTable,
    picture_structure: i32,
) -> i32 {
    pwt.use_weight = 0;
    pwt.use_weight_chroma = 0;

    pwt.luma_log2_weight_denom = get_ue_golomb_31(gb);
    if pwt.luma_log2_weight_denom as u32 > 7 {
        pwt.luma_log2_weight_denom = 0;
    }
    let luma_def = 1 << pwt.luma_log2_weight_denom;

    let mut chroma_def = 0;
    if sps.chroma_format_idc != 0 {
        pwt.chroma_log2_weight_denom = get_ue_golomb_31(gb);
        if pwt.chroma_log2_weight_denom as u32 > 7 {
            pwt.chroma_log2_weight_denom = 0;
        }
        chroma_def = 1 << pwt.chroma_log2_weight_denom;
    }

    for list in 0..2 {
        pwt.luma_weight_flag[list] = 0;
        pwt.chroma_weight_flag[list] = 0;
        for i in 0..ref_count[list] as usize {
            let luma_weight_flag = gb.get_bits1();
            if luma_weight_flag != 0 {
                pwt.luma_weight[i][list][0] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
                pwt.luma_weight[i][list][1] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
                if (pwt.luma_weight[i][list][0] as i8) as i32 != pwt.luma_weight[i][list][0]
                    || (pwt.luma_weight[i][list][1] as i8) as i32 != pwt.luma_weight[i][list][1]
                {
                    return AVERROR_INVALIDDATA;
                }
                if pwt.luma_weight[i][list][0] != luma_def || pwt.luma_weight[i][list][1] != 0 {
                    pwt.use_weight = 1;
                    pwt.luma_weight_flag[list] = 1;
                }
            } else {
                pwt.luma_weight[i][list][0] = luma_def;
                pwt.luma_weight[i][list][1] = 0;
            }

            if sps.chroma_format_idc != 0 {
                let chroma_weight_flag = gb.get_bits1();
                if chroma_weight_flag != 0 {
                    for j in 0..2 {
                        pwt.chroma_weight[i][list][j][0] =
                            get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
                        pwt.chroma_weight[i][list][j][1] =
                            get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
                        if (pwt.chroma_weight[i][list][j][0] as i8) as i32
                            != pwt.chroma_weight[i][list][j][0]
                            || (pwt.chroma_weight[i][list][j][1] as i8) as i32
                                != pwt.chroma_weight[i][list][j][1]
                        {
                            pwt.chroma_weight[i][list][j][0] = chroma_def;
                            pwt.chroma_weight[i][list][j][1] = 0;
                            return AVERROR_INVALIDDATA;
                        }
                        if pwt.chroma_weight[i][list][j][0] != chroma_def
                            || pwt.chroma_weight[i][list][j][1] != 0
                        {
                            pwt.use_weight_chroma = 1;
                            pwt.chroma_weight_flag[list] = 1;
                        }
                    }
                } else {
                    for j in 0..2 {
                        pwt.chroma_weight[i][list][j][0] = chroma_def;
                        pwt.chroma_weight[i][list][j][1] = 0;
                    }
                }
            }

            // for MBAFF
            if picture_structure == PICT_FRAME {
                let lw0 = pwt.luma_weight[i][list][0];
                let lw1 = pwt.luma_weight[i][list][1];
                pwt.luma_weight[16 + 2 * i][list][0] = lw0;
                pwt.luma_weight[16 + 2 * i + 1][list][0] = lw0;
                pwt.luma_weight[16 + 2 * i][list][1] = lw1;
                pwt.luma_weight[16 + 2 * i + 1][list][1] = lw1;
                if sps.chroma_format_idc != 0 {
                    for j in 0..2 {
                        let c0 = pwt.chroma_weight[i][list][j][0];
                        let c1 = pwt.chroma_weight[i][list][j][1];
                        pwt.chroma_weight[16 + 2 * i][list][j][0] = c0;
                        pwt.chroma_weight[16 + 2 * i + 1][list][j][0] = c0;
                        pwt.chroma_weight[16 + 2 * i][list][j][1] = c1;
                        pwt.chroma_weight[16 + 2 * i + 1][list][j][1] = c1;
                    }
                }
            }
        }
        if slice_type_nos != AV_PICTURE_TYPE_B {
            break;
        }
    }
    pwt.use_weight |= pwt.use_weight_chroma;
    0
}

/// `ff_h264_init_poc` (`libavcodec/h264_parse.c`).
fn ff_h264_init_poc(
    pic_field_poc: &mut [i32; 2],
    pic_poc: &mut i32,
    sps: &Sps,
    pc: &mut H264PocContext,
    picture_structure: i32,
    nal_ref_idc: i32,
) -> i32 {
    let max_frame_num = 1 << sps.log2_max_frame_num;
    let mut field_poc: [i64; 2] = [0; 2];

    pc.frame_num_offset = pc.prev_frame_num_offset;
    if pc.frame_num < pc.prev_frame_num {
        pc.frame_num_offset = pc.frame_num_offset.wrapping_add(max_frame_num);
    }

    if sps.poc_type == 0 {
        let max_poc_lsb = 1 << sps.log2_max_poc_lsb;
        if pc.prev_poc_lsb < 0 {
            pc.prev_poc_lsb = pc.poc_lsb;
        }

        if pc.poc_lsb < pc.prev_poc_lsb
            && pc.prev_poc_lsb - pc.poc_lsb >= max_poc_lsb / 2
        {
            pc.poc_msb = pc.prev_poc_msb.wrapping_add(max_poc_lsb);
        } else if pc.poc_lsb > pc.prev_poc_lsb
            && pc.prev_poc_lsb - pc.poc_lsb < -max_poc_lsb / 2
        {
            pc.poc_msb = pc.prev_poc_msb.wrapping_sub(max_poc_lsb);
        } else {
            pc.poc_msb = pc.prev_poc_msb;
        }
        field_poc[0] = i64::from(pc.poc_msb) + i64::from(pc.poc_lsb);
        field_poc[1] = field_poc[0];
        if picture_structure == PICT_FRAME {
            field_poc[1] += i64::from(pc.delta_poc_bottom);
        }
    } else if sps.poc_type == 1 {
        let abs_frame_num: i32;
        let mut expected_delta_per_poc_cycle: i64 = 0;
        let expectedpoc: i64;

        if sps.poc_cycle_length != 0 {
            abs_frame_num = pc.frame_num_offset.wrapping_add(pc.frame_num);
        } else {
            abs_frame_num = 0;
        }

        let mut abs_frame_num = abs_frame_num;
        if nal_ref_idc == 0 && abs_frame_num > 0 {
            abs_frame_num -= 1;
        }

        for i in 0..sps.poc_cycle_length as usize {
            expected_delta_per_poc_cycle += i64::from(sps.offset_for_ref_frame[i]);
        }

        if abs_frame_num > 0 {
            let poc_cycle_cnt = (abs_frame_num - 1) / sps.poc_cycle_length;
            let frame_num_in_poc_cycle = (abs_frame_num - 1) % sps.poc_cycle_length;

            expectedpoc = i64::from(poc_cycle_cnt) * expected_delta_per_poc_cycle;
            let mut expectedpoc = expectedpoc;
            for i in 0..=frame_num_in_poc_cycle as usize {
                expectedpoc += i64::from(sps.offset_for_ref_frame[i]);
            }
            field_poc[0] = expectedpoc;
        } else {
            field_poc[0] = 0;
        }

        if nal_ref_idc == 0 {
            field_poc[0] += i64::from(sps.offset_for_non_ref_pic);
        }

        field_poc[0] += i64::from(pc.delta_poc[0]);
        field_poc[1] = field_poc[0] + i64::from(sps.offset_for_top_to_bottom_field);

        if picture_structure == PICT_FRAME {
            field_poc[1] += i64::from(pc.delta_poc[1]);
        }
    } else {
        let mut poc = 2 * pc.frame_num_offset.wrapping_add(pc.frame_num);
        if nal_ref_idc == 0 {
            poc -= 1;
        }
        field_poc[0] = i64::from(poc);
        field_poc[1] = i64::from(poc);
    }

    if field_poc[0] != i64::from(field_poc[0] as i32)
        || field_poc[1] != i64::from(field_poc[1] as i32)
    {
        return AVERROR_INVALIDDATA;
    }

    if picture_structure != PICT_BOTTOM_FIELD {
        pic_field_poc[0] = field_poc[0] as i32;
    }
    if picture_structure != PICT_TOP_FIELD {
        pic_field_poc[1] = field_poc[1] as i32;
    }
    *pic_poc = pic_field_poc[0].min(pic_field_poc[1]);
    0
}

// ============================================================================
// h264_ps.c
// ============================================================================

/// `decode_hrd_parameters` (`libavcodec/h264_ps.c`).
fn decode_hrd_parameters(gb: &mut GetBitContext, sps: &mut Sps) -> i32 {
    let cpb_count = get_ue_golomb_31(gb).wrapping_add(1);
    if cpb_count as u32 > 32 {
        return AVERROR_INVALIDDATA;
    }

    sps.cpr_flag = 0;
    sps.bit_rate_scale = gb.get_bits(4) as i32;
    let _ = gb.get_bits(4); // cpb_size_scale
    for i in 0..cpb_count as usize {
        sps.bit_rate_value[i] = get_ue_golomb_long(gb).wrapping_add(1);
        sps.cpb_size_value[i] = get_ue_golomb_long(gb).wrapping_add(1);
        sps.cpr_flag |= gb.get_bits1() << i;
    }
    sps.initial_cpb_removal_delay_length = gb.get_bits(5) as i32 + 1;
    sps.cpb_removal_delay_length = gb.get_bits(5) as i32 + 1;
    sps.dpb_output_delay_length = gb.get_bits(5) as i32 + 1;
    sps.time_offset_length = gb.get_bits(5) as i32;
    sps.cpb_cnt = cpb_count;
    0
}

/// `ff_h2645_decode_common_vui_params` (`libavcodec/h2645_vui.c`).
fn ff_h2645_decode_common_vui_params(gb: &mut GetBitContext, vui: &mut H2645Vui) {
    vui.aspect_ratio_info_present_flag = gb.get_bits1() as i32;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as i32;
        if (vui.aspect_ratio_idc as usize) < H2645_PIXEL_ASPECT.len() {
            vui.sar = H2645_PIXEL_ASPECT[vui.aspect_ratio_idc as usize];
        } else if vui.aspect_ratio_idc == 255 {
            // EXTENDED_SAR
            vui.sar.num = gb.get_bits(16) as i32;
            vui.sar.den = gb.get_bits(16) as i32;
            if vui.sar.num == 0 || vui.sar.den == 0 {
                vui.sar = AVRational::new(0, 1);
            }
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

            // Set invalid values to "unspecified" (av_color_*_name() == NULL)
            if vui.colour_primaries == 0
                || vui.colour_primaries == 3
                || !av_color_primaries_name(vui.colour_primaries)
            {
                vui.colour_primaries = 2; // AVCOL_PRI_UNSPECIFIED
            }
            if vui.transfer_characteristics == 0
                || vui.transfer_characteristics == 3
                || !av_color_transfer_name(vui.transfer_characteristics)
            {
                vui.transfer_characteristics = 2; // AVCOL_TRC_UNSPECIFIED
            }
            if vui.matrix_coeffs == 3 || !av_color_space_name(vui.matrix_coeffs) {
                vui.matrix_coeffs = 2; // AVCOL_SPC_UNSPECIFIED
            }
        }
    }

    vui.chroma_loc_info_present_flag = gb.get_bits1() as i32;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = get_ue_golomb_31(gb);
        vui.chroma_sample_loc_type_bottom_field = get_ue_golomb_31(gb);
        if vui.chroma_sample_loc_type_top_field as u32 <= 5 {
            vui.chroma_location = vui.chroma_sample_loc_type_top_field + 1;
        } else {
            vui.chroma_location = 0; // AVCHROMA_LOC_UNSPECIFIED
        }
    } else {
        vui.chroma_location = 1; // AVCHROMA_LOC_LEFT
    }
}

/// `av_color_primaries_name(pri) != NULL` (`libavutil/utils.c`): valid enum
/// values are 0..=12 and 22 (AVCOL_PRI_NB = 23, EBU3213 = 22).
fn av_color_primaries_name(pri: i32) -> bool {
    (0..=12).contains(&pri) || pri == 22
}

/// `av_color_transfer_name(trc) != NULL`: 0..=18 (AVCOL_TRC_NB = 19).
fn av_color_transfer_name(trc: i32) -> bool {
    (0..=18).contains(&trc)
}

/// `av_color_space_name(spc) != NULL`: 0..=14 (AVCOL_SPC_NB = 15 in
/// release/9.1; IPT_C2 = 15 and YCGCO_RE/RO = 16/17 are also named).
fn av_color_space_name(spc: i32) -> bool {
    (0..=17).contains(&spc)
}

/// `decode_vui_parameters` (`libavcodec/h264_ps.c`).
fn decode_vui_parameters(gb: &mut GetBitContext, sps: &mut Sps) -> i32 {
    ff_h2645_decode_common_vui_params(gb, &mut sps.vui);

    if gb.show_bits1() != 0 && gb.bits_left() < 10 {
        return 0;
    }

    sps.timing_info_present_flag = gb.get_bits1() as i32;
    if sps.timing_info_present_flag != 0 {
        let num_units_in_tick = gb.get_bits_long(32);
        let time_scale = gb.get_bits_long(32);
        if num_units_in_tick == 0 || time_scale == 0 {
            sps.timing_info_present_flag = 0;
        } else {
            sps.num_units_in_tick = num_units_in_tick;
            sps.time_scale = time_scale;
        }
        sps.fixed_frame_rate_flag = gb.get_bits1() as i32;
    }

    sps.nal_hrd_parameters_present_flag = gb.get_bits1() as i32;
    if sps.nal_hrd_parameters_present_flag != 0 && decode_hrd_parameters(gb, sps) < 0 {
        return AVERROR_INVALIDDATA;
    }
    sps.vcl_hrd_parameters_present_flag = gb.get_bits1() as i32;
    if sps.vcl_hrd_parameters_present_flag != 0 && decode_hrd_parameters(gb, sps) < 0 {
        return AVERROR_INVALIDDATA;
    }
    if sps.nal_hrd_parameters_present_flag != 0 || sps.vcl_hrd_parameters_present_flag != 0 {
        let _ = gb.get_bits1(); // low_delay_hrd_flag
    }
    sps.pic_struct_present_flag = gb.get_bits1() as i32;
    if gb.bits_left() == 0 {
        return 0;
    }
    sps.bitstream_restriction_flag = gb.get_bits1() as i32;
    if sps.bitstream_restriction_flag != 0 {
        let _ = gb.get_bits1(); // motion_vectors_over_pic_boundaries_flag
        let _ = get_ue_golomb_31(gb); // max_bytes_per_pic_denom
        let _ = get_ue_golomb_31(gb); // max_bits_per_mb_denom
        let _ = get_ue_golomb_31(gb); // log2_max_mv_length_horizontal
        let _ = get_ue_golomb_31(gb); // log2_max_mv_length_vertical
        sps.num_reorder_frames = get_ue_golomb_31(gb);
        sps.max_dec_frame_buffering = get_ue_golomb_31(gb);

        if gb.bits_left() < 0 {
            sps.num_reorder_frames = 0;
            sps.bitstream_restriction_flag = 0;
        }

        if sps.num_reorder_frames as u32 > 16 {
            sps.num_reorder_frames = 16;
            return AVERROR_INVALIDDATA;
        }
    }
    0
}

/// `decode_scaling_list` (`libavcodec/h264_ps.c`).
fn decode_scaling_list(
    gb: &mut GetBitContext,
    factors: &mut [u8],
    size: usize,
    jvt_list: &[u8],
    fallback_list: &[u8],
    mask: &mut u16,
    pos: u32,
) -> i32 {
    let mut last: i32 = 8;
    let mut next: i32 = 8;
    let scan: &[u8] = if size == 16 { &ZIGZAG_SCAN } else { &ZIGZAG_DIRECT };
    let seq_scaling_list_present_flag = gb.get_bits1();
    *mask |= (seq_scaling_list_present_flag as u16) << pos;
    if seq_scaling_list_present_flag == 0 {
        // matrix not written, we use the predicted one
        factors.copy_from_slice(&fallback_list[..size]);
    } else {
        for i in 0..size {
            if next != 0 {
                let v = match get_se_golomb(gb) {
                    Ok(v) => v,
                    Err(e) => e,
                };
                if v < -128 || v > 127 {
                    return AVERROR_INVALIDDATA;
                }
                next = (last + v) & 0xff;
            }
            if i == 0 && next == 0 {
                // matrix not written, we use the preset one
                factors.copy_from_slice(&jvt_list[..size]);
                break;
            }
            last = if next != 0 { next } else { last };
            factors[scan[i] as usize] = last as u8;
        }
    }
    0
}

/// `decode_scaling_matrices` (`libavcodec/h264_ps.c`).
#[allow(clippy::too_many_arguments)]
fn decode_scaling_matrices(
    gb: &mut GetBitContext,
    sps: &Sps,
    pps: Option<&Pps>,
    is_sps: i32,
    present_flag: u32,
    mask: &mut u16,
    scaling_matrix4: &mut [[u8; 16]; 6],
    scaling_matrix8: &mut [[u8; 64]; 6],
) -> i32 {
    let fallback_sps = is_sps == 0 && sps.scaling_matrix_present != 0;
    let fallback: [&[u8]; 4] = [
        if fallback_sps {
            &sps.scaling_matrix4[0]
        } else {
            &DEFAULT_SCALING4[0]
        },
        if fallback_sps {
            &sps.scaling_matrix4[3]
        } else {
            &DEFAULT_SCALING4[1]
        },
        if fallback_sps {
            &sps.scaling_matrix8[0]
        } else {
            &DEFAULT_SCALING8[0]
        },
        if fallback_sps {
            &sps.scaling_matrix8[3]
        } else {
            &DEFAULT_SCALING8[1]
        },
    ];
    let mut ret: i32 = 0;
    *mask = 0;
    if present_flag != 0 {
        // The C passes the same arrays as both the destination and the
        // prediction source (the previous list, just written). Copy each
        // prediction to a local right after its list is decoded so Rust's
        // borrow checker sees disjoint borrows.
        ret |= decode_scaling_list(
            gb,
            &mut scaling_matrix4[0],
            16,
            &DEFAULT_SCALING4[0],
            fallback[0],
            mask,
            0,
        );
        let pred = scaling_matrix4[0];
        ret |= decode_scaling_list(
            gb,
            &mut scaling_matrix4[1],
            16,
            &DEFAULT_SCALING4[0],
            &pred,
            mask,
            1,
        );
        let pred = scaling_matrix4[1];
        ret |= decode_scaling_list(
            gb,
            &mut scaling_matrix4[2],
            16,
            &DEFAULT_SCALING4[0],
            &pred,
            mask,
            2,
        );
        ret |= decode_scaling_list(
            gb,
            &mut scaling_matrix4[3],
            16,
            &DEFAULT_SCALING4[1],
            fallback[1],
            mask,
            3,
        );
        let pred = scaling_matrix4[3];
        ret |= decode_scaling_list(
            gb,
            &mut scaling_matrix4[4],
            16,
            &DEFAULT_SCALING4[1],
            &pred,
            mask,
            4,
        );
        let pred = scaling_matrix4[4];
        ret |= decode_scaling_list(
            gb,
            &mut scaling_matrix4[5],
            16,
            &DEFAULT_SCALING4[1],
            &pred,
            mask,
            5,
        );
        if is_sps != 0 || pps.is_some_and(|p| p.transform_8x8_mode != 0) {
            ret |= decode_scaling_list(
                gb,
                &mut scaling_matrix8[0],
                64,
                &DEFAULT_SCALING8[0],
                fallback[2],
                mask,
                6,
            );
            let pred0 = scaling_matrix8[0];
            ret |= decode_scaling_list(
                gb,
                &mut scaling_matrix8[3],
                64,
                &DEFAULT_SCALING8[1],
                fallback[3],
                mask,
                7,
            );
            let pred3 = scaling_matrix8[3];
            if sps.chroma_format_idc == 3 {
                ret |= decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[1],
                    64,
                    &DEFAULT_SCALING8[0],
                    &pred0,
                    mask,
                    8,
                );
                let pred1 = scaling_matrix8[1];
                ret |= decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[4],
                    64,
                    &DEFAULT_SCALING8[1],
                    &pred3,
                    mask,
                    9,
                );
                let pred4 = scaling_matrix8[4];
                ret |= decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[2],
                    64,
                    &DEFAULT_SCALING8[0],
                    &pred1,
                    mask,
                    10,
                );
                ret |= decode_scaling_list(
                    gb,
                    &mut scaling_matrix8[5],
                    64,
                    &DEFAULT_SCALING8[1],
                    &pred4,
                    mask,
                    11,
                );
            }
        }
        if ret == 0 {
            ret = is_sps;
        }
    }
    ret
}

/// `ff_h264_ps_uninit` (`libavcodec/h264_ps.c`).
fn ff_h264_ps_uninit(ps: &mut H264ParamSets) {
    for entry in ps.sps_list.iter_mut() {
        *entry = None;
    }
    for entry in ps.pps_list.iter_mut() {
        *entry = None;
    }
    ps.pps = None;
    ps.sps = None;
}

/// `ff_h264_decode_seq_parameter_set` (`libavcodec/h264_ps.c`).
fn ff_h264_decode_seq_parameter_set(
    gb: &mut GetBitContext,
    avctx: &AVCodecContext,
    ps: &mut H264ParamSets,
    ignore_truncation: i32,
) -> i32 {
    let mut sps = Sps::default();

    sps.data_size = gb.get_bits_bytesize(true) as usize;
    if sps.data_size > sps.data.len() {
        sps.data_size = sps.data.len();
    }
    let n = sps.data_size.min(gb.buffer().len());
    sps.data[..n].copy_from_slice(&gb.buffer()[..n]);

    // Re-add the removed stop bit (may be used by hwaccels). The C checks
    // `!(gb->size_in_bits & 7)`; GetBitContext only exposes byte lengths, so
    // the check is always true here (see module docs, Documented limits).
    if sps.data_size < sps.data.len() {
        sps.data[sps.data_size] = 0x80;
        sps.data_size += 1;
    }

    let profile_idc = gb.get_bits(8) as i32;
    let mut constraint_set_flags: i32 = 0;
    constraint_set_flags |= (gb.get_bits1() as i32) << 0;
    constraint_set_flags |= (gb.get_bits1() as i32) << 1;
    constraint_set_flags |= (gb.get_bits1() as i32) << 2;
    constraint_set_flags |= (gb.get_bits1() as i32) << 3;
    constraint_set_flags |= (gb.get_bits1() as i32) << 4;
    constraint_set_flags |= (gb.get_bits1() as i32) << 5;
    gb.skip_bits(2); // reserved_zero_2bits
    let level_idc = gb.get_bits(8) as i32;
    let sps_id = get_ue_golomb_31(gb);

    if sps_id as u32 >= MAX_SPS_COUNT as u32 {
        return AVERROR_INVALIDDATA;
    }

    sps.sps_id = sps_id as u32;
    sps.time_offset_length = 24;
    sps.profile_idc = profile_idc;
    sps.constraint_set_flags = constraint_set_flags;
    sps.level_idc = level_idc;
    sps.vui.video_full_range_flag = -1;

    for m in sps.scaling_matrix4.iter_mut() {
        m.fill(16);
    }
    for m in sps.scaling_matrix8.iter_mut() {
        m.fill(16);
    }
    sps.scaling_matrix_present = 0;
    sps.vui.matrix_coeffs = 2; // AVCOL_SPC_UNSPECIFIED

    if matches!(
        sps.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 144
    ) {
        sps.chroma_format_idc = get_ue_golomb_31(gb);
        if sps.chroma_format_idc as u32 > 3 {
            return AVERROR_INVALIDDATA;
        } else if sps.chroma_format_idc == 3 {
            sps.residual_color_transform_flag = gb.get_bits1() as i32;
            if sps.residual_color_transform_flag != 0 {
                return AVERROR_INVALIDDATA;
            }
        }
        sps.bit_depth_luma = get_ue_golomb_31(gb).wrapping_add(8);
        sps.bit_depth_chroma = get_ue_golomb_31(gb).wrapping_add(8);
        if sps.bit_depth_chroma != sps.bit_depth_luma {
            return AVERROR_INVALIDDATA;
        }
        if !(8..=14).contains(&sps.bit_depth_luma)
            || !(8..=14).contains(&sps.bit_depth_chroma)
        {
            return AVERROR_INVALIDDATA;
        }
        sps.transform_bypass = gb.get_bits1() as i32;
        // Copy the scaling matrices out / in: decode_scaling_matrices takes
        // them as separate pointers (the C writes through them into the SPS).
        let present_flag = gb.get_bits1();
        let mut sm4 = sps.scaling_matrix4;
        let mut sm8 = sps.scaling_matrix8;
        let mut mask = sps.scaling_matrix_present_mask;
        let scaling_ret = decode_scaling_matrices(
            gb, &sps, None, 1, present_flag, &mut mask, &mut sm4, &mut sm8,
        );
        sps.scaling_matrix4 = sm4;
        sps.scaling_matrix8 = sm8;
        sps.scaling_matrix_present_mask = mask;
        if scaling_ret < 0 {
            return AVERROR_INVALIDDATA;
        }
        sps.scaling_matrix_present |= scaling_ret;
    } else {
        sps.chroma_format_idc = 1;
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
    }

    let log2_max_frame_num_minus4 = get_ue_golomb_31(gb);
    if log2_max_frame_num_minus4 < MIN_LOG2_MAX_FRAME_NUM - 4
        || log2_max_frame_num_minus4 > MAX_LOG2_MAX_FRAME_NUM - 4
    {
        return AVERROR_INVALIDDATA;
    }
    sps.log2_max_frame_num = log2_max_frame_num_minus4 + 4;

    sps.poc_type = get_ue_golomb_31(gb);

    if sps.poc_type == 0 {
        let t = get_ue_golomb_31(gb);
        if t > 12 {
            return AVERROR_INVALIDDATA;
        }
        sps.log2_max_poc_lsb = t + 4;
    } else if sps.poc_type == 1 {
        sps.delta_pic_order_always_zero_flag = gb.get_bits1() as i32;
        sps.offset_for_non_ref_pic = get_se_golomb_long(gb);
        sps.offset_for_top_to_bottom_field = get_se_golomb_long(gb);

        if sps.offset_for_non_ref_pic == i32::MIN
            || sps.offset_for_top_to_bottom_field == i32::MIN
        {
            return AVERROR_INVALIDDATA;
        }

        let poc_cycle_length = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        if poc_cycle_length as u32 >= sps.offset_for_ref_frame.len() as u32 {
            return AVERROR_INVALIDDATA;
        }
        sps.poc_cycle_length = poc_cycle_length;

        for i in 0..sps.poc_cycle_length as usize {
            sps.offset_for_ref_frame[i] = get_se_golomb_long(gb);
            if sps.offset_for_ref_frame[i] == i32::MIN {
                return AVERROR_INVALIDDATA;
            }
        }
    } else if sps.poc_type != 2 {
        return AVERROR_INVALIDDATA;
    }

    sps.ref_frame_count = get_ue_golomb_31(gb);
    if avctx.codec_tag() == rustmpeg_util::mktag(b'S', b'M', b'V', b'2') as u32 {
        sps.ref_frame_count = sps.ref_frame_count.max(2);
    }
    if sps.ref_frame_count > H264_MAX_DPB_FRAMES {
        return AVERROR_INVALIDDATA;
    }
    sps.gaps_in_frame_num_allowed_flag = gb.get_bits1() as i32;
    sps.mb_width = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1);
    sps.mb_height = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1);

    sps.frame_mbs_only_flag = gb.get_bits1() as i32;

    if sps.mb_height as u32 >= (i32::MAX as u32) / 2 {
        return AVERROR_INVALIDDATA;
    }
    sps.mb_height = sps.mb_height.wrapping_mul(2 - sps.frame_mbs_only_flag);

    if sps.frame_mbs_only_flag == 0 {
        sps.mb_aff = gb.get_bits1() as i32;
    } else {
        sps.mb_aff = 0;
    }

    if sps.mb_width as u32 >= (i32::MAX as u32) / 16
        || sps.mb_height as u32 >= (i32::MAX as u32) / 16
        || av_image_check_size(
            (16 * sps.mb_width) as u32,
            (16 * sps.mb_height) as u32,
        ) < 0
    {
        return AVERROR_INVALIDDATA;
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
            sps.crop_left = 0;
            sps.crop_right = 0;
            sps.crop_top = 0;
            sps.crop_bottom = 0;
        } else {
            let vsub = i32::from(sps.chroma_format_idc == 1);
            let hsub = i32::from(sps.chroma_format_idc == 1 || sps.chroma_format_idc == 2);
            let step_x = 1 << hsub;
            let step_y = (2 - sps.frame_mbs_only_flag) << vsub;

            if crop_left > (i32::MAX as u32) / 4 / step_x as u32
                || crop_right > (i32::MAX as u32) / 4 / step_x as u32
                || crop_top > (i32::MAX as u32) / 4 / step_y as u32
                || crop_bottom > (i32::MAX as u32) / 4 / step_y as u32
                || crop_left.wrapping_add(crop_right).wrapping_mul(step_x as u32)
                    >= width as u32
                || crop_top.wrapping_add(crop_bottom).wrapping_mul(step_y as u32)
                    >= height as u32
            {
                return AVERROR_INVALIDDATA;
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

    // Default unspecified SAR so ff_set_sar() gets {0,1} when VUI is absent.
    sps.vui.sar = AVRational::new(0, 1);

    sps.vui_parameters_present_flag = gb.get_bits1() as i32;
    if sps.vui_parameters_present_flag != 0 {
        let vui_ret = decode_vui_parameters(gb, &mut sps);
        if vui_ret < 0 {
            return AVERROR_INVALIDDATA;
        }
    }

    if gb.bits_left() < 0 {
        if ignore_truncation == 0 {
            return AVERROR_INVALIDDATA;
        }
    }

    // If the maximum delay is not stored in the SPS, derive it from the level.
    if sps.bitstream_restriction_flag == 0
        && (sps.ref_frame_count != 0
            || i64::from(avctx.strict_std_compliance()) >= FF_COMPLIANCE_STRICT)
    {
        sps.num_reorder_frames = H264_MAX_DPB_FRAMES - 1;
        for (level, max_dpb_mbs) in LEVEL_MAX_DPB_MBS {
            if level == sps.level_idc {
                let mb_size = sps.mb_width.wrapping_mul(sps.mb_height);
                let v = if mb_size != 0 { max_dpb_mbs / mb_size } else { 0 };
                sps.num_reorder_frames = v.min(sps.num_reorder_frames);
                break;
            }
        }
    }

    // Check if this is a repeat of an already parsed SPS, then keep the
    // original one; otherwise drop all PPSes that depend on it.
    let sps_id = sps.sps_id as usize;
    if let Some(old) = &ps.sps_list[sps_id] {
        if **old == sps {
            // av_refstruct_unref(&sps): drop the new one
        } else {
            ps.sps_list[sps_id] = Some(Arc::new(sps));
        }
    } else {
        ps.sps_list[sps_id] = Some(Arc::new(sps));
    }
    0
}

/// `more_rbsp_data_in_pps` (`libavcodec/h264_ps.c`).
fn more_rbsp_data_in_pps(sps: &Sps) -> bool {
    let profile_idc = sps.profile_idc;
    if matches!(profile_idc, 66 | 77 | 88) && (sps.constraint_set_flags & 7) != 0 {
        return false;
    }
    true
}

/// `ff_h264_decode_picture_parameter_set` (`libavcodec/h264_ps.c`).
/// `avctx` is only used by the C `av_log` / `avpriv_report_missing_feature`
/// calls (dropped here).
fn ff_h264_decode_picture_parameter_set(
    gb: &mut GetBitContext,
    _avctx: &AVCodecContext,
    ps: &mut H264ParamSets,
    bit_length: i32,
) -> i32 {
    let pps_id = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;

    if pps_id >= MAX_PPS_COUNT as u32 {
        return AVERROR_INVALIDDATA;
    }

    let mut pps = Pps::default();

    pps.data_size = gb.get_bits_bytesize(true) as usize;
    if pps.data_size > pps.data.len() {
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
    pps.sps_id = get_ue_golomb_31(gb) as u32;
    if pps.sps_id >= MAX_SPS_COUNT as u32 || ps.sps_list[pps.sps_id as usize].is_none() {
        return AVERROR_INVALIDDATA;
    }
    let sps = Arc::clone(ps.sps_list[pps.sps_id as usize].as_ref().unwrap());
    pps.sps = Some(Arc::clone(&sps));

    if sps.bit_depth_luma > 14 {
        return AVERROR_INVALIDDATA;
    } else if sps.bit_depth_luma == 11 || sps.bit_depth_luma == 13 {
        return AVERROR_PATCHWELCOME;
    }

    pps.cabac = gb.get_bits1() as i32;
    pps.pic_order_present = gb.get_bits1() as i32;
    pps.slice_group_count = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1);
    if pps.slice_group_count > 1 {
        pps.mb_slice_group_map_type = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        return AVERROR_PATCHWELCOME;
    }
    pps.ref_count[0] = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1) as u32;
    pps.ref_count[1] = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA).wrapping_add(1) as u32;
    if pps.ref_count[0].wrapping_sub(1) > 32 - 1 || pps.ref_count[1].wrapping_sub(1) > 32 - 1 {
        return AVERROR_INVALIDDATA;
    }

    let qp_bd_offset = 6 * (sps.bit_depth_luma - 8);

    pps.weighted_pred = gb.get_bits1() as i32;
    pps.weighted_bipred_idc = gb.get_bits(2) as i32;
    pps.init_qp = get_se_golomb(gb)
        .unwrap_or(AVERROR_INVALIDDATA)
        .wrapping_add(26)
        .wrapping_add(qp_bd_offset);
    pps.init_qs = get_se_golomb(gb)
        .unwrap_or(AVERROR_INVALIDDATA)
        .wrapping_add(26)
        .wrapping_add(qp_bd_offset);
    pps.chroma_qp_index_offset[0] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
    if pps.chroma_qp_index_offset[0] < -12 || pps.chroma_qp_index_offset[0] > 12 {
        return AVERROR_INVALIDDATA;
    }

    pps.deblocking_filter_parameters_present = gb.get_bits1() as i32;
    pps.constrained_intra_pred = gb.get_bits1() as i32;
    pps.redundant_pic_cnt_present = gb.get_bits1() as i32;

    pps.transform_8x8_mode = 0;
    pps.scaling_matrix4.copy_from_slice(&sps.scaling_matrix4);
    pps.scaling_matrix8.copy_from_slice(&sps.scaling_matrix8);

    let bits_left = bit_length - gb.get_bits_count();
    if bits_left > 0 && more_rbsp_data_in_pps(&sps) {
        pps.transform_8x8_mode = gb.get_bits1() as i32;
        pps.pic_scaling_matrix_present_flag = gb.get_bits1() as i32;
        // Copy the scaling matrices out / in (see the SPS path).
        let present_flag = pps.pic_scaling_matrix_present_flag as u32;
        let mut sm4 = pps.scaling_matrix4;
        let mut sm8 = pps.scaling_matrix8;
        let mut mask = pps.pic_scaling_matrix_present_mask;
        let scaling_ret = decode_scaling_matrices(
            gb,
            &sps,
            Some(&pps),
            0,
            present_flag,
            &mut mask,
            &mut sm4,
            &mut sm8,
        );
        pps.scaling_matrix4 = sm4;
        pps.scaling_matrix8 = sm8;
        pps.pic_scaling_matrix_present_mask = mask;
        if scaling_ret < 0 {
            return AVERROR_INVALIDDATA;
        }
        // second_chroma_qp_index_offset
        pps.chroma_qp_index_offset[1] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        if pps.chroma_qp_index_offset[1] < -12 || pps.chroma_qp_index_offset[1] > 12 {
            return AVERROR_INVALIDDATA;
        }
    } else {
        pps.chroma_qp_index_offset[1] = pps.chroma_qp_index_offset[0];
    }

    // build_qp_table / init_dequant_tables are not ported: they consume no
    // bits and no field they write is read by the parser.
    if pps.chroma_qp_index_offset[0] != pps.chroma_qp_index_offset[1] {
        pps.chroma_qp_diff = 1;
    }

    ps.pps_list[pps_id as usize] = Some(Arc::new(pps));
    0
}

/// `ff_h264_get_profile` (`libavcodec/h264_ps.c`).
fn ff_h264_get_profile(sps: &Sps) -> i32 {
    let mut profile = sps.profile_idc;
    match sps.profile_idc {
        66 => {
            // AV_PROFILE_H264_BASELINE: constraint_set1_flag
            if sps.constraint_set_flags & (1 << 1) != 0 {
                profile |= 1 << 9; // AV_PROFILE_H264_CONSTRAINED
            }
        }
        110 | 122 | 244 => {
            // HIGH_10 / HIGH_422 / HIGH_444_PREDICTIVE: constraint_set3_flag
            if sps.constraint_set_flags & (1 << 3) != 0 {
                profile |= 1 << 11; // AV_PROFILE_H264_INTRA
            }
        }
        _ => {}
    }
    profile
}

/// `av_image_check_size` (`libavutil/imgutils.c`, the `AV_PIX_FMT_NONE`
/// path of `av_image_check_size2`).
fn av_image_check_size(w: u32, h: u32) -> i32 {
    let mut stride: i64 = 8i64 * i64::from(w);
    stride += 128 * 8;
    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i32::MAX as i64
        || stride.wrapping_mul(i64::from(h) + 128) >= i32::MAX as i64
    {
        return averror(22); // AVERROR(EINVAL)
    }
    0
}

// ============================================================================
// h2645_parse.c
// ============================================================================

/// `MAX_MBPAIR_SIZE` (`libavcodec/h2645_parse.h`).
const MAX_MBPAIR_SIZE: i64 = 256 * 1024;

/// `H2645_FLAG_*` (`libavcodec/h2645_parse.h`).
const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;
const H2645_FLAG_USE_REF: i32 = 1 << 2;

/// `get_nalsize` (`libavcodec/h2645_parse.h`).
fn get_nalsize(
    nal_length_size: i32,
    buf: &[u8],
    buf_size: i32,
    buf_index: &mut i32,
) -> i32 {
    if *buf_index >= buf_size - nal_length_size {
        // the end of the buffer is reached, refill it
        return AVERROR_INVALIDDATA;
    }
    let mut nalsize: u32 = 0;
    for _ in 0..nal_length_size {
        nalsize = nalsize.wrapping_shl(8) | u32::from(byte_at(buf, *buf_index));
        *buf_index += 1;
    }
    if nalsize == 0 || nalsize > (buf_size - *buf_index) as u32 {
        return AVERROR_INVALIDDATA;
    }
    nalsize as i32
}

/// `find_next_start_code` (`libavcodec/h2645_parse.c`).
fn find_next_start_code(buf: &[u8], next_avc: usize) -> usize {
    let mut i: usize = 0;
    if 3 >= next_avc {
        return next_avc;
    }
    while i + 3 < next_avc {
        if byte_at(buf, i as i32) == 0
            && byte_at(buf, i as i32 + 1) == 0
            && byte_at(buf, i as i32 + 2) == 1
        {
            break;
        }
        i += 1;
    }
    i + 3
}

/// `get_bit_length` (`libavcodec/h2645_parse.c`).
fn get_bit_length(nal: &H2645Nal, min_size: i32, skip_trailing_zeros: i32) -> i32 {
    let mut size = nal.size;
    let mut trailing_padding: i32 = 0;

    while skip_trailing_zeros != 0 && size > 0 && nal.data[(size - 1) as usize] == 0 {
        size -= 1;
    }

    if size == 0 {
        return 0;
    }

    if size <= min_size {
        if nal.size < min_size {
            return AVERROR_INVALIDDATA;
        }
        size = min_size;
    } else {
        let v = nal.data[(size - 1) as usize];
        // remove the stop bit and following trailing zeros, or nothing for
        // damaged bitstreams
        if v != 0 {
            trailing_padding = v.trailing_zeros() as i32 + 1;
        }
    }

    if size > i32::MAX / 8 {
        return averror(34); // AVERROR(ERANGE)
    }
    size *= 8;
    size - trailing_padding
}

/// `h264_parse_nal_header` (`libavcodec/h2645_parse.c`). Returns
/// `(ref_idc, type)`; the caller stores them (the C writes through `nal`).
fn h264_parse_nal_header(gb: &mut GetBitContext) -> Result<(i32, i32), i32> {
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let ref_idc = gb.get_bits(2) as i32;
    let nal_type = gb.get_bits(5) as i32;
    Ok((ref_idc, nal_type))
}

/// `alloc_rbsp_buffer` (`libavcodec/h2645_parse.c`).
fn alloc_rbsp_buffer(rbsp: &mut H2645Rbsp, size: usize, _use_ref: bool) -> i32 {
    let min_size = size;
    if size > i32::MAX as usize - AV_INPUT_BUFFER_PADDING_SIZE {
        return averror(12); // AVERROR(ENOMEM)
    }
    let mut size = size + AV_INPUT_BUFFER_PADDING_SIZE;
    if rbsp.rbsp_buffer_alloc_size as usize >= size {
        let need = min_size + AV_INPUT_BUFFER_PADDING_SIZE;
        if rbsp.rbsp_buffer.len() < need {
            rbsp.rbsp_buffer.resize(need, 0);
        }
        for b in &mut rbsp.rbsp_buffer[min_size..need] {
            *b = 0;
        }
        return 0;
    }
    size = size.saturating_add(size / 16).saturating_add(32).min(i32::MAX as usize);
    rbsp.rbsp_buffer = vec![0u8; size];
    rbsp.rbsp_buffer_alloc_size = size as i32;
    0
}

/// `ff_h2645_extract_rbsp` (`libavcodec/h2645_parse.c`).
fn ff_h2645_extract_rbsp(
    src: &[u8],
    length: i32,
    rbsp: &mut H2645Rbsp,
    nal: &mut H2645Nal,
    small_padding: i32,
) -> i32 {
    let mut len = length;
    nal.skipped_bytes = 0;
    let mut i: i32 = 0;

    // HAVE_FAST_UNALIGNED && HAVE_FAST_64BIT scan (the C reads 8 bytes at a
    // time; out-of-range bytes read as the zero padding). The C is
    // `for (i = 0; i + 1 < length; i += 9)`: the `i += 9` runs EVERY
    // iteration; the zero-hit path additionally does `i -= 7` (net +2).
    'scan: while i + 1 < len {
        let x = read_u64_ne(src, i);
        if (!x & x.wrapping_sub(0x0100_0100_0100_0101)) & 0x8000_8000_8000_8080 != 0 {
            // FIND_FIRST_ZERO
            if i > 0 && byte_at(src, i) == 0 {
                i -= 1;
            }
            while byte_at(src, i) != 0 {
                i += 1;
            }
            // STARTCODE_TEST
            if i + 2 < len
                && byte_at(src, i + 1) == 0
                && (byte_at(src, i + 2) == 3 || byte_at(src, i + 2) == 1)
            {
                if byte_at(src, i + 2) == 1 {
                    // startcode, so we must be past the end
                    len = i;
                }
                break 'scan;
            }
            i -= 7;
        }
        i += 9;
    }

    if i >= len - 1 && small_padding != 0 {
        // no escaped 0
        let n = len.max(0) as usize;
        let n = n.min(src.len());
        nal.data = src[..n].to_vec();
        nal.raw_data = src[..n].to_vec();
        nal.size = len;
        nal.raw_size = len;
        return len;
    } else if i > len {
        i = len;
    }

    let len_usize = len.max(0) as usize;
    let src_len = src.len();
    let dst_start = rbsp.rbsp_buffer_size.max(0) as usize;
    let need = dst_start + len_usize + AV_INPUT_BUFFER_PADDING_SIZE;
    if rbsp.rbsp_buffer.len() < need {
        rbsp.rbsp_buffer.resize(need, 0);
    }
    let mut di = i.max(0) as usize;
    let mut si = i.max(0) as usize;
    for k in 0..i.max(0) as usize {
        rbsp.rbsp_buffer[dst_start + k] = byte_at(src, k as i32);
    }
    // C: `goto nsc` skips the trailing `while (si < length)` copy.
    let mut nsc = false;
    'slow: while si + 2 < len_usize {
        if byte_at(src, (si + 2) as i32) > 3 {
            rbsp.rbsp_buffer[dst_start + di] = byte_at(src, si as i32);
            di += 1;
            si += 1;
            rbsp.rbsp_buffer[dst_start + di] = byte_at(src, si as i32);
            di += 1;
            si += 1;
        } else if byte_at(src, si as i32) == 0
            && byte_at(src, (si + 1) as i32) == 0
            && byte_at(src, (si + 2) as i32) != 0
        {
            if byte_at(src, (si + 2) as i32) == 3 {
                // escape
                rbsp.rbsp_buffer[dst_start + di] = 0;
                di += 1;
                rbsp.rbsp_buffer[dst_start + di] = 0;
                di += 1;
                si += 3;
                // nal->skipped_bytes_pos is NULL in the parser: the
                // skipped_bytes bookkeeping is skipped (C behavior).
                continue;
            } else {
                // next start code
                nsc = true;
                break 'slow;
            }
        }
        rbsp.rbsp_buffer[dst_start + di] = byte_at(src, si as i32);
        di += 1;
        si += 1;
    }
    if !nsc {
        while si < len_usize {
            rbsp.rbsp_buffer[dst_start + di] = byte_at(src, si as i32);
            di += 1;
            si += 1;
        }
    }

    // nsc:
    for b in &mut rbsp.rbsp_buffer[dst_start + di..dst_start + di + AV_INPUT_BUFFER_PADDING_SIZE] {
        *b = 0;
    }
    nal.data = rbsp.rbsp_buffer[dst_start..dst_start + di].to_vec();
    nal.size = di as i32;
    nal.raw_data = src[..si.min(src_len)].to_vec();
    nal.raw_size = si as i32;
    rbsp.rbsp_buffer_size += si as i32;
    si as i32
}

/// `u64` native-endian read with zero padding (the C `AV_RN64`).
fn read_u64_ne(buf: &[u8], i: i32) -> u64 {
    let mut w = [0u8; 8];
    for (k, b) in w.iter_mut().enumerate() {
        *b = byte_at(buf, i + k as i32);
    }
    u64::from_ne_bytes(w)
}

/// `read_be32` with zero padding (the C `AV_RB32` / `bytestream2_peek_be32`).
fn read_be32(buf: &[u8]) -> u32 {
    let mut v: u32 = 0;
    for k in 0..4 {
        v = (v << 8) | u32::from(buf.get(k).copied().unwrap_or(0));
    }
    v
}

/// `AV_RB16(p)` with zero padding.
fn be16_at(buf: &[u8], pos: usize) -> u16 {
    u16::from_be_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
    ])
}

/// `MKBETAG(a, b, c, d)` (big-endian fourcc).
const fn mktag_be(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
}

// ============================================================================
// Minimal GetByteContext (bytestream.h) for the SEI / extradata paths
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn peek_byte(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }

    fn get_byte(&mut self) -> u8 {
        let b = self.peek_byte();
        self.pos += 1;
        b
    }

    fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    /// `bytestream2_get_be16u`.
    fn get_be16(&mut self) -> u16 {
        let v = be16_at(self.buf, self.pos);
        self.pos += 2;
        v
    }

    /// `bytestream2_get_be32u`.
    fn get_be32(&mut self) -> u32 {
        let mut v: u32 = 0;
        for k in 0..4 {
            v = (v << 8) | u32::from(self.buf.get(self.pos + k).copied().unwrap_or(0));
        }
        self.pos += 4;
        v
    }

    /// `bytestream2_peek_be16`.
    fn peek_be16(&self) -> u16 {
        be16_at(self.buf, self.pos)
    }

    /// `bytestream2_peek_be24`.
    fn peek_be24(&self) -> u32 {
        let mut v: u32 = 0;
        for k in 0..3 {
            v = (v << 8) | u32::from(self.buf.get(self.pos + k).copied().unwrap_or(0));
        }
        v
    }

    /// `bytestream2_peek_ne16` (native-endian 16-bit peek).
    fn peek_ne16(&self) -> i32 {
        let b0 = self.buf.get(self.pos).copied().unwrap_or(0);
        let b1 = self.buf.get(self.pos + 1).copied().unwrap_or(0);
        i32::from(u16::from_ne_bytes([b0, b1]))
    }

    /// The next `n` bytes (clamped to the slice end).
    fn slice(&self, n: usize) -> &'a [u8] {
        let start = self.pos.min(self.buf.len());
        let end = (self.pos + n).min(self.buf.len());
        &self.buf[start..end]
    }
}

// ============================================================================
// h2645_parse.c: ff_h2645_packet_split
// ============================================================================

/// `ff_h2645_packet_split` (`libavcodec/h2645_parse.c`), H.264 path.
fn ff_h2645_packet_split(
    pkt: &mut H2645Packet,
    buf: &[u8],
    length: i32,
    nal_length_size: i32,
    flags: i32,
) -> i32 {
    let mut pos: usize = 0;
    let mut next_avc: i32 = if flags & H2645_FLAG_IS_NALFF != 0 {
        0
    } else {
        length
    };
    let padding: i64 = if flags & H2645_FLAG_SMALL_PADDING != 0 {
        0
    } else {
        MAX_MBPAIR_SIZE
    };
    let total = i64::from(length).saturating_add(padding).max(0) as usize;
    if alloc_rbsp_buffer(&mut pkt.rbsp, total, flags & H2645_FLAG_USE_REF != 0) < 0 {
        return averror(12); // AVERROR(ENOMEM)
    }
    pkt.rbsp.rbsp_buffer_size = 0;
    pkt.nals.clear();

    let len = length.max(0) as usize;
    let len = len.min(buf.len());
    while len.saturating_sub(pos) >= 4 {
        let extract_length: i32;
        let mut skip_trailing_zeros: i32 = 1;

        if pos == next_avc.max(0) as usize {
            let mut i: i32 = 0;
            extract_length = get_nalsize(
                nal_length_size,
                &buf[pos..],
                (len - pos) as i32,
                &mut i,
            );
            if extract_length < 0 {
                return extract_length;
            }
            pos += nal_length_size.max(0) as usize;
            next_avc = pos as i32 + extract_length;
        } else {
            if pos as i32 > next_avc {
                // av_log(AV_LOG_WARNING, "Exceeded next NALFF position, re-syncing.\n")
            }
            // search start code
            let buf_index = find_next_start_code(
                &buf[pos..],
                next_avc.saturating_sub(pos as i32).max(0) as usize,
            );
            pos += buf_index;

            if pos >= len {
                if !pkt.nals.is_empty() {
                    // No more start codes: we discarded some irrelevant
                    // bytes at the end of the packet.
                    return 0;
                }
                // av_log(AV_LOG_ERROR, "No start code is found.\n")
                return AVERROR_INVALIDDATA;
            }

            extract_length = ((len - pos) as i32).min(next_avc - pos as i32);

            if pos as i32 >= next_avc {
                // skip to the start of the next NAL
                pos = next_avc.max(0) as usize;
                continue;
            }
        }

        let mut nal = H2645Nal::default();
        let consumed = ff_h2645_extract_rbsp(
            &buf[pos..],
            extract_length,
            &mut pkt.rbsp,
            &mut nal,
            flags & H2645_FLAG_SMALL_PADDING,
        );
        if consumed < 0 {
            return consumed;
        }
        pos += consumed.max(0) as usize;

        // see commit 3566042a0
        if len.saturating_sub(pos) >= 4 && read_be32(&buf[pos..]) == 0x0000_01E0 {
            skip_trailing_zeros = 0;
        }

        nal.size_bits = get_bit_length(&nal, 1, skip_trailing_zeros);

        if nal.size <= 0 || nal.size_bits <= 0 {
            continue;
        }

        // Reset type in case it contains a stale value from a previously
        // parsed NAL
        nal.nal_type = 0;
        let header = {
            let mut gb = GetBitContext::init_get_bits(&nal.data);
            h264_parse_nal_header(&mut gb)
        };
        match header {
            Ok((ref_idc, nal_type)) => {
                nal.ref_idc = ref_idc;
                nal.nal_type = nal_type;
            }
            Err(_) => {
                // av_log(AV_LOG_WARNING, "Failed to parse header of NALU ...")
                continue;
            }
        }
        pkt.nals.push(nal);
    }
    0
}

// ============================================================================
// h264_ps.c: extradata
// ============================================================================

/// `decode_extradata_ps` (`libavcodec/h264_ps.c`).
fn decode_extradata_ps(
    data: &[u8],
    size: i32,
    ps: &mut H264ParamSets,
    is_avc: i32,
    avctx: &AVCodecContext,
) -> i32 {
    let mut pkt = H2645Packet::default();
    let flags = (H2645_FLAG_IS_NALFF * i32::from(is_avc != 0)) | H2645_FLAG_SMALL_PADDING;
    let mut ret: i32;

    ret = ff_h2645_packet_split(&mut pkt, data, size, 2, flags);
    if ret < 0 {
        ret = 0;
        return ret;
    }

    for nal in &pkt.nals {
        match nal.nal_type {
            H264_NAL_SPS => {
                // GetBitContext tmp_gb = nal->gb (index 8, after the NAL
                // header); GetBitContext cannot store the exact SODB bit
                // length, so rebuild from the unescaped bytes (module docs).
                let mut tmp_gb = GetBitContext::init_get_bits(&nal.data);
                tmp_gb.skip_bits(8);
                ret = ff_h264_decode_seq_parameter_set(&mut tmp_gb, avctx, ps, 0);
                if ret >= 0 {
                    continue;
                }
                // SPS decoding failure, trying again with the complete NAL
                if nal.raw_size > 1 {
                    let raw_start = 1usize;
                    let raw_end = (nal.raw_size as usize).min(nal.raw_data.len());
                    if raw_start <= raw_end {
                        let mut tmp_gb2 =
                            GetBitContext::init_get_bits(&nal.raw_data[raw_start..raw_end]);
                        ret = ff_h264_decode_seq_parameter_set(&mut tmp_gb2, avctx, ps, 0);
                        if ret >= 0 {
                            continue;
                        }
                    }
                }
                let mut tmp_gb3 = GetBitContext::init_get_bits(&nal.data);
                tmp_gb3.skip_bits(8);
                ret = ff_h264_decode_seq_parameter_set(&mut tmp_gb3, avctx, ps, 1);
                if ret < 0 {
                    return ret;
                }
            }
            H264_NAL_PPS => {
                let mut tmp_gb = GetBitContext::init_get_bits(&nal.data);
                tmp_gb.skip_bits(8);
                ret = ff_h264_decode_picture_parameter_set(&mut tmp_gb, avctx, ps, nal.size_bits);
                if ret < 0 {
                    return ret;
                }
            }
            _ => {
                // av_log(AV_LOG_VERBOSE, "Ignoring NAL type %d in extradata\n")
            }
        }
    }
    ret
}

/// `decode_extradata_ps_mp4` (`libavcodec/h264_ps.c`).
fn decode_extradata_ps_mp4(
    buf: &[u8],
    buf_size: i32,
    ps: &mut H264ParamSets,
    err_recognition: i32,
    avctx: &AVCodecContext,
) -> i32 {
    let ret = decode_extradata_ps(buf, buf_size, ps, 1, avctx);
    if ret < 0 && (err_recognition as i64) & AV_EF_EXPLODE != 0 {
        return ret;
    }
    if ret < 0 {
        // There are (invalid) samples in the wild with mp4-style extradata,
        // where the parameter sets are stored unescaped (i.e. as RBSP).
        // Try again after escaping it.
        if buf_size / 2 >= (i16::MAX as i32 - AV_INPUT_BUFFER_PADDING_SIZE as i32) / 3 {
            return averror(34); // AVERROR(ERANGE)
        }
        let escaped_buf_size = buf_size as usize * 3 / 2 + AV_INPUT_BUFFER_PADDING_SIZE;
        let mut escaped_buf = vec![0u8; escaped_buf_size];
        let mut gbc = ByteCursor::new(buf);
        let mut pbc: Vec<u8> = Vec::new();
        while gbc.bytes_left() > 0 {
            if gbc.bytes_left() >= 3 && gbc.peek_be24() <= 3 {
                pbc.extend_from_slice(&[0, 0, 3]);
                gbc.skip(2);
            } else {
                pbc.push(gbc.get_byte());
            }
        }
        let escaped_size = pbc.len();
        if escaped_size >= 2 && escaped_size <= escaped_buf.len() {
            escaped_buf[..escaped_size].copy_from_slice(&pbc);
            // AV_WB16(escaped_buf, escaped_buf_size - 2)
            let sz = (escaped_size - 2) as u16;
            escaped_buf[0] = (sz >> 8) as u8;
            escaped_buf[1] = sz as u8;
        }
        // lorex.mp4 decodes ok even with extradata decoding failing
        let _ = decode_extradata_ps(
            &escaped_buf[..escaped_size.min(escaped_buf.len())],
            escaped_size as i32,
            ps,
            1,
            avctx,
        );
    }
    0
}

/// `ff_h264_decode_extradata` (`libavcodec/h264_ps.c`).
fn ff_h264_decode_extradata(
    data: &[u8],
    size: i32,
    ps: &mut H264ParamSets,
    is_avc: &mut i32,
    nal_length_size: &mut i32,
    err_recognition: i32,
    avctx: &AVCodecContext,
) -> i32 {
    if size <= 0 || data.is_empty() {
        return averror(22); // AVERROR(EINVAL)
    }

    if data[0] == 1 {
        *is_avc = 1;
        if size < 7 {
            return AVERROR_INVALIDDATA;
        }
        let mut p: usize = 0;
        // Decode sps from avcC
        let cnt = i32::from(data[5] & 0x1f);
        p += 6;
        for _ in 0..cnt {
            let nalsize = i32::from(be16_at(data, p)) + 2;
            if nalsize > size - p as i32 {
                return AVERROR_INVALIDDATA;
            }
            let end = (p + nalsize.max(0) as usize).min(data.len());
            let ret = decode_extradata_ps_mp4(
                &data[p.min(end)..end],
                nalsize,
                ps,
                err_recognition,
                avctx,
            );
            if ret < 0 {
                return ret;
            }
            p += nalsize.max(0) as usize;
        }
        // Decode pps from avcC
        let cnt = i32::from(data.get(p).copied().unwrap_or(0));
        p += 1;
        for _ in 0..cnt {
            let nalsize = i32::from(be16_at(data, p)) + 2;
            if nalsize > size - p as i32 {
                return AVERROR_INVALIDDATA;
            }
            let end = (p + nalsize.max(0) as usize).min(data.len());
            let ret = decode_extradata_ps_mp4(
                &data[p.min(end)..end],
                nalsize,
                ps,
                err_recognition,
                avctx,
            );
            if ret < 0 {
                return ret;
            }
            p += nalsize.max(0) as usize;
        }
        // Store right nal length size that will be used to parse all other nals
        *nal_length_size = i32::from(data[4] & 0x03) + 1;
    } else {
        *is_avc = 0;
        let ret = decode_extradata_ps(data, size, ps, 0, avctx);
        if ret < 0 {
            return ret;
        }
    }
    size
}

// ============================================================================
// h264_sei.c / h2645_sei.c / itut35.c
// ============================================================================

/// `ff_h2645_sei_reset` (`libavcodec/h2645_sei.c`).
fn ff_h2645_sei_reset(s: &mut H2645Sei) {
    s.unregistered.buf_ref.clear();
    s.unregistered.nb_buf_ref = 0;
    s.itut_t35 = ItutT35Meta::default();
    s.ambient_viewing_environment.present = 0;
    s.mastering_display.present = 0;
    s.content_light.present = 0;
    s.film_grain_characteristics = None;
}

/// `ff_h264_sei_uninit` (`libavcodec/h264_sei.c`).
fn ff_h264_sei_uninit(h: &mut H264SeiContext) {
    h.recovery_point.recovery_frame_cnt = -1;
    h.picture_timing.dpb_output_delay = 0;
    h.picture_timing.cpb_removal_delay = -1;
    h.picture_timing.present = 0;
    h.buffering_period.present = 0;
    h.common.frame_packing.present = 0;
    h.common.display_orientation.present = 0;
    ff_h2645_sei_reset(&mut h.common);
}

/// `ff_h264_sei_process_picture_timing` (`libavcodec/h264_sei.c`).
fn ff_h264_sei_process_picture_timing(h: &mut H264SeiPictureTiming, sps: &Sps) -> i32 {
    let n = h.payload_size_bytes.max(0) as usize;
    let n = n.min(h.payload.len());
    let mut gb = GetBitContext::init_get_bits(&h.payload[..n]);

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
                let tc_idx = h.timecode_cnt as usize;
                h.timecode_cnt += 1;
                h.ct_type |= 1 << gb.get_bits(2);
                gb.skip_bits(1); // nuit_field_based_flag
                let counting_type = gb.get_bits(5);
                let full_timestamp_flag = gb.get_bits(1);
                gb.skip_bits(1); // discontinuity_flag
                let cnt_dropped_flag = gb.get_bits(1);
                if cnt_dropped_flag != 0 && counting_type > 1 && counting_type < 7 {
                    h.timecode[tc_idx].dropframe = 1;
                }
                h.timecode[tc_idx].frame = gb.get_bits(8) as i32; // n_frames
                if full_timestamp_flag != 0 {
                    h.timecode[tc_idx].full = 1;
                    h.timecode[tc_idx].seconds = gb.get_bits(6) as i32;
                    h.timecode[tc_idx].minutes = gb.get_bits(6) as i32;
                    h.timecode[tc_idx].hours = gb.get_bits(5) as i32;
                } else {
                    h.timecode[tc_idx].seconds = 0;
                    h.timecode[tc_idx].minutes = 0;
                    h.timecode[tc_idx].hours = 0;
                    h.timecode[tc_idx].full = 0;
                    if gb.get_bits(1) != 0 {
                        // seconds_flag
                        h.timecode[tc_idx].seconds = gb.get_bits(6) as i32;
                        if gb.get_bits(1) != 0 {
                            // minutes_flag
                            h.timecode[tc_idx].minutes = gb.get_bits(6) as i32;
                            if gb.get_bits(1) != 0 {
                                // hours_flag
                                h.timecode[tc_idx].hours = gb.get_bits(5) as i32;
                            }
                        }
                    }
                }
                if sps.time_offset_length > 0 {
                    gb.skip_bits(sps.time_offset_length); // time_offset
                }
            }
        }
    }
    0
}

/// `decode_picture_timing` (`libavcodec/h264_sei.c`).
fn decode_picture_timing(h: &mut H264SeiPictureTiming, gb: &mut ByteCursor) -> i32 {
    let size = gb.bytes_left();
    if size > h.payload.len() {
        return AVERROR_INVALIDDATA;
    }
    h.payload[..size].copy_from_slice(gb.slice(size));
    gb.skip(size);
    h.payload_size_bytes = size as i32;
    h.present = 1;
    0
}

/// `decode_recovery_point` (`libavcodec/h264_sei.c`).
fn decode_recovery_point(h: &mut H264SeiRecoveryPoint, gb: &mut GetBitContext) -> i32 {
    let recovery_frame_cnt = get_ue_golomb_long(gb);
    if recovery_frame_cnt >= (1 << MAX_LOG2_MAX_FRAME_NUM) as u32 {
        return AVERROR_INVALIDDATA;
    }
    h.recovery_frame_cnt = recovery_frame_cnt as i32;
    // 1b exact_match_flag, 1b broken_link_flag, 2b changing_slice_group_idc
    gb.skip_bits(4);
    0
}

/// `decode_buffering_period` (`libavcodec/h264_sei.c`).
fn decode_buffering_period(
    h: &mut H264SeiBufferingPeriod,
    gb: &mut GetBitContext,
    ps: &H264ParamSets,
) -> i32 {
    let sps_id = get_ue_golomb_31(gb);
    if sps_id > 31 || ps.sps_list[sps_id as usize].is_none() {
        return if sps_id > 31 {
            AVERROR_INVALIDDATA
        } else {
            AVERROR_PS_NOT_FOUND
        };
    }
    let sps = ps.sps_list[sps_id as usize].as_ref().unwrap();

    // NOTE: This is really so duplicated in the standard... See H.264, D.1.1
    if sps.nal_hrd_parameters_present_flag != 0 {
        for sched_sel_idx in 0..sps.cpb_cnt.max(0) as usize {
            h.initial_cpb_removal_delay[sched_sel_idx] =
                gb.get_bits_long(sps.initial_cpb_removal_delay_length) as i32;
            // initial_cpb_removal_delay_offset
            gb.skip_bits(sps.initial_cpb_removal_delay_length);
        }
    }
    if sps.vcl_hrd_parameters_present_flag != 0 {
        for sched_sel_idx in 0..sps.cpb_cnt.max(0) as usize {
            h.initial_cpb_removal_delay[sched_sel_idx] =
                gb.get_bits_long(sps.initial_cpb_removal_delay_length) as i32;
            // initial_cpb_removal_delay_offset
            gb.skip_bits(sps.initial_cpb_removal_delay_length);
        }
    }
    h.present = 1;
    0
}

/// `decode_green_metadata` (`libavcodec/h264_sei.c`).
fn decode_green_metadata(h: &mut H264SeiGreenMetaData, gb: &mut ByteCursor) -> i32 {
    h.green_metadata_type = gb.get_byte();
    if h.green_metadata_type == 0 {
        h.period_type = gb.get_byte();
        if h.period_type == 2 {
            h.num_seconds = gb.get_be16();
        } else if h.period_type == 3 {
            h.num_pictures = gb.get_be16();
        }
        h.percent_non_zero_macroblocks = gb.get_byte();
        h.percent_intra_coded_macroblocks = gb.get_byte();
        h.percent_six_tap_filtering = gb.get_byte();
        h.percent_alpha_point_deblocking_instance = gb.get_byte();
    } else if h.green_metadata_type == 1 {
        h.xsd_metric_type = gb.get_byte();
        h.xsd_metric_value = gb.get_be16();
    }
    0
}

/// `decode_unregistered_user_data` (`libavcodec/h2645_sei.c`).
fn decode_unregistered_user_data(h: &mut H2645SeiUnregistered, gb: &mut ByteCursor) -> i32 {
    let size = gb.bytes_left();
    if size < 16 || size >= i32::MAX as usize - 1 {
        return AVERROR_INVALIDDATA;
    }
    let mut user_data = gb.slice(size).to_vec();
    gb.skip(size);
    user_data.push(0);
    h.buf_ref.push(user_data);
    h.nb_buf_ref += 1;

    // IS_H264(codec_id) is true (AV_CODEC_ID_H264).
    let ud = &h.buf_ref[h.nb_buf_ref - 1];
    let tail = &ud[16..];
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    let text = String::from_utf8_lossy(&tail[..end]).into_owned();
    // e = sscanf(user_data + 16, "x264 - core %d", &build)
    if let Some(build) = parse_x264_core(&text) {
        if build > 0 {
            h.x264_build = build;
        }
        if build == 1 && tail.starts_with(b"x264 - core 0000") {
            h.x264_build = 67;
        }
    }
    0
}

/// `sscanf(s, "x264 - core %d", &build) == 1` helper.
fn parse_x264_core(s: &str) -> Option<i32> {
    let rest = s.strip_prefix("x264 - core ")?;
    let rest = rest.trim_start();
    let mut chars = rest.chars().peekable();
    let mut sign: i64 = 1;
    if let Some(c) = chars.peek() {
        if *c == '+' || *c == '-' {
            if *c == '-' {
                sign = -1;
            }
            chars.next();
        }
    }
    let mut val: i64 = 0;
    let mut any = false;
    for c in chars {
        match c.to_digit(10) {
            Some(d) => {
                val = val.saturating_mul(10).saturating_add(i64::from(d));
                any = true;
            }
            None => break,
        }
    }
    if !any {
        return None;
    }
    Some((sign * val) as i32)
}

/// `decode_display_orientation` (`libavcodec/h2645_sei.c`).
fn decode_display_orientation(h: &mut H2645SeiDisplayOrientation, gb: &mut GetBitContext) -> i32 {
    h.present = 1 - gb.get_bits1() as i32; // display_orientation_cancel_flag
    if h.present != 0 {
        h.hflip = gb.get_bits1() as i32; // hor_flip
        h.vflip = gb.get_bits1() as i32; // ver_flip
        h.anticlockwise_rotation = gb.get_bits(16) as i32;
    }
    0
}

/// `decode_frame_packing_arrangement` (`libavcodec/h2645_sei.c`).
fn decode_frame_packing_arrangement(h: &mut H2645SeiFramePacking, gb: &mut GetBitContext) -> i32 {
    h.arrangement_id = get_ue_golomb_long(gb) as i32;
    h.arrangement_cancel_flag = gb.get_bits1() as i32;
    h.present = 1 - h.arrangement_cancel_flag;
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
        // IS_H264(codec_id)
        h.arrangement_repetition_period = get_ue_golomb_long(gb) as i32;
    }
    // H.264: frame_packing_arrangement_extension_flag
    gb.skip_bits(1);
    0
}

/// `decode_alternative_transfer` (`libavcodec/h2645_sei.c`).
fn decode_alternative_transfer(
    s: &mut H2645SeiAlternativeTransfer,
    gb: &mut ByteCursor,
) -> i32 {
    if gb.bytes_left() < 1 {
        return AVERROR_INVALIDDATA;
    }
    s.present = 1;
    s.preferred_transfer_characteristics = gb.get_byte() as i32;
    0
}

/// `decode_ambient_viewing_environment` (`libavcodec/h2645_sei.c`).
fn decode_ambient_viewing_environment(
    s: &mut H2645SeiAmbientViewingEnvironment,
    gb: &mut ByteCursor,
) -> i32 {
    const MAX_AMBIENT_LIGHT_VALUE: u16 = 50000;
    if gb.bytes_left() < 8 {
        return AVERROR_INVALIDDATA;
    }
    s.ambient_illuminance = gb.get_be32();
    if s.ambient_illuminance == 0 {
        return AVERROR_INVALIDDATA;
    }
    s.ambient_light_x = gb.get_be16();
    if s.ambient_light_x > MAX_AMBIENT_LIGHT_VALUE {
        return AVERROR_INVALIDDATA;
    }
    s.ambient_light_y = gb.get_be16();
    if s.ambient_light_y > MAX_AMBIENT_LIGHT_VALUE {
        return AVERROR_INVALIDDATA;
    }
    s.present = 1;
    0
}

/// `decode_film_grain_characteristics` (`libavcodec/h2645_sei.c`).
fn decode_film_grain_characteristics(
    h: &mut H2645SeiFilmGrainCharacteristics,
    gb: &mut GetBitContext,
) -> i32 {
    h.present = 1 - gb.get_bits1() as i32; // film_grain_characteristics_cancel_flag
    if h.present != 0 {
        *h = H2645SeiFilmGrainCharacteristics::default();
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
                        h.comp_model_value[c][i][j] = get_se_golomb_long(gb) as i16;
                    }
                }
            }
        }
        // IS_H264(codec_id)
        h.repetition_period = get_ue_golomb_long(gb) as i32;
        h.present = 1;
    }
    0
}

/// `decode_nal_sei_mastering_display_info` (`libavcodec/h2645_sei.c`).
fn decode_nal_sei_mastering_display_info(
    s: &mut H2645SeiMasteringDisplay,
    gb: &mut ByteCursor,
) -> i32 {
    if gb.bytes_left() < 24 {
        return AVERROR_INVALIDDATA;
    }
    for i in 0..3 {
        s.display_primaries[i][0] = gb.get_be16();
        s.display_primaries[i][1] = gb.get_be16();
    }
    s.white_point[0] = gb.get_be16();
    s.white_point[1] = gb.get_be16();
    s.max_luminance = gb.get_be32();
    s.min_luminance = gb.get_be32();
    // Initialize to 2 and decrement on IRAP access unit (persists for the
    // coded video sequence).
    s.present = 2;
    0
}

/// `decode_nal_sei_content_light_info` (`libavcodec/h2645_sei.c`).
fn decode_nal_sei_content_light_info(s: &mut H2645SeiContentLight, gb: &mut ByteCursor) -> i32 {
    if gb.bytes_left() < 4 {
        return AVERROR_INVALIDDATA;
    }
    s.max_content_light_level = gb.get_be16();
    s.max_pic_average_light_level = gb.get_be16();
    s.present = 2;
    0
}

/// `ff_itut_t35_parse_buffer` (`libavcodec/itut35.c`), flags = 0.
fn ff_itut_t35_parse_buffer(itut_t35: &mut ItutT35, buf: &[u8]) -> i32 {
    let mut gb = ByteCursor::new(buf);
    let country_code: i32;
    country_code = gb.get_byte() as i32;
    if country_code == 0xFF {
        if gb.bytes_left() < 1 {
            return AVERROR_INVALIDDATA;
        }
        gb.skip(1); // itu_t_t35_country_code_extension_byte
    }

    let provider_code: i32;
    let mut provider_oriented_code: u32 = 0;
    match country_code {
        0xB5 => {
            // ITU_T_T35_COUNTRY_CODE_US
            if gb.bytes_left() < 2 {
                return AVERROR_INVALIDDATA;
            }
            provider_code = gb.get_be16() as i32;
            match provider_code {
                0x0031 => {
                    // ITU_T_T35_PROVIDER_CODE_ATSC
                    if gb.bytes_left() < 4 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be32();
                    match provider_oriented_code {
                        x if x == mktag_be(b'D', b'T', b'G', b'1') => {
                            // afd_data
                            if gb.bytes_left() < 2 {
                                return AVERROR_INVALIDDATA;
                            }
                            if gb.get_byte() & 0x40 == 0 {
                                // active_format_flag
                                return 0; // ignore
                            }
                        }
                        x if x == mktag_be(b'G', b'A', b'9', b'4') => {
                            // closed captions
                        }
                        _ => return 0, // ignore unsupported identifiers
                    }
                }
                0x5890 => {
                    // ITU_T_T35_PROVIDER_CODE_AOM
                    if gb.bytes_left() < 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_byte() as u32;
                    if provider_oriented_code != 0x0001 {
                        return 0; // ignore
                    }
                }
                0x003C => {
                    // ITU_T_T35_PROVIDER_CODE_SAMSUNG
                    if gb.bytes_left() < 3 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be16() as u32;
                    let application_identifier = gb.get_byte();
                    if provider_oriented_code != 1 || application_identifier != 4 {
                        return 0; // ignore
                    }
                }
                0x003B => {
                    // ITU_T_T35_PROVIDER_CODE_DOLBY
                    if gb.bytes_left() < 4 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be32();
                    if provider_oriented_code != 0x800 {
                        return 0; // ignore
                    }
                }
                0x0090 => {
                    // ITU_T_T35_PROVIDER_CODE_SMPTE
                    if gb.bytes_left() < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be16() as u32;
                    if provider_oriented_code != 1 {
                        return 0; // ignore
                    }
                }
                _ => return 0, // ignore unsupported provider codes
            }
        }
        0xB4 => {
            // ITU_T_T35_COUNTRY_CODE_UK
            if gb.bytes_left() < 3 {
                return AVERROR_INVALIDDATA;
            }
            gb.skip(1); // t35_uk_country_code_second_octet
            provider_code = gb.get_be16() as i32;
            match provider_code {
                0x5000 => {
                    // ITU_T_T35_PROVIDER_CODE_VNOVA
                }
                _ => return 0,
            }
        }
        0x26 => {
            // ITU_T_T35_COUNTRY_CODE_CN
            if gb.bytes_left() < 2 {
                return AVERROR_INVALIDDATA;
            }
            provider_code = gb.get_be16() as i32;
            match provider_code {
                0x0004 => {
                    // ITU_T_T35_PROVIDER_CODE_HDR_VIVID
                    if gb.bytes_left() < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be16() as u32;
                    if provider_oriented_code != 0x0005 {
                        return 0; // ignore
                    }
                }
                _ => return 0,
            }
        }
        _ => return 0, // ignore unsupported country codes
    }

    if gb.bytes_left() == 0 {
        return AVERROR_INVALIDDATA;
    }
    itut_t35.payload_size = gb.bytes_left();
    itut_t35.country_code = country_code;
    itut_t35.provider_code = provider_code;
    itut_t35.provider_oriented_code = provider_oriented_code;
    1
}

/// `decode_registered_user_data` (`libavcodec/h2645_sei.c`).
fn decode_registered_user_data(h: &mut H2645Sei, gb: &mut ByteCursor) -> i32 {
    let mut itut_t35 = ItutT35::default();
    let ret = ff_itut_t35_parse_buffer(&mut itut_t35, gb.slice(gb.bytes_left()));
    if ret <= 0 {
        return ret;
    }
    // ff_itut_t35_parse_payload_to_struct: the metadata buffers (AOM film
    // grain, A53 CC, HDR10+, Dolby Vision, SMPTE 2094, HDR Vivid, LCEVC) are
    // not retained â€” the parser never reads them. Return 0 (success).
    let _ = (&mut itut_t35, h);
    0
}

/// `ff_h2645_sei_message_decode` (`libavcodec/h2645_sei.c`).
fn ff_h2645_sei_message_decode(
    h: &mut H2645Sei,
    sei_type: i32,
    gb: &mut GetBitContext,
    gbyte: &mut ByteCursor,
) -> i32 {
    match sei_type {
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => decode_registered_user_data(h, gbyte),
        SEI_TYPE_USER_DATA_UNREGISTERED => decode_unregistered_user_data(&mut h.unregistered, gbyte),
        SEI_TYPE_DISPLAY_ORIENTATION => decode_display_orientation(&mut h.display_orientation, gb),
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => {
            h.film_grain_characteristics =
                Some(Box::new(H2645SeiFilmGrainCharacteristics::default()));
            decode_film_grain_characteristics(
                h.film_grain_characteristics.as_mut().unwrap(),
                gb,
            )
        }
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => {
            decode_frame_packing_arrangement(&mut h.frame_packing, gb)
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

/// `ff_h264_sei_decode` (`libavcodec/h264_sei.c`).
fn ff_h264_sei_decode(h: &mut H264SeiContext, gb: &mut GetBitContext, ps: &H264ParamSets) -> i32 {
    let mut master_ret: i32 = 0;

    // av_assert1((get_bits_count(gb) % 8) == 0)
    let start = (gb.get_bits_count() / 8) as usize;
    let len = (gb.bits_left() / 8) as usize;
    let buf = gb.buffer();
    let slice: &[u8] = if start <= buf.len() {
        &buf[start..buf.len().min(start + len)]
    } else {
        &[]
    };
    let mut gbyte = ByteCursor::new(slice);

    while gbyte.bytes_left() > 2 && gbyte.peek_ne16() != 0 {
        let mut sei_type: i32 = 0;
        let mut size: u32 = 0;

        loop {
            if gbyte.bytes_left() == 0 {
                return AVERROR_INVALIDDATA;
            }
            sei_type += gbyte.peek_byte() as i32;
            if gbyte.get_byte() != 255 {
                break;
            }
        }
        loop {
            if gbyte.bytes_left() == 0 {
                return AVERROR_INVALIDDATA;
            }
            size += gbyte.peek_byte() as u32;
            if gbyte.get_byte() != 255 {
                break;
            }
        }

        if size as usize > gbyte.bytes_left() {
            return AVERROR_INVALIDDATA;
        }

        let payload = gbyte.slice(size as usize);
        let mut gb_payload = GetBitContext::init_get_bits(payload);
        let mut gbyte_payload = ByteCursor::new(payload);
        let ret: i32;
        match sei_type {
            SEI_TYPE_PIC_TIMING => {
                ret = decode_picture_timing(&mut h.picture_timing, &mut gbyte_payload);
            }
            SEI_TYPE_RECOVERY_POINT => {
                ret = decode_recovery_point(&mut h.recovery_point, &mut gb_payload);
            }
            SEI_TYPE_BUFFERING_PERIOD => {
                ret = decode_buffering_period(&mut h.buffering_period, &mut gb_payload, ps);
            }
            SEI_TYPE_GREEN_METADATA => {
                ret = decode_green_metadata(&mut h.green_metadata, &mut gbyte_payload);
            }
            _ => {
                ret = ff_h2645_sei_message_decode(
                    &mut h.common,
                    sei_type,
                    &mut gb_payload,
                    &mut gbyte_payload,
                );
                if ret == FF_H2645_SEI_MESSAGE_UNHANDLED {
                    // av_log(AV_LOG_DEBUG, "unknown SEI type %d\n")
                }
            }
        }
        if ret < 0 && ret != AVERROR_PS_NOT_FOUND {
            return ret;
        }
        if ret < 0 {
            master_ret = ret;
        }
        if gb_payload.bits_left() < 0 {
            // av_log(AV_LOG_WARNING, "SEI type %d overread by %d bits\n")
        }
        gbyte.skip(size as usize);
    }
    master_ret
}

// ============================================================================
// h264_parser.c: scan_mmco_reset
// ============================================================================

/// `scan_mmco_reset` (`libavcodec/h264_parser.c`).
fn scan_mmco_reset(
    s: &AVCodecParserContext,
    gb: &mut GetBitContext,
    p: &mut H264Parser,
) -> i32 {
    let mut pwt = H264PredWeightTable::default();
    let slice_type_nos = s.pict_type & 3;
    let mut list_count: i32 = 0;
    let mut ref_count: [i32; 2] = [0; 2];

    let pps = p.ps.pps.as_ref().expect("pps set before scan_mmco_reset");
    if pps.redundant_pic_cnt_present != 0 {
        let _ = get_ue_golomb(gb); // redundant_pic_count
    }

    if slice_type_nos == AV_PICTURE_TYPE_B {
        let _ = gb.get_bits1(); // direct_spatial_mv_pred
    }

    if ff_h264_parse_ref_count(
        &mut list_count,
        &mut ref_count,
        gb,
        pps,
        slice_type_nos,
        p.picture_structure,
    ) < 0
    {
        return AVERROR_INVALIDDATA;
    }

    if slice_type_nos != AV_PICTURE_TYPE_I {
        for list in 0..list_count {
            if gb.get_bits1() != 0 {
                let mut index: i32 = 0;
                loop {
                    let reordering_of_pic_nums_idc = get_ue_golomb_31(gb) as u32;
                    if reordering_of_pic_nums_idc < 3 {
                        let _ = get_ue_golomb_long(gb);
                    } else if reordering_of_pic_nums_idc > 3 {
                        return AVERROR_INVALIDDATA;
                    } else {
                        break;
                    }
                    if index >= ref_count[list as usize] {
                        return AVERROR_INVALIDDATA;
                    }
                    index += 1;
                }
            }
        }
    }

    if (pps.weighted_pred != 0 && slice_type_nos == AV_PICTURE_TYPE_P)
        || (pps.weighted_bipred_idc == 1 && slice_type_nos == AV_PICTURE_TYPE_B)
    {
        let sps = p.ps.sps.as_ref().expect("sps set before scan_mmco_reset");
        let _ = ff_h264_pred_weight_table(
            gb,
            sps,
            &ref_count,
            slice_type_nos,
            &mut pwt,
            p.picture_structure,
        );
    }

    if gb.get_bits1() != 0 {
        // adaptive_ref_pic_marking_mode_flag
        for _ in 0..H264_MAX_MMCO_COUNT {
            if gb.bits_left() < 1 {
                return AVERROR_INVALIDDATA;
            }
            let opcode = get_ue_golomb_31(gb);
            if opcode as u32 > MMCO_LONG as u32 {
                return AVERROR_INVALIDDATA;
            }
            if opcode == MMCO_END {
                return 0;
            } else if opcode == MMCO_RESET {
                return 1;
            }
            if opcode == MMCO_SHORT2UNUSED || opcode == MMCO_SHORT2LONG {
                let _ = get_ue_golomb_long(gb); // difference_of_pic_nums_minus1
            }
            if opcode == MMCO_SHORT2LONG
                || opcode == MMCO_LONG2UNUSED
                || opcode == MMCO_LONG
                || opcode == MMCO_SET_MAX_LONG
            {
                let _ = get_ue_golomb_31(gb);
            }
        }
    }
    0
}

// ============================================================================
// h264_parser.c: parse_nal_units / h264_parse
// ============================================================================

/// `parse_nal_units` (`libavcodec/h264_parser.c`).
fn parse_nal_units(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    p: &mut H264Parser,
    buf: &[u8],
    buf_size: i32,
) -> i32 {
    let mut rbsp = H2645Rbsp::default();
    let mut nal = H2645Nal::default();
    let mut buf_index: i32;
    let mut next_avc: i32;
    let mut got_reset: i32 = 0;
    let q264 = buf_size >= 4 && buf[..4] == *b"Q264";
    let mut field_poc: [i32; 2] = [0; 2];
    let ret: i32;

    // set some sane default values
    s.pict_type = AV_PICTURE_TYPE_I;
    s.key_frame = 0;
    s.picture_structure = AV_PICTURE_STRUCTURE_UNKNOWN;

    ff_h264_sei_uninit(&mut p.sei);
    p.sei.common.frame_packing.arrangement_cancel_flag = -1;
    p.sei.common.unregistered.x264_build = -1;

    if buf_size == 0 {
        return 0;
    }

    // av_fast_padded_malloc(&rbsp.rbsp_buffer, &rbsp.rbsp_buffer_alloc_size, buf_size)
    let n = buf_size.max(0) as usize;
    rbsp.rbsp_buffer = vec![0u8; n + AV_INPUT_BUFFER_PADDING_SIZE];
    rbsp.rbsp_buffer_alloc_size = (n + AV_INPUT_BUFFER_PADDING_SIZE) as i32;

    buf_index = 0;
    next_avc = if p.is_avc != 0 { 0 } else { buf_size };
    loop {
        let mut src_length: i32;
        let consumed: i32;
        let nalsize: i32;

        if buf_index >= next_avc {
            nalsize = get_nalsize(p.nal_length_size, buf, buf_size, &mut buf_index);
            if nalsize < 0 {
                break;
            }
            next_avc = buf_index + nalsize;
        } else {
            buf_index = H264Parser::find_start_code(buf, buf_size, buf_index, next_avc);
            if buf_index >= buf_size {
                break;
            }
            if buf_index >= next_avc {
                continue;
            }
        }
        src_length = next_avc - buf_index;

        let state = i32::from(byte_at(buf, buf_index));
        match state & 0x1f {
            H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_DPA => {
                // Do not walk the whole buffer just to decode slice header
                if (state & 0x1f) == H264_NAL_IDR_SLICE || ((state >> 5) & 0x3) == 0 {
                    // IDR or disposable slice: MMCOs shall not be present
                    if src_length > 60 {
                        src_length = 60;
                    }
                } else {
                    // To decode up to MMCOs
                    if src_length > 1000 {
                        src_length = 1000;
                    }
                }
            }
            _ => {}
        }
        consumed = ff_h2645_extract_rbsp(
            &buf[buf_index.max(0) as usize..],
            src_length,
            &mut rbsp,
            &mut nal,
            1,
        );
        if consumed < 0 {
            break;
        }
        buf_index += consumed;

        let mut gb = GetBitContext::init_get_bits(&nal.data);
        let _ = gb.get_bits1();
        nal.ref_idc = gb.get_bits(2) as i32;
        nal.nal_type = gb.get_bits(5) as i32;

        match nal.nal_type {
            H264_NAL_SPS => {
                ff_h264_decode_seq_parameter_set(&mut gb, avctx, &mut p.ps, 0);
            }
            H264_NAL_PPS => {
                ff_h264_decode_picture_parameter_set(&mut gb, avctx, &mut p.ps, nal.size_bits);
            }
            H264_NAL_SEI => {
                ff_h264_sei_decode(&mut p.sei, &mut gb, &p.ps);
            }
            H264_NAL_IDR_SLICE => {
                s.key_frame = 1;
                p.poc.prev_frame_num = 0;
                p.poc.prev_frame_num_offset = 0;
                p.poc.prev_poc_msb = 0;
                p.poc.prev_poc_lsb = 0;
                // av_fallthrough into the slice case
                ret = parse_slice_header(s, avctx, p, &nal, &mut gb, &mut field_poc, &mut got_reset);
                if ret < 0 {
                    return -1;
                }
                return 0; /* no need to evaluate the rest */
            }
            H264_NAL_SLICE | H264_NAL_DPA => {
                // starts with a slice header too
                ret = parse_slice_header(s, avctx, p, &nal, &mut gb, &mut field_poc, &mut got_reset);
                if ret < 0 {
                    return -1;
                }
                return 0; /* no need to evaluate the rest */
            }
            _ => {}
        }
    }
    if q264 {
        return 0;
    }
    // didn't find a picture!
    // av_log(avctx, AV_LOG_ERROR, "missing picture in access unit with size %d\n", buf_size);
    -1
}

/// The slice-header body of `parse_nal_units` (the C `case H264_NAL_SLICE`
/// fallthrough). Returns 0 on success, -1 on the C `goto fail`.
#[allow(clippy::too_many_arguments)]
fn parse_slice_header(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    p: &mut H264Parser,
    nal: &H2645Nal,
    gb: &mut GetBitContext,
    field_poc: &mut [i32; 2],
    got_reset: &mut i32,
) -> i32 {
    let _ = get_ue_golomb_long(gb); // skip first_mb_in_slice
    let slice_type = get_ue_golomb_31(gb);
    s.pict_type = FF_H264_GOLOMB_TO_PICT_TYPE[(slice_type as u32 % 5) as usize];
    if p.sei.recovery_point.recovery_frame_cnt >= 0 {
        // key frame, since recovery_frame_cnt is set
        s.key_frame = 1;
    }
    let pps_id = get_ue_golomb(gb).unwrap_or(AVERROR_INVALIDDATA) as u32;
    if pps_id >= MAX_PPS_COUNT as u32 {
        return -1;
    }
    let pps = match p.ps.pps_list[pps_id as usize].clone() {
        Some(pps) => pps,
        None => return -1,
    };

    p.ps.pps = Some(Arc::clone(&pps));
    p.ps.sps = pps.sps.clone();
    let sps = match p.ps.sps.clone() {
        Some(sps) => sps,
        None => return -1,
    };

    // heuristic to detect non marked keyframes
    if sps.ref_frame_count <= 1 && pps.ref_count[0] <= 1 && s.pict_type == AV_PICTURE_TYPE_I {
        s.key_frame = 1;
    }

    p.poc.frame_num = gb.get_bits(sps.log2_max_frame_num) as i32;

    s.coded_width = 16 * sps.mb_width;
    s.coded_height = 16 * sps.mb_height;
    s.width = s.coded_width - (sps.crop_right as i32 + sps.crop_left as i32);
    s.height = s.coded_height - (sps.crop_top as i32 + sps.crop_bottom as i32);
    if s.width <= 0 || s.height <= 0 {
        s.width = s.coded_width;
        s.height = s.coded_height;
    }

    s.format = match sps.bit_depth_luma {
        9 => match sps.chroma_format_idc {
            3 => AV_PIX_FMT_YUV444P9,
            2 => AV_PIX_FMT_YUV422P9,
            _ => AV_PIX_FMT_YUV420P9,
        },
        10 => match sps.chroma_format_idc {
            3 => AV_PIX_FMT_YUV444P10,
            2 => AV_PIX_FMT_YUV422P10,
            _ => AV_PIX_FMT_YUV420P10,
        },
        8 => match sps.chroma_format_idc {
            3 => AV_PIX_FMT_YUV444P,
            2 => AV_PIX_FMT_YUV422P,
            _ => AV_PIX_FMT_YUV420P,
        },
        _ => AV_PIX_FMT_NONE,
    };

    avctx.set_option_int("profile", i64::from(ff_h264_get_profile(&sps)));
    avctx.set_option_int("level", i64::from(sps.level_idc));

    if sps.frame_mbs_only_flag != 0 {
        p.picture_structure = PICT_FRAME;
        s.field_order = AV_FIELD_PROGRESSIVE;
    } else {
        if gb.get_bits1() != 0 {
            // field_pic_flag
            p.picture_structure = PICT_TOP_FIELD + gb.get_bits1() as i32; // bottom_field_flag
        } else {
            p.picture_structure = PICT_FRAME;
        }
    }

    if nal.nal_type == H264_NAL_IDR_SLICE {
        let _ = get_ue_golomb_long(gb); /* idr_pic_id */
    }
    if sps.poc_type == 0 {
        p.poc.poc_lsb = gb.get_bits(sps.log2_max_poc_lsb) as i32;
        if p.ps.pps.as_ref().unwrap().pic_order_present == 1
            && p.picture_structure == PICT_FRAME
        {
            p.poc.delta_poc_bottom = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        }
    }

    if sps.poc_type == 1 && sps.delta_pic_order_always_zero_flag == 0 {
        p.poc.delta_poc[0] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        if p.ps.pps.as_ref().unwrap().pic_order_present == 1
            && p.picture_structure == PICT_FRAME
        {
            p.poc.delta_poc[1] = get_se_golomb(gb).unwrap_or(AVERROR_INVALIDDATA);
        }
    }

    // Decode POC of this picture. The prev_ values needed for decoding POC of
    // the next picture are not set here.
    field_poc[0] = i32::MAX;
    field_poc[1] = i32::MAX;
    if ff_h264_init_poc(
        field_poc,
        &mut s.output_picture_number,
        &sps,
        &mut p.poc,
        p.picture_structure,
        nal.ref_idc,
    ) < 0
    {
        return -1;
    }

    // Continue parsing to check if MMCO_RESET is present.
    if nal.ref_idc != 0 && nal.nal_type != H264_NAL_IDR_SLICE {
        *got_reset = scan_mmco_reset(s, gb, p);
        if *got_reset < 0 {
            return -1;
        }
    }

    // Set up the prev_ values for decoding POC of the next picture.
    p.poc.prev_frame_num = if *got_reset != 0 {
        0
    } else {
        p.poc.frame_num
    };
    p.poc.prev_frame_num_offset = if *got_reset != 0 {
        0
    } else {
        p.poc.frame_num_offset
    };
    if nal.ref_idc != 0 {
        if *got_reset == 0 {
            p.poc.prev_poc_msb = p.poc.poc_msb;
            p.poc.prev_poc_lsb = p.poc.poc_lsb;
        } else {
            p.poc.prev_poc_msb = 0;
            p.poc.prev_poc_lsb = if p.picture_structure == PICT_BOTTOM_FIELD {
                0
            } else {
                field_poc[0]
            };
        }
    }

    if p.sei.picture_timing.present != 0 {
        if ff_h264_sei_process_picture_timing(&mut p.sei.picture_timing, &sps) < 0 {
            // av_log(avctx, AV_LOG_ERROR, "Error processing the picture timing SEI\n")
            p.sei.picture_timing.present = 0;
        }
    }

    if sps.pic_struct_present_flag != 0 && p.sei.picture_timing.present != 0 {
        s.repeat_pict = match p.sei.picture_timing.pic_struct {
            H264_SEI_PIC_STRUCT_TOP_FIELD | H264_SEI_PIC_STRUCT_BOTTOM_FIELD => 0,
            H264_SEI_PIC_STRUCT_FRAME
            | H264_SEI_PIC_STRUCT_TOP_BOTTOM
            | H264_SEI_PIC_STRUCT_BOTTOM_TOP => 1,
            H264_SEI_PIC_STRUCT_TOP_BOTTOM_TOP
            | H264_SEI_PIC_STRUCT_BOTTOM_TOP_BOTTOM => 2,
            H264_SEI_PIC_STRUCT_FRAME_DOUBLING => 3,
            H264_SEI_PIC_STRUCT_FRAME_TRIPLING => 5,
            _ => {
                if p.picture_structure == PICT_FRAME {
                    1
                } else {
                    0
                }
            }
        };
    } else {
        s.repeat_pict = if p.picture_structure == PICT_FRAME { 1 } else { 0 };
    }

    if p.picture_structure == PICT_FRAME {
        s.picture_structure = AV_PICTURE_STRUCTURE_FRAME;
        if sps.pic_struct_present_flag != 0 && p.sei.picture_timing.present != 0 {
            s.field_order = match p.sei.picture_timing.pic_struct {
                H264_SEI_PIC_STRUCT_TOP_BOTTOM | H264_SEI_PIC_STRUCT_TOP_BOTTOM_TOP => AV_FIELD_TT,
                H264_SEI_PIC_STRUCT_BOTTOM_TOP | H264_SEI_PIC_STRUCT_BOTTOM_TOP_BOTTOM => AV_FIELD_BB,
                _ => AV_FIELD_PROGRESSIVE,
            };
        } else {
            if field_poc[0] < field_poc[1] {
                s.field_order = AV_FIELD_TT;
            } else if field_poc[0] > field_poc[1] {
                s.field_order = AV_FIELD_BB;
            } else if sps.mb_aff != 0 {
                // Default to top field first (same as the decoder)
                s.field_order = AV_FIELD_TT;
            }
        }
    } else {
        if p.picture_structure == PICT_TOP_FIELD {
            s.picture_structure = AV_PICTURE_STRUCTURE_TOP_FIELD;
        } else {
            s.picture_structure = AV_PICTURE_STRUCTURE_BOTTOM_FIELD;
        }
        if p.poc.frame_num == p.last_frame_num
            && p.last_picture_structure != AV_PICTURE_STRUCTURE_UNKNOWN
            && p.last_picture_structure != AV_PICTURE_STRUCTURE_FRAME
            && p.last_picture_structure != s.picture_structure
        {
            s.field_order = if p.last_picture_structure == AV_PICTURE_STRUCTURE_TOP_FIELD {
                AV_FIELD_TT
            } else {
                AV_FIELD_BB
            };
        } else {
            s.field_order = AV_FIELD_UNKNOWN;
        }
        p.last_picture_structure = s.picture_structure;
        p.last_frame_num = p.poc.frame_num;
    }
    if sps.timing_info_present_flag != 0 {
        let mut den: i64 = i64::from(sps.time_scale);
        if (p.sei.common.unregistered.x264_build as u32) < 44 {
            den *= 2;
        }
        // C: av_reduce(&framerate.den, &framerate.num, num_units_in_tick * 2,
        //     den, 1 << 30) — dst_num lands in framerate.den and dst_den in
        //     framerate.num (swapped on purpose: frame rate = den / num).
        let (red_num, red_den, _exact) = av_reduce(
            i64::from(sps.num_units_in_tick.wrapping_mul(2)),
            den,
            1 << 30,
        );
        avctx.set_framerate(AVRational::new(red_den, red_num));
    }
    0
}

/// `h264_parse` (`libavcodec/h264_parser.c`). Returns the C `next` and the
/// `*poutbuf`/`*poutbuf_size` frame (`None` for the C `*poutbuf = NULL`).
fn h264_parse(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    p: &mut H264Parser,
    buf: &[u8],
    buf_size: i32,
) -> (i32, Option<Vec<u8>>) {
    let mut time_base = AVRational::new(0, 1);
    let next: i32;
    let frame: Option<Vec<u8>>;

    if p.got_first == 0 {
        p.got_first = 1;
        if avctx.extradata_size != 0 {
            let extra = avctx.extradata().to_vec();
            let mut is_avc = p.is_avc;
            let mut nal_length_size = p.nal_length_size;
            ff_h264_decode_extradata(
                &extra,
                avctx.extradata_size,
                &mut p.ps,
                &mut is_avc,
                &mut nal_length_size,
                avctx.option_int("err_detect") as i32,
                avctx,
            );
            p.is_avc = is_avc;
            p.nal_length_size = nal_length_size;
        }
    }

    if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
        next = buf_size;
        frame = Some(buf.to_vec());
    } else {
        next = p.find_frame_end(buf, buf_size);

        // C: if (ff_combine_frame(pc, next, &buf, &buf_size) < 0)
        //        { *poutbuf = NULL; *poutbuf_size = 0; return buf_size; }
        match ff_combine_frame(&mut p.pc, next, buf) {
            Ok((0, f)) => frame = f,
            _ => return (buf_size, None),
        }

        if next < 0 && next != END_NOT_FOUND {
            // av_assert1(pc->last_index + next >= 0)
            let start = (p.pc.last_index + next).max(0) as usize;
            let len = (-next) as usize;
            let sub: Vec<u8> = p
                .pc
                .buffer
                .get(start..start.saturating_add(len))
                .map(|sl| sl.to_vec())
                .unwrap_or_default();
            // update state
            p.find_frame_end(&sub, -next);
        }
    }

    let frame = frame.unwrap_or_default();
    parse_nal_units(s, avctx, p, &frame, frame.len() as i32);

    if avctx.framerate().num != 0 {
        time_base = av_mul_q(avctx.framerate(), AVRational::new(2, 1)).inv_q();
    }
    if p.sei.picture_timing.cpb_removal_delay >= 0 {
        s.dts_sync_point = p.sei.buffering_period.present;
        s.dts_ref_dts_delta = p.sei.picture_timing.cpb_removal_delay;
        s.pts_dts_delta = p.sei.picture_timing.dpb_output_delay;
    } else {
        s.dts_sync_point = i32::MIN;
        s.dts_ref_dts_delta = i32::MIN;
        s.pts_dts_delta = i32::MIN;
    }

    if s.flags & PARSER_FLAG_ONCE != 0 {
        s.flags &= PARSER_FLAG_COMPLETE_FRAMES;
    }

    if s.dts_sync_point >= 0 {
        let den = i64::from(time_base.den) * i64::from(avctx.pkt_timebase().num);
        if den > 0 {
            let num = i64::from(time_base.num) * i64::from(avctx.pkt_timebase().den);
            if s.dts != AV_NOPTS_VALUE {
                // got DTS from the stream, update reference timestamp
                p.reference_dts = av_sat_sub64(
                    s.dts,
                    av_rescale(i64::from(s.dts_ref_dts_delta), num, den),
                );
            } else if p.reference_dts != AV_NOPTS_VALUE {
                // compute DTS based on reference timestamp
                s.dts = av_sat_add64(
                    p.reference_dts,
                    av_rescale(i64::from(s.dts_ref_dts_delta), num, den),
                );
            }

            if p.reference_dts != AV_NOPTS_VALUE && s.pts == AV_NOPTS_VALUE {
                let pts_dts_delta = av_rescale(i64::from(s.pts_dts_delta), num, den);
                let pts = (s.dts as u64).wrapping_add(pts_dts_delta as u64);
                if pts == av_sat_add64(s.dts, pts_dts_delta) as u64 {
                    s.pts = pts as i64;
                }
            }

            if s.dts_sync_point > 0 {
                p.reference_dts = s.dts; // new reference
            }
        }
    }

    (next, Some(frame))
}

/// `h264_close` (`libavcodec/h264_parser.c`).
fn h264_close(p: &mut H264Parser) {
    p.pc = ParseContext::new(); // av_freep(&pc->buffer)
    ff_h264_sei_uninit(&mut p.sei);
    ff_h264_ps_uninit(&mut p.ps);
}

// ============================================================================
// Registration
// ============================================================================

/// `ff_h264_parser.init` factory.
fn create_h264_parser() -> Box<dyn ParserImpl + Send> {
    Box::new(H264Parser::new())
}

/// `const FFCodecParser ff_h264_parser` (`libavcodec/h264_parser.c`):
/// `PARSER_CODEC_LIST(AV_CODEC_ID_H264)`, `.priv_data_size =
/// sizeof(H264ParseContext)`, `.init = init`, `.parse = h264_parse`,
/// `.close = h264_close`.
pub const FF_H264_PARSER: AVCodecParser = AVCodecParser {
    codec_ids: [
        AV_CODEC_ID_H264,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE,
    ],
    name: "h264",
    create: create_h264_parser,
};

/// A [`ParserRegistry`] containing only `ff_h264_parser`.
#[must_use]
pub fn h264_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    registry.register(FF_H264_PARSER);
    registry
}

/// `av_parser_init(AV_CODEC_ID_H264)` against the H.264 parser registry.
#[must_use]
pub fn h264_parser_init() -> Option<AVCodecParserContext> {
    let registry = h264_parser_registry();
    av_parser_init(&registry, AV_CODEC_ID_H264)
}

impl ParserImpl for H264Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let (next, frame) = h264_parse(s, avctx, self, buf, buf_size);
        // C always sets *poutbuf = buf / *poutbuf_size = buf_size (the
        // combined frame); av_parser_parse2 drops zero-size packets.
        let pkt = frame.map(|f| AVPacket::new(&f));
        Ok((next, pkt))
    }

    /// `ff_h264_parser.close`.
    fn close(&mut self) {
        h264_close(self);
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H264
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264};
    use rustmpeg_codec_core::parser::{av_parser_parse2, PARSER_FLAG_COMPLETE_FRAMES};

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn ctx() -> (AVCodecParserContext, AVCodecContext) {
        let s = h264_parser_init().expect("h264 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H264;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        (s, avctx)
    }

    #[test]
    fn avpriv_find_start_code_golden() {
        // C returns FFMIN(p, end) where p is the absolute index one past the
        // 00 00 01 sequence (i.e. NAL header index + 1).
        // 00 00 01 at offset 0 -> returns 4 (NAL header 3 + 1);
        // *state = AV_RB32(FFMIN(p, end) - 4) = AV_RB32(buf) = 0x00000167
        let buf = [0x00, 0x00, 0x01, 0x67];
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&buf, 0, buf.len(), &mut state);
        assert_eq!(p, 4);
        assert_eq!(state, 0x0000_0167);
        // start code at offset 2 -> returns 6 (NAL header 5 + 1)
        let buf = [0xAA, 0xBB, 0x00, 0x00, 0x01, 0x68];
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&buf, 0, buf.len(), &mut state);
        assert_eq!(p, 6);
        assert_eq!(state, 0x0000_0168);
        // no start code -> returns end
        let buf = [0xAA, 0xBB, 0xCC, 0xDD];
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&buf, 0, buf.len(), &mut state);
        assert_eq!(p, buf.len());
    }

    #[test]
    fn find_start_code_golden() {
        let buf = [0x00, 0x00, 0x01, 0x67, 0x00, 0x00, 0x01, 0x68];
        // from 0: first NAL header at 3
        assert_eq!(H264Parser::find_start_code(&buf, 8, 0, 8), 3);
        // from 3: next NAL header at 7
        assert_eq!(H264Parser::find_start_code(&buf, 8, 3, 8), 7);
        // from 7: none -> buf_size
        assert_eq!(H264Parser::find_start_code(&buf, 8, 7, 8), 8);
    }

    #[test]
    fn extract_rbsp_emulation_prevention() {
        // 00 00 03 01 -> 00 00 01 (escape removed); 00 00 03 03 -> 00 00 03
        let src = [0x00, 0x00, 0x03, 0x01, 0xAA, 0x00, 0x00, 0x03, 0x03, 0xBB];
        let mut rbsp = H2645Rbsp::default();
        let mut nal = H2645Nal::default();
        let consumed = ff_h2645_extract_rbsp(&src, src.len() as i32, &mut rbsp, &mut nal, 1);
        assert_eq!(consumed, src.len() as i32);
        assert_eq!(nal.data, [0x00, 0x00, 0x01, 0xAA, 0x00, 0x00, 0x03, 0xBB]);
        assert_eq!(nal.size, 8);
    }

    #[test]
    fn extract_rbsp_start_code_truncation() {
        // A start code inside the source truncates the NAL.
        let src = [0x67, 0xAA, 0x00, 0x00, 0x01, 0x68];
        let mut rbsp = H2645Rbsp::default();
        let mut nal = H2645Nal::default();
        let consumed = ff_h2645_extract_rbsp(&src, src.len() as i32, &mut rbsp, &mut nal, 1);
        assert_eq!(consumed, 2);
        assert_eq!(nal.data, [0x67, 0xAA]);
        assert_eq!(nal.size, 2);
    }

    #[test]
    fn ff_h264_get_profile_golden() {
        let mut sps = Sps::default();
        sps.profile_idc = 66;
        sps.constraint_set_flags = 0;
        assert_eq!(ff_h264_get_profile(&sps), 66);
        sps.constraint_set_flags = 1 << 1;
        assert_eq!(ff_h264_get_profile(&sps), 66 | (1 << 9));
        sps.profile_idc = 100;
        sps.constraint_set_flags = 1 << 3;
        assert_eq!(ff_h264_get_profile(&sps), 100); // HIGH has no INTRA bit
        sps.profile_idc = 110;
        assert_eq!(ff_h264_get_profile(&sps), 110 | (1 << 11));
    }

    #[test]
    fn init_poc_type0() {
        let mut sps = Sps::default();
        sps.poc_type = 0;
        sps.log2_max_frame_num = 4;
        sps.log2_max_poc_lsb = 8;
        let mut pc = H264PocContext::default();
        let mut field_poc = [0i32; 2];
        let mut pic_poc = 0i32;
        pc.frame_num = 0;
        pc.poc_lsb = 0;
        assert_eq!(ff_h264_init_poc(&mut field_poc, &mut pic_poc, &sps, &mut pc, PICT_FRAME, 1), 0);
        assert_eq!(pic_poc, 0);
        // next frame: poc_lsb = 2
        pc.frame_num = 1;
        pc.poc_lsb = 2;
        assert_eq!(ff_h264_init_poc(&mut field_poc, &mut pic_poc, &sps, &mut pc, PICT_FRAME, 1), 0);
        assert_eq!(pic_poc, 2);
    }

    #[test]
    fn init_poc_type2() {
        let mut sps = Sps::default();
        sps.poc_type = 2;
        sps.log2_max_frame_num = 4;
        let mut pc = H264PocContext::default();
        let mut field_poc = [0i32; 2];
        let mut pic_poc = 0i32;
        pc.frame_num = 3;
        assert_eq!(ff_h264_init_poc(&mut field_poc, &mut pic_poc, &sps, &mut pc, PICT_FRAME, 1), 0);
        assert_eq!(pic_poc, 6);
        pc.frame_num = 4;
        assert_eq!(ff_h264_init_poc(&mut field_poc, &mut pic_poc, &sps, &mut pc, PICT_FRAME, 0), 0);
        assert_eq!(pic_poc, 7);
    }

    /// SPS + PPS + IDR from a baseline 64x48 x264 stream.
    const BASELINE_ANNEXB: &str = "
        000000016742c00adc47b011000003000100000300140f122780
        0000000168ce0f2c80
        0000000165888400
    ";

    #[test]
    fn parser_annexb_baseline_idr() {
        let data = hex_bytes(BASELINE_ANNEXB);
        let (mut s, mut avctx) = ctx();
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, AV_PICTURE_TYPE_I);
        assert_eq!(s.width, 64);
        assert_eq!(s.height, 48);
        assert_eq!(s.coded_width, 64);
        assert_eq!(s.coded_height, 48);
        assert_eq!(s.format, AV_PIX_FMT_YUV420P);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
        assert_eq!(s.field_order, AV_FIELD_PROGRESSIVE);
        assert_eq!(s.repeat_pict, 1);
        // SPS 67 42 c0 0a ...: profile_idc 66, constraint_set1_flag set
        // -> AV_PROFILE_H264_CONSTRAINED_BASELINE (66 | 1<<9 = 578), level 10.
        assert_eq!(avctx.profile(), 66 | (1 << 9));
        assert_eq!(avctx.level(), 10);
        assert_eq!(pkt.unwrap().size(), data.len());
    }

    #[test]
    fn parser_annexb_split_frames() {
        // Two access units: the parser must split at the second SPS.
        let data = hex_bytes(BASELINE_ANNEXB);
        let (mut s, mut avctx) = ctx();
        let (i1, p1) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(i1, data.len() as i32);
        assert!(p1.is_none(), "whole buffer is one frame");
        // EOF flush
        let (i2, p2) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, data.len() as i64).unwrap();
        assert_eq!(i2, 0);
        assert_eq!(p2.unwrap().size(), data.len());
    }

    #[test]
    fn parser_avcc_extradata() {
        // avcC: 01 42 c0 0a ff e1 00 18 <SPS 24B> 01 00 05 <PPS 5B>
        let extradata = hex_bytes(
            "0142c00affe100186742c00ad9047b011000000300100000030140f12264800001000568cb83cb20",
        );
        let mut s = h264_parser_init().expect("h264 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H264;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx.extradata = extradata;
        avctx.extradata_size = avctx.extradata.len() as i32;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        // One length-prefixed IDR NAL (4-byte length).
        let nal = hex_bytes("65888400");
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        pkt.extend_from_slice(&nal);
        let (index, out) = av_parser_parse2(&mut s, &mut avctx, &pkt, 0, 0, 0).unwrap();
        assert_eq!(index, pkt.len() as i32);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, AV_PICTURE_TYPE_I);
        // avcC SPS 67 42 c0 0a ...: constrained baseline (578), level 10.
        assert_eq!(avctx.profile(), 66 | (1 << 9));
        assert_eq!(avctx.level(), 10);
        assert_eq!(out.unwrap().size(), pkt.len());
    }

    #[test]
    fn parser_sei_recovery_point() {
        // SEI NAL: 06 06 01 <ue(0)=1> 00 00 00 80 -> recovery_point, frame_cnt 0
        let sei = hex_bytes("000000010606018000000080");
        let mut s = h264_parser_init().expect("h264 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H264;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let (index, _) = av_parser_parse2(&mut s, &mut avctx, &sei, 0, 0, 0).unwrap();
        assert_eq!(index, sei.len() as i32);
        // No slice: no picture, but the SEI must have been consumed.
        assert_eq!(s.key_frame, 0);
    }

    #[test]
    fn find_frame_end_state_machine() {
        let buf = hex_bytes(BASELINE_ANNEXB);
        // The whole buffer is a single frame (no trailing start code).
        let mut p = H264Parser::new();
        assert_eq!(p.find_frame_end(&buf, buf.len() as i32), END_NOT_FOUND);
        // A trailing start code ends the frame. The IDR NAL ends with a
        // trailing zero (index 42) which joins the 00 00 00 01 prefix, so
        // the frame is buf[..42] and the parser returns 42 (i - (state & 5)).
        let mut buf2 = buf.clone();
        buf2.extend_from_slice(&[0x00, 0x00, 0x01, 0x67]);
        let mut p2 = H264Parser::new();
        let end = p2.find_frame_end(&buf2, buf2.len() as i32);
        assert_eq!(end, 42);
    }

    #[test]
    fn find_frame_end_empty_buffer() {
        // buf_size == 0: the C for-loop body never runs, pc.state is stored
        // unchanged and END_NOT_FOUND is returned.
        let mut p = H264Parser::new();
        assert_eq!(p.find_frame_end(&[], 0), END_NOT_FOUND);
        assert_eq!(p.pc.state, 0);
    }

    // ------------------------------------------------------------------
    // SEI / parameter-set state tests (private-field access).
    // ------------------------------------------------------------------

    /// MSB-first bit writer for crafting SPS / SEI RBSPs.
    struct BitWriter {
        bits: Vec<bool>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn u(&mut self, n: u32, v: u32) {
            for i in (0..n).rev() {
                self.bits.push((v >> i) & 1 != 0);
            }
        }

        fn ue(&mut self, v: u32) {
            let v = v + 1;
            let n = 32 - v.leading_zeros();
            self.u(n - 1, 0);
            self.u(n, v);
        }

        fn se(&mut self, v: i32) {
            self.ue(if v > 0 {
                (2 * v - 1) as u32
            } else {
                (-2 * v) as u32
            });
        }

        /// RBSP bytes with rbsp_trailing_bits (stop bit + alignment).
        fn bytes(&self) -> Vec<u8> {
            let mut bits = self.bits.clone();
            bits.push(true);
            while bits.len() % 8 != 0 {
                bits.push(false);
            }
            bits.chunks(8)
                .map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | b as u8))
                .collect()
        }

        /// SEI payload bytes: zero-padded to a byte boundary, no stop bit.
        fn payload_bytes(&self) -> Vec<u8> {
            let mut bits = self.bits.clone();
            while bits.len() % 8 != 0 {
                bits.push(false);
            }
            bits.chunks(8)
                .map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | b as u8))
                .collect()
        }
    }

    fn annexb(nals: &[Vec<u8>]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in nals {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(n);
        }
        v
    }

    /// SEI NAL: header 0x06, payload_type, payload_size, payload, trailing.
    fn sei_nal(payload_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0x06, payload_type, payload.len() as u8];
        v.extend_from_slice(payload);
        v.push(0x80);
        v
    }

    /// Baseline SPS (64x48, profile 66, level 10) + PPS from the fixtures.
    const SPS_PPS: [&str; 2] = [
        "6742c00ad9047b011000000300100000030320f1226480",
        "68cb83cb20",
    ];

    fn sps_pps_nals() -> Vec<Vec<u8>> {
        SPS_PPS.iter().map(|h| hex_bytes(h)).collect()
    }

    /// Parse `buf` with a fresh parser (COMPLETE_FRAMES) and return the
    /// private state. `h264_parse` runs the full path including the
    /// dts_sync_point / framerate bookkeeping.
    fn parse_state(buf: &[u8]) -> (H264Parser, AVCodecParserContext, AVCodecContext) {
        let mut p = H264Parser::new();
        let mut s = h264_parser_init().expect("h264 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H264;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let _ = h264_parse(&mut s, &mut avctx, &mut p, buf, buf.len() as i32);
        (p, s, avctx)
    }

    #[test]
    fn sei_recovery_point_state() {
        let mut bw = BitWriter::new();
        bw.ue(0); // recovery_frame_cnt
        bw.u(4, 0); // exact_match, broken_link, changing_slice_group_idc
        let nals = sps_pps_nals();
        let mut all = nals.clone();
        all.push(sei_nal(6, &bw.payload_bytes()));
        let (p, s, _) = parse_state(&annexb(&all));
        assert_eq!(p.sei.recovery_point.recovery_frame_cnt, 0);
        // The recovery point SEI marks the next picture as a key frame.
        assert_eq!(s.key_frame, 0); // no slice parsed -> default
    }

    #[test]
    fn sei_frame_packing_state() {
        let mut bw = BitWriter::new();
        bw.ue(0); // arrangement_id
        bw.u(1, 0); // arrangement_cancel_flag
        bw.u(7, 3); // arrangement_type = SIDE_BY_SIDE
        bw.u(1, 0); // quincunx_sampling_flag
        bw.u(6, 0); // content_interpretation_type
        bw.u(3, 0); // spatial_flipping, frame0_flipped, field_views
        bw.u(1, 0); // current_frame_is_frame0_flag
        bw.u(2, 0); // frame0/1_self_contained
        bw.u(16, 0); // grid positions
        bw.u(8, 0); // reserved
        bw.ue(0); // arrangement_repetition_period
        bw.u(1, 0); // extension flag
        let mut all = sps_pps_nals();
        all.push(sei_nal(45, &bw.payload_bytes()));
        let (p, _, _) = parse_state(&annexb(&all));
        let fp = &p.sei.common.frame_packing;
        assert_eq!(fp.present, 1);
        assert_eq!(fp.arrangement_id, 0);
        assert_eq!(fp.arrangement_cancel_flag, 0);
        assert_eq!(fp.arrangement_type, 3);
        assert_eq!(fp.quincunx_sampling_flag, 0);
        assert_eq!(fp.content_interpretation_type, 0);
    }

    #[test]
    fn sei_frame_packing_cancel_state() {
        let mut bw = BitWriter::new();
        bw.ue(0); // arrangement_id
        bw.u(1, 1); // arrangement_cancel_flag
        bw.u(1, 0); // extension flag
        let mut all = sps_pps_nals();
        all.push(sei_nal(45, &bw.payload_bytes()));
        let (p, _, _) = parse_state(&annexb(&all));
        let fp = &p.sei.common.frame_packing;
        assert_eq!(fp.arrangement_cancel_flag, 1);
        assert_eq!(fp.present, 0);
    }

    #[test]
    fn sei_display_orientation_state() {
        let mut bw = BitWriter::new();
        bw.u(1, 0); // display_orientation_cancel_flag
        bw.u(1, 0); // hor_flip
        bw.u(1, 0); // ver_flip
        bw.u(16, 16384); // 90 degrees
        let mut all = sps_pps_nals();
        all.push(sei_nal(47, &bw.payload_bytes()));
        let (p, _, _) = parse_state(&annexb(&all));
        let do_ = &p.sei.common.display_orientation;
        assert_eq!(do_.present, 1);
        assert_eq!(do_.hflip, 0);
        assert_eq!(do_.vflip, 0);
        assert_eq!(do_.anticlockwise_rotation, 16384);
    }

    #[test]
    fn sei_x264_build_state() {
        // 16-byte UUID + "x264 - core 165 r3223"
        let mut ud = vec![0u8; 16];
        ud.extend_from_slice(b"x264 - core 165 r3223");
        let mut all = sps_pps_nals();
        all.push(sei_nal(5, &ud));
        let (p, _, _) = parse_state(&annexb(&all));
        assert_eq!(p.sei.common.unregistered.x264_build, 165);
        assert_eq!(p.sei.common.unregistered.nb_buf_ref, 1);
    }

    #[test]
    fn sei_x264_build_legacy_state() {
        // FFmpeg quirk (ported literally): the legacy branch requires
        // `build == 1`, but sscanf("x264 - core 0000", "%d") yields 0, so
        // the branch is dead and x264_build stays -1.
        let mut ud = vec![0u8; 16];
        ud.extend_from_slice(b"x264 - core 0000");
        let mut all = sps_pps_nals();
        all.push(sei_nal(5, &ud));
        let (p, _, _) = parse_state(&annexb(&all));
        assert_eq!(p.sei.common.unregistered.x264_build, -1);
    }

    /// SPS with VUI timing info + nal HRD (cpb_cnt 1, 1-bit delays) +
    /// pic_struct_present_flag. Baseline profile, 16x16.
    fn sps_with_hrd() -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.u(8, 66); // profile_idc
        bw.u(8, 0); // constraint_set_flags
        bw.u(8, 10); // level_idc
        bw.ue(0); // sps_id
        bw.ue(0); // log2_max_frame_num_minus4
        bw.ue(0); // poc_type
        bw.ue(0); // log2_max_poc_lsb_minus4
        bw.ue(0); // ref_frame_count
        bw.u(1, 0); // gaps_in_frame_num_allowed_flag
        bw.ue(0); // pic_width_in_mbs_minus1
        bw.ue(0); // pic_height_in_map_units_minus1
        bw.u(1, 1); // frame_mbs_only_flag
        bw.u(1, 0); // direct_8x8_inference_flag
        bw.u(1, 0); // frame_cropping_flag
        bw.u(1, 1); // vui_parameters_present_flag
        // VUI
        bw.u(1, 0); // aspect_ratio_info_present_flag
        bw.u(1, 0); // overscan_info_present_flag
        bw.u(1, 0); // video_signal_type_present_flag
        bw.u(1, 0); // chroma_loc_info_present_flag
        bw.u(1, 1); // timing_info_present_flag
        bw.u(32, 1); // num_units_in_tick
        bw.u(32, 25); // time_scale
        bw.u(1, 0); // fixed_frame_rate_flag
        bw.u(1, 1); // nal_hrd_parameters_present_flag
        bw.ue(0); // cpb_cnt_minus1
        bw.u(4, 0); // bit_rate_scale
        bw.u(4, 0); // cpb_size_scale
        bw.ue(0); // bit_rate_value_minus1
        bw.ue(0); // cpb_size_value_minus1
        bw.u(1, 0); // cpr_flag
        bw.u(5, 0); // initial_cpb_removal_delay_length_minus1 -> 1
        bw.u(5, 0); // cpb_removal_delay_length_minus1 -> 1
        bw.u(5, 0); // dpb_output_delay_length_minus1 -> 1
        bw.u(5, 0); // time_offset_length
        bw.u(1, 0); // vcl_hrd_parameters_present_flag
        bw.u(1, 0); // low_delay_hrd_flag
        bw.u(1, 1); // pic_struct_present_flag
        bw.u(1, 0); // bitstream_restriction_flag
        let mut nal = vec![0x67];
        nal.extend_from_slice(&bw.bytes());
        nal
    }

    /// First bytes of a baseline IDR slice (enough for the slice header:
    /// first_mb_in_slice, slice_type, pps_id, frame_num, idr_pic_id,
    /// poc_lsb; the parser never reads the slice data).
    const IDR_PREFIX: &str = "658884087c4222a00c0843f01d48007d9996640005accd228d07c9dfec0e8433202a0a4cb36e2dfedc89c8a70fb77fb03a9d2393257fd0b1b8d0548fe75d6ac245e74d5eacd8f2737d5ea1e8928c07e7f7ca1cd3b60b5fef810010429a07001601000aac9234110f1bb1dcca38fc38ffe70a1711434540bd6e806ec596702dc24242663f3f313e5671f17f7445444786ed4f80a28ca24034b4996f72ffe1afcf00126e4a70fb3bfd5ab165e74d5e1574d1aa7a01d25307dfcf6ba569b483a9aab6e76d199a2357d69dae9a907540dce2c9fceb035309418c4ce86afcf12d8659b0c3e8b7ff386fb1c6f9c5dcdd90f97de3af8d23cd3d871ffef018f565bfff7e62a035026cac3c1e000200f9f72d2659be3fff6ab334451a0d4ddfe81d0423201a5a4cb37cbff83ad4c245516357b153a43d9512ffa83a889a28fbbfdf2838a8baa8d9bfdf2b53091545cd5e0ccad1a35abd43744a0e97ff6ce92d33683a82800170008126e2503ae0836a61b1ef24040ff880ae634a36a784b4d482d2ffdf4bc72a628743d1ee9282b31d1a2a8f0de7bff9f88e22aeed42ff01651955401845c89c3523f7b7300a5ab5bfeb722e45387c9dfe0d729bbd62aea393257fced3932683aa057342a47f3ae2916fcba9e8947b727a7a01d25307dfcf6d0e69db0597fbe01410a100476098757c161657bc2953b3a6de83953ffdc603e31251b53d5cb2868e44847e6a07ce146d4eb55e4ebdfdc6014ee5b06d4e001f087d868e4fffcf0f10101220107890e05801901e1c0700320f980800b40f301c01687c3ffc345fc14fdfe1815240c000e3ed0f742424773c3a4773178f01214000408d302b0100008040600c02fcfe2f970d883c362387ffa0d7d8520fcfe2138800070007ed0f742410cd73c390cd73861807c386846026534ab57570602332090481c2011483046e9d20a64ad7be1600027cda42cc5244cc273d0447520cb000400231c0300ff86be04c58d904bdf210090612104152708de324a1043125b095cc067a4db2462719d201109b9f861ff7e0eacf03c188c9df7f038001bc003041a2d0710859603c6f11e5adf2c1b404bcc9377792c8036380601fec35f013531b56af7c8481a0304000548019e3dc874e56e592ee603d36f22463ca8410c4964004388b9c";

    fn hrd_nals(with_x264: bool) -> Vec<Vec<u8>> {
        // Buffering period SEI: sps_id ue(0), initial_cpb_removal_delay u(1)
        // = 1, offset u(1) = 0.
        let mut bp = BitWriter::new();
        bp.ue(0);
        bp.u(1, 1);
        bp.u(1, 0);
        // Picture timing SEI: cpb_removal_delay u(1) = 1,
        // dpb_output_delay u(1) = 0, pic_struct u(4) = 0.
        let mut pt = BitWriter::new();
        pt.u(1, 1);
        pt.u(1, 0);
        pt.u(4, 0);
        let mut nals = vec![sps_with_hrd(), hex_bytes(SPS_PPS[1])];
        if with_x264 {
            let mut ud = vec![0u8; 16];
            ud.extend_from_slice(b"x264 - core 10");
            nals.push(sei_nal(5, &ud));
        }
        nals.push(sei_nal(0, &bp.payload_bytes()));
        nals.push(sei_nal(1, &pt.payload_bytes()));
        // A slice triggers ff_h264_sei_process_picture_timing + framerate.
        nals.push(hex_bytes(IDR_PREFIX));
        nals
    }

    #[test]
    fn sei_buffering_period_hrd_state() {
        let (p, s, avctx) = parse_state(&annexb(&hrd_nals(false)));
        assert_eq!(p.sei.buffering_period.present, 1);
        assert_eq!(p.sei.picture_timing.present, 1);
        assert_eq!(p.sei.picture_timing.cpb_removal_delay, 1);
        assert_eq!(p.sei.picture_timing.dpb_output_delay, 0);
        assert_eq!(p.sei.picture_timing.pic_struct, 0);
        assert_eq!(s.dts_sync_point, 1);
        assert_eq!(s.dts_ref_dts_delta, 1);
        assert_eq!(s.pts_dts_delta, 0);
        // framerate = time_scale / (num_units_in_tick * 2) = 25 / 2
        // (x264_build == -1 does not double time_scale).
        assert_eq!(avctx.framerate(), AVRational::new(25, 2));
    }

    #[test]
    fn sei_picture_timing_x264_doubling() {
        // With an x264 build < 44 SEI, time_scale is doubled (25 -> 50)
        // before av_reduce: av_reduce(2, 50) = (1, 25) -> framerate 25 / 1
        // (vs 25 / 2 without the doubling).
        let (p, _, avctx) = parse_state(&annexb(&hrd_nals(true)));
        assert_eq!(p.sei.common.unregistered.x264_build, 10);
        assert_eq!(avctx.framerate(), AVRational::new(25, 1));
    }
}
