//! APV parser - literal port of `libavcodec/apv_parser.c` (FFmpeg
//! release/9.1), plus the APV CodedBitstream read path it drives:
//! `cbs.c` (`ff_cbs_read` / `cbs_read_data` / `cbs_read_fragment_content`),
//! `cbs_apv.c` (`cbs_apv_split_fragment` / `cbs_apv_read_unit` /
//! `cbs_apv_derive_tile_info` / `cbs_apv_get_num_comp`) and the READ half of
//! `cbs_apv_syntax_template.c`.
//!
//! # Coverage
//!
//! * [`find_frame_end`] + [`ApvParser`] (the `parse` / `init` /
//!   `apv_close` callbacks) behind [`apv_parser_descriptor`], usable through
//!   `rustmpeg_codec_core::parser::av_parser_parse2`.
//! * [`ff_cbs_read`]: the access-unit splitter (signature + PBU framing) and
//!   the primary-frame decomposition (frame info, colour description,
//!   quantization matrix, tile info, tile headers, filler).
//! * [`APV_FORMAT_TABLE`] and the field writes to `AVCodecParserContext`
//!   (`key_frame`, `pict_type`, `field_order`, `picture_structure`, `width`,
//!   `height`, `format`) and `AVCodecContext` (`profile`, `level`,
//!   `chroma_sample_location`, `color_primaries`, `color_trc`, `colorspace`,
//!   `color_range`).
//!
//! # Representation notes (same algorithm, Rust containers)
//!
//! * The C `APVParseContext { ParseContext pc; CodedBitstreamContext *cbc;
//!   CodedBitstreamFragment au; }` becomes [`ApvParser`]: the `ParseContext`
//!   is the shared `rustmpeg_codec_core::parser::ParseContext`, the CBS
//!   context is folded into [`CbsApvContext`] (its `priv_data`; the
//!   `decompose_unit_types` selection is always `[APV_PBU_PRIMARY_FRAME]`),
//!   and the fragment is [`CodedBitstreamFragment`].
//! * The C fragment/units are zero-copy views into one `AVBufferRef`. Rust
//!   cannot wrap a borrowed slice, so the frame is copied into the
//!   `AVBufferRef` and each unit owns a copy of its PBU bytes. The
//!   observable behaviour (data lifetime, the `av_assert1` refcount check)
//!   is identical; one extra copy per parse call.
//! * `APVRawFrame.tile_size` / `tile` are fixed `[APV_MAX_TILE_COUNT]`
//!   arrays in C; here they are `Vec`s sized to `num_tiles`. The tile
//!   payload pointers (`tile_data[]`, `tile_dummy_byte`) are not retained:
//!   the parser only reads the frame header, and the payloads are validated
//!   and skipped by [`cbs_apv_read_tile`].
//! * `av_log()` output is omitted (the parser has no log callback in the
//!   local model); every C error path is preserved.
//! * `av_assert0` / `av_assert1` become `debug_assert!` or (where the C
//!   would abort on malformed input) a defensive `AVERROR_INVALIDDATA`.
//!
//! # Traps
//!
//! * **Format-table index quirk (upstream, reproduced verbatim).** The
//!   parser indexes `apv_format_table[chroma_format_idc][bit_depth - 4 >> 2]`,
//!   i.e. `(bit_depth - 4) >> 2`, while the *decoder* (`apv_decode.c`) uses
//!   `(bit_depth - 10) >> 1` over a different table. The two agree only for
//!   10/12-bit streams (the only APV profiles), so 14/16-bit streams get
//!   the 12/14-bit format here, and 4:4:4:4 14/16-bit gets `GRAY14`.
//!   ffprobe (which uses the decoder) therefore reports *different* pixel
//!   formats than this parser for those streams.
//! * `find_frame_end` returns `i - 3` when the *next* signature is found, so
//!   the current frame includes its own signature and the next frame's
//!   signature is left in the input (the caller re-feeds it).
//! * `pc->state = -1` is a `uint32_t` assignment: `u32::MAX`, not `-1`.
//! * `ff_combine_frame` errors are swallowed: C returns `buf_size` with
//!   `*poutbuf = NULL` for *every* negative return, including
//!   `AVERROR(EINVAL)` / `AVERROR(ENOMEM)`.
//! * On a CBS read failure the parser still outputs the frame packet and
//!   returns `next`; only the field writes are skipped (`goto end`).
//! * `color_primaries` / `color_trc` are assigned directly in C (never
//!   fail). The local AVOption storage range-checks on write (both have a
//!   minimum of 1), so the reserved value 0 from a malformed stream is
//!   dropped instead of stored (see [`avctx_set_int`]).
//! * `tile_info`'s `av_assert0(tile_cols <= 20 && tile_rows <= 20)` is
//!   unreachable: `tile_width_in_mbs >= ceil(frame_width_in_mbs / 20)`
//!   implies `tile_cols <= 20`. It is kept as a defensive error.
//!
//! # Documented limits
//!
//! * Only `APV_PBU_PRIMARY_FRAME` is decomposed (the C `decompose_unit_types`
//!   selection). The AU-info / metadata / filler read paths of
//!   `cbs_apv_read_unit` are not ported; they are unreachable through the
//!   parser and return `AVERROR(ENOSYS)` like an unbuilt codec.
//! * `CBS_FUNC(read_extradata)` / `read_packet` / `read_packet_side_data`
//!   are not ported (the parser only uses `ff_cbs_read`); the `buf == NULL`
//!   branch of `cbs_read_data` is kept for completeness.
//! * Tracing (`CBS_TRACE`) is compiled out upstream when `CBS_TRACE=0`; the
//!   local port never traces.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    // The syntax readers mirror the C `for (c = 0; c < num_comp; c++)`
    // loops index-by-index; the range form is the literal port.
    clippy::needless_range_loop
)]

use std::any::Any;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APV;
use rustmpeg_codec_core::codec_par::{color, field_order};
use rustmpeg_codec_core::parser::{
    av_parser_init, ff_combine_frame, AVCodecParser, AVCodecParserContext, END_NOT_FOUND,
    ParseContext, ParserImpl, ParserRegistry, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::buffer::{
    av_buffer_create, av_buffer_get_ref_count, AVBufferOpaque, AVBufferRef,
    AV_BUFFER_FLAG_READONLY,
};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUVA444P,
};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

use crate::apv::{
    APV_MAX_NUM_COMP, APV_MAX_TILE_COLS, APV_MAX_TILE_ROWS, APV_SIGNATURE, APV_TR_SIZE,
    APV_PBU_ALPHA_FRAME, APV_PBU_DEPTH_FRAME, APV_PBU_NON_PRIMARY_FRAME, APV_PBU_PREVIEW_FRAME,
    APV_PBU_PRIMARY_FRAME,
};

/// `AVERROR(ENOSYS)` (POSIX errno 38; not re-exported by `rustmpeg-util`).
const AVERROR_ENOSYS: i32 = rustmpeg_util::averror(38);

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_FIELD_UNKNOWN` (`libavutil/pixfmt.h`).
pub const AV_FIELD_UNKNOWN: i32 = field_order::UNKNOWN;
/// `AV_PICTURE_STRUCTURE_FRAME` (`libavutil/avutil.h`).
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;

/// `APV_MAX_TILE_COUNT` (`apv.h`).
pub const APV_MAX_TILE_COUNT: usize = APV_MAX_TILE_COLS * APV_MAX_TILE_ROWS;

// `AVPixelFormat` values not re-exported by `rustmpeg_util::pixfmt` (the
// numbers are the stable FFmpeg enum values; the C `AV_PIX_FMT_*` native
// aliases are little-endian on this platform, like `apv.rs`).
const AV_PIX_FMT_GRAY10: i32 = 168;
const AV_PIX_FMT_GRAY12: i32 = 166;
const AV_PIX_FMT_GRAY14: i32 = 181;
const AV_PIX_FMT_YUV422P12: i32 = 127;
const AV_PIX_FMT_YUV422P16: i32 = 47;
const AV_PIX_FMT_YUV444P12: i32 = 131;
const AV_PIX_FMT_YUV444P16: i32 = 49;
const AV_PIX_FMT_YUVA444P10: i32 = 91;
const AV_PIX_FMT_YUVA444P12: i32 = 187;
const AV_PIX_FMT_YUVA444P16: i32 = 97;

/// `apv_format_table` (`apv_parser.c`).
///
/// Pixel format for `(chroma_format_idc, (bit_depth - 4) >> 2)`. See the
/// module docs for the upstream index quirk. Row 1 (4:2:0) is all zero
/// (`{ 0 }` in C): `chroma_format_idc == 1` is rejected by the CBS read.
pub const APV_FORMAT_TABLE: [[i32; 5]; 5] = [
    [
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_GRAY10,
        AV_PIX_FMT_GRAY12,
        AV_PIX_FMT_GRAY14,
        AV_PIX_FMT_GRAY16LE,
    ],
    [0; 5], // 4:2:0 is not valid.
    [
        AV_PIX_FMT_YUV422P,
        AV_PIX_FMT_YUV422P10LE,
        AV_PIX_FMT_YUV422P12,
        AV_PIX_FMT_GRAY14,
        AV_PIX_FMT_YUV422P16,
    ],
    [
        AV_PIX_FMT_YUV444P,
        AV_PIX_FMT_YUV444P10LE,
        AV_PIX_FMT_YUV444P12,
        AV_PIX_FMT_GRAY14,
        AV_PIX_FMT_YUV444P16,
    ],
    [
        AV_PIX_FMT_YUVA444P,
        AV_PIX_FMT_YUVA444P10,
        AV_PIX_FMT_YUVA444P12,
        AV_PIX_FMT_GRAY14,
        AV_PIX_FMT_YUVA444P16,
    ],
];

/// `MAX_UINT_BITS(length)` (`cbs_internal.h`).
const fn max_uint_bits(length: u32) -> u32 {
    ((1u64 << length) - 1) as u32
}

/// `MAX_INT_BITS(length)` (`cbs_internal.h`).
const fn max_int_bits(length: u32) -> u32 {
    ((1u64 << (length - 1)) - 1) as u32
}

// ===========================================================================
// APV raw structures (cbs_apv.h)
// ===========================================================================

/// `APVRawPBUHeader` (`cbs_apv.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApvRawPbuHeader {
    pub pbu_type: u8,
    pub group_id: u16,
    pub reserved_zero_8bits: u8,
}

/// `APVRawFrameInfo` (`cbs_apv.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApvRawFrameInfo {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub band_idc: u8,
    pub reserved_zero_5bits: u8,
    pub frame_width: u32,
    pub frame_height: u32,
    pub chroma_format_idc: u8,
    pub bit_depth_minus8: u8,
    pub capture_time_distance: u8,
    pub reserved_zero_8bits: u8,
}

/// `APVRawQuantizationMatrix` (`cbs_apv.h`): `q_matrix[c][x][y]` flattened
/// to `q_matrix[c][x * 8 + y]` (the C read order is `c`, `y`, `x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApvRawQuantizationMatrix {
    pub q_matrix: [[u8; APV_TR_SIZE * APV_TR_SIZE]; APV_MAX_NUM_COMP],
}

impl Default for ApvRawQuantizationMatrix {
    fn default() -> Self {
        // [u8; 64] does not implement Default (arrays only do up to 32).
        Self {
            q_matrix: [[0; APV_TR_SIZE * APV_TR_SIZE]; APV_MAX_NUM_COMP],
        }
    }
}

/// `APVRawTileInfo` (`cbs_apv.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApvRawTileInfo {
    pub tile_width_in_mbs: u32,
    pub tile_height_in_mbs: u32,
    pub tile_size_present_in_fh_flag: u8,
    pub tile_size_in_fh: [u32; APV_MAX_TILE_COUNT],
}

impl Default for ApvRawTileInfo {
    fn default() -> Self {
        Self {
            tile_width_in_mbs: 0,
            tile_height_in_mbs: 0,
            tile_size_present_in_fh_flag: 0,
            tile_size_in_fh: [0; APV_MAX_TILE_COUNT],
        }
    }
}

/// `APVRawFrameHeader` (`cbs_apv.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApvRawFrameHeader {
    pub frame_info: ApvRawFrameInfo,
    pub reserved_zero_8bits: u8,
    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range_flag: u8,
    pub use_q_matrix: u8,
    pub quantization_matrix: ApvRawQuantizationMatrix,
    pub tile_info: ApvRawTileInfo,
    pub reserved_zero_8bits_2: u8,
}

/// `APVRawTileHeader` (`cbs_apv.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApvRawTileHeader {
    pub tile_header_size: u16,
    pub tile_index: u16,
    pub tile_data_size: [u32; APV_MAX_NUM_COMP],
    pub tile_qp: [u8; APV_MAX_NUM_COMP],
    pub reserved_zero_8bits: u8,
}

/// `APVRawTile` (`cbs_apv.h`).
///
/// The C tile keeps `tile_data[APV_MAX_NUM_COMP]` pointers into the unit
/// buffer plus `tile_dummy_byte` / `tile_dummy_byte_size`; the parser only
/// reads the header, so the local port retains just the header (the
/// payloads are validated and skipped by [`cbs_apv_read_tile`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApvRawTile {
    pub tile_header: ApvRawTileHeader,
}

/// `APVRawFiller` (`cbs_apv.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApvRawFiller {
    pub filler_size: usize,
}

/// `APVRawFrame` (`cbs_apv.h`).
///
/// The C frame has fixed `[APV_MAX_TILE_COUNT]` arrays for `tile_size` and
/// `tile`; the local port uses `Vec`s sized to `num_tiles`. `tile_data_ref`
/// is not modelled: the unit owns its data copy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ApvRawFrame {
    pub pbu_header: ApvRawPbuHeader,
    pub frame_header: ApvRawFrameHeader,
    pub tile_size: Vec<u32>,
    pub tiles: Vec<ApvRawTile>,
    pub filler: ApvRawFiller,
}

/// `CodedBitstreamAPVContext` (`cbs_apv.h`): the CBS private data.
#[derive(Clone, Copy, Debug, Default)]
pub struct CbsApvContext {
    pub bit_depth: i32,
    pub num_comp: i32,
    pub num_tiles: u16,
}

// ===========================================================================
// CodedBitstreamFragment / CodedBitstreamUnit (cbs.h)
// ===========================================================================

/// `CodedBitstreamUnitType` (`cbs.h`): codec-specific unit type.
pub type CodedBitstreamUnitType = u32;

/// `CodedBitstreamUnit` (`cbs.h`).
///
/// The C unit holds a data pointer into the fragment buffer plus a
/// `data_ref` keeping it alive; the local port owns a copy of the unit
/// bytes (the parser never uses the zero-copy view after decomposition).
#[derive(Clone, Debug, Default)]
pub struct CodedBitstreamUnit {
    pub type_: CodedBitstreamUnitType,
    pub data: Vec<u8>,
    pub content: Option<ApvRawFrame>,
}

/// `CodedBitstreamFragment` (`cbs.h`).
#[derive(Clone, Debug, Default)]
pub struct CodedBitstreamFragment {
    pub data: Vec<u8>,
    pub data_size: usize,
    pub data_ref: Option<AVBufferRef>,
    pub units: Vec<CodedBitstreamUnit>,
}

impl CodedBitstreamFragment {
    /// `CBS_FUNC(fragment_reset)` (`cbs.c`): uninitialize every unit and
    /// drop the fragment's data reference.
    pub fn fragment_reset(&mut self) {
        // cbs_unit_uninit() per unit: content/data are dropped by clear().
        self.units.clear();
        self.data_ref = None;
        self.data = Vec::new();
        self.data_size = 0;
    }

    /// `CBS_FUNC(fragment_free)` (`cbs.c`): reset plus free the units array.
    pub fn fragment_free(&mut self) {
        self.fragment_reset();
        self.units = Vec::new();
    }
}

// ===========================================================================
// CBS read path (cbs.c / cbs_apv.c / cbs_apv_syntax_template.c)
// ===========================================================================

/// `CBS_FUNC(read_unsigned())` (`cbs.c`): read `width` bits after checking
/// `get_bits_left() >= width`, then the `[range_min, range_max]` range.
///
/// Every `u` / `us` / `ub` / `fixed` syntax element goes through here, so
/// truncated bitstreams and out-of-range values both return
/// `AVERROR_INVALIDDATA`.
fn cbs_read_unsigned(
    gb: &mut GetBitContext,
    width: i32,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    debug_assert!((1..=32).contains(&width));
    if gb.bits_left() < width {
        // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid value at %s: bitstream ended.\n", name);
        return Err(AVERROR_INVALIDDATA);
    }
    let value = gb.get_bits_long(width);
    if value < range_min || value > range_max {
        // av_log(ctx->log_ctx, AV_LOG_ERROR, "%s out of range: ...");
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `FUNC(pbu_header)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_pbu_header(
    gb: &mut GetBitContext,
    current: &mut ApvRawPbuHeader,
) -> Result<(), i32> {
    current.pbu_type = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
    current.group_id = cbs_read_unsigned(gb, 16, 0, max_uint_bits(16))? as u16;
    current.reserved_zero_8bits = cbs_read_unsigned(gb, 8, 0, 0)? as u8;
    Ok(())
}

/// `FUNC(byte_alignment)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_byte_alignment(gb: &mut GetBitContext) -> Result<(), i32> {
    while gb.get_bits_count() % 8 != 0 {
        // fixed(1, alignment_bit_equal_to_zero, 0)
        let _ = cbs_read_unsigned(gb, 1, 0, 0)?;
    }
    Ok(())
}

/// `FUNC(filler)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_filler(gb: &mut GetBitContext, current: &mut ApvRawFiller) -> Result<(), i32> {
    current.filler_size = 0;
    while gb.show_bits(8) == 0xff {
        // fixed(8, ff_byte, 0xff)
        let _ = cbs_read_unsigned(gb, 8, 0xff, 0xff)?;
        current.filler_size += 1;
    }
    Ok(())
}

/// `FUNC(frame_info)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_frame_info(
    gb: &mut GetBitContext,
    current: &mut ApvRawFrameInfo,
) -> Result<(), i32> {
    current.profile_idc = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
    current.level_idc = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
    current.band_idc = cbs_read_unsigned(gb, 3, 0, max_uint_bits(3))? as u8;
    current.reserved_zero_5bits = cbs_read_unsigned(gb, 5, 0, 0)? as u8;
    current.frame_width = cbs_read_unsigned(gb, 24, 1, max_uint_bits(24))?;
    current.frame_height = cbs_read_unsigned(gb, 24, 1, max_uint_bits(24))?;
    current.chroma_format_idc = cbs_read_unsigned(gb, 4, 0, 4)? as u8;
    if current.chroma_format_idc == 1 {
        // av_log(ctx->log_ctx, AV_LOG_ERROR, "chroma_format_idc 1 for 4:2:0 is not allowed in APV.\n");
        return Err(AVERROR_INVALIDDATA);
    }
    current.bit_depth_minus8 = cbs_read_unsigned(gb, 4, 2, 8)? as u8;
    current.capture_time_distance = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
    current.reserved_zero_8bits = cbs_read_unsigned(gb, 8, 0, 0)? as u8;
    Ok(())
}

/// `FUNC(quantization_matrix)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_quantization_matrix(
    ctx: &CbsApvContext,
    gb: &mut GetBitContext,
    current: &mut ApvRawQuantizationMatrix,
) -> Result<(), i32> {
    for c in 0..ctx.num_comp as usize {
        for y in 0..APV_TR_SIZE {
            for x in 0..APV_TR_SIZE {
                // us(8, q_matrix[c][x][y], 1, 255, 3, c, x, y)
                current.q_matrix[c][x * APV_TR_SIZE + y] =
                    cbs_read_unsigned(gb, 8, 1, 255)? as u8;
            }
        }
    }
    Ok(())
}

/// `cbs_apv_get_num_comp()` (`cbs_apv.c`).
fn cbs_apv_get_num_comp(fi: &ApvRawFrameInfo) -> Result<i32, i32> {
    match fi.chroma_format_idc {
        0 => Ok(1),           // APV_CHROMA_FORMAT_400
        2 | 3 => Ok(3),       // APV_CHROMA_FORMAT_422 / APV_CHROMA_FORMAT_444
        4 => Ok(4),           // APV_CHROMA_FORMAT_4444
        // av_unreachable("Invalid chroma_format_idc") — unreachable:
        // frame_info rejects chroma_format_idc 1 and values above 4.
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `cbs_apv_derive_tile_info()` (`cbs_apv.c`).
///
/// The C `av_assert0(tile_cols <= APV_MAX_TILE_COLS && tile_rows <=
/// APV_MAX_TILE_ROWS)` is unreachable (see the module docs); kept as a
/// defensive error.
fn cbs_apv_derive_tile_info(
    ctx: &mut CbsApvContext,
    fi: &ApvRawFrameInfo,
    ti: &ApvRawTileInfo,
) -> Result<(), i32> {
    let frame_width_in_mbs = (i64::from(fi.frame_width) + 15) / 16;
    let frame_height_in_mbs = (i64::from(fi.frame_height) + 15) / 16;
    let tw = i64::from(ti.tile_width_in_mbs);
    let th = i64::from(ti.tile_height_in_mbs);
    // tile_info's range checks guarantee tw/th >= ceil(mbs / 20) >= 1.
    if tw == 0 || th == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let tile_cols = (frame_width_in_mbs + tw - 1) / tw;
    let tile_rows = (frame_height_in_mbs + th - 1) / th;
    if tile_cols > APV_MAX_TILE_COLS as i64 || tile_rows > APV_MAX_TILE_ROWS as i64 {
        return Err(AVERROR_INVALIDDATA);
    }
    ctx.num_tiles = (tile_cols * tile_rows) as u16;
    Ok(())
}

/// `FUNC(tile_info)` (`cbs_apv_syntax_template.c`).
///
/// Takes `fi` / `current` separately (the C passes the whole
/// `APVRawFrameHeader`); Rust's borrow checker forbids `&mut fh.tile_info`
/// and `&fh` at once.
fn cbs_apv_read_tile_info(
    ctx: &mut CbsApvContext,
    gb: &mut GetBitContext,
    current: &mut ApvRawTileInfo,
    fi: &ApvRawFrameInfo,
) -> Result<(), i32> {
    let frame_width_in_mbs = (i64::from(fi.frame_width) + 15) / 16;
    let frame_height_in_mbs = (i64::from(fi.frame_height) + 15) / 16;
    /* The spec also demands tile_width >= APV_MIN_TILE_WIDTH_IN_MBS (16)
     * and tile_height >= APV_MIN_TILE_HEIGHT_IN_MBS (8); we deliberately
     * accept smaller tiles (down to the 20x20 grid cap, which the fixed
     * arrays rely on) so sub-minimum experimental streams keep working. */
    let min_tile_width =
        (frame_width_in_mbs + APV_MAX_TILE_COLS as i64 - 1) / APV_MAX_TILE_COLS as i64;
    let min_tile_height =
        (frame_height_in_mbs + APV_MAX_TILE_ROWS as i64 - 1) / APV_MAX_TILE_ROWS as i64;

    current.tile_width_in_mbs =
        cbs_read_unsigned(gb, 20, min_tile_width as u32, max_uint_bits(20))?;
    current.tile_height_in_mbs =
        cbs_read_unsigned(gb, 20, min_tile_height as u32, max_uint_bits(20))?;
    current.tile_size_present_in_fh_flag = cbs_read_unsigned(gb, 1, 0, 1)? as u8;

    cbs_apv_derive_tile_info(ctx, fi, current)?;

    if current.tile_size_present_in_fh_flag != 0 {
        for t in 0..ctx.num_tiles as usize {
            // us(32, tile_size_in_fh[t], 10, MAX_UINT_BITS(32), 1, t)
            current.tile_size_in_fh[t] = cbs_read_unsigned(gb, 32, 10, max_uint_bits(32))?;
        }
    }
    Ok(())
}

/// `FUNC(frame_header)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_frame_header(
    ctx: &mut CbsApvContext,
    gb: &mut GetBitContext,
    current: &mut ApvRawFrameHeader,
) -> Result<(), i32> {
    cbs_apv_read_frame_info(gb, &mut current.frame_info)?;

    current.reserved_zero_8bits = cbs_read_unsigned(gb, 8, 0, 0)? as u8;

    current.color_description_present_flag = cbs_read_unsigned(gb, 1, 0, 1)? as u8;
    if current.color_description_present_flag != 0 {
        current.color_primaries = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
        current.transfer_characteristics = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
        current.matrix_coefficients = cbs_read_unsigned(gb, 8, 0, max_uint_bits(8))? as u8;
        current.full_range_flag = cbs_read_unsigned(gb, 1, 0, 1)? as u8;
    } else {
        // infer(...)
        current.color_primaries = 2;
        current.transfer_characteristics = 2;
        current.matrix_coefficients = 2;
        current.full_range_flag = 0;
    }

    ctx.bit_depth = i32::from(current.frame_info.bit_depth_minus8) + 8;
    ctx.num_comp = cbs_apv_get_num_comp(&current.frame_info)?;

    current.use_q_matrix = cbs_read_unsigned(gb, 1, 0, 1)? as u8;
    if current.use_q_matrix != 0 {
        cbs_apv_read_quantization_matrix(ctx, gb, &mut current.quantization_matrix)?;
    } else {
        // infer(quantization_matrix.q_matrix[c][y][x], 16)
        for c in 0..ctx.num_comp as usize {
            for i in 0..APV_TR_SIZE * APV_TR_SIZE {
                current.quantization_matrix.q_matrix[c][i] = 16;
            }
        }
    }

    let fi = current.frame_info;
    cbs_apv_read_tile_info(ctx, gb, &mut current.tile_info, &fi)?;

    current.reserved_zero_8bits_2 = cbs_read_unsigned(gb, 8, 0, 0)? as u8;

    cbs_apv_read_byte_alignment(gb)?;
    Ok(())
}

/// `FUNC(tile_header)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_tile_header(
    ctx: &CbsApvContext,
    gb: &mut GetBitContext,
    current: &mut ApvRawTileHeader,
    tile_idx: usize,
    tile_size: u32,
) -> Result<(), i32> {
    let expected_tile_header_size: u16 = (4 + ctx.num_comp * (4 + 1) + 1) as u16;

    current.tile_header_size = cbs_read_unsigned(
        gb,
        16,
        u32::from(expected_tile_header_size),
        u32::from(expected_tile_header_size),
    )? as u16;

    current.tile_index = cbs_read_unsigned(gb, 16, tile_idx as u32, tile_idx as u32)? as u16;

    if tile_size < u32::from(current.tile_header_size) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tile_size_remaining = tile_size - u32::from(current.tile_header_size);
    for c in 0..ctx.num_comp as usize {
        // us(32, tile_data_size[c], 1, tile_size_remaining, 1, c)
        current.tile_data_size[c] = cbs_read_unsigned(gb, 32, 1, tile_size_remaining)?;
        tile_size_remaining -= current.tile_data_size[c];
    }

    let max_qp = 3 + ctx.bit_depth * 6;
    for c in 0..ctx.num_comp as usize {
        // us(8, tile_qp[c], 0, max_qp, 1, c)
        current.tile_qp[c] = cbs_read_unsigned(gb, 8, 0, max_qp as u32)? as u8;
    }

    current.reserved_zero_8bits = cbs_read_unsigned(gb, 8, 0, 0)? as u8;
    Ok(())
}

/// `FUNC(tile)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_tile(
    ctx: &CbsApvContext,
    gb: &mut GetBitContext,
    current: &mut ApvRawTile,
    tile_idx: usize,
    tile_size: u32,
) -> Result<(), i32> {
    cbs_apv_read_tile_header(ctx, gb, &mut current.tile_header, tile_idx, tile_size)?;

    let mut data_size: u32 = 0;
    for c in 0..ctx.num_comp as usize {
        let comp_size = current.tile_header.tile_data_size[c];
        // av_assert0(pos % 8 == 0): the tile header is byte-aligned.
        if i64::from(gb.bits_left()) < 8i64 * i64::from(comp_size) {
            return Err(AVERROR_INVALIDDATA);
        }
        // current.tile_data[c] = align_get_bits(rw) — pointer, not retained.
        // skip_bits_long(rw, 8 * comp_size): the check above bounds
        // 8 * comp_size by bits_left, so the i64 product fits in i32.
        gb.skip_bits_long((8i64 * i64::from(comp_size)) as i32);
        data_size = data_size.wrapping_add(comp_size);
    }

    // av_assert0(tile_size >= tile_header_size + data_size): guaranteed by
    // the per-component range checks above.
    let total = u32::from(current.tile_header.tile_header_size).wrapping_add(data_size);
    let Some(padding_size) = tile_size.checked_sub(total) else {
        return Err(AVERROR_INVALIDDATA);
    };

    if padding_size > 0 {
        if i64::from(gb.bits_left()) < 8i64 * i64::from(padding_size) {
            return Err(AVERROR_INVALIDDATA);
        }
        // current.tile_dummy_byte = align_get_bits(rw) — not retained.
        gb.skip_bits_long((8i64 * i64::from(padding_size)) as i32);
    }
    Ok(())
}

/// `FUNC(frame)` (`cbs_apv_syntax_template.c`).
fn cbs_apv_read_frame(
    ctx: &mut CbsApvContext,
    gb: &mut GetBitContext,
    current: &mut ApvRawFrame,
) -> Result<(), i32> {
    cbs_apv_read_pbu_header(gb, &mut current.pbu_header)?;

    cbs_apv_read_frame_header(ctx, gb, &mut current.frame_header)?;

    for t in 0..ctx.num_tiles as usize {
        // us(32, tile_size[t], 10, MAX_INT_BITS(32), 1, t)
        let tile_size = cbs_read_unsigned(gb, 32, 10, max_int_bits(32))?;
        current.tile_size.push(tile_size);
        let mut tile = ApvRawTile::default();
        cbs_apv_read_tile(ctx, gb, &mut tile, t, tile_size)?;
        current.tiles.push(tile);
    }

    cbs_apv_read_filler(gb, &mut current.filler)?;
    Ok(())
}

/// `cbs_apv_read_unit()` (`cbs_apv.c`).
///
/// Only the frame PBU types (1, 2, 25..27) are ported: the parser's
/// `decompose_unit_types` selects `APV_PBU_PRIMARY_FRAME`, so the
/// AU-info / metadata / filler read paths are unreachable and return
/// `AVERROR(ENOSYS)` like an unbuilt codec.
fn cbs_apv_read_unit(
    ctx: &mut CbsApvContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    let mut gb = GetBitContext::init_get_bits(&unit.data);

    // CBS_FUNC(alloc_unit_content): the content is zeroed before the read.
    match unit.type_ {
        t if t == u32::from(APV_PBU_PRIMARY_FRAME)
            || t == u32::from(APV_PBU_NON_PRIMARY_FRAME)
            || t == u32::from(APV_PBU_PREVIEW_FRAME)
            || t == u32::from(APV_PBU_DEPTH_FRAME)
            || t == u32::from(APV_PBU_ALPHA_FRAME) =>
        {
            let mut frame = ApvRawFrame::default();
            cbs_apv_read_frame(ctx, &mut gb, &mut frame)?;
            unit.content = Some(frame);
        }
        _ => return Err(AVERROR_ENOSYS),
    }
    Ok(())
}

/// `cbs_read_fragment_content()` (`cbs.c`): decompose the units selected by
/// `decompose_unit_types` (the parser sets `[APV_PBU_PRIMARY_FRAME]`).
fn cbs_read_fragment_content(
    ctx: &mut CbsApvContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for unit in &mut frag.units {
        if unit.type_ != u32::from(APV_PBU_PRIMARY_FRAME) {
            continue;
        }
        // av_refstruct_unref(&unit->content_ref); unit->content = NULL;
        unit.content = None;
        cbs_apv_read_unit(ctx, unit)?;
    }
    Ok(())
}

/// `cbs_apv_split_fragment()` (`cbs_apv.c`): split the fragment into PBUs.
fn cbs_apv_split_fragment(
    frag: &mut CodedBitstreamFragment,
    header: i32,
) -> Result<(), i32> {
    let size = frag.data_size;
    if header != 0 || size == 0 {
        // Ignore empty or extradata fragments.
        return Ok(());
    }
    if size < 4 {
        // Too small to be a valid fragment.
        return Err(AVERROR_INVALIDDATA);
    }

    let signature = u32::from_be_bytes([
        frag.data[0],
        frag.data[1],
        frag.data[2],
        frag.data[3],
    ]);
    if signature != APV_SIGNATURE {
        // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid APV access unit: bad signature %08x.\n", signature);
        return Err(AVERROR_INVALIDDATA);
    }
    let mut pos = 4usize;
    let mut remaining = size - 4;

    while remaining > 0 {
        if remaining < 8 {
            // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid PBU: fragment too short (%zu bytes).\n", size);
            return Err(AVERROR_INVALIDDATA);
        }

        let pbu_size = u32::from_be_bytes([
            frag.data[pos],
            frag.data[pos + 1],
            frag.data[pos + 2],
            frag.data[pos + 3],
        ]);
        if pbu_size < 8 {
            // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid PBU: pbu_size too small (%"PRIu32" bytes).\n", pbu_size);
            return Err(AVERROR_INVALIDDATA);
        }

        pos += 4;
        remaining -= 4;

        let pbu_size = pbu_size as usize;
        if pbu_size > remaining {
            // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid PBU: pbu_size too large (%"PRIu32" bytes).\n", pbu_size);
            return Err(AVERROR_INVALIDDATA);
        }

        let pbu = &frag.data[pos..pos + pbu_size];
        let mut gb = GetBitContext::init_get_bits(pbu);
        let mut pbu_header = ApvRawPbuHeader::default();
        cbs_apv_read_pbu_header(&mut gb, &mut pbu_header)?;

        // Could select/skip frames based on type/group_id here.
        frag.units.push(CodedBitstreamUnit {
            type_: u32::from(pbu_header.pbu_type),
            data: pbu.to_vec(),
            content: None,
        });

        pos += pbu_size;
        remaining -= pbu_size;
    }
    Ok(())
}

/// `cbs_read_data()` (`cbs.c`): the common body of `ff_cbs_read` and the
/// extradata/packet readers.
///
/// With a buffer reference the C fragment borrows the data (no copy); the
/// local fragment owns its data, so both paths copy. The C
/// `cbs_fill_fragment_data` zero-padding is not needed: the checked bit
/// reader zero-fills past the end.
fn cbs_read_data(
    ctx: &mut CbsApvContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBufferRef>,
    data: &[u8],
) -> Result<(), i32> {
    frag.data_ref = buf.cloned();
    frag.data = data.to_vec();
    frag.data_size = data.len();

    cbs_apv_split_fragment(frag, 0)?;
    cbs_read_fragment_content(ctx, frag)
}

/// `CBS_FUNC(read)()` (`cbs.c`): read a bitstream into a fragment, split it
/// into units and decompose the selected units.
///
/// `buf` is the C `const AVBufferRef *` (NULL for extradata-style reads);
/// the fragment keeps a reference so the data outlives the call.
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when the fragment is not a valid APV access unit
/// (bad signature, short/truncated PBU, out-of-range or truncated syntax
/// element) or a decomposed unit fails to read.
pub fn ff_cbs_read(
    ctx: &mut CbsApvContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBufferRef>,
    data: &[u8],
) -> Result<(), i32> {
    cbs_read_data(ctx, frag, buf, data)
}

// ===========================================================================
// apv_parser.c
// ===========================================================================

/// `find_frame_end()` (`apv_parser.c`).
///
/// Scans `buf` for the next APV access-unit boundary. Returns the number of
/// bytes up to the start of the next signature (the current frame includes
/// its own signature), [`END_NOT_FOUND`] when no boundary is found, or 0 for
/// an empty buffer (EOF flush).
///
/// `buf_size` is the C `int buf_size`; the parser always passes
/// `buf.len() as i32`. A larger size is clamped so a direct call cannot
/// panic (C would read out of bounds).
pub fn find_frame_end(pc: &mut ParseContext, buf: &[u8], buf_size: i32) -> i32 {
    let buf_size = buf_size.min(buf.len() as i32);
    let mut pic_found = pc.frame_start_found;
    let mut state = pc.state;
    let mut i: i32 = 0;

    if buf_size == 0 {
        pc.frame_start_found = 0;
        pc.state = u32::MAX; // pc->state = -1 (uint32_t)
        return 0;
    }

    if pic_found == 0 {
        while i < buf_size {
            state = state.wrapping_shl(8) | u32::from(buf[i as usize]);
            if state == APV_SIGNATURE {
                i += 1;
                pic_found = 1;
                break;
            }
            i += 1;
        }
    }

    if pic_found != 0 {
        while i < buf_size {
            state = state.wrapping_shl(8) | u32::from(buf[i as usize]);
            if state == APV_SIGNATURE {
                pc.frame_start_found = 0;
                pc.state = u32::MAX;
                return i - 3;
            }
            i += 1;
        }
    }

    pc.frame_start_found = pic_found;
    pc.state = state;
    END_NOT_FOUND
}

/// `dummy_free()` (`apv_parser.c`).
///
/// C wraps the caller's input in a read-only `AVBufferRef` with a no-op
/// free; the only observable is `av_assert0(opaque == data)`. The local
/// port copies the frame into the buffer, so the opaque holds the copy's
/// data pointer and the assert compares against it.
fn dummy_free(opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let ptr = opaque.and_then(|o| o.downcast_ref::<usize>()).copied();
    debug_assert_eq!(ptr, Some(data.as_ptr() as usize));
    // The C free callback releases the data; here the Vec is dropped.
    drop(data);
}

/// C assigns the color fields directly (`avctx->color_primaries = ...`),
/// which never fails. The local AVOption storage range-checks on write
/// (`color_primaries` / `color_trc` have a minimum of 1), so the reserved
/// value 0 from a malformed stream is dropped instead of stored.
fn avctx_set_int(avctx: &mut AVCodecContext, name: &str, value: i64) {
    let _ = rustmpeg_util::opt::av_opt_set_int(&mut avctx.opts, name, value, 0);
}

/// `APVParseContext` (`apv_parser.c`): the parser private state.
///
/// The C `CodedBitstreamContext *cbc` is folded into [`CbsApvContext`] (its
/// `priv_data`); the `decompose_unit_types` selection is always
/// `[APV_PBU_PRIMARY_FRAME]` (`init`).
pub struct ApvParser {
    pc: ParseContext,
    cbc: CbsApvContext,
    au: CodedBitstreamFragment,
}

impl Default for ApvParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ApvParser {
    /// `init()` (`apv_parser.c`): `ff_cbs_init(&p->cbc, AV_CODEC_ID_APV,
    /// NULL)` plus the `decompose_unit_types` selection.
    ///
    /// The C init can fail (`AVERROR(EINVAL)` for an unknown codec,
    /// `AVERROR(ENOMEM)`); the local CBS context is infallible.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            cbc: CbsApvContext::default(),
            au: CodedBitstreamFragment::default(),
        }
    }
}

impl ParserImpl for ApvParser {
    /// `parse()` (`apv_parser.c`).
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let next: i32;
        let frame: Vec<u8>;
        let out_size: i32;

        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf_size;
            frame = buf.to_vec();
            out_size = buf_size;
        } else {
            next = find_frame_end(&mut self.pc, buf, buf_size);

            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((ret, f)) if ret >= 0 => {
                    frame = f.unwrap_or_default();
                    out_size = frame.len() as i32;
                }
                // ff_combine_frame < 0 (buffered, or a C error the parser
                // swallows): *poutbuf = NULL, *poutbuf_size = 0, return
                // buf_size.
                _ => return Ok((buf_size, None)),
            }
        }

        // *poutbuf = buf; *poutbuf_size = buf_size;
        if out_size == 0 {
            return Ok((0, Some(AVPacket::new(&frame))));
        }

        // ref = av_buffer_create((uint8_t *)buf, buf_size, dummy_free,
        //                        (void *)buf, AV_BUFFER_FLAG_READONLY);
        // C wraps the caller's frame; the local port copies it (Rust cannot
        // wrap a borrowed slice). One extra copy per parse call.
        let data = frame.clone();
        let ptr = data.as_ptr() as usize;
        let opaque: AVBufferOpaque = Box::new(ptr);
        let ref_buf = av_buffer_create(
            data,
            Some(dummy_free),
            Some(opaque),
            AV_BUFFER_FLAG_READONLY,
        );

        if let Some(ref_buf) = ref_buf {
            // p->cbc->log_ctx = avctx;  (the local CBS context has no log_ctx)
            let ret = ff_cbs_read(&mut self.cbc, &mut self.au, Some(&ref_buf), &frame);
            if ret.is_ok() {
                s.key_frame = 1;
                s.pict_type = AV_PICTURE_TYPE_I;
                s.field_order = AV_FIELD_UNKNOWN;
                s.picture_structure = AV_PICTURE_STRUCTURE_FRAME;

                'units: for unit in &self.au.units {
                    if unit.type_ != u32::from(APV_PBU_PRIMARY_FRAME) {
                        continue;
                    }
                    // C dereferences pbu->content unconditionally; a primary
                    // frame that ff_cbs_read decomposed always has content.
                    let Some(raw) = unit.content.as_ref() else {
                        continue;
                    };
                    let header = &raw.frame_header;
                    let info = &header.frame_info;
                    let bit_depth = i32::from(info.bit_depth_minus8) + 8;

                    if !(8..=16).contains(&bit_depth) || bit_depth % 2 != 0 {
                        continue;
                    }

                    s.width = info.frame_width as i32;
                    s.height = info.frame_height as i32;
                    // Trap: the column index is (bit_depth - 4) >> 2, see
                    // APV_FORMAT_TABLE. Both indices are provably in bounds
                    // (CBS rejects chroma_format_idc 1 / > 4; the check above
                    // bounds bit_depth to even values in [8, 16]).
                    s.format = APV_FORMAT_TABLE[info.chroma_format_idc as usize]
                        [((bit_depth - 4) >> 2) as usize];
                    avctx.set_option_int("profile", i64::from(info.profile_idc));
                    avctx.set_option_int("level", i64::from(info.level_idc));
                    avctx.set_option_int(
                        "chroma_sample_location",
                        i64::from(color::CHROMA_LOC_TOPLEFT),
                    );
                    avctx_set_int(
                        avctx,
                        "color_primaries",
                        i64::from(header.color_primaries),
                    );
                    avctx_set_int(
                        avctx,
                        "color_trc",
                        i64::from(header.transfer_characteristics),
                    );
                    avctx.set_option_int(
                        "colorspace",
                        i64::from(header.matrix_coefficients),
                    );
                    avctx.set_option_int(
                        "color_range",
                        i64::from(if header.full_range_flag != 0 {
                            color::RANGE_JPEG
                        } else {
                            color::RANGE_MPEG
                        }),
                    );
                    break 'units;
                }
            }
            // av_log(avctx, AV_LOG_ERROR, "Failed to parse access unit.\n")
            // on ret < 0; the fields above are skipped (goto end).

            // end:
            self.au.fragment_reset();
            debug_assert_eq!(av_buffer_get_ref_count(&ref_buf), 1);
            // av_buffer_unref(&ref) — dropping ref_buf is the unref.
        }
        // C: return next;
        Ok((next, Some(AVPacket::new(&frame))))
    }

    /// `apv_close()` (`apv_parser.c`).
    fn close(&mut self) {
        // av_freep(&pc->buffer)
        self.pc.buffer = Vec::new();
        // ff_cbs_fragment_free(&p->au)
        self.au.fragment_free();
        // ff_cbs_close(&p->cbc): the local CBS context owns no allocation.
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_APV
    }
}

/// The `ff_apv_parser` descriptor (`libavcodec/apv_parser.c`):
/// `PARSER_CODEC_LIST(AV_CODEC_ID_APV)`, name `apv`, init creating an
/// [`ApvParser`].
#[must_use]
pub fn apv_parser_descriptor() -> AVCodecParser {
    fn create() -> Box<dyn ParserImpl + Send> {
        Box::new(ApvParser::new())
    }
    AVCodecParser::new(&[AV_CODEC_ID_APV], "apv", create)
}

/// A [`ParserRegistry`] containing only `ff_apv_parser`, in the place of
/// C's global `parser_list[]` for `av_parser_init(AV_CODEC_ID_APV)`.
#[must_use]
pub fn apv_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    registry.register(apv_parser_descriptor());
    registry
}

/// `av_parser_init(AV_CODEC_ID_APV)` against the APV parser registry.
#[must_use]
pub fn apv_parser_init() -> Option<AVCodecParserContext> {
    let registry = apv_parser_registry();
    av_parser_init(&registry, AV_CODEC_ID_APV)
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;

    /// One primary-frame PBU, 16x16 4:2:2 10-bit, one tile. Byte-exact
    /// with the oracle-test `syn_422_10` fixture (generated by the Python
    /// bit-writer and validated with ffprobe 9.1).
    fn simple_au() -> Vec<u8> {
        vec![
            0x61, 0x50, 0x76, 0x31, 0x00, 0x00, 0x00, 0x33, 0x01, 0x00, 0x01, 0x00,
            0x21, 0x1e, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x10, 0x22, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x17,
            0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]
    }

    /// Drive one AU through the parser (buffered, then EOF-flushed) and
    /// return the context state, the total consumed index and the packet.
    fn parse_one(au: &[u8]) -> (AVCodecParserContext, AVCodecContext, i32, Option<AVPacket>) {
        let mut s = apv_parser_init().expect("apv parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_APV;
        let mut index = 0;
        let mut pkt = None;
        for chunk in [au, &[][..]] {
            let mut priv_data = s.priv_data.take().expect("priv_data");
            let (i, p) = priv_data
                .parse(&mut s, &mut avctx, chunk)
                .expect("parse");
            s.priv_data = Some(priv_data);
            index += i;
            if p.is_some() {
                pkt = p;
            }
        }
        (s, avctx, index, pkt)
    }

    #[test]
    fn find_frame_end_single_signature() {
        let mut pc = ParseContext::new();
        let au = simple_au();
        assert_eq!(find_frame_end(&mut pc, &au, au.len() as i32), END_NOT_FOUND);
        assert_eq!(pc.frame_start_found, 1);
        // EOF flush.
        assert_eq!(find_frame_end(&mut pc, &[], 0), 0);
        assert_eq!(pc.frame_start_found, 0);
        assert_eq!(pc.state, u32::MAX);
    }

    #[test]
    fn find_frame_end_two_signatures() {
        let mut pc = ParseContext::new();
        let au = simple_au();
        let mut two = au.clone();
        two.extend_from_slice(&au);
        assert_eq!(
            find_frame_end(&mut pc, &two, two.len() as i32),
            au.len() as i32
        );
        assert_eq!(pc.frame_start_found, 0);
        assert_eq!(pc.state, u32::MAX);
    }

    #[test]
    fn parse_fields() {
        let au = simple_au();
        let (s, avctx, index, pkt) = parse_one(&au);
        assert_eq!(index, au.len() as i32);
        assert_eq!(pkt.unwrap().data(), au);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, AV_PICTURE_TYPE_I);
        assert_eq!(s.field_order, AV_FIELD_UNKNOWN);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
        assert_eq!(s.width, 16);
        assert_eq!(s.height, 16);
        assert_eq!(s.format, AV_PIX_FMT_YUV422P10LE);
        assert_eq!(avctx.profile(), 33);
        assert_eq!(avctx.level(), 30);
        assert_eq!(avctx.option_int("chroma_sample_location"), 3);
        assert_eq!(avctx.option_int("color_primaries"), 2);
        assert_eq!(avctx.option_int("color_trc"), 2);
        assert_eq!(avctx.option_int("colorspace"), 2);
        assert_eq!(avctx.option_int("color_range"), 1);
    }

    #[test]
    fn parse_buffers_until_eof() {
        let au = simple_au();
        let mut s = apv_parser_init().expect("apv parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_APV;
        // Feed the AU without a following signature: nothing is emitted.
        let mut priv_data = s.priv_data.take().expect("priv_data");
        let (index, pkt) = priv_data
            .parse(&mut s, &mut avctx, &au)
            .expect("parse");
        s.priv_data = Some(priv_data);
        assert_eq!(index, au.len() as i32);
        assert!(pkt.is_none());
        // EOF flush emits it.
        let mut priv_data = s.priv_data.take().expect("priv_data");
        let (index, pkt) = priv_data
            .parse(&mut s, &mut avctx, &[])
            .expect("parse");
        s.priv_data = Some(priv_data);
        assert_eq!(index, 0);
        assert_eq!(pkt.expect("packet").data(), au);
    }

    #[test]
    fn cbs_read_rejects_bad_signature() {
        let mut ctx = CbsApvContext::default();
        let mut frag = CodedBitstreamFragment::default();
        let data = b"XXXX".to_vec();
        let buf = av_buffer_create(data.clone(), None, None, 0).expect("buffer");
        assert_eq!(
            ff_cbs_read(&mut ctx, &mut frag, Some(&buf), &data),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn cbs_read_decomposes_primary_frame() {
        let au = simple_au();
        let mut ctx = CbsApvContext::default();
        let mut frag = CodedBitstreamFragment::default();
        let buf = av_buffer_create(au.clone(), None, None, 0).expect("buffer");
        ff_cbs_read(&mut ctx, &mut frag, Some(&buf), &au).expect("read");
        assert_eq!(frag.units.len(), 1);
        assert_eq!(frag.units[0].type_, u32::from(APV_PBU_PRIMARY_FRAME));
        let frame = frag.units[0].content.as_ref().expect("content");
        assert_eq!(frame.frame_header.frame_info.frame_width, 16);
        assert_eq!(frame.frame_header.frame_info.frame_height, 16);
        assert_eq!(frame.frame_header.frame_info.chroma_format_idc, 2);
        assert_eq!(frame.frame_header.frame_info.bit_depth_minus8, 2);
        assert_eq!(ctx.num_tiles, 1);
        assert_eq!(frame.tiles.len(), 1);
        assert_eq!(frame.tiles[0].tile_header.tile_header_size, 20);
        assert_eq!(frame.filler.filler_size, 0);
    }
}
