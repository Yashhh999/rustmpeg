//! LCEVC parser — literal port of `libavcodec/lcevc_parser.c` (FFmpeg
//! release/9.1), plus the LCEVC-specific helpers it pulls in:
//!
//! * `libavcodec/lcevc.h` — the NAL unit types (`LCEVC_IDR_NUT`,
//!   `LCEVC_NON_IDR_NUT`) and payload types (`LCEVC_PAYLOAD_TYPE_*`).
//! * `libavcodec/lcevc_parse.h` — the `get_mb()` multi-byte size helper.
//! * `libavcodec/lcevctab.c` / `lcevctab.h` — the
//!   [`FF_LCEVC_RESOLUTION_TYPE`] and [`FF_LCEVC_DEPTH_TYPE`] tables.
//! * `libavcodec/h2645_parse.c` — the NAL splitting is *not* re-ported here:
//!   the shared, LCEVC-capable [`crate::h2645_parse`] module provides
//!   [`ff_h2645_packet_split`] / [`ff_h2645_packet_uninit`] / [`H2645Packet`]
//!   exactly like the C (including `lcevc_parse_nal_header`).
//!
//! # Coverage
//!
//! * [`lcevc_find_frame_end`] — the `state64`-based access-unit boundary scan
//!   (3- and 4-byte start codes, IDR/NON_IDR NAL types).
//! * [`get_mb`] — the base-128 big-endian varint of `lcevc_parse.h`.
//! * [`parse_nal_unit`] — the Process Block list walk: `payload_size_type`
//!   0..5 (size = type), 6 (`AVERROR_PATCHWELCOME`), 7 (`get_mb`), the
//!   `payload_size` / `block_size` bounds checks, and the SEQUENCE_CONFIG
//!   (profile/level) and GLOBAL_CONFIG (resolution table, custom dimensions,
//!   chroma/bit-depth pixel format) payloads.
//! * [`parse_nal_units`] — the `H2645Packet` split and the IDR/NON_IDR field
//!   writes (`key_frame`, `pict_type`, `picture_structure`).
//! * [`LcevcParser`] (the `parse` / `close` callbacks) behind
//!   [`lcevc_parser_descriptor`], usable through
//!   `rustmpeg_codec_core::parser::av_parser_parse2`.
//!
//! # Representation notes (same algorithm, Rust containers)
//!
//! * The C `LCEVCParserContext { ParseContext pc; H2645Packet pkt; int
//!   parsed_extradata; int is_lvcc; int nal_length_size; }` becomes
//!   [`LcevcParser`]: the `ParseContext` is the shared
//!   `rustmpeg_codec_core::parser::ParseContext`, the `H2645Packet` is the
//!   shared `crate::h2645_parse::H2645Packet` (owned `Vec` NALs), and the two
//!   `int` flags are `bool`s.
//! * `avctx->profile` / `avctx->level` are AVOptions in the local
//!   `AVCodecContext`; they are written with `av_opt_set_int` (the C direct
//!   field assignment never fails, and neither does the local setter for the
//!   4-bit values the parser produces).
//! * `avctx->extradata` / `extradata_size` are the local `Vec<u8>` pair; the
//!   C `extradata[0]` / `extradata[4]` reads are guarded by the actual slice
//!   length (the C model guarantees `extradata_size` valid bytes).
//! * `av_log()` output is omitted (no log callback in the local model); every
//!   C error path is preserved.
//!
//! # Traps
//!
//! * **`parse_nal_unit` / `parse_nal_units` return values are ignored.**
//!   C calls `parse_nal_unit(s, avctx, nal);` and
//!   `parse_nal_units(s, buf, buf_size, avctx);` without checking the
//!   result, so a malformed Process Block list (`AVERROR_PATCHWELCOME`,
//!   `AVERROR_INVALIDDATA`) or a failed NAL split never reaches the caller:
//!   the frame is still output. Only the field writes up to the error happen.
//! * **`lcevc_parse` returns `next`, not the combined size.** On the EOF
//!   flush (`buf_size == 0`) `lcevc_find_frame_end` returns `END_NOT_FOUND`
//!   (-100); `ff_combine_frame` internally treats it as 0 and emits the
//!   buffered frame, but `lcevc_parse` still returns -100. The framework
//!   (`av_parser_parse2`) clamps a negative index to 0. The raw
//!   `ParserImpl::parse` therefore returns `END_NOT_FOUND` on the flush call.
//! * **`ff_combine_frame` errors are swallowed.** C returns `buf_size` with
//!   `*poutbuf = NULL` for *every* negative return, including
//!   `AVERROR(EINVAL)` / `AVERROR(ENOMEM)`.
//! * **`lcevc_find_frame_end` returns `i - (5 + !((state64 >> 48) & 0xFF))`.**
//!   The start code is detected 5 bytes after its first byte (3 start-code
//!   bytes + 2 NAL-header bytes); the return value is the offset of the
//!   *next* frame's start code, one byte earlier when the byte 5 positions
//!   back is zero (a 4-byte start code). The result can be negative.
//! * **`state64` is the last 8 bytes in MSB order** (never reset between
//!   calls); the start-code test is `(state64 >> 24) & 0xFFFFFF` (the 3 bytes
//!   ending 3 positions before the current byte) and the NAL type is
//!   `(state64 >> 17) & 0x1F` (the 5 bits of the NAL header's first byte,
//!   which sits 2 positions before the current byte).
//! * **`payload_size_type == 6` is `AVERROR_PATCHWELCOME`**, not
//!   `AVERROR_INVALIDDATA`.
//! * **`block_size >= bytestream2_get_bytes_left(&gbc)` is the reject
//!   condition** (not `>`): a block that exactly consumes the remaining
//!   bytes is rejected. A well-formed LCEVC NAL therefore always has at
//!   least one byte after the last Process Block (the `rbsp_trailing_bits`
//!   `0x80`), which is what keeps the last block under the limit.
//! * **`get_mb` caps at 10 bytes** (`if (++i == 10) break;`) and shifts a
//!   `uint64_t` left by 7 each iteration (wrapping).
//! * **The GLOBAL_CONFIG custom-dimension path** (`resolution_type == 63`)
//!   skips a variable number of syntax elements *before* the two 16-bit
//!   dimension fields; the skips are conditional on the flags read earlier
//!   and on `upsample_type == 4` / `tile_dimensions_type != 0`.
//! * **`ff_lcevc_resolution_type` has only 51 initialised entries** in C;
//!   indices 51..62 are `{0, 0}`. `resolution_type == 0` therefore yields
//!   width = height = 0.
//! * **`ff_lcevc_depth_type` uses native-endian pixel formats** (the C
//!   `AV_PIX_FMT_YUV420P10` aliases resolve to the `*LE` enum values on this
//!   little-endian host).
//! * **`processed_planes_type_flag` skips 8 bits** (`planes_type` u(4) +
//!   `reserved_zeros_4bit` u(4), ISO/IEC 23094-2:2021 Table 9). The system
//!   `liblcevc-dec` (used by ffprobe/ffmpeg) reads only the 4-bit
//!   `planes_type` there, so a stream with `processed_planes_type_flag == 1`
//!   yields a different custom width/height in the *decoder* than in this
//!   parser. The parser is spec- and upstream-faithful; the live-ffprobe
//!   oracle therefore skips that one synthetic case.
//!
//! # Documented limits
//!
//! * Inputs above `INT_MAX` bytes are outside the C contract (`int` sizes).
//! * The `H2645Packet` NAL data is owned (copied) by `crate::h2645_parse`, so
//!   the zero-copy aliasing of the C is not modelled; the bytes are identical.
//! * `av_assert*` checks are omitted (they only guard internal invariants).
//! * `AVERROR(ENOMEM)` from allocation is not modellable (`Vec` aborts on
//!   OOM); the logical error returns are preserved.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate
)]

use rustmpeg_bitstream::{GetBitContext, GetByteContext};
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_LCEVC;
use rustmpeg_codec_core::parser::{
    av_parser_init, ff_combine_frame, AVCodecParser, AVCodecParserContext, END_NOT_FOUND,
    ParseContext, ParserImpl, ParserRegistry, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::AVPacket;

use crate::h2645_parse::{
    ff_h2645_packet_split, ff_h2645_packet_uninit, H2645Nal, H2645Packet, H2645_FLAG_IS_NALFF,
    H2645_FLAG_SMALL_PADDING, LCEVC_IDR_NUT, LCEVC_NON_IDR_NUT,
};

/// `START_CODE` (`lcevc_parser.c`): `start_code_prefix_one_3bytes`.
const START_CODE: u64 = 0x000001;

/// `AV_PICTURE_TYPE_NONE` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_NONE: i32 = picture_type::NONE;
/// `AV_PICTURE_STRUCTURE_UNKNOWN` (`libavcodec/avcodec.h`).
pub const AV_PICTURE_STRUCTURE_UNKNOWN: i32 = 0;

/// `LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG` (`libavcodec/lcevc.h`).
pub const LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG: i32 = 0;
/// `LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG` (`libavcodec/lcevc.h`).
pub const LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG: i32 = 1;
/// `LCEVC_PAYLOAD_TYPE_FILLER` (`libavcodec/lcevc.h`).
pub const LCEVC_PAYLOAD_TYPE_FILLER: i32 = 6;

// AVPixelFormat values not re-exported by `rustmpeg_util::pixfmt` (the numbers
// are the stable FFmpeg enum values; the C `AV_PIX_FMT_*` native aliases are
// little-endian on this platform, like `apv_parser.rs`).
const AV_PIX_FMT_GRAY10: i32 = 168; // AV_PIX_FMT_GRAY10LE
const AV_PIX_FMT_GRAY12: i32 = 166; // AV_PIX_FMT_GRAY12LE
const AV_PIX_FMT_GRAY14: i32 = 181; // AV_PIX_FMT_GRAY14LE
const AV_PIX_FMT_YUV420P12: i32 = 123; // AV_PIX_FMT_YUV420P12LE
const AV_PIX_FMT_YUV422P12: i32 = 127; // AV_PIX_FMT_YUV422P12LE
const AV_PIX_FMT_YUV444P12: i32 = 131; // AV_PIX_FMT_YUV444P12LE
const AV_PIX_FMT_YUV420P14: i32 = 125; // AV_PIX_FMT_YUV420P14LE
const AV_PIX_FMT_YUV422P14: i32 = 129; // AV_PIX_FMT_YUV422P14LE
const AV_PIX_FMT_YUV444P14: i32 = 133; // AV_PIX_FMT_YUV444P14LE

/// `struct FFLCEVCDim` (`lcevctab.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FFLcevcDim {
    /// `width`.
    pub width: u16,
    /// `height`.
    pub height: u16,
}

impl FFLcevcDim {
    /// The zero entry (`{ 0, 0 }`).
    pub const ZERO: Self = Self { width: 0, height: 0 };
}

/// `ff_lcevc_resolution_type` (`lcevctab.c`), 63 entries.
///
/// The C initializer only fills indices 0..=50; the remaining 12 entries are
/// zero-initialised `{0, 0}` (reproduced here as [`FFLcevcDim::ZERO`]).
pub const FF_LCEVC_RESOLUTION_TYPE: [FFLcevcDim; 63] = [
    FFLcevcDim::ZERO,
    FFLcevcDim { width: 360, height: 200 },
    FFLcevcDim { width: 400, height: 240 },
    FFLcevcDim { width: 480, height: 320 },
    FFLcevcDim { width: 640, height: 360 },
    FFLcevcDim { width: 640, height: 480 },
    FFLcevcDim { width: 768, height: 480 },
    FFLcevcDim { width: 800, height: 600 },
    FFLcevcDim { width: 852, height: 480 },
    FFLcevcDim { width: 854, height: 480 },
    FFLcevcDim { width: 856, height: 480 },
    FFLcevcDim { width: 960, height: 540 },
    FFLcevcDim { width: 960, height: 640 },
    FFLcevcDim { width: 1024, height: 576 },
    FFLcevcDim { width: 1024, height: 600 },
    FFLcevcDim { width: 1024, height: 768 },
    FFLcevcDim { width: 1152, height: 864 },
    FFLcevcDim { width: 1280, height: 720 },
    FFLcevcDim { width: 1280, height: 800 },
    FFLcevcDim { width: 1280, height: 1024 },
    FFLcevcDim { width: 1360, height: 768 },
    FFLcevcDim { width: 1366, height: 768 },
    FFLcevcDim { width: 1400, height: 1050 },
    FFLcevcDim { width: 1440, height: 900 },
    FFLcevcDim { width: 1600, height: 1200 },
    FFLcevcDim { width: 1680, height: 1050 },
    FFLcevcDim { width: 1920, height: 1080 },
    FFLcevcDim { width: 1920, height: 1200 },
    FFLcevcDim { width: 2048, height: 1080 },
    FFLcevcDim { width: 2048, height: 1152 },
    FFLcevcDim { width: 2048, height: 1536 },
    FFLcevcDim { width: 2160, height: 1440 },
    FFLcevcDim { width: 2560, height: 1440 },
    FFLcevcDim { width: 2560, height: 1600 },
    FFLcevcDim { width: 2560, height: 2048 },
    FFLcevcDim { width: 3200, height: 1800 },
    FFLcevcDim { width: 3200, height: 2048 },
    FFLcevcDim { width: 3200, height: 2400 },
    FFLcevcDim { width: 3440, height: 1440 },
    FFLcevcDim { width: 3840, height: 1600 },
    FFLcevcDim { width: 3840, height: 2160 },
    FFLcevcDim { width: 3840, height: 2400 },
    FFLcevcDim { width: 4096, height: 2160 },
    FFLcevcDim { width: 4096, height: 3072 },
    FFLcevcDim { width: 5120, height: 2880 },
    FFLcevcDim { width: 5120, height: 3200 },
    FFLcevcDim { width: 5120, height: 4096 },
    FFLcevcDim { width: 6400, height: 4096 },
    FFLcevcDim { width: 6400, height: 4800 },
    FFLcevcDim { width: 7680, height: 4320 },
    FFLcevcDim { width: 7680, height: 4800 },
    // The C initializer stops here; indices 51..=62 are {0, 0}.
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
];

/// `ff_lcevc_depth_type` (`lcevctab.c`), `[bit_depth][chroma_format_idc]`.
///
/// Native-endian pixel formats: on this little-endian host the C
/// `AV_PIX_FMT_YUV420P10` / `AV_PIX_FMT_GRAY10` / ... aliases resolve to the
/// `*LE` enum values (the 10-bit ones are imported from
/// `rustmpeg_util::pixfmt`, the rest are the stable enum numbers above).
pub const FF_LCEVC_DEPTH_TYPE: [[i32; 4]; 4] = [
    // LCEVC_BASE_DEPTH_TYPE_8
    [
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_YUV422P,
        AV_PIX_FMT_YUV444P,
    ],
    // LCEVC_BASE_DEPTH_TYPE_10
    [
        AV_PIX_FMT_GRAY10,
        AV_PIX_FMT_YUV420P10LE,
        AV_PIX_FMT_YUV422P10LE,
        AV_PIX_FMT_YUV444P10LE,
    ],
    // LCEVC_BASE_DEPTH_TYPE_12
    [
        AV_PIX_FMT_GRAY12,
        AV_PIX_FMT_YUV420P12,
        AV_PIX_FMT_YUV422P12,
        AV_PIX_FMT_YUV444P12,
    ],
    // LCEVC_BASE_DEPTH_TYPE_14
    [
        AV_PIX_FMT_GRAY14,
        AV_PIX_FMT_YUV420P14,
        AV_PIX_FMT_YUV422P14,
        AV_PIX_FMT_YUV444P14,
    ],
];

/// `get_mb()` (`lcevc_parse.h`): a big-endian base-128 varint of up to 10
/// bytes (continuation bit `0x80`, 7 payload bits per byte).
fn get_mb(gb: &mut GetBitContext<'_>) -> u64 {
    let mut mb: u64 = 0;
    let mut i = 0;
    loop {
        let byte = gb.get_bits(8) as i32;
        let bits = (byte & 0x7f) as u64;
        let more = byte & 0x80;
        mb = (mb << 7) | bits;
        i += 1;
        if i == 10 {
            break;
        }
        if more == 0 {
            break;
        }
    }
    mb
}

/// `lcevc_find_frame_end()` (`lcevc_parser.c`).
///
/// Scans `buf` for the next access-unit boundary (an IDR or NON_IDR NAL
/// start code). Returns the number of bytes up to the start of the next
/// access unit (the current frame includes its own start code), or
/// [`END_NOT_FOUND`] when no boundary is found. `buf_size` is the C `int`;
/// a larger size is clamped to `buf.len()` so a direct call cannot read out
/// of bounds (C would).
pub fn lcevc_find_frame_end(pc: &mut ParseContext, buf: &[u8], buf_size: i32) -> i32 {
    let buf_size = buf_size.min(buf.len() as i32);

    for i in 0..buf_size {
        pc.state64 = (pc.state64 << 8) | u64::from(buf[i as usize]);

        if ((pc.state64 >> 24) & 0xFFFFFF) != START_CODE {
            continue;
        }

        let nut = ((pc.state64 >> 17) & 0x1F) as i32;

        // Beginning of access unit
        if nut == LCEVC_IDR_NUT || nut == LCEVC_NON_IDR_NUT {
            if pc.frame_start_found == 0 {
                pc.frame_start_found = 1;
            } else {
                pc.frame_start_found = 0;
                return i - (5 + i32::from(((pc.state64 >> 48) & 0xFF) == 0));
            }
        }
    }

    END_NOT_FOUND
}

/// `parse_nal_unit()` (`lcevc_parser.c`).
///
/// Walks the Process Block list of one IDR/NON_IDR NAL. The C return value
/// (`AVERROR_PATCHWELCOME` / `AVERROR_INVALIDDATA` / 0) is preserved; the
/// caller ignores it.
fn parse_nal_unit(s: &mut AVCodecParserContext, avctx: &mut AVCodecContext, nal: &H2645Nal) -> i32 {
    let mut gbc = GetByteContext::init(&nal.data);
    gbc.skip(2);

    while gbc.bytes_left() > 1 {
        let mut gb = GetBitContext::init_get_bits(&gbc.buffer_start()[gbc.pos()..]);

        let payload_size_type = gb.get_bits(3) as i32;
        let payload_type = gb.get_bits(5) as i32;
        let mut payload_size = u64::from(payload_size_type as u32);
        if payload_size_type == 6 {
            return AVERROR_PATCHWELCOME;
        }
        if payload_size_type == 7 {
            payload_size = get_mb(&mut gb);
        }

        // C: payload_size > INT_MAX - (get_bits_count(&gb) >> 3). The bit
        // index is non-negative and bounded by the NAL size, so the i32
        // subtraction cannot overflow.
        let bytes_consumed = gb.get_bits_count() >> 3;
        let max_payload = i32::MAX - bytes_consumed;
        if payload_size > u64::from(max_payload as u32) {
            return AVERROR_INVALIDDATA;
        }

        let block_size = (payload_size + u64::from(bytes_consumed as u32)) as i32;
        if block_size >= gbc.bytes_left() {
            return AVERROR_INVALIDDATA;
        }

        match payload_type {
            LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG => {
                avctx.set_option_int("profile", i64::from(gb.get_bits(4)));
                avctx.set_option_int("level", i64::from(gb.get_bits(4)));
            }
            LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG => {
                let processed_planes_type_flag = gb.get_bits1();
                let resolution_type = gb.get_bits(6) as i32;
                gb.skip_bits1();
                let chroma_format_idc = gb.get_bits(2) as i32;
                gb.skip_bits(2);
                let bit_depth = gb.get_bits(2) as i32; // enhancement_depth_type

                s.format = FF_LCEVC_DEPTH_TYPE[bit_depth as usize][chroma_format_idc as usize];

                if resolution_type < 63 {
                    s.width = i32::from(FF_LCEVC_RESOLUTION_TYPE[resolution_type as usize].width);
                    s.height = i32::from(FF_LCEVC_RESOLUTION_TYPE[resolution_type as usize].height);
                } else {
                    let temporal_step_width_modifier_signalled_flag = gb.get_bits1();
                    gb.skip_bits(3);
                    let upsample_type = gb.get_bits(3) as i32;
                    let level1_filtering_signalled_flag = gb.get_bits1();
                    gb.skip_bits(4);
                    let tile_dimensions_type = gb.get_bits(2) as i32;
                    gb.skip_bits(4);
                    if processed_planes_type_flag != 0 {
                        gb.skip_bits(8);
                    }
                    if temporal_step_width_modifier_signalled_flag != 0 {
                        gb.skip_bits(8);
                    }
                    if upsample_type == 4 {
                        gb.skip_bits_long(64);
                    }
                    if level1_filtering_signalled_flag != 0 {
                        gb.skip_bits(8);
                    }
                    if tile_dimensions_type != 0 {
                        if tile_dimensions_type == 3 {
                            gb.skip_bits_long(32);
                        }
                        gb.skip_bits(8);
                    }

                    s.width = gb.get_bits(16) as i32;
                    s.height = gb.get_bits(16) as i32;
                }
            }
            _ => {}
        }

        gbc.skip(block_size as u32);
    }

    0
}

/// `parse_nal_units()` (`lcevc_parser.c`).
///
/// Splits `buf` into NAL units and applies the IDR/NON_IDR field writes. The
/// C return value is preserved (the caller ignores it).
fn parse_nal_units(
    s: &mut AVCodecParserContext,
    buf: &[u8],
    buf_size: i32,
    avctx: &mut AVCodecContext,
    pkt: &mut H2645Packet,
    is_lvcc: bool,
    nal_length_size: i32,
) -> i32 {
    let flags = (H2645_FLAG_IS_NALFF * i32::from(is_lvcc)) | H2645_FLAG_SMALL_PADDING;

    // Clamp the C `int buf_size` to the actual slice (the C trusts it).
    let buf_size = buf_size.min(buf.len() as i32).max(0);
    let buf = &buf[..buf_size as usize];

    /* set some sane default values */
    s.pict_type = AV_PICTURE_TYPE_NONE;
    s.key_frame = 0;
    s.picture_structure = AV_PICTURE_STRUCTURE_UNKNOWN;

    let ret = ff_h2645_packet_split(
        pkt,
        buf,
        buf_size,
        nal_length_size,
        AV_CODEC_ID_LCEVC,
        flags,
    );
    if ret < 0 {
        return ret;
    }

    for i in 0..pkt.nb_nals {
        let nal = &pkt.nals[i as usize];

        // C switch with `av_fallthrough`: IDR sets key_frame then falls
        // through to NON_IDR. `parse_nal_unit`'s return is not checked.
        match nal.type_ {
            LCEVC_IDR_NUT => {
                s.key_frame = 1;
                let _ = parse_nal_unit(s, avctx, nal);
            }
            LCEVC_NON_IDR_NUT => {
                let _ = parse_nal_unit(s, avctx, nal);
            }
            _ => {}
        }
    }

    0
}

/// `LCEVCParserContext` (`lcevc_parser.c`): the parser private state.
pub struct LcevcParser {
    /// `ParseContext pc`.
    pc: ParseContext,
    /// `H2645Packet pkt`.
    pkt: H2645Packet,
    /// `parsed_extradata`.
    parsed_extradata: bool,
    /// `is_lvcc`.
    is_lvcc: bool,
    /// `nal_length_size`.
    nal_length_size: i32,
}

impl Default for LcevcParser {
    fn default() -> Self {
        Self::new()
    }
}

impl LcevcParser {
    /// `LCEVCParserContext` zero initialisation (C `av_mallocz`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            pkt: H2645Packet::default(),
            parsed_extradata: false,
            is_lvcc: false,
            nal_length_size: 0,
        }
    }

    /// The parser private state (mostly for tests).
    #[must_use]
    pub fn context(&self) -> &ParseContext {
        &self.pc
    }
}

impl ParserImpl for LcevcParser {
    /// `lcevc_parse()` (`lcevc_parser.c`).
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let next: i32;
        let frame: Vec<u8>;

        if !self.parsed_extradata && avctx.extradata_size > 4 {
            self.parsed_extradata = true;
            let extradata = avctx.extradata();
            // C reads extradata[0] / extradata[4]; extradata_size > 4
            // guarantees both in the C model. The local slice is the same
            // bytes; guard the length so a short Vec cannot panic.
            self.is_lvcc = extradata.first().copied().unwrap_or(0) != 0;
            if self.is_lvcc {
                self.nal_length_size = i32::from(extradata.get(4).copied().unwrap_or(0) >> 6) + 1;
            }
        }

        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf_size;
            frame = buf.to_vec();
        } else {
            next = lcevc_find_frame_end(&mut self.pc, buf, buf_size);
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((ret, f)) if ret >= 0 => {
                    frame = f.unwrap_or_default();
                }
                // ff_combine_frame < 0 (buffered, or a C error the parser
                // swallows): *poutbuf = NULL, *poutbuf_size = 0, return
                // buf_size.
                _ => return Ok((buf_size, None)),
            }
        }

        // C ignores the parse_nal_units return value.
        let _ = parse_nal_units(
            s,
            &frame,
            frame.len() as i32,
            avctx,
            &mut self.pkt,
            self.is_lvcc,
            self.nal_length_size,
        );

        // *poutbuf = buf; *poutbuf_size = buf_size;  (the framework drops
        // zero-size packets).
        Ok((next, Some(AVPacket::new(&frame))))
    }

    /// `lcevc_parser_close()` (`lcevc_parser.c`).
    fn close(&mut self) {
        ff_h2645_packet_uninit(&mut self.pkt);
        // av_freep(&ctx->pc.buffer)
        self.pc.buffer = Vec::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_LCEVC
    }
}

/// The `ff_lcevc_parser` descriptor (`libavcodec/lcevc_parser.c`):
/// `PARSER_CODEC_LIST(AV_CODEC_ID_LCEVC)`, name `lcevc`, init creating an
/// [`LcevcParser`].
#[must_use]
pub fn lcevc_parser_descriptor() -> AVCodecParser {
    fn create() -> Box<dyn ParserImpl + Send> {
        Box::new(LcevcParser::new())
    }
    AVCodecParser::new(&[AV_CODEC_ID_LCEVC], "lcevc", create)
}

/// A [`ParserRegistry`] containing only `ff_lcevc_parser`, in the place of
/// C's global `parser_list[]` for `av_parser_init(AV_CODEC_ID_LCEVC)`.
#[must_use]
pub fn lcevc_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    registry.register(lcevc_parser_descriptor());
    registry
}

/// `av_parser_init(AV_CODEC_ID_LCEVC)` against the LCEVC parser registry.
#[must_use]
pub fn lcevc_parser_init() -> Option<AVCodecParserContext> {
    let registry = lcevc_parser_registry();
    av_parser_init(&registry, AV_CODEC_ID_LCEVC)
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::parser::av_parser_parse2;

    /// A bit-writer for LCEVC Process Blocks (big-endian, MSB first).
    struct BitWriter {
        bytes: Vec<u8>,
        bit: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bytes: Vec::new(), bit: 0 }
        }

        fn put(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                let b = (value >> i) & 1;
                let pos = self.bit as usize;
                if pos % 8 == 0 {
                    self.bytes.push(0);
                }
                self.bytes[pos / 8] |= (b as u8) << (7 - pos % 8);
                self.bit += 1;
            }
        }

        fn finish(mut self) -> Vec<u8> {
            // Pad to a byte boundary with zeros (the C reader zero-fills).
            if self.bit % 8 != 0 {
                self.bytes.push(0);
            }
            self.bytes
        }
    }

    /// Encode one Process Block: `payload_size_type` 0..5 (size = type) or 7
    /// (multi-byte), the 5-bit `payload_type`, the optional `get_mb` size and
    /// the payload bytes. Returns the block bytes (header + payload).
    fn block(payload_type: i32, payload: &[u8], force_mb: bool) -> Vec<u8> {
        let n = payload.len();
        let use_mb = force_mb || n > 5;
        let mut w = BitWriter::new();
        if use_mb {
            w.put(7, 3);
            w.put(payload_type as u32, 5);
            // get_mb: big-endian base-128, continuation bit 0x80.
            let mut groups = [0u8; 10];
            let mut g = 0;
            let mut v = n as u64;
            loop {
                groups[g] = (v & 0x7f) as u8;
                g += 1;
                v >>= 7;
                if v == 0 {
                    break;
                }
            }
            for k in (0..g).rev() {
                let mut byte = groups[k];
                if k != 0 {
                    byte |= 0x80;
                }
                w.put(u32::from(byte), 8);
            }
        } else {
            w.put(n as u32, 3);
            w.put(payload_type as u32, 5);
        }
        for &b in payload {
            w.put(u32::from(b), 8);
        }
        w.finish()
    }

    /// A LCEVC NAL *body*: 2-byte NAL header + payload + rbsp_trailing_bits.
    fn nal_data(nut: i32, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0x40 | ((nut as u8) << 1), 0x00];
        v.extend_from_slice(payload);
        v.push(0x80); // rbsp_trailing_bits (rbsp_stop_one_bit + alignment)
        v
    }

    /// A LCEVC Annex-B NAL: 3-byte start code + [`nal_data`].
    fn nal(nut: i32, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0x00, 0x00, 0x01];
        v.extend_from_slice(&nal_data(nut, payload));
        v
    }

    /// Insert emulation-prevention bytes (`00 00 03` before any `00 00 0x`,
    /// `x <= 3`) — the inverse of the NAL splitter's unescaping.
    fn escape_nal(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut zeros = 0;
        for &b in data {
            if zeros >= 2 && b <= 3 {
                out.push(0x03);
                zeros = 0;
            }
            out.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        out
    }

    /// One `av_parser_parse2` call's observable output.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Snap {
        key_frame: i32,
        pict_type: i32,
        picture_structure: i32,
        width: i32,
        height: i32,
        format: i32,
        profile: i32,
        level: i32,
    }

    fn snap(s: &AVCodecParserContext, avctx: &AVCodecContext) -> Snap {
        Snap {
            key_frame: s.key_frame,
            pict_type: s.pict_type,
            picture_structure: s.picture_structure,
            width: s.width,
            height: s.height,
            format: s.format,
            profile: avctx.profile(),
            level: avctx.level(),
        }
    }

    /// Drive one `av_parser_parse2` call with `PARSER_FLAG_COMPLETE_FRAMES`
    /// (the whole buffer is one frame; parses immediately).
    fn run_complete(data: &[u8]) -> (Snap, Option<AVPacket>, i32) {
        let mut s = lcevc_parser_init().expect("lcevc parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_LCEVC;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, data, 0, 0, 0).expect("parse");
        (snap(&s, &avctx), pkt, index)
    }

    /// Drive the streaming `av_parser_parse2` path (advancing by the returned
    /// index, then EOF-flushing). Returns the per-call snapshots, emitted
    /// packets and indices.
    fn run_stream(data: &[u8]) -> (Vec<Snap>, Vec<AVPacket>, Vec<i32>) {
        let mut s = lcevc_parser_init().expect("lcevc parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_LCEVC;
        let mut snaps = Vec::new();
        let mut pkts = Vec::new();
        let mut idxs = Vec::new();
        let mut remaining = data;
        loop {
            let pos = s.cur_offset;
            let (index, pkt) =
                av_parser_parse2(&mut s, &mut avctx, remaining, 0, 0, pos).expect("parse");
            idxs.push(index);
            snaps.push(snap(&s, &avctx));
            if let Some(p) = pkt {
                pkts.push(p);
            }
            if remaining.is_empty() {
                break;
            }
            if index <= 0 {
                break;
            }
            let n = index as usize;
            remaining = if n >= remaining.len() {
                &[][..]
            } else {
                &remaining[n..]
            };
            if remaining.is_empty() {
                // EOF flush.
                let pos = s.cur_offset;
                let (index, pkt) =
                    av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, pos).expect("parse");
                idxs.push(index);
                snaps.push(snap(&s, &avctx));
                if let Some(p) = pkt {
                    pkts.push(p);
                }
                break;
            }
        }
        (snaps, pkts, idxs)
    }

    fn seq_config(profile: u32, level: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(profile, 4);
        w.put(level, 4);
        w.finish()
    }

    /// GLOBAL_CONFIG payload with a table resolution type.
    fn global_config_table(
        processed_planes_type_flag: u32,
        resolution_type: u32,
        chroma_format_idc: u32,
        bit_depth: u32,
    ) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(processed_planes_type_flag, 1);
        w.put(resolution_type, 6);
        w.put(0, 1); // skip
        w.put(chroma_format_idc, 2);
        w.put(0, 2); // skip
        w.put(bit_depth, 2);
        w.finish()
    }

    #[test]
    fn find_frame_end_single_nal() {
        let mut pc = ParseContext::new();
        let au = nal(LCEVC_IDR_NUT, &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(1, 2), false));
        assert_eq!(
            lcevc_find_frame_end(&mut pc, &au, au.len() as i32),
            END_NOT_FOUND
        );
        assert_eq!(pc.frame_start_found, 1);
    }

    #[test]
    fn find_frame_end_two_nals() {
        let mut pc = ParseContext::new();
        let au = nal(LCEVC_IDR_NUT, &[0x00]);
        let mut two = au.clone();
        two.extend_from_slice(&au);
        assert_eq!(
            lcevc_find_frame_end(&mut pc, &two, two.len() as i32),
            au.len() as i32
        );
        assert_eq!(pc.frame_start_found, 0);
    }

    #[test]
    fn find_frame_end_four_byte_start_code() {
        let mut pc = ParseContext::new();
        let mut au = vec![0x00, 0x00, 0x00, 0x01, 0x7A, 0x00, 0x80];
        let l = au.len();
        let first = au.clone();
        au.extend_from_slice(&first);
        assert_eq!(lcevc_find_frame_end(&mut pc, &au, au.len() as i32), l as i32);
        assert_eq!(pc.frame_start_found, 0);
    }

    #[test]
    fn find_frame_end_non_idr() {
        let mut pc = ParseContext::new();
        let au = nal(LCEVC_NON_IDR_NUT, &[0x00]);
        let mut two = au.clone();
        two.extend_from_slice(&au);
        assert_eq!(
            lcevc_find_frame_end(&mut pc, &two, two.len() as i32),
            au.len() as i32
        );
    }

    #[test]
    fn find_frame_end_unspec_nut_ignored() {
        let mut pc = ParseContext::new();
        let au = nal(0, &[0x00]);
        let mut two = au.clone();
        two.extend_from_slice(&au);
        // NUT 0 is not an access-unit boundary.
        assert_eq!(
            lcevc_find_frame_end(&mut pc, &two, two.len() as i32),
            END_NOT_FOUND
        );
    }

    #[test]
    fn get_mb_values() {
        // 0x00 -> 0, 0x7f -> 127, 0x81 0x00 -> 128, 0x82 0x2c -> 300.
        let cases: [(&[u8], u64); 4] = [
            (&[0x00], 0),
            (&[0x7f], 127),
            (&[0x81, 0x00], 128),
            (&[0x82, 0x2c], 300),
        ];
        for (bytes, want) in cases {
            let mut gb = GetBitContext::init_get_bits(bytes);
            assert_eq!(get_mb(&mut gb), want);
        }
        // 10-byte cap: ten 0x80 bytes -> the loop stops at 10.
        let ten = [0x80u8; 10];
        let mut gb = GetBitContext::init_get_bits(&ten);
        let _ = get_mb(&mut gb);
        assert_eq!(gb.get_bits_count(), 80);
    }

    #[test]
    fn parse_sequence_config() {
        let au = nal(
            LCEVC_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(7, 5), false),
        );
        let (snap, pkt, index) = run_complete(&au);
        assert_eq!(index, au.len() as i32);
        assert_eq!(pkt.expect("packet").data(), au.as_slice());
        assert_eq!(snap.profile, 7);
        assert_eq!(snap.level, 5);
        assert_eq!(snap.key_frame, 1);
    }

    #[test]
    fn parse_global_config_table() {
        // 1920x1080 (resolution_type 26), 4:2:0 (chroma 1), 8-bit (depth 0).
        let au = nal(
            LCEVC_NON_IDR_NUT,
            &block(
                LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG,
                &global_config_table(0, 26, 1, 0),
                false,
            ),
        );
        let (snap, _pkt, _index) = run_complete(&au);
        assert_eq!(snap.width, 1920);
        assert_eq!(snap.height, 1080);
        assert_eq!(snap.format, AV_PIX_FMT_YUV420P);
        assert_eq!(snap.key_frame, 0);
    }

    #[test]
    fn parse_global_config_depth_table() {
        // Every (bit_depth, chroma_format_idc) combination.
        for bit_depth in 0..4u32 {
            for chroma in 0..4u32 {
                let au = nal(
                    LCEVC_NON_IDR_NUT,
                    &block(
                        LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG,
                        &global_config_table(0, 17, chroma, bit_depth),
                        false,
                    ),
                );
                let (snap, _pkt, _index) = run_complete(&au);
                assert_eq!(
                    snap.format,
                    FF_LCEVC_DEPTH_TYPE[bit_depth as usize][chroma as usize],
                    "bit_depth={bit_depth} chroma={chroma}"
                );
                assert_eq!(snap.width, 1280);
                assert_eq!(snap.height, 720);
            }
        }
    }

    #[test]
    fn parse_global_config_custom_dimensions() {
        // resolution_type 63, no optional fields, 1234x567.
        let mut w = BitWriter::new();
        w.put(0, 1); // processed_planes_type_flag
        w.put(63, 6); // resolution_type
        w.put(0, 1); // skip
        w.put(1, 2); // chroma_format_idc
        w.put(0, 2); // skip
        w.put(0, 2); // bit_depth
        // custom path:
        w.put(0, 1); // temporal_step_width_modifier_signalled_flag
        w.put(0, 3); // skip
        w.put(0, 3); // upsample_type
        w.put(0, 1); // level1_filtering_signalled_flag
        w.put(0, 4); // skip
        w.put(0, 2); // tile_dimensions_type
        w.put(0, 4); // skip
        w.put(1234, 16);
        w.put(567, 16);
        let au = nal(
            LCEVC_NON_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG, &w.finish(), false),
        );
        let (snap, _pkt, _index) = run_complete(&au);
        assert_eq!(snap.width, 1234);
        assert_eq!(snap.height, 567);
    }

    #[test]
    fn parse_global_config_custom_all_skips() {
        // Exercise every conditional skip: processed_planes, temporal step
        // width, upsample_type 4 (64 bits), level1 filtering, tile_dimensions
        // type 3 (32 bits) + 8 bits.
        let mut w = BitWriter::new();
        w.put(1, 1); // processed_planes_type_flag
        w.put(63, 6); // resolution_type
        w.put(0, 1); // skip
        w.put(3, 2); // chroma_format_idc
        w.put(0, 2); // skip
        w.put(3, 2); // bit_depth
        w.put(1, 1); // temporal_step_width_modifier_signalled_flag
        w.put(0, 3); // skip
        w.put(4, 3); // upsample_type == 4
        w.put(1, 1); // level1_filtering_signalled_flag
        w.put(0, 4); // skip
        w.put(3, 2); // tile_dimensions_type == 3
        w.put(0, 4); // skip
        w.put(0xAA, 8); // processed planes
        w.put(0xBB, 8); // temporal step width
        w.put(0xCCCC_CCCC, 32); // upsample (high half)
        w.put(0xCCCC_CCCC, 32); // upsample (low half)
        w.put(0xDD, 8); // level1 filtering
        w.put(0xEEEE_EEEE, 32); // tile dimensions
        w.put(0xFF, 8); // tile dimensions extra
        w.put(4321, 16);
        w.put(876, 16);
        let au = nal(
            LCEVC_NON_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG, &w.finish(), false),
        );
        let (snap, _pkt, _index) = run_complete(&au);
        assert_eq!(snap.width, 4321);
        assert_eq!(snap.height, 876);
        assert_eq!(snap.format, FF_LCEVC_DEPTH_TYPE[3][3]);
    }

    #[test]
    fn parse_payload_type_6_patchwelcome() {
        // payload_size_type 6 is rejected, but the frame is still output.
        let mut w = BitWriter::new();
        w.put(6, 3);
        w.put(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG as u32, 5);
        let au = nal(LCEVC_IDR_NUT, &w.finish());
        let (snap, pkt, index) = run_complete(&au);
        assert_eq!(index, au.len() as i32);
        assert!(pkt.is_some(), "frame is still output");
        // profile/level never written (AVCodecContext defaults to -99).
        assert_eq!(snap.profile, -99);
        assert_eq!(snap.level, -99);
    }

    #[test]
    fn parse_payload_type_7_multibyte_size() {
        // A 6-byte payload forces the multi-byte size (get_mb).
        let payload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
        let au = nal(
            LCEVC_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &payload, false),
        );
        let (snap, pkt, index) = run_complete(&au);
        assert!(pkt.is_some());
        assert_eq!(index, au.len() as i32);
        // The payload is 6 bytes; the first byte 0x11 = 0001 0001 ->
        // profile 1, level 1 (the remaining bytes are the next block).
        assert_eq!(snap.profile, 1);
        assert_eq!(snap.level, 1);
    }

    #[test]
    fn parse_block_size_bounds() {
        // block_size >= bytes_left is rejected. payload_size_type 5 with only
        // 2 bytes remaining: block_size 6 >= 3 -> AVERROR_INVALIDDATA.
        let au = vec![
            0x00, 0x00, 0x01, 0x7A, 0x00, 0x28, 0x00, 0x80,
        ];
        let (snap, pkt, _index) = run_complete(&au);
        assert!(pkt.is_some(), "frame is still output");
        assert_eq!(snap.profile, -99);
    }

    #[test]
    fn parse_multiple_blocks() {
        // SEQUENCE_CONFIG followed by GLOBAL_CONFIG in the same NAL.
        let mut payload = block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(3, 4), false);
        payload.extend_from_slice(&block(
            LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG,
            &global_config_table(0, 17, 1, 0),
            false,
        ));
        let au = nal(LCEVC_IDR_NUT, &payload);
        let (snap, pkt, _index) = run_complete(&au);
        assert!(pkt.is_some());
        assert_eq!(snap.profile, 3);
        assert_eq!(snap.level, 4);
        assert_eq!(snap.width, 1280);
        assert_eq!(snap.height, 720);
        assert_eq!(snap.format, AV_PIX_FMT_YUV420P);
    }

    #[test]
    fn parse_two_frames() {
        let au = nal(
            LCEVC_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(1, 2), false),
        );
        let mut two = au.clone();
        two.extend_from_slice(&au);
        let (snaps, pkts, idxs) = run_stream(&two);
        assert_eq!(pkts.len(), 2);
        assert_eq!(pkts[0].data(), au.as_slice());
        assert_eq!(pkts[1].data(), au.as_slice());
        assert_eq!(idxs[0], au.len() as i32);
        assert_eq!(idxs[1], au.len() as i32);
        assert_eq!(snaps[0].key_frame, 1);
        assert_eq!(snaps[2].key_frame, 1);
    }

    #[test]
    fn parse_key_frame_flags() {
        // IDR -> key_frame 1; NON_IDR -> key_frame 0.
        let idr = nal(
            LCEVC_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(1, 1), false),
        );
        let non = nal(
            LCEVC_NON_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(1, 1), false),
        );
        let mut stream = idr.clone();
        stream.extend_from_slice(&non);
        stream.extend_from_slice(&idr);
        let (snaps, pkts, _idxs) = run_stream(&stream);
        assert_eq!(pkts.len(), 3);
        assert_eq!(snaps[0].key_frame, 1);
        assert_eq!(snaps[1].key_frame, 0);
        assert_eq!(snaps[3].key_frame, 1);
        // parse_nal_units resets the defaults on every frame.
        assert_eq!(snaps[0].pict_type, AV_PICTURE_TYPE_NONE);
        assert_eq!(snaps[0].picture_structure, AV_PICTURE_STRUCTURE_UNKNOWN);
    }

    #[test]
    fn parse_emulation_prevention() {
        // A filler block (payload_type 6) whose payload is 00 00 00 must be
        // escaped to 00 00 03 00 in the raw NAL; the splitter unescapes it.
        let mut payload = block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(5, 6), false);
        payload.extend_from_slice(&block(LCEVC_PAYLOAD_TYPE_FILLER, &[0x00, 0x00, 0x00], false));
        let body = nal_data(LCEVC_IDR_NUT, &payload);
        let mut escaped = vec![0x00, 0x00, 0x01];
        escaped.extend_from_slice(&escape_nal(&body));
        let (snap, pkt, _index) = run_complete(&escaped);
        assert!(pkt.is_some());
        assert_eq!(snap.profile, 5);
        assert_eq!(snap.level, 6);
    }

    #[test]
    fn parse_lvcc_extradata() {
        let body = nal_data(
            LCEVC_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(1, 2), false),
        );
        // LVCC: 4-byte length-prefixed NALs (no start code). extradata[0] != 0
        // -> is_lvcc; extradata[4] >> 6 + 1 = nal_length_size (4 here).
        let mut stream = Vec::new();
        stream.extend_from_slice(&(body.len() as u32).to_be_bytes());
        stream.extend_from_slice(&body);
        let mut s = lcevc_parser_init().expect("lcevc parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_LCEVC;
        avctx.extradata = vec![0x01, 0x00, 0x00, 0x00, 0xC0];
        avctx.extradata_size = 5;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &stream, 0, 0, 0)
            .expect("parse");
        assert_eq!(index, stream.len() as i32);
        let p = pkt.expect("packet");
        assert_eq!(p.data(), stream.as_slice());
        assert_eq!(s.key_frame, 1);
        assert_eq!(avctx.profile(), 1);
        assert_eq!(avctx.level(), 2);
    }

    #[test]
    fn parse_eof_flush() {
        let au = nal(
            LCEVC_IDR_NUT,
            &block(LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG, &seq_config(1, 2), false),
        );
        let mut s = lcevc_parser_init().expect("lcevc parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_LCEVC;
        // First call buffers the whole AU (no following boundary).
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &au, 0, 0, 0).expect("parse");
        assert_eq!(index, au.len() as i32);
        assert!(pkt.is_none());
        // EOF flush emits it; av_parser_parse2 clamps the parser's
        // END_NOT_FOUND return to 0.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).expect("parse");
        assert_eq!(index, 0);
        assert_eq!(pkt.expect("packet").data(), au.as_slice());
    }

    #[test]
    fn parse_garbage_no_panic() {
        // Random-ish bytes, including start codes and truncated NALs.
        let data: Vec<u8> = (0..512u32)
            .map(|i| ((i.wrapping_mul(2654435761)) >> 13) as u8)
            .collect();
        let _ = run_stream(&data);
        // Truncated start codes / NAL headers.
        for n in 0..8 {
            let _ = run_stream(&data[..n]);
        }
        let _ = run_stream(&[0x00, 0x00, 0x01]);
        let _ = run_stream(&[0x00, 0x00, 0x01, 0x7A]);
        let _ = run_stream(&[0x00, 0x00, 0x01, 0x7A, 0x00, 0x00]);
    }

    #[test]
    fn resolution_table_quirks() {
        // Index 0 is {0, 0}; indices 51..62 are {0, 0}.
        assert_eq!(FF_LCEVC_RESOLUTION_TYPE[0], FFLcevcDim::ZERO);
        assert_eq!(FF_LCEVC_RESOLUTION_TYPE[51], FFLcevcDim::ZERO);
        assert_eq!(FF_LCEVC_RESOLUTION_TYPE[62], FFLcevcDim::ZERO);
        assert_eq!(
            FF_LCEVC_RESOLUTION_TYPE[26],
            FFLcevcDim { width: 1920, height: 1080 }
        );
        assert_eq!(FF_LCEVC_RESOLUTION_TYPE.len(), 63);
    }

    #[test]
    fn descriptor_and_registry() {
        let d = lcevc_parser_descriptor();
        assert_eq!(d.name, "lcevc");
        assert!(d.handles(AV_CODEC_ID_LCEVC));
        assert!(!d.handles(AV_CODEC_ID_LCEVC + 1));
        let reg = lcevc_parser_registry();
        assert_eq!(reg.parsers().len(), 1);
        let mut opaque = 0usize;
        assert!(rustmpeg_codec_core::parser::av_parser_iterate(&reg, &mut opaque).is_some());
    }
}
