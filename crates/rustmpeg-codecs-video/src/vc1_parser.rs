//! VC-1 / WMV3 parser — literal port of `libavcodec/vc1_parser.c`
//! (FFmpeg release/9.1) plus the parse-only subset of `libavcodec/vc1.c`,
//! `libavcodec/vc1_common.h` and `libavcodec/vc1dsp.c` it depends on.
//!
//! # What the C file is
//!
//! `vc1_parser.c` splits a VC-1 elementary stream into access units at the
//! `00 00 01` start codes (`VC1_CODE_SEQHDR` 0x0F, `VC1_CODE_ENTRYPOINT`
//! 0x0E, `VC1_CODE_FRAME` 0x0D, `VC1_CODE_FIELD` 0x0C, `VC1_CODE_SLICE`
//! 0x0B, `VC1_CODE_ENDOFSEQ` 0x0A) while *simultaneously* unescaping the
//! first `UNESCAPED_THRESHOLD` (37) bytes of every header and parsing them:
//!
//! * [`vc1_parse`] — the `FFCodecParser.parse` callback: the
//!   `VC1ParseSearchState` unescaping/start-code state machine, the
//!   `PARSER_FLAG_COMPLETE_FRAMES` shortcut, the `ff_combine_frame`
//!   buffering/overread loop and the `bytes_to_skip` rewind compensation.
//! * [`vc1_extract_header`] — dispatches the finished unescaped header to
//!   [`Vc1Context::decode_sequence_header`] /
//!   [`Vc1Context::decode_entry_point`] /
//!   [`Vc1Context::parse_frame_header`] /
//!   [`Vc1Context::parse_frame_header_adv`] and publishes `pict_type`,
//!   `repeat_pict`, `field_order`, `format`, `width`/`height`/
//!   `coded_width`/`coded_height` on the parser context.
//! * [`vc1_parse_extradata`] / [`Vc1Context::decode_extradata`] — the
//!   first-call extradata pre-parse (`ff_vc1_decode_extradata`): walks the
//!   marker-framed sequence/entry-point headers in `avctx->extradata`.
//! * [`vc1_parse_init`] — the `init` callback (reports
//!   `AV_PICTURE_TYPE_NONE` until a frame header is read).
//!
//! The header readers are the `parse_only = 1` subset of `vc1.c`: both
//! frame-header readers return early once the parser-visible state
//! (`pict_type`, quantizer, broadcast/field flags) is decoded, so the
//! bitplane/VLC macroblock machinery is never reached.
//!
//! # Mapping onto the local model
//!
//! * `ParseContext` / `ff_combine_frame` / `av_parser_parse2` are the
//!   `rustmpeg-codec-core` `parser` module ports (already literal).
//! * `AVCodecParserContext` / `AVCodecContext` are the codec-core models;
//!   the C `vpc->v.s.avctx` pointer becomes an explicit `&mut AVCodecContext`
//!   parameter (C stores it in the context on every call).
//! * `GetBitContext` is the checked-mode port (`CONFIG_SAFE_BITSTREAM_READER
//!   = 1`, `CACHED_BITSTREAM_READER = 0` in the 9.1 build): reads past the
//!   end return zero, exactly like the C reader over a zero-padded buffer.
//! * `VC1ParseSearchState` is a C `enum` used as an `int`; it is modeled as
//!   the `NO_MATCH`/`ONE_ZERO`/`TWO_ZEROS`/`ONE` `i32` constants so the
//!   `search_state + 1` arithmetic is literal.
//! * `VC1Context` is flattened to the fields the parse-only paths touch
//!   ([`Vc1Context`]); `MpegEncContext s` is the `pict_type` /
//!   `slice_context_count` / `height` / `mb_height` subset.
//! * `ff_vc1dsp_init` only binds `startcode_find_candidate` =
//!   `ff_startcode_find_candidate_c` ([`crate::startcode`]); the parser
//!   calls it directly.
//! * `ff_set_dimensions` is `pub(crate)` in `rustmpeg-codec-core`; it is
//!   re-implemented here verbatim (on top of the public
//!   [`av_image_check_size2`]) exactly like the C `utils.c` original.
//! * `ff_set_sar` is re-implemented verbatim (on top of the public
//!   [`av_image_check_sar`]).
//! * `avctx->max_b_frames` is the `"bf"` AVOption in the local model
//!   (`options_table.h` names it `bf`), so the write goes through
//!   [`AVCodecContext::set_option_int`].
//!
//! # Traps (bit-exactness notes)
//!
//! * The unescaping state machine swallows an emulation-prevention `0x03`
//!   only in the `TWO_ZEROS` state (`b > 1`, `b == 3` → `unesc_index--`);
//!   the `00 00 03` byte itself is written to the unescaped buffer first
//!   and then removed by the decrement.
//! * `int i = vpc->bytes_to_skip;` truncates the `size_t` field: after a
//!   frame is returned `bytes_to_skip = 4 + next` where `next` can be
//!   negative (a start code split across calls, `next >= -3`), so
//!   `bytes_to_skip >= 1` and the `as i32` truncation is exact.
//! * `next = i - 4` is the index of the *next* frame's start code; a
//!   negative `next` hands the last bytes of the current buffer back
//!   through `ff_combine_frame`'s overread path.
//! * `vc1_extract_header` ignores the return value of the sequence/entry
//!   point readers (only the frame-header return is checked) and still
//!   publishes `format` (and `width`/`height` when `avctx` has them).
//! * `s->format` is `AV_PIX_FMT_YUV420P` iff `chromaformat == 1`,
//!   `AV_PIX_FMT_NONE` otherwise — set on *every* header, including
//!   sequence/entry point.
//! * `s->coded_width = FFALIGN(avctx->coded_width, 16)` (not the
//!   `avctx->width` alignment) and only when `avctx->width && avctx->height`
//!   are both non-zero.
//! * `v->s.avctx->max_b_frames = get_bits(gb, 3)` writes *both* the VC1
//!   context and the codec context (observable through `avctx`).
//! * Advanced profile: `max_b_frames` is forced to 7; `psf != 0` and
//!   `chromaformat != 1` make the sequence header fail (`-1`) but the
//!   parser keeps running.
//! * Advanced display info: the `ar == 0` SAR path reduces
//!   `avctx->height * w` / `avctx->width * h` with **32-bit** `int`
//!   multiplication (wrapping, `-fwrapv`) *before* the `i64`
//!   [`av_reduce`]; `ff_set_sar` then validates with
//!   `av_image_check_sar(avctx->width, avctx->height, ...)` — at sequence
//!   header time `avctx->width/height` are usually 0, so a reduced SAR is
//!   dropped to `0/1` (the C logs "ignoring invalid SAR").
//! * `read_bfraction`: index 21 is `AVERROR_INVALIDDATA`; index 22 is a
//!   valid (zero) entry of the 23-entry LUT.
//! * `parse_frame_header_adv`'s `av_assert0` (`mb_height == height+15>>4 ||
//!   mb_height == FFALIGN(height+15>>4, 2)`) is always-on in C; in the
//!   parser `s.height` is never written (stays 0) and `s.mb_height` is only
//!   ever set to 0, so it provably holds — ported as `assert!`.
//! * `parse_frame_header_adv`'s `second_field` branch is dead in the parser
//!   (`second_field` is never set outside the decoder's frame path); the
//!   `v->s.cur_pic.ptr->f->pict_type` write inside it is not modeled.
//! * The MSS2 branch of `parse_frame_header`
//!   (`avctx->codec_id == AV_CODEC_ID_MSS2`) is unreachable through the
//!   public API (the parser is registered for `AV_CODEC_ID_VC1` only) but
//!   is ported literally.
//! * `ff_combine_frame` returns the frame as an owned `Vec` (the C aliases
//!   the input or the internal buffer); `av_parser_parse2` drops zero-size
//!   packets, so the always-`Some` packet here matches the C non-NULL
//!   `*poutbuf`.
//!
//! # Documented limits
//!
//! * `parse_only = 1` is the only mode (set in `vc1_parse_init`, never
//!   cleared): the non-`parse_only` frame-header paths (bitplane decoding,
//!   `vop_dquant_decoding`, `rotate_luts`/`INIT_LUT`, MV/quantizer state)
//!   are unreachable and not ported.
//! * The `zz_8x4`/`zz_4x8` scan-table assignments in
//!   `decode_sequence_header` are decode-only state, never read by the
//!   parser; not modeled.
//! * `av_log` / `avpriv_request_sample` / `avpriv_report_missing_feature` /
//!   `ff_dlog` are no-ops (no logging backend); `av_assert1` becomes
//!   `debug_assert!`, `av_assert0` becomes `assert!`.
//! * `init_get_bits8` never fails in the local model (the C
//!   `av_assert1(ret >= 0)` after it is a no-op).
//! * The C `ff_vc1_decode_extradata` reuses one zeroed `buf2` across
//!   markers; the checked bit reader overreads up to 2 bytes past
//!   `buf2_size` into *stale* bytes of the previous marker. The local
//!   [`GetBitContext`] zero-fills past the slice instead, so a marker whose
//!   payload is shorter than its header syntax *and* follows a longer
//!   marker can differ in the overread bits. The oracle fixtures are
//!   insensitive to this (the overread bits only feed non-published
//!   fields); it is the one known divergence from the C buffer reuse.
//! * `avctx->extradata` is modeled as a `Vec<u8>` + `extradata_size`; the
//!   local accessor clamps to the vector length (C would trust the size).
//! * The framework factory (`AVCodecParser::create`) cannot run the C
//!   `init` callback on `s`; callers that need the C post-init state
//!   (`s->pict_type == AV_PICTURE_TYPE_NONE`) must invoke
//!   [`vc1_parse_init`] explicitly, exactly like
//!   `mpegvideo_parse_init` in the MPEG-1/2 parser.
//!
//! # Oracle
//!
//! `tests/oracle_video_vc1_parser.rs` drives the public
//! `av_parser_init` / `av_parser_parse2` API against a gcc-compiled C
//! harness linked with the **real** FFmpeg release/9.1 static build
//! (`libavcodec 63.24.101`, whose `libavcodec/vc1_parser.c` is
//! byte-identical to the release/9.1 branch), and replays the captured
//! per-call transcript line for line.

// Casts mirror the C implicit conversions of the original code. `dead_code`
// covers the C constants / helpers kept for literal-port completeness but
// unreachable in the parse_only subset (PROFILE_MAIN, QUANT_UNIFORM,
// ILACE_FRAME, decode210).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::similar_names,
    clippy::match_same_arms,
    clippy::manual_range_contains,
    clippy::collapsible_if,
    clippy::module_name_repetitions,
    clippy::unnecessary_cast,
    dead_code
)]

use rustmpeg_bitstream::{get_unary, GetBitContext};
use rustmpeg_codec_core::avcodec::{
    av_image_check_size2, av_image_check_sar, AVCodecContext, AVDISCARD_ALL, AV_FIELD_BB,
    AV_FIELD_PROGRESSIVE, AV_FIELD_TT,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MSS2, AV_CODEC_ID_VC1};
use rustmpeg_codec_core::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codec_core::utils::avpriv_find_start_code;
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P};
use rustmpeg_util::rational::{av_reduce, AVRational};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

use crate::startcode::ff_startcode_find_candidate_c;

/// `ff_vc1_fps_nr` (`vc1data.c`): the seven framerate numerators.
const FF_VC1_FPS_NR: [i32; 7] = [24, 25, 30, 50, 60, 48, 72];
/// `ff_vc1_pquant_table` (`vc1data.c`): the three quantizer tables.
const FF_VC1_PQUANT_TABLE: [[u8; 32]; 3] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 29, 31],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    [0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 31],
];
/// `ff_vc1_bfraction_lut` (`vc1data.c`): the 23 BFRACTION entries.
const FF_VC1_BFRACTION_LUT: [i16; 23] = [
    128, 85, 170, 64, 192, 51, 102, 153, 204, 43, 215, 37, 74, 111, 148, 185, 222, 32, 96, 160,
    224, -1, 0,
];

/// `UNESCAPED_THRESHOLD` (`vc1_parser.c`): the maximum number of bytes of a
/// sequence, entry point or frame header whose values we pay attention to.
const UNESCAPED_THRESHOLD: usize = 37;
/// `UNESCAPED_LIMIT` (`vc1_parser.c`): the maximum number of bytes of a
/// header which must be valid memory (the bitstream cache overread).
const UNESCAPED_LIMIT: usize = 144;

/// `VC1_CODE_ENDOFSEQ` (`vc1_common.h`).
const VC1_CODE_ENDOFSEQ: u32 = 0x0000_010A;
/// `VC1_CODE_SLICE`.
const VC1_CODE_SLICE: u32 = 0x0000_010B;
/// `VC1_CODE_FIELD`.
const VC1_CODE_FIELD: u32 = 0x0000_010C;
/// `VC1_CODE_FRAME`.
const VC1_CODE_FRAME: u32 = 0x0000_010D;
/// `VC1_CODE_ENTRYPOINT`.
const VC1_CODE_ENTRYPOINT: u32 = 0x0000_010E;
/// `VC1_CODE_SEQHDR`.
const VC1_CODE_SEQHDR: u32 = 0x0000_010F;
/// `VC1_CODE_RES0` (`IS_MARKER`).
const VC1_CODE_RES0: u32 = 0x0000_0100;

/// `PROFILE_SIMPLE` (`vc1_common.h`).
const PROFILE_SIMPLE: i32 = 0;
/// `PROFILE_MAIN`.
const PROFILE_MAIN: i32 = 1;
/// `PROFILE_COMPLEX`.
const PROFILE_COMPLEX: i32 = 2;
/// `PROFILE_ADVANCED`.
const PROFILE_ADVANCED: i32 = 3;

/// `QUANT_FRAME_IMPLICIT` (`vc1.h`).
const QUANT_FRAME_IMPLICIT: i32 = 0;
/// `QUANT_FRAME_EXPLICIT`.
const QUANT_FRAME_EXPLICIT: i32 = 1;
/// `QUANT_NON_UNIFORM`.
const QUANT_NON_UNIFORM: i32 = 2;
/// `QUANT_UNIFORM`.
const QUANT_UNIFORM: i32 = 3;

/// `PROGRESSIVE` (`FrameCodingMode`, `vc1.h`).
const PROGRESSIVE: i32 = 0;
/// `ILACE_FRAME`.
const ILACE_FRAME: i32 = 1;
/// `ILACE_FIELD`.
const ILACE_FIELD: i32 = 2;

/// `VC1ParseSearchState::NO_MATCH` — the C enum is used as an `int`.
const NO_MATCH: i32 = 0;
/// `VC1ParseSearchState::ONE_ZERO`.
const ONE_ZERO: i32 = 1;
/// `VC1ParseSearchState::TWO_ZEROS`.
const TWO_ZEROS: i32 = 2;
/// `VC1ParseSearchState::ONE`.
const ONE: i32 = 3;

/// `ff_vc1_fps_dr` (`vc1data.c`): the two framerate denominators.
const FF_VC1_FPS_DR: [i32; 2] = [1000, 1001];
/// `ff_vc1_pixel_aspect` (`vc1data.c`): the 16 aspect-ratio table entries.
const FF_VC1_PIXEL_ASPECT: [AVRational; 16] = [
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
    AVRational::new(0, 1),
    AVRational::new(0, 1),
];

/// `IS_MARKER(x)` (`vc1_common.h`).
#[inline]
fn is_marker(x: u32) -> bool {
    (x & !0xFF) == VC1_CODE_RES0
}

/// `find_next_marker(src, end)` (`vc1_common.h`): the index of the next
/// marker at or after `src`, or `end`. `buf[src..end]` is the searched
/// window; the returned index is relative to `buf`.
fn find_next_marker(buf: &[u8], src: usize, end: usize) -> usize {
    if end >= src && end - src >= 4 {
        let mut mrk = 0xFFFF_FFFFu32;
        let p = avpriv_find_start_code(&buf[src..end], &mut mrk);
        if is_marker(mrk) {
            return src + p - 4;
        }
    }
    end
}

/// `vc1_unescape_buffer(src, size, dst)` (`vc1_common.h`): removes
/// emulation-prevention `0x03` bytes, returns the output size. `dst` must
/// have at least `src.len()` bytes.
fn vc1_unescape_buffer(src: &[u8], dst: &mut [u8]) -> usize {
    let size = src.len();
    if size < 4 {
        dst[..size].copy_from_slice(src);
        return size;
    }
    let mut dsize = 0usize;
    let mut i = 0usize;
    while i < size {
        if src[i] == 3 && i >= 2 && src[i - 1] == 0 && src[i - 2] == 0 && i < size - 1 && src[i + 1] < 4
        {
            dst[dsize] = src[i + 1];
            dsize += 1;
            i += 2;
        } else {
            dst[dsize] = src[i];
            dsize += 1;
            i += 1;
        }
    }
    dsize
}

/// `AV_RB32` of a 4-byte slice.
#[inline]
fn read_be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// `FFALIGN(a, b)` for the non-negative dimensions parsed here.
#[inline]
fn ffalign(a: i32, b: i32) -> i32 {
    (a.wrapping_add(b - 1)) & !(b - 1)
}

/// `AV_CEIL_RSHIFT(a, b)` (`libavutil/common.h`) for the non-negative
/// dimensions / lowres used by `ff_set_dimensions`.
fn av_ceil_rshift(a: i32, b: i32) -> i32 {
    if b <= 0 {
        return a;
    }
    if b >= 31 {
        return 0;
    }
    ((a as u32).wrapping_add((1u32 << b) - 1) >> b) as i32
}

/// `ff_set_dimensions()` (`libavcodec/utils.c`), verbatim port on top of the
/// public [`av_image_check_size2`] (the C original also passes a log
/// context and `max_pixels`).
fn ff_set_dimensions(ctx: &mut AVCodecContext, width: i32, height: i32) -> i32 {
    let mut width = width;
    let mut height = height;
    let ret = av_image_check_size2(
        width as u32,
        height as u32,
        ctx.max_pixels(),
        AV_PIX_FMT_NONE,
    );
    if ret < 0 {
        width = 0;
        height = 0;
    }
    ctx.coded_width = width;
    ctx.coded_height = height;
    let lowres = ctx.lowres();
    let w = av_ceil_rshift(width, lowres);
    let h = av_ceil_rshift(height, lowres);
    ctx.set_width_height(w, h);
    ret
}

/// `ff_set_sar()` (`libavcodec/utils.c`), verbatim port on top of the public
/// [`av_image_check_sar`].
fn ff_set_sar(ctx: &mut AVCodecContext, sar: AVRational) -> i32 {
    let ret = av_image_check_sar(ctx.width() as u32, ctx.height() as u32, sar);
    if ret < 0 {
        // av_log(avctx, AV_LOG_WARNING, "ignoring invalid SAR: %d/%d\n", ...)
        ctx.set_sample_aspect_ratio(AVRational::new(0, 1));
        ret
    } else {
        ctx.set_sample_aspect_ratio(sar);
        0
    }
}

/// `decode012(gb)` (`vc1.c`): 0 -> 0, 10 -> 1, 11 -> 2.
#[inline]
fn decode012(gb: &mut GetBitContext) -> i32 {
    if gb.get_bits1() == 0 {
        0
    } else {
        gb.get_bits1() as i32 + 1
    }
}

/// `decode210(gb)` (`vc1.c`): 1 -> 0, 01 -> 1, 00 -> 2.
#[inline]
fn decode210(gb: &mut GetBitContext) -> i32 {
    if gb.get_bits1() != 0 {
        0
    } else {
        2 - gb.get_bits1() as i32
    }
}

// ============================================================================
// VC1Context (the parse-only subset of vc1.h)
// ============================================================================

/// The fields of `VC1Context` (`vc1.h`) / `MpegEncContext s` that the
/// `parse_only = 1` parser paths read or write. Everything else is
/// decode-only state (see the module docs).
#[derive(Debug, Default)]
pub struct Vc1Context {
    // ---- MpegEncContext s subset ----
    /// `s.pict_type`.
    pub pict_type: i32,
    /// `s.slice_context_count` (set to 1 by the init callback).
    pub slice_context_count: i32,
    /// `s.height` — never written by the parser (stays 0); read by the
    /// advanced frame header's `av_assert0` / `mb_height` computation.
    pub height: i32,
    /// `s.mb_height` — only ever set to 0 by the parser.
    pub mb_height: i32,

    // ---- Simple/Main profile sequence header ----
    pub res_sprite: i32,
    pub res_y411: i32,
    pub res_x8: i32,
    pub multires: i32,
    pub res_fasttx: i32,
    pub res_transtab: i32,
    pub rangered: i32,
    pub res_rtm_flag: i32,
    pub resync_marker: i32,

    // ---- Advanced profile ----
    pub level: i32,
    pub chromaformat: i32,
    pub postprocflag: i32,
    pub broadcast: i32,
    pub interlace: i32,
    pub tfcntrflag: i32,
    pub panscanflag: i32,
    pub refdist_flag: i32,
    pub extended_dmv: i32,
    pub psf: i32,
    pub max_coded_width: i32,
    pub max_coded_height: i32,
    pub hrd_param_flag: i32,
    pub hrd_num_leaky_buckets: i32,
    pub range_mapy_flag: i32,
    pub range_mapy: i32,
    pub range_mapuv_flag: i32,
    pub range_mapuv: i32,
    pub color_prim: i32,
    pub transfer_char: i32,
    pub matrix_coef: i32,

    // ---- Sequence header data for all profiles ----
    pub profile: i32,
    pub frmrtq_postproc: i32,
    pub bitrtq_postproc: i32,
    pub loop_filter: i32,
    pub fastuvmc: i32,
    pub extended_mv: i32,
    pub dquant: i32,
    pub vstransform: i32,
    pub overlap: i32,
    pub max_b_frames: i32,
    pub quantizer_mode: i32,
    pub finterpflag: i32,

    // ---- Entry point ----
    pub broken_link: i32,
    pub closed_entry: i32,

    // ---- Frame decoding info ----
    pub first_pic_header_flag: i32,
    pub parse_only: i32,
    pub pic_header_flag: i32,
    pub second_field: i32,
    pub fptype: i32,
    pub fcm: i32,
    pub field_mode: i32,
    pub tff: i32,
    pub rff: i32,
    pub rptfrm: i32,
    pub uvsamp: i32,
    pub postproc: i32,
    pub numref: i32,
    pub reffield: i32,
    pub cur_field_type: i32,
    pub ref_field_type: [i32; 2],
    pub frfd: i32,
    pub brfd: i32,
    pub refdist: i32,
    pub p_frame_skipped: i32,
    pub bfraction: i16,
    pub bfraction_lut_index: i32,
    pub pq: i32,
    pub pqindex: i32,
    pub halfpq: i32,
    pub pquantizer: i32,
    pub altpq: i32,
    pub dquantfrm: i32,
    pub dqprofile: i32,
    pub dqsbedge: i32,
    pub dqbilevel: i32,
    pub interpfrm: i32,
    pub rangeredfrm: i32,
    pub respic: i32,
    pub rnd: i32,
    pub bi_type: i32,
}

impl Vc1Context {
    /// `ff_vc1_decode_sequence_header()` (`vc1.c`).
    pub fn decode_sequence_header(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        // av_log(avctx, AV_LOG_DEBUG, "Header: %0X\n", show_bits_long(gb, 32));
        self.profile = gb.get_bits(2) as i32;
        if self.profile == PROFILE_COMPLEX {
            // av_log(avctx, AV_LOG_WARNING, "WMV3 Complex Profile is not fully supported\n");
        }

        if self.profile == PROFILE_ADVANCED {
            // v->zz_8x4 = ff_vc1_adv_progressive_8x4_zz;
            // v->zz_4x8 = ff_vc1_adv_progressive_4x8_zz;
            return self.decode_sequence_header_adv(avctx, gb);
        } else {
            self.chromaformat = 1;
            // v->zz_8x4 = ff_wmv2_scantableA;
            // v->zz_4x8 = ff_wmv2_scantableB;
            self.res_y411 = gb.get_bits1() as i32;
            self.res_sprite = gb.get_bits1() as i32;
            if self.res_y411 != 0 {
                // av_log(avctx, AV_LOG_ERROR, "Old interlaced mode is not supported\n");
                return Err(-1);
            }
        }

        // (fps-2)/4 (->30)
        self.frmrtq_postproc = gb.get_bits(3) as i32; //common
        // (bitrate-32kbps)/64kbps
        self.bitrtq_postproc = gb.get_bits(5) as i32; //common
        self.loop_filter = gb.get_bits1() as i32; //common
        if self.loop_filter == 1 && self.profile == PROFILE_SIMPLE {
            // av_log(avctx, AV_LOG_ERROR, "LOOPFILTER shall not be enabled in Simple Profile\n");
        }
        if avctx.option_int("skip_loop_filter") >= AVDISCARD_ALL {
            self.loop_filter = 0;
        }

        self.res_x8 = gb.get_bits1() as i32; //reserved
        self.multires = gb.get_bits1() as i32;
        self.res_fasttx = gb.get_bits1() as i32;

        self.fastuvmc = gb.get_bits1() as i32; //common
        if self.profile == PROFILE_SIMPLE && self.fastuvmc == 0 {
            // av_log(avctx, AV_LOG_ERROR, "FASTUVMC unavailable in Simple Profile\n");
            return Err(-1);
        }
        self.extended_mv = gb.get_bits1() as i32; //common
        if self.profile == PROFILE_SIMPLE && self.extended_mv != 0 {
            // av_log(avctx, AV_LOG_ERROR, "Extended MVs unavailable in Simple Profile\n");
            return Err(-1);
        }
        self.dquant = gb.get_bits(2) as i32; //common
        self.vstransform = gb.get_bits1() as i32; //common

        self.res_transtab = gb.get_bits1() as i32;
        if self.res_transtab != 0 {
            // av_log(avctx, AV_LOG_ERROR, "1 for reserved RES_TRANSTAB is forbidden\n");
            return Err(-1);
        }

        self.overlap = gb.get_bits1() as i32; //common

        self.resync_marker = gb.get_bits1() as i32;
        self.rangered = gb.get_bits1() as i32;
        if self.rangered != 0 && self.profile == PROFILE_SIMPLE {
            // av_log(avctx, AV_LOG_INFO, "RANGERED should be set to 0 in Simple Profile\n");
        }

        self.max_b_frames = gb.get_bits(3) as i32; //common
        avctx.set_option_int("bf", i64::from(self.max_b_frames));
        self.quantizer_mode = gb.get_bits(2) as i32; //common

        self.finterpflag = gb.get_bits1() as i32; //common

        if self.res_sprite != 0 {
            let w = gb.get_bits(11) as i32;
            let h = gb.get_bits(11) as i32;
            let ret = ff_set_dimensions(avctx, w, h);
            if ret < 0 {
                // av_log(avctx, AV_LOG_ERROR, "Failed to set dimensions %d %d\n", w, h);
                return Err(ret);
            }
            gb.skip_bits(5); //frame rate
            self.res_x8 = gb.get_bits1() as i32;
            if gb.get_bits1() != 0 {
                // something to do with DC VLC selection
                // av_log(avctx, AV_LOG_ERROR, "Unsupported sprite feature\n");
                return Err(-1);
            }
            gb.skip_bits(3); //slice code
            self.res_rtm_flag = 0;
        } else {
            self.res_rtm_flag = gb.get_bits1() as i32; //reserved
        }
        //TODO: figure out what they mean (always 0x402F)
        if self.res_fasttx == 0 {
            gb.skip_bits(16);
        }
        Ok(())
    }

    /// `decode_sequence_header_adv()` (`vc1.c`, static).
    fn decode_sequence_header_adv(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        self.res_rtm_flag = 1;
        self.level = gb.get_bits(3) as i32;
        if self.level >= 5 {
            // av_log(v->s.avctx, AV_LOG_ERROR, "Reserved LEVEL %i\n", v->level);
        }
        self.chromaformat = gb.get_bits(2) as i32;
        if self.chromaformat != 1 {
            // av_log(v->s.avctx, AV_LOG_ERROR, "Only 4:2:0 chroma format supported\n");
            return Err(-1);
        }

        // (fps-2)/4 (->30)
        self.frmrtq_postproc = gb.get_bits(3) as i32; //common
        // (bitrate-32kbps)/64kbps
        self.bitrtq_postproc = gb.get_bits(5) as i32; //common
        self.postprocflag = gb.get_bits1() as i32; //common

        self.max_coded_width = (gb.get_bits(12) as i32 + 1) << 1;
        self.max_coded_height = (gb.get_bits(12) as i32 + 1) << 1;
        self.broadcast = gb.get_bits1() as i32;
        self.interlace = gb.get_bits1() as i32;
        self.tfcntrflag = gb.get_bits1() as i32;
        self.finterpflag = gb.get_bits1() as i32;
        gb.skip_bits1(); // reserved

        self.psf = gb.get_bits1() as i32;
        if self.psf != 0 {
            // PsF, 6.1.13
            // av_log(v->s.avctx, AV_LOG_ERROR, "Progressive Segmented Frame mode: not supported (yet)\n");
            return Err(-1);
        }
        self.max_b_frames = 7;
        avctx.set_option_int("bf", 7);
        if gb.get_bits1() != 0 {
            // Display Info - decoding is not affected by it
            let mut w = gb.get_bits(14) as i32 + 1;
            let mut h = gb.get_bits(14) as i32 + 1;
            let mut ar = 0i32;
            if gb.get_bits1() != 0 {
                ar = gb.get_bits(4) as i32;
            }
            if ar != 0 && ar < 14 {
                avctx.set_sample_aspect_ratio(FF_VC1_PIXEL_ASPECT[ar as usize]);
            } else if ar == 15 {
                w = gb.get_bits(8) as i32 + 1;
                h = gb.get_bits(8) as i32 + 1;
                avctx.set_sample_aspect_ratio(AVRational::new(w, h));
            } else {
                if avctx.width() > self.max_coded_width || avctx.height() > self.max_coded_height
                {
                    // avpriv_request_sample(v->s.avctx, "Huge resolution");
                } else {
                    // av_reduce(&sar.num, &sar.den, height * w, width * h, 1 << 30)
                    // — the products are 32-bit int (wrapping, -fwrapv).
                    let (num, den, _exact) = av_reduce(
                        i64::from(avctx.height().wrapping_mul(w)),
                        i64::from(avctx.width().wrapping_mul(h)),
                        1 << 30,
                    );
                    avctx.set_sample_aspect_ratio(AVRational::new(num, den));
                }
            }
            ff_set_sar(avctx, avctx.sample_aspect_ratio());

            if gb.get_bits1() != 0 {
                // framerate stuff
                if gb.get_bits1() != 0 {
                    let num = gb.get_bits(16) as i32 + 1;
                    avctx.set_framerate(AVRational::new(num, 32));
                } else {
                    let nr = gb.get_bits(8) as i32;
                    let dr = gb.get_bits(4) as i32;
                    if nr > 0 && nr < 8 && dr > 0 && dr < 3 {
                        let den = FF_VC1_FPS_DR[(dr - 1) as usize];
                        let num = FF_VC1_FPS_NR[(nr - 1) as usize] * 1000;
                        avctx.set_framerate(AVRational::new(num, den));
                    }
                }
            }

            if gb.get_bits1() != 0 {
                self.color_prim = gb.get_bits(8) as i32;
                self.transfer_char = gb.get_bits(8) as i32;
                self.matrix_coef = gb.get_bits(8) as i32;
            }
        }

        self.hrd_param_flag = gb.get_bits1() as i32;
        if self.hrd_param_flag != 0 {
            self.hrd_num_leaky_buckets = gb.get_bits(5) as i32;
            gb.skip_bits(4); //bitrate exponent
            gb.skip_bits(4); //buffer size exponent
            for _ in 0..self.hrd_num_leaky_buckets {
                gb.skip_bits(16); //hrd_rate[n]
                gb.skip_bits(16); //hrd_buffer[n]
            }
        }
        Ok(())
    }

    /// `ff_vc1_decode_entry_point()` (`vc1.c`).
    pub fn decode_entry_point(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        self.broken_link = gb.get_bits1() as i32;
        self.closed_entry = gb.get_bits1() as i32;
        self.panscanflag = gb.get_bits1() as i32;
        self.refdist_flag = gb.get_bits1() as i32;
        self.loop_filter = gb.get_bits1() as i32;
        if avctx.option_int("skip_loop_filter") >= AVDISCARD_ALL {
            self.loop_filter = 0;
        }
        self.fastuvmc = gb.get_bits1() as i32;
        self.extended_mv = gb.get_bits1() as i32;
        self.dquant = gb.get_bits(2) as i32;
        self.vstransform = gb.get_bits1() as i32;
        self.overlap = gb.get_bits1() as i32;
        self.quantizer_mode = gb.get_bits(2) as i32;

        if self.hrd_param_flag != 0 {
            for _ in 0..self.hrd_num_leaky_buckets {
                gb.skip_bits(8); //hrd_full[n]
            }
        }

        let (w, h) = if gb.get_bits1() != 0 {
            (
                (gb.get_bits(12) as i32 + 1) << 1,
                (gb.get_bits(12) as i32 + 1) << 1,
            )
        } else {
            (self.max_coded_width, self.max_coded_height)
        };
        let ret = ff_set_dimensions(avctx, w, h);
        if ret < 0 {
            // av_log(avctx, AV_LOG_ERROR, "Failed to set dimensions %d %d\n", w, h);
            return Err(ret);
        }

        if self.extended_mv != 0 {
            self.extended_dmv = gb.get_bits1() as i32;
        }
        self.range_mapy_flag = gb.get_bits1() as i32;
        if self.range_mapy_flag != 0 {
            // av_log(avctx, AV_LOG_ERROR, "Luma scaling is not supported, expect wrong picture\n");
            self.range_mapy = gb.get_bits(3) as i32;
        }
        self.range_mapuv_flag = gb.get_bits1() as i32;
        if self.range_mapuv_flag != 0 {
            // av_log(avctx, AV_LOG_ERROR, "Chroma scaling is not supported, expect wrong picture\n");
            self.range_mapuv = gb.get_bits(3) as i32;
        }
        Ok(())
    }

    /// `ff_vc1_decode_extradata()` (`vc1.c`): walks the marker-framed
    /// headers in `extradata`, feeding every sequence header and entry point
    /// to the readers above. `extradata` is `avctx->extradata[0..size]`.
    pub fn decode_extradata(
        &mut self,
        avctx: &mut AVCodecContext,
        extradata: &[u8],
        seq_initialized: &mut i32,
        ep_initialized: &mut i32,
    ) -> i32 {
        *seq_initialized = 0;
        *ep_initialized = 0;
        let end = extradata.len();
        let mut ret: i32 = 0;

        let mut start = find_next_marker(extradata, 0, end);
        let mut next = start;
        while next < end {
            next = find_next_marker(extradata, start + 4, end);
            let size = next as i64 - start as i64 - 4;
            if size <= 0 {
                start = next;
                continue;
            }
            // av_mallocz(extradata_size + AV_INPUT_BUFFER_PADDING_SIZE) once,
            // reused across markers (see the module docs for the overread
            // divergence); the local reader zero-fills past the slice.
            let mut buf2 = vec![0u8; size as usize + AV_INPUT_BUFFER_PADDING_SIZE];
            let buf2_size = vc1_unescape_buffer(
                &extradata[start + 4..start + 4 + size as usize],
                &mut buf2,
            );
            let mut gb = GetBitContext::init_get_bits(&buf2[..buf2_size]);
            match read_be32(&extradata[start..start + 4]) {
                VC1_CODE_SEQHDR => {
                    if let Err(e) = self.decode_sequence_header(avctx, &mut gb) {
                        ret = e;
                        break;
                    }
                    *seq_initialized = 1;
                }
                VC1_CODE_ENTRYPOINT => {
                    if let Err(e) = self.decode_entry_point(avctx, &mut gb) {
                        ret = e;
                        break;
                    }
                    *ep_initialized = 1;
                }
                _ => {}
            }
            start = next;
        }
        ret
    }

    /// `read_bfraction()` (`vc1.c`, static).
    fn read_bfraction(
        &mut self,
        _avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        let mut bfraction_lut_index = gb.get_bits(3) as i32;
        if bfraction_lut_index == 7 {
            bfraction_lut_index = 7 + gb.get_bits(4) as i32;
        }
        if bfraction_lut_index == 21 {
            // av_log(v->s.avctx, AV_LOG_ERROR, "bfraction invalid\n");
            return Err(AVERROR_INVALIDDATA);
        }
        self.bfraction_lut_index = bfraction_lut_index;
        self.bfraction = FF_VC1_BFRACTION_LUT[bfraction_lut_index as usize];
        Ok(())
    }

    /// `ff_vc1_parse_frame_header()` (`vc1.c`), the `parse_only = 1` path.
    pub fn parse_frame_header(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        self.field_mode = 0;
        self.fcm = PROGRESSIVE;
        if self.finterpflag != 0 {
            self.interpfrm = gb.get_bits1() as i32;
        }
        if avctx.codec_id == AV_CODEC_ID_MSS2 {
            let mss2 = gb.get_bits(2) == 1;
            self.respic = i32::from(mss2);
            self.rangered = i32::from(mss2);
            self.multires = i32::from(mss2);
        } else {
            gb.skip_bits(2); //framecnt unused
        }
        self.rangeredfrm = 0;
        if self.rangered != 0 {
            self.rangeredfrm = gb.get_bits1() as i32;
        }
        if gb.get_bits1() != 0 {
            self.pict_type = picture_type::P;
        } else {
            if avctx.option_int("bf") != 0 && gb.get_bits1() == 0 {
                self.pict_type = picture_type::B;
            } else {
                self.pict_type = picture_type::I;
            }
        }

        self.bi_type = 0;
        if self.pict_type == picture_type::B {
            self.read_bfraction(avctx, gb)?;
            if self.bfraction == 0 {
                self.pict_type = picture_type::BI;
            }
        }
        if self.pict_type == picture_type::I || self.pict_type == picture_type::BI {
            gb.skip_bits(7); // skip buffer fullness
        }

        if self.parse_only != 0 {
            return Ok(());
        }

        // The non-parse_only path is unreachable in the parser (see the
        // module docs): RND, quantizer, MV range and the pict_type switch.
        Err(AVERROR_INVALIDDATA)
    }

    /// `ff_vc1_parse_frame_header_adv()` (`vc1.c`), the `parse_only = 1`
    /// path.
    pub fn parse_frame_header_adv(
        &mut self,
        avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        self.numref = 0;
        self.p_frame_skipped = 0;
        if self.second_field != 0 {
            if self.fcm != ILACE_FIELD || self.field_mode != 1 {
                return Err(-1);
            }
            if self.fptype & 4 != 0 {
                self.pict_type = if self.fptype & 1 != 0 {
                    picture_type::BI
                } else {
                    picture_type::B
                };
            } else {
                self.pict_type = if self.fptype & 1 != 0 {
                    picture_type::P
                } else {
                    picture_type::I
                };
            }
            // v->s.cur_pic.ptr->f->pict_type = v->s.pict_type;  (dead: cur_pic
            // is NULL in the parser; second_field is never set)
            if self.pic_header_flag == 0 {
                // goto parse_common_info
                return self.parse_common_info_adv(avctx, gb);
            }
        }

        let mut field_mode = 0i32;
        let fcm;
        if self.interlace != 0 {
            fcm = decode012(gb);
            if fcm != 0 {
                if fcm == ILACE_FIELD {
                    field_mode = 1;
                }
            }
        } else {
            fcm = PROGRESSIVE;
        }
        if self.first_pic_header_flag == 0 && self.field_mode != field_mode {
            return Err(AVERROR_INVALIDDATA);
        }
        self.field_mode = field_mode;
        self.fcm = fcm;

        // av_assert0(v->s.mb_height == v->s.height + 15 >> 4
        //           || v->s.mb_height == FFALIGN(v->s.height + 15 >> 4, 2));
        // In the parser s.height is never written (0) and s.mb_height is only
        // ever set to 0, so this provably holds.
        assert!(
            self.mb_height == (self.height + 15 >> 4)
                || self.mb_height == ffalign(self.height + 15 >> 4, 2)
        );
        if self.field_mode != 0 {
            self.mb_height = ffalign(self.height + 15 >> 4, 2);
            self.fptype = gb.get_bits(3) as i32;
            if self.fptype & 4 != 0 {
                // B-picture
                self.pict_type = if self.fptype & 2 != 0 {
                    picture_type::BI
                } else {
                    picture_type::B
                };
            } else {
                self.pict_type = if self.fptype & 2 != 0 {
                    picture_type::P
                } else {
                    picture_type::I
                };
            }
        } else {
            self.mb_height = self.height + 15 >> 4;
            match get_unary(gb, 0, 4) {
                0 => self.pict_type = picture_type::P,
                1 => self.pict_type = picture_type::B,
                2 => self.pict_type = picture_type::I,
                3 => self.pict_type = picture_type::BI,
                4 => {
                    self.pict_type = picture_type::P; // skipped pic
                    self.p_frame_skipped = 1;
                }
                _ => {}
            }
        }
        if self.tfcntrflag != 0 {
            gb.skip_bits(8);
        }
        if self.broadcast != 0 {
            if self.interlace == 0 || self.psf != 0 {
                self.rptfrm = gb.get_bits(2) as i32;
            } else {
                self.tff = gb.get_bits1() as i32;
                self.rff = gb.get_bits1() as i32;
            }
        } else {
            self.tff = 1;
        }
        if self.panscanflag != 0 {
            // avpriv_report_missing_feature(v->s.avctx, "Pan-scan");
            //...
        }
        if self.p_frame_skipped != 0 {
            return Ok(());
        }
        self.rnd = gb.get_bits1() as i32;
        if self.interlace != 0 {
            self.uvsamp = gb.get_bits1() as i32;
        }
        if self.field_mode != 0 {
            if self.refdist_flag == 0 {
                self.refdist = 0;
            } else if self.pict_type != picture_type::B
                && self.pict_type != picture_type::BI
            {
                self.refdist = gb.get_bits(2) as i32;
                if self.refdist == 3 {
                    self.refdist += get_unary(gb, 0, 14);
                }
                if self.refdist > 16 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if self.pict_type == picture_type::B || self.pict_type == picture_type::BI {
                self.read_bfraction(avctx, gb)?;
                self.frfd = (i32::from(self.bfraction) * self.refdist) >> 8;
                self.brfd = self.refdist - self.frfd - 1;
                if self.brfd < 0 {
                    self.brfd = 0;
                }
            }
            // goto parse_common_info
            return self.parse_common_info_adv(avctx, gb);
        }
        if self.fcm == PROGRESSIVE {
            if self.finterpflag != 0 {
                self.interpfrm = gb.get_bits1() as i32;
            }
            if self.pict_type == picture_type::B {
                self.read_bfraction(avctx, gb)?;
                if self.bfraction == 0 {
                    self.pict_type = picture_type::BI; /* XXX: should not happen here */
                }
            }
        }

        self.parse_common_info_adv(avctx, gb)
    }

    /// The `parse_common_info:` label of `ff_vc1_parse_frame_header_adv`.
    fn parse_common_info_adv(
        &mut self,
        _avctx: &mut AVCodecContext,
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        if self.field_mode != 0 {
            self.cur_field_type = i32::from((self.tff ^ self.second_field) == 0);
        }
        let pqindex = gb.get_bits(5) as i32;
        if pqindex == 0 {
            return Err(-1);
        }
        if self.quantizer_mode == QUANT_FRAME_IMPLICIT {
            self.pq = FF_VC1_PQUANT_TABLE[0][pqindex as usize] as i32;
        } else {
            self.pq = FF_VC1_PQUANT_TABLE[1][pqindex as usize] as i32;
        }
        self.pqindex = pqindex;
        if pqindex < 9 {
            self.halfpq = gb.get_bits1() as i32;
        } else {
            self.halfpq = 0;
        }
        match self.quantizer_mode {
            QUANT_FRAME_IMPLICIT => {
                self.pquantizer = i32::from(pqindex < 9);
            }
            QUANT_NON_UNIFORM => {
                self.pquantizer = 0;
            }
            QUANT_FRAME_EXPLICIT => {
                self.pquantizer = gb.get_bits1() as i32;
            }
            _ => {
                self.pquantizer = 1;
            }
        }
        self.dquantfrm = 0;
        if self.postprocflag != 0 {
            self.postproc = gb.get_bits(2) as i32;
        }

        if self.parse_only != 0 {
            return Ok(());
        }

        // The non-parse_only path is unreachable in the parser (see the
        // module docs): rotate_luts, the pict_type switch (bitplane decoding)
        // and the AC/DC syntax.
        Err(AVERROR_INVALIDDATA)
    }
}

// ============================================================================
// vc1_parser.c
// ============================================================================

/// `vc1_extract_header()` (`vc1_parser.c`, static): parses the just-finished
/// unescaped header and publishes the parser-visible state. `buf` is the
/// unescaped header (`unesc_buffer[0..buf_size]`).
fn vc1_extract_header(
    v: &mut Vc1Context,
    prev_start_code: u8,
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    buf: &[u8],
    buf_size: usize,
) {
    // vpc->v.s.avctx = avctx;  (the local model passes avctx explicitly)
    let mut gb = GetBitContext::init_get_bits(&buf[..buf_size]);
    // av_assert1(ret >= 0);  (init_get_bits never fails locally)

    match prev_start_code {
        // case VC1_CODE_SEQHDR & 0xFF:
        b if b == (VC1_CODE_SEQHDR & 0xFF) as u8 => {
            // ff_vc1_decode_sequence_header(avctx, &vpc->v, &gb);
            let _ = v.decode_sequence_header(avctx, &mut gb);
        }
        // case VC1_CODE_ENTRYPOINT & 0xFF:
        b if b == (VC1_CODE_ENTRYPOINT & 0xFF) as u8 => {
            // ff_vc1_decode_entry_point(avctx, &vpc->v, &gb);
            let _ = v.decode_entry_point(avctx, &mut gb);
        }
        // case VC1_CODE_FRAME & 0xFF:
        b if b == (VC1_CODE_FRAME & 0xFF) as u8 => {
            let ret = if v.profile < PROFILE_ADVANCED {
                v.parse_frame_header(avctx, &mut gb)
            } else {
                v.parse_frame_header_adv(avctx, &mut gb)
            };

            if ret.is_err() {
                // if (ret < 0) break;
            } else {
                // keep AV_PICTURE_TYPE_BI internal to VC1
                if v.pict_type == picture_type::BI {
                    s.pict_type = picture_type::B;
                } else {
                    s.pict_type = v.pict_type;
                }

                if v.broadcast != 0 {
                    // process pulldown flags
                    s.repeat_pict = 1;
                    // Pulldown flags are only valid when 'broadcast' has been set.
                    if v.rff != 0 {
                        // repeat field
                        s.repeat_pict = 2;
                    } else if v.rptfrm != 0 {
                        // repeat frames
                        s.repeat_pict = v.rptfrm * 2 + 1;
                    }
                } else {
                    s.repeat_pict = 0;
                }

                if v.broadcast != 0 && v.interlace != 0 && v.psf == 0 {
                    s.field_order = if v.tff != 0 {
                        AV_FIELD_TT as i32
                    } else {
                        AV_FIELD_BB as i32
                    };
                } else {
                    s.field_order = AV_FIELD_PROGRESSIVE as i32;
                }
            }
        }
        _ => {}
    }
    s.format = if v.chromaformat == 1 {
        AV_PIX_FMT_YUV420P
    } else {
        AV_PIX_FMT_NONE
    };
    if avctx.width() != 0 && avctx.height() != 0 {
        s.width = avctx.width();
        s.height = avctx.height();
        s.coded_width = ffalign(avctx.coded_width, 16);
        s.coded_height = ffalign(avctx.coded_height, 16);
    }
}

/// `vc1_parse_extradata()` (`vc1_parser.c`, static): seeds the parse context
/// from `avctx->extradata` the way the decoder does at init.
fn vc1_parse_extradata(
    v: &mut Vc1Context,
    avctx: &mut AVCodecContext,
) {
    let mut seq_initialized = 0i32;
    let mut ep_initialized = 0i32;

    if avctx.extradata_size < 16 {
        return;
    }
    // The C checks !avctx->extradata too; the local Vec is never NULL and the
    // accessor clamps to its length.
    let extradata = avctx.extradata().to_vec();
    let _ = v.decode_extradata(avctx, &extradata, &mut seq_initialized, &mut ep_initialized);
}

/// The VC-1 parser private data (`VC1ParseContext`, `vc1_parser.c`).
#[derive(Debug)]
pub struct Vc1Parser {
    /// `ParseContext pc`.
    pub pc: ParseContext,
    /// `VC1Context v`.
    pub v: Vc1Context,
    /// `prev_start_code`.
    pub prev_start_code: u8,
    /// `extradata_parsed`.
    pub extradata_parsed: bool,
    /// `bytes_to_skip` (`size_t`).
    pub bytes_to_skip: usize,
    /// `unesc_buffer[UNESCAPED_LIMIT]`.
    pub unesc_buffer: [u8; UNESCAPED_LIMIT],
    /// `unesc_index` (`size_t`).
    pub unesc_index: usize,
    /// `search_state` (`VC1ParseSearchState`, modeled as `i32`).
    pub search_state: i32,
}

impl Default for Vc1Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Vc1Parser {
    /// `vc1_parse_init()` (`vc1_parser.c`, static): the `init` callback's
    /// private-data side. The `s->pict_type = AV_PICTURE_TYPE_NONE` side is
    /// [`vc1_parse_init`] (the framework factory cannot touch `s`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            v: Vc1Context {
                slice_context_count: 1,
                first_pic_header_flag: 1,
                parse_only: 1,
                ..Default::default()
            },
            prev_start_code: 0,
            extradata_parsed: false,
            bytes_to_skip: 0,
            unesc_buffer: [0; UNESCAPED_LIMIT],
            unesc_index: 0,
            search_state: NO_MATCH,
        }
    }

    /// The `ff_vc1_parser` descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_VC1)`,
    /// `.init = vc1_parse_init`, `.parse = vc1_parse`,
    /// `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_VC1], "vc1", || Box::new(Self::new()))
    }

    /// `vc1_parse()` (`vc1_parser.c`, static): the `FFCodecParser.parse`
    /// callback. Returns the C `index` and the combined frame (C
    /// `*poutbuf`/`*poutbuf_size`; `None` when C sets `*poutbuf = NULL`).
    fn vc1_parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let mut pic_found = self.pc.frame_start_found;
        let mut unesc_index = self.unesc_index;
        let mut search_state = self.search_state;
        let mut next = END_NOT_FOUND;
        let mut i: i32 = self.bytes_to_skip as i32;

        if !self.extradata_parsed {
            self.extradata_parsed = true;
            vc1_parse_extradata(&mut self.v, avctx);
        }

        if pic_found != 0 && buf_size == 0 {
            /* EOF considered as end of frame */
            // memset(unesc_buffer + unesc_index, 0, UNESCAPED_THRESHOLD - unesc_index)
            let n = UNESCAPED_THRESHOLD.saturating_sub(unesc_index);
            for byte in &mut self.unesc_buffer[unesc_index..unesc_index + n] {
                *byte = 0;
            }
            let v = &mut self.v;
            let unesc = &self.unesc_buffer;
            vc1_extract_header(v, self.prev_start_code, s, avctx, &unesc[..unesc_index], unesc_index);
            next = 0;
        }
        while i < buf_size {
            let mut b: u8 = 0;
            // C declares start_code_found outside the loop but resets it to 0
            // as the first statement of every iteration; the initial value is
            // never read.
            let mut start_code_found = 0;
            while i < buf_size && unesc_index < UNESCAPED_THRESHOLD {
                b = buf[i as usize];
                i += 1;
                self.unesc_buffer[unesc_index] = b;
                unesc_index += 1;
                if search_state <= ONE_ZERO {
                    search_state = if b != 0 { NO_MATCH } else { search_state + 1 };
                } else if search_state == TWO_ZEROS {
                    if b == 1 {
                        search_state = ONE;
                    } else if b > 1 {
                        if b == 3 {
                            unesc_index -= 1; // swallow emulation prevention byte
                        }
                        search_state = NO_MATCH;
                    }
                } else {
                    // search_state == ONE
                    // Header unescaping terminates early due to detection of next start code
                    search_state = NO_MATCH;
                    start_code_found = 1;
                    break;
                }
            }
            if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0
                && unesc_index >= UNESCAPED_THRESHOLD
                && self.prev_start_code == (VC1_CODE_FRAME & 0xFF) as u8
            {
                // No need to keep scanning the rest of the buffer for
                // start codes if we know it contains a complete frame and
                // we've already unescaped all we need of the frame header
                let v = &mut self.v;
                let unesc = &self.unesc_buffer;
                vc1_extract_header(v, self.prev_start_code, s, avctx, &unesc[..unesc_index], unesc_index);
                unesc_index = 0;
                break;
            }
            if unesc_index >= UNESCAPED_THRESHOLD && start_code_found == 0 {
                while i < buf_size {
                    if search_state == NO_MATCH {
                        i += ff_startcode_find_candidate_c(&buf[i as usize..]);
                        if i < buf_size {
                            search_state = ONE_ZERO;
                        }
                        i += 1;
                    } else {
                        b = buf[i as usize];
                        i += 1;
                        if search_state == ONE_ZERO {
                            search_state = if b != 0 { NO_MATCH } else { TWO_ZEROS };
                        } else if search_state == TWO_ZEROS {
                            if b >= 1 {
                                search_state = if b == 1 { ONE } else { NO_MATCH };
                            }
                        } else {
                            // search_state == ONE
                            search_state = NO_MATCH;
                            start_code_found = 1;
                            break;
                        }
                    }
                }
            }
            if start_code_found != 0 {
                let v = &mut self.v;
                let unesc = &self.unesc_buffer;
                vc1_extract_header(v, self.prev_start_code, s, avctx, &unesc[..unesc_index], unesc_index);

                self.prev_start_code = b;
                unesc_index = 0;

                if s.flags & PARSER_FLAG_COMPLETE_FRAMES == 0 {
                    if pic_found == 0
                        && (b == (VC1_CODE_FRAME & 0xFF) as u8
                            || b == (VC1_CODE_FIELD & 0xFF) as u8)
                    {
                        pic_found = 1;
                    } else if pic_found != 0
                        && b != (VC1_CODE_FIELD & 0xFF) as u8
                        && b != (VC1_CODE_SLICE & 0xFF) as u8
                        && b != (VC1_CODE_ENDOFSEQ & 0xFF) as u8
                    {
                        next = i - 4;
                        pic_found = i32::from(b == (VC1_CODE_FRAME & 0xFF) as u8);
                        break;
                    }
                }
            }
        }

        self.pc.frame_start_found = pic_found;
        self.unesc_index = unesc_index;
        self.search_state = search_state;

        let frame: Option<Vec<u8>>;
        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf_size;
            frame = Some(buf.to_vec());
        } else {
            // C: if (ff_combine_frame(&vpc->pc, next, &buf, &buf_size) < 0)
            //    { vpc->bytes_to_skip = 0; *poutbuf = NULL; *poutbuf_size = 0;
            //      return buf_size; }
            // Both the buffered (-1) and the error returns are negative.
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((0, f)) => frame = f,
                _ => {
                    self.bytes_to_skip = 0;
                    return Ok((buf_size, None));
                }
            }
        }

        /* If we return with a valid pointer to a combined frame buffer
         * then on the next call then we'll have been unhelpfully rewound
         * by up to 4 bytes (depending upon whether the start code
         * overlapped the input buffer, and if so by how much). We don't
         * want this: it will either cause spurious second detections of
         * the start code we've already seen, or cause extra bytes to
         * be inserted at the start of the unescaped buffer. */
        self.bytes_to_skip = 4;
        if next < 0 && next != END_NOT_FOUND {
            self.bytes_to_skip = (4i64 + i64::from(next)) as usize;
        }

        let pkt = frame.map(|f| AVPacket::new(&f));
        Ok((next, pkt))
    }
}

/// `vc1_parse_init()` (`vc1_parser.c`, static): the `init` callback.
///
/// C sets `s->pict_type = AV_PICTURE_TYPE_NONE` (the framework's
/// `av_parser_init` leaves it at `AV_PICTURE_TYPE_I` and the local factory
/// cannot touch `s`), so callers that need the C post-init state must
/// invoke this explicitly, exactly like `mpegvideo_parse_init`.
pub fn vc1_parse_init(s: &mut AVCodecParserContext) -> i32 {
    // Report no picture type until a frame header has actually been read.
    // av_parser_init() leaves pict_type at AV_PICTURE_TYPE_I, and libavformat
    // marks a packet a key frame from that default; a track whose frames carry
    // no start codes yields no header to this parser at all.
    s.pict_type = picture_type::NONE;
    0
}

/// `const FFCodecParser ff_vc1_parser` (`libavcodec/vc1_parser.c`).
#[must_use]
pub fn ff_vc1_parser() -> AVCodecParser {
    Vc1Parser::descriptor()
}

impl ParserImpl for Vc1Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        self.vc1_parse(s, avctx, buf)
    }

    /// `ff_parse_close`: frees the `ParseContext` buffer (C `av_freep`).
    /// The local buffer is owned by the parser state, so dropping it is the
    /// free; nothing to do.
    fn close(&mut self) {}

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VC1
    }
}
