//! AVS3-P2/IEEE1857.10 video parser — literal port of
//! `libavcodec/avs3_parser.c` (FFmpeg release/9.1) plus the start-code /
//! profile constants and the frame-rate table of `libavcodec/avs3.h`.
//!
//! # What is ported
//!
//! * [`avs3_find_frame_end`] (`avs3_find_frame_end`): the picture/sequence
//!   start-code scanner. The first loop searches for the first *picture*
//!   start code (`0xB3`/`0xB6`, single-byte test, no `00 00 01` prefix
//!   required — the upstream quirk), the second loop searches for the next
//!   *unit* (`0xB0`/`0xB3`/`0xB6` preceded by `00 00 01`) and returns the
//!   index of the `00` that begins it. `pc.state` is the last four bytes in
//!   MSB order; after a boundary it is set to `u32::MAX` (C `-1`).
//! * [`parse_avs3_nal_units`] (`parse_avs3_nal_units`): reads the sequence
//!   header (profile / sample precision / rate code / low-delay) and the
//!   picture header (key frame / picture type) into the
//!   [`AVCodecParserContext`] and [`AVCodecContext`].
//! * [`avs3_parse`] (`avs3_parse`): the `PARSER_FLAG_COMPLETE_FRAMES`
//!   shortcut, the [`ff_combine_frame`] buffering and the NAL-unit analysis.
//! * [`Avs3Parser`]: the [`ParserImpl`] implementation plus the
//!   [`AVCodecParser`] descriptor `ff_avs3_parser`
//!   (`PARSER_CODEC_LIST(AV_CODEC_ID_AVS3)`, `priv_data_size =
//!   sizeof(ParseContext)`, `close = ff_parse_close`).
//!
//! # Upstream quirks preserved bit-for-bit
//!
//! * **MAIN10 sequence header is read off-by-3.** After `profile = get_bits(8)`
//!   the code skips 47 bits (level .. sample_precision per the comment), then
//!   *for `AVS3_PROFILE_BASELINE_MAIN10` only* reads 3 more bits as
//!   `sample_precision`, shifting the subsequent `aspect`/`ratecode`/
//!   `bitrate`/`low_delay` reads by 3 bits relative to the IEEE1857.10
//!   syntax. The `MAIN` profile path matches the spec layout. The real
//!   FFmpeg 9.1 `ffprobe -loglevel debug` confirms this: a spec-layout
//!   MAIN10 header with `ratecode = 3` is logged as `frame rate code: 8`.
//! * **Width/height are not parsed from the bitstream.** The 14-bit width and
//!   height fields are skipped; the parser copies `avctx->width/height`
//!   (whatever the caller already set) into `s->width/coded_width` and
//!   `s->height/coded_height`.
//! * **First-loop picture test is a single byte.** `AVS3_ISPIC(buf[cur])`
//!   tests the raw byte, so a stray `0xB3`/`0xB6` anywhere (even inside the
//!   sequence header payload) is treated as a picture start.
//! * `AVS3_ISUNIT` accepts `0xB0` (sequence) as a frame boundary, so a
//!   mid-stream sequence header starts a new frame.
//!
//! # `init_get_bits(&gb, buf + 4, 100)` equivalence
//!
//! The C reader is initialised with a *bit* count (100). The local
//! [`GetBitContext::init_get_bits`] sizes from the byte slice (`buf[4..]`,
//! i.e. `(buf_size - 4) * 8` bits). This is bit-identical for every
//! `buf_size >= 5`: the whole read sequence consumes at most 100 bits, and
//! whenever the two index counters diverge (checked-mode clamping at
//! `size_in_bits + 8` vs the C `108`) both point past the real data, where
//! the local reader zero-fills exactly like C's `AV_INPUT_BUFFER_PADDING_SIZE`.
//! The first 8 bits (`profile`) are always real data because `buf_size >= 5`.
//!
//! # Documented limits
//!
//! * The C `av_log(avctx, AV_LOG_DEBUG, "AVS3 parse seq HDR: ...")` is not
//!   reproduced (no logging surface in this crate); the parsed values are
//!   identical.
//! * `av_assert1(ret >= 0)` after `init_get_bits` cannot fail for a
//!   non-negative bit count; it is a no-op here.
//! * The parser is exposed through the context-aware [`ParserImpl`] trait
//!   (like the audio parsers) because the side info it writes
//!   (`key_frame`, `pict_type`, `pix_fmt`, `framerate`, `has_b_frames`,
//!   `width`/`height`) has no counterpart in the simple [`Parser`] trait.
//!
//! [`Parser`]: rustmpeg_codec_core::traits::Parser

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVS3;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE};
use rustmpeg_util::{AVPacket, AVRational};

// ===========================================================================
// avs3.h constants
// ===========================================================================

/// `AVS3_NAL_START_CODE` (`avs3.h`).
pub const AVS3_NAL_START_CODE: u32 = 0x010000;
/// `AVS3_SEQ_START_CODE`.
pub const AVS3_SEQ_START_CODE: u32 = 0xB0;
/// `AVS3_SEQ_END_CODE`.
pub const AVS3_SEQ_END_CODE: u32 = 0xB1;
/// `AVS3_USER_DATA_START_CODE`.
pub const AVS3_USER_DATA_START_CODE: u32 = 0xB2;
/// `AVS3_INTRA_PIC_START_CODE`.
pub const AVS3_INTRA_PIC_START_CODE: u32 = 0xB3;
/// `AVS3_UNDEF_START_CODE`.
pub const AVS3_UNDEF_START_CODE: u32 = 0xB4;
/// `AVS3_EXTENSION_START_CODE`.
pub const AVS3_EXTENSION_START_CODE: u32 = 0xB5;
/// `AVS3_INTER_PIC_START_CODE`.
pub const AVS3_INTER_PIC_START_CODE: u32 = 0xB6;
/// `AVS3_VIDEO_EDIT_CODE`.
pub const AVS3_VIDEO_EDIT_CODE: u32 = 0xB7;
/// `AVS3_FIRST_SLICE_START_CODE`.
pub const AVS3_FIRST_SLICE_START_CODE: u32 = 0x00;
/// `AVS3_PROFILE_BASELINE_MAIN`.
pub const AVS3_PROFILE_BASELINE_MAIN: u8 = 0x20;
/// `AVS3_PROFILE_BASELINE_MAIN10`.
pub const AVS3_PROFILE_BASELINE_MAIN10: u8 = 0x22;

/// `AVS3_ISPIC(x)` (`avs3.h`): `x` is a start-code byte / low byte of the
/// 32-bit state.
#[must_use]
pub fn avs3_ispic(x: u32) -> bool {
    x == AVS3_INTRA_PIC_START_CODE || x == AVS3_INTER_PIC_START_CODE
}

/// `AVS3_ISUNIT(x)` (`avs3.h`): a frame-boundary unit (sequence or picture).
#[must_use]
pub fn avs3_isunit(x: u32) -> bool {
    x == AVS3_SEQ_START_CODE || avs3_ispic(x)
}

/// `ff_avs3_frame_rate_tab` (`avs3.h`): rate code -> frame rate.
/// Identical to `ff_avs2_frame_rate_tab`.
pub const FF_AVS3_FRAME_RATE_TAB: [AVRational; 16] = [
    AVRational::new(0, 0),      // forbid
    AVRational::new(24000, 1001),
    AVRational::new(24, 1),
    AVRational::new(25, 1),
    AVRational::new(30000, 1001),
    AVRational::new(30, 1),
    AVRational::new(50, 1),
    AVRational::new(60000, 1001),
    AVRational::new(60, 1),
    AVRational::new(100, 1),
    AVRational::new(120, 1),
    AVRational::new(200, 1),
    AVRational::new(240, 1),
    AVRational::new(300, 1),
    AVRational::new(0, 0),      // reserved
    AVRational::new(0, 0),      // reserved
];

// ===========================================================================
// avs3_find_frame_end (avs3_parser.c)
// ===========================================================================

/// `avs3_find_frame_end(ParseContext *pc, const uint8_t *buf, int buf_size)`.
///
/// Returns the index (in `buf`) of the first byte of the next frame's start
/// code, or [`END_NOT_FOUND`]. On a boundary `pc.frame_start_found` is reset
/// to 0 and `pc.state` to `u32::MAX` (C `-1`).
pub fn avs3_find_frame_end(pc: &mut ParseContext, buf: &[u8]) -> i32 {
    let mut pic_found = pc.frame_start_found;
    let mut state = pc.state;
    let mut cur = 0usize;

    if pic_found == 0 {
        while cur < buf.len() {
            state = (state << 8) | u32::from(buf[cur]);
            if avs3_ispic(u32::from(buf[cur])) {
                cur += 1;
                pic_found = 1;
                break;
            }
            cur += 1;
        }
    }

    if pic_found != 0 {
        // EOF considered as end of frame (C: `if (!buf_size) return END_NOT_FOUND;`)
        if buf.is_empty() {
            return END_NOT_FOUND;
        }
        while cur < buf.len() {
            state = (state << 8) | u32::from(buf[cur]);
            if (state & 0xFFFF_FF00) == 0x100 && avs3_isunit(state & 0xFF) {
                pc.frame_start_found = 0;
                pc.state = u32::MAX; // C: pc->state = -1
                return cur as i32 - 3;
            }
            cur += 1;
        }
    }

    pc.frame_start_found = pic_found;
    pc.state = state;

    END_NOT_FOUND
}

// ===========================================================================
// parse_avs3_nal_units (avs3_parser.c)
// ===========================================================================

/// `parse_avs3_nal_units(AVCodecParserContext *s, const uint8_t *buf,
/// int buf_size, AVCodecContext *avctx)`.
///
/// `buf_size` is the logical length of `buf` (the C parameter); the slice may
/// be longer. Reads past the slice end are zero-filled by the checked
/// [`GetBitContext`], matching C's input padding.
pub fn parse_avs3_nal_units(
    s: &mut AVCodecParserContext,
    buf: &[u8],
    buf_size: i32,
    avctx: &mut AVCodecContext,
) {
    if buf_size < 5 {
        return;
    }
    let n = usize::try_from(buf_size).unwrap_or(0).min(buf.len());
    let buf = &buf[..n];

    if buf[0] == 0x0 && buf[1] == 0x0 && buf[2] == 0x1 {
        if buf[3] == AVS3_SEQ_START_CODE as u8 {
            // C: `init_get_bits(&gb, buf + 4, 100)` (100 *bits*); see the
            // module docs for why sizing from `buf[4..]` is bit-identical.
            let mut gb = GetBitContext::init_get_bits(&buf[4..]);
            // av_assert1(ret >= 0): cannot fail for a non-negative bit count.

            s.key_frame = 1;
            s.pict_type = picture_type::I;

            let profile = gb.get_bits(8);
            // Skip bits: level(8) progressive(1) field(1) library(2)
            //            resv(1) width(14) resv(1) height(14) chroma(2)
            //            sampe_precision(3)
            gb.skip_bits(47);

            if profile == u32::from(AVS3_PROFILE_BASELINE_MAIN10) {
                let sample_precision = gb.get_bits(3);
                if sample_precision == 1 {
                    avctx.set_pix_fmt(AV_PIX_FMT_YUV420P);
                } else if sample_precision == 2 {
                    avctx.set_pix_fmt(AV_PIX_FMT_YUV420P10LE);
                } else {
                    avctx.set_pix_fmt(AV_PIX_FMT_NONE);
                }
            }

            // Skip bits: resv(1) aspect(4)
            gb.skip_bits(5);

            let ratecode = gb.get_bits(4);

            // Skip bits: resv(1) bitrate_low(18) resv(1) bitrate_high(12)
            gb.skip_bits(32);

            let low_delay = gb.get_bits(1);
            // avctx->has_b_frames = FFMAX(avctx->has_b_frames, !low_delay);
            let has_b_frames = avctx.has_b_frames().max(i32::from(low_delay == 0));
            avctx.set_option_int("has_b_frames", i64::from(has_b_frames));

            avctx.set_framerate(FF_AVS3_FRAME_RATE_TAB[ratecode as usize]);

            // Width/height are NOT parsed from the bitstream: the C code
            // copies avctx->width/height (already set by the caller).
            let width = avctx.width();
            let height = avctx.height();
            s.width = width;
            s.coded_width = width;
            s.height = height;
            s.coded_height = height;

            // av_log(avctx, AV_LOG_DEBUG, "AVS3 parse seq HDR: profile %d;
            //        coded size: %dx%d; frame rate code: %d\n", ...) is not
            // reproduced (no logging surface); the values above are exact.
        } else if buf[3] == AVS3_INTRA_PIC_START_CODE as u8 {
            s.key_frame = 1;
            s.pict_type = picture_type::I;
        } else if buf[3] == AVS3_INTER_PIC_START_CODE as u8 {
            s.key_frame = 0;
            if n > 9 {
                let pic_code_type = buf[8] & 0x3;
                if pic_code_type == 1 || pic_code_type == 3 {
                    s.pict_type = picture_type::P;
                } else {
                    s.pict_type = picture_type::B;
                }
            }
        }
    }
}

// ===========================================================================
// avs3_parse (avs3_parser.c)
// ===========================================================================

/// `avs3_parse(...)` core: returns `(next, frame)` where `next` is the C
/// return value (bytes consumed / boundary index) and `frame` is the
/// `*poutbuf[..*poutbuf_size]` view (`None` when C sets `*poutbuf = NULL`).
///
/// `pc` is `s->priv_data` (the C `ParseContext`).
pub fn avs3_parse(
    s: &mut AVCodecParserContext,
    avctx: &mut AVCodecContext,
    pc: &mut ParseContext,
    buf: &[u8],
) -> (i32, Option<Vec<u8>>) {
    let buf_size = buf.len() as i32;
    let next: i32;
    let frame: Option<Vec<u8>>;

    if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
        next = buf_size;
        frame = Some(buf.to_vec());
    } else {
        next = avs3_find_frame_end(pc, buf);
        // C: `if (ff_combine_frame(pc, next, &buf, &buf_size) < 0) {
        //        *poutbuf = NULL; *poutbuf_size = 0; return buf_size; }`
        match ff_combine_frame(pc, next, buf) {
            Ok((ret, f)) if ret >= 0 => frame = f,
            _ => return (buf_size, None),
        }
    }

    // After ff_combine_frame, buf/buf_size describe the assembled frame.
    let (fbuf, fbuf_size) = match &frame {
        Some(f) => (f.as_slice(), f.len() as i32),
        None => (buf, buf_size),
    };
    parse_avs3_nal_units(s, fbuf, fbuf_size, avctx);

    (next, frame)
}

// ===========================================================================
// Avs3Parser / ff_avs3_parser
// ===========================================================================

/// AVS3 elementary-stream parser (`ff_avs3_parser`). Holds the C
/// `ParseContext` private data.
#[derive(Debug)]
pub struct Avs3Parser {
    pc: ParseContext,
}

impl Default for Avs3Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Avs3Parser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
        }
    }

    /// The `ff_avs3_parser` descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_AVS3)`,
    /// `.priv_data_size = sizeof(ParseContext)`, `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_AVS3], "avs3", || Box::new(Self::new()))
    }

    /// The underlying `ParseContext` (C `s->priv_data`), for inspection.
    #[must_use]
    pub fn parse_context(&self) -> &ParseContext {
        &self.pc
    }
}

impl ParserImpl for Avs3Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let (next, frame) = avs3_parse(s, avctx, &mut self.pc, buf);
        // C sets *poutbuf_size = 0 with *poutbuf = NULL when buffered; the
        // framework drops zero-sized packets (av_parser_parse2).
        let pkt = frame.map(|f| AVPacket::new(&f));
        Ok((next, pkt))
    }

    /// `ff_parse_close`: the buffer is owned by the parser state.
    fn close(&mut self) {
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AVS3
    }
}

// ===========================================================================
// Unit tests (lib-level; the ffprobe differential lives in
// tests/oracle_video_avs3_parser.rs)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVS2;
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};

    fn harness() -> (AVCodecParserContext, AVCodecContext) {
        let mut reg = ParserRegistry::new();
        reg.register(Avs3Parser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_AVS3).expect("avs3 parser init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        (s, avctx)
    }

    /// One `av_parser_parse2` call; returns (index, packet bytes, s snapshot).
    fn call(
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        data: &[u8],
    ) -> (i32, Option<Vec<u8>>, i32, i32) {
        let (index, pkt) = av_parser_parse2(s, avctx, data, 0, 0, 0).expect("avs3 parse");
        let bytes = pkt.map(|p| p.data().to_vec());
        (index, bytes, s.key_frame, s.pict_type)
    }

    #[test]
    fn descriptor_and_codec_id() {
        let d = Avs3Parser::descriptor();
        assert_eq!(d.name, "avs3");
        assert!(d.handles(AV_CODEC_ID_AVS3));
        assert!(!d.handles(AV_CODEC_ID_AVS2));
        let p = Avs3Parser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_AVS3);
        assert_eq!(p.parse_context().state, 0);
        assert_eq!(p.parse_context().frame_start_found, 0);
    }

    #[test]
    fn constants_and_tables() {
        assert!(avs3_ispic(AVS3_INTRA_PIC_START_CODE));
        assert!(avs3_ispic(AVS3_INTER_PIC_START_CODE));
        assert!(!avs3_ispic(AVS3_SEQ_START_CODE));
        assert!(!avs3_ispic(AVS3_SEQ_END_CODE));
        assert!(avs3_isunit(AVS3_SEQ_START_CODE));
        assert!(avs3_isunit(AVS3_INTRA_PIC_START_CODE));
        assert!(avs3_isunit(AVS3_INTER_PIC_START_CODE));
        assert!(!avs3_isunit(AVS3_USER_DATA_START_CODE));
        assert!(!avs3_isunit(AVS3_VIDEO_EDIT_CODE));
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[0], AVRational::new(0, 0));
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[1], AVRational::new(24000, 1001));
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[3], AVRational::new(25, 1));
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[5], AVRational::new(30, 1));
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[13], AVRational::new(300, 1));
        assert_eq!(FF_AVS3_FRAME_RATE_TAB[15], AVRational::new(0, 0));
    }

    #[test]
    fn find_frame_end_first_pic_and_boundary() {
        // seq(00 00 01 B0) + intra(00 00 01 B3) + inter(00 00 01 B6)
        let mut pc = ParseContext::new();
        let data = [
            0x00, 0x00, 0x01, 0xB0, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xB3, 0x5A, 0x5A, 0x00, 0x00, 0x01, 0xB6, 0x3C,
        ];
        // whole buffer: boundary is the 00 of the inter start code at index 24
        let next = avs3_find_frame_end(&mut pc, &data);
        // inter start code 00 00 01 B6 sits at indices 23..=26 -> boundary 23
        assert_eq!(next, 23);
        assert_eq!(pc.frame_start_found, 0);
        assert_eq!(pc.state, u32::MAX);
    }

    #[test]
    fn find_frame_end_eof_and_state_carry() {
        let mut pc = ParseContext::new();
        // only a pic, no following boundary
        let data = [0x00, 0x00, 0x01, 0xB3, 0x5A, 0x5A];
        assert_eq!(avs3_find_frame_end(&mut pc, &data), END_NOT_FOUND);
        assert_eq!(pc.frame_start_found, 1);
        // state is the last 4 bytes: 01 B3 5A 5A
        assert_eq!(pc.state, 0x01B3_5A5A);
        // empty buffer with pic_found set -> END_NOT_FOUND, state preserved
        assert_eq!(avs3_find_frame_end(&mut pc, &[]), END_NOT_FOUND);
        assert_eq!(pc.frame_start_found, 1);
    }

    #[test]
    fn find_frame_end_stray_pic_byte() {
        // A stray 0xB3 inside the seq payload is a picture start (single-byte
        // first-loop test), so the boundary is the real 00 00 01 B3 later.
        let mut pc = ParseContext::new();
        let data = [
            0x00, 0x00, 0x01, 0xB0, 0x22, 0xB3, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xB3, 0x5A,
        ];
        let next = avs3_find_frame_end(&mut pc, &data);
        // first loop finds stray B3 at index 5 -> cur 6; second loop finds the
        // real B3 at index 20 -> returns 20 - 3 = 17
        assert_eq!(next, 17);
    }

    #[test]
    fn nal_units_seq_header_main10_quirk() {
        // Spec-layout MAIN10 seq header: profile 0x22, ratecode 3 (25 fps).
        // The C parser reads ratecode at bits 63..67 (off-by-3) -> 8 (60 fps).
        let mut s = AVCodecParserContext::new(Avs3Parser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        let payload = [
            0x22, 0x00, 0x80, 0x08, 0x00, 0x0C, 0x12, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let mut buf = vec![0x00, 0x00, 0x01, 0xB0];
        buf.extend_from_slice(&payload);
        parse_avs3_nal_units(&mut s, &buf, buf.len() as i32, &mut avctx);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, picture_type::I);
        // off-by-3: spec ratecode 3 -> parser ratecode 8
        assert_eq!(avctx.framerate(), AVRational::new(60, 1));
        // sample_precision read at bits 55..58 = 0 -> pix_fmt NONE
        assert_eq!(avctx.pix_fmt(), AV_PIX_FMT_NONE);
        // width/height copied from avctx (0 here), not the bitstream
        assert_eq!(s.width, 0);
        assert_eq!(s.coded_width, 0);
        assert_eq!(s.height, 0);
        assert_eq!(s.coded_height, 0);
        // low_delay read at bit 99 = 0 -> has_b_frames >= 1
        assert_eq!(avctx.has_b_frames(), 1);
    }

    #[test]
    fn nal_units_seq_header_main_profile() {
        // MAIN profile 0x20 matches the spec layout: ratecode 5 -> 30 fps,
        // low_delay 1 -> has_b_frames stays 0.
        let mut s = AVCodecParserContext::new(Avs3Parser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        let payload = [
            0x20, 0x00, 0x80, 0x10, 0x00, 0x18, 0x12, 0x05, 0x00, 0x00, 0x00, 0x00, 0x80,
        ];
        let mut buf = vec![0x00, 0x00, 0x01, 0xB0];
        buf.extend_from_slice(&payload);
        parse_avs3_nal_units(&mut s, &buf, buf.len() as i32, &mut avctx);
        assert_eq!(s.key_frame, 1);
        assert_eq!(avctx.framerate(), AVRational::new(30, 1));
        assert_eq!(avctx.has_b_frames(), 0);
        // profile != MAIN10 -> pix_fmt untouched (still NONE default)
        assert_eq!(avctx.pix_fmt(), AV_PIX_FMT_NONE);
    }

    #[test]
    fn nal_units_width_height_from_avctx() {
        let mut s = AVCodecParserContext::new(Avs3Parser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        avctx.set_width_height(1920, 1080);
        let payload = [
            0x22, 0x00, 0x80, 0x08, 0x00, 0x0C, 0x12, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let mut buf = vec![0x00, 0x00, 0x01, 0xB0];
        buf.extend_from_slice(&payload);
        parse_avs3_nal_units(&mut s, &buf, buf.len() as i32, &mut avctx);
        assert_eq!(s.width, 1920);
        assert_eq!(s.coded_width, 1920);
        assert_eq!(s.height, 1080);
        assert_eq!(s.coded_height, 1080);
    }

    #[test]
    fn nal_units_pic_headers() {
        let mut s = AVCodecParserContext::new(Avs3Parser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;

        // intra pic -> I / key
        let intra = [0x00, 0x00, 0x01, 0xB3, 0x5A, 0x5A];
        parse_avs3_nal_units(&mut s, &intra, 6, &mut avctx);
        assert_eq!((s.key_frame, s.pict_type), (1, picture_type::I));

        // inter pic, buf[8] & 3 == 1 -> P / non-key (buf_size 10 > 9)
        let mut inter = [0x00, 0x00, 0x01, 0xB6, 0x3C, 0x3C, 0x3C, 0x3C, 0x3D, 0x3C];
        parse_avs3_nal_units(&mut s, &inter, 10, &mut avctx);
        assert_eq!((s.key_frame, s.pict_type), (0, picture_type::P));

        // inter pic, buf[8] & 3 == 0 -> B
        inter[8] = 0x3C;
        parse_avs3_nal_units(&mut s, &inter, 10, &mut avctx);
        assert_eq!((s.key_frame, s.pict_type), (0, picture_type::B));

        // inter pic, buf[8] & 3 == 3 -> P
        inter[8] = 0x3F;
        parse_avs3_nal_units(&mut s, &inter, 10, &mut avctx);
        assert_eq!((s.key_frame, s.pict_type), (0, picture_type::P));

        // inter pic, buf[8] & 3 == 2 -> B
        inter[8] = 0x3E;
        parse_avs3_nal_units(&mut s, &inter, 10, &mut avctx);
        assert_eq!((s.key_frame, s.pict_type), (0, picture_type::B));

        // buf_size <= 9: pict_type NOT touched (stays B from above)
        let short = [0x00, 0x00, 0x01, 0xB6, 0x3C, 0x3C, 0x3C, 0x3C, 0x01];
        parse_avs3_nal_units(&mut s, &short, 9, &mut avctx);
        assert_eq!(s.key_frame, 0);
        assert_eq!(s.pict_type, picture_type::B); // unchanged

        // buf_size < 5: nothing touched
        let tiny = [0x00, 0x00, 0x01, 0xB3];
        parse_avs3_nal_units(&mut s, &tiny, 4, &mut avctx);
        assert_eq!(s.key_frame, 0);
        assert_eq!(s.pict_type, picture_type::B);
    }

    #[test]
    fn nal_units_ignores_non_start_code() {
        let mut s = AVCodecParserContext::new(Avs3Parser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        let data = [0x00, 0x00, 0x02, 0xB3, 0x5A, 0x5A];
        parse_avs3_nal_units(&mut s, &data, 6, &mut avctx);
        assert_eq!(s.key_frame, -1); // initial value untouched
    }

    #[test]
    fn parse_complete_frames_flag() {
        let mut reg = ParserRegistry::new();
        reg.register(Avs3Parser::descriptor());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_AVS3).unwrap();
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS3;
        let data = [0x00, 0x00, 0x01, 0xB3, 0x5A, 0x5A];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, 6);
        assert_eq!(pkt.unwrap().data(), &data[..]);
        assert_eq!(s.key_frame, 1);
    }

    #[test]
    fn parse_buffers_and_flushes() {
        // seq + intra, fed byte by byte: no packet until the boundary / EOF.
        let (mut s, mut avctx) = harness();
        let data = [
            0x00, 0x00, 0x01, 0xB0, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xB3, 0x5A, 0x5A, 0x5A,
        ];
        let mut packets = Vec::new();
        for b in data {
            let (index, pkt, _, _) = call(&mut s, &mut avctx, &[b]);
            assert_eq!(index, 1);
            if let Some(p) = pkt {
                packets.push(p);
            }
        }
        assert!(packets.is_empty(), "nothing before a boundary");
        // EOF flush emits the single frame
        loop {
            let (index, pkt, _, _) = call(&mut s, &mut avctx, &[]);
            let done = pkt.is_none() && index == 0;
            if let Some(p) = pkt {
                packets.push(p);
            }
            if done {
                break;
            }
        }
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0], data[..]);
    }
}
