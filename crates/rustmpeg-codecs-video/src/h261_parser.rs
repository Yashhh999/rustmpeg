//! H.261 parser — literal port of `libavcodec/h261_parser.c`
//! (FFmpeg release/9.1).
//!
//! The parser splits an H.261 elementary stream into coded pictures at the
//! 22-bit picture start code (PSC). The C `h261_find_frame_end` keeps a
//! 32-bit `state` holding the last four bytes in MSB order and, for every
//! incoming byte, tests all eight bit alignments `j`:
//!
//! ```text
//! ((state >> j) & 0xFFFFF0) == 0x000100
//! ```
//!
//! i.e. after shifting right by `j`, bits 31..4 must equal `0x000100`
//! (23 zero bits, a one, four zero bits) while bits 3..0 are don't-care.
//! For byte-aligned streams (`j == 0`) this is the byte pattern
//! `00 00 01 0X`; the bit-shifted alignments let the PSC straddle byte
//! boundaries. The first PSC sets `vop_found`; the *next* PSC ends the
//! frame and is reported as `i - 2` (the two bytes before the PSC's
//! `00 00 01` prefix belong to the next picture and are replayed through
//! `ff_combine_frame`'s overread path).
//!
//! The C private data is a bare `ParseContext`
//! (`priv_data_size = sizeof(ParseContext)`), so the port is a
//! [`H261Parser`] (context-aware), not the simple `Parser` trait: the C
//! callback needs both `AVCodecParserContext` and `AVCodecContext`.
//!
//! # Traps (bit-exactness notes)
//!
//! * `pc->state` is `uint32_t`; `state = (state << 8) | buf[i]` discards
//!   the high byte (Rust `u32 << 8` wraps identically).
//! * On a frame end the C code stores
//!   `pc->state = (state >> (3 * 8)) + 0xFF00`. `(state >> 24)` is the
//!   oldest buffered byte (0..=255), so the sum is `0xFF00 | byte` with no
//!   carry; the state becomes the overread replay seed, not `-1` (unlike
//!   the H.263/AVS2 parsers).
//! * The first loop's `i` is incremented *after* the body, so when
//!   `vop_found` is set the second loop resumes at `trigger_index + 1`
//!   (the triggering byte is not re-scanned).
//! * `return i - 2` can be negative (`-2`/`-1`) when the second PSC is
//!   found within the first two bytes of the chunk; `av_parser_parse2`
//!   clamps the negative index to 0 and re-feeds the same bytes.
//! * `h261_parse` never touches any `AVCodecParserContext` side info
//!   (no `pict_type`/`width`/`key_frame` writes) — unlike most other
//!   parsers the H.261 parser only packetizes.
//! * `avctx` is unused by `h261_find_frame_end` (C passes it but never
//!   reads it).
//!
//! # Limits
//!
//! * `ff_combine_frame`'s `AVERROR(ENOMEM)` path is not representable
//!   (allocation failure aborts); like C, any negative `ff_combine_frame`
//!   return makes `h261_parse` return `buf_size` with a NULL output.
//! * The C `av_assert0`/`av_assert1` checks live in `parser.c` /
//!   `av_parser_parse2`, not here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H261;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::AVPacket;

/// `ff_h261_parser` (`libavcodec/h261_parser.c`). The C private data is a
/// bare `ParseContext`; the port keeps it in [`H261Parser::pc`].
#[derive(Debug, Default)]
pub struct H261Parser {
    pc: ParseContext,
}

impl H261Parser {
    /// `av_parser_init(AV_CODEC_ID_H261)` state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
        }
    }

    /// The `ff_h261_parser` descriptor
    /// (`PARSER_CODEC_LIST(AV_CODEC_ID_H261)`, `.parse = h261_parse`,
    /// `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_H261], "h261", || Box::new(Self::new()))
    }

    /// `h261_find_frame_end` (`h261_parser.c`).
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut vop_found = self.pc.frame_start_found;
        let mut state = self.pc.state;
        let buf_size = buf.len() as i32;
        let mut i: i32 = 0;

        // C: for (i = 0; i < buf_size && !vop_found; i++)
        while i < buf_size && vop_found == 0 {
            state = (state << 8) | u32::from(buf[i as usize]);
            for j in 0..8 {
                if ((state >> j) & 0xFFFF_F0) == 0x0001_00 {
                    vop_found = 1;
                    break;
                }
            }
            i += 1;
        }

        if vop_found != 0 {
            // C: for (; i < buf_size; i++)
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                for j in 0..8 {
                    if ((state >> j) & 0xFFFF_F0) == 0x0001_00 {
                        self.pc.frame_start_found = 0;
                        // C: pc->state = (state >> (3 * 8)) + 0xFF00;
                        self.pc.state = (state >> 24) + 0xFF00;
                        return i - 2;
                    }
                }
                i += 1;
            }
        }

        self.pc.frame_start_found = vop_found;
        self.pc.state = state;
        END_NOT_FOUND
    }
}

impl ParserImpl for H261Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        _avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let next: i32;
        let frame: Option<Vec<u8>>;

        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            next = buf_size;
            frame = Some(buf.to_vec());
        } else {
            next = self.find_frame_end(buf);
            // C: if (ff_combine_frame(pc, next, &buf, &buf_size) < 0)
            //        { *poutbuf = NULL; *poutbuf_size = 0; return buf_size; }
            // Both the buffered (-1) and the error returns are negative.
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((0, f)) => frame = f,
                _ => return Ok((buf_size, None)),
            }
        }

        // C: *poutbuf = buf; *poutbuf_size = buf_size; — non-NULL even when
        // empty; av_parser_parse2 drops zero-size packets.
        let frame = frame.unwrap_or_default();
        let pkt = Some(AVPacket::new(&frame));
        Ok((next, pkt))
    }

    /// `ff_parse_close`: frees the `ParseContext` buffer (C `av_freep`).
    fn close(&mut self) {
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_H261
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE};
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};
    use rustmpeg_util::frame::picture_type;

    /// Fresh `av_parser_init(AV_CODEC_ID_H261)` + video `AVCodecContext`.
    fn ctx() -> (AVCodecParserContext, AVCodecContext) {
        let mut reg = ParserRegistry::new();
        reg.register(H261Parser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_H261).expect("h261 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H261;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        (s, avctx)
    }

    #[test]
    fn descriptor_matches_c() {
        let d = H261Parser::descriptor();
        assert_eq!(d.name, "h261");
        assert!(d.handles(AV_CODEC_ID_H261));
        assert_eq!(d.codec_ids[0], AV_CODEC_ID_H261);
        // PARSER_CODEC_LIST pads the seven codec_ids with AV_CODEC_ID_NONE.
        assert_eq!(d.codec_ids[1], AV_CODEC_ID_NONE);
        assert_eq!(d.codec_ids[6], AV_CODEC_ID_NONE);
        // av_parser_init special-cases AV_CODEC_ID_NONE (C returns NULL).
        let mut reg = ParserRegistry::new();
        reg.register(d);
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        let mut p = H261Parser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_H261);
        p.close();
    }

    #[test]
    fn find_frame_end_no_pic() {
        let mut p = H261Parser::new();
        assert_eq!(p.find_frame_end(b"abcd"), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        // state holds the last four bytes: "abcd"
        assert_eq!(p.pc.state, 0x6162_6364);
    }

    #[test]
    fn find_frame_end_pic_at_start() {
        let mut p = H261Parser::new();
        let buf = [0, 1, 0, 0xAA, 0xBB, 0, 1, 0, 0xCC];
        // first loop finds the PSC at 2 (i -> 3), second finds the next PSC
        // at 7 -> return 7 - 2 = 5.
        assert_eq!(p.find_frame_end(&buf), 5);
        assert_eq!(p.pc.frame_start_found, 0);
        // pc->state = (state >> 24) + 0xFF00; the oldest byte of the
        // 4-byte window ending at index 7 is 0xBB.
        assert_eq!(p.pc.state, 0xFFBB);
    }

    #[test]
    fn find_frame_end_negative_next_minus2() {
        let mut p = H261Parser::new();
        // Seed vop_found = 1 and state = 1 so the second call's second loop
        // starts at i = 0 and triggers immediately: state = (1 << 8) | 0 =
        // 0x00000100 -> j = 0 match -> return 0 - 2 = -2.
        p.pc.frame_start_found = 1;
        p.pc.state = 0x0000_0001;
        assert_eq!(p.find_frame_end(&[0x00]), -2);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, 0xFF00); // (0x00000100 >> 24) + 0xFF00
    }

    #[test]
    fn find_frame_end_negative_next_minus1() {
        let mut p = H261Parser::new();
        // vop_found = 1, state = 0; buf = [0x01, 0x00]: i = 0 gives state
        // 0x01 (no match), i = 1 gives state 0x0100 (j = 0 match) -> -1.
        p.pc.frame_start_found = 1;
        p.pc.state = 0x0000_0000;
        assert_eq!(p.find_frame_end(&[0x01, 0x00]), -1);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, 0xFF00);
    }

    #[test]
    fn find_frame_end_pic_split_across_chunks() {
        let mut p = H261Parser::new();
        // First chunk ends with 00 01; the PSC straddles the boundary.
        assert_eq!(p.find_frame_end(&[0, 1]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, 0x0000_0001);
        // Second chunk: the leading 0x00 completes the PSC (state 0x0100).
        let b = [0, 0xAA, 0xBB, 0, 1, 0, 0xCC];
        // first loop: i=0 -> state 0x0100 -> PSC found, i -> 1;
        // second loop: PSC at 5 -> return 3.
        assert_eq!(p.find_frame_end(&b), 3);
    }

    #[test]
    fn find_frame_end_bit_alignment() {
        // The PSC test is bit-level: 0x02 0x00 .. 0x80 0x00 trigger at
        // j = 1 .. 7. Each is a single PSC with no successor -> END_NOT_FOUND
        // with vop_found = 1.
        for (j, byte) in [(1u32, 0x02u8), (2, 0x04), (3, 0x08), (4, 0x10), (5, 0x20), (6, 0x40), (7, 0x80)] {
            let mut p = H261Parser::new();
            assert_eq!(p.find_frame_end(&[byte, 0x00]), END_NOT_FOUND, "j {j}");
            assert_eq!(p.pc.frame_start_found, 1, "j {j}");
        }
    }

    #[test]
    fn find_frame_end_eof_pic_found() {
        let mut p = H261Parser::new();
        assert_eq!(p.find_frame_end(&[0, 0, 1, 0x00]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 1);
        let state = p.pc.state;
        // EOF with pic_found: END_NOT_FOUND, state untouched.
        assert_eq!(p.find_frame_end(&[]), END_NOT_FOUND);
        assert_eq!(p.pc.state, state);
        assert_eq!(p.pc.frame_start_found, 1);
    }

    #[test]
    fn parse_complete_frames_flag() {
        let (mut s, mut avctx) = ctx();
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let data = [0u8, 0, 1, 0x00, 1, 2, 3];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(pkt.unwrap().data(), &data[..]);
        // No buffering: a second identical call emits the same packet.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 7).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(pkt.unwrap().data(), &data[..]);
    }

    #[test]
    fn parse_emits_no_side_info() {
        let (mut s, mut avctx) = ctx();
        let data = [0u8, 1, 0, 0xAA, 0xBB, 0, 1, 0, 0xCC];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, 5);
        let pkt = pkt.expect("first frame");
        assert_eq!(pkt.data(), &data[..5]);
        // The H.261 parser writes no side info.
        assert_eq!(s.key_frame, -1);
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!((s.width, s.height), (0, 0));
        assert_eq!((s.coded_width, s.coded_height), (0, 0));
    }
}
