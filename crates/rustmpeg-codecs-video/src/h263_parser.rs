//! H.263 parser — literal port of `libavcodec/h263_parser.c`
//! (FFmpeg release/9.1).
//!
//! The parser splits an H.263 elementary stream into coded pictures at the
//! 22-bit picture start code (PSC). The C `h263_find_frame_end` keeps a
//! 32-bit `state` holding the last four bytes in MSB order and, for every
//! incoming byte, tests the single bit alignment
//!
//! ```text
//! state >> (32 - 22) == 0x20
//! ```
//!
//! i.e. the top 22 bits of the window equal `0x20` (`100000b`): the four
//! bytes are `00 00 8X XX` with `byte2 & 0xFC == 0x80` (`byte2` in
//! `0x80..=0x83`) and the fourth byte a don't-care. The check therefore
//! fires only when the *fourth* byte of the window has been shifted in —
//! a PSC `00 00 80` at the end of a chunk is detected by the first byte of
//! the next chunk. Unlike the H.261 parser there is no `j = 0..8`
//! bit-alignment loop: the H.263 PSC is only matched byte-aligned (the
//! single `>> 10` test).
//!
//! The first PSC sets `vop_found`; the *next* PSC ends the frame and is
//! reported as `i - 3` (the three bytes before the triggering byte are the
//! `00 00 80` prefix of the next picture and are replayed through
//! `ff_combine_frame`'s overread path when `i < 3`). On a frame end the C
//! code stores `pc->state = -1` (`u32::MAX`), which invalidates the window
//! so the next frame's scan starts from a clean slate while still letting
//! `ff_combine_frame`'s overread replay rebuild the correct state.
//!
//! The C private data is a bare `ParseContext`
//! (`priv_data_size = sizeof(ParseContext)`), so the port is a
//! [`H263Parser`] (context-aware), not the simple `Parser` trait: the C
//! callback needs both `AVCodecParserContext` and `AVCodecContext`.
//!
//! # Traps (bit-exactness notes)
//!
//! * `pc->state` is `uint32_t`; `state = (state << 8) | buf[i]` discards
//!   the high byte (Rust `u32 << 8` wraps identically).
//! * The initial `state` is 0, so the three virtual bytes before the
//!   buffer start are zeros: a stream that *begins* with `0x80` (or any
//!   `0x80..=0x83` byte) triggers a PSC at `i = 1` (the leading `00 00`
//!   come from the zeroed state, not from explicit bytes). A brute-force
//!   scanner that requires two explicit `00` bytes is therefore NOT
//!   equivalent — it must zero-pad the buffer start. After a frame end
//!   (`state = u32::MAX`) the opposite holds: the `0xFF` prefix prevents
//!   any match until four fresh bytes have been shifted in.
//! * `state >> (32 - 22) == 0x20` is a *logical* shift (u32); the C
//!   comparison promotes the shifted value to `int` but the value range
//!   (0..=0x3FFFFF) makes that moot.
//! * On a frame end the C code stores `pc->state = -1`, i.e. `u32::MAX`
//!   (unlike the H.261 parser, which stores `(state >> 24) + 0xFF00`).
//! * The first loop's `i` is incremented *inside* the `if` before the
//!   `break`, so when `vop_found` is set the second loop resumes at
//!   `trigger_index + 1` (the triggering byte is not re-scanned).
//! * `return i - 3` can be negative (`-3`/`-2`/`-1`) when the second PSC
//!   completes within the first three bytes of the chunk; `av_parser_parse2`
//!   clamps the negative index to 0 and re-feeds the same bytes, and
//!   `ff_combine_frame` moves the last three buffered bytes into its
//!   overread replay.
//! * `h263_parse` never touches any `AVCodecParserContext` side info
//!   (no `pict_type`/`width`/`key_frame` writes) — the H.263 parser only
//!   packetizes, so every packet reaches the raw demuxer with
//!   `key_frame == -1` (flagged key by C truthiness).
//! * `avctx` is unused by `h263_find_frame_end` (C passes it but never
//!   reads it).
//!
//! # Limits
//!
//! * `ff_combine_frame`'s `AVERROR(ENOMEM)` path is not representable
//!   (allocation failure aborts); like C, any negative `ff_combine_frame`
//!   return makes `h263_parse` return `buf_size` with a NULL output.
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
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H263;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::AVPacket;

/// `ff_h263_parser` (`libavcodec/h263_parser.c`). The C private data is a
/// bare `ParseContext`; the port keeps it in [`H263Parser::pc`].
#[derive(Debug, Default)]
pub struct H263Parser {
    pc: ParseContext,
}

impl H263Parser {
    /// `av_parser_init(AV_CODEC_ID_H263)` state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
        }
    }

    /// The `ff_h263_parser` descriptor
    /// (`PARSER_CODEC_LIST(AV_CODEC_ID_H263)`, `.parse = h263_parse`,
    /// `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_H263], "h263", || Box::new(Self::new()))
    }

    /// `h263_find_frame_end` (`h263_parser.c`).
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut vop_found = self.pc.frame_start_found;
        let mut state = self.pc.state;
        let buf_size = buf.len() as i32;
        let mut i: i32 = 0;

        // C: i = 0; if (!vop_found) for (i = 0; i < buf_size; i++) { ... }
        if vop_found == 0 {
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                // C: state >> (32 - 22) == 0x20 — the 22-bit H.263 picture
                // start code prefix (00 00 8X, byte-aligned).
                if state >> (32 - 22) == 0x20 {
                    i += 1;
                    vop_found = 1;
                    break;
                }
                i += 1;
            }
        }

        if vop_found != 0 {
            // C: for (; i < buf_size; i++)
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                if state >> (32 - 22) == 0x20 {
                    self.pc.frame_start_found = 0;
                    // C: pc->state = -1 (uint32_t)
                    self.pc.state = u32::MAX;
                    return i - 3;
                }
                i += 1;
            }
        }

        self.pc.frame_start_found = vop_found;
        self.pc.state = state;

        END_NOT_FOUND
    }
}

impl ParserImpl for H263Parser {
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
        AV_CODEC_ID_H263
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE};
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};
    use rustmpeg_util::frame::picture_type;

    /// Fresh `av_parser_init(AV_CODEC_ID_H263)` + video `AVCodecContext`.
    fn ctx() -> (AVCodecParserContext, AVCodecContext) {
        let mut reg = ParserRegistry::new();
        reg.register(H263Parser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_H263).expect("h263 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H263;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        (s, avctx)
    }

    #[test]
    fn descriptor_matches_c() {
        let d = H263Parser::descriptor();
        assert_eq!(d.name, "h263");
        assert!(d.handles(AV_CODEC_ID_H263));
        assert_eq!(d.codec_ids[0], AV_CODEC_ID_H263);
        // PARSER_CODEC_LIST pads the seven codec_ids with AV_CODEC_ID_NONE.
        assert_eq!(d.codec_ids[1], AV_CODEC_ID_NONE);
        assert_eq!(d.codec_ids[6], AV_CODEC_ID_NONE);
        // av_parser_init special-cases AV_CODEC_ID_NONE (C returns NULL).
        let mut reg = ParserRegistry::new();
        reg.register(d);
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        let mut p = H263Parser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_H263);
        p.close();
    }

    #[test]
    fn find_frame_end_no_pic() {
        let mut p = H263Parser::new();
        assert_eq!(p.find_frame_end(b"abcd"), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        // state holds the last four bytes: "abcd"
        assert_eq!(p.pc.state, 0x6162_6364);
    }

    #[test]
    fn find_frame_end_pic_at_start() {
        let mut p = H263Parser::new();
        let buf = [0, 0, 0x80, 0x00, 0xAA, 0xBB, 0, 0, 0x80, 0x00, 0xCC];
        // first loop finds the PSC at 3 (i -> 4), second finds the next PSC
        // at 9 -> return 9 - 3 = 6 (the second PSC's first byte).
        assert_eq!(p.find_frame_end(&buf), 6);
        assert_eq!(p.pc.frame_start_found, 0);
        // C: pc->state = -1 (uint32_t)
        assert_eq!(p.pc.state, u32::MAX);
    }

    #[test]
    fn find_frame_end_negative_next_minus3() {
        let mut p = H263Parser::new();
        // Seed vop_found = 1 and state = 0x80 so the second call's second
        // loop triggers at i = 0: state = (0x80 << 8) | 0 = 0x8000 ->
        // 0x8000 >> 10 = 0x20 -> return 0 - 3 = -3.
        p.pc.frame_start_found = 1;
        p.pc.state = 0x0000_0080;
        assert_eq!(p.find_frame_end(&[0x00]), -3);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, u32::MAX); // C: pc->state = -1
    }

    #[test]
    fn find_frame_end_negative_next_minus2() {
        let mut p = H263Parser::new();
        // vop_found = 1, state = 0; buf = [0x80, 0x00]: i = 0 gives state
        // 0x80 (no match), i = 1 gives state 0x8000 (match) -> -2.
        p.pc.frame_start_found = 1;
        p.pc.state = 0x0000_0000;
        assert_eq!(p.find_frame_end(&[0x80, 0x00]), -2);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, u32::MAX);
    }

    #[test]
    fn find_frame_end_negative_next_minus1() {
        let mut p = H263Parser::new();
        // vop_found = 1, state = 0; buf = [0x00, 0x80, 0x00]: i = 0 -> 0,
        // i = 1 -> 0x80, i = 2 -> 0x8000 (match) -> -1.
        p.pc.frame_start_found = 1;
        p.pc.state = 0x0000_0000;
        assert_eq!(p.find_frame_end(&[0x00, 0x80, 0x00]), -1);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, u32::MAX);
    }

    #[test]
    fn find_frame_end_pic_split_across_chunks() {
        let mut p = H263Parser::new();
        // First chunk ends with 00 00; the PSC straddles the boundary.
        assert_eq!(p.find_frame_end(&[0, 0]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, 0x0000_0000);
        // Second chunk: the leading 80 00 completes the PSC (state 0x8000).
        let b = [0x80, 0x00, 0xAA, 0xBB, 0, 0, 0x80, 0x00, 0xCC];
        // first loop: i=0 -> state 0x80, i=1 -> state 0x8000 -> PSC found,
        // i -> 2; second loop: PSC at 7 -> return 7 - 3 = 4.
        assert_eq!(p.find_frame_end(&b), 4);
    }

    #[test]
    fn find_frame_end_byte2_variants() {
        // The 22-bit test accepts byte2 in 0x80..=0x83 (0x80 | low 2 bits)
        // and rejects 0x7F / 0x84. The fourth byte is a don't-care.
        for (byte2, want_found) in [
            (0x80u8, 1),
            (0x81, 1),
            (0x82, 1),
            (0x83, 1),
            (0x84, 0),
            (0x7F, 0),
            (0x00, 0),
            (0xFF, 0),
        ] {
            let mut p = H263Parser::new();
            let buf = [0, 0, byte2, 0x55];
            assert_eq!(
                p.find_frame_end(&buf),
                END_NOT_FOUND,
                "byte2 {byte2:#x}"
            );
            assert_eq!(
                p.pc.frame_start_found, want_found,
                "byte2 {byte2:#x}"
            );
        }
    }

    #[test]
    fn find_frame_end_needs_fourth_byte() {
        // A 3-byte PSC prefix (00 00 80) is not a complete window: the
        // check needs the fourth byte shifted in.
        let mut p = H263Parser::new();
        assert_eq!(p.find_frame_end(&[0, 0, 0x80]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, 0x0000_0080);
        // The next byte completes the window.
        assert_eq!(p.find_frame_end(&[0x00]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 1);
        assert_eq!(p.pc.state, 0x0000_8000);
    }

    #[test]
    fn find_frame_end_eof_pic_found() {
        let mut p = H263Parser::new();
        assert_eq!(p.find_frame_end(&[0, 0, 0x80, 0x00]), END_NOT_FOUND);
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
        let data = [0u8, 0, 0x80, 0x00, 1, 2, 3];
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
        let data = [0u8, 0, 0x80, 0x00, 0xAA, 0xBB, 0, 0, 0x80, 0x00, 0xCC];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, 6);
        let pkt = pkt.expect("first frame");
        assert_eq!(pkt.data(), &data[..6]);
        // The H.263 parser writes no side info.
        assert_eq!(s.key_frame, -1);
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!((s.width, s.height), (0, 0));
        assert_eq!((s.coded_width, s.coded_height), (0, 0));
    }

    #[test]
    fn parse_overread_replay() {
        // The second PSC's 00 00 80 prefix straddles the chunk boundary and
        // completes in the first 3 bytes of the second chunk, so the frame
        // end is reported as a negative index (-3): the last three buffered
        // bytes are replayed through ff_combine_frame's overread path.
        //
        // chunk 1: 00 00 80 00 AA BB 00 00 80   (9 bytes)
        // chunk 2: 00 CC                          (2 bytes)
        // -> packet 1: 00 00 80 00 AA BB (6 bytes, overread 00 00 80)
        // -> packet 2: 00 00 80 00 CC (5 bytes, EOF flush)
        let (mut s, mut avctx) = ctx();
        let c1 = [0u8, 0, 0x80, 0x00, 0xAA, 0xBB, 0, 0, 0x80];
        let c2 = [0x00, 0xCC];
        // First chunk: no frame end, all 9 bytes buffered and consumed.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &c1, 0, 0, 0).unwrap();
        assert_eq!(index, 9, "first chunk buffered");
        assert!(pkt.is_none());
        // Second chunk: the frame end is reported as -3 -> clamped to 0 and
        // the same bytes are re-fed below.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &c2, 0, 0, 9).unwrap();
        let p1 = pkt.expect("first frame");
        assert_eq!(index, 0, "negative index clamped to 0");
        assert_eq!(p1.data(), &[0u8, 0, 0x80, 0x00, 0xAA, 0xBB]);
        // Re-feed the same c2 (the overread bytes were replayed).
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &c2, 0, 0, 9).unwrap();
        assert_eq!(index, 2, "second chunk consumed");
        assert!(pkt.is_none(), "second frame still buffered");
        // EOF flush.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 11).unwrap();
        let p2 = pkt.expect("second frame");
        assert_eq!(index, 0);
        assert_eq!(p2.data(), &[0u8, 0, 0x80, 0x00, 0xCC]);
    }
}
