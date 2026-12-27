//! AVS2-P2/IEEE1857.4 video parser — literal port of
//! `libavcodec/avs2_parser.c` (FFmpeg release/9.1).
//!
//! The parser splits an AVS2 elementary stream into coded pictures at the
//! `0x000001B0` (sequence header), `0x000001B3` (I picture) and
//! `0x000001B6` (P/B/S picture) start codes, buffering partial frames with
//! [`ff_combine_frame`] exactly like the C `ParseContext` machine. On each
//! completed frame it parses the leading unit:
//!
//! * sequence header (`0xB0`): 14-bit width/height, `FFALIGN(width, 8)`
//!   coded size, frame-rate code -> [`AVCodecContext::framerate`], and
//!   `has_b_frames` from the `low_delay` flag;
//! * I picture (`0xB3`): `key_frame = 1`, `pict_type = I`;
//! * P/B/S picture (`0xB6`): `key_frame = 0`, `pict_type` from
//!   `buf[8] & 3` (1 -> P, 3 -> S, else B).
//!
//! The C private data is a bare `ParseContext`
//! (`priv_data_size = sizeof(ParseContext)`), so the port is a
//! [`ParserImpl`] (context-aware), not the simple `Parser` trait: the C
//! callback needs both `AVCodecParserContext` and `AVCodecContext`.
//!
//! # Traps (bit-exactness notes)
//!
//! * `pc->state` is `uint32_t`; the C assignment `pc->state = -1` becomes
//!   `u32::MAX`. The start-code test is `(state & 0xFFFFFF00) == 0x100`:
//!   the last three bytes are `00 00 01` and the current byte is the start
//!   code.
//! * A frame end is reported as `cur - 3` where `cur` is the index of the
//!   *next* unit start code. When the `00 00 01` prefix ends the previous
//!   chunk and the start-code byte is the first byte of the current chunk,
//!   `next` is negative (`-3`): the last three buffered bytes belong to the
//!   next frame and are handed back through `ff_combine_frame`'s overread
//!   path. `av_parser_parse2` clamps the negative index to 0 and re-feeds
//!   the same bytes.
//! * `avs2_find_frame_end` returns `END_NOT_FOUND` *without* storing
//!   `pc->state` when `pic_found && buf_size == 0` (EOF flush); the state
//!   is unchanged either way.
//! * `parse_avs2_seq_header` reads exactly `buf_size_min = 15` bytes
//!   (120 bits) via `init_get_bits8`; the layout is 94 bits, the remaining
//!   26 bits are never read.
//! * `FFMAX(avctx->has_b_frames, !low_delay)`: `has_b_frames` is an
//!   `AVOption` int in the local `AVCodecContext`, so the read goes through
//!   `has_b_frames()` and the write through `set_option_int`.
//! * The C `av_log(AV_LOG_DEBUG, "AVS2 parse seq HDR: ...")` is dropped:
//!   this crate has no logging facility. It has no effect on parser state.
//!
//! # Limits
//!
//! * The `av_log` debug line (seq-header dump) is not reproduced.
//! * `ff_combine_frame`'s `AVERROR(ENOMEM)` path is not representable
//!   (allocation failure aborts); like C, any negative `ff_combine_frame`
//!   return makes `avs2_parse` return `buf_size` with a NULL output.
//! * The C `av_assert1(ret >= 0)` after `init_get_bits8` is a no-op here:
//!   a 15-byte buffer always initializes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown
)]

use crate::avs2::FF_AVS2_FRAME_RATE_TAB;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVS2;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::AVPacket;

/// `AVS2_SEQ_START_CODE` (`libavcodec/avs2.h`).
const AVS2_SEQ_START_CODE: u8 = 0xB0;
/// `AVS2_INTRA_PIC_START_CODE` (`libavcodec/avs2.h`).
const AVS2_INTRA_PIC_START_CODE: u8 = 0xB3;
/// `AVS2_INTER_PIC_START_CODE` (`libavcodec/avs2.h`).
const AVS2_INTER_PIC_START_CODE: u8 = 0xB6;
/// `AVS2_PROFILE_MAIN10` (`libavcodec/avs2.h`).
const AVS2_PROFILE_MAIN10: u32 = 0x22;
/// `buf_size_min` (`parse_avs2_seq_header`): the C reader is initialized
/// with exactly 15 bytes (`init_get_bits8(&gb, buf, buf_size_min)`).
const BUF_SIZE_MIN: usize = 15;

/// `AVS2_ISPIC(x)` (`libavcodec/avs2.h`).
const fn avs2_ispic(x: u8) -> bool {
    x == AVS2_INTRA_PIC_START_CODE || x == AVS2_INTER_PIC_START_CODE
}

/// `AVS2_ISUNIT(x)` (`libavcodec/avs2.h`).
const fn avs2_isunit(x: u8) -> bool {
    x == AVS2_SEQ_START_CODE || avs2_ispic(x)
}

/// AVS2 parser (`avs2_parser.c`). The C `FFCodecParser.ff_avs2_parser`
/// private data is a bare `ParseContext`; the port keeps it in
/// [`Avs2Parser::pc`].
#[derive(Debug, Default)]
pub struct Avs2Parser {
    pc: ParseContext,
}

impl Avs2Parser {
    /// `av_parser_init(AV_CODEC_ID_AVS2)` state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
        }
    }

    /// The `ff_avs2_parser` descriptor
    /// (`PARSER_CODEC_LIST(AV_CODEC_ID_AVS2)`, `.parse = avs2_parse`,
    /// `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_AVS2], "avs2", || Box::new(Self::new()))
    }

    /// `avs2_find_frame_end` (`avs2_parser.c`).
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut pic_found = self.pc.frame_start_found;
        let mut state = self.pc.state;
        let mut cur = 0usize;
        let buf_size = buf.len();

        if pic_found == 0 {
            while cur < buf_size {
                state = (state << 8) | u32::from(buf[cur]);
                if (state & 0xFFFF_FF00) == 0x100 && avs2_ispic(buf[cur]) {
                    cur += 1;
                    pic_found = 1;
                    break;
                }
                cur += 1;
            }
        }

        if pic_found != 0 {
            // EOF considered as end of frame.
            if buf_size == 0 {
                return END_NOT_FOUND;
            }
            while cur < buf_size {
                state = (state << 8) | u32::from(buf[cur]);
                if (state & 0xFFFF_FF00) == 0x100 && avs2_isunit(buf[cur]) {
                    self.pc.frame_start_found = 0;
                    self.pc.state = u32::MAX; // C: pc->state = -1 (uint32_t)
                    return cur as i32 - 3;
                }
                cur += 1;
            }
        }

        self.pc.frame_start_found = pic_found;
        self.pc.state = state;

        END_NOT_FOUND
    }

    /// `parse_avs2_seq_header` (`avs2_parser.c`). `buf` is the unit payload
    /// after the `0x000001B0` start code (C `buf + 4`).
    fn parse_avs2_seq_header(
        s: &mut AVCodecParserContext,
        buf: &[u8],
        avctx: &mut AVCodecContext,
    ) {
        // update buf_size_min if parse more deeper
        if buf.len() < BUF_SIZE_MIN {
            return;
        }

        // init_get_bits8(&gb, buf, buf_size_min): 15 bytes = 120 bits.
        let mut gb = GetBitContext::init_get_bits(&buf[..BUF_SIZE_MIN]);

        s.key_frame = 1;
        s.pict_type = picture_type::I;

        let profile = gb.get_bits(8);
        let level = gb.get_bits(8);

        // progressive_sequence     u(1)
        // field_coded_sequence     u(1)
        gb.skip_bits(2);

        let width = gb.get_bits(14);
        let height = gb.get_bits(14);

        let chroma = gb.get_bits(2);
        let sample_precision = gb.get_bits(3);
        let mut encoding_precision = 1u32;
        if profile == AVS2_PROFILE_MAIN10 {
            encoding_precision = gb.get_bits(3);
        }

        let aspect_ratio = gb.get_bits(4);
        let frame_rate_code = gb.get_bits(4);

        // bit_rate_lower       u(18)
        // marker_bit           f(1)
        // bit_rate_upper       u(12)
        gb.skip_bits(31);

        let low_delay = gb.get_bits(1);

        s.width = width as i32;
        s.height = height as i32;
        // FFALIGN(width, 8) / FFALIGN(height, 8)
        s.coded_width = (width as i32 + 7) & !7;
        s.coded_height = (height as i32 + 7) & !7;
        let framerate = FF_AVS2_FRAME_RATE_TAB[frame_rate_code as usize];
        avctx.set_framerate(framerate);
        // FFMAX(avctx->has_b_frames, !low_delay)
        let low_delay_flag = i32::from(low_delay == 0);
        let has_b_frames = avctx.has_b_frames().max(low_delay_flag);
        avctx.set_option_int("has_b_frames", i64::from(has_b_frames));

        // C av_log(avctx, AV_LOG_DEBUG, "AVS2 parse seq HDR: profile %x,
        // level %x, width %d, height %d, chroma %d, sample_precision %d
        // bits, encoding_precision %d bits, aspect_ratio 0x%x, framerate
        // %d/%d, low_delay %d\n", ...) is dropped (no logging in this
        // crate). `profile` selects the main10 encoding_precision read;
        // level/chroma/sample_precision/encoding_precision/aspect_ratio
        // only feed that log, so they are consumed to keep the bit-reader
        // index bit-exact without further use.
        let _ = (level, chroma, sample_precision, encoding_precision, aspect_ratio);
    }

    /// `parse_avs2_units` (`avs2_parser.c`). `buf` is the whole combined
    /// frame (C passes the `ff_combine_frame` output).
    fn parse_avs2_units(
        s: &mut AVCodecParserContext,
        buf: &[u8],
        avctx: &mut AVCodecContext,
    ) {
        if buf.len() < 5 {
            return;
        }

        if !(buf[0] == 0x0 && buf[1] == 0x0 && buf[2] == 0x1) {
            return;
        }

        match buf[3] {
            AVS2_SEQ_START_CODE => Self::parse_avs2_seq_header(s, &buf[4..], avctx),
            AVS2_INTRA_PIC_START_CODE => {
                s.key_frame = 1;
                s.pict_type = picture_type::I;
            }
            AVS2_INTER_PIC_START_CODE => {
                s.key_frame = 0;
                if buf.len() > 9 {
                    let pic_code_type = buf[8] & 0x3;
                    s.pict_type = if pic_code_type == 1 {
                        picture_type::P
                    } else if pic_code_type == 3 {
                        picture_type::S
                    } else {
                        picture_type::B
                    };
                }
            }
            _ => {}
        }
    }
}

impl ParserImpl for Avs2Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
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

        // C: *buf / *buf_size now describe the combined frame (or the input
        // when nothing was buffered). `frame` is always Some here.
        let frame = frame.unwrap_or_default();
        Self::parse_avs2_units(s, &frame, avctx);

        // C: *poutbuf = buf; *poutbuf_size = buf_size; — non-NULL even when
        // empty; av_parser_parse2 drops zero-size packets.
        let pkt = Some(AVPacket::new(&frame));
        Ok((next, pkt))
    }

    /// `ff_parse_close`: frees the `ParseContext` buffer (C `av_freep`).
    fn close(&mut self) {
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AVS2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{
        AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS2, AV_CODEC_ID_NONE,
    };
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};
    use rustmpeg_util::frame::picture_type;

    /// Per-packet side info captured right after the emitting parse call.
    type PktInfo = (Vec<u8>, i32, i32, i32, i32, i32, i32);

    /// Fresh `av_parser_init(AV_CODEC_ID_AVS2)` + video `AVCodecContext`.
    fn ctx() -> (AVCodecParserContext, AVCodecContext) {
        let mut reg = ParserRegistry::new();
        reg.register(Avs2Parser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_AVS2).expect("avs2 parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS2;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        (s, avctx)
    }

    /// One `av_parser_parse2` call; returns (index, packet bytes).
    fn parse2(
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        data: &[u8],
        pos: i64,
    ) -> (i32, Option<Vec<u8>>) {
        let (index, pkt) = av_parser_parse2(s, avctx, data, 0, 0, pos).unwrap();
        (index, pkt.map(|p| p.data().to_vec()))
    }

    /// Feed arbitrary chunks through `av_parser_parse2` (honouring the
    /// returned index, including the negative-index re-feed) plus the EOF
    /// flush; returns the emitted packets with their side info.
    fn parse_chunks(chunks: &[&[u8]]) -> Vec<PktInfo> {
        let (mut s, mut avctx) = ctx();
        let mut out = Vec::new();
        let mut pos_total = 0i64;
        for chunk in chunks {
            let mut pos = 0usize;
            let mut guard = 0usize;
            loop {
                guard += 1;
                assert!(guard < 1000, "parse loop did not converge");
                let (index, pkt) =
                    parse2(&mut s, &mut avctx, &chunk[pos..], pos_total + pos as i64);
                let has_pkt = pkt.is_some();
                if let Some(p) = pkt {
                    out.push((
                        p,
                        s.key_frame,
                        s.pict_type,
                        s.width,
                        s.height,
                        s.coded_width,
                        s.coded_height,
                    ));
                }
                if index > 0 {
                    pos += index as usize;
                } else if !has_pkt {
                    break;
                }
                if pos >= chunk.len() {
                    break;
                }
            }
            pos_total += chunk.len() as i64;
        }
        for _ in 0..4 {
            let (index, pkt) = parse2(&mut s, &mut avctx, &[], pos_total);
            let has_pkt = pkt.is_some();
            if let Some(p) = pkt {
                out.push((
                    p,
                    s.key_frame,
                    s.pict_type,
                    s.width,
                    s.height,
                    s.coded_width,
                    s.coded_height,
                ));
            }
            if index > 0 || !has_pkt {
                break;
            }
        }
        out
    }

    /// Feed `data` in `chunk`-sized pieces plus the EOF flush.
    fn parse_all(data: &[u8], chunk: usize) -> Vec<PktInfo> {
        let chunks: Vec<&[u8]> = data.chunks(chunk.max(1)).collect();
        parse_chunks(&chunks)
    }

    /// Build a sequence-header unit payload (after `00 00 01 B0`).
    fn seq_payload(
        profile: u32,
        width: u32,
        height: u32,
        sample_precision: u32,
        encoding_precision: u32,
        fr_code: u32,
        low_delay: u32,
    ) -> Vec<u8> {
        let mut bits: Vec<u8> = Vec::new();
        let mut put = |val: u32, n: u32| {
            for i in (0..n).rev() {
                bits.push(((val >> i) & 1) as u8);
            }
        };
        put(profile, 8);
        put(0x14, 8); // level
        put(1, 1); // progressive_sequence
        put(0, 1); // field_coded_sequence
        put(width, 14);
        put(height, 14);
        put(1, 2); // chroma 4:2:0
        put(sample_precision, 3);
        if profile == AVS2_PROFILE_MAIN10 {
            put(encoding_precision, 3);
        }
        put(1, 4); // aspect_ratio
        put(fr_code, 4);
        put(0, 18); // bit_rate_lower
        put(1, 1); // marker_bit
        put(0, 12); // bit_rate_upper
        put(low_delay, 1);
        while bits.len() % 8 != 0 {
            bits.push(0);
        }
        // The C reader window is buf_size_min = 15 bytes; real AVS2 sequence
        // headers carry more syntax after low_delay. Pad so the unit is a
        // valid standalone frame (the parser only reads the first 94 bits).
        while bits.len() < 16 * 8 {
            bits.push(0);
        }
        let mut out = Vec::new();
        for ch in bits.chunks(8) {
            let mut b = 0u8;
            for &bit in ch {
                b = (b << 1) | bit;
            }
            out.push(b);
        }
        out
    }

    fn seq_unit(
        profile: u32,
        width: u32,
        height: u32,
        sample_precision: u32,
        encoding_precision: u32,
        fr_code: u32,
        low_delay: u32,
    ) -> Vec<u8> {
        let mut v = vec![0, 0, 1, AVS2_SEQ_START_CODE];
        v.extend_from_slice(&seq_payload(
            profile,
            width,
            height,
            sample_precision,
            encoding_precision,
            fr_code,
            low_delay,
        ));
        v
    }

    fn pic_unit(code: u8, pic_code_type: Option<u8>, payload_len: usize) -> Vec<u8> {
        let mut v = vec![0, 0, 1, code];
        v.resize(4 + payload_len, 0x5A);
        if let Some(t) = pic_code_type {
            if payload_len > 4 {
                v[8] = (v[8] & !0x3) | (t & 0x3);
            }
        }
        v
    }

    #[test]
    fn descriptor_matches_c() {
        let d = Avs2Parser::descriptor();
        assert_eq!(d.name, "avs2");
        assert!(d.handles(AV_CODEC_ID_AVS2));
        assert_eq!(d.codec_ids[0], AV_CODEC_ID_AVS2);
        // PARSER_CODEC_LIST pads the seven codec_ids with AV_CODEC_ID_NONE.
        assert_eq!(d.codec_ids[1], AV_CODEC_ID_NONE);
        assert_eq!(d.codec_ids[6], AV_CODEC_ID_NONE);
        // av_parser_init special-cases AV_CODEC_ID_NONE (C returns NULL).
        let mut reg = ParserRegistry::new();
        reg.register(d);
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        let mut p = Avs2Parser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_AVS2);
        p.close();
    }

    #[test]
    fn find_frame_end_no_pic() {
        let mut p = Avs2Parser::new();
        assert_eq!(p.find_frame_end(b"garbage"), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        // state holds the last four bytes: "bage"
        assert_eq!(p.pc.state, 0x6261_6765);
    }

    #[test]
    fn find_frame_end_pic_at_start() {
        let mut p = Avs2Parser::new();
        let buf = [0, 0, 1, 0xB3, 1, 2, 3, 0, 0, 1, 0xB6, 9, 9];
        // first loop finds B3 at 3 (cur -> 4), second finds B6 at 10 -> 7
        assert_eq!(p.find_frame_end(&buf), 7);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, u32::MAX); // C: pc->state = -1
    }

    #[test]
    fn find_frame_end_negative_next() {
        let mut p = Avs2Parser::new();
        // First chunk: an I picture plus the 00 00 01 prefix of the next unit.
        let a = [0, 0, 1, 0xB3, 1, 2, 3, 0, 0, 1];
        assert_eq!(p.find_frame_end(&a), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 1);
        // Second chunk starts with the start-code byte: next = -3.
        let b = [0xB6, 1, 2, 3];
        assert_eq!(p.find_frame_end(&b), -3);
        assert_eq!(p.pc.frame_start_found, 0);
        assert_eq!(p.pc.state, u32::MAX);
    }

    #[test]
    fn find_frame_end_pic_split_across_chunks() {
        let mut p = Avs2Parser::new();
        // First chunk ends with 00 00; the pic start code straddles.
        assert_eq!(p.find_frame_end(&[0, 0]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 0);
        let b = [1, 0xB3, 1, 2, 3, 0, 0, 1, 0xB6];
        // first loop: cur=0 (0x01), cur=1 (0xB3) -> pic found, cur=2;
        // second loop: B6 at 8 -> 5
        assert_eq!(p.find_frame_end(&b), 5);
    }

    #[test]
    fn find_frame_end_unit_codes() {
        // B0/B3/B6 are unit boundaries; B1/B2/B5 are not.
        for code in [0xB0u8, 0xB3, 0xB6] {
            let mut p = Avs2Parser::new();
            let buf = [0, 0, 1, 0xB3, 1, 2, 3, 0, 0, 1, code, 9];
            assert_eq!(p.find_frame_end(&buf), 7, "code {code:#x}");
        }
        for code in [0xB1u8, 0xB2, 0xB5] {
            let mut p = Avs2Parser::new();
            let buf = [0, 0, 1, 0xB3, 1, 2, 3, 0, 0, 1, code, 9];
            assert_eq!(p.find_frame_end(&buf), END_NOT_FOUND, "code {code:#x}");
        }
    }

    #[test]
    fn find_frame_end_eof_pic_found() {
        let mut p = Avs2Parser::new();
        assert_eq!(p.find_frame_end(&[0, 0, 1, 0xB3]), END_NOT_FOUND);
        assert_eq!(p.pc.frame_start_found, 1);
        let state = p.pc.state;
        // EOF with pic_found: END_NOT_FOUND, state untouched.
        assert_eq!(p.find_frame_end(&[]), END_NOT_FOUND);
        assert_eq!(p.pc.state, state);
        assert_eq!(p.pc.frame_start_found, 1);
    }

    #[test]
    fn seq_header_main_profile() {
        let (mut s, mut avctx) = ctx();
        let unit = seq_unit(0x20, 320, 240, 1, 2, 3, 0);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, picture_type::I);
        assert_eq!((s.width, s.height), (320, 240));
        assert_eq!((s.coded_width, s.coded_height), (320, 240));
        assert_eq!(avctx.framerate(), rustmpeg_util::AVRational::new(25, 1));
        assert_eq!(avctx.has_b_frames(), 1);
    }

    #[test]
    fn seq_header_main10_shifts_fields() {
        let (mut s, mut avctx) = ctx();
        // profile 0x22: the extra encoding_precision u(3) shifts everything
        // after sample_precision by 3 bits.
        let unit = seq_unit(0x22, 1920, 1080, 2, 2, 3, 0);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!((s.width, s.height), (1920, 1080));
        assert_eq!((s.coded_width, s.coded_height), (1920, 1080));
        assert_eq!(avctx.framerate(), rustmpeg_util::AVRational::new(25, 1));
        assert_eq!(avctx.has_b_frames(), 1);
    }

    #[test]
    fn seq_header_short_ignored() {
        let (mut s, mut avctx) = ctx();
        // 14-byte payload: below buf_size_min, nothing may change.
        let mut unit = seq_unit(0x20, 320, 240, 1, 2, 3, 0);
        unit.truncate(4 + 14);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!(s.key_frame, -1); // av_parser_init value
        assert_eq!((s.width, s.height), (0, 0));
        assert_eq!(avctx.framerate(), rustmpeg_util::AVRational::new(0, 1));
        assert_eq!(avctx.has_b_frames(), 0);
    }

    #[test]
    fn seq_header_framerate_codes() {
        for code in 0..16u32 {
            let (mut s, mut avctx) = ctx();
            let unit = seq_unit(0x20, 64, 48, 1, 2, code, 0);
            Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
            let want = FF_AVS2_FRAME_RATE_TAB[code as usize];
            assert_eq!(avctx.framerate(), want, "code {code}");
        }
    }

    #[test]
    fn seq_header_low_delay_keeps_has_b_frames() {
        let (mut s, mut avctx) = ctx();
        let unit = seq_unit(0x20, 1, 1, 1, 2, 0, 1);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!(avctx.has_b_frames(), 0);
        assert_eq!(avctx.framerate(), rustmpeg_util::AVRational::new(0, 0));
        // FFALIGN(1, 8) == 8
        assert_eq!((s.coded_width, s.coded_height), (8, 8));
    }

    #[test]
    fn seq_header_ffalign_edge() {
        let (mut s, mut avctx) = ctx();
        let unit = seq_unit(0x20, 16383, 16383, 1, 2, 15, 0);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!((s.width, s.height), (16383, 16383));
        assert_eq!((s.coded_width, s.coded_height), (16384, 16384));
        assert_eq!(avctx.framerate(), rustmpeg_util::AVRational::new(0, 0));
    }

    #[test]
    fn seq_header_has_b_frames_monotonic() {
        // FFMAX(avctx->has_b_frames, !low_delay): a preset larger value wins.
        let (mut s, mut avctx) = ctx();
        avctx.set_option_int("has_b_frames", 3);
        let unit = seq_unit(0x20, 64, 48, 1, 2, 3, 0);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!(avctx.has_b_frames(), 3);
    }

    #[test]
    fn units_inter_pic_code_types() {
        // pic_code_type = buf[8] & 3: 1 -> P, 3 -> S, 0/2 -> B.
        for (t, want) in [(0u8, picture_type::B), (1, picture_type::P), (2, picture_type::B), (3, picture_type::S)] {
            let (mut s, mut avctx) = ctx();
            let unit = pic_unit(AVS2_INTER_PIC_START_CODE, Some(t), 16);
            Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
            assert_eq!(s.key_frame, 0, "type {t}");
            assert_eq!(s.pict_type, want, "type {t}");
        }
    }

    #[test]
    fn units_inter_pic_short_keeps_pict_type() {
        let (mut s, mut avctx) = ctx();
        s.pict_type = picture_type::I;
        // buf_size <= 9: the pic_code_type read is skipped.
        for len in [5usize, 6, 9] {
            let mut unit = pic_unit(AVS2_INTER_PIC_START_CODE, Some(1), len - 4);
            unit.truncate(len);
            Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
            assert_eq!(s.key_frame, 0, "len {len}");
            assert_eq!(s.pict_type, picture_type::I, "len {len}");
        }
    }

    #[test]
    fn units_intra_pic() {
        let (mut s, mut avctx) = ctx();
        let unit = pic_unit(AVS2_INTRA_PIC_START_CODE, None, 8);
        Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
        assert_eq!(s.key_frame, 1);
        assert_eq!(s.pict_type, picture_type::I);
    }

    #[test]
    fn units_non_start_code_and_short() {
        let (mut s, mut avctx) = ctx();
        s.key_frame = -1;
        // < 5 bytes
        Avs2Parser::parse_avs2_units(&mut s, &[0, 0, 1, 0xB3], &mut avctx);
        assert_eq!(s.key_frame, -1);
        // not a start code
        Avs2Parser::parse_avs2_units(&mut s, &[0, 0, 2, 0xB3, 1], &mut avctx);
        assert_eq!(s.key_frame, -1);
        // B1/B2/B5: no case
        for code in [0xB1u8, 0xB2, 0xB5] {
            let unit = pic_unit(code, None, 8);
            Avs2Parser::parse_avs2_units(&mut s, &unit, &mut avctx);
            assert_eq!(s.key_frame, -1, "code {code:#x}");
        }
    }

    #[test]
    fn parse_complete_frames_flag() {
        let mut reg = ParserRegistry::new();
        reg.register(Avs2Parser::descriptor());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_AVS2).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AVS2;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let data = [0, 0, 1, 0xB3, 1, 2, 3];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(pkt.unwrap().data(), &data[..]);
        // No buffering: a second identical call emits the same packet.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 7).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(pkt.unwrap().data(), &data[..]);
    }

    #[test]
    fn parse_chunked_equivalence() {
        let mut data = seq_unit(0x20, 64, 48, 1, 2, 3, 0);
        data.extend_from_slice(&pic_unit(AVS2_INTRA_PIC_START_CODE, None, 10));
        data.extend_from_slice(&pic_unit(AVS2_INTER_PIC_START_CODE, Some(1), 10));
        data.extend_from_slice(&pic_unit(AVS2_INTER_PIC_START_CODE, Some(0), 10));
        let whole = parse_all(&data, data.len());
        assert_eq!(whole.len(), 3);
        for chunk in 1..=64usize {
            let got = parse_all(&data, chunk);
            assert_eq!(
                got.iter().map(|x| &x.0).collect::<Vec<_>>(),
                whole.iter().map(|x| &x.0).collect::<Vec<_>>(),
                "chunk {chunk}"
            );
            assert_eq!(
                got.iter().map(|x| x.1).collect::<Vec<_>>(),
                whole.iter().map(|x| x.1).collect::<Vec<_>>(),
                "chunk {chunk} key_frame"
            );
        }
        // I, P, B
        assert_eq!(whole[0].1, 1);
        assert_eq!(whole[1].1, 0);
        assert_eq!(whole[2].1, 0);
        assert_eq!(whole[1].2, picture_type::P);
        assert_eq!(whole[2].2, picture_type::B);
    }

    #[test]
    fn parse_overread_reassembles() {
        // The 00 00 01 prefix of the second unit straddles the chunk
        // boundary: the first packet must end before it and the second
        // packet must start with it (negative-index overread path).
        let mut data = seq_unit(0x20, 64, 48, 1, 2, 3, 0);
        data.extend_from_slice(&pic_unit(AVS2_INTRA_PIC_START_CODE, None, 6));
        data.extend_from_slice(&pic_unit(AVS2_INTER_PIC_START_CODE, Some(1), 6));
        // Tail starts exactly at the P picture's start-code byte; the
        // 00 00 01 prefix stays at the end of the head chunk.
        let split = data.len() - 7;
        let chunks = [&data[..split], &data[split..]];
        let got = parse_chunks(&chunks);
        assert_eq!(got.len(), 2, "packets: {got:?}");
        assert_eq!(got[0].0, data[..split - 3]); // seq + I pic
        assert_eq!(got[1].0, data[split - 3..]); // 00 00 01 + P pic
        assert_eq!(got[0].1, 1); // seq header -> key frame
        assert_eq!(got[1].1, 0); // P pic
        assert_eq!(got[1].2, picture_type::P);
    }

    #[test]
    fn parse_truncated_never_panics() {
        let mut data = seq_unit(0x20, 64, 48, 1, 2, 3, 0);
        data.extend_from_slice(&pic_unit(AVS2_INTRA_PIC_START_CODE, None, 10));
        for len in 0..=data.len() {
            let _ = parse_all(&data[..len], 1);
            let _ = parse_all(&data[..len], 3);
        }
    }

    #[test]
    fn parse_empty_and_garbage() {
        // C ff_combine_frame flushes any buffered tail at EOF (next = 0),
        // so a stream with no start code still yields one final packet.
        assert!(parse_all(&[], 1).is_empty());
        let zeros = parse_all(&[0u8; 7], 1);
        assert_eq!(zeros.len(), 1);
        assert_eq!(zeros[0].0, vec![0u8; 7]);
        assert_eq!(zeros[0].1, -1); // parse_avs2_units: no start code
        let garbage = parse_all(b"no start codes here", 2);
        assert_eq!(garbage.len(), 1);
        assert_eq!(garbage[0].0, b"no start codes here".to_vec());
        // A single 00 00 01 B3 with no payload is a complete (tiny) frame;
        // below 5 bytes parse_avs2_units leaves the side info untouched.
        let tiny = parse_all(&[0, 0, 1, 0xB3], 1);
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny[0].0, vec![0, 0, 1, 0xB3]);
        assert_eq!(tiny[0].1, -1); // buf_size < 5: no state change
        assert_eq!(tiny[0].2, picture_type::I); // av_parser_init value
        let tiny5 = parse_all(&[0, 0, 1, 0xB3, 0x5A], 1);
        assert_eq!(tiny5.len(), 1);
        assert_eq!(tiny5[0].1, 1); // key_frame
        assert_eq!(tiny5[0].2, picture_type::I);
    }
}
