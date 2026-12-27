//! IPU video parser — literal port of `libavcodec/ipu_parser.c`
//! (FFmpeg release/9.1).
//!
//! # What is ported
//!
//! * [`IpuParser`] (`IPUParseContext`): the private data is a bare
//!   [`ParseContext`] (`priv_data_size = sizeof(IPUParseContext)`, which is
//!   just `ParseContext pc`).
//! * [`IpuParser::scan`] (the inline byte loop of `ipu_parse`): accumulates
//!   `pc.state = (pc.state << 8) | buf[i]` and stops at the first byte that
//!   completes the 4-byte start code `00 00 01 B0` (`state == 0x1b0`),
//!   returning `next = i + 1` (the index *past* the `0xB0`, so the frame
//!   includes the trailing start code). With no match it returns
//!   [`END_NOT_FOUND`]. The final `state` is written back to `pc.state`
//!   before [`ff_combine_frame`] runs (C order).
//! * [`ParserImpl::parse`] (`ipu_parse`): sets
//!   `s->pict_type = AV_PICTURE_TYPE_NONE` and `s->duration = 1` on *every*
//!   call, then either the `PARSER_FLAG_COMPLETE_FRAMES` shortcut
//!   (`next = buf_size`, no scan, **no `pc.state` update**) or the scan +
//!   [`ff_combine_frame`] buffering. When `ff_combine_frame` returns `< 0`
//!   (buffered *or* error) the C returns `buf_size` with a NULL output; the
//!   Rust port returns `Ok((buf_size, None))`.
//! * The `ff_ipu_parser` descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_IPU)`,
//!   `.parse = ipu_parse`, `.close = ff_parse_close`).
//!
//! # Traps (bit-exactness notes)
//!
//! * `pc.state` is `uint32_t`; the test `state == 0x1b0` is an *exact*
//!   32-bit equality, i.e. the last four bytes must be exactly
//!   `00 00 01 B0` (the upper 16 bits must be zero). A `00 00 01 B0` that
//!   straddles a call boundary is detected on the call that supplies the
//!   `0xB0`, because `state` carries the previous bytes across calls.
//! * The start code is a **trailing** delimiter: `next = i + 1` keeps the
//!   `00 00 01 B0` inside the frame it terminates. The next frame begins
//!   immediately after it (with its own flags byte). This is the opposite of
//!   the MPEG/AVS2 parsers, where the `00 00 01` prefix belongs to the *next*
//!   frame and `next` is negative.
//! * `s->pict_type = AV_PICTURE_TYPE_NONE` (0) and `s->duration = 1` are
//!   written unconditionally at the top of `ipu_parse`, *before* the
//!   COMPLETE_FRAMES branch and before any buffering decision — so they are
//!   observable even on calls that emit no packet.
//! * `PARSER_FLAG_COMPLETE_FRAMES` skips the scan **and** the
//!   `ipc->pc.state = state` store, so the parser state is frozen while the
//!   flag is set. The packet is the whole input buffer.
//! * When `ff_combine_frame` buffers (`-1`) the C returns `buf_size` (all
//!   input consumed), *not* `next`. The Rust port matches.
//! * `*poutbuf`/`*poutbuf_size` are set even for a zero-length combined
//!   frame; `av_parser_parse2` drops zero-size packets, so the observable
//!   result of an empty call is "no packet".
//!
//! # Documented limits
//!
//! * There is no `av_log` in `ipu_parser.c`, so nothing is dropped.
//! * `ff_combine_frame`'s `AVERROR(ENOMEM)` path is not representable
//!   (allocation failure aborts); like C, any negative `ff_combine_frame`
//!   return makes `ipu_parse` return `buf_size` with a NULL output.
//! * The C `ff_parse_close` frees the `ParseContext` buffer; in the local
//!   model the buffer is owned by [`IpuParser`], so `close` resets it to
//!   [`ParseContext::new`].
//!
//! # Format note (for the oracle fixtures)
//!
//! An IPU elementary stream is a concatenation of frames, each
//! `[flags byte][macroblock data][00 00 01 B0]`. The `00 00 01 B0` is both
//! the frame delimiter and the 4 trailing bytes the IPU *decoder* ignores
//! (`align_get_bits` then `get_bits_left(gb) == 32`). The `.ipu` container
//! header is 16 bytes: `ipum` + u32le + u16le width + u16le height +
//! u32le nb_frames.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_IPU;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::AVPacket;

/// The IPU frame start code (`00 00 01 B0`), the exact 32-bit value the
/// scanner compares `pc.state` against (`libavcodec/ipu_parser.c`).
const IPU_START_CODE: u32 = 0x1b0;

/// IPU parser (`ipu_parser.c`). The C `FFCodecParser.ff_ipu_parser` private
/// data is a bare `ParseContext`; the port keeps it in [`IpuParser::pc`].
#[derive(Debug, Default)]
pub struct IpuParser {
    pc: ParseContext,
}

impl IpuParser {
    /// `av_parser_init(AV_CODEC_ID_IPU)` state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
        }
    }

    /// The `ff_ipu_parser` descriptor
    /// (`PARSER_CODEC_LIST(AV_CODEC_ID_IPU)`, `.parse = ipu_parse`,
    /// `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_IPU], "ipu", || Box::new(Self::new()))
    }

    /// The inline byte loop of `ipu_parse`: scans `buf` for the first
    /// `00 00 01 B0`, accumulating `pc.state` across the call and storing the
    /// final value back (C `ipc->pc.state = state;` before
    /// `ff_combine_frame`). Returns `next = i + 1` (past the `0xB0`) or
    /// [`END_NOT_FOUND`].
    fn scan(&mut self, buf: &[u8]) -> i32 {
        let mut state = self.pc.state;
        let mut next = END_NOT_FOUND;
        for (i, &b) in buf.iter().enumerate() {
            // C: state = (state << 8) | buf[i]; (uint32_t, wraps)
            state = (state << 8) | u32::from(b);
            if state == IPU_START_CODE {
                next = i as i32 + 1;
                break;
            }
        }
        self.pc.state = state;
        next
    }
}

impl ParserImpl for IpuParser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        _avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let buf_size = buf.len() as i32;
        let next: i32;
        let frame: Option<Vec<u8>>;

        // C writes these unconditionally at the top of ipu_parse.
        s.pict_type = picture_type::NONE;
        s.duration = 1;

        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            // C: next = buf_size; (no scan, no pc.state update)
            next = buf_size;
            frame = Some(buf.to_vec());
        } else {
            next = self.scan(buf);
            // C: if (ff_combine_frame(&ipc->pc, next, &buf, &buf_size) < 0)
            //        { *poutbuf = NULL; *poutbuf_size = 0; return buf_size; }
            // Both the buffered (-1) and the error returns are negative.
            match ff_combine_frame(&mut self.pc, next, buf) {
                Ok((0, f)) => frame = f,
                _ => return Ok((buf_size, None)),
            }
        }

        // C: *poutbuf = buf; *poutbuf_size = buf_size; — non-NULL even when
        // the combined frame is empty; av_parser_parse2 drops zero-size
        // packets.
        let frame = frame.unwrap_or_default();
        let pkt = Some(AVPacket::new(&frame));
        Ok((next, pkt))
    }

    /// `ff_parse_close`: frees the `ParseContext` buffer (C `av_freep`).
    fn close(&mut self) {
        self.pc = ParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_IPU
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264, AV_CODEC_ID_NONE};
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};

    /// Fresh `av_parser_init(AV_CODEC_ID_IPU)` + video `AVCodecContext`.
    fn ctx() -> (AVCodecParserContext, AVCodecContext) {
        let mut reg = ParserRegistry::new();
        reg.register(IpuParser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_IPU).expect("ipu parser");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_IPU;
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
    type PktInfo = (Vec<u8>, i32, i32, i32);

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
                    out.push((p, s.key_frame, s.pict_type, s.duration));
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
                out.push((p, s.key_frame, s.pict_type, s.duration));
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

    /// One IPU frame: `[flags][payload][00 00 01 B0]`.
    fn frame(flags: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::with_capacity(1 + payload.len() + 4);
        v.push(flags);
        v.extend_from_slice(payload);
        v.extend_from_slice(&[0, 0, 1, 0xB0]);
        v
    }

    const SC: [u8; 4] = [0, 0, 1, 0xB0];

    #[test]
    fn descriptor_matches_c() {
        let d = IpuParser::descriptor();
        assert_eq!(d.name, "ipu");
        assert!(d.handles(AV_CODEC_ID_IPU));
        assert_eq!(d.codec_ids[0], AV_CODEC_ID_IPU);
        // PARSER_CODEC_LIST pads the seven codec_ids with AV_CODEC_ID_NONE.
        assert_eq!(d.codec_ids[1], AV_CODEC_ID_NONE);
        assert_eq!(d.codec_ids[6], AV_CODEC_ID_NONE);
        // av_parser_init special-cases AV_CODEC_ID_NONE (C returns NULL).
        let mut reg = ParserRegistry::new();
        reg.register(d);
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        let mut p = IpuParser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_IPU);
        p.close();
    }

    #[test]
    fn scan_no_start_code() {
        let mut p = IpuParser::new();
        assert_eq!(p.scan(b"garbage"), END_NOT_FOUND);
        // state holds the last four bytes: "bage"
        assert_eq!(p.pc.state, 0x6261_6765);
    }

    #[test]
    fn scan_start_code_at_end() {
        let mut p = IpuParser::new();
        // 00 00 01 B0 at the very start -> next = 4.
        assert_eq!(p.scan(&SC), 4);
        assert_eq!(p.pc.state, 0x1b0);
    }

    #[test]
    fn scan_exact_32bit_match() {
        // The match is an exact u32 equality: the last four bytes must be
        // exactly 00 00 01 B0.
        let mut p = IpuParser::new();
        // 3 bytes 00 00 01 -> state 0x00000001, no match (needs the B0).
        assert_eq!(p.scan(&[0, 0, 1]), END_NOT_FOUND);
        let mut p = IpuParser::new();
        // Wrong last byte.
        assert_eq!(p.scan(&[0, 0, 1, 0xB1]), END_NOT_FOUND);
        let mut p = IpuParser::new();
        // Wrong third byte.
        assert_eq!(p.scan(&[0, 0, 2, 0xB0]), END_NOT_FOUND);
        // A non-zero byte 5+ positions back is shifted out of the u32 state
        // and does NOT prevent the match: the last four bytes are 00 00 01 B0.
        let mut p = IpuParser::new();
        let buf = [0xAA, 0, 0, 1, 0xB0];
        assert_eq!(p.scan(&buf), 5);
        assert_eq!(p.pc.state, 0x1b0);
        // 00 00 00 00 01 B0 matches (last four bytes 00 00 01 B0).
        let mut p = IpuParser::new();
        let buf = [0, 0, 0, 0, 1, 0xB0];
        assert_eq!(p.scan(&buf), 6);
        assert_eq!(p.pc.state, 0x1b0);
    }

    #[test]
    fn scan_state_carries_across_calls() {
        let mut p = IpuParser::new();
        // First call ends with 00 00 01; the B0 arrives in the second call.
        assert_eq!(p.scan(&[0, 0, 1]), END_NOT_FOUND);
        assert_eq!(p.pc.state, 0x0000_0001);
        assert_eq!(p.scan(&[0xB0]), 1);
        assert_eq!(p.pc.state, 0x1b0);
    }

    #[test]
    fn scan_multiple_start_codes() {
        let mut p = IpuParser::new();
        let buf = [0, 0, 1, 0xB0, 0xAA, 0, 0, 1, 0xB0];
        // First match at i = 3 -> next = 4.
        assert_eq!(p.scan(&buf), 4);
        assert_eq!(p.pc.state, 0x1b0);
    }

    #[test]
    fn parse_single_frame() {
        let (mut s, mut avctx) = ctx();
        let f = frame(0x80, &[1, 2, 3]);
        let (index, pkt) = parse2(&mut s, &mut avctx, &f, 0);
        assert_eq!(index, f.len() as i32);
        assert_eq!(pkt, Some(f.clone()));
        // pict_type = NONE, duration = 1, key_frame untouched (-1).
        assert_eq!(s.pict_type, picture_type::NONE);
        assert_eq!(s.duration, 1);
        assert_eq!(s.key_frame, -1);
    }

    #[test]
    fn parse_two_frames_one_buffer() {
        let (mut s, mut avctx) = ctx();
        let f0 = frame(0x80, &[1, 2, 3]);
        let f1 = frame(0x81, &[4, 5, 6]);
        let mut both = f0.clone();
        both.extend_from_slice(&f1);
        // First call emits f0, consumes f0.len().
        let (index, pkt) = parse2(&mut s, &mut avctx, &both, 0);
        assert_eq!(index, f0.len() as i32);
        assert_eq!(pkt, Some(f0.clone()));
        // Second call emits f1.
        let (index, pkt) = parse2(&mut s, &mut avctx, &both[f0.len()..], f0.len() as i64);
        assert_eq!(index, f1.len() as i32);
        assert_eq!(pkt, Some(f1));
    }

    #[test]
    fn parse_empty_and_garbage() {
        let (mut s, mut avctx) = ctx();
        // Empty input: no scan, ff_combine_frame flushes nothing -> no packet.
        let (index, pkt) = parse2(&mut s, &mut avctx, &[], 0);
        assert_eq!(index, 0);
        assert!(pkt.is_none());
        // pict_type/duration are still written on the empty call.
        assert_eq!(s.pict_type, picture_type::NONE);
        assert_eq!(s.duration, 1);

        // Garbage with no start code: buffered, then flushed at EOF as one
        // packet equal to the whole input.
        let garbage = b"no start codes here";
        let (index, pkt) = parse2(&mut s, &mut avctx, garbage, 0);
        assert_eq!(index, garbage.len() as i32);
        assert!(pkt.is_none()); // buffered
        let (index, pkt) = parse2(&mut s, &mut avctx, &[], garbage.len() as i64);
        assert_eq!(index, 0);
        assert_eq!(pkt, Some(garbage.to_vec()));
    }

    #[test]
    fn parse_partial_start_code_flushed() {
        // A trailing partial start code (00 00 01 without B0) is kept in the
        // buffer and flushed at EOF together with the preceding payload.
        let (mut s, mut avctx) = ctx();
        let data = [0x80, 1, 2, 3, 0, 0, 1];
        let (index, pkt) = parse2(&mut s, &mut avctx, &data, 0);
        assert_eq!(index, data.len() as i32);
        assert!(pkt.is_none());
        let (index, pkt) = parse2(&mut s, &mut avctx, &[], data.len() as i64);
        assert_eq!(index, 0);
        assert_eq!(pkt, Some(data.to_vec()));
    }

    #[test]
    fn parse_consecutive_start_codes() {
        // SC SC SC -> three empty frames, each exactly the 4-byte start code.
        let mut data = Vec::new();
        data.extend_from_slice(&SC);
        data.extend_from_slice(&SC);
        data.extend_from_slice(&SC);
        let got = parse_all(&data, 1);
        assert_eq!(got.len(), 3);
        for (p, _, pt, dur) in &got {
            assert_eq!(p, &SC[..]);
            assert_eq!(*pt, picture_type::NONE);
            assert_eq!(*dur, 1);
        }
    }

    #[test]
    fn parse_embedded_start_code_splits_early() {
        // An 00 00 01 B0 inside the payload is a frame boundary.
        let data = [0x80, 0, 0, 1, 0xB0, 9, 9, 0, 0, 1, 0xB0];
        let got = parse_all(&data, 1);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, vec![0x80, 0, 0, 1, 0xB0]);
        assert_eq!(got[1].0, vec![9, 9, 0, 0, 1, 0xB0]);
    }

    #[test]
    fn parse_chunked_equivalence() {
        let mut data = frame(0x80, &[1, 2, 3, 4, 5]);
        data.extend_from_slice(&frame(0x81, &[6, 7, 8]));
        data.extend_from_slice(&frame(0x82, &[9]));
        let whole = parse_all(&data, data.len());
        assert_eq!(whole.len(), 3);
        for chunk in 1..=32usize {
            let got = parse_all(&data, chunk);
            assert_eq!(
                got.iter().map(|x| &x.0).collect::<Vec<_>>(),
                whole.iter().map(|x| &x.0).collect::<Vec<_>>(),
                "chunk {chunk}"
            );
            assert_eq!(
                got.iter().map(|x| x.3).collect::<Vec<_>>(),
                whole.iter().map(|x| x.3).collect::<Vec<_>>(),
                "chunk {chunk} duration"
            );
        }
        // Every packet carries pict_type NONE / duration 1.
        for (_, _, pt, dur) in &whole {
            assert_eq!(*pt, picture_type::NONE);
            assert_eq!(*dur, 1);
        }
    }

    #[test]
    fn parse_overread_reassembles() {
        // Split the stream so the second frame's start code straddles the
        // chunk boundary: the first packet must end before it and the second
        // must start with it (ff_combine_frame overread path).
        let f0 = frame(0x80, &[1, 2, 3, 4]);
        let f1 = frame(0x81, &[5, 6, 7, 8]);
        let mut data = f0.clone();
        data.extend_from_slice(&f1);
        // Split 2 bytes before the end of f0's start code.
        let split = data.len() - 6;
        let chunks = [&data[..split], &data[split..]];
        let got = parse_chunks(&chunks);
        assert_eq!(got.len(), 2, "packets: {got:?}");
        assert_eq!(got[0].0, f0);
        assert_eq!(got[1].0, f1);
    }

    #[test]
    fn parse_complete_frames_flag() {
        let mut reg = ParserRegistry::new();
        reg.register(IpuParser::descriptor());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_IPU).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_IPU;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let data = [0x80, 1, 2, 3, 0, 0, 1, 0xB0, 9, 9];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(pkt.unwrap().data(), &data[..]);
        assert_eq!(s.pict_type, picture_type::NONE);
        assert_eq!(s.duration, 1);
        // No buffering: a second identical call emits the same packet.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 10).unwrap();
        assert_eq!(index, data.len() as i32);
        assert_eq!(pkt.unwrap().data(), &data[..]);
    }

    #[test]
    fn complete_frames_freezes_state() {
        // Drive IpuParser::parse directly so pc.state is observable. With
        // COMPLETE_FRAMES the scan is skipped and pc.state is NOT updated.
        let mut p = IpuParser::new();
        let mut s = AVCodecParserContext::new(IpuParser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_IPU;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;

        // Without the flag: scan [0,0,1] -> pc.state = 0x000001, buffered.
        // When ff_combine_frame buffers, ipu_parse returns buf_size (3), not
        // next (END_NOT_FOUND) — C `return buf_size;`.
        let (next, pkt) = p.parse(&mut s, &mut avctx, &[0, 0, 1]).unwrap();
        assert_eq!(next, 3);
        assert!(pkt.is_none());
        assert_eq!(p.pc.state, 0x0000_0001);
        assert_eq!(p.pc.index, 3);

        // Enable COMPLETE_FRAMES and feed the B0: the flag path must not
        // scan, so pc.state stays frozen and the whole current input is
        // emitted as-is (the buffered prefix is NOT prepended).
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let (next, pkt) = p.parse(&mut s, &mut avctx, &[0xB0, 9, 9]).unwrap();
        assert_eq!(next, 3);
        assert_eq!(pkt.unwrap().data(), &[0xB0, 9, 9][..]);
        assert_eq!(p.pc.state, 0x0000_0001, "state frozen by COMPLETE_FRAMES");
        assert_eq!(p.pc.index, 3, "buffer untouched by COMPLETE_FRAMES");
    }

    #[test]
    fn parse_truncated_never_panics() {
        let mut data = frame(0x80, &[1, 2, 3, 4, 5]);
        data.extend_from_slice(&frame(0x81, &[6, 7]));
        for len in 0..=data.len() {
            let _ = parse_all(&data[..len], 1);
            let _ = parse_all(&data[..len], 3);
        }
    }

    #[test]
    fn parse_wrong_codec_id_rejected() {
        let mut reg = ParserRegistry::new();
        reg.register(IpuParser::descriptor());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_IPU).unwrap();
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_H264;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        // av_parser_parse2 asserts the codec id is one of the parser's.
        assert!(av_parser_parse2(&mut s, &mut avctx, &[0x80], 0, 0, 0).is_err());
    }

    #[test]
    fn close_resets_state() {
        let mut p = IpuParser::new();
        p.scan(&[0, 0, 1]);
        assert_eq!(p.pc.state, 0x0000_0001);
        p.close();
        assert_eq!(p.pc.state, 0);
        assert_eq!(p.pc.index, 0);
    }
}
