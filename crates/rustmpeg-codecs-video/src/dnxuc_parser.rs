//! DNxUncompressed / SMPTE RDD 50 parser — literal port of
//! `libavcodec/dnxuc_parser.c` (FFmpeg release/9.1) plus the shared
//! `ParseContext` / `ff_combine_frame` machinery of `libavcodec/parser.c`.
//!
//! # What is ported
//!
//! * [`dnxuc_parse`] (`dnxuc_parse`): the `PARSER_FLAG_COMPLETE_FRAMES`
//!   shortcut, the 64-bit `pack` sync-word scanner, the `remaining` frame
//!   counter and the [`ff_combine_frame`] buffering.
//! * [`DNxUcParseContext`] (`DNxUcParseContext`): the C private data
//!   (`ParseContext pc; uint32_t remaining;`).
//! * [`DnxucParser`]: the [`ParserImpl`] implementation plus the
//!   [`AVCodecParser`] descriptor `ff_dnxuc_parser`
//!   (`PARSER_CODEC_LIST(AV_CODEC_ID_DNXUC)`,
//!   `priv_data_size = sizeof(DNxUcParseContext)`, `close = ff_parse_close`).
//!
//! # Frame layout (SMPTE RDD 50)
//!
//! Every frame starts with an 8-byte header: a 4-byte **little-endian** total
//! frame size (including the 8-byte header) followed by the ASCII magic
//! `pack` (`0x70 0x61 0x63 0x6B`). The parser keeps the last 8 input bytes in
//! `pc.state64` (MSB order), so a `pack` header split across calls is still
//! found: the low 32 bits of `state64` hold the last four bytes and the high
//! 32 bits the four bytes before them.
//!
//! # Upstream quirks preserved bit-for-bit
//!
//! * **`size` is the *total* frame size, header included.** When the `pack`
//!   magic is found at buffer index `i`, `next = i - 7` is the offset of the
//!   frame start and `remaining = size + FFMIN(next, 0)`. With the frame at
//!   the buffer start (`next >= 0`) the whole `size` is consumed on the
//!   following calls; when the frame began in an earlier buffer (`next < 0`)
//!   the already-consumed `7 - i` bytes are subtracted.
//! * **`size < 8` is ignored.** A `pack` magic whose preceding little-endian
//!   size is below 8 is not a frame boundary; the scan continues.
//! * **The scanner starts at `i = 0`, not at a fixed offset.** The guard is
//!   `pc.index + i >= 7`, i.e. the 8-byte header may straddle the boundary
//!   between the buffered bytes (`pc.index`) and the current buffer.
//! * **`pict_type` is forced to `AV_PICTURE_TYPE_NONE` (0) on every call**,
//!   before any frame is emitted. The parser never sets `key_frame`, so
//!   libavformat's key-flag formula (`key_frame == 1 || (key_frame == -1 &&
//!   pict_type == I)`) is false for every packet unless the demuxer marks the
//!   input packet key.
//! * **`remaining` is `uint32_t`.** The comparisons/subtractions are unsigned
//!   C arithmetic; the port uses `wrapping_*` to match.
//! * **The C `avctx` parameter is unused** (the parser reads no bitstream
//!   metadata); the port names it `_avctx`.
//!
//! # Documented limits
//!
//! * The C `av_log` / `ff_dlog` diagnostics are not reproduced (no logging
//!   surface in this crate); all observable parser state is identical.
//! * `ff_combine_frame`'s `AVERROR(ENOMEM)` path (which C reports by returning
//!   `buf_size`, possibly 0 after the realloc failure) is not representable:
//!   the Rust port aborts on allocation failure. The `AVERROR(EINVAL)` path
//!   (`next > buf_size`) is unreachable from this parser because `next` is
//!   either `END_NOT_FOUND`, a `remaining` value that was just compared
//!   against `buf_size`, or `i - 7 <= buf_size - 7`.
//! * The C `ff_parse_close` frees the `ParseContext` buffer; in the local
//!   model dropping the parser state is the free.
//!
//! [`Parser`]: rustmpeg_codec_core::traits::Parser

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXUC;
use rustmpeg_codec_core::parser::{
    ff_combine_frame, AVCodecParser, AVCodecParserContext, ParseContext, ParserImpl,
    END_NOT_FOUND, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::AVPacket;

// ===========================================================================
// Constants
// ===========================================================================

/// `MKBETAG('p','a','c','k')` — big-endian fourcc, the low 32 bits of
/// `state64` when the last four input bytes are the ASCII `pack` magic.
pub const PACK_TAG: u32 = u32::from_be_bytes(*b"pack");

/// Minimum accepted frame size (`size >= 8` in the C scanner). The 8-byte
/// header is the smallest possible DNxUC frame.
pub const MIN_FRAME_SIZE: u32 = 8;

// ===========================================================================
// DNxUcParseContext (dnxuc_parser.c)
// ===========================================================================

/// `DNxUcParseContext` (`dnxuc_parser.c`): the parser private data.
///
/// `pc` is the C `ParseContext` (the `ff_combine_frame` buffer) and
/// `remaining` the C `uint32_t remaining` frame counter.
#[derive(Debug, Default)]
pub struct DNxUcParseContext {
    /// C `ParseContext pc`.
    pub pc: ParseContext,
    /// C `uint32_t remaining`: bytes of the current frame still to consume.
    pub remaining: u32,
}

impl DNxUcParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

// ===========================================================================
// dnxuc_parse (dnxuc_parser.c)
// ===========================================================================

/// `dnxuc_parse(...)` core: returns `(next, frame)` where `next` is the C
/// return value (bytes consumed / boundary index, possibly
/// [`END_NOT_FOUND`]) and `frame` is the `*poutbuf[..*poutbuf_size]` view
/// (`None` when C sets `*poutbuf = NULL`, i.e. buffering or error).
///
/// `ipc` is `s->priv_data` (the C `DNxUcParseContext`).
///
/// # Upstream note
///
/// The C function sets `*poutbuf_size = 0; *poutbuf = NULL;` on entry and
/// again on the `ff_combine_frame() < 0` path; the Rust port models the
/// output as the returned `Option`, and the framework drops zero-sized
/// packets exactly like C's `if (*poutbuf_size)` guard in `av_parser_parse2`.
pub fn dnxuc_parse(
    s: &mut AVCodecParserContext,
    _avctx: &mut AVCodecContext,
    ipc: &mut DNxUcParseContext,
    buf: &[u8],
) -> (i32, Option<Vec<u8>>) {
    let buf_size = buf.len() as i32;
    let mut next = END_NOT_FOUND;

    // s->pict_type = AV_PICTURE_TYPE_NONE;
    s.pict_type = picture_type::NONE;

    if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
        next = buf_size;
    } else {
        if ipc.remaining == 0 {
            // uint64_t state = ipc->pc.state64;
            let mut state = ipc.pc.state64;
            for (i, &byte) in buf.iter().enumerate() {
                // state = (state << 8) | buf[i];
                state = (state << 8) | u64::from(byte);
                // ipc->pc.index + i >= 7 && (uint32_t)state == MKBETAG('p','a','c','k')
                if ipc.pc.index.wrapping_add(i as i32) >= 7 && (state as u32) == PACK_TAG {
                    // uint32_t size = av_bswap32(state >> 32);
                    let size = ((state >> 32) as u32).swap_bytes();
                    if size >= MIN_FRAME_SIZE {
                        // next = i - 7;
                        next = i as i32 - 7;
                        // ipc->remaining = size + FFMIN(next, 0);
                        ipc.remaining = size.wrapping_add(next.min(0) as u32);
                        break;
                    }
                }
            }
            // ipc->pc.state64 = state;
            ipc.pc.state64 = state;
        } else if ipc.remaining <= buf_size as u32 {
            // next = ipc->remaining; ipc->remaining = 0;
            next = ipc.remaining as i32;
            ipc.remaining = 0;
        } else {
            // ipc->remaining -= buf_size;
            ipc.remaining = ipc.remaining.wrapping_sub(buf_size as u32);
        }
        // if (ff_combine_frame(&ipc->pc, next, &buf, &buf_size) < 0) {
        //     *poutbuf = NULL; *poutbuf_size = 0; return buf_size; }
        match ff_combine_frame(&mut ipc.pc, next, buf) {
            Ok((ret, frame)) if ret >= 0 => return (next, frame),
            _ => return (buf_size, None),
        }
    }

    // *poutbuf = buf; *poutbuf_size = buf_size;
    (next, Some(buf.to_vec()))
}

// ===========================================================================
// DnxucParser / ff_dnxuc_parser
// ===========================================================================

/// DNxUncompressed elementary-stream parser (`ff_dnxuc_parser`). Holds the C
/// `DNxUcParseContext` private data.
#[derive(Debug)]
pub struct DnxucParser {
    ipc: DNxUcParseContext,
}

impl Default for DnxucParser {
    fn default() -> Self {
        Self::new()
    }
}

impl DnxucParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ipc: DNxUcParseContext::new(),
        }
    }

    /// The `ff_dnxuc_parser` descriptor (`PARSER_CODEC_LIST(AV_CODEC_ID_DNXUC)`,
    /// `.priv_data_size = sizeof(DNxUcParseContext)`, `.close = ff_parse_close`).
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        AVCodecParser::new(&[AV_CODEC_ID_DNXUC], "dnxuc", || Box::new(Self::new()))
    }

    /// The underlying private data (C `s->priv_data`), for inspection.
    #[must_use]
    pub fn parse_context(&self) -> &DNxUcParseContext {
        &self.ipc
    }
}

impl ParserImpl for DnxucParser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let (next, frame) = dnxuc_parse(s, avctx, &mut self.ipc, buf);
        // C sets *poutbuf_size = 0 with *poutbuf = NULL when buffered; the
        // framework drops zero-sized packets (av_parser_parse2).
        let pkt = frame.map(|f| AVPacket::new(&f));
        Ok((next, pkt))
    }

    /// `ff_parse_close`: the buffer is owned by the parser state.
    fn close(&mut self) {
        self.ipc = DNxUcParseContext::new();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DNXUC
    }
}

// ===========================================================================
// Unit tests (lib-level; the ffprobe differential lives in
// tests/oracle_video_dnxuc_parser.rs)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD;
    use rustmpeg_codec_core::parser::{av_parser_init, av_parser_parse2, ParserRegistry};

    /// One `pack` frame: 4-byte LE total size + "pack" + payload.
    fn frame(payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + payload.len());
        v.extend_from_slice(&((8 + payload.len()) as u32).to_le_bytes());
        v.extend_from_slice(b"pack");
        v.extend_from_slice(payload);
        v
    }

    fn harness() -> (AVCodecParserContext, AVCodecContext) {
        let mut reg = ParserRegistry::new();
        reg.register(DnxucParser::descriptor());
        let s = av_parser_init(&reg, AV_CODEC_ID_DNXUC).expect("dnxuc parser init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXUC;
        (s, avctx)
    }

    /// One `av_parser_parse2` call; returns (index, packet bytes).
    fn call(s: &mut AVCodecParserContext, avctx: &mut AVCodecContext, data: &[u8]) -> (i32, Option<Vec<u8>>) {
        let (index, pkt) = av_parser_parse2(s, avctx, data, 0, 0, 0).expect("dnxuc parse");
        (index, pkt.map(|p| p.data().to_vec()))
    }

    /// Drive the parser over `data` in `chunk`-byte pieces plus the EOF
    /// flush, retrying a zero-consumption call (the C parser returns 0 with
    /// an empty frame when a frame boundary sits at the buffer start).
    fn run(data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
        let (mut s, mut avctx) = harness();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let n = chunk.max(1).min(data.len() - pos);
            let slice = &data[pos..pos + n];
            let mut retries = 0;
            loop {
                let (consumed, pkt) = call(&mut s, &mut avctx, slice);
                // C's av_parser_parse2 drops zero-sized packets
                // (`if (*poutbuf_size)`), including the empty boundary frame
                // the scanner emits when a frame starts at offset 0.
                if let Some(p) = pkt {
                    if !p.is_empty() {
                        out.push(p);
                    }
                }
                if consumed > 0 {
                    assert!(consumed as usize <= slice.len());
                    pos += consumed as usize;
                    break;
                }
                retries += 1;
                assert!(retries < 8, "dnxuc parser keeps consuming nothing");
            }
        }
        // EOF flush.
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000, "dnxuc flush stalled");
            let (consumed, pkt) = call(&mut s, &mut avctx, &[]);
            let done = pkt.is_none() && consumed == 0;
            if let Some(p) = pkt {
                out.push(p);
            }
            if done {
                break;
            }
        }
        out
    }

    #[test]
    fn descriptor_and_codec_id() {
        let d = DnxucParser::descriptor();
        assert_eq!(d.name, "dnxuc");
        assert!(d.handles(AV_CODEC_ID_DNXUC));
        assert!(!d.handles(AV_CODEC_ID_DNXHD));
        let p = DnxucParser::new();
        assert_eq!(p.codec_id(), AV_CODEC_ID_DNXUC);
        assert_eq!(p.parse_context().pc.index, 0);
        assert_eq!(p.parse_context().pc.state64, 0);
        assert_eq!(p.parse_context().remaining, 0);
    }

    #[test]
    fn constants() {
        assert_eq!(PACK_TAG, 0x7061_636B);
        assert_eq!(PACK_TAG, u32::from_be_bytes(*b"pack"));
        assert_eq!(MIN_FRAME_SIZE, 8);
        assert_eq!(picture_type::NONE, 0);
    }

    #[test]
    fn complete_frames_flag() {
        // With PARSER_FLAG_COMPLETE_FRAMES every input chunk is one frame,
        // verbatim, and pict_type is reset to NONE.
        let mut reg = ParserRegistry::new();
        reg.register(DnxucParser::descriptor());
        let mut s = av_parser_init(&reg, AV_CODEC_ID_DNXUC).unwrap();
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXUC;
        let a = [0x01, 0x02, 0x03];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &a, 0, 0, 0).unwrap();
        assert_eq!(index, 3);
        assert_eq!(pkt.unwrap().data(), &a[..]);
        assert_eq!(s.pict_type, picture_type::NONE);
        let b = [0x04];
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &b, 0, 0, 0).unwrap();
        assert_eq!(index, 1);
        assert_eq!(pkt.unwrap().data(), &b[..]);
    }

    #[test]
    fn single_frame_whole_buffer() {
        // One frame, fed whole: the scanner finds pack at i=7, next=0, and
        // the empty boundary frame is dropped; the retry emits the frame.
        let f = frame(b"hello");
        let out = run(&f, 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], f);
    }

    #[test]
    fn two_frames_whole_buffer() {
        let f1 = frame(b"aaaa");
        let f2 = frame(b"bbbbbb");
        let mut data = f1.clone();
        data.extend_from_slice(&f2);
        let out = run(&data, 0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], f1);
        assert_eq!(out[1], f2);
    }

    #[test]
    fn byte_by_byte() {
        let f1 = frame(b"hello");
        let f2 = frame(b"world!");
        let mut data = f1.clone();
        data.extend_from_slice(&f2);
        let out = run(&data, 1);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], f1);
        assert_eq!(out[1], f2);
    }

    #[test]
    fn odd_chunk_sizes() {
        let f1 = frame(b"hello");
        let f2 = frame(b"world!");
        let f3 = frame(b"x");
        let mut data = f1.clone();
        data.extend_from_slice(&f2);
        data.extend_from_slice(&f3);
        for &chunk in &[2usize, 3, 5, 7, 8, 9, 13, 16, 17, 31, 64] {
            let out = run(&data, chunk);
            assert_eq!(out.len(), 3, "chunk {chunk}");
            assert_eq!(out[0], f1, "chunk {chunk}");
            assert_eq!(out[1], f2, "chunk {chunk}");
            assert_eq!(out[2], f3, "chunk {chunk}");
        }
    }

    #[test]
    fn eof_flush_partial_frame() {
        // A truncated frame (no following pack) is flushed at EOF verbatim.
        let f = frame(b"hello");
        let out = run(&f[..10], 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], &f[..10]);
    }

    #[test]
    fn size_lt_8_ignored() {
        // A pack magic whose LE size is 7 (< 8) is not a boundary: the scan
        // continues and the real frame is found later. The bytes before the
        // real frame are emitted as their own (junk) frame.
        let mut data = Vec::new();
        data.extend_from_slice(&7u32.to_le_bytes());
        data.extend_from_slice(b"pack");
        data.extend_from_slice(b"junk");
        let f = frame(b"real");
        data.extend_from_slice(&f);
        let out = run(&data, 0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], &data[..12]); // false header + "junk"
        assert_eq!(out[1], f);
    }

    #[test]
    fn size_zero_ignored() {
        // Same for size 0: the false header is emitted as a junk frame and
        // the real frame follows.
        let mut data = Vec::new();
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(b"pack");
        let f = frame(b"real");
        data.extend_from_slice(&f);
        let out = run(&data, 0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], &data[..8]); // false header
        assert_eq!(out[1], f);
    }

    #[test]
    fn false_pack_inside_payload() {
        // A payload containing "pack" preceded by a LE size >= 8 is a real
        // boundary for this parser (it does not validate the header): the
        // frame is split there. Verified against the C reference.
        let mut f1 = frame(b"");
        f1.extend_from_slice(&16u32.to_le_bytes());
        f1.extend_from_slice(b"pack");
        f1.extend_from_slice(b"0123456789abcdef");
        let f2 = frame(b"tail");
        let mut data = f1.clone();
        data.extend_from_slice(&f2);
        let out = run(&data, 0);
        let mut e1 = Vec::new();
        e1.extend_from_slice(&16u32.to_le_bytes());
        e1.extend_from_slice(b"pack");
        e1.extend_from_slice(b"01234567");
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], frame(b"")); // 8
        assert_eq!(out[1], e1); // 16
        assert_eq!(out[2], b"89abcdef"); // 8
        assert_eq!(out[3], f2); // 12
    }

    #[test]
    fn state64_msb_order() {
        // state64 holds the last 8 input bytes in MSB order: the 4-byte LE
        // size followed by the ASCII "pack" magic.
        let mut s = AVCodecParserContext::new(DnxucParser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXUC;
        let mut ipc = DNxUcParseContext::new();
        let f = frame(b"hello");
        let _ = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &f[..8]);
        // size 13 = 0x0D -> state64 = 0x0D000000_7061636B
        assert_eq!(ipc.pc.state64, 0x0D00_0000_7061_636B);
        // The boundary was found at i=7 -> next=0, remaining=size.
        assert_eq!(ipc.remaining, 13);
        assert_eq!(ipc.pc.index, 0);
    }

    #[test]
    fn state64_carry_across_calls() {
        // A "pack" magic split across calls is still found: the scanner
        // starts from pc.state64, and the frame start lies in the previous
        // buffer (next < 0), so remaining = size - (7 - i).
        let mut s = AVCodecParserContext::new(DnxucParser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXUC;
        let mut ipc = DNxUcParseContext::new();
        let f = frame(b"hello");
        // First 7 bytes: no boundary yet; ff_combine_frame buffers them and
        // dnxuc_parse returns buf_size (7), not END_NOT_FOUND.
        let (index, pkt) = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &f[..7]);
        assert_eq!(index, 7);
        assert!(pkt.is_none());
        assert_eq!(ipc.pc.index, 7);
        // 8th byte alone: pc.index + i = 7 + 0 >= 7, next = 0 - 7 = -7,
        // remaining = 13 - 7 = 6. ff_combine_frame replays the 7 overread
        // bytes and returns an empty frame (packet_size = 7 - 7 = 0).
        let (index, pkt) = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &f[7..8]);
        assert_eq!(index, -7);
        assert_eq!(pkt, Some(Vec::new()));
        assert_eq!(ipc.remaining, 6);
        assert_eq!(ipc.pc.index, 0);
    }

    #[test]
    fn remaining_counter_visible() {
        // After the first call of a two-frame stream, remaining is the size
        // of the second frame (the first frame is emitted on the retry).
        let mut s = AVCodecParserContext::new(DnxucParser::descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_DNXUC;
        let mut ipc = DNxUcParseContext::new();
        let f1 = frame(b"aaaa");
        let f2 = frame(b"bbbbbb");
        let mut data = f1;
        data.extend_from_slice(&f2);
        let (index, pkt) = dnxuc_parse(&mut s, &mut avctx, &mut ipc, &data);
        // First call: boundary at 0 -> empty frame, index 0. remaining is the
        // size of the frame whose pack was just found (f1 = 12 bytes).
        assert_eq!(index, 0);
        assert_eq!(pkt, Some(Vec::new()));
        assert_eq!(ipc.remaining, 12); // first frame total size
        assert_eq!(ipc.pc.index, 0);
    }

    #[test]
    fn pict_type_reset_every_call() {
        let (mut s, mut avctx) = harness();
        s.pict_type = picture_type::I;
        let f = frame(b"hello");
        let _ = call(&mut s, &mut avctx, &f);
        assert_eq!(s.pict_type, picture_type::NONE);
    }

    #[test]
    fn empty_input_flushes_nothing() {
        let (mut s, mut avctx) = harness();
        let (index, pkt) = call(&mut s, &mut avctx, &[]);
        assert_eq!(index, 0);
        assert!(pkt.is_none());
    }
}
