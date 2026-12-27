//! RV30/40 parser — literal port of `libavcodec/rv34_parser.c`
//! (FFmpeg release/9.1).
//!
//! The parser is a stateless-ish pass-through: it never splits or buffers, it
//! always returns the whole input as one packet (`*poutbuf = buf;
//! *poutbuf_size = buf_size; return buf_size;`) and only derives
//! `AVCodecParserContext.pict_type` and (when the demuxer did not provide a
//! PTS) `AVCodecParserContext.pts` from the RV30/RV40 picture header.
//!
//! # Bitstream layout
//!
//! An RV30/RV40 access unit starts with a one-byte `slice_count - 1`, then a
//! 4-byte word, then `8 * slice_count` bytes of slice-offset table, then the
//! slice data. The parser reads the first 4 bytes of the slice data:
//!
//! ```text
//! hdr = AV_RB32(buf + 9 + buf[0] * 8)
//! ```
//!
//! i.e. the big-endian word at byte offset `9 + (slice_count - 1) * 8`, which
//! is exactly the start of the first slice. Those 4 bytes are the beginning of
//! the slice header (`rv30_parse_slice_header` / `rv40_parse_slice_header`),
//! whose first bits are:
//!
//! * RV30: `u(3) == 0`, `u(2) type`, `u(1) == 0`, `u(5) quant`, `u(1)`,
//!   `u(13) pts`, ...
//! * RV40: `u(1) == 0`, `u(2) type`, `u(5) quant`, `u(2) == 0`, `u(2) vlc_set`,
//!   `u(1)`, `u(13) pts`, ...
//!
//! The parser extracts the type/pts fields with the same bit positions:
//!
//! * RV30: `type = (hdr >> 27) & 3`, `pts = (hdr >> 7) & 0x1FFF`
//! * RV40: `type = (hdr >> 29) & 3`, `pts = (hdr >> 6) & 0x1FFF`
//!
//! `type` is the raw 2-bit field: 0/1 -> I, 2 -> P, 3 -> B (the decoder maps
//! 1 -> 0 in `si.type`; the parser keeps the raw value and uses
//! `rv_to_av_frame_type = { I, I, P, B }`).
//!
//! # PTS reconstruction
//!
//! The parser implements the classic B-frame PTS fix-up:
//!
//! * On a non-B frame (`type != 3`) with a valid `s->pts`
//!   (`s->pts != AV_NOPTS_VALUE`), it records `pc->key_dts = s->pts` and
//!   `pc->key_pts = pts` and leaves `s->pts` untouched (the demuxer's
//!   timestamp wins).
//! * Otherwise (a B frame, or no demuxer timestamp) it recomputes
//!   `s->pts` from the last key frame:
//!   * non-B: `s->pts = key_dts + ((pts - key_pts) & 0x1FFF)`
//!   * B:     `s->pts = key_dts - ((key_pts - pts) & 0x1FFF)`
//!
//! The 13-bit header PTS is a display-order counter; the masked difference
//! handles wrap-around. `key_dts` is the *decode* timestamp of the last
//! non-B frame, so B-frame PTS are reconstructed around it.
//!
//! # Traps (bit-exactness notes)
//!
//! * `*buf` is read unconditionally, even when `buf_size == 0`. At EOF C's
//!   `av_parser_parse2` substitutes a zero-filled `dummy_buf`, so the read
//!   byte is 0 and the length test `buf_size < 13 + *buf * 8` is true; the
//!   Rust port models the empty slice as that dummy byte (`unwrap_or(0)`).
//! * `13 + *buf * 8` is `int` arithmetic; `*buf` is a `uint8_t`, so the
//!   maximum is `13 + 255 * 8 = 2053` and cannot overflow. The early return
//! *guarantees* the 4-byte `AV_RB32` read at `9 + *buf * 8` is in bounds.
//! * The early-return path does **not** write `s->pict_type` (nor `s->pts`);
//!   a short packet leaves both fields untouched. Only `*poutbuf` /
//!   `*poutbuf_size` and the return value are set.
//! * `hdr` is a signed `int` in C. `hdr >> 27` / `hdr >> 29` / `hdr >> 7` /
//!   `hdr >> 6` are arithmetic shifts, but the `& 3` / `& 0x1FFF` masks make
//!   the result identical to a logical shift of the `u32`; the port uses
//!   `u32` shifts.
//! * The `else` branch of the codec-id test is taken for **any**
//!   `avctx->codec_id != AV_CODEC_ID_RV30`, not just `AV_CODEC_ID_RV40`.
//!   The descriptor only registers RV30/RV40, but a direct call with another
//!   id uses the RV40 bit layout.
//! * `pc->key_dts` is `int64_t` and `pc->key_pts` is `int`; the difference
//!   `(pts - pc->key_pts)` is `int` arithmetic (both operands are 13-bit, so
//!   it cannot overflow) and is then promoted to `int64_t` for the
//!   add/sub. The port mirrors the widths exactly.
//! * `pc->key_dts + delta` / `pc->key_dts - delta` can overflow `int64_t`
//!   when the demuxer feeds a PTS near `INT64_MAX` / `INT64_MIN` (C signed
//!   overflow is UB, but every real build wraps two's-complement). The port
//!   uses `wrapping_add` / `wrapping_sub` to reproduce the wrap bit-exactly;
//!   the C oracle confirms the wrap.
//! * `s->pict_type` is always written on the parse path (even for B frames)
//!   but `s->key_frame` is never touched (it stays `-1` from
//!   `av_parser_init`).
//! * `rv_to_av_frame_type[type]` is always in bounds: `type` is `(hdr >> n) & 3`.
//! * The C `FFCodecParser` has no `name` field; the local model's
//!   [`AVCodecParser::name`] is an extension set to the conventional `"rv34"`.
//!
//! # Documented limits
//!
//! * No `init` / `close` callback: the private data is zero-initialized by
//!   `av_mallocz` (`key_dts = 0`, `key_pts = 0`). The port uses
//!   [`Rv34ParseContext::default`].
//! * `av_log` / `av_assert` are absent from this file (there are none).
//! * The parser does not decode, does not validate the slice header, and does
//!   not set `key_frame`, `width`, `height` or any other `AVCodecParserContext`
//!   field.

// Casts mirror the C implicit conversions of the original code (buf_size is
// an `int`; a slice longer than INT_MAX cannot be allocated here).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_NONE, AV_CODEC_ID_RV30, AV_CODEC_ID_RV40,
};
use rustmpeg_codec_core::parser::{AVCodecParser, AVCodecParserContext, ParserImpl};
use rustmpeg_util::{AVPacket, AV_NOPTS_VALUE};

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_P: i32 = 2;
/// `AV_PICTURE_TYPE_B` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_B: i32 = 3;

/// `rv_to_av_frame_type[4]` (`libavcodec/rv34_parser.c`):
/// `{ AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, AV_PICTURE_TYPE_B }`.
pub const RV_TO_AV_FRAME_TYPE: [i32; 4] = [
    AV_PICTURE_TYPE_I,
    AV_PICTURE_TYPE_I,
    AV_PICTURE_TYPE_P,
    AV_PICTURE_TYPE_B,
];

/// The codec IDs handled by `ff_rv34_parser`, in `PARSER_CODEC_LIST` order.
pub const RV34_PARSER_CODEC_IDS: [i32; 2] = [AV_CODEC_ID_RV30, AV_CODEC_ID_RV40];

/// Parser name (the local model's `AVCodecParser.name`; C has no name field).
pub const RV34_PARSER_NAME: &str = "rv34";

/// `RV34ParseContext` (`libavcodec/rv34_parser.c`): the parser private data
/// (`priv_data_size = sizeof(RV34ParseContext)`, zero-initialized by
/// `av_mallocz`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rv34ParseContext {
    /// `int64_t key_dts` — decode timestamp of the last non-B frame.
    pub key_dts: i64,
    /// `int key_pts` — 13-bit header PTS of the last non-B frame.
    pub key_pts: i32,
}

impl Rv34ParseContext {
    /// `av_mallocz(sizeof(RV34ParseContext))`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Literal port of the C `rv34_parse()` body.
///
/// The C signature is
/// `int rv34_parse(AVCodecParserContext *s, AVCodecContext *avctx,
/// const uint8_t **poutbuf, int *poutbuf_size, const uint8_t *buf,
/// int buf_size)`. The local model splits it:
///
/// * `pc` is `s->priv_data` (the caller owns the [`Rv34ParseContext`]);
/// * `codec_id` is `avctx->codec_id`;
/// * `s_pts` is `s->pts` (read-modify-write);
/// * `pict_type` is `s->pict_type` (write-only);
/// * `buf` / its length are `buf` / `buf_size`;
/// * the return value is the C `buf_size`;
/// * `*poutbuf = buf; *poutbuf_size = buf_size;` is the caller's job (always
///   the whole input).
///
/// An empty slice models C's EOF `dummy_buf`: `buf[0]` reads as 0, the length
/// test `0 < 13` is true, and the return value is 0.
pub fn rv34_parse(
    pc: &mut Rv34ParseContext,
    codec_id: i32,
    s_pts: &mut i64,
    pict_type: &mut i32,
    buf: &[u8],
) -> i32 {
    let buf_size = buf.len() as i32;

    // C reads *buf unconditionally; for the EOF dummy buffer it is 0.
    let b0 = buf.first().copied().unwrap_or(0);
    if buf_size < 13 + i32::from(b0) * 8 {
        // *poutbuf = buf; *poutbuf_size = buf_size; return buf_size;
        // (s->pict_type / s->pts are NOT touched on this path.)
        return buf_size;
    }

    // hdr = AV_RB32(buf + 9 + *buf * 8);
    let off = 9 + i32::from(b0) * 8;
    let hdr = u32::from_be_bytes([
        buf[off as usize],
        buf[off as usize + 1],
        buf[off as usize + 2],
        buf[off as usize + 3],
    ]);

    let (type_, pts) = if codec_id == AV_CODEC_ID_RV30 {
        (
            ((hdr >> 27) & 3) as i32,
            ((hdr >> 7) & 0x1FFF) as i32,
        )
    } else {
        (
            ((hdr >> 29) & 3) as i32,
            ((hdr >> 6) & 0x1FFF) as i32,
        )
    };

    if type_ != 3 && *s_pts != AV_NOPTS_VALUE {
        pc.key_dts = *s_pts;
        pc.key_pts = pts;
    } else if type_ != 3 {
        // s->pts = pc->key_dts + ((pts - pc->key_pts) & 0x1FFF);
        *s_pts = pc
            .key_dts
            .wrapping_add(i64::from((pts - pc.key_pts) & 0x1FFF));
    } else {
        // s->pts = pc->key_dts - ((pc->key_pts - pts) & 0x1FFF);
        *s_pts = pc
            .key_dts
            .wrapping_sub(i64::from((pc.key_pts - pts) & 0x1FFF));
    }
    *pict_type = RV_TO_AV_FRAME_TYPE[type_ as usize];

    buf_size
}

/// Create the parser private data (C `priv_data_size = sizeof(RV34ParseContext)`).
fn create_rv34_parser() -> Box<dyn ParserImpl + Send> {
    Box::new(Rv34Parser::new())
}

/// `const FFCodecParser ff_rv34_parser` (`libavcodec/rv34_parser.c`).
///
/// `PARSER_CODEC_LIST(AV_CODEC_ID_RV30, AV_CODEC_ID_RV40)` zero-pads
/// `codec_ids[7]` with `AV_CODEC_ID_NONE`; `.parse = rv34_parse` is the only
/// callback (no init / close).
pub const FF_RV34_PARSER: AVCodecParser = AVCodecParser {
    codec_ids: [
        AV_CODEC_ID_RV30,
        AV_CODEC_ID_RV40,
        AV_CODEC_ID_NONE,
        AV_CODEC_ID_NONE,
        AV_CODEC_ID_NONE,
        AV_CODEC_ID_NONE,
        AV_CODEC_ID_NONE,
    ],
    name: RV34_PARSER_NAME,
    create: create_rv34_parser,
};

/// RV30/40 parser (C `FFCodecParser`, private data [`Rv34ParseContext`]).
#[derive(Debug, Default)]
pub struct Rv34Parser {
    pc: Rv34ParseContext,
}

impl Rv34Parser {
    /// `av_parser_init(AV_CODEC_ID_RV30)` / `av_parser_init(AV_CODEC_ID_RV40)`
    /// state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: Rv34ParseContext::new(),
        }
    }

    /// The `ff_rv34_parser` descriptor.
    #[must_use]
    pub fn descriptor() -> AVCodecParser {
        FF_RV34_PARSER
    }

    /// The parser private data (C `s->priv_data`).
    #[must_use]
    pub fn context(&self) -> &Rv34ParseContext {
        &self.pc
    }
}

impl ParserImpl for Rv34Parser {
    /// `parse()` (`rv34_parser.c`).
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let ret = rv34_parse(
            &mut self.pc,
            avctx.codec_id,
            &mut s.pts,
            &mut s.pict_type,
            buf,
        );
        // C always sets *poutbuf = buf; *poutbuf_size = buf_size; the
        // av_parser_parse2 wrapper drops zero-size packets, so an empty input
        // yields no packet here.
        Ok((ret, Some(AVPacket::new(buf))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RV30
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264};
    use rustmpeg_codec_core::parser::{
        ParserRegistry, av_parser_init, av_parser_parse2,
    };

    /// Independent transcription of the C body (the oracle). Deliberately
    /// written from the C source rather than calling [`rv34_parse`].
    fn c_reference(
        pc: &mut Rv34ParseContext,
        codec_id: i32,
        s_pts: &mut i64,
        pict_type: &mut i32,
        buf: &[u8],
    ) -> i32 {
        let buf_size = buf.len() as i32;
        let b0 = buf.first().copied().unwrap_or(0) as i32;
        if buf_size < 13 + b0 * 8 {
            return buf_size;
        }
        let off = (9 + b0 * 8) as usize;
        let hdr = u32::from_be_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
        ]);
        let (type_, pts) = if codec_id == AV_CODEC_ID_RV30 {
            (((hdr >> 27) & 3) as i32, ((hdr >> 7) & 0x1FFF) as i32)
        } else {
            (((hdr >> 29) & 3) as i32, ((hdr >> 6) & 0x1FFF) as i32)
        };
        if type_ != 3 && *s_pts != AV_NOPTS_VALUE {
            pc.key_dts = *s_pts;
            pc.key_pts = pts;
        } else if type_ != 3 {
            *s_pts = pc.key_dts.wrapping_add(i64::from((pts - pc.key_pts) & 0x1FFF));
        } else {
            *s_pts = pc.key_dts.wrapping_sub(i64::from((pc.key_pts - pts) & 0x1FFF));
        }
        *pict_type = [1, 1, 2, 3][type_ as usize];
        buf_size
    }

    /// Build a packet with `buf[0] = b0` and the given RV30/RV40 type/pts in
    /// the first slice header word.
    fn packet(codec_id: i32, type_: i32, pts: i32, b0: u8) -> Vec<u8> {
        let hdr = if codec_id == AV_CODEC_ID_RV30 {
            ((type_ as u32 & 3) << 27) | ((pts as u32 & 0x1FFF) << 7)
        } else {
            ((type_ as u32 & 3) << 29) | ((pts as u32 & 0x1FFF) << 6)
        };
        let off = 9 + b0 as usize * 8;
        let mut buf = vec![0u8; off + 4];
        buf[0] = b0;
        buf[off..off + 4].copy_from_slice(&hdr.to_be_bytes());
        buf
    }

    /// Exhaustive first-byte sweep: for every `buf[0]`, both codecs, all four
    /// types and a spread of header PTS values, the port must equal the C
    /// transcription (return value, `s->pts`, `s->pict_type`, private data).
    #[test]
    fn exhaustive_first_byte_and_types() {
        for &codec in &[AV_CODEC_ID_RV30, AV_CODEC_ID_RV40] {
            for b0 in 0u16..=0xff {
                for type_ in 0i32..4 {
                    for pts in [0i32, 1, 0x1FFF, 0x1234 & 0x1FFF] {
                        let buf = packet(codec, type_, pts, b0 as u8);
                        let mut pc = Rv34ParseContext::new();
                        let mut s_pts = AV_NOPTS_VALUE;
                        let mut pt = -12345i32;
                        let ret = rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &buf);

                        let mut rpc = Rv34ParseContext::new();
                        let mut r_pts = AV_NOPTS_VALUE;
                        let mut r_pt = -12345i32;
                        let want = c_reference(&mut rpc, codec, &mut r_pts, &mut r_pt, &buf);

                        assert_eq!(ret, want, "codec {codec} b0 {b0} type {type_} pts {pts}: ret");
                        assert_eq!(s_pts, r_pts, "codec {codec} b0 {b0} type {type_} pts {pts}: pts");
                        assert_eq!(pt, r_pt, "codec {codec} b0 {b0} type {type_} pts {pts}: pict_type");
                        assert_eq!(pc, rpc, "codec {codec} b0 {b0} type {type_} pts {pts}: pc");
                    }
                }
            }
        }
    }

    /// Short packets take the early return: no `pict_type` / `pts` write, and
    /// the return value is the input length. Empty slice == C dummy buffer.
    #[test]
    fn short_packets_early_return() {
        for &codec in &[AV_CODEC_ID_RV30, AV_CODEC_ID_RV40] {
            for n in 0..13usize {
                let buf = vec![0u8; n];
                let mut pc = Rv34ParseContext::new();
                let mut s_pts = 42i64;
                let mut pt = -12345i32;
                assert_eq!(
                    rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &buf),
                    n as i32
                );
                assert_eq!(s_pts, 42, "short packet must not touch pts");
                assert_eq!(pt, -12345, "short packet must not touch pict_type");
                assert_eq!(pc, Rv34ParseContext::new());
            }
        }
    }

    /// Length boundaries for `buf[0]` = 1, 2 and 255: exactly `13 + b0*8`
    /// parses, one byte less returns early.
    #[test]
    fn length_boundaries() {
        for &codec in &[AV_CODEC_ID_RV30, AV_CODEC_ID_RV40] {
            for &(b0, need) in &[(1u8, 21usize), (2, 29), (255, 2053)] {
                for n in [need - 1, need, need + 1] {
                    let mut buf = vec![0u8; n];
                    buf[0] = b0;
                    let mut pc = Rv34ParseContext::new();
                    let mut s_pts = AV_NOPTS_VALUE;
                    let mut pt = -12345i32;
                    let ret = rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &buf);
                    assert_eq!(ret, n as i32);
                    if n < need {
                        assert_eq!(pt, -12345, "b0 {b0} n {n}: early return");
                    } else {
                        assert_eq!(pt, AV_PICTURE_TYPE_I, "b0 {b0} n {n}: hdr 0 -> I");
                        assert_eq!(s_pts, 0, "b0 {b0} n {n}: hdr 0 -> pts 0");
                    }
                }
            }
        }
    }

    /// PTS reconstruction: non-B frames record key_dts/key_pts; B frames
    /// recompute around them; the 13-bit difference wraps.
    #[test]
    fn pts_reconstruction() {
        for &codec in &[AV_CODEC_ID_RV30, AV_CODEC_ID_RV40] {
            let mut pc = Rv34ParseContext::new();
            let mut s_pts = AV_NOPTS_VALUE;
            let mut pt = -12345i32;

            // First frame: I, no demuxer PTS -> s->pts = 0 + (0 - 0) = 0.
            let b = packet(codec, 0, 0, 0);
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, 0);
            assert_eq!(pt, AV_PICTURE_TYPE_I);
            assert_eq!(pc, Rv34ParseContext { key_dts: 0, key_pts: 0 });

            // P frame with a demuxer PTS: records key_dts/key_pts, keeps pts.
            let b = packet(codec, 2, 5, 0);
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            s_pts = 10;
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, 10);
            assert_eq!(pt, AV_PICTURE_TYPE_P);
            assert_eq!(pc, Rv34ParseContext { key_dts: 10, key_pts: 5 });

            // B frame: s->pts = 10 - ((5 - 7) & 0x1FFF) = 10 - 8190.
            let b = packet(codec, 3, 7, 0);
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, 10 - 8190);
            assert_eq!(pt, AV_PICTURE_TYPE_B);

            // B frame with a header PTS above key_pts: (5 - 9) & 0x1FFF = 8188.
            let b = packet(codec, 3, 9, 0);
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, 10 - 8188);

            // Non-B frame with no demuxer PTS: s->pts = key_dts + delta.
            let b = packet(codec, 0, 3, 0);
            s_pts = AV_NOPTS_VALUE;
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, 10 + ((3 - 5) & 0x1FFF));
        }
    }

    /// Extreme PTS values: the C `int64_t` add/sub wraps two's-complement.
    #[test]
    fn extreme_pts_wraps() {
        for &codec in &[AV_CODEC_ID_RV30, AV_CODEC_ID_RV40] {
            let mut pc = Rv34ParseContext::new();
            let mut s_pts = AV_NOPTS_VALUE;
            let mut pt = -12345i32;

            let b = packet(codec, 0, 0, 0);
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, 0);

            // key_dts = i64::MAX.
            let b = packet(codec, 2, 1, 0);
            s_pts = i64::MAX;
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(pc.key_dts, i64::MAX);

            // i64::MAX + 2 wraps to i64::MIN + 1.
            let b = packet(codec, 0, 3, 0);
            s_pts = AV_NOPTS_VALUE;
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, i64::MIN + 1);

            // key_dts = i64::MIN + 1; B frame subtracts 8191 -> wraps.
            let b = packet(codec, 2, 4, 0);
            s_pts = i64::MIN + 1;
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            let b = packet(codec, 3, 5, 0);
            s_pts = AV_NOPTS_VALUE;
            rv34_parse(&mut pc, codec, &mut s_pts, &mut pt, &b);
            assert_eq!(s_pts, (i64::MIN + 1).wrapping_sub(8191));
        }
    }

    /// The `else` branch of the codec-id test is taken for any id != RV30
    /// (the descriptor only registers RV30/RV40, but a direct call is free to
    /// pass anything).
    #[test]
    fn non_rv30_uses_rv40_layout() {
        let buf = packet(AV_CODEC_ID_RV40, 2, 0x1FFF, 0);
        let mut pc = Rv34ParseContext::new();
        let mut s_pts = AV_NOPTS_VALUE;
        let mut pt = -12345i32;
        rv34_parse(&mut pc, AV_CODEC_ID_H264, &mut s_pts, &mut pt, &buf);
        assert_eq!(pt, AV_PICTURE_TYPE_P);
        assert_eq!(s_pts, 0x1FFF);
    }

    /// Descriptor: codec-id list zero-padded to 7, name, and `handles()`.
    #[test]
    fn descriptor_codec_list() {
        assert_eq!(
            FF_RV34_PARSER.codec_ids,
            [
                AV_CODEC_ID_RV30,
                AV_CODEC_ID_RV40,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
            ]
        );
        assert_eq!(FF_RV34_PARSER.name, RV34_PARSER_NAME);
        assert_eq!(RV34_PARSER_NAME, "rv34");
        assert_eq!(RV34_PARSER_CODEC_IDS, [AV_CODEC_ID_RV30, AV_CODEC_ID_RV40]);
        assert_eq!(RV_TO_AV_FRAME_TYPE, [1, 1, 2, 3]);
        for &id in &RV34_PARSER_CODEC_IDS {
            assert!(FF_RV34_PARSER.handles(id), "handles {id}");
        }
        assert!(FF_RV34_PARSER.handles(AV_CODEC_ID_NONE));
        assert!(!FF_RV34_PARSER.handles(AV_CODEC_ID_H264));
    }

    /// `av_parser_init()` refuses AV_CODEC_ID_NONE but accepts both codecs.
    #[test]
    fn framework_init() {
        let mut reg = ParserRegistry::new();
        reg.register(FF_RV34_PARSER);
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        for &id in &RV34_PARSER_CODEC_IDS {
            let s = av_parser_init(&reg, id).expect("parser init");
            assert_eq!(s.pict_type, AV_PICTURE_TYPE_I);
            assert_eq!(s.key_frame, -1);
            assert_eq!(s.pts, 0);
            assert!(s.priv_data.is_some());
        }
    }

    /// Drive the real `av_parser_parse2` framework: bytes pass through
    /// unchanged, `consumed == input`, `pict_type` / `pts` follow the C body.
    #[test]
    fn framework_passthrough_and_state() {
        let mut reg = ParserRegistry::new();
        reg.register(FF_RV34_PARSER);

        for &codec in &RV34_PARSER_CODEC_IDS {
            let mut s = av_parser_init(&reg, codec).expect("init");
            let mut avctx = avcodec_alloc_context3(None);
            avctx.codec_type = AVMEDIA_TYPE_VIDEO;
            avctx.codec_id = codec;

            // A P frame with a demuxer PTS: the first call fetches the
            // timestamp from the freshly-added descriptor, so the parser
            // records key_dts/key_pts and keeps the demuxer PTS.
            let buf = packet(codec, 2, 7, 0);
            let (consumed, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &buf, 100, 90, 0).expect("parse2");
            assert_eq!(consumed, buf.len() as i32);
            let pkt = pkt.expect("one packet");
            assert_eq!(pkt.data(), &buf[..]);
            assert_eq!(s.pict_type, AV_PICTURE_TYPE_P);
            assert_eq!(s.pts, 100);
            assert_eq!(s.dts, 90);

            // A B frame: PTS reconstructed from the key frame.
            let buf = packet(codec, 3, 9, 0);
            let (consumed, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &buf, 200, 190, buf.len() as i64)
                    .expect("parse2");
            assert_eq!(consumed, buf.len() as i32);
            assert!(pkt.is_some());
            assert_eq!(s.pict_type, AV_PICTURE_TYPE_B);
            // key_dts = 100, key_pts = 7 -> 100 - ((7 - 9) & 0x1FFF).
            assert_eq!(s.pts, 100 - 8190);
            assert_eq!(s.dts, 190);

            // Empty EOF flush: no packet, timestamps reset to AV_NOPTS_VALUE.
            let (consumed, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).expect("flush");
            assert_eq!(consumed, 0);
            assert!(pkt.is_none());
            assert_eq!(s.pts, AV_NOPTS_VALUE);
        }
    }
}
