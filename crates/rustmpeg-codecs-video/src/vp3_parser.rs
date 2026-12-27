//! VP3 / Theora / VP6 parser - literal port of `libavcodec/vp3_parser.c`
//! (FFmpeg release/9.1).
//!
//! The C parser is stateless (`priv_data_size == 0`, no `init` / `close`) and a
//! pure pass-through: it never splits or buffers, it always returns the whole
//! input as one packet (`*poutbuf = buf; *poutbuf_size = buf_size;`) and only
//! derives `AVCodecParserContext.pict_type` from the first byte:
//!
//! * `avctx->codec_id == AV_CODEC_ID_THEORA`:
//!   `pict_type = (buf[0] & 0x40) ? AV_PICTURE_TYPE_P : AV_PICTURE_TYPE_I`
//! * every other handled codec (VP3 / VP6 / VP6F / VP6A):
//!   `pict_type = (buf[0] & 0x80) ? AV_PICTURE_TYPE_P : AV_PICTURE_TYPE_I`
//!
//! The parser is registered for THEORA, VP3, VP6, VP6F and VP6A
//! (`PARSER_CODEC_LIST`). The return value is always `buf_size` (the number of
//! input bytes, never negative).
//!
//! # Traps
//!
//! * `buf[0]` is read unconditionally. At EOF (`buf_size == 0`) C's
//!   `av_parser_parse2` substitutes a zero-filled dummy buffer, so the read
//!   byte is 0 and `pict_type` becomes `AV_PICTURE_TYPE_I`; the return value is
//!   0. The Rust port models the empty slice as that dummy byte (`unwrap_or(0)`).
//! * The pict_type is a header-bit heuristic, NOT the decoder's real picture
//!   type. It must not be compared against a decoded frame's `pict_type` in
//!   general: for Theora the keyframe flag happens to coincide with bit 0x40,
//!   but for VP6/VP3 it does not.
//! * `*poutbuf` is set even when `buf_size == 0` (to the dummy buffer); the
//!   `av_parser_parse2` wrapper drops zero-size packets, so the observable
//!   result of an empty call is "no packet".
//! * The C `FFCodecParser` has no `split` callback and no private state; the
//!   local [`AVCodecParser`] descriptor therefore only carries the codec-id
//!   list, the name and a factory returning the stateless [`Vp3Parser`].
//! * C's `AVCodecParser` struct has no `name` field at all (only
//!   `codec_ids[7]`); the local model's `name` is an extension used for
//!   registry / debugging. It is set to the conventional parser name `"vp3"`.

// Casts mirror the C implicit conversions of the original code (buf_size is
// an `int`; a slice longer than INT_MAX cannot be allocated here).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_NONE, AV_CODEC_ID_THEORA, AV_CODEC_ID_VP3, AV_CODEC_ID_VP6, AV_CODEC_ID_VP6A,
    AV_CODEC_ID_VP6F,
};
use rustmpeg_codec_core::parser::{AVCodecParser, AVCodecParserContext, ParserImpl};
use rustmpeg_util::AVPacket;

/// `AV_PICTURE_TYPE_I` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P` (`libavutil/avutil.h`).
pub const AV_PICTURE_TYPE_P: i32 = 2;

/// The codec IDs handled by `ff_vp3_parser`, in `PARSER_CODEC_LIST` order.
pub const VP3_PARSER_CODEC_IDS: [i32; 5] = [
    AV_CODEC_ID_THEORA,
    AV_CODEC_ID_VP3,
    AV_CODEC_ID_VP6,
    AV_CODEC_ID_VP6F,
    AV_CODEC_ID_VP6A,
];

/// Parser name (the local model's `AVCodecParser.name`; C has no name field).
pub const VP3_PARSER_NAME: &str = "vp3";

/// Create the stateless parser private data (C `priv_data_size == 0`).
fn create_vp3_parser() -> Box<dyn ParserImpl + Send> {
    Box::new(Vp3Parser)
}

/// `const FFCodecParser ff_vp3_parser` (`libavcodec/vp3_parser.c`).
///
/// `PARSER_CODEC_LIST(AV_CODEC_ID_THEORA, AV_CODEC_ID_VP3, AV_CODEC_ID_VP6,
/// AV_CODEC_ID_VP6F, AV_CODEC_ID_VP6A)` zero-pads `codec_ids[7]` with
/// `AV_CODEC_ID_NONE`; `.parse = parse` is the only callback (no init / close,
/// `priv_data_size == 0`).
pub const FF_VP3_PARSER: AVCodecParser = AVCodecParser {
    codec_ids: [
        AV_CODEC_ID_THEORA,
        AV_CODEC_ID_VP3,
        AV_CODEC_ID_VP6,
        AV_CODEC_ID_VP6F,
        AV_CODEC_ID_VP6A,
        AV_CODEC_ID_NONE,
        AV_CODEC_ID_NONE,
    ],
    name: VP3_PARSER_NAME,
    create: create_vp3_parser,
};

/// Stateless VP3 / Theora / VP6 parser (C `FFCodecParser`, `priv_data_size 0`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Vp3Parser;

impl Vp3Parser {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Literal port of the C `parse()` body.
    ///
    /// `codec_id` is `avctx->codec_id`, `pict_type` is `s->pict_type`
    /// (read-modify-write) and the return value is the C `buf_size` (the
    /// number of input bytes, always >= 0). The output buffer / pointer are the
    /// input unchanged (`*poutbuf = buf; *poutbuf_size = buf_size;`).
    ///
    /// An empty slice models C's EOF dummy buffer: `buf[0]` reads as 0, so
    /// `pict_type` becomes `AV_PICTURE_TYPE_I` and the return value is 0.
    pub fn parse_fields(codec_id: i32, data: &[u8], pict_type: &mut i32) -> i32 {
        // C reads buf[0] unconditionally; for the EOF dummy buffer it is 0.
        let b0 = data.first().copied().unwrap_or(0);
        *pict_type = if codec_id == AV_CODEC_ID_THEORA {
            if b0 & 0x40 != 0 {
                AV_PICTURE_TYPE_P
            } else {
                AV_PICTURE_TYPE_I
            }
        } else if b0 & 0x80 != 0 {
            AV_PICTURE_TYPE_P
        } else {
            AV_PICTURE_TYPE_I
        };
        data.len() as i32
    }
}

impl ParserImpl for Vp3Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let ret = Self::parse_fields(avctx.codec_id, buf, &mut s.pict_type);
        // C always sets *poutbuf = buf / *poutbuf_size = buf_size; the
        // av_parser_parse2 wrapper drops zero-size packets, so an empty input
        // yields no packet here.
        let pkt = if buf.is_empty() {
            None
        } else {
            Some(AVPacket::new(buf))
        };
        Ok((ret, pkt))
    }

    /// The framework matches codec IDs through the [`AVCodecParser`] descriptor
    /// (`av_parser_parse2` checks `parser->codec_ids`), not this method; it is
    /// only used by the `SimpleParser` adapter. Return the parser's primary
    /// codec ID.
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VP3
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

    /// Exhaustive first-byte sweep for the THEORA branch (bit 0x40).
    #[test]
    fn theora_first_byte_sweep() {
        for b0 in 0u16..=0xff {
            let mut pt = AV_PICTURE_TYPE_NONE_SENTINEL;
            let ret = Vp3Parser::parse_fields(AV_CODEC_ID_THEORA, &[b0 as u8], &mut pt);
            assert_eq!(ret, 1, "return value for byte {b0:#04x}");
            let want = if b0 & 0x40 != 0 {
                AV_PICTURE_TYPE_P
            } else {
                AV_PICTURE_TYPE_I
            };
            assert_eq!(pt, want, "pict_type for byte {b0:#04x}");
        }
    }

    /// Exhaustive first-byte sweep for every non-Theora handled codec (bit
    /// 0x80), plus a codec the parser is not registered for (the C body still
    /// runs the else branch because it only compares against THEORA).
    #[test]
    fn non_theora_first_byte_sweep() {
        for &codec in &[
            AV_CODEC_ID_VP3,
            AV_CODEC_ID_VP6,
            AV_CODEC_ID_VP6F,
            AV_CODEC_ID_VP6A,
            AV_CODEC_ID_NONE, // not registered, but the C body still takes the else branch
        ] {
            for b0 in 0u16..=0xff {
                let mut pt = AV_PICTURE_TYPE_NONE_SENTINEL;
                let ret = Vp3Parser::parse_fields(codec, &[b0 as u8], &mut pt);
                assert_eq!(ret, 1);
                let want = if b0 & 0x80 != 0 {
                    AV_PICTURE_TYPE_P
                } else {
                    AV_PICTURE_TYPE_I
                };
                assert_eq!(pt, want, "codec {codec} byte {b0:#04x}");
            }
        }
    }

    /// Empty buffer (EOF dummy) and multi-byte buffers: only buf[0] matters,
    /// the return value is the full length.
    #[test]
    fn empty_and_multibyte() {
        for &codec in &[
            AV_CODEC_ID_THEORA,
            AV_CODEC_ID_VP3,
            AV_CODEC_ID_VP6,
            AV_CODEC_ID_VP6F,
            AV_CODEC_ID_VP6A,
        ] {
            let mut pt = AV_PICTURE_TYPE_NONE_SENTINEL;
            assert_eq!(Vp3Parser::parse_fields(codec, &[], &mut pt), 0);
            assert_eq!(pt, AV_PICTURE_TYPE_I, "empty -> I (dummy byte 0)");

            let buf = [0x00u8, 0xff, 0x7f, 0x80];
            let mut pt = AV_PICTURE_TYPE_NONE_SENTINEL;
            assert_eq!(Vp3Parser::parse_fields(codec, &buf, &mut pt), 4);
            // first byte 0x00: I for both branches
            assert_eq!(pt, AV_PICTURE_TYPE_I);
        }
    }

    /// The descriptor: codec-id list zero-padded to 7, name, and the
    /// `handles()` membership for exactly the five registered codecs.
    #[test]
    fn descriptor_codec_list() {
        assert_eq!(
            FF_VP3_PARSER.codec_ids,
            [
                AV_CODEC_ID_THEORA,
                AV_CODEC_ID_VP3,
                AV_CODEC_ID_VP6,
                AV_CODEC_ID_VP6F,
                AV_CODEC_ID_VP6A,
                AV_CODEC_ID_NONE,
                AV_CODEC_ID_NONE,
            ]
        );
        assert_eq!(FF_VP3_PARSER.name, "vp3");
        for &id in &VP3_PARSER_CODEC_IDS {
            assert!(FF_VP3_PARSER.handles(id), "handles {id}");
        }
        // PARSER_CODEC_LIST pads codec_ids[7] with AV_CODEC_ID_NONE, so the
        // raw `contains` membership test also reports NONE as "handled". The
        // framework never inits a parser for NONE: av_parser_init() returns
        // None early for AV_CODEC_ID_NONE (parser.c).
        assert!(FF_VP3_PARSER.handles(AV_CODEC_ID_NONE));
        assert!(!FF_VP3_PARSER.handles(AV_CODEC_ID_H264));
        assert_eq!(VP3_PARSER_CODEC_IDS.len(), 5);
    }

    /// `av_parser_init()` refuses AV_CODEC_ID_NONE even though the padded
    /// descriptor's `contains` would match it.
    #[test]
    fn framework_refuses_none_codec_id() {
        let mut reg = ParserRegistry::new();
        reg.register(FF_VP3_PARSER);
        assert!(av_parser_init(&reg, AV_CODEC_ID_NONE).is_none());
        for &id in &VP3_PARSER_CODEC_IDS {
            assert!(av_parser_init(&reg, id).is_some(), "init {id}");
        }
    }

    /// Drive the real `av_parser_parse2` framework: bytes pass through
    /// unchanged, `consumed == input`, and `s.pict_type` is written.
    #[test]
    fn framework_passthrough_and_pict_type() {
        let mut reg = ParserRegistry::new();
        reg.register(FF_VP3_PARSER);

        for &codec in &VP3_PARSER_CODEC_IDS {
            let mut s = av_parser_init(&reg, codec).expect("parser init");
            let mut avctx = avcodec_alloc_context3(None);
            avctx.codec_type = AVMEDIA_TYPE_VIDEO;
            avctx.codec_id = codec;

            let buf = [0x25u8, 0xb5, 0xb8, 0x61, 0xd4, 0xaf];
            let (consumed, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &buf, 0, 0, 0).expect("parse2");
            assert_eq!(consumed, buf.len() as i32);
            let pkt = pkt.expect("one packet");
            assert_eq!(pkt.data(), &buf[..]);
            let want = if codec == AV_CODEC_ID_THEORA {
                if buf[0] & 0x40 != 0 { AV_PICTURE_TYPE_P } else { AV_PICTURE_TYPE_I }
            } else if buf[0] & 0x80 != 0 {
                AV_PICTURE_TYPE_P
            } else {
                AV_PICTURE_TYPE_I
            };
            assert_eq!(s.pict_type, want, "codec {codec}");

            // EOF flush: 0 bytes, no packet.
            let (consumed, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).expect("flush");
            assert_eq!(consumed, 0);
            assert!(pkt.is_none());
        }
    }

    // A value that is neither I nor P, to prove the function always writes.
    const AV_PICTURE_TYPE_NONE_SENTINEL: i32 = -12345;
}
