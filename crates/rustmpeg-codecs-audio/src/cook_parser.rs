//! Cook audio parser - literal port of `libavcodec/cook_parser.c`.
//!
//! The parser performs no splitting or combining: every input buffer is
//! returned unchanged. Its only job is to derive the subpacket duration from
//! the Cook extradata (`AV_RB16(extradata + 4) / channels`) and publish it on
//! the parser context, so the duration is computed once and then stays sticky
//! (even if the extradata or channel count changes later).
//!
//! The C parser keeps returning the full packet even for an empty input; the
//! Rust [`Parser`] adapter reports `(0, None)` for that case, matching the
//! other pass-through parsers in this crate.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_COOK;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// Cook parser (`cook_parser.c`).
#[derive(Debug, Default)]
pub struct CookParser {
    /// `CookParseContext.duration` (0 = not derived yet).
    duration: i32,
    /// `avctx->extradata` / `avctx->extradata_size`.
    extradata: Vec<u8>,
    /// `avctx->ch_layout.nb_channels`.
    channels: i32,
}

impl CookParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `AVCodecContext` fields the C parser reads.
    #[must_use]
    pub fn with_stream_info(mut self, extradata: &[u8], channels: i32) -> Self {
        self.extradata = extradata.to_vec();
        self.channels = channels;
        self
    }

    /// `s1->duration` published by the last parse call.
    #[must_use]
    pub fn duration(&self) -> i32 {
        self.duration
    }
}

impl Parser for CookParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        // if (!s->duration && avctx->extradata &&
        //     avctx->extradata_size >= 8 && avctx->ch_layout.nb_channels)
        if self.duration == 0 && self.extradata.len() >= 8 && self.channels != 0 {
            // AV_RB16(avctx->extradata + 4) / avctx->ch_layout.nb_channels
            let rb16 = i32::from(u16::from_be_bytes([self.extradata[4], self.extradata[5]]));
            self.duration = rb16 / self.channels;
        }

        // s1->duration = s->duration; always return the full packet.
        if data.is_empty() {
            return Ok((0, None));
        }
        Ok((data.len(), Some(AVPacket::new(data))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_COOK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_from_extradata() {
        let extradata = [0x01, 0x00, 0x00, 0x03, 0x08, 0x00, 0x00, 0x25];
        let mut p = CookParser::new().with_stream_info(&extradata, 2);
        assert_eq!(p.duration(), 0);
        let (consumed, pkt) = p.parse(b"abcd").unwrap();
        assert_eq!(consumed, 4);
        assert_eq!(pkt.unwrap().data(), b"abcd");
        assert_eq!(p.duration(), 1024);
    }

    #[test]
    fn duration_is_sticky() {
        let extradata = [0, 0, 0, 0, 0x08, 0x00, 0, 0];
        let mut p = CookParser::new().with_stream_info(&extradata, 2);
        assert_eq!(p.parse(b"x").unwrap().0, 1);
        assert_eq!(p.duration(), 1024);
        // A later change of extradata/channels is ignored once derived.
        p.extradata[4] = 0x10;
        p.channels = 1;
        assert_eq!(p.parse(b"y").unwrap().0, 1);
        assert_eq!(p.duration(), 1024);
    }

    #[test]
    fn needs_eight_extradata_bytes_and_channels() {
        let mut p = CookParser::new().with_stream_info(&[0, 0, 0, 0, 0x08, 0, 0], 2);
        p.parse(b"x").unwrap();
        assert_eq!(p.duration(), 0);

        let mut p = CookParser::new().with_stream_info(&[0, 0, 0, 0, 0x08, 0, 0, 0], 0);
        p.parse(b"x").unwrap();
        assert_eq!(p.duration(), 0);
    }

    #[test]
    fn empty_input_returns_nothing() {
        let mut p = CookParser::new();
        let (consumed, pkt) = p.parse(b"").unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
    }
}
