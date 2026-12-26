//! Dolby E parser - literal port of `libavcodec/dolby_e_parser.c`.
//!
//! This parser does not split or combine packets; it parses the Dolby E
//! header to expose stream parameters and always returns the full input
//! buffer as one packet (matching the C parser).

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use crate::dolby_e::DolbyEDecoder;
use crate::parse_context::ParseContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DOLBY_E;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `FRAME_SAMPLES` (`dolby_e.h`).
const FRAME_SAMPLES: i32 = 1792;

/// Dolby E parser (`DBEParseContext` + `dolby_e_parse`).
#[derive(Debug, Default)]
pub struct DolbyEParser {
    _pc: ParseContext,
    /// Last parsed channel count (`nb_channels`), or 0 if unknown.
    pub nb_channels: usize,
    /// Last parsed sample rate, or 0 if unknown.
    pub sample_rate: i32,
    /// Last parsed duration in samples (`s2->duration = FRAME_SAMPLES`).
    pub duration: i32,
}

impl DolbyEParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Parser for DolbyEParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if data.is_empty() {
            return Ok((0, None));
        }

        let mut dec = DolbyEDecoder::new();
        if let Ok((nb_channels, sample_rate)) = dec.parse_header_info(data) {
            self.duration = FRAME_SAMPLES;
            self.nb_channels = nb_channels;
            self.sample_rate = sample_rate;
            // C also sets avctx->ch_layout / sample_fmt; the parser trait
            // does not carry AVCodecContext, so callers read these fields.
        }

        // always return the full packet. this parser isn't doing any splitting or
        // combining, only packet analysis
        Ok((data.len(), Some(AVPacket::new(data))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DOLBY_E
    }
}
