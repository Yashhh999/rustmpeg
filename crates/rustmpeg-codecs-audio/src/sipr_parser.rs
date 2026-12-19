//! SIPR audio parser - literal port of `libavcodec/sipr_parser.c`.
//!
//! The parser splits the stream into fixed-size SIPR frames. The frame size
//! comes from `AVCodecContext.block_align` when it is one of the four valid
//! SIPR packet sizes (20/19/29/37), otherwise it is derived from the bit rate
//! (>12200 -> 20, >7500 -> 19, >5750 -> 29, else 37). Buffering of partial
//! frames goes through the shared [`crate::parse_context`] `ff_combine_frame`
//! port.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SIPR;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// SIPR parser (`sipr_parser.c`).
#[derive(Debug, Default)]
pub struct SiprParser {
    pc: ParseContext,
    /// `avctx->block_align`.
    block_align: i32,
    /// `avctx->bit_rate`.
    bit_rate: i32,
}

impl SiprParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `AVCodecContext` fields the C parser reads.
    #[must_use]
    pub fn with_stream_info(mut self, block_align: i32, bit_rate: i32) -> Self {
        self.block_align = block_align;
        self.bit_rate = bit_rate;
        self
    }

    /// `sipr_split()`: the size of the next frame, clamped to the input size.
    #[must_use]
    pub fn split(&self, buf_size: usize) -> i32 {
        let next = match self.block_align {
            20 | 19 | 29 | 37 => self.block_align,
            _ => {
                if self.bit_rate > 12200 {
                    20
                } else if self.bit_rate > 7500 {
                    19
                } else if self.bit_rate > 5750 {
                    29
                } else {
                    37
                }
            }
        };
        // FFMIN(next, buf_size) with C's int buf_size.
        next.min(buf_size.min(i32::MAX as usize) as i32)
    }
}

impl Parser for SiprParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let next = self.split(data.len());
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                if frame.is_empty() {
                    return Ok((0, None));
                }
                Ok((next.max(0) as usize, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SIPR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_uses_valid_block_aligns() {
        for ba in [19, 20, 29, 37] {
            let p = SiprParser::new().with_stream_info(ba, 0);
            assert_eq!(p.split(usize::MAX), ba);
            assert_eq!(p.split(5), 5);
        }
    }

    #[test]
    fn split_falls_back_to_bit_rate() {
        for (br, want) in [
            (0, 37),
            (5750, 37),
            (5751, 29),
            (7500, 29),
            (7501, 19),
            (12200, 19),
            (12201, 20),
            (i32::MAX, 20),
        ] {
            let p = SiprParser::new().with_stream_info(0, br);
            assert_eq!(p.split(1000), want, "bit_rate {br}");
        }
        // Invalid block_align values use the bit-rate path too.
        let p = SiprParser::new().with_stream_info(-7, 8000);
        assert_eq!(p.split(1000), 19);
    }

    #[test]
    fn splits_evenly_sized_packets() {
        let stream = [vec![1u8; 19], vec![2u8; 19], vec![3u8; 19]].concat();
        let mut p = SiprParser::new().with_stream_info(19, 0);
        let mut got = Vec::new();
        let mut pos = 0;
        while pos < stream.len() {
            let (consumed, pkt) = p.parse(&stream[pos..]).unwrap();
            if let Some(pkt) = pkt {
                got.push(pkt.data().to_vec());
            }
            assert!(consumed > 0);
            pos += consumed;
        }
        assert_eq!(got, vec![vec![1u8; 19], vec![2u8; 19], vec![3u8; 19]]);
    }

    #[test]
    fn truncation_never_panics() {
        let stream = vec![0x5au8; 200];
        for cut in 0..=stream.len() {
            let mut p = SiprParser::new().with_stream_info(19, 0);
            let _ = p.parse(&stream[..cut]);
            let _ = p.parse(&[]);
        }
        for ba in [i32::MIN, -1, 0, 1, 18, 21, i32::MAX] {
            for br in [i32::MIN, -1, 0, i32::MAX] {
                let mut p = SiprParser::new().with_stream_info(ba, br);
                let _ = p.parse(&stream);
                let _ = p.parse(&[]);
            }
        }
    }
}
