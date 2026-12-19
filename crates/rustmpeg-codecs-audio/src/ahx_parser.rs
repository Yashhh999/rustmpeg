//! AHX audio parser - literal port of `libavcodec/ahx_parser.c`.
//!
//! AHX packets are framed by repeating a 4-byte header word: the first four
//! bytes of the stream become the header, and every later occurrence of the
//! same 32-bit word (after at least one more byte) marks the end of the
//! current frame. Partial frames are buffered through the shared
//! [`crate::parse_context`] `ff_combine_frame` port.
//!
//! `duration` is set to 1152 and `key_frame` to 1 after every successful
//! combine call (including the empty EOF flush), exactly like C; `key_frame`
//! starts at -1 like `av_parser_init()` leaves it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AHX;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// AHX parser (`ahx_parser.c`).
#[derive(Debug)]
pub struct AhxParser {
    pc: ParseContext,
    /// `AHXParseContext.header`: the 4-byte frame header word.
    header: u32,
    /// `AHXParseContext.size`: bytes seen since the last frame split.
    size: i32,
    /// `s1->duration` published by the last parse call.
    pub duration: i32,
    /// `s1->key_frame` published by the last parse call.
    pub key_frame: i32,
}

impl Default for AhxParser {
    fn default() -> Self {
        Self::new()
    }
}

impl AhxParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            header: 0,
            size: 0,
            duration: 0,
            // av_parser_init(): s->key_frame = -1.
            key_frame: -1,
        }
    }
}

impl Parser for AhxParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut state = self.pc.state;
        let mut next = END_NOT_FOUND;

        for (i, &b) in data.iter().enumerate() {
            state = (state << 8) | u32::from(b);
            self.size = self.size.wrapping_add(1);
            if self.size == 4 && self.header == 0 {
                self.header = state;
            }
            if self.size > 4 && state == self.header {
                next = i as i32 - 3;
                self.size = 0;
                break;
            }
        }
        self.pc.state = state;

        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                self.duration = 1152;
                self.key_frame = 1;
                // av_parser_parse2() clamps a negative index to 0.
                let consumed = next.max(0) as usize;
                if frame.is_empty() {
                    return Ok((consumed, None));
                }
                Ok((consumed, Some(AVPacket::new(&frame))))
            }
            // C returns buf_size for the buffered/error paths.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AHX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drive(p: &mut AhxParser, data: &[u8], chunk: usize) -> Vec<(usize, usize, i32, i32)> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < data.len() {
            let n = if chunk == 0 {
                data.len() - pos
            } else {
                chunk.min(data.len() - pos)
            };
            let (consumed, pkt) = p.parse(&data[pos..pos + n]).unwrap();
            let out_size = pkt.map_or(0, |p| p.data().len());
            out.push((consumed, out_size, p.duration, p.key_frame));
            if consumed == 0 && out_size == 0 {
                break;
            }
            pos += consumed;
        }
        loop {
            let (consumed, pkt) = p.parse(&[]).unwrap();
            let out_size = pkt.map_or(0, |p| p.data().len());
            out.push((consumed, out_size, p.duration, p.key_frame));
            if consumed == 0 && out_size == 0 {
                break;
            }
        }
        out
    }

    #[test]
    fn splits_on_repeated_header() {
        // Header 0xAABBCCDD followed by payload, then the header again.
        let mut stream = vec![0xAA, 0xBB, 0xCC, 0xDD, 1, 2, 3];
        stream.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 9, 9]);
        stream.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let mut p = AhxParser::new();
        let rows = drive(&mut p, &stream, 0);
        // First frame: 7 bytes (header + 3 payload), consumed up to the
        // repeated header.
        assert_eq!(rows[0], (7, 7, 1152, 1));
        assert_eq!(rows[1], (6, 6, 1152, 1));
        // The final header has no payload: buffered, then flushed at EOF.
        assert_eq!(rows[2], (4, 0, 1152, 1));
        assert_eq!(rows[3], (0, 4, 1152, 1));
        assert_eq!(rows[4], (0, 0, 1152, 1));
    }

    #[test]
    fn key_frame_starts_at_minus_one() {
        let p = AhxParser::new();
        assert_eq!(p.key_frame, -1);
        assert_eq!(p.duration, 0);
    }

    #[test]
    fn truncation_never_panics() {
        let data: Vec<u8> = (0..600).map(|i| (i * 37 % 251) as u8).collect();
        for cut in (0..=data.len()).step_by(7) {
            let mut p = AhxParser::new();
            let _ = drive(&mut p, &data[..cut], 1);
        }
        // All-zero input: header stays 0 and matches immediately.
        let mut p = AhxParser::new();
        let _ = drive(&mut p, &vec![0u8; 300], 3);
        // Garbage fed one byte at a time.
        let mut p = AhxParser::new();
        let mut x = 0x1234_5678u32;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let _ = p.parse(&[x as u8]);
        }
    }
}
