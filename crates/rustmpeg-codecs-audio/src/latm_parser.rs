//! AAC LATM parser - literal port of `libavcodec/latm_parser.c`.
//!
//! Finds LOAS/LATM syncwords (`0x56e` in the top 11 bits) in an arbitrary byte
//! stream and frames the stream at the length stored in the 13-bit size field
//! that follows. Partial frames are buffered through the shared
//! [`crate::parse_context`] `ff_combine_frame` port; the `count` field keeps
//! the distance from the syncword across calls exactly like C.
//!
//! The C parser function may return a negative index (overread); the
//! `av_parser_parse2` wrapper clamps it to 0, which is what [`Parser::parse`]
//! reports here. `PARSER_FLAG_COMPLETE_FRAMES` passes every buffer through.

use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AAC_LATM;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// `LATM_HEADER` (`0x2b7 << 12`).
const LATM_HEADER: u32 = 0x0056_e000;
/// `LATM_MASK` - top 11 bits.
const LATM_MASK: u32 = 0x00ff_e000;
/// `LATM_SIZE_MASK` - bottom 13 bits.
const LATM_SIZE_MASK: u32 = 0x0000_1fff;

/// AAC LATM parser (`latm_parser.c`).
#[derive(Debug)]
pub struct LatmParser {
    pc: ParseContext,
    /// `LATMParseContext.count`.
    count: i32,
    /// `pc->frame_start_found` (kept locally: the shared `ParseContext` port
    /// only models the buffering fields).
    frame_start_found: bool,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
}

impl Default for LatmParser {
    fn default() -> Self {
        Self::new()
    }
}

impl LatmParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            count: 0,
            frame_start_found: false,
            complete_frames: false,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// `latm_find_frame_end`: position of the first byte of the next frame,
    /// or [`END_NOT_FOUND`].
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let mut pic_found = self.frame_start_found;
        let mut state = self.pc.state;

        if !pic_found {
            let mut i = 0usize;
            while i < buf.len() {
                state = (state << 8) | u32::from(buf[i]);
                if (state & LATM_MASK) == LATM_HEADER {
                    i += 1;
                    self.count = 0i32.wrapping_sub(i as i32);
                    pic_found = true;
                    break;
                }
                i += 1;
            }
        }

        if pic_found {
            // EOF is considered as end of frame.
            if buf.is_empty() {
                return 0;
            }
            let size = (state & LATM_SIZE_MASK) as i32;
            if size.wrapping_sub(self.count) <= buf.len() as i32 {
                self.frame_start_found = false;
                self.pc.state = u32::MAX; // C: pc->state = -1
                return size.wrapping_sub(self.count);
            }
        }

        self.count = self.count.wrapping_add(buf.len() as i32);
        self.frame_start_found = pic_found;
        self.pc.state = state;
        END_NOT_FOUND
    }
}

impl Parser for LatmParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if self.complete_frames {
            if data.is_empty() {
                return Ok((0, None));
            }
            return Ok((data.len(), Some(AVPacket::new(data))));
        }

        let next = self.find_frame_end(data);
        match self.pc.combine_frame(next, data) {
            CombineResult::Frame(frame) => {
                // av_parser_parse2(): if (index < 0) index = 0;
                let consumed = usize::try_from(next.max(0)).unwrap_or(0);
                if frame.is_empty() {
                    Ok((consumed, None))
                } else {
                    Ok((consumed, Some(AVPacket::new(&frame))))
                }
            }
            // ff_combine_frame() < 0: C returns buf_size.
            CombineResult::Buffered | CombineResult::Error(_) => Ok((data.len(), None)),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AAC_LATM
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A LOAS frame: 0x56e sync + 13-bit payload size + payload.
    fn loas(payload: &[u8]) -> Vec<u8> {
        let size = payload.len() as u32;
        let mut f = vec![0x56, 0xe0 | ((size >> 8) as u8 & 0x1f), (size & 0xff) as u8];
        f.extend_from_slice(payload);
        f
    }

    #[test]
    fn splits_two_loas_frames() {
        let a = loas(&[1, 2, 3, 4]);
        let b = loas(&[5, 6]);
        let mut stream = a.clone();
        stream.extend_from_slice(&b);

        let mut p = LatmParser::new();
        let (consumed, pkt) = p.parse(&stream).unwrap();
        assert_eq!(consumed, a.len());
        assert_eq!(pkt.unwrap().data(), &a[..]);
        let (consumed, pkt) = p.parse(&stream[a.len()..]).unwrap();
        assert_eq!(consumed, b.len());
        assert_eq!(pkt.unwrap().data(), &b[..]);
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn buffers_split_frame_across_calls() {
        let f = loas(&[9; 10]);
        let mut p = LatmParser::new();
        let (consumed, pkt) = p.parse(&f[..4]).unwrap();
        assert_eq!(consumed, 4);
        assert!(pkt.is_none());
        let (consumed, pkt) = p.parse(&f[4..]).unwrap();
        assert_eq!(consumed, f.len() - 4);
        assert_eq!(pkt.unwrap().data(), &f[..]);
    }

    #[test]
    fn complete_frames_passes_through() {
        let f = loas(&[7; 3]);
        let mut p = LatmParser::new().with_complete_frames(true);
        let (consumed, pkt) = p.parse(&f).unwrap();
        assert_eq!(consumed, f.len());
        assert_eq!(pkt.unwrap().data(), &f[..]);
    }

    #[test]
    fn garbage_never_panics() {
        let mut p = LatmParser::new();
        let mut x = 0xdead_beefu32;
        for len in 0..400usize {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x as u8
                })
                .collect();
            let _ = p.parse(&data);
        }
    }
}
