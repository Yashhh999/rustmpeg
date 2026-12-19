//! XMA2 audio parser - literal port of `libavcodec/xma_parser.c`.
//!
//! The XMA2 parser never splits or combines packets: it only analyses
//! 2048-byte superframes and publishes a duration on the parser context.
//! Every superframe whose size is a multiple of 2048 contributes
//! `frame[0] * 128` samples when `skip_packets` is 0, and `frame[3] + 1`
//! frames are then skipped (the `skip_packets` state persists across calls).
//! `key_frame` is `!!duration`, so a call with no contributing packet clears
//! both fields (including the zero-size EOF call).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XMA2;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

const XMA_SUPERFRAME_SIZE: usize = 2048;

/// XMA2 parser (`xma_parser.c`).
#[derive(Debug)]
pub struct XmaParser {
    /// `XMAParserContext.skip_packets`.
    skip_packets: i32,
    /// `s1->duration` published by the last parse call.
    pub duration: i32,
    /// `s1->key_frame` published by the last parse call.
    pub key_frame: i32,
}

impl Default for XmaParser {
    fn default() -> Self {
        Self::new()
    }
}

impl XmaParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            skip_packets: 0,
            duration: 0,
            // av_parser_init(): s->key_frame = -1.
            key_frame: -1,
        }
    }

    /// `XMAParserContext.skip_packets` after the last parse call.
    #[must_use]
    pub fn skip_packets(&self) -> i32 {
        self.skip_packets
    }
}

impl Parser for XmaParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        if data.len() % XMA_SUPERFRAME_SIZE == 0 {
            let mut duration: i32 = 0;
            let nb_packets = data.len() / XMA_SUPERFRAME_SIZE;
            for packet in 0..nb_packets {
                if self.skip_packets == 0 {
                    // C int overflow is UB; wrap like two's complement.
                    duration = duration.wrapping_add(
                        i32::from(data[packet * XMA_SUPERFRAME_SIZE]).wrapping_mul(128),
                    );
                    self.skip_packets =
                        i32::from(data[packet * XMA_SUPERFRAME_SIZE + 3]).wrapping_add(1);
                }
                self.skip_packets = self.skip_packets.wrapping_sub(1);
            }
            self.duration = duration;
            self.key_frame = i32::from(duration != 0);
        }

        // Always return the full packet: no splitting or combining.
        if data.is_empty() {
            return Ok((0, None));
        }
        Ok((data.len(), Some(AVPacket::new(data))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_XMA2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn superframe(head: u8, skip: u8) -> Vec<u8> {
        let mut f = vec![0u8; XMA_SUPERFRAME_SIZE];
        f[0] = head;
        f[3] = skip;
        f
    }

    #[test]
    fn duration_and_skip_state() {
        let mut p = XmaParser::new();
        assert_eq!(p.key_frame, -1);
        // head=10 -> 1280 samples, skip 2+1=3 frames.
        let (consumed, pkt) = p.parse(&superframe(10, 2)).unwrap();
        assert_eq!(consumed, XMA_SUPERFRAME_SIZE);
        assert_eq!(pkt.unwrap().data().len(), XMA_SUPERFRAME_SIZE);
        assert_eq!(p.duration, 1280);
        assert_eq!(p.key_frame, 1);
        assert_eq!(p.skip_packets(), 2);
        // Next two frames are skipped, then head=1 contributes again.
        p.parse(&superframe(99, 99)).unwrap();
        assert_eq!(p.duration, 0);
        assert_eq!(p.key_frame, 0);
        p.parse(&superframe(99, 99)).unwrap();
        assert_eq!(p.duration, 0);
        p.parse(&superframe(1, 0)).unwrap();
        assert_eq!(p.duration, 128);
        assert_eq!(p.key_frame, 1);
    }

    #[test]
    fn non_multiple_sizes_pass_through_unchanged_fields() {
        let mut p = XmaParser::new();
        p.parse(&superframe(4, 0)).unwrap();
        assert_eq!(p.duration, 512);
        let data = vec![7u8; 100];
        let (consumed, pkt) = p.parse(&data).unwrap();
        assert_eq!(consumed, 100);
        assert_eq!(pkt.unwrap().data(), &data[..]);
        assert_eq!(p.duration, 512);
        assert_eq!(p.key_frame, 1);
    }

    #[test]
    fn empty_call_clears_duration() {
        let mut p = XmaParser::new();
        p.parse(&superframe(4, 0)).unwrap();
        assert_eq!(p.duration, 512);
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
        assert_eq!(p.duration, 0);
        assert_eq!(p.key_frame, 0);
    }

    #[test]
    fn truncation_never_panics() {
        let data = superframe(0xFF, 0xFF).repeat(3);
        for cut in (0..=data.len()).step_by(97) {
            let mut p = XmaParser::new();
            let _ = p.parse(&data[..cut]);
            let _ = p.parse(&[]);
        }
    }
}
