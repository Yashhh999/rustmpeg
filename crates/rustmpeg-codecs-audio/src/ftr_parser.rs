//! FTR parser - literal port of `libavcodec/ftr_parser.c`.
//!
//! FTR packets carry a concatenation of ADTS AAC subframes (one per channel
//! group). The parser scans the byte stream for ADTS headers, skips each
//! subframe payload, and closes an output packet once the accumulated channel
//! count reaches `avctx->ch_layout.nb_channels` and the current subframe has
//! been skipped. Partial frames are buffered through the shared
//! [`crate::parse_context`] `ff_combine_frame` port.
//!
//! `s->duration` is set to 1024 and `s->key_frame` to 1 exactly when a split
//! is emitted; both are exposed as fields. `PARSER_FLAG_COMPLETE_FRAMES`
//! passes every buffer through unchanged.

use crate::aac::MPEG4AUDIO_CHANNELS;
use crate::adts::{ff_adts_header_parse_buf, AacAdtsHeaderInfo};
use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FTR;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::AVPacket;

/// FTR parser (`ftr_parser.c`).
#[derive(Debug)]
pub struct FtrParser {
    pc: ParseContext,
    /// `FTRParseContext.skip`.
    skip: i32,
    /// `FTRParseContext.split`.
    split: i32,
    /// `FTRParseContext.frame_index`.
    frame_index: i32,
    /// `avctx->ch_layout.nb_channels`.
    channels: i32,
    /// `PARSER_FLAG_COMPLETE_FRAMES`.
    complete_frames: bool,
    /// `AVCodecParserContext.duration` set by the last split.
    duration: i32,
    /// `AVCodecParserContext.key_frame` set by the last split.
    key_frame: i32,
}

impl Default for FtrParser {
    fn default() -> Self {
        Self::new()
    }
}

impl FtrParser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pc: ParseContext::new(),
            skip: 0,
            split: 0,
            frame_index: 0,
            channels: 0,
            complete_frames: false,
            duration: 0,
            key_frame: 0,
        }
    }

    /// Set `avctx->ch_layout.nb_channels`.
    #[must_use]
    pub fn with_channels(mut self, channels: i32) -> Self {
        self.channels = channels;
        self
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES` behaviour.
    #[must_use]
    pub fn with_complete_frames(mut self, complete: bool) -> Self {
        self.complete_frames = complete;
        self
    }

    /// `AVCodecParserContext.duration` set by the last split.
    #[must_use]
    pub fn duration(&self) -> i32 {
        self.duration
    }

    /// `AVCodecParserContext.key_frame` set by the last split.
    #[must_use]
    pub fn key_frame(&self) -> i32 {
        self.key_frame
    }
}

impl Parser for FtrParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let mut next: i32 = END_NOT_FOUND;

        if self.complete_frames {
            // next = buf_size;
            next = i32::try_from(data.len()).unwrap_or(i32::MAX);
        } else {
            let mut state = self.pc.state64;

            for (i, &byte) in data.iter().enumerate() {
                if self.skip > 0 {
                    self.skip -= 1;
                    if self.skip == 0 && self.split != 0 {
                        self.split = 0;
                        next = i32::try_from(i).unwrap_or(i32::MAX);
                        self.duration = 1024;
                        self.key_frame = 1;
                        break;
                    } else if self.skip > 0 {
                        continue;
                    }
                }

                state = (state << 8) | u64::from(byte);
                // AV_WB64(tmp, state); parse the trailing 7 header bytes.
                let tmp = state.to_be_bytes();
                let mut hdr = AacAdtsHeaderInfo::default();
                let size = ff_adts_header_parse_buf(&tmp[1..], &mut hdr);

                if size > 0 {
                    self.skip = size - 6;
                    // ff_mpeg4audio_channels[hdr.chan_config]
                    let n = MPEG4AUDIO_CHANNELS
                        .get(hdr.chan_config as usize)
                        .copied()
                        .unwrap_or(0);
                    self.frame_index = self.frame_index.wrapping_add(n);
                    if self.frame_index >= self.channels {
                        self.frame_index = 0;
                        self.split = 1;
                    }
                }
            }

            self.pc.state64 = state;

            match self.pc.combine_frame(next, data) {
                CombineResult::Frame(frame) => {
                    // C returns next (which may be 0 when a buffered frame
                    // completes) and hands the assembled packet to the caller.
                    let consumed = usize::try_from(next.max(0)).unwrap_or(0);
                    if frame.is_empty() {
                        return Ok((consumed, None));
                    }
                    return Ok((consumed, Some(AVPacket::new(&frame))));
                }
                // ff_combine_frame() < 0: C clears the output and returns
                // the original buf_size.
                CombineResult::Buffered | CombineResult::Error(_) => {
                    return Ok((data.len(), None));
                }
            }
        }

        // Complete-frames path (and any future fall-through): pass through.
        // C returns `next` here, which is buf_size in the complete-frames path.
        let consumed = usize::try_from(next.max(0)).unwrap_or(0);
        if data.is_empty() {
            return Ok((consumed, None));
        }
        Ok((consumed, Some(AVPacket::new(data))))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FTR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One ADTS silent AAC-LC frame, 1 channel, 44.1 kHz, 11-byte payload.
    fn adts(chan_config: u8, frame_len: usize) -> Vec<u8> {
        let mut h = vec![0u8; 7];
        h[0] = 0xFF;
        h[1] = 0xF1; // MPEG-4, layer 0, no CRC
        h[2] = (1 << 6) | (4 << 2) | ((chan_config >> 2) & 1); // profile 1 (LC), 44.1k
        h[3] = ((chan_config & 0x3) << 6) | ((frame_len >> 11) & 0x3) as u8;
        h[4] = ((frame_len >> 3) & 0xFF) as u8;
        h[5] = (((frame_len & 0x7) as u8) << 5) | 0x1F;
        h[6] = 0xFC;
        h
    }

    fn frame(chan_config: u8, payload: usize) -> Vec<u8> {
        let mut f = adts(chan_config, 7 + payload);
        f.extend(vec![0x55u8; payload]);
        f
    }

    #[test]
    fn splits_after_channel_count_reached() {
        // Stereo: two mono ADTS subframes make one FTR packet.
        let first = frame(1, 5);
        let second = frame(1, 7);
        let mut stream = first.clone();
        stream.extend_from_slice(&second);

        let mut p = FtrParser::new().with_channels(2);
        // The channel count is reached on the second header, but the split is
        // only taken on the byte *after* the last payload byte (skip counts
        // size - 6 from the header's last byte), so this call buffers all of it.
        let (consumed, pkt) = p.parse(&stream).unwrap();
        assert_eq!(consumed, stream.len());
        assert!(pkt.is_none());

        // The next call starts with that byte: skip hits 0, the buffered frame
        // is emitted and C returns next == 0 (nothing consumed).
        let third = frame(1, 3);
        let (consumed, pkt) = p.parse(&third).unwrap();
        assert_eq!(consumed, 0);
        assert_eq!(pkt.unwrap().data(), &stream[..]);
        assert_eq!(p.duration(), 1024);
        assert_eq!(p.key_frame(), 1);

        // The rest of `third` is discarded (C sets pc->index = 0 after a
        // split), so an EOF flush has nothing left to emit.
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn complete_frames_passes_through() {
        let f = frame(1, 9);
        let mut p = FtrParser::new().with_channels(1).with_complete_frames(true);
        let (consumed, pkt) = p.parse(&f).unwrap();
        assert_eq!(consumed, f.len());
        assert_eq!(pkt.unwrap().data(), &f[..]);
        assert_eq!(p.duration(), 0);
    }

    #[test]
    fn empty_input_flushes_without_panic() {
        let mut p = FtrParser::new().with_channels(1);
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
        let (consumed, pkt) = p.parse(&[]).unwrap();
        assert_eq!(consumed, 0);
        assert!(pkt.is_none());
    }

    #[test]
    fn garbage_never_panics() {
        let mut p = FtrParser::new().with_channels(2);
        let mut x = 0x1234_5678u32;
        for len in 0..300usize {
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
