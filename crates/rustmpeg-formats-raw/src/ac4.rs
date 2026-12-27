//! Raw AC-4 demuxer - port of `libavformat/ac4dec.c` (`ff_ac4_demuxer`),
//! FFmpeg release/9.1.
//!
//! AC-4 frames start with a 16-bit sync word (`0xAC40` or `0xAC41`) followed
//! by a 16-bit frame size; a size of `0xFFFF` switches to a 24-bit size field.
//! `0xAC41` frames carry two trailing bytes after the payload. The probe walks
//! whole frames and scores 7 points per frame (capped at `AVPROBE_SCORE_MAX`).
//!
//! The demuxer emits one packet per frame: the payload only (the sync word and
//! size field are consumed but not included), matching `av_get_packet` reading
//! exactly `size` bytes after the header.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AC4, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `avio_r8` (returns 0 on a short read / EOF, like the C macro).
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rb24`.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 16) | (avio_r8(io) << 8) | avio_r8(io)
}

/// `ac4_probe` (libavformat/ac4dec.c).
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let mut left = data.len() as i32;
    let mut off: usize = 0;
    let mut max_frames: i32 = 0;

    while left > 7 {
        if b(off) == 0xAC && (b(off + 1) == 0x40 || b(off + 1) == 0x41) {
            let mut size = (i32::from(b(off + 2)) << 8) | i32::from(b(off + 3));
            if size == 0xFFFF {
                size = 3
                    + ((i32::from(b(off + 4)) << 16)
                        | (i32::from(b(off + 5)) << 8)
                        | i32::from(b(off + 6)));
            }
            size += 4;
            if b(off + 1) == 0x41 {
                size += 2;
            }
            if left < size {
                break;
            }
            max_frames += 1;
            left -= size;
            off += size as usize;
        } else {
            break;
        }
    }

    AVPROBE_SCORE_MAX.min(max_frames * 7)
}

/// Raw AC-4 demuxer (`ff_ac4_demuxer`).
#[derive(Debug, Default)]
pub struct Ac4Demuxer;

impl Ac4Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for Ac4Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ac4"
    }

    fn long_name(&self) -> &'static str {
        "raw AC-4"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AC4;
        ctx.format_name = "ac4".to_string();
        ctx.format_long_name = "raw AC-4".to_string();
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();
        let sync = avio_rb16(io);
        let mut size = avio_rb16(io) as i32;
        if size == 0xFFFF {
            size = avio_rb24(io) as i32;
        }

        let mut pkt = av_get_packet(io, size)?;
        pkt.pos = pos;
        pkt.stream_index = 0;

        if sync == 0xAC41 {
            // avio_skip(pb, 2)
            io.avio_seek(2, 1 /* SEEK_CUR */)?;
        }

        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_empty() {
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_rejects_random() {
        assert_eq!(probe_bytes(&[0u8; 64]), 0);
    }

    #[test]
    fn probe_scores_frames() {
        // Two 0xAC40 frames, each with a 4-byte payload.
        let mut data = Vec::new();
        for _ in 0..2 {
            data.extend_from_slice(&[0xAC, 0x40, 0x00, 0x04]);
            data.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        }
        assert_eq!(probe_bytes(&data), 14);
    }

    #[test]
    fn probe_extended_size() {
        // 0xAC40 frame with 0xFFFF size + 24-bit extended size (payload 5).
        let mut data = Vec::new();
        data.extend_from_slice(&[0xAC, 0x40, 0xFF, 0xFF]);
        data.extend_from_slice(&[0x00, 0x00, 0x05]);
        data.extend(std::iter::repeat(0x11u8).take(5));
        assert_eq!(probe_bytes(&data), 7);
    }

    #[test]
    fn probe_ac41_trailing() {
        // 0xAC41 frame: 4-byte payload + 2 trailing bytes.
        let mut data = Vec::new();
        data.extend_from_slice(&[0xAC, 0x41, 0x00, 0x04]);
        data.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        data.extend_from_slice(&[0xEE, 0xFF]);
        assert_eq!(probe_bytes(&data), 7);
    }
}
