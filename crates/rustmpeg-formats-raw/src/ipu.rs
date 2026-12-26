//! Raw IPU video demuxer - port of `libavformat/ipudec.c` (`ff_ipu_demuxer`),
//! FFmpeg release/9.1.
//!
//! Header (little-endian fields, read sequentially by the demuxer):
//!
//! ```text
//! [0..4)   "ipum" tag
//! [4..8)   (skipped; probe requires != 0)
//! [8..10)  width  (u16)
//! [10..12) height (u16)
//! [12..16) nb_frames / duration (u32)
//! ```
//!
//! `read_header` skips 8 bytes, reads width/height/nb_frames, sets
//! `time_base = 1/25`, and packets are 1024-byte raw chunks
//! (`ff_raw_read_partial_packet`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_IPU, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

fn rb32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn rl32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn rl16(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

const fn mkbetag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    ((a as u32) << 24) | ((b as u32) << 16) | ((c as u32) << 8) | (d as u32)
}

const IPUM: u32 = mkbetag(b'i', b'p', b'u', b'm');

/// `ipu_read_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let Some(tag) = rb32(data, 0) else {
        return 0;
    };
    if tag != IPUM {
        return 0;
    }
    if rl32(data, 4).unwrap_or(0) == 0 {
        return 0;
    }
    if rl16(data, 8).unwrap_or(0) == 0 {
        return 0;
    }
    if rl16(data, 10).unwrap_or(0) == 0 {
        return 0;
    }
    if rl32(data, 12).unwrap_or(0) == 0 {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// Raw IPU video demuxer (`ff_ipu_demuxer`).
#[derive(Debug)]
pub struct IpuDemuxer {
    pub framerate: AVRational,
}

impl Default for IpuDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl IpuDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for IpuDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ipu"
    }

    fn long_name(&self) -> &'static str {
        "raw IPU Video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        avio_skip(io, 8);
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_IPU;
        st.codecpar.width = avio_rl16(io) as i32;
        st.codecpar.height = avio_rl16(io) as i32;
        st.start_time = 0;
        let frames = avio_rl32(io) as i64;
        st.duration = frames;
        st.nb_frames = frames;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL_RAW (demux.c concern).
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 25);

        ctx.format_name = "ipu".to_string();
        ctx.format_long_name = "raw IPU Video".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let pos = io.avio_tell();
        let mut data = vec![0u8; RAW_PACKET_SIZE as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn make_ipu(width: u16, height: u16, frames: u32, payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"ipum");
        v.extend_from_slice(&1u32.to_le_bytes()); // field at +4 (must be != 0)
        v.extend_from_slice(&width.to_le_bytes());
        v.extend_from_slice(&height.to_le_bytes());
        v.extend_from_slice(&frames.to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn probe_valid() {
        let data = make_ipu(320, 240, 10, &[]);
        assert_eq!(probe_bytes(&data), 100);
    }

    #[test]
    fn probe_rejects_bad_tag_or_zero_fields() {
        let mut bad = make_ipu(320, 240, 10, &[]);
        bad[0] = b'X';
        assert_eq!(probe_bytes(&bad), 0);
        let zero_w = make_ipu(0, 240, 10, &[]);
        assert_eq!(probe_bytes(&zero_w), 0);
        let zero_frames = make_ipu(320, 240, 0, &[]);
        assert_eq!(probe_bytes(&zero_frames), 0);
    }

    #[test]
    fn header_and_packets() {
        let payload = vec![0x5Au8; 1500];
        let file = make_ipu(320, 240, 42, &payload);
        let mut demux = IpuDemuxer::new();
        let mut ctx = AVFormatContext::new("x.ipu");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_IPU);
        assert_eq!(st.codecpar.width, 320);
        assert_eq!(st.codecpar.height, 240);
        assert_eq!(st.duration, 42);
        assert_eq!(st.nb_frames, 42);
        assert_eq!(st.start_time, 0);
        assert_eq!(st.time_base, AVRational::new(1, 25));

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.pos, 16);
        assert_eq!(p0.size(), 1024);
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pos, 1040);
        assert_eq!(p1.size(), 476);
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
