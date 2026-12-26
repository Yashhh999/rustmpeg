//! Raw Dirac demuxer - port of `libavformat/diracdec.c` (`ff_dirac_demuxer`),
//! FFmpeg release/9.1.
//!
//! Upstream wires a raw-video demuxer (`FF_DEF_RAWVIDEO_DEMUXER`):
//! - probe: checks the Dirac parse-info prefix "BBCD" and the next prefix
//! - read_header: `ff_raw_video_read_header` (video stream, `AV_CODEC_ID_DIRAC`,
//!   `need_parsing = FULL_RAW`, default framerate 25/1, time_base 1/1200000)
//! - read_packet: `ff_raw_read_partial_packet` (1024-byte chunks)

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DIRAC, AVMEDIA_TYPE_VIDEO};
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

fn rl32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn rb32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const BBCD: u32 = mktag(b'B', b'B', b'C', b'D');

/// `dirac_probe`: Dirac parse-info prefix.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let Some(head) = rl32(data, 0) else {
        return 0;
    };
    if head != BBCD {
        return 0;
    }
    let Some(size) = rb32(data, 5) else {
        // C reads past end on a zero-padded probe buffer; without padding we
        // cannot confirm the header, so reject conservatively.
        return 0;
    };
    if size < 13 {
        return 0;
    }
    let next = size as usize;
    if (size as u64 + 13) > data.len() as u64 {
        return AVPROBE_SCORE_MAX / 4;
    }
    let Some(next_tag) = rl32(data, next) else {
        return 0;
    };
    if next_tag != BBCD {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// Raw Dirac demuxer (`ff_dirac_demuxer`).
#[derive(Debug)]
pub struct DiracDemuxer {
    pub framerate: AVRational,
}

impl Default for DiracDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl DiracDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DiracDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dirac"
    }

    fn long_name(&self) -> &'static str {
        "raw Dirac"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // ff_raw_video_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_DIRAC;
        // need_parsing = AVSTREAM_PARSE_FULL_RAW is a demux.c consumer concern.
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "dirac".to_string();
        ctx.format_long_name = "raw Dirac".to_string();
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

    fn make_dirac_packet(payload_len: usize) -> Vec<u8> {
        // Minimal parse-info header: 'BBCD' + 0x00 + size(be32) + payload.
        // size is the total unit size including the 13-byte header in Dirac
        // parse info? Upstream probe uses: size = AV_RB32(p->buf+5); checks
        // size < 13 and then compares tag at p->buf + size.
        // So a unit is: [BBCD][parse_code:1][next_parse_offset:4][...]=13 bytes header,
        // and next_parse_offset points to next unit start (i.e. total unit size).
        let total = 13 + payload_len;
        let mut v = Vec::with_capacity(total);
        v.extend_from_slice(b"BBCD");
        v.push(0x00); // parse code
        v.extend_from_slice(&(total as u32).to_be_bytes());
        v.extend_from_slice(&[0u8; 4]); // padding to reach 13 bytes
        v.extend_from_slice(&vec![0xCC; payload_len]);
        assert_eq!(v.len(), total);
        v
    }

    #[test]
    fn probe_valid_two_units() {
        let mut data = make_dirac_packet(16);
        data.extend_from_slice(&make_dirac_packet(8));
        assert_eq!(probe_bytes(&data), 100);
    }

    #[test]
    fn probe_incomplete_second_unit() {
        let mut data = make_dirac_packet(16);
        // second header starts but not fully present
        let mut second = make_dirac_packet(8);
        second.truncate(5);
        data.extend_from_slice(&second);
        // size + 13 > buf_size => score / 4
        assert_eq!(probe_bytes(&data), 25);
    }

    #[test]
    fn probe_rejects_bad_magic() {
        let mut data = make_dirac_packet(0);
        data[0] = b'X';
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn header_and_packets() {
        let mut file = make_dirac_packet(16);
        file.extend_from_slice(&make_dirac_packet(8));
        file.extend(std::iter::repeat(0xAAu8).take(1200));
        let mut demux = DiracDemuxer::new();
        let mut ctx = AVFormatContext::new("x.drc");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DIRAC);
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.pos, 0);
        assert_eq!(p0.size(), 1024);
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pos, 1024);
        assert!(p1.size() > 0);
    }
}
