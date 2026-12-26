//! Raw DNxHD (SMPTE VC-3) demuxer - port of `libavformat/dnxhddec.c`
//! (`ff_dnxhd_demuxer`), FFmpeg release/9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DNXHD, AVMEDIA_TYPE_VIDEO};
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

fn rb16(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off + 2)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn rb32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// `DNXHD_HEADER_INITIAL` (libavcodec/dnxhddata.h).
const DNXHD_HEADER_INITIAL: u64 = 0x0000_0280_0100;
/// `DNXHD_HEADER_444` (libavcodec/dnxhddata.h).
const DNXHD_HEADER_444: u64 = 0x0000_0280_0200;

/// `ff_dnxhd_check_header_prefix_hr()` (libavcodec/dnxhddata.h).
fn check_header_prefix_hr(prefix: u64) -> u64 {
    let data_offset = prefix >> 16;
    if (prefix & 0xFFFF_0000_FFFF) == 0x0300
        && data_offset >= 0x0280
        && data_offset <= 0x2170
        && (data_offset & 3) == 0
    {
        prefix
    } else {
        0
    }
}

/// `ff_dnxhd_check_header_prefix()` (libavcodec/dnxhddata.h).
fn check_header_prefix(prefix: u64) -> u64 {
    if prefix == DNXHD_HEADER_INITIAL || prefix == DNXHD_HEADER_444 {
        return prefix;
    }
    check_header_prefix_hr(prefix)
}

/// `ff_dnxhd_parse_header_prefix()` (libavcodec/dnxhddata.h).
fn parse_header_prefix(buf: &[u8]) -> Option<u64> {
    if buf.len() < 5 {
        return None;
    }
    let prefix = ((rb32(buf, 0)? as u64) << 16) | ((buf[4] as u64) << 8);
    Some(check_header_prefix(prefix))
}

/// `dnxhd_probe` (libavformat/dnxhddec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 0x2c {
        return 0;
    }
    if parse_header_prefix(data).unwrap_or(0) == 0 {
        return 0;
    }
    let Some(h) = rb16(data, 0x18) else { return 0; };
    let Some(w) = rb16(data, 0x1a) else { return 0; };
    if w == 0 || h == 0 {
        return 0;
    }
    let Some(compression_id) = rb32(data, 0x28) else {
        return 0;
    };
    if !(1235..=1260).contains(&compression_id) && !(1270..=1274).contains(&compression_id) {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// Raw DNxHD demuxer (`ff_dnxhd_demuxer`).
#[derive(Debug)]
pub struct DnxhdDemuxer {
    pub framerate: AVRational,
}

impl Default for DnxhdDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl DnxhdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DnxhdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dnxhd"
    }

    fn long_name(&self) -> &'static str {
        "raw DNxHD (SMPTE VC-3)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_DNXHD;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "dnxhd".to_string();
        ctx.format_long_name = "raw DNxHD (SMPTE VC-3)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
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

    fn make_dnxhd_frame(cid: u32, w: u16, h: u16) -> Vec<u8> {
        // Minimal DNxHD header prefix: 00 00 02 80 01 00 ...
        let mut v = vec![0u8; 0x2c + 16];
        // prefix: DNXHD_HEADER_INITIAL = 0x000002800100
        v[0] = 0x00;
        v[1] = 0x00;
        v[2] = 0x02;
        v[3] = 0x80;
        v[4] = 0x01;
        // height at 0x18, width at 0x1a
        v[0x18] = (h >> 8) as u8;
        v[0x19] = (h & 0xff) as u8;
        v[0x1a] = (w >> 8) as u8;
        v[0x1b] = (w & 0xff) as u8;
        // compression id at 0x28
        v[0x28..0x2c].copy_from_slice(&cid.to_be_bytes());
        v
    }

    #[test]
    fn probe_valid() {
        let data = make_dnxhd_frame(1235, 1920, 1080);
        assert_eq!(probe_bytes(&data), 100);
    }

    #[test]
    fn probe_rejects_bad_prefix() {
        let mut data = make_dnxhd_frame(1235, 1920, 1080);
        data[0] = 0xFF;
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn probe_rejects_bad_cid() {
        let data = make_dnxhd_frame(1, 1920, 1080);
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn header_and_packet() {
        let mut file = make_dnxhd_frame(1237, 1920, 1080);
        file.extend(std::iter::repeat(0xAAu8).take(1200));
        let mut demux = DnxhdDemuxer::new();
        let mut ctx = AVFormatContext::new("x.dnxhd");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DNXHD);
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.pos, 0);
        assert_eq!(p0.size(), 1024);
    }
}
