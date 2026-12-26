//! Raw HEVC video demuxer - port of `libavformat/hevcdec.c`
//! (`ff_hevc_demuxer`), FFmpeg release/9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_HEVC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

// HEVC NAL unit types (libavcodec/hevc/hevc.h)
const HEVC_NAL_VPS: u32 = 32;
const HEVC_NAL_SPS: u32 = 33;
const HEVC_NAL_PPS: u32 = 34;
const HEVC_NAL_BLA_W_LP: u32 = 16;
const HEVC_NAL_BLA_W_RADL: u32 = 17;
const HEVC_NAL_BLA_N_LP: u32 = 18;
const HEVC_NAL_IDR_W_RADL: u32 = 19;
const HEVC_NAL_IDR_N_LP: u32 = 20;
const HEVC_NAL_CRA_NUT: u32 = 21;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `hevc_probe` (libavformat/hevcdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut code: u32 = u32::MAX;
    let mut vps = 0i32;
    let mut sps = 0i32;
    let mut pps = 0i32;
    let mut irap = 0i32;

    let mut i = 0usize;
    while i + 1 < data.len() {
        code = (code << 8) | u32::from(data[i]);
        if (code & 0xffff_ff00) == 0x100 {
            let nal2 = data[i + 1];
            let nal_type = (code & 0x7E) >> 1;

            if (code & 0x81) != 0 {
                // forbidden and reserved zero bits
                return 0;
            }
            if (nal2 & 0xf8) != 0 {
                // reserved zero
                return 0;
            }

            match nal_type {
                HEVC_NAL_VPS => vps += 1,
                HEVC_NAL_SPS => sps += 1,
                HEVC_NAL_PPS => pps += 1,
                HEVC_NAL_BLA_N_LP
                | HEVC_NAL_BLA_W_LP
                | HEVC_NAL_BLA_W_RADL
                | HEVC_NAL_CRA_NUT
                | HEVC_NAL_IDR_N_LP
                | HEVC_NAL_IDR_W_RADL => irap += 1,
                _ => {}
            }
        }
        i += 1;
    }

    if vps > 0 && sps > 0 && pps > 0 && irap > 0 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// Raw HEVC video demuxer (`ff_hevc_demuxer`).
#[derive(Debug)]
pub struct HevcDemuxer {
    pub framerate: AVRational,
}

impl Default for HevcDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl HevcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for HevcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "hevc"
    }

    fn long_name(&self) -> &'static str {
        "raw HEVC video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_HEVC;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "hevc".to_string();
        ctx.format_long_name = "raw HEVC video".to_string();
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

    #[test]
    fn probe_rejects_empty() {
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_rejects_random() {
        assert_eq!(probe_bytes(&[0u8; 64]), 0);
    }
}
