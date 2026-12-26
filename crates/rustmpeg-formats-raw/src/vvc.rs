use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VVC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVPacket, AVRational, AVERROR_EOF};

const RAW_PACKET_SIZE: i32 = 1024;
const AVPROBE_SCORE_EXTENSION: i32 = 50;

// VVC NAL unit types (libavcodec/vvc.h)
const VVC_IDR_W_RADL: u32 = 7;
const VVC_IDR_N_LP: u32 = 8;
const VVC_CRA_NUT: u32 = 9;
const VVC_GDR_NUT: u32 = 10;
const VVC_RSV_IRAP_11: u32 = 11;
const VVC_OPI_NUT: u32 = 12;
const VVC_DCI_NUT: u32 = 13;
const VVC_VPS_NUT: u32 = 14;
const VVC_SPS_NUT: u32 = 15;
const VVC_PPS_NUT: u32 = 16;
const VVC_EOS_NUT: u32 = 21;
const VVC_EOB_NUT: u32 = 22;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 { AVRational::new(n, d) } else { AVRational::new(0, 1) }
}

fn check_temporal_id(nuh_temporal_id_plus1: u8, ty: u32) -> bool {
    if nuh_temporal_id_plus1 == 0 {
        return false;
    }
    if nuh_temporal_id_plus1 != 1 {
        if (ty >= VVC_IDR_W_RADL && ty <= VVC_RSV_IRAP_11)
            || ty == VVC_DCI_NUT
            || ty == VVC_OPI_NUT
            || ty == VVC_VPS_NUT
            || ty == VVC_SPS_NUT
            || ty == VVC_EOS_NUT
            || ty == VVC_EOB_NUT
        {
            return false;
        }
    }
    true
}

/// `vvc_probe` (libavformat/vvcdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut code: u32 = 0xffff_ffff;
    let mut sps: i32 = 0;
    let mut pps: i32 = 0;
    let mut irap: i32 = 0;
    let mut valid_pps: i32 = 0;
    let mut valid_irap: i32 = 0;

    let mut i: usize = 0;
    while i + 1 < data.len() {
        code = ((code << 8) + u32::from(data[i])) & 0xffff_ffff;
        if (code & 0x00ff_ff00) == 0x0000_0100 {
            let nal2 = data[i + 1];
            let ty = u32::from((nal2 & 0xF8) >> 3);

            if (code & 0x80) != 0 {
                // forbidden_zero_bit
                return 0;
            }
            if (code & 0x3F) > 55 {
                // nuh_layer_id must be in [0, 55]
                return 0;
            }
            if !check_temporal_id(nal2 & 0x7, ty) {
                return 0;
            }

            match ty {
                VVC_SPS_NUT => sps += 1,
                VVC_PPS_NUT => {
                    pps += 1;
                    if sps > 0 { valid_pps += 1; }
                }
                VVC_IDR_N_LP | VVC_IDR_W_RADL | VVC_CRA_NUT | VVC_GDR_NUT => {
                    irap += 1;
                    if valid_pps > 0 { valid_irap += 1; }
                }
                _ => {}
            }
        }
        i += 1;
    }

    if valid_irap > 0 {
        return AVPROBE_SCORE_EXTENSION + 1; // 1 more than .mpg
    }
    if sps > 0 && pps > 0 && irap > 0 {
        return AVPROBE_SCORE_EXTENSION / 2;
    }
    if sps > 0 || pps > 0 || irap > 0 {
        return AVPROBE_SCORE_EXTENSION / 4;
    }
    0
}

/// Raw H.266/VVC video demuxer (`ff_vvc_demuxer`).
#[derive(Debug)]
pub struct VvcDemuxer {
    pub framerate: AVRational,
}

impl Default for VvcDemuxer {
    fn default() -> Self { Self { framerate: AVRational::new(25, 1) } }
}

impl VvcDemuxer {
    #[must_use]
    pub fn new() -> Self { Self::default() }
}

impl InputFormat for VvcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 { probe_bytes(data) }
    fn name(&self) -> &'static str { "vvc" }
    fn long_name(&self) -> &'static str { "raw H.266/VVC video" }
    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_VVC;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "vvc".to_string();
        ctx.format_long_name = "raw H.266/VVC video".to_string();
        Ok(())
    }
    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        let mut data = vec![0u8; RAW_PACKET_SIZE as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 { return Err(AVERROR_EOF); }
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
    fn probe_rejects_empty() { assert_eq!(probe_bytes(&[]), 0); }
    #[test]
    fn probe_rejects_random() { assert_eq!(probe_bytes(&[0u8; 64]), 0); }
}
