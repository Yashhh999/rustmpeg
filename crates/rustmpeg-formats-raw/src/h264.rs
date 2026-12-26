//! Raw H.264 video demuxer - port of `libavformat/h264dec.c`
//! (`ff_h264_demuxer`), FFmpeg release/9.1.

use rustmpeg_bitstream::golomb::get_ue_golomb_long;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

const MAX_SPS_COUNT: usize = 32;
const MAX_PPS_COUNT: usize = 256;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `h264_probe` (libavformat/h264dec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut code: u32 = u32::MAX;
    let mut sps = 0i32;
    let mut pps = 0i32;
    let mut idr = 0i32;
    let mut res = 0i32;
    let mut sli = 0i32;
    let mut pps_ids = [false; MAX_PPS_COUNT + 1];
    let mut sps_ids = [false; MAX_SPS_COUNT + 1];

    let mut i = 0usize;
    while i + 2 < data.len() {
        code = (code << 8) | u32::from(data[i]);
        if (code & 0xffff_ff00) == 0x100 {
            let ref_idc = ((code >> 5) & 3) as i32;
            let nal_type = (code & 0x1F) as usize;
            // ref_zero table indexed by nal unit type (0..31)
            const REF_ZERO: [i8; 32] = [
                2, 0, 0, 0, 0, -1, 1, -1, -1, 1, 1, 1, 1, -1, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2,
                2, 2, 2, 2, 2, 2, 2,
            ];

            if (code & 0x80) != 0 {
                return 0;
            }
            let rz = REF_ZERO[nal_type];
            if rz == 1 && ref_idc != 0 {
                return 0;
            }
            if rz == -1 && ref_idc == 0 {
                return 0;
            }
            if rz == 2 {
                if !(code == 0x100 && data.get(i + 1) == Some(&0) && data.get(i + 2) == Some(&0)) {
                    res += 1;
                }
            }

            let slice = &data[i + 1..];
            if slice.is_empty() {
                return 0;
            }
            let mut gb = GetBitContext::init_get_bits(slice);

            match nal_type {
                1 | 5 => {
                    // first_mb_in_slice
                    let _ = get_ue_golomb_long(&mut gb);
                    let slice_type = get_ue_golomb_long(&mut gb);
                    if slice_type > 9 {
                        return 0;
                    }
                    let pps_id = get_ue_golomb_long(&mut gb) as usize;
                    if pps_id > MAX_PPS_COUNT {
                        return 0;
                    }
                    if !pps_ids[pps_id] {
                        // no known pps
                    } else if nal_type == 1 {
                        sli += 1;
                    } else {
                        idr += 1;
                    }
                }
                7 => {
                    // profile/constraint/level: 14 bits, then 2 bits (constraint set flags etc)
                    gb.skip_bits(14);
                    if gb.get_bits(2) != 0 {
                        return 0;
                    }
                    gb.skip_bits(8);
                    let sps_id = get_ue_golomb_long(&mut gb) as usize;
                    if sps_id > MAX_SPS_COUNT {
                        return 0;
                    }
                    if sps_id < sps_ids.len() {
                        sps_ids[sps_id] = true;
                    }
                    sps += 1;
                }
                8 => {
                    let pps_id = get_ue_golomb_long(&mut gb) as usize;
                    if pps_id > MAX_PPS_COUNT {
                        return 0;
                    }
                    let sps_id = get_ue_golomb_long(&mut gb) as usize;
                    if sps_id > MAX_SPS_COUNT {
                        return 0;
                    }
                    if !sps_ids[sps_id] {
                        // unknown sps
                    } else {
                        if pps_id < pps_ids.len() {
                            pps_ids[pps_id] = true;
                        }
                        pps += 1;
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }

    if sps > 0 && pps > 0 && (idr > 0 || sli > 3) && res < (sps + pps + idr) {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// Raw H.264 video demuxer (`ff_h264_demuxer`).
#[derive(Debug)]
pub struct H264Demuxer {
    pub framerate: AVRational,
}

impl Default for H264Demuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl H264Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for H264Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "h264"
    }

    fn long_name(&self) -> &'static str {
        "raw H.264 video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "h264".to_string();
        ctx.format_long_name = "raw H.264 video".to_string();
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
