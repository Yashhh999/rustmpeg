//! Raw MPEG-4 video demuxer - port of `libavformat/m4vdec.c`
//! (`ff_m4v_demuxer`), FFmpeg release/9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPEG4, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

const VOS_STARTCODE: u32 = 0x1B0;
const USER_DATA_STARTCODE: u32 = 0x1B2;
const GOP_STARTCODE: u32 = 0x1B3;
const VISUAL_OBJ_STARTCODE: u32 = 0x1B5;
const VOP_STARTCODE: u32 = 0x1B6;
const SLICE_STARTCODE: u32 = 0x1B7;
const EXT_STARTCODE: u32 = 0x1B8;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `mpeg4video_probe` (libavformat/m4vdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut temp_buffer: u32 = u32::MAX;
    let mut vo = 0i32;
    let mut vol = 0i32;
    let mut vop = 0i32;
    let mut viso = 0i32;
    let mut res = 0i32;
    let mut res_main = 0i32;

    for &b in data {
        temp_buffer = (temp_buffer << 8) | u32::from(b);
        if (temp_buffer & 0xffff_fe00) != 0 {
            continue;
        }
        if temp_buffer < 2 {
            continue;
        }

        if temp_buffer == VOP_STARTCODE {
            vop += 1;
        } else if temp_buffer == VISUAL_OBJ_STARTCODE {
            viso += 1;
        } else if (0x100..0x120).contains(&temp_buffer) {
            vo += 1;
        } else if (0x120..0x130).contains(&temp_buffer) {
            vol += 1;
        } else if temp_buffer == SLICE_STARTCODE || temp_buffer == EXT_STARTCODE {
            res_main += 1;
        } else if !(0x1AF < temp_buffer && temp_buffer < 0x1B7)
            && !(0x1B9 < temp_buffer && temp_buffer < 0x1C4)
        {
            // VOS_STARTCODE(0x1B0)..0x1B6 excluded, 0x1BA..0x1C3 excluded
            // but note VOS/USER_DATA/GOP/VISUAL_OBJ/VOP already handled above?
            // C: else if (!(0x1AF < temp_buffer && temp_buffer < 0x1B7) &&
            //            !(0x1B9 < temp_buffer && temp_buffer < 0x1C4))
            //        res++;
            // This applies to codes not matched by previous branches.
            let _ = (VOS_STARTCODE, USER_DATA_STARTCODE, GOP_STARTCODE);
            res += 1;
        }
    }

    if res_main > 0 && 2 * res_main < vop {
        res += res_main;
    }

    if vop >= viso && vop >= vol && vo >= vol && vol > 0 && res == 0 {
        return if vop + vo > 4 {
            AVPROBE_SCORE_EXTENSION
        } else {
            AVPROBE_SCORE_EXTENSION / 2
        };
    }

    if vop >= viso && vop >= vol && vo >= vol && vol > 0 && vop + vo > 4 {
        return AVPROBE_SCORE_EXTENSION / 10;
    }
    0
}

/// Raw MPEG-4 video demuxer (`ff_m4v_demuxer`).
#[derive(Debug)]
pub struct M4vDemuxer {
    pub framerate: AVRational,
}

impl Default for M4vDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl M4vDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for M4vDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "m4v"
    }

    fn long_name(&self) -> &'static str {
        "raw MPEG-4 video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MPEG4;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "m4v".to_string();
        ctx.format_long_name = "raw MPEG-4 video".to_string();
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
    fn probe_accepts_minimal_vo_vol_vop() {
        // Build a tiny stream: VO(0x100), VOL(0x120), VOS(0x1B0), VISO(0x1B5), VOP(0x1B6) repeated
        let mut d = Vec::new();
        let push_sc = |v: &mut Vec<u8>, sc: u32| {
            v.extend_from_slice(&[0x00, 0x00, 0x01, (sc & 0xff) as u8]);
        };
        push_sc(&mut d, 0x100); // VO
        push_sc(&mut d, 0x120); // VOL
        push_sc(&mut d, 0x1B5); // VISO
        push_sc(&mut d, 0x1B6); // VOP
        push_sc(&mut d, 0x1B6); // VOP
        push_sc(&mut d, 0x1B6); // VOP
        push_sc(&mut d, 0x1B6); // VOP
        push_sc(&mut d, 0x1B6); // VOP
        // Should score well
        assert!(probe_bytes(&d) > 0);
    }
}
