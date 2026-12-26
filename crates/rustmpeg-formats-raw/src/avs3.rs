use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AVS3, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVPacket, AVRational, AVERROR_EOF};

const RAW_PACKET_SIZE: i32 = 1024;
const AVPROBE_SCORE_EXTENSION: i32 = 50;

const AVS3_SEQ_START_CODE: u32 = 0xB0;
const AVS3_INTRA_PIC_START_CODE: u32 = 0xB3;
const AVS3_UNDEF_START_CODE: u32 = 0xB4;
const AVS3_EXTENSION_START_CODE: u32 = 0xB5;
const AVS3_INTER_PIC_START_CODE: u32 = 0xB6;
const AVS3_VIDEO_EDIT_CODE: u32 = 0xB7;
const AVS3_PROFILE_BASELINE_MAIN: u8 = 0x20;
const AVS3_PROFILE_BASELINE_MAIN10: u8 = 0x22;

fn is_pic(x: u32) -> bool { x == u32::from(AVS3_INTRA_PIC_START_CODE) || x == u32::from(AVS3_INTER_PIC_START_CODE) }

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 { AVRational::new(n, d) } else { AVRational::new(0, 1) }
}

fn find_start_code(data: &[u8], mut i: usize, code: &mut u32) -> usize {
    while i < data.len() {
        *code = ((*code) << 8).wrapping_add(u32::from(data[i]));
        i += 1;
        if (*code & 0xffff_ff00) == 0x0000_0100 {
            return i;
        }
    }
    data.len()
}

/// `avs3video_probe` (libavformat/avs3dec.c).
///
/// Upstream returns MAX only when `av_match_ext(filename, "avs3")` also matches.
/// The probe trait has no filename, so we return `AVPROBE_SCORE_EXTENSION + 1`
/// when the structural checks pass (seq + pic) as a byte-only equivalent.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut code: u32 = 0xffff_ffff;
    let mut pic: i32 = 0;
    let mut seq: i32 = 0;
    let mut slice_pos: u32 = 0;
    let mut ptr: usize = 0;

    while ptr < data.len() {
        ptr = find_start_code(data, ptr, &mut code);
        let state = code & 0xFF;
        if (code & 0x00ff_ff00) == 0x0000_0100 {
            if state < u32::from(AVS3_SEQ_START_CODE) {
                if code < slice_pos {
                    return 0;
                }
                slice_pos = code;
            } else {
                slice_pos = 0;
            }
            if state == u32::from(AVS3_SEQ_START_CODE) {
                seq += 1;
                let Some(&profile) = data.get(ptr) else { return 0; };
                if profile != AVS3_PROFILE_BASELINE_MAIN && profile != AVS3_PROFILE_BASELINE_MAIN10 {
                    return 0;
                }
            } else if is_pic(state) {
                pic += 1;
            } else if state == u32::from(AVS3_UNDEF_START_CODE) || state > u32::from(AVS3_VIDEO_EDIT_CODE) {
                return 0;
            }
        }
    }

    if seq > 0 && pic > 0 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// Raw AVS3-P2/IEEE1857.10 video demuxer (`ff_avs3_demuxer`).
#[derive(Debug)]
pub struct Avs3Demuxer {
    pub framerate: AVRational,
}

impl Default for Avs3Demuxer {
    fn default() -> Self { Self { framerate: AVRational::new(25, 1) } }
}

impl Avs3Demuxer {
    #[must_use]
    pub fn new() -> Self { Self::default() }
}

impl InputFormat for Avs3Demuxer {
    fn probe(&self, data: &[u8]) -> i32 { probe_bytes(data) }
    fn name(&self) -> &'static str { "avs3" }
    fn long_name(&self) -> &'static str { "raw AVS3-P2/IEEE1857.10" }
    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_AVS3;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "avs3".to_string();
        ctx.format_long_name = "raw AVS3-P2/IEEE1857.10".to_string();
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
