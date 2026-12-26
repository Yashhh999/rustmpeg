use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AVS2, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVPacket, AVRational, AVERROR_EOF};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

const AVS2_SEQ_START_CODE: u8 = 0xB0;
const AVS2_PIC_I_START_CODE: u8 = 0xB3;
const AVS2_PIC_GB_START_CODE: u8 = 0xB6;
const AVS2_INTRA_START_CODE: u8 = 0xB2;
const AVS2_INTER_START_CODE: u8 = 0xB5;
const AVS2_SLC_MIN_START_CODE: u8 = 0x00;
const AVS2_SLC_MAX_START_CODE: u8 = 0x8F;
const AVS2_SEQ_END_CODE: u8 = 0xB1;
const AVS2_VIDEO_EDIT_CODE: u8 = 0xB7;
const AVS2_PROFILE_MAIN: u8 = 0x20;
const AVS2_PROFILE_MAIN_10: u8 = 0x22;
const AVS2_PROFILE_HIGH: u8 = 0x30;
const AVS2_PROFILE_HIGH_10: u8 = 0x32;

fn is_seq(x: u8) -> bool { x == AVS2_SEQ_START_CODE }
fn is_end(x: u8) -> bool { x == AVS2_SEQ_END_CODE }
fn is_pic(x: u8) -> bool { x == AVS2_PIC_I_START_CODE || x == AVS2_PIC_GB_START_CODE }
fn is_unit(x: u8) -> bool {
    is_seq(x) || is_end(x) || x == AVS2_INTRA_START_CODE || is_pic(x) || x == AVS2_INTER_START_CODE || x == AVS2_VIDEO_EDIT_CODE
}
fn is_profile(x: u8) -> bool {
    x == AVS2_PROFILE_MAIN || x == AVS2_PROFILE_MAIN_10 || x == AVS2_PROFILE_HIGH || x == AVS2_PROFILE_HIGH_10
}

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

fn rb32(data: &[u8]) -> u32 {
    if data.len() < 4 { return 0; }
    u32::from_be_bytes([data[0], data[1], data[2], data[3]])
}

/// `avs2_probe` (libavformat/avs2dec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 4 || rb32(data) != 0x0000_01B0 {
        return 0;
    }
    let mut code: u32 = 0xffff_ffff;
    let mut hds: usize = 0;
    let mut pic: i32 = 0;
    let mut seq: i32 = 0;
    let mut sqb: Option<usize> = None;
    let mut ptr: usize = 0;
    while ptr < data.len() {
        ptr = find_start_code(data, ptr, &mut code);
        let state = (code & 0xFF) as u8;
        if (code & 0xffff_ff00) == 0x0000_0100 && is_unit(state) {
            if sqb.is_some() && hds == 0 {
                if let Some(sq) = sqb {
                    hds = ptr.saturating_sub(sq);
                }
            }
            if is_seq(state) {
                let Some(&profile) = data.get(ptr) else { return 0; };
                if !is_profile(profile) {
                    return 0;
                }
                sqb = Some(ptr);
                seq += 1;
            } else if is_pic(state) {
                pic += 1;
            } else if is_end(state) {
                break;
            }
        }
    }
    if seq > 0 && hds >= 21 && pic > 0 {
        return AVPROBE_SCORE_EXTENSION + 2; // more than cavs
    }
    0
}

/// Raw AVS2-P2/IEEE1857.4 video demuxer (`ff_avs2_demuxer`).
#[derive(Debug)]
pub struct Avs2Demuxer {
    pub framerate: AVRational,
}

impl Default for Avs2Demuxer {
    fn default() -> Self { Self { framerate: AVRational::new(25, 1) } }
}

impl Avs2Demuxer {
    #[must_use]
    pub fn new() -> Self { Self::default() }
}

impl InputFormat for Avs2Demuxer {
    fn probe(&self, data: &[u8]) -> i32 { probe_bytes(data) }
    fn name(&self) -> &'static str { "avs2" }
    fn long_name(&self) -> &'static str { "raw AVS2-P2/IEEE1857.4" }
    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_AVS2;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "avs2".to_string();
        ctx.format_long_name = "raw AVS2-P2/IEEE1857.4".to_string();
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
