//! Raw Chinese AVS (AVS1) video demuxer - port of `libavformat/cavsvideodec.c`
//! (`ff_cavsvideo_demuxer`), FFmpeg release/9.1.
//!
//! Upstream wires a raw-video demuxer (`FF_DEF_RAWVIDEO_DEMUXER`):
//! - probe: scans start codes and validates profile/sequence/picture structure
//! - read_header: `ff_raw_video_read_header` (video stream, `AV_CODEC_ID_CAVS`,
//!   `need_parsing = FULL_RAW`, default framerate 25/1, time_base 1/1200000)
//! - read_packet: `ff_raw_read_partial_packet` (1024-byte chunks)

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_CAVS, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

const CAVS_SEQ_START_CODE: u32 = 0x0000_01b0;
const CAVS_PIC_I_START_CODE: u32 = 0x0000_01b3;
const CAVS_UNDEF_START_CODE: u32 = 0x0000_01b4;
const CAVS_PIC_PB_START_CODE: u32 = 0x0000_01b6;
const CAVS_VIDEO_EDIT_CODE: u32 = 0x0000_01b7;
const CAVS_PROFILE_JIZHUN: u8 = 0x20; // AVS1 P2
const CAVS_PROFILE_GUANGDIAN: u8 = 0x48; // AVS1 P16/AVS+

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// Minimal start-code scanner mirroring `avpriv_find_start_code`'s observable
/// effect for probe: advances through `data` until a 00 00 01 xx code is found,
/// updates `code` to that 32-bit value and returns the index of the next byte.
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

/// `cavsvideo_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut code: u32 = 0xffff_ffff;
    let mut pic: i32 = 0;
    let mut seq: i32 = 0;
    let mut slice_pos: u32 = 0;
    let mut ptr: usize = 0;

    while ptr < data.len() {
        ptr = find_start_code(data, ptr, &mut code);
        if (code & 0xffff_ff00) == 0x0000_0100 {
            if code < CAVS_SEQ_START_CODE {
                // slices have to be consecutive
                if code < slice_pos {
                    return 0;
                }
                slice_pos = code;
            } else {
                slice_pos = 0;
            }
            if code == CAVS_SEQ_START_CODE {
                seq += 1;
                // check for the only currently supported profile
                let Some(&profile) = data.get(ptr) else {
                    return 0;
                };
                if profile != CAVS_PROFILE_JIZHUN && profile != CAVS_PROFILE_GUANGDIAN {
                    return 0;
                }
            } else if code == CAVS_PIC_I_START_CODE || code == CAVS_PIC_PB_START_CODE {
                pic += 1;
            } else if code == CAVS_UNDEF_START_CODE || code > CAVS_VIDEO_EDIT_CODE {
                return 0;
            }
        }
    }
    if seq > 0 && seq * 9 <= pic * 10 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// Raw Chinese AVS video demuxer (`ff_cavsvideo_demuxer`).
#[derive(Debug)]
pub struct CavsVideoDemuxer {
    pub framerate: AVRational,
}

impl Default for CavsVideoDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl CavsVideoDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for CavsVideoDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "cavsvideo"
    }

    fn long_name(&self) -> &'static str {
        "raw Chinese AVS (Audio Video Standard) video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // ff_raw_video_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_CAVS;
        // need_parsing = AVSTREAM_PARSE_FULL_RAW is a demux.c consumer concern.
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "cavsvideo".to_string();
        ctx.format_long_name = "raw Chinese AVS (Audio Video Standard) video".to_string();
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

    fn push_start(buf: &mut Vec<u8>, code: u32) {
        buf.extend_from_slice(&code.to_be_bytes());
    }

    #[test]
    fn probe_accepts_seq_and_pictures() {
        let mut data = Vec::new();
        push_start(&mut data, CAVS_SEQ_START_CODE);
        data.push(CAVS_PROFILE_JIZHUN);
        data.extend_from_slice(&[0; 8]);
        // 1 seq, 1 pic => 9 <= 10
        push_start(&mut data, CAVS_PIC_I_START_CODE);
        data.extend_from_slice(&[0; 4]);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn probe_rejects_bad_profile() {
        let mut data = Vec::new();
        push_start(&mut data, CAVS_SEQ_START_CODE);
        data.push(0x00); // unsupported profile
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn probe_rejects_non_consecutive_slice() {
        let mut data = Vec::new();
        push_start(&mut data, 0x0000_0102); // slice 2
        push_start(&mut data, 0x0000_0101); // slice 1 goes backwards
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn header_and_packet() {
        let mut file = Vec::new();
        push_start(&mut file, CAVS_SEQ_START_CODE);
        file.push(CAVS_PROFILE_JIZHUN);
        push_start(&mut file, CAVS_PIC_I_START_CODE);
        file.extend(std::iter::repeat(0u8).take(2048));
        let mut demux = CavsVideoDemuxer::new();
        let mut ctx = AVFormatContext::new("x.avs");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_CAVS);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.pos, 0);
        assert_eq!(p0.size(), 1024);
    }
}
