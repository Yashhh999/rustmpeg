//! Raw VC-1 video demuxer - port of `libavformat/vc1dec.c`
//! (`ff_vc1_demuxer`), FFmpeg release/9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VC1, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

// VC-1 start codes (libavcodec/vc1_common.h)
const VC1_CODE_SLICE: u32 = 0x0000_010B;
const VC1_CODE_FIELD: u32 = 0x0000_010C;
const VC1_CODE_FRAME: u32 = 0x0000_010D;
const VC1_CODE_ENTRYPOINT: u32 = 0x0000_010E;
const VC1_CODE_SEQHDR: u32 = 0x0000_010F;

const PROFILE_ADVANCED: u8 = 3;

fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

fn rb32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// `vc1_probe` (libavformat/vc1dec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut seq = 0i32;
    let mut entry = 0i32;
    let mut invalid = 0i32;
    let mut frame = 0i32;
    let mut i: usize = 0;

    // C loops to buf_size + 5 and reads with padding; we bound safely.
    while i + 4 <= data.len() {
        let Some(code) = rb32(data, i) else { break };
        if (code & 0xffff_ffe0) == 0x100 {
            let code_type = code & 0x11f;
            i += 4;
            match code_type {
                VC1_CODE_SEQHDR => {
                    let Some(b) = data.get(i).copied() else {
                        seq = 0;
                        invalid += 1;
                        continue;
                    };
                    let profile = (b & 0xc0) >> 6;
                    if profile != PROFILE_ADVANCED {
                        seq = 0;
                        invalid += 1;
                        continue;
                    }
                    let level = (b & 0x38) >> 3;
                    if level >= 5 {
                        seq = 0;
                        invalid += 1;
                        continue;
                    }
                    let chromaformat = (b & 0x6) >> 1;
                    if chromaformat != 1 {
                        seq = 0;
                        invalid += 1;
                        continue;
                    }
                    seq += 1;
                    i += 6;
                }
                VC1_CODE_ENTRYPOINT => {
                    if seq == 0 {
                        invalid += 1;
                        continue;
                    }
                    entry += 1;
                    i += 2;
                }
                VC1_CODE_FRAME | VC1_CODE_FIELD | VC1_CODE_SLICE => {
                    if seq > 0 && entry > 0 {
                        frame += 1;
                    }
                }
                _ => {}
            }
        } else {
            i += 1;
        }
    }

    if frame > 1 && (frame >> 1) > invalid {
        return AVPROBE_SCORE_EXTENSION / 2 + 1;
    }
    if frame >= 1 {
        return AVPROBE_SCORE_EXTENSION / 4;
    }
    0
}

/// Raw VC-1 demuxer (`ff_vc1_demuxer`).
#[derive(Debug)]
pub struct Vc1Demuxer {
    pub framerate: AVRational,
}

impl Default for Vc1Demuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
        }
    }
}

impl Vc1Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for Vc1Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vc1"
    }

    fn long_name(&self) -> &'static str {
        "raw VC-1"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_VC1;
        st.avg_frame_rate = self.framerate;
        st.codecpar.framerate = self.framerate;
        st.time_base = set_pts_info(1, 1_200_000);
        ctx.format_name = "vc1".to_string();
        ctx.format_long_name = "raw VC-1".to_string();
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
