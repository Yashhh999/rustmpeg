//! SBC raw demuxer - port of `libavformat/sbcdec.c` (`ff_sbc_demuxer`),
//! FFmpeg release/9.1.
//!
//! Upstream wires a raw demuxer with no probe:
//! - `read_header = ff_raw_audio_read_header`
//! - `read_packet = ff_raw_read_partial_packet`
//! - `raw_codec_id = AV_CODEC_ID_SBC`
//! - `flags = AVFMT_GENERIC_INDEX`
//!
//! `ff_raw_audio_read_header` creates one audio stream, sets `codec_id = SBC`,
//! marks `need_parsing = AVSTREAM_PARSE_FULL_RAW` (demux.c concern, not
//! modelled here) and leaves timing/format to be parsed from the bitstream.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_SBC, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;

/// Raw SBC demuxer (`ff_sbc_demuxer`).
#[derive(Debug, Default)]
pub struct SbcDemuxer;

impl SbcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for SbcDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "sbc"
    }

    fn long_name(&self) -> &'static str {
        "raw SBC (low-complexity subband codec)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // ff_raw_audio_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_SBC;
        st.start_time = 0;
        // need_parsing = AVSTREAM_PARSE_FULL_RAW is a demux.c consumer concern.
        ctx.format_name = "sbc".to_string();
        ctx.format_long_name = "raw SBC (low-complexity subband codec)".to_string();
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

    #[test]
    fn probe_returns_zero() {
        assert_eq!(SbcDemuxer::new().probe(&[0x9c, 0x00, 0x00]), 0);
    }

    #[test]
    fn header_and_chunked_packets() {
        let mut file = vec![0x9c; 2500];
        let mut demux = SbcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.sbc");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SBC);
        assert_eq!(st.start_time, 0);

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.pos, p0.size(), p0.stream_index), (0, 1024, 0));
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.pos, p1.size()), (1024, 1024));
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p2.pos, p2.size()), (2048, 452));
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );

        // keep file used to avoid warning in some setups
        file.clear();
    }
}
