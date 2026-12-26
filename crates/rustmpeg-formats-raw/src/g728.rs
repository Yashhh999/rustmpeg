//! G.728 raw demuxer - port of `libavformat/g728dec.c` (`ff_g728_demuxer`),
//! FFmpeg release/9.1.
//!
//! A raw G.728 stream has no container header. `read_header` publishes the
//! fixed audio parameters (8000 Hz mono, 16000 bit/s, block_align 5) and
//! `read_packet` reads 1020-byte chunks (a multiple of the 5-byte G.728 frame,
//! sized like `RAW_PACKET_SIZE`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_G728, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, av_reduce, pkt_flag};

use crate::pcm::av_get_packet;

/// `ff_g728_demuxer` packet size (g728dec.c): 1020 bytes, divisible by 5.
const G728_PACKET_SIZE: i32 = 1020;

/// `avpriv_set_pts_info()`: reduced time base, kept at the stream default 0/1
/// when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// Raw G.728 demuxer (`ff_g728_demuxer`).
#[derive(Debug, Default)]
pub struct G728Demuxer;

impl G728Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for G728Demuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "g728"
    }

    fn long_name(&self) -> &'static str {
        "raw G.728"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_G728;
        st.codecpar.sample_rate = 8000;
        st.codecpar.bit_rate = 16000;
        st.codecpar.block_align = 5;
        st.codecpar.ch_layout.nb_channels = 1;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);
        ctx.format_name = "g728".to_string();
        ctx.format_long_name = "raw G.728".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, G728_PACKET_SIZE)?;
        // pkt->flags &= ~AV_PKT_FLAG_CORRUPT;
        pkt.flags &= !pkt_flag::CORRUPT;
        // pkt->duration = (pkt->size / 5) * 20;
        pkt.duration = (pkt.size() / 5) as i64 * 20;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVERROR_EOF;

    #[test]
    fn probe_returns_zero() {
        assert_eq!(G728Demuxer::new().probe(&[0; 64]), 0);
    }

    #[test]
    fn header_and_packet_duration() {
        // Two full 1020-byte chunks worth of data (408 frames = 8160 samples).
        let mut file = vec![0x11u8; 2040];
        // and a short tail of 10 bytes (2 frames).
        file.extend_from_slice(&[0x22u8; 10]);

        let mut demux = G728Demuxer::new();
        let mut ctx = AVFormatContext::new("x.g728");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_G728);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.bit_rate, 16000);
        assert_eq!(st.codecpar.block_align, 5);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.time_base, AVRational::new(1, 8000));

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.size(), 1020);
        assert_eq!(p0.duration, 204 * 20);
        assert_eq!(p0.flags & pkt_flag::CORRUPT, 0);

        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.size(), 1020);
        assert_eq!(p1.duration, 204 * 20);

        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.size(), 10);
        // Upstream clears CORRUPT unconditionally, even on a short read.
        assert_eq!(p2.flags & pkt_flag::CORRUPT, 0);
        assert_eq!(p2.duration, 2 * 20);

        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
