//! G.729 raw demuxer - port of `libavformat/g729dec.c` (`ff_g729_demuxer`),
//! FFmpeg release/9.1.
//!
//! A raw G.729 stream has no header. The bit rate (6400 or 8000 bit/s, default
//! 8000) selects the frame size (8 or 10 bytes). Each packet is one frame.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_G729, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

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

/// G.729 raw demuxer (`ff_g729_demuxer`).
#[derive(Debug)]
pub struct G729Demuxer {
    /// `bit_rate` option (default 8000).
    pub bit_rate: i64,
}

impl Default for G729Demuxer {
    fn default() -> Self {
        Self { bit_rate: 8000 }
    }
}

impl G729Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for G729Demuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "g729"
    }

    fn long_name(&self) -> &'static str {
        "G.729 raw format demuxer"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        if self.bit_rate != 0 {
            ctx.bit_rate = self.bit_rate;
        }
        let bit_rate = ctx.bit_rate;
        let block_align = match bit_rate {
            6400 => 8,
            8000 => 10,
            _ => {
                // av_log(s, AV_LOG_ERROR, "Invalid bit_rate value %"PRId64". Only 6400 and 8000 b/s are supported.", s->bit_rate);
                return Err(-22); // AVERROR(EINVAL)
            }
        };

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_G729;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.block_align = block_align;
        st.time_base = set_pts_info(80, st.codecpar.sample_rate);
        ctx.format_name = "g729".to_string();
        ctx.format_long_name = "G.729 raw format demuxer".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let block_align = st.codecpar.block_align;
        if block_align <= 0 {
            return Err(-22);
        }
        let mut pkt = av_get_packet(io, block_align)?;
        pkt.stream_index = 0;
        // pkt->dts = pkt->pts = pkt->pos / st->codecpar->block_align;
        let frame = if block_align != 0 {
            pkt.pos / i64::from(block_align)
        } else {
            0
        };
        pkt.dts = frame;
        pkt.pts = frame;
        pkt.duration = 1;
        pkt.time_base = st.time_base;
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
        assert_eq!(G729Demuxer::new().probe(&[0; 32]), 0);
    }

    #[test]
    fn header_default_8000_and_packets() {
        let file = vec![0xAAu8; 25]; // 2 full frames + 5-byte tail
        let mut demux = G729Demuxer::new();
        let mut ctx = AVFormatContext::new("x.g729");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_G729);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.block_align, 10);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.time_base, AVRational::new(1, 100));
        assert_eq!(ctx.bit_rate, 8000);

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.pos, p0.size(), p0.pts, p0.dts, p0.duration), (0, 10, 0, 0, 1));
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.pos, p1.size(), p1.pts, p1.dts), (10, 10, 1, 1));
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p2.pos, p2.size(), p2.pts, p2.dts), (20, 5, 2, 2));
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn header_6400_bitrate() {
        let mut demux = G729Demuxer { bit_rate: 6400 };
        let mut ctx = AVFormatContext::new("x.g729");
        let mut io = MemoryIo::from_slice(&[0u8; 16]);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.block_align, 8);
        assert_eq!(ctx.bit_rate, 6400);
    }

    #[test]
    fn invalid_bitrate_rejected() {
        let mut demux = G729Demuxer { bit_rate: 7000 };
        let mut ctx = AVFormatContext::new("x.g729");
        let mut io = MemoryIo::from_slice(&[0u8; 16]);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            -22
        );
    }
}
