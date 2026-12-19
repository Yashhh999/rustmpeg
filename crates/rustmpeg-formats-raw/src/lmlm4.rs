//! Linux Media Labs MPEG-4 demuxer - port of `libavformat/lmlm4.c`
//! (`ff_lmlm4_demuxer`, `FFmpeg` release/9.1).
//!
//! Stream layout: a sequence of 512-byte aligned blocks, each
//!
//! ```text
//! [0..2)   channel number
//! [2..4)   frame type: 0 = I, 1 = P, 2 = B, 3 = invalid, 4 = MPEG-1 layer 2
//! [4..8)   packet size (including this 8-byte header)
//! [8..)    payload
//!          padding to the next 512-byte boundary
//! ```
//!
//! The header always creates two streams: MPEG-4 video (time base
//! `1001/30000`) and MPEG-2 audio (default time base `0/1`). Both are marked
//! `AVSTREAM_PARSE_HEADERS` upstream; parser setup lives in demux.c and is not
//! part of the demuxer port.
//!
//! There is no lmlm4 muxer in `FFmpeg` 9.1: fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::avio_ext::{avio_rb16, avio_rb32, avio_skip};
use crate::pcm::av_get_packet;

const LMLM4_I_FRAME: u32 = 0x00;
const LMLM4_P_FRAME: u32 = 0x01;
const LMLM4_B_FRAME: u32 = 0x02;
const LMLM4_INVALID: u32 = 0x03;
const LMLM4_MPEG1L2: u32 = 0x04;

const LMLM4_MAX_PACKET_SIZE: u32 = 1024 * 1024;

/// `AVPROBE_SCORE_MAX / 3`.
const PROBE_SCORE_MPEG1L2: i32 = 100 / 3;
/// `AVPROBE_SCORE_MAX / 5`.
const PROBE_SCORE_PES: i32 = 100 / 5;

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base, kept at the
/// stream default `0/1` when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `lmlm4_probe`: a zero channel number, a supported frame type, a plausible
/// packet size, and a PES start code (video) or MPEG audio sync word (audio).
///
/// The C probe buffer is zero-padded, so short inputs read as zeros.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    let rb16 = |off: usize| (b(off) << 8) | b(off + 1);
    let rb24 = |off: usize| (b(off) << 16) | (b(off + 1) << 8) | b(off + 2);
    let rb32 = |off: usize| (rb16(off) << 16) | rb16(off + 2);

    let frame_type = rb16(2);
    let packet_size = rb32(4);

    if rb16(0) == 0
        && frame_type <= LMLM4_MPEG1L2
        && packet_size != 0
        && frame_type != LMLM4_INVALID
        && packet_size <= LMLM4_MAX_PACKET_SIZE
    {
        if frame_type == LMLM4_MPEG1L2 {
            if (rb16(8) & 0xfffe) != 0xfffc {
                return 0;
            }
            return PROBE_SCORE_MPEG1L2;
        } else if rb24(8) == 0x00_00_01 {
            return PROBE_SCORE_PES;
        }
    }
    0
}

/// Linux Media Labs MPEG-4 demuxer (`ff_lmlm4_demuxer`).
#[derive(Debug, Default)]
pub struct Lmlm4Demuxer;

impl Lmlm4Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for Lmlm4Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "lmlm4"
    }

    fn long_name(&self) -> &'static str {
        "raw lmlm4"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MPEG4;
        st.time_base = set_pts_info(1001, 30000);
        st.pts_wrap_bits = 64;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP2;
        // avpriv_set_pts_info is not called for the audio stream.

        ctx.format_name = "lmlm4".to_string();
        ctx.format_long_name = "raw lmlm4".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        avio_rb16(io); // channel number
        let frame_type = avio_rb16(io);
        let packet_size = avio_rb32(io);
        let padding = 0u32.wrapping_sub(packet_size) & 511;

        if frame_type > LMLM4_MPEG1L2 || frame_type == LMLM4_INVALID {
            return Err(AVERROR_INVALIDDATA);
        }
        if packet_size > LMLM4_MAX_PACKET_SIZE || packet_size <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let frame_size = (packet_size - 8) as i32;
        let mut pkt = match av_get_packet(io, frame_size) {
            Ok(pkt) => pkt,
            // av_get_packet() returns 0 (not AVERROR_EOF) when nothing was
            // read; the demuxer turns that into AVERROR_INVALIDDATA.
            Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        };
        avio_skip(io, i64::from(padding));

        match frame_type {
            LMLM4_I_FRAME => {
                pkt.flags = pkt_flag::KEY;
                pkt.stream_index = 0;
            }
            LMLM4_P_FRAME | LMLM4_B_FRAME => pkt.stream_index = 0,
            LMLM4_MPEG1L2 => pkt.stream_index = 1,
            _ => {}
        }

        Ok(pkt)
    }
}
