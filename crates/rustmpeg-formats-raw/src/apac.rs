//! raw APAC demuxer - port of `libavformat/apac.c` (`ff_apac_demuxer`,
//! FFmpeg release/9.1).
//!
//! Layout:
//!
//! ```text
//! 0x00  "APAC" u32 unknown "PROF" "NAD "
//! 0x10  u32le chunk_size; skip that many bytes
//!       "PFMT" u32le pfmt_size
//!         u16le unknown
//!         u16le channels (1..=2)
//!         u32le sample_rate (> 0)
//!         u16le unknown
//!         u16le bits_per_coded_sample
//!       padding to pfmt_size (plus the chunk's odd-byte pad)
//!       "PAD " u32 unknown
//!       payload, split into `raw_packet_size` (default 1024) partial reads
//! ```
//!
//! The demuxer sets `AVFMT_NOTIMESTAMPS`: packets carry no `pts`/`dts`/
//! `duration`, only `pos`, `stream_index` and the `raw_packet_size` split
//! from `ff_raw_read_partial_packet`. FFmpeg 9.1 has no APAC muxer.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APAC};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::{avio_rb32, avio_rl16, avio_rl32, avio_skip};

/// `RAW_PACKET_SIZE` (rawdec.c): default for the `raw_packet_size` option.
pub const RAW_PACKET_SIZE: i32 = 1024;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `MKBETAG('A','P','A','C')`.
const MKBETAG_APAC: u32 = u32::from_be_bytes(*b"APAC");
/// `MKBETAG('P','R','O','F')`.
const MKBETAG_PROF: u32 = u32::from_be_bytes(*b"PROF");
/// `MKBETAG('N','A','D',' ')`.
const MKBETAG_NAD: u32 = u32::from_be_bytes(*b"NAD ");
/// `MKBETAG('P','F','M','T')`.
const MKBETAG_PFMT: u32 = u32::from_be_bytes(*b"PFMT");
/// `MKBETAG('P','A','D',' ')`.
const MKBETAG_PAD: u32 = u32::from_be_bytes(*b"PAD ");

/// `apac_probe`: "APAC" at 0, "PROF" at 8, "NAD " at 12 -> AVPROBE_SCORE_MAX.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let byte = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        u32::from(byte(off)) << 24
            | u32::from(byte(off + 1)) << 16
            | u32::from(byte(off + 2)) << 8
            | u32::from(byte(off + 3))
    };

    if rb32(0) == MKBETAG_APAC && rb32(8) == MKBETAG_PROF && rb32(12) == MKBETAG_NAD {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `avpriv_set_pts_info(st, 64, 1, rate)`.
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// raw APAC demuxer (`ff_apac_demuxer`).
#[derive(Debug)]
pub struct ApacDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl Default for ApacDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl ApacDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ApacDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "apac"
    }

    fn long_name(&self) -> &'static str {
        "raw APAC"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 16);
        let chunk_size = avio_rl32(io);
        avio_skip(io, i64::from(chunk_size));
        if avio_rb32(io) != MKBETAG_PFMT {
            return Err(AVERROR_INVALIDDATA);
        }
        let chunk_size = avio_rl32(io);
        let pos = io.avio_tell();
        avio_skip(io, 2);

        ctx.new_stream();
        let st = ctx.streams.last_mut().unwrap();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_APAC;
        st.codecpar.ch_layout.nb_channels = avio_rl16(io) as i32;
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.ch_layout.nb_channels <= 0
            || st.codecpar.ch_layout.nb_channels > 2
            || st.codecpar.sample_rate <= 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 2);
        st.codecpar.bits_per_coded_sample = avio_rl16(io) as i32;
        st.time_base = set_pts_info(1, st.codecpar.sample_rate as u32);

        // avio_skip(pb, (chunk_size + pos) - avio_tell(pb) + (chunk_size & 1));
        let tell = io.avio_tell();
        let skip = i64::from(chunk_size) + pos - tell + i64::from(chunk_size & 1);
        avio_skip(io, skip);
        if avio_rb32(io) != MKBETAG_PAD {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4);

        ctx.format_name = "apac".to_string();
        ctx.format_long_name = "raw APAC".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let size = self.raw_packet_size;
        if size < 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let ret = io.avio_read(&mut data)?;
        if ret == 0 {
            // avio_read_partial() reports AVERROR_EOF when no byte is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(ret);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(prof: &[u8; 4], nad: &[u8; 4]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"APAC");
        v.extend_from_slice(&[0u8; 4]);
        v.extend_from_slice(prof);
        v.extend_from_slice(nad);
        v
    }

    #[test]
    fn probe_magic() {
        assert_eq!(probe_bytes(&header(b"PROF", b"NAD ")), 100);
        assert_eq!(probe_bytes(&header(b"PROX", b"NAD ")), 0);
        assert_eq!(probe_bytes(&header(b"PROF", b"NADX")), 0);
        assert_eq!(probe_bytes(b"APAC\x00\x00\x00\x00PROF"), 0);
        assert_eq!(probe_bytes(b""), 0);
    }
}
