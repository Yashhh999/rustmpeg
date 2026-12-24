//! tri-Ace Audio Container (ACE) demuxer - port of `libavformat/acedec.c`
//! (`ff_ace_demuxer`, FFmpeg release/9.1).
//!
//! Layout (big-endian integers):
//!
//! ```text
//! 0x00  "AAC "
//! 0x40  u32 asc_pos      offset of the ASC header (>= 0x44)
//! asc   "ASC "
//!       +0xec  padding
//!       u32 codec       4 -> 0x60, 5 -> 0x98, other -> 0xC0 block base
//!       u32 nb_channels  1..=8
//!       u32 size        payload byte count (must be non-zero)
//!       u32 rate        sample rate (must be > 0)
//!       16 bytes padding
//!       payload         fixed `block_align` packets (ADPCM/ATRAC3)
//! ```
//!
//! `block_align = base * nb_channels`; the stream duration is
//! `(size / block_align) * 1024` and the 14-byte ATRAC3 extradata mirrors
//! the upstream `AV_WL16` writes (including `2048 * nb_channels`). The
//! demuxer returns `av_get_packet(..., block_align)` packets and leaves
//! `pts`/`dts`/`duration` to `demux.c`. FFmpeg 9.1 has no ACE muxer.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ATRAC3};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::{avio_rb32, avio_skip};
use crate::pcm::av_get_packet;

/// `MKBETAG('A','A','C',' ')`.
const MKBETAG_AAC: u32 = u32::from_be_bytes(*b"AAC ");
/// `MKBETAG('A','S','C',' ')`.
const MKBETAG_ASC: u32 = u32::from_be_bytes(*b"ASC ");
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `ace_probe` (acedec.c).
///
/// The C probe reads from the zero-padded probe buffer; out-of-range reads
/// only matter for the size checks, which reject them.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let byte = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb32 = |off: usize| {
        u32::from(byte(off)) << 24
            | u32::from(byte(off + 1)) << 16
            | u32::from(byte(off + 2)) << 8
            | u32::from(byte(off + 3))
    };

    if rb32(0) != MKBETAG_AAC {
        return 0;
    }
    if data.len() < 0x44 {
        return 0;
    }
    let asc = rb32(0x40);
    // asc < 0x44 || asc > p->buf_size - 4
    if asc < 0x44 || asc as usize > data.len() - 4 {
        return 0;
    }
    if rb32(asc as usize) != MKBETAG_ASC {
        return 0;
    }
    AVPROBE_SCORE_MAX / 2 + 1
}

/// `avpriv_set_pts_info(st, 64, 1, rate)`: reduced time base, left at the
/// stream default when the reduction is not a valid rational.
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// ACE demuxer (`ff_ace_demuxer`).
#[derive(Debug, Default)]
pub struct AceDemuxer;

impl AceDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for AceDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ace"
    }

    fn long_name(&self) -> &'static str {
        "tri-Ace Audio Container"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 0x40);
        let asc_pos = avio_rb32(io);
        if asc_pos < 0x44 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, i64::from(asc_pos - 0x44));
        if avio_rb32(io) != MKBETAG_ASC {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 0xec);

        // int codec = avio_rb32(pb);
        let codec = avio_rb32(io);
        let nb_channels = avio_rb32(io) as i32;
        if nb_channels <= 0 || nb_channels > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = avio_rb32(io);
        if size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rate = avio_rb32(io) as i32;
        if rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 16);

        ctx.new_stream();
        let st = ctx.streams.last_mut().unwrap();
        st.start_time = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = nb_channels;
        st.codecpar.sample_rate = rate;
        let block_base: i32 = if codec == 4 {
            0x60
        } else if codec == 5 {
            0x98
        } else {
            0xC0
        };
        st.codecpar.block_align = block_base * nb_channels;
        // size is uint32_t and block_align is a positive int in C, so the
        // division is unsigned.
        st.duration = i64::from(size / st.codecpar.block_align as u32) * 1024;
        st.codecpar.codec_id = AV_CODEC_ID_ATRAC3;

        let mut extradata = [0u8; 14];
        extradata[0..2].copy_from_slice(&1u16.to_le_bytes());
        let block_size = (2048u32 * nb_channels as u32) as u16;
        extradata[2..4].copy_from_slice(&block_size.to_le_bytes());
        extradata[4..6].copy_from_slice(&0u16.to_le_bytes());
        let joint = u16::from(codec == 4);
        extradata[6..8].copy_from_slice(&joint.to_le_bytes());
        extradata[8..10].copy_from_slice(&joint.to_le_bytes());
        extradata[10..12].copy_from_slice(&1u16.to_le_bytes());
        extradata[12..14].copy_from_slice(&0u16.to_le_bytes());
        st.codecpar.extradata = extradata.to_vec();

        st.time_base = set_pts_info(1, rate as u32);

        ctx.format_name = "ace".to_string();
        ctx.format_long_name = "tri-Ace Audio Container".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22); // AVERROR(EINVAL): C dereferences s->streams[0]
        };
        let block_align = st.codecpar.block_align;
        let time_base = st.time_base;
        let mut pkt = av_get_packet(io, block_align)?;
        pkt.stream_index = 0;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = time_base;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_with(asc_pos: u32, asc: &[u8; 4], len: usize) -> i32 {
        let mut data = vec![0u8; len];
        data[..4].copy_from_slice(b"AAC ");
        if len >= 0x44 {
            data[0x40..0x44].copy_from_slice(&asc_pos.to_be_bytes());
        }
        if (asc_pos as usize) + 4 <= len {
            data[asc_pos as usize..asc_pos as usize + 4].copy_from_slice(asc);
        }
        probe_bytes(&data)
    }

    #[test]
    fn probe_boundaries() {
        assert_eq!(probe_with(0x44, b"ASC ", 0x44 + 4), 51);
        assert_eq!(probe_with(0x44, b"ASC ", 0x44 + 3), 0);
        assert_eq!(probe_with(0x43, b"ASC ", 0x200), 0);
        assert_eq!(probe_with(0x44, b"ASCX", 0x200), 0);
        assert_eq!(probe_bytes(b"AAC "), 0);
        assert_eq!(probe_bytes(b""), 0);
    }
}
