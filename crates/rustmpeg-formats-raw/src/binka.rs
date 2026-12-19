//! Bink Audio demuxer - port of `libavformat/binka.c` (`ff_binka_demuxer`,
//! FFmpeg release/9.1).
//!
//! Two header flavours share one stream layout:
//!
//! ```text
//! "1FCB" (Bink)               "ABEU" (UEBA / Bink 2 variant)
//! u8  version (1 or 2)        u8  version (1)
//! u8  channels                u8  channels
//! u16le sample_rate           u16 skipped
//! u32le duration (samples)     u32le sample_rate
//! 8 bytes skipped             u32le duration (samples)
//! u16le entries               8 bytes skipped
//! entries*2 + 2 bytes skip   u16le entries
//!                            entries*2 + 2 bytes skip
//! ```
//!
//! Packets are `u16 skipped; u16 size; size bytes`. The demuxer returns a
//! packet whose first four bytes are the little-endian size followed by the
//! payload. The UEBA variant marks a packet with size `0xFFFF`: the real size
//! and the sample duration follow and the difference from the DCT block size
//! becomes `AV_PKT_DATA_SKIP_SAMPLES` discard padding. UEBA also carries the
//! one-byte `"2"` extradata.
//!
//! The AVIO `eof_reached` flag is reproduced with `EofTracked`: C only sets
//! it after a read actually hits EOF, while `MemoryIo::avio_eof` is
//! positional.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::demux::av_get_audio_frame_duration2;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::avio_ext::{EofTracked, avio_r8, avio_rl16, avio_rl32, avio_skip};

/// `AV_PKT_DATA_SKIP_SAMPLES` (libavcodec/packet.h, 9.1 enum value).
const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `binka_probe` magic `MKBETAG('1','F','C','B')` compared against `AV_RB32`.
const BINK_TAG_BE: [u8; 4] = *b"1FCB";
/// `MKBETAG('U','E','B','A')` compared against `AV_RL32`.
const UEBA_TAG_LE: [u8; 4] = *b"ABEU";

/// `binka_probe` (binka.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if [b(0), b(1), b(2), b(3)] == BINK_TAG_BE && (b(4) == 1 || b(4) == 2) {
        return AVPROBE_SCORE_MAX;
    }
    let u32le = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    if [b(0), b(1), b(2), b(3)] == UEBA_TAG_LE
        && b(4) == 1
        && (b(5) == 1 || b(5) == 2)
        && u32le(8) != 0
    {
        return AVPROBE_SCORE_MAX;
    }
    0
}

/// `avpriv_set_pts_info`: reduce `num/den` bounded by `INT_MAX`; invalid
/// values leave the stream time base unchanged.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n as i32, d as i32);
    }
}

/// `ffio_read_size` (aviobuf.c, 9.1): a short read or EOF becomes
/// `AVERROR_INVALIDDATA`, other errors pass through.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len() as i32;
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == size as usize {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// Bink Audio demuxer (`ff_binka_demuxer`).
#[derive(Debug, Default)]
pub struct BinkaDemuxer {
    /// `BinkaDemuxContext.is_ueba`.
    is_ueba: bool,
    /// C `AVIOContext.eof_reached`, carried across packets.
    eof: bool,
}

impl BinkaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for BinkaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "binka"
    }

    fn long_name(&self) -> &'static str {
        "Bink Audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // st = avformat_new_stream(s, NULL)
        let st = ctx.new_stream();

        // avio_rl32(pb) == MKBETAG('U','E','B','A'): the file magic is the
        // four bytes "ABEU" (MKBETAG is the byte-reversed MKTAG).
        self.is_ueba = avio_rl32(io) == mktag(b'A', b'B', b'E', b'U') as u32;
        avio_skip(io, 1);

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_BINKAUDIO_DCT;
        st.codecpar.ch_layout.nb_channels = avio_r8(io) as i32;
        if self.is_ueba {
            avio_skip(io, 2);
            st.codecpar.sample_rate = avio_rl32(io) as i32;
            if st.codecpar.sample_rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            st.codecpar.sample_rate = avio_rl16(io) as i32;
        }
        st.duration = i64::from(avio_rl32(io));

        avio_skip(io, 8);
        let entries = avio_rl16(io) as i32;
        avio_skip(io, i64::from(entries * 2 + 2));

        let rate = st.codecpar.sample_rate;
        set_pts_info(st, 1, rate as u32);
        st.pts_wrap_bits = 64;

        if self.is_ueba {
            // ff_alloc_extradata(st->codecpar, 1); extradata[0] = '2';
            st.codecpar.extradata = vec![b'2'];
        }

        ctx.format_name = "binka".to_string();
        ctx.format_long_name = "Bink Audio".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tr = EofTracked::new(io, &mut self.eof);
        let pos = tr.avio_tell();
        avio_skip(&mut tr, 2);

        if tr.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let mut pkt_size = avio_rl16(&mut tr) as i32;
        if pkt_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let duration: i64;
        let mut discard_padding = 0i32;
        if self.is_ueba && pkt_size == 0xFFFF {
            pkt_size = avio_rl16(&mut tr) as i32;
            duration = i64::from(avio_rl16(&mut tr));
            if duration > 0 {
                // Match the decoded DCT block size, excluding overlap.
                let sr = ctx.streams[0].codecpar.sample_rate;
                let frame_samples = if sr < 22050 {
                    480
                } else if sr < 44100 {
                    960
                } else {
                    1920
                };
                discard_padding = (frame_samples - duration as i32).max(0);
            }
        } else {
            duration = i64::from(av_get_audio_frame_duration2(&ctx.streams[0].codecpar, 0));
        }

        let mut data = vec![0u8; pkt_size as usize + 4];
        ffio_read_size(&mut tr, &mut data[4..])?;
        data[0..4].copy_from_slice(&(pkt_size as u32).to_le_bytes());

        let mut pkt = AVPacket::new(&data);
        if discard_padding != 0 {
            // av_packet_new_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES, 10):
            // u32le start skip (0), u32le end skip, u8 reasons.
            let mut sd = vec![0u8; 10];
            sd[4..8].copy_from_slice(&(discard_padding as u32).to_le_bytes());
            pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES, sd));
        }
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.duration = duration;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = ctx.streams[0].time_base;
        Ok(pkt)
    }
}
