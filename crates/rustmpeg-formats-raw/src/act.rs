//! ACT Voice demuxer - port of `libavformat/act.c` (`ff_act_demuxer`,
//! FFmpeg release/9.1).
//!
//! ACT is a RIFF/WAVE file around 8 kHz G.729 frames:
//!
//! ```text
//! 0    "RIFF" u32 size "WAVE" "fmt " u32 16
//! 20   WAVEFORMATEX (parsed by ff_get_wav_header)
//! ...  audio data from offset 512
//! 256  u8 0x84 (probe marker)
//! 257  u16le msec
//! 259  u8    sec
//! 260  u32le min
//! ```
//!
//! `read_header` requires a sample rate of 8000, forces one channel and the
//! G.729 codec with `frame_size = 80`, and derives the stream duration
//! (time base 1/100) from the msec/sec/min fields:
//! `av_rescale(1000*(min*60+sec)+msec, sample_rate, 1000*frame_size)`.
//!
//! Packets are 10-byte G.729 frames reordered from 10-byte blocks read out of
//! 512-byte chunks. The chunk bookkeeping is observable: the 52nd read of a
//! chunk straddles the boundary and `avio_skip(bytes_left_in_chunk)` seeks
//! *back* by the 8 bytes already consumed from the next chunk.
//!
//! The WAV header parser is `dxa::get_wav_header`, the literal port of
//! `ff_get_wav_header` (riffdec.c) already used by the DXA demuxer.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_rescale, mktag};

use crate::avio_ext::{avio_r8, avio_rl16, avio_rl32, avio_skip};
use crate::dxa::get_wav_header;

/// `CHUNK_SIZE` (act.c): bytes per interleaving chunk.
const CHUNK_SIZE: i32 = 512;

/// `read_header`'s supported sample rate.
const ACT_SAMPLE_RATE: i32 = 8000;

/// `act_probe` (act.c).
///
/// The C probe buffer is zero-padded, so reads past `data` see 0; the
/// `buf_size` check mirrors `p->buf_size`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);
    if rl32(0) != mktag(b'R', b'I', b'F', b'F') as u32
        || rl32(8) != mktag(b'W', b'A', b'V', b'E') as u32
        || rl32(16) != 16
    {
        return 0;
    }
    if data.len() < 512 {
        return 0;
    }
    if (44..256).any(|i| b(i) != 0) {
        return 0;
    }
    if b(256) != 0x84 {
        return 0;
    }
    if (264..512).any(|i| b(i) != 0) {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// `ffio_read_size` (aviobuf.c, 9.1): a short read or EOF becomes
/// `AVERROR_INVALIDDATA`, other errors pass through.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    let mut filled = 0usize;
    while filled < size {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e == rustmpeg_util::AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    if filled == size {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// ACT Voice demuxer (`ff_act_demuxer`).
#[derive(Debug)]
pub struct ActDemuxer {
    /// `ACTContext.bytes_left_in_chunk`.
    bytes_left_in_chunk: i32,
    /// `ACTContext.audio_buffer` (22 bytes).
    audio_buffer: [u8; 22],
    /// `ACTContext.second_packet`.
    second_packet: bool,
}

impl Default for ActDemuxer {
    fn default() -> Self {
        Self {
            bytes_left_in_chunk: CHUNK_SIZE,
            audio_buffer: [0; 22],
            second_packet: false,
        }
    }
}

impl ActDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ActDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "act"
    }

    fn long_name(&self) -> &'static str {
        "ACT Voice file format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // st = avformat_new_stream(s, NULL)
        let st = ctx.new_stream();

        avio_skip(io, 16);
        let size = avio_rl32(io) as i32;
        get_wav_header(io, &mut st.codecpar, size)?;

        if st.codecpar.sample_rate != ACT_SAMPLE_RATE {
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.frame_size = 80;
        st.codecpar.ch_layout.nb_channels = 1;
        // avpriv_set_pts_info(st, 64, 1, 100)
        st.time_base = AVRational::new(1, 100);
        st.pts_wrap_bits = 64;

        st.codecpar.codec_id = AV_CODEC_ID_G729;

        // The C code ignores the seek results.
        let _ = io.avio_seek(257, 0);
        let msec = avio_rl16(io) as i32;
        let sec = avio_r8(io) as i32;
        let min = avio_rl32(io) as i32;

        // C int arithmetic (wrapping on overflow like the C build).
        let ms = 1000i32
            .wrapping_mul(min.wrapping_mul(60).wrapping_add(sec))
            .wrapping_add(msec);
        st.duration = av_rescale(
            i64::from(ms),
            i64::from(st.codecpar.sample_rate),
            1000 * 80,
        );

        self.bytes_left_in_chunk = CHUNK_SIZE;
        let _ = io.avio_seek(512, 0);

        ctx.format_name = "act".to_string();
        ctx.format_long_name = "ACT Voice file format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let sample_rate = ctx.streams[0].codecpar.sample_rate;
        let frame_size = if sample_rate == 8000 { 10 } else { 22 };
        let pkt_size = if sample_rate == 8000 { 10 } else { 11 };
        let mut data = vec![0u8; pkt_size as usize];

        if sample_rate == 4400 && !self.second_packet {
            ffio_read_size(io, &mut self.audio_buffer[..frame_size as usize])?;
            let ab = &self.audio_buffer;
            data[0] = ab[11];
            data[1] = ab[0];
            data[2] = ab[12];
            data[3] = ab[1];
            data[4] = ab[13];
            data[5] = ab[2];
            data[6] = ab[14];
            data[7] = ab[3];
            data[8] = ab[15];
            data[9] = ab[4];
            data[10] = ab[16];
            self.second_packet = true;
        } else if sample_rate == 4400 && self.second_packet {
            let ab = &self.audio_buffer;
            data[0] = ab[5];
            data[1] = ab[17];
            data[2] = ab[6];
            data[3] = ab[18];
            data[4] = ab[7];
            data[5] = ab[19];
            data[6] = ab[8];
            data[7] = ab[20];
            data[8] = ab[9];
            data[9] = ab[21];
            data[10] = ab[10];
            self.second_packet = false;
        } else {
            // 8000 Hz: 10-byte G.729 frames.
            ffio_read_size(io, &mut self.audio_buffer[..frame_size as usize])?;
            let ab = &self.audio_buffer;
            data[0] = ab[5];
            data[1] = ab[0];
            data[2] = ab[6];
            data[3] = ab[1];
            data[4] = ab[7];
            data[5] = ab[2];
            data[6] = ab[8];
            data[7] = ab[3];
            data[8] = ab[9];
            data[9] = ab[4];
        }

        self.bytes_left_in_chunk -= frame_size;

        if self.bytes_left_in_chunk < frame_size {
            // Negative when the read straddled the chunk boundary: the skip
            // seeks back, so the next packet re-reads those bytes.
            avio_skip(io, i64::from(self.bytes_left_in_chunk));
            self.bytes_left_in_chunk = CHUNK_SIZE;
        }

        let mut pkt = AVPacket::new(&data);
        pkt.duration = 1;
        pkt.stream_index = 0;
        pkt.time_base = ctx.streams[0].time_base;
        Ok(pkt)
    }
}
