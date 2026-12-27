//! Raw MLP and TrueHD demuxers - port of `libavformat/mlpdec.c`
//! (`ff_mlp_demuxer`, `ff_truehd_demuxer`), FFmpeg release/9.1.
//!
//! Both demuxers share the `mlp_thd_probe` scanner (only the 32-bit sync word
//! differs: `0xF8726FBB` for MLP, `0xF8726FBA` for TrueHD) and the
//! `mlp_read_header` / `ff_raw_read_partial_packet` wiring. The probe walks the
//! buffer byte by byte, tracking the distance since the last major sync and the
//! subframe chain; it scores `AVPROBE_SCORE_MAX` only once 100 major syncs are
//! validated (`valid >= 100`).
//!
//! `mlp_read_header` runs `ff_raw_audio_read_header` (audio stream, no time
//! base) and then, when the first 10 bytes are readable, derives the sample
//! rate from the major-sync header (`buffer[7]` = stream type,
//! `buffer[8] >> 4` for TrueHD / `buffer[9] >> 4` for MLP) and sets
//! `1/sample_rate` as the stream time base.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MLP, AV_CODEC_ID_TRUEHD, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVERROR_EOF, AVPacket, AVRational};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `SYNC_MLP` (libavcodec/mlp.h).
const SYNC_MLP: u32 = 0xF872_6FBB;
/// `SYNC_TRUEHD` (libavcodec/mlp.h).
const SYNC_TRUEHD: u32 = 0xF872_6FBA;

/// `mlp_samplerate` (libavcodec/mlp_parse.c).
fn mlp_samplerate(inp: i32) -> i32 {
    if inp == 0xF {
        return 0;
    }
    let base = if inp & 8 != 0 { 44100 } else { 48000 };
    base << (inp & 7)
}

/// `avpriv_set_pts_info` reduced form used by `mlp_read_header`.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `mlp_thd_probe` (libavformat/mlpdec.c) with the given sync word.
///
/// The C probe buffer is zero-padded; reads past `data` see 0.
#[must_use]
fn thd_probe(data: &[u8], sync: u32) -> i32 {
    let end = data.len() as i64;
    let rb32 = |i: i64| -> u32 {
        let i = i as usize;
        if i + 4 <= data.len() {
            u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
        } else {
            0
        }
    };
    let rb16 = |i: i64| -> u32 {
        let i = i as usize;
        if i + 2 <= data.len() {
            u16::from_be_bytes([data[i], data[i + 1]]) as u32
        } else {
            0
        }
    };

    let mut valid: i32 = 0;
    let mut size: i64 = 0;
    let mut nsubframes: i32 = 0;
    let mut last_buf: i64 = 0;
    let mut buf: i64 = 0;

    while buf + 8 <= end {
        if rb32(buf + 4) == sync {
            if last_buf + size == buf {
                valid += 1 + nsubframes / 8;
            }
            nsubframes = 0;
            last_buf = buf;
            size = i64::from(rb16(buf) & 0xfff) * 2;
        } else if buf - last_buf == size {
            nsubframes += 1;
            size += i64::from(rb16(buf) & 0xfff) * 2;
        }
        buf += 1;
    }

    if valid >= 100 {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `mlp_probe` (libavformat/mlpdec.c).
#[must_use]
pub fn mlp_probe_bytes(data: &[u8]) -> i32 {
    thd_probe(data, SYNC_MLP)
}

/// `thd_probe` (libavformat/mlpdec.c).
#[must_use]
pub fn truehd_probe_bytes(data: &[u8]) -> i32 {
    thd_probe(data, SYNC_TRUEHD)
}

/// Shared state for the MLP / TrueHD raw demuxers.
#[derive(Debug)]
pub struct MlpDemuxer {
    /// `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
    codec_id: i32,
}

impl MlpDemuxer {
    /// `ff_mlp_demuxer` (raw_codec_id = AV_CODEC_ID_MLP).
    #[must_use]
    pub fn new() -> Self {
        Self { raw_packet_size: RAW_PACKET_SIZE, codec_id: AV_CODEC_ID_MLP }
    }

    /// `ff_truehd_demuxer` (raw_codec_id = AV_CODEC_ID_TRUEHD).
    #[must_use]
    pub fn truehd() -> Self {
        Self { raw_packet_size: RAW_PACKET_SIZE, codec_id: AV_CODEC_ID_TRUEHD }
    }

    /// `ff_raw_read_partial_packet` (libavformat/rawdec.c).
    fn raw_read_partial_packet(&self, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let size = self.raw_packet_size;
        if size < 0 {
            return Err(-22); // av_new_packet rejects negative sizes
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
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

impl Default for MlpDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for MlpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        if self.codec_id == AV_CODEC_ID_TRUEHD {
            truehd_probe_bytes(data)
        } else {
            mlp_probe_bytes(data)
        }
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_TRUEHD {
            "truehd"
        } else {
            "mlp"
        }
    }

    fn long_name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_TRUEHD {
            "raw TrueHD"
        } else {
            "raw MLP"
        }
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // ff_raw_audio_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = self.codec_id;
        st.start_time = 0;

        // mlp_read_header: ffio_ensure_seekback(pb, 10) then a 10-byte peek.
        // A successful no-op seek stands in for the seekability check.
        if io.avio_seek(0, 1 /* SEEK_CUR */).is_ok() {
            let mut buffer = [0u8; 10];
            let mut read = 0usize;
            while read < 10 {
                match io.avio_read(&mut buffer[read..]) {
                    Ok(0) => break,
                    Ok(n) => read += n,
                    Err(_) => break,
                }
            }
            if read == 10 {
                let sample_rate = match buffer[7] {
                    0xBA => mlp_samplerate(i32::from(buffer[8]) >> 4),
                    0xBB => mlp_samplerate(i32::from(buffer[9]) >> 4),
                    _ => 0,
                };
                if sample_rate > 0 {
                    set_pts_info(&mut ctx.streams[0], 1, sample_rate as u32);
                }
            }
            if read > 0 {
                // avio_seek(pb, -read, SEEK_CUR)
                let _ = io.avio_seek(-(read as i64), 1 /* SEEK_CUR */);
            }
        }

        ctx.format_name = self.name().to_string();
        ctx.format_long_name = self.long_name().to_string();
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        self.raw_read_partial_packet(io)
    }
}

/// `ff_truehd_demuxer` as a distinct type (same wiring as [`MlpDemuxer::truehd`]).
pub type TruehdDemuxer = MlpDemuxer;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_empty() {
        assert_eq!(mlp_probe_bytes(&[]), 0);
        assert_eq!(truehd_probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_rejects_random() {
        assert_eq!(mlp_probe_bytes(&[0u8; 64]), 0);
    }

    #[test]
    fn probe_needs_100_valid() {
        // A single sync word is not enough (valid < 100).
        let mut data = vec![0u8; 64];
        data[4..8].copy_from_slice(&SYNC_MLP.to_be_bytes());
        assert_eq!(mlp_probe_bytes(&data), 0);
    }

    #[test]
    fn mlp_samplerate_table() {
        assert_eq!(mlp_samplerate(0xF), 0);
        assert_eq!(mlp_samplerate(0), 48000);
        assert_eq!(mlp_samplerate(8), 44100);
        assert_eq!(mlp_samplerate(1), 96000);
        assert_eq!(mlp_samplerate(0xD), 44100 << 5);
    }
}
