//! Digital Speech Standard (DSS) demuxer - port of `libavformat/dss.c`
//! (`dss_probe`, `dss_read_metadata_date`, `dss_read_metadata_string`,
//! `dss_read_header`, `dss_skip_audio_header`, `dss_sp_byte_swap`,
//! `dss_sp_read_packet`, `dss_723_1_read_packet`, `dss_read_packet`,
//! `dss_read_seek`), FFmpeg release/9.1.
//!
//! File layout: a header of `version * 512` bytes (the version is the first
//! byte) carrying fixed-offset metadata strings, the audio codec id at
//! 0x2a4, then 512-byte audio blocks of a 6-byte block header followed by
//! 506 payload bytes.  The payload is a continuous stream of 42-byte DSS SP
//! frames (with a per-block byte swap state) or G.723.1 self-delimited
//! frames.
//!
//! Scope notes (local model, same as the DSF port):
//! - Metadata is stored in `AVFormatContext.metadata` (`AVDictionary` of
//!   `String`s): values are the C strings up to the first NUL, exactly what
//!   `av_dict_set` copies, decoded as UTF-8 (lossy for non-UTF-8 bytes).
//! - `av_log`/`avpriv_request_sample` side effects are not reproduced; the
//!   returned error codes are.
//! - The DSS SP packet buffer gets `AV_INPUT_BUFFER_PADDING_SIZE` zero
//!   padding in C; one swap byte is written into that padding
//!   (`data[DSS_FRAME_SIZE]`).  The port performs the same reads/writes on a
//!   padded scratch buffer and returns the first 42 bytes as the packet.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DSS_SP, AV_CODEC_ID_G723_1,
};
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::opt::{av_dict_set, AV_DICT_DONT_STRDUP_VAL};
use rustmpeg_util::{
    av_sscanf, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AV_NOPTS_VALUE,
    AVRational,
};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

const DSS_HEAD_OFFSET_AUTHOR: i64 = 0xc;
const DSS_AUTHOR_SIZE: usize = 16;

/// Defined but unused upstream too (only the end time is read).
#[allow(dead_code)]
const DSS_HEAD_OFFSET_START_TIME: i64 = 0x26;
const DSS_HEAD_OFFSET_END_TIME: i64 = 0x32;
const DSS_TIME_SIZE: usize = 12;

const DSS_HEAD_OFFSET_ACODEC: i64 = 0x2a4;
const DSS_ACODEC_DSS_SP: u32 = 0x0;
const DSS_ACODEC_G723_1: u32 = 0x2;

const DSS_HEAD_OFFSET_COMMENT: i64 = 0x31e;
const DSS_COMMENT_SIZE: usize = 64;

const DSS_BLOCK_SIZE: i32 = 512;
const DSS_AUDIO_BLOCK_HEADER_SIZE: i32 = 6;
const DSS_FRAME_SIZE: usize = 42;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (avcodec.h) - the zero padding
/// `av_new_packet` allocates after the payload.
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// G.723.1 frame sizes by the low two bits of the first byte.
const FRAME_SIZE: [i32; 4] = [24, 20, 4, 1];

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_skip`: seek when possible, else read and discard (forward only).
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> i64 {
    if let Ok(pos) = io.avio_seek(offset, 1) {
        return pos;
    }
    if offset <= 0 {
        return -1;
    }
    let mut left = offset;
    let mut buf = [0u8; 512];
    while left > 0 {
        let want = (left as usize).min(buf.len());
        match io.avio_read(&mut buf[..want]) {
            Ok(0) | Err(_) => break,
            Ok(n) => left -= n as i64,
        }
    }
    -1
}

/// `avio_read` filling `buf` (short only at EOF/error).
fn read_up_to(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(off)
}

/// C string view of a zero-terminated byte buffer: everything before the
/// first NUL (what `av_dict_set` copies).
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// DSS demuxer state (`DSSDemuxContext`).
#[derive(Debug, Default)]
pub struct DssDemuxer {
    audio_codec: u32,
    counter: i32,
    swap: i32,
    dss_sp_swap_byte: i32,
    packet_size: i32,
    dss_header_size: i32,
}

impl DssDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `dss_skip_audio_header`.
    fn skip_audio_header(&mut self, io: &mut dyn AvioRead) {
        avio_skip(io, i64::from(DSS_AUDIO_BLOCK_HEADER_SIZE));
        self.counter += DSS_BLOCK_SIZE - DSS_AUDIO_BLOCK_HEADER_SIZE;
    }

    /// `dss_sp_byte_swap` over a padded frame buffer.
    fn sp_byte_swap(&mut self, data: &mut [u8]) {
        if self.swap != 0 {
            let mut i = 0;
            while i < DSS_FRAME_SIZE - 2 {
                data[i] = data[i + 4];
                i += 2;
            }
            // Zero the padding: data[DSS_FRAME_SIZE] lives past the payload.
            data[DSS_FRAME_SIZE] = 0;
            data[1] = self.dss_sp_swap_byte as u8;
        } else {
            self.dss_sp_swap_byte = i32::from(data[DSS_FRAME_SIZE - 2]);
        }
        // Make sure byte 40 is always 0.
        data[DSS_FRAME_SIZE - 2] = 0;
        self.swap ^= 1;
    }

    /// `dss_sp_read_packet`.
    fn sp_read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();

        if self.counter == 0 {
            self.skip_audio_header(io);
        }

        let (read_size, buff_offset) = if self.swap != 0 {
            (DSS_FRAME_SIZE - 2, 3usize)
        } else {
            (DSS_FRAME_SIZE, 0usize)
        };

        // av_new_packet(pkt, DSS_FRAME_SIZE) + padding; the C code reads and
        // writes into the padding, so model the full allocation here.
        let mut data = [0u8; DSS_FRAME_SIZE + AV_INPUT_BUFFER_PADDING_SIZE];
        let mut offset = 0usize;

        if self.counter < read_size as i32 {
            let want = self.counter as usize;
            let n = match read_up_to(io, &mut data[buff_offset..buff_offset + want]) {
                Ok(n) => n,
                Err(e) => return Err(e),
            };
            if n < want {
                return Err(AVERROR_EOF);
            }
            offset = want;
            self.skip_audio_header(io);
        }
        self.counter -= read_size as i32;

        // This writes one byte into the padding when buff_offset == 3.
        let want = read_size - offset;
        let n = match read_up_to(io, &mut data[offset + buff_offset..offset + buff_offset + want]) {
            Ok(n) => n,
            Err(e) => return Err(e),
        };
        if n < want {
            return Err(AVERROR_EOF);
        }

        self.sp_byte_swap(&mut data);

        if self.dss_sp_swap_byte < 0 {
            return Err(AVERROR_EAGAIN);
        }

        let mut pkt = AVPacket::new(&data[..DSS_FRAME_SIZE]);
        pkt.duration = 264;
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.pts = AV_NOPTS_VALUE;
        pkt.dts = AV_NOPTS_VALUE;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }

    /// `dss_723_1_read_packet`.
    fn g723_1_read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();

        if self.counter == 0 {
            self.skip_audio_header(io);
        }

        // One byte step; the offset is added later.
        let byte = avio_r8(io);
        if byte == 0xff {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut size = FRAME_SIZE[(byte & 3) as usize];

        self.packet_size = size;
        self.counter -= 1;

        let mut data = vec![0u8; size as usize];
        data[0] = byte as u8;
        let mut offset = 1usize;
        let duration = 240i64;
        let sample_rate = ctx
            .streams
            .first()
            .map_or(0, |st| st.codecpar.sample_rate);
        // 8LL * size-- * sample_rate * 512 / (506 * duration): 64-bit, and
        // the post-decrement applies to the reads below.
        ctx.bit_rate = 8i64 * i64::from(size) * i64::from(sample_rate) * 512
            / (506 * duration);
        size -= 1;

        if self.counter < size {
            let want = self.counter as usize;
            let n = match read_up_to(io, &mut data[offset..offset + want]) {
                Ok(n) => n,
                Err(e) => return Err(e),
            };
            if n < want {
                return Err(AVERROR_EOF);
            }
            offset += want;
            size -= want as i32;
            self.counter = 0;
            self.skip_audio_header(io);
        }
        self.counter -= size;

        let want = size as usize;
        let n = match read_up_to(io, &mut data[offset..offset + want]) {
            Ok(n) => n,
            Err(e) => return Err(e),
        };
        if n < want {
            return Err(AVERROR_EOF);
        }

        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.duration = duration;
        pkt.stream_index = 0;
        pkt.pts = AV_NOPTS_VALUE;
        pkt.dts = AV_NOPTS_VALUE;
        if let Some(st) = ctx.streams.first() {
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }

    /// `dss_read_metadata_date`.
    fn read_metadata_date(
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        offset: i64,
        key: &str,
    ) -> Result<(), i32> {
        let _ = io.avio_seek(offset, 0);

        let mut string = [0u8; DSS_TIME_SIZE + 1];
        let ret = match read_up_to(io, &mut string[..DSS_TIME_SIZE]) {
            Ok(n) => n as i64,
            Err(e) => i64::from(e),
        };
        if ret < DSS_TIME_SIZE as i64 {
            return Err(if ret < 0 { ret as i32 } else { AVERROR_EOF });
        }

        let (mut y, mut month, mut d, mut h, mut minute, mut sec) = (0i32, 0, 0, 0, 0, 0);
        let time_str = c_string(&string);
        let n = av_sscanf!(
            time_str.as_str(),
            "%2d%2d%2d%2d%2d%2d",
            &mut y,
            &mut month,
            &mut d,
            &mut h,
            &mut minute,
            &mut sec
        );
        if n != 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Two-digit year: default to 2000.
        let datetime = format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
            y + 2000,
            month,
            d,
            h,
            minute,
            sec
        );
        let ret = av_dict_set(&mut ctx.metadata, Some(key), Some(&datetime), 0);
        if ret != 0 {
            return Err(ret);
        }
        Ok(())
    }

    /// `dss_read_metadata_string`.
    fn read_metadata_string(
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        offset: i64,
        size: usize,
        key: &str,
    ) -> Result<(), i32> {
        let _ = io.avio_seek(offset, 0);

        let mut value = vec![0u8; size + 1];
        let ret = match read_up_to(io, &mut value[..size]) {
            Ok(n) => n as i64,
            Err(e) => i64::from(e),
        };
        if ret < size as i64 {
            return Err(if ret < 0 { ret as i32 } else { AVERROR_EOF });
        }

        let ret = av_dict_set(
            &mut ctx.metadata,
            Some(key),
            Some(&c_string(&value)),
            AV_DICT_DONT_STRDUP_VAL,
        );
        if ret != 0 {
            return Err(ret);
        }
        Ok(())
    }
}

impl InputFormat for DssDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        // AV_RL32 without a size check in C (the probe buffer is padded); the
        // Go port guards with the slice length.
        if data.len() < 4 {
            return 0;
        }
        let tag = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let m2 = u32::from_le_bytes([0x2, b'd', b's', b's']);
        let m3 = u32::from_le_bytes([0x3, b'd', b's', b's']);
        if tag != m2 && tag != m3 {
            return 0;
        }
        AVPROBE_SCORE_MAX
    }

    fn name(&self) -> &'static str {
        "dss"
    }

    fn long_name(&self) -> &'static str {
        "Digital Speech Standard (DSS)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();

        let version = avio_r8(io) as i32;
        self.dss_header_size = version * DSS_BLOCK_SIZE;

        Self::read_metadata_string(ctx, io, DSS_HEAD_OFFSET_AUTHOR, DSS_AUTHOR_SIZE, "author")?;
        Self::read_metadata_date(ctx, io, DSS_HEAD_OFFSET_END_TIME, "date")?;
        Self::read_metadata_string(ctx, io, DSS_HEAD_OFFSET_COMMENT, DSS_COMMENT_SIZE, "comment")?;

        let _ = io.avio_seek(DSS_HEAD_OFFSET_ACODEC, 0);
        self.audio_codec = avio_r8(io);

        let sample_rate;
        {
            let st = &mut ctx.streams[0];
            if self.audio_codec == DSS_ACODEC_DSS_SP {
                st.codecpar.codec_id = AV_CODEC_ID_DSS_SP;
                st.codecpar.sample_rate = 11025;
                sample_rate = 11025i32;
            } else if self.audio_codec == DSS_ACODEC_G723_1 {
                st.codecpar.codec_id = AV_CODEC_ID_G723_1;
                st.codecpar.sample_rate = 8000;
                sample_rate = 8000i32;
            } else {
                return Err(AVERROR_PATCHWELCOME);
            }

            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.ch_layout.mask = 0x4; // AV_CH_LAYOUT_MONO
            st.codecpar.ch_layout.nb_channels = 1;
            st.time_base = AVRational::new(1, sample_rate);
            st.pts_wrap_bits = 64;
            st.start_time = 0;
        }

        if self.audio_codec == DSS_ACODEC_DSS_SP {
            // int arithmetic in C: 8 * (42 - 1) * rate * 512 / (506 * 264)
            let br = 8i32 * (DSS_FRAME_SIZE as i32 - 1) * sample_rate * 512 / (506 * 264);
            ctx.bit_rate = i64::from(br);
        }

        // Jump over header.
        let ret64 = io.avio_seek(i64::from(self.dss_header_size), 0);
        if let Err(e) = ret64 {
            return Err(e);
        }

        self.counter = 0;
        self.swap = 0;
        ctx.format_name = "dss".to_string();
        ctx.format_long_name = "Digital Speech Standard (DSS)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.audio_codec == DSS_ACODEC_DSS_SP {
            self.sp_read_packet(ctx, io)
        } else {
            self.g723_1_read_packet(ctx, io)
        }
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        let mut seekto = if self.audio_codec == DSS_ACODEC_DSS_SP {
            ts / 264 * 41 / 506 * 512
        } else {
            ts / 240 * i64::from(self.packet_size) / 506 * 512
        };
        if seekto < 0 {
            seekto = 0;
        }
        seekto += i64::from(self.dss_header_size);

        io.avio_seek(seekto, 0)?;

        // ffio_read_size(s->pb, header, 6)
        let mut header = [0u8; DSS_AUDIO_BLOCK_HEADER_SIZE as usize];
        match read_up_to(io, &mut header) {
            Ok(n) if n == header.len() => {}
            Ok(_) => return Err(AVERROR_INVALIDDATA),
            Err(e) if e == AVERROR_EOF => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }

        self.swap = i32::from(header[0] & 0x80 != 0);
        let offset = 2 * i32::from(header[1]) + 2 * self.swap;
        if offset < DSS_AUDIO_BLOCK_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if offset == DSS_AUDIO_BLOCK_HEADER_SIZE {
            self.counter = 0;
            avio_skip(io, -i64::from(DSS_AUDIO_BLOCK_HEADER_SIZE));
        } else {
            self.counter = DSS_BLOCK_SIZE - offset;
            avio_skip(io, i64::from(offset) - i64::from(DSS_AUDIO_BLOCK_HEADER_SIZE));
        }
        self.dss_sp_swap_byte = -1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_accepts_version_2_and_3_magic() {
        assert_eq!(DssDemuxer::new().probe(&[0x02, b'd', b's', b's']), 100);
        assert_eq!(DssDemuxer::new().probe(&[0x03, b'd', b's', b's']), 100);
        assert_eq!(DssDemuxer::new().probe(&[0x04, b'd', b's', b's']), 0);
        assert_eq!(DssDemuxer::new().probe(b"dss"), 0);
        assert_eq!(DssDemuxer::new().probe(&[0x02, b'd', b's']), 0);
    }

    #[test]
    fn c_string_stops_at_nul() {
        assert_eq!(c_string(b"abc\0def"), "abc");
        assert_eq!(c_string(b"abc"), "abc");
        assert_eq!(c_string(&[0u8; 8]), "");
    }
}
