//! Vivo stream demuxer - port of `libavformat/vivo.c` (`ff_vivo_demuxer`,
//! FFmpeg release/9.1).
//!
//! A Vivo file is a sequence of packets with a compact header:
//!
//! ```text
//! byte 0: (type << 4) | sequence   (type 0..=4)
//! type 0: 1-2 byte coded length, text header payload (e.g. "Version:Vivo/1.")
//! type 1: fixed 128-byte video payload (no length byte)
//! type 2: 1-2 byte coded length, video payload
//! type 3: fixed 40-byte audio payload
//! type 4: fixed 24-byte audio payload
//! byte 0 == 0x82: prefix byte skipped before the header byte; it also forces
//!                  an encoded length to be read (even for fixed-size types)
//! ```
//!
//! Coded lengths are 7-bit groups: a byte with bit 7 set means one more byte
//! (at most two bytes, otherwise `AVERROR_INVALIDDATA`).
//!
//! Probe trap: after the first type-0/sequence-0 length the C probe does
//! `buf += 2` and only then compares `"Version:Vivo/"`. The text header
//! therefore has to start with two bytes (e.g. a blank `\r\n` line) before the
//! Version line for the probe to score 100.
//!
//! The header parser handles `Version`, `Width`, `Height`, `FPS`,
//! `TimeUnitNumerator`/`TimeUnitDenominator`, `SamplingFrequency`,
//! `Duration` and stores every unconsumed `key:value` pair in format
//! metadata. Version 1 selects H.263 video + G.723.1 audio (40 audio samples
//! duration is 0); any other version selects Siren audio with duration 320.
//! FFmpeg 9.1 has no Vivo muxer.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_G723_1, AV_CODEC_ID_H263,
    AV_CODEC_ID_SIREN,
};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::opt::{av_dict_set, c_strtol};
use rustmpeg_util::{
    av_d2q, av_reduce, av_rescale, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::avio_ext::{avio_r8, avio_skip, EofTracked};
use crate::pcm::{av_append_packet, av_get_packet};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// Zero-padded byte read from the C probe buffer.
fn probe_byte(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

/// `vivo_probe` (vivo.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if probe_byte(data, 0) != 0 {
        return 0;
    }
    let mut off = 1usize;
    let mut c = probe_byte(data, off);
    off += 1;
    let mut length = u32::from(c & 0x7F);
    if c & 0x80 != 0 {
        c = probe_byte(data, off);
        off += 1;
        length = (length << 7) | u32::from(c & 0x7F);
    }
    if c & 0x80 != 0 || length > 1024 || length < 21 {
        return 0;
    }
    off += 2;
    for (i, want) in b"Version:Vivo/".iter().enumerate() {
        if probe_byte(data, off + i) != *want {
            return 0;
        }
    }
    off += 13;
    let version_char = probe_byte(data, off);
    if !(b'0'..=b'2').contains(&version_char) {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// `avpriv_set_pts_info(st, 64, num, den)`.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// Parsed `VivoContext` state (the text buffer is local to `read_header`).
#[derive(Debug, Clone, Copy, Default)]
struct VivoState {
    version: i32,
    typ: i32,
    sequence: i32,
    length: i32,
    duration: i32,
}

/// `ffio_read_size` (aviobuf.c): fill the buffer or return
/// `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// C `sscanf(value, "%d", &v)` / `sscanf(value, "Vivo/%d.", &v)` integer
/// prefix: `c_strtol` skips leading whitespace and stops at the first
/// non-digit; `end > 0` means at least one digit was consumed.
fn parse_int_prefix(s: &str) -> Option<i64> {
    let (v, end) = c_strtol(s, 10);
    if end > 0 {
        Some(v as i64)
    } else {
        None
    }
}

/// C `sscanf(value, "Vivo/%d.", &version)` returning the parsed int.
fn parse_version_value(value: &str) -> Option<i32> {
    let rest = value.strip_prefix("Vivo/")?;
    parse_int_prefix(rest).map(|v| v as i32)
}

/// C `sscanf(value, "%lf", &d)`: parse a leading floating point number.
fn parse_double_prefix(value: &str) -> Option<f64> {
    let bytes = value.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let lower = value[i.min(bytes.len())..].to_ascii_lowercase();
    if lower.starts_with("inf") || lower.starts_with("nan") {
        // Parse the longest valid inf/nan prefix through Rust's f64 parser.
        let mut end = bytes.len();
        while end > start {
            if let Ok(d) = value[start..end].parse::<f64>() {
                return Some(d);
            }
            end -= 1;
        }
        return None;
    }
    let digits_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i == digits_start {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut e = i + 1;
        if e < bytes.len() && (bytes[e] == b'+' || bytes[e] == b'-') {
            e += 1;
        }
        let exp_start = e;
        while e < bytes.len() && bytes[e].is_ascii_digit() {
            e += 1;
        }
        if e > exp_start {
            i = e;
        }
    }
    value[start..i].parse::<f64>().ok()
}

/// `vivo_get_packet_header` (vivo.c).
fn get_packet_header(io: &mut dyn AvioRead, st: &mut VivoState) -> Result<(), i32> {
    if io.avio_eof() {
        return Err(AVERROR_EOF);
    }
    let mut c = avio_r8(io);
    let mut get_length = false;
    if c == 0x82 {
        get_length = true;
        c = avio_r8(io);
    }
    st.typ = (c >> 4) as i32;
    st.sequence = (c & 0xF) as i32;
    match st.typ {
        0 => get_length = true,
        1 => st.length = 128,
        2 => get_length = true,
        3 => st.length = 40,
        4 => st.length = 24,
        _ => return Err(AVERROR_INVALIDDATA),
    }
    if get_length {
        c = avio_r8(io);
        let mut length = c & 0x7F;
        if c & 0x80 != 0 {
            c = avio_r8(io);
            length = (length << 7) | (c & 0x7F);
            if c & 0x80 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        st.length = length as i32;
    }
    Ok(())
}

/// Find the first `\r\n` in a byte slice.
fn find_crlf(data: &[u8]) -> Option<usize> {
    data.windows(2).position(|w| w == b"\r\n")
}

/// Parse one header text packet (the C `while (*line)` loop in
/// `vivo_read_header`).
fn parse_header_text(
    st: &mut VivoState,
    ctx: &mut AVFormatContext,
    text: &[u8],
    fps: &mut AVRational,
    duration: &mut i64,
) -> Result<(), i32> {
    // vivo->text[length] = 0: C string semantics, stop at the first NUL.
    let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
    let mut line = &text[..end];
    while !line.is_empty() {
        let Some(line_end) = find_crlf(line) else {
            break;
        };
        let key_line = &line[..line_end];
        line = &line[line_end + 2..];
        if key_line.is_empty() {
            continue;
        }
        let Some(colon) = key_line.iter().position(|&b| b == b':') else {
            continue;
        };
        let key = String::from_utf8_lossy(&key_line[..colon]).into_owned();
        let value = String::from_utf8_lossy(&key_line[colon + 1..]).into_owned();

        let mut value_used = false;
        let (val_int, end_idx) = c_strtol(&value, 10);
        if end_idx == value.len() {
            // C: value_int = strtol(value, &end_value, 10); if (*end_value == 0)
            value_used = true;
            match key.as_str() {
                "Duration" => *duration = val_int as i64,
                "Width" => ctx.streams[0].codecpar.width = val_int as i32,
                "Height" => ctx.streams[0].codecpar.height = val_int as i32,
                "TimeUnitNumerator" => fps.num = (val_int / 1000) as i32,
                "TimeUnitDenominator" => fps.den = val_int as i32,
                "SamplingFrequency" => ctx.streams[1].codecpar.sample_rate = val_int as i32,
                "NominalBitrate" | "Length" => {}
                _ => value_used = false,
            }
        }

        if key == "Version" {
            st.version = parse_version_value(&value).ok_or(AVERROR_INVALIDDATA)?;
            value_used = true;
        } else if key == "FPS" {
            let d = parse_double_prefix(&value).ok_or(AVERROR_INVALIDDATA)?;
            value_used = true;
            if fps.num == 0 && fps.den == 0 {
                *fps = av_d2q(d, 10000).inv_q();
            }
        }

        if !value_used {
            av_dict_set(&mut ctx.metadata, Some(&key), Some(&value), 0);
        }
    }
    Ok(())
}

/// Vivo demuxer (`ff_vivo_demuxer`).
#[derive(Debug, Default)]
pub struct VivoDemuxer {
    state: VivoState,
    /// C `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl VivoDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn read_header_impl(
        st: &mut VivoState,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // AVRational fps = { 0 }; (both fields zero)
        let mut fps = AVRational::new(0, 0);
        let mut duration: i64 = 0;

        ctx.new_stream(); // video stream 0
        ctx.new_stream(); // audio stream 1
        ctx.streams[1].codecpar.sample_rate = 8000;

        loop {
            get_packet_header(io, st)?;
            if st.sequence != 0 || st.typ != 0 {
                break;
            }
            if st.length <= 1024 {
                let mut text = vec![0u8; st.length as usize + 1];
                ffio_read_size(io, &mut text[..st.length as usize])?;
                // text[len] is already 0.
                parse_header_text(st, ctx, &text, &mut fps, &mut duration)?;
            } else {
                // av_log(s, AV_LOG_WARNING, "too big header, skipping\n");
                avio_skip(io, i64::from(st.length));
                continue;
            }
        }
        if fps.num == 0 || fps.den == 0 {
            fps = AVRational::new(1, 25);
        }

        {
            let sample_rate = ctx.streams[1].codecpar.sample_rate;
            set_pts_info(&mut ctx.streams[1], 1, sample_rate as u32);
        }
        set_pts_info(&mut ctx.streams[0], fps.num as u32, fps.den as u32);
        if duration != 0 {
            ctx.duration = av_rescale(duration, 1000, 1);
        }

        ctx.streams[0].start_time = 0;
        ctx.streams[0].codecpar.codec_tag = 0;
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;

        if st.version == 1 {
            ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_H263;
            ctx.streams[1].codecpar.codec_id = AV_CODEC_ID_G723_1;
            ctx.streams[1].codecpar.bits_per_coded_sample = 8;
            ctx.streams[1].codecpar.block_align = 24;
            ctx.streams[1].codecpar.bit_rate = 6400;
        } else {
            ctx.streams[1].codecpar.codec_id = AV_CODEC_ID_SIREN;
            ctx.streams[1].codecpar.bits_per_coded_sample = 16;
            ctx.streams[1].codecpar.block_align = 40;
            ctx.streams[1].codecpar.bit_rate = 6400;
            st.duration = 320;
        }

        ctx.streams[1].start_time = 0;
        ctx.streams[1].codecpar.codec_tag = 0;
        ctx.streams[1].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ctx.streams[1].codecpar.ch_layout.nb_channels = 1;

        ctx.format_name = "vivo".to_string();
        ctx.format_long_name = "Vivo".to_string();
        Ok(())
    }

    fn read_packet_impl(
        st: &mut VivoState,
        ctx: &AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let old_sequence = st.sequence;
        let old_type = st.typ;

        loop {
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let (stream_index, duration) = match st.typ {
                0 => {
                    avio_skip(io, i64::from(st.length));
                    get_packet_header(io, st)?;
                    continue;
                }
                1 | 2 => (0i32, 1i64),
                3 | 4 => (1i32, i64::from(st.duration)),
                _ => return Err(AVERROR_INVALIDDATA),
            };

            let mut pkt = av_get_packet(io, st.length)?;
            get_packet_header(io, st)?;

            while st.sequence == old_sequence
                && ((st.typ - 1) >> 1) == ((old_type - 1) >> 1)
            {
                if io.avio_eof() {
                    return Err(AVERROR_EOF);
                }
                av_append_packet(io, &mut pkt, st.length)?;
                get_packet_header(io, st)?;
            }

            pkt.stream_index = stream_index;
            pkt.duration = duration;
            // Local harness convention: the packet carries the stream time base.
            pkt.time_base = ctx
                .streams
                .get(stream_index as usize)
                .map_or(AVRational::new(0, 1), |s| s.time_base);
            return Ok(pkt);
        }
    }
}

impl InputFormat for VivoDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vivo"
    }

    fn long_name(&self) -> &'static str {
        "Vivo"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut state = self.state;
        let mut eof = self.eof;
        let res = {
            let mut pb = EofTracked::new(io, &mut eof);
            Self::read_header_impl(&mut state, ctx, &mut pb)
        };
        self.state = state;
        self.eof = eof;
        res
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut state = self.state;
        let mut eof = self.eof;
        let res = {
            let mut pb = EofTracked::new(io, &mut eof);
            Self::read_packet_impl(&mut state, ctx, &mut pb)
        };
        self.state = state;
        self.eof = eof;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_packet(len_bytes: &[u8], body: &[u8]) -> Vec<u8> {
        let mut v = vec![0u8];
        v.extend_from_slice(len_bytes);
        v.extend_from_slice(body);
        v
    }

    #[test]
    fn probe_lengths_and_version() {
        let body = b"xxVersion:Vivo/1.";
        // one-byte length
        assert_eq!(probe_bytes(&probe_packet(&[22], body)), 100);
        // two-byte length
        assert_eq!(probe_bytes(&probe_packet(&[0x80, 22], body)), 100);
        // length < 21
        assert_eq!(probe_bytes(&probe_packet(&[20], body)), 0);
        // length > 1024
        assert_eq!(probe_bytes(&probe_packet(&[0x88, 1], body)), 0);
        // second length byte has bit 7 set
        assert_eq!(probe_bytes(&probe_packet(&[0x80, 0x80], body)), 0);
        // version char outside '0'..'2'
        assert_eq!(probe_bytes(&probe_packet(&[22], b"xxVersion:Vivo/3.")), 0);
        assert_eq!(probe_bytes(&probe_packet(&[22], b"xxVersion:Vivo/")), 0);
        // first byte must be zero
        assert_eq!(probe_bytes(&[1, 22]), 0);
        assert_eq!(probe_bytes(b""), 0);
    }
}
