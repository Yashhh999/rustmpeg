//! libavformat/webvttdec.c + webvttenc.c - WebVTT.
//!
//! Scope notes:
//! - The `kind` demuxer AVOption (disposition flags) lives on
//!   [`WebVttDemuxer::kind`], default `0` (`subtitles`); upstream values are
//!   `0`, `AV_DISPOSITION_CAPTIONS` (0x10000),
//!   `AV_DISPOSITION_DESCRIPTIONS` (0x20000) and `AV_DISPOSITION_METADATA`
//!   (0x40000).
//! - Cue identifiers and cue settings travel as
//!   `AV_PKT_DATA_WEBVTT_IDENTIFIER` / `AV_PKT_DATA_WEBVTT_SETTINGS` packet
//!   side data, matching upstream.
//! - Packet `pos` is `avio_tell()` *after* the chunk was consumed, exactly
//!   like webvtt_read_header (a quirk of the C code).
//! - `st->start_time` is assigned from the first queue-sorted packet in
//!   `read_header` because this port has no generic packet layer that would
//!   fill it (see srt.rs module docs).

use crate::srt::subtitles::{
    self, AV_PKT_DATA_WEBVTT_IDENTIFIER, AV_PKT_DATA_WEBVTT_SETTINGS, SubQueue, TextReader,
};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

/// Read one byte, treating the (NUL-terminated in C) end as 0.
fn byte_at(s: &[u8], i: usize) -> u8 {
    s.get(i).copied().unwrap_or(0)
}

/// `strcspn(&s[from..], stop)` with the string end acting as a stop.
fn cspan(s: &[u8], from: usize, stop: &[u8]) -> usize {
    match s.get(from..) {
        Some(rest) => rest
            .iter()
            .position(|c| stop.contains(c))
            .unwrap_or(rest.len()),
        None => 0,
    }
}

/// `sscanf`-style scanner for `%u` conversions.
struct Scan<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, i: 0 }
    }

    fn at(&self) -> u8 {
        byte_at(self.s, self.i)
    }

    fn ch(&mut self, c: u8) -> bool {
        if self.at() == c {
            self.i += 1;
            true
        } else {
            false
        }
    }

    /// `%u`: whitespace, optional sign (wrapping), decimal digits. Overflow
    /// saturates at `u32::MAX` (glibc clamps; C overflows are UB).
    fn uint(&mut self) -> Option<u32> {
        while self.i < self.s.len()
            && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
        {
            self.i += 1;
        }
        let mut neg = false;
        if self.at() == b'+' {
            self.i += 1;
        } else if self.at() == b'-' {
            neg = true;
            self.i += 1;
        }
        let start = self.i;
        let mut v: u32 = 0;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            v = v
                .saturating_mul(10)
                .saturating_add(u32::from(self.s[self.i] - b'0'));
            self.i += 1;
        }
        if self.i == start {
            return None;
        }
        Some(if neg { v.wrapping_neg() } else { v })
    }
}

fn try_hms(sc: &mut Scan<'_>) -> Option<(u32, u32, u32, u32)> {
    let hh = sc.uint()?;
    if !sc.ch(b':') {
        return None;
    }
    let mm = sc.uint()?;
    if !sc.ch(b':') {
        return None;
    }
    let ss = sc.uint()?;
    if !sc.ch(b'.') {
        return None;
    }
    let ms = sc.uint()?;
    Some((hh, mm, ss, ms))
}

fn try_ms(sc: &mut Scan<'_>) -> Option<(u32, u32, u32)> {
    let mm = sc.uint()?;
    if !sc.ch(b':') {
        return None;
    }
    let ss = sc.uint()?;
    if !sc.ch(b'.') {
        return None;
    }
    let ms = sc.uint()?;
    Some((mm, ss, ms))
}

/// `read_ts`: `HH:MM:SS.mmm` or `MM:SS.mmm`, in milliseconds.
///
/// C stores each `%u` conversion into an `int` local before the 64-bit
/// arithmetic, so values above `INT_MAX` wrap to a negative `int`. The
/// intermediate `as i32` reproduces that exactly (e.g. hour `4294967295`
/// becomes `-1` and yields pts `-3600000`).
fn read_ts(s: &[u8]) -> i64 {
    let mut sc = Scan::new(s);
    if let Some((hh, mm, ss, ms)) = try_hms(&mut sc) {
        let (hh, mm, ss, ms) = (
            i64::from(hh as i32),
            i64::from(mm as i32),
            i64::from(ss as i32),
            i64::from(ms as i32),
        );
        return (hh * 3600 + mm * 60 + ss) * 1000 + ms;
    }
    let mut sc = Scan::new(s);
    if let Some((mm, ss, ms)) = try_ms(&mut sc) {
        let (mm, ss, ms) = (
            i64::from(mm as i32),
            i64::from(ss as i32),
            i64::from(ms as i32),
        );
        return (mm * 60 + ss) * 1000 + ms;
    }
    AV_NOPTS_VALUE
}

/// WebVTT demuxer (`webvtt_read_header` + shared subtitle queue).
#[derive(Debug, Default)]
pub struct WebVttDemuxer {
    q: SubQueue,
    /// `kind` AVOption (AV_DISPOSITION_*): default 0 (`subtitles`).
    pub kind: i32,
}

impl WebVttDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `webvtt_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut ptr = 0usize;
        if data.starts_with(&[0xEF, 0xBB, 0xBF]) {
            ptr += 3;
        }
        let rest = &data[ptr..];
        // C: !strncmp(ptr, "WEBVTT", 6) && (!ptr[6] ||
        // strchr("\n\r\t ", ptr[6])).
        let next = rest.get(6).copied().unwrap_or(0);
        if rest.starts_with(b"WEBVTT")
            && (next == 0 || matches!(next, b'\n' | b'\r' | b'\t' | b' '))
        {
            100
        } else {
            0
        }
    }
}

impl WebVttDemuxer {
    /// `webvtt_read_seek` (`ff_subtitles_queue_seek`) as wired by
    /// `.read_seek2`.
    pub fn read_seek2(
        &mut self,
        _ctx: &mut AVFormatContext,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        self.q.seek(stream_index, min_ts, ts, max_ts, flags)
    }
}

impl InputFormat for WebVttDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "webvtt"
    }

    fn long_name(&self) -> &'static str {
        "WebVTT subtitle"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        {
            let st = &mut ctx.streams[0];
            st.time_base = AVRational::new(1, 1000);
            st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            st.codecpar.codec_id = AV_CODEC_ID_WEBVTT;
            st.disposition |= self.kind;
        }
        loop {
            let chunk = {
                let mut tr = TextReader::raw(io);
                tr.read_chunk()
            };
            if chunk.is_empty() {
                break;
            }
            let pos = io.avio_tell();

            // Ignore header/comment/style/region chunks.
            if chunk.starts_with(b"\xEF\xBB\xBFWEBVTT")
                || chunk.starts_with(b"WEBVTT")
                || chunk.starts_with(b"STYLE")
                || chunk.starts_with(b"REGION")
                || chunk.starts_with(b"NOTE")
            {
                continue;
            }

            // Optional cue identifier (first line unless it contains "-->"").
            let mut p = 0usize;
            let mut identifier_is_ts = false;
            let mut i = 0usize;
            while i < chunk.len() && chunk[i] != b'\n' && chunk[i] != b'\r' {
                if chunk[i..].starts_with(b"-->") {
                    identifier_is_ts = true;
                    break;
                }
                i += 1;
            }
            let identifier_len;
            if identifier_is_ts {
                identifier_len = 0;
            } else {
                identifier_len = cspan(&chunk, p, b"\r\n");
                p += identifier_len;
                if byte_at(&chunk, p) == b'\r' {
                    p += 1;
                }
                if byte_at(&chunk, p) == b'\n' {
                    p += 1;
                }
            }

            // Cue timestamps.
            let ts_start = read_ts(chunk.get(p..).unwrap_or(&[]));
            if ts_start == AV_NOPTS_VALUE {
                break;
            }
            let Some(off) = crate::srt::find_bytes(chunk.get(p..).unwrap_or(&[]), b"-->") else {
                break;
            };
            p += off + 2;
            p += 1; // C: do p++; while (*p == ' ' || *p == '\t');
            while matches!(byte_at(&chunk, p), b' ' | b'\t') {
                p += 1;
            }
            let ts_end = read_ts(chunk.get(p..).unwrap_or(&[]));
            if ts_end == AV_NOPTS_VALUE {
                break;
            }

            // Optional cue settings.
            p += cspan(&chunk, p, b"\n\r\t ");
            while matches!(byte_at(&chunk, p), b'\t' | b' ') {
                p += 1;
            }
            let settings_start = p;
            let settings_len = cspan(&chunk, p, b"\r\n");
            p += settings_len;
            if byte_at(&chunk, p) == b'\r' {
                p += 1;
            }
            if byte_at(&chunk, p) == b'\n' {
                p += 1;
            }

            let payload = chunk.get(p..).unwrap_or(&[]);
            let idx = self.q.insert(payload, false);
            let sub = &mut self.q.subs[idx];
            sub.pos = pos;
            sub.pts = ts_start;
            sub.duration = ts_end - ts_start;
            if identifier_len > 0 {
                sub.side_data.push((
                    AV_PKT_DATA_WEBVTT_IDENTIFIER,
                    chunk[..identifier_len].to_vec(),
                ));
            }
            if settings_len > 0 {
                let settings = chunk
                    .get(settings_start..settings_start + settings_len)
                    .unwrap_or(&[]);
                sub.side_data
                    .push((AV_PKT_DATA_WEBVTT_SETTINGS, settings.to_vec()));
            }
        }
        self.q.finalize();
        if let Some(first) = self.q.subs.first() {
            ctx.streams[0].start_time = first.pts;
        }
        ctx.format_name = "webvtt".to_string();
        ctx.format_long_name = "WebVTT subtitle".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // AVPacket.time_base stays at its 0/1 default (see srt.rs).
        self.q.read_packet()
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes {
            subtitles::AVSEEK_FLAG_BYTE
        } else {
            0
        };
        self.read_seek2(ctx, -1, i64::MIN, ts, i64::MAX, flags)
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.q.clear();
        Ok(())
    }
}

/// `webvtt_write_time`.
fn write_time(io: &mut dyn AvioWrite, millisec: i64) -> Result<(), i32> {
    let mut millisec = millisec;
    let mut sec = millisec / 1000;
    millisec -= 1000 * sec;
    let mut min = sec / 60;
    sec -= 60 * min;
    let hour = min / 60;
    min -= 60 * hour;
    if hour > 0 {
        io.avio_write(format!("{hour:02}:").as_bytes())?;
    }
    io.avio_write(format!("{min:02}:{sec:02}.{millisec:03}").as_bytes())?;
    Ok(())
}

/// `%.*s`: `len` bytes at most, stopping at the first NUL.
fn write_c_str(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    io.avio_write(&data[..end]).map(|_| ())
}

/// WebVTT muxer (`webvtt_write_header` / `webvtt_write_packet`).
#[derive(Debug, Default)]
pub struct WebVttMuxer;

impl WebVttMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for WebVttMuxer {
    fn name(&self) -> &'static str {
        "webvtt"
    }

    fn long_name(&self) -> &'static str {
        "WebVTT subtitle"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        ctx.streams[0].time_base = AVRational::new(1, 1000);
        io.avio_write(b"WEBVTT\n")?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(b"\n")?;

        let id = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_WEBVTT_IDENTIFIER)
            .map(|(_, d)| d.as_slice());
        if let Some(id) = id {
            if id.len() > i32::MAX as usize {
                return Err(-22);
            }
            if !id.is_empty() {
                write_c_str(io, id)?;
                io.avio_write(b"\n")?;
            }
        }

        write_time(io, pkt.pts)?;
        io.avio_write(b" --> ")?;
        write_time(io, pkt.pts.wrapping_add(pkt.duration))?;

        let settings = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_WEBVTT_SETTINGS)
            .map(|(_, d)| d.as_slice());
        if let Some(settings) = settings {
            if settings.len() > i32::MAX as usize {
                return Err(-22);
            }
            if !settings.is_empty() {
                io.avio_write(b" ")?;
                write_c_str(io, settings)?;
            }
        }

        io.avio_write(b"\n")?;
        io.avio_write(pkt.data())?;
        io.avio_write(b"\n")?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_ts_stores_percent_u_into_int_like_c() {
        assert_eq!(read_ts(b"00:00:01.500 -->"), 1500);
        assert_eq!(read_ts(b"01:02.000 -->"), 62_000);
        // %u wraps into int: 4294967295 == 0xffffffff -> -1.
        assert_eq!(read_ts(b"4294967295:00:00.000 -->"), -3_600_000);
        // The parse stops before " --> " either way.
        assert_eq!(read_ts(b"4294967295:00:00.000"), -3_600_000);
        assert_eq!(read_ts(b"garbage"), AV_NOPTS_VALUE);
    }

    #[test]
    fn probe_accepts_nul_after_webvtt_magic() {
        assert_eq!(WebVttDemuxer::probe_bytes(b"WEBVTT\n"), 100);
        assert_eq!(WebVttDemuxer::probe_bytes(b"WEBVTT\0"), 100);
        assert_eq!(WebVttDemuxer::probe_bytes(b"WEBVTT"), 100);
        assert_eq!(WebVttDemuxer::probe_bytes(b"WEBVTTX"), 0);
    }
}
