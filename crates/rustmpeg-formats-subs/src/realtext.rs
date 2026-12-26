//! RealText subtitle demuxer - port of `libavformat/realtextdec.c`.
//!
//! The file is read through `FFTextReader` (BOM sniffing, UTF-16 to UTF-8)
//! and split into alternating tag / text chunks by
//! `ff_smil_extract_next_text_chunk`. The first `<window ...>` chunk becomes
//! codecpar extradata (NUL-terminated, like `av_strdup` + `buf.len + 1`) and
//! its `duration` attribute is the default event duration (60s = 6000 in the
//! 1/100 time base). `<time ...>` chunks start a new queued event using
//! `begin`/`end`; every other chunk (text, `<br>`, ...) is merged into the
//! previous event. A plain text chunk before any `<time>` creates the first
//! event with pts 0, duration 0 and pos -1 (the AVPacket defaults: only
//! `<time>` sets pos/pts/duration).
//!
//! Traps carried over from C:
//! - `pos` is `ff_text_pos() - (c != 0)`: the cached first character of the
//!   pending chunk belongs to it, but was already consumed from the IO;
//! - a second `<window>` chunk is `AVERROR_INVALIDDATA`;
//! - `begin`/`end` values go through the same `sscanf` cascade as durations
//!   (`hh:mm:ss.ms`, `hh:mm:ss`, `mm:ss.ms`, `mm:ss`, `ss.ms`) with a
//!   `strtoll * 100` fallback that wraps like the C unsigned multiply;
//! - `duration` is only replaced when `end > start` and the span fits
//!   INT64_MAX; otherwise the window default is used;
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   `avformat_find_stream_info`), so it stays `AV_NOPTS_VALUE` here.

use crate::srt::subtitles::{SubQueue, TextReader};
use crate::text::Scan;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_REALTEXT, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational};

/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// `av_strncasecmp(a, b, n) == 0` with C string semantics.
fn strncasecmp_eq(a: &[u8], b: &[u8], n: usize) -> bool {
    for k in 0..n {
        let ca = a.get(k).copied().unwrap_or(0).to_ascii_lowercase();
        let cb = b.get(k).copied().unwrap_or(0).to_ascii_lowercase();
        if ca != cb {
            return false;
        }
        if ca == 0 {
            return true;
        }
    }
    true
}

/// `ff_smil_extract_next_text_chunk`: appends the next chunk (tag or
/// untagged text) to `buf`; returns the chunk length or an AVERROR.
fn extract_next_text_chunk(tr: &mut TextReader<'_>, buf: &mut Vec<u8>, c: &mut u8) -> i32 {
    if *c == 0 {
        *c = tr.r8();
    }
    if *c == 0 {
        return 0;
    }
    let end_chr = if *c == b'<' { b'>' } else { b'<' };
    let mut i: i32 = 0;
    loop {
        buf.push(*c);
        *c = tr.r8();
        if i == i32::MAX {
            return AVERROR_INVALIDDATA;
        }
        i += 1;
        if !(*c != end_chr && *c != 0) {
            break;
        }
    }
    if end_chr == b'>' {
        buf.push(b'>');
        *c = 0;
    }
    i
}

/// `ff_smil_get_attr_ptr`: byte offset of the attribute value inside the
/// chunk (after `name=` and an optional quote), or None.
fn smil_attr_ptr(s: &[u8], attr: &[u8]) -> Option<usize> {
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < s.len() && s[i] != 0 {
        while i < s.len() && s[i] != 0 {
            if !in_quotes && is_space(s[i]) {
                break;
            }
            in_quotes ^= s[i] == b'"';
            i += 1;
        }
        while i < s.len() && is_space(s[i]) {
            i += 1;
        }
        if strncasecmp_eq(&s[i.min(s.len())..], attr, attr.len())
            && s.get(i + attr.len()) == Some(&b'=')
        {
            let quoted = s.get(i + attr.len() + 1) == Some(&b'"');
            return Some(i + attr.len() + 1 + usize::from(quoted));
        }
    }
    None
}

/// One `sscanf("%u...", ...)` pattern: `seps.len() + 1` `%u` conversions
/// stored in `int` variables (`as i32` keeps the 32-bit bit pattern).
#[allow(clippy::cast_possible_wrap)]
fn scan_ts(s: &[u8], seps: &[u8]) -> Option<Vec<i32>> {
    let mut sc = Scan::new(s);
    let mut vals = Vec::with_capacity(seps.len() + 1);
    for sep in seps {
        vals.push(sc.uint()? as i32);
        if !sc.ch(*sep) {
            return None;
        }
    }
    vals.push(sc.uint()? as i32);
    Some(vals)
}

/// `read_ts(const char *s)`.
#[allow(clippy::cast_possible_wrap)] // %u conversions are stored into int
fn read_ts(s: &[u8]) -> i64 {
    if let Some(v) = scan_ts(s, b"::.") {
        return (i64::from(v[0]) * 3600 + i64::from(v[1]) * 60 + i64::from(v[2])) * 100
            + i64::from(v[3]);
    }
    if let Some(v) = scan_ts(s, b"::") {
        return (i64::from(v[0]) * 3600 + i64::from(v[1]) * 60 + i64::from(v[2])) * 100;
    }
    if let Some(v) = scan_ts(s, b":.") {
        return (i64::from(v[0]) * 60 + i64::from(v[1])) * 100 + i64::from(v[2]);
    }
    if let Some(v) = scan_ts(s, b":") {
        return (i64::from(v[0]) * 60 + i64::from(v[1])) * 100;
    }
    if let Some(v) = scan_ts(s, b".") {
        return i64::from(v[0]) * 100 + i64::from(v[1]);
    }
    // strtoll(s, NULL, 10) * 100ULL, converted back to int64_t (wraps).
    let v = Scan::new(s).long_long().unwrap_or(0);
    v.wrapping_mul(100)
}

/// RealText demuxer (`realtext_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct RealTextDemuxer {
    q: SubQueue,
}

impl RealTextDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `realtext_probe`: the document starts with `<window` (case-blind).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        let mut tr = TextReader::new(&mut io);
        let mut buf = [0u8; 7];
        tr.read_into(&mut buf);
        if strncasecmp_eq(&buf, b"<window", 7) {
            AVPROBE_SCORE_EXTENSION
        } else {
            0
        }
    }
}

impl RealTextDemuxer {
    /// `ff_subtitles_read_seek` as wired by `.read_seek2`.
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

impl InputFormat for RealTextDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "realtext"
    }

    fn long_name(&self) -> &'static str {
        "RealText subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        ctx.streams[0].time_base = AVRational::new(1, 100);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_REALTEXT;

        // Default duration is 60 seconds.
        let mut duration = read_ts(b"60");
        let mut tr = TextReader::new(io);
        let mut buf: Vec<u8> = Vec::new();
        let mut c: u8 = 0;

        while !tr.eof() {
            let pos = tr.pos() - i64::from(c != 0);
            let n = extract_next_text_chunk(&mut tr, &mut buf, &mut c);
            if n < 0 {
                return Err(n);
            }
            if n == 0 {
                break;
            }

            if strncasecmp_eq(&buf, b"<window", 7) {
                // Save header to extradata.
                let p = smil_attr_ptr(&buf, b"duration");
                if !ctx.streams[0].codecpar.extradata.is_empty() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(off) = p {
                    duration = read_ts(&buf[off..]);
                }
                // av_strdup(buf.str): NUL-terminated copy, size buf.len + 1.
                let mut extra = buf.clone();
                extra.push(0);
                ctx.streams[0].codecpar.extradata = extra;
            } else {
                // A <time> tag starts a new event, anything else merges.
                let merge = !strncasecmp_eq(&buf, b"<time", 5);
                let idx = self.q.insert(&buf, merge);
                if !merge {
                    let begin = smil_attr_ptr(&buf, b"begin");
                    let end = smil_attr_ptr(&buf, b"end");
                    let endi = end.map_or(0, |off| read_ts(&buf[off..]));
                    let sub = &mut self.q.subs[idx];
                    sub.pos = pos;
                    sub.pts = begin.map_or(0, |off| read_ts(&buf[off..]));
                    sub.duration = if end.is_some()
                        && endi > sub.pts
                        && (endi as u64).wrapping_sub(sub.pts as u64) <= i64::MAX as u64
                    {
                        endi - sub.pts
                    } else {
                        duration
                    };
                }
            }
            buf.clear();
        }

        self.q.finalize();
        ctx.format_name = "realtext".to_string();
        ctx.format_long_name = "RealText subtitle format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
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
            crate::srt::subtitles::AVSEEK_FLAG_BYTE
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

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF};

    const BASIC: &[u8] = b"<window duration=\"10\">\n<time begin=\"1\" end=\"3\">Hello\n\
<time begin=\"5\">World\n<br>\nTail\n</window>";

    fn demux(data: &[u8]) -> (RealTextDemuxer, AVFormatContext, MemoryIo) {
        let mut d = RealTextDemuxer::new();
        let mut ctx = AVFormatContext::new("t.rt");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(RealTextDemuxer::probe_bytes(BASIC), 50);
        assert_eq!(RealTextDemuxer::probe_bytes(b"<WINDOW duration=1>"), 50);
        assert_eq!(RealTextDemuxer::probe_bytes(b"\xEF\xBB\xBF<window>"), 50);
        assert_eq!(RealTextDemuxer::probe_bytes(b"<win"), 0);
        assert_eq!(RealTextDemuxer::probe_bytes(b"junk"), 0);
        assert_eq!(RealTextDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn read_ts_cascade() {
        assert_eq!(read_ts(b"60"), 6000);
        assert_eq!(read_ts(b"1:02.3"), 6203);
        assert_eq!(read_ts(b"0:01.50"), 150);
        assert_eq!(read_ts(b"1:2:3.4"), 372304);
        assert_eq!(read_ts(b"1:2:3"), 372300);
        assert_eq!(read_ts(b"65"), 6500);
        // wrapped unsigned multiply: -1 * 100ULL -> -100
        assert_eq!(read_ts(b"-1"), -100);
        assert_eq!(read_ts(b"junk"), 0);
    }

    #[test]
    fn extradata_and_packets() {
        let (mut d, mut ctx, mut io) = demux(BASIC);
        let st = &ctx.streams[0];
        assert_eq!(st.time_base, AVRational::new(1, 100));
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_REALTEXT);
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        assert_eq!(
            st.codecpar.extradata,
            b"<window duration=\"10\">\0".to_vec()
        );

        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (0, 0, -1));
        assert_eq!(p.data(), b"\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (100, 200, 23));
        assert_eq!(p.data(), b"<time begin=\"1\" end=\"3\">Hello\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (500, 1000, 53));
        assert_eq!(p.data(), b"<time begin=\"5\">World\n<br>\nTail\n</window>");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn second_window_is_invalid_data() {
        let mut d = RealTextDemuxer::new();
        let mut ctx = AVFormatContext::new("t.rt");
        let mut io = MemoryIo::from_slice(b"<window>\n<window></window>");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn seek_to_pts() {
        let (mut d, mut ctx, mut io) = demux(BASIC);
        d.read_seek(&mut ctx, &mut io, 100, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 100);
        // search_sub_ts() returns the entry *before* ts for adjacent entries,
        // so a seek to the last pts lands on the previous packet (upstream).
        d.read_seek(&mut ctx, &mut io, 500, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 100);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
