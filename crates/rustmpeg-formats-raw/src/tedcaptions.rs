//! TED Talks captions demuxer - port of `libavformat/tedcaptionsdec.c`
//! (`ff_tedcaptions_demuxer`), FFmpeg release/9.1.
//!
//! The format is a small JSON-like document:
//!
//! ```json
//! { "captions": [ { "startOfParagraph": true, "content": "...",
//!                   "startTime": 123, "duration": 456 }, ... ] }
//! ```
//!
//! `parse_file` is a byte-at-a-time recursive-descent parser (no allocation
//! beyond the AVBPrint accumulators) that runs entirely inside `read_header`;
//! the resulting events are stored in a local `FFDemuxSubtitlesQueue` port.
//! `start_time` (default 15000 ms) is added to every packet pts, the stream
//! time base is 1/1000, and `st->duration` is the last event's pts+duration.
//!
//! The probe scores `AVPROBE_SCORE_MAX` when all five tags (`"captions"`,
//! `"duration"`, `"content"`, `"startOfParagraph"`, `"startTime"`) are found
//! followed by `:`, `AVPROBE_SCORE_EXTENSION` for any subset.
//!
//! Documented limit: the local `InputFormat::read_seek` trait only carries a
//! single timestamp, so the full upstream `read_seek2(min_ts, ts, max_ts)`
//! semantics are approximated with `min_ts = i64::MIN`, `max_ts = i64::MAX`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_TEXT, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_UNLIMITED};
use rustmpeg_util::error::averror;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational, pkt_flag,
};

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);

/// `AVPROBE_SCORE_MAX` / `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// Default `start_time` option (ms).
const DEFAULT_START_TIME: i64 = 15000;

/// `AVSEEK_FLAG_FRAME` / `AVSEEK_FLAG_BYTE` (avio.h).
const AVSEEK_FLAG_BACKWARD: i32 = 1;
const AVSEEK_FLAG_BYTE: i32 = 2;
const AVSEEK_FLAG_FRAME: i32 = 4;

/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = -34;
/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = -38;

/// `FFDIFFSIGN(a, b)`.
fn ffdiffsign(a: i64, b: i64) -> i32 {
    i32::from(a > b) - i32::from(a < b)
}

/// `strcmp`-style equality (both sides truncated at the first NUL).
fn cstr_eq(a: &[u8], b: &[u8]) -> bool {
    fn z(s: &[u8]) -> &[u8] {
        &s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())]
    }
    z(a) == z(b)
}

/// Local port of `FFDemuxSubtitlesQueue` (one per subtitle stream).
#[derive(Debug, Default)]
struct SubtitleQueue {
    subs: Vec<AVPacket>,
    current_sub_idx: usize,
    keep_duplicates: bool,
}

impl SubtitleQueue {
    /// `nb_subs`.
    fn nb_subs(&self) -> usize {
        self.subs.len()
    }

    /// `ff_subtitles_queue_insert` (subtitles.c).
    fn insert(&mut self, event: &[u8], merge: bool) -> Option<usize> {
        if merge && !self.subs.is_empty() {
            let idx = self.subs.len() - 1;
            let mut data = self.subs[idx].data().to_vec();
            data.extend_from_slice(event);
            let mut merged = AVPacket::new(&data);
            merged.pts = self.subs[idx].pts;
            merged.dts = self.subs[idx].dts;
            merged.flags = self.subs[idx].flags;
            merged.pos = self.subs[idx].pos;
            merged.stream_index = self.subs[idx].stream_index;
            merged.duration = self.subs[idx].duration;
            merged.time_base = self.subs[idx].time_base;
            self.subs[idx] = merged;
            Some(idx)
        } else {
            let mut sub = AVPacket::new(event);
            sub.flags |= pkt_flag::KEY;
            sub.pts = 0;
            sub.dts = 0;
            sub.pos = -1;
            self.subs.push(sub);
            Some(self.subs.len() - 1)
        }
    }

    /// `ff_subtitles_queue_insert_bprint` (subtitles.c).
    fn insert_bprint(&mut self, event: &AVBPrint, merge: bool) -> Option<usize> {
        if !event.av_bprint_is_complete() {
            return None;
        }
        self.insert(event.as_bytes(), merge)
    }

    /// `cmp_pkt_sub_ts_pos`.
    fn cmp_ts_pos(a: &AVPacket, b: &AVPacket) -> std::cmp::Ordering {
        if a.pts == b.pts {
            ffdiffsign(a.pos, b.pos)
        } else {
            ffdiffsign(a.pts, b.pts)
        }
        .cmp(&0)
    }

    /// `drop_dups`.
    fn drop_dups(&mut self) {
        let mut drop = 0usize;
        for i in 1..self.subs.len() {
            let last_id = i - 1 - drop;
            let (a, b) = (&self.subs[i], &self.subs[last_id]);
            if a.pts == b.pts
                && a.duration == b.duration
                && a.stream_index == b.stream_index
                && cstr_eq(a.data(), b.data())
            {
                drop += 1;
            } else if drop > 0 {
                self.subs.swap(last_id + 1, i);
            }
        }
        if drop > 0 {
            self.subs.truncate(self.subs.len() - drop);
        }
    }

    /// `ff_subtitles_queue_finalize`.
    fn finalize(&mut self) {
        if self.subs.is_empty() {
            return;
        }
        self.subs.sort_by(Self::cmp_ts_pos);
        for i in 0..self.subs.len() {
            if self.subs[i].duration < 0
                && i < self.subs.len() - 1
                && (self.subs[i + 1].pts as u64).wrapping_sub(self.subs[i].pts as u64) <= i64::MAX as u64
            {
                self.subs[i].duration = self.subs[i + 1].pts.wrapping_sub(self.subs[i].pts);
            }
        }
        if !self.keep_duplicates {
            self.drop_dups();
        }
    }

    /// `ff_subtitles_queue_read_packet`.
    fn read_packet(&mut self) -> Result<AVPacket, i32> {
        if self.current_sub_idx == self.subs.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = self.subs[self.current_sub_idx].clone();
        pkt.dts = pkt.pts;
        self.current_sub_idx += 1;
        Ok(pkt)
    }

    /// `search_sub_ts`.
    fn search_sub_ts(&self, ts: i64) -> Result<usize, i32> {
        if self.subs.is_empty() {
            return Err(AVERROR_ERANGE);
        }
        let mut s1 = 0usize;
        let mut s2 = self.subs.len() - 1;
        loop {
            if s1 == s2 {
                return Ok(s1);
            }
            if s1 == s2 - 1 {
                return Ok(if self.subs[s1].pts <= self.subs[s2].pts { s1 } else { s2 });
            }
            let mid = (s1 + s2) / 2;
            if self.subs[mid].pts <= ts {
                s1 = mid;
            } else {
                s2 = mid;
            }
        }
    }

    /// `ff_subtitles_queue_seek`.
    fn seek(&mut self, stream_index: i32, min_ts: i64, ts: i64, max_ts: i64, flags: i32) -> Result<(), i32> {
        if flags & AVSEEK_FLAG_BYTE != 0 {
            return Err(AVERROR_ENOSYS);
        } else if flags & AVSEEK_FLAG_FRAME != 0 {
            if ts < 0 || ts >= self.subs.len() as i64 {
                return Err(AVERROR_ERANGE);
            }
            self.current_sub_idx = ts as usize;
        } else {
            let mut idx = self.search_sub_ts(ts)?;

            let mut i = idx;
            while i < self.subs.len() && self.subs[i].pts < min_ts {
                if stream_index == -1 || self.subs[i].stream_index == stream_index {
                    idx = i;
                }
                i += 1;
            }
            let mut i = idx;
            while i > 0 && self.subs[i].pts > max_ts {
                if stream_index == -1 || self.subs[i].stream_index == stream_index {
                    idx = i;
                }
                i -= 1;
            }

            let ts_selected = self.subs[idx].pts;
            if ts_selected < min_ts || ts_selected > max_ts {
                return Err(AVERROR_ERANGE);
            }

            // look back in the latest subtitles for overlapping subtitles
            let mut i = idx as i64 - 1;
            while i >= 0 {
                let pts = self.subs[i as usize].pts;
                if self.subs[i as usize].duration <= 0
                    || (stream_index != -1 && self.subs[i as usize].stream_index != stream_index)
                {
                    i -= 1;
                    continue;
                }
                if pts >= min_ts && pts > ts_selected - self.subs[i as usize].duration {
                    idx = i as usize;
                } else {
                    break;
                }
                i -= 1;
            }

            if stream_index == -1 {
                while idx > 0 && self.subs[idx - 1].pts == self.subs[idx].pts {
                    idx -= 1;
                }
            }

            self.current_sub_idx = idx;
        }
        Ok(())
    }

    /// `ff_subtitles_queue_clean`.
    fn clean(&mut self) {
        self.subs.clear();
        self.current_sub_idx = 0;
    }
}

/// `BETWEEN(a, amin, amax)` (tedcaptionsdec.c).
fn between(a: i32, amin: i32, amax: i32) -> bool {
    ((a - amin) as u32) <= (amax - amin) as u32
}

/// `HEX_DIGIT_TEST(c)`.
fn hex_digit_test(c: i32) -> bool {
    between(c, '0' as i32, '9' as i32) || between(c | 32, 'a' as i32, 'z' as i32)
}

/// `HEX_DIGIT_VAL(c)`.
fn hex_digit_val(c: i32) -> u32 {
    if c <= '9' as i32 {
        (c - '0' as i32) as u32
    } else {
        ((c | 32) - 'a' as i32 + 10) as u32
    }
}

/// `ERR_CODE(c)`.
fn err_code(c: i32) -> i32 {
    if c < 0 { c } else { AVERROR_INVALIDDATA }
}

/// `av_log2` for the non-negative ints this code uses (floor(log2); 0 -> 0).
fn av_log2(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

/// `av_bprint_utf8` (tedcaptionsdec.c).
fn av_bprint_utf8(bp: &mut AVBPrint, c: u32) {
    if c <= 0x7F {
        bp.av_bprint_chars(c as u8, 1);
        return;
    }
    let bytes = (av_log2(c) - 2) / 5;
    let first = ((c >> (bytes * 6)) | ((0xFF80u32 >> bytes) & 0xFF)) as u8;
    bp.av_bprint_chars(first, 1);
    for i in (0..bytes).rev() {
        let b = (((c >> (i * 6)) & 0x3F) | 0x80) as u8;
        bp.av_bprint_chars(b, 1);
    }
}

/// Byte-at-a-time parser state (`AVIOContext *pb` + `int cur_byte`).
struct TcParser<'a> {
    io: &'a mut dyn AvioRead,
    cur_byte: i32,
}

impl<'a> TcParser<'a> {
    fn new(io: &'a mut dyn AvioRead) -> Self {
        Self { io, cur_byte: 0 }
    }

    /// `next_byte`.
    fn next_byte(&mut self) {
        let mut b = [0u8; 1];
        self.cur_byte = match self.io.avio_read(&mut b) {
            Ok(n) if n > 0 => i32::from(b[0]),
            Ok(_) => AVERROR_EOF,
            Err(e) => e,
        };
    }

    /// `skip_spaces`.
    fn skip_spaces(&mut self) {
        while self.cur_byte == b' ' as i32
            || self.cur_byte == b'\t' as i32
            || self.cur_byte == b'\n' as i32
            || self.cur_byte == b'\r' as i32
        {
            self.next_byte();
        }
    }

    /// `expect_byte`.
    fn expect_byte(&mut self, c: u8) -> i32 {
        self.skip_spaces();
        if self.cur_byte != c as i32 {
            return err_code(self.cur_byte);
        }
        self.next_byte();
        0
    }

    /// `parse_string`.
    fn parse_string(&mut self, bp: &mut AVBPrint, full: bool) -> i32 {
        let ret = self.expect_byte(b'"');
        if ret < 0 {
            return ret;
        }
        while self.cur_byte > 0 && self.cur_byte != '"' as i32 {
            if self.cur_byte == '\\' as i32 {
                self.next_byte();
                if self.cur_byte < 0 {
                    return AVERROR_INVALIDDATA;
                }
                if (self.cur_byte | 32) == 'u' as i32 {
                    let mut chr: u32 = 0;
                    for _ in 0..4 {
                        self.next_byte();
                        if !hex_digit_test(self.cur_byte) {
                            return err_code(self.cur_byte);
                        }
                        chr = chr * 16 + hex_digit_val(self.cur_byte);
                    }
                    av_bprint_utf8(bp, chr);
                } else {
                    bp.av_bprint_chars(self.cur_byte as u8, 1);
                }
            } else {
                bp.av_bprint_chars(self.cur_byte as u8, 1);
            }
            self.next_byte();
        }
        let ret = self.expect_byte(b'"');
        if ret < 0 {
            return ret;
        }
        if full && !bp.av_bprint_is_complete() {
            return AVERROR_ENOMEM;
        }
        0
    }

    /// `parse_label`.
    fn parse_label(&mut self, bp: &mut AVBPrint) -> i32 {
        bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        let ret = self.parse_string(bp, false);
        if ret < 0 {
            return ret;
        }
        let ret = self.expect_byte(b':');
        if ret < 0 {
            return ret;
        }
        0
    }

    /// `parse_boolean`.
    fn parse_boolean(&mut self, result: &mut i32) -> i32 {
        self.skip_spaces();
        for (i, text) in ["false", "true"].iter().enumerate() {
            let bytes = text.as_bytes();
            if self.cur_byte != bytes[0] as i32 {
                continue;
            }
            let mut p = 0usize;
            while p < bytes.len() {
                if self.cur_byte != bytes[p] as i32 {
                    return AVERROR_INVALIDDATA;
                }
                p += 1;
                self.next_byte();
            }
            if between(self.cur_byte | 32, 'a' as i32, 'z' as i32) {
                return AVERROR_INVALIDDATA;
            }
            *result = i as i32;
            return 0;
        }
        AVERROR_INVALIDDATA
    }

    /// `parse_int`.
    fn parse_int(&mut self, result: &mut i64) -> i32 {
        let mut val: i64 = 0;
        self.skip_spaces();
        if (self.cur_byte as u32).wrapping_sub('0' as u32) > 9 {
            return AVERROR_INVALIDDATA;
        }
        while between(self.cur_byte, '0' as i32, '9' as i32) {
            if val > i64::from(i32::MAX) / 10 - i64::from(self.cur_byte - '0' as i32) {
                return AVERROR_INVALIDDATA;
            }
            val = val * 10 + i64::from(self.cur_byte - '0' as i32);
            self.next_byte();
        }
        *result = val;
        0
    }

    /// `parse_file`. The C `fail:` label only finalizes the content bprint
    /// (a no-op once dropped) and returns `ret`, so each `goto fail` maps to a
    /// plain `return`.
    fn parse_file(&mut self, subs: &mut SubtitleQueue) -> i32 {
        let mut content = AVBPrint::default();
        content.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        let mut label = AVBPrint::default();
        let mut start_of_par: i32 = 0;
        let mut ret: i32;

        self.next_byte();
        ret = self.expect_byte(b'{');
        if ret < 0 {
            return AVERROR_INVALIDDATA;
        }
        ret = self.parse_label(&mut label);
        if ret < 0 || !cstr_eq(label.as_bytes(), b"captions") {
            return AVERROR_INVALIDDATA;
        }
        ret = self.expect_byte(b'[');
        if ret < 0 {
            return AVERROR_INVALIDDATA;
        }
        loop {
            let mut start = AV_NOPTS_VALUE;
            let mut duration = AV_NOPTS_VALUE;
            ret = self.expect_byte(b'{');
            if ret < 0 {
                return ret;
            }
            let pos = self.io.avio_tell() - 1;
            loop {
                ret = self.parse_label(&mut label);
                if ret < 0 {
                    return ret;
                }
                if cstr_eq(label.as_bytes(), b"startOfParagraph") {
                    ret = self.parse_boolean(&mut start_of_par);
                    if ret < 0 {
                        return ret;
                    }
                } else if cstr_eq(label.as_bytes(), b"content") {
                    ret = self.parse_string(&mut content, true);
                    if ret < 0 {
                        return ret;
                    }
                } else if cstr_eq(label.as_bytes(), b"startTime") {
                    ret = self.parse_int(&mut start);
                    if ret < 0 {
                        return ret;
                    }
                } else if cstr_eq(label.as_bytes(), b"duration") {
                    ret = self.parse_int(&mut duration);
                    if ret < 0 {
                        return ret;
                    }
                } else {
                    return AVERROR_INVALIDDATA;
                }
                self.skip_spaces();
                if self.cur_byte != ',' as i32 {
                    break;
                }
                self.next_byte();
            }
            ret = self.expect_byte(b'}');
            if ret < 0 {
                return ret;
            }

            if content.len() == 0 || start == AV_NOPTS_VALUE || duration == AV_NOPTS_VALUE {
                return AVERROR_INVALIDDATA;
            }
            let pkt_idx = match subs.insert_bprint(&content, false) {
                Some(i) => i,
                None => return AVERROR_ENOMEM,
            };
            subs.subs[pkt_idx].pos = pos;
            subs.subs[pkt_idx].pts = start;
            subs.subs[pkt_idx].duration = duration;
            content.av_bprint_clear();

            self.skip_spaces();
            if self.cur_byte != ',' as i32 {
                break;
            }
            self.next_byte();
        }
        ret = self.expect_byte(b']');
        if ret < 0 {
            return ret;
        }
        ret = self.expect_byte(b'}');
        if ret < 0 {
            return ret;
        }
        self.skip_spaces();
        if self.cur_byte != AVERROR_EOF {
            return err_code(self.cur_byte);
        }
        let _ = start_of_par;
        0
    }
}

/// `tedcaptions_read_probe` (libavformat/tedcaptionsdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    const TAGS: [&[u8]; 5] = [
        b"\"captions\"",
        b"\"duration\"",
        b"\"content\"",
        b"\"startOfParagraph\"",
        b"\"startTime\"",
    ];

    // The probe buffer is NUL-terminated; strstr/strspn stop at the first NUL.
    let nul = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    let s = &data[..nul];

    let lead = s.iter().position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n')).unwrap_or(s.len());
    if s.get(lead) != Some(&b'{') {
        return 0;
    }

    let mut count = 0i32;
    for tag in TAGS {
        // strstr: first occurrence of the tag.
        let Some(pos) = s.windows(tag.len()).position(|w| w == tag) else {
            continue;
        };
        let mut t = pos + tag.len();
        // strspn(t, " \t\r\n")
        while matches!(s.get(t), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            t += 1;
        }
        if s.get(t) == Some(&b':') {
            count += 1;
        }
    }

    if count == TAGS.len() as i32 {
        AVPROBE_SCORE_MAX
    } else if count != 0 {
        AVPROBE_SCORE_EXTENSION
    } else {
        0
    }
}

/// TED Talks captions demuxer (`ff_tedcaptions_demuxer`).
#[derive(Debug)]
pub struct TedCaptionsDemuxer {
    /// `start_time` AVOption (ms), default 15000.
    pub start_time: i64,
    subs: SubtitleQueue,
}

impl Default for TedCaptionsDemuxer {
    fn default() -> Self {
        Self { start_time: DEFAULT_START_TIME, subs: SubtitleQueue::default() }
    }
}

impl TedCaptionsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for TedCaptionsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "tedcaptions"
    }

    fn long_name(&self) -> &'static str {
        "TED Talks captions"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        let mut parser = TcParser::new(io);
        let ret = parser.parse_file(&mut self.subs);
        if ret < 0 {
            return Err(ret);
        }
        self.subs.finalize();
        for sub in &mut self.subs.subs {
            sub.pts += self.start_time;
        }

        let last = self
            .subs
            .subs
            .last()
            .ok_or(AVERROR_INVALIDDATA)?
            .clone();

        let st = &mut ctx.streams[0];
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_TEXT;
        st.time_base = AVRational::new(1, 1000);
        st.start_time = 0;
        st.duration = last.pts + last.duration;

        ctx.format_name = "tedcaptions".to_string();
        ctx.format_long_name = "TED Talks captions".to_string();
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        self.subs.read_packet()
    }

    fn read_seek(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioRead, ts: i64, by_bytes: bool) -> Result<(), i32> {
        // Local trait carries a single timestamp; approximate read_seek2 with
        // the full min/max range.
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.subs.seek(-1, i64::MIN, ts, i64::MAX, flags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        br#"{ "captions": [ { "startOfParagraph": true, "content": "Hello", "startTime": 100, "duration": 50 }, { "startOfParagraph": false, "content": "World", "startTime": 200, "duration": 60 } ] }"#.to_vec()
    }

    #[test]
    fn probe_rejects_empty() {
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_rejects_no_brace() {
        assert_eq!(probe_bytes(b"hello"), 0);
    }

    #[test]
    fn probe_scores_full() {
        assert_eq!(probe_bytes(&sample()), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn probe_scores_partial() {
        let data = b"{ \"captions\": [ { \"content\": \"x\" } ] }";
        assert_eq!(probe_bytes(data), AVPROBE_SCORE_EXTENSION);
    }

    #[test]
    fn parse_and_demux() {
        let data = sample();
        let mut demux = TedCaptionsDemuxer::new();
        assert!(demux.probe(&data) > 0);
        let mut ctx = AVFormatContext::new("x.tedcaptions");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_TEXT);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        // start_time 15000 added: last pts 200 + 15000 = 15200, duration 60.
        assert_eq!(st.duration, 15260);

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.pts, 15100);
        assert_eq!(p0.duration, 50);
        assert_eq!(p0.data(), b"Hello");
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pts, 15200);
        assert_eq!(p1.duration, 60);
        assert_eq!(p1.data(), b"World");
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn parse_escape_unicode() {
        // "content": "A\u00e9B" -> A C3 A9 B (UTF-8 for é).
        let data = "{ \"captions\": [ { \"content\": \"A\\u00e9B\", \"startTime\": 0, \"duration\": 10 } ] }";
        let mut demux = TedCaptionsDemuxer::new();
        let mut ctx = AVFormatContext::new("x.tedcaptions");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data.as_bytes());
        demux.read_header(&mut ctx, &mut io).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), b"A\xc3\xa9B");
    }

    #[test]
    fn parse_rejects_empty_captions() {
        let data = br#"{ "captions": [] }"#;
        let mut demux = TedCaptionsDemuxer::new();
        let mut ctx = AVFormatContext::new("x.tedcaptions");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data[..]);
        assert!(demux.read_header(&mut ctx, &mut io).is_err());
    }
}
