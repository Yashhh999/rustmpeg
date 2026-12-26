//! PJS (Phoenix Japanimation Society) subtitle demuxer - port of
//! `libavformat/pjsdec.c`.
//!
//! Lines are `start,end,"text"` with millisecond timestamps; the time base
//! is 1/10 (deciseconds) like MPL2. The payload is everything between the
//! timestamp and the first `"` after it (the quote is overwritten with a
//! NUL in C). `duration` is an `int`: a span above INT_MAX rejects the line
//! (`AV_NOPTS_VALUE`), as does `end < start`.
//!
//! Traps carried over from C:
//! - a line with valid timestamps but no quote still queues an **empty**
//!   packet (the payload pointer ends at the string terminator);
//! - the payload pointer advance happens before the duration range check,
//!   but the line is skipped either way;
//! - the probe requires the closing quote to sit before the first CR/LF;
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   `avformat_find_stream_info`), so it stays `AV_NOPTS_VALUE` here.

use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PJS, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::AVPacket;

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `read_ts(char **line, int *duration)`: returns the pts on success and
/// advances `p` past the opening quote (if any).
#[allow(clippy::cast_sign_loss)] // C unsigned comparison, bit pattern preserved
fn read_ts(line: &[u8], p: &mut usize) -> Option<(i64, i32)> {
    // sscanf(*line, "%"SCNd64",%"SCNd64, &start, &end) == 2
    let mut sc = Scan::new(line);
    let start = sc.long_long()?;
    if !sc.ch(b',') {
        return None;
    }
    let end = sc.long_long()?;

    let q = strcspn(line, b"\"");
    // *line += strcspn(*line, "\""); *line += !!**line;
    *p += q + usize::from(line.get(q).is_some_and(|&c| c != 0));

    if end < start || (end as u64).wrapping_sub(start as u64) > i32::MAX as u64 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)] // the range check guarantees it fits
    let duration = (end - start) as i32;
    Some((start, duration))
}

/// PJS demuxer (`pjs_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct PjsDemuxer {
    q: SubQueue,
}

impl PjsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `pjs_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let s = c_str(data);
        // sscanf(ptr, "%"SCNd64",%"SCNd64",%c", ...) == 3
        let mut sc = Scan::new(s);
        if sc.long_long().is_some()
            && sc.ch(b',')
            && sc.long_long().is_some()
            && sc.ch(b',')
            && sc.any().is_some()
        {
            let q1 = strcspn(s, b"\"");
            // ptr + q1 + 1 may point one past the NUL (AVIO padding reads 0).
            let rest = if q1 < s.len() { &s[q1 + 1..] } else { &[] };
            let q2 = q1 + strcspn(rest, b"\"") + 1;
            if strcspn(s, b"\r\n") > q2 {
                return AVPROBE_SCORE_MAX;
            }
        }
        0
    }
}

impl PjsDemuxer {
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

impl InputFormat for PjsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "pjs"
    }

    fn long_name(&self) -> &'static str {
        "PJS (Phoenix Japanimation Society) subtitles"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        set_pts_info(&mut ctx.streams[0].time_base, 1, 10);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_PJS;

        while !io.avio_eof() {
            let pos = io.avio_tell();
            let mut line = get_line(io, 4096);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));
            let mut p = 0usize;
            if let Some((pts, duration)) = read_ts(&line, &mut p) {
                // p[strcspn(p, "\"")] = 0;
                let len = strcspn(&line[p.min(line.len())..], b"\"");
                let payload = line.get(p..p + len).unwrap_or(&[]);
                let idx = self.q.insert(payload, false);
                let sub = &mut self.q.subs[idx];
                sub.pos = pos;
                sub.pts = pts;
                sub.duration = i64::from(duration);
            }
        }

        self.q.finalize();
        ctx.format_name = "pjs".to_string();
        ctx.format_long_name = "PJS (Phoenix Japanimation Society) subtitles".to_string();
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

    const SAMPLE: &[u8] = b"100,200,\"First line\"\n300,350,\"Second\"\n\
400,300,\"Backwards\"\n500,600,No quote\nnot a timestamp\n";

    fn demux(data: &[u8]) -> (PjsDemuxer, AVFormatContext, MemoryIo) {
        let mut d = PjsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.pjs");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(PjsDemuxer::probe_bytes(SAMPLE), 100);
        assert_eq!(PjsDemuxer::probe_bytes(b"1,2,\"x\""), 100);
        // Closing quote must be before the line break.
        assert_eq!(PjsDemuxer::probe_bytes(b"1,2,\"x\n"), 0);
        // No quote at all.
        assert_eq!(PjsDemuxer::probe_bytes(b"1,2,x\n"), 0);
        // Needs the third %c.
        assert_eq!(PjsDemuxer::probe_bytes(b"1,2"), 0);
        assert_eq!(PjsDemuxer::probe_bytes(b"plain text\n"), 0);
    }

    #[test]
    fn timestamps_and_pointer() {
        let mut p = 0usize;
        assert_eq!(read_ts(b"100,200,\"Hi\"", &mut p), Some((100, 100)));
        assert_eq!(&b"100,200,\"Hi\""[p..], b"Hi\"");
        // Backwards span -> rejected, but the pointer still advanced.
        let mut p = 0usize;
        assert_eq!(read_ts(b"400,300,\"B\"", &mut p), None);
        assert_eq!(&b"400,300,\"B\""[p..], b"B\"");
        // Span above INT_MAX -> rejected.
        let mut p = 0usize;
        assert_eq!(read_ts(b"0,2147483648,\"x\"", &mut p), None);
        let mut p = 0usize;
        assert_eq!(read_ts(b"0,2147483647,\"x\"", &mut p), Some((0, i32::MAX)));
        // No quote: pointer stops at the terminator.
        let mut p = 0usize;
        assert_eq!(read_ts(b"5,6,text", &mut p), Some((5, 1)));
        assert_eq!(p, 8);
    }

    #[test]
    fn packets_including_empty_payload() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        assert_eq!(
            ctx.streams[0].time_base,
            rustmpeg_util::AVRational::new(1, 10)
        );
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PJS);
        assert_eq!(ctx.streams[0].start_time, AV_NOPTS_VALUE);
        let expected: &[(i64, i64, i64, &[u8])] = &[
            (100, 100, 0, b"First line"),
            (300, 50, 21, b"Second"),
            // 500,600,No quote -> empty payload, duration 100.
            (500, 100, 58, b""),
        ];
        for (i, (pts, dur, pos, data)) in expected.iter().enumerate() {
            let p = d.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!(p.pts, *pts, "pkt {i}");
            assert_eq!(p.duration, *dur, "pkt {i}");
            assert_eq!(p.pos, *pos, "pkt {i}");
            assert_eq!(p.data(), *data, "pkt {i}");
        }
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn seek_to_pts() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        d.read_seek(&mut ctx, &mut io, 300, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 300);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
