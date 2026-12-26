//! AQTitle subtitle demuxer - port of `libavformat/aqtitledec.c`.
//!
//! Lines starting with `-->> <frame>` open a new event; every following
//! non-empty line is appended to it (`\n`-separated, merged into the same
//! packet). The frame numbers are scaled by the `subfps` option (default
//! 25/1), so the stream time base is `1/25` unless the option changes it.
//! A new marker closes the previous event by setting
//! `duration = frame - pts` when the frame is not before its PTS and the
//! unsigned difference is below `INT64_MAX`.
//!
//! Traps carried over from C:
//! - text before the first marker is queued with `pts = AV_NOPTS_VALUE` and
//!   `pos = 0` (the initial values), and `duration = -1`;
//! - `pos` is `avio_tell()` after the marker line, so it points at the first
//!   text line;
//! - a decreasing marker leaves the previous duration at -1 (the finalize
//!   pass then fills it from the next event in PTS order);
//! - the frame value persists across lines: a line that is not a marker does
//!   not reset it;
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   `avformat_find_stream_info`), so it stays `AV_NOPTS_VALUE`.

use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_TEXT};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// AQTitle demuxer (`aqt_read_header` + the shared queue).
#[derive(Debug)]
pub struct AqTitleDemuxer {
    q: SubQueue,
    /// `AQTitleContext.frame_rate` (AVOption `subfps`, default 25/1).
    frame_rate: AVRational,
}

impl Default for AqTitleDemuxer {
    fn default() -> Self {
        Self {
            q: SubQueue::default(),
            frame_rate: AVRational::new(25, 1),
        }
    }
}

impl AqTitleDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The `subfps` option: movie frame rate (default 25/1).
    #[must_use]
    pub fn with_frame_rate(mut self, frame_rate: AVRational) -> Self {
        self.frame_rate = frame_rate;
        self
    }

    /// Set the `subfps` option in place.
    pub fn set_frame_rate(&mut self, frame_rate: AVRational) {
        self.frame_rate = frame_rate;
    }

    /// `aqt_probe`: `sscanf(ptr, "-->> %d", &frame) == 1`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut sc = Scan::new(c_str(data));
        if sc.ch(b'-') && sc.ch(b'-') && sc.ch(b'>') && sc.ch(b'>') && sc.int().is_some() {
            AVPROBE_SCORE_EXTENSION
        } else {
            0
        }
    }
}

impl AqTitleDemuxer {
    /// `aqt_read_seek` (`ff_subtitles_queue_seek`) as wired by `.read_seek2`.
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

impl InputFormat for AqTitleDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "aqtitle"
    }

    fn long_name(&self) -> &'static str {
        "AQTitle subtitles"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        // avpriv_set_pts_info(st, 64, frame_rate.den, frame_rate.num)
        set_pts_info(
            &mut ctx.streams[0].time_base,
            self.frame_rate.den as u32,
            self.frame_rate.num as u32,
        );
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_TEXT;

        let mut new_event = true;
        let mut pos: i64 = 0;
        let mut frame: i64 = AV_NOPTS_VALUE;
        let mut sub: Option<usize> = None;

        while !io.avio_eof() {
            let mut line = get_line(io, 4096);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));

            // sscanf(line, "-->> %" SCNd64, &frame) == 1
            let mut sc = Scan::new(&line);
            let parsed = if sc.ch(b'-') && sc.ch(b'-') && sc.ch(b'>') && sc.ch(b'>') {
                sc.long_long()
            } else {
                None
            };

            if let Some(f) = parsed {
                frame = f;
                new_event = true;
                pos = io.avio_tell();
                if let Some(idx) = sub {
                    let s = &mut self.q.subs[idx];
                    // frame >= sub->pts && (uint64_t)frame - sub->pts < INT64_MAX
                    if frame >= s.pts
                        && (frame as u64).wrapping_sub(s.pts as u64) < i64::MAX as u64
                    {
                        s.duration = frame - s.pts;
                    }
                    sub = None;
                }
            } else if !line.is_empty() {
                if !new_event {
                    // ff_subtitles_queue_insert(q, "\n", 1, merge = 1); the
                    // returned pointer is immediately overwritten in C too.
                    self.q.insert(b"\n", true);
                }
                let idx = self.q.insert(&line, !new_event);
                sub = Some(idx);
                if new_event {
                    let s = &mut self.q.subs[idx];
                    s.pts = frame;
                    s.duration = -1;
                    s.pos = pos;
                }
                new_event = false;
            }
        }

        self.q.finalize();
        ctx.format_name = "aqtitle".to_string();
        ctx.format_long_name = "AQTitle subtitles".to_string();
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
    use rustmpeg_util::AVERROR_EOF;

    const SAMPLE: &[u8] = b"-->> 25\nHello\nWorld\n\n-->> 50\nSecond line\n-->> 100\nThird\n";

    fn demux(data: &[u8]) -> (AqTitleDemuxer, AVFormatContext, MemoryIo) {
        let mut d = AqTitleDemuxer::new();
        let mut ctx = AVFormatContext::new("t.aqt");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(AqTitleDemuxer::probe_bytes(SAMPLE), 50);
        assert_eq!(AqTitleDemuxer::probe_bytes(b"-->> 1"), 50);
        // The space directive accepts no whitespace but %d needs a number.
        assert_eq!(AqTitleDemuxer::probe_bytes(b"-->>x\n"), 0);
        assert_eq!(AqTitleDemuxer::probe_bytes(b"-->>"), 0);
        assert_eq!(AqTitleDemuxer::probe_bytes(b"text only\n"), 0);
    }

    #[test]
    fn packets_merge_and_durations() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 25));
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_TEXT);
        assert_eq!(ctx.streams[0].start_time, AV_NOPTS_VALUE);
        let expected: &[(i64, i64, i64, &[u8])] = &[
            (25, 25, 8, b"Hello\nWorld"),
            (50, 50, 29, b"Second line"),
            (100, -1, 50, b"Third"),
        ];
        for (i, (pts, dur, pos, data)) in expected.iter().enumerate() {
            let p = d.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!((p.pts, p.duration, p.pos), (*pts, *dur, *pos), "pkt {i}");
            assert_eq!(p.data(), *data, "pkt {i}");
        }
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn decreasing_marker_and_no_event() {
        // The 50 marker is before the 100 event: no duration is set, and the
        // finalize pass sorts C first and fills its duration from A\nB.
        let (mut d, mut ctx, mut io) = demux(b"-->> 100\nA\nB\n-->> 50\nC\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (50, 50, 21));
        assert_eq!(p.data(), b"C");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (100, -1, 9));
        assert_eq!(p.data(), b"A\nB");

        // No marker at all: pts is AV_NOPTS_VALUE and pos stays 0.
        let (mut d, mut ctx, mut io) = demux(b"Just text\nMore text\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (AV_NOPTS_VALUE, -1, 0));
        assert_eq!(p.data(), b"Just text\nMore text");
    }

    #[test]
    fn crlf_positions() {
        let (mut d, mut ctx, mut io) = demux(b"-->> 10\r\nOne\r\nTwo\r\n-->> 20\r\nThree\r\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (10, 10, 9));
        assert_eq!(p.data(), b"One\nTwo");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (20, -1, 28));
        assert_eq!(p.data(), b"Three");
    }

    #[test]
    fn subfps_option() {
        let mut d = AqTitleDemuxer::new().with_frame_rate(AVRational::new(30, 1));
        let mut ctx = AVFormatContext::new("t.aqt");
        let mut io = MemoryIo::from_slice(b"-->> 60\nAt 30 fps\n-->> 90\nNext\n");
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 30));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration), (60, 30));
        d.set_frame_rate(AVRational::new(50, 1));
    }

    #[test]
    fn seek_to_pts() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        d.read_seek(&mut ctx, &mut io, 50, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 50);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
