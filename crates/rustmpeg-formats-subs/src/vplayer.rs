//! VPlayer subtitles demuxer - port of `libavformat/vplayerdec.c`.
//!
//! Each line starts with `hh:mm:ss[.ms]` followed by one of `:`, ` ` or `=`;
//! the rest of the line (after that separator) becomes one queued event.
//! The time base is 1/100 and the millisecond field is added verbatim
//! (`.5` means 5 ticks, not 500 ms).
//!
//! Traps carried over from C:
//! - the probe patterns use field widths (`%3d:%2d:%2d[.%2d]`), so hours
//!   longer than three digits do not probe as VPlayer even though
//!   `read_ts`'s unbounded `%d` would parse them.
//! - the `.ms` part is optional; the second `sscanf` attempt reuses the
//!   partial assignments of the first, but `ms` is only used when the
//!   first pattern assigned it.
//! - `st->start_time` is not set by `read_header`; upstream derives it in
//!   the generic packet layer, so it stays `AV_NOPTS_VALUE` here.

use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VPLAYER, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// One `sscanf` alternative of the probe (optionally with the `.ms` field);
/// returns the `%c` character when every conversion succeeded.
fn probe_ts(s: &[u8], with_ms: bool) -> Option<u8> {
    let mut sc = Scan::new(s);
    sc.int_width(3)?;
    if !sc.ch(b':') {
        return None;
    }
    sc.int_width(2)?;
    if !sc.ch(b':') {
        return None;
    }
    sc.int_width(2)?;
    if with_ms {
        if !sc.ch(b'.') {
            return None;
        }
        sc.int_width(2)?;
    }
    sc.any()
}

/// `%d:%d:%d.%d%c%n` - all five assignments plus the position.
fn scan_with_ms(line: &[u8]) -> Option<(i32, i32, i32, i32, u8, usize)> {
    let mut sc = Scan::new(line);
    let hh = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let mm = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let ss = sc.int()?;
    if !sc.ch(b'.') {
        return None;
    }
    let ms = sc.int()?;
    let c = sc.any()?;
    Some((hh, mm, ss, ms, c, sc.pos()))
}

/// `%d:%d:%d%c%n` - four assignments plus the position.
fn scan_no_ms(line: &[u8]) -> Option<(i32, i32, i32, u8, usize)> {
    let mut sc = Scan::new(line);
    let hh = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let mm = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let ss = sc.int()?;
    let c = sc.any()?;
    Some((hh, mm, ss, c, sc.pos()))
}

/// `read_ts(char **line)`: returns `AV_NOPTS_VALUE` or the pts in 1/100
/// ticks and advances `*p` by the `%n` consumed length.
fn read_ts(line: &[u8], p: &mut usize) -> i64 {
    // sscanf(*line, "%d:%d:%d.%d%c%n", ...) >= 5
    if let Some((hh, mm, ss, ms, c, len)) = scan_with_ms(line) {
        if matches!(c, b':' | b' ' | b'=') {
            *p = len;
            return (i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss)) * 100
                + i64::from(ms);
        }
        // The `||` short-circuits: the second pattern is not tried.
        return AV_NOPTS_VALUE;
    }
    // sscanf(*line, "%d:%d:%d%c%n", ...) >= 4
    match scan_no_ms(line) {
        Some((hh, mm, ss, c, len)) => {
            if matches!(c, b':' | b' ' | b'=') {
                *p = len;
                (i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss)) * 100
            } else {
                AV_NOPTS_VALUE
            }
        }
        None => AV_NOPTS_VALUE,
    }
}

/// VPlayer demuxer (`vplayer_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct VPlayerDemuxer {
    q: SubQueue,
}

impl VPlayerDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `vplayer_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let s = c_str(data);
        let c = probe_ts(s, true).or_else(|| probe_ts(s, false));
        match c {
            Some(b':' | b' ' | b'=') => AVPROBE_SCORE_MAX,
            _ => 0,
        }
    }
}

impl VPlayerDemuxer {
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

impl InputFormat for VPlayerDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vplayer"
    }

    fn long_name(&self) -> &'static str {
        "VPlayer subtitles"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        set_pts_info(&mut ctx.streams[0].time_base, 1, 100);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_VPLAYER;

        while !io.avio_eof() {
            let pos = io.avio_tell();
            let mut line = get_line(io, 4096);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));
            let mut p = 0usize;
            let pts_start = read_ts(&line, &mut p);
            if pts_start != AV_NOPTS_VALUE {
                let idx = self.q.insert(line.get(p..).unwrap_or(&[]), false);
                let sub = &mut self.q.subs[idx];
                sub.pos = pos;
                sub.pts = pts_start;
                sub.duration = -1;
            }
        }

        self.q.finalize();
        ctx.format_name = "vplayer".to_string();
        ctx.format_long_name = "VPlayer subtitles".to_string();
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

    const SAMPLE: &[u8] =
        b"00:00:01.00:Hello world\n00:00:03.50:Second line\n0:00:05 = Spaced separator\n\
00:00:07:No milliseconds\n00:00:09.25=Equals\nnot a timestamp\n";

    fn demux(data: &[u8]) -> (VPlayerDemuxer, AVFormatContext, MemoryIo) {
        let mut d = VPlayerDemuxer::new();
        let mut ctx = AVFormatContext::new("t.txt");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(VPlayerDemuxer::probe_bytes(SAMPLE), 100);
        assert_eq!(VPlayerDemuxer::probe_bytes(b"00:00:01:"), 100);
        assert_eq!(VPlayerDemuxer::probe_bytes(b"0:0:1.5:"), 100);
        // Width-limited hours: a fourth digit breaks the pattern.
        assert_eq!(VPlayerDemuxer::probe_bytes(b"1234:00:01:"), 0);
        // Separator must be one of ': ', '='.
        assert_eq!(VPlayerDemuxer::probe_bytes(b"00:00:01.00X"), 0);
        assert_eq!(VPlayerDemuxer::probe_bytes(b"00:00:01"), 0);
        assert_eq!(VPlayerDemuxer::probe_bytes(b"plain text\n"), 0);
    }

    #[test]
    fn ms_is_added_verbatim() {
        let mut p = 0usize;
        assert_eq!(read_ts(b"00:00:07.5:rest", &mut p), 705);
        assert_eq!(&b"00:00:07.5:rest"[p..], b"rest");
        let mut p = 0usize;
        assert_eq!(read_ts(b"00:00:07.50:rest", &mut p), 750);
        let mut p = 0usize;
        assert_eq!(read_ts(b"00:00:07:rest", &mut p), 700);
        let mut p = 0usize;
        assert_eq!(read_ts(b"00:00:07.5Xrest", &mut p), AV_NOPTS_VALUE);
    }

    #[test]
    fn packets_and_filled_durations() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        let st = &ctx.streams[0];
        assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 100));
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_VPLAYER);
        assert_eq!(st.start_time, AV_NOPTS_VALUE);

        let expected: &[(i64, i64, i64, &[u8])] = &[
            (100, 250, 0, b"Hello world"),
            (350, 150, 24, b"Second line"),
            (500, 200, 48, b"= Spaced separator"),
            (700, 225, 75, b"No milliseconds"),
            (925, -1, 100, b"Equals"),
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
        d.read_seek(&mut ctx, &mut io, 500, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 500);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
