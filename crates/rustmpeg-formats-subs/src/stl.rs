//! Spruce subtitle format demuxer - port of `libavformat/stldec.c`.
//!
//! Every line is either ignored or starts with two timecodes
//! `HH:MM:SS:FF , HH:MM:SS:FF , ` (each field scanned with a `%2d` width);
//! the text after the prefix becomes a queue packet with `pos` at the start
//! of the line, `pts` from the first timecode and `duration` from the
//! difference of both, in a 1/100 time base.
//!
//! Traps carried over from C:
//! - `get_pts` requires all eight `%2d` conversions *and* the trailing
//!   `" , "` before `%n`, so a line with a valid prefix but no final comma is
//!   rejected (sscanf returns 8, `len` stays 0);
//! - the payload is `strlen(p)` after the prefix, so a timestamp-only line
//!   queues an empty packet;
//! - `duration` is an `int` (the 64-bit difference is truncated on
//!   assignment);
//! - `pos` is `avio_tell()` *before* the line is read;
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   `avformat_find_stream_info`), so it stays `AV_NOPTS_VALUE`.

use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_STL};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::AVPacket;

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// Byte of a zero-padded C string (AVProbeData buffers have
/// `AVPROBE_PADDING_SIZE` zero bytes after `buf_size`; the Rust probe slice
/// does not, so out-of-range reads are modelled as 0).
fn at(data: &[u8], i: usize) -> u8 {
    data.get(i).copied().unwrap_or(0)
}

/// `ff_subtitles_next_line` (subtitles.h) on the C string at `start`:
/// `strcspn` to the next CR/LF/NUL, then all CRs and one LF.
fn next_line(data: &[u8], start: usize) -> usize {
    let mut n = 0usize;
    while at(data, start + n) != 0 && at(data, start + n) != b'\r' && at(data, start + n) != b'\n' {
        n += 1;
    }
    let mut p = start + n;
    while at(data, p) == b'\r' {
        p += 1;
        n += 1;
    }
    if at(data, p) == b'\n' {
        n += 1;
    }
    n
}

/// One `%*d:%*d:%*d:%*d` group of the probe's `sscanf`.
fn scan_timecode(sc: &mut Scan<'_>) -> bool {
    for i in 0..4 {
        if sc.int().is_none() {
            return false;
        }
        if i < 3 && !sc.ch(b':') {
            return false;
        }
    }
    true
}

/// `get_pts(char **buf, int *duration)`: parses
/// `%2d:%2d:%2d:%2d , %2d:%2d:%2d:%2d , %n` and returns
/// `(pts, duration, consumed)`; the caller advances `buf` by `consumed`.
fn get_pts(line: &[u8]) -> Option<(i64, i32, usize)> {
    let mut sc = Scan::new(c_str(line));
    let mut tc = [0i32; 8];
    for (i, v) in tc.iter_mut().enumerate() {
        *v = sc.int_width(2)?;
        if i < 7 {
            // ':' inside a timecode, " , " between the two timecodes.
            if i % 4 == 3 {
                sc.ws();
                if !sc.ch(b',') {
                    return None;
                }
                sc.ws();
            } else if !sc.ch(b':') {
                return None;
            }
        }
    }
    sc.ws();
    if !sc.ch(b',') {
        return None;
    }
    sc.ws();
    let len = sc.pos();
    if len == 0 {
        return None;
    }
    let start = (i64::from(tc[0]) * 3600 + i64::from(tc[1]) * 60 + i64::from(tc[2])) * 100
        + i64::from(tc[3]);
    let end = (i64::from(tc[4]) * 3600 + i64::from(tc[5]) * 60 + i64::from(tc[6])) * 100
        + i64::from(tc[7]);
    #[allow(clippy::cast_possible_truncation)] // C assigns the i64 difference to int
    let duration = (end - start) as i32;
    Some((start, duration, len))
}

/// Spruce subtitle demuxer (`stl_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct StlDemuxer {
    q: SubQueue,
}

impl StlDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `stl_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut p = 0usize;
        // AV_RB24(ptr) == 0xEFBBBF
        let magic = (u32::from(at(data, 0)) << 16)
            | (u32::from(at(data, 1)) << 8)
            | u32::from(at(data, 2));
        if magic == 0xEFBBBF {
            p += 3; // skip UTF-8 BOM
        }

        while at(data, p) == b'\r'
            || at(data, p) == b'\n'
            || at(data, p) == b'$'
            || (at(data, p) == b'/' && at(data, p + 1) == b'/')
        {
            p += next_line(data, p);
        }

        // sscanf(ptr, "%*d:%*d:%*d:%*d , %*d:%*d:%*d:%*d , %c", &c) == 1
        let mut sc = Scan::new(c_str(data.get(p..).unwrap_or(&[])));
        if !scan_timecode(&mut sc) {
            return 0;
        }
        sc.ws();
        if !sc.ch(b',') {
            return 0;
        }
        sc.ws();
        if !scan_timecode(&mut sc) {
            return 0;
        }
        sc.ws();
        if !sc.ch(b',') {
            return 0;
        }
        sc.ws();
        if sc.any().is_none() {
            return 0;
        }
        AVPROBE_SCORE_MAX
    }
}

impl StlDemuxer {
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

impl InputFormat for StlDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "stl"
    }

    fn long_name(&self) -> &'static str {
        "Spruce subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        // avpriv_set_pts_info(st, 64, 1, 100)
        set_pts_info(&mut ctx.streams[0].time_base, 1, 100);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_STL;

        while !io.avio_eof() {
            let pos = io.avio_tell();
            let mut line = get_line(io, 4096);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));
            if let Some((pts, duration, consumed)) = get_pts(&line) {
                let idx = self.q.insert(&line[consumed..], false);
                let sub = &mut self.q.subs[idx];
                sub.pos = pos;
                sub.pts = pts;
                sub.duration = i64::from(duration);
            }
        }
        self.q.finalize();
        ctx.format_name = "stl".to_string();
        ctx.format_long_name = "Spruce subtitle format".to_string();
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
    use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE, AVRational};

    const SAMPLE: &[u8] = b"$ STL subtitle sample\n00:00:01:00 , 00:00:03:00 , Hello first\n00:00:03:50 , 00:00:05:25 , Second line\nnot a timestamp\n00:00:07:00 , 00:00:09:99 , Third\n";

    fn demux(data: &[u8]) -> (StlDemuxer, AVFormatContext, MemoryIo) {
        let mut d = StlDemuxer::new();
        let mut ctx = AVFormatContext::new("t.stl");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(StlDemuxer::probe_bytes(SAMPLE), 100);
        // Leading blank/comment/$ lines are skipped.
        assert_eq!(
            StlDemuxer::probe_bytes(b"\r\n$ comment\n// another\n00:01:02:03 , 00:01:02:03 , x"),
            100
        );
        // UTF-8 BOM is skipped.
        assert_eq!(
            StlDemuxer::probe_bytes(b"\xEF\xBB\xBF00:00:01:00 , 00:00:03:00 , x"),
            100
        );
        // No character after the second " , ".
        assert_eq!(StlDemuxer::probe_bytes(b"00:00:01:00 , 00:00:03:00 ,"), 0);
        // Missing second timecode.
        assert_eq!(StlDemuxer::probe_bytes(b"00:00:01:00 , x"), 0);
        assert_eq!(StlDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn packets_and_positions() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 100));
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_STL);
        assert_eq!(ctx.streams[0].start_time, AV_NOPTS_VALUE);
        let expected: &[(i64, i64, i64, &[u8])] = &[
            (100, 200, 22, b"Hello first"),
            (350, 175, 62, b"Second line"),
            (700, 299, 118, b"Third"),
        ];
        for (i, (pts, dur, pos, data)) in expected.iter().enumerate() {
            let p = d.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!((p.pts, p.duration, p.pos), (*pts, *dur, *pos), "pkt {i}");
            assert_eq!(p.data(), *data, "pkt {i}");
        }
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn prefix_quirks() {
        // A valid prefix without the final comma is rejected by get_pts, so
        // no packet is queued... but the next line is parsed normally.
        let (mut d, mut ctx, mut io) =
            demux(b"00:00:01:00 , 00:00:03:00\n00:00:02:00 , 00:00:04:00 , ok\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.data()), (200, 200, &b"ok"[..]));

        // A timestamp-only line queues an empty packet.
        let (mut d, mut ctx, mut io) = demux(b"00:00:01:00 , 00:00:03:00 , \n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.size()), (100, 200, 0));

        // %2d consumes at most two digits per field: a three-digit field
        // leaves a digit where sscanf expects ':' (or " , "), so the line is
        // rejected.
        let (mut d, mut ctx, mut io) = demux(b"000:00:01:05 , 00:00:02:06 , x\n");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }
}
