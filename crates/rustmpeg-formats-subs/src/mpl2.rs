//! MPL2 subtitle demuxer - port of `libavformat/mpl2dec.c`.
//!
//! Timed lines look like `[start][end]text` or `[start][]text`; the bracket
//! pair is parsed with `%lld` (`SCNd64`), and everything after the closing
//! bracket becomes one queued event. The time base is 1/10 (deciseconds),
//! so `[10][25]` is pts 1.0s with duration 1.5s. `[start][]` stores
//! duration -1, filled from the next event's pts by the queue finalize.
//!
//! Traps carried over from C:
//! - the UTF-8 BOM is consumed in `read_header` with `avio_rb24` + seek back
//!   (the probe does the same on its buffer), so packet positions are
//!   offset by 3 in BOM files;
//! - `read_ts` advances the payload pointer by `%n - 1`, i.e. to the
//!   character matched by `%c`, which is kept in the payload;
//! - a backwards or >INT64_MAX span stores duration -1 instead of a
//!   negative/overflowing value;
//! - lines that do not parse are silently skipped;
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   `avformat_find_stream_info`), so it stays `AV_NOPTS_VALUE` here.

use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPL2, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::AVPacket;

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `AV_RB24` over a buffer with AVIO padding semantics (past the end = 0).
fn rb24(data: &[u8]) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    (b(0) << 16) | (b(1) << 8) | b(2)
}

/// `ff_subtitles_next_line` (subtitles.h): bytes up to and including the
/// next CR/LF run (all CRs, then one LF).
fn next_line(s: &[u8]) -> usize {
    let mut n = strcspn(s, b"\r\n");
    while s.get(n) == Some(&b'\r') {
        n += 1;
    }
    if s.get(n) == Some(&b'\n') {
        n += 1;
    }
    n
}

/// `sscanf(ptr, "[%lld][%lld]%c", ...) == 3`.
fn scan_ts_with_end(s: &[u8]) -> bool {
    let mut sc = Scan::new(s);
    sc.ch(b'[')
        && sc.long_long().is_some()
        && sc.ch(b']')
        && sc.ch(b'[')
        && sc.long_long().is_some()
        && sc.ch(b']')
        && sc.any().is_some()
}

/// `sscanf(ptr, "[%lld][]%c", ...) == 2`.
fn scan_ts_open_end(s: &[u8]) -> bool {
    let mut sc = Scan::new(s);
    sc.ch(b'[')
        && sc.long_long().is_some()
        && sc.ch(b']')
        && sc.ch(b'[')
        && sc.ch(b']')
        && sc.any().is_some()
}

/// `read_ts(char **line, int64_t *pts_start, int64_t *duration)`: returns
/// `(pts, duration)` on success and advances `p` by the `%n` consumed
/// length minus one (the `%c` character stays in the payload).
#[allow(clippy::cast_sign_loss)] // C unsigned comparison, bit pattern preserved
fn read_ts(line: &[u8], p: &mut usize) -> Option<(i64, i64)> {
    // sscanf(*line, "[%"SCNd64"][]%c%n", ...) >= 2
    {
        let mut sc = Scan::new(line);
        if sc.ch(b'[') {
            if let Some(pts) = sc.long_long() {
                if sc.ch(b']') && sc.ch(b'[') && sc.ch(b']') {
                    if sc.any().is_some() {
                        *p += sc.pos() - 1;
                        return Some((pts, -1));
                    }
                }
            }
        }
    }
    // sscanf(*line, "[%"SCNd64"][%"SCNd64"]%c%n", ...) >= 3
    {
        let mut sc = Scan::new(line);
        if sc.ch(b'[') {
            if let Some(pts) = sc.long_long() {
                if sc.ch(b']') && sc.ch(b'[') {
                    if let Some(end) = sc.long_long() {
                        if sc.ch(b']') && sc.any().is_some() {
                            let len = sc.pos();
                            let duration = if end < pts
                                || (end as u64).wrapping_sub(pts as u64) > i64::MAX as u64
                            {
                                -1
                            } else {
                                end - pts
                            };
                            *p += len - 1;
                            return Some((pts, duration));
                        }
                    }
                }
            }
        }
    }
    None
}

/// MPL2 demuxer (`mpl2_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct Mpl2Demuxer {
    q: SubQueue,
}

impl Mpl2Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mpl2_probe`: the first two lines must parse as MPL2 timestamps.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let s = c_str(data);
        let mut idx = if rb24(s) == 0xEFBBBF { 3 } else { 0 };
        let end = data.len();
        for _ in 0..2 {
            if idx > s.len() {
                return 0;
            }
            let rest = &s[idx..];
            if !scan_ts_with_end(rest) && !scan_ts_open_end(rest) {
                return 0;
            }
            idx += next_line(rest);
            if idx >= end {
                return 0;
            }
        }
        AVPROBE_SCORE_MAX
    }
}

impl Mpl2Demuxer {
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

impl InputFormat for Mpl2Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mpl2"
    }

    fn long_name(&self) -> &'static str {
        "MPL2 subtitles"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        set_pts_info(&mut ctx.streams[0].time_base, 1, 10);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_MPL2;

        // avio_rb24(pb) != 0xefbbbf -> avio_seek(pb, -3, SEEK_CUR); the seek
        // result is ignored (it fails when fewer than 3 bytes were read).
        let mut bom = [0u8; 3];
        let n = io.avio_read(&mut bom).unwrap_or(0);
        if !(n == 3 && bom == [0xEF, 0xBB, 0xBF]) {
            let _ = io.avio_seek(-3, 1); // SEEK_CUR
        }

        while !io.avio_eof() {
            let pos = io.avio_tell();
            let mut line = get_line(io, 4096);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));
            let mut p = 0usize;
            if let Some((pts, duration)) = read_ts(&line, &mut p) {
                let idx = self.q.insert(line.get(p..).unwrap_or(&[]), false);
                let sub = &mut self.q.subs[idx];
                sub.pos = pos;
                sub.pts = pts;
                sub.duration = duration;
            }
        }

        self.q.finalize();
        ctx.format_name = "mpl2".to_string();
        ctx.format_long_name = "MPL2 subtitles".to_string();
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

    const SAMPLE: &[u8] = b"[10][25]Hello|World\n[30][]Single line\n[40][50]Third\n\
[60][55]Backwards\nplain text\n[70][80]Last";

    fn demux(data: &[u8]) -> (Mpl2Demuxer, AVFormatContext, MemoryIo) {
        let mut d = Mpl2Demuxer::new();
        let mut ctx = AVFormatContext::new("t.txt");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(Mpl2Demuxer::probe_bytes(SAMPLE), 100);
        assert_eq!(
            Mpl2Demuxer::probe_bytes(b"\xEF\xBB\xBF[1][2]x\n[3][]y\n[4][5]z\n"),
            100
        );
        // Needs two parsable lines...
        assert_eq!(Mpl2Demuxer::probe_bytes(b"[1][2]x\n"), 0);
        assert_eq!(Mpl2Demuxer::probe_bytes(b"[1][2]x\ngarbage\n"), 0);
        // ...and a byte after the second line: `ptr >= ptr_end` fails the probe.
        assert_eq!(Mpl2Demuxer::probe_bytes(b"[1][2]x\n[3][]y\n"), 0);
        assert_eq!(Mpl2Demuxer::probe_bytes(b"[1][2]x\n[3][]y"), 0);
        // `%c` happily matches the newline itself...
        assert_eq!(Mpl2Demuxer::probe_bytes(b"[1][2]\n[3][]y\n[4]z\n"), 100);
        // ...but fails at the end of the buffer.
        assert_eq!(Mpl2Demuxer::probe_bytes(b"[1][2]x\n[3][]"), 0);
        assert_eq!(Mpl2Demuxer::probe_bytes(b"plain text\nmore text\n"), 0);
    }

    #[test]
    fn timestamps_and_payload_pointer() {
        let mut p = 0usize;
        assert_eq!(read_ts(b"[10][25]Hello", &mut p), Some((10, 15)));
        assert_eq!(&b"[10][25]Hello"[p..], b"Hello");
        let mut p = 0usize;
        assert_eq!(read_ts(b"[30][]x", &mut p), Some((30, -1)));
        assert_eq!(&b"[30][]x"[p..], b"x");
        // Backwards end -> duration -1.
        let mut p = 0usize;
        assert_eq!(read_ts(b"[60][55]B", &mut p), Some((60, -1)));
        // Negative timestamps are valid %lld.
        let mut p = 0usize;
        assert_eq!(read_ts(b"[-5][5]N", &mut p), Some((-5, 10)));
        // Missing %c.
        let mut p = 0usize;
        assert_eq!(read_ts(b"[10][25]", &mut p), None);
        assert_eq!(read_ts(b"garbage", &mut p), None);
    }

    #[test]
    fn bom_is_skipped_and_positions_shift() {
        let (mut d, mut ctx, mut io) = demux(b"\xEF\xBB\xBF[1][2]A\n[3][]B\n");
        assert_eq!(
            ctx.streams[0].time_base,
            rustmpeg_util::AVRational::new(1, 10)
        );
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPL2);
        assert_eq!(ctx.streams[0].start_time, AV_NOPTS_VALUE);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (1, 1, 3));
        assert_eq!(p.data(), b"A");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (3, -1, 11));
        assert_eq!(p.data(), b"B");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn packets_sorted_with_filled_durations() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        let expected: &[(i64, i64, i64, &[u8])] = &[
            (10, 15, 0, b"Hello|World"),
            (30, 10, 20, b"Single line"),
            (40, 10, 38, b"Third"),
            (60, 10, 52, b"Backwards"),
            (70, 10, 81, b"Last"),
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
        d.read_seek(&mut ctx, &mut io, 40, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 40);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
