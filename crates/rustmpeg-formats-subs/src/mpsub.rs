//! MPSUB (MPlayer subtitles) demuxer - port of `libavformat/mpsubdec.c`.
//!
//! Events are a timestamp line `start duration` in seconds, followed by a
//! multiline text chunk. Timestamps are fixed point with `TSBASE`
//! (10,000,000) units per second; a leading `FORMAT=<fps>` line switches the
//! stream time base to `TSBASE*fps` (frame based timing, `4 < fps < 100`).
//! The final time base is `1 / (TSBASE*[fps])` after dividing every PTS,
//! duration and the numerator by the GCD of all of them (only when > 1).
//!
//! Traps carried over from C:
//! - the payload is read by `ff_subtitles_read_chunk`, which stops after the
//!   second line break; a timestamp line that is not separated from the
//!   previous text by a blank line is swallowed into that text;
//! - `pos` is `avio_tell()` *after* the timestamp line and before the chunk;
//! - `parse_line` normalizes the fraction to exactly 7 digits by repeated
//!   `*10` / `/10` (a 9-digit fraction is divided twice), then saturating-adds
//!   it for positive integer parts and saturating-subtracts it for negative
//!   ones (`av_sat_add64` / `av_sat_sub64`);
//! - a timestamp with a range-overflowing start, a negative duration or a
//!   PTS+duration overflow makes `read_header` fail with
//!   `AVERROR_INVALIDDATA` (after the event was already queued);
//! - `common_factor` is an `int`: the 64-bit GCD is truncated on assignment;
//! - codec id is `AV_CODEC_ID_TEXT`, not a dedicated MPSUB id;
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   `avformat_find_stream_info`), so it stays `AV_NOPTS_VALUE`.

use crate::srt::subtitles::{SubQueue, TextReader};
use crate::text::{Scan, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_TEXT};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVPacket, av_gcd, av_sat_add64, av_sat_sub64,
};

/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `TSBASE` in mpsubdec.c: fixed-point units per second.
pub const TSBASE: i64 = 10_000_000;

/// `memcmp` against a pattern over the zero-padded AVIO probe buffer.
fn memcmp_padded(data: &[u8], at: usize, pat: &[u8]) -> bool {
    pat.iter()
        .enumerate()
        .all(|(i, &c)| data.get(at + i).copied().unwrap_or(0) == c)
}

/// `ff_subtitles_next_line` (subtitles.h) on the C string starting at
/// `start`: `strcspn` stops at NUL, then all CRs and one LF are consumed.
fn next_line(data: &[u8], start: usize) -> usize {
    let at = |i: usize| data.get(i).copied().unwrap_or(0);
    let mut n = 0usize;
    while at(start + n) != 0 && at(start + n) != b'\r' && at(start + n) != b'\n' {
        n += 1;
    }
    let mut p = start + n;
    while at(p) == b'\r' {
        p += 1;
        n += 1;
    }
    if at(p) == b'\n' {
        n += 1;
    }
    n
}

/// `parse_line(line, &mut value, &mut value2)`: two `%lld[.%lld]` fields.
/// Returns 0 on success or `AVERROR_INVALIDDATA`.
#[allow(clippy::cast_sign_loss)] // C signed/unsigned comparisons, bit pattern preserved
fn parse_line(line: &[u8], value: &mut i64, value2: &mut i64) -> i32 {
    let mut line = line;
    let out = [value, value2];
    for slot in out {
        // sscanf(line, "%lld%n.%lld%n", &intval, &p1, &fracval, &p2)
        let mut sc = Scan::new(line);
        let Some(mut intval) = sc.long_long() else {
            return AVERROR_INVALIDDATA;
        };
        let p1 = sc.pos();
        let has_dot = sc.ch(b'.');
        let fracval = if has_dot { sc.long_long() } else { None };
        let p2 = sc.pos();

        if intval < i64::MIN / TSBASE || intval > i64::MAX / TSBASE {
            return AVERROR_INVALIDDATA;
        }

        intval *= TSBASE;

        match fracval {
            Some(mut fracval) if has_dot => {
                if fracval < 0 {
                    return AVERROR_INVALIDDATA;
                }
                // Normalize the fraction to exactly 7 digits. `p1` is only a
                // loop counter here (it may go negative); the C signed
                // multiply may wrap.
                let mut p1i = p1 as i64;
                let p2i = p2 as i64;
                while p2i - p1i < 7 + 1 {
                    fracval = fracval.wrapping_mul(10);
                    p1i -= 1;
                }
                while p2i - p1i > 7 + 1 {
                    fracval /= 10;
                    p1i += 1;
                }
                intval = if intval > 0 {
                    av_sat_add64(intval, fracval)
                } else {
                    av_sat_sub64(intval, fracval)
                };
                line = &line[p2.min(line.len())..];
            }
            _ => {
                line = &line[p1.min(line.len())..];
            }
        }

        *slot = intval;
    }
    0
}

/// MPSUB demuxer (`mpsub_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct MpSubDemuxer {
    q: SubQueue,
}

impl MpSubDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mpsub_probe`: `FORMAT=TIME` scores the extension score, any other
    /// `FORMAT=` a third of it.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut ptr = 0usize;
        while ptr < data.len() {
            if memcmp_padded(data, ptr, b"FORMAT=TIME") {
                return AVPROBE_SCORE_EXTENSION;
            }
            if memcmp_padded(data, ptr, b"FORMAT=") {
                return AVPROBE_SCORE_EXTENSION / 3;
            }
            let inc = next_line(data, ptr);
            if inc == 0 {
                break;
            }
            ptr += inc;
        }
        0
    }
}

impl MpSubDemuxer {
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

impl InputFormat for MpSubDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mpsub"
    }

    fn long_name(&self) -> &'static str {
        "MPlayer subtitles"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // AVRational pts_info = { TSBASE, 1 }; frame based when FORMAT=fps.
        let mut pts_info = rustmpeg_util::AVRational::new(TSBASE as i32, 1);
        let mut current_pts: i64 = 0;
        let mut common_factor: i32 = 0;

        while !io.avio_eof() {
            let mut line = get_line(io, 1024);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));

            // sscanf(line, "FORMAT=%d", &fps) == 1 && fps > 3 && fps < 100
            let mut sc = Scan::new(&line);
            let mut fps = None;
            if sc.ch(b'F')
                && sc.ch(b'O')
                && sc.ch(b'R')
                && sc.ch(b'M')
                && sc.ch(b'A')
                && sc.ch(b'T')
                && sc.ch(b'=')
            {
                fps = sc.int();
            }
            if let Some(fps) = fps.filter(|&f| f > 3 && f < 100) {
                pts_info = rustmpeg_util::AVRational::new(TSBASE as i32 * fps, 1);
            } else {
                let (mut start, mut duration) = (0i64, 0i64);
                if parse_line(&line, &mut start, &mut duration) >= 0 {
                    let pos = io.avio_tell();
                    let chunk = {
                        let mut tr = TextReader::raw(io);
                        tr.read_chunk()
                    };
                    if !chunk.is_empty() {
                        let idx = self.q.insert(&chunk, false);
                        let sub = &mut self.q.subs[idx];
                        if (current_pts < 0 && start < i64::MIN - current_pts)
                            || (current_pts > 0 && start > i64::MAX - current_pts)
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        sub.pts = current_pts + start;
                        if duration < 0 || sub.pts > i64::MAX - duration {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        sub.duration = duration;

                        common_factor = av_gcd(duration, i64::from(common_factor)) as i32;
                        common_factor = av_gcd(sub.pts, i64::from(common_factor)) as i32;

                        current_pts = sub.pts + duration;
                        sub.pos = pos;
                    }
                }
            }
        }

        if common_factor > 1 {
            common_factor = av_gcd(i64::from(pts_info.num), i64::from(common_factor)) as i32;
            for sub in &mut self.q.subs {
                sub.pts /= i64::from(common_factor);
                sub.duration /= i64::from(common_factor);
            }
            pts_info.num /= common_factor;
        }

        ctx.new_stream();
        // avpriv_set_pts_info(st, 64, pts_info.den, pts_info.num)
        set_pts_info(
            &mut ctx.streams[0].time_base,
            pts_info.den as u32,
            pts_info.num as u32,
        );
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_TEXT;

        self.q.finalize();
        ctx.format_name = "mpsub".to_string();
        ctx.format_long_name = "MPlayer subtitles".to_string();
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
    use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVRational};

    const SAMPLE: &[u8] = b"FORMAT=TIME\n0.00 2.00\nFirst\nSecond\n\n\
3.5 1.25\nNext\n";

    fn demux(data: &[u8]) -> (MpSubDemuxer, AVFormatContext, MemoryIo) {
        let mut d = MpSubDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(MpSubDemuxer::probe_bytes(b"FORMAT=TIME\n0.0 1.0\nx\n"), 50);
        assert_eq!(MpSubDemuxer::probe_bytes(b"FORMAT=25\n0.0 1.0\nx\n"), 16);
        // The pattern may sit on a later line.
        assert_eq!(MpSubDemuxer::probe_bytes(b"junk\nFORMAT=TIME\n"), 50);
        assert_eq!(MpSubDemuxer::probe_bytes(b"no format line\n"), 0);
        // strcspn stops at NUL: no endless loop on an embedded NUL.
        assert_eq!(MpSubDemuxer::probe_bytes(b"junk\0FORMAT=TIME"), 0);
        assert_eq!(MpSubDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn parse_fractions_and_signs() {
        let (mut a, mut b) = (0i64, 0i64);
        assert_eq!(parse_line(b"1.5 2.25", &mut a, &mut b), 0);
        assert_eq!((a, b), (15_000_000, 22_500_000));
        // 9 fractional digits are divided down to 7.
        assert_eq!(parse_line(b"1.123456789 2.0", &mut a, &mut b), 0);
        assert_eq!((a, b), (11_234_567, 20_000_000));
        // Negative integer part subtracts the fraction.
        assert_eq!(parse_line(b"-1.5 2.0", &mut a, &mut b), 0);
        assert_eq!((a, b), (-15_000_000, 20_000_000));
        // Plain integers.
        assert_eq!(parse_line(b"3 4", &mut a, &mut b), 0);
        assert_eq!((a, b), (30_000_000, 40_000_000));
        // Range check on the integer part.
        assert_eq!(parse_line(b"922337203686 0", &mut a, &mut b), AVERROR_INVALIDDATA);
        assert_eq!(parse_line(b"922337203685 0", &mut a, &mut b), 0);
        assert_eq!(parse_line(b"-922337203685 0", &mut a, &mut b), 0);
        // Second field missing -> the first is parsed but the line errors.
        assert_eq!(parse_line(b"1.5", &mut a, &mut b), AVERROR_INVALIDDATA);
        assert_eq!(parse_line(b"garbage", &mut a, &mut b), AVERROR_INVALIDDATA);
    }

    #[test]
    fn basic_packets_and_timebase() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        // Event 2 starts at current_pts(20000000) + 35000000 = 55000000;
        // gcd(55000000, 12500000, 20000000, 10000000) = 2500000 -> 1/4.
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 4));
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_TEXT);
        assert_eq!(ctx.streams[0].start_time, AV_NOPTS_VALUE);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (0, 8, 22));
        assert_eq!(p.data(), b"First\nSecond");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (22, 5, 45));
        assert_eq!(p.data(), b"Next");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn frame_based_timebase_is_reduced() {
        let (mut d, mut ctx, mut io) =
            demux(b"FORMAT=25\n0.0 10.0\nAt 25 fps\n25.0 5.0\nSecond\n");
        // gcd(100000000, 250000000) = 50000000 -> 250000000/50000000 = 5.
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 5));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration), (0, 2));
        assert_eq!(p.data(), b"At 25 fps\n25.0 5.0\nSecond");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn negative_start_and_odd_fps() {
        let (mut d, mut ctx, mut io) = demux(b"FORMAT=TIME\n-1.5 2.0\nNegative\n");
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 2));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration), (-3, 4));
        assert_eq!(p.data(), b"Negative");

        // FORMAT=2 is out of range: the line falls through to parse_line and
        // is skipped; the only event has a 10^7 span, so the time base
        // reduces to 1/1.
        let (mut d, mut ctx, mut io) = demux(b"FORMAT=2\n0.0 1.0\nOdd fps\n");
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 1));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.pts, p.duration, p.pos), (0, 1, 17));
        assert_eq!(p.data(), b"Odd fps");
    }

    #[test]
    fn negative_duration_is_invalid_data() {
        let mut d = MpSubDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(b"FORMAT=TIME\n1.0 -2.0\nBad\n");
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn seek_to_pts() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        // search_sub_ts() returns the earlier entry when two entries are
        // adjacent, so seeking to the second pts still lands on the first.
        d.read_seek(&mut ctx, &mut io, 22, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 0);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
