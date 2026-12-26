//! SubViewer v1 subtitle demuxer - port of `libavformat/subviewer1dec.c`.
//!
//! Reads `[hh:mm:ss]` timestamp lines (optionally shifted by a `[DELAY]`
//! section, in seconds) and queues the following text line as one event.
//! An empty line after a timestamp closes the previous event by setting
//! its duration to `timestamp - previous pts`.
//!
//! Traps carried over from C:
//! - the queued payload length is the `ff_get_line` return value, i.e. it
//!   includes the line terminator, which `line[strcspn(line, "\r\n")] = 0`
//!   has just overwritten with NUL. A `Hello\n` line therefore becomes the
//!   6-byte payload `Hello\0` (ffprobe shows `size=6`). At EOF without a
//!   terminator the payload is the text alone.
//! - `[DELAY]` assigns (does not accumulate) and the delay line is then
//!   re-examined as a potential timestamp line, exactly like C.
//! - `st->start_time` is not set by `read_header`; upstream derives it in
//!   the generic packet layer, so it stays `AV_NOPTS_VALUE` here.

use crate::srt::find_bytes;
use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_SUBVIEWER1, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::AVPacket;

/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `sscanf(line, "[%d:%d:%d]", &hh, &mm, &ss) == 3`.
fn parse_ts(line: &[u8]) -> Option<(i32, i32, i32)> {
    let mut sc = Scan::new(line);
    if !sc.ch(b'[') {
        return None;
    }
    let hh = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let mm = sc.int()?;
    if !sc.ch(b':') {
        return None;
    }
    let ss = sc.int()?;
    if !sc.ch(b']') {
        return None;
    }
    Some((hh, mm, ss))
}

/// SubViewer v1 demuxer (`subviewer1_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct SubViewer1Demuxer {
    q: SubQueue,
}

impl SubViewer1Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `subviewer1_probe`: `strstr` on the C string view of the probe buffer.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if find_bytes(c_str(data), b"******** START SCRIPT ********").is_some() {
            AVPROBE_SCORE_EXTENSION
        } else {
            0
        }
    }
}

impl SubViewer1Demuxer {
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

impl InputFormat for SubViewer1Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "subviewer1"
    }

    fn long_name(&self) -> &'static str {
        "SubViewer v1 subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        set_pts_info(&mut ctx.streams[0].time_base, 1, 1);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_SUBVIEWER1;

        let mut delay: i32 = 0;
        // `AVPacket *sub` of the last queued event.
        let mut sub_idx: Option<usize> = None;

        while !io.avio_eof() {
            let mut line = get_line(io, 4096);
            if line.is_empty() {
                break;
            }

            if line.starts_with(b"[DELAY]") {
                line = get_line(io, 4096);
                if let Some(v) = Scan::new(&line).int() {
                    delay = v;
                }
            }

            let Some((hh, mm, ss)) = parse_ts(&line) else {
                continue;
            };
            let pos = io.avio_tell();
            let pts_start =
                i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss) + i64::from(delay);

            let mut raw = get_line(io, 4096);
            let len = raw.len();
            // line[strcspn(line, "\r\n")] = 0;
            let k = strcspn(&raw, b"\r\n");
            if k < len {
                raw[k] = 0;
            }
            if k == 0 {
                // Empty line: close the previous event.
                if let Some(idx) = sub_idx {
                    let sub = &mut self.q.subs[idx];
                    sub.duration = pts_start - sub.pts;
                }
            } else {
                // ff_subtitles_queue_insert(q, line, len, 0): `len` includes
                // the terminator just zeroed above.
                let idx = self.q.insert(&raw[..len], false);
                let sub = &mut self.q.subs[idx];
                sub.pos = pos;
                sub.pts = pts_start;
                sub.duration = -1;
                sub_idx = Some(idx);
            }
        }

        self.q.finalize();
        ctx.format_name = "subviewer1".to_string();
        ctx.format_long_name = "SubViewer v1 subtitle format".to_string();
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

    const SAMPLE: &[u8] = b"******** START SCRIPT ********\n[DELAY]\n2\n\
[00:00:01]\nFirst\n[00:00:04]\n\n[00:00:08]\nThird\n";

    fn demux(data: &[u8]) -> (SubViewer1Demuxer, AVFormatContext, MemoryIo) {
        let mut d = SubViewer1Demuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(SubViewer1Demuxer::probe_bytes(SAMPLE), 50);
        assert_eq!(SubViewer1Demuxer::probe_bytes(b"no script marker\n"), 0);
        // strstr stops at the first NUL, like C.
        assert_eq!(
            SubViewer1Demuxer::probe_bytes(b"\0******** START SCRIPT ********"),
            0
        );
    }

    #[test]
    fn delay_close_and_terminator_in_payload() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        let st = &ctx.streams[0];
        assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 1));
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SUBVIEWER1);
        assert_eq!(st.start_time, AV_NOPTS_VALUE);

        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 3); // 1s + delay 2
        assert_eq!(p.duration, 3); // closed by the [00:00:04] + empty line
        assert_eq!(p.pos, 52);
        assert_eq!(p.data(), b"First\0");
        assert_eq!(p.size(), 6);

        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 10);
        assert_eq!(p.duration, -1);
        assert_eq!(p.data(), b"Third\0");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn crlf_terminator_becomes_nul() {
        let (mut d, mut ctx, mut io) =
            demux(b"******** START SCRIPT ********\r\n[00:00:02]\r\nHello\r\n[00:00:05]\r\n\r\n");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 2);
        assert_eq!(p.duration, 3);
        assert_eq!(p.data(), b"Hello\0");
    }

    #[test]
    fn eof_without_terminator_has_no_nul() {
        let (mut d, mut ctx, mut io) = demux(b"******** START SCRIPT ********\n[00:00:02]\nTail");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), b"Tail");
        assert_eq!(p.size(), 4);
    }

    #[test]
    fn seek_to_pts() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        d.read_seek(&mut ctx, &mut io, 3, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 3);
        // Full INT64_MIN..INT64_MAX window: adjacent search returns the
        // earlier entry, so a seek to 10 lands on 3.
        d.read_seek(&mut ctx, &mut io, 10, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 3);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
