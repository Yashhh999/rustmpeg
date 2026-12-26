//! SubViewer subtitle demuxer - port of `libavformat/subviewerdec.c`.
//!
//! The demuxer skips a UTF-8 BOM, collects the `[...]` header block that
//! precedes the first timestamp into `codecpar` extradata (finalised by
//! `[END INFORMATION]` or `[SUBTITLE]`), parses `[KEY]value` metadata into
//! the container dictionary while the header is still open, and queues
//! `hh:mm:ss.xxx,hh:mm:ss.xxx` timed events: the first text line after a
//! timestamp opens a packet, following lines are merged into it with a
//! `\n` separator. `[br]` lines are payload, not header.
//!
//! Traps carried over from C:
//! - `pos` is a per-iteration local reset to 0, so every packet gets
//!   `pos = 0`: the timestamp line's `avio_tell` is lost because the packet
//!   is inserted on the *next* iteration. ffprobe shows pos=0 for every
//!   SubViewer packet.
//! - a text line before any timestamp returns `AVERROR_INVALIDDATA`.
//! - the millisecond multiplier depends on the number of digits written
//!   (1 -> 100, 2 -> 10, 3 -> 1; anything else rejects the line).
//! - `duration` is an `int`, so a > 2^31 span truncates.
//! - `st->start_time` is not set by `read_header` (upstream derives it in
//!   the generic packet layer), so it stays `AV_NOPTS_VALUE` here.
//! - metadata keys are truncated to 30 bytes and values to 127, and the
//!   key is ASCII-lowercased (`av_tolower`).

use crate::srt::find_bytes;
use crate::srt::subtitles::SubQueue;
use crate::text::{Scan, c_str, get_line, set_pts_info, strcspn};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_SUBVIEWER, AVMEDIA_TYPE_SUBTITLE};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AV_NOPTS_VALUE, AVDictionary, AVERROR_INVALIDDATA, AVPacket, av_dict_set};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_EXTENSION`.
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// UTF-8 BOM skipped by probe/read_header.
const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

/// `sscanf(ptr, "%*u:%*u:%*u.%*u,%*u:%*u:%*u.%*u%c", &c) == 1`.
fn scan_probe_ts(s: &[u8]) -> bool {
    let mut sc = Scan::new(s);
    for sep in *b"::.,::." {
        if sc.uint().is_none() || !sc.ch(sep) {
            return false;
        }
    }
    sc.uint().is_some() && sc.any().is_some()
}

/// `get_multiplier`: the ms field's digit count decides its scale.
fn get_multiplier(e: usize) -> i32 {
    match e {
        1 => 100,
        2 => 10,
        3 => 1,
        _ => -1,
    }
}

/// `read_ts(line, &pts_start, &duration)`: parses
/// `%u:%u:%u.%n%u%n,%u:%u:%u.%n%u%n` (all eight conversions). The `%u`
/// values are stored into `int` variables in C, so they are truncated to
/// the 32-bit bit pattern here. Returns `(pts, duration)`.
#[allow(clippy::cast_possible_wrap)] // C assigns the %u values to int
fn read_ts(s: &[u8]) -> Option<(i64, i32)> {
    let mut sc = Scan::new(s);
    let hh1 = sc.uint()? as i32;
    if !sc.ch(b':') {
        return None;
    }
    let mm1 = sc.uint()? as i32;
    if !sc.ch(b':') {
        return None;
    }
    let ss1 = sc.uint()? as i32;
    if !sc.ch(b'.') {
        return None;
    }
    let ms1p1 = sc.pos();
    let ms1 = sc.uint()? as i32;
    let ms1p2 = sc.pos();
    if !sc.ch(b',') {
        return None;
    }
    let hh2 = sc.uint()? as i32;
    if !sc.ch(b':') {
        return None;
    }
    let mm2 = sc.uint()? as i32;
    if !sc.ch(b':') {
        return None;
    }
    let ss2 = sc.uint()? as i32;
    if !sc.ch(b'.') {
        return None;
    }
    let ms2p1 = sc.pos();
    let ms2 = sc.uint()? as i32;
    let ms2p2 = sc.pos();

    let mult1 = get_multiplier(ms1p2 - ms1p1);
    let mult2 = get_multiplier(ms2p2 - ms2p1);
    if mult1 <= 0 || mult2 <= 0 {
        return None;
    }

    let end = (i64::from(hh2) * 3600 + i64::from(mm2) * 60 + i64::from(ss2)) * 1000
        + i64::from(ms2.wrapping_mul(mult2));
    let start = (i64::from(hh1) * 3600 + i64::from(mm1) * 60 + i64::from(ss1)) * 1000
        + i64::from(ms1.wrapping_mul(mult1));
    // `int duration = end - start;` truncates the 64-bit difference.
    #[allow(clippy::cast_possible_truncation)]
    let duration = (end - start) as i32;
    Some((start, duration))
}

/// `line[i]` of a C string: 0 past the end (the C line buffer is
/// NUL-padded, so reading past the terminator yields zeroes).
fn line_at(line: &[u8], i: usize) -> u8 {
    line.get(i).copied().unwrap_or(0)
}

/// The `[KEY]value` metadata parser inside `subviewer_read_header`.
fn parse_metadata(dict: &mut Option<AVDictionary>, line: &[u8]) {
    let mut key: Vec<u8> = Vec::new();
    let mut i = 1usize;
    while i < 31 && line_at(line, i) != 0 && line_at(line, i) != b']' {
        key.push(line_at(line, i).to_ascii_lowercase()); // av_tolower
        i += 1;
    }
    if line_at(line, i) == b']' {
        i += 1;
    }
    while line_at(line, i) == b' ' {
        i += 1;
    }
    let mut value: Vec<u8> = Vec::new();
    while value.len() < 127 && line_at(line, i) != 0 && line_at(line, i) != b']' {
        value.push(line_at(line, i));
        i += 1;
    }
    // AVFormatContext metadata is modelled as String key/values.
    let key = String::from_utf8_lossy(&key);
    let value = String::from_utf8_lossy(&value);
    av_dict_set(dict, Some(&key), Some(&value), 0);
}

/// SubViewer demuxer (`subviewer_read_header` + the shared queue).
#[derive(Debug, Default)]
pub struct SubViewerDemuxer {
    q: SubQueue,
}

impl SubViewerDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `subviewer_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let ptr = if data.starts_with(&BOM) {
            &data[3..]
        } else {
            data
        };
        if scan_probe_ts(ptr) {
            return AVPROBE_SCORE_EXTENSION;
        }
        if c_str(ptr).starts_with(b"[INFORMATION]") {
            return AVPROBE_SCORE_MAX / 3;
        }
        0
    }
}

impl SubViewerDemuxer {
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

impl InputFormat for SubViewerDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "subviewer"
    }

    fn long_name(&self) -> &'static str {
        "SubViewer subtitle format"
    }

    #[allow(unused_assignments)] // `pos` is written but never read: upstream bug (see module docs)
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        set_pts_info(&mut ctx.streams[0].time_base, 1, 1000);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_SUBVIEWER;

        // ffio_ensure_seekback() is trivially satisfied by the seekable IO.
        let mut bom = [0u8; 3];
        let n = io.avio_read(&mut bom).unwrap_or(0);
        if !(n == 3 && bom == BOM) {
            let _ = io.avio_seek(-3, 1); // SEEK_CUR, return ignored like C
        }

        let mut header: Vec<u8> = Vec::new();
        let mut header_done = false;
        let mut new_event = true;
        let mut pts_start = AV_NOPTS_VALUE;
        let mut duration: i32 = -1;

        while !io.avio_eof() {
            // Per-iteration local: only the timestamp branch assigns it, so
            // the packet inserted on the next iteration records pos = 0.
            let mut pos: i64 = 0;
            let mut line = get_line(io, 2048);
            if line.is_empty() {
                break;
            }
            line.truncate(strcspn(&line, b"\r\n"));

            if line.first() == Some(&b'[') && !line.starts_with(b"[br]") {
                // Event style is ignored (XXX upstream: add to side data?).
                if find_bytes(&line, b"[COLF]").is_some()
                    || find_bytes(&line, b"[SIZE]").is_some()
                    || find_bytes(&line, b"[FONT]").is_some()
                    || find_bytes(&line, b"[STYLE]").is_some()
                {
                    continue;
                }
                if !header_done {
                    header.extend_from_slice(&line);
                    header.push(b'\n');
                    if line.starts_with(b"[END INFORMATION]") || line.starts_with(b"[SUBTITLE]") {
                        // ff_bprint_to_codecpar_extradata
                        ctx.streams[0].codecpar.extradata = std::mem::take(&mut header);
                        header_done = true;
                    } else if !line.starts_with(b"[INFORMATION]") {
                        // Assume file metadata at this point.
                        parse_metadata(&mut ctx.metadata, &line);
                    }
                }
            } else if let Some((start, dur)) = read_ts(&line) {
                new_event = true;
                pts_start = start;
                duration = dur;
                pos = io.avio_tell();
            } else if !line.is_empty() {
                if pts_start == AV_NOPTS_VALUE {
                    return Err(AVERROR_INVALIDDATA);
                }
                if !new_event {
                    self.q.insert(b"\n", true);
                }
                let idx = self.q.insert(&line, !new_event);
                let sub = &mut self.q.subs[idx];
                if new_event {
                    sub.pos = pos;
                    sub.pts = pts_start;
                    sub.duration = i64::from(duration);
                }
                new_event = false;
            }
        }

        self.q.finalize();
        ctx.format_name = "subviewer".to_string();
        ctx.format_long_name = "SubViewer subtitle format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // AVPacket.time_base keeps its 0/1 default: ff_subtitles_queue_read_packet
        // only copies the queue packet (see srt.rs).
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

    const SAMPLE: &[u8] = b"[INFORMATION]\n[TITLE]Sample\n[END INFORMATION]\n\
00:00:01.00,00:00:03.50\nHello\nWorld\n00:00:04.0,00:00:05.250\nNext\n";

    fn demux(data: &[u8]) -> (SubViewerDemuxer, AVFormatContext, MemoryIo) {
        let mut d = SubViewerDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(SubViewerDemuxer::probe_bytes(SAMPLE), 33);
        assert_eq!(
            SubViewerDemuxer::probe_bytes(b"00:00:01.00,00:00:02.00\nHi\n"),
            50
        );
        assert_eq!(
            SubViewerDemuxer::probe_bytes(b"\xEF\xBB\xBF[INFORMATION]\n"),
            33
        );
        assert_eq!(SubViewerDemuxer::probe_bytes(b"00:00:01.00\nHi\n"), 0);
        assert_eq!(SubViewerDemuxer::probe_bytes(b"not a subtitle\n"), 0);
    }

    #[test]
    fn header_extradata_metadata_packets() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        let st = &ctx.streams[0];
        assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 1000));
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SUBVIEWER);
        assert_eq!(
            st.codecpar.extradata,
            b"[INFORMATION]\n[TITLE]Sample\n[END INFORMATION]\n"
        );
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        let meta = ctx.metadata.as_ref().unwrap();
        assert_eq!(
            meta.get("title", None, 0).unwrap().value.as_deref(),
            Some("Sample")
        );

        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1000);
        assert_eq!(p.duration, 2500);
        assert_eq!(p.pos, 0); // upstream loses the timestamp line position
        assert_eq!(p.data(), b"Hello\nWorld");
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        // one-digit ms -> multiplier 100.
        assert_eq!(p.pts, 4000);
        assert_eq!(p.duration, 1250);
        assert_eq!(p.data(), b"Next");
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn text_before_timestamp_is_invalid_data() {
        let mut d = SubViewerDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sub");
        let mut io = MemoryIo::from_slice(b"orphan text\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn header_without_end_line_is_not_extradata() {
        let (_, ctx, _) = demux(b"[TITLE]Only\n00:00:01.00,00:00:02.00\nHi\n");
        assert!(ctx.streams[0].codecpar.extradata.is_empty());
        assert_eq!(
            ctx.metadata
                .as_ref()
                .unwrap()
                .get("title", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("Only")
        );
    }

    #[test]
    fn seek_to_pts() {
        let (mut d, mut ctx, mut io) = demux(SAMPLE);
        d.read_seek(&mut ctx, &mut io, 1000, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 1000);
        // av_seek_frame uses an INT64_MIN..INT64_MAX window, and
        // search_sub_ts() returns the entry before ts when two are adjacent.
        d.read_seek(&mut ctx, &mut io, 4000, false).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 1000);
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(), -38);
    }
}
