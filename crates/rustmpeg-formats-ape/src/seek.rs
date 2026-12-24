//! `av_seek_frame` / `avformat_seek_file` for APE, including the
//! `seek_frame_generic()` fallback (`libavformat/seek.c`, release/9.1).
//!
//! `ape_read_seek` (see [`ApeDemuxer::read_seek_flags`]) passes the raw
//! `AVSEEK_FLAG_*` word to `av_index_search_timestamp` and is only one half
//! of FFmpeg's seek flow. This module wires the APE demuxer into the literal
//! `libavformat/seek.c` port of `rustmpeg-format-core`:
//!
//! * [`ApeSeekFormat`] is the `AVInputFormat` vtable: `read_seek` forwards to
//!   `ape_read_seek` with the full flags word, `read_packet` to
//!   `ape_read_packet` (used by `seek_frame_generic()` when `read_seek`
//!   fails). `ff_ape_demuxer` has `read_seek` and `read_packet`, no
//!   `read_seek2` and no `read_timestamp`, and `p.flags == 0`
//!   (`AVFMT_NO_BYTE_SEEK`/`AVFMT_NOGENSEARCH` are not set, so
//!   `AVSEEK_FLAG_BYTE` takes the `seek_frame_byte()` path and a failing
//!   `ape_read_seek` falls back to `seek_frame_generic()`).
//! * [`ApeDemuxer::seek_context`] builds the `SeekContext` from the
//!   `AVFormatContext` and mirrors the seek table into stream 0's index:
//!   `ape_read_header` calls
//!   `av_add_index_entry(st, frames[i].pos, frames[i].pts, 0, 0, AVINDEX_KEYFRAME)`
//!   for every frame, and only the audio stream (index 0) gets entries.
//! * [`ApeDemuxer::read_seek_frame`], [`ApeDemuxer::read_seek_file`] and
//!   [`ApeDemuxer::read_seek_time`] drive `av_seek_frame` /
//!   `avformat_seek_file`; the last one is the exact
//!   `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` call ffprobe's
//!   `-read_intervals` makes.
//!
//! `AVSEEK_FLAG_BYTE` is handled by `seek_frame_byte()` before `read_seek` is
//! called: it clamps the position to `[data_offset, io.size() - 1]` and seeks
//! the IO, leaving `currentframe` untouched (`ape_read_packet` seeks to the
//! current frame position anyway, exactly like upstream). Because
//! `data_offset` is `avio_tell(pb)` after `read_header` (0 for a seekable
//! APE, since `ape_read_header` rewinds to 0 after parsing the tag), byte
//! seeks use the file position directly.
//!
//! On a successful `av_seek_frame` the core port queues attached pictures from
//! attached-pic streams (`avformat_queue_attached_pictures`); APE tag creation
//! sets `AV_DISPOSITION_ATTACHED_PIC` only for image binary fields, and those
//! packets are exposed by the core context's `raw_packet_buffer`, not by the
//! demuxer's `read_packet` (matching the C division between the demuxer
//! callback and `av_read_frame`).

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::seek::{
    AVINDEX_KEYFRAME, AV_INDEX_ENTRY_SIZE, AVIndexEntry, SeekCaps, SeekContext, SeekFormat,
    SeekIo, SeekStream, av_seek_frame, avformat_seek_file,
};
use rustmpeg_util::AVPacket;

use crate::demux::ApeDemuxer;

/// `SEEK_CUR` (the `libc` value, as in `aviobuf.rs`).
const SEEK_CUR: i32 = 1;

/// [`SeekIo`] over an [`AvioRead`] (C reaches the demuxer's IO as `s->pb`).
pub struct AvioSeek<'a> {
    pub io: &'a mut dyn AvioRead,
}

impl SeekIo for AvioSeek<'_> {
    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        match self.io.avio_seek(offset, whence) {
            Ok(p) => p,
            Err(e) => i64::from(e),
        }
    }

    fn read(&mut self, buf: &mut [u8]) -> i32 {
        match self.io.avio_read(buf) {
            Ok(n) => i32::try_from(n).unwrap_or(i32::MAX),
            Err(e) => e,
        }
    }

    fn size(&mut self) -> i64 {
        self.io.avio_size()
    }
}

/// [`AvioRead`] over the [`SeekIo`] that `seek.c` hands to the demuxer
/// callbacks.
///
/// `SeekIo` only has `seek`/`read`/`size`, so the current position is tracked
/// from those operations. It is initialised with `SEEK_CUR` because
/// `ape_read_packet` checks `avio_feof()` before seeking to the frame, and
/// [`seek_frame_generic`](rustmpeg_format_core::seek::seek_frame_generic)
/// may call `read_packet` right after an absolute seek.
pub struct SeekIoAvio<'a> {
    io: &'a mut dyn SeekIo,
    pos: i64,
    size: i64,
}

impl<'a> SeekIoAvio<'a> {
    fn new(io: &'a mut dyn SeekIo) -> Self {
        let size = io.size();
        let pos = io.seek(0, SEEK_CUR).max(0);
        Self { io, pos, size }
    }
}

impl AvioRead for SeekIoAvio<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let n = self.io.read(buf);
        if n < 0 {
            Err(n)
        } else {
            self.pos += i64::from(n);
            Ok(n as usize)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            let r = self.io.read(&mut b);
            if r < 0 {
                return Err(r);
            }
            if r == 0 {
                break;
            }
            self.pos += 1;
            buf[n] = b[0];
            n += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let p = self.io.seek(offset, whence);
        if p < 0 {
            Err(i32::try_from(p).unwrap_or(-1))
        } else {
            self.pos = p;
            Ok(p)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos
    }

    fn avio_size(&self) -> i64 {
        self.size
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.size
    }
}

/// The APE demuxer vtable (`AVInputFormat` callbacks) for `seek.c`.
pub struct ApeSeekFormat<'a> {
    pub demux: &'a mut ApeDemuxer,
    pub ctx: &'a mut AVFormatContext,
}

impl SeekFormat for ApeSeekFormat<'_> {
    fn caps(&self) -> SeekCaps {
        // ff_ape_demuxer: read_seek (ape_read_seek) and read_packet
        // (ape_read_packet); no read_seek2, no read_timestamp.
        SeekCaps {
            read_seek: true,
            read_seek2: false,
            read_timestamp: false,
            read_packet: true,
        }
    }

    // iformat_flags(): ff_ape_demuxer.p.flags is 0 (no
    // AVFMT_NO_BYTE_SEEK, no AVFMT_NOGENSEARCH, no AVFMT_GENERIC_INDEX).

    fn read_seek(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        // ape_read_seek searches `s->streams[stream_index]->index_entries`.
        // Only stream 0 (audio) has index entries; a tag-created stream has
        // none, so av_index_search_timestamp returns -1 there.
        if stream_index != 0 {
            return -1;
        }
        let mut avio = SeekIoAvio::new(io);
        match self
            .demux
            .read_seek_flags(&mut avio, timestamp, flags)
        {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn read_packet(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        pkt: &mut AVPacket,
    ) -> i32 {
        let mut avio = SeekIoAvio::new(io);
        match self.demux.read_packet(self.ctx, &mut avio) {
            Ok(p) => {
                let n = i32::try_from(p.size()).unwrap_or(i32::MAX);
                *pkt = p;
                n
            }
            Err(e) => e,
        }
    }
}

impl ApeDemuxer {
    /// The position `avformat_open_input` records as `s->data_offset` after
    /// `read_header` (for a seekable APE file this is 0: `ape_read_header`
    /// rewinds to the start after parsing the trailing tag).
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.data_offset
    }

    /// The `AVStream`/`FFStream` fields `seek.c` reads, as a [`SeekContext`].
    ///
    /// The APE frame table is mirrored into stream 0's index exactly like
    /// `ape_read_header`'s `av_add_index_entry(st, frame.pos, frame.pts, 0,
    /// 0, AVINDEX_KEYFRAME)` calls. Tag-created streams (binary fields) have
    /// no index entries.
    #[must_use]
    pub fn seek_context(&self, ctx: &AVFormatContext) -> SeekContext {
        let mut sc = SeekContext::new();
        sc.data_offset = self.data_offset;
        sc.url.clone_from(&ctx.url);
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut ss = SeekStream::new(i as i32);
            ss.time_base = st.time_base;
            ss.codec_type = st.codecpar.codec_type;
            ss.codec_id = st.codecpar.codec_id;
            ss.width = st.codecpar.width;
            ss.height = st.codecpar.height;
            ss.sample_rate = st.codecpar.sample_rate;
            ss.disposition = st.disposition;
            ss.discard = st.discard;
            ss.pts_wrap_bits = st.pts_wrap_bits;
            ss.codec_info_nb_frames = st.codec_info_nb_frames;
            if let Some(pic) = &st.attached_pic {
                ss.attached_pic = pic.clone();
            }
            if i == 0 {
                for f in &self.frames {
                    let mut ie = AVIndexEntry {
                        pos: f.pos,
                        timestamp: f.pts,
                        ..AVIndexEntry::default()
                    };
                    ie.set_flags(AVINDEX_KEYFRAME);
                    ie.set_size(0);
                    ss.index_entries.push(ie);
                }
                ss.nb_index_entries = ss.index_entries.len() as i32;
                ss.index_entries_allocated_size =
                    (ss.index_entries.len() * AV_INDEX_ENTRY_SIZE) as u32;
            }
            ss.probe_packets = sc.max_probe_packets;
            sc.streams.push(ss);
        }
        sc
    }

    /// `av_seek_frame()` with the APE vtable: `timestamp` is in
    /// `AV_TIME_BASE` units when `stream_index == -1`, otherwise in the
    /// stream's time base. `flags` is the raw `AVSEEK_FLAG_*` word:
    /// `AVSEEK_FLAG_BACKWARD` is forwarded to `ape_read_seek`,
    /// `AVSEEK_FLAG_BYTE` takes the `seek_frame_byte()` path, and a failed
    /// `ape_read_seek` falls back to `seek_frame_generic()`.
    ///
    /// # Errors
    /// The negative code of `av_seek_frame`: `AVERROR(EINVAL)` for an invalid
    /// stream index, or `-1` when neither the demuxer seek nor the generic
    /// fallback found a position.
    pub fn read_seek_frame(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let mut sc = self.seek_context(ctx);
        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = ApeSeekFormat { demux: self, ctx };
            av_seek_frame(
                &mut sc,
                stream_index,
                timestamp,
                flags,
                &mut io_adapter,
                &mut fmt,
            )
        };
        if ret < 0 {
            Err(ret)
        } else {
            Ok(())
        }
    }

    /// `avformat_seek_file()` with the APE vtable: seek to `ts` constrained
    /// to `[min_ts, max_ts]` (`AV_TIME_BASE` units when `stream_index == -1`).
    ///
    /// # Errors
    /// `-1` for an invalid interval (`min_ts > ts || max_ts < ts`) or when no
    /// position was found, `AVERROR(EINVAL)` for an invalid stream index.
    #[allow(clippy::too_many_arguments)]
    pub fn read_seek_file(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let mut sc = self.seek_context(ctx);
        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = ApeSeekFormat { demux: self, ctx };
            avformat_seek_file(
                &mut sc,
                stream_index,
                min_ts,
                ts,
                max_ts,
                flags,
                &mut io_adapter,
                &mut fmt,
            )
        };
        if ret < 0 {
            Err(ret)
        } else {
            Ok(())
        }
    }

    /// The exact seek ffprobe's `-read_intervals` performs:
    /// `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` with `ts` in
    /// `AV_TIME_BASE` (microsecond) units.
    ///
    /// # Errors
    /// See [`ApeDemuxer::read_seek_file`].
    pub fn read_seek_time(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts_us: i64,
    ) -> Result<(), i32> {
        self.read_seek_file(ctx, io, -1, -i64::MAX, ts_us, i64::MAX, 0)
    }
}
