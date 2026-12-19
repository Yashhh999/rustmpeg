//! `av_seek_frame` / `avformat_seek_file` for VOC, including the
//! `seek_frame_generic()` fallback (`libavformat/seek.c`, release/9.1).
//!
//! `voc_read_seek` (see [`VocDemuxer::read_seek_flags`]) only handles the
//! case where the requested timestamp maps to an index entry that is not the
//! last one; otherwise it returns -1 and the caller (`av_seek_frame`) falls
//! back to `seek_frame_generic()`. This module wires the VOC demuxer into the
//! literal `seek.c` port of `rustmpeg-format-core`:
//!
//! * [`SeekContext`] is built from the [`AVFormatContext`] plus the index the
//!   VOC demuxer accumulated in `ff_voc_get_packet` (in C the index lives on
//!   the `AVStream`; here it is mirrored from [`VocDemuxer::index_entries`]
//!   before every seek step).
//! * [`VocSeekFormat`] is the demuxer vtable: `read_seek` forwards to
//!   `voc_read_seek` and `read_packet` to `ff_voc_get_packet` (which keeps
//!   extending the index while `seek_frame_generic` scans forward).
//! * `data_offset` is the position `avformat_open_input` records after
//!   `read_header` (26 for VOC), used by `seek_frame_generic` when no index
//!   entry exists yet.
//!
//! The `AVFMT_GENERIC_INDEX` flag is not set for VOC (the demuxer inserts its
//! own index entries), and `ff_voc_demuxer` has no `read_timestamp`, so
//! `seek_frame_internal` goes straight from `read_seek` to
//! `seek_frame_generic`. `avformat_queue_attached_pictures` is a no-op for
//! VOC (no attached pictures are ever created).

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::seek::{
    AVINDEX_KEYFRAME, AV_INDEX_ENTRY_SIZE, AVIndexEntry, SeekCaps, SeekContext, SeekFormat,
    SeekIo, SeekStream, av_seek_frame, avformat_seek_file,
};
use rustmpeg_util::AVPacket;

use crate::VocDemuxer;

/// `SEEK_CUR` (the `libc` value, as in `aviobuf.rs`).
const SEEK_CUR: i32 = 1;

/// [`SeekIo`] over an [`AvioRead`] (C reaches the demuxer's IO as `s->pb`).
struct AvioSeek<'a> {
    io: &'a mut dyn AvioRead,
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
            Ok(n) => n as i32,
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
/// `SeekIo` is only `seek`/`read`/`size`, so the current position is tracked
/// from those operations; it starts at the real IO position (queried with
/// `SEEK_CUR`), which matters because `ff_voc_get_packet` records
/// `avio_tell(pb)` in every index entry.
struct SeekIoAvio<'a> {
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

/// The VOC demuxer vtable (`AVInputFormat` callbacks) for `seek.c`.
struct VocSeekFormat<'a> {
    demux: &'a mut VocDemuxer,
    ctx: &'a mut AVFormatContext,
}

impl VocSeekFormat<'_> {
    /// Mirror the demuxer's index into the `SeekContext` stream (in C both
    /// are `sti->index_entries`).
    fn sync_index(&self, s: &mut SeekContext) {
        let Some(st) = s.streams.get_mut(0) else {
            return;
        };
        st.index_entries.clear();
        for e in self.demux.index_entries() {
            let mut ie = AVIndexEntry {
                pos: e.pos,
                timestamp: e.timestamp,
                ..AVIndexEntry::default()
            };
            ie.set_flags(AVINDEX_KEYFRAME);
            ie.set_size(e.size as i32);
            st.index_entries.push(ie);
        }
        st.nb_index_entries = st.index_entries.len() as i32;
        st.index_entries_allocated_size = (st.index_entries.len() * AV_INDEX_ENTRY_SIZE) as u32;
    }
}

impl SeekFormat for VocSeekFormat<'_> {
    fn caps(&self) -> SeekCaps {
        // ff_voc_demuxer: read_seek (voc_read_seek) and read_packet; no
        // read_seek2, no read_timestamp.
        SeekCaps {
            read_seek: true,
            read_seek2: false,
            read_timestamp: false,
            read_packet: true,
        }
    }

    // iformat_flags(): ff_voc_demuxer.p.flags is 0 (no AVFMT_GENERIC_INDEX,
    // no AVFMT_NOGENSEARCH, no AVFMT_NO_BYTE_SEEK).

    fn read_seek(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        // voc_read_seek only ever has one stream to look up; the local
        // read_seek_flags has no stream_index parameter for that reason.
        let _ = stream_index;
        let mut avio = SeekIoAvio::new(io);
        match self
            .demux
            .read_seek_flags(self.ctx, &mut avio, timestamp, flags)
        {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn read_packet(&mut self, s: &mut SeekContext, io: &mut dyn SeekIo, pkt: &mut AVPacket) -> i32 {
        let mut avio = SeekIoAvio::new(io);
        match self.demux.read_packet(self.ctx, &mut avio) {
            Ok(p) => {
                let n = p.data().len() as i32;
                *pkt = p;
                self.sync_index(s);
                n
            }
            Err(e) => e,
        }
    }
}

impl VocDemuxer {
    /// The `AVStream`/`FFStream` fields `seek.c` reads, as a [`SeekContext`].
    ///
    /// The VOC index is mirrored into stream 0 (the only stream
    /// `ff_voc_get_packet` ever creates).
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
            if i == 0 {
                for e in &self.index {
                    let mut ie = AVIndexEntry {
                        pos: e.pos,
                        timestamp: e.timestamp,
                        ..AVIndexEntry::default()
                    };
                    ie.set_flags(AVINDEX_KEYFRAME);
                    ie.set_size(e.size as i32);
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

    /// `av_seek_frame()` with the VOC vtable (see the module docs):
    /// `timestamp` is in `AV_TIME_BASE` units when `stream_index == -1`,
    /// otherwise in the stream's time base. `flags` is the raw `AVSEEK_FLAG_*`
    /// word (`AVSEEK_FLAG_BYTE` takes the byte-seek path).
    ///
    /// # Errors
    /// The negative code of `av_seek_frame` (`AVERROR(EINVAL)` for an invalid
    /// stream index, -1 when neither `voc_read_seek` nor
    /// `seek_frame_generic()` found a position).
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
            let mut fmt = VocSeekFormat { demux: self, ctx };
            av_seek_frame(
                &mut sc,
                stream_index,
                timestamp,
                flags,
                &mut io_adapter,
                &mut fmt,
            )
        };
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    /// `avformat_seek_file()` with the VOC vtable: seek to `ts` constrained
    /// to `[min_ts, max_ts]` (`AV_TIME_BASE` units when `stream_index == -1`).
    ///
    /// This is the call ffprobe's `-read_intervals` makes
    /// (`avformat_seek_file(fmt, -1, -INT64_MAX, ts, INT64_MAX, 0)`) and that
    /// ffmpeg's input `-ss` goes through; it retries with the interval bounds
    /// when the direct seek fails (`seek.c`).
    ///
    /// # Errors
    /// -1 for an invalid interval (`min_ts > ts || max_ts < ts`) or when no
    /// position was found, `AVERROR(EINVAL)` for an invalid stream index.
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
            let mut fmt = VocSeekFormat { demux: self, ctx };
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
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    /// The exact seek ffprobe's `-read_intervals` performs:
    /// `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` with `ts` in
    /// `AV_TIME_BASE` (microsecond) units.
    ///
    /// # Errors
    /// See [`VocDemuxer::read_seek_file`].
    pub fn read_seek_time(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts_us: i64,
    ) -> Result<(), i32> {
        self.read_seek_file(ctx, io, -1, -i64::MAX, ts_us, i64::MAX, 0)
    }

    /// The `avformat_open_input` data offset (position after the header).
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.data_offset
    }
}
