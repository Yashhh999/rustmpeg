//! Ogg seeking (`ogg_read_seek` / `ogg_read_timestamp` in
//! `libavformat/oggdec.c`, release/9.1).
//!
//! Upstream wires Ogg seeking through the generic seek machinery:
//! `ogg_read_seek` resets the demuxer, arms `keyframe_seek` for video and
//! calls `ff_seek_frame_binary`; that drives `ogg_read_timestamp` (the
//! `read_timestamp` callback) with interpolated byte positions, then seeks
//! the IO and resets again. `ogg_read_timestamp` itself reads Ogg packets,
//! computes their PTS with the codec granule mapping and remembers the
//! position of the last key frame.
//!
//! This module reuses the literal `libavformat/seek.c` port from
//! `rustmpeg-format-core`: [`ff_seek_frame_binary`] and [`ff_gen_search`]
//! run on a [`SeekContext`] built from the [`AVFormatContext`], with
//! [`OggSeekFormat`] as the demuxer vtable. `ogg_read_timestamp` needs the
//! full Ogg demuxer (codec granule callbacks), so the vtable adapter carries
//! a borrow of it and of the format context; the `SeekIo` the search hands
//! to the callback is wrapped back into an [`AvioRead`] with a tracked
//! position (`SeekIo` has no `tell`, but Ogg always seeks absolutely first).
//!
//! # Local model
//!
//! * [`OggDemuxer::read_seek_stream`] is `ogg_read_seek` (stream index and
//!   `AVSEEK_FLAG_*` exposed like the C function). [`OggDemuxer::read_timestamp`]
//!   is `ogg_read_timestamp`.
//! * The local `InputFormat` trait merges `av_seek_frame` into
//!   [`crate::demux::OggDemuxer::read_seek`]: the single `ts` is expressed in
//!   the first stream's time base (the convention of the local CLI, which
//!   rescales from `AV_TIME_BASE` before calling). Like
//!   `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` it resolves the
//!   default stream with `av_find_default_stream_index` and seeks backwards;
//!   `by_bytes` is the `AVSEEK_FLAG_BYTE` path (`seek_frame_byte`).
//! * `avformat_queue_attached_pictures` is modelled both at open time
//!   (`avformat_open_input` calls it after `read_header`, see
//!   [`crate::demux::OggDemuxer`]) and after a successful seek: the attached
//!   pictures are queued (with the per-stream `cur_dts`/`first_dts`
//!   `avpriv_update_cur_dts` leaves) and
//!   [`crate::demux::OggDemuxer::read_packet`] drains them through the
//!   `compute_pkt_fields()` port of `rustmpeg-format-core`, exactly like
//!   `av_read_frame`. This is what makes the first packet of a file with
//!   cover art the picture packet - with no timestamps at open time (the
//!   picture stream is still fresh), and with interpolated timestamps after
//!   a seek.
//! * The generic index that `av_read_frame` builds for
//!   `AVFMT_GENERIC_INDEX` formats is not modelled by the local demux
//!   driver, so the search starts from an empty index (`ff_gen_search`
//!   interpolates from `data_offset`). ffprobe's `read_intervals` seek has
//!   index entries from `avformat_find_stream_info`; the oracle tests show
//!   the landing position is the same without them.
//! * `InputFormat::read_seek` clears the queued attached-picture packets (the
//!   queue part of `ff_read_frame_flush`) before seeking; the demuxer state
//!   is reset, and the local CLI calls it before reading or after draining.
//!
//! # Interval seeking (`avformat_seek_file`)
//!
//! [`OggDemuxer::read_seek_file`] is `avformat_seek_file()` over the literal
//! `seek.c` port, with the Ogg vtable above: since Ogg has `read_seek` but no
//! `read_seek2`, the generic fallback runs - direction chosen by the
//! unsigned distance to the interval bounds, `av_seek_frame()` to `ts`, then
//! (when the interval is non-degenerate and the first seek failed) the far
//! bound followed by `ts` with the direction flipped. This is exactly the
//! call ffprobe/ffmpeg make for `-read_intervals`/`-ss`:
//! `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)`.
//! `AVSEEK_FLAG_BACKWARD` is cleared first, like upstream.
//!
//! Errors: `-1` for an invalid interval (`min_ts > ts || max_ts < ts`, the C
//! `return -1`), `AVERROR(EINVAL)` for an out-of-range stream index, and the
//! negative code of the seek itself when every attempt fails.

use rustmpeg_format_core::avio::{
    AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE, AvioRead,
};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::demux::{DemuxContext, DemuxStream, compute_pkt_fields};
use rustmpeg_format_core::format::{
    AVFMT_GENERIC_INDEX, AVFMT_NOBINSEARCH, AVFMT_TS_DISCONT, media_type,
};
use rustmpeg_format_core::seek::{
    SeekCaps, SeekContext, SeekFormat, SeekIo, SeekStream, av_find_default_stream_index,
    av_seek_frame, avformat_seek_file, ff_seek_frame_binary,
};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, av_rescale_q, pkt_flag};

use crate::codecs::CodecKind;
use crate::demux::{OGG_FLAG_BOS, OGG_FLAG_EOS, OggDemuxer, RELATIVE_TS_BASE};

/// One packet queued by the `av_seek_frame` wrapper
/// (`avformat_queue_attached_pictures`) together with the `FFStream` state
/// `compute_pkt_fields()` reads and updates when `av_read_frame` drains it.
#[derive(Debug, Clone)]
pub struct QueuedPacket {
    /// The referenced `AVStream.attached_pic` packet.
    pub pkt: AVPacket,
    /// `FFStream.cur_dts` of the packet's stream at queue time.
    pub cur_dts: i64,
    /// `FFStream.first_dts` of the packet's stream at queue time.
    pub first_dts: i64,
}

/// `SeekIo` over an `AvioRead` (the C demuxer reaches `s->pb` directly).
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

/// `AvioRead` over the `SeekIo` that `seek.c` passes to `read_timestamp`.
///
/// `SeekIo` is only `seek`/`read`/`size`, so the current position is tracked
/// from those operations. The Ogg code always seeks to an absolute position
/// before reading, so the tracked position is exact.
struct SeekIoAvio<'a> {
    io: &'a mut dyn SeekIo,
    pos: i64,
    size: i64,
}

impl<'a> SeekIoAvio<'a> {
    fn new(io: &'a mut dyn SeekIo) -> Self {
        let size = io.size();
        Self { io, pos: 0, size }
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

/// The Ogg demuxer vtable (`AVInputFormat` callbacks) for `seek.c`.
struct OggSeekFormat<'a> {
    demux: &'a mut OggDemuxer,
    ctx: &'a mut AVFormatContext,
}

impl SeekFormat for OggSeekFormat<'_> {
    fn caps(&self) -> SeekCaps {
        SeekCaps {
            // ff_ogg_demuxer has read_seek (ogg_read_seek) and
            // read_timestamp (ogg_read_timestamp); no read_seek2.
            read_seek: true,
            read_seek2: false,
            read_timestamp: true,
            read_packet: false,
        }
    }

    fn iformat_flags(&self) -> i32 {
        // ff_ogg_demuxer.flags
        AVFMT_GENERIC_INDEX | AVFMT_TS_DISCONT | AVFMT_NOBINSEARCH
    }

    fn read_seek(
        &mut self,
        s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        let mut avio = SeekIoAvio::new(io);
        match self
            .demux
            .ogg_read_seek(s, self.ctx, &mut avio, stream_index, timestamp, flags)
        {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn read_timestamp(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        pos: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        let mut avio = SeekIoAvio::new(io);
        self.demux
            .read_timestamp(self.ctx, &mut avio, stream_index, pos, pos_limit)
    }
}

impl OggDemuxer {
    /// `ogg_read_timestamp`: scan Ogg packets from `*pos_arg` (updating it to
    /// the packet position) until `pos_limit`, returning the first timestamp
    /// of `stream_index` (remembering the last key frame position when
    /// `keyframe_seek` is armed).
    pub fn read_timestamp(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        pos_arg: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        let mut pts = AV_NOPTS_VALUE;
        let mut keypos: i64 = -1;
        // avio_seek() return ignored, as in C.
        let _ = io.avio_seek(*pos_arg, 0);
        self.reset(io);

        while io.avio_tell() <= pos_limit {
            let mut i = -1i32;
            let (mut pstart, mut psize) = (0i32, 0i32);
            if self
                .packet(ctx, io, &mut i, &mut pstart, &mut psize, pos_arg)
                .is_err()
            {
                break;
            }
            if i == stream_index {
                // Do not trust the last timestamps of an ogm video.
                let os = &self.streams[i as usize];
                if (os.flags & OGG_FLAG_EOS) != 0
                    && (os.flags & OGG_FLAG_BOS) == 0
                    && os.codec == Some(CodecKind::OgmVideo)
                {
                    continue;
                }
                pts = self.calc_pts(ctx, i as usize, None);
                self.validate_keyframe(ctx, i as usize, pstart as usize, psize as usize);
                if self.streams[i as usize].pflags & pkt_flag::KEY != 0 {
                    keypos = *pos_arg;
                } else if self.streams[i as usize].keyframe_seek != 0 {
                    // if we had a previous keyframe but no pts for it,
                    // return that keyframe with this pts value.
                    if keypos >= 0 {
                        *pos_arg = keypos;
                    } else {
                        pts = AV_NOPTS_VALUE;
                    }
                }
            }
            if pts != AV_NOPTS_VALUE {
                break;
            }
        }
        self.reset(io);
        pts
    }

    /// `ogg_read_seek`: reset, arm keyframe seeking for video, run the
    /// generic binary search over [`Self::read_timestamp`], reset again.
    ///
    /// # Errors
    ///
    /// Returns the negative error code of `ff_seek_frame_binary` when no
    /// position with a timestamp could be found (e.g. an empty or truncated
    /// file); `keyframe_seek` is cleared in that case like upstream.
    ///
    /// # Panics
    ///
    /// Panics when `stream_index` is outside the Ogg stream table
    /// (`av_assert0` upstream).
    pub fn read_seek_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let mut sc = self.seek_context(ctx);
        self.ogg_read_seek(&mut sc, ctx, io, stream_index, timestamp, flags)
    }

    /// The body of `ogg_read_seek` over the [`SeekContext`] of the caller
    /// (the wrapper's, so `avpriv_update_cur_dts` lands where `seek.c` reads
    /// it).
    fn ogg_read_seek(
        &mut self,
        sc: &mut SeekContext,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> Result<(), i32> {
        assert!(stream_index >= 0 && (stream_index as usize) < self.streams.len());
        // Ensure everything is reset even when seeking via the generated
        // index.
        self.reset(io);

        // Try seeking to a keyframe first. If this fails (very possible),
        // av_seek_frame will fall back to ignoring keyframes.
        if ctx.streams[stream_index as usize].codecpar.codec_type == media_type::VIDEO
            && flags & AVSEEK_FLAG_ANY == 0
        {
            self.streams[stream_index as usize].keyframe_seek = 1;
        }

        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = OggSeekFormat { demux: self, ctx };
            ff_seek_frame_binary(
                sc,
                stream_index,
                timestamp,
                flags,
                &mut io_adapter,
                &mut fmt,
            )
        };

        self.reset(io);
        self.copy_cur_dts(sc);
        if ret < 0 {
            self.streams[stream_index as usize].keyframe_seek = 0;
            Err(ret)
        } else {
            Ok(())
        }
    }

    /// ff_seek_frame_binary ends with ff_read_frame_flush() +
    /// avpriv_update_cur_dts(); copy the per-stream decode state back into
    /// the Ogg streams (FFStream and ogg_stream are merged here).
    fn copy_cur_dts(&mut self, sc: &SeekContext) {
        for (i, os) in self.streams.iter_mut().enumerate() {
            if let Some(ss) = sc.streams.get(i) {
                os.cur_dts = ss.cur_dts;
            }
        }
    }

    /// The `AVStream`/`FFStream` fields `seek.c` reads, as a [`SeekContext`].
    pub(crate) fn seek_context(&self, ctx: &AVFormatContext) -> SeekContext {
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
            if let Some(os) = self.streams.get(i) {
                ss.cur_dts = os.cur_dts;
                ss.first_dts = os.first_dts;
            }
            if let Some(pic) = &st.attached_pic {
                ss.attached_pic = pic.clone();
            }
            ss.probe_packets = sc.max_probe_packets;
            sc.streams.push(ss);
        }
        sc
    }

    /// The local-model `av_seek_frame` merged into one call: `ts` is in the
    /// first stream's time base (the local CLI convention), `by_bytes`
    /// selects the `AVSEEK_FLAG_BYTE` path.
    pub(crate) fn read_seek_local(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let mut sc = self.seek_context(ctx);
        let (stream_index, timestamp, flags) = if by_bytes {
            // av_seek_frame(s, -1, pos, AVSEEK_FLAG_BYTE): seek_frame_internal
            // flushes, seek_frame_byte() clamps to the payload and seeks.
            // ff_read_frame_flush() drops the packets queued by a previous
            // seek.
            self.packet_queue.clear();
            (-1, ts, AVSEEK_FLAG_BYTE)
        } else {
            if ctx.streams.is_empty() {
                return Err(-1);
            }
            let default = av_find_default_stream_index(&sc);
            if default < 0 {
                return Err(-1);
            }
            // ff_read_frame_flush() drops the packets queued by a previous
            // seek (av_seek_frame only reaches it once a stream is chosen).
            self.packet_queue.clear();
            // av_seek_frame(s, -1, ts, flags) rescales the AV_TIME_BASE
            // timestamp into the default stream's time base. The local caller
            // already expressed it in stream 0's time base, so convert from
            // there; with one stream (the usual Ogg case) this is the identity.
            let ts = if default == 0 {
                ts
            } else {
                av_rescale_q(
                    ts,
                    ctx.streams[0].time_base,
                    ctx.streams[default as usize].time_base,
                )
            };
            (default, ts, AVSEEK_FLAG_BACKWARD)
        };

        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = OggSeekFormat { demux: self, ctx };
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
            return Err(ret);
        }
        if sc.io_repositioned {
            // ogg_read_packet() resets when s->io_repositioned is set; do it
            // here since no packet is read in between.
            self.reset(io);
        }
        self.copy_cur_dts(&sc);
        // av_seek_frame() queued the attached pictures on success.
        self.queue_attached_pictures(&sc);
        Ok(())
    }

    /// `avformat_seek_file()`: seek to `ts` constrained to
    /// `[min_ts, max_ts]`, in the upstream API convention - `AV_TIME_BASE`
    /// units when `stream_index == -1`, stream time base otherwise.
    ///
    /// This is the interval API ffprobe's `-read_intervals` and ffmpeg's
    /// input `-ss` use. The Ogg vtable has `read_seek` but no `read_seek2`,
    /// so the generic fallback of `seek.c` runs (see the module docs).
    ///
    /// # Errors
    ///
    /// Returns `-1` for `min_ts > ts || max_ts < ts`, `AVERROR(EINVAL)`
    /// (`-22`) for an invalid stream index and the negative seek error when
    /// no position could be found.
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
        // avformat_seek_file() validates before touching any state: an
        // invalid call does not flush the packets queued by a previous seek.
        if min_ts > ts || max_ts < ts {
            return Err(-1);
        }
        if stream_index < -1 || stream_index >= ctx.streams.len() as i32 {
            return Err(-22);
        }
        if stream_index >= 0 || !ctx.streams.is_empty() {
            // ff_read_frame_flush() drops the packets queued by a previous
            // seek (av_seek_frame() flushes once it has a stream to seek).
            self.packet_queue.clear();
        }

        let mut sc = self.seek_context(ctx);
        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = OggSeekFormat { demux: self, ctx };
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
            return Err(ret);
        }
        // The last successful av_seek_frame() inside avformat_seek_file()
        // queued the attached pictures (each attempt starts with
        // ff_read_frame_flush, so only its buffer survives).
        self.queue_attached_pictures(&sc);
        Ok(())
    }

    /// Move the packets the `av_seek_frame` wrapper queued
    /// (`SeekContext::raw_packet_buffer`) into [`OggDemuxer::packet_queue`],
    /// remembering the stream state `compute_pkt_fields()` will read.
    fn queue_attached_pictures(&mut self, sc: &SeekContext) {
        for pkt in &sc.raw_packet_buffer {
            let idx = pkt.stream_index.max(0) as usize;
            let (cur_dts, first_dts) = sc
                .streams
                .get(idx)
                .map_or((RELATIVE_TS_BASE, AV_NOPTS_VALUE), |st| {
                    (st.cur_dts, st.first_dts)
                });
            self.packet_queue.push_back(QueuedPacket {
                pkt: pkt.clone(),
                cur_dts,
                first_dts,
            });
        }
    }

    /// Drain one packet queued by a seek through the `compute_pkt_fields()`
    /// port - what `av_read_frame()` does with `raw_packet_buffer` entries
    /// before returning them (no parser, so `pc == NULL`).
    ///
    /// The packet's stream state (`cur_dts`/`first_dts`/`start_time`) is
    /// carried in the queue entry and propagated to later packets of the same
    /// stream. Only attached pictures are ever queued, i.e. still-image video
    /// streams, so `avctx->has_b_frames` is 0 and no packet list is pending.
    pub(crate) fn read_queued_packet(&mut self, ctx: &mut AVFormatContext) -> Option<AVPacket> {
        let mut q = self.packet_queue.pop_front()?;
        let idx = q.pkt.stream_index.max(0) as usize;
        if idx >= ctx.streams.len() {
            return Some(q.pkt);
        }

        let mut dc = DemuxContext::new();
        dc.flags = ctx.flags;
        dc.iformat_name.clone_from(&ctx.format_name);
        dc.iformat_flags = AVFMT_GENERIC_INDEX | AVFMT_TS_DISCONT | AVFMT_NOBINSEARCH;
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut ds = DemuxStream::new(i as i32);
            ds.id = st.id;
            ds.codecpar = st.codecpar.clone();
            ds.time_base = st.time_base;
            ds.start_time = st.start_time;
            ds.r_frame_rate = st.r_frame_rate;
            ds.avg_frame_rate = st.avg_frame_rate;
            ds.pts_wrap_bits = st.pts_wrap_bits;
            ds.avctx.framerate = st.codec_framerate;
            ds.avctx.par = st.codecpar.clone();
            if i == idx {
                ds.cur_dts = q.cur_dts;
                ds.first_dts = q.first_dts;
            }
            dc.streams.push(ds);
        }

        compute_pkt_fields(
            &mut dc,
            idx,
            None,
            &mut q.pkt,
            AV_NOPTS_VALUE,
            AV_NOPTS_VALUE,
        );

        ctx.streams[idx].start_time = dc.streams[idx].start_time;
        for later in &mut self.packet_queue {
            if later.pkt.stream_index == q.pkt.stream_index {
                later.cur_dts = dc.streams[idx].cur_dts;
                later.first_dts = dc.streams[idx].first_dts;
            }
        }
        Some(q.pkt)
    }
}
