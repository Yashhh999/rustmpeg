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
//! * `av_seek_frame`'s `avformat_queue_attached_pictures` step has no
//!   equivalent in the local context (no queued-picture packet list) and is
//!   not modelled.
//! * The generic index that `av_read_frame` builds for
//!   `AVFMT_GENERIC_INDEX` formats is not modelled by the local demux
//!   driver, so the search starts from an empty index (`ff_gen_search`
//!   interpolates from `data_offset`). ffprobe's `read_intervals` seek has
//!   index entries from `avformat_find_stream_info`; the oracle tests show
//!   the landing position is the same without them.
//! * `InputFormat::read_seek` does not flush the caller's packet queues
//!   (`ff_read_frame_flush`'s queue part); the demuxer state is reset, and
//!   the local CLI calls it before reading or after draining.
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

use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD, AvioRead};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::format::{
    AVFMT_GENERIC_INDEX, AVFMT_NOBINSEARCH, AVFMT_TS_DISCONT, media_type,
};
use rustmpeg_format_core::seek::{
    SeekCaps, SeekContext, SeekFormat, SeekIo, SeekStream, av_find_default_stream_index,
    avformat_seek_file, ff_seek_frame_binary,
};
use rustmpeg_util::{AV_NOPTS_VALUE, av_rescale_q, pkt_flag};

use crate::codecs::CodecKind;
use crate::demux::{OGG_FLAG_BOS, OGG_FLAG_EOS, OggDemuxer};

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
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        let mut avio = SeekIoAvio::new(io);
        match self
            .demux
            .read_seek_stream(self.ctx, &mut avio, stream_index, timestamp, flags)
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

        let mut sc = self.seek_context(ctx);
        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = OggSeekFormat { demux: self, ctx };
            ff_seek_frame_binary(
                &mut sc,
                stream_index,
                timestamp,
                flags,
                &mut io_adapter,
                &mut fmt,
            )
        };

        self.reset(io);
        // ff_seek_frame_binary ends with ff_read_frame_flush() +
        // avpriv_update_cur_dts(); copy the per-stream decode state back into
        // the Ogg streams (FFStream and ogg_stream are merged here).
        for (i, os) in self.streams.iter_mut().enumerate() {
            if let Some(ss) = sc.streams.get(i) {
                os.cur_dts = ss.cur_dts;
            }
        }
        if ret < 0 {
            self.streams[stream_index as usize].keyframe_seek = 0;
            Err(ret)
        } else {
            Ok(())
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
        if by_bytes {
            // seek_frame_byte(): clamp to the payload and seek. The C code
            // sets io_repositioned; ogg_read_packet then resets on the next
            // read. Resetting here leaves the same demuxer state.
            let pos_min = self.data_offset;
            let pos_max = io.avio_size().wrapping_sub(1);
            let pos = if ts < pos_min {
                pos_min
            } else if ts > pos_max {
                pos_max
            } else {
                ts
            };
            let _ = io.avio_seek(pos, 0);
            self.reset(io);
            return Ok(());
        }

        if ctx.streams.is_empty() {
            return Err(-1);
        }
        let sc = self.seek_context(ctx);
        let default = av_find_default_stream_index(&sc);
        if default < 0 {
            return Err(-1);
        }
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
        self.read_seek_stream(ctx, io, default, ts, AVSEEK_FLAG_BACKWARD)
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
        if ret < 0 { Err(ret) } else { Ok(()) }
    }
}
