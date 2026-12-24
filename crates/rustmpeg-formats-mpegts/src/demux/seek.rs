//! Timestamp seeking for the MPEG-TS demuxer: `mpegts_get_dts` (the
//! `read_timestamp` callback of `ff_mpegts_demuxer` / `ff_mpegtsraw_demuxer`)
//! wired into the literal `libavformat/seek.c` port
//! (`rustmpeg-format-core::seek`), release/9.1.
//!
//! Upstream `mpegts.c` has no `read_seek`/`read_seek2` callback: the demuxer
//! table only sets `read_timestamp = mpegts_get_dts` (`mpegts_get_pcr` exists
//! but is `av_unused`). `av_seek_frame()` therefore reaches
//! `ff_seek_frame_binary()`, which drives [`MpegTsDemuxer::mpegts_get_dts`]
//! with interpolated byte positions. `mpegts_get_dts` aligns `*ppos` to a TS
//! packet boundary using `pos47_full % raw_packet_size`, flushes the demuxer,
//! seeks and then reads packets with `av_read_frame` until the first packet of
//! the requested stream at/after `*ppos`, adding an index entry
//! (`ff_reduce_index` + `av_add_index_entry`) for every returned packet with a
//! DTS and a position.
//!
//! # Rust model
//!
//! * [`MpegTsSeekFormat`] is the `AVInputFormat` vtable for the `seek.c`
//!   driver. Its [`SeekFormat::read_timestamp`] is `mpegts_get_dts`; its
//!   [`SeekFormat::read_packet`] is `av_read_frame` (the local
//!   [`MpegTsDemuxer::read_packet_impl`], used by the generic index search).
//! * The `AVFormatContext` is the caller's [`AVFormatContext`]; `s->streams`
//!   index entries (`FFStream.index_entries`) live in the [`SeekContext`] the
//!   search operates on, exactly like the C `AVStream` objects shared between
//!   `seek.c` and `mpegts.c`. The per-stream wrap fields
//!   (`pts_wrap_bits`/`pts_wrap_reference`/`pts_wrap_behavior`) are copied from
//!   the demuxer's [`StreamState`] table, which owns them in this port; they
//!   are re-synced after every packet read because `update_timestamps()` can
//!   establish the wrap reference while the search is running (in C the same
//!   `AVStream` is read by `av_add_index_entry`).
//! * `s->pb` is a [`SeekIo`]; [`AvioSeek`] adapts the caller's [`AvioRead`],
//!   and [`SeekIoAvio`] adapts back for `mpegts_get_dts` (which reads TS
//!   packets).
//! * [`MpegTsDemuxer::read_seek_file`] is `avformat_seek_file()` and
//!   [`MpegTsDemuxer::read_seek_time`] is ffprobe's
//!   `avformat_seek_file(fmt, -1, -INT64_MAX, ts, INT64_MAX, 0)` call.
//!
//! # Documented limits
//!
//! * `mpegts_get_pcr` is not ported: upstream marks it `av_unused` and the
//!   demuxer tables only reference `mpegts_get_dts`.
//! * `AVStream` bookkeeping that `libavformat/demux.c` updates while reading
//!   (`first_dts`, `cur_dts`, `pts_buffer`, `last_dts_for_order_check`, ...)
//!   is not modelled; the parser stage of this port reproduces the observable
//!   packet fields instead (see `parser_stage`). `SeekStream.first_dts` starts
//!   at `AV_NOPTS_VALUE`, so `ff_read_frame_flush()` sets `cur_dts` to
//!   `RELATIVE_TS_BASE` where a full ffprobe run would have `AV_NOPTS_VALUE`
//!   after `avformat_find_stream_info`.
//! * On a failed seek the packets queued by the search are dropped (the IO
//!   position left by the last attempt is kept), whereas C would still return
//!   them from `packet_buffer`/`parse_queue`.
//! * The `mpegtsraw` demuxer uses the same `mpegts_get_dts` callback, but
//!   its `av_read_frame` dispatches to `mpegts_raw_read_packet`; the
//!   [`MpegTsRawDemuxer`](super::MpegTsRawDemuxer) entry points therefore
//!   drive the seek port with the raw packet reader.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use rustmpeg_format_core::avio::{AVSEEK_FLAG_BYTE, AvioRead};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_SET};
use rustmpeg_format_core::context::{AVFormatContext, AV_TIME_BASE_Q};
use rustmpeg_format_core::format::{AVFMT_SHOW_IDS, AVFMT_TS_DISCONT};
use rustmpeg_format_core::seek::{
    av_add_index_entry, av_seek_frame, avformat_seek_file, ff_read_frame_flush, ff_reduce_index,
    SeekCaps, SeekContext, SeekFormat, SeekIo, SeekStream, AVINDEX_KEYFRAME,
};
use rustmpeg_util::{av_rescale_q, AVPacket, AV_NOPTS_VALUE};

use super::MpegTsDemuxer;

/// `SeekIo` over the caller's [`AvioRead`] (the C demuxer reaches `s->pb`
/// directly).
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

/// `AvioRead` over a [`SeekIo`], for the TS-packet reader.
///
/// The position is tracked from the seek/read calls (the demuxer always seeks
/// to an absolute position before reading, and all relative seeks go through
/// [`SeekIo::seek`]).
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
        self.size >= 0 && self.pos >= self.size
    }
}

/// The `AVInputFormat` vtable of `ff_mpegts_demuxer` / `ff_mpegtsraw_demuxer`
/// as seen by `seek.c`.
struct MpegTsSeekFormat<'a> {
    demux: &'a mut MpegTsDemuxer,
    ctx: &'a mut AVFormatContext,
    /// `true` for `ff_mpegtsraw_demuxer` (`read_packet = mpegts_raw_read_packet`).
    raw: bool,
}

impl SeekFormat for MpegTsSeekFormat<'_> {
    fn caps(&self) -> SeekCaps {
        // ff_mpegts_demuxer / ff_mpegtsraw_demuxer have read_timestamp
        // (mpegts_get_dts) only; no read_seek / read_seek2 / read_packet
        // specific hooks beyond their read_packet.
        SeekCaps {
            read_seek: false,
            read_seek2: false,
            read_timestamp: true,
            read_packet: true,
        }
    }

    fn iformat_flags(&self) -> i32 {
        // ff_mpegts_demuxer.p.flags (only the AVFMT_NO* bits matter to
        // seek.c; mpegts has none of them).
        AVFMT_SHOW_IDS | AVFMT_TS_DISCONT
    }

    fn read_timestamp(
        &mut self,
        s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        pos: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        let mut avio = SeekIoAvio::new(io);
        self.demux.mpegts_get_dts_impl(
            s,
            self.ctx,
            &mut avio,
            stream_index,
            pos,
            pos_limit,
            self.raw,
        )
    }

    fn read_packet(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        pkt: &mut AVPacket,
    ) -> i32 {
        // av_read_frame(): the local packet loop (mpegts_read_packet /
        // mpegts_raw_read_packet plus the parser stage and timestamp
        // unwrapping of demux.c).
        let mut avio = SeekIoAvio::new(io);
        let res = if self.raw {
            self.demux.read_packet_raw(self.ctx, &mut avio)
        } else {
            self.demux.read_packet_impl(self.ctx, &mut avio)
        };
        match res {
            Ok(p) => {
                *pkt = p;
                0
            }
            Err(e) => e,
        }
    }
}

impl MpegTsDemuxer {
    /// `mpegts_get_dts()`: the `read_timestamp` callback.
    ///
    /// Aligns `*ppos` to a TS packet (using `pos47_full % raw_packet_size`),
    /// flushes the demuxer, seeks there and reads packets until a packet of
    /// `stream_index` at/after the aligned position is found. Every packet
    /// with a DTS and a position gets an index entry in `s.streams[]`.
    /// Returns the DTS (and updates `*ppos` to the packet position) or
    /// `AV_NOPTS_VALUE`.
    pub fn mpegts_get_dts(
        &mut self,
        s: &mut SeekContext,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        ppos: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        self.mpegts_get_dts_impl(s, ctx, io, stream_index, ppos, pos_limit, false)
    }

    /// `mpegts_get_dts()` with the packet reader chosen by the demuxer
    /// (`mpegts_read_packet` vs `mpegts_raw_read_packet`).
    #[allow(clippy::too_many_arguments)]
    fn mpegts_get_dts_impl(
        &mut self,
        s: &mut SeekContext,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        ppos: &mut i64,
        pos_limit: i64,
        raw: bool,
    ) -> i64 {
        let raw_size = self.raw_packet_size as i64;
        if raw_size == 0 {
            // mpegts_read_header() always sets a packet size; seeking before
            // it is division by zero (UB) in C. Defined here as "no timestamp".
            return AV_NOPTS_VALUE;
        }
        let pos47 = self.pos47_full.wrapping_rem(raw_size);
        let mut pos = (*ppos)
            .wrapping_add(raw_size)
            .wrapping_sub(1)
            .wrapping_sub(pos47)
            .wrapping_div(raw_size)
            .wrapping_mul(raw_size)
            .wrapping_add(pos47);
        ff_read_frame_flush(s);
        // The demuxer/parser side of ff_read_frame_flush(): C closes the
        // stream parsers and drops the packet lists.
        self.flush_read_state();
        if io.avio_seek(pos, SEEK_SET).is_err() {
            return AV_NOPTS_VALUE;
        }
        self.sync_all_seek_streams(s);
        while pos < pos_limit {
            let res = if raw {
                // av_read_frame() dispatches to mpegts_raw_read_packet.
                self.read_packet_raw(ctx, io)
            } else {
                self.read_packet_impl(ctx, io)
            };
            let Ok(pkt) = res else {
                // av_read_frame() error (including EAGAIN, which av_read_frame
                // returns as-is when genpts is disabled).
                return AV_NOPTS_VALUE;
            };
            // update_timestamps() may have established the wrap reference
            // while reading; in C seek.c and the demuxer share the AVStream.
            self.sync_all_seek_streams(s);
            if pkt.dts != AV_NOPTS_VALUE && pkt.pos >= 0 {
                let si = pkt.stream_index;
                if si >= 0 && (si as usize) < s.streams.len() {
                    ff_reduce_index(s, si as usize);
                    av_add_index_entry(
                        &mut s.streams[si as usize],
                        pkt.pos,
                        pkt.dts,
                        0,
                        0,
                        AVINDEX_KEYFRAME, /* FIXME keyframe? */
                    );
                    if si == stream_index && pkt.pos >= *ppos {
                        let dts = pkt.dts;
                        *ppos = pkt.pos;
                        return dts;
                    }
                }
            }
            pos = pkt.pos;
        }
        AV_NOPTS_VALUE
    }

    /// `avformat_seek_file()` over the literal `seek.c` port with the
    /// mpegts vtable. `ts`/`min_ts`/`max_ts` are in `AV_TIME_BASE` units when
    /// `stream_index == -1`, otherwise in the stream's time base.
    ///
    /// # Errors
    ///
    /// `-1` for an invalid interval (`min_ts > ts || max_ts < ts`), `-22`
    /// (`AVERROR(EINVAL)`) for an invalid stream index, and the negative seek
    /// error when no position could be found.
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
        self.read_seek_file_impl(ctx, io, stream_index, min_ts, ts, max_ts, flags, false)
    }

    /// `read_seek_file` with the demuxer's read_packet / read_timestamp
    /// selected (`raw = true` for `ff_mpegtsraw_demuxer`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_seek_file_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
        raw: bool,
    ) -> Result<(), i32> {
        // avformat_seek_file() validates before touching any state.
        if min_ts > ts || max_ts < ts {
            return Err(-1);
        }
        if stream_index < -1 || stream_index >= ctx.streams.len() as i32 {
            return Err(-22);
        }

        let mut sc = self.seek_context(ctx);
        let ret = {
            let mut io_adapter = AvioSeek { io };
            let mut fmt = MpegTsSeekFormat {
                demux: self,
                ctx,
                raw,
            };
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
        // The search read packets after the IO was moved; drop them so the
        // next read continues at the position the seek left (`read_seek_file`
        // is the end of the operation from the caller's point of view).
        self.flush_read_state();
        // FFStream.index_entries are not cleared by ff_read_frame_flush():
        // keep what the search added for the next seek.
        for (i, ss) in sc.streams.iter().enumerate() {
            if let Some(state) = self.stream_states.get_mut(i) {
                state.index_entries.clone_from(&ss.index_entries);
                state.nb_index_entries = ss.nb_index_entries;
                state.index_entries_allocated_size = ss.index_entries_allocated_size;
            }
        }
        self.handle_seek_pictures(&mut sc);
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    /// The exact seek ffprobe's `-read_intervals` performs:
    /// `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` with `ts` in
    /// `AV_TIME_BASE` (microsecond) units.
    ///
    /// # Errors
    ///
    /// See [`MpegTsDemuxer::read_seek_file`].
    pub fn read_seek_time(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts_us: i64,
    ) -> Result<(), i32> {
        self.read_seek_file(ctx, io, -1, -i64::MAX, ts_us, i64::MAX, 0)
    }

    /// Move the packets `avformat_queue_attached_pictures()` queued into the
    /// raw packet buffer of the seek context into the demuxer's raw queue
    /// (they go through the parser stage like any raw packet).
    fn handle_seek_pictures(&mut self, sc: &mut SeekContext) {
        for pkt in sc.raw_packet_buffer.drain(..) {
            self.raw_pending.push_back(pkt);
        }
        sc.raw_packet_buffer_size = 0;
    }

    /// The `AVStream`/`FFStream` fields `seek.c` reads, as a [`SeekContext`].
    pub(crate) fn seek_context(&self, ctx: &AVFormatContext) -> SeekContext {
        let mut sc = SeekContext::new();
        // s->data_offset: mpegts_read_header() seeks back to the start, so
        // avformat_open_input() records 0.
        sc.data_offset = 0;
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
            if let Some(state) = self.stream_states.get(i) {
                ss.discard = state.discard;
                ss.pts_wrap_bits = state.pts_wrap_bits;
                ss.pts_wrap_reference = state.pts_wrap_reference;
                ss.pts_wrap_behavior = state.pts_wrap_behavior;
                // FFStream.index_entries persist across seeks in C.
                ss.index_entries.clone_from(&state.index_entries);
                ss.nb_index_entries = state.nb_index_entries;
                ss.index_entries_allocated_size = state.index_entries_allocated_size;
            }
            ss.probe_packets = sc.max_probe_packets;
            sc.streams.push(ss);
        }
        sc
    }

    /// Re-sync one stream's wrap state from the demuxer (the shared
    /// `AVStream` in C) into the seek context.
    pub(crate) fn sync_seek_stream(&self, s: &mut SeekContext, idx: usize) {
        if let (Some(state), Some(ss)) = (self.stream_states.get(idx), s.streams.get_mut(idx)) {
            ss.pts_wrap_bits = state.pts_wrap_bits;
            ss.pts_wrap_reference = state.pts_wrap_reference;
            ss.pts_wrap_behavior = state.pts_wrap_behavior;
        }
    }

    fn sync_all_seek_streams(&self, s: &mut SeekContext) {
        for i in 0..s.streams.len() {
            self.sync_seek_stream(s, i);
        }
    }

    /// Drop queued packets and parser state (the demuxer side of
    /// `ff_read_frame_flush()`); the PES filters are reset by
    /// `handle_packets()` when it detects the IO position change.
    pub(crate) fn flush_read_state(&mut self) {
        self.raw_pending.clear();
        self.out_queue.clear();
        for st in &mut self.audio_split {
            *st = super::parser_stage::AudioSplit::new();
        }
        self.out_pkt = None;
        self.eof = false;
    }

    /// The local `InputFormat::read_seek` model: `ts` is in the first
    /// stream's time base, `by_bytes` selects the `AVSEEK_FLAG_BYTE` path.
    pub(crate) fn read_seek_local(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        self.read_seek_local_impl(ctx, io, ts, by_bytes, false)
    }

    /// Local `InputFormat::read_seek` model with the demuxer vtable selected
    /// (`raw = true` for `ff_mpegtsraw_demuxer`).
    pub(crate) fn read_seek_local_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
        raw: bool,
    ) -> Result<(), i32> {
        if by_bytes {
            // av_seek_frame(s, -1, pos, AVSEEK_FLAG_BYTE): seek_frame_byte()
            // clamps to [data_offset, size-1] and sets io_repositioned.
            let mut sc = self.seek_context(ctx);
            let ret = {
                let mut io_adapter = AvioSeek { io };
                let mut fmt = MpegTsSeekFormat {
                    demux: self,
                    ctx,
                    raw,
                };
                av_seek_frame(
                    &mut sc,
                    -1,
                    ts,
                    AVSEEK_FLAG_BYTE,
                    &mut io_adapter,
                    &mut fmt,
                )
            };
            self.flush_read_state();
            if ret < 0 { Err(ret) } else { Ok(()) }
        } else {
            if ctx.streams.is_empty() {
                return Err(-1);
            }
            // The local caller expresses `ts` in stream 0's time base;
            // avformat_seek_file() wants AV_TIME_BASE units for stream -1.
            let ts_us = av_rescale_q(ts, ctx.streams[0].time_base, AV_TIME_BASE_Q);
            self.read_seek_file_impl(ctx, io, -1, i64::MIN, ts_us, i64::MAX, 0, raw)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_format_core::seek::{av_find_default_stream_index, seek_frame_generic};

    fn fixture() -> Vec<u8> {
        std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/demux/mpeg2_mp2.ts"),
        )
        .expect("fixture")
    }

    /// Without `AVFMT_GENERIC_INDEX` no index entries are added by
    /// `av_read_frame`, so `seek_frame_generic` reads packets up to the target
    /// and then fails to find an index entry (the reason mpegts uses
    /// `read_timestamp`). The `read_packet` vtable callback is exercised.
    #[test]
    fn generic_search_reads_packets_then_fails_without_generic_index() {
        let data = fixture();
        let mut demux = MpegTsDemuxer::new();
        let mut ctx = AVFormatContext::new("test.ts");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).expect("read_header");
        let mut sc = demux.seek_context(&ctx);
        let default = av_find_default_stream_index(&sc);
        assert!(default >= 0);

        let ret = {
            let mut io_adapter = AvioSeek { io: &mut io };
            let mut fmt = MpegTsSeekFormat {
                demux: &mut demux,
                ctx: &mut ctx,
                raw: false,
            };
            seek_frame_generic(&mut sc, default, 9000, 0, &mut io_adapter, &mut fmt)
        };
        assert_eq!(ret, -1);
        // The fallback loop read packets forward from data_offset.
        assert!(AvioRead::avio_tell(&mut io) > 0);
    }

    /// `read_seek_time` before `read_header`: C would divide by zero in
    /// `mpegts_get_dts` (UB); the port returns "no timestamp" instead of
    /// panicking.
    #[test]
    fn seek_before_header_is_defined() {
        let mut demux = MpegTsDemuxer::new();
        let mut ctx = AVFormatContext::new("empty.ts");
        ctx.new_stream();
        let mut io = MemoryIo::from_slice(&[]);
        assert_eq!(demux.read_seek_time(&mut ctx, &mut io, 0), Err(-1));
    }
}
