//! `AVInputFormat.read_seek2` / `avformat_seek_file` integration for the
//! subtitle demuxers (`libavformat/seek.c`, release/9.1).
//!
//! Every text subtitle demuxer in this crate wires a `read_seek2` callback
//! upstream (`ff_subtitles_read_seek`, `webvtt_read_seek`,
//! `microdvd_read_seek`, `mcc_read_seek`, `aqt_read_seek` or `sbg_read_seek2`);
//! `bin`/`xbin`/`adf`/`idf` and `dvbsub` do not. The local
//! [`InputFormat::read_seek`](rustmpeg_format_core::context::InputFormat::read_seek)
//! only carries `(ts, by_bytes)`, so this module exposes the complete C
//! callback as `read_seek2()` on each demuxer and wires the demuxers into the
//! literal `libavformat/seek.c` port of `rustmpeg-format-core`
//! ([`rustmpeg_format_core::seek`]):
//!
//! * [`SubtitleSeekFormat`] is the `AVInputFormat` vtable. `caps().read_seek2`
//!   is true for every format here; `caps().read_seek` is true only for
//!   `sbg`, whose `FFInputFormat` wires both callbacks.
//! * [`read_seek_file`] drives `avformat_seek_file()`, including the
//!   `min_ts > ts || max_ts < ts` rejection, the `stream_index == -1 &&
//!   nb_streams == 1` time-base rescale (`ff_rescale_interval` from
//!   `AV_TIME_BASE_Q` to the stream time base) and the `AVSEEK_FLAG_BACKWARD`
//!   masking.
//! * [`read_seek_time`] is the exact
//!   `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` call made by
//!   `ffprobe -read_intervals` (`ts` in `AV_TIME_BASE` microseconds).
//! * [`read_seek_frame`] drives `av_seek_frame()`, including its
//!   `AVSEEK_FLAG_BACKWARD` -> `min_ts`/`max_ts` mapping for formats that
//!   only wire `read_seek2`.
//!
//! The `SubQueue` seek itself is the shared [`crate::srt::subtitles::queue_seek`]
//! (literal port of `ff_subtitles_queue_seek`), including
//! `AVSEEK_FLAG_BYTE -> AVERROR(ENOSYS)`, `AVSEEK_FLAG_FRAME` indexing,
//! `min_ts`/`max_ts` window clamping, overlapping-subtitle look-back and the
//! `stream_index == -1` same-timestamp rewind.

use rustmpeg_format_core::avio::{AVSEEK_FLAG_BYTE, AvioRead};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::seek::{
    SeekCaps, SeekContext, SeekFormat, SeekIo, SeekStream, av_seek_frame, avformat_seek_file,
};
use rustmpeg_util::AVPacket;

use crate::aqtitle::AqTitleDemuxer;
use crate::ass::AssDemuxer;
use crate::jacosub::JacoSubDemuxer;
use crate::mcc::MccDemuxer;
use crate::microdvd::MicroDvdDemuxer;
use crate::mpl2::Mpl2Demuxer;
use crate::mpsub::MpSubDemuxer;
use crate::pjs::PjsDemuxer;
use crate::realtext::RealTextDemuxer;
use crate::sami::SamiDemuxer;
use crate::sbg::SbgDemuxer;
use crate::scc::SccDemuxer;
use crate::srt::SrtDemuxer;
use crate::stl::StlDemuxer;
use crate::subviewer::SubViewerDemuxer;
use crate::subviewer1::SubViewer1Demuxer;
use crate::vplayer::VPlayerDemuxer;
use crate::webvtt::WebVttDemuxer;

/// `SEEK_CUR` (the `libc` value used by `aviobuf.rs`).
const SEEK_CUR: i32 = 1;

/// [`SeekIo`] over an [`AvioRead`] (C reaches the demuxer's IO as `s->pb`).
pub struct AvioSeek<'a> {
    /// The wrapped `AVIOContext` subset.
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

/// [`AvioRead`] over a [`SeekIo`], tracking the current position.
pub struct SeekIoAvio<'a> {
    io: &'a mut dyn SeekIo,
    pos: i64,
    size: i64,
}

impl<'a> SeekIoAvio<'a> {
    /// Wrap `io`, querying the current position with `SEEK_CUR`.
    pub fn new(io: &'a mut dyn SeekIo) -> Self {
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

/// The `read_seek2` callback of a subtitle demuxer, plus the vtable facts
/// `seek.c` needs.
pub trait SubtitleSeek2:
    rustmpeg_format_core::context::InputFormat
{
    /// The literal C `read_seek2(AVFormatContext *s, int stream_index,
    /// int64_t min_ts, int64_t ts, int64_t max_ts, int flags)` callback.
    fn seek2(
        &mut self,
        ctx: &mut AVFormatContext,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32>;

    /// Whether the `FFInputFormat` also wires the legacy `read_seek`
    /// callback. Only `ff_sbg_demuxer` does among the subtitle formats.
    fn has_read_seek(&self) -> bool {
        false
    }
}

macro_rules! impl_subtitle_seek2 {
    ($t:ty) => {
        impl SubtitleSeek2 for $t {
            fn seek2(
                &mut self,
                ctx: &mut AVFormatContext,
                stream_index: i32,
                min_ts: i64,
                ts: i64,
                max_ts: i64,
                flags: i32,
            ) -> Result<(), i32> {
                <$t>::read_seek2(self, ctx, stream_index, min_ts, ts, max_ts, flags)
            }
        }
    };
}

impl_subtitle_seek2!(SrtDemuxer);
impl_subtitle_seek2!(WebVttDemuxer);
impl_subtitle_seek2!(AssDemuxer);
impl_subtitle_seek2!(MicroDvdDemuxer);
impl_subtitle_seek2!(JacoSubDemuxer);
impl_subtitle_seek2!(SamiDemuxer);
impl_subtitle_seek2!(SccDemuxer);
impl_subtitle_seek2!(Mpl2Demuxer);
impl_subtitle_seek2!(PjsDemuxer);
impl_subtitle_seek2!(RealTextDemuxer);
impl_subtitle_seek2!(StlDemuxer);
impl_subtitle_seek2!(AqTitleDemuxer);
impl_subtitle_seek2!(SubViewerDemuxer);
impl_subtitle_seek2!(SubViewer1Demuxer);
impl_subtitle_seek2!(VPlayerDemuxer);
impl_subtitle_seek2!(MpSubDemuxer);
impl_subtitle_seek2!(MccDemuxer);

impl SubtitleSeek2 for SbgDemuxer {
    fn seek2(
        &mut self,
        ctx: &mut AVFormatContext,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        self.read_seek2(ctx, stream_index, min_ts, ts, max_ts, flags)
    }

    fn has_read_seek(&self) -> bool {
        // ff_sbg_demuxer has both .read_seek and .read_seek2.
        true
    }
}

/// The subtitle demuxer vtable (`AVInputFormat` callbacks) for `seek.c`.
pub struct SubtitleSeekFormat<'a, D: SubtitleSeek2> {
    /// The demuxer whose callbacks are invoked.
    pub demux: &'a mut D,
    /// The format context passed to the callbacks.
    pub ctx: &'a mut AVFormatContext,
}

impl<D: SubtitleSeek2> SeekFormat for SubtitleSeekFormat<'_, D> {
    fn caps(&self) -> SeekCaps {
        SeekCaps {
            read_seek: self.demux.has_read_seek(),
            read_seek2: true,
            read_timestamp: false,
            read_packet: true,
        }
    }

    // iformat_flags(): all of these formats have .p.flags == 0
    // (AVFMT_NO_BYTE_SEEK / AVFMT_NOGENSEARCH / AVFMT_NOBINSEARCH unset).

    fn read_seek(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        _stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        let mut avio = SeekIoAvio::new(io);
        match <D as rustmpeg_format_core::context::InputFormat>::read_seek(
            self.demux,
            self.ctx,
            &mut avio,
            timestamp,
            flags & AVSEEK_FLAG_BYTE != 0,
        ) {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn read_seek2(
        &mut self,
        _s: &mut SeekContext,
        _io: &mut dyn SeekIo,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> i32 {
        match self
            .demux
            .seek2(self.ctx, stream_index, min_ts, ts, max_ts, flags)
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
        match <D as rustmpeg_format_core::context::InputFormat>::read_packet(
            self.demux,
            self.ctx,
            &mut avio,
        ) {
            Ok(p) => {
                let n = i32::try_from(p.size()).unwrap_or(i32::MAX);
                *pkt = p;
                n
            }
            Err(e) => e,
        }
    }
}

/// Build the `SeekContext` from an already-opened `AVFormatContext`.
#[must_use]
pub fn seek_context(ctx: &AVFormatContext) -> SeekContext {
    let mut sc = SeekContext::new();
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
        ss.probe_packets = sc.max_probe_packets;
        sc.streams.push(ss);
    }
    sc
}

/// `av_seek_frame()` over a subtitle demuxer.
///
/// # Errors
/// Negative `AVERROR` code returned by `av_seek_frame`.
pub fn read_seek_frame<D: SubtitleSeek2>(
    demux: &mut D,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    stream_index: i32,
    timestamp: i64,
    flags: i32,
) -> Result<(), i32> {
    let mut sc = seek_context(ctx);
    let ret = {
        let mut io_adapter = AvioSeek { io };
        let mut fmt = SubtitleSeekFormat { demux, ctx };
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

/// `avformat_seek_file()` over a subtitle demuxer.
///
/// # Errors
/// Negative `AVERROR` code (or `-1` for an invalid interval) returned by
/// `avformat_seek_file`.
pub fn read_seek_file<D: SubtitleSeek2>(
    demux: &mut D,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    stream_index: i32,
    min_ts: i64,
    ts: i64,
    max_ts: i64,
    flags: i32,
) -> Result<(), i32> {
    let mut sc = seek_context(ctx);
    let ret = {
        let mut io_adapter = AvioSeek { io };
        let mut fmt = SubtitleSeekFormat { demux, ctx };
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

/// The exact seek `ffprobe -read_intervals` performs:
/// `avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0)` with `ts` in
/// `AV_TIME_BASE` microseconds.
///
/// # Errors
/// See [`read_seek_file`].
pub fn read_seek_time<D: SubtitleSeek2>(
    demux: &mut D,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    ts_us: i64,
) -> Result<(), i32> {
    read_seek_file(demux, ctx, io, -1, -i64::MAX, ts_us, i64::MAX, 0)
}
