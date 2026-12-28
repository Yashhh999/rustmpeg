//! `libavformat/dv.c` — the raw DV demuxer (`ff_dv_demuxer`, FFmpeg
//! release/9.1).
//!
//! The shared DV helpers (the `AVDVProfile` table, `av_dv_frame_profile`,
//! the DIF-pack / audio / video / timecode extractors and the
//! `DVDemuxContext` packet interface `avpriv_dv_init_demux` /
//! `avpriv_dv_get_packet` / `avpriv_dv_produce_packet` / `ff_dv_ts_reset` /
//! `dv_frame_offset` / `dv_probe`) live in
//! [`rustmpeg_format_core::dv`]; this module ports the container state
//! machine that crate deliberately leaves out:
//!
//! - [`RawDvDemuxer`] (`RawDVContext`: a `DVDemuxContext` plus the
//!   `DV_MAX_FRAME_SIZE` frame buffer),
//! - [`RawDvDemuxer::read_timecode`] (`dv_read_timecode`),
//! - [`RawDvDemuxer::read_header`] (`dv_read_header`),
//! - [`RawDvDemuxer::read_packet`] (`dv_read_packet`),
//! - [`RawDvDemuxer::read_seek_stream`] (`dv_read_seek`),
//! - the `ff_dv_demuxer` registration (name `dv`, extensions `dv,dif`).
//!
//! # Port notes / traps
//!
//! * `dv_read_packet` passes `frame_size` (not the short `avio_read`
//!   return) to `avpriv_dv_produce_packet`, so a truncated final frame is
//!   demuxed with the *stale* tail of the reusable frame buffer (zeros on
//!   the first frame). The buffer is never cleared between frames.
//! * `dv_read_header` scans byte-by-byte for the `0x1f07_003f` DIF header
//!   (mask `0xffff_ff7f`), with a special case: a `0x003f_0700`/`0xff3f_0700`
//!   marker followed 80 bytes later by `0xff3f_0701` seeks back 163 bytes
//!   (the seek fails harmlessly when it would go negative) and re-reads the
//!   state.
//! * `dv_read_seek` ignores `flags` entirely; a non-video `stream_index`
//!   rescales the timestamp from that stream's time base to the video one.
//! * `dv_frame_offset` clamps the offset to `((size - 1) / frame_size) *
//!   frame_size` when `avio_size() >= 0` and to 0 when negative;
//!   `si->data_offset` is 0 for raw DV.
//! * `AVFMTCTX_NOHEADER` (0x0001) is OR-ed into `AVFormatContext.flags`
//!   (the local model conflates `ctx_flags` with `flags`, as does
//!   `rustmpeg-format-core`'s `dv` module).
//! * `s->pb->seekable & AVIO_SEEKABLE_NORMAL` has no accessor on the local
//!   `AvioRead` trait; a successful seek to the current position stands in
//!   (crate convention, cf. `bintext`).
//! * Real `avio_read` returns `AVERROR_EOF` when EOF is hit before any byte
//!   is read; the local `AvioRead` returns `Ok(0)` instead, so the two
//!   read sites map `Ok(0)` back to `AVERROR_EOF` (`ffio_read_size` needs
//!   no mapping: both sides end up at `AVERROR_INVALIDDATA`).
//! * `av_log` calls are dropped; `av_assert0` is omitted.
//! * The C `AVPacket *pkt` is aliased (audio points into `audio_buf`, video
//!   into the caller's frame buffer); the local model copies the bytes into
//!   an `AVBuffer`.
//!
//! # Limits
//!
//! * `ff_dv_demuxer`'s `.p.extensions = "dv,dif"` is not modelled: the
//!   local `InputFormat` trait only exposes name/long_name/probe/
//!   read_header/read_packet/read_seek/read_trailer.
//! * `dv_read_header`'s `AVERROR(ENOMEM)` path (`avformat_new_stream`
//!   failure) is not modelled (Rust allocation aborts).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVVIDEO;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::dv::{
    DVDemuxContext, DV_MAX_FRAME_SIZE, DV_PROFILE_BYTES, DV_TIMESCALE_VIDEO,
};
use rustmpeg_util::{
    av_rescale_q, opt::av_dict_set, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket,
};

/// The shared `libavformat/dv.c` + `libavcodec/dv_profile.c` surface (see
/// [`rustmpeg_format_core::dv`]), re-exported so the demuxer and its oracle
/// can use one full path.  (`dv_frame_offset` is deliberately not
/// re-exported from there: the local port below takes `dyn AvioRead`
/// instead of `AVIOContext`.)
pub use rustmpeg_format_core::dv::{
    av_dv_frame_profile, avpriv_dv_get_packet, avpriv_dv_init_demux,
    avpriv_dv_produce_packet, dv_audio_12to16, dv_extract_audio, dv_extract_pack,
    dv_extract_timecode, dv_probe, ff_dv_ts_reset, AVDVProfile, DVPacket,
    DV_TIMESCALE_AUDIO,
};

/// `RawDVContext` (dv.c): the `DVDemuxContext` plus the reusable frame
/// buffer (`av_mallocz`-zeroed at open, never cleared between frames).
pub struct RawDvDemuxer {
    dv_demux: DVDemuxContext,
    buf: Vec<u8>,
}

impl Default for RawDvDemuxer {
    fn default() -> Self {
        Self {
            dv_demux: DVDemuxContext::default(),
            buf: vec![0u8; DV_MAX_FRAME_SIZE],
        }
    }
}

impl RawDvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `dv_init_demux(s, &c->dv_demux)` (dv.c): create the video stream.
    /// Returns 0 (the `AVERROR(ENOMEM)` path is not modelled).
    fn dv_init_demux(&mut self, s: &mut AVFormatContext) -> i32 {
        let st = s.new_stream();
        let idx = st.index;
        st.codecpar.codec_type = rustmpeg_util::AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_DVVIDEO;
        st.start_time = 0;
        avpriv_set_pts_info(st, 64, 1, DV_TIMESCALE_VIDEO as u32);
        self.dv_demux.vst = Some(idx);

        // Audio streams are added later as they are encountered.
        s.flags |= 0x0001; // AVFMTCTX_NOHEADER

        0
    }

    /// `dv_read_timecode(s)` (dv.c): read the 3-DIF-block partial frame
    /// (header + 2 subcode blocks), extract the SMPTE timecode into
    /// `s->metadata["timecode"]` and seek back.
    pub fn read_timecode(&mut self, s: &mut AVFormatContext, io: &mut dyn AvioRead) -> i32 {
        /// `PARTIAL_FRAME_SIZE` (3 * 80).
        const PARTIAL_FRAME_SIZE: usize = 3 * 80;

        let pos = io.avio_tell();
        let mut partial_frame = [0u8; PARTIAL_FRAME_SIZE];
        // Real avio_read returns AVERROR_EOF when EOF is hit before any
        // byte is read; the local AvioRead returns Ok(0) instead.
        let mut ret = match io.avio_read(&mut partial_frame) {
            Ok(0) => AVERROR_EOF,
            Ok(n) => n as i32,
            Err(e) => e,
        };
        if ret < 0 {
            // goto finish
        } else if ret < PARTIAL_FRAME_SIZE as i32 {
            ret = -1;
        } else {
            let mut tc = String::new();
            ret = dv_extract_timecode(&self.dv_demux, &partial_frame, &mut tc);
            if ret != 0 {
                av_dict_set(&mut s.metadata, Some("timecode"), Some(&tc), 0);
            }
            // else: av_log(s, AV_LOG_ERROR, "Detected timecode is invalid\n")
        }

        let _ = io.avio_seek(pos, 0); // SEEK_SET
        ret
    }

    /// `dv_read_header(s)` (dv.c).
    pub fn read_header(&mut self, s: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut state: u32;
        let mut marker_pos: i64 = 0;

        let ret = self.dv_init_demux(s);
        if ret < 0 {
            return Err(ret);
        }

        state = avio_rb32(io);
        while state & 0xffff_ff7f != 0x1f07_003f {
            if io.avio_eof() {
                // av_log(s, AV_LOG_ERROR, "Cannot find DV header.\n")
                return Err(AVERROR_INVALIDDATA);
            }
            if state == 0x003f_0700 || state == 0xff3f_0700 {
                marker_pos = io.avio_tell();
            }
            if state == 0xff3f_0701 && io.avio_tell() - marker_pos == 80 {
                let _ = io.avio_seek(-163, 1); // SEEK_CUR (fails when negative)
                state = avio_rb32(io);
                break;
            }
            state = (state << 8) | avio_r8(io);
        }
        self.buf[..4].copy_from_slice(&state.to_be_bytes()); // AV_WB32

        let ret = ffio_read_size(io, &mut self.buf[4..DV_PROFILE_BYTES]);
        if ret < 0 {
            return Err(ret);
        }
        // if ((ret64 = avio_seek(s->pb, -DV_PROFILE_BYTES, SEEK_CUR)) < 0)
        //     return (int)ret64;
        io.avio_seek(-(DV_PROFILE_BYTES as i64), 1)?; // SEEK_CUR

        self.dv_demux.sys = av_dv_frame_profile(
            self.dv_demux.sys.as_ref(),
            &self.buf[..DV_PROFILE_BYTES],
            DV_PROFILE_BYTES as u32,
        )
        .cloned();
        let (frame_size, time_base) = match self.dv_demux.sys.as_ref() {
            Some(sys) => (sys.frame_size, sys.time_base),
            None => {
                // av_log(s, AV_LOG_ERROR, "Can't determine profile of DV input stream.\n")
                return Err(AVERROR_INVALIDDATA);
            }
        };

        s.bit_rate = av_rescale_q(i64::from(frame_size), AVRational::new(8, 1), time_base);

        if is_seekable(io) {
            let _ = self.read_timecode(s, io);
        }

        Ok(())
    }

    /// `dv_read_packet(s, pkt)` (dv.c).
    pub fn read_packet(
        &mut self,
        s: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = AVPacket::new(&[]);
        let size = avpriv_dv_get_packet(&mut self.dv_demux, &mut pkt);

        if size < 0 {
            let pos = io.avio_tell();
            let frame_size = match &self.dv_demux.sys {
                Some(sys) => sys.frame_size,
                None => return Err(AVERROR_INVALIDDATA),
            };
            // Real avio_read returns AVERROR_EOF when EOF is hit before any
            // byte is read (the `ret == 0` branch below is then unreachable
            // for frame_size > 0); the local AvioRead returns Ok(0) instead.
            let ret = match io.avio_read(&mut self.buf[..frame_size as usize]) {
                Ok(0) => AVERROR_EOF,
                Ok(n) => n as i32,
                Err(e) => e,
            };
            if ret < 0 {
                return Err(ret);
            } else if ret == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            // NB: upstream passes `size` (= frame_size), not the short-read
            // return `ret`, so a truncated frame is demuxed with the stale
            // tail of the reusable buffer.
            let size = avpriv_dv_produce_packet(
                &mut self.dv_demux,
                s,
                Some(&mut pkt),
                &self.buf[..frame_size as usize],
                frame_size,
                pos,
            );
            if size < 0 {
                return Err(size);
            }
            Ok(pkt)
        } else {
            Ok(pkt)
        }
    }

    /// `dv_read_seek(s, stream_index, timestamp, flags)` (dv.c). `flags` is
    /// ignored upstream.
    pub fn read_seek_stream(
        &mut self,
        s: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        timestamp: i64,
        _flags: i32,
    ) -> Result<(), i32> {
        let mut timestamp = timestamp;
        let Some(vst) = self.dv_demux.vst else {
            return Err(-1);
        };

        // seek using the video stream
        if stream_index != vst {
            let st_tb = s.streams[stream_index as usize].time_base;
            let vst_tb = s.streams[vst as usize].time_base;
            timestamp = av_rescale_q(timestamp, st_tb, vst_tb);
        }

        let offset = dv_frame_offset(s, &self.dv_demux, &mut timestamp, io);

        if io.avio_seek(offset, 0).is_err() {
            return Err(-1);
        }

        ff_dv_ts_reset(&mut self.dv_demux, s, timestamp);
        Ok(())
    }
}

impl InputFormat for RawDvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        dv_probe(data)
    }

    fn name(&self) -> &'static str {
        "dv"
    }

    fn long_name(&self) -> &'static str {
        "DV (Digital Video)"
    }

    fn read_header(&mut self, s: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_header(s, io)
    }

    fn read_packet(&mut self, s: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        self.read_packet(s, io)
    }

    /// `dv_read_seek` over the video stream (the local trait has no
    /// `stream_index`); `by_bytes` models `AVSEEK_FLAG_BYTE` (ignored
    /// upstream).
    fn read_seek(
        &mut self,
        s: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        let vst = self.dv_demux.vst.ok_or(-1)?;
        self.read_seek_stream(s, io, vst, ts, flags)
    }
}

/// `dv_frame_offset(s, c, &timestamp)` (dv.c). `si->data_offset` is 0 for
/// raw DV; the local `AvioRead` trait has no `AVIOContext` wrapper, so this
/// is a local port of the format-core helper over `dyn AvioRead`.
///
/// # Panics
///
/// Panics if `c.sys` or `c.vst` is `None` (the C dereferences the NULL
/// `c->sys` / `c->vst`; callers only reach this after `dv_read_header`
/// succeeded).
pub fn dv_frame_offset(
    s: &AVFormatContext,
    c: &DVDemuxContext,
    timestamp: &mut i64,
    io: &mut dyn AvioRead,
) -> i64 {
    // FIXME: sys may be wrong if last dv_read_packet() failed (buffer is junk)
    let sys = c.sys.as_ref().expect("sys");
    let frame_size = sys.frame_size;
    let vst_tb = s.streams[c.vst.expect("vst") as usize].time_base;
    let frame_count = av_rescale_q(*timestamp, vst_tb, sys.time_base);
    let mut offset;
    let size = io.avio_size(); // - si->data_offset (0 for raw DV)
    let max_offset = ((size - 1) / i64::from(frame_size)) * i64::from(frame_size);

    offset = i64::from(frame_size) * frame_count;

    if size >= 0 && offset > max_offset {
        offset = max_offset;
    } else if offset < 0 {
        offset = 0;
    }

    *timestamp = av_rescale_q(offset / i64::from(frame_size), sys.time_base, vst_tb);

    offset
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 24) | (avio_r8(io) << 16) | (avio_r8(io) << 8) | avio_r8(io)
}

/// `ffio_read_size`: read exactly `buf.len()` bytes or return the error
/// (a short read maps to `AVERROR_INVALIDDATA`, as upstream).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let ret = match io.avio_read(buf) {
        Ok(n) => n as i32,
        Err(e) => e,
    };
    if ret == buf.len() as i32 {
        return ret;
    }
    if ret < 0 && ret != AVERROR_EOF {
        return ret;
    }
    AVERROR_INVALIDDATA
}

/// `pb->seekable & AVIO_SEEKABLE_NORMAL` for an AVIO that has no seekable
/// flag: a successful seek to the current position stands in (crate
/// convention, cf. `bintext`).
fn is_seekable(io: &mut dyn AvioRead) -> bool {
    let pos = io.avio_tell();
    io.avio_seek(pos, 0).is_ok()
}
