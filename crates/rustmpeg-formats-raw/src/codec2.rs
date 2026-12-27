//! codec2 muxer and demuxers - port of `libavformat/codec2.c`
//! (`ff_codec2_demuxer` / `ff_codec2_muxer` / `ff_codec2raw_demuxer`),
//! FFmpeg release/9.1, plus the `libavcodec/codec2utils.h` helpers
//! (`codec2_make_extradata` / `codec2_mode_from_extradata`).
//!
//! # Container layout
//!
//! A `.c2` file is a 7-byte header followed by raw codec2 frames:
//!
//! ```text
//! u8[3] magic        C0 DE C2                       (CODEC2_MAGIC = 0xC0DEC2)
//! u8   major       0                                (EXPECTED_CODEC2_MAJOR_VERSION)
//! u8   minor       8                                (EXPECTED_CODEC2_MINOR_VERSION)
//! u8   mode        0..=8                            (CODEC2_MODE_MAX)
//! u8   flags       0
//! u8[n] frames     n * block_align(mode) payload bytes
//! ```
//!
//! The 4 extradata bytes (`00 08 mode 00`) are the codec2 bitstream header
//! (`codec2_make_extradata`). The demuxer reads them back with
//! `codec2_mode_from_extradata` (byte 2 = mode). `codec2raw` is the same
//! frame stream *without* the 7-byte header; its mode is a mandatory option.
//!
//! # Mode table (codec2_samples_per_frame / (codec2_bits_per_frame()+7)/8)
//!
//! | mode | name  | frame_size | block_align | bit_rate |
//! |------|-------|-----------:|------------:|---------:|
//! | 0    | 3200  | 160        | 8           | 3200     |
//! | 1    | 2400  | 160        | 6           | 2400     |
//! | 2    | 1600  | 320        | 8           | 1600     |
//! | 3    | 1400  | 320        | 7           | 1400     |
//! | 4    | 1300  | 320        | 7           | 1400     |
//! | 5    | 1200  | 320        | 6           | 1200     |
//! | 6    | 700   | 320        | 4           | 800      |
//! | 7    | 700B  | 320        | 4           | 800      |
//! | 8    | 700C  | 320        | 4           | 800      |
//!
//! `bit_rate = 8 * 8000 * block_align / frame_size` (frames rounded up to the
//! nearest octet, so the 700 bit/s modes report 800 bit/s). Mode 4 (nominal
//! 1300 bit/s, 52 bits/frame -> 7 bytes) shares mode 3's block and likewise
//! reports 1400 bit/s. The stream is mono 8000 Hz `S16`, time base 1/8000,
//! `pts_wrap_bits = 64`.
//!
//! # Packetization
//!
//! `codec2_read_packet` reads `frames_per_packet * block_align` bytes (option
//! `frames_per_packet`, default 1) with `av_get_packet`, then sets
//! `pkt->duration = (ret / block_align) * frame_size`. A short final read
//! keeps the bytes and sets `AV_PKT_FLAG_CORRUPT`. `pts`/`dts` are left to
//! `compute_pkt_fields()`; `ff_pcm_read_seek` provides seeking.
//!
//! # Traps (verified against ffprobe 9.1, Gyan full build)
//!
//! * **Probe vs. read_header asymmetry.** `codec2_probe` checks magic, major
//!   version *and* `minor >= 8`, but `codec2_read_header` only checks the
//!   *major* version. A `00 07` minor file scores 0 from the probe (it is
//!   still opened via the `.c2` extension fallback) yet demuxes fine.
//! * **Probe ignores the mode byte.** A mode-9 header still probes 51; the
//!   failure happens in `codec2_read_header_common` (frame_size/block_align/
//!   bit_rate all 0 -> `AVERROR_INVALIDDATA`).
//! * **Trailing partial frame duration.** The demuxer sets
//!   `duration = (ret / block_align) * frame_size`, which is **0** for a
//!   trailing packet shorter than one `block_align` (`ret / block_align ==
//!   0`). `compute_pkt_fields()` later estimates `frame_size` for it, so
//!   `ffprobe -show_packets` prints `duration=320` while the demuxer-set
//!   value is 0. The port reproduces the demuxer's raw 0.
//! * **`data_offset`.** `codec2_read_header` sets
//!   `ffformatcontext(s)->data_offset = CODEC2_HEADER_SIZE` (7). The core
//!   only fills `data_offset` when it is still 0
//!   (`if (s->pb && !si->data_offset) si->data_offset = avio_tell(s->pb);`),
//!   so the explicit 7 wins. `codec2raw` reads no header, leaving it 0.
//! * **`ff_raw_write_packet`** is `avio_write(...); return 0;` (C
//!   `avio_write` is void). The local `AvioWrite` returns the byte count, so
//!   the port checks for a short write and returns `AVERROR(EIO)`.
//! * **AVOption ranges.** Upstream `mode` is `[-1, 8]` (9 is rejected by the
//!   option layer with `ERANGE`) and `frames_per_packet` is `[1, INT_MAX]`.
//!   Without the option layer the port validates in `read_header`/
//!   `read_packet`: `mode < 0` -> `EINVAL`, `mode > 8` -> `INVALIDDATA`
//!   (via the zeroed mode table), `frames_per_packet <= 0` -> `EINVAL`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_SAMPLE_FMT_S16, AVPacket, AVRational, av_reduce,
};

use crate::pcm::{PcmState, av_get_packet, pcm_read_seek};

/// `CODEC2_HEADER_SIZE`: 3-byte magic + 4-byte extradata.
pub const CODEC2_HEADER_SIZE: i64 = 7;
/// `CODEC2_MAGIC` (0xC0DEC2), the big-endian 24-bit file signature.
pub const CODEC2_MAGIC: u32 = 0xC0DEC2;
/// `EXPECTED_CODEC2_MAJOR_VERSION` (the lowest version ever run across is 0.8).
pub const EXPECTED_CODEC2_MAJOR_VERSION: u8 = 0;
/// `EXPECTED_CODEC2_MINOR_VERSION`.
pub const EXPECTED_CODEC2_MINOR_VERSION: u8 = 8;
/// `CODEC2_MODE_MAX` (CODEC2_MODE_700C).
pub const CODEC2_MODE_MAX: i32 = 8;
/// `CODEC2_EXTRADATA_SIZE` (major, minor, mode, flags).
pub const CODEC2_EXTRADATA_SIZE: usize = 4;

/// `AV_CHANNEL_LAYOUT_MONO` mask.
const CH_LAYOUT_MONO: u64 = 0x4;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `avio_r8`: returns 0 at EOF/error (the probe/header readers pad with 0).
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb24`.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let mid = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 16) | (mid << 8) | lo
}

/// `ffio_read_size`: fill the buffer completely or fail with INVALIDDATA
/// (aviobuf.c). EOF and short reads both become `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `write_all` for the write side: a short write is `AVERROR(EIO)`.
fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO)
    }
}

/// `avio_wb24`: big-endian 24-bit write.
fn wb24(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &[(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// `codec2_probe` (libavformat/codec2.c).
///
/// The probe buffer is zero-padded past `buf_size` (`AVPROBE_PADDING_SIZE`),
/// modelled by `unwrap_or(0)` on the out-of-range reads.
#[must_use]
pub fn codec2_probe(data: &[u8]) -> i32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    // must start with C0 DE C2
    if ((b(0) << 16) | (b(1) << 8) | b(2)) != CODEC2_MAGIC {
        return 0;
    }
    // no .c2 files prior to 0.8; be strict about the major version
    if b(3) != u32::from(EXPECTED_CODEC2_MAJOR_VERSION)
        || b(4) < u32::from(EXPECTED_CODEC2_MINOR_VERSION)
    {
        return 0;
    }
    // 32 bits of identification -> low score
    AVPROBE_SCORE_EXTENSION + 1
}

/// `codec2_mode_frame_size`: mimics `codec2_samples_per_frame()`.
#[must_use]
pub fn codec2_mode_frame_size(mode: i32) -> i32 {
    let frame_size_table: [i32; CODEC2_MODE_MAX as usize + 1] = [
        160, // 3200
        160, // 2400
        320, // 1600
        320, // 1400
        320, // 1300
        320, // 1200
        320, // 700
        320, // 700B
        320, // 700C
    ];
    if mode < 0 || mode > CODEC2_MODE_MAX {
        // av_log(s, AV_LOG_ERROR, "unknown codec2 mode %i, can't find frame_size\n", mode);
        return 0;
    }
    frame_size_table[mode as usize]
}

/// `codec2_mode_block_align`: mimics `(codec2_bits_per_frame() + 7) / 8`.
#[must_use]
pub fn codec2_mode_block_align(mode: i32) -> i32 {
    let block_align_table: [i32; CODEC2_MODE_MAX as usize + 1] = [
        8, // 3200
        6, // 2400
        8, // 1600
        7, // 1400
        7, // 1300
        6, // 1200
        4, // 700
        4, // 700B
        4, // 700C
    ];
    if mode < 0 || mode > CODEC2_MODE_MAX {
        // av_log(s, AV_LOG_ERROR, "unknown codec2 mode %i, can't find block_align\n", mode);
        return 0;
    }
    block_align_table[mode as usize]
}

/// `codec2_mode_bit_rate`: bitrate with frames rounded up to the nearest
/// octet (700 bit/s -> 800 bit/s).
#[must_use]
pub fn codec2_mode_bit_rate(mode: i32) -> i32 {
    let frame_size = codec2_mode_frame_size(mode);
    let block_align = codec2_mode_block_align(mode);
    if frame_size <= 0 || block_align <= 0 {
        return 0;
    }
    8 * 8000 * block_align / frame_size
}

/// `codec2_make_extradata` (libavcodec/codec2utils.h): version 0.8 header
/// `00 08 mode 00`.
#[must_use]
pub fn codec2_make_extradata(mode: i32) -> [u8; CODEC2_EXTRADATA_SIZE] {
    let mut ptr = [0u8; CODEC2_EXTRADATA_SIZE];
    ptr[0] = 0; // major
    ptr[1] = 8; // minor
    ptr[2] = mode as u8; // mode (int -> uint8_t truncation, like C)
    ptr[3] = 0; // flags
    ptr
}

/// `codec2_mode_from_extradata` (libavcodec/codec2utils.h): byte 2 is the
/// mode. Callers pass `CODEC2_EXTRADATA_SIZE` (>= 3) bytes, as the C reads
/// `ptr[2]` unconditionally.
#[must_use]
pub fn codec2_mode_from_extradata(ptr: &[u8]) -> u8 {
    ptr[2]
}

/// `codec2_read_header_common` (libavformat/codec2.c), literal port.
///
/// Fills the stream codec parameters from the extradata mode byte and sets
/// the 1/8000 time base. Returns `AVERROR_INVALIDDATA` when the mode is out
/// of range (bit_rate/frame_size/block_align all collapse to 0).
pub fn codec2_read_header_common(st: &mut AVStream) -> Result<(), i32> {
    let mode = i32::from(codec2_mode_from_extradata(&st.codecpar.extradata));

    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_CODEC2;
    st.codecpar.sample_rate = 8000;
    st.codecpar.format = AV_SAMPLE_FMT_S16;
    st.codecpar.ch_layout = ChannelLayout {
        mask: CH_LAYOUT_MONO,
        nb_channels: 1,
    };
    st.codecpar.bit_rate = i64::from(codec2_mode_bit_rate(mode));
    st.codecpar.frame_size = codec2_mode_frame_size(mode);
    st.codecpar.block_align = codec2_mode_block_align(mode);

    if st.codecpar.bit_rate <= 0 || st.codecpar.frame_size <= 0 || st.codecpar.block_align <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    // avpriv_set_pts_info(st, 64, 1, st->codecpar->sample_rate);
    let (n, d, _exact) = av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = 64;
    }

    Ok(())
}

/// `codec2_read_packet` (libavformat/codec2.c), literal port.
///
/// `frames_per_packet` is the demuxer private option (default 1). Only the
/// duration is set here; `compute_pkt_fields()` and `ff_pcm_read_seek()` take
/// care of everything else.
pub fn codec2_read_packet(
    frames_per_packet: i32,
    ctx: &AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<AVPacket, i32> {
    let Some(st) = ctx.streams.first() else {
        return Err(-22); // AVERROR(EINVAL)
    };
    let block_align = st.codecpar.block_align;
    let frame_size = st.codecpar.frame_size;

    if block_align <= 0 || frame_size <= 0 || frames_per_packet <= 0 {
        return Err(-22); // AVERROR(EINVAL)
    }

    // try to read desired number of frames, compute n from the actual bytes read
    if frames_per_packet > i32::MAX / block_align {
        return Err(-22); // AVERROR(EINVAL)
    }
    let size = frames_per_packet * block_align;
    let mut pkt = av_get_packet(io, size)?;

    // only set duration - compute_pkt_fields() and ff_pcm_read_seek() take care
    // of everything else (tested by spamming the seek functionality in ffplay)
    let ret = pkt.size() as i32;
    let n = ret / block_align;
    pkt.duration = i64::from(n) * i64::from(frame_size);

    // Local harness convention (as in pcm_read_packet): the packet carries the
    // stream index and time base; upstream leaves these to the demux core.
    pkt.stream_index = 0;
    pkt.time_base = st.time_base;
    Ok(pkt)
}

/// `codec2_write_header` (libavformat/codec2.c), literal port.
///
/// `.c2` files require exactly `CODEC2_EXTRADATA_SIZE` bytes of extradata.
pub fn codec2_write_header(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioWrite,
) -> Result<(), i32> {
    let Some(st) = ctx.streams.first() else {
        // upstream dereferences streams[0]
        return Err(-22); // AVERROR(EINVAL)
    };
    if st.codecpar.extradata.len() != CODEC2_EXTRADATA_SIZE {
        // av_log(s, AV_LOG_ERROR, ".c2 files require exactly %i bytes of extradata (got %i)\n", ...);
        return Err(-22); // AVERROR(EINVAL)
    }

    wb24(io, CODEC2_MAGIC)?;
    write_all(io, &st.codecpar.extradata)?;
    Ok(())
}

/// codec2 demuxer (`ff_codec2_demuxer`).
///
/// Private state mirrors `Codec2Context`: `frames_per_packet` (option, default
/// 1) plus the `ff_pcm_read_seek` cursor (`data_offset` is the constant
/// `CODEC2_HEADER_SIZE`).
#[derive(Debug)]
pub struct Codec2Demuxer {
    frames_per_packet: i32,
    state: PcmState,
}

impl Default for Codec2Demuxer {
    fn default() -> Self {
        Self {
            frames_per_packet: 1,
            state: PcmState::default(),
        }
    }
}

impl Codec2Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `frames_per_packet` option value (default 1).
    #[must_use]
    pub fn frames_per_packet(&self) -> i32 {
        self.frames_per_packet
    }

    /// Set the `frames_per_packet` option (upstream range `[1, INT_MAX]`;
    /// values `<= 0` make `read_packet` return `EINVAL`).
    pub fn set_frames_per_packet(&mut self, n: i32) {
        self.frames_per_packet = n;
    }

    /// `data_offset` recorded for `ff_pcm_read_seek` (always 7 on success).
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.state.data_offset
    }
}

impl InputFormat for Codec2Demuxer {
    /// `codec2_probe`: magic + major version + `minor >= 8` -> 51.
    fn probe(&self, data: &[u8]) -> i32 {
        codec2_probe(data)
    }

    fn name(&self) -> &'static str {
        "codec2"
    }

    fn long_name(&self) -> &'static str {
        "codec2 .c2 demuxer"
    }

    /// `codec2_read_header`, literal port.
    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // avformat_new_stream(s, NULL)
        let st = ctx.new_stream();

        // avio_rb24(s->pb) != CODEC2_MAGIC -> "not a .c2 file"
        if avio_rb24(io) != CODEC2_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }

        // ff_alloc_extradata(st->codecpar, CODEC2_EXTRADATA_SIZE)
        st.codecpar.extradata = vec![0u8; CODEC2_EXTRADATA_SIZE];
        // ffio_read_size(s->pb, extradata, CODEC2_EXTRADATA_SIZE)
        ffio_read_size(io, &mut st.codecpar.extradata)?;

        // version = AV_RB16(extradata); only the major byte is checked here
        // (the minor byte is a probe-only concern).
        let version = (u32::from(st.codecpar.extradata[0]) << 8) | u32::from(st.codecpar.extradata[1]);
        if (version >> 8) != u32::from(EXPECTED_CODEC2_MAJOR_VERSION) {
            // avpriv_report_missing_feature(s, "Major version %i", version >> 8);
            return Err(AVERROR_PATCHWELCOME);
        }

        // ffformatcontext(s)->data_offset = CODEC2_HEADER_SIZE;
        self.state.data_offset = CODEC2_HEADER_SIZE;
        self.state.pts = 0;

        // st's mutable borrow of ctx ends here, so format_name can be assigned.
        let ret = codec2_read_header_common(st);
        ctx.format_name = "codec2".to_string();
        ctx.format_long_name = "codec2 .c2 demuxer".to_string();
        ret
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        codec2_read_packet(self.frames_per_packet, ctx, io)
    }

    /// `read_seek = ff_pcm_read_seek`.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// codec2raw demuxer (`ff_codec2raw_demuxer`).
///
/// No probe upstream (the format is selected explicitly). `mode` is a
/// mandatory option (default -1 = unset). No header bytes are read, so
/// `data_offset` stays 0.
#[derive(Debug)]
pub struct Codec2RawDemuxer {
    mode: i32,
    frames_per_packet: i32,
    state: PcmState,
}

impl Default for Codec2RawDemuxer {
    fn default() -> Self {
        Self {
            mode: -1,
            frames_per_packet: 1,
            state: PcmState::default(),
        }
    }
}

impl Codec2RawDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mode` option value (default -1 = unset).
    #[must_use]
    pub fn mode(&self) -> i32 {
        self.mode
    }

    /// Set the mandatory `mode` option (upstream range `[-1, 8]`).
    pub fn set_mode(&mut self, mode: i32) {
        self.mode = mode;
    }

    /// `frames_per_packet` option value (default 1).
    #[must_use]
    pub fn frames_per_packet(&self) -> i32 {
        self.frames_per_packet
    }

    /// Set the `frames_per_packet` option (upstream range `[1, INT_MAX]`).
    pub fn set_frames_per_packet(&mut self, n: i32) {
        self.frames_per_packet = n;
    }
}

impl InputFormat for Codec2RawDemuxer {
    /// No `read_probe` upstream: always 0 (selected by name/extension).
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "codec2raw"
    }

    fn long_name(&self) -> &'static str {
        "raw codec2 demuxer"
    }

    /// `codec2raw_read_header`, literal port.
    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if self.mode < 0 {
            // FIXME: using a default value of -1 for mandatory options is an
            // incredibly ugly hack
            // av_log(s, AV_LOG_ERROR, "-mode must be set in order to make sense of raw codec2 files\n");
            return Err(-22); // AVERROR(EINVAL)
        }

        let st = ctx.new_stream();
        // ff_alloc_extradata(st->codecpar, CODEC2_EXTRADATA_SIZE)
        st.codecpar.extradata = codec2_make_extradata(self.mode).to_vec();

        // st's mutable borrow of ctx ends here, so format_name can be assigned.
        let ret = codec2_read_header_common(st);
        ctx.format_name = "codec2raw".to_string();
        ctx.format_long_name = "raw codec2 demuxer".to_string();
        ret
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        codec2_read_packet(self.frames_per_packet, ctx, io)
    }

    /// `read_seek = ff_pcm_read_seek`.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// codec2 muxer (`ff_codec2_muxer`).
///
/// Writes the 7-byte header (magic + extradata) then raw packets
/// (`ff_raw_write_packet`). No `write_trailer` upstream.
#[derive(Debug, Default)]
pub struct Codec2Muxer;

impl Codec2Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for Codec2Muxer {
    fn name(&self) -> &'static str {
        "codec2"
    }

    fn long_name(&self) -> &'static str {
        "codec2 .c2 muxer"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        codec2_write_header(ctx, io)
    }

    /// `ff_raw_write_packet`: `avio_write(pb, pkt->data, pkt->size)`.
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        write_all(io, pkt.data())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    const MODE_NAMES: [i32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    const EXPECT_FRAME_SIZE: [i32; 9] = [160, 160, 320, 320, 320, 320, 320, 320, 320];
    const EXPECT_BLOCK_ALIGN: [i32; 9] = [8, 6, 8, 7, 7, 6, 4, 4, 4];
    // Mode 4 (nominal 1300) shares mode 3's 7-byte block: 8*8000*7/320 = 1400.
    const EXPECT_BIT_RATE: [i32; 9] = [3200, 2400, 1600, 1400, 1400, 1200, 800, 800, 800];

    #[test]
    fn mode_tables_match_upstream() {
        for (i, &mode) in MODE_NAMES.iter().enumerate() {
            assert_eq!(codec2_mode_frame_size(mode), EXPECT_FRAME_SIZE[i], "mode {mode}");
            assert_eq!(codec2_mode_block_align(mode), EXPECT_BLOCK_ALIGN[i], "mode {mode}");
            assert_eq!(codec2_mode_bit_rate(mode), EXPECT_BIT_RATE[i], "mode {mode}");
        }
        // out of range -> 0 (and bit_rate 0)
        for mode in [-1, 9, 100, 255] {
            assert_eq!(codec2_mode_frame_size(mode), 0, "mode {mode}");
            assert_eq!(codec2_mode_block_align(mode), 0, "mode {mode}");
            assert_eq!(codec2_mode_bit_rate(mode), 0, "mode {mode}");
        }
    }

    #[test]
    fn extradata_roundtrip() {
        for mode in 0..=CODEC2_MODE_MAX {
            let ed = codec2_make_extradata(mode);
            assert_eq!(ed, [0, 8, mode as u8, 0], "mode {mode}");
            assert_eq!(codec2_mode_from_extradata(&ed), mode as u8, "mode {mode}");
        }
        // int -> uint8_t truncation like C
        assert_eq!(codec2_make_extradata(0x109)[2], 0x09);
    }

    #[test]
    fn probe_scores() {
        // valid header, any mode byte that is not validated by the probe
        let mut hdr = [0u8; 7];
        hdr[..3].copy_from_slice(&[0xC0, 0xDE, 0xC2]);
        hdr[3] = 0;
        hdr[4] = 8;
        assert_eq!(codec2_probe(&hdr), 51);
        // mode byte is irrelevant to the probe
        hdr[5] = 9;
        assert_eq!(codec2_probe(&hdr), 51);
        // minor < 8 -> 0
        hdr[5] = 0;
        hdr[4] = 7;
        assert_eq!(codec2_probe(&hdr), 0);
        // major != 0 -> 0
        hdr[4] = 8;
        hdr[3] = 1;
        assert_eq!(codec2_probe(&hdr), 0);
        // bad magic -> 0
        hdr[3] = 0;
        hdr[0] = 0;
        assert_eq!(codec2_probe(&hdr), 0);
        // empty / short buffers are zero-padded
        assert_eq!(codec2_probe(&[]), 0);
        assert_eq!(codec2_probe(&[0xC0]), 0);
        assert_eq!(codec2_probe(&[0xC0, 0xDE, 0xC2]), 0); // major/minor read as 0
        // exactly major=0 minor=8 in 5 bytes probes 51
        assert_eq!(codec2_probe(&[0xC0, 0xDE, 0xC2, 0, 8]), 51);
    }

    #[test]
    fn read_header_common_modes() {
        for mode in 0..=CODEC2_MODE_MAX {
            let mut st = AVStream::new(0);
            st.codecpar.extradata = codec2_make_extradata(mode).to_vec();
            codec2_read_header_common(&mut st).unwrap();
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
            assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_CODEC2);
            assert_eq!(st.codecpar.sample_rate, 8000);
            assert_eq!(st.codecpar.format, AV_SAMPLE_FMT_S16);
            assert_eq!(st.codecpar.ch_layout.mask, CH_LAYOUT_MONO);
            assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
            assert_eq!(st.codecpar.bit_rate, i64::from(EXPECT_BIT_RATE[mode as usize]));
            assert_eq!(st.codecpar.frame_size, EXPECT_FRAME_SIZE[mode as usize]);
            assert_eq!(st.codecpar.block_align, EXPECT_BLOCK_ALIGN[mode as usize]);
            assert_eq!(st.time_base, AVRational::new(1, 8000));
            assert_eq!(st.pts_wrap_bits, 64);
        }
        // out-of-range mode -> INVALIDDATA
        let mut st = AVStream::new(0);
        st.codecpar.extradata = codec2_make_extradata(9).to_vec();
        assert_eq!(codec2_read_header_common(&mut st), Err(AVERROR_INVALIDDATA));
    }

    /// Build a `.c2` file: 7-byte header for `mode` + `frames` full frames.
    fn c2_file(mode: u8, frames: usize, byte: u8) -> Vec<u8> {
        let ba = codec2_mode_block_align(mode as i32) as usize;
        let mut v = vec![0xC0, 0xDE, 0xC2, 0, 8, mode, 0];
        v.extend(std::iter::repeat(byte).take(ba * frames));
        v
    }

    fn demux_all(demux: &mut dyn InputFormat, data: &[u8]) -> (AVFormatContext, Vec<AVPacket>, i32) {
        let mut ctx = AVFormatContext::new("x.c2");
        let mut io = MemoryIo::from_slice(data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        (ctx, packets, end)
    }

    #[test]
    fn demux_mode0_packets() {
        let data = c2_file(0, 5, 0x5A);
        let mut demux = Codec2Demuxer::new();
        assert_eq!(demux.probe(&data), 51);
        let (ctx, packets, end) = demux_all(&mut demux, &data);
        assert_eq!(end, rustmpeg_util::AVERROR_EOF);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.format_name, "codec2");
        assert_eq!(packets.len(), 5);
        assert_eq!(demux.data_offset(), CODEC2_HEADER_SIZE);
        for (i, p) in packets.iter().enumerate() {
            assert_eq!(p.size(), 8);
            assert_eq!(p.pos, 7 + i as i64 * 8);
            assert_eq!(p.duration, 160);
            assert_eq!(p.stream_index, 0);
            assert_eq!(p.flags & rustmpeg_util::pkt_flag::CORRUPT, 0);
            assert_eq!(p.pts, rustmpeg_util::AV_NOPTS_VALUE);
            assert_eq!(p.dts, rustmpeg_util::AV_NOPTS_VALUE);
            assert_eq!(&p.data()[..], &[0x5A; 8][..]);
        }
    }

    #[test]
    fn demux_partial_frame_duration_zero() {
        // mode 3: block_align 7, frame_size 320. 6 full frames + 3 trailing bytes.
        let mut data = c2_file(3, 6, 0x11);
        data.extend_from_slice(&[0x77, 0x77, 0x77]);
        let mut demux = Codec2Demuxer::new();
        let (_, packets, end) = demux_all(&mut demux, &data);
        assert_eq!(end, rustmpeg_util::AVERROR_EOF);
        assert_eq!(packets.len(), 7);
        // 6 full frames: duration 320, no corrupt
        for p in &packets[..6] {
            assert_eq!(p.size(), 7);
            assert_eq!(p.duration, 320);
            assert_eq!(p.flags & rustmpeg_util::pkt_flag::CORRUPT, 0);
        }
        // trailing 3 bytes: n = 3/7 = 0 -> duration 0, CORRUPT set.
        let last = &packets[6];
        assert_eq!(last.size(), 3);
        assert_eq!(last.duration, 0);
        assert_ne!(last.flags & rustmpeg_util::pkt_flag::CORRUPT, 0);
    }

    #[test]
    fn demux_frames_per_packet() {
        let data = c2_file(0, 5, 0x5A); // 40 payload bytes
        let mut demux = Codec2Demuxer::new();
        demux.set_frames_per_packet(3);
        let (_, packets, end) = demux_all(&mut demux, &data);
        assert_eq!(end, rustmpeg_util::AVERROR_EOF);
        // 24 bytes (3 frames, dur 480) then 16 bytes (2 frames, dur 320, short -> corrupt)
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].size(), 24);
        assert_eq!(packets[0].duration, 480);
        assert_eq!(packets[0].flags & rustmpeg_util::pkt_flag::CORRUPT, 0);
        assert_eq!(packets[1].size(), 16);
        assert_eq!(packets[1].duration, 320);
        assert_ne!(packets[1].flags & rustmpeg_util::pkt_flag::CORRUPT, 0);
    }

    #[test]
    fn read_header_errors() {
        // bad magic
        let mut demux = Codec2Demuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&[0x00, 0xDE, 0xC2, 0, 8, 0, 0]);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // bad major -> PATCHWELCOME
        let mut demux = Codec2Demuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&[0xC0, 0xDE, 0xC2, 1, 8, 0, 0]);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_PATCHWELCOME));
        // short header (5 bytes) -> INVALIDDATA (extradata short read)
        let mut demux = Codec2Demuxer::new();
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&[0xC0, 0xDE, 0xC2, 0, 8]);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // mode 9 -> INVALIDDATA (probe still 51)
        let data = [0xC0, 0xDE, 0xC2, 0, 8, 9, 0, 0x5A, 0x5A];
        let mut demux = Codec2Demuxer::new();
        assert_eq!(demux.probe(&data), 51);
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
        // minor 7: probe 0 but read_header accepts (major only checked)
        let data = [0xC0, 0xDE, 0xC2, 0, 7, 0, 0, 0x5A, 0x5A];
        let mut demux = Codec2Demuxer::new();
        assert_eq!(demux.probe(&data), 0);
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Ok(()));
    }

    #[test]
    fn codec2raw_mode_required() {
        let mut demux = Codec2RawDemuxer::new();
        assert_eq!(demux.mode(), -1);
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&[0x5A; 40]);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(-22));
        // probe is always 0
        assert_eq!(demux.probe(&[0xC0, 0xDE, 0xC2]), 0);
    }

    #[test]
    fn codec2raw_demux() {
        let raw = [0x5Au8; 40]; // 5 frames of 8 bytes, mode 0
        let mut demux = Codec2RawDemuxer::new();
        demux.set_mode(0);
        let (ctx, packets, end) = demux_all(&mut demux, &raw);
        assert_eq!(end, rustmpeg_util::AVERROR_EOF);
        assert_eq!(ctx.format_name, "codec2raw");
        assert_eq!(packets.len(), 5);
        for (i, p) in packets.iter().enumerate() {
            assert_eq!(p.size(), 8);
            assert_eq!(p.pos, i as i64 * 8); // no header offset
            assert_eq!(p.duration, 160);
        }
        // mode 9 -> INVALIDDATA
        let mut demux = Codec2RawDemuxer::new();
        demux.set_mode(9);
        let mut ctx = AVFormatContext::new("x");
        let mut io = MemoryIo::from_slice(&raw);
        assert_eq!(demux.read_header(&mut ctx, &mut io), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn mux_roundtrip_and_validation() {
        let data = c2_file(8, 7, 0x33);
        let mut demux = Codec2Demuxer::new();
        let (ctx, packets, _) = demux_all(&mut demux, &data);
        let mut out_ctx = AVFormatContext::new("out.c2");
        out_ctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
        let mut out = MemoryIo::new_writable();
        let mut mux = Codec2Muxer::new();
        mux.write_header(&mut out_ctx, &mut out).unwrap();
        for p in &packets {
            mux.write_packet(&mut out_ctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut out_ctx, &mut out).unwrap();
        assert_eq!(out.into_bytes(), data);

        // write_header requires exactly 4 bytes of extradata
        let mut bad = AVFormatContext::new("bad");
        bad.new_stream().codecpar.extradata = vec![0, 8, 0];
        assert_eq!(
            Codec2Muxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
        let mut no_stream = AVFormatContext::new("none");
        assert_eq!(
            Codec2Muxer::new().write_header(&mut no_stream, &mut MemoryIo::new_writable()),
            Err(-22)
        );
        // write_packet is a raw passthrough
        let mut ctx = AVFormatContext::new("x");
        ctx.new_stream();
        let mut out = MemoryIo::new_writable();
        let pkt = AVPacket::new(&[1, 2, 3]);
        Codec2Muxer::new()
            .write_packet(&mut ctx, &mut out, &pkt)
            .unwrap();
        assert_eq!(out.into_bytes(), vec![1, 2, 3]);
    }
}
