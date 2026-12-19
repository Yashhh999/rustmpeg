//! Yamaha SMAF (MMF) demuxer & muxer - port of `libavformat/mmf.c`
//! (`mmf_probe`, `mmf_read_header`, `mmf_read_packet`, `mmf_write_header`,
//! `put_varlength`, `mmf_write_trailer`).
//!
//! Scope notes:
//! - The demuxer recognises the `MMMD` magic followed by a `CNTI` chunk at
//!   offset 8 (probe score 100). It skips `CNTI`/`OPDA` chunks, parses the
//!   `ATR` track chunk (`(channel << 7) | (format << 4) | rate`), skips
//!   `Atsq`/`AspI` sequence chunks, and treats the following `Awa` chunk as the
//!   wave-data extent. Packets are whole reads of at most `MAX_SIZE` (4096)
//!   bytes, exactly like upstream's `av_get_packet` loop.
//! - Only the sample-rate field is interpreted: upstream 9.1 `mmf.c` always
//!   reports `AV_CODEC_ID_ADPCM_YAMAHA` and never looks at the `format` nibble,
//!   so the SMAF "MA-1/MA-2/MA-3/MA-5/MA-7" voice tags are *not* distinguished
//!   here (there are no `AV_CODEC_ID_ADPCM_MA_*` ids in this port, and the
//!   reference demuxer does not map them either). `codec_tag` stays 0.
//! - `CNTI`/`OPDA` contents (title/artist/...) are skipped, not exposed as
//!   metadata, matching upstream (`mmf_read_header` only reads their sizes).
//! - `ATR`-declared sample rate code must be one of the five SMAF rates
//!   (4000/8000/11025/22050/44100), else `AVERROR_INVALIDDATA`.
//! - Upstream has no `read_seek`; seeking is `AVFMT_GENERIC_INDEX`: the core
//!   demux loop indexes every keyframe packet and `av_seek_frame` searches
//!   that index through `seek_frame_generic`. The trait's no-seek default is
//!   kept here, and the generic path is exposed through [`MmfSeekable`], a
//!   [`SeekFormat`] adapter that runs the literal `seek.c` port against this
//!   demuxer (`tests/oracle_mmf_extra.rs` compares its landing positions with
//!   `ffprobe -read_intervals`).
//! - The muxer is the `mmf` muxer: `MMMD` + `CNTI` + `OPDA` (version string) +
//!   `ATR` + `Atsq` + `Awa` chunks, then raw ADPCM-Yamaha packets. It accepts
//!   only an audio ADPCM-Yamaha stream (the `ONLY_DEFAULT_CODECS` rule the
//!   shared muxer core applies upstream). Sample rate must be one of the five
//!   SMAF rates and stereo is gated behind
//!   `strict_std_compliance <= FF_COMPLIANCE_EXPERIMENTAL` (`-strict -2`),
//!   mirroring `mmf_write_header`.
//! - `AvioWrite` is forward-only in this model, so for write-only outputs the
//!   trailer's seek-back length patches are applied by [`MmfMuxer::patch`] on
//!   the finished buffer (same pattern as the AU muxer's `patch_sizes`);
//!   `write_trailer` itself only flushes. When the output also supports
//!   seeking ([`AvioWriteSeek`], e.g. the read/write `MemoryIo`),
//!   [`MmfMuxer::write_trailer_seekable`] is the literal `mmf_write_trailer`
//!   port: `end_tag_be` seeks back and patches the `Awa`/`ATR`/`MMMD` sizes and
//!   the `Atsq` sequence exactly like upstream, no full-buffer copy needed.
//!   Both paths only run when the output is `AVIO_SEEKABLE_NORMAL` (see
//!   [`MmfMuxer::pb_seekable`]): on a pipe upstream leaves every length field
//!   untouched, including the `Awa` size placeholder `0xffffffff` written by
//!   `ff_start_tag`.
//! - `AVFormatContext` has no `strict_std_compliance`; [`MmfMuxer`] carries it
//!   as a public field (default 0 = `FF_COMPLIANCE_NORMAL`).
//! - `avpriv_set_pts_info(st, 64, 1, rate)` is honoured in both directions,
//!   including `pts_wrap_bits = 64` (the local `AVStream` default is 33).
//! - The muxer registration's `FF_OFMT_FLAG_MAX_ONE_OF_EACH |
//!   FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` stream checks from `init_muxer` run in
//!   [`MmfMuxer::write_header`] through [`validate_streams`] because the
//!   shared muxer core is outside this crate. [`output_format_desc`] carries
//!   the `AVOutputFormat` lookup fields (extensions, MIME type, default
//!   codecs) of `ff_mmf_muxer`.
//! - `av_get_packet` sets `AV_PKT_FLAG_CORRUPT` on a short read; the demuxer
//!   keeps that flag when `Awa` claims more bytes than the file holds.
//!
//! ## Upstream coverage (release/9.1 audit)
//!
//! Every function of `libavformat/mmf.c` at release/9.1 is ported:
//! `mmf_probe` ([`MmfDemuxer::probe_bytes`]), `mmf_read_header` and
//! `mmf_read_packet` (the [`MmfDemuxer`] [`InputFormat`] impl; packet
//! timestamps follow `av_get_packet` + `compute_pkt_fields`, and
//! [`rustmpeg_format_core::demux::av_get_audio_frame_duration2`] is the
//! literal duration helper), `mmf_rate`/`mmf_rate_code` ([`mmf_rate`],
//! [`mmf_rate_code`]), `mmf_write_header`, `put_varlength`, `mmf_write_trailer`
//! and the local `end_tag_be` (the [`MmfMuxer`] [`OutputFormat`] impl plus
//! [`MmfMuxer::write_trailer_seekable`] / [`MmfMuxer::patch`]), and both
//! format registrations (`FFInputFormat`/`FFOutputFormat` fields:
//! [`output_format_desc`], [`MMF_MUXER_FLAGS_INTERNAL`], [`validate_streams`]).
//! The 9.1 file has no AVOptions on either format (`ffmpeg -h muxer=mmf` and
//! `-h demuxer=mmf` list none), and the only SMAF chunks it knows are the ones
//! above. `tests/oracle_mmf.rs` additionally replays upstream's own FATE
//! vector for this muxer (`tests/ref/lavf/mmf`: 22611 bytes, MD5
//! `643fadf7482f6d937ed75ec4f508e4f1`, decoded CRC `0x8dea1388`), embedded as
//! `fate_mmf.mmf.hex`.

#![forbid(unsafe_code)]
// C-width casts are intentional in this literal port: AVIO offsets are
// int64_t and chunk fields truncate to uint8_t/uint32_t exactly like upstream.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_ADPCM_YAMAHA,
    AV_CODEC_ID_NONE,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite, AVIO_SEEKABLE_NORMAL};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_SET};
use rustmpeg_format_core::context::{flags, AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_format_core::demux::{av_get_audio_frame_duration2, is_relative, RELATIVE_TS_BASE};
use rustmpeg_format_core::format::{AVFMT_GENERIC_INDEX, OutputFormatDesc};
use rustmpeg_format_core::seek::{
    av_add_index_entry, ff_reduce_index, SeekCaps, SeekContext, SeekFormat, SeekIo,
    AVINDEX_KEYFRAME,
};
use rustmpeg_util::intreadwrite::{av_rb32, av_rl32, av_wb32};
use rustmpeg_util::{
    pkt_flag, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `mmf_rates[]` (SMAF sample-rate table).
pub const MMF_RATES: [i32; 5] = [4000, 8000, 11025, 22050, 44100];

/// `MAX_SIZE` in `mmf.c`: maximum bytes per demuxed packet.
pub const MAX_SIZE: i64 = 4096;

/// `LIBAVFORMAT_IDENT`: the version string written to `OPDA` when not
/// `AVFMT_FLAG_BITEXACT` (`"Lavf" LIBAVFORMAT_VERSION`), matching the
/// reference `FFmpeg` 9.1 build.
pub const LIBAVFORMAT_IDENT: &str = "Lavf63.16.100";

/// `FF_COMPLIANCE_EXPERIMENTAL` (libavcodec/defs.h): `-strict -2`.
pub const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

/// `FF_OFMT_FLAG_ALLOW_FLUSH` (libavformat/mux.h).
pub const FF_OFMT_FLAG_ALLOW_FLUSH: i32 = 1 << 1;
/// `FF_OFMT_FLAG_MAX_ONE_OF_EACH` (libavformat/mux.h).
pub const FF_OFMT_FLAG_MAX_ONE_OF_EACH: i32 = 1 << 2;
/// `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` (libavformat/mux.h).
pub const FF_OFMT_FLAG_ONLY_DEFAULT_CODECS: i32 = 1 << 3;

/// `ff_mmf_muxer.flags_internal`.
pub const MMF_MUXER_FLAGS_INTERNAL: i32 =
    FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS;

/// `ff_mmf_muxer.p.mime_type`.
pub const MIME_TYPE: &str = "application/vnd.smaf";
/// `ff_mmf_muxer.p.extensions`.
pub const EXTENSIONS: &str = "mmf";

/// The `AVOutputFormat` lookup fields of `ff_mmf_muxer` (the local trait
/// carries no format metadata, so they live in this descriptor).
#[must_use]
pub fn output_format_desc() -> OutputFormatDesc {
    OutputFormatDesc {
        name: "mmf",
        extensions: Some(EXTENSIONS),
        mime_type: Some(MIME_TYPE),
        flags: 0,
        video_codec: AV_CODEC_ID_NONE,
        audio_codec: AV_CODEC_ID_ADPCM_YAMAHA,
        subtitle_codec: AV_CODEC_ID_NONE,
    }
}

/// `FourCC`s as `MKTAG` values (little-endian packed, the demuxer reads
/// `avio_rl32`).
pub mod tags {
    pub const MMMD: u32 = u32::from_le_bytes(*b"MMMD");
    pub const CNTI: u32 = u32::from_le_bytes(*b"CNTI");
    pub const OPDA: u32 = u32::from_le_bytes(*b"OPDA");
    /// `ATR` + track number; upstream masks with `0xffffff`.
    pub const ATR0: u32 = u32::from_le_bytes([b'A', b'T', b'R', 0]);
    /// `MTR` + track number; upstream masks with `0xffffff`.
    pub const MTR0: u32 = u32::from_le_bytes([b'M', b'T', b'R', 0]);
    pub const ATSQ: u32 = u32::from_le_bytes(*b"Atsq");
    pub const ASPI: u32 = u32::from_le_bytes(*b"AspI");
    /// `Awa` + wave number; upstream masks with `0xffffff`.
    pub const AWA0: u32 = u32::from_le_bytes([b'A', b'w', b'a', 0]);
}

/// Channel-layout masks used by `av_channel_layout_default` for the only
/// channel counts SMAF can signal (`params >> 7` + 1 = 1 or 2).
pub mod layout_masks {
    /// `AV_CH_LAYOUT_MONO` (`AV_CH_FRONT_CENTER`).
    pub const MONO: u64 = 0x4;
    /// `AV_CH_LAYOUT_STEREO` (`AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT`).
    pub const STEREO: u64 = 0x3;
}

/// `mmf_rate`: rate code (0..=4) to sample rate, or -1 when out of range.
#[must_use]
pub fn mmf_rate(code: i32) -> i32 {
    usize::try_from(code)
        .ok()
        .and_then(|i| MMF_RATES.get(i).copied())
        .unwrap_or(-1)
}

/// `mmf_rate_code`: sample rate to rate code, or -1 when unsupported.
#[must_use]
pub fn mmf_rate_code(rate: i32) -> i32 {
    MMF_RATES
        .iter()
        .position(|&r| r == rate)
        .and_then(|i| i32::try_from(i).ok())
        .unwrap_or(-1)
}

/// `av_channel_layout_default` for the SMAF-signalled counts (1 or 2).
#[must_use]
fn default_channel_layout(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout {
            mask: layout_masks::MONO,
            nb_channels: 1,
        },
        2 => ChannelLayout {
            mask: layout_masks::STEREO,
            nb_channels: 2,
        },
        n => ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
    }
}

/// `av_get_audio_frame_duration2` for the ADPCM-Yamaha stream MMF creates,
/// delegating to the literal `libavcodec/utils.c` port in
/// [`rustmpeg_format_core::demux`]. For `ADPCM_YAMAHA`
/// `av_get_exact_bits_per_sample` is 4, so the exact-bits path
/// `frame_bytes * 8 / (4 * channels)` applies (verified against ffprobe:
/// 1024 mono bytes -> 2048 ticks, 1024 stereo bytes -> 1024 ticks).
///
/// Upstream calls it with `pkt->size` (an `int`); `frame_bytes` is converted
/// exactly like that argument, so values above `i32::MAX` truncate.
#[must_use]
pub fn audio_frame_duration(par: &AVCodecParameters, frame_bytes: usize) -> i64 {
    i64::from(av_get_audio_frame_duration2(par, frame_bytes as i32))
}

/// One `AVIO` read into `buf`; short at EOF, rest stays zero. This mirrors
/// `avio_read` + the `avio_r*` helpers whose return value is 0 at EOF.
fn read_lenient(io: &mut dyn AvioRead, buf: &mut [u8]) {
    let mut off = 0usize;
    while off < buf.len() {
        match io.avio_read(&mut buf[off..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => off += n,
        }
    }
}

/// `avio_r8` (0 at EOF).
fn read_u8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    read_lenient(io, &mut b);
    b[0]
}

/// `avio_rl32`.
fn read_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rl32(&b)
}

/// `avio_rb32`.
fn read_rb32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rb32(&b)
}

/// `avio_skip` (seek relative; failures are ignored like upstream callers).
fn skip(io: &mut dyn AvioRead, n: i64) {
    if n > 0 {
        let pos = io.avio_tell();
        let _ = io.avio_seek(pos.saturating_add(n), 0);
    }
}

/// Yamaha SMAF demuxer state (`MMFContext` read side).
#[derive(Debug, Default)]
pub struct MmfDemuxer {
    data_end: i64,
    pts: i64,
}

impl MmfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mmf_probe`: `MMMD` magic with a `CNTI` chunk right after the size.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() >= 12
            && &data[0..4] == b"MMMD"
            && &data[8..12] == b"CNTI"
        {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    /// The read half of `mmf_read_packet` (`av_get_packet`): up to `MAX_SIZE`
    /// bytes of the `Awa` payload, short at EOF, or `AVERROR_EOF`. Returns the
    /// packet position (taken before the read, like `av_get_packet`), the
    /// payload and whether the read was short (`av_get_packet` then sets
    /// `AV_PKT_FLAG_CORRUPT`). Shared by [`MmfDemuxer::read_packet`] and
    /// [`MmfSeekable`]'s `SeekFormat::read_packet`.
    fn read_raw_packet(&mut self, io: &mut dyn AvioRead) -> Result<(i64, Vec<u8>, bool), i32> {
        let left = self.data_end - io.avio_tell();
        let size = left.min(MAX_SIZE);
        if io.avio_eof() || size <= 0 {
            return Err(AVERROR_EOF);
        }
        let pos = io.avio_tell();
        let mut buf = vec![0u8; size as usize];
        let mut n = 0usize;
        let mut err = 0i32;
        while n < buf.len() {
            match io.avio_read(&mut buf[n..]) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(e) => {
                    err = e;
                    break;
                }
            }
        }
        if n == 0 {
            // av_get_packet: an empty packet is unref'd and the read error
            // (or AVERROR_EOF for a clean EOF) is returned.
            return Err(if err != 0 { err } else { AVERROR_EOF });
        }
        buf.truncate(n);
        Ok((pos, buf, n < size as usize))
    }
}

impl InputFormat for MmfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mmf"
    }

    fn long_name(&self) -> &'static str {
        "Yamaha SMAF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = read_rl32(io);
        if tag != tags::MMMD {
            return Err(AVERROR_INVALIDDATA);
        }
        skip(io, 4); // file_size

        // Skip some unused chunks that may or may not be present.
        let mut size: i64;
        let tag = loop {
            let t = read_rl32(io);
            size = i64::from(read_rb32(io));
            if t == tags::CNTI || t == tags::OPDA {
                skip(io, size);
                continue;
            }
            break t;
        };

        // Tag = "ATRx", where "x" = track number.
        if (tag & 0x00ff_ffff) == (tags::MTR0 & 0x00ff_ffff) {
            return Err(AVERROR_PATCHWELCOME); // MIDI like format
        }
        if (tag & 0x00ff_ffff) != (tags::ATR0 & 0x00ff_ffff) {
            return Err(AVERROR_PATCHWELCOME);
        }

        let _format_type = read_u8(io);
        let _sequence_type = read_u8(io);
        let params = i32::from(read_u8(io)); // (channel << 7) | (format << 4) | rate
        let rate = mmf_rate(params & 0x0f);
        if rate < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _wave_base_bit = read_u8(io);
        let _time_base_d = read_u8(io);
        let _time_base_g = read_u8(io);

        // Skip some unused chunks that may or may not be present.
        let tag = loop {
            let t = read_rl32(io);
            size = i64::from(read_rb32(io));
            if t == tags::ATSQ || t == tags::ASPI {
                skip(io, size);
                continue;
            }
            break t;
        };

        // Make sure it's followed by an Awa chunk, aka wave data.
        if (tag & 0x00ff_ffff) != (tags::AWA0 & 0x00ff_ffff) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data_end = io.avio_tell() + size;
        self.pts = 0;

        ctx.new_stream();
        let st = &mut ctx.streams[0];
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA);
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout = default_channel_layout((params >> 7) + 1);
        st.codecpar.bits_per_coded_sample = 4;
        st.codecpar.bit_rate = i64::from(rate) * 4;
        // avpriv_set_pts_info(st, 64, 1, rate): time_base 1/rate and
        // pts_wrap_bits 64.
        avpriv_set_pts_info(st, 64, 1, rate as u32);
        ctx.format_name = "mmf".to_string();
        ctx.format_long_name = "Yamaha SMAF".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let (pos, buf, corrupt) = self.read_raw_packet(io)?;

        let par = &ctx.streams[0].codecpar;
        let mut pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = audio_frame_duration(par, buf.len());
        pkt.time_base = ctx.streams[0].time_base;
        // ffprobe reports every MMF audio packet with AV_PKT_FLAG_KEY;
        // av_get_packet keeps AV_PKT_FLAG_CORRUPT on a short read (mmf.c does
        // not clear it, unlike ff_pcm_read_packet).
        pkt.flags = pkt_flag::KEY;
        if corrupt {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        self.pts += pkt.duration;
        Ok(pkt)
    }
}

// ---------------------------------------------------------------------------
// Generic index seek (AVFMT_GENERIC_INDEX)
// ---------------------------------------------------------------------------

/// [`SeekIo`] adapted to [`AvioRead`] so the demuxer's packet reader can run
/// on the IO context that `seek.c` drives.
struct SeekIoAvioRead<'a> {
    io: &'a mut dyn SeekIo,
    /// `AVIOContext.eof_reached`: sticky until the next successful seek.
    eof: bool,
    /// `avio_size()` captured when the bridge is created.
    size: i64,
}

impl AvioRead for SeekIoAvioRead<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let n = self.io.read(buf);
        match n.cmp(&0) {
            std::cmp::Ordering::Less => Err(n),
            std::cmp::Ordering::Equal => {
                self.eof = true;
                Ok(0)
            }
            std::cmp::Ordering::Greater => Ok(n as usize),
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            if self.avio_read(&mut b)? == 0 {
                break;
            }
            buf[n] = b[0];
            n += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let pos = self.io.seek(offset, whence);
        if pos < 0 {
            Err(pos as i32)
        } else {
            self.eof = false;
            Ok(pos)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.seek(0, SEEK_CUR)
    }

    fn avio_size(&self) -> i64 {
        self.size
    }

    fn avio_eof(&self) -> bool {
        self.eof
    }
}

/// Adapter that runs the generic index seek path (`AVFMT_GENERIC_INDEX`,
/// `libavformat/seek.c`) against an MMF input.
///
/// `mmf.c` has no `read_seek`: seeking works because the core demux loop
/// indexes keyframe packets and `av_seek_frame` falls back to
/// `seek_frame_generic`. [`SeekFormat`] is this workspace's model of that
/// vtable; this adapter supplies the pieces the MMF demuxer contributes -
/// `read_packet` with the index insertion `av_read_frame` performs - and
/// reports the `AVFMT_GENERIC_INDEX` format flag. Drive it with
/// [`av_seek_frame`](rustmpeg_format_core::seek::av_seek_frame) or
/// [`avformat_seek_file`](rustmpeg_format_core::seek::avformat_seek_file).
///
/// Build it from the demuxer and context after `read_header`; the
/// [`SeekContext`] `data_offset` should be the first packet position (what
/// `avformat_open_input` records as `s->data_offset` after `read_header`).
pub struct MmfSeekable {
    demux: MmfDemuxer,
    ctx: AVFormatContext,
}

impl MmfSeekable {
    #[must_use]
    pub fn new(demux: MmfDemuxer, ctx: AVFormatContext) -> Self {
        Self { demux, ctx }
    }

    #[must_use]
    pub fn demuxer(&self) -> &MmfDemuxer {
        &self.demux
    }

    #[must_use]
    pub fn context(&self) -> &AVFormatContext {
        &self.ctx
    }
}

impl SeekFormat for MmfSeekable {
    fn caps(&self) -> SeekCaps {
        // No read_seek / read_seek2 / read_timestamp in ff_mmf_demuxer.
        SeekCaps {
            read_packet: true,
            ..SeekCaps::default()
        }
    }

    fn iformat_flags(&self) -> i32 {
        // ff_mmf_demuxer.p.flags = AVFMT_GENERIC_INDEX.
        AVFMT_GENERIC_INDEX
    }

    /// `av_read_frame()`: read one packet, then index it when it is a
    /// keyframe with a timestamp (`ff_reduce_index` + `av_add_index_entry`).
    fn read_packet(
        &mut self,
        s: &mut SeekContext,
        io: &mut dyn SeekIo,
        pkt: &mut AVPacket,
    ) -> i32 {
        let mut bridge = SeekIoAvioRead {
            size: io.size(),
            io,
            eof: false,
        };
        let (pos, buf, corrupt) = match self.demux.read_raw_packet(&mut bridge) {
            Ok(v) => v,
            Err(e) => return e,
        };

        let duration = audio_frame_duration(&self.ctx.streams[0].codecpar, buf.len());
        // compute_pkt_fields() for this one-in-one-out audio stream: the
        // packet timestamp continues from cur_dts; av_read_frame() then
        // strips the RELATIVE_TS_BASE offset.
        let pts = {
            let st = &mut s.streams[0];
            let raw = st.cur_dts;
            let pts = if is_relative(raw) {
                raw.wrapping_sub(RELATIVE_TS_BASE)
            } else {
                raw
            };
            // cur_dts = av_add_stable(tb, pts, duration, 1): exact addition
            // because the duration is already in the stream time base.
            st.cur_dts = raw.saturating_add(duration);
            pts
        };

        *pkt = AVPacket::new(&buf);
        pkt.stream_index = 0;
        pkt.pos = pos;
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = duration;
        pkt.time_base = self.ctx.streams[0].time_base;
        pkt.flags = pkt_flag::KEY;
        if corrupt {
            pkt.flags |= pkt_flag::CORRUPT;
        }

        if pkt.flags & pkt_flag::KEY != 0 && pkt.dts != AV_NOPTS_VALUE {
            ff_reduce_index(s, 0);
            av_add_index_entry(&mut s.streams[0], pkt.pos, pkt.dts, 0, 0, AVINDEX_KEYFRAME);
        }

        buf.len() as i32
    }
}

// ---------------------------------------------------------------------------
// Seekable output (the avio_seek half of AVIOContext)
// ---------------------------------------------------------------------------

/// `avio_seek()` on a writable `AVIOContext`.
///
/// [`AvioWrite`] is forward-only in this model (mirroring a pipe), but
/// `mmf_write_trailer` seeks back over the header to patch the chunk sizes.
/// Any context that is both writable and seekable - the read/write
/// [`MemoryIo`](rustmpeg_format_core::avio::MemoryIo) - gets this trait through
/// the blanket impl, so [`MmfMuxer::write_trailer_seekable`] can run the
/// literal upstream seek sequence.
pub trait AvioWriteSeek: AvioWrite {
    /// `avio_seek(pb, offset, whence)`.
    ///
    /// # Errors
    /// Returns the underlying `AVIOContext` seek error (a negative
    /// `AVERROR`) when the target is out of range or the protocol cannot
    /// seek.
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32>;
}

impl<T: AvioWrite + AvioRead + ?Sized> AvioWriteSeek for T {
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        AvioRead::avio_seek(self, offset, whence)
    }
}

/// `put_varlength`: SMAF variable-length symbol.
pub fn put_varlength(out: &mut Vec<u8>, val: i32) {
    if val < 128 {
        out.push(val as u8);
    } else {
        let val = val - 128;
        out.push((0x80 | (val >> 7)) as u8);
        out.push((0x7f & val) as u8);
    }
}

/// The `Atsq` sequence payload `mmf_write_trailer` writes: the "play wav"
/// event (start time 0, `(channel << 6) | wavenum` with wavenum 1, duration
/// `gatetime`), the "nop" event (start time `gatetime`, command `ff 00`) and
/// "end of sequence" (`00 00 00 00`). At most 12 bytes; the chunk reserves 16
/// and the remainder stays zero.
#[must_use]
pub fn atsq_sequence(stereo: i32, gatetime: i32) -> Vec<u8> {
    let mut seq = Vec::with_capacity(12);
    seq.push(0); // start time
    seq.push(((stereo << 6) | 1) as u8); // (channel << 6) | wavenum
    put_varlength(&mut seq, gatetime); // duration
    put_varlength(&mut seq, gatetime); // nop start time
    seq.extend_from_slice(&[0xff, 0x00]); // nop
    seq.extend_from_slice(&[0, 0, 0, 0]); // end of sequence
    seq
}

fn write_be32_at(buf: &mut [u8], off: usize, v: u32) {
    let Some(end) = off.checked_add(4) else {
        return;
    };
    if let Some(dst) = buf.get_mut(off..end) {
        av_wb32(dst, v);
    }
}

fn wb32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    let mut b = [0u8; 4];
    av_wb32(&mut b, v);
    io.avio_write(&b).map(|_| ())
}

/// `end_tag_be()` from `mmf.c` (a copy of `end_tag()` from `avienc.c` for a
/// big-endian chunk size): overwrite the size at `start - 4` with the current
/// position minus `start`, then seek back to the saved position.
///
/// Upstream ignores the `avio_seek` return values; the Rust port surfaces a
/// seek failure as an error (only reachable on invalid muxer state, since a
/// valid seekable output can always seek inside itself).
fn end_tag_be(io: &mut dyn AvioWriteSeek, start: i64) -> Result<(), i32> {
    let pos = io.avio_tell();
    io.avio_seek(start - 4, SEEK_SET)?;
    let mut b = [0u8; 4];
    av_wb32(&mut b, (pos - start) as u32);
    io.avio_write(&b)?;
    io.avio_seek(pos, SEEK_SET)?;
    Ok(())
}

/// Yamaha SMAF muxer state (`MMFContext` write side + positions for the
/// trailer's seek-back patches).
#[derive(Debug)]
pub struct MmfMuxer {
    atrpos: i64,
    atsqpos: i64,
    awapos: i64,
    stereo: i32,
    sample_rate: i32,
    /// `AVFormatContext.strict_std_compliance` has no home in the shared
    /// context; 0 = `FF_COMPLIANCE_NORMAL`, -2 = experimental (stereo).
    pub strict_std_compliance: i32,
    /// `AVIOContext.seekable` (`AVIO_SEEKABLE_*`). `mmf_write_trailer` patches
    /// the length fields only when `AVIO_SEEKABLE_NORMAL` is set; a pipe has
    /// `seekable = 0` and keeps the header placeholders. Defaults to
    /// `AVIO_SEEKABLE_NORMAL` (a regular file).
    pub pb_seekable: i32,
}

impl Default for MmfMuxer {
    fn default() -> Self {
        Self {
            atrpos: 0,
            atsqpos: 0,
            awapos: 0,
            stereo: 0,
            sample_rate: 0,
            strict_std_compliance: 0,
            pb_seekable: AVIO_SEEKABLE_NORMAL,
        }
    }
}

impl MmfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mmf_write_trailer` seek-back updates, applied to the finished output
    /// buffer: `Awa` size, `ATR` size (upstream patches it to
    /// `file_end - atrpos`, not the track-chunk length!), `MMMD` file size and
    /// the `Atsq` "play wav / nop / end of sequence" bytes. Like upstream,
    /// nothing happens unless the output is `AVIO_SEEKABLE_NORMAL`.
    pub fn patch(&self, buf: &mut [u8]) {
        if self.pb_seekable & AVIO_SEEKABLE_NORMAL == 0 {
            return;
        }
        let pos = buf.len() as i64;
        if self.awapos >= 4 && self.awapos <= pos {
            write_be32_at(buf, (self.awapos - 4) as usize, (pos - self.awapos) as u32);
        }
        if self.atrpos >= 4 && self.atrpos <= pos {
            write_be32_at(buf, (self.atrpos - 4) as usize, (pos - self.atrpos) as u32);
        }
        if pos >= 8 {
            write_be32_at(buf, 4, (pos - 8) as u32);
        }
        if self.sample_rate > 0 && self.atsqpos >= 0 {
            let size = pos - self.awapos;
            let gatetime = (size * 500 / i64::from(self.sample_rate)) as i32;
            let seq = atsq_sequence(self.stereo, gatetime);
            let off = self.atsqpos as usize;
            if let Some(dst) = buf.get_mut(off..off + seq.len()) {
                dst.copy_from_slice(&seq);
            }
        }
    }

    /// Literal `mmf_write_trailer` for a seekable output: `end_tag_be` patches
    /// the `Awa`, `ATR` and `MMMD` sizes in place, then the `Atsq` "play wav /
    /// nop / end of sequence" bytes are written at `atsqpos` and the position
    /// is restored. Same bytes as [`MmfMuxer::patch`] on the finished buffer,
    /// but without holding the whole output.
    ///
    /// Like upstream, nothing but the flush happens unless `pb_seekable` has
    /// `AVIO_SEEKABLE_NORMAL`.
    ///
    /// # Errors
    /// Propagates a seek or write error from the output (a valid seekable
    /// output cannot fail inside its own written range) and the flush error.
    pub fn write_trailer_seekable(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWriteSeek,
    ) -> Result<(), i32> {
        if self.pb_seekable & AVIO_SEEKABLE_NORMAL != 0 {
            // Fill in length fields.
            end_tag_be(io, self.awapos)?;
            end_tag_be(io, self.atrpos)?;
            end_tag_be(io, 8)?;

            let pos = io.avio_tell();
            let size = pos - self.awapos;

            // Fill Atsq chunk.
            io.avio_seek(self.atsqpos, SEEK_SET)?;
            let sample_rate = ctx
                .streams
                .first()
                .map_or(0, |st| st.codecpar.sample_rate);
            // C would divide by zero here without a stream; write_header has
            // already rejected every rate that is not in mmf_rates.
            let gatetime = (size * 500)
                .checked_div(i64::from(sample_rate))
                .unwrap_or(0) as i32;
            let seq = atsq_sequence(self.stereo, gatetime);
            io.avio_write(&seq)?;
            io.avio_seek(pos, SEEK_SET)?;
        }
        io.avio_flush()
    }
}

/// `init_muxer()`'s `FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`
/// block for `ff_mmf_muxer`: at most one audio stream, no video/subtitle/data
/// streams, and audio must be ADPCM Yamaha. Returns `AVERROR(EINVAL)` (-22)
/// exactly where upstream refuses to open the output (the shared muxer core
/// is outside this crate, so `write_header` runs it).
pub fn validate_streams(streams: &[AVStream]) -> Result<(), i32> {
    // nb_type[AVMEDIA_TYPE_VIDEO / AUDIO / SUBTITLE], like init_muxer's
    // default_codec_offsets-indexed counters.
    let mut nb_type = [0u32; 3];
    for st in streams {
        let par = &st.codecpar;
        let (nb, default_codec_id) = match par.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                nb_type[0] += 1;
                (nb_type[0], AV_CODEC_ID_NONE)
            }
            AVMEDIA_TYPE_AUDIO => {
                nb_type[1] += 1;
                (nb_type[1], AV_CODEC_ID_ADPCM_YAMAHA)
            }
            AVMEDIA_TYPE_SUBTITLE => {
                nb_type[2] += 1;
                (nb_type[2], AV_CODEC_ID_NONE)
            }
            // Codec types outside default_codec_offsets have no default codec.
            _ => (0, AV_CODEC_ID_NONE),
        };
        if MMF_MUXER_FLAGS_INTERNAL & FF_OFMT_FLAG_ONLY_DEFAULT_CODECS != 0
            && default_codec_id != AV_CODEC_ID_NONE
            && par.codec_id != default_codec_id
        {
            return Err(-22);
        } else if default_codec_id == AV_CODEC_ID_NONE
            || (MMF_MUXER_FLAGS_INTERNAL & FF_OFMT_FLAG_MAX_ONE_OF_EACH != 0 && nb > 1)
        {
            return Err(-22);
        }
    }
    Ok(())
}

impl OutputFormat for MmfMuxer {
    fn name(&self) -> &'static str {
        "mmf"
    }

    fn long_name(&self) -> &'static str {
        "Yamaha SMAF"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        // The registration constraints init_muxer applies before
        // mmf_write_header (MAX_ONE_OF_EACH + ONLY_DEFAULT_CODECS).
        validate_streams(&ctx.streams)?;
        let sample_rate = ctx.streams[0].codecpar.sample_rate;
        let channels = ctx.streams[0].codecpar.ch_layout.nb_channels;
        let rate = mmf_rate_code(sample_rate);
        if rate < 0 {
            return Err(-22); // AVERROR(EINVAL): unsupported sample rate
        }
        self.stereo = i32::from(channels > 1);
        if self.stereo != 0 && self.strict_std_compliance > FF_COMPLIANCE_EXPERIMENTAL {
            return Err(-22); // stereo is experimental
        }
        self.sample_rate = sample_rate;
        let version = if ctx.flags & flags::BITEXACT != 0 {
            "VN:Lavf,".to_string()
        } else {
            format!("VN:{LIBAVFORMAT_IDENT},")
        };

        io.avio_write(b"MMMD")?;
        wb32(io, 0)?; // file size, patched by `patch`

        // ff_start_tag("CNTI") ... end_tag_be: sizes are known up front, so
        // they are written directly (AvioWrite cannot seek back).
        io.avio_write(b"CNTI")?;
        wb32(io, 5)?;
        io.avio_write(&[0, 1, 1, 0, 0])?; // class/type/code type/status/counts

        io.avio_write(b"OPDA")?;
        wb32(io, version.len() as u32)?;
        io.avio_write(version.as_bytes())?;

        io.avio_write(b"ATR\x00")?;
        wb32(io, 0)?; // patched by `patch`
        self.atrpos = io.avio_tell();
        io.avio_write(&[0, 0])?; // format type, sequence type
        // (channel << 7) | (format << 4) | rate
        io.avio_write(&[((self.stereo << 7) | (1 << 4) | rate) as u8])?;
        io.avio_write(&[0, 2, 2])?; // wave base bit, time base d, time base g

        io.avio_write(b"Atsq")?;
        wb32(io, 16)?;
        self.atsqpos = io.avio_tell();
        io.avio_write(&[0u8; 16])?; // filled by `patch`

        io.avio_write(b"Awa\x01")?;
        // ff_start_tag() writes the placeholder -1; mmf_write_trailer patches
        // it only on seekable output, so a pipe keeps 0xffffffff.
        wb32(io, 0xffff_ffff)?;
        self.awapos = io.avio_tell();

        // avpriv_set_pts_info(s->streams[0], 64, 1, sample_rate).
        avpriv_set_pts_info(&mut ctx.streams[0], 64, 1, sample_rate as u32);
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{
        AVMEDIA_TYPE_DATA, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_SUBRIP,
    };
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::{AVRational, AV_NOPTS_VALUE};

    fn wb32v(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }

    /// Minimal valid MMF: MMMD + CNTI + OPDA + two tracked chunks + payload.
    fn build_mmf_chunks(
        first_tag: [u8; 4],
        first_payload: &[u8],
        second_tag: [u8; 4],
        audio: &[u8],
    ) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(b"MMMD");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"CNTI");
        f.extend_from_slice(&wb32v(5));
        f.extend_from_slice(&[0, 1, 1, 0, 0]);
        f.extend_from_slice(b"OPDA");
        f.extend_from_slice(&wb32v(4));
        f.extend_from_slice(b"VN:x");
        f.extend_from_slice(&first_tag);
        f.extend_from_slice(&wb32v(first_payload.len() as u32));
        f.extend_from_slice(first_payload);
        f.extend_from_slice(&second_tag);
        f.extend_from_slice(&wb32v(audio.len() as u32));
        f.extend_from_slice(audio);
        f
    }

    /// ATR track chunk followed by `chunk` wave payload `audio`.
    fn build_mmf(params: u8, chunk: [u8; 4], audio: &[u8]) -> Vec<u8> {
        build_mmf_chunks(*b"ATR\x00", &[0, 0, params, 0, 2, 2], chunk, audio)
    }

    #[test]
    fn rates_table() {
        for (code, rate) in MMF_RATES.iter().enumerate() {
            assert_eq!(mmf_rate(code as i32), *rate);
            assert_eq!(mmf_rate_code(*rate), code as i32);
        }
        assert_eq!(mmf_rate(-1), -1);
        assert_eq!(mmf_rate(5), -1);
        assert_eq!(mmf_rate_code(48000), -1);
    }

    #[test]
    fn audio_frame_duration_uses_exact_bits() {
        // av_get_audio_frame_duration2() takes bits from
        // av_get_exact_bits_per_sample(ADPCM_YAMAHA) = 4; codecpar's
        // bits_per_coded_sample is not consulted for this codec.
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA);
        par.sample_rate = 8000;
        par.bits_per_coded_sample = 0;
        par.ch_layout = default_channel_layout(1);
        assert_eq!(audio_frame_duration(&par, 1024), 2048);
        par.ch_layout = default_channel_layout(2);
        assert_eq!(audio_frame_duration(&par, 1024), 1024);
        assert_eq!(audio_frame_duration(&par, 0), 0);
    }

    #[test]
    fn varlength_symbols() {
        let mut v = Vec::new();
        put_varlength(&mut v, 64);
        assert_eq!(v, [0x40]);
        v.clear();
        put_varlength(&mut v, 127);
        assert_eq!(v, [0x7f]);
        v.clear();
        put_varlength(&mut v, 128);
        assert_eq!(v, [0x80, 0x00]);
        v.clear();
        put_varlength(&mut v, 625);
        assert_eq!(v, [0x83, 0x71]);
    }

    #[test]
    fn varlength_boundaries_and_truncation() {
        let enc = |val: i32| {
            let mut v = Vec::new();
            put_varlength(&mut v, val);
            v
        };
        assert_eq!(enc(0), [0x00]);
        // 127 is the last one-byte symbol, 128 the first two-byte one.
        assert_eq!(enc(127), [0x7f]);
        assert_eq!(enc(128), [0x80, 0x00]);
        assert_eq!(enc(255), [0x80, 0x7f]);
        assert_eq!(enc(256), [0x81, 0x00]);
        assert_eq!(enc(0x3fff), [0xfe, 0x7f]);
        assert_eq!(enc(0x4000), [0xff, 0x00]);
        // Upstream only ever writes two bytes: the high bits of val - 128
        // beyond bit 13 are lost, so 16512 encodes exactly like 128 ...
        assert_eq!(enc(16512), [0x80, 0x00]);
        // ... and INT_MAX exactly like 0x3fff.
        assert_eq!(enc(i32::MAX), [0xfe, 0x7f]);
        // Negative values take the val < 128 path and truncate to u8.
        assert_eq!(enc(-1), [0xff]);
    }

    #[test]
    fn probe_scores() {
        let f = build_mmf(0x11, *b"Awa\x01", &[1, 2, 3, 4]);
        assert_eq!(MmfDemuxer::probe_bytes(&f), 100);
        assert_eq!(MmfDemuxer::probe_bytes(b"MMMD"), 0);
        let mut bad = f.clone();
        bad[8..12].copy_from_slice(b"OPDA");
        assert_eq!(MmfDemuxer::probe_bytes(&bad), 0);
    }

    #[test]
    fn header_and_packets() {
        let audio = vec![0x5au8; 5000];
        let f = build_mmf(0x11, *b"Awa\x01", &audio);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_YAMAHA);
        assert_eq!(st.codecpar.codec_tag, 0);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.ch_layout.mask, layout_masks::MONO);
        assert_eq!(st.codecpar.bits_per_coded_sample, 4);
        assert_eq!(st.codecpar.block_align, 0);
        assert_eq!(st.codecpar.bit_rate, 32000);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        // avpriv_set_pts_info(st, 64, 1, rate).
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        assert_eq!(st.duration, AV_NOPTS_VALUE);
        assert_eq!(st.metadata.len(), 0);
        // MAX_SIZE packetization.
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 4096);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 8192);
        assert_eq!(p.pos, AvioRead::avio_tell(&mut io) - 4096);
        assert_eq!(p.flags, pkt_flag::KEY);
        let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.data().len(), 904);
        assert_eq!(p2.pts, 8192);
        assert_eq!(p2.duration, 1808);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        // No native seek in upstream mmf.c: the trait's no-seek default.
        assert_eq!(d.read_seek(&mut ctx, &mut io, 0, false).unwrap_err(), -22);
    }

    #[test]
    fn all_rate_codes_in_header() {
        // The two raw fixtures cover rate codes 1, 2 and 4; the table itself is
        // exercised for every SMAF rate here.
        for (code, rate) in MMF_RATES.iter().enumerate() {
            let code = u8::try_from(code).unwrap();
            let f = build_mmf(0x10 | code, *b"Awa\x01", &[0u8; 8]);
            let mut d = MmfDemuxer::new();
            let mut ctx = AVFormatContext::new("t.mmf");
            let mut io = MemoryIo::from_slice(&f);
            d.read_header(&mut ctx, &mut io).unwrap();
            assert_eq!(ctx.streams[0].codecpar.sample_rate, *rate);
            assert_eq!(ctx.streams[0].time_base, AVRational::new(1, *rate));
            assert_eq!(ctx.streams[0].codecpar.bit_rate, i64::from(*rate) * 4);
        }
    }

    #[test]
    fn stereo_header() {
        let f = build_mmf(0x91, *b"Awa\x01", &[0u8; 8]);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.ch_layout.mask, layout_masks::STEREO);
        assert_eq!(st.codecpar.bit_rate, 32000); // sample_rate * 4, not * channels
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.duration, 8); // 8 bytes * 8 / (4 bits * 2 ch)
    }

    #[test]
    fn header_errors() {
        // MIDI-like MTR chunk where ATR is expected.
        let f = build_mmf_chunks(*b"MTR\x00", &[], *b"Awa\x01", &[]);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_PATCHWELCOME);

        // Unknown chunk where ATR is expected.
        let f = build_mmf_chunks(*b"XXXX", &[], *b"Awa\x01", &[]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_PATCHWELCOME);

        // Invalid rate code (5).
        let f = build_mmf(0x15, *b"Awa\x01", &[]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

        // Awa missing after ATR.
        let f = build_mmf(0x11, *b"BLAH", &[]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);

        // Wrong magic.
        let mut io = MemoryIo::from_slice(b"XXXX\0\0\0\0CNTI");
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn skipped_chunks_and_partial_tail() {
        // Atsq + AspI are skipped before Awa; data_end exceeds the real data
        // so the final packet is short.
        let mut f = Vec::new();
        f.extend_from_slice(b"MMMD");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"CNTI");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"OPDA");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"ATR\x00");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(&[0, 0, 0x11, 0, 2, 2]);
        f.extend_from_slice(b"Atsq");
        f.extend_from_slice(&wb32v(16));
        f.extend_from_slice(&[0u8; 16]);
        f.extend_from_slice(b"AspI");
        f.extend_from_slice(&wb32v(3));
        f.extend_from_slice(&[9, 9, 9]);
        f.extend_from_slice(b"Awa\x01");
        f.extend_from_slice(&wb32v(100)); // claims 100 bytes
        f.extend_from_slice(&[7u8; 10]); // only 10 present
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[7u8; 10]);
        assert_eq!(p.duration, 20);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    fn mux_ctx(codec_id: i32, rate: i32, channels: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("o.mmf");
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout = default_channel_layout(channels);
        ctx
    }

    #[test]
    fn mux_header_layout_and_patch() {
        let mut mux = MmfMuxer::new();
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 8000));
        let audio = vec![0x11u8; 1024];
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&audio)).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch(&mut bytes);
        assert_eq!(&bytes[0..4], b"MMMD");
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()), bytes.len() as u32 - 8);
        assert_eq!(&bytes[8..12], b"CNTI");
        assert_eq!(u32::from_be_bytes(bytes[12..16].try_into().unwrap()), 5);
        assert_eq!(&bytes[16..21], &[0, 1, 1, 0, 0]);
        assert_eq!(&bytes[21..25], b"OPDA");
        assert_eq!(&bytes[25..29], &wb32v(17));
        assert_eq!(&bytes[29..46], b"VN:Lavf63.16.100,");
        assert_eq!(&bytes[46..50], b"ATR\0");
        // ATR size patched to file_end - atrpos (upstream quirk).
        let atrpos = 54;
        assert_eq!(
            u32::from_be_bytes(bytes[50..54].try_into().unwrap()) as usize,
            bytes.len() - atrpos
        );
        assert_eq!(&bytes[54..60], &[0, 0, 0x11, 0, 2, 2]);
        assert_eq!(&bytes[60..64], b"Atsq");
        assert_eq!(&bytes[64..68], &wb32v(16));
        // Atsq: start 0, wavenum 1, gatetime = 1024*500/8000 = 64 twice, nop,
        // end of sequence, then zero padding.
        assert_eq!(&bytes[68..78], &[0, 1, 64, 64, 0xff, 0x00, 0, 0, 0, 0]);
        assert_eq!(&bytes[78..84], &[0u8; 6]);
        assert_eq!(&bytes[84..88], b"Awa\x01");
        assert_eq!(u32::from_be_bytes(bytes[88..92].try_into().unwrap()), 1024);
        assert_eq!(&bytes[92..], &audio);
    }

    #[test]
    fn mux_rate_and_stereo_checks() {
        let mut io = MemoryIo::new_writable();
        // Unsupported codec.
        let mut mux = MmfMuxer::new();
        let mut ctx = mux_ctx(AV_CODEC_ID_PCM_S16LE, 8000, 1);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        // Unsupported rate.
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 16000, 1);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        // Stereo is experimental.
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 2);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        mux.strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
        mux.write_header(&mut ctx, &mut io).unwrap();
        // The channel bit is set in the ATR params byte.
        let bytes = io.into_bytes();
        assert_eq!(bytes[54 + 2], 0x91);
    }

    #[test]
    fn mux_bitexact_version() {
        let mut mux = MmfMuxer::new();
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        ctx.flags |= flags::BITEXACT;
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[21..25], b"OPDA");
        assert_eq!(&bytes[25..29], &wb32v(8));
        assert_eq!(&bytes[29..37], b"VN:Lavf,");
    }

    #[test]
    fn patch_empty_buffer_is_safe() {
        let mux = MmfMuxer::new();
        let mut empty: [u8; 0] = [];
        mux.patch(&mut empty);
        let mut tiny = [0u8; 3];
        mux.patch(&mut tiny);
    }

    #[test]
    fn pts_info_sets_wrap_bits_64() {
        let f = build_mmf(0x11, *b"Awa\x01", &[0u8; 8]);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].pts_wrap_bits, 64);

        let mut mux = MmfMuxer::new();
        let mut mctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        assert_eq!(mctx.streams[0].pts_wrap_bits, 64);
        assert_eq!(mctx.streams[0].time_base, AVRational::new(1, 8000));
    }

    #[test]
    fn truncated_header_uses_eof_zero_reads() {
        // avio_rl32/avio_r8 return 0 at EOF, so a truncated file walks the
        // same branches as a zero-filled one.
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        // No chunk tag after the magic: tag 0 is neither MTR nor ATR.
        let mut io = MemoryIo::from_slice(b"MMMD\x00\x00\x00\x00");
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_PATCHWELCOME);

        // ATR cut after format/sequence: params reads 0 (rate code 0 = 4000)
        // and the missing Awa chunk is invalid data.
        let mut f = Vec::new();
        f.extend_from_slice(b"MMMD");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"ATR\x00");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(&[0, 0]);
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn short_read_sets_corrupt_flag() {
        // Awa claims 100 bytes but only 10 are present: av_get_packet keeps
        // AV_PKT_FLAG_CORRUPT on the short read (mmf.c does not clear it).
        let mut f = Vec::new();
        f.extend_from_slice(b"MMMD");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"CNTI");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(b"ATR\x00");
        f.extend_from_slice(&wb32v(0));
        f.extend_from_slice(&[0, 0, 0x11, 0, 2, 2]);
        f.extend_from_slice(b"Awa\x01");
        f.extend_from_slice(&wb32v(100));
        f.extend_from_slice(&[7u8; 10]);
        let mut d = MmfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.mmf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.flags, pkt_flag::KEY | pkt_flag::CORRUPT);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn mux_stream_constraints_match_init_muxer() {
        let write = |ctx: &mut AVFormatContext| {
            let mut mux = MmfMuxer::new();
            let mut io = MemoryIo::new_writable();
            mux.write_header(ctx, &mut io)
        };

        // Single ADPCM Yamaha audio stream: accepted.
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        assert!(write(&mut ctx).is_ok());

        // Two audio streams: "mmf muxer does not support more than one
        // stream of type audio".
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA);
        st.codecpar.sample_rate = 8000;
        assert_eq!(write(&mut ctx), Err(-22));

        // Wrong audio codec: "mmf muxer supports only codec adpcm_yamaha
        // for type audio".
        let mut ctx = mux_ctx(AV_CODEC_ID_PCM_S16LE, 8000, 1);
        assert_eq!(write(&mut ctx), Err(-22));

        // Video: "mmf muxer does not support any stream of type video".
        let mut ctx = AVFormatContext::new("o.mmf");
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(write(&mut ctx), Err(-22));

        // Subtitle: "mmf muxer does not support any stream of type subtitle".
        let mut ctx = AVFormatContext::new("o.mmf");
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SUBRIP);
        assert_eq!(write(&mut ctx), Err(-22));

        // Data streams have no default codec entry either.
        let mut ctx = AVFormatContext::new("o.mmf");
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE);
        assert_eq!(write(&mut ctx), Err(-22));

        // Any offending stream rejects the whole mux, not just stream 0.
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(write(&mut ctx), Err(-22));
    }

    #[test]
    fn mux_nonseekable_leaves_placeholders() {
        let mut mux = MmfMuxer::new();
        mux.pb_seekable = 0;
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0x11u8; 1024]))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        assert_eq!(&bytes[4..8], &[0, 0, 0, 0]); // MMMD size
        assert_eq!(&bytes[50..54], &[0, 0, 0, 0]); // ATR size
        assert_eq!(&bytes[64..68], &wb32v(16)); // static Atsq chunk size
        assert_eq!(&bytes[68..84], &[0u8; 16]); // Atsq payload
        assert_eq!(&bytes[88..92], &[0xff; 4]); // ff_start_tag placeholder
        mux.patch(&mut bytes);
        assert_eq!(&bytes[4..8], &[0, 0, 0, 0]);
        assert_eq!(&bytes[88..92], &[0xff; 4]);

        // The same buffer is patched once the output is seekable.
        mux.pb_seekable = AVIO_SEEKABLE_NORMAL;
        mux.patch(&mut bytes);
        assert_eq!(
            u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize,
            bytes.len() - 8
        );
        assert_eq!(u32::from_be_bytes(bytes[88..92].try_into().unwrap()), 1024);
    }

    #[test]
    fn atsq_sequence_events() {
        // "play wav" (0, wavenum 1, 64, 64), "nop" (ff 00), end of sequence.
        assert_eq!(
            atsq_sequence(0, 64),
            [0, 1, 64, 64, 0xff, 0x00, 0, 0, 0, 0]
        );
        // Two-byte varlength plus the stereo channel bit.
        assert_eq!(
            atsq_sequence(1, 640),
            [0, 0x41, 0x84, 0x00, 0x84, 0x00, 0xff, 0x00, 0, 0, 0, 0]
        );
        // Real ffmpeg 9.1 output for a 3 s stereo 8000 Hz file: size 24576,
        // 24576 * 500 / 8000 = 1536 = 0x8b 0x00 in varlength.
        assert_eq!(
            atsq_sequence(1, 1536),
            [0, 0x41, 0x8b, 0x00, 0x8b, 0x00, 0xff, 0x00, 0, 0, 0, 0]
        );
    }

    /// Mux with `write_trailer` + `patch`, or with the literal seekable
    /// `write_trailer_seekable`.
    fn mux_bytes(
        rate: i32,
        channels: i32,
        audio: &[u8],
        packets: usize,
        seekable_trailer: bool,
    ) -> Vec<u8> {
        let mut mux = MmfMuxer::new();
        if channels > 1 {
            mux.strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
        }
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, rate, channels);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for _ in 0..packets {
            mux.write_packet(&mut ctx, &mut io, &AVPacket::new(audio))
                .unwrap();
        }
        if seekable_trailer {
            mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
            io.into_bytes()
        } else {
            mux.write_trailer(&mut ctx, &mut io).unwrap();
            let mut bytes = io.into_bytes();
            mux.patch(&mut bytes);
            bytes
        }
    }

    #[test]
    fn seekable_trailer_matches_patch() {
        // 1- and 2-byte varlengths, mono/stereo and every rate class.
        for &(rate, channels, len, packets) in &[
            (8000, 1, 1024usize, 1usize),
            (8000, 1, 1024, 2),
            (8000, 2, 1024, 1),
            (44100, 1, 3072, 1),
            (4000, 1, 1024, 1),
            // gatetime = 10240 * 500 / 8000 = 640 -> two-byte varlength.
            (8000, 1, 10240, 1),
        ] {
            let audio = vec![0x11u8; len];
            let patched = mux_bytes(rate, channels, &audio, packets, false);
            let seekable = mux_bytes(rate, channels, &audio, packets, true);
            assert_eq!(
                seekable, patched,
                "rate {rate} ch {channels} len {len} pkts {packets}"
            );
        }
    }

    #[test]
    fn seekable_trailer_gated_on_seekable_output() {
        // A pipe output: the upstream `if (seekable & AVIO_SEEKABLE_NORMAL)`
        // block does not run, so every field keeps its placeholder.
        let mut mux = MmfMuxer::new();
        mux.pb_seekable = 0;
        let mut ctx = mux_ctx(AV_CODEC_ID_ADPCM_YAMAHA, 8000, 1);
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0x11u8; 1024]))
            .unwrap();
        mux.write_trailer_seekable(&mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[4..8], &[0, 0, 0, 0]); // MMMD size
        assert_eq!(&bytes[50..54], &[0, 0, 0, 0]); // ATR size
        assert_eq!(&bytes[68..84], &[0u8; 16]); // Atsq payload
        assert_eq!(&bytes[88..92], &[0xff; 4]); // Awa size placeholder
    }

    #[test]
    fn output_format_desc_matches_mmf_muxer() {
        let d = output_format_desc();
        assert_eq!(d.name, "mmf");
        assert_eq!(d.extensions, Some("mmf"));
        assert_eq!(d.mime_type, Some("application/vnd.smaf"));
        assert_eq!(d.video_codec, AV_CODEC_ID_NONE);
        assert_eq!(d.audio_codec, AV_CODEC_ID_ADPCM_YAMAHA);
        assert_eq!(d.subtitle_codec, AV_CODEC_ID_NONE);
        assert_eq!(
            MMF_MUXER_FLAGS_INTERNAL,
            FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS
        );
    }
}
