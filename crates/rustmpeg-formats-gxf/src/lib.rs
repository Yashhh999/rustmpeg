//! GXF / SMPTE 360M (General eXchange Format) demuxer & muxer - port of
//! `libavformat/gxf.c` (`gxf_probe`, `gxf_header`, `gxf_packet`, `gxf_seek`,
//! `gxf_read_timestamp`, `gxf_read_index`, `gxf_resync_media`, `get_sindex`,
//! `gxf_material_tags`, `gxf_track_tags`, `add_timecode_metadata`) and
//! `libavformat/gxfenc.c` (`gxf_write_header`, `gxf_write_packet`,
//! `gxf_write_trailer`, all the `gxf_write_*` helpers, `gxf_interleave_packet`,
//! `gxf_compare_field_nb`, `gxf_init_timecode`).
//!
//! Scope notes:
//! - Packet framing is the GXF 16-byte packet header (big-endian leader
//!   `00 00 00 00 01`, packet id, big-endian size, reserved, trailer
//!   `E1 E2`). Demuxed packet types: `0xBC` map, `0xBF` media, `0xFB` EOS,
//!   `0xFC` field-locator table (FLT), `0xFD` UMF. The muxer writes map, FLT,
//!   UMF, media and EOS packets exactly like `gxfenc.c`.
//! - Track mapping (`get_sindex`) is upstream's table: MJPEG, DV, MPEG-2,
//!   MPEG-1, PCM S24LE/S16LE (48 kHz mono), AC-3, H.264, DNxHD and `none`
//!   timecode/data tracks. `AVSTREAM_PARSE_HEADERS` (`need_parsing`) has no
//!   field on this repo's `AVStream`, so parsed-header behaviour (keyframe
//!   flags, parser-derived `pts`/`duration`/extradata) is *not* reproduced -
//!   the demuxer returns exactly what `gxf_packet` sets: `dts`, payload and
//!   `pos` (plus the DV `duration`). ffprobe's `pts`/`duration`/`K__` for
//!   MPEG video come from the MPEG parser, not from GXF.
//! - Media packet `pos` is the payload offset (after the 16-byte packet
//!   header, the 16-byte media preamble and any leading PCM samples
//!   `field_info` asks to skip), matching ffprobe 9.1's reported `pos`.
//! - A clean end of file yields `AVERROR_EOF`; a truncated or garbage tail
//!   makes `parse_packet_header` fail and yields `AVERROR_INVALIDDATA`, like
//!   upstream (whose `eof_reached` handling depends on the IO layer).
//! - `av_get_packet` semantics are kept for media payloads: a short read
//!   returns the bytes it got with `AV_PKT_FLAG_CORRUPT`, while a payload
//!   with nothing left to read returns the read error (`AVERROR_EOF` at end
//!   of file) instead of an empty packet.
//! - Container metadata (`AVFormatContext.metadata`) is used exactly like
//!   upstream: the demuxer sets "timecode" (from the material's timecode
//!   track aux data), "timecode_at_mark_in" and "timecode_at_mark_out" (from
//!   the UMF packet) via `add_timecode_metadata`; the muxer reads "timecode"
//!   from it (`av_dict_get(s->metadata, ...)`, falling back to the first
//!   video stream's metadata) and "creation_time" through a literal port of
//!   `ff_parse_creation_time_metadata` (`av_parse_time`, seconds).
//!   [`GxfDemuxer::timecode`], [`GxfDemuxer::timecode_at_mark_in`],
//!   [`GxfDemuxer::timecode_at_mark_out`] and [`GxfMuxer::timecode`] mirror
//!   those entries for callers that do not carry a context;
//!   [`GxfMuxer::creation_time`] is the parsed timestamp (seconds, 0 when no
//!   metadata key is present) used by the UMF material description.
//! - The FLT index is attached to stream 0 upstream (`AVStream.internal`).
//!   This repo's `AVStream` has no index storage, so [`GxfDemuxer`] keeps the
//!   same `AVIndexEntry` list itself ([`GxfIndexEntry`]) and uses it for
//!   `read_seek`.
//! - `gxf_read_timestamp` is an `AVInputFormat.read_timestamp` callback used
//!   by `avformat_find_stream_info`; the [`InputFormat`] trait has no such
//!   hook, so it is exposed as [`GxfDemuxer::read_timestamp`] instead (the
//!   same `gxf_resync_media` work `read_seek` uses).
//! - `read_seek` has no stream index in this repo's trait, so it delegates
//!   to [`GxfDemuxer::seek_stream`] with stream 0 (the only stream that ever
//!   gets index entries); `seek_stream` is `gxf_seek` including its
//!   `stream_index` argument (used only for that stream's `start_time`).
//!   `ts` is in the stream's time base, exactly like the `timestamp`
//!   argument of `gxf_seek` after `av_seek_frame` converted it.
//! - The muxer's output `AVIOContext` upstream is seekable and `gxfenc.c`
//!   rewrites the map/FLT/UMF packets in `gxf_write_trailer`. This repo's
//!   `AvioWrite` is forward-only, so (like the MMF/AU/AVI muxers) the
//!   rewrites are applied to the finished buffer by [`GxfMuxer::patch`]
//!   after `into_bytes()`; `write_trailer` itself only writes the EOS packet
//!   and flushes. All rewritten packets keep their original length.
//! - `MAT_SIZE` (estimated file size in KiB) is `avio_size(pb) / 1024` at the
//!   time the map packet is written. The file protocol sets a 256 KiB AVIO
//!   buffer for seekable output (`file.c: max_packet_size = 262144`), so
//!   nothing is flushed - and `avio_size` reports the on-disk file size, 0 -
//!   for outputs shorter than 256 KiB, while longer outputs report their
//!   final size. [`estimated_size`] ports that observable rule (verified
//!   against a 594816-byte GXF produced by ffmpeg 9.1, whose map packet
//!   carries `MAT_SIZE` 580; every checked-in fixture is below the
//!   threshold and carries 0).
//! - The muxer's custom `interleave_packet` (field-number ordered queue) is
//!   muxer-core behaviour that this crate's [`OutputFormat`] API does not
//!   expose: `write_packet` expects packets in the interleaved order and
//!   reproduces the per-stream timestamp overrides (`pkt_cnt * 2` for video,
//!   `pkt_cnt * GXF_SAMPLES_PER_FRAME` for audio) that `gxf_interleave_packet`
//!   applies before writing. [`GxfInterleaver`] ports that callback together
//!   with the `mux.c` packet queue it drains, for callers that start from
//!   un-ordered packets.
//! - The `pcm_rechunk` bitstream filter the muxer installs on PCM audio
//!   (`n=GXF_SAMPLES_PER_FRAME`, padding on) is ported as [`PcmRechunk`]
//!   with the `AVBSFContext` send/receive contract;
//!   [`GxfMuxer::audio_rechunker`] returns it configured like
//!   `gxf_write_header`. The muxer API has no BSF chain, so callers feed its
//!   output to `write_packet`; the audio media packet is then padded to
//!   `GXF_AUDIO_PACKET_SIZE` bytes exactly like `gxfenc.c`.
//! - `AVStream` here has no `need_parsing` or `priv_data` codec context;
//!   `avpriv_set_pts_info` is ported as its `av_reduce` + validity check plus
//!   the `pts_wrap_bits` assignment (32 for demuxed streams, 64 for muxed
//!   ones), so `time_base` and `pts_wrap_bits` are bit-exact (the
//!   `pts_wrap_reference`/`pts_wrap_behavior` fields it does not touch are
//!   not modelled).
//! - `AvioWrite` has no seekability flag, so [`GxfMuxer::pb_seekable`]
//!   (`AVIOContext.seekable`, default `AVIO_SEEKABLE_NORMAL`) models it:
//!   `write_header` rejects anything else with `AVERROR_PATCHWELCOME`,
//!   exactly like the `gxf` muxer's streamed-output check.
//!
//! ## Upstream coverage (release/9.1 audit)
//!
//! Line-by-line audit of `libavformat/gxf.c` and `libavformat/gxfenc.c` at
//! release/9.1. Every function is accounted for: "ported" means the upstream
//! behaviour is implemented, and the right column names the Rust item that
//! carries it (the scope notes above explain the modelling differences).
//!
//! ### `gxf.c` (demuxer)
//!
//! | upstream | status | this crate |
//! |---|---|---|
//! | `add_timecode_metadata` | ported | `add_timecode_metadata` |
//! | `parse_packet_header` | ported | `parse_packet_header` |
//! | `gxf_probe` | ported | `GxfDemuxer::probe_bytes` (`InputFormat::probe`) |
//! | `get_sindex` | ported | `get_sindex` |
//! | `gxf_material_tags` | ported | `gxf_material_tags` |
//! | `fps_tag2avr` | ported | `fps_tag2avr` |
//! | `fps_umf2avr` | ported | `fps_umf2avr` |
//! | `gxf_track_tags` | ported | `gxf_track_tags` |
//! | `gxf_read_index` | ported | `GxfDemuxer::read_index` (+ `add_index_entry`) |
//! | `gxf_header` | ported | `GxfDemuxer::read_header` |
//! | `gxf_resync_media` | ported | `GxfDemuxer::resync_media` |
//! | `gxf_packet` | ported | `GxfDemuxer::read_packet` |
//! | `gxf_seek` | ported | `GxfDemuxer::seek_stream` / `InputFormat::read_seek` |
//! | `gxf_read_timestamp` | ported | `GxfDemuxer::read_timestamp` |
//! | `ff_gxf_demuxer` | ported | `impl InputFormat for GxfDemuxer` |
//!
//! ### `gxfenc.c` (muxer)
//!
//! | upstream | status | this crate |
//! |---|---|---|
//! | `gxf_find_lines_index` | ported | `gxf_find_lines_index` |
//! | `gxf_write_padding` | ported | `BufWriter::fill` |
//! | `update_packet_size` | ported | `BufWriter::update_packet_size` |
//! | `update_size` | ported | `BufWriter::update_size` |
//! | `gxf_write_packet_header` | ported | `write_packet_header` |
//! | `gxf_write_mpeg_auxiliary` | ported | `GxfMuxer::write_mpeg_auxiliary` (+ `mpeg_gop_stats`) |
//! | `gxf_write_dv_auxiliary` | ported | `GxfMuxer::write_dv_auxiliary` |
//! | `gxf_write_timecode_auxiliary` | ported | `GxfMuxer::write_timecode_auxiliary` |
//! | `gxf_write_track_description` | ported | `GxfMuxer::write_track_description` |
//! | `gxf_write_material_data_section` | ported | `GxfMuxer::write_material_data_section` |
//! | `gxf_write_track_description_section` | ported | `GxfMuxer::write_track_description_section` |
//! | `gxf_write_map_packet` | ported | `GxfMuxer::build_map_packet` + [`GxfMuxer::patch`] |
//! | `gxf_write_flt_packet` | ported | `GxfMuxer::build_flt_packet` |
//! | `gxf_write_umf_material_description` | ported | `GxfMuxer::write_umf_material_description` |
//! | `gxf_write_umf_payload` | ported | `GxfMuxer::write_umf_payload` |
//! | `gxf_write_umf_track_description` | ported | `GxfMuxer::write_umf_track_description` |
//! | `gxf_write_umf_media_mpeg` | ported | `GxfMuxer::write_umf_media_mpeg` |
//! | `gxf_write_umf_media_timecode` | ported | `GxfMuxer::write_umf_media_timecode` |
//! | `gxf_write_umf_media_dv` | ported | `GxfMuxer::write_umf_media_dv` |
//! | `gxf_write_umf_media_audio` | ported | `GxfMuxer::write_umf_media_audio` |
//! | `gxf_write_umf_media_description` | ported | `GxfMuxer::write_umf_media_description` |
//! | `gxf_write_umf_packet` | ported | `GxfMuxer::write_umf_packet` |
//! | `gxf_init_timecode_track` | ported | `GxfMuxer::init_timecode_track` |
//! | `gxf_init_timecode` | ported | `GxfMuxer::init_timecode` (+ `sscanf_timecode`) |
//! | `gxf_write_header` | ported | `GxfMuxer::write_header` |
//! | `gxf_write_eos_packet` | ported | `GxfMuxer::write_trailer` |
//! | `gxf_write_trailer` | ported | `GxfMuxer::write_trailer` + [`GxfMuxer::patch`] |
//! | `gxf_deinit` | n/a | Rust `Drop` (the muxer owns its vectors) |
//! | `gxf_parse_mpeg_frame` | ported | `gxf_parse_mpeg_frame` |
//! | `gxf_write_media_preamble` | ported | `GxfMuxer::write_media_preamble` |
//! | `gxf_write_packet` | ported | `GxfMuxer::write_packet` |
//! | `gxf_compare_field_nb` | ported | [`GxfInterleaver::compare_field_nb`] |
//! | `gxf_interleave_packet` | ported | [`GxfInterleaver::interleave`] (+ `add_packet`, `per_dts`, `pop_head`) |
//! | `ff_gxf_muxer` | ported | `impl OutputFormat for GxfMuxer` + `output_format_desc` |
//!
//! The two files also rely on library code that is ported locally:
//! `avpriv_set_pts_info` (`set_pts_info`), `av_add_index_entry` /
//! `ff_index_search_timestamp` (`GxfDemuxer::add_index_entry` /
//! [`GxfDemuxer::index_search_timestamp`]), `ff_interleave_add_packet` /
//! `ff_interleave_packet_per_dts` / `ff_packet_list_get`
//! ([`GxfInterleaver`]), `ff_parse_creation_time_metadata`
//! (`parse_creation_time_metadata`), [`av_get_bits_per_sample`],
//! [`av_double2int`] and the `pcm_rechunk` bitstream filter ([`PcmRechunk`]).
//! `tests/oracle_gxf.rs` checks the result against real GXF files written by
//! ffmpeg 9.1 (byte-identical mux for every fixture).

#![forbid(unsafe_code)]
// C-width casts are intentional in this literal port (uint32_t/int truncation
// in packet fields, u64 positions stored in i64 AVIO offsets, ...).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::similar_names
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AC3, AV_CODEC_ID_DNXHD, AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_H264, AV_CODEC_ID_MJPEG,
    AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_ALAW,
    AV_CODEC_ID_PCM_F16LE, AV_CODEC_ID_PCM_F24LE, AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F32LE,
    AV_CODEC_ID_PCM_F64BE, AV_CODEC_ID_PCM_F64LE, AV_CODEC_ID_PCM_MULAW, AV_CODEC_ID_PCM_S16BE,
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S24DAUD, AV_CODEC_ID_PCM_S24LE,
    AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_S64BE, AV_CODEC_ID_PCM_S64LE,
    AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_SGA, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_PCM_VIDC,
    AV_CODEC_ID_SMPTE_2038, AV_CODEC_ID_VP8, AV_CODEC_ID_VP9, AVMEDIA_TYPE_ATTACHMENT,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_UNKNOWN,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite, AVIO_SEEKABLE_NORMAL};
use rustmpeg_format_core::context::{flags, AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_format_core::format::OutputFormatDesc;
use rustmpeg_util::intreadwrite::{
    av_rb16, av_rb32, av_rl32, av_rl64, av_wb16, av_wb24, av_wb32, av_wl16, av_wl32, av_wl64,
};
use rustmpeg_util::parseutils::av_parse_time;
use rustmpeg_util::{
    av_dict_get, av_dict_set, av_log2, av_reduce, av_rescale_q, av_rescale_q_rnd, av_rescale_rnd,
    AvRounding, AVDictionary, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `AV_PICTURE_TYPE_I` / `_P` / `_B` (avutil/avutil.h).
pub const AV_PICTURE_TYPE_I: i32 = 1;
pub const AV_PICTURE_TYPE_P: i32 = 2;
pub const AV_PICTURE_TYPE_B: i32 = 3;

/// GXF packet ids (`GXFPktType` in `libavformat/gxf.h`).
pub mod pkt_type {
    pub const MAP: u8 = 0xbc;
    pub const MEDIA: u8 = 0xbf;
    pub const EOS: u8 = 0xfb;
    pub const FLT: u8 = 0xfc;
    pub const UMF: u8 = 0xfd;
}

/// Material data tags (`GXFMatTag`).
pub mod mat_tag {
    pub const NAME: u8 = 0x40;
    pub const FIRST_FIELD: u8 = 0x41;
    pub const LAST_FIELD: u8 = 0x42;
    pub const MARK_IN: u8 = 0x43;
    pub const MARK_OUT: u8 = 0x44;
    pub const SIZE: u8 = 0x45;
}

/// Track description tags (`GXFTrackTag`).
pub mod track_tag {
    pub const NAME: u8 = 0x4c;
    pub const AUX: u8 = 0x4d;
    pub const VER: u8 = 0x4e;
    pub const MPG_AUX: u8 = 0x4f;
    pub const FPS: u8 = 0x50;
    pub const LINES: u8 = 0x51;
    pub const FPF: u8 = 0x52;
}

/// `frame_rate_tab[]` (`gxf.c`); index = fps tag value - 1.
pub const FRAME_RATE_TAB: [AVRational; 9] = [
    AVRational::new(60, 1),
    AVRational::new(60000, 1001),
    AVRational::new(50, 1),
    AVRational::new(30, 1),
    AVRational::new(30000, 1001),
    AVRational::new(25, 1),
    AVRational::new(24, 1),
    AVRational::new(24000, 1001),
    AVRational::new(0, 0),
];

/// `map[]` in `fps_umf2avr` (`gxf.c`).
pub const UMF_FPS_MAP: [AVRational; 5] = [
    AVRational::new(50, 1),
    AVRational::new(60000, 1001),
    AVRational::new(24, 1),
    AVRational::new(25, 1),
    AVRational::new(30000, 1001),
];

/// `gxf_lines_tab[]` (`(height, index)` pairs, `gxfenc.c`).
pub const GXF_LINES_TAB: [(i32, i32); 6] = [
    (480, 1),  // NTSC
    (512, 1),  // NTSC + VBI
    (576, 2),  // PAL
    (608, 2),  // PAL + VBI
    (1080, 4),
    (720, 6),
];

/// `gxf_media_types[]` (`(codec_id, media_type)` pairs, `gxfenc.c`).
pub const GXF_MEDIA_TYPES: &[(i32, u32)] = &[
    (AV_CODEC_ID_MJPEG, 3),      // NTSC
    (AV_CODEC_ID_MJPEG, 4),      // PAL
    (AV_CODEC_ID_PCM_S24LE, 9),  //
    (AV_CODEC_ID_PCM_S16LE, 10), //
    (AV_CODEC_ID_MPEG2VIDEO, 11), // NTSC
    (AV_CODEC_ID_MPEG2VIDEO, 12), // PAL
    (AV_CODEC_ID_DVVIDEO, 13),   // NTSC
    (AV_CODEC_ID_DVVIDEO, 14),   // PAL
    (AV_CODEC_ID_DVVIDEO, 15),   // 50M NTSC
    (AV_CODEC_ID_DVVIDEO, 16),   // 50M PAL
    (AV_CODEC_ID_AC3, 17),       //
    (AV_CODEC_ID_MPEG2VIDEO, 20), // MPEG HD
    (AV_CODEC_ID_MPEG1VIDEO, 22), // NTSC
    (AV_CODEC_ID_MPEG1VIDEO, 23), // PAL
];

/// `ff_codec_get_tag(gxf_media_types, codec_id)`: first matching tag, else 0.
#[must_use]
pub fn gxf_codec_get_tag(codec_id: i32) -> u32 {
    GXF_MEDIA_TYPES
        .iter()
        .find(|&&(id, _)| id == codec_id)
        .map_or(0, |&(_, tag)| tag)
}

/// `SERVER_PATH` (`gxfenc.c`).
pub const SERVER_PATH: &str = "EXT:/PDR/default/";
/// `ES_NAME_PATTERN` (`gxfenc.c`).
pub const ES_NAME_PATTERN: &str = "EXT:/PDR/default/ES.";

/// `GXF_SAMPLES_PER_FRAME` (`gxfenc.c`).
pub const GXF_SAMPLES_PER_FRAME: i32 = 32768;
/// `GXF_AUDIO_PACKET_SIZE` (`gxfenc.c`).
pub const GXF_AUDIO_PACKET_SIZE: i32 = 65536;

/// `IO_BUFFER_SIZE` the file protocol overrides for seekable output
/// (`file.c`: `max_packet_size = 262144`), which is what `avio_size()`
/// observes through `written_output_size` (see [`estimated_size`]).
pub const AVIO_OUTPUT_BUFFER_SIZE: i64 = 262144;

/// `avio_size(pb) / 1024` as observed at `gxf_write_map_packet` time for a
/// file-protocol output: 0 while the whole output still fits in the 256 KiB
/// AVIO buffer (nothing flushed, on-disk size 0), else the final size in KiB.
#[must_use]
pub fn estimated_size(final_len: i64) -> u32 {
    if final_len >= AVIO_OUTPUT_BUFFER_SIZE {
        (final_len / 1024) as u32
    } else {
        0
    }
}

/// `ff_gxf_muxer.p.extensions`.
pub const EXTENSIONS: &str = "gxf";

/// The `AVOutputFormat` lookup fields of `ff_gxf_muxer` (the local
/// [`OutputFormat`] trait carries no format metadata, so they live here).
#[must_use]
pub fn output_format_desc() -> OutputFormatDesc {
    OutputFormatDesc {
        name: "gxf",
        extensions: Some(EXTENSIONS),
        mime_type: None,
        flags: 0,
        video_codec: AV_CODEC_ID_MPEG2VIDEO,
        audio_codec: AV_CODEC_ID_PCM_S16LE,
        subtitle_codec: AV_CODEC_ID_NONE,
    }
}

/// `GXF_TIMECODE(c, d, h, m, s, f)`.
#[must_use]
pub fn gxf_timecode(color: i32, drop: i32, h: i64, m: i64, s: i64, f: i64) -> u32 {
    (i64::from(color) << 30
        | i64::from(drop) << 29
        | (h & 0xff) << 24
        | (m & 0xff) << 16
        | (s & 0xff) << 8
        | (f & 0xff)) as u32
}

/// `av_double2int` (`libavutil/intfloat.h`): the IEEE-754 bit pattern of a
/// double, used for the UMF sound-level fields.
#[must_use]
pub fn av_double2int(f: f64) -> u64 {
    f.to_bits()
}

// ------------------------------------------------------------------ AVIO glue
//
// The `avio_r*` byte readers return 0 at EOF; `avio_skip` is `avio_seek` by a
// relative offset (negative offsets seek backwards when the input allows it).

fn read_lenient(io: &mut dyn AvioRead, buf: &mut [u8]) {
    let mut off = 0usize;
    while off < buf.len() {
        match io.avio_read(&mut buf[off..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => off += n,
        }
    }
}

fn r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    read_lenient(io, &mut b);
    b[0]
}

fn rb16(io: &mut dyn AvioRead) -> u16 {
    let mut b = [0u8; 2];
    read_lenient(io, &mut b);
    av_rb16(&b)
}

fn rb32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rb32(&b)
}

fn rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rl32(&b)
}

fn rl64(io: &mut dyn AvioRead) -> u64 {
    let mut b = [0u8; 8];
    read_lenient(io, &mut b);
    av_rl64(&b)
}

fn skip(io: &mut dyn AvioRead, n: i64) {
    if n == 0 {
        return;
    }
    let pos = io.avio_tell();
    let target = pos.saturating_add(n);
    if io.avio_seek(target, 0).is_err() && n > 0 {
        // Non-seekable input: read and discard the requested bytes.
        let mut left = n;
        let mut buf = [0u8; 4096];
        while left > 0 {
            let want = left.min(buf.len() as i64) as usize;
            match io.avio_read(&mut buf[..want]) {
                Ok(0) | Err(_) => break,
                Ok(k) => left -= k as i64,
            }
        }
    }
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, num, den)`: `av_reduce` bounded by
/// `INT_MAX`, ignoring invalid time bases; on success the stream time base
/// and `pts_wrap_bits` are set (`avctx->pkt_timebase` has no local analogue).
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, pts_num: i32, pts_den: i32) {
    let (num, den, _) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
    st.pts_wrap_bits = pts_wrap_bits;
}

/// `av_get_bits_per_sample` (libavcodec/utils.c) for the codecs this crate
/// meets: the GXF demuxer calls it for PCM S24LE / PCM S16LE, and the
/// `pcm_rechunk` port calls it for every PCM codec that filter accepts
/// (`av_get_exact_bits_per_sample`; none of them are ADPCM, so the extra
/// switch cases of the C function cannot trigger).
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_SGA
        | AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S16LE => 16,
        AV_CODEC_ID_PCM_S24DAUD | AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S24LE => 24,
        AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F24LE
        | AV_CODEC_ID_PCM_F16LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

// -------------------------------------------------------------------- demuxer

/// `struct gxf_stream_info`: state shared between the map parser and the
/// packet reader (upstream `AVFormatContext.priv_data`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxfStreamInfo {
    pub first_field: i64,
    pub last_field: i64,
    pub frames_per_second: AVRational,
    pub fields_per_frame: i32,
    pub track_aux_data: i64,
}

impl Default for GxfStreamInfo {
    fn default() -> Self {
        // Upstream is calloc'ed; the fields are re-initialised by
        // gxf_material_tags()/gxf_track_tags() before use.
        Self {
            first_field: AV_NOPTS_VALUE,
            last_field: AV_NOPTS_VALUE,
            frames_per_second: AVRational::new(0, 1),
            fields_per_frame: 0,
            track_aux_data: 0,
        }
    }
}

/// One `AVIndexEntry` of stream 0's FLT-built index (`(pos, timestamp)` plus
/// the `flags` field the search honours).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxfIndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub flags: i32,
}

/// `AVINDEX_KEYFRAME` / `AVINDEX_DISCARD_FRAME` (avformat.h).
const AVINDEX_KEYFRAME: i32 = 0x0001;
const AVINDEX_DISCARD_FRAME: i32 = 0x0004;

/// `AVSEEK_FLAG_*` used by `gxf_seek`.
const AVSEEK_FLAG_BACKWARD: i32 = 1;
const AVSEEK_FLAG_ANY: i32 = 4;

/// `parse_packet_header`: returns `(type, length)` where length excludes the
/// 16-byte packet header, or `None` when the header is missing/invalid.
fn parse_packet_header(io: &mut dyn AvioRead) -> Option<(u8, i32)> {
    if rb32(io) != 0 {
        return None;
    }
    if r8(io) != 1 {
        return None;
    }
    let pkt_type = r8(io);
    let mut length = rb32(io) as i32;
    if (length >> 24) != 0 || length < 16 {
        return None;
    }
    length -= 16;
    if rb32(io) != 0 {
        return None;
    }
    if r8(io) != 0xe1 {
        return None;
    }
    if r8(io) != 0xe2 {
        return None;
    }
    Some((pkt_type, length))
}

/// `fps_tag2avr`: fps tag value to AVRational (out of range maps to the
/// unknown entry, like upstream).
#[must_use]
pub fn fps_tag2avr(fps: i32) -> AVRational {
    let fps = if !(1..=9).contains(&fps) { 9 } else { fps };
    FRAME_RATE_TAB[(fps - 1) as usize]
}

/// `fps_umf2avr`: UMF attribute flags to AVRational.
#[must_use]
pub fn fps_umf2avr(flags: u32) -> AVRational {
    let idx = av_log2((flags & 0x7c0) >> 6);
    UMF_FPS_MAP[idx as usize]
}

/// `add_timecode_metadata`: format a GXF timecode word. Returns `None` when
/// the timecode is invalid (bit 31 set), like upstream's `return 0` without
/// setting the dictionary entry.
#[must_use]
pub fn add_timecode_metadata(timecode: u32, fields_per_frame: i32) -> Option<String> {
    let field = timecode & 0xff;
    let frame = if fields_per_frame != 0 {
        field / fields_per_frame as u32
    } else {
        field
    };
    let second = (timecode >> 8) & 0xff;
    let minute = (timecode >> 16) & 0xff;
    let hour = (timecode >> 24) & 0x1f;
    let drop = (timecode >> 29) & 1;
    if timecode >> 31 != 0 {
        return None;
    }
    let sep = if drop != 0 { ';' } else { ':' };
    Some(format!("{hour:02}:{minute:02}:{second:02}{sep}{frame:02}"))
}

/// `gxf_material_tags`: consumes tags from the material data section,
/// updating `len` to the number of unread bytes.
fn gxf_material_tags(io: &mut dyn AvioRead, len: &mut i32, si: &mut GxfStreamInfo) {
    si.first_field = AV_NOPTS_VALUE;
    si.last_field = AV_NOPTS_VALUE;
    while *len >= 2 {
        let tag = r8(io);
        let tlen = i32::from(r8(io));
        *len -= 2;
        if tlen > *len {
            return;
        }
        *len -= tlen;
        if tlen == 4 {
            let value = rb32(io);
            if tag == mat_tag::FIRST_FIELD {
                si.first_field = i64::from(value);
            } else if tag == mat_tag::LAST_FIELD {
                si.last_field = i64::from(value);
            }
        } else {
            skip(io, i64::from(tlen));
        }
    }
}

/// `gxf_track_tags`: consumes tags from one track description.
fn gxf_track_tags(io: &mut dyn AvioRead, len: &mut i32, si: &mut GxfStreamInfo) {
    si.frames_per_second = AVRational::new(0, 0);
    si.fields_per_frame = 0;
    si.track_aux_data = 0x8000_0000;
    while *len >= 2 {
        let tag = r8(io);
        let tlen = i32::from(r8(io));
        *len -= 2;
        if tlen > *len {
            return;
        }
        *len -= tlen;
        if tlen == 4 {
            let value = rb32(io);
            if tag == track_tag::FPS {
                si.frames_per_second = fps_tag2avr(value as i32);
            } else if tag == track_tag::FPF && (value == 1 || value == 2) {
                si.fields_per_frame = value as i32;
            }
        } else if tlen == 8 && tag == track_tag::AUX {
            si.track_aux_data = rl64(io) as i64;
        } else {
            skip(io, i64::from(tlen));
        }
    }
}

/// `get_sindex`: find the stream with `id`, creating it (with upstream's
/// codec mapping for `format`) when absent. Returns the stream index.
fn get_sindex(ctx: &mut AVFormatContext, id: i32, format: i32) -> i32 {
    if let Some(i) = ctx.streams.iter().position(|st| st.id == id) {
        return i as i32;
    }
    let idx = ctx.streams.len() as i32;
    let st = ctx.new_stream();
    st.id = id;
    let par = &mut st.codecpar;
    match format {
        3 | 4 => {
            par.codec_type = AVMEDIA_TYPE_VIDEO;
            par.codec_id = AV_CODEC_ID_MJPEG;
        }
        13 | 14 | 15 | 16 | 25 => {
            par.codec_type = AVMEDIA_TYPE_VIDEO;
            par.codec_id = AV_CODEC_ID_DVVIDEO;
        }
        11 | 12 | 20 => {
            par.codec_type = AVMEDIA_TYPE_VIDEO;
            par.codec_id = AV_CODEC_ID_MPEG2VIDEO;
        }
        22 | 23 => {
            par.codec_type = AVMEDIA_TYPE_VIDEO;
            par.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        }
        9 => {
            par.codec_type = AVMEDIA_TYPE_AUDIO;
            par.codec_id = AV_CODEC_ID_PCM_S24LE;
            par.ch_layout = ChannelLayout::from_mask(0x4); // AV_CHANNEL_LAYOUT_MONO
            par.sample_rate = 48000;
            par.bit_rate = 3 * 1 * 48000 * 8;
            par.block_align = 3 * 1;
            par.bits_per_coded_sample = 24;
        }
        10 => {
            par.codec_type = AVMEDIA_TYPE_AUDIO;
            par.codec_id = AV_CODEC_ID_PCM_S16LE;
            par.ch_layout = ChannelLayout::from_mask(0x4); // AV_CHANNEL_LAYOUT_MONO
            par.sample_rate = 48000;
            par.bit_rate = 2 * 1 * 48000 * 8;
            par.block_align = 2 * 1;
            par.bits_per_coded_sample = 16;
        }
        17 => {
            par.codec_type = AVMEDIA_TYPE_AUDIO;
            par.codec_id = AV_CODEC_ID_AC3;
            par.ch_layout = ChannelLayout::from_mask(0x3); // AV_CHANNEL_LAYOUT_STEREO
            par.sample_rate = 48000;
        }
        26 | 29 => {
            // AVCi50 / AVCi100 (AVC Intra), AVCHD
            par.codec_type = AVMEDIA_TYPE_VIDEO;
            par.codec_id = AV_CODEC_ID_H264;
        }
        7 | 8 | 24 => {
            // timecode tracks
            par.codec_type = AVMEDIA_TYPE_DATA;
            par.codec_id = AV_CODEC_ID_NONE;
        }
        30 => {
            par.codec_type = AVMEDIA_TYPE_VIDEO;
            par.codec_id = AV_CODEC_ID_DNXHD;
        }
        _ => {
            par.codec_type = AVMEDIA_TYPE_UNKNOWN;
            par.codec_id = AV_CODEC_ID_NONE;
        }
    }
    idx
}

/// GXF demuxer state: `priv_data` (`struct gxf_stream_info`), stream 0's FLT
/// index, and mirrors of the container metadata entries.
#[derive(Debug, Default)]
pub struct GxfDemuxer {
    pub si: GxfStreamInfo,
    index: Vec<GxfIndexEntry>,
    /// Mirror of the `"timecode"` metadata entry (material timecode track
    /// aux data); `None` when upstream's `add_timecode_metadata` would not
    /// set it.
    pub timecode: Option<String>,
    /// Mirror of the `"timecode_at_mark_in"` metadata entry (UMF packet).
    pub timecode_at_mark_in: Option<String>,
    /// Mirror of the `"timecode_at_mark_out"` metadata entry (UMF packet).
    pub timecode_at_mark_out: Option<String>,
}

impl GxfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `gxf_probe`: a map packet header at the start of the file.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        const STARTCODE: [u8; 6] = [0, 0, 0, 0, 1, pkt_type::MAP];
        const ENDCODE: [u8; 6] = [0, 0, 0, 0, 0xe1, 0xe2];
        if data.len() >= 16 && data[..6] == STARTCODE && data[10..16] == ENDCODE {
            return AVPROBE_SCORE_MAX;
        }
        0
    }

    /// FLT index entries accumulated so far (stream 0 upstream).
    #[must_use]
    pub fn index_entries(&self) -> &[GxfIndexEntry] {
        &self.index
    }

    /// `gxf_read_index`: read the FLT packet body into the index.
    fn read_index(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        mut pkt_len: i32,
    ) {
        if pkt_len < 8 {
            return;
        }
        let fields_per_map = rl32(io);
        let mut map_cnt = rl32(io);
        pkt_len -= 8;
        if ctx.flags & flags::IGNIDX != 0 || ctx.streams.is_empty() {
            skip(io, i64::from(pkt_len));
            return;
        }
        if map_cnt > 1000 {
            map_cnt = 1000;
        }
        if pkt_len < 4 * map_cnt as i32 {
            skip(io, i64::from(pkt_len));
            return;
        }
        pkt_len -= 4 * map_cnt as i32;
        self.add_index_entry(0, 0, 0, 0, 0);
        for i in 0..map_cnt {
            let pos = u64::from(rl32(io)).wrapping_mul(1024);
            self.add_index_entry(
                pos as i64,
                i64::from(i) * i64::from(fields_per_map) + 1,
                0,
                0,
                0,
            );
        }
        skip(io, i64::from(pkt_len));
    }

    /// `av_add_index_entry` (+ `ff_index_search_timestamp` for the insert
    /// position). `size` is validated like upstream; `distance` (the C
    /// entry's `min_distance`) has no consumer in GXF, which always passes 0,
    /// so it is not stored. The return value is the entry index or
    /// `AVERROR(EINVAL)`.
    fn add_index_entry(&mut self, pos: i64, timestamp: i64, size: i32, _distance: i32, flags: i32) -> i32 {
        if timestamp == AV_NOPTS_VALUE {
            return -22; // AVERROR(EINVAL)
        }
        if size < 0 || size > 0x3fff_ffff {
            return -22; // AVERROR(EINVAL)
        }
        // ff_wrap_timestamp is a no-op for GXF (pts_wrap_behavior stays
        // AV_PTS_WRAP_IGNORE).
        let mut index = self.index_search_timestamp(timestamp, AVSEEK_FLAG_ANY);
        if index < 0 {
            index = self.index.len() as i32;
            self.index.push(GxfIndexEntry { pos, timestamp, flags });
            return index;
        }
        let ie = &mut self.index[index as usize];
        if ie.timestamp != timestamp {
            if ie.timestamp <= timestamp {
                return -22; // AVERROR(EINVAL)
            }
            self.index.insert(
                index as usize,
                GxfIndexEntry { pos, timestamp, flags },
            );
        } else {
            // `min_distance`/`size` have no consumer in the GXF demuxer, so
            // only pos/flags are tracked (GXF always passes distance 0).
            ie.pos = pos;
            ie.flags = flags;
        }
        index
    }

    /// `ff_index_search_timestamp` (entries never carry DISCARD/KEYFRAME in
    /// GXF, but the full algorithm is kept).
    #[must_use]
    pub fn index_search_timestamp(&self, wanted_timestamp: i64, flags: i32) -> i32 {
        let entries = &self.index;
        let nb_entries = entries.len() as i32;
        let mut a: i32 = -1;
        let mut b: i32 = nb_entries;

        // Optimize appending index entries at the end.
        if b > 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
            a = b - 1;
        }

        while b - a > 1 {
            let mut m = (a + b) >> 1;
            // Search for the next non-discarded packet.
            while entries[m as usize].flags & AVINDEX_DISCARD_FRAME != 0
                && m < b
                && m < nb_entries - 1
            {
                m += 1;
                if m == b && entries[m as usize].timestamp >= wanted_timestamp {
                    m = b - 1;
                    break;
                }
            }
            let timestamp = entries[m as usize].timestamp;
            if timestamp >= wanted_timestamp {
                b = m;
            }
            if timestamp <= wanted_timestamp {
                a = m;
            }
        }
        let mut m = if flags & AVSEEK_FLAG_BACKWARD != 0 { a } else { b };
        if flags & AVSEEK_FLAG_ANY == 0 {
            while m >= 0
                && m < nb_entries
                && entries[m as usize].flags & AVINDEX_KEYFRAME == 0
            {
                m += if flags & AVSEEK_FLAG_BACKWARD != 0 { -1 } else { 1 };
            }
        }
        if m == nb_entries { -1 } else { m }
    }

    /// `gxf_resync_media`: scan for the next media packet matching
    /// `track` (-1 = any) and `timestamp` (-1 = any, else at least it).
    /// Returns the field number of the packet found (`AV_NOPTS_VALUE` if
    /// none), leaving the IO at the start of its preamble.
    fn resync_media(
        &self,
        io: &mut dyn AvioRead,
        max_interval: u64,
        track: i32,
        timestamp: i64,
    ) -> i64 {
        let mut max_interval = max_interval;
        let mut tmp = rb32(io);
        let mut last_found_pos: i64 = 0;
        let mut cur_timestamp: i64 = AV_NOPTS_VALUE;

        // READ_ONE(): bounded byte shift-in, bailing out at the interval end
        // or EOF.
        macro_rules! read_one {
            () => {{
                let left = max_interval;
                max_interval = max_interval.wrapping_sub(1);
                if left == 0 || io.avio_eof() {
                    return {
                        if last_found_pos != 0 {
                            let _ = io.avio_seek(last_found_pos, 0);
                        }
                        cur_timestamp
                    };
                }
                tmp = (tmp << 8) | u32::from(r8(io));
            }};
        }

        'start: loop {
            while tmp != 0 {
                read_one!();
            }
            read_one!();
            if tmp != 1 {
                continue 'start;
            }
            let last_pos = io.avio_tell();
            if io.avio_seek(last_pos - 5, 0).is_err() {
                break 'start;
            }
            let Some((pkt_type, _len)) = parse_packet_header(io) else {
                if io.avio_seek(last_pos, 0).is_err() {
                    break 'start;
                }
                continue 'start;
            };
            if pkt_type != pkt_type::MEDIA {
                if io.avio_seek(last_pos, 0).is_err() {
                    break 'start;
                }
                continue 'start;
            }
            let _ = r8(io);
            let cur_track = r8(io);
            cur_timestamp = i64::from(rb32(io));
            last_found_pos = io.avio_tell() - 16 - 6;
            if (track >= 0 && track != i32::from(cur_track))
                || (timestamp >= 0 && timestamp > cur_timestamp)
            {
                if io.avio_seek(last_pos, 0).is_ok() {
                    continue 'start;
                }
            }
            break 'start;
        }
        if last_found_pos != 0 {
            let _ = io.avio_seek(last_found_pos, 0);
        }
        cur_timestamp
    }

    /// `gxf_read_timestamp` (`AVInputFormat.read_timestamp`, used by
    /// `avformat_find_stream_info`): seek to `pos`, then resync on the next
    /// media packet. Returns the packet's field number (`AV_NOPTS_VALUE`
    /// when none was found) and the new IO position (`avio_tell`, i.e. the
    /// start of the media packet when one was found), the `pos` pointer
    /// upstream updates.
    ///
    /// Upstream's `stream_index` argument is unused, so it is not part of
    /// this signature. `pos_limit - pos` bounds the search; a negative
    /// difference wraps to a huge `uint64_t` exactly like the C argument.
    pub fn read_timestamp(&self, io: &mut dyn AvioRead, pos: i64, pos_limit: i64) -> (i64, i64) {
        if io.avio_seek(pos, 0).is_err() {
            return (AV_NOPTS_VALUE, pos);
        }
        let max_interval = pos_limit.wrapping_sub(pos) as u64;
        (self.resync_media(io, max_interval, -1, -1), io.avio_tell())
    }
}

impl InputFormat for GxfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "gxf"
    }

    fn long_name(&self) -> &'static str {
        "GXF (General eXchange Format)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = self.name().to_string();
        ctx.format_long_name = self.long_name().to_string();
        // gxf_header: a missing/invalid map packet is a *successful* return
        // upstream (the file just yields no streams).
        let Some((pkt_type, len)) = parse_packet_header(io) else {
            return Ok(());
        };
        if pkt_type != pkt_type::MAP {
            return Ok(());
        }
        let mut map_len = len - 2;
        if r8(io) != 0x0e0 || r8(io) != 0xff {
            return Ok(());
        }
        map_len -= 2;
        let mut len = i32::from(rb16(io));
        if len > map_len {
            return Ok(());
        }
        map_len -= len;
        gxf_material_tags(io, &mut len, &mut self.si);
        skip(io, i64::from(len));
        map_len -= 2;
        len = i32::from(rb16(io));
        if len > map_len {
            return Ok(());
        }
        map_len -= len;

        let mut main_timebase = AVRational::new(0, 0);
        while len > 0 {
            len -= 4;
            let mut track_type = i32::from(r8(io));
            let mut track_id = i32::from(r8(io));
            let mut track_len = i32::from(rb16(io));
            len -= track_len;
            if track_type & 0x80 == 0 {
                continue;
            }
            track_type &= 0x7f;
            if track_id & 0xc0 != 0xc0 {
                continue;
            }
            track_id &= 0x3f;
            gxf_track_tags(io, &mut track_len, &mut self.si);
            // check for timecode tracks
            if track_type == 7 || track_type == 8 || track_type == 24 {
                let tc = add_timecode_metadata(
                    self.si.track_aux_data as u32,
                    self.si.fields_per_frame,
                );
                if let Some(tc) = tc {
                    av_dict_set(&mut ctx.metadata, Some("timecode"), Some(&tc), 0);
                    self.timecode = Some(tc);
                }
            }
            skip(io, i64::from(track_len));

            let idx = get_sindex(ctx, track_id, track_type);
            if idx < 0 {
                continue;
            }
            if main_timebase.num == 0 || main_timebase.den == 0 {
                main_timebase.num = self.si.frames_per_second.den;
                main_timebase.den = self.si.frames_per_second.num * 2;
            }
            let st = &mut ctx.streams[idx as usize];
            st.start_time = self.si.first_field;
            if self.si.first_field != AV_NOPTS_VALUE && self.si.last_field != AV_NOPTS_VALUE {
                st.duration = self.si.last_field - self.si.first_field;
            }
        }
        if map_len != 0 {
            skip(io, i64::from(map_len));
        }
        let Some((mut pkt_type, mut len)) = parse_packet_header(io) else {
            return Err(AVERROR_INVALIDDATA);
        };
        if pkt_type == pkt_type::FLT {
            self.read_index(ctx, io, len);
            let Some((t, l)) = parse_packet_header(io) else {
                return Err(AVERROR_INVALIDDATA);
            };
            pkt_type = t;
            len = l;
        }
        if pkt_type == pkt_type::UMF {
            if len >= 0x39 {
                len -= 0x39;
                skip(io, 5); // preamble
                skip(io, 0x30); // payload description
                let fps = fps_umf2avr(rl32(io));
                if main_timebase.num == 0 || main_timebase.den == 0 {
                    // No FPS track tag: the UMF fps tag is the best guess.
                    main_timebase.num = fps.den;
                    main_timebase.den = fps.num * 2;
                }
                if len >= 0x18 {
                    len -= 0x18;
                    skip(io, 0x10);
                    let mark_in = add_timecode_metadata(rl32(io), self.si.fields_per_frame);
                    let mark_out = add_timecode_metadata(rl32(io), self.si.fields_per_frame);
                    if let Some(tc) = &mark_in {
                        av_dict_set(
                            &mut ctx.metadata,
                            Some("timecode_at_mark_in"),
                            Some(tc),
                            0,
                        );
                    }
                    if let Some(tc) = &mark_out {
                        av_dict_set(
                            &mut ctx.metadata,
                            Some("timecode_at_mark_out"),
                            Some(tc),
                            0,
                        );
                    }
                    self.timecode_at_mark_in = mark_in;
                    self.timecode_at_mark_out = mark_out;
                }
            }
        }
        skip(io, i64::from(len));

        // set a fallback value, 60000/1001 is specified for audio-only files
        // so use that regardless of why we do not know the video frame rate.
        if main_timebase.num == 0 || main_timebase.den == 0 {
            main_timebase = AVRational::new(1001, 60000);
        }
        for st in &mut ctx.streams {
            set_pts_info(st, 32, main_timebase.num, main_timebase.den);
        }
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // gxf_packet
        while !io.avio_eof() {
            let Some((pkt_type, mut pkt_len)) = parse_packet_header(io) else {
                return Err(AVERROR_INVALIDDATA);
            };
            if pkt_type == pkt_type::FLT {
                self.read_index(ctx, io, pkt_len);
                continue;
            }
            if pkt_type != pkt_type::MEDIA {
                skip(io, i64::from(pkt_len));
                continue;
            }
            if pkt_len < 16 {
                // invalid media packet length
                continue;
            }
            pkt_len -= 16;
            let track_type = i32::from(r8(io));
            let track_id = i32::from(r8(io));
            let stream_index = get_sindex(ctx, track_id, track_type);
            if stream_index < 0 {
                return Err(stream_index);
            }
            let field_nr = rb32(io);
            let field_info = rb32(io);
            let _timeline_field = rb32(io);
            let _pkt_flags = r8(io);
            let _reserved = r8(io);
            let codec_id = ctx.streams[stream_index as usize].codecpar.codec_id;
            let mut trailing_skip = 0i32;
            if codec_id == AV_CODEC_ID_PCM_S24LE || codec_id == AV_CODEC_ID_PCM_S16LE {
                let first = (field_info >> 16) as i32;
                let last = (field_info & 0xffff) as i32;
                let bps = av_get_bits_per_sample(codec_id) >> 3;
                if first <= last && last * bps <= pkt_len {
                    skip(io, i64::from(first * bps));
                    trailing_skip = pkt_len - last * bps;
                    pkt_len = (last - first) * bps;
                }
                // else: "invalid first and last sample values" - the full
                // packet is read unchanged, like upstream.
            }
            let pos = io.avio_tell();
            let mut data = vec![0u8; pkt_len.max(0) as usize];
            let mut filled = 0usize;
            let mut read_err = None;
            while filled < data.len() {
                match io.avio_read(&mut data[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) => {
                        read_err = Some(e);
                        break;
                    }
                }
            }
            let corrupt = filled < data.len();
            data.truncate(filled);
            if trailing_skip > 0 {
                skip(io, i64::from(trailing_skip));
            }
            // av_get_packet: a short read keeps the bytes it got (flagged
            // AV_PKT_FLAG_CORRUPT), but when it read nothing at all the packet
            // is unref'ed and the read error (AVERROR_EOF at end of file) is
            // returned - gxf_packet returns it too.
            if corrupt && data.is_empty() {
                return Err(read_err.unwrap_or(AVERROR_EOF));
            }
            let mut pkt = AVPacket::new(&data);
            pkt.pos = pos;
            pkt.stream_index = stream_index;
            pkt.dts = i64::from(field_nr);
            pkt.time_base = ctx.streams[stream_index as usize].time_base;
            if corrupt {
                pkt.flags |= rustmpeg_util::pkt_flag::CORRUPT;
            }
            // set duration manually for DV or else lavf misdetects the frame rate
            if codec_id == AV_CODEC_ID_DVVIDEO {
                pkt.duration = i64::from(self.si.fields_per_frame);
            }
            return Ok(pkt);
        }
        Err(AVERROR_EOF)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // gxf_seek (AVSEEK_FLAG_BYTE is handled by av_seek_frame before the
        // demuxer's read_seek is reached, so it never arrives here). The
        // trait carries no stream index; upstream's `stream_index` is only
        // used for its `start_time`, so 0 is used here and callers that know
        // the target stream can call [`GxfDemuxer::seek_stream`] directly.
        self.seek_stream(ctx, io, 0, ts)
    }
}

impl GxfDemuxer {
    /// `gxf_seek(s, stream_index, timestamp, flags)` with the stream index
    /// the [`InputFormat::read_seek`] trait does not carry. `timestamp` is in
    /// `stream_index`'s time base (what `av_seek_frame` passes after
    /// rescaling); upstream ignores `flags` (the index search always uses
    /// `AVSEEK_FLAG_ANY | AVSEEK_FLAG_BACKWARD`). An out-of-range stream index
    /// returns `AVERROR(EINVAL)` instead of indexing out of bounds.
    ///
    /// # Errors
    ///
    /// `AVERROR(EINVAL)` for an unknown stream index, the IO error when the
    /// seek fails, or -1 when no index entry / media packet close enough to
    /// `timestamp` is found (upstream's `return -1`).
    pub fn seek_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: usize,
        timestamp: i64,
    ) -> Result<(), i32> {
        // gxf_seek
        if stream_index >= ctx.streams.len() {
            return Err(-22); // AVERROR(EINVAL)
        }
        let start_time = ctx.streams[stream_index].start_time;
        let mut timestamp = timestamp;
        if timestamp < start_time {
            timestamp = start_time;
        }
        // `timestamp - start_time` overflows in C when start_time is
        // AV_NOPTS_VALUE; wrapping matches the two's-complement result.
        let idx = self.index_search_timestamp(
            timestamp.wrapping_sub(start_time),
            AVSEEK_FLAG_ANY | AVSEEK_FLAG_BACKWARD,
        );
        if idx < 0 {
            return Err(-1);
        }
        let pos = self.index[idx as usize].pos;
        let mut maxlen: u64 = 100 * 1024 * 1024;
        if (idx as usize) < self.index.len().saturating_sub(2) {
            maxlen = (self.index[idx as usize + 2].pos - pos) as u64;
        }
        maxlen = maxlen.max(200 * 1024);
        io.avio_seek(pos, 0)?;
        let found = self.resync_media(io, maxlen, -1, timestamp);
        // `FFABS(found - timestamp)`: wraps like C when found is
        // AV_NOPTS_VALUE (no packet matched).
        if found.wrapping_sub(timestamp).wrapping_abs() > 4 {
            return Err(-1);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------- muxer

/// `GXFTimecode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GxfTimecode {
    pub hh: i32,
    pub mm: i32,
    pub ss: i32,
    pub ff: i32,
    pub color: i32,
    pub drop: i32,
}

/// `GXFStreamContext`: per-track muxer state.
#[derive(Debug, Clone, Default)]
pub struct GxfStreamContext {
    pub pkt_cnt: i64,
    pub track_type: u32,
    pub sample_size: u32,
    pub sample_rate: u32,
    pub media_type: u16,
    pub media_info: u16,
    pub frame_rate_index: i32,
    pub lines_index: i32,
    pub fields: i32,
    pub iframes: i32,
    pub pframes: i32,
    pub bframes: i32,
    pub p_per_gop: i32,
    pub b_per_i_or_p: i32,
    pub first_gop_closed: i32,
    pub order: u32,
    // Codec parameters captured at write_header for the deferred patch.
    pub codec_id: i32,
    pub codec_type: i32,
    pub bit_rate: i64,
    pub height: i32,
    pub format: i32,
}

/// A tiny seekable in-memory AVIOContext for building one packet at a time
/// (the muxer's `AvioWrite` is forward-only, so packet sizes are back-patched
/// here before the packet is emitted).
#[derive(Debug, Default)]
struct BufWriter {
    data: Vec<u8>,
    pos: usize,
}

impl BufWriter {
    fn new() -> Self {
        Self::default()
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }

    fn write(&mut self, bytes: &[u8]) {
        if self.pos > self.data.len() {
            self.data.resize(self.pos, 0);
        }
        let end = self.pos + bytes.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.pos..end].copy_from_slice(bytes);
        self.pos = end;
    }

    fn w8(&mut self, v: u8) {
        self.write(&[v]);
    }

    fn wb16(&mut self, v: u16) {
        let mut b = [0u8; 2];
        av_wb16(&mut b, v);
        self.write(&b);
    }

    fn wb24(&mut self, v: u32) {
        let mut b = [0u8; 3];
        av_wb24(&mut b, v);
        self.write(&b);
    }

    fn wb32(&mut self, v: u32) {
        let mut b = [0u8; 4];
        av_wb32(&mut b, v);
        self.write(&b);
    }

    fn wl16(&mut self, v: u16) {
        let mut b = [0u8; 2];
        av_wl16(&mut b, v);
        self.write(&b);
    }

    fn wl32(&mut self, v: u32) {
        let mut b = [0u8; 4];
        av_wl32(&mut b, v);
        self.write(&b);
    }

    fn wl64(&mut self, v: u64) {
        let mut b = [0u8; 8];
        av_wl64(&mut b, v);
        self.write(&b);
    }

    /// `ffio_fill(pb, 0, count)` - a non-positive count writes nothing.
    fn fill(&mut self, count: i64) {
        if count > 0 {
            self.write(&vec![0u8; count as usize]);
        }
    }

    /// `update_size`: back-patch a 16-bit section length.
    fn update_size(&mut self, pos: usize) -> i64 {
        let curpos = self.tell();
        self.seek(pos);
        self.wb16((curpos - pos - 2) as u16);
        self.seek(curpos);
        (curpos - pos) as i64
    }

    /// `update_packet_size`: pad to 4 bytes, then back-patch the 32-bit size at
    /// `pos + 6`.
    fn update_packet_size(&mut self, pos: usize) -> i64 {
        let mut size = (self.tell() - pos) as i32;
        if size % 4 != 0 {
            self.fill(i64::from(4 - size % 4));
            size = (self.tell() - pos) as i32;
        }
        let curpos = self.tell();
        self.seek(pos + 6);
        self.wb32(size as u32);
        self.seek(curpos);
        (curpos - pos) as i64
    }
}

/// `gxf_write_packet_header`.
fn write_packet_header(w: &mut BufWriter, pkt_type: u8) {
    w.wb32(0); // packet leader for synchro
    w.w8(1);
    w.w8(pkt_type);
    w.wb32(0); // size
    w.wb32(0); // reserved
    w.w8(0xE1); // trailer 1
    w.w8(0xE2); // trailer 2
}

/// `gxf_find_lines_index`: height to `gxf_lines_tab` index, `None` if absent.
#[must_use]
pub fn gxf_find_lines_index(height: i32) -> Option<i32> {
    GXF_LINES_TAB
        .iter()
        .find(|&&(h, _)| h == height)
        .map(|&(_, index)| index)
}

/// `gxf_parse_mpeg_frame`: picture type of the first picture header and,
/// the first time it is called with `first_gop_closed == -1`, the GOP closed
/// flag from the first GOP header.
fn gxf_parse_mpeg_frame(sc: &mut GxfStreamContext, buf: &[u8]) -> i32 {
    let size = buf.len() as isize;
    let mut c: u32 = u32::MAX;
    let mut i: isize = 0;
    while i < size - 4 && c != 0x100 {
        c = (c << 8) + u32::from(buf[i as usize]);
        if c == 0x1B8 && sc.first_gop_closed == -1 {
            sc.first_gop_closed = i32::from((buf[i as usize + 4] >> 6) & 1);
        }
        i += 1;
    }
    if i + 1 < size {
        (i32::from(buf[(i + 1) as usize]) >> 3) & 7
    } else {
        0
    }
}

/// The `GXFContext` fields the map/FLT/UMF builders need.
#[derive(Debug, Clone, Copy, Default)]
struct UmfLayout {
    track_offset: u32,
    track_size: u16,
    media_offset: u32,
    media_size: u16,
    length: u32,
}

/// GXF muxer state (`GXFContext` plus recorded file offsets for the
/// deferred trailer patches).
#[derive(Debug)]
pub struct GxfMuxer {
    pub nb_fields: u32,
    pub audio_tracks: u16,
    pub mpeg_tracks: u16,
    pub umf_start_offset: u32,
    pub umf_track_offset: u32,
    pub umf_media_offset: u32,
    pub umf_length: u32,
    pub umf_track_size: u16,
    pub umf_media_size: u16,
    pub time_base: AVRational,
    pub flags: i32,
    pub timecode_track: GxfStreamContext,
    /// Offsets of media packets / 1024, in write order (starts after the
    /// 2nd video field upstream - here every video packet is appended).
    pub flt_entries: Vec<u32>,
    /// File offsets of every map packet written.
    pub map_offsets: Vec<i64>,
    pub packet_count: u32,
    pub tc: GxfTimecode,
    pub streams: Vec<GxfStreamContext>,
    /// Fallback for the container metadata "timecode" entry: consulted when
    /// `AVFormatContext.metadata` lacks it, before the video stream metadata
    /// (upstream's second source).
    pub timecode: Option<String>,
    /// Parsed `creation_time` in seconds: the metadata value when present
    /// (`ff_parse_creation_time_metadata`), else the value the caller set.
    pub creation_time: i64,
    /// `AVIOContext.seekable` (`AVIO_SEEKABLE_*`). `gxf_write_header`
    /// rejects output that is not `AVIO_SEEKABLE_NORMAL` with
    /// `AVERROR_PATCHWELCOME`; the local `AvioWrite` has no seekability flag,
    /// so callers model a pipe by setting this to 0. Defaults to
    /// `AVIO_SEEKABLE_NORMAL` (a regular file).
    pub pb_seekable: i32,
    flt_pos: i64,
    umf_pos: i64,
    filename: String,
}

impl Default for GxfMuxer {
    fn default() -> Self {
        Self {
            nb_fields: 0,
            audio_tracks: 0,
            mpeg_tracks: 0,
            umf_start_offset: 0,
            umf_track_offset: 0,
            umf_media_offset: 0,
            umf_length: 0,
            umf_track_size: 0,
            umf_media_size: 0,
            time_base: AVRational::new(0, 0),
            flags: 0,
            timecode_track: GxfStreamContext::default(),
            flt_entries: Vec::new(),
            map_offsets: Vec::new(),
            packet_count: 0,
            tc: GxfTimecode::default(),
            streams: Vec::new(),
            timecode: None,
            creation_time: 0,
            pb_seekable: AVIO_SEEKABLE_NORMAL,
            flt_pos: 0,
            umf_pos: 0,
            filename: String::new(),
        }
    }
}

impl GxfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The `pcm_rechunk` bitstream filter `gxf_write_header` installs on
    /// every PCM audio stream (`n=GXF_SAMPLES_PER_FRAME`, padding on),
    /// initialized for `par`. Feed its output to [`GxfMuxer::write_packet`];
    /// without it a short audio packet is padded to `GXF_AUDIO_PACKET_SIZE`
    /// individually instead of being re-chunked first.
    pub fn audio_rechunker(par: &AVCodecParameters) -> Result<PcmRechunk, i32> {
        let mut bsf = PcmRechunk::new();
        bsf.nb_out_samples = GXF_SAMPLES_PER_FRAME;
        bsf.init(par)?;
        Ok(bsf)
    }

    /// Regenerate and copy the map/FLT/UMF packets into the finished output
    /// buffer - the in-place equivalent of the rewrites `gxf_write_trailer`
    /// performs by seeking. Call it after `into_bytes()`.
    pub fn patch(&self, buf: &mut [u8]) {
        let map = self.build_map_packet(buf.len() as i64);
        for &off in &self.map_offsets {
            copy_region(buf, off, &map);
        }
        let flt = self.build_flt_packet();
        copy_region(buf, self.flt_pos, &flt);
        let umf = self.build_umf_packet();
        copy_region(buf, self.umf_pos, &umf);
    }

    /// Regenerate the map packet and lengths recorded so far (dev/test
    /// introspection: what [`Self::patch`] will write).
    #[must_use]
    pub fn map_packet(&self, final_len: i64) -> Vec<u8> {
        self.build_map_packet(final_len)
    }

    #[must_use]
    pub fn flt_packet(&self) -> Vec<u8> {
        self.build_flt_packet()
    }

    #[must_use]
    pub fn umf_packet(&self) -> Vec<u8> {
        self.build_umf_packet()
    }

    /// `gxf_init_timecode_track`.
    fn init_timecode_track(&mut self, video: Option<GxfStreamContext>) {
        let Some(vsc) = video else {
            return;
        };
        let sc = &mut self.timecode_track;
        sc.media_type = if vsc.sample_rate == 60 { 7 } else { 8 };
        sc.sample_rate = vsc.sample_rate;
        sc.media_info = (u16::from(b'T') << 8) | u16::from(b'0');
        sc.track_type = 3;
        sc.frame_rate_index = vsc.frame_rate_index;
        sc.lines_index = vsc.lines_index;
        sc.sample_size = 16;
        sc.fields = vsc.fields;
    }

    /// `gxf_init_timecode`: parse `hh:mm:ss[:;.]ff`.
    fn init_timecode(tc: &mut GxfTimecode, tcstr: &str, fields: i32) -> Result<(), i32> {
        // sscanf(tcstr, "%d:%d:%d%c%d", ...) == 5
        let Some((hh, mm, ss, c, ff)) = sscanf_timecode(tcstr) else {
            return Err(-22); // AVERROR(EINVAL): unparsable timecode
        };
        // The C range checks compare against unsigned bounds, so negative
        // values are rejected as well.
        if !(0..=31).contains(&hh)
            || !(0..=255).contains(&mm)
            || !(0..=255).contains(&ss)
            || !(0..=(255 >> i32::from(fields == 2))).contains(&ff)
        {
            return Err(-22); // AVERROR(EINVAL)
        }
        tc.hh = hh;
        tc.mm = mm;
        tc.ss = ss;
        tc.ff = ff;
        tc.color = 0;
        tc.drop = i32::from(c != ':');
        if fields == 2 {
            tc.ff *= 2;
        }
        Ok(())
    }

    /// `gxf_write_material_data_section`.
    fn write_material_data_section(&self, w: &mut BufWriter, size_hint: i64) -> i64 {
        let pos = w.tell();
        w.wb16(0); // size

        // name
        let filename = self.filename.as_str();
        w.w8(mat_tag::NAME);
        w.w8((SERVER_PATH.len() + filename.len() + 1) as u8);
        w.write(SERVER_PATH.as_bytes());
        w.write(filename.as_bytes());
        w.w8(0);

        // first field
        w.w8(mat_tag::FIRST_FIELD);
        w.w8(4);
        w.wb32(0);

        // last field
        w.w8(mat_tag::LAST_FIELD);
        w.w8(4);
        w.wb32(self.nb_fields);

        // reserved
        w.w8(mat_tag::MARK_IN);
        w.w8(4);
        w.wb32(0);

        w.w8(mat_tag::MARK_OUT);
        w.w8(4);
        w.wb32(self.nb_fields);

        // estimated size
        w.w8(mat_tag::SIZE);
        w.w8(4);
        w.wb32(estimated_size(size_hint));

        w.update_size(pos)
    }

    /// The (p_per_gop, b_per_i_or_p) values `gxf_write_mpeg_auxiliary`
    /// computes (kept pure so the map and UMF builders agree without the
    /// C code's in-place mutation).
    fn mpeg_gop_stats(&self, sc: &GxfStreamContext) -> (i32, i32) {
        let mut p_per_gop = sc.p_per_gop;
        let mut b_per_i_or_p = sc.b_per_i_or_p;
        if sc.iframes != 0 {
            p_per_gop = sc.pframes / sc.iframes;
            if sc.pframes % sc.iframes != 0 {
                p_per_gop += 1;
            }
            if sc.pframes != 0 {
                b_per_i_or_p = sc.bframes / sc.pframes;
                if sc.bframes % sc.pframes != 0 {
                    b_per_i_or_p += 1;
                }
            }
            p_per_gop = p_per_gop.min(9); // ensure value won't take more than one char
            b_per_i_or_p = b_per_i_or_p.min(9);
        }
        (p_per_gop, b_per_i_or_p)
    }

    /// `gxf_write_mpeg_auxiliary`.
    fn write_mpeg_auxiliary(&self, w: &mut BufWriter, sc: &GxfStreamContext) {
        let starting_line = match sc.height {
            512 | 608 => 7,  // VBI
            480 => 20,       //
            _ => 23,         // default PAL
        };
        let (p_per_gop, b_per_i_or_p) = self.mpeg_gop_stats(sc);
        let buf = format!(
            "Ver 1\nBr {:.6}\nIpg 1\nPpi {p_per_gop}\nBpiop {b_per_i_or_p}\nPix 0\nCf {}\nCg {}\nSl {starting_line}\nnl16 {}\nVi 1\nf1 1\n",
            sc.bit_rate as f32 as f64,
            if sc.format == rustmpeg_util::AV_PIX_FMT_YUV422P { 2 } else { 1 },
            i32::from(sc.first_gop_closed == 1),
            (sc.height + 15) / 16,
        );
        w.w8(track_tag::MPG_AUX);
        w.w8((buf.len() + 1) as u8);
        w.write(buf.as_bytes());
        w.w8(0);
    }

    /// `gxf_write_dv_auxiliary`.
    fn write_dv_auxiliary(w: &mut BufWriter, sc: &GxfStreamContext) {
        let mut track_aux_data: i64 = 0;
        if sc.format == rustmpeg_util::AV_PIX_FMT_YUV420P {
            track_aux_data |= 0x01; // marks stream as DVCAM instead of DVPRO
        }
        track_aux_data |= 0x4000_0000; // aux data is valid
        w.w8(track_tag::AUX);
        w.w8(8);
        w.wl64(track_aux_data as u64);
    }

    /// `gxf_write_timecode_auxiliary`.
    fn write_timecode_auxiliary(&self, w: &mut BufWriter) {
        let timecode = gxf_timecode(
            self.tc.color,
            self.tc.drop,
            i64::from(self.tc.hh),
            i64::from(self.tc.mm),
            i64::from(self.tc.ss),
            i64::from(self.tc.ff),
        );
        w.w8(track_tag::AUX);
        w.w8(8);
        w.wl32(timecode);
        w.wl32(0); // reserved
    }

    /// `gxf_write_track_description`.
    fn write_track_description(
        &self,
        w: &mut BufWriter,
        sc: &GxfStreamContext,
        index: usize,
    ) -> i64 {
        // track description section
        w.w8((sc.media_type + 0x80) as u8);
        w.w8((index + 0xC0) as u8);

        let pos = w.tell();
        w.wb16(0); // size

        // media file name
        w.w8(track_tag::NAME);
        w.w8((ES_NAME_PATTERN.len() + 3) as u8);
        w.write(ES_NAME_PATTERN.as_bytes());
        w.wb16(sc.media_info);
        w.w8(0);

        match sc.track_type {
            3 => self.write_timecode_auxiliary(w),
            4 | 9 => self.write_mpeg_auxiliary(w, sc),
            5 | 6 => Self::write_dv_auxiliary(w, sc),
            _ => {
                w.w8(track_tag::AUX);
                w.w8(8);
                w.wl64(0);
            }
        }

        // file system version
        w.w8(track_tag::VER);
        w.w8(4);
        w.wb32(0);

        // frame rate
        w.w8(track_tag::FPS);
        w.w8(4);
        w.wb32(sc.frame_rate_index as u32);

        // lines per frame
        w.w8(track_tag::LINES);
        w.w8(4);
        w.wb32(sc.lines_index as u32);

        // fields per frame
        w.w8(track_tag::FPF);
        w.w8(4);
        w.wb32(sc.fields as u32);

        w.update_size(pos)
    }

    /// `gxf_write_track_description_section`.
    fn write_track_description_section(&self, w: &mut BufWriter) -> i64 {
        let pos = w.tell();
        w.wb16(0); // size
        for (i, sc) in self.streams.iter().enumerate() {
            self.write_track_description(w, sc, i);
        }
        self.write_track_description(w, &self.timecode_track, self.streams.len());
        w.update_size(pos)
    }

    /// `gxf_write_map_packet` content (the `rewrite` variant is
    /// [`Self::patch`]).
    fn build_map_packet(&self, size_hint: i64) -> Vec<u8> {
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::MAP);
        // preamble
        w.w8(0xE0); // version
        w.w8(0xFF); // reserved
        self.write_material_data_section(&mut w, size_hint);
        self.write_track_description_section(&mut w);
        w.update_packet_size(0);
        w.data
    }

    /// `gxf_write_flt_packet`.
    fn build_flt_packet(&self) -> Vec<u8> {
        let mut w = BufWriter::new();
        // uint32_t arithmetic upstream: (nb_fields + 1) wraps.
        let fields_per_flt = self.nb_fields.wrapping_add(1) / 1000 + 1;
        let flt_entries = self.nb_fields / fields_per_flt;
        let mut i: u32 = 0;
        write_packet_header(&mut w, pkt_type::FLT);
        w.wl32(fields_per_flt); // number of fields
        w.wl32(flt_entries); // number of active flt entries
        if !self.flt_entries.is_empty() {
            while i < flt_entries {
                let idx = ((u64::from(i) * u64::from(fields_per_flt)) >> 1) as usize;
                w.wl32(self.flt_entries.get(idx).copied().unwrap_or(0));
                i += 1;
            }
        }
        // ffio_fill(pb, 0, (1000 - i) * 4): a non-positive count writes nothing.
        w.fill(i64::from(1000u32.saturating_sub(i)) * 4);
        w.update_packet_size(0);
        w.data
    }

    /// `gxf_write_umf_payload`. The fields are the *previous* call's values,
    /// exactly like upstream (the packet written by `write_header` contains
    /// zeros; the trailer rewrite contains the recomputed ones).
    #[allow(clippy::unused_self)]
    fn write_umf_payload(
        &self,
        w: &mut BufWriter,
        prev: UmfLayout,
        nb_streams: usize,
    ) {
        w.wl32(prev.length); // total length of the umf data
        w.wl32(3); // version
        w.wl32((nb_streams + 1) as u32);
        w.wl32(prev.track_offset); // umf track section offset
        w.wl32(u32::from(prev.track_size));
        w.wl32((nb_streams + 1) as u32);
        w.wl32(prev.media_offset);
        w.wl32(u32::from(prev.media_size));
        w.wl32(prev.length); // user data offset
        w.wl32(0); // user data size
        w.wl32(0); // reserved
        w.wl32(0); // reserved
    }

    /// `gxf_write_umf_material_description`.
    fn write_umf_material_description(&self, w: &mut BufWriter) {
        let timecode_base: u64 = if self.time_base.den == 60000 { 60 } else { 50 };
        let timestamp = self.creation_time;
        let tc = &self.tc;

        let timecode_in = gxf_timecode(
            tc.color,
            tc.drop,
            i64::from(tc.hh),
            i64::from(tc.mm),
            i64::from(tc.ss),
            i64::from(tc.ff),
        );

        // Upstream sums `uint32_t nb_fields` and the int timecode terms in
        // unsigned 32-bit arithmetic and only then widens the result.
        let tc_fields = i64::from(tc.hh) * (timecode_base as i64 * 3600)
            + i64::from(tc.mm) * (timecode_base as i64 * 60)
            + i64::from(tc.ss) * timecode_base as i64
            + i64::from(tc.ff);
        let nb_fields = u64::from(self.nb_fields.wrapping_add(tc_fields as u32));

        let timecode_out = gxf_timecode(
            tc.color,
            tc.drop,
            (nb_fields / (timecode_base * 3600) % 24) as i64,
            (nb_fields / (timecode_base * 60) % 60) as i64,
            (nb_fields / timecode_base % 60) as i64,
            (nb_fields % timecode_base) as i64,
        );

        w.wl32(self.flags as u32);
        w.wl32(self.nb_fields); // length of the longest track
        w.wl32(self.nb_fields); // length of the shortest track
        w.wl32(0); // mark in
        w.wl32(self.nb_fields); // mark out
        w.wl32(timecode_in); // timecode mark in
        w.wl32(timecode_out); // timecode mark out
        w.wl64(timestamp as u64); // modification time
        w.wl64(timestamp as u64); // creation time
        w.wl16(0); // reserved
        w.wl16(0); // reserved
        w.wl16(self.audio_tracks);
        w.wl16(1); // timecode track count
        w.wl16(0); // reserved
        w.wl16(self.mpeg_tracks);
    }

    /// `gxf_write_umf_track_description`.
    fn write_umf_track_description(&self, w: &mut BufWriter, umf_start_offset: u32) -> (u32, u16) {
        let pos = w.tell();
        let offset = pos as u32 - umf_start_offset;
        for sc in &self.streams {
            w.wl16(sc.media_info);
            w.wl16(1);
        }
        w.wl16(self.timecode_track.media_info);
        w.wl16(1);
        (offset, (w.tell() - pos) as u16)
    }

    /// `gxf_write_umf_media_mpeg`.
    fn write_umf_media_mpeg(&self, w: &mut BufWriter, sc: &GxfStreamContext) {
        w.wl32(if sc.format == rustmpeg_util::AV_PIX_FMT_YUV422P {
            2
        } else {
            1 // default to 420
        });
        w.wl32(u32::from(sc.first_gop_closed == 1));
        w.wl32(3); // top = 1, bottom = 2, frame = 3, unknown = 0
        w.wl32(1); // I picture per GOP
        let (p_per_gop, b_per_i_or_p) = self.mpeg_gop_stats(sc);
        w.wl32(p_per_gop as u32);
        w.wl32(b_per_i_or_p as u32);
        w.wl32(match sc.codec_id {
            AV_CODEC_ID_MPEG2VIDEO => 2,
            AV_CODEC_ID_MPEG1VIDEO => 1,
            _ => 0,
        });
        w.wl32(0); // reserved
    }

    /// `gxf_write_umf_media_timecode`.
    fn write_umf_media_timecode(&self, w: &mut BufWriter) {
        w.wl32(self.tc.drop as u32); // drop frame
        w.fill(7 * 4); // reserved
    }

    /// `gxf_write_umf_media_dv`.
    fn write_umf_media_dv(w: &mut BufWriter, sc: &GxfStreamContext) {
        let dv_umf_data = if sc.format == rustmpeg_util::AV_PIX_FMT_YUV420P {
            0x20 // marks as DVCAM instead of DVPRO
        } else {
            0
        };
        w.wl32(dv_umf_data);
        w.fill(7 * 4);
    }

    /// `gxf_write_umf_media_audio`: `av_double2int(1)` sound levels.
    #[allow(clippy::unused_self)]
    fn write_umf_media_audio(&self, w: &mut BufWriter) {
        let one = av_double2int(1.0);
        w.wl64(one); // sound level to begin to
        w.wl64(one); // sound level to begin to
        w.wl32(0); // number of fields over which to ramp up sound level
        w.wl32(0); // number of fields over which to ramp down sound level
        w.wl32(0); // reserved
        w.wl32(0); // reserved
    }

    /// `gxf_write_umf_media_description`.
    fn write_umf_media_description(&self, w: &mut BufWriter, umf_start_offset: u32) -> (u32, u16) {
        let pos = w.tell();
        let offset = pos as u32 - umf_start_offset;
        for i in 0..=self.streams.len() {
            let is_tc = i == self.streams.len();
            let sc = if is_tc {
                &self.timecode_track
            } else {
                &self.streams[i]
            };
            let startpos = w.tell();
            w.wl16(0); // length
            w.wl16(sc.media_info);
            w.wl16(0); // reserved
            w.wl16(0); // reserved
            w.wl32(self.nb_fields);
            w.wl32(0); // attributes rw, ro
            w.wl32(0); // mark in
            w.wl32(self.nb_fields); // mark out
            w.write(ES_NAME_PATTERN.as_bytes());
            w.wb16(sc.media_info);
            w.fill((88 - (ES_NAME_PATTERN.len() + 2)) as i64);
            w.wl32(sc.track_type);
            w.wl32(sc.sample_rate);
            w.wl32(sc.sample_size);
            w.wl32(0); // reserved

            if is_tc {
                self.write_umf_media_timecode(w);
            } else {
                match sc.codec_id {
                    AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => self.write_umf_media_mpeg(w, sc),
                    AV_CODEC_ID_PCM_S16LE => self.write_umf_media_audio(w),
                    AV_CODEC_ID_DVVIDEO => Self::write_umf_media_dv(w, sc),
                    _ => {}
                }
            }

            let curpos = w.tell();
            w.seek(startpos);
            w.wl16((curpos - startpos) as u16);
            w.seek(curpos);
        }
        (offset, (w.tell() - pos) as u16)
    }

    /// `gxf_write_umf_packet`. Returns the offsets/sizes it computed (which
    /// upstream stores in `GXFContext`, then reuses in the trailer rewrite).
    fn write_umf_packet(&self, w: &mut BufWriter, prev: UmfLayout) -> UmfLayout {
        write_packet_header(w, pkt_type::UMF);
        // preamble
        w.w8(3); // first and last (only) packet
        w.wb32(prev.length); // data length

        let umf_start_offset = w.tell() as u32;
        self.write_umf_payload(w, prev, self.streams.len());
        self.write_umf_material_description(w);
        let (track_offset, track_size) = self.write_umf_track_description(w, umf_start_offset);
        let (media_offset, media_size) = self.write_umf_media_description(w, umf_start_offset);
        let length = w.tell() as u32 - umf_start_offset;
        w.update_packet_size(0);
        UmfLayout {
            track_offset,
            track_size,
            media_offset,
            media_size,
            length,
        }
    }

    /// Regenerate the UMF packet with the stored layout (patch path).
    fn build_umf_packet(&self) -> Vec<u8> {
        let mut w = BufWriter::new();
        let prev = UmfLayout {
            track_offset: self.umf_track_offset,
            track_size: self.umf_track_size,
            media_offset: self.umf_media_offset,
            media_size: self.umf_media_size,
            length: self.umf_length,
        };
        let _ = self.write_umf_packet(&mut w, prev);
        w.data
    }

    /// `gxf_write_media_preamble`.
    fn write_media_preamble(&mut self, w: &mut BufWriter, pkt: &AVPacket, size: i32) -> i32 {
        let index = pkt.stream_index as usize;
        // gxf_interleave_packet overwrote pts/dts from the per-stream packet
        // counter before the packet reached the muxer:
        let pkt_cnt = self.streams[index].pkt_cnt;
        let dts = if self.streams[index].codec_type == AVMEDIA_TYPE_VIDEO {
            pkt_cnt * 2
        } else {
            pkt_cnt * i64::from(GXF_SAMPLES_PER_FRAME)
        };
        self.streams[index].pkt_cnt += 1;

        let field_nb: u32 = if self.streams[index].codec_type == AVMEDIA_TYPE_VIDEO {
            self.nb_fields
        } else {
            av_rescale_rnd(
                dts,
                i64::from(self.time_base.den),
                48000 * i64::from(self.time_base.num),
                AvRounding::Up,
            ) as u32
        };

        w.w8(self.streams[index].media_type as u8);
        w.w8(pkt.stream_index as u8);
        w.wb32(field_nb);
        let codec_id = self.streams[index].codec_id;
        if self.streams[index].codec_type == AVMEDIA_TYPE_AUDIO {
            w.wb16(0);
            w.wb16((size / 2) as u16);
        } else if codec_id == AV_CODEC_ID_MPEG2VIDEO {
            let frame_type = gxf_parse_mpeg_frame(&mut self.streams[index], pkt.data());
            let sc = &mut self.streams[index];
            if frame_type == AV_PICTURE_TYPE_I {
                w.w8(0x0d);
                sc.iframes += 1;
            } else if frame_type == AV_PICTURE_TYPE_B {
                w.w8(0x0f);
                sc.bframes += 1;
            } else {
                w.w8(0x0e);
                sc.pframes += 1;
            }
            w.wb24(size as u32);
        } else if codec_id == AV_CODEC_ID_DVVIDEO {
            w.w8((size / 4096) as u8);
            w.wb24(0);
        } else {
            w.wb32(size as u32);
        }
        w.wb32(field_nb);
        w.w8(1); // flags
        w.w8(0); // reserved
        16
    }
}

/// `sscanf(s, "%d:%d:%d%c%d", ...)`: the five fields of a `hh:mm:ss[:;.]ff`
/// timecode string, or `None` when the pattern does not match.
fn sscanf_timecode(s: &str) -> Option<(i32, i32, i32, char, i32)> {
    fn read_int(rest: &mut &str) -> Option<i32> {
        // `%d`: skip whitespace, optional sign, at least one digit.
        let t = rest.trim_start();
        let b = t.as_bytes();
        let mut i = 0;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let digits = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == digits {
            return None;
        }
        let v = t[..i].parse::<i32>().ok()?;
        *rest = &t[i..];
        Some(v)
    }
    fn read_char(rest: &mut &str) -> Option<char> {
        let c = rest.chars().next()?;
        *rest = &rest[c.len_utf8()..];
        Some(c)
    }
    fn read_literal(rest: &mut &str, lit: char) -> Option<()> {
        let c = rest.chars().next()?;
        if c != lit {
            return None;
        }
        *rest = &rest[c.len_utf8()..];
        Some(())
    }
    let mut rest = s;
    let hh = read_int(&mut rest)?;
    read_literal(&mut rest, ':')?;
    let mm = read_int(&mut rest)?;
    read_literal(&mut rest, ':')?;
    let ss = read_int(&mut rest)?;
    let c = read_char(&mut rest)?;
    let ff = read_int(&mut rest)?;
    Some((hh, mm, ss, c, ff))
}

/// In-place region copy used by [`GxfMuxer::patch`].
fn copy_region(buf: &mut [u8], off: i64, data: &[u8]) {
    if off < 0 {
        return;
    }
    let off = off as usize;
    if let Some(dst) = buf.get_mut(off..off.saturating_add(data.len())) {
        dst.copy_from_slice(data);
    }
}

/// `ff_parse_creation_time_metadata` (`libavformat/mux_utils.c`): parse the
/// `creation_time` container metadata entry with `av_parse_time(..., 0)` and,
/// with `return_seconds`, store whole seconds. `timestamp` is only set on
/// success; returns 1 when parsed, 0 when the key is absent and the negative
/// `AVERROR` on a parse error. A dictionary entry without a value has no C
/// equivalent that survives `av_dict_set(..., 0)`, so it is treated as absent.
fn parse_creation_time_metadata(
    metadata: Option<&AVDictionary>,
    timestamp: &mut i64,
    return_seconds: bool,
) -> i32 {
    let Some(entry) = av_dict_get(metadata, "creation_time", None, 0) else {
        return 0;
    };
    let Some(value) = entry.value.as_deref() else {
        return 0;
    };
    let mut parsed_timestamp = 0i64;
    let ret = av_parse_time(&mut parsed_timestamp, value, false);
    if ret >= 0 {
        *timestamp = if return_seconds {
            parsed_timestamp / 1_000_000
        } else {
            parsed_timestamp
        };
        1
    } else {
        ret
    }
}

impl OutputFormat for GxfMuxer {
    fn name(&self) -> &'static str {
        "gxf"
    }

    fn long_name(&self) -> &'static str {
        "GXF (General eXchange Format)"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // gxf_write_header
        if self.pb_seekable & AVIO_SEEKABLE_NORMAL == 0 {
            // "gxf muxer does not support streamed output, patch welcome"
            return Err(AVERROR_PATCHWELCOME);
        }
        self.flags |= 0x0008_0000; // material is simple clip
        self.streams.clear();
        self.map_offsets.clear();
        self.flt_entries.clear();
        self.nb_fields = 0;
        self.audio_tracks = 0;
        self.mpeg_tracks = 0;
        self.packet_count = 0;
        self.time_base = AVRational::new(0, 0);
        self.tc = GxfTimecode::default();
        self.timecode_track = GxfStreamContext::default();
        self.umf_start_offset = 0;
        self.umf_track_offset = 0;
        self.umf_media_offset = 0;
        self.umf_length = 0;
        self.umf_track_size = 0;
        self.umf_media_size = 0;
        self.flt_pos = 0;
        self.umf_pos = 0;
        self.filename = ctx
            .url
            .rfind('/')
            .map_or_else(|| ctx.url.clone(), |i| ctx.url[i + 1..].to_string());

        let mut tracks = [0u8; 255];
        let mut media_info: i32 = 0;
        let mut video_index: Option<usize> = None;
        // `av_dict_get(s->metadata, "timecode", NULL, 0)`: the local
        // `timecode` field is kept as a fallback for callers without a
        // context metadata dictionary.
        let mut tcr: Option<String> =
            av_dict_get(ctx.metadata.as_ref(), "timecode", None, 0)
                .and_then(|e| e.value.clone())
                .or_else(|| self.timecode.clone());

        // ff_parse_creation_time_metadata(s, &timestamp, 1): a parsed
        // metadata value wins; the field is the stand-in when the key is
        // absent (or unparsable, which upstream only warns about).
        let mut timestamp = self.creation_time;
        let _ = parse_creation_time_metadata(ctx.metadata.as_ref(), &mut timestamp, true);
        self.creation_time = timestamp;

        for i in 0..ctx.streams.len() {
            let mut sc = GxfStreamContext {
                codec_id: ctx.streams[i].codecpar.codec_id,
                codec_type: ctx.streams[i].codecpar.codec_type,
                bit_rate: ctx.streams[i].codecpar.bit_rate,
                height: ctx.streams[i].codecpar.height,
                format: ctx.streams[i].codecpar.format,
                ..GxfStreamContext::default()
            };
            sc.media_type = gxf_codec_get_tag(ctx.streams[i].codecpar.codec_id) as u16;
            if ctx.streams[i].codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                if ctx.streams[i].codecpar.codec_id != AV_CODEC_ID_PCM_S16LE {
                    return Err(-22); // only 16 BIT PCM LE allowed for now
                }
                if ctx.streams[i].codecpar.sample_rate != 48000 {
                    return Err(-22); // only 48000hz sampling rate is allowed
                }
                if ctx.streams[i].codecpar.ch_layout.nb_channels != 1 {
                    return Err(-22); // only mono tracks are allowed
                }
                // ff_stream_add_bitstream_filter(st, "pcm_rechunk", ...):
                // the filter runs outside the muxer; see [`PcmRechunk`] and
                // [`GxfMuxer::audio_rechunker`].
                sc.track_type = 2;
                sc.sample_rate = ctx.streams[i].codecpar.sample_rate as u32;
                set_pts_info(&mut ctx.streams[i], 64, 1, sc.sample_rate as i32);
                sc.sample_size = 16;
                sc.frame_rate_index = -2;
                sc.lines_index = -2;
                sc.fields = -2;
                self.audio_tracks += 1;
                self.flags |= 0x0400_0000; // audio is 16 bit pcm
                media_info = i32::from(b'A');
            } else if ctx.streams[i].codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                if i != 0 {
                    return Err(-22); // video stream must be the first track
                }
                // FIXME check from time_base ?
                let height = ctx.streams[i].codecpar.height;
                if height == 480 || height == 512 {
                    // NTSC or NTSC+VBI
                    sc.frame_rate_index = 5;
                    sc.sample_rate = 60;
                    self.flags |= 0x0000_0080;
                    self.time_base = AVRational::new(1001, 60000);
                } else if height == 576 || height == 608 {
                    // PAL or PAL+VBI
                    sc.frame_rate_index = 6;
                    sc.media_type += 1;
                    sc.sample_rate = 50;
                    self.flags |= 0x0000_0040;
                    self.time_base = AVRational::new(1, 50);
                } else {
                    // unsupported video resolution
                    return Err(-22);
                }
                if tcr.is_none() {
                    // av_dict_get(st->metadata, "timecode", ...) is
                    // case-insensitive unless AV_DICT_MATCH_CASE is set.
                    tcr = ctx.streams[i]
                        .metadata
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("timecode"))
                        .map(|(_, v)| v.clone());
                }
                set_pts_info(
                    &mut ctx.streams[i],
                    64,
                    self.time_base.num,
                    self.time_base.den,
                );
                sc.lines_index = gxf_find_lines_index(height).unwrap_or(-1);
                sc.sample_size = ctx.streams[i].codecpar.bit_rate as u32;
                sc.fields = 2; // interlaced
                video_index = Some(i);

                match ctx.streams[i].codecpar.codec_id {
                    AV_CODEC_ID_MJPEG => {
                        sc.track_type = 1;
                        self.flags |= 0x0000_4000;
                        media_info = i32::from(b'J');
                    }
                    AV_CODEC_ID_MPEG1VIDEO => {
                        sc.track_type = 9;
                        self.mpeg_tracks += 1;
                        media_info = i32::from(b'L');
                    }
                    AV_CODEC_ID_MPEG2VIDEO => {
                        sc.first_gop_closed = -1;
                        sc.track_type = 4;
                        self.mpeg_tracks += 1;
                        self.flags |= 0x0000_8000;
                        media_info = i32::from(b'M');
                    }
                    AV_CODEC_ID_DVVIDEO => {
                        if ctx.streams[i].codecpar.format == rustmpeg_util::AV_PIX_FMT_YUV422P {
                            sc.media_type += 2;
                            sc.track_type = 6;
                            self.flags |= 0x0000_2000;
                            media_info = i32::from(b'E');
                        } else {
                            sc.track_type = 5;
                            self.flags |= 0x0000_1000;
                            media_info = i32::from(b'D');
                        }
                    }
                    _ => return Err(-1), // video codec not supported
                }
            }
            // FIXME first 10 audio tracks are 0 to 9 next 22 are A to V
            let mi = media_info as usize;
            sc.media_info = ((media_info << 8) | (i32::from(b'0') + i32::from(tracks[mi]))) as u16;
            tracks[mi] = tracks[mi].wrapping_add(1);
            sc.order = (ctx.streams.len() - i) as u32;
            self.streams.push(sc);
        }

        if let (Some(tc), Some(vi)) = (&tcr, video_index) {
            let fields = self.streams[vi].fields;
            Self::init_timecode(&mut self.tc, tc, fields)?;
        }

        self.init_timecode_track(video_index.map(|i| self.streams[i].clone()));
        self.flags |= 0x20_0000; // time code track is non-drop frame

        // gxf_write_map_packet(s, 0)
        let pos = io.avio_tell();
        self.map_offsets.push(pos);
        let map = self.build_map_packet(pos);
        io.avio_write(&map)?;

        // gxf_write_flt_packet
        self.flt_pos = io.avio_tell();
        let flt = self.build_flt_packet();
        io.avio_write(&flt)?;

        // gxf_write_umf_packet
        self.umf_pos = io.avio_tell();
        let mut w = BufWriter::new();
        let layout = self.write_umf_packet(&mut w, UmfLayout::default());
        self.umf_start_offset = 16 + 1 + 4;
        self.umf_track_offset = layout.track_offset;
        self.umf_track_size = layout.track_size;
        self.umf_media_offset = layout.media_offset;
        self.umf_media_size = layout.media_size;
        self.umf_length = layout.length;
        io.avio_write(&w.data)?;

        self.packet_count = 3;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // gxf_write_packet
        let index = pkt.stream_index as usize;
        if index >= self.streams.len() {
            return Err(-22); // upstream would index out of bounds
        }
        let packet_start_offset = (io.avio_tell() / 1024) as u32;

        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::MEDIA);
        let mut padding: i32 = 0;
        if self.streams[index].codec_id == AV_CODEC_ID_MPEG2VIDEO && pkt.size() % 4 != 0 {
            // MPEG-2 frames must be padded
            padding = 4 - (pkt.size() % 4) as i32;
        } else if self.streams[index].codec_type == AVMEDIA_TYPE_AUDIO {
            padding = GXF_AUDIO_PACKET_SIZE.wrapping_sub(pkt.size() as i32);
        }
        let size = (pkt.size() as i32).wrapping_add(padding);
        self.write_media_preamble(&mut w, pkt, size);
        w.write(pkt.data());
        w.fill(i64::from(padding));

        if self.streams[index].codec_type == AVMEDIA_TYPE_VIDEO {
            self.flt_entries.push(packet_start_offset);
            self.nb_fields = self.nb_fields.wrapping_add(2); // count fields
        }

        w.update_packet_size(0);
        io.avio_write(&w.data)?;

        self.packet_count += 1;
        if self.packet_count == 100 {
            // gxf_write_map_packet(s, 0)
            let pos = io.avio_tell();
            self.map_offsets.push(pos);
            let map = self.build_map_packet(pos);
            io.avio_write(&map)?;
            self.packet_count = 0;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // gxf_write_eos_packet; the map/FLT/UMF rewrites of gxf_write_trailer
        // are applied by `patch` on the finished buffer.
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::EOS);
        w.update_packet_size(0);
        io.avio_write(&w.data)?;
        io.avio_flush()?;
        Ok(())
    }
}

// ---------------------------------------------------------------- interleaver

/// `AV_TIME_BASE` (avutil/avutil.h).
const AV_TIME_BASE: i64 = 1_000_000;

/// `AV_TIME_BASE_Q` (`(AVRational){1, AV_TIME_BASE}`).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// The packet queue `av_interleaved_write_frame` feeds the GXF muxer
/// through: `gxf_interleave_packet` (per-stream `pkt_cnt` timestamp
/// overrides + [`Self::compare_field_nb`]-ordered insert) followed by
/// `ff_interleave_packet_per_dts` from `mux.c`, which decides when a queued
/// packet may leave.
///
/// [`GxfMuxer::write_packet`] expects packets already in this interleaved
/// order; feed packets here first and write the packets it releases. The
/// muxer's own `pkt_cnt` counters advance in lockstep because packets of a
/// stream are written in the same order they are released here.
#[derive(Debug, Clone)]
pub struct GxfInterleaver {
    /// `GXFContext.time_base` (`gxf->time_base`, the muxer's video time base).
    pub time_base: AVRational,
    /// `s->max_interleave_delta` (10 s by default, in `AV_TIME_BASE` units).
    pub max_interleave_delta: i64,
    nb_interleaved_streams: usize,
    codec_type: Vec<i32>,
    codec_id: Vec<i32>,
    /// `GXFStreamContext.order`.
    order: Vec<u32>,
    /// Per-stream time base used by the `max_interleave_delta` estimate.
    /// Initialised like `gxf_write_header`'s `avpriv_set_pts_info` calls:
    /// video uses [`Self::time_base`], audio `1/sample_rate`, anything else
    /// [`Self::time_base`]. Callers can replace it with the mux context's
    /// actual `AVStream.time_base` values for exactness.
    pub stream_time_base: Vec<AVRational>,
    /// `GXFStreamContext.pkt_cnt`.
    pkt_cnt: Vec<i64>,
    /// `FFStream.last_in_packet_buffer`, as an index into `queue`.
    last_in_packet_buffer: Vec<Option<usize>>,
    /// `FFFormatContext.packet_buffer`, in list order.
    queue: Vec<AVPacket>,
}

impl GxfInterleaver {
    /// Build the interleaver for a muxer whose `write_header` has run
    /// (`streams` = [`GxfMuxer::streams`], `time_base` = [`GxfMuxer::time_base`]).
    #[must_use]
    pub fn new(streams: &[GxfStreamContext], time_base: AVRational) -> Self {
        let stream_time_base = streams
            .iter()
            .map(|sc| {
                if sc.codec_type == AVMEDIA_TYPE_AUDIO && sc.sample_rate != 0 {
                    AVRational::new(1, sc.sample_rate as i32)
                } else {
                    time_base
                }
            })
            .collect();
        Self {
            time_base,
            // mux.c: max_interleave_delta defaults to 10 * AV_TIME_BASE.
            max_interleave_delta: 10 * AV_TIME_BASE,
            nb_interleaved_streams: streams
                .iter()
                .filter(|sc| {
                    sc.codec_type != AVMEDIA_TYPE_ATTACHMENT
                        && sc.codec_id != AV_CODEC_ID_SMPTE_2038
                })
                .count(),
            codec_type: streams.iter().map(|sc| sc.codec_type).collect(),
            codec_id: streams.iter().map(|sc| sc.codec_id).collect(),
            order: streams.iter().map(|sc| sc.order).collect(),
            stream_time_base,
            pkt_cnt: vec![0; streams.len()],
            last_in_packet_buffer: vec![None; streams.len()],
            queue: Vec::new(),
        }
    }

    /// `gxf_compare_field_nb(s, next, cur)`: true when `next` interleaves
    /// after `cur` (by field number, then by stream order). Packet stream
    /// indices must be valid for the stream list given to [`Self::new`]
    /// (upstream indexes them unchecked).
    #[must_use]
    pub fn compare_field_nb(&self, next: &AVPacket, cur: &AVPacket) -> bool {
        let pkt = [cur, next];
        let mut field_nb = [0i32; 2];
        let mut order = [0u32; 2];
        for i in 0..2 {
            let si = pkt[i].stream_index as usize;
            if self.codec_type[si] == AVMEDIA_TYPE_AUDIO {
                field_nb[i] = av_rescale_rnd(
                    pkt[i].dts,
                    i64::from(self.time_base.den),
                    48000 * i64::from(self.time_base.num),
                    AvRounding::Up,
                ) as i32;
                field_nb[i] &= !1; // compare against even field number because audio must be before video
            } else {
                field_nb[i] = pkt[i].dts as i32; // dts are field based
            }
            order[i] = self.order[si];
        }
        field_nb[1] > field_nb[0] || (field_nb[1] == field_nb[0] && order[1] > order[0])
    }

    /// `gxf_interleave_packet` plus the `av_interleaved_write_frame` write
    /// loop: queue `pkt` (if any) after overriding its pts/dts from the
    /// per-stream packet counter, then push every packet the queue releases
    /// onto `out`. Call with `flush = true` and no packet at trailer time.
    pub fn interleave(&mut self, pkt: Option<AVPacket>, flush: bool, out: &mut Vec<AVPacket>) {
        if let Some(mut pkt) = pkt {
            let si = pkt.stream_index as usize;
            let ts = if self.codec_type[si] == AVMEDIA_TYPE_VIDEO {
                self.pkt_cnt[si] * 2 // enforce 2 fields
            } else {
                self.pkt_cnt[si] * i64::from(GXF_SAMPLES_PER_FRAME)
            };
            pkt.pts = ts;
            pkt.dts = ts;
            self.pkt_cnt[si] += 1;
            self.add_packet(pkt);
        }
        while let Some(p) = self.per_dts(flush) {
            out.push(p);
        }
    }

    /// Number of packets still queued (for tests/introspection).
    #[must_use]
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// `ff_interleave_add_packet` with `gxf_compare_field_nb` (`chunked` is
    /// false: GXF sets no `max_chunk_size`/`max_chunk_duration`). The C
    /// packet list is represented by `queue`; `last_in_packet_buffer`
    /// entries are list indices, shifted on insertion/removal.
    fn add_packet(&mut self, pkt: AVPacket) {
        let si = pkt.stream_index as usize;
        // `next_point` starts at `last_in_packet_buffer->next` or the head.
        let mut next = match self.last_in_packet_buffer[si] {
            Some(i) => i + 1,
            None => 0,
        };
        let mut insert_at = self.queue.len();
        if next < self.queue.len() {
            // if (compare(tail, pkt)) scan for the first packet after pkt,
            // else next_point = &tail->next (append).
            if self.compare_field_nb(&self.queue[self.queue.len() - 1], &pkt) {
                while next < self.queue.len() && !self.compare_field_nb(&self.queue[next], &pkt) {
                    next += 1;
                }
                if next < self.queue.len() {
                    insert_at = next;
                }
            }
        }
        if insert_at == self.queue.len() {
            self.queue.push(pkt);
        } else {
            self.queue.insert(insert_at, pkt);
            for last in self.last_in_packet_buffer.iter_mut().flatten() {
                if *last >= insert_at {
                    *last += 1;
                }
            }
        }
        self.last_in_packet_buffer[si] = Some(insert_at);
    }

    /// `ff_interleave_packet_per_dts(s, pkt, flush, has_packet = 0)`:
    /// optionally pop the head packet.
    fn per_dts(&mut self, flush_in: bool) -> Option<AVPacket> {
        let stream_count = self
            .last_in_packet_buffer
            .iter()
            .filter(|last| last.is_some())
            .count();
        let noninterleaved_count = (0..self.last_in_packet_buffer.len())
            .filter(|&i| {
                self.last_in_packet_buffer[i].is_none()
                    && self.codec_type[i] != AVMEDIA_TYPE_ATTACHMENT
                    && self.codec_id[i] != AV_CODEC_ID_VP8
                    && self.codec_id[i] != AV_CODEC_ID_VP9
                    && self.codec_id[i] != AV_CODEC_ID_SMPTE_2038
            })
            .count();
        let mut flush = flush_in;
        if self.nb_interleaved_streams == stream_count {
            flush = true;
        }
        if self.max_interleave_delta > 0
            && !self.queue.is_empty()
            && self.queue[0].dts != AV_NOPTS_VALUE
            && !flush
            && self.nb_interleaved_streams == stream_count + noninterleaved_count
        {
            let top = &self.queue[0];
            let top_dts = av_rescale_q(
                top.dts,
                self.stream_time_base[top.stream_index as usize],
                AV_TIME_BASE_Q,
            );
            let mut delta_dts = i64::MIN;
            for i in 0..self.last_in_packet_buffer.len() {
                let Some(last) = self.last_in_packet_buffer[i] else {
                    continue;
                };
                if self.codec_type[i] == AVMEDIA_TYPE_SUBTITLE {
                    continue;
                }
                let last_dts =
                    av_rescale_q(self.queue[last].dts, self.stream_time_base[i], AV_TIME_BASE_Q);
                // C's signed subtraction: keep the two's-complement result
                // (and stay panic-free in debug builds).
                delta_dts = delta_dts.max(last_dts.wrapping_sub(top_dts));
            }
            if delta_dts > self.max_interleave_delta {
                flush = true;
            }
        }
        if stream_count != 0 && flush {
            self.pop_head()
        } else {
            None
        }
    }

    /// `ff_packet_list_get`: pop the head and shift the `last` indices.
    fn pop_head(&mut self) -> Option<AVPacket> {
        if self.queue.is_empty() {
            return None;
        }
        let pkt = self.queue.remove(0);
        for last in &mut self.last_in_packet_buffer {
            match *last {
                Some(0) => *last = None,
                Some(i) => *last = Some(i - 1),
                None => {}
            }
        }
        Some(pkt)
    }
}

// ------------------------------------------------------------- pcm_rechunk
//
// `libavcodec/bsf/pcm_rechunk.c` (release/9.1): the bitstream filter
// `gxf_write_header` installs on every PCM audio stream with
// `n=GXF_SAMPLES_PER_FRAME`. The local `OutputFormat` API has no
// bitstream-filter chain, so callers run this filter between their audio
// source and [`GxfMuxer::write_packet`]; [`GxfMuxer::audio_rechunker`] returns
// it configured exactly like the muxer does.
//
// The `AVBSFContext` send/receive contract is modelled directly:
// [`PcmRechunk::send_packet`] queues one input packet (an empty packet or
// [`PcmRechunk::send_eof`] signals EOF, like `av_bsf_send_packet(ctx, NULL)`),
// and [`PcmRechunk::receive_packet`] returns the next output packet,
// `AVERROR(EAGAIN)` when more input is needed, or `AVERROR_EOF` once the
// stream is drained.

/// `AVERROR(EAGAIN)`.
const AVERROR_EAGAIN: i32 = -11;

/// `pcm_rechunk`'s `codec_ids[]` list: the PCM codecs the filter accepts
/// (`av_bsf_init` rejects everything else with `AVERROR(EINVAL)`).
fn pcm_rechunk_codec_supported(codec_id: i32) -> bool {
    matches!(
        codec_id,
        AV_CODEC_ID_PCM_ALAW
            | AV_CODEC_ID_PCM_F16LE
            | AV_CODEC_ID_PCM_F24LE
            | AV_CODEC_ID_PCM_F32BE
            | AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F64BE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_MULAW
            | AV_CODEC_ID_PCM_S16BE
            | AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S24BE
            | AV_CODEC_ID_PCM_S24DAUD
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S32BE
            | AV_CODEC_ID_PCM_S32LE
            | AV_CODEC_ID_PCM_S64BE
            | AV_CODEC_ID_PCM_S64LE
            | AV_CODEC_ID_PCM_S8
            | AV_CODEC_ID_PCM_SGA
            | AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_PCM_VIDC
    )
}

/// `av_packet_copy_props` (libavcodec/packet.c), minus opaque refs (the local
/// `AVPacket` has none).
fn av_packet_copy_props(dst: &mut AVPacket, src: &AVPacket) {
    dst.pts = src.pts;
    dst.dts = src.dts;
    dst.pos = src.pos;
    dst.duration = src.duration;
    dst.flags = src.flags;
    dst.stream_index = src.stream_index;
    dst.time_base = src.time_base;
    dst.side_data = src.side_data.clone();
}

/// `av_packet_rescale_ts` (libavcodec/packet.c).
fn av_packet_rescale_ts(pkt: &mut AVPacket, src_tb: AVRational, dst_tb: AVRational) {
    if pkt.pts != AV_NOPTS_VALUE {
        pkt.pts = av_rescale_q(pkt.pts, src_tb, dst_tb);
    }
    if pkt.dts != AV_NOPTS_VALUE {
        pkt.dts = av_rescale_q(pkt.dts, src_tb, dst_tb);
    }
    if pkt.duration > 0 {
        pkt.duration = av_rescale_q(pkt.duration, src_tb, dst_tb);
    }
}

/// `PCMContext`: the `pcm_rechunk` bitstream filter state (the `AVBSFContext`
/// fields plus the filter's `priv_data`).
///
/// [`Self::init`] must run before packets are sent (it sets `sample_size`,
/// without which the filter divides by zero, exactly like the C code).
#[derive(Debug, Clone)]
pub struct PcmRechunk {
    /// `nb_out_samples` / `n` option (default 1024).
    pub nb_out_samples: i32,
    /// `pad` / `p` option (default true).
    pub pad: bool,
    /// `frame_rate` / `r` option (default 0/1).
    pub frame_rate: AVRational,
    sample_size: i32,
    /// `s->n`: output packets sent so far.
    n: i64,
    codec_id: i32,
    sample_rate: i32,
    time_base_in: AVRational,
    time_base_out: AVRational,
    /// `s->in_pkt` (empty = `None`); its `offset` models the drained prefix.
    in_pkt: Option<AVPacket>,
    /// `s->out_pkt->data[0..s->out_pkt->size]`.
    out_data: Vec<u8>,
    /// `s->out_pkt` properties copied from the first input packet of the
    /// chunk (`av_packet_copy_props`).
    out_props: Option<AVPacket>,
    /// `AVBSFContext.internal.buffer_pkt`: packets queued by `send_packet`.
    queue: VecDeque<AVPacket>,
    /// `AVBSFContext.internal.eof` (`av_bsf_send_packet(ctx, NULL)`).
    eof: bool,
}

impl Default for PcmRechunk {
    fn default() -> Self {
        Self::new()
    }
}

impl PcmRechunk {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nb_out_samples: 1024,
            pad: true,
            frame_rate: AVRational::new(0, 1),
            sample_size: 0,
            n: 0,
            codec_id: AV_CODEC_ID_NONE,
            sample_rate: 0,
            time_base_in: AVRational::new(0, 1),
            time_base_out: AVRational::new(0, 1),
            in_pkt: None,
            out_data: Vec::new(),
            out_props: None,
            queue: VecDeque::new(),
            eof: false,
        }
    }

    /// `AVBSFContext.time_base_out` after [`Self::init`] (`av_inv_q` of
    /// `1/sample_rate`, i.e. `1/sample_rate`).
    #[must_use]
    pub fn time_base_out(&self) -> AVRational {
        self.time_base_out
    }

    /// `s->sample_size`: bytes per sample (channels * bits / 8).
    #[must_use]
    pub fn sample_size(&self) -> i32 {
        self.sample_size
    }

    /// `init`: sets the output time base and per-sample byte size, validating
    /// channels/sample rate exactly like C (the codec list check is
    /// `av_bsf_init`'s).
    pub fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !pcm_rechunk_codec_supported(par.codec_id) {
            return Err(-22); // AVERROR(EINVAL)
        }
        let sr = AVRational::new(par.sample_rate, 1);
        let bits_per_sample = av_get_bits_per_sample(par.codec_id);

        if par.ch_layout.nb_channels <= 0
            || par.sample_rate <= 0
            || par.ch_layout.nb_channels > i32::MAX / bits_per_sample
        {
            return Err(-22); // AVERROR(EINVAL)
        }
        self.time_base_out = AVRational::new(sr.den, sr.num); // av_inv_q(sr)
        self.sample_size = par.ch_layout.nb_channels * bits_per_sample / 8;
        self.codec_id = par.codec_id;
        self.sample_rate = par.sample_rate;

        let min_samples: i64 = if self.frame_rate.num != 0 {
            av_rescale_q_rnd(1, sr, self.frame_rate, AvRounding::Down)
        } else {
            i64::from(self.nb_out_samples)
        };
        if min_samples <= 0 || min_samples > i64::from(i32::MAX / self.sample_size - 1) {
            return Err(-22); // AVERROR(EINVAL)
        }
        Ok(())
    }

    /// `get_next_nb_samples`.
    fn get_next_nb_samples(&self) -> i32 {
        if self.frame_rate.num != 0 {
            let sr = AVRational::new(self.sample_rate, 1);
            (av_rescale_q(self.n + 1, sr, self.frame_rate)
                - av_rescale_q(self.n, sr, self.frame_rate)) as i32
        } else {
            self.nb_out_samples
        }
    }

    /// `set_silence`: the codec's silence byte (0 otherwise).
    fn silence_byte(&self) -> u8 {
        match self.codec_id {
            AV_CODEC_ID_PCM_ALAW => 0xd5,
            AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_VIDC => 0xff,
            AV_CODEC_ID_PCM_U8 => 0x80,
            _ => 0,
        }
    }

    /// `send_packet`: fills the duration and bumps the packet counter.
    fn send_output(&mut self, nb_samples: i32, mut pkt: AVPacket) -> AVPacket {
        pkt.duration = i64::from(nb_samples);
        pkt.time_base = self.time_base_out;
        self.n += 1;
        pkt
    }

    /// `av_packet_move_ref(pkt, s->out_pkt)`.
    fn take_out(&mut self) -> AVPacket {
        let mut out = self.out_props.take().unwrap_or_default();
        out.buf = Some(rustmpeg_util::AVBuffer::from_bytes(&self.out_data));
        out.offset = 0;
        self.out_data.clear();
        out
    }

    /// `drain_packet`: drop `drain_data` bytes from the front of `pkt`,
    /// shifting pts/dts by `drain_samples` when set.
    fn drain_packet(pkt: &mut AVPacket, drain_data: usize, drain_samples: i64) {
        pkt.offset += drain_data;
        if pkt.dts != AV_NOPTS_VALUE {
            pkt.dts += drain_samples;
        }
        if pkt.pts != AV_NOPTS_VALUE {
            pkt.pts += drain_samples;
        }
    }

    /// `av_bsf_send_packet`: queue one input packet. An empty packet (no data
    /// and no side data) signals EOF like C; a packet after EOF is `EINVAL`.
    pub fn send_packet(&mut self, pkt: AVPacket) -> Result<(), i32> {
        if pkt.size() == 0 && pkt.side_data.is_empty() {
            self.eof = true;
            return Ok(());
        }
        if self.eof {
            return Err(-22); // AVERROR(EINVAL): "A non-NULL packet sent after an EOF"
        }
        self.queue.push_back(pkt);
        Ok(())
    }

    /// `av_bsf_send_packet(ctx, NULL)`.
    pub fn send_eof(&mut self) {
        self.eof = true;
    }

    /// `ff_bsf_get_packet_ref`: pop the queued packet, `EAGAIN` if none is
    /// queued yet, `EOF` once the stream ended.
    fn get_packet_ref(&mut self) -> Result<AVPacket, i32> {
        if self.eof {
            return Err(AVERROR_EOF);
        }
        self.queue.pop_front().ok_or(AVERROR_EAGAIN)
    }

    /// `rechunk_filter` (`av_bsf_receive_packet`'s filter callback).
    pub fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        let nb_samples = self.get_next_nb_samples();
        let data_size = i64::from(nb_samples) * i64::from(self.sample_size);
        loop {
            let in_size = self.in_pkt.as_ref().map_or(0, AVPacket::size);
            if in_size > 0 {
                let out_size = self.out_data.len();
                if out_size > 0 || (in_size as i64) < data_size {
                    let drain = in_size.min((data_size - out_size as i64).max(0) as usize);
                    if out_size == 0 {
                        // av_new_packet(out_pkt, data_size) + copy_props
                        let mut props = AVPacket::default();
                        av_packet_copy_props(
                            &mut props,
                            self.in_pkt.as_ref().expect("in_pkt non-empty"),
                        );
                        self.out_props = Some(props);
                    }
                    let bytes = self.in_pkt.as_ref().expect("in_pkt non-empty").data()
                        [..drain]
                        .to_vec();
                    self.out_data.extend_from_slice(&bytes);
                    let sample_size = self.sample_size;
                    let empty = {
                        let src = self.in_pkt.as_mut().expect("in_pkt non-empty");
                        Self::drain_packet(src, drain, drain as i64 / i64::from(sample_size));
                        src.size() == 0
                    };
                    if empty {
                        self.in_pkt = None;
                    }
                    if self.out_data.len() as i64 == data_size {
                        let out = self.take_out();
                        return Ok(self.send_output(nb_samples, out));
                    }
                    debug_assert_eq!(self.in_pkt.as_ref().map_or(0, AVPacket::size), 0);
                } else if (in_size as i64) > data_size {
                    let mut pkt = self.in_pkt.take().expect("in_pkt");
                    let mut out = AVPacket::new(&pkt.data()[..data_size as usize]);
                    av_packet_copy_props(&mut out, &pkt);
                    Self::drain_packet(&mut pkt, data_size as usize, i64::from(nb_samples));
                    self.in_pkt = Some(pkt);
                    return Ok(self.send_output(nb_samples, out));
                } else {
                    debug_assert_eq!(in_size as i64, data_size);
                    let pkt = self.in_pkt.take().expect("in_pkt");
                    return Ok(self.send_output(nb_samples, pkt));
                }
            } else {
                self.in_pkt = None; // av_packet_unref(in_pkt)
            }

            match self.get_packet_ref() {
                Ok(pkt) => {
                    self.time_base_in = pkt.time_base;
                    let mut pkt = pkt;
                    av_packet_rescale_ts(&mut pkt, self.time_base_in, self.time_base_out);
                    self.in_pkt = Some(pkt);
                }
                Err(ret) => {
                    if ret == AVERROR_EOF && !self.out_data.is_empty() {
                        let mut samples = nb_samples;
                        if self.pad {
                            let silence = self.silence_byte();
                            self.out_data.resize(data_size as usize, silence);
                        } else {
                            samples = (self.out_data.len() / self.sample_size as usize) as i32;
                        }
                        let out = self.take_out();
                        return Ok(self.send_output(samples, out));
                    }
                    return Err(ret);
                }
            }
        }
    }

    /// `flush`: `av_bsf_flush` (drops the queued packet and EOF state)
    /// followed by the filter's `flush` callback (unrefs in/out, `n = 0`).
    pub fn flush(&mut self) {
        self.queue.clear();
        self.eof = false;
        self.in_pkt = None;
        self.out_data.clear();
        self.out_props = None;
        self.n = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    // ------------------------------------------------------------ demuxer

    fn map_packet(streams: &[(u8, u8, u16, Vec<u8>)], material: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::MAP);
        w.w8(0xE0);
        w.w8(0xFF);
        let pos = w.tell();
        w.wb16(0);
        for (tag, val) in material {
            w.w8(*tag);
            w.w8(val.len() as u8);
            w.write(val);
        }
        w.update_size(pos);
        let pos = w.tell();
        w.wb16(0);
        for (track_type, track_id, _flags, tags) in streams {
            w.w8(*track_type);
            w.w8(*track_id);
            let pos = w.tell();
            w.wb16(0);
            w.write(tags);
            w.update_size(pos);
        }
        w.update_size(pos);
        w.update_packet_size(0);
        w.data
    }

    fn media_packet(track_type: u8, track_id: u8, field: u32, field_info: u32, payload: &[u8]) -> Vec<u8> {
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::MEDIA);
        w.w8(track_type);
        w.w8(track_id);
        w.wb32(field);
        w.wb32(field_info);
        w.wb32(field);
        w.w8(1);
        w.w8(0);
        w.write(payload);
        w.update_packet_size(0);
        w.data
    }

    /// A zero-length UMF packet: `gxf_header` stops parsing after it.
    fn empty_umf_packet() -> Vec<u8> {
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::UMF);
        w.update_packet_size(0);
        w.data
    }

    /// A UMF packet long enough for the fps attribute and the two mark
    /// timecodes (`0x39` + `0x18` bytes of payload).
    fn umf_packet(fps: u32, mark_in: u32, mark_out: u32) -> Vec<u8> {
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::UMF);
        w.write(&[0u8; 5]); // preamble
        w.write(&[0u8; 0x30]); // payload description
        w.wl32(fps);
        w.write(&[0u8; 0x10]);
        w.wl32(mark_in);
        w.wl32(mark_out);
        w.update_packet_size(0);
        w.data
    }

    fn eos_packet() -> Vec<u8> {
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::EOS);
        w.update_packet_size(0);
        w.data
    }

    fn file(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.iter().flatten().copied().collect()
    }

    #[test]
    fn probe_scores() {
        let f = file(&[map_packet(&[], &[]), eos_packet()]);
        assert_eq!(GxfDemuxer::probe_bytes(&f), AVPROBE_SCORE_MAX);
        assert_eq!(GxfDemuxer::probe_bytes(b""), 0);
        assert_eq!(GxfDemuxer::probe_bytes(b"\0\0\0\0\x01\xbc"), 0); // too short
        let mut bad = f.clone();
        bad[5] = pkt_type::MEDIA;
        assert_eq!(GxfDemuxer::probe_bytes(&bad), 0);
        bad[5] = pkt_type::MAP;
        bad[15] = 0;
        assert_eq!(GxfDemuxer::probe_bytes(&bad), 0);
    }

    #[test]
    fn frame_rate_tables() {
        assert_eq!(fps_tag2avr(1), AVRational::new(60, 1));
        assert_eq!(fps_tag2avr(2), AVRational::new(60000, 1001));
        assert_eq!(fps_tag2avr(5), AVRational::new(30000, 1001));
        assert_eq!(fps_tag2avr(6), AVRational::new(25, 1));
        assert_eq!(fps_tag2avr(8), AVRational::new(24000, 1001));
        assert_eq!(fps_tag2avr(9), AVRational::new(0, 0));
        assert_eq!(fps_tag2avr(0), AVRational::new(0, 0));
        assert_eq!(fps_tag2avr(100), AVRational::new(0, 0));
        assert_eq!(fps_umf2avr(0), AVRational::new(50, 1));
        assert_eq!(fps_umf2avr(0x40), AVRational::new(50, 1));
        assert_eq!(fps_umf2avr(0x80), AVRational::new(60000, 1001));
        assert_eq!(fps_umf2avr(0x100), AVRational::new(24, 1));
        assert_eq!(fps_umf2avr(0x200), AVRational::new(25, 1));
        assert_eq!(fps_umf2avr(0x400), AVRational::new(30000, 1001));
        assert_eq!(fps_umf2avr(0x7c0), AVRational::new(30000, 1001));
    }

    #[test]
    fn timecode_metadata() {
        // 0x01020308: field 8, second 3, minute 2, hour 1.
        assert_eq!(add_timecode_metadata(0x0102_0308, 2).as_deref(), Some("01:02:03:04"));
        assert_eq!(add_timecode_metadata(0x0102_0308, 0).as_deref(), Some("01:02:03:08"));
        // drop-frame bit 29.
        assert_eq!(add_timecode_metadata(0x2102_0308, 2).as_deref(), Some("01:02:03;04"));
        // inverse bit 31 -> invalid, no metadata entry.
        assert_eq!(add_timecode_metadata(0x8102_0308, 2), None);
    }

    #[test]
    fn material_and_track_tags() {
        // Material section: name (skipped), first field 5, last field 9.
        let mut io = MemoryIo::from_slice(&[
            mat_tag::NAME, 3, b'a', b'b', b'c',
            mat_tag::FIRST_FIELD, 4, 0, 0, 0, 5,
            mat_tag::LAST_FIELD, 4, 0, 0, 0, 9,
        ]);
        let mut si = GxfStreamInfo::default();
        let mut len = 20;
        gxf_material_tags(&mut io, &mut len, &mut si);
        // 20 - 17 consumed; the loop then eats one more 2-byte header
        // from the length counter even though the IO is at EOF (like C).
        assert_eq!(len, 1);
        assert_eq!(si.first_field, 5);
        assert_eq!(si.last_field, 9);

        // Track tags: fps index 5 (25 fps), fields per frame 2, aux data.
        let mut io = MemoryIo::from_slice(&[
            track_tag::FPS, 4, 0, 0, 0, 5,
            track_tag::FPF, 4, 0, 0, 0, 2,
            track_tag::AUX, 8, 0x08, 0x03, 0x02, 0x01, 0, 0, 0, 0,
        ]);
        let mut si = GxfStreamInfo::default();
        let mut len = 30;
        gxf_track_tags(&mut io, &mut len, &mut si);
        // 30 - 22 consumed, then the EOF loop drains 8 -> 0.
        assert_eq!(len, 0);
        assert_eq!(si.frames_per_second, AVRational::new(30000, 1001)); // fps tag 5
        assert_eq!(si.fields_per_frame, 2);
        assert_eq!(si.track_aux_data, 0x0102_0308);
        // FPF values other than 1/2 are ignored.
        let mut io = MemoryIo::from_slice(&[track_tag::FPF, 4, 0, 0, 0, 7]);
        let mut len = 6;
        gxf_track_tags(&mut io, &mut len, &mut si);
        assert_eq!(si.fields_per_frame, 0);
    }

    #[test]
    fn stream_index_mapping() {
        let mut ctx = AVFormatContext::new("t.gxf");
        // video track id 0
        assert_eq!(get_sindex(&mut ctx, 0, 11), 0);
        assert_eq!(ctx.streams[0].id, 0);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO);
        // existing id is reused regardless of format
        assert_eq!(get_sindex(&mut ctx, 0, 10), 0);
        assert_eq!(ctx.streams.len(), 1);
        // audio 16 bit PCM
        assert_eq!(get_sindex(&mut ctx, 1, 10), 1);
        let par = &ctx.streams[1].codecpar;
        assert_eq!(par.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(par.ch_layout, ChannelLayout::from_mask(0x4));
        assert_eq!(par.sample_rate, 48000);
        assert_eq!(par.bit_rate, 768000);
        assert_eq!(par.block_align, 2);
        assert_eq!(par.bits_per_coded_sample, 16);
        // audio 24 bit PCM
        assert_eq!(get_sindex(&mut ctx, 2, 9), 2);
        let par = &ctx.streams[2].codecpar;
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S24LE);
        assert_eq!(par.bit_rate, 1_152_000);
        assert_eq!(par.block_align, 3);
        assert_eq!(par.bits_per_coded_sample, 24);
        // the remaining table entries
        for (i, (format, codec_id, codec_type)) in [
            (3, AV_CODEC_ID_MJPEG, AVMEDIA_TYPE_VIDEO),
            (4, AV_CODEC_ID_MJPEG, AVMEDIA_TYPE_VIDEO),
            (12, AV_CODEC_ID_MPEG2VIDEO, AVMEDIA_TYPE_VIDEO),
            (13, AV_CODEC_ID_DVVIDEO, AVMEDIA_TYPE_VIDEO),
            (14, AV_CODEC_ID_DVVIDEO, AVMEDIA_TYPE_VIDEO),
            (15, AV_CODEC_ID_DVVIDEO, AVMEDIA_TYPE_VIDEO),
            (16, AV_CODEC_ID_DVVIDEO, AVMEDIA_TYPE_VIDEO),
            (20, AV_CODEC_ID_MPEG2VIDEO, AVMEDIA_TYPE_VIDEO),
            (22, AV_CODEC_ID_MPEG1VIDEO, AVMEDIA_TYPE_VIDEO),
            (23, AV_CODEC_ID_MPEG1VIDEO, AVMEDIA_TYPE_VIDEO),
            (25, AV_CODEC_ID_DVVIDEO, AVMEDIA_TYPE_VIDEO),
            (26, AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO),
            (29, AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO),
            (30, AV_CODEC_ID_DNXHD, AVMEDIA_TYPE_VIDEO),
            (17, AV_CODEC_ID_AC3, AVMEDIA_TYPE_AUDIO),
            (7, AV_CODEC_ID_NONE, AVMEDIA_TYPE_DATA),
            (8, AV_CODEC_ID_NONE, AVMEDIA_TYPE_DATA),
            (24, AV_CODEC_ID_NONE, AVMEDIA_TYPE_DATA),
            (99, AV_CODEC_ID_NONE, AVMEDIA_TYPE_UNKNOWN),
        ]
        .into_iter()
        .enumerate()
        {
            let id = 10 + i as i32;
            assert_eq!(get_sindex(&mut ctx, id, format), 3 + i as i32);
            assert_eq!(ctx.streams[3 + i].codecpar.codec_id, codec_id);
            assert_eq!(ctx.streams[3 + i].codecpar.codec_type, codec_type);
        }
    }

    #[test]
    fn empty_input_header() {
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(b"");
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(ctx.streams.is_empty());
        // a non-map first packet is also a successful header upstream
        let mut io = MemoryIo::from_slice(&media_packet(11, 0, 0, 0, &[1, 2, 3]));
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(ctx.streams.is_empty());
    }

    #[test]
    fn header_rejects_sync_loss() {
        // map packet followed by garbage instead of a packet header
        let mut f = map_packet(&[], &[]);
        f.extend_from_slice(&[0u8; 4]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn pcm_sample_trimming() {
        // PCM S16LE track 0; media packet with first=4, last=12 samples.
        let map = map_packet(&[(0x8a, 0xc0, 0, vec![])], &[]);
        let umf = empty_umf_packet();
        let prefix = map.len() + umf.len();
        let payload: Vec<u8> = (0..40u8).collect();
        let field_info = (4 << 16) | 12;
        let media = media_packet(10, 0, 0, field_info, &payload);
        let f = file(&[map, umf, media, eos_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &payload[8..24]);
        assert_eq!(p.pos, (prefix + 16 + 16 + 8) as i64);
        assert_eq!(p.flags, 0);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn invalid_pcm_field_info_reads_whole_packet() {
        let map = map_packet(&[(0x8a, 0xc0, 0, vec![])], &[]);
        let payload = [7u8; 10];
        let media = media_packet(10, 0, 0, (9 << 16) | 3, &payload); // first > last
        let f = file(&[map, empty_umf_packet(), media, eos_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        // The 10-byte payload plus the 2-byte pad-to-4 tail of the packet.
        assert_eq!(p.data()[..10], payload);
        assert_eq!(p.data().len(), 12);
    }

    #[test]
    fn media_packet_without_payload_is_eof() {
        // Header and media preamble present, payload entirely missing:
        // av_get_packet reads nothing and returns AVERROR_EOF instead of an
        // empty packet (a partial read returns the bytes with the corrupt
        // flag - see truncated_media_packet_is_corrupt).
        let map = map_packet(&[(0x8b, 0xc0, 0, vec![])], &[]);
        let media = media_packet(11, 0, 0, 0, &[0u8; 16]);
        let f = file(&[map, empty_umf_packet(), media[..32].to_vec()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn truncated_media_packet_is_corrupt() {
        let map = map_packet(&[(0x8b, 0xc0, 0, vec![])], &[]);
        let mut media = media_packet(11, 0, 0, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
        media.truncate(media.len() - 3);
        let f = file(&[map, empty_umf_packet(), media]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4, 5]);
        assert_eq!(p.flags & rustmpeg_util::pkt_flag::CORRUPT, rustmpeg_util::pkt_flag::CORRUPT);
    }

    #[test]
    fn flt_index_and_seek() {
        // map + FLT (2 map entries) + two media packets + EOS
        let map = map_packet(&[(0x8b, 0xc0, 0, vec![])], &[]);
        let flt_entries_pos = [0u32, 6];
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::FLT);
        w.wl32(2); // fields per map
        w.wl32(2); // map count
        for p in flt_entries_pos {
            w.wl32(p);
        }
        w.update_packet_size(0);
        let flt = w.data;
        let media0 = media_packet(11, 0, 0, 0, &[0u8; 16]);
        let media1 = media_packet(11, 0, 2, 0, &[1u8; 16]);
        let f = file(&[map.clone(), flt, empty_umf_packet(), media0, media1, eos_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        // No material tags in this synthetic file: gxf_seek's
        // `timestamp - start_time` needs a start time to make sense.
        ctx.streams[0].start_time = 0;
        // index: (0,0) plus one entry per FLT map entry
        assert_eq!(d.index_entries().len(), 3);
        assert_eq!(d.index_entries()[0], GxfIndexEntry { pos: 0, timestamp: 0, flags: 0 });
        assert_eq!(d.index_entries()[1].timestamp, 1);
        assert_eq!(d.index_entries()[2].timestamp, 3);
        // seek to field 2: goes to the FLT entry for timestamp 3 (backward),
        // then resyncs to the next media packet with field >= 2.
        d.read_seek(&mut ctx, &mut io, 2, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.dts, 2);
        assert_eq!(p.data(), &[1u8; 16]);
        // a timestamp past the end finds no packet -> -1
        assert_eq!(d.read_seek(&mut ctx, &mut io, 1000, false).unwrap_err(), -1);
        // gxf_seek uses the *target stream's* start_time: with start_time 3
        // the request for field 0 is clamped to 3, and resync lands on the
        // last media packet (field 2, within the 4-field tolerance).
        ctx.new_stream();
        ctx.streams[1].start_time = 3;
        d.seek_stream(&mut ctx, &mut io, 1, 0).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.dts, 2);
        // Stream 0 (start_time 0) is not clamped and lands on field 0.
        d.seek_stream(&mut ctx, &mut io, 0, 0).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.dts, 0);
        // Out-of-range stream indexes are rejected instead of indexing out
        // of bounds.
        assert_eq!(d.seek_stream(&mut ctx, &mut io, 2, 0).unwrap_err(), -22);
        // no streams -> EINVAL
        let mut d2 = GxfDemuxer::new();
        let mut ctx2 = AVFormatContext::new("t.gxf");
        assert_eq!(d2.read_seek(&mut ctx2, &mut io, 0, false).unwrap_err(), -22);
    }

    #[test]
    fn ignidx_skips_index() {
        let map = map_packet(&[(0x8b, 0xc0, 0, vec![])], &[]);
        let mut w = BufWriter::new();
        write_packet_header(&mut w, pkt_type::FLT);
        w.wl32(1);
        w.wl32(1);
        w.wl32(1);
        w.update_packet_size(0);
        let f = file(&[map, w.data, eos_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        ctx.flags |= flags::IGNIDX;
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(d.index_entries().is_empty());
    }

    #[test]
    fn read_timestamp_resyncs() {
        let map = map_packet(&[(0x8b, 0xc0, 0, vec![])], &[]);
        let umf = empty_umf_packet();
        let prefix = map.len() + umf.len();
        let m0 = media_packet(11, 0, 0, 0, &[0u8; 16]);
        let m1 = media_packet(11, 0, 2, 0, &[1u8; 16]);
        let f = file(&[map, umf, m0.clone(), m1, eos_packet()]);
        let d = GxfDemuxer::new();
        let mut io = MemoryIo::from_slice(&f);

        // From the start: the first media packet.
        let (ts, pos) = d.read_timestamp(&mut io, 0, f.len() as i64);
        assert_eq!(ts, 0);
        assert_eq!(pos, prefix as i64);

        // From inside the first packet's payload: the second one.
        let (ts, pos) = d.read_timestamp(&mut io, (prefix + 16 + 16 + 4) as i64, f.len() as i64);
        assert_eq!(ts, 2);
        assert_eq!(pos, (prefix + m0.len()) as i64);

        // A too-small interval finds nothing and leaves the position at the
        // point the scan stopped.
        let (ts, pos) = d.read_timestamp(&mut io, 0, 8);
        assert_eq!(ts, AV_NOPTS_VALUE);
        assert!((0..=f.len() as i64).contains(&pos));
    }

    // --------------------------------------------------------------- muxer

    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    fn video_ctx(url: &str, height: i32, codec_id: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new(url);
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id);
        st.codecpar.height = height;
        st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        ctx
    }

    fn audio_ctx(url: &str, rate: i32, channels: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new(url);
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.sample_rate = rate;
        st.codecpar.ch_layout = ChannelLayout::from_mask(if channels == 1 { 0x4 } else { 0x3 });
        ctx
    }

    /// Mux `packets` for `ctx`, returning the patched output bytes.
    fn mux_all(ctx: &mut AVFormatContext, mux: &mut GxfMuxer, packets: &[&[u8]]) -> Vec<u8> {
        let mut io = MemoryIo::new_writable();
        mux.write_header(ctx, &mut io).unwrap();
        for data in packets {
            let mut pkt = AVPacket::new(data);
            pkt.stream_index = 0;
            mux.write_packet(ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer(ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch(&mut bytes);
        bytes
    }

    /// Packet types in file order.
    fn packet_types(bytes: &[u8]) -> Vec<(usize, u8, usize)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos + 16 <= bytes.len() {
            let t = bytes[pos + 5];
            let size = u32::from_be_bytes([bytes[pos + 6], bytes[pos + 7], bytes[pos + 8], bytes[pos + 9]]) as usize;
            out.push((pos, t, size));
            assert!(size >= 16);
            pos += size;
        }
        assert_eq!(pos, bytes.len(), "trailing garbage");
        out
    }

    #[test]
    fn output_format_desc_matches_gxf_muxer() {
        let d = output_format_desc();
        assert_eq!(d.name, "gxf");
        assert_eq!(d.extensions, Some("gxf"));
        assert_eq!(d.mime_type, None);
        assert_eq!(d.flags, 0);
        assert_eq!(d.video_codec, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(d.audio_codec, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(d.subtitle_codec, AV_CODEC_ID_NONE);
    }

    #[test]
    fn codec_tag_and_lines_tables() {
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_MPEG2VIDEO), 11);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_MPEG1VIDEO), 22);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_MJPEG), 3);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_DVVIDEO), 13);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_PCM_S16LE), 10);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_PCM_S24LE), 9);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_AC3), 17);
        assert_eq!(gxf_codec_get_tag(AV_CODEC_ID_H264), 0);
        assert_eq!(gxf_find_lines_index(480), Some(1));
        assert_eq!(gxf_find_lines_index(512), Some(1));
        assert_eq!(gxf_find_lines_index(576), Some(2));
        assert_eq!(gxf_find_lines_index(608), Some(2));
        assert_eq!(gxf_find_lines_index(1080), Some(4));
        assert_eq!(gxf_find_lines_index(720), Some(6));
        assert_eq!(gxf_find_lines_index(481), None);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S16LE), 16);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S24LE), 24);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_MPEG2VIDEO), 0);
    }

    #[test]
    fn material_size_rule() {
        // avio_size() at the trailer rewrite: 0 until the 256 KiB file AVIO
        // buffer has been flushed, then the final size in KiB.
        assert_eq!(estimated_size(0), 0);
        assert_eq!(estimated_size(10_432), 0);
        assert_eq!(estimated_size(262_143), 0);
        assert_eq!(estimated_size(262_144), 256);
        assert_eq!(estimated_size(312_384), 305);
        assert_eq!(estimated_size(791_532), 772);
    }

    /// `MAT_SIZE` tag value of a map packet.
    fn mat_size(map: &[u8]) -> Option<u32> {
        map.windows(6)
            .find(|w| w[0] == mat_tag::SIZE && w[1] == 4)
            .map(|w| u32::from_be_bytes([w[2], w[3], w[4], w[5]]))
    }

    #[test]
    fn material_size_past_avio_buffer() {
        // Below the 256 KiB AVIO buffer nothing is flushed when the trailer
        // rewrites the map, so avio_size() is 0; four 64 KiB audio packets
        // push the finished file past it and the map then carries the final
        // size in KiB (the rule was verified against ffmpeg 9.1 output).
        let mut small = audio_ctx("out.gxf", 48000, 1);
        let mut mux = GxfMuxer::new();
        let small_bytes = mux_all(&mut small, &mut mux, &[&[0u8; 100]]);
        assert!(small_bytes.len() < AVIO_OUTPUT_BUFFER_SIZE as usize);
        assert_eq!(mat_size(&mux.map_packet(small_bytes.len() as i64)), Some(0));

        let mut ctx = audio_ctx("out.gxf", 48000, 1);
        let mut mux = GxfMuxer::new();
        let payload = vec![0u8; GXF_AUDIO_PACKET_SIZE as usize];
        let pkts: Vec<&[u8]> = (0..4).map(|_| payload.as_slice()).collect();
        let bytes = mux_all(&mut ctx, &mut mux, &pkts);
        assert!(bytes.len() > AVIO_OUTPUT_BUFFER_SIZE as usize);
        let map = mux.map_packet(bytes.len() as i64);
        assert_eq!(mat_size(&map), Some((bytes.len() / 1024) as u32));
        // patch() rewrote the header map in the finished file.
        assert_eq!(&bytes[..map.len()], map.as_slice());
    }

    #[test]
    fn mpeg_auxiliary_starting_line_by_height() {
        // gxf_write_mpeg_auxiliary: VBI heights start at line 7, NTSC at 20,
        // everything else (PAL) at 23; nl16 is the height in 16-line blocks.
        for (height, line) in [(480, 20), (512, 7), (576, 23), (608, 7)] {
            let mut ctx = video_ctx("out.gxf", height, AV_CODEC_ID_MPEG2VIDEO);
            let mut mux = GxfMuxer::new();
            let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 4]]);
            for needle in [
                format!("Sl {line}\n"),
                format!("nl16 {}\n", (height + 15) / 16),
            ] {
                let needle = needle.into_bytes();
                assert!(
                    bytes.windows(needle.len()).any(|w| w == needle.as_slice()),
                    "height {height}: missing {:?}",
                    String::from_utf8_lossy(&needle)
                );
            }
        }
    }

    #[test]
    fn flt_packet_index_math() {
        // fields_per_flt = (nb_fields+1)/1000 + 1 and entry i is
        // flt_entries[(i*fields_per_flt)>>1] (gxf_write_flt_packet).
        let mut mux = GxfMuxer::new();
        mux.nb_fields = 2001;
        mux.flt_entries = (0..1001).collect();
        let flt = mux.flt_packet();
        assert_eq!(flt.len(), 16 + 8 + 1000 * 4); // header + counts + entries
        let fields_per_flt = 3u32;
        let entries = 2001 / fields_per_flt; // 667
        assert_eq!(u32::from_le_bytes(flt[16..20].try_into().unwrap()), fields_per_flt);
        assert_eq!(u32::from_le_bytes(flt[20..24].try_into().unwrap()), entries);
        for i in 0..entries {
            let off = 24 + i as usize * 4;
            let want = mux.flt_entries[(u64::from(i) * u64::from(fields_per_flt) >> 1) as usize];
            assert_eq!(
                u32::from_le_bytes(flt[off..off + 4].try_into().unwrap()),
                want,
                "entry {i}"
            );
        }
        assert!(flt[24 + entries as usize * 4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn mux_header_layout() {
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0, 0, 1, 0, 8]]);
        let types: Vec<u8> = packet_types(&bytes).iter().map(|&(_, t, _)| t).collect();
        assert_eq!(types, [pkt_type::MAP, pkt_type::FLT, pkt_type::UMF, pkt_type::MEDIA, pkt_type::EOS]);
        assert_eq!(mux.map_offsets, [0]);
        // The patched header packets are identical to their regenerators.
        assert_eq!(&bytes[0..mux.map_packet(bytes.len() as i64).len()], mux.map_packet(bytes.len() as i64).as_slice());
        assert_eq!(mux.flt_packet().len(), 4024);
    }

    #[test]
    fn mux_midstream_maps_and_patch() {
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        let payloads: Vec<[u8; 4]> = (0..200u32).map(|i| i.to_be_bytes()).collect();
        let refs: Vec<&[u8]> = payloads.iter().map(|p| p.as_slice()).collect();
        let bytes = mux_all(&mut ctx, &mut mux, &refs);
        // header map + one every 97 media packets
        assert_eq!(mux.map_offsets.len(), 3);
        let map = mux.map_packet(bytes.len() as i64);
        let flt = mux.flt_packet();
        let umf = mux.umf_packet();
        for &off in &mux.map_offsets {
            let off = off as usize;
            assert_eq!(&bytes[off..off + map.len()], map.as_slice());
        }
        let flt_off = mux.map_offsets[0] as usize + map.len();
        assert_eq!(&bytes[flt_off..flt_off + flt.len()], flt.as_slice());
        let umf_off = flt_off + flt.len();
        assert_eq!(&bytes[umf_off..umf_off + umf.len()], umf.as_slice());
        // no EOS before the end, and the EOS is the last packet
        let types = packet_types(&bytes);
        assert_eq!(types.last().unwrap().1, pkt_type::EOS);
        assert_eq!(types.iter().filter(|(_, t, _)| *t == pkt_type::EOS).count(), 1);
        assert_eq!(types.iter().filter(|(_, t, _)| *t == pkt_type::MAP).count(), 3);
        assert_eq!(types.iter().filter(|(_, t, _)| *t == pkt_type::MEDIA).count(), 200);
        // patching is idempotent
        let mut again = bytes.clone();
        mux.patch(&mut again);
        assert_eq!(again, bytes);
    }

    #[test]
    fn mux_media_packet_sizes() {
        // MPEG-2 video: odd payload is padded to 4 bytes in the media packet.
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 5]]);
        let media = packet_types(&bytes).into_iter().find(|(_, t, _)| *t == pkt_type::MEDIA).unwrap();
        assert_eq!(media.2, 16 + 16 + 8); // header + preamble + padded payload
        // preamble size field (24 bit, big-endian at +14..+17 of the packet)
        let size = u32::from_be_bytes([0, bytes[media.0 + 23], bytes[media.0 + 24], bytes[media.0 + 25]]);
        assert_eq!(size, 8);
        // PCM audio: the payload is padded to GXF_AUDIO_PACKET_SIZE.
        let mut ctx = audio_ctx("out.gxf", 48000, 1);
        let mut mux = GxfMuxer::new();
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 100]]);
        let media = packet_types(&bytes).into_iter().find(|(_, t, _)| *t == pkt_type::MEDIA).unwrap();
        assert_eq!(media.2, 16 + 16 + GXF_AUDIO_PACKET_SIZE as usize);
        let fi = u32::from_be_bytes([bytes[media.0 + 16 + 6], bytes[media.0 + 16 + 7], bytes[media.0 + 16 + 8], bytes[media.0 + 16 + 9]]);
        assert_eq!(fi, 32768); // last sample = (100 + 65436) / 2
    }

    #[test]
    fn mux_field_numbers_and_pts_overrides() {
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        for _ in 0..3 {
            let pkt = AVPacket::new(&[0u8; 4]);
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        }
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        let fields: Vec<u32> = packet_types(&bytes)
            .into_iter()
            .filter(|(_, t, _)| *t == pkt_type::MEDIA)
            .map(|(pos, _, _)| u32::from_be_bytes([bytes[pos + 18], bytes[pos + 19], bytes[pos + 20], bytes[pos + 21]]))
            .collect();
        assert_eq!(fields, [0, 2, 4]);
        assert_eq!(mux.streams[0].pkt_cnt, 3);
        assert_eq!(mux.nb_fields, 6);
        assert_eq!(mux.flt_entries.len(), 3);
    }

    fn stream_ctx(
        codec_type: i32,
        codec_id: i32,
        order: u32,
        sample_rate: u32,
    ) -> GxfStreamContext {
        GxfStreamContext { sample_rate, order, codec_id, codec_type, ..GxfStreamContext::default() }
    }

    fn small_pkt(stream_index: i32) -> AVPacket {
        let mut p = AVPacket::new(&[0u8; 8]);
        p.stream_index = stream_index;
        p.dts = 0;
        p.pts = 0;
        p
    }

    #[test]
    fn compare_field_nb_orders_by_field_then_stream() {
        let streams = [
            stream_ctx(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, 2, 0),
            stream_ctx(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, 1, 48000),
        ];
        let il = GxfInterleaver::new(&streams, AVRational::new(1001, 60000));
        let mut a = small_pkt(1);
        let mut v = small_pkt(0);
        // Equal field number: lower order (audio) comes first.
        assert!(!il.compare_field_nb(&a, &v));
        assert!(il.compare_field_nb(&v, &a));
        // Field number dominates stream order.
        v.dts = 2;
        assert!(il.compare_field_nb(&v, &a));
        assert!(!il.compare_field_nb(&a, &v));
        // Audio dts is rescaled to field numbers (1001/60000) and rounded
        // to even: 16000 audio ticks ~ 19.98 fields -> 20.
        a.dts = 16000;
        v.dts = 266;
        assert!(il.compare_field_nb(&v, &a));
        assert!(!il.compare_field_nb(&a, &v));
        // ... and masked to even: 800 ticks -> 0.999 -> UP 1 -> 0, so the
        // audio packet is not after field 0.
        a.dts = 800;
        v.dts = 0;
        assert!(!il.compare_field_nb(&a, &v));
    }

    #[test]
    fn interleaver_orders_by_field_and_stream() {
        let streams = [
            stream_ctx(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, 2, 0),
            stream_ctx(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, 1, 48000),
        ];
        let mut il = GxfInterleaver::new(&streams, AVRational::new(1001, 60000));
        let mut out = Vec::new();
        // Video packets first; the later audio packet is inserted before
        // them because its field number is 0 and its stream order is lower.
        for _ in 0..3 {
            il.interleave(Some(small_pkt(0)), false, &mut out);
        }
        assert!(out.is_empty());
        il.interleave(Some(small_pkt(1)), false, &mut out);
        // Both interleaved streams now have a queued packet -> head written.
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].stream_index, 1);
        il.interleave(None, true, &mut out);
        let order: Vec<(i32, i64)> = out.iter().map(|p| (p.stream_index, p.dts)).collect();
        assert_eq!(order, [(1, 0), (0, 0), (0, 2), (0, 4)]);
        assert_eq!(il.queued(), 0);
    }

    #[test]
    fn interleaver_max_interleave_delta_forces_output() {
        let streams = [
            stream_ctx(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, 3, 0),
            stream_ctx(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, 2, 48000),
            stream_ctx(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, 1, 0),
        ];
        let mut il = GxfInterleaver::new(&streams, AVRational::new(1001, 60000));
        let mut out = Vec::new();
        il.interleave(Some(small_pkt(1)), false, &mut out);
        assert!(out.is_empty());
        // Video field dts = 2 * packet count. 10 s = field 600 (10_010_000
        // AV ticks), so the 301st video packet flushes the queued audio one
        // even though the (packet-less) data stream is still "missing".
        for _ in 0..300 {
            il.interleave(Some(small_pkt(0)), false, &mut out);
        }
        assert!(out.is_empty());
        il.interleave(Some(small_pkt(0)), false, &mut out);
        // The audio packet flushes, and the drain loop's next per_dts call
        // still sees a >10 s gap between the new head and the last queued
        // video packet, so exactly one video packet follows it.
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].stream_index, 1);
        assert_eq!(out[0].dts, 0);
        assert_eq!(out[1].stream_index, 0);
        assert_eq!(out[1].dts, 0);
        il.interleave(None, true, &mut out);
        assert_eq!(out.len(), 302);
        assert_eq!(il.queued(), 0);
    }

    #[test]
    fn mux_rejects_invalid_parameters() {
        let mut mux = GxfMuxer::new();
        let mut io = MemoryIo::new_writable();

        // audio: codec, rate, channels
        let mut ctx = audio_ctx("out.gxf", 44100, 1);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        let mut ctx = audio_ctx("out.gxf", 48000, 2);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        let mut ctx = AVFormatContext::new("out.gxf");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S24LE);
            st.codecpar.sample_rate = 48000;
            st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        }
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);

        // video: unsupported resolution, unsupported codec, not first
        let mut ctx = video_ctx("out.gxf", 240, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_H264);
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -1);
        let mut ctx = audio_ctx("out.gxf", 48000, 1);
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO);
            st.codecpar.height = 480;
        }
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn pts_wrap_bits_follow_avpriv_set_pts_info() {
        // Demuxer: avpriv_set_pts_info(st, 32, ...) -> 32 (the AVStream
        // default is 33).
        let map = map_packet(&[(0x8b, 0xc0, 0, vec![])], &[]);
        let f = file(&[map, empty_umf_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].pts_wrap_bits, 32);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1001, 60000));

        // Muxer: 64 bits for video and audio.
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].pts_wrap_bits, 64);
        let mut ctx = audio_ctx("out.gxf", 48000, 1);
        let mut mux = GxfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].pts_wrap_bits, 64);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 48000));
    }

    #[test]
    fn mux_timecode() {
        let mut tc = GxfTimecode::default();
        GxfMuxer::init_timecode(&mut tc, "01:02:03:04", 2).unwrap();
        assert_eq!((tc.hh, tc.mm, tc.ss, tc.ff, tc.drop), (1, 2, 3, 8, 0));
        let mut tc = GxfTimecode::default();
        GxfMuxer::init_timecode(&mut tc, "01:02:03;04", 2).unwrap();
        assert_eq!((tc.ff, tc.drop), (8, 1));
        // ff must fit in 8 bits for 1 field per frame.
        assert!(GxfMuxer::init_timecode(&mut GxfTimecode::default(), "01:02:03:127", 2).is_ok());
        assert!(GxfMuxer::init_timecode(&mut GxfTimecode::default(), "01:02:03:128", 2).is_err());
        assert!(GxfMuxer::init_timecode(&mut GxfTimecode::default(), "01:02:03:255", 1).is_ok());
        assert!(GxfMuxer::init_timecode(&mut GxfTimecode::default(), "01:02:03:256", 1).is_err());
        assert!(GxfMuxer::init_timecode(&mut GxfTimecode::default(), "garbage", 2).is_err());
        assert!(GxfMuxer::init_timecode(&mut GxfTimecode::default(), "32:00:00:00", 2).is_err());

        // The timecode track's aux data is the little-endian GXF_TIMECODE word.
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        mux.timecode = Some("01:02:03;04".into());
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 4]]);
        let word = gxf_timecode(0, 1, 1, 2, 3, 8).to_le_bytes();
        assert!(bytes.windows(4).any(|w| w == word), "timecode aux word not found");
    }

    #[test]
    fn demux_populates_container_metadata() {
        // timecode track (type 7) with 2 fields per frame and an aux word.
        let mut tags = vec![track_tag::FPF, 4, 0, 0, 0, 2];
        tags.extend_from_slice(&[track_tag::AUX, 8]);
        tags.extend_from_slice(&0x0102_0308u64.to_le_bytes());
        let map = map_packet(&[(0x87, 0xc0, 0, tags)], &[]);
        let umf = umf_packet(0x80, 0x0102_030A, 0x0102_0310);
        let f = file(&[map, umf, eos_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let meta = ctx.metadata.as_ref().expect("metadata");
        let get = |k: &str| {
            meta.get(k, None, 0)
                .and_then(|e| e.value.clone())
        };
        assert_eq!(get("timecode").as_deref(), Some("01:02:03:04"));
        assert_eq!(get("timecode_at_mark_in").as_deref(), Some("01:02:03:05"));
        assert_eq!(get("timecode_at_mark_out").as_deref(), Some("01:02:03:08"));
        // The mirror fields agree with the dictionary.
        assert_eq!(d.timecode.as_deref(), Some("01:02:03:04"));
        assert_eq!(d.timecode_at_mark_in.as_deref(), Some("01:02:03:05"));
        assert_eq!(d.timecode_at_mark_out.as_deref(), Some("01:02:03:08"));

        // An invalid timecode (bit 31) sets nothing, like upstream's
        // add_timecode_metadata returning 0 early.
        let mut tags = vec![track_tag::AUX, 8];
        tags.extend_from_slice(&0x8102_0308u64.to_le_bytes());
        let map = map_packet(&[(0x87, 0xc0, 0, tags)], &[]);
        let f = file(&[map, empty_umf_packet(), eos_packet()]);
        let mut d = GxfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.gxf");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(ctx.metadata.is_none());
        assert_eq!(d.timecode, None);
    }

    #[test]
    fn mux_reads_container_metadata() {
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        av_dict_set(&mut ctx.metadata, Some("timecode"), Some("01:02:03;04"), 0);
        av_dict_set(
            &mut ctx.metadata,
            Some("creation_time"),
            Some("2020-01-01T00:00:00Z"),
            0,
        );
        let mut mux = GxfMuxer::new();
        // The metadata timecode takes precedence over the fallback field.
        mux.timecode = Some("00:00:00:00".into());
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 4]]);
        let word = gxf_timecode(0, 1, 1, 2, 3, 8).to_le_bytes();
        assert!(bytes.windows(4).any(|w| w == word), "timecode aux word not found");
        // ff_parse_creation_time_metadata(..., 1): microseconds / 1000000.
        assert_eq!(mux.creation_time, 1_577_836_800);
        let umf = mux.umf_packet();
        let ts = 1_577_836_800u64.to_le_bytes();
        assert_eq!(umf.windows(8).filter(|w| *w == ts).count(), 2); // mod + creation time
    }

    #[test]
    fn mux_metadata_fallbacks() {
        // An unparsable creation_time leaves the timestamp unchanged
        // (upstream only logs a warning) ...
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        av_dict_set(&mut ctx.metadata, Some("creation_time"), Some("garbage"), 0);
        let mut mux = GxfMuxer::new();
        mux.creation_time = 123;
        let _ = mux_all(&mut ctx, &mut mux, &[&[0u8; 4]]);
        assert_eq!(mux.creation_time, 123);

        // ... and the video stream's metadata (case-insensitively, like
        // av_dict_get without AV_DICT_MATCH_CASE) supplies the timecode.
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        ctx.streams[0]
            .metadata
            .push(("TimeCode".into(), "00:00:01:02".into()));
        let mut mux = GxfMuxer::new();
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 4]]);
        let word = gxf_timecode(0, 0, 0, 0, 1, 4).to_le_bytes(); // fields == 2
        assert!(bytes.windows(4).any(|w| w == word), "stream timecode not used");
    }

    #[test]
    fn mux_creation_time_in_umf() {
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        mux.creation_time = 1_700_000_000;
        let bytes = mux_all(&mut ctx, &mut mux, &[&[0u8; 4]]);
        let umf = mux.umf_packet();
        let ts = 1_700_000_000u64.to_le_bytes();
        assert!(umf.windows(8).any(|w| w == ts));
        assert_eq!(bytes.len(), mux.map_offsets[0] as usize + mux.map_packet(bytes.len() as i64).len()
            + mux.flt_packet().len() + umf.len() + (16 + 16 + 4) + 16);
    }

    #[test]
    fn dv_mux_demux_roundtrip() {
        let mut ctx = AVFormatContext::new("out.gxf");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DVVIDEO);
            st.codecpar.height = 480;
            st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        }
        let mut mux = GxfMuxer::new();
        let payload = [0x5au8; 4096];
        let bytes = mux_all(&mut ctx, &mut mux, &[&payload]);

        let mut d = GxfDemuxer::new();
        let mut dctx = AVFormatContext::new("out.gxf");
        let mut io = MemoryIo::from_slice(&bytes);
        d.read_header(&mut dctx, &mut io).unwrap();
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DVVIDEO);
        assert_eq!(dctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        let p = d.read_packet(&mut dctx, &mut io).unwrap();
        assert_eq!(p.data(), &payload);
        // gxf_packet sets the DV duration from the track's fields-per-frame.
        assert_eq!(p.duration, 2);
        assert_eq!(d.read_packet(&mut dctx, &mut io).unwrap_err(), AVERROR_EOF);
        // DV25 (yuv420p): track type 5, media type 13, and the DV auxiliary
        // word marks DVCAM (0x01) with valid aux data (0x40000000).
        assert_eq!(mux.streams[0].track_type, 5);
        assert_eq!(mux.streams[0].media_type, 13);
        let aux = (0x4000_0001u64).to_le_bytes();
        assert!(bytes.windows(8).any(|w| w == aux));
    }

    #[test]
    fn mpeg_frame_parsing() {
        // GOP header: the closed flag is read at buf[i + 4] (i = index of
        // the 0xB8 byte) and latched only once.
        let mut sc = GxfStreamContext { first_gop_closed: -1, ..GxfStreamContext::default() };
        let data = [0, 0, 1, 0xb8, 0, 0, 0, 0x40, 0, 0, 0, 0];
        assert_eq!(gxf_parse_mpeg_frame(&mut sc, &data), 0); // no picture start code
        assert_eq!(sc.first_gop_closed, 1);
        // Picture start code (00 00 01 00) followed by two header bytes: the
        // C loop yields the second one as the picture type source.
        for (hdr, want) in [
            (0x08u8, AV_PICTURE_TYPE_I),
            (0x10, AV_PICTURE_TYPE_P),
            (0x18, AV_PICTURE_TYPE_B),
        ] {
            let mut sc = GxfStreamContext::default();
            // The C loop only inspects the first size-4 bytes, so the picture
            // start code needs at least 4 trailing bytes.
            let data = [0, 0, 1, 0x00, 0x08, hdr, 0xaa, 0xbb, 0xcc];
            assert_eq!(gxf_parse_mpeg_frame(&mut sc, &data), want);
        }
        // Too short: 0.
        let mut sc = GxfStreamContext::default();
        assert_eq!(gxf_parse_mpeg_frame(&mut sc, &[]), 0);
        assert_eq!(gxf_parse_mpeg_frame(&mut sc, &[0, 0, 1]), 0);
        // Too short: 0.
        let mut sc = GxfStreamContext::default();
        assert_eq!(gxf_parse_mpeg_frame(&mut sc, &[]), 0);
        assert_eq!(gxf_parse_mpeg_frame(&mut sc, &[0, 0, 1]), 0);
    }

    #[test]
    fn patch_short_buffer_is_safe() {
        let mux = GxfMuxer::new();
        let mut empty: [u8; 0] = [];
        mux.patch(&mut empty);
        let mut tiny = [0u8; 5];
        mux.patch(&mut tiny);
        assert_eq!(tiny, [0u8; 5]);
    }

    #[test]
    fn sscanf_timecode_fields() {
        assert_eq!(sscanf_timecode("01:02:03:04"), Some((1, 2, 3, ':', 4)));
        assert_eq!(sscanf_timecode("1:2:3;4"), Some((1, 2, 3, ';', 4)));
        assert_eq!(sscanf_timecode(" 1:2:3.4"), Some((1, 2, 3, '.', 4)));
        // scanf's literal ':' does not skip whitespace
        assert_eq!(sscanf_timecode(" 1 : 2 : 3 . 4"), None);
        assert_eq!(sscanf_timecode("1:2:3"), None);
        assert_eq!(sscanf_timecode("1:2:x:4"), None);
        assert_eq!(sscanf_timecode(""), None);
    }

    #[test]
    fn av_double2int_is_ieee_bits() {
        assert_eq!(av_double2int(1.0), 0x3ff0_0000_0000_0000);
        assert_eq!(av_double2int(0.0), 0);
    }

    // ---------------------------------------------------------- pcm_rechunk

    fn mono_s16_par(rate: i32) -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.sample_rate = rate;
        par.ch_layout = ChannelLayout::from_mask(0x4); // mono
        par
    }

    fn packet_of(data: &[u8], pts: i64) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.dts = pts;
        p.time_base = AVRational::new(1, 48000);
        p
    }

    /// Every packet `bsf` outputs right now (`Ok` until EAGAIN/EOF).
    fn drain_outputs(bsf: &mut PcmRechunk) -> Vec<AVPacket> {
        let mut out = Vec::new();
        loop {
            match bsf.receive_packet() {
                Ok(p) => out.push(p),
                Err(_) => break,
            }
        }
        out
    }

    #[test]
    fn pcm_rechunk_accumulates_and_pads() {
        let mut bsf = PcmRechunk::new();
        bsf.nb_out_samples = 8;
        bsf.init(&mono_s16_par(48000)).unwrap();
        assert_eq!(bsf.sample_size(), 2);
        assert_eq!(bsf.time_base_out(), AVRational::new(1, 48000));

        // 10 samples in packets of 3 (last one 1 sample).
        let pcm: Vec<u8> = (0..10u16).flat_map(|s| (s * 111).to_le_bytes()).collect();
        let mut outs = Vec::new();
        for (i, chunk) in pcm.chunks(6).enumerate() {
            bsf.send_packet(packet_of(chunk, 100 + 3 * i as i64)).unwrap();
            outs.extend(drain_outputs(&mut bsf));
        }
        bsf.send_eof();
        outs.extend(drain_outputs(&mut bsf));

        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].data(), &pcm[..16]);
        assert_eq!(outs[0].duration, 8);
        assert_eq!(outs[0].pts, 100);
        // The second chunk starts inside the 3rd input packet, whose pts was
        // shifted by the 2 samples already drained (106 + 2).
        assert_eq!(outs[1].pts, 108);
        assert_eq!(outs[1].data()[..4], pcm[16..]);
        assert!(outs[1].data()[4..].iter().all(|&b| b == 0)); // silence
        assert_eq!(outs[1].duration, 8); // padded to a full chunk
        assert_eq!(bsf.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn pcm_rechunk_no_pad_emits_short_tail() {
        let mut bsf = PcmRechunk::new();
        bsf.nb_out_samples = 8;
        bsf.pad = false;
        bsf.init(&mono_s16_par(48000)).unwrap();
        bsf.send_packet(packet_of(&[1u8; 20], 0)).unwrap(); // 10 samples
        let mut outs = drain_outputs(&mut bsf);
        bsf.send_eof();
        outs.extend(drain_outputs(&mut bsf));
        let sizes: Vec<usize> = outs.iter().map(AVPacket::size).collect();
        assert_eq!(sizes, [16, 4]);
        assert_eq!(outs[1].duration, 2);
    }

    #[test]
    fn pcm_rechunk_frame_rate_sizes() {
        // 48000 Hz at 30000/1001 fps gives 1601.6 samples per frame, so the
        // chunk sizes alternate 1602/1601 exactly like av_rescale_q.
        let mut bsf = PcmRechunk::new();
        bsf.frame_rate = AVRational::new(30000, 1001);
        bsf.init(&mono_s16_par(48000)).unwrap();
        bsf.send_packet(packet_of(&[0u8; 40000], 0)).unwrap();
        let outs = drain_outputs(&mut bsf);
        let sizes: Vec<usize> = outs.iter().take(5).map(AVPacket::size).collect();
        assert_eq!(sizes, [3204, 3202, 3204, 3202, 3204]);
        for p in &outs {
            assert_eq!(p.duration, (p.size() / 2) as i64);
        }
    }

    #[test]
    fn pcm_rechunk_init_errors() {
        let mut bsf = PcmRechunk::new();
        // not in the filter's codec list
        let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(bsf.init(&par).unwrap_err(), -22);
        // sample rate 0
        assert_eq!(bsf.init(&mono_s16_par(0)).unwrap_err(), -22);
        // no channels
        let mut par = mono_s16_par(48000);
        par.ch_layout = ChannelLayout::default();
        assert_eq!(bsf.init(&par).unwrap_err(), -22);
        // min_samples <= 0
        let mut bsf = PcmRechunk::new();
        bsf.nb_out_samples = 0;
        assert_eq!(bsf.init(&mono_s16_par(48000)).unwrap_err(), -22);
        // frame_rate so high that one tick rescales to 0 samples
        let mut bsf = PcmRechunk::new();
        bsf.frame_rate = AVRational::new(1, 100000);
        assert_eq!(bsf.init(&mono_s16_par(48000)).unwrap_err(), -22);
    }

    #[test]
    fn pcm_rechunk_send_after_eof() {
        let mut bsf = PcmRechunk::new();
        bsf.nb_out_samples = 4;
        bsf.init(&mono_s16_par(48000)).unwrap();
        bsf.send_eof();
        assert_eq!(bsf.send_packet(packet_of(&[0u8; 8], 0)).unwrap_err(), -22);
        assert_eq!(bsf.receive_packet().unwrap_err(), AVERROR_EOF);
        // An empty packet is EOF as well (AVPACKET_IS_EMPTY).
        let mut bsf = PcmRechunk::new();
        bsf.init(&mono_s16_par(48000)).unwrap();
        bsf.send_packet(AVPacket::new(&[])).unwrap();
        assert_eq!(bsf.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn pcm_rechunk_flush_resets() {
        let mut bsf = PcmRechunk::new();
        bsf.nb_out_samples = 8;
        bsf.init(&mono_s16_par(48000)).unwrap();
        bsf.send_packet(packet_of(&[1u8; 10], 0)).unwrap();
        assert!(drain_outputs(&mut bsf).is_empty()); // 5 samples buffered
        bsf.flush();
        bsf.send_packet(packet_of(&[2u8; 16], 0)).unwrap();
        let outs = drain_outputs(&mut bsf);
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].data(), &[2u8; 16]);
        assert_eq!(outs[0].duration, 8);
    }

    #[test]
    fn audio_rechunker_matches_gxf_muxer() {
        let bsf = GxfMuxer::audio_rechunker(&mono_s16_par(48000)).unwrap();
        assert_eq!(bsf.nb_out_samples, GXF_SAMPLES_PER_FRAME);
        assert!(bsf.pad);
        assert_eq!(bsf.sample_size(), 2);
        assert_eq!(bsf.time_base_out(), AVRational::new(1, 48000));
    }

    #[test]
    fn mux_nonseekable_rejected() {
        let mut ctx = video_ctx("out.gxf", 480, AV_CODEC_ID_MPEG2VIDEO);
        let mut mux = GxfMuxer::new();
        assert_eq!(GxfMuxer::default().pb_seekable, AVIO_SEEKABLE_NORMAL);
        mux.pb_seekable = 0; // a pipe
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            mux.write_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
        assert!(io.as_bytes().is_empty());
        // The same muxer accepts a seekable output.
        mux.pb_seekable = AVIO_SEEKABLE_NORMAL;
        mux.write_header(&mut ctx, &mut io).unwrap();
    }
}
