//! `rustmpeg-formats-mpegts` — MPEG-2 Transport Stream demuxer & muxer.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/mpegts.c` + `mpegts.h` (demuxer: packet-size detection,
//!   probe, PAT/PMT/SDT section assembly with CRC-32/MPEG-2, PES assembly,
//!   PCR extraction, stream type + descriptor mapping, elementary audio
//!   frame splitting mirroring the default `AVSTREAM_PARSE_FULL` parser)
//! - `libavformat/mpegtsenc.c` (muxer: PAT/PMT/SDT with CRC-32/MPEG-2,
//!   PES header writing with PTS/DTS, PCR insertion, adaptation-field
//!   stuffing, continuity counters, audio PES accumulation)
//! - `libavformat/id3v2.c` timed-ID3 metadata (the frame/dictionary subset
//!   that reaches stream metadata, in `demux/id3v2.rs`)
//! - `libavformat/demux.c` timestamp wrap handling (`update_wrap_reference`,
//!   `wrap_timestamp`)
//! - `libavformat/seek.c` timestamp seeking driven by `mpegts_get_dts` (the
//!   `read_timestamp` callback), exposed as
//!   [`MpegTsDemuxer::read_seek_file`] / [`MpegTsDemuxer::read_seek_time`]
//!   and [`MpegTsRawDemuxer::read_seek_file`] /
//!   [`MpegTsRawDemuxer::read_seek_time`] over the `rustmpeg-format-core`
//!   seek port
//! - `libavformat/isom.c` `ff_mp4_read_dec_config_descr` + `libavcodec/
//!   mpeg4audio.c` AudioSpecificConfig parsing for MPEG-4 SL/IOD/FMC/M4OD
//!   decoder-config extradata synthesis (`demux/mp4_descr.rs`)
//! - `getstr8()` DVB text string conversion (`CONFIG_ICONV` encoding table,
//!   UCS-2BE, UTF-8, GB2312, KSC_5601, ISO-8859-x and the raw-copy fallback)
//!   in `demux/dvb_string.rs`
//! - `detect_bdmv_dovi_group()` / `create_stream_groups()` and the LCEVC /
//!   Dolby Vision stream-group bookkeeping exposed through
//!   [`MpegTsDemuxer::stream_groups`] (`demux/sections.rs`)

#![forbid(unsafe_code)]

pub mod audio_frames;
pub mod crc;
pub mod demux;
pub mod mux;

pub use demux::MpegTsDemuxer;
pub use demux::MpegTsRawDemuxer;
pub use mux::MpegTsMuxer;
