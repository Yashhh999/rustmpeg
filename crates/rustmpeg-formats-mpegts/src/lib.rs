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

#![forbid(unsafe_code)]

pub mod audio_frames;
pub mod crc;
pub mod demux;
pub mod mux;

pub use demux::MpegTsDemuxer;
pub use demux::MpegTsRawDemuxer;
pub use mux::MpegTsMuxer;
