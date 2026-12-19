//! `rustmpeg-formats-mpegps` — `MPEG-PS`/`VOB` program stream demuxer and muxer.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/mpeg.c` (`mpegps_*` half): probe heuristics, PES header
//!   parsing for MPEG-1 and MPEG-2 program streams, program stream map
//!   parsing, DVD `PRIVATE_STREAM_1`/`PRIVATE_STREAM_2` (NAV, AC-3, LPCM,
//!   MLP, DTS) handling, Sofdec/IMKH sniffing, stream discovery.
//! - `libavformat/mpeg.h` (start codes, `ff_parse_pes_pts`,
//!   `lpcm_freq_tab`).
//! - `libavformat/mpegenc.c` ([`mux`]): the MPEG-1/2 program stream muxer
//!   shared by the `mpeg`, `vcd`, `vob`, `svcd` and `dvd` output formats
//!   (pack/system headers, PES packetisation, DVD NAV packs, VCD padding,
//!   interleaving by buffer occupancy).
//! - `libavformat/mpegvideodec.c` ([`mpegvideo`]): the raw MPEG-1/2 video
//!   demuxer (probe heuristic + `FF_DEF_RAWVIDEO_DEMUXER` plumbing from
//!   `rawdec.c`, `AVSTREAM_PARSE_FULL_RAW` via the splitter below).
//! - Elementary packetization mirroring `AVSTREAM_PARSE_FULL`
//!   (`mpegvideo_parser.c`, `mpegaudio_parser.c`, `ac3_parser.c`) and the
//!   timestamp interpolation pipeline in `libavformat/demux.c`
//!   (`parse_packet`/`compute_pkt_fields`).
//! - `libavformat/mpeg.c` (vobsub half, [`vobsub`]): the `.idx`/`.sub`
//!   subtitle demuxer, plus the `FFDemuxSubtitlesQueue` pieces of
//!   `libavformat/subtitles.c` it uses.
//! - `libavformat/pcm.c`, `pcmdec.c`, `pcmenc.c` ([`pcm`]): the shared PCM
//!   packet-size/read/seek helpers, the raw PCM demuxers (including `sln`)
//!   and muxers, and `libavcodec`'s bits-per-sample helpers.
//!
//! Entry status (`.rustmpeg/PROGRESS.json`): `mpegenc.c`,
//! `mpegvideodec.c` were already ported; this wave adds `pcm.c`,
//! `pcmdec.c`, `pcmenc.c` and completes `mpeg.c` (vobsub demuxer and
//! `mpegps_read_dts`).

#![forbid(unsafe_code)]

pub mod demux;
pub mod elementary;
pub mod mpegvideo;
pub mod mux;
pub mod parsers;
pub mod pcm;
pub mod vobsub;

pub use demux::{
    MpegDemuxContext, MpegPsDemuxer, PACK_START_CODE, PADDING_STREAM, PRIVATE_STREAM_1,
    PRIVATE_STREAM_2, PROGRAM_STREAM_MAP, PesHeader, SYSTEM_HEADER_START_CODE, parse_pes_pts,
};
pub use pcm::{
    AV_CHANNEL_LAYOUT_MONO, PCM_DEMUX_FORMATS, PCM_MUX_FORMATS, PcmAudioDemuxerContext,
    PcmDemuxer, PcmFormat, PcmMuxer, SLN_FORMAT, av_get_bits_per_sample,
    av_get_exact_bits_per_sample, ff_pcm_default_packet_size, ff_pcm_read_packet,
    ff_pcm_read_seek, ff_raw_write_packet, find_demux_format, find_mux_format,
};
pub use mpegvideo::MpegVideoDemuxer;
pub use mux::{CpbProperties, MpegPsMuxKind, MpegPsMuxer};
pub use parsers::{ElementarySplitter, SplitOutput};
pub use vobsub::{SubSort, SubtitleQueue, VobSubDemuxer};
