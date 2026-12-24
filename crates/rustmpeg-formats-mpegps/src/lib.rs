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
//!   (`mpegvideo_parser.c`, `mpegaudio_parser.c`, `ac3_parser.c`,
//!   `dca_parser.c`) and the timestamp interpolation pipeline in
//!   `libavformat/demux.c` (`parse_packet`/`compute_pkt_fields`), plus
//!   `update_wrap_reference`/`wrap_timestamp`/`update_timestamps` for 33-bit
//!   PES timestamp unwrapping ([`MpegPsDemuxer::set_correct_ts_overflow`]).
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
//! `mpegps_read_dts`). Extension: `dca_parser.c` (DCA elementary frame parser
//! in [`parsers`]) and the `libavformat/demux.c` 33-bit timestamp wrap handling
//! in [`demux`].
//!
//! # Audit against FFmpeg release/9.1
//!
//! Line-by-line audit of the five files in scope plus `mpeg.h`. "Ported"
//! means the function exists with the same control flow; the notes column
//! records model limits or intentional extensions only.
//!
//! ## libavformat/mpeg.c (demux half) -> [`demux`]
//!
//! | Function | Ported | Notes |
//! | --- | --- | --- |
//! | `check_pes` | yes | |
//! | `check_pack_header` | yes | |
//! | `mpegps_probe` | yes | |
//! | `mpegps_read_header` | yes | `AVFMTCTX_NOHEADER` has no `AVFormatContext` field |
//! | `get_pts` | yes | |
//! | `find_next_start_code` | yes | |
//! | `mpegps_psm_parse` | yes | |
//! | `mpegps_read_pes_header` | yes | index-entry side effect (`ff_reduce_index`/`av_add_index_entry`) not modelled: the core has no `AVIndexEntry`. Length-0 video PES is parsed by scanning to the next PS-level start code (an extension: upstream fails the stuffing check) |
//! | `mpegps_read_packet` | yes | `request_probe`/`need_parsing` have no `AVStream` fields; `st->discard` is modelled; a declared payload with zero bytes read is surfaced as `AVERROR_EOF` (upstream returns an empty packet) |
//! | `update_wrap_reference`, `wrap_timestamp`, `update_timestamps` (demux.c) | yes | applied before the parser stage; `AVFormatContext.correct_ts_overflow` via [`MpegPsDemuxer::set_correct_ts_overflow`]; `AVProgram` handling included |
//! | `mpegps_read_dts` | yes | |
//! | `ff_mpegps_demuxer` | yes | [`MpegPsDemuxer`] `InputFormat` impl |
//!
//! ## libavformat/mpeg.c (vobsub half) -> [`vobsub`]
//!
//! | Function | Ported | Notes |
//! | --- | --- | --- |
//! | `vobsub_probe` | yes | |
//! | `vobsub_read_close` | yes | exposed through `read_trailer` (no `read_close` hook) |
//! | `vobsub_read_header` | yes | `AVBPrint`/`avio_get_str` map to `String` |
//! | `vobsub_read_packet` | yes | upstream's `int` size/position math is modelled in `i64`; a negative `avio_read` is surfaced instead of growing the packet |
//! | `vobsub_read_seek` | yes | |
//! | `ff_vobsub_demuxer`, `sub_name` option | yes | [`VobSubDemuxer`] `InputFormat` impl, `sub_name` field |
//!
//! Supporting `libavformat/subtitles.c` pieces used by vobsub:
//! `ff_subtitles_queue_insert`, `cmp_pkt_sub_ts_pos`, `cmp_pkt_sub_pos_ts`,
//! `drop_dups`, `ff_subtitles_queue_finalize`, `ff_subtitles_queue_read_packet`,
//! `search_sub_ts`, `ff_subtitles_queue_seek`, `ff_subtitles_queue_clean`:
//! all ported in [`SubtitleQueue`] (qsort is unstable in C and stable in Rust;
//! keys are distinct for valid indexes).
//!
//! ## libavformat/mpeg.h -> [`demux`], [`elementary`]
//!
//! | Item | Ported | Notes |
//! | --- | --- | --- |
//! | start-code, stream-id and stream-type constants | yes | |
//! | `lpcm_freq_tab` | yes | `elementary::LPCM_FREQ_TAB` |
//! | `ff_parse_pes_pts` | yes | [`parse_pes_pts`] |
//!
//! ## libavformat/mpegenc.c -> [`mux`]
//!
//! | Function | Ported | Notes |
//! | --- | --- | --- |
//! | `put_pack_header` | yes | `PutBitContext` modelled bit-exactly |
//! | `put_system_header` | yes | |
//! | `get_system_header_size` | yes | |
//! | `mpeg_mux_init` | yes | CPB side data through `set_cpb_properties`; `packet_size`/`max_delay`/`avoid_negative_ts` through setters |
//! | `put_timestamp` | yes | |
//! | `get_vcd_padding_size` | yes | |
//! | `put_padding_packet` | yes | |
//! | `get_nb_frames` | yes | |
//! | `fifo_avio_wrapper` | yes | FIFO modelled by `VecDeque<u8>` |
//! | `flush_packet` | yes | `avio_write_marker` is a byte-less no-op |
//! | `put_vcd_padding_sector` | yes | |
//! | `remove_decoded_packets` | yes | |
//! | `output_packet` | yes | |
//! | `mpeg_mux_write_packet` | yes | |
//! | `mpeg_mux_end` | yes | |
//! | `mpeg_mux_deinit` | not modelled | `OutputFormat` has no deinit hook; Rust drops the queues |
//! | five muxer registrations | yes | [`MpegPsMuxKind`] |
//! | `muxrate` / `preload` options | yes | setters |
//!
//! ## libavformat/mpegvideodec.c -> [`mpegvideo`]
//!
//! | Function | Ported | Notes |
//! | --- | --- | --- |
//! | `mpegvideo_probe` | yes | |
//! | `FF_DEF_RAWVIDEO_DEMUXER` -> `ff_raw_video_read_header` | yes | `framerate` option, `time_base` 1/1200000, `pts_wrap_bits` 64 |
//! | `ff_raw_read_partial_packet` | yes | `avio_read_partial` is not in the local `AvioRead` trait; `avio_read` returns the same bytes for file/memory IO |
//! | `AVSTREAM_PARSE_FULL_RAW` | yes | [`ElementarySplitter`] (mpegvideo parser) |
//! | `AVFMT_GENERIC_INDEX` | not modelled | no index hook in the core |
//!
//! ## libavformat/pcm.c, pcmdec.c, pcmenc.c -> [`pcm`]
//!
//! | Function | Ported | Notes |
//! | --- | --- | --- |
//! | `ff_pcm_default_packet_size` | yes | |
//! | `ff_pcm_read_packet` | yes | |
//! | `ff_pcm_read_seek` | yes | `data_offset` is a parameter; recomputed `cur_dts` is returned |
//! | `pcm_read_header` | yes | `mime_type` AVIO option modelled by `set_io_mime_type`; `av_assert0(bits > 0)` becomes `AVERROR_INVALIDDATA` |
//! | `PCMDEF` demuxers (21) | yes | [`PCM_DEMUX_FORMATS`] |
//! | `PCMDEF` muxers (21) | yes | [`PCM_MUX_FORMATS`]; `AVFMT_NOTIMESTAMPS` / `FF_OFMT_FLAG_*` have no `OutputFormat` field |
//! | `ff_raw_write_packet` (rawenc.c) | yes | |
//! | `sln` demuxer | yes | |
//! | `pcm_options` / `sln_options` | yes | [`PcmAudioDemuxerContext`] |
//! | `av_get_bits_per_sample` / `av_get_exact_bits_per_sample` | yes | every codec id the core declares |
//!
//! ## Oracle coverage
//!
//! `tests/mpegps_oracle.rs` (PS demuxer, raw and parsed packets, `read_dts`),
//! `tests/mpegps_mux_oracle.rs` (byte-identical remux for mpeg/vcd/vob/svcd/
//! dvd, AC-3, LPCM, PCM-DVD and raw s16be LPCM), `tests/mpegps_mux_ext_oracle.rs`
//! (DCA parser + parsed DTS packets vs ffprobe, byte-identical DTS VOB mux,
//! VCD zero padding sectors, MLP/TrueHD rejection matching the oracle exit
//! code, PES extension headers for video/MPEG audio/private streams),
//! `tests/mpegvideo_oracle.rs` (raw MPEG video demuxer), `tests/pcm_oracle.rs`
//! (all 21 raw PCM formats: stream metadata, packet list and byte-identical
//! mux, plus `sln` and seek) and `tests/vobsub_oracle.rs` (VobSub streams,
//! packets, payload MD5 and seek) all compare against the system FFmpeg 9.1
//! binaries.
//!
//! # Documented limits
//!
//! * `avformat_find_stream_info`'s `r_frame_rate`/`avg_frame_rate` estimation
//!   is not modelled. `compute_frame_duration` therefore only sees the parser's
//!   sequence-header frame rate; a stream with a reserved frame-rate code (or
//!   a frame rate differing from its timestamps) does not get the oracle's
//!   inferred rate.
//! * The DCA parser prefers the BE core header for duration/sample rate; EXSS
//!   (`0x64582025`) frames are delimited but carry duration 0.
//! * `AVFormatContext.correct_ts_overflow` defaults to true, matching the
//!   upstream default; the demuxer applies the same 33-bit wrap reference to
//!   all streams of the (single) program.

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
