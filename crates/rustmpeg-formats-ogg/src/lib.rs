//! `rustmpeg-formats-ogg` — Ogg container demuxer and muxer.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/oggdec.c` + `oggdec.h`: probe ("OggS" + version), page
//!   parsing (capture pattern resync, version/header-type/granule/serial/
//!   page-seq fields, CRC-32 with polynomial 0x04C11DB7), segment-table
//!   driven packet assembly across pages, per-serial stream discovery,
//!   chained-stream replacement, granule→PTS mapping, the
//!   save/restore based duration probe (`ogg_get_length`) and seeking
//!   (`ogg_read_seek`/`ogg_read_timestamp` through the ported
//!   `libavformat/seek.c` machinery).
//! - `libavformat/oggparsevorbis.c` (+ `vorbiscomment.c`): Vorbis
//!   identification/comment/setup headers, Xiph-laced extradata, comment
//!   metadata and the packet duration/trimming logic.
//! - `libavcodec/vorbis_parser.c`: mode/block-size parsing used for Vorbis
//!   packet durations.
//! - `libavformat/oggparseopus.c`: OpusHead/OpusTags, pre-skip and packet
//!   duration/end-trimming.
//! - `libavformat/oggparseflac.c`: the `\177FLAC` mapping, STREAMINFO
//!   extradata and comment blocks (plus the FLAC frame-header block-size
//!   scan that the reference CLI's parser performs for packet durations),
//!   and the pre-1.1.1 old FLAC mapping (`ff_old_flac_codec`, magic `fLaC`,
//!   `nb_header = 0`) with the complete-frame header validation of the FLAC
//!   parser (`src/flac.rs`).
//! - `libavformat/oggparsevp8.c`: the `OVP80` VP8 mapping (identification
//!   header width/height/SAR/framerate, comment header, granule unpacking
//!   and packet durations).
//! - `libavformat/oggparsespeex.c`: the `Speex   ` mapping (identification
//!   header rate/channels/frame size, Vorbis comment header, packet
//!   durations and the granule-based first/final packet timestamp fixes).
//! - `libavformat/oggparseogm.c`: the OGM mappings (`\001video`,
//!   `\001audio`, `\001text` and the old `DirectShow` Samples codec):
//!   identification headers, codec tags, timing, audio extradata and the
//!   duration-byte packet header.
//! - `libavformat/oggparseskeleton.c`: Skeleton `fishead`/`fisbone`
//!   metadata, presentation start time and per-stream start granules.
//! - `libavformat/oggparsedirac.c` + `libavcodec/dirac.c`: the `BBCD` and
//!   old `KW-DIRAC` mappings, the Dirac sequence-header parser (including
//!   the interleaved exp-Golomb reader) and the granule→PTS packing.
//! - `libavformat/oggparsetheora.c`: Theora headers, extradata chain,
//!   granule→PTS and packet durations.
//! - `libavformat/oggenc.c`: the Ogg page writer ("OggS" capture pattern,
//!   lacing values and continued pages, CRC-32 0x04C11DB7, granule-ordered
//!   page queue with stream interleaving, EOS pages), the
//!   Vorbis/Opus/FLAC/Theora/VP8/Speex header builders, `ogg_init()`'s
//!   `av_dict_copy(&st->metadata, s->metadata, AV_DICT_DONT_OVERWRITE)` and
//!   the `AVFMT_ALLOW_FLUSH` / `av_write_frame(s, NULL)` path
//!   ([`OggMuxer::flush`]).
//! - `libavformat/vorbiscomment.c` (write path): vendor string and
//!   `key=value` comment serialization used by the header builders.
//! - `libavformat/flac_picture.c` through `rustmpeg-formats-flac`:
//!   `METADATA_BLOCK_PICTURE` comments become attached-picture streams
//!   (`src/picture.rs`, called from every Ogg mapping that parses Vorbis
//!   comments).
//! - `avformat_queue_attached_pictures()` (`demux_utils.c`): after
//!   `read_header` (open) and after a successful seek the attached pictures
//!   are queued into the raw packet buffer, so `av_read_frame` returns them
//!   before any demuxed packet (`src/demux.rs`, `src/seek.rs`).
//! - `libavformat/replaygain.c` through `rustmpeg-format-core`: the Vorbis
//!   comment header exports the ReplayGain tags (`ff_replaygain_export`) as
//!   per-stream `OggStream::replaygain` (the local `AVCodecParameters` has no
//!   `coded_side_data`, where upstream attaches `AV_PKT_DATA_REPLAYGAIN`).
//! - `ogm_chapter()` (`oggparsevorbis.c`) + `avpriv_new_chapter()`
//!   (`demux_utils.c`): `CHAPTERxxx`/`CHAPTERxxxNAME` comments become
//!   `AVFormatContext.chapters` (`src/chapter.rs`), and the VorbisComment
//!   writer emits the chapter trailer for the Opus mapping
//!   (`ff_vorbiscomment_write`, exactly where `oggenc.c` passes chapters).
//! - `AVInputFormat`/`AVOutputFormat` registration metadata (`src/options.rs`):
//!   `ff_ogg_demuxer` (`extensions = "ogg"`, `AVFMT_GENERIC_INDEX |
//!   AVFMT_TS_DISCONT | AVFMT_NOBINSEARCH`, literal `ogg_probe` with zero
//!   padding) and the five muxers of `oggenc.c` (`ff_ogg_muxer`,
//!   `ff_oga_muxer`, `ff_ogv_muxer`, `ff_spx_muxer`, `ff_opus_muxer`:
//!   names, long names, MIME types, extensions, `AVFMT_TS_NEGATIVE` /
//!   `AVFMT_TS_NONSTRICT`, default codecs, `FF_OFMT_FLAG_ALLOW_FLUSH`) as
//!   [`options::OggMuxerKind`] / [`options::output_format_descs`] and
//!   [`options::input_format_desc`].
//! - `ogg_muxer_class` / `options[]` (`oggenc.c`): the `serial_offset` and
//!   `page_duration` AVOptions are exposed through
//!   [`options::ogg_muxer_options`] / [`options::ogg_muxer_class`] and wired
//!   to [`OggMuxer::set_option`] / [`OggMuxer::get_option`]; the muxer can
//!   be constructed for any of the five output formats with
//!   [`OggMuxer::with_kind`].
//! - Literal edge semantics from the same audit: the `ogg_get_length()`
//!   `AVIO_SEEKABLE_NORMAL` guard ([`OggDemuxer::set_seekable`]), the
//!   "Headers mismatch" check with `AV_EF_EXPLODE`
//!   ([`OggDemuxer::set_error_recognition`]), the `io_repositioned` reset at
//!   the start of `ogg_read_packet` ([`OggDemuxer::set_io_repositioned`]),
//!   the Theora `avpriv_set_pts_info()` reduction, the Vorbis comment
//!   dictionary (`av_dict_set` append + `ff_metadata_conv` dedup) on read and
//!   the writer's `ff_metadata_conv()` normalization of stream metadata, and
//!   `av_packet_unpack_dictionary()` validation on the mux metadata-restart
//!   path.
//!
//! The muxer does not implement seeking (Ogg output is sequential) and
//! writes none of the OGM/Skeleton/Dirac mappings.

#![forbid(unsafe_code)]

pub mod chapter;
pub mod codecs;
pub mod demux;
pub mod dirac;
pub mod flac;
pub mod mux;
pub mod ogm;
pub mod opus;
pub mod options;
pub mod picture;
pub mod seek;
pub mod skeleton;
pub mod speex;
pub mod theora;
pub mod vorbis;
pub mod vorbiscomment;
pub mod vp8;

pub use demux::OggDemuxer;
pub use mux::OggMuxer;
pub use options::OggMuxerKind;
