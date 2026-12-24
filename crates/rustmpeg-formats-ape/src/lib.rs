//! `rustmpeg-formats-ape` — Monkey's Audio (APE) demuxer, APE tag reader and
//! tag-writing muxer path.
//!
//! Ported from FFmpeg release/9.1:
//! - `libavformat/ape.c` (demuxer: probe, descriptor/header parsing for the
//!   modern (>= 3.98) and legacy (< 3.98) container layouts, seek table,
//!   frame table construction, packet emission `[nblocks LE][skip LE]` +
//!   word-aligned frame data, seektable-based seek)
//! - `libavformat/apetag.c` (APE tag footer/header parsing for tags at the
//!   end of the file: text fields go to `AVFormatContext::metadata` and
//!   [`ApeDemuxer::tags`], binary fields create attached-picture/attachment
//!   streams exactly like upstream; [`ape_write_tag`] is the literal port of
//!   `ff_ape_write_tag`)
//!
//! The APE decoder (`rustmpeg-codecs-audio::apedec`) consumes exactly the
//! packets produced here: an 8-byte prefix with the block count and initial
//! byte skip, followed by the raw (word-swapped) frame payload.
//!
//! There is no upstream APE muxer; [`ApeMuxer`] is the minimal
//! `OutputFormat` path that mirrors the WavPack/TTA trailers: pass-through
//! packets plus the APEv2 tag.
//!
//! # Audit vs FFmpeg release/9.1
//!
//! `libavformat/ape.c`, `libavformat/apetag.c`, `libavformat/apetag.h` and
//! every helper those files call (`img2.c`, `seek.c`, `demux_utils.c`,
//! `mux_utils.c`, `utils.c`, `aviobuf.c`, `options.c`, `libavutil/dict.c`,
//! `libavutil/parseutils.c`) were compared line by line with the upstream
//! sources. Function by function:
//!
//! | upstream | local | status |
//! |---|---|---|
//! | `APEContext` | [`ApeHeader`] + `ApeDemuxer` fields | ported |
//! | `APEFrame` | [`ApeFrame`] | ported |
//! | `ape_probe` | [`ApeDemuxer::probe_bytes`] | ported (probe-buffer zero padding included) |
//! | `ape_dumpinfo` | - | debug-only logging (`#ifdef DEBUG`) |
//! | `ape_read_header` | `ApeDemuxer::read_header` | ported |
//! | `ape_read_packet` | `ApeDemuxer::read_packet` | ported |
//! | `ape_read_close` | `Drop` | nothing to release |
//! | `ape_read_seek` | `read_seek` / [`ApeDemuxer::read_seek_flags`] | ported |
//! | `ff_ape_demuxer` | `impl InputFormat for ApeDemuxer` + [`ApeDemuxer::input_format_desc`] | ported (`.extensions = "ape,apl,mac"`, `read_probe` = [`ape_probe`]) |
//! | `ape_tag_read_field` | `ape_tag::ape_tag_read_field` (private) | ported |
//! | `ff_ape_parse_tag` | [`ape_parse_tag`] | ported |
//! | `string_is_ascii` | `string_is_ascii` (private) | ported |
//! | `ff_ape_write_tag` | [`ape_write_tag`] | ported |
//! | `APE_TAG_*` (`apetag.h`) | `APE_TAG_*` constants | ported |
//! | `avio_get_str` (`aviobuf.c`) | `avio_get_str` (private) | ported (the field is consumed up to `maxlen` even when the string does not fit) |
//! | `av_get_packet` / `append_packet_chunked` (`utils.c`) | `av_get_packet` (private) | ported (chunked reads, short read keeps data + `AV_PKT_FLAG_CORRUPT`, a read that consumes nothing at EOF is `AVERROR_EOF`, prior chunks survive a later hard error) |
//! | `ff_add_attached_pic` (`demux_utils.c`) | `ff_add_attached_pic` (private) | ported |
//! | `ff_get_extradata` / `ff_alloc_extradata` (`demux_utils.c`) | `ff_get_extradata` (private) | ported (`ffio_read_size` maps short read/EOF to `AVERROR_INVALIDDATA` and propagates other hard errors) |
//! | `ff_guess_image2_codec` / `ff_img_tags` (`img2.c`) | `ff_guess_image2_codec` / `IMG_TAGS` | ported (identical table and order) |
//! | `avformat_new_stream` (`options.c`) | `AVFormatContext::new_stream` + per-call defaults | ported (input default time base 1/90000 set explicitly) |
//! | `avpriv_set_pts_info` (`avformat.c`) | `avpriv_set_pts_info` (`rustmpeg-format-core`) | ported (wrap bits 64; invalid rate keeps 1/90000) |
//! | `ff_index_search_timestamp` (`seek.c`) | `index_search_timestamp` (private) | ported (discard/keyframe scans are no-ops: every entry is a keyframe) |
//! | `av_index_search_timestamp` (`seek.c`) | the call in `read_seek_impl` | ported |
//! | `av_add_index_entry` / `ff_add_index_entry` (`seek.c`) | `ApeFrame::pts` frame table | equivalent index model (the frame table is the index) |
//! | `ff_parse_creation_time_metadata` / `ff_standardize_creation_time` (`mux_utils.c`) | `standardize_creation_time` (private) | ported |
//! | `ff_dict_set_timestamp` (`utils.c`) | `set_timestamp` + `gmtime`/`civil_from_days` (private) | ported (gmtime_r/strftime reimplemented) |
//! | `av_dict_set` / `av_dict_get` / `av_dict_iterate` (`dict.c`) | `rustmpeg-util::opt` | ported by the util crate |
//! | `av_parse_time` (`parseutils.c`) | `rustmpeg-util::parseutils` | ported by the util crate |
//! | `avio_r8/rl16/rl32/read/skip/tell/size/seek` (`aviobuf.c`) | `ByteReader` + `AvioRead` | ported (`avio_read` EOF semantics and `AVIOContext.error` latch included) |
//!
//! Deliberate model limits (no `todo!()`):
//!
//! * `InputFormat` itself carries no format metadata: the upstream
//!   `AVInputFormat` name/extensions/probe fields are available through
//!   [`ApeDemuxer::input_format_desc`] / [`APE_EXTENSIONS`] / [`ape_probe`].
//! * `AvioRead` has no seekability field: [`ApeDemuxer`] carries it
//!   ([`ApeDemuxer::seekable`] / [`ApeDemuxer::set_seekable`], default
//!   seekable) for ape.c's `AVIO_SEEKABLE_NORMAL` gate. Callers on pipes or
//!   non-seekable streams must clear it before `read_header`.
//! * `ByteReader` now latches the first hard `AvioRead` error like
//!   `AVIOContext.error` and surfaces it from `avio_read`-style calls
//!   (`read_avio`, `ff_get_extradata`, `av_get_packet`); raw `avio_r8`-style
//!   reads still return zero like C. `MemoryIo::avio_eof` is position-based
//!   (`pos >= len`) instead of the latched `AVIOContext.eof_reached`.
//! * The local `read_seek` trait carries `(ts, by_bytes)` instead of
//!   `(stream_index, ts, flags)`: the audio stream is always the seek
//!   target, `AVSEEK_FLAG_BACKWARD` is only reachable through
//!   [`ApeDemuxer::read_seek_flags`], and the `av_seek_frame` byte-seek fast
//!   path (`seek_frame_byte`, which handles `AVSEEK_FLAG_BYTE` before the
//!   demuxer callback) is not modelled.
//! * `AVDictionary` values are Rust `String`s: a non-UTF-8 binary-tag
//!   filename is converted lossily in `AVStream::metadata`; extension
//!   matching uses the raw bytes and the exact filename bytes are preserved in
//!   [`ApeBinaryTagFilename`] ([`ape_parse_tag_with_filenames`],
//!   [`ApeDemuxer::tag_filenames`]).
//! * `gmtime_r`/`strftime` are reimplemented for the proleptic Gregorian
//!   calendar; `%Y` is zero-padded to four digits (glibc does not pad years
//!   below 1000) and years outside `i32` seconds are not exercised.
//! * `ff_ape_write_tag`'s `avio_write` calls return `void` in C and latch the
//!   first failure in `AVIOContext.error`; [`ape_write_tag`] models that latch
//!   (`LatchedAvioWrite`), stops issuing writes after the failure and returns
//!   the first `AvioWrite` error.
//! * [`ape_tag_fields`] / [`ApeDemuxer::tags`] / [`ApeMuxer`] are local API
//!   surfaces without an upstream counterpart: the demuxer exposes the tag
//!   text fields directly, and the "muxer" is the local `OutputFormat` shape
//!   for the `ff_ape_write_tag` call at the end of the WavPack/TTA trailers.

#![forbid(unsafe_code)]

mod bytes;
pub mod ape_tag;
pub mod demux;
pub mod mux;

pub use ape_tag::{
    ape_parse_tag, ape_parse_tag_with_filenames, ape_tag_fields, ape_write_tag,
    ApeBinaryTagFilename, ApeTagFields, APE_TAG_FOOTER_BYTES, APE_TAG_HEADER_BYTES,
    APE_TAG_PREAMBLE, APE_TAG_VERSION,
};
pub use demux::{
    ape_probe, ApeDemuxer, ApeFrame, ApeHeader, APE_EXTRADATA_SIZE, APE_EXTENSIONS,
    APE_MAX_VERSION, APE_MIN_VERSION,
};
pub use mux::ApeMuxer;
