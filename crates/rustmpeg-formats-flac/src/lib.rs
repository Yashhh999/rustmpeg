//! FLAC container — port of `libavformat/flacdec.c` (demux),
//! `libavformat/flacenc.c` + `flacenc_header.c` (mux) and
//! `libavformat/flac_picture.c` (METADATA_BLOCK_PICTURE).
//!
//! * [`demux`]: ID3v2 prefix parsing + merge, `fLaC` marker, metadata blocks,
//!   `flac_probe`, frame walking, `flac_read_timestamp`.
//! * [`id3v2`]: literal port of the `libavformat/id3v2.c` subset behind
//!   `ff_id3v2_read_dict()` (tag/frame parsing, text decoding, TCON/TXXX/
//!   COMM/USLT, merge_date, APIC/CHAP/GEOB/PRIV extra meta,
//!   `ff_id3v2_parse_apic`, `ff_id3v2_parse_chapters`,
//!   `ff_id3v2_parse_priv`) and [`inflate`]: zlib/DEFLATE for compressed
//!   frames.
//! * [`flac_parser`]: literal port of `libavcodec/flac_parser.c` (the FLAC
//!   parser driven by `flac_read_timestamp`) and its `ff_flac_parser`
//!   descriptor.
//! * [`seek`]: `ff_flac_demuxer`'s `AVInputFormat` vtable for the
//!   `libavformat/seek.c` port (`flac_seek` + `flac_read_timestamp`).
//! * [`mux`]: STREAMINFO/VORBIS_COMMENT/PADDING/PICTURE header emission,
//!   packet queueing for attached pictures, trailer STREAMINFO rewrite.
//! * [`picture`]: picture-block parser into an attached-pic stream.
//! * [`metadata`]: VORBIS_COMMENT/CUESHEET/SEEKTABLE payload processing
//!   (tags, chapters, cover art, channel mask, ReplayGain, seek index).
//!
//! # Port audit: FFmpeg release/9.1
//!
//! Line-by-line audit of the four upstream files. "Ported" means the
//! function has a counterpart here (possibly split over several Rust
//! functions); the notes column records adaptations forced by the local
//! core types.
//!
//! ## libavformat/flacdec.c
//!
//! | upstream | ported | counterpart / notes |
//! |---|---|---|
//! | `SEEKPOINT_SIZE` | yes | `metadata::SEEKPOINT_SIZE` |
//! | `FLACDecContext` | yes | `demux::FlacDemuxer` (`found_seektable`, `parser_dec`, `raw_packet_size`, `data_offset`) |
//! | `reset_index_position()` | yes | seek-entry rebase in `FlacDemuxer::read_header` (`0x7FFF_FFFF_FFFF_FFFF` overflow returns `AVERROR_INVALIDDATA`) |
//! | `sr_table[]` | yes | `demux::SR_TABLE` (sample rate code -> rate/50) |
//! | `flac_read_header()` | yes | `FlacDemuxer::read_header` + `read_metadata_inner` |
//! | `raw_flac_probe()` | yes | private helper behind `FlacDemuxer::probe_bytes` |
//! | `flac_probe()` | yes | `demux::flac_probe` |
//! | `flac_read_timestamp()` | yes | `FlacDemuxer::read_timestamp`: seeks to `*ppos`, lazily allocates `parser_dec` (`avcodec_alloc_context3(NULL)` + `avcodec_parameters_to_context(st->codecpar)`), initialises the FLAC parser through `av_parser_init` with `PARSER_FLAG_USE_CODEC_TS`, reads `raw_packet_size` chunks like `ff_raw_read_partial_packet`, calls `av_parser_parse2`, and on a non-empty frame with a timestamp updates `*ppos = parser->next_frame_offset - size`. `ff_flac_demuxer.read_timestamp` reaches it through [`seek::FlacSeekFormat`] and `FlacDemuxer::seek_file`; the parser is [`flac_parser::FlacParser`]. |
//! | `flac_close()` | yes | implicit: dropping `FlacDemuxer` frees `parser_dec` (C `avcodec_free_context(&flac->parser_dec)`) |
//! | `flac_seek()` | yes | `InputFormat::read_seek` maps the byte-seek bit; `FlacDemuxer::read_seek_flags` (used by [`seek::FlacSeekFormat`]) takes the full C `flags` including `AVSEEK_FLAG_BACKWARD`. Gate: `found_seektable` + `AVFMT_FLAG_FAST_SEEK`, then `ff_index_search_timestamp`, `avio_seek`. |
//! | `ff_flac_demuxer` registration | yes | `FlacDemuxer` implements `InputFormat` (name `flac`, long name `raw FLAC`, probe, read_header, read_packet, read_seek). `AVFMT_GENERIC_INDEX`/`FF_INFMT_FLAG_ID3V2_AUTO` are modelled by the probe/ID3 strip and [`seek::FlacSeekFormat`]; `raw_codec_id = FLAC` by the stream created in `read_header`. |
//!
//! `flac_read_header()` adaptations: the `fLaC` marker and metadata loop are
//! literal; the ID3v2 prefix is parsed by [`id3v2`] (the `ff_id3v2_read_dict()`
//! subset of `id3v2.c`), its length is `demux::id3v2_strip_len()`; the
//! STREAMINFO extradata is the
//! bare 34-byte body exactly like upstream; stream parameters that upstream
//! leaves to the FLAC parser are filled from STREAMINFO or the first frame
//! header; `AVFormatContext.event_flags` is not modelled (the update count is
//! returned); ReplayGain is exposed as [`FlacDemuxer::replaygain`] instead of
//! packet side data.
//!
//! ## libavformat/flacenc.c
//!
//! | upstream | ported | counterpart / notes |
//! |---|---|---|
//! | `FlacMuxerContext` | yes | `mux::FlacMuxer` |
//! | `flac_write_block_padding()` | yes | `FlacMuxer::write_block_padding` |
//! | `flac_write_block_comment()` | yes | `FlacMuxer::write_block_comment` |
//! | `flac_write_picture()` | yes | `FlacMuxer::write_picture` |
//! | `flac_finish_header()` | yes | `FlacMuxer::finish_header` |
//! | `flac_init()` | yes | `FlacMuxer::init` |
//! | `flac_write_header()` | yes | `FlacMuxer::flac_write_header` / `OutputFormat::write_header` |
//! | `flac_write_audio_packet()` | yes | `FlacMuxer::write_audio_packet` |
//! | `flac_queue_flush()` | yes | `FlacMuxer::queue_flush` / `flac_queue_flush` |
//! | `flac_write_trailer()` | yes | split: `OutputFormat::write_trailer` (non-seekable branch) and `FlacMuxer::write_trailer_seekable` / `patch_streaminfo` |
//! | `flac_deinit()` | yes | implicit: queued packets live in `FlacMuxer` (`Drop`) |
//! | `flac_write_packet()` | yes | `FlacMuxer::write_packet_inner` / `OutputFormat::write_packet` |
//! | `flacenc_options[]` | yes | `FlacMuxer::write_header` |
//! | `flac_muxer_class` | n/a | the port has no AVClass/option system |
//! | `ff_flac_muxer` registration | yes | `OutputFormat for FlacMuxer` (name/long name); mime type, extensions, audio/video codec ids and `AVFMT_NOTIMESTAMPS` are registry fields the local trait does not carry |
//!
//! `flac_init()` adaptation: `AVChannelLayout.order` has no local field, so a
//! non-zero mask is treated as the native representation (a zero mask as
//! unspecified); `AVFormatContext.metadata` lives in [`FlacMuxer::metadata`].
//! `flac_write_trailer()` adaptation: the seek-back rewrite needs a writeable
//! and seekable IO, so it is a separate method; the plain trailer keeps the
//! old STREAMINFO (upstream logs a warning).
//!
//! ## libavformat/flac_picture.c
//!
//! | upstream | ported | counterpart / notes |
//! |---|---|---|
//! | `MAX_TRUNC_PICTURE_SIZE` | yes | `picture::MAX_TRUNC_PICTURE_SIZE` |
//! | `ff_flac_parse_picture()` | yes | `picture::parse_picture_payload` (pure parse) + `parse_picture_with_options` (stream side); `parse_picture` is the 4-argument wrapper |
//!
//! Adaptations: the upstream zero-copy branch is folded into the copying
//! branch (identical payload bytes); `ff_add_attached_pic()` is reproduced on
//! `AVStream::attached_pic` (payload, stream index, key flag) and the image is
//! additionally mirrored into `codecpar.extradata` for API compatibility;
//! `avformat_queue_attached_pictures()` is a layer above the demuxer
//! (`rustmpeg_format_core::seek` ports it).
//!
//! ## libavformat/flacenc_header.c
//!
//! | upstream | ported | counterpart / notes |
//! |---|---|---|
//! | `ff_flac_write_header()` | yes | `mux::write_streaminfo` (extradata < 34 -> `AVERROR_INVALIDDATA`) |
//! | `ff_flac_is_native_layout()` | yes | `mux::flac_is_native_layout` |
//!
//! ## libavcodec/flac_parser.c
//!
//! | upstream | ported | counterpart / notes |
//! |---|---|---|
//! | `FLAC_MAX_SEQUENTIAL_HEADERS`, `FLAC_MIN_HEADERS`, `FLAC_AVG_FRAME_SIZE`, `FLAC_HEADER_*`, `MAX_FRAME_HEADER_SIZE`, `MAX_FRAME_VERIFY_SIZE` | yes | `flac_parser::*` constants |
//! | `FLACFrameInfo` (flac_parse.h) | yes | `flac_parser::FlacFrameInfo` |
//! | `get_utf8()`, `ff_flac_decode_frame_header()` (flac.c) | yes | `flac_parser::get_utf8`, `flac_parser::flac_decode_frame_header` (sample rate table from `flacdata.c`, sample size table from `flac.c`) |
//! | `FLACHeaderMarker`, `FLACParseContext` | yes | `flac_parser::HeaderMarker` (arena with links), `flac_parser::FlacParser` |
//! | `frame_header_is_valid()` | yes | `flac_parser::frame_header_is_valid` |
//! | `flac_fifo_size/space/read_wrap/read/grow/write/drain/alloc/free` | yes | `flac_parser::FifoBuffer` methods (the C ring buffer with `rptr`/`wptr` as indices) |
//! | `find_headers_search_validate()`, `find_headers_search()`, `find_new_headers()` | yes | `flac_parser::FlacParser` methods |
//! | `check_header_fi_mismatch()`, `check_header_mismatch()` | yes | `flac_parser::FlacParser` methods (logs omitted) |
//! | `score_header()`, `score_sequences()`, `get_best_header()` | yes | `flac_parser::FlacParser` methods |
//! | `flac_parse()` | yes | `flac_parser::FlacParser::parse_ex` + `ParserImpl::parse` (writes `AVCodecParserContext.duration` and, only on the C branches, `.pts`) |
//! | `flac_parse_init()`, `flac_parse_close()` | yes | `flac_parser::FlacParser::new`, `Drop` of its FIFO/markers |
//! | `ff_flac_parser` | yes | `flac_parser::flac_parser_descriptor` / `flac_parser_registry` / `flac_parser_init` |
//!
//! ## Helpers these files call
//!
//! | upstream helper | local |
//! |---|---|
//! | `flac_parse_block_header()` (libavcodec/flac.h) | `metadata::parse_block_header` |
//! | `ff_vorbis_comment()`, `vorbis_parse_single_comment()`, `ogm_chapter()` (oggparsevorbis.c) | `metadata::parse_vorbis_comment` |
//! | `avpriv_new_chapter()` (demux_utils.c) | `metadata::new_chapter` |
//! | `ff_metadata_conv()` (metadata.c) | `metadata::metadata_conv_to_generic` (demux direction), `dict::metadata_conv` (mux direction) |
//! | `ff_vorbiscomment_length()`, `ff_vorbiscomment_write()` (vorbiscomment.c) | `mux::vorbiscomment_length`, `mux::write_vorbiscomment` |
//! | `av_get_bits_per_pixel()` (pixdesc.c), `av_clip_uintp2()` | `mux::av_get_bits_per_pixel`, `mux::av_clip_uintp2` |
//! | `ff_flac_set_channel_layout()` (libavcodec/flac.c) | `demux::default_mask` (parser sets `FlacParser::channels`) |
//! | `ff_replaygain_export()` (replaygain.c) | `rustmpeg_format_core::replaygain` |
//! | `ff_id3v2_mime_tags[]`, `ff_id3v2_picture_types[]` (id3v2.c) | `picture::ID3V2_MIME_TAGS`, `picture::ID3V2_PICTURE_TYPES` |
//! | `ff_id3v2_read_dict()`, `ff_id3v2_match()`, `ff_id3v2_tag_len()` | `id3v2::id3v2_read_with_flags`; format-core ID3v2 helpers + `demux::id3v2_strip_len` |
//! | `id3v2_parse()`, `read_ttag()`, `read_lang_descr_tag()`, `decode_str()`, `read_apic()`, `read_geobtag()`, `read_chapter()`, `read_priv()`, `check_tag()`, `merge_date()` (id3v2.c) | `id3v2` module (literal port; `AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS` passed through) |
//! | `ff_id3v2_34_metadata_conv[]`, `id3v2_2_metadata_conv[]`, `ff_id3v2_4_metadata_conv[]`, `ff_id3v1_genre_str[]` | `id3v2::ID3V2_34_METADATA_CONV`, `ID3V2_2_METADATA_CONV`, `ID3V2_4_METADATA_CONV`, `ID3V1_GENRE_STR` |
//! | `ff_id3v2_parse_apic()`, `ff_id3v2_parse_chapters()`, `ff_id3v2_parse_priv()` | `id3v2::parse_apic`, `id3v2::parse_chapters_with_state`, `id3v2::parse_priv` (applied by `FlacDemuxer::read_header` after the metadata merge, like `avformat_open_input()`) |
//! | zlib `uncompress()` (CONFIG_ZLIB) | `inflate::uncompress` |
//! | `ff_add_attached_pic()`, `avformat_queue_attached_pictures()` (demux_utils.c) | `picture::parse_picture_with_options` fills `AVStream::attached_pic`; queueing is `rustmpeg_format_core::seek::avformat_queue_attached_pictures` |
//! | `ff_raw_read_partial_packet()` + FLAC parser | `demux::FlacDemuxer::read_partial_packet` for `flac_read_timestamp`; regular packets use the local frame walker in [`demux`] (`parse_header`, `walk_subframe`, `frame_len`), verified against ffprobe |
//! | `av_parser_init()`, `av_parser_parse2()` (libavcodec/parser.c) | `rustmpeg_codec_core::parser` + `flac_parser::flac_parser_registry` |
//! | `ffio_read_size()` | `rustmpeg_format_core::aviobuf` (`AVERROR_INVALIDDATA` on short/EOF reads) |
//!
//! # Limits
//!
//! * `flac_read_timestamp()` relies on `flac_parser::FlacParser`; the parser's
//!   `av_log` output is omitted, and `AVCodecContext` is modelled by the
//!   parser itself (like the codec crate's parser does), with `parser_dec`
//!   kept to mirror `FLACDecContext.parser_dec` (codecpar fields and
//!   extradata copied from `st->codecpar`).
//! * `av_parser_init()`'s global parser list is modelled by an explicit
//!   [`flac_parser::flac_parser_registry`] holding `ff_flac_parser`.
//! * The regular `read_packet` path still uses the local frame walker
//!   instead of `ff_raw_read_partial_packet` + parser relayering; packet
//!   boundaries are verified against ffprobe.
//! * ID3v2 parsing is the FLAC crate's local port of the `id3v2.c` subset
//!   (`id3v2` module, `ff_id3v2_read_dict()` path): `av_log` output is
//!   omitted, `AV_FDEBUG_ID3V2` only logs, and `ID3v2ExtraMeta` is kept as
//!   local structs (APIC/CHAP/GEOB/PRIV). The logging system is outside this
//!   crate.

#![forbid(unsafe_code)]

mod dict;

pub mod demux;
pub mod flac_parser;
pub mod id3v2;
pub mod inflate;
pub mod metadata;
pub mod mux;
pub mod picture;
pub mod seek;

pub use demux::{
    flac_probe, frame_len, parse_streaminfo_body, FlacDemuxer, FlacStreamInfo, RAW_PACKET_SIZE,
};
pub use flac_parser::{
    flac_parser_descriptor, flac_parser_init, flac_parser_registry, FlacFrameInfo, FlacParseOutput,
    FlacParser,
};
pub use seek::{FlacSeekFormat, SeekIoAvio};
pub use metadata::{
    apply_channel_mask, new_chapter, parse_block_header, parse_cuesheet, parse_seektable,
    parse_vorbis_comment, ChapterIdState, SEEKPOINT_SIZE, VORBISCOMMENT_METADATA_CONV,
};
pub use mux::{
    flac_is_native_layout, streaminfo_body, write_streaminfo, AvioWriteSeek, FlacMuxer, SeekPoint,
    AV_PKT_DATA_NEW_EXTRADATA, FLAC_STREAMINFO_SIZE, LIBAVFORMAT_IDENT,
};
pub use picture::{
    parse_picture, parse_picture_payload, parse_picture_with_options, FlacPicture,
    PictureParseOptions, ID3V2_MIME_TAGS, ID3V2_PICTURE_TYPES, PNGSIG,
};

#[cfg(test)]
mod tests {
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::OutputFormat;

    use super::*;

    #[test]
    fn mux_header_roundtrip_probe() {
        let mut ctx = rustmpeg_format_core::context::AVFormatContext::new("t.flac");
        let st = ctx.new_stream();
        st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLAC;
        st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.bits_per_raw_sample = 16;
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
        let mut mux = FlacMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..4], b"fLaC");
        assert_eq!(FlacDemuxer::probe_bytes(b), 100);
        let info = parse_streaminfo_body(&b[8..42]).unwrap();
        assert_eq!((info.sample_rate, info.channels, info.bps), (44100, 2, 16));
    }
}
