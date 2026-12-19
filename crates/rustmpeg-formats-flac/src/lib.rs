//! FLAC container — port of `libavformat/flacdec.c` (demux),
//! `libavformat/flacenc.c` + `flacenc_header.c` (mux) and
//! `libavformat/flac_picture.c` (METADATA_BLOCK_PICTURE).
//!
//! * [`demux`]: ID3v2 pre-stripping, `fLaC` marker, metadata blocks,
//!   `flac_probe`, frame walking.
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
//! | `FLACDecContext` | yes | `demux::FlacDemuxer` (`found_seektable`; `parser_dec` only exists for `flac_read_timestamp`) |
//! | `reset_index_position()` | yes | seek-entry rebase in `FlacDemuxer::read_header` (`0x7FFF_FFFF_FFFF_FFFF` overflow returns `AVERROR_INVALIDDATA`) |
//! | `sr_table[]` | yes | `demux::SR_TABLE` (sample rate code -> rate/50) |
//! | `flac_read_header()` | yes | `FlacDemuxer::read_header` + `read_metadata_inner` |
//! | `raw_flac_probe()` | yes | private helper behind `FlacDemuxer::probe_bytes` |
//! | `flac_probe()` | yes | `demux::flac_probe` |
//! | `flac_read_timestamp()` | no | needs the FLAC parser and an `AVCodecContext` (`parser_dec`); the local seek layer exposes a `read_timestamp` hook (`rustmpeg_format_core::seek::SeekFormat`) but there is no FLAC parser to drive it. Seeking uses `flac_seek` or the generic index path. |
//! | `flac_close()` | yes | implicit: the parser context does not exist and the demuxer owns no resources |
//! | `flac_seek()` | yes | `InputFormat::read_seek`: `found_seektable` + `AVFMT_FLAG_FAST_SEEK` gate, `ff_index_search_timestamp`, `avio_seek`. `AVSEEK_FLAG_BACKWARD` cannot reach the local trait (only the byte-seek bit is passed). |
//! | `ff_flac_demuxer` registration | yes | `FlacDemuxer` implements `InputFormat` (name `flac`, long name `raw FLAC`, probe, read_header, read_packet, read_seek). `AVFMT_GENERIC_INDEX`/`FF_INFMT_FLAG_ID3V2_AUTO` are modelled by the probe/ID3 strip and the seek layer; `raw_codec_id = FLAC` by the stream created in `read_header`. |
//!
//! `flac_read_header()` adaptations: the `fLaC` marker and metadata loop are
//! literal; the ID3v2 prefix is stripped by `id3v2_strip_len()` (the payload
//! parser `id3v2.c` is outside this crate); the STREAMINFO extradata is the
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
//! | `ff_flac_set_channel_layout()` (libavcodec/flac.c) | `demux::default_mask` |
//! | `ff_replaygain_export()` (replaygain.c) | `rustmpeg_format_core::replaygain` |
//! | `ff_id3v2_mime_tags[]`, `ff_id3v2_picture_types[]` (id3v2.c) | `picture::ID3V2_MIME_TAGS`, `picture::ID3V2_PICTURE_TYPES` |
//! | `ff_id3v2_read_dict()`, `ff_id3v2_match()`, `ff_id3v2_tag_len()` | format-core ID3v2 helpers + `demux::id3v2_strip_len` (payload parsing is outside this crate) |
//! | `ff_add_attached_pic()`, `avformat_queue_attached_pictures()` (demux_utils.c) | `picture::parse_picture_with_options` fills `AVStream::attached_pic`; queueing is `rustmpeg_format_core::seek::avformat_queue_attached_pictures` |
//! | `ff_raw_read_partial_packet()` + FLAC parser | local frame walker in [`demux`] (`parse_header`, `walk_subframe`, `frame_len`); packet sizes/pts are verified against ffprobe |
//! | `ffio_read_size()` | `rustmpeg_format_core::aviobuf` (`AVERROR_INVALIDDATA` on short/EOF reads) |
//!
//! # Limits
//!
//! `flac_read_timestamp()` is the only upstream function without a port (see
//! above). The ID3v2 tag payload parser, the FLAC parser and the logging
//! system are outside this crate; the demuxer walks frames itself.

#![forbid(unsafe_code)]

mod dict;

pub mod demux;
pub mod metadata;
pub mod mux;
pub mod picture;

pub use demux::{flac_probe, frame_len, parse_streaminfo_body, FlacDemuxer, FlacStreamInfo};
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
