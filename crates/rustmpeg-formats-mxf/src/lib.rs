//! MXF (Material eXchange Format) demuxer and muxer - literal ports of
//! `libavformat/mxfdec.c` + `mxf.c` and `libavformat/mxfenc.c` from FFmpeg
//! release/9.1.
//!
//! The demuxer port covers KLV parsing, the primer pack and dynamic local
//! tags, metadata sets (packages, tracks, sequences, structural components,
//! descriptors, index table segments, essence container data), codec
//! parameter mapping for the UL tables in [`mxf`], edit-unit/index-table
//! decoding, packet extraction (frame- and clip-wrapped, D-10 AES3,
//! S436M/EIA-608, encrypted triplets with a caller-supplied AES key), seeking,
//! probing and the upstream error paths.
//!
//! The muxer port ([`mxfenc`]) provides the `mxf` (OP1a), `mxf_opatom` and
//! `mxf_d10` variants, the header partition with primer pack and metadata
//! sets, essence descriptors (CDCI/RGBA/MPEG video/WAV/AES3/generic
//! sound/S436M ANC plus AVC, JPEG 2000 and FFV1 sub descriptors), index
//! table segments, body partitions, the footer and random index pack, KLV
//! fill, edit unit byte counts, the packet interleaver and the muxer
//! options. Seek-back writes are replayed by [`mxfenc::MxfMuxer::patch_header`]
//! on write-only IO.
//!
//! HDR static metadata (SMPTE ST 2086 mastering display and CTA-861.3 content
//! light level) is parsed and written by [`hdr`]: upstream stores it in
//! `AVCodecParameters.coded_side_data`, which the local codec parameters do
//! not have, so it is exposed as typed per-stream values on the demuxer
//! ([`mxfdec::MxfDemuxer::stream_mastering_display`],
//! [`mxfdec::MxfDemuxer::stream_content_light`]) and supplied to the muxer
//! with [`mxfenc::MxfMuxer::set_mastering_display`]. The primer and descriptor
//! bytes are identical to what upstream produces from the same side data.
//!
//! Deliberate limits (things the surrounding `rustmpeg-format-core` /
//! `rustmpeg-codec-core` types cannot carry, or infrastructure not ported);
//! the full function-by-function audit is in `AUDIT.md`:
//! - `need_parsing` / parser stages are not represented: packets are the raw
//!   demuxer output, exactly as `mxf_read_packet` produces them.
//! - `AVCodecParameters` has no `coded_side_data` and only a reduced
//!   `ch_layout` (mask + count). The values upstream keeps there are exposed
//!   as typed per-stream demuxer fields:
//!   [`mxfdec::MxfDemuxer::stream_mastering_display`],
//!   [`mxfdec::MxfDemuxer::stream_content_light`],
//!   [`mxfdec::MxfDemuxer::stream_display_aspect_ratio`],
//!   [`mxfdec::MxfDemuxer::stream_audio_service_type`] and the full
//!   [`mxfdec::MxfDemuxer::stream_channel_layout`] (the MCA custom map).
//! - `AVFormatContext` has no metadata dictionary: context metadata is
//!   exposed through [`mxfdec::MxfDemuxer::metadata`] and taken by the muxer
//!   from [`mxfenc::MxfMuxer::metadata`]. Language tags are converted to
//!   ISO 639-2/B through the ported avlanguage table.
//! - `AVFormatContext.key`/`keylen` have no local field: the AES key for
//!   encrypted triplets is supplied with
//!   [`mxfdec::MxfDemuxer::set_decryption_key`]; without it the upstream
//!   no-key path (`aesc` absent) is followed.
//! - `error_recognition` is a field of [`mxfdec::MxfDemuxer`] rather than of
//!   the shared format context; `AV_EF_EXPLODE` makes an OPAtom file without
//!   an index fail in `read_header` exactly like upstream.
//! - Bitstream filters are not part of the muxer API (`pcm_rechunk`,
//!   `eia608_to_smpte436m`, `h264_mp4toannexb`): callers hand over packets
//!   already in the shape the filters would produce.

#![forbid(unsafe_code)]
// The port mirrors C integer conversions with explicit `as` casts; the
// pedantic cast lints flag exactly those intentional narrowings.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod avlanguage;
pub mod hdr;
pub mod mxf;
pub mod mxfdec;
pub mod mxfenc;
pub mod timecode;
pub mod utils;

pub use mxfdec::MxfDemuxer;
pub use mxfenc::MxfMuxer;
