//! AIFF / AIFF-C demuxer & muxer — ports of `libavformat/aiff.c`,
//! `aiffdec.c`, and `aiffenc.c`.
//!
//! Scope: AIFF and AIFF-C chunk parsing (FVER, COMM, SSND, NAME/AUTH/
//! (c) /ANNO metadata, `ID3 ` chunk via `id3v2.rs` including APIC attached
//! pictures and CHAP chapters, wave extradata, CHAN native/bitmap layouts,
//! APCM, APPL/stoc VADPCMCODES), PCM/float/A-law/mu-law/ADPCM/GSM/QDM/QCELP
//! tag mapping, literal `ff_pcm_read_seek` block-aligned seeking
//! (`libavformat/pcm.c`, in `pcm.rs`), and upstream-identical
//! AIFF/AIFF-C muxing (header, metadata chunks, sample-rate 80-bit
//! extended float, CHAN, optional `ID3 ` chunk with metadata/zlib-compressed
//! frames/chapters/APIC pictures via `id3v2enc.rs`, trailer fixups).

#![forbid(unsafe_code)]

pub mod aiff;
pub mod demux;
pub mod id3v2;
pub mod id3v2enc;
pub mod inflate;
pub mod mux;
pub mod pcm;

pub use demux::{AiffDemuxer, AiffDemuxState};
pub use mux::{AiffMuxer, AiffMuxState};
