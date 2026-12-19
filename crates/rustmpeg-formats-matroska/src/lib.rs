//! `rustmpeg-formats-matroska` — Matroska/WebM demuxer & muxer.
//! EBML reader/writer, header/info/tracks parsing, cluster SimpleBlock
//! reading (no lacing in wave-5 mux output; demux handles Xiph/fixed/
//! EBML lacing per matroskadec), SeekHead pointing at Info/Tracks/Cues.
//!
//! Chapters are parsed into `AVFormatContext.chapters` (matroskadec
//! `matroska_chapters` + `avpriv_new_chapter`) and written by the muxer
//! (`matroskaenc` `mkv_write_chapters`).
//!
//! Tags are parsed (`matroska_tags` EBML model, `matroska_convert_tag(s)`)
//! into format/stream/chapter metadata and written back by the muxer
//! (`mkv_write_simpletag`/`mkv_write_tag`/`mkv_write_tags`, see
//! [`tags`]); key suffixes like `comment-en` map through the ISO 639 tables
//! in [`language`].
//!
//! Additional libavformat WebM tools ported from release/9.1:
//! - [`webm_chunk`]: `webm_chunk.c`, the DASH chunk muxer (header chunk +
//!   one file per chunk over the crate's Matroska/WebM muxer).
//! - [`webmdashenc`]: `webmdashenc.c`, the WebM DASH Manifest XML muxer
//!   consuming `webm_dash_manifest_*` stream metadata.

#![forbid(unsafe_code)]

pub mod codec_tags;
pub mod demux;
pub mod ebml;
pub mod language;
pub mod mux;
pub mod tags;
pub mod webm_chunk;
pub mod webmdashenc;

pub use demux::MatroskaDemuxer;
pub use mux::MatroskaMuxer;
pub use webm_chunk::{ChunkIo, FileChunkIo, MemoryChunkIo, WebmChunkMuxer};
pub use webmdashenc::WebmDashManifestMuxer;
