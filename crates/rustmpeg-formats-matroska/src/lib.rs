//! `rustmpeg-formats-matroska` — Matroska/WebM demuxer & muxer.
//! EBML reader/writer, header/info/tracks parsing, cluster block reading
//! (lacing: none/Xiph/fixed/EBML), CodecPrivate extradata, packet
//! durations, Cues-based seeking, SeekHead resolution, content
//! encodings (header stripping, zlib and LZO), and the muxer's EBML layout with
//! SeekHead/Cues patching (see [`mux`] and [`mux::finish_buffer`]).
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
//! Attachments are parsed into `AttachedFile` streams (matroskadec
//! `matroska_attachments` + `ff_add_attached_pic`, image mime types become
//! attached pictures, other mime types `AVMEDIA_TYPE_ATTACHMENT` extradata
//! streams) and written back by the muxer (matroskaenc
//! `mkv_write_attachments`), see [`attachments`].
//!
//! Additional libavformat pieces ported from release/9.1:
//! - [`riff`]: `riff.c`/`riffdec.c`/`riffenc.c`/`isom_tags.c` codec-tag
//!   tables, `ff_get_wav_header`, `ff_codec_get_tag`, `ff_put_bmp_header`
//!   and `ff_put_wav_header` used by the `V_MS/VFW/FOURCC` and `A_MS/ACM`
//!   demuxer and muxer paths.
//! - [`webm_chunk`]: `webm_chunk.c`, the DASH chunk muxer (header chunk +
//!   one file per chunk over the crate's Matroska/WebM muxer).
//! - [`webmdashdemux`]: the `webm_dash_manifest` demuxer mode of
//!   `matroskadec.c`, filling the `webm_dash_manifest_*` stream metadata
//!   (cues, bandwidth, cluster keyframe check, cue timestamps).
//! - [`webmdashenc`]: `webmdashenc.c`, the WebM DASH Manifest XML muxer
//!   consuming `webm_dash_manifest_*` stream metadata.
//! - [`lzo`]: `libavutil/lzo.c` `av_lzo1x_decode`, used by the matroska
//!   `ContentCompAlgo` LZO content encoding.
//! - [`qtpalette`]: `qtpalette.c`, `ff_get_qtpalette` for `V_QUICKTIME`
//!   palettes.
//!
//! `AUDIT.md` (crate root) records the function-by-function audit of
//! `matroskadec.c`, `matroskaenc.c`, `matroska.c`, `webm_chunk.c` and
//! `webmdashenc.c` against release/9.1, including the documented limits
//! (no coded side data in the local `AVStream`, no BZLIB content encoding,
//! no RealAudio reassembly, ...).

#![forbid(unsafe_code)]

pub mod attachments;
pub mod codec_tags;
pub mod demux;
pub mod ebml;
pub mod inflate;
pub mod language;
pub mod lzo;
pub mod mux;
pub mod qtpalette;
pub mod riff;
pub mod tags;
pub mod webm_chunk;
pub mod webmdashdemux;
pub mod webmdashenc;

pub use demux::MatroskaDemuxer;
pub use mux::MatroskaMuxer;
pub use attachments::MatroskaAttachment;
pub use webm_chunk::{ChunkIo, FileChunkIo, MemoryChunkIo, WebmChunkMuxer};
pub use webmdashdemux::WebmDashManifestDemuxer;
pub use webmdashenc::WebmDashManifestMuxer;
