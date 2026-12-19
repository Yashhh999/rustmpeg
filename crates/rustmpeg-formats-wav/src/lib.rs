//! WAV demuxer & muxer — ports of `libavformat/wavdec.c`, `wavenc.c`,
//! `riffdec.c` (`ff_get_wav_header`), `riffenc.c` (`ff_put_wav_header`).
//!
//! Scope: RIFF/RIFX/RF64(input ds64)/BW64 headers, fmt / fmt-extensible /
//! fact / data chunks, PCM + ADPCM-tag mapping via the verbatim tag table.
//! LIST/INFO metadata is read (`ff_read_riff_info`) and written
//! (`ff_riff_write_info`) through the [`riff_info`] module; `bext` broadcast
//! metadata through [`bext`]; `cue `/`adtl` chapters through [`chapters`].
//! The `XMA2` tag is parsed (`wav_parse_xma2_tag`) when it precedes `fmt `.
//! The muxer's seekable trailer (`wav_write_trailer`: data/fact/RIFF sizes and
//! the RF64 `ds64` rewrite) is [`mux::WavMuxer::patch_trailer`].
//! peak/SMV0/SPDIF decode paths and `ID3 `/`id3 ` chunks are
//! recognized-but-skipped streaming chunks (matches upstream's skip behavior
//! for unknown chunks; this port has no ID3v2 module).

#![forbid(unsafe_code)]

pub mod bext;
pub mod chapters;
pub mod demux;
pub mod mux;
pub mod riff_info;
pub mod wav_tags;

pub use demux::WavDemuxer;
pub use mux::WavMuxer;
