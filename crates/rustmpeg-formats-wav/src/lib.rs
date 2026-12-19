//! WAV demuxer & muxer — ports of `libavformat/wavdec.c`, `wavenc.c`,
//! `riffdec.c` (`ff_get_wav_header`), `riffenc.c` (`ff_put_wav_header`).
//!
//! Scope: RIFF/RIFX/RF64(input ds64)/BW64 headers, fmt / fmt-extensible /
//! fact / data chunks, PCM + ADPCM-tag mapping via the verbatim tag table.
//! LIST/INFO metadata is read (`ff_read_riff_info`) and written
//! (`ff_riff_write_info`) through the [`riff_info`] module; `bext` broadcast
//! metadata through [`bext`]; `cue `/`adtl` chapters through [`chapters`].
//! bext/peak/SMV/XMA2 decode paths are recognized-but-skipped streaming
//! chunks (matches upstream's skip behavior for unknown chunks).

#![forbid(unsafe_code)]

pub mod bext;
pub mod chapters;
pub mod demux;
pub mod mux;
pub mod riff_info;
pub mod wav_tags;

pub use demux::WavDemuxer;
pub use mux::WavMuxer;
