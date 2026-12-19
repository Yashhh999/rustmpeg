//! WAV demuxer & muxer — ports of `libavformat/wavdec.c`, `wavenc.c`,
//! `riffdec.c` (`ff_get_wav_header`), `riffenc.c` (`ff_put_wav_header`).
//!
//! Scope: RIFF/RIFX/RF64(input ds64)/BW64 headers, fmt / fmt-extensible /
//! fact / data chunks, PCM + ADPCM-tag mapping via the verbatim tag table.
//! LIST/INFO metadata is read (`ff_read_riff_info`) and written
//! (`ff_riff_write_info`) through the [`riff_info`] module; `bext` broadcast
//! metadata through [`bext`]; `cue `/`adtl` chapters through [`chapters`].
//! The `XMA2` tag is parsed (`wav_parse_xma2_tag`) when it precedes `fmt `.
//! `SMV0` (a WAV file with video appended) is parsed: it adds a second
//! `smvjpeg` video stream and wavdec's video/audio interleaving.
//! The muxer's seekable trailer (`wav_write_trailer`: data/fact/RIFF sizes and
//! the RF64 `ds64` rewrite) is [`mux::WavMuxer::patch_trailer`].
//!
//! The `fact` sample count and wavdec.c's `sample_count` heuristics (channel
//! de-duplication, wrong-count rejection, G.729 hack, data-size derived
//! count) set `AVStream.duration`.
//!
//! Not ported: the SPDIF payload path (`set_spdif` + `ff_spdif_read_packet`
//! from `spdifdec.c`) and `ID3 `/`id3 ` chunk parsing. No ID3v2 parser is
//! reachable from this crate: the MP3 crate only has the encoder and the DSF
//! crate embeds its own `id3v2.c` port, which this repo's convention says is
//! not shared across format crates. `ID3 `/`id3 ` chunks are skipped as
//! unknown chunks, exactly like upstream skips any unknown tag.

#![forbid(unsafe_code)]

pub mod bext;
pub mod chapters;
pub mod demux;
pub mod mux;
pub mod riff_info;
pub mod wav_tags;

pub use demux::WavDemuxer;
pub use mux::WavMuxer;
