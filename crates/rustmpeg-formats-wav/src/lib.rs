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
//! IEC 61937 payloads are detected by `set_spdif` and read by
//! [`spdif::ff_spdif_read_packet`] (port of `spdifdec.c` / `spdif.c`,
//! including the ADTS header parser needed for AAC bursts) through the
//! [`spdif`] module. `ID3 `/`id3 ` chunks are parsed by the local
//! [`id3v2`] module (port of the `id3v2.c` subset: tag frames, metadata
//! conversion, date merge, `APIC`, `CHAP`, `PRIV`); APIC frames add
//! attached-picture streams, CHAP frames add chapters, and PRIV frames add
//! `id3v2_priv.<owner>` metadata. Compressed ID3v2 frames remain unsupported
//! (no local zlib), matching the other format crates' ID3v2 ports.
//!
//! # Audit against FFmpeg release/9.1
//!
//! Every function of `wavdec.c`, `wavenc.c`, `riffdec.c` and `riffenc.c`.
//! `yes` = ported with the same behaviour; `partial` = ported with a
//! documented adaptation; `no` = not expressible in the local model or not a
//! WAV path; `elsewhere` = another crate in this workspace owns it.
//!
//! ## wavdec.c
//!
//! | upstream | here | status |
//! |---|---|---|
//! | `set_max_size` | `demux::default_packet_size`, `WavDemuxer::set_max_size` | yes (`max_size` option as a setter; reads are no longer capped at 64 KiB) |
//! | `set_spdif` | `WavDemuxer::set_spdif` + `spdif::ff_spdif_probe` | yes (codec_tag == 1, 64 KiB probe, score > `AVPROBE_SCORE_EXTENSION`) |
//! | `next_tag` | inline in `WavDemuxer::read_header` | yes (RIFX sizes are big-endian) |
//! | `wav_seek_tag` | `WavDemuxer::wav_seek_tag` | yes |
//! | `find_tag` | `WavDemuxer::find_tag` | yes |
//! | `wav_probe` | `WavDemuxer::probe_bytes` | yes |
//! | `handle_stream_probing` | — | no (sets `AVStreamInternal.request_probe`/`probe_packets`; the local `AVStream` has no such fields) |
//! | `wav_parse_fmt_tag` | `WavDemuxer::parse_fmt` + time base in `read_header` | partial (`need_parsing`/`handle_stream_probing` omitted) |
//! | `wav_parse_xma2_tag` | `WavDemuxer::parse_xma2` | yes (`need_parsing` omitted) |
//! | `wav_parse_bext_string` | `bext::parse_bext_string` | yes |
//! | `wav_parse_bext_tag` | `bext::read_bext_tag` | yes |
//! | `wav_metadata_conv` | `bext::WAV_METADATA_CONV` | yes |
//! | `wav_read_header` | `WavDemuxer::read_header` | partial (all chunks + ds64 + post-processing + ID3 + SPDIF; W64 and generic stream probing omitted) |
//! | `find_guid` | `rustmpeg-formats-w64` | elsewhere (W64 demuxer) |
//! | `wav_read_packet` | `WavDemuxer::read_packet` | partial (SPDIF dispatch, SMV interleaving, `find_tag`, block sizing, `ignore_length`; W64 branch is the w64 crate; local pts/dts/duration additions documented in the code) |
//! | `wav_read_seek` | `WavDemuxer::read_seek` + local `ff_pcm_read_seek` | partial (codec switch + SMV block ported; `stream_index` selector absent from the local trait) |
//! | `demux_options` (`ignore_length`, `max_size`) | `set_ignore_length`, `set_max_size` | partial (no `AVOption` system) |
//! | `w64_probe`, `w64_read_header`, `ff_w64_demuxer` | `rustmpeg-formats-w64` | elsewhere |
//!
//! ## wavenc.c
//!
//! | upstream | here | status |
//! |---|---|---|
//! | `bwf_write_bext_string` | `bext::put_bext_string` | yes |
//! | `bwf_write_bext_chunk` | `bext::write_bext_chunk` | yes |
//! | `wav_init` | checks in `WavMuxer::write_header` | yes for the local split model (channels, peak/RF64 interplay; the non-seekable `RF64_AUTO` rule is replaced by the seekable `patch_trailer` model) |
//! | `wav_deinit` | — | n/a (Rust drops the buffers) |
//! | `peak_init_writer` | `WavMuxer::peak_init_writer` | yes |
//! | `peak_write_frame` | `WavMuxer::peak_write_frame` | yes |
//! | `peak_write_chunk` | `WavMuxer::peak_write_chunk` | yes (non-bitexact timestamp uses UTC, see below; sets `wav->data = peak` when unset) |
//! | `wav_write_header` | `WavMuxer::write_header` | yes for the local model (RIFF/RF64, ds64, fmt, `JUNK` for `RF64_AUTO`, fact, bext, peak init, LIST/INFO, data, `avpriv_set_pts_info`; every `ff_put_wav_header` failure maps to `AVERROR(ENOSYS)`) |
//! | `wav_write_packet` | `WavMuxer::write_packet` | yes (payload, peak accumulation, min/max pts) |
//! | `wav_write_trailer` | `WavMuxer::patch_trailer` (+ flush in `write_trailer`) | yes for the seekable model (data/RIFF size, fact, ds64 + fmt rewrite, peak chunk only when `peak_output` was allocated) |
//! | muxer options (`write_bext`, `rf64`, peak) | `set_write_bext`, `set_rf64`, `set_write_peak`, `set_peak_block_size`, `set_peak_format`, `set_peak_ppv`, `set_strict_std_compliance` | partial (setters instead of AVOptions) |
//! | `start_guid`, `end_guid`, `w64_write_header`, `w64_write_trailer` | `rustmpeg-formats-w64` | elsewhere |
//!
//! ## riffdec.c
//!
//! | upstream | here | status |
//! |---|---|---|
//! | `ff_get_guid` | inline in `parse_waveformatex` | yes (short read zeroes the GUID, error ignored by the caller) |
//! | `ff_codec_guid_get_id` | `wav_tags::wav_guid_get_codec_id` | yes (full `ff_codec_wav_guids[]` table) |
//! | `parse_waveformatex` | `WavDemuxer::parse_waveformatex` | yes |
//! | `compute_bitrate` | `demux::compute_bitrate` | yes |
//! | `ff_get_wav_header` | `WavDemuxer::parse_fmt` | yes (WAVEFORMAT/PCM/EX/EXTENSIBLE, `HEAAC`, XMA1, RIFX, G.726, RHETOREX, AAC_LATM, layout mismatch, bitrate override) |
//! | `ff_wav_codec_get_id` | `demux::ff_wav_codec_get_id_full` | yes |
//! | `ff_get_bmp_header` | `rustmpeg-formats-avi` | elsewhere (video BITMAPINFOHEADER, not a WAV path) |
//! | `ff_read_riff_info` | `riff_info::read_riff_info` | yes |
//!
//! ## riffenc.c
//!
//! | upstream | here | status |
//! |---|---|---|
//! | `ff_start_tag` | `mux::start_tag` (and inline in `riff_info`/`bext`) | yes |
//! | `ff_end_tag` | `mux::end_tag` (and inline in `riff_info`/`bext`) | yes |
//! | `ff_put_wav_header` | `WavMuxer::put_wav_header_with_flags` (`put_wav_header` = flags 0) | yes (`HEAAC`, G.723.1, GSM_MS/ADPCM_IMA_WAV extradata, ADPCM byte rates, EAC3/DFPWM GUID, ADTS tag check, `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX` / `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK`, and the `s->strict_std_compliance < FF_COMPLIANCE_NORMAL` channel-mask rule via `WavMuxer::set_strict_std_compliance`) |
//! | `ff_put_bmp_header` | `rustmpeg-formats-avi`, `rustmpeg-formats-asf` | elsewhere (video BITMAPINFOHEADER) |
//! | `ff_parse_specific_params` | `rustmpeg-formats-nut`, `rustmpeg-formats-avi` | elsewhere (not used by WAV) |
//! | `ff_riff_write_info_tag` | `riff_info::riff_write_info_tag` | yes |
//! | `riff_tags[]` | `riff_info::RIFF_TAGS` | yes |
//! | `riff_has_valid_tags` | `riff_info::riff_has_valid_tags` | yes |
//! | `ff_riff_write_info` | `riff_info::riff_write_info` | yes |
//! | `ff_put_guid` | `wav_tags::wav_codec_get_guid` callers | partial (only the WAV GUID table is needed here) |
//! | `ff_get_codec_guid` | `wav_tags::wav_codec_get_guid` | yes |
//!
//! ## spdifdec.c / spdif.c / adts_header.c / adts_parser.c
//!
//! | upstream | here | status |
//! |---|---|---|
//! | `ff_spdif_probe` | `spdif::ff_spdif_probe` | yes |
//! | `spdif_get_offset_and_codec` | `spdif::spdif_get_offset_and_codec` | yes |
//! | `spdif_get_pkt_size_bits` | `spdif::spdif_get_pkt_size_bits` | yes |
//! | `ff_spdif_read_packet` | `spdif::ff_spdif_read_packet` | yes (logging/need_parsing omitted; stream-creation branch kept) |
//! | `ff_spdif_bswap_buf16` | `spdif::ff_spdif_bswap_buf16` | yes |
//! | `ff_adts_header_parse` | `spdif::ff_adts_header_parse` | yes (7-byte header bit reader) |
//! | `ff_adts_header_parse_buf` | `spdif::ff_adts_header_parse_buf` | yes |
//! | `av_adts_header_parse` | `spdif::av_adts_header_parse` | yes (short slice returns `AVERROR(EINVAL)` instead of overreading) |
//!
//! ## id3v2.c
//!
//! The subset used by wavdec's `ID3 `/`id3 ` chunk (`ff_id3v2_read`,
//! `ff_id3v2_parse_apic`, `ff_id3v2_parse_chapters`,
//! `ff_id3v2_parse_priv`) lives in [`id3v2`], ported locally because format
//! crates do not depend on each other.
//!
//! ## Documented model adaptations
//!
//! * `AVChannelLayout` is [`rustmpeg_codec_core::codec_par::ChannelLayout`]
//!   (mask + channel count, no `order`): mono/stereo detection in
//!   `put_wav_header` treats mask 0 as the default native layout.
//! * No AVOption system: demuxer/muxer options are setters on the contexts.
//! * `AVFormatContext.strict_std_compliance` is not a field of the local
//!   context, so [`WavMuxer::set_strict_std_compliance`] carries it (default
//!   `FF_COMPLIANCE_NORMAL` = 0). `ff_put_wav_header`'s `flags` argument is
//!   exposed through [`WavMuxer::put_wav_header_with_flags`]
//!   (`put_wav_header` passes 0, like `wavenc.c`).
//! * `AvioRead` is always seekable, so wavdec's non-seekable branches are
//!   unreachable; `AvioWrite` cannot seek, so the seekable half of
//!   `wav_write_trailer` lives in [`WavMuxer::patch_trailer`].
//! * `AVStreamInternal` fields (`request_probe`, `need_parsing`, `cur_dts`)
//!   are generic-layer state; the SMV interleaving tracks `cur_dts` locally.
//!   SPDIF packets keep `ff_spdif_read_packet`'s raw payload/pos; like the
//!   audio path, `WavDemuxer::read_packet` also fills the accumulated pts and
//!   the `av_get_audio_frame_duration2` duration that upstream's generic
//!   `compute_pkt_fields` produces.
//! * ID3 `APIC` pictures are exposed on `AVStream::attached_pic` (with
//!   `AV_DISPOSITION_ATTACHED_PIC`), `CHAP` frames create chapters with
//!   `time_base 1/1000`, and `PRIV` frames add `id3v2_priv.<owner>` metadata.
//!   `avformat_queue_attached_pictures()` packet queueing lives above the
//!   demuxer and is not modelled by `read_packet`.
//! * The peak envelope chunk's ASCII timestamp uses UTC from
//!   `std::time::SystemTime` (upstream formats `localtime_r()`; the crate has
//!   no timezone data). Bitexact output is all zeroes, exactly like upstream,
//!   and is covered byte-for-byte by the oracle tests.

#![forbid(unsafe_code)]

pub mod bext;
pub mod chapters;
pub mod demux;
pub mod id3v2;
pub mod mux;
pub mod riff_info;
pub mod spdif;
pub mod wav_tags;

pub use demux::WavDemuxer;
pub use mux::WavMuxer;
