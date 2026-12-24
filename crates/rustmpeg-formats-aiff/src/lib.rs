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
//!
//! # Upstream audit (FFmpeg release/9.1)
//!
//! Oracle: system `ffmpeg`/`ffprobe` 9.1 (Gyan full build). Fixtures are real
//! files produced by that binary; `tests/oracle_aiff.rs`,
//! `tests/oracle_aiff_extra.rs` and `tests/oracle_aiff_id3.rs` compare the
//! demuxer with `ffprobe` and require byte-identical mux output where the
//! stream is deterministic.
//!
//! ## `libavformat/aiffdec.c`
//!
//! | Upstream (line) | Behaviour | Local port | Status |
//! |---|---|---|---|
//! | `aiff_codec_get_id(bps)` (L44) | `<=8` S8, `<=16` S16BE, `<=24` S24BE, `<=32` S32BE, else NONE | `aiff::aiff_codec_get_id_bps` | exact |
//! | `get_tag` (L60) | `avio_feof` -> `AVERROR_INVALIDDATA`; RL32 tag + RB32 size | `AiffDemuxer::get_tag` | exact |
//! | `get_meta` (L74) | read chunk, NUL-terminate, `av_dict_set(&s->metadata, key, ...)`; skips remainder. NAME=title, AUTH=author, (c) =copyright, ANNO=comment | `demux::get_meta` | exact for valid UTF-8; non-UTF-8 bytes are converted lossily because local metadata is `String` (documented limit) |
//! | `get_aiff_header` (L96) | COMM channels/num_frames/bits, 80-bit extended rate (`exp - 16383 - 63`, range `-63..63`), AIFF-C compression fourcc, codec switch, `block_align`, `av_get_audio_frame_duration2(par, block_align)`, `bit_rate = av_rescale(sr, ba*8, block_duration)` | `AiffDemuxer::get_aiff_header` + `aiff::audio_frame_duration` / `aiff::aiff_bit_rate` | exact; fixed `av_get_audio_frame_duration2` exact-bps prefix (ADPCM_G722/ADPCM_IMA_WS=4, CBD2_DPCM/SDX2_DPCM=8) |
//! | `aiff_probe` (L214) | `FORM`, RB32 size >= 4, `AIFF`/`AIFC` -> 100 | `AiffDemuxer::probe_bytes` | exact |
//! | `aiff_read_header` (L227) | chunk loop: COMM, `ID3 ` (`ff_id3v2_read` + parse APIC/chapters), FVER, NAME/AUTH/(c) /ANNO, SSND (data_end/offset/block size), `wave` (extradata, QDM2/Qclp, QCELP rate), CHAN (`ff_mov_read_chan`), APCM, APPL/stoc VADPCMCODES, tag 0, odd padding; `ff_replaygain_export(st, s->metadata)` before `got_sound:`; got_sound checks, pts info, `duration = nb_frames * block_duration`, seek to sound offset | `AiffDemuxer::read_header` + `read_chan` | exact except: non-seekable branches are unreachable (all local `AvioRead`s are seekable); ReplayGain is exposed as [`AiffDemuxer::replaygain`] instead of coded side data; page/description logs omitted |
//! | `aiff_read_packet` (L432) | `data_end - tell` clamp, `block_align` check, `ADPCM_IMA_QT/GSM/QDM2/QCELP` one block else `(4096/ba)*ba`, read, clear `CORRUPT`, stream 0, `duration = (res/ba)*block_duration` | `AiffDemuxer::read_packet` | exact (framework sets `AV_PKT_FLAG_KEY`, matching ffprobe `flags=K__`) |
//! | `.read_seek = ff_pcm_read_seek` | `libavformat/pcm.c` | `pcm::ff_pcm_read_seek` via `AiffDemuxer::read_seek` | exact (see `pcm.rs` limits) |
//!
//! ## `libavformat/aiffenc.c`
//!
//! | Upstream (line) | Behaviour | Local port | Status |
//! |---|---|---|---|
//! | `put_id3v2_tags` (L46) | early return if no metadata/chapters/pictures; `ID3 ` chunk with zero size, `ff_id3v2_start`, `ff_id3v2_write_metadata`, `ff_id3v2_write_apic` per queued picture, `ff_id3v2_finish(metadata_header_padding)`, patch chunk size, odd pad byte | `AiffMuxer::put_id3v2_tags` | exact |
//! | `put_meta` (L84) | `av_dict_get(s->metadata, key, NULL, 0)` (case-insensitive, first entry), `strlen`, `FFALIGN(size, 2)`, write fourcc + size + value (NUL included for odd lengths) | `AiffMuxer::put_meta` | exact; fixed lookup to first case-insensitive entry (and NUL truncation like `strlen`) |
//! | `aiff_write_header` (L102) | one audio + optional video streams; requires `codec_tag`; FORM AIFF/AIFC; FVER `0xA2805140` for AIFC (requires `block_align`); metadata chunks in NAME/AUTH/(c) /ANNO order; COMM 18/24; bits fallback `av_get_bits_per_sample`; block_align fallback; 80-bit extended sample rate; AIFC fourcc + 2 zero bytes; `wave` extradata for QDM2/Qclp; CHAN for `order == NATIVE && channels > 2`; SSND header; sets stream time_base | `AiffMuxer::write_header` + `aiff::chan_payload` | exact; fixed `bits_per_sample` to use full `av_get_bits_per_sample` (G728=2, ADPCM_IMA_QT=4, CBD2/SDX2=8) and fixed `layout_masks::MONO` to front-center (0x4) |
//! | `aiff_write_packet` (L211) | audio -> raw write; other streams -> queue first picture only (`nb_frames` gate); framework increments `nb_frames` | `AiffMuxer::write_packet` | exact |
//! | `aiff_write_trailer` (L232) | even pad, optional `put_id3v2_tags`, patch FORM size, COMM frame count `(data_size - ssnd - 12)/block_align`, SSND size `data_size - ssnd - 4` | `AiffMuxer::write_trailer` + `patch_sizes` | exact; local `AvioWrite` is write-only, so fixups are applied in memory by `patch_sizes` |
//! | `aiff_deinit` (L268) | free packet list | drop | exact |
//! | `options[]` (L277) | `write_id3v2` default 0, `id3v2_version` default 4 (range 3..4), `metadata_header_padding` | `AiffMuxer` public fields | exact |
//!
//! ## Shared tables / helpers
//!
//! | Upstream | Behaviour | Local port | Status |
//! |---|---|---|---|
//! | `ff_codec_aiff_tags` (`aiff.c` L26) | 27 codec/tag entries + sentinel | `aiff::AIFF_CODEC_TAGS` | exact |
//! | `ff_codec_get_id` (`utils.c` L143) | exact fourcc match, then `ff_toupper4` case-insensitive pass | `aiff::aiff_codec_get_id` + `aiff::ff_toupper4` | exact; fixed missing case-insensitive pass (e.g. `SOWT` -> PCM_S16LE) |
//! | `ff_codec_get_tag` (`utils.c` L133) | first matching codec id -> tag, 0 if absent | `aiff::aiff_codec_get_tag` | exact (`Option<u32>`) |
//! | `mov_channel_layout` / `ff_mov_write_chan` (`isom.c` L404/L430) | native mask -> AIFF CHAN layout tag, else `0x10000` + bitmap + zero descriptions | `aiff::MOV_CHANNEL_LAYOUT` / `aiff::chan_payload` | exact table and encoding |
//! | `ff_mov_read_chan` / `mov_get_channel_layout` (`mov_chan.c` L550/L377) | `<12` -> INVALIDDATA; size/descriptions check; USE_DESCRIPTIONS builds custom layout; USE_BITMAP (`0x10000`, bitmap < 0x40000, popcount check); layout tag if low 16 bits match channels -> map + canonical retype | `AiffDemuxer::read_chan` + `aiff::chan_layout_tag_to_mask` | native/bitmap tags exact; fixed reverse table: MONO=0x4, tags 103-106, 112=CUBE, 130=0x6000060f, 135=0x60b; tags whose upstream order stays `AV_CHANNEL_ORDER_CUSTOM` return `None` because local `ChannelLayout` has mask+count only |
//! | `av_get_bits_per_sample` / `av_get_exact_bits_per_sample` / `get_audio_frame_duration` (`libavcodec/utils.c`) | bit widths and audio frame durations | `rustmpeg_codec_core::avcodec` + `aiff::bits_per_sample` / `aiff::audio_frame_duration` | exact for all AIFF table codecs; fixed exact-bps prefix |
//! | `ff_replaygain_export` (`replaygain.c`) | ReplayGain tags -> `AVReplayGain` payload | `rustmpeg_format_core::replaygain` + `AiffDemuxer::replaygain` | exact values; fixed missing call in `aiff_read_header` (skipped on early `got_sound`) |
//! | `ff_id3v2_read` / `ff_id3v2_parse_apic` / `ff_id3v2_parse_chapters` (`id3v2.c`) | ID3v2 tags, APIC attached pictures, CHAP chapters | `id3v2.rs` | exact for the AIFF chunk; see `id3v2.rs` documented limits |
//! | `ff_id3v2_start` / `ff_id3v2_write_metadata` / `ff_id3v2_write_apic` / `ff_id3v2_finish` (`id3v2enc.c`) | ID3v2.3/v2.4 tag writer with zlib decode path on read, metadata/chapters/APIC | `id3v2enc.rs` | exact for tested metadata/chapters/APIC; see `id3v2enc.rs` documented limits |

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
