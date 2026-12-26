# Matroska/WebM audit against FFmpeg release/9.1

Line-by-line audit of the Matroska family in this crate against upstream
`libavformat` at `release/9.1`:

| upstream file | local file(s) |
| --- | --- |
| `libavformat/matroskadec.c` | `src/demux.rs`, `src/tags.rs`, `src/attachments.rs` |
| `libavformat/matroskaenc.c` | `src/mux.rs`, `src/tags.rs`, `src/attachments.rs` |
| `libavformat/matroska.c` | `src/codec_tags.rs`, `src/tags.rs`, `src/language.rs`, `src/demux.rs` |
| `libavformat/riff.c`, `libavformat/riffdec.c`, `libavformat/isom_tags.c` | `src/riff.rs` |
| `libavformat/webm_chunk.c` | `src/webm_chunk.rs` |
| `libavformat/webmdashenc.c` | `src/webmdashenc.rs` |

Status legend:

* **yes** - ported literally (same control flow and observable result).
* **partial** - the listed sub-behaviour is ported; the note names what is
  missing and why.
* **no** - not ported; the note gives the reason.
* **n/a** - there is nothing to port in this workspace's data model
  (for example `AVCodecParameters.coded_side_data` does not exist, so
  functions whose only effect is adding coded side data cannot be expressed).

The crate is a clean-room Rust port with safe code only (`#![forbid(unsafe_code)]`).
"Local model" below means the structs of `rustmpeg-util`,
`rustmpeg-codec-core` and `rustmpeg-format-core`.

## matroskadec.c

| upstream function | ported? | local / note |
| --- | --- | --- |
| `matroska_reset_status` | partial | `MatroskaDemuxer::read_seek` resets the in-memory cursor, pending queue and skip state. There is no EBML level stack because the whole input is held in memory. |
| `matroska_resync` | yes | `MatroskaDemuxer::resync` (scans for the next Cluster id, used after byte seeks). |
| `ebml_read_num` | yes | `MatroskaDemuxer::ebml_num`. |
| `ebml_read_length` | yes | `ebml::read_size` (all-ones value bits = unknown length). |
| `ebml_read_uint` | yes | `MatroskaDemuxer::uint`. |
| `ebml_read_sint` | yes | `MatroskaDemuxer::sint`. |
| `ebml_read_float` | yes | `MatroskaDemuxer::float` (0/4/8 byte payloads). |
| `ebml_read_ascii` | yes | `ebml_utf8` (payload is NUL-terminated in C). |
| `ebml_read_binary` | yes | binary payloads are slices (`EbmlBin` = `&[u8]` + position). |
| `ebml_read_master` | yes | `master_end` / `child_end` bound a master element's children. |
| `matroska_ebmlnum_sint` | yes | `MatroskaDemuxer::ebml_sint` (EBML lacing). |
| `ebml_parse` | partial | no generic `EbmlSyntax` engine: each master element has a hand-written loop over its upstream syntax table. Unknown elements are skipped by size, level-1 elements are found by the segment scan below. |
| `ebml_parse_id` | partial | the syntax tables are matched by `match id` in each parser. |
| `ebml_parse_nest` | partial | syntax defaults are the `Default` impls of `TrackState`, `TrackEncoding`, `VideoColor`, `MatroskaTagTarget`, ... |
| `is_ebml_id_valid` | yes | `ebml::read_id` rejects invalid leading bytes. |
| `matroska_find_level1_elem` | partial | level-1 elements are located by a linear segment scan plus the SeekHead entries (`MatroskaDemuxer::parse_seekhead`); no duplicate-element bookkeeping. |
| `ebml_free` | yes | Rust drop. |
| `matroska_probe` | yes | `MatroskaDemuxer::probe_bytes` (including the unknown-length header and `AVPROBE_SCORE_EXTENSION` fallback). |
| `matroska_find_track_by_num` | yes | linear `TrackState` lookup. |
| `matroska_decode_buffer` | partial | header stripping, zlib (`crate::inflate::inflate_zlib`) and LZO (`crate::lzo::av_lzo1x_decode`, including the upstream 3x output-buffer retry loop capped at 10 MB) are ported. BZLIB has no port in this workspace. |
| `matroska_convert_tag` | yes | `tags::convert_tag`. |
| `matroska_convert_tags` | yes | `MatroskaDemuxer::convert_tags`. |
| `matroska_parse_seekhead_entry` | partial | SeekHead targets are parsed directly at their absolute position (the file is already in memory, so there is no `avio_seek` bookkeeping). |
| `matroska_execute_seekhead` | yes | the post-scan SeekHead pass in `read_header` (parses elements the linear scan did not reach). |
| `matroska_add_index_entries` | partial | CuePoints are stored in `MatroskaDemuxer::cues`; `AVStream` has no `index_entries` field in the local model, so per-stream index tables are not materialised. |
| `matroska_parse_cues` | yes | `MatroskaDemuxer::parse_cues`; consumed by `read_seek`. |
| `matroska_parse_content_encodings` | yes | `MatroskaDemuxer::parse_content_encodings` (algorithm coverage limited by `matroska_decode_buffer`). |
| `matroska_aac_profile` | yes | `MatroskaDemuxer::aac_profile`. |
| `matroska_aac_sri` | yes | `MatroskaDemuxer::aac_sri`. |
| `matroska_metadata_creation_time` | yes | `tags::dict_set_timestamp` (`DateUTC/1000 + 978307200000000`, then the ISO-8601 formatter). |
| `matroska_parse_flac` | yes | `MatroskaDemuxer::parse_flac` (keeps `fLaC`+STREAMINFO, reads the channel mask from Vorbis comments). |
| `mkv_field_order` | yes | `MatroskaDemuxer::mkv_field_order` (including the Lavf57.36-57.51 MuxingApp workaround). |
| `mkv_stereo_mode_display_mul` | yes | `MatroskaDemuxer::stereo_mode_display_mul`. |
| `mkv_stereo3d_conv` | n/a | exports `AV_PKT_DATA_STEREO3D` coded side data; `AVCodecParameters` has no coded side data in the local model. |
| `mkv_parse_video_color` | partial | colour space/primaries/transfer/range are copied to `AVCodecParameters`. Mastering-display and content-light side data are not expressible (no `coded_side_data`); ChromaLocation is not set. |
| `mkv_create_display_matrix` | n/a | display-matrix coded side data has no local home. |
| `mkv_parse_video_projection` | n/a | spherical / display-matrix coded side data has no local home. |
| `mkv_parse_dvcc_dvvc` | no | DoVi configuration side data has no local home and the DoVi structs are not in this crate's model. |
| `mkv_parse_hvce` | no | HEVC extradata `hvcE` handling needs the hvcC parser, which is not in `rustmpeg-format-core`. |
| `mkv_parse_block_addition_mappings` | yes | `BlockAdditionMapping` parsing. |
| `get_qt_codec` | yes | `MatroskaDemuxer::get_qt_codec` (demux.rs): selects `riff::MOV_VIDEO_TAGS` / `riff::MOV_AUDIO_TAGS` by track type, normalizes noncompliant private data starting with the fourcc by shifting 4 bytes and writing the big-endian size, then resolves the fourcc. |
| `mka_parse_audio_codec` | partial | PCM bit-depth refinement, AAC fallback config, ALAC atom, TTA, RA-144 sample-rate fixup, FLAC and WavPack defaults are ported. `A_MS/ACM` is ported via `riff::ff_get_wav_header` (WAVEFORMAT/WAVEFORMATEX/WAVEFORMATEXTENSIBLE/HEAACWAVEFORMAT/XMA, WAV codec tags and GUIDs, `compute_bitrate`), with `extradata_offset = min(CodecPrivate.size, 18)`. `A_QUICKTIME` is ported (size >= 32, `get_qt_codec`, zero-fourcc `raw `/`twos` fallbacks by `sample_size`, 8-bit `two`/`sowt` -> `PCM_S8`). The RealAudio codec-private parsing (RA_288/COOK/ATRAC3/SIPR) and ATRAC1 block alignment are not. |
| `mka_parse_audio` | yes | sample rate, channel layout, bit depth, initial padding and seek preroll (Opus at 48 kHz). |
| `mkv_parse_video_codec` | yes | `V_MS/VFW/FOURCC` (biSize odd-padding trim, `ms_compat`, biBitCount at +14, biCompression at +16 looked up in the complete `ff_codec_bmp_tags` then `ff_codec_movvideo_tags`, `extradata_offset = 40`), `V_QUICKTIME` (`get_qt_codec`, `SMI `->`SVQ3`, `ff_get_qtpalette()` for CodecPrivate >= 86 with `has_palette`/`palette`, `bits_per_coded_sample`), RealVideo extradata offset, ProRes codec tag and the VP9 CodecPrivate discard are ported.
| `mkv_parse_video` | partial | dimensions, field order, display-size SAR, frame rate, stereo-mode metadata, alpha metadata and colour fields are ported. The QuickTime palette is attached as `AV_PKT_DATA_PALETTE` side data on the first delivered packet (matroska_deliver_packet). Cropping, projection and stereo3d side data are not expressible. |
| `mkv_parse_subtitle_codec` | yes | ARIB caption profile and WebVTT dispositions. |
| `matroska_parse_tracks` | partial | track accept/skip rules, dispositions, language/title metadata, time base, codec parsing and CodecPrivate extradata. Coded side data is not expressible. |
| `matroska_parse_dovi_streams` | no | DoVi configuration/stream creation is not in the local model. |
| `matroska_read_header` | partial | EBML header checks, doctype handling, Segment resync, Info/Tracks/Chapters/Attachments/Tags/Cues/SeekHead, duration, metadata, attached pictures, chapters and tag conversion. `matroska_parse_dovi_streams()` and stream-level coded side data are not ported. |
| `matroska_deliver_packet` | yes | `MatroskaDemuxer::pending` pop. |
| `matroska_clear_queue` | yes | `pending.clear()` in `read_seek`. |
| `matroska_parse_laces` | yes | `MatroskaDemuxer::parse_laces` (none/Xiph/fixed/EBML, upstream error checks). |
| `matroska_parse_rm_audio` | no | RealAudio packet reassembly needs the SIPR reorder table and per-track sub-packet state; not ported (RealAudio tracks pass through raw). |
| `matroska_parse_wavpack` | yes | `MatroskaDemuxer::parse_wavpack`. |
| `matroska_parse_prores` | yes | `MatroskaDemuxer::parse_prores`. |
| `matroska_parse_webvtt` | yes | `MatroskaDemuxer::parse_webvtt` (identifier/settings side data). |
| `matroska_parse_block_additional` | partial | BlockAdditionMapping resolution and opaque `AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL` are ported. ITU-T T.35 HDR10+/SMPTE 2094 parsing, LCEVC and the DVCC/HVCE mapping types are not (they need the corresponding AVUtil structs). |
| `matroska_parse_frame` | partial | WavPack/ProRes transforms, block additions, discard padding, pts/dts/pos/duration and ms_compat are ported. |
| `matroska_parse_block` | yes | track lookup, keyframe rules, codec delay, subtitle overlap, skip-to-keyframe, lacing, default/block duration, end timecode and per-lace packet queueing. Index-entry maintenance is omitted with `matroska_add_index_entries`. |
| `matroska_parse_cluster` | yes | unknown-length Clusters end at the next level-1 element. |
| `matroska_read_packet` | yes | linear cluster scan with resync. |
| `matroska_read_seek` | partial | Cues-based cluster seek plus skip-to-keyframe (trait `read_seek` has no stream index / flags; `ts` is AV_TIME_BASE unless `by_bytes`). No per-stream index entries. |
| `matroska_read_close` | yes | Rust drop. |
| `get_cue_desc` | yes | `MatroskaDemuxer::get_cue_desc` (demux.rs), using the `AVIndexEntry` list derived from the Cues for stream 0 (`webm_dash_manifest_index_entries` = `matroska_add_index_entries` restricted to stream 0). |
| `webm_clusters_start_with_keyframe` | yes | `MatroskaDemuxer::webm_clusters_start_with_keyframe` (parses each cluster from stream 0's first index position and checks the first queued packet's key flag). |
| `buffer_size_after_time_downloaded` | yes | `MatroskaDemuxer::buffer_size_after_time_downloaded`. |
| `webm_dash_manifest_compute_bandwidth` | yes | `MatroskaDemuxer::webm_dash_manifest_compute_bandwidth`. |
| `webm_dash_manifest_cues` | yes | `MatroskaDemuxer::webm_dash_manifest_cues` (CUES_START/CUES_END, INITIALIZATION_RANGE fixup, BANDWIDTH, CLUSTER_KEYFRAME, CUE_TIMESTAMPS). |
| `webm_dash_manifest_read_header` | yes | `WebmDashManifestDemuxer` (`src/webmdashdemux.rs`, registered in `lib.rs`) + `MatroskaDemuxer::webm_dash_manifest_read_header` (DURATION via `format_g`, INITIALIZATION_RANGE, FILENAME, TRACK_NUMBER, cues metadata, optional explicit BANDWIDTH). Options `live` and `bandwidth` with upstream defaults. Covered by `tests/oracle_webm_dash_demux.rs` against `ffprobe -f webm_dash_manifest` on `tests/fixtures/av12.webm`. |
| `webm_dash_manifest_read_packet` | yes | `WebmDashManifestDemuxer::read_packet` returns `AVERROR_EOF` always, like upstream. |

## matroskaenc.c

| upstream function | ported? | local / note |
| --- | --- | --- |
| `parse_opus_packet_duration` | no | the muxer does not compute packet durations. |
| `ebml_id_size` | yes | `ebml::write_id` / `read_id` derive the encoded length from the marker bit. |
| `put_ebml_id` | yes | `ebml::write_id`. |
| `put_ebml_size_unknown` | yes | the muxer writes the unknown-size marker directly (`0xFF`). |
| `ebml_num_size` | yes | `ebml::write_size_min` (maximum value per width). |
| `ebml_length_size` | yes | `ebml::write_size_min`. |
| `put_ebml_num` | yes | `ebml::write_size_min` / `write_size_width`. |
| `put_ebml_length` | yes | `ebml::write_size_width`. |
| `put_ebml_uid` | yes | `ElemWriter::uid_elem` (fixed 8-byte payload). |
| `put_ebml_uint` | yes | `ElemWriter::uint_elem`. |
| `put_ebml_float` | yes | `ElemWriter::float64_elem`. |
| `put_ebml_binary` | yes | `ElemWriter::bytes_elem`. |
| `put_ebml_string` | yes | `ElemWriter::str_elem`. |
| `put_ebml_void` | yes | `put_ebml_void`. |
| `start_ebml_master` / `end_ebml_master` | yes | `ElemWriter::master` (eager, known size). |
| `EbmlWriter` subsystem (`ebml_writer_add`, `open_master`, `close_master`, `close_or_discard_master`, `add_string/bin/float/uid/uint/sint/block`, `str_len`, `uint_len`, `sint_len`, `elem_len`, `master_len`, `block_len`, `write_block`, `elem_write`, `write`) | partial | the eager `ElemWriter` covers the elements this muxer emits; deferred length computation and `close_or_discard_master` (dropping empty masters) are not modelled. |
| `mkv_add_seekhead_entry` | yes | SeekHead entries assembled by `finish_buffer`. |
| `start_ebml_master_crc32` | no | the muxer writes no CRC-32 elements. |
| `end_ebml_master_crc32` | no | same. |
| `end_ebml_master_crc32_tentatively` | no | same. |
| `put_xiph_size` | yes | `MatroskaMuxer::put_xiph_size`. |
| `mkv_deinit` | yes | Rust drop. |
| `mkv_start_seekhead` | yes | 161-byte SeekHead reservation in `build_header`. |
| `mkv_write_seekhead` | yes | `finish_buffer` patches the reserved SeekHead. |
| `mkv_add_cuepoint` | partial | `MatroskaMuxer::cues` keeps (pts, track, cluster pos); CueRelativePosition and CueDuration are not kept. |
| `mkv_assemble_cues` | partial | `finish_buffer` writes grouped, per-track deduplicated CuePoints with CueTime/CueTrack/CueClusterPosition. CueRelativePosition, CueDuration and the subtitle re-entry exception are not written. |
| `put_xiph_codecpriv` | yes | `MatroskaMuxer::put_xiph_codecpriv`. |
| `put_wv_codecpriv` | yes | `assemble_codecprivate` (WavPack arm). |
| `put_flac_codecpriv` | partial | `fLaC`+STREAMINFO and the channel-mask Vorbis comment are written; the vendor string is `rustmpeg` instead of `Lavf...`. |
| `get_aac_sample_rates` | no | needs the MPEG-4 AudioSpecificConfig fields in `mkv_write_track`; the demuxer side does parse AAC extradata-free configs. |
| `mkv_assemble_native_codecprivate` | partial | Vorbis/Theora, AV1, FLAC, WavPack, H.264, ALAC, AAC, ARIB caption, ProRes and the default extradata path are ported. HEVC (`hvcC`) and VVC (`vvcC`) writers are not in `rustmpeg-format-core`; their extradata is written raw. |
| `mkv_assemble_codecprivate` | yes | `MatroskaMuxer::mkv_assemble_codecprivate`: native-id path (`mkv_assemble_native_codecprivate`), VFW video path (`ff_put_bmp_header`, with `ff_codec_get_tag(ff_codec_bmp_tags, ...)` fallback and `EINVAL` when no tag), ACM audio path (`ff_codec_get_tag(ff_codec_wav_tags, ...)` fallback + `ff_put_wav_header(..., FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX)`), and the QuickTime `V_QUICKTIME` path (0x5a-byte size/fourcc prefix). Byte-identical to the ffmpeg 9.1 fixtures for msvideo1, adpcm_ms and wmav2 (`tests/oracle_mkv_riff.rs`). |
| `mkv_put_codecprivate` | partial | writes CodecPrivate when non-empty; no reserved-size Void padding for later updates. |
| `mkv_update_codecprivate` | no | no in-place CodecPrivate update (the muxer API has no seekable output context). |
| `mkv_write_video_color` | partial | colour transfer/matrix/primaries/range are written. Mastering display and content light side data are not expressible; ChromaLocation is not written. |
| `mkv_handle_rotation` | no | needs `AV_PKT_DATA_DISPLAYMATRIX` side data. |
| `mkv_handle_spherical` | no | needs `AV_PKT_DATA_SPHERICAL` side data. |
| `mkv_write_video_projection` | no | same. |
| `mkv_write_field_order` | yes | `MatroskaMuxer::write_field_order`. |
| `mkv_write_stereo_mode` | no | stereo3d metadata/side data is not in the local model. |
| `mkv_write_blockadditionmapping` | no | block-additional mappings are not written (no alpha/HDR side data to map). |
| `codec_has_blockadditional_alpha` | no | depends on the block-additional mapping path. |
| `mkv_write_track_video` | partial | pixel dimensions, field order, display size/DAR, colour and raw fourcc are written. Cropping, projection and stereo mode are not. |
| `mkv_write_default_duration` | yes | `TrackDefaultDuration` from the frame rate. |
| `mkv_write_track` | partial | numbers/UIDs/lacing/name/language/flags/codec id/type/audio/video/CodecPrivate are written, including the native-id lookup in `ff_mkv_codec_tags` and the fallback CodecIDs `V_MS/VFW/FOURCC`, `V_QUICKTIME`, `A_MS/ACM` plus codec-tag table fallback (`V_QUICKTIME` for mov-only video tags, `ff_codec_get_tag` in `mkv_assemble_codecprivate`). Subtitle codecs without a native id return `ENOSYS`. `default_mode` inference, block-addition mappings and reserved CodecPrivate space are not. |
| `mkv_write_tracks` | yes | Tracks element (none for attachments-only files). |
| `mkv_write_simpletag` | yes | `MatroskaMuxer::write_simpletag`. |
| `mkv_write_tag_targets` | yes | `write_tag`. |
| `mkv_check_tag_name` | yes | `MatroskaMuxer::check_tag_name`. |
| `mkv_write_tag` | yes | `MatroskaMuxer::write_tag`. |
| `mkv_write_tags` | yes | `MatroskaMuxer::write_tags` (format/stream/attachment tags, DURATION reservation). |
| `mkv_new_chapter_ids_needed` | yes | `MatroskaMuxer::new_chapter_ids_needed`. |
| `mkv_write_chapters` | yes | `MatroskaMuxer::write_chapters`. |
| `get_mimetype` | yes | `attachments::get_mimetype`. |
| `mkv_write_attachments` | yes | `MatroskaMuxer::write_attachments`. |
| `get_metadata_duration` | no | the muxer does not derive Duration from stream metadata. |
| `ebml_write_header` | yes | EBML header in `build_header`. |
| `mkv_write_info` | partial | TimestampScale, Title, MuxingApp, WritingApp, DateUTC and the Duration placeholder are written. SegmentUID is not. |
| `mkv_write_header` | partial | layout is Info/Tracks/Chapters/Attachments/Tags with a SeekHead reservation; no CRC-32, SegmentUID or reserved-duration patch logic. |
| `mkv_reformat_h2645` | no | no H.264/HEVC mux-time reformatting (the bitstream filters live in `rustmpeg-bsf` and are not part of the muxer API). |
| `mkv_reformat_wavpack` | no | same. |
| `mkv_reformat_av1` | no | same. |
| `webm_reformat_vtt` | no | same. |
| `mkv_write_blockadditional` | no | block additions are not written. |
| `mkv_write_block` | partial | SimpleBlocks only (no BlockGroup for subtitles/duration/discard padding/block additions, no lacing, no relative position). |
| `mkv_end_cluster` | partial | `flush_cluster` closes the cluster; in DASH mode it writes the final size, otherwise the cluster keeps its unknown size (no seekable patching). |
| `mkv_check_new_extra_data` | no | no CodecPrivate update when extradata changes mid-stream. |
| `mkv_write_packet_internal` | partial | cluster start, 16-bit timestamp split, duration maxima, `ts_offset` and cuepoints are ported. |
| `mkv_write_packet` | partial | DASH cluster split rules and the one-packet audio cache are ported. |
| `mkv_write_flush_packet` | no | no flush-packet entry point in the local muxer API. |
| `mkv_write_trailer` | partial | flushes the cluster, writes late chapters and patches track durations; SeekHead/Cues patching and cluster-size patching are done in `finish_buffer` (in-memory output) instead of on a seekable IO. |
| `mkv_get_uid` | no | TrackUIDs are deterministic (`index + 1`) instead of `AVLFG` random ones. |
| `mkv_init` | partial | stream checks and WebM codec restrictions exist; no default_mode / option plumbing. |
| `mkv_check_bitstream` | no | no bitstream auto-insertion. |
| `mkv_query_codec` | no | no muxer codec query (WebM codec list is enforced inline). |
| `webm_query_codec` | no | same. |

## matroska.c

| upstream symbol | ported? | local / note |
| --- | --- | --- |
| `ff_mkv_codec_tags` | yes | `codec_tags::MKV_CODEC_TAGS`, same 75 entries in upstream order. |
| `ff_webm_codec_tags` | yes | `codec_tags::WEBM_CODEC_TAGS`, used by the WebM muxer restriction. |
| `ff_mkv_metadata_conv` | yes | `tags::MKV_METADATA_CONV`. |
| `ff_matroska_video_stereo_mode` | yes | `demux::MATROSKA_VIDEO_STEREO_MODE`. |

## riff.c / riffdec.c / isom_tags.c

`src/riff.rs` carries the RIFF pieces used by the `A_MS/ACM` and
`V_MS/VFW/FOURCC` demuxer paths, ported literally from release/9.1:

| upstream symbol | ported? | local / note |
| --- | --- | --- |
| `ff_codec_bmp_tags` | yes | `riff::BMP_TAGS`, complete upstream table (457 entries, upstream order). |
| `ff_codec_movvideo_tags` | yes | `riff::MOV_VIDEO_TAGS`, complete upstream table (235 entries, upstream order). |
| `ff_codec_movaudio_tags` | yes | `riff::MOV_AUDIO_TAGS`, complete upstream table (60 entries, upstream order). |
| `ff_get_qtpalette` | yes | `qtpalette::ff_get_qtpalette` (`src/qtpalette.rs`, libavformat/qtpalette.c): default 2/4/16/256-entry Macintosh palettes, greyscale ramp, Cinepak greyscale suppression and inline color tables. |
| `ff_codec_wav_tags` | yes | `riff::WAV_TAGS`, complete upstream table (86 entries, upstream order). |
| `ff_codec_wav_guids` | yes | `riff::WAV_GUIDS`. |
| `ff_toupper4` | yes | `riff::ff_toupper4`. |
| `ff_codec_get_id` | yes | `riff::ff_codec_get_id` (exact match, then case-insensitive fourcc). |
| `ff_codec_guid_get_id` | yes | `riff::ff_codec_guid_get_id`. |
| `ff_get_pcm_codec_id` | yes | `riff::ff_get_pcm_codec_id` (libavformat/utils.c). |
| `ff_wav_codec_get_id` | yes | `riff::ff_wav_codec_get_id` (PCM refinements + ADPCM_ZORK). |
| `parse_waveformatex` | yes | `riff::parse_waveformatex` (valid bits, channel mask, subformat GUID/base GUID). |
| `compute_bitrate` | yes | `riff::compute_bitrate` (PCM family via block align; ADPCM_MS/ADPCM_IMA_WAV via `av_get_audio_frame_duration2`). |
| `ff_get_wav_header` | yes | `riff::ff_get_wav_header` (14-byte WAVEFORMAT, WAVEFORMATEX, HEAACWAVEFORMAT, XMA, G.726/Rhetorex fixups, bitrate consistency override). |
| `ff_get_bmp_header` | no | not used by matroskadec (the VFW demux path reads biBitCount/biCompression directly). |
| `ff_codec_get_tag` | yes | `riff::ff_codec_get_tag` (first tag for a codec id, 0 when absent). |
| `ff_put_bmp_header` | yes | `riff::ff_put_bmp_header` (VFW BITMAPINFOHEADER, MSRLE/`BottomUp` quirks, PAL8 color table, odd-length padding). |
| `ff_put_wav_header` | yes | `riff::ff_put_wav_header` with `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX` / `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK` (WAVEFORMATEX, WAVEFORMATEXTENSIBLE, HEAACWAVEFORMAT, MP2/MP3/G723/G728/GSM generated extradata). `s->strict_std_compliance` is assumed to be the default `FF_COMPLIANCE_NORMAL` because the local `AVFormatContext` has no such field. |

## webm_chunk.c

Ported in `src/webm_chunk.rs` (see the module docs): `webm_chunk_init`,
`get_chunk_filename`, `webm_chunk_write_header`, `chunk_start`, `chunk_end`,
`webm_chunk_write_packet`, `webm_chunk_write_trailer`, `webm_chunk_deinit`
and the AVOptions (`chunk_start_index`, `header`, `audio_chunk_duration`,
`method`) with upstream defaults. `io_open` is the `ChunkIo` callback. The
chunk/Cluster/Block layout is checked against the oracle in
`tests/webm_chunk_oracle.rs`; the bytes are not claimed to be identical to
`matroskaenc.c`'s output.

## webmdashenc.c

Ported in `src/webmdashenc.rs` (see the module docs): `get_codec_name`,
`get_duration`, `write_header`, `write_footer`, `subsegment_alignment`,
`bitstream_switching`, `write_representation`,
`check_matching_width/height/sample_rate`, `free_adaptation_sets`,
`split_filename`, `write_adaptation_set`, `parse_adaptation_sets`,
`webm_dash_manifest_write_header`,
`webm_dash_manifest_write_packet` and the AVOption defaults. The manifests
are byte-identical to the oracle in `tests/dash_manifest_oracle.rs`.

## Verification

* `cargo test -p rustmpeg-formats-matroska` - unit tests plus the oracle
  suites (`oracle_mkv`, `oracle_mkv_extra`, `oracle_mkv_tags`,
  `oracle_mkv_attachments`, `oracle_mkv_audit`, `oracle_mkv_riff`,
  `oracle_mkv_quicktime_lzo`, `webm_chunk_oracle`, `dash_manifest_oracle`,
  `oracle_webm_dash_demux`).
* `oracle_mkv_quicktime_lzo` checks `V_QUICKTIME`/`A_QUICKTIME` and LZO
  content-encoding fixtures (`tests/qt/*`, `tests/lzo/*`) against system
  ffprobe 9.1: the ffmpeg-produced `v_quicktime_cinepak.mkv` plus minimal
  Matroska files carrying A_QUICKTIME sample descriptions, QuickTime palettes
  and LZO scopes 1/2/3 (with Palette side data compared too).
* `oracle_mkv_riff` additionally re-muxes the ffmpeg 9.1 VFW/ACM fixtures
  (`tests/riff/*.mkv`) through `MatroskaMuxer` and checks the emitted
  `CodecPrivate` is byte-identical to the fixture and that system `ffprobe`
  reports identical stream fields.
* `oracle_webm_dash_demux` compares the metadata written by
  `WebmDashManifestDemuxer` (default, `live`, explicit `bandwidth`) with
  `ffprobe -f webm_dash_manifest` on `tests/fixtures/av12.webm`.
* Oracle fixtures under `tests/` were produced by ffmpeg/ffprobe 9.1 and
  are compared field by field (see each test's module docs for the exact
  command lines and what is compared).
