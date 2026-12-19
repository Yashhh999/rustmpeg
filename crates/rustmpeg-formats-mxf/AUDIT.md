# MXF port audit against FFmpeg release/9.1

Scope: `libavformat/mxf.c`, `libavformat/mxfdec.c`, `libavformat/mxfenc.c`
and `libavformat/mxf.h`, plus the libavutil/libavformat helpers they call
(`timecode.c`, `aviobuf.c` string helpers, `avlanguage.c`,
`libavcodec/utils.c` `av_get_bits_per_sample` / `avpriv_find_start_code`,
`libavformat/avc.c` `ff_avc_decode_sps`, `demux_utils.c`
`ff_generate_avci_extradata`, `utils.c` `ff_dict_set_timestamp`).

Method: every C function was matched to its Rust counterpart and compared
for branches, constants, local-tag ids, UL bytes, KLV lengths, integer
widths/signedness, error codes and error-path state. Statuses:

- **PORTED** - all behaviour that is observable through the local API is
  reproduced (log-only differences excluded; `av_log` output is not part of
  the API).
- **PORTED (representation)** - the behaviour is reproduced, but through a
  different local representation (index instead of pointer, `Result`
  instead of `int`, recorded patches instead of seek-back).
- **N/A** - no Rust counterpart is needed (ownership/cleanup) or the
  behaviour belongs to infrastructure this workspace does not model
  (bitstream filters, parsers, `cur_dts`); these are listed as limits.

## mxf.c / mxf.h

| C item | Rust location | Status |
|---|---|---|
| `ff_mxf_random_index_pack_key` | `mxf.rs` `FF_MXF_RANDOM_INDEX_PACK_KEY` | PORTED |
| `ff_mxf_data_definition_uls` | `mxf.rs` `DATA_DEFINITION_ULS` | PORTED (6/6 entries) |
| `ff_mxf_codec_uls` | `mxf.rs` `CODEC_ULS` | PORTED (41/41 entries) |
| `ff_mxf_pixel_format_uls` | `mxf.rs` `PIXEL_FORMAT_ULS` | PORTED |
| `ff_mxf_codec_tag_uls` | `mxf.rs` `CODEC_TAG_ULS` | PORTED |
| `ff_mxf_color_primaries_uls` | `mxf.rs` `COLOR_PRIMARIES_ULS` | PORTED |
| `ff_mxf_color_trc_uls` | `mxf.rs` `COLOR_TRC_ULS` | PORTED (SMPTE-DC28 entry fixed to id 17) |
| `ff_mxf_color_space_uls` | `mxf.rs` `COLOR_SPACE_ULS` | PORTED |
| `ff_mxf_pixel_layouts` / `ff_mxf_decode_pixel_layout` | `mxf.rs` `PIXEL_LAYOUTS` / `ff_mxf_decode_pixel_layout` | PORTED |
| `ff_mxf_get_content_package_rate` | `mxfenc.rs` `ff_mxf_get_content_package_rate` | PORTED (`av_cmp_q`) |
| `enum MXFMetadataSetType` | `mxf.rs` `MetaSetType` | PORTED (values 1..25) |
| `enum MXFFrameLayout` | `mxf.rs` `frame_layout` | PORTED |
| `MXFCodecUL`, `MXFWrappingIndicatorType` | `mxf.rs` `MxfCodecUl`, `WrappingIndicatorType` | PORTED |
| `KLVPacket`, `MXFLocalTagPair`, `MXFContentPackageRate` | `mxfdec.rs` `KlvPacket`; raw 18-byte primer records; `(i32, AVRational)` table | PORTED (representation) |
| `PRIxUID` / `UID_ARG` / `PRINT_KEY` | - | N/A (debug logging only; `av_uuid_unparse` is the hyphenated UUID form) |

## mxfdec.c

All functions are present. `MXFMetadataReadFunc` is a typedef; the
metadata read table is `METADATA_READ_TABLE` with all 44 entries.

| C function | Rust counterpart | Status |
|---|---|---|
| `mxf_free_metadataset` | - | N/A (owned values; `read_close` has no local callback) |
| `klv_decode_ber_length` | `klv_decode_ber_length` | PORTED |
| `mxf_read_sync` | `mxf_read_sync` | PORTED |
| `mxf_read_sync_klv` | `mxf_read_sync_klv` | PORTED |
| `klv_read_packet` | `klv_read_packet` | PORTED |
| `mxf_get_stream_index` | `mxf_get_stream_index` | PORTED |
| `find_body_sid_by_absolute_offset` | `find_body_sid_by_absolute_offset` | PORTED |
| `mxf_get_eia608_packet` | `mxf_get_eia608_packet` | PORTED |
| `mxf_get_d10_aes3_packet` | `mxf_get_d10_aes3_packet` | PORTED |
| `mxf_decrypt_triplet` | `mxf_decrypt_triplet` | PORTED (`pkt->pos` fixed; int size truncation; seek-back skip) |
| `mxf_read_primer_pack` | `mxf_read_primer_pack` | PORTED (ignores read error like C) |
| `mxf_read_partition_pack` | `mxf_read_partition_pack` | PORTED (fields retained progressively on error) |
| `partition_score` | `partition_score` | PORTED |
| `mxf_add_metadata_set` | `add_metadata_set` + `mxf_metadataset_init` | PORTED |
| `mxf_read_cryptographic_context` | `mxf_read_cryptographic_context` | PORTED |
| `mxf_read_strong_ref_array` | `mxf_read_strong_ref_array` | PORTED (one avio_read, raw error) |
| `mxf_read_us_ascii_string` | `read_us_ascii_string` | PORTED (UTF-8 lossy; see limits) |
| `mxf_read_utf16_string` | `read_utf16be/le_string` -> `utils::avio_get_str16` | PORTED (GET_UTF16 surrogate handling) |
| `mxf_read_utf16be_string` | `read_utf16be_string` | PORTED |
| `mxf_read_utf16le_string` | `read_utf16le_string` | PORTED |
| `mxf_read_content_storage` | `mxf_read_content_storage` | PORTED |
| `mxf_read_source_clip` | `StructuralComponent::parse_tag` | PORTED |
| `mxf_read_timecode_component` | `TimecodeComponent::parse_tag` | PORTED (`start_frame` int truncation) |
| `mxf_read_pulldown_component` | `PulldownComponent::parse_tag` | PORTED |
| `mxf_read_track` | `Track::parse_tag` | PORTED |
| `mxf_read_sequence` | `Sequence::parse_tag` | PORTED |
| `mxf_read_essence_group` | `EssenceGroup::parse_tag` | PORTED |
| `mxf_read_package` | `Package::parse_tag` | PORTED |
| `mxf_read_essence_container_data` | `EssenceContainerData::parse_tag` | PORTED |
| `mxf_read_index_entry_array` | `IndexTableSegment::read_index_entry_array` | PORTED (int length truncation) |
| `mxf_read_index_table_segment` | `IndexTableSegment::parse_tag` | PORTED |
| `mxf_read_pixel_layout` | `Descriptor::read_pixel_layout` | PORTED (only writes on a match) |
| `mxf_read_generic_descriptor` | `Descriptor::parse_tag` | PORTED (`int` entry_count) |
| `mxf_read_mca_sub_descriptor` | `McaSubDescriptor::parse_tag` | PORTED |
| `mxf_read_ffv1_sub_descriptor` | `Ffv1SubDescriptor::parse_tag` | PORTED |
| `mxf_read_indirect_value` | `TaggedValue::read_indirect_value` | PORTED |
| `mxf_read_tagged_value` | `TaggedValue::parse_tag` | PORTED |
| `mxf_match_uid` | `mxf_match_uid` | PORTED |
| `mxf_get_codec_ul` | `mxf_get_codec_ul` | PORTED |
| `mxf_resolve_strong_ref` | `resolve_strong_ref` | PORTED (reverse search = newest wins) |
| `mxf_get_wrapping_kind` | `mxf_get_wrapping_kind` | PORTED (data essence wrapping indicator 11) |
| `mxf_get_sorted_table_segments` | `mxf_get_sorted_table_segments` | PORTED (C `int` truncation of IndexStartPosition) |
| `mxf_absolute_bodysid_offset` | `mxf_absolute_bodysid_offset` | PORTED |
| `mxf_essence_container_end` | `mxf_essence_container_end` | PORTED |
| `mxf_edit_unit_absolute_offset` | `mxf_edit_unit_absolute_offset` | PORTED (`edit_unit_out` rescale; unsigned comparisons) |
| `mxf_compute_ptses_fake_index` | `mxf_compute_ptses_fake_index` | PORTED |
| `mxf_compute_index_tables` | `mxf_compute_index_tables` | PORTED (unsigned overflow checks) |
| `mxf_is_st_422` | `mxf_is_st_422` | PORTED |
| `mxf_is_intra_only` | `mxf_is_intra_only` | PORTED |
| `mxf_umid_to_str` | `mxf_umid_to_str` | PORTED |
| `mxf_version_to_str` | `read_version` | PORTED |
| `mxf_add_umid_metadata` | inlined at the call sites | PORTED |
| `mxf_add_timecode_metadata` | `mxf_add_timecode_metadata` | PORTED |
| `mxf_resolve_timecode_component` | `mxf_resolve_timecode_component` | PORTED |
| `mxf_resolve_source_package` | `mxf_resolve_source_package` | PORTED |
| `mxf_resolve_descriptor` | `mxf_resolve_descriptor` | PORTED |
| `mxf_resolve_sourceclip` | `mxf_resolve_sourceclip` | PORTED |
| `mxf_parse_package_comments` | inlined | PORTED |
| `mxf_parse_physical_source_package` | `mxf_parse_physical_source_package` | PORTED (return value ignored like C) |
| `mxf_add_metadata_stream` | `mxf_add_metadata_stream` | PORTED |
| `mxf_get_color_range` | `mxf_get_color_range` | PORTED |
| `is_pcm` | `utils::is_pcm` | PORTED |
| `set_language` | `set_language` + `avlanguage` table | PORTED |
| `find_mca_link_id` | `find_mca_link_id_soundfield` / `_group` | PORTED |
| `parse_ffv1_sub_descriptor` | `parse_ffv1_sub_descriptor` | PORTED |
| `parse_mca_labels` | `parse_mca_labels` | PORTED (full `AVChannelLayout` + service type) |
| `mxf_parse_structural_metadata` | `mxf_parse_structural_metadata` | PORTED (fatal track ref, direct timecode ref, field dominance, ignored physical-package error) |
| `mxf_timestamp_to_int64` | `mxf_timestamp_to_int64` | PORTED |
| `mxf_read_identification_metadata` | `mxf_read_identification_metadata` | PORTED (UIDs and ISO-8601 timestamp fixed) |
| `mxf_read_preface_metadata` | `mxf_read_preface_metadata` | PORTED |
| `mxf_metadataset_init` | `mxf_metadataset_init` | PORTED |
| `mxf_read_local_tags` | `read_tags_loop` / `read_tags_loop_mxf` / `read_local_tag_header` / `local_tag_seek` | PORTED |
| `mxf_is_partition_pack_key` | `mxf_is_partition_pack_key` | PORTED |
| `mxf_parse_klv` | `mxf_parse_klv` | PORTED |
| `mxf_seek_to_previous_partition` | `mxf_seek_to_previous_partition` | PORTED |
| `mxf_parse_handle_essence` | `mxf_parse_handle_essence` | PORTED |
| `mxf_parse_handle_partition_or_eof` | `mxf_parse_handle_partition_or_eof` | PORTED |
| `mxf_get_wrapping_by_body_sid` | `mxf_get_wrapping_by_body_sid` | PORTED |
| `mxf_compute_essence_containers` | `mxf_compute_essence_containers` | PORTED |
| `mxf_find_index_table` | `find_index_table` | PORTED |
| `mxf_compute_edit_units_per_packet` | `mxf_compute_edit_units_per_packet` | PORTED |
| `mxf_handle_missing_index_segment` | `mxf_handle_missing_index_segment` | PORTED |
| `mxf_read_random_index_pack` | `mxf_read_random_index_pack` | PORTED |
| `mxf_read_header` | `mxf_read_header` | PORTED |
| `mxf_get_next_track_edit_unit` | `mxf_get_next_track_edit_unit` | PORTED |
| `mxf_compute_sample_count` | `mxf_compute_sample_count` | PORTED |
| `mxf_set_current_edit_unit` | `mxf_set_current_edit_unit` | PORTED |
| `mxf_set_audio_pts` | `mxf_set_audio_pts` | PORTED |
| `mxf_set_pts` | `mxf_set_pts` | PORTED |
| `mxf_read_packet` | `mxf_read_packet` | PORTED (error paths reset `current_klv_data`; int length truncation) |
| `mxf_read_close` | - | N/A (Rust ownership; `InputFormat` has no `read_close`) |
| `mxf_probe` | `probe_bytes` | PORTED |
| `mxf_read_seek` | `mxf_read_seek` / `seek` | PORTED (indexed `avio_seek` error ignored like C) |

## mxfenc.c

All functions are present. Muxer variants: `MxfMuxer::new` (`mxf`),
`new_opatom` (`mxf_opatom`), `new_d10` (`mxf_d10`).

| C function | Rust counterpart | Status |
|---|---|---|
| `mxf_write_wav_desc` | `write_wav_desc` | PORTED |
| `mxf_write_aes3_desc` | `write_aes3_desc` | PORTED |
| `mxf_write_cdci_desc` | `write_cdci_desc` | PORTED |
| `mxf_write_generic_sound_desc` | `write_generic_sound_desc` | PORTED |
| `mxf_write_s436m_anc_desc` | `write_s436m_anc_desc` | PORTED |
| `mxf_write_avc_subdesc` | `write_avc_subdesc` | PORTED |
| `mxf_write_ffv1_subdesc` | `write_ffv1_subdesc` | PORTED |
| `mxf_write_mpegvideo_local_tags` | `write_mpegvideo_local_tags` | PORTED |
| `choose_chroma_location` | `choose_chroma_location` | PORTED |
| `mxf_write_uuid` | `write_uuid` | PORTED |
| `mxf_write_umid` | `write_umid` | PORTED |
| `mxf_write_refs_count` | `write_refs_count` | PORTED |
| `klv_ber_length` | `klv_ber_length` | PORTED |
| `klv_encode_ber_length` | `klv_encode_ber_length` | PORTED |
| `klv_encode_ber4_length` | `klv_encode_ber4_length` | PORTED |
| `klv_encode_ber9_length` | `klv_encode_ber9_length` | PORTED |
| `mxf_get_essence_container_ul_index` | `get_essence_container_ul_index` | PORTED |
| `mxf_lookup_local_tag` | `lookup_local_tag` | PORTED |
| `mxf_mark_tag_unused` | `mark_tag_unused` | PORTED |
| `mxf_write_primer_pack` | `write_primer_pack` | PORTED (all 125 tag entries) |
| `mxf_write_local_tag` | `write_local_tag` | PORTED |
| `mxf_write_metadata_key` | `write_metadata_key` | PORTED |
| `mxf_get_codec_ul_by_id` | `get_codec_ul_by_id` | PORTED |
| `mxf_write_essence_container_refs` | `write_essence_container_refs` | PORTED |
| `mxf_write_preface` | `write_preface` | PORTED |
| `mxf_utf16len` | `mxf_utf16len` | PORTED |
| `mxf_utf16_local_tag_length` | `mxf_utf16_local_tag_length` | PORTED |
| `mxf_write_local_tag_utf16` | `write_local_tag_utf16` | PORTED |
| `store_version` | `store_version` | PORTED |
| `mxf_write_identification` | `write_identification` | PORTED |
| `mxf_write_content_storage` | `write_content_storage` | PORTED |
| `mxf_write_track` | `write_track` | PORTED |
| `mxf_write_common_fields` | `write_common_fields` | PORTED |
| `mxf_write_sequence` | `write_sequence` | PORTED |
| `mxf_write_timecode_component` | `write_timecode_component` | PORTED |
| `mxf_write_structural_component` | `write_structural_component` | PORTED |
| `mxf_write_tape_descriptor` | `write_tape_descriptor` | PORTED |
| `mxf_write_multi_descriptor` | `write_multi_descriptor` | PORTED |
| `mxf_write_generic_desc` | `write_generic_desc` | PORTED |
| `rescale_mastering_chroma` | `hdr::rescale_mastering_chroma` | PORTED |
| `rescale_mastering_luma` | `hdr::rescale_mastering_luma` | PORTED |
| `mxf_write_generic_picture_desc` | `write_generic_picture_desc` | PORTED |
| `mxf_update_klv_size` | `update_klv_size` | PORTED |
| `mxf_write_jpeg2000_subdesc` | `write_jpeg2000_subdesc` | PORTED |
| `mxf_write_generic_sound_common` | `write_generic_sound_common` | PORTED |
| `mxf_write_wav_common` | `write_wav_common` | PORTED |
| `mxf_write_tagged_value` | `write_tagged_value` | PORTED |
| `mxf_write_user_comments` | `write_user_comments` | PORTED |
| `mxf_write_package` | `write_package` | PORTED |
| `mxf_write_essence_container_data` | `write_essence_container_data` | PORTED |
| `mxf_write_header_metadata_sets` | `write_header_metadata_sets` | PORTED |
| `klv_fill_size` | `klv_fill_size` | PORTED |
| `mxf_check_frame_offset` | `mxf_check_frame_offset` | PORTED |
| `mxf_write_index_table_segment` | `write_index_table_segment` | PORTED |
| `mxf_write_klv_fill` | `write_klv_fill` | PORTED |
| `mxf_write_partition` | `write_partition` | PORTED (metadata write error ignored like C) |
| `mxf_parse_prores_frame` | `parse_prores_frame` | PORTED |
| `mxf_parse_dnxhd_frame` | `parse_dnxhd_frame` | PORTED (full 32-bit CID, 43-byte packet) |
| `mxf_parse_dv_frame` | `parse_dv_frame` | PORTED |
| `mxf_parse_h264_frame` | `parse_h264_frame` | PORTED (start-code state, RBSP unescape, SPS aspect ratio) |
| `get_ffv1_unsigned_symbol` | `get_ffv1_unsigned_symbol` | PORTED |
| `mxf_parse_ffv1_frame` | `parse_ffv1_frame` | PORTED (upstream field-dominance quirk kept) |
| `mxf_parse_jpeg2000_frame` | `parse_jpeg2000_frame` | PORTED |
| `mxf_get_mpeg2_codec_ul` | `mxf_get_mpeg2_codec_ul` | PORTED |
| `mxf_parse_mpeg2_frame` | `parse_mpeg2_frame` | PORTED |
| `mxf_parse_timestamp` | `mxf_parse_timestamp` | PORTED (truncating division) |
| `mxf_gen_umid` | `gen_umid` | PORTED (documented RNG substitute) |
| `mxf_init_timecode` | `init_timecode` | PORTED |
| `mxf_init` | `init` | PORTED (aspect ratio default 0/0) |
| `mxf_write_system_item` | `write_system_item` | PORTED |
| `mxf_write_d10_audio_packet` | `write_d10_audio_packet` | PORTED (block_align zero guarded; C divides by zero) |
| `mxf_write_opatom_body_partition` | `write_opatom_body_partition` | PORTED |
| `mxf_write_opatom_packet` | `write_opatom_packet` | PORTED |
| `mxf_compute_edit_unit_byte_count` | `compute_edit_unit_byte_count` | PORTED |
| `mxf_write_packet` | `write_packet_inner` | PORTED |
| `mxf_write_random_index_pack` | `write_random_index_pack` | PORTED |
| `mxf_write_footer` | `write_footer` | PORTED (seek-backs replayed by `patch_header`) |
| `mxf_deinit` | - | N/A (Rust ownership) |
| `mxf_interleave_get_packet` | `Interleaver::get` | PORTED (dangling tail fixed) |
| `mxf_compare_timestamps` | `Interleaver::compare` | PORTED |
| `mxf_interleave` | `write_packet_impl` + `Interleaver::add` | PORTED |
| `mxf_check_bitstream` | - | N/A (adds the `h264_mp4toannexb` bitstream filter; BSF stage not modelled) |
| `mxf_options` / `d10_options` / `opatom_options` | `MxfMuxerOptions` | PORTED |
| `ff_mxf_muxer` / `ff_mxf_d10_muxer` / `ff_mxf_opatom_muxer` | `MxfMuxer::new` / `new_d10` / `new_opatom` + `OutputFormat` | PORTED |

## Shared helpers

| C item | Rust location | Status |
|---|---|---|
| `avio_get_str` | `utils::avio_get_str` | PORTED |
| `avio_get_str16` (`GET_UTF16`/`PUT_UTF8`) | `utils::avio_get_str16` | PORTED |
| `avio_read` / `avio_skip` / `av_shrink_packet` / `av_get_packet` | `utils::*` | PORTED (partial-on-error, SEEK_CUR for negative skip, size 0 truncation, negative size EINVAL) |
| `ff_dict_set_timestamp` | `utils::format_timestamp` | PORTED (ISO-8601 UTC with microseconds and `Z`) |
| `av_uuid_unparse` / `ff_data_to_hex` / `av_timegm` | `utils::*` | PORTED |
| `av_get_exact_bits_per_sample` / `av_get_bits_per_sample` | `utils::*` | PORTED for the codecs reachable from MXF (subset of the upstream table) |
| `av_get_media_type_string` | `utils::av_get_media_type_string` | PORTED (unknown returns `""` because the signature is `&str`, not `Option`) |
| `av_timecode_adjust_ntsc_framenum2` / `av_timecode_init` / `av_timecode_make_string` | `timecode.rs` | PORTED |
| `av_timecode_init_from_string` / `av_timecode_init_from_components` / `av_timecode_get_smpte[_from_framenum]` | `mxfenc.rs` private helpers | PORTED |
| `ff_nal_find_startcode` / `avpriv_find_start_code` | `mxfenc.rs` helpers | PORTED |
| `ff_avc_decode_sps` | `parse_h264_sps` | PORTED (fields used by mxfenc) |
| `ff_generate_avci_extradata` | `ff_generate_avci_extradata` | PORTED |
| `ff_convert_lang_to` / avlanguage tables | `avlanguage.rs` | PORTED |

## Documented limits (not representable in this workspace)

- `need_parsing` / parser stages (`AVSTREAM_PARSE_HEADERS`, `_FULL`,
  `_TIMESTAMPS`): `AVStream` has no field and the parser pipeline is not
  part of the demuxer API. Packets are the raw demuxer output.
- `AVFormatContext.key` / `keylen`: the AES key for encrypted triplets is
  supplied with `MxfDemuxer::set_decryption_key`.
- `AVStream.display_aspect_ratio`, `AVCodecParameters.coded_side_data`
  (mastering display, content light, audio service type) and the full
  `AVChannelLayout`: the reduced local codec parameters cannot carry them,
  so the demuxer exposes them as typed per-stream values
  (`stream_display_aspect_ratio`, `stream_mastering_display`,
  `stream_content_light`, `stream_audio_service_type`,
  `stream_channel_layout`).
- `AVFormatContext.error_recognition`: a field on `MxfDemuxer`.
- `AVStream.cur_dts` / `avpriv_update_cur_dts`: no local field.
- `AVIO_SEEKABLE_NORMAL` checks: every `AvioRead` in this workspace is
  seekable.
- Bitstream filters (`pcm_rechunk`, `eia608_to_smpte436m`,
  `h264_mp4toannexb`): callers hand the muxer already-filtered packets.
- `AVPacket` padding/corrupt flag and C-string metadata: the local
  `AVPacket` has no padding tail and metadata is UTF-8 `String`, so raw
  non-UTF-8 metadata bytes are decoded lossily.

## Oracle evidence

- Embedded oracle suites (ffprobe 9.1 expectations on real ffmpeg-9.1 MXF
  files): `oracle_mxf.rs` (11 fixtures + Identification metadata),
  `oracle_mxf_crypto.rs` (4), `oracle_mxf_extra.rs` (5),
  `oracle_mxf_mux.rs` (17, including byte-identical remux references).
- Fresh differential run: four files muxed by the system ffmpeg 9.1
  (`mxf` MPEG-2+PCM A/V, DV, JPEG 2000, FFV1) were demuxed by this crate and
  compared packet-by-packet against `ffprobe -fflags +nofillin+noparse
  -show_entries packet=stream_index,pts,dts,size,pos,flags,data_hash
  -show_data_hash md5`: all 125 packets over the 4 files match exactly
  (stream index, PTS, DTS, size, position, flags and payload MD5).

## Behaviour fixed by this audit

- `COLOR_TRC_ULS` SMPTE-DC28 entry id (10 -> 17).
- Data essence container wrapping indicator position (0 -> 11) for the
  SMPTE 436M VBI/VANC rows.
- `ff_mxf_get_content_package_rate` now uses `av_cmp_q`.
- `avio_get_str16` now combines surrogate pairs and rejects invalid ones.
- `format_timestamp` now emits 9.1's `%Y-%m-%dT%H:%M:%S.%06dZ`.
- `avio_skip` is `avio_seek(SEEK_CUR)` for negative offsets;
  `av_shrink_packet` truncates to 0; `avio_read` returns partial counts;
  `av_get_packet` rejects negative sizes.
- `mxf_read_partition_pack` retains fields progressively on error.
- `mxf_get_sorted_table_segments` reproduces the C `int` truncation.
- `mxf_edit_unit_absolute_offset` writes the rescaled EditUnit back and
  uses unsigned comparisons; `mxf_compute_index_tables` uses the unsigned
  overflow checks.
- `mxf_parse_structural_metadata`: fatal unresolvable source track ref,
  direct TimecodeComponent resolution, field-dominance default keeps the
  existing value, and the physical source package error is ignored.
- `parse_mca_labels` builds the full `AVChannelLayout` custom map, retypes
  canonical and reports the audio service type.
- `set_language` converts through the ISO 639-2/B table.
- `mxf_read_identification_metadata` unparses the read UIDs and uses the
  ISO-8601 timestamp.
- `mxf_read_index_entry_array` uses the C `int` length;
  `mxf_read_generic_descriptor` uses `int` entry counts; the pixel layout
  is only written on a match.
- `mxf_read_primer_pack` ignores the read error; `mxf_read_strong_ref_array`
  reads once and propagates the raw error.
- `mxf_read_packet` resets `current_klv_data` on error and truncates the
  KLV length to `int` for `av_get_packet`.
- `mxf_decrypt_triplet` sets `pkt->pos`.
- Muxer: H.264 start-code/NAL state, SPS RBSP unescape and aspect ratio;
  DNxHD full CID and 43-byte packet; FFV1 field dominance; truncating
  `mxf_parse_timestamp`; 0/0 aspect-ratio default; int-range checks in
  `av_timecode_init_from_components`; unsigned SMPTE frame math;
  `mxf_write_partition` ignores metadata write errors.
