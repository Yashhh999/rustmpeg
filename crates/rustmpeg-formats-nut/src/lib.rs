//! libavformat/nutdec.c + nutenc.c - NUT demuxer & muxer.
//!
//! Literal ports of the NUT container code from FFmpeg release/9.1:
//! - [`nut`]: shared definitions from `nut.h` / `nut.c` (start codes,
//!   frame-code flags, contexts, codec tag tables, metadata conversion).
//! - [`nutdec`]: `nutdec.c` - main header, stream headers, info packets,
//!   sync points, frame headers/checksums, packet reconstruction, index
//!   decoding and seeking.
//! - [`nutenc`]: `nutenc.c` - header writing (main/stream headers with
//!   fourcc tags), frame writing, sync points and index writing.
//! - [`codec_utils`]: `av_get_audio_frame_duration2` and
//!   `ff_parse_specific_params` (audio frame size math used by the muxer).
//!
//! The C code talks to `AVIOContext`; here the demuxer uses `AvioRead` and
//! the muxer `AvioWrite` through thin wrappers that reproduce AVIO's
//! checksum and EOF bookkeeping.
//!
//! # Audit against FFmpeg release/9.1
//!
//! Every function of `libavformat/nut.c`, `nutdec.c` and `nutenc.c` was
//! compared line by line with the release/9.1 sources (the audit was done
//! against the 9.1 release tarball). Status:
//!
//! - **Ported** - a one-to-one Rust counterpart exists.
//! - **Adapted** - the behaviour is ported but the surrounding data model
//!   differs (no `AVIOContext`, no `FFStream`, `AVDictionary` is a
//!   `Vec<(String, String)>`, ...).
//! - **N/A** - upstream only does something the Rust model does not need
//!   (allocation cleanup, registration of CLI options, ...).
//!
//! ## nut.h / nut.c
//!
//! | upstream | this crate | status |
//! |---|---|---|
//! | start codes, `ID_STRING`, `MAX_DISTANCE`, `NUT_*_VERSION`, `NUT_BROADCAST`/`NUT_PIPE` | [`nut`] constants | Ported |
//! | `Flag` | [`nut::flag`] | Ported |
//! | `Syncpoint` | [`nut::Syncpoint`] (+ `wallclock`) | Ported, extended |
//! | `FrameCode` | [`nut::FrameCode`] | Ported |
//! | `StreamContext` | [`nut::StreamContext`] (+ time base, keyframe/index vectors) | Adapted: upstream keeps those in `FFStream` |
//! | `ChapterContext` | [`nutdec::NutChapter`] | Adapted: the time base lives on the chapter |
//! | `NUTContext` | [`nut::NutContext`] | Adapted: `AVTreeNode *syncpoints` is a sorted `Vec` |
//! | `ff_nut_subtitle_tags`, `ff_nut_data_tags`, `ff_nut_video_tags`, `ff_nut_audio_extra_tags`, `ff_nut_audio_tags` | [`nut::NUT_SUBTITLE_TAGS`], [`nut::NUT_DATA_TAGS`], [`nut::NUT_VIDEO_TAGS`], [`nut::NUT_AUDIO_EXTRA_TAGS`], [`nut::NUT_AUDIO_TAGS`] | Ported |
//! | `ff_nut_codec_tags` | [`nut::nut_video_get_id`] / [`nut::nut_audio_get_id`] / [`nut::nut_codec_get_tag`] over those tables plus the complete [`nut::BMP_TAGS`] (`ff_codec_bmp_tags`) and [`nut::WAV_TAGS`] (`ff_codec_wav_tags`) | Ported |
//! | `ff_nut_reset_ts` | [`nut::NutContext::reset_ts`] | Ported |
//! | `ff_lsb2full` | [`nut::NutContext::lsb2full`] | Ported |
//! | `ff_nut_sp_pos_cmp` / `ff_nut_sp_pts_cmp` | [`nut::NutContext::sp_pos_cmp`] / [`nut::NutContext::sp_pts_cmp`] | Ported |
//! | `ff_nut_add_sp` | [`nut::NutContext::add_sp`] | Ported |
//! | `enu_free` + `ff_nut_free_sp` | [`nut::NutContext::free_sp`] | Adapted (drop semantics) |
//! | `ff_nut_dispositions` | [`nut::NUT_DISPOSITIONS`] | Ported |
//! | `ff_nut_metadata_conv` | [`nut::NUT_METADATA_CONV`] + [`nut::metadata_conv`] | Ported |
//!
//! ## nutdec.c
//!
//! | upstream | this crate | status |
//! |---|---|---|
//! | `nut_read_timestamp` (forward declaration) | [`nutdec::NutDemuxer`] `read_timestamp` | Ported |
//! | `get_str` | `get_str` | Ported (metadata becomes lossy UTF-8 `String`) |
//! | `get_s` | `NutReader::s` | Ported |
//! | `get_fourcc` | `get_fourcc` | Ported |
//! | `get_packetheader` | `get_packetheader` | Ported |
//! | `find_any_startcode` / `find_startcode` | same names | Ported |
//! | `nut_probe` | [`nutdec::NutDemuxer::probe_bytes`] | Ported |
//! | `GET_V` macro | inline checked reads | Ported |
//! | `skip_reserved` | same name | Ported |
//! | `decode_main_header` | `NutDemuxer::decode_main_header` | Ported |
//! | `decode_stream_header` | `NutDemuxer::decode_stream_header` | Ported |
//! | `set_disposition_bits` | `NutDemuxer::set_disposition_bits` | Ported |
//! | `decode_info_header` | `NutDemuxer::decode_info_header` | Ported (chapters kept in [`nutdec::NutChapter`]; stream `event_flags` set, global has no field) |
//! | `decode_syncpoint` | `NutDemuxer::decode_syncpoint` | Ported |
//! | `find_duration` | `NutDemuxer::find_duration` | Ported |
//! | `find_and_decode_index` | `NutDemuxer::find_and_decode_index` | Ported |
//! | `nut_read_close` | - | N/A (owned buffers) |
//! | `nut_read_header` | `NutDemuxer::read_header_impl` | Ported |
//! | `read_sm_data` | `read_sm_data` | Ported |
//! | `decode_frame_header` | `NutDemuxer::decode_frame_header` | Ported |
//! | `decode_frame` | `NutDemuxer::decode_frame` | Adapted: `dts` is derived locally, `last_IP_pts` is not modelled |
//! | `nut_read_packet` | `NutDemuxer::read_packet_impl` | Ported |
//! | `nut_read_timestamp` | `NutDemuxer::read_timestamp` | Ported |
//! | `read_seek` | `NutDemuxer::read_seek_impl` + `NutDemuxer::read_seek_stream` / `NutDemuxer::read_seek_flags` | Ported: `stream_index` selects the stream's time base and index entries; the trait method defaults to stream 0 and passes flags 0 / `AVSEEK_FLAG_BYTE` |
//! | `ff_nut_demuxer` | [`NutDemuxer`] + `InputFormat` impl | Adapted: `AVFMT_SEEK_TO_PTS` is not represented |
//!
//! ## nutenc.c
//!
//! | upstream | this crate | status |
//! |---|---|---|
//! | `choose_timebase` | `NutMuxer::choose_timebase` | Ported |
//! | `find_expected_header` | `NutMuxer::find_expected_header` | Ported |
//! | `find_header_idx` | `NutMuxer::find_header_idx` | Ported |
//! | `build_elision_headers` | `NutMuxer::build_elision_headers` | Ported |
//! | `build_frame_code` | `NutMuxer::build_frame_code` | Ported |
//! | `get_v_length` / `put_v` / `put_tt` / `put_str` / `put_s` | [`nut::get_v_length`], [`nut::put_v`], [`nut::put_tt`], [`nut::put_str`], [`nut::put_s`] (and `NutWriter::v`/`s`) | Ported |
//! | `put_packet` | `put_packet` | Ported |
//! | `write_mainheader` | `NutMuxer::write_mainheader` | Ported |
//! | `write_streamheader` | `NutMuxer::write_streamheader` | Ported |
//! | `add_info` | `NutMuxer::add_info` | Ported |
//! | `write_globalinfo` | `NutMuxer::write_globalinfo` | Ported |
//! | `write_streaminfo` | `NutMuxer::write_streaminfo` | Ported |
//! | `write_chapter` | `NutMuxer::write_chapter` | Ported |
//! | `write_index` | `NutMuxer::write_index` | Ported |
//! | `write_headers` | `NutMuxer::write_headers` | Ported |
//! | `nut_write_header` | `NutMuxer::write_header_impl` | Adapted: `s->avoid_negative_ts` does not exist here |
//! | `get_needed_flags` | `NutMuxer::get_needed_flags` | Ported |
//! | `find_best_header_idx` | `NutMuxer::find_best_header_idx` | Ported |
//! | `write_sm_data` | `NutMuxer::write_sm_data` | Ported |
//! | `nut_write_packet` | `NutMuxer::write_packet_impl` | Ported |
//! | `nut_write_trailer` | `NutMuxer::write_trailer` | Ported |
//! | `nut_write_deinit` | - | N/A (drop semantics) |
//! | `options` (`syncpoints`, `write_index`) | [`nutenc::NutMuxerOptions`] | Adapted: AVOption string parsing is CLI-side |
//! | `ff_nut_muxer` | [`NutMuxer`] + `OutputFormat` impl | Adapted: default codecs / `AVFMT_GLOBALHEADER` are CLI-side |
//!
//! ## Local extensions
//!
//! - [`nut::Syncpoint::wallclock`] keeps the `NUT_BROADCAST` wallclock value
//!   the C demuxer only logs, and
//!   [`nutenc::NutMuxerOptions::broadcast_wallclock`] replays it so a
//!   broadcast stream re-muxes byte-identically (the wall clock is not
//!   reproducible otherwise).
//!
//! ## Known limits (behaviour the workspace data model cannot express)
//!
//! - `AVStream` has no `pts_wrap_behavior` / `pts_wrap_reference`, so
//!   `ff_wrap_timestamp` is the default `AV_PTS_WRAP_IGNORE` (identity);
//!   `ff_add_index_entry`'s relative-timestamp shift is ported.
//! - `FFStream.last_IP_pts` (maintained by `compute_pkt_fields`) is not
//!   modelled, so the `AVDISCARD_BIDIR` branch of `decode_frame` can never
//!   trigger. `AVStream.discard` itself is honoured.
//! - `InputFormat::read_seek` has no `stream_index` or flags argument; it
//!   seeks stream 0 with flags 0 or `AVSEEK_FLAG_BYTE`.
//!   [`nutdec::NutDemuxer::read_seek_stream`] exposes upstream's full
//!   `(stream_index, ts, flags)` signature and
//!   [`nutdec::NutDemuxer::read_seek_flags`] is the stream-0 shorthand. A
//!   failed final `find_startcode` is reported as an error instead of being
//!   ignored like upstream's unchecked `avio_seek`.
//! - The syncpoint search by PTS walks the position-sorted vector; upstream
//!   searches an AVL tree ordered by position with a PTS comparator, whose
//!   result can depend on the tree shape for non-monotonic timestamps.
//! - Metadata is `String`; upstream keeps arbitrary bytes, so invalid UTF-8
//!   is replaced lossily.
//! - `max_streams` is the upstream default (1000); the workspace context has
//!   no option field for it.
//! - `avoid_negative_ts` has no field in the workspace context, so the muxer
//!   cannot apply upstream's `if (avoid_negative_ts < 0) avoid_negative_ts = 1`.
//! - `AVFormatContext.event_flags` has no field, so global metadata updates
//!   cannot be signalled (per-stream `event_flags` are set).
//! - `AVFMT_DURATION_FROM_PTS` (`duration_estimation_method`) has no field.
//! - `av_assert0` checks become returned errors or `debug_assert!`.
//! - Integer arithmetic that is undefined in C (signed overflow, division by
//!   zero, out-of-bounds index reads) is guarded or done with wrapping
//!   operations; those paths differ only where the C build would be UB.

#![forbid(unsafe_code)]
// The port mirrors C integer conversions with explicit `as` casts; the
// pedantic cast lints flag exactly those intentional narrowings.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod codec_utils;
pub mod nut;
pub mod nutdec;
pub mod nutenc;

pub use nutdec::NutDemuxer;
pub use nutenc::{NutMuxer, NutMuxerOptions};
