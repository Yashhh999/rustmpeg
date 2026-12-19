//! Apple CAF (Core Audio Format) demuxer & muxer — ports of
//! `libavformat/caf.c`, `cafdec.c`, and `cafenc.c`.
//!
//! # Upstream audit (FFmpeg release/9.1)
//!
//! Line-by-line audit of `libavformat/caf.c`, `cafdec.c`, `cafenc.c` and the
//! `mov_chan.c` / `isom.c` / `riffdec.c` helpers they use (upstream sources
//! are byte-identical to release/9.1). "Ported" means the upstream control
//! flow, constants and error values are reproduced; the notes list every
//! deliberate deviation.
//!
//! ## `libavformat/caf.c`
//!
//! | upstream | port | status |
//! |---|---|---|
//! | `ff_codec_caf_tags` | [`caf::CAF_CODEC_TAGS`] | ported (same order/values) |
//! | `ff_caf_codec_tags_list` | used directly via [`caf::caf_codec_get_id`] / [`caf::caf_codec_get_tag`] | n/a (no `AVInputFormat` registry) |
//!
//! ## `libavformat/cafdec.c`
//!
//! | upstream | port | status |
//! |---|---|---|
//! | `probe` | [`CafDemuxer::probe_bytes`] / `InputFormat::probe` | ported (adds a 20-byte length guard) |
//! | `read_desc_chunk` | `CafDemuxer::read_desc_chunk` | ported |
//! | `read_kuki_chunk` | `CafDemuxer::read_kuki_chunk` | ported (AAC esds via [`esds`]) |
//! | `read_pakt_chunk` | `CafDemuxer::read_pakt_chunk` | ported (index merge via `index_add_entry`) |
//! | `read_info_chunk` | `CafDemuxer::read_info_chunk` | ported |
//! | `read_header` | `CafDemuxer::read_header` | ported |
//! | `read_packet` | `CafDemuxer::read_packet` | ported |
//! | `read_seek` | `CafDemuxer::read_seek` | ported (`flags` not modelled, see below) |
//! | `ff_caf_demuxer` | `InputFormat` impl | n/a (registry lives in the CLI) |
//! | `flac_parse_block_header` | `parse_flac_block_header` | ported |
//! | `ff_mov_read_esds` | [`esds::ff_mov_read_esds`] | ported |
//! | `ff_mov_read_chan` | `CafDemuxer::read_chan` | ported |
//!
//! ## `libavformat/cafenc.c`
//!
//! | upstream | port | status |
//! |---|---|---|
//! | `codec_flags` | [`CafMuxer::codec_flags`] | ported (exact match arms) |
//! | `samples_per_packet` | [`CafMuxer::samples_per_packet`] | ported (guards divide-by-zero) |
//! | `caf_write_init` | folded into `CafMuxer::write_header` | ported |
//! | `caf_write_header` | `CafMuxer::write_header` | ported |
//! | `put_variable_length_num` | `CafMuxer::put_varlen` | ported |
//! | `caf_write_packet` | `CafMuxer::write_packet` | ported |
//! | `caf_write_trailer` | `CafMuxer::write_trailer` + [`CafMuxer::patch_data_size`] | ported |
//! | `caf_write_deinit` | `Vec` drop | n/a (ownership) |
//! | `ff_caf_muxer` | `OutputFormat` impl | n/a (registry lives in the CLI) |
//!
//! ## `mov_chan.c` / `isom.c` / `riffdec.c` helpers used by CAF
//!
//! | upstream | port | status |
//! |---|---|---|
//! | `mov_get_channel_id` | [`caf::mov_get_channel_id`] | ported |
//! | `mov_ch_layout_map` | [`caf::MOV_CH_LAYOUT_MAP`] | ported (complete table) |
//! | `find_layout_map` | [`caf::mov_find_layout`] | ported |
//! | `mov_get_channel_layout` | [`caf::mov_get_channel_layout`] | ported (omitted-channel map always 0) |
//! | `mov_channel_layout` (isom) | [`caf::MOV_CHANNEL_LAYOUT`] | ported (complete table) |
//! | `ff_mov_write_chan` (isom) | [`caf::chan_payload`] | ported |
//! | `ff_mov_get_lpcm_codec_id` | [`caf::mov_get_lpcm_codec_id`] | ported |
//! | `ff_get_pcm_codec_id` | [`caf::ff_get_pcm_codec_id`] | ported |
//! | `av_get_bits_per_sample` | [`caf::bits_per_sample`] (codec-core) | ported in codec-core |
//! | `ff_standardize_creation_time` / `ff_dict_set_timestamp` | `CafMuxer` helpers | ported (`strftime("%Y")` edge for years outside 0..9999) |
//! | other `mov_chan.c` functions (`ff_mov_get_channel_layout_tag`, `mov_get_channel_label`, `iso_ch_layout_map`, `ff_mov_read_chnl`, ...) | — | not used by CAF |
//!
//! ## Other libavformat/libavutil helpers
//!
//! | upstream | port | status |
//! |---|---|---|
//! | `av_clipd` | inline in `read_desc_chunk` | ported (NaN -> 0) |
//! | `avio_r8/rb24/rb32/rl32/rb64` | `read_u8`/`read_rb24`/`read_rb32`/`read_rl32`/`read_rb64` | ported (0 at EOF) |
//! | `avio_get_str` | `read_cstr` | ported |
//! | `ffio_read_size` | `read_exact` | ported |
//! | `ff_mp4_read_descr_len` | `mp4_descr_len` | ported |
//! | `av_get_packet` / `append_packet_chunked` | `read_packet` fill loop | ported (short read -> `AV_PKT_FLAG_CORRUPT`, 0 read -> `AVERROR_EOF`) |
//! | `av_add_index_entry` / `ff_add_index_entry` | `index_add_entry` | ported (equal timestamps merge) |
//! | `av_index_search_timestamp` / `ff_index_search_timestamp` | `read_seek` | ported for `AVSEEK_FLAG_BACKWARD` |
//! | `avpriv_set_pts_info` | `read_header` time_base | ported (invalid 1/0 ignored) |
//!
//! # Limits and traps
//!
//! * `AVCodecParameters.ch_layout` is a mask + channel count, so a `chan`
//!   layout that stays `AV_CHANNEL_ORDER_CUSTOM` (or `UNSPEC`) is kept in
//!   full in [`CafDemuxState::chan_layout`]; `codecpar.ch_layout` keeps only
//!   the mask/count view.
//! * `read_seek` receives no seek flags from the port's `InputFormat`
//!   trait; it implements `AVSEEK_FLAG_BACKWARD` (the usual CLI default).
//!   Upstream passes the caller's flags to `av_index_search_timestamp`.
//! * `strict_std_compliance` is not modelled: excess `chan` descriptions are
//!   always capped (upstream's `FF_COMPLIANCE_NORMAL`).
//! * `need_parsing = AVSTREAM_PARSE_HEADERS` (non-intra codecs) belongs to
//!   the parser pipeline, which this port does not have.
//! * `CafDemuxer::seekable` / `CafMuxer::seekable` carry the
//!   `AVIO_SEEKABLE_NORMAL` flag because `AvioRead`/`AvioWrite` do not.
//! * The packet index and decoded layout live in [`CafDemuxState`] rather
//!   than on `AVStream`/`FFStream`, so `read_pakt_chunk` starts from an empty
//!   index (upstream appends to the fresh stream's index; a second `pakt`
//!   chunk in one file would differ).
//! * `read_packet` keeps packet sizes in `i64`; upstream stores them in
//!   `int` (only a truncated >2 GiB packet table could observe the
//!   difference).
//! * `ChannelLayout` has no order field, so the muxer infers
//!   `AV_CHANNEL_ORDER_NATIVE` from `mask != 0` when deciding to emit `chan`
//!   (valid native layouts always have a non-zero mask, but a custom layout
//!   with a mask cannot be distinguished).
//! * `samples_per_packet` returns 0 instead of dividing by zero when
//!   channels/sample rate are 0 (upstream would crash).
//!
//! All `todo!()`-free, `unsafe`-free: the crate is `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod caf;
pub mod demux;
pub mod esds;
pub mod mux;

pub use demux::{CafDemuxState, CafDemuxer};
pub use mux::{CafMuxState, CafMuxer};
