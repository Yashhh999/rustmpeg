//! `rustmpeg-formats-mp4` – ISOBMFF demuxer (mov.c core paths):
//! ftyp sniffing and brand metadata, moov/mvhd/trak/mdia/mdhd/hdlr/minf/stbl
//! sample-table parsing (stsd/stts/stsc/stsz/stz2/stco/co64/stss), mdat
//! packet extraction with correct DTS/PTS (composition offsets), AAC
//! AudioSpecificConfig extradata from mp4a/esds, `udta`/`meta`/`ilst`/
//! `keys` metadata (global and per-track), `covr` cover art as
//! attached-picture streams, `loci` location, `HMMT`/`chpl` chapters, the
//! `----` freeform atom (iTunSMPB priming), `mvhd`/`mdhd` creation time.
//! Edit lists (`edts`/`elst`) are applied like `mov_fix_index()`: the sample
//! index is rebuilt over the edit ranges, packet timestamps are shifted to
//! the edited timeline, `initial_padding` comes from the accumulated skip,
//! and `AV_PKT_DATA_SKIP_SAMPLES` carries the skip/discard values.
//! `MovDemuxOptions::ignore_editlist` restores the raw media-time view.
//! Uncompressed PCM tracks (single stts entry with duration 1) use
//! `mov_build_index()`'s chunk-slicing branch, so their edit lists apply too.
//! For video, `mov_estimate_video_delay()` fills
//! `AVCodecParameters.video_delay` and `mov_update_sample_durations()`
//! recomputes sample durations in presentation order for VFR streams.
//! Partial sync samples (`stps`), `sbgp` `rap ` and `sync` groups, `sgpd`
//! `sync` entries and `sdtp` dependency bytes (disposable packets) are parsed
//! as well. Multiple `stsd` sample descriptions are supported: every entry's
//! extradata is retained, the primary extradata comes from the entry
//! referenced by the first `stsc` entry (`pseudo_stream_id` /
//! `last_stsd_index`), switching sample descriptions emits
//! `AV_PKT_DATA_NEW_EXTRADATA` on the packet, a second `stsd` in the same
//! track is rejected with `AVERROR_INVALIDDATA`, and
//! `MovDemuxOptions::video_codec_id` selects the
//! `AVFormatContext.video_codec_id` branch of `mov_skip_multiple_stsd()`.
//! Packets are read through the rebuilt index only when an edit list is
//! present; tracks without `elst` keep the legacy sample cursor.
//! HEVC open-GOP key points (`build_open_gop_key_points()`) and seeking
//! (`mov_seek_stream()`, `mov_read_seek()`, `mov_get_skip_samples()`,
//! `can_seek_to_key_sample()`) are implemented through
//! `MovDemuxer::read_seek_stream()` / `read_seek_file()` and the
//! `InputFormat::read_seek()` trait method.

#![forbid(unsafe_code)]

pub mod av1_cbs;
pub mod demux;
pub mod dovi_isom;
pub mod iamf;
pub mod iamf_mp4;
pub mod iamf_parse;
pub mod iamf_reader;
pub mod iamf_writer;
pub mod iamfdec;
pub mod iamfenc;
pub mod isom;
pub mod isom_tags;
pub mod mov_chan;
pub mod mov_esds;
pub mod mov_udta;
pub mod movenc_ttml;
pub mod movenccenc;
pub mod movenchint;
pub mod mux;

pub use demux::{MovDemuxOptions, MovDemuxer};
pub use mux::{finish_buffer, mov_flags, MovMode, MovMuxOptions, MovMuxer};
