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
