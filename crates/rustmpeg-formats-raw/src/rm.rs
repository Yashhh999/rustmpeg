//! "Real" compatible muxer and demuxer common data - port of
//! `libavformat/rm.c` (FFmpeg release/9.1).
//!
//! In release/9.1 `rm.c` only carries the shared metadata keys and the codec
//! tag table; the `RMStream` / `RMDemuxContext` types and the shared packet
//! helpers (`ff_rm_read_mdpr_codecdata`, `ff_rm_parse_packet`,
//! `ff_rm_retrieve_cache`) live in `rmdec.c` (see [`crate::rmdec`]). The
//! muxer ([`crate::rmenc`]) reuses [`FF_RM_METADATA`].
//!
//! Container layout (shared by the demuxer and the muxer):
//!
//! ```text
//! .RMF header (18 bytes):  ".RMF", u32be size=18, u16be ver=0, u32be 0,
//!                          u32be num_headers = 4 + nb_streams
//! PROP chunk  (50 bytes):  max/avg bit rate, max/avg packet size,
//!                          nb packets, duration (ms), preroll, index offset,
//!                          data offset, nb streams, flags
//! CONT chunk:              u16be version + title/author/copyright/comment
//!                          (u16be length + bytes each)
//! MDPR chunk:              per-stream codec parameters + codec extradata
//! DATA chunk:              u32be size, u16be ver, u32be nb packets,
//!                          u32be next data header, then the packets
//! ```
//!
//! Packets are `u16be version(0), u16be length+12, u16be stream number,
//! u32be timestamp, u8 reserved, u8 flags` followed by the payload. Audio
//! payloads may be de-interleaved (`Int0`/`Int4`/`genr`/`sipr`/`vbrf`/
//! `vbrs`) and video payloads are sliced (`rm_assemble_video_frame`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_util::error::mktag;

/// `ff_rm_metadata[4]` (rm.c): the four CONT metadata keys, in order.
pub const FF_RM_METADATA: [&str; 4] = ["title", "author", "copyright", "comment"];

/// `ff_rm_codec_tags` (rm.c): `AV_CODEC_ID_*` -> `MKTAG` fourcc. The C table
/// is terminated by `{ AV_CODEC_ID_NONE }`; the terminator is not stored here
/// (iterate until [`AV_CODEC_ID_NONE`] would be read, i.e. all 16 entries).
pub const FF_RM_CODEC_TAGS: [(i32, u32); 16] = [
    (AV_CODEC_ID_RV10, mktag(b'R', b'V', b'1', b'0') as u32),
    (AV_CODEC_ID_RV20, mktag(b'R', b'V', b'2', b'0') as u32),
    (AV_CODEC_ID_RV20, mktag(b'R', b'V', b'T', b'R') as u32),
    (AV_CODEC_ID_RV30, mktag(b'R', b'V', b'3', b'0') as u32),
    (AV_CODEC_ID_RV40, mktag(b'R', b'V', b'4', b'0') as u32),
    (AV_CODEC_ID_RV60, mktag(b'R', b'V', b'6', b'0') as u32),
    (AV_CODEC_ID_AC3, mktag(b'd', b'n', b'e', b't') as u32),
    (AV_CODEC_ID_RA_144, mktag(b'l', b'p', b'c', b'J') as u32),
    (AV_CODEC_ID_RA_288, mktag(b'2', b'8', b'_', b'8') as u32),
    (AV_CODEC_ID_COOK, mktag(b'c', b'o', b'o', b'k') as u32),
    (AV_CODEC_ID_ATRAC3, mktag(b'a', b't', b'r', b'c') as u32),
    (AV_CODEC_ID_SIPR, mktag(b's', b'i', b'p', b'r') as u32),
    (AV_CODEC_ID_AAC, mktag(b'r', b'a', b'a', b'c') as u32),
    (AV_CODEC_ID_AAC, mktag(b'r', b'a', b'c', b'p') as u32),
    (AV_CODEC_ID_RALF, mktag(b'L', b'S', b'D', b':') as u32),
    (AV_CODEC_ID_CLEARVIDEO, mktag(b'C', b'L', b'V', b'1') as u32),
];

/// `ff_toupper4` (riff.c): ASCII uppercase of the four tag bytes.
fn toupper4(tag: u32) -> u32 {
    let up = |b: u32| {
        if (b'a' as u32..=b'z' as u32).contains(&b) {
            b - 32
        } else {
            b
        }
    };
    up(tag & 0xff)
        | (up((tag >> 8) & 0xff) << 8)
        | (up((tag >> 16) & 0xff) << 16)
        | (up(tag >> 24) << 24)
}

/// `ff_codec_get_id` over [`FF_RM_CODEC_TAGS`]: exact match, then the
/// case-insensitive pass (riff.c).
#[must_use]
pub fn codec_get_id(tag: u32) -> i32 {
    for &(id, t) in FF_RM_CODEC_TAGS.iter() {
        if tag == t {
            return id;
        }
    }
    for &(id, t) in FF_RM_CODEC_TAGS.iter() {
        if toupper4(tag) == toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_keys_match_c() {
        assert_eq!(FF_RM_METADATA, ["title", "author", "copyright", "comment"]);
    }

    #[test]
    fn codec_tags_round_trip() {
        // Every table entry maps back to its codec id.
        for &(id, tag) in FF_RM_CODEC_TAGS.iter() {
            assert_eq!(codec_get_id(tag), id, "tag {tag:#x}");
        }
        // First match wins: RV20 has both "RV20" and "RVTR".
        assert_eq!(codec_get_id(mktag(b'R', b'V', b'2', b'0') as u32), AV_CODEC_ID_RV20);
        assert_eq!(codec_get_id(mktag(b'R', b'V', b'T', b'R') as u32), AV_CODEC_ID_RV20);
        // AAC has two tags.
        assert_eq!(codec_get_id(mktag(b'r', b'a', b'a', b'c') as u32), AV_CODEC_ID_AAC);
        assert_eq!(codec_get_id(mktag(b'r', b'a', b'c', b'p') as u32), AV_CODEC_ID_AAC);
        // Unknown tag.
        assert_eq!(codec_get_id(0xDEAD_BEEF), AV_CODEC_ID_NONE);
        // Case-insensitive pass ("cook" -> "COOK").
        assert_eq!(codec_get_id(mktag(b'C', b'O', b'O', b'K') as u32), AV_CODEC_ID_COOK);
    }
}
