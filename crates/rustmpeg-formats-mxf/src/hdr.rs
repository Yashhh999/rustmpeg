//! HDR static metadata carried by MXF descriptors.
//!
//! `mxfdec.c` parses the SMPTE/Apple universal labels below into
//! [`AVMasteringDisplayMetadata`] / [`AVContentLightMetadata`] and attaches
//! them to the stream as `AV_PKT_DATA_MASTERING_DISPLAY_METADATA` /
//! `AV_PKT_DATA_CONTENT_LIGHT_LEVEL` `coded_side_data`; `mxfenc.c` writes the
//! mastering-display labels back from `coded_side_data`.
//!
//! The local `rustmpeg_codec_core::codec_par::AVCodecParameters` has no
//! `coded_side_data` field, so this crate carries the same payloads as typed
//! per-stream values: [`crate::mxfdec::MxfDemuxer::stream_mastering_display`] /
//! [`crate::mxfdec::MxfDemuxer::stream_content_light`] on demux and
//! [`crate::mxfenc::MxfMuxer::set_mastering_display`] on mux. They are the
//! documented local stand-in, not a different interpretation of the data.

use rustmpeg_util::AVRational;

pub use rustmpeg_util::{AVContentLightMetadata, AVMasteringDisplayMetadata};

/// `FF_MXF_MasteringDisplay_PREFIX` (libavformat/mxf.h).
pub const FF_MXF_MASTERING_DISPLAY_PREFIX: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x04, 0x20, 0x04, 0x01, 0x01,
];

/// `FF_MXF_MasteringDisplayPrimaries`, `...WhitePointChromaticity`,
/// `...MaximumLuminance`, `...MinimumLuminance` (in that order).
pub const FF_MXF_MASTERING_DISPLAY_ULS: [[u8; 16]; 4] = [
    [
        0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x04, 0x20, 0x04, 0x01, 0x01, 0x01, 0x00,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x04, 0x20, 0x04, 0x01, 0x01, 0x02, 0x00,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x04, 0x20, 0x04, 0x01, 0x01, 0x03, 0x00,
        0x00,
    ],
    [
        0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x04, 0x20, 0x04, 0x01, 0x01, 0x04, 0x00,
        0x00,
    ],
];

/// `mxf_apple_coll_prefix` (15 bytes, partial key).
pub const FF_MXF_APPLE_COLL_PREFIX: [u8; 15] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x0e, 0x20, 0x04, 0x01, 0x05, 0x03, 0x01,
];

/// `mxf_apple_coll_max_cll` (`MaxCLL`).
pub const FF_MXF_APPLE_COLL_MAX_CLL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x0e, 0x20, 0x04, 0x01, 0x05, 0x03, 0x01, 0x01,
];

/// `mxf_apple_coll_max_fall` (`MaxFALL`).
pub const FF_MXF_APPLE_COLL_MAX_FALL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x0e, 0x0e, 0x20, 0x04, 0x01, 0x05, 0x03, 0x01, 0x02,
];

/// `FF_MXF_MASTERING_CHROMA_DEN`.
pub const FF_MXF_MASTERING_CHROMA_DEN: i64 = 50000;
/// `FF_MXF_MASTERING_LUMA_DEN`.
pub const FF_MXF_MASTERING_LUMA_DEN: i64 = 10000;

/// `rescale_mastering_chroma`: back to the 50000 denominator, clipped to u16.
#[must_use]
pub fn rescale_mastering_chroma(q: AVRational) -> u16 {
    let v = rustmpeg_util::av_rescale(
        i64::from(q.num),
        FF_MXF_MASTERING_CHROMA_DEN,
        i64::from(q.den),
    );
    // av_clip_uint16
    v.clamp(0, i64::from(u16::MAX)) as u16
}

/// `rescale_mastering_luma`: back to the 10000 denominator (wraps like the C
/// `uint32_t` cast).
#[must_use]
pub fn rescale_mastering_luma(q: AVRational) -> u32 {
    rustmpeg_util::av_rescale(i64::from(q.num), FF_MXF_MASTERING_LUMA_DEN, i64::from(q.den)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mastering_uls_share_the_prefix() {
        for ul in FF_MXF_MASTERING_DISPLAY_ULS {
            assert_eq!(ul[..13], FF_MXF_MASTERING_DISPLAY_PREFIX);
        }
        assert_eq!(FF_MXF_APPLE_COLL_MAX_CLL[..15], FF_MXF_APPLE_COLL_PREFIX);
        assert_eq!(FF_MXF_APPLE_COLL_MAX_FALL[..15], FF_MXF_APPLE_COLL_PREFIX);
    }

    #[test]
    fn rescale_roundtrips() {
        let q = AVRational::new(34000, 50000);
        assert_eq!(rescale_mastering_chroma(q), 34000);
        assert_eq!(rescale_mastering_chroma(AVRational::new(0, 50000)), 0);
        // av_clip_uint16: negative and > u16::MAX both clip.
        assert_eq!(rescale_mastering_chroma(AVRational::new(-1, 50000)), 0);
        assert_eq!(
            rescale_mastering_chroma(AVRational::new(70000, 50000)),
            u16::MAX
        );
        assert_eq!(
            rescale_mastering_luma(AVRational::new(10_000_000, 10000)),
            10_000_000
        );
    }
}
