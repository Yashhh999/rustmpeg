//! `libavformat/vpcc.c` -- VPx codec configuration helpers (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - [`VPCC`] (`vpcc.h`)
//! - [`ff_isom_get_vpcc_features`] (`ff_isom_get_vpcc_features`)
//! - [`ff_isom_write_vpcc`] (`ff_isom_write_vpcc`)
//! - the static helpers `get_vpx_chroma_subsampling`, `get_bit_depth`,
//!   `get_vpx_video_full_range_flag`, `get_vp9_level`, `parse_bitstream`
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut AVIOContext<O>`.
//! * `const uint8_t *data, int len` is a byte slice; `data == NULL, len == 0`
//!   is `&[]`.
//! * `AVRational *frame_rate` is `Option<AVRational>` (C `NULL` is `None`).
//! * `void *logctx` is omitted: the port has no log context, so the C
//!   `av_log()` calls (unsupported pixel format error / missing profile
//!   warning) have no output. They never change the return value.
//!
//! # Documented limits
//!
//! * `init_get_bits8()` maps an input whose byte size exceeds
//!   `INT_MAX / 8` to `AVERROR_INVALIDDATA`, matching libavcodec/get_bits.h
//!   (`byte_size = -1`, then `init_get_bits` rejects the negative bit size).
//!   Such an input cannot actually be held in an `i32` `len` upstream.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate
)]

use rustmpeg_codec_core::codec_par::{AV_LEVEL_UNKNOWN, color};
use rustmpeg_codec_core::profiles::{
    AV_PROFILE_UNKNOWN, AV_PROFILE_VP9_0, AV_PROFILE_VP9_1, AV_PROFILE_VP9_2, AV_PROFILE_VP9_3,
};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::{AVRational, av_pix_fmt_desc_get};
use rustmpeg_codec_core::codec_par::AVCodecParameters;

use crate::aviobuf::AVIOContext;
use crate::bits::GetBits;

/// `#define VP9_SYNCCODE 0x498342`.
pub const VP9_SYNCCODE: i32 = 0x498342;

/// `enum VPX_CHROMA_SUBSAMPLING` (vpcc.c).
pub mod vpx_chroma_subsampling {
    pub const SUBSAMPLING_420_VERTICAL: i32 = 0;
    pub const SUBSAMPLING_420_COLLOCATED_WITH_LUMA: i32 = 1;
    pub const SUBSAMPLING_422: i32 = 2;
    pub const SUBSAMPLING_444: i32 = 3;
}

/// `typedef struct VPCC` (libavformat/vpcc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VPCC {
    pub profile: i32,
    pub level: i32,
    pub bitdepth: i32,
    pub chroma_subsampling: i32,
    pub full_range_flag: i32,
}

/// `av_pix_fmt_get_chroma_sub_sample()` (libavutil/pixdesc.c): returns
/// `(log2_chroma_w, log2_chroma_h)` when the pixel format descriptor exists.
fn av_pix_fmt_get_chroma_sub_sample(pix_fmt: i32) -> Option<(i32, i32)> {
    let desc = av_pix_fmt_desc_get(pix_fmt)?;
    Some((desc.log2_chroma_w, desc.log2_chroma_h))
}

/// `get_vpx_chroma_subsampling()`.
fn get_vpx_chroma_subsampling(pixel_format: i32, chroma_location: i32) -> i32 {
    if let Some((chroma_w, chroma_h)) = av_pix_fmt_get_chroma_sub_sample(pixel_format) {
        if chroma_w == 1 && chroma_h == 1 {
            return if chroma_location == color::CHROMA_LOC_LEFT {
                vpx_chroma_subsampling::SUBSAMPLING_420_VERTICAL
            } else {
                vpx_chroma_subsampling::SUBSAMPLING_420_COLLOCATED_WITH_LUMA
            };
        } else if chroma_w == 1 && chroma_h == 0 {
            return vpx_chroma_subsampling::SUBSAMPLING_422;
        } else if chroma_w == 0 && chroma_h == 0 {
            return vpx_chroma_subsampling::SUBSAMPLING_444;
        }
    }
    -1
}

/// `get_bit_depth()`.
fn get_bit_depth(pixel_format: i32) -> i32 {
    match av_pix_fmt_desc_get(pixel_format) {
        Some(desc) => desc.comp[0].depth,
        None => -1,
    }
}

/// `get_vpx_video_full_range_flag()`.
#[inline]
fn get_vpx_video_full_range_flag(color_range: i32) -> i32 {
    i32::from(color_range == color::RANGE_JPEG)
}

/// `get_vp9_level()`: find approximate VP9 level from the luma sample rate and
/// picture size.
fn get_vp9_level(par: &AVCodecParameters, frame_rate: Option<&AVRational>) -> i32 {
    let picture_size = par.width.wrapping_mul(par.height);
    let sample_rate: i64;

    // All decisions will be based on picture_size, if frame rate is missing/invalid
    match frame_rate {
        Some(fr) if fr.den != 0 => {
            sample_rate = (i64::from(picture_size) * i64::from(fr.num)) / i64::from(fr.den);
        }
        _ => {
            sample_rate = 0;
        }
    }

    if picture_size <= 0 {
        0
    } else if sample_rate <= 829440 && picture_size <= 36864 {
        10
    } else if sample_rate <= 2764800 && picture_size <= 73728 {
        11
    } else if sample_rate <= 4608000 && picture_size <= 122880 {
        20
    } else if sample_rate <= 9216000 && picture_size <= 245760 {
        21
    } else if sample_rate <= 20736000 && picture_size <= 552960 {
        30
    } else if sample_rate <= 36864000 && picture_size <= 983040 {
        31
    } else if sample_rate <= 83558400 && picture_size <= 2228224 {
        40
    } else if sample_rate <= 160432128 && picture_size <= 2228224 {
        41
    } else if sample_rate <= 311951360 && picture_size <= 8912896 {
        50
    } else if sample_rate <= 588251136 && picture_size <= 8912896 {
        51
    } else if sample_rate <= 1176502272 && picture_size <= 8912896 {
        52
    } else if sample_rate <= 1176502272 && picture_size <= 35651584 {
        60
    } else if sample_rate <= 2353004544 && picture_size <= 35651584 {
        61
    } else if sample_rate <= 4706009088 && picture_size <= 35651584 {
        62
    } else {
        0
    }
}

/// `parse_bitstream()`: extract profile/bit_depth from a VP9 frame header.
fn parse_bitstream(gb: &mut GetBits, profile: &mut i32, bit_depth: &mut i32) {
    if gb.get_bits(2) != 0x2 {
        // frame marker
        return;
    }
    *profile = gb.get_bits1() as i32;
    *profile |= (gb.get_bits1() as i32) << 1;
    if *profile == 3 {
        *profile += gb.get_bits1() as i32;
    }

    if gb.get_bits1() != 0 {
        return;
    }

    let keyframe = gb.get_bits1() == 0;
    let invisible = gb.get_bits1() == 0;
    gb.get_bits1();

    if keyframe {
        if gb.get_bits(24) as i32 != VP9_SYNCCODE {
            return;
        }
    } else {
        let intraonly = if invisible { gb.get_bits1() as i32 } else { 0 };
        if intraonly == 0 || gb.get_bits(24) as i32 != VP9_SYNCCODE {
            return;
        }
        if *profile < 1 {
            *bit_depth = 8;
            return;
        }
    }

    *bit_depth = if *profile <= 1 {
        8
    } else {
        10 + (gb.get_bits1() as i32) * 2
    };
}

/// `ff_isom_get_vpcc_features()`: derive the fields of a VPCC record from a
/// codec parameter set and (optionally) the first bitstream bytes.
pub fn ff_isom_get_vpcc_features(
    par: &AVCodecParameters,
    data: &[u8],
    frame_rate: Option<AVRational>,
    vpcc: &mut VPCC,
) -> i32 {
    let mut profile = par.profile;
    let level = if par.level == AV_LEVEL_UNKNOWN {
        get_vp9_level(par, frame_rate.as_ref())
    } else {
        par.level
    };
    let mut bit_depth = get_bit_depth(par.format);
    let vpx_chroma_subsampling = get_vpx_chroma_subsampling(par.format, par.chroma_location);
    let vpx_video_full_range_flag = get_vpx_video_full_range_flag(par.color_range);

    if bit_depth < 0 || vpx_chroma_subsampling < 0 {
        return AVERROR_INVALIDDATA;
    }

    if !data.is_empty() && (profile == AV_PROFILE_UNKNOWN || bit_depth == 0) {
        let len = data.len();
        if len > (i32::MAX / 8) as usize {
            return AVERROR_INVALIDDATA;
        }
        let mut gb = GetBits::init_get_bits_size(data, (len as i32) * 8);
        parse_bitstream(&mut gb, &mut profile, &mut bit_depth);
    }

    if profile == AV_PROFILE_UNKNOWN && bit_depth != 0 {
        if vpx_chroma_subsampling == vpx_chroma_subsampling::SUBSAMPLING_420_VERTICAL
            || vpx_chroma_subsampling
                == vpx_chroma_subsampling::SUBSAMPLING_420_COLLOCATED_WITH_LUMA
        {
            profile = if bit_depth == 8 {
                AV_PROFILE_VP9_0
            } else {
                AV_PROFILE_VP9_2
            };
        } else {
            profile = if bit_depth == 8 {
                AV_PROFILE_VP9_1
            } else {
                AV_PROFILE_VP9_3
            };
        }
    }

    vpcc.profile = profile;
    vpcc.level = level;
    vpcc.bitdepth = bit_depth;
    vpcc.chroma_subsampling = vpx_chroma_subsampling;
    vpcc.full_range_flag = vpx_video_full_range_flag;

    0
}

/// `ff_isom_write_vpcc()`: write a `vpcC` payload to `pb`.
pub fn ff_isom_write_vpcc<O>(
    pb: &mut AVIOContext<O>,
    data: &[u8],
    par: &AVCodecParameters,
) -> i32 {
    let mut vpcc = VPCC::default();

    let ret = ff_isom_get_vpcc_features(par, data, None, &mut vpcc);
    if ret < 0 {
        return ret;
    }

    pb.avio_w8(1); // version
    pb.avio_wb24(0); // flags
    pb.avio_w8(vpcc.profile);
    pb.avio_w8(vpcc.level);
    pb.avio_w8((vpcc.bitdepth << 4) | (vpcc.chroma_subsampling << 1) | vpcc.full_range_flag);
    pb.avio_w8(par.color_primaries);
    pb.avio_w8(par.color_trc);
    pb.avio_w8(par.color_space);

    // vp9 does not have codec initialization data.
    pb.avio_wb16(0);
    0
}
