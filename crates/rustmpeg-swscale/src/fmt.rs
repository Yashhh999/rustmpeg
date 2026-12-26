//! Pixel-format predicates and local format constants.
//!
//! The predicates are literal ports of `libswscale/swscale_internal.h`
//! (`isYUV`, `isPlanarYUV`, `isGray`, `isAnyRGB`, `isALPHA`, `isPacked`,
//! `isPlanar`, `is16BPS`, `isNBPS`, ...) built on the upstream pixel-format
//! descriptors already present in `rustmpeg-util`.

use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::*;

// Format ids used by this crate that rustmpeg-util does not name.
pub const AV_PIX_FMT_YUV420P16LE: i32 = 45;
pub const AV_PIX_FMT_YUV422P16LE: i32 = 47;
pub const AV_PIX_FMT_YUV444P16LE: i32 = 49;
pub const AV_PIX_FMT_BGR48LE: i32 = 58;
pub const AV_PIX_FMT_BGR48BE: i32 = 57;
pub const AV_PIX_FMT_RGBA64LE: i32 = 105;
pub const AV_PIX_FMT_RGBA64BE: i32 = 104;
pub const AV_PIX_FMT_BGRA64LE: i32 = 107;
pub const AV_PIX_FMT_BGRA64BE: i32 = 106;
// Endian aliases (`AV_PIX_FMT_NE`) resolved for a little-endian host.
pub const AV_PIX_FMT_RGB32: i32 = AV_PIX_FMT_BGRA; // NE(ARGB, BGRA)
pub const AV_PIX_FMT_RGB32_1: i32 = AV_PIX_FMT_ABGR; // NE(RGBA, ABGR)
pub const AV_PIX_FMT_BGR32: i32 = AV_PIX_FMT_RGBA; // NE(ABGR, RGBA)
pub const AV_PIX_FMT_BGR32_1: i32 = AV_PIX_FMT_ARGB; // NE(BGRA, ARGB)

pub const AV_PIX_FMT_YUV420P12LE: i32 = 123;
pub const AV_PIX_FMT_YUV422P12LE: i32 = 127;
pub const AV_PIX_FMT_YUV444P12LE: i32 = 131;
pub const AV_PIX_FMT_YUV420P14LE: i32 = 125;
pub const AV_PIX_FMT_YUV422P14LE: i32 = 129;
pub const AV_PIX_FMT_YUV444P14LE: i32 = 133;

// Further AVPixelFormat ids used by the unscaled wrappers (values from the
// upstream enum, cross-checked against the rustmpeg-util descriptor table).
pub const AV_PIX_FMT_GBRP16BE: i32 = 76;
pub const AV_PIX_FMT_GBRAP16BE: i32 = 112;
pub const AV_PIX_FMT_GBRP9LE: i32 = 73;
pub const AV_PIX_FMT_GBRP9BE: i32 = 72;
pub const AV_PIX_FMT_GBRP10BE: i32 = 74;
pub const AV_PIX_FMT_GBRP12BE: i32 = 134;
pub const AV_PIX_FMT_GBRP12LE: i32 = 135;
pub const AV_PIX_FMT_GBRP14BE: i32 = 136;
pub const AV_PIX_FMT_GBRP14LE: i32 = 137;
pub const AV_PIX_FMT_GBRAP10LE: i32 = 163;
pub const AV_PIX_FMT_GBRAP10BE: i32 = 162;
pub const AV_PIX_FMT_GBRAP12LE: i32 = 161;
pub const AV_PIX_FMT_GBRAP12BE: i32 = 160;
pub const AV_PIX_FMT_GBRAP14LE: i32 = 226;
pub const AV_PIX_FMT_GBRAP14BE: i32 = 225;
pub const AV_PIX_FMT_P016LE: i32 = 169;
pub const AV_PIX_FMT_P016BE: i32 = 170;
pub const AV_PIX_FMT_P010BE: i32 = 159;
pub const AV_PIX_FMT_P012LE: i32 = 209;
pub const AV_PIX_FMT_P012BE: i32 = 210;
pub const AV_PIX_FMT_P210LE: i32 = 198;
pub const AV_PIX_FMT_P210BE: i32 = 197;
pub const AV_PIX_FMT_P212LE: i32 = 222;
pub const AV_PIX_FMT_P212BE: i32 = 221;
pub const AV_PIX_FMT_P216LE: i32 = 202;
pub const AV_PIX_FMT_P216BE: i32 = 201;
pub const AV_PIX_FMT_P410LE: i32 = 200;
pub const AV_PIX_FMT_P410BE: i32 = 199;
pub const AV_PIX_FMT_P412LE: i32 = 224;
pub const AV_PIX_FMT_P412BE: i32 = 223;
pub const AV_PIX_FMT_P416LE: i32 = 204;
pub const AV_PIX_FMT_P416BE: i32 = 203;
pub const AV_PIX_FMT_NV16: i32 = 101;
pub const AV_PIX_FMT_NV20LE: i32 = 102;
pub const AV_PIX_FMT_NV20BE: i32 = 103;
pub const AV_PIX_FMT_NV24: i32 = 188;
pub const AV_PIX_FMT_NV42: i32 = 189;
pub const AV_PIX_FMT_X2RGB10LE: i32 = 193;
pub const AV_PIX_FMT_X2BGR10LE: i32 = 195;
pub const AV_PIX_FMT_X2RGB10BE: i32 = 194;
pub const AV_PIX_FMT_X2BGR10BE: i32 = 196;
pub const AV_PIX_FMT_GBRPF32BE: i32 = 174;
pub const AV_PIX_FMT_GBRPF32LE: i32 = 175;
pub const AV_PIX_FMT_GBRAPF32BE: i32 = 176;
pub const AV_PIX_FMT_GBRAPF32LE: i32 = 177;
pub const AV_PIX_FMT_GBRPF16BE: i32 = 243;
pub const AV_PIX_FMT_GBRPF16LE: i32 = 244;
pub const AV_PIX_FMT_GBRAPF16BE: i32 = 245;
pub const AV_PIX_FMT_GBRAPF16LE: i32 = 246;
pub const AV_PIX_FMT_GBRAP32BE: i32 = 256;
pub const AV_PIX_FMT_GBRAP32LE: i32 = 257;
pub const AV_PIX_FMT_AYUV: i32 = 228;
pub const AV_PIX_FMT_UYVA: i32 = 229;
pub const AV_PIX_FMT_VUYA: i32 = 205;
pub const AV_PIX_FMT_VUYX: i32 = 208;
pub const AV_PIX_FMT_GBRP10MSBBE: i32 = 262;
pub const AV_PIX_FMT_GBRP10MSBLE: i32 = 263;
pub const AV_PIX_FMT_GBRP12MSBBE: i32 = 264;
pub const AV_PIX_FMT_GBRP12MSBLE: i32 = 265;
pub const AV_PIX_FMT_RGB565LE: i32 = 37;
pub const AV_PIX_FMT_RGB565BE: i32 = 36;
pub const AV_PIX_FMT_BGR565LE: i32 = 41;
pub const AV_PIX_FMT_BGR565BE: i32 = 40;
pub const AV_PIX_FMT_RGB555BE: i32 = 38;
pub const AV_PIX_FMT_BGR555LE: i32 = 43;
pub const AV_PIX_FMT_BGR555BE: i32 = 42;
pub const AV_PIX_FMT_RGB444LE: i32 = 52;
pub const AV_PIX_FMT_RGB444BE: i32 = 53;
pub const AV_PIX_FMT_BGR444LE: i32 = 54;
pub const AV_PIX_FMT_BGR444BE: i32 = 55;
pub const AV_PIX_FMT_RGB8: i32 = 20;
pub const AV_PIX_FMT_BGR8: i32 = 17;
pub const AV_PIX_FMT_RGB4: i32 = 21;
pub const AV_PIX_FMT_BGR4: i32 = 18;
pub const AV_PIX_FMT_RGB4_BYTE: i32 = 22;
pub const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
pub const AV_PIX_FMT_0RGB: i32 = 118;
pub const AV_PIX_FMT_RGB0: i32 = 119;
pub const AV_PIX_FMT_0BGR: i32 = 120;
pub const AV_PIX_FMT_BGR0: i32 = 121;
pub const AV_PIX_FMT_YA8: i32 = 56;
pub const AV_PIX_FMT_GRAY8: i32 = 8;
pub const AV_PIX_FMT_BAYER_BGGR8: i32 = 139;
pub const AV_PIX_FMT_BAYER_RGGB8: i32 = 140;
pub const AV_PIX_FMT_BAYER_GBRG8: i32 = 141;
pub const AV_PIX_FMT_BAYER_GRBG8: i32 = 142;
pub const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
pub const AV_PIX_FMT_BAYER_BGGR16BE: i32 = 144;
pub const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
pub const AV_PIX_FMT_BAYER_RGGB16BE: i32 = 146;
pub const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
pub const AV_PIX_FMT_BAYER_GBRG16BE: i32 = 148;
pub const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;
pub const AV_PIX_FMT_BAYER_GRBG16BE: i32 = 150;
pub const AV_PIX_FMT_YUVA444P: i32 = 79;
pub const AV_PIX_FMT_YUVA420P10LE: i32 = 87;
pub const AV_PIX_FMT_YUVA420P16LE: i32 = 93;
pub const AV_PIX_FMT_YUV444P: i32 = 5;
pub const AV_PIX_FMT_YVYU422: i32 = 108;
pub const AV_PIX_FMT_VYU444: i32 = 230;
pub const AV_PIX_FMT_GRAYF32BE: i32 = 182;
pub const AV_PIX_FMT_GRAYF32LE: i32 = 183;
pub const AV_PIX_FMT_AYUV64LE: i32 = 155;
pub const AV_PIX_FMT_AYUV64BE: i32 = 156;
pub const AV_PIX_FMT_Y210LE: i32 = 192;
pub const AV_PIX_FMT_Y212LE: i32 = 212;
pub const AV_PIX_FMT_Y216LE: i32 = 240;
pub const AV_PIX_FMT_XV30LE: i32 = 214;
pub const AV_PIX_FMT_XV36BE: i32 = 215;
pub const AV_PIX_FMT_XV36LE: i32 = 216;
pub const AV_PIX_FMT_XV48BE: i32 = 241;
pub const AV_PIX_FMT_XV48LE: i32 = 242;
pub const AV_PIX_FMT_V30XLE: i32 = 232;
pub const AV_PIX_FMT_RGBAF16BE: i32 = 206;
pub const AV_PIX_FMT_RGBAF16LE: i32 = 207;
pub const AV_PIX_FMT_RGBF32BE: i32 = 217;
pub const AV_PIX_FMT_RGBF32LE: i32 = 218;
pub const AV_PIX_FMT_RGBF16BE: i32 = 233;
pub const AV_PIX_FMT_RGBF16LE: i32 = 234;
pub const AV_PIX_FMT_XYZ12LE: i32 = 99;
pub const AV_PIX_FMT_XYZ12BE: i32 = 100;

#[inline]
pub fn is_xyz(fmt: i32) -> bool {
    matches!(fmt, AV_PIX_FMT_XYZ12LE | AV_PIX_FMT_XYZ12BE)
}

/// Map an XYZ12 format to the packed-RGB48 format with the same endianness,
/// as `handle_xyz` does in upstream `libswscale/utils.c`.
#[inline]
pub fn xyz_to_rgb48(fmt: i32) -> Option<i32> {
    match fmt {
        AV_PIX_FMT_XYZ12BE => Some(AV_PIX_FMT_RGB48BE),
        AV_PIX_FMT_XYZ12LE => Some(AV_PIX_FMT_RGB48LE),
        _ => None,
    }
}

#[inline]
pub fn desc(fmt: i32) -> Option<&'static PixDesc> {
    av_pix_fmt_desc_get(fmt)
}

#[inline]
fn d(fmt: i32) -> &'static PixDesc {
    desc(fmt).unwrap_or_else(|| panic!("unknown pixel format {fmt}"))
}

#[inline]
pub fn depth(fmt: i32) -> i32 {
    d(fmt).comp[0].depth
}

#[inline]
pub fn is_be(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_BE != 0
}

#[inline]
pub fn is_16bps(fmt: i32) -> bool {
    depth(fmt) == 16
}

#[inline]
pub fn is_32bps(fmt: i32) -> bool {
    depth(fmt) == 32
}

#[inline]
pub fn is_nbps(fmt: i32) -> bool {
    (9..=14).contains(&depth(fmt))
}

#[inline]
pub fn is_yuv(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.flags & AV_PIX_FMT_FLAG_RGB == 0 && !is_planar_rgb(fmt) && desc.nb_components >= 2
}

#[inline]
pub fn is_planar_yuv(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_PLANAR != 0 && is_yuv(fmt)
}

#[inline]
pub fn is_rgb(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_RGB != 0
}

#[inline]
pub fn is_gray(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.flags & AV_PIX_FMT_FLAG_PALETTE == 0
        && desc.flags & AV_PIX_FMT_FLAG_HWACCEL == 0
        && desc.nb_components <= 2
        && fmt != AV_PIX_FMT_MONOBLACK
        && fmt != AV_PIX_FMT_MONOWHITE
}

#[inline]
pub fn is_any_rgb(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_RGB != 0
        || fmt == AV_PIX_FMT_MONOBLACK
        || fmt == AV_PIX_FMT_MONOWHITE
}

#[inline]
pub fn is_alpha(fmt: i32) -> bool {
    if fmt == AV_PIX_FMT_PAL8 {
        return true;
    }
    let desc = d(fmt);
    if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
        return true;
    }
    // The shared descriptor table does not set AV_PIX_FMT_FLAG_ALPHA on the
    // planar RGB(A) family (gbrap, gbrap16le, ...) where upstream does. A
    // fourth component with a real depth is the alpha channel.
    desc.nb_components == 4 && desc.comp[3].depth > 0
}

#[inline]
pub fn is_packed(fmt: i32) -> bool {
    let desc = d(fmt);
    (desc.nb_components >= 2 && desc.flags & AV_PIX_FMT_FLAG_PLANAR == 0)
        || fmt == AV_PIX_FMT_PAL8
        || fmt == AV_PIX_FMT_MONOBLACK
        || fmt == AV_PIX_FMT_MONOWHITE
}

#[inline]
pub fn is_planar(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.nb_components >= 2 && desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0
}

/// `isSemiPlanarYUV` (swscale_internal.h): planar YUV whose chroma components
/// share one plane (NV12/NV21/NV24/NV42...).
#[inline]
pub fn is_semi_planar_yuv(fmt: i32) -> bool {
    let desc = d(fmt);
    is_planar_yuv(fmt) && desc.comp[1].plane == desc.comp[2].plane
}

/// `isSwappedChroma` (swscale_internal.h): identity formats with CrCb order.
#[inline]
pub fn is_swapped_chroma(fmt: i32) -> bool {
    let desc = d(fmt);
    if !is_yuv(fmt) {
        return false;
    }
    if (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0 && desc.nb_components < 4 {
        return false;
    }
    if desc.nb_components < 3 {
        return false;
    }
    if !is_planar_yuv(fmt) || is_semi_planar_yuv(fmt) {
        desc.comp[1].offset > desc.comp[2].offset
    } else {
        desc.comp[1].plane > desc.comp[2].plane
    }
}

#[inline]
pub fn is_float(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_FLOAT != 0
}

/// `isFloat16` (swscale_internal.h): float format with 16-bit storage
/// (half floats).
#[inline]
pub fn is_float16(fmt: i32) -> bool {
    is_float(fmt) && depth(fmt) == 16
}

/// `isBayer` (swscale_internal.h).
#[inline]
pub fn is_bayer(fmt: i32) -> bool {
    d(fmt).flags & AV_PIX_FMT_FLAG_BAYER != 0
}

/// `isDataInHighBits` (swscale_internal.h): every component is stored at a
/// nonzero shift whose top bit ends on a byte boundary (e.g. GBRP10MSB).
#[inline]
pub fn is_data_in_high_bits(fmt: i32) -> bool {
    let desc = d(fmt);
    if desc.flags & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL) != 0 {
        return false;
    }
    for c in 0..desc.nb_components as usize {
        if desc.comp[c].shift == 0 || (desc.comp[c].shift + desc.comp[c].depth) & 0x7 != 0 {
            return false;
        }
    }
    true
}

/// `isPlanarRGB` (swscale_internal.h). The shared descriptor table misses
/// the RGB flag on a few GBRP(A) entries (e.g. gbrap12be), so the GBR plane
/// layout is used as a fallback.
#[inline]
pub fn is_planar_rgb(fmt: i32) -> bool {
    let desc = d(fmt);
    if desc.flags & (AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB)
        == (AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB)
    {
        return true;
    }
    desc.nb_components >= 3
        && desc.comp[0].plane == 2
        && desc.comp[1].plane == 0
        && desc.comp[2].plane == 1
}

/// Planar RGB(A) float32 formats (`gbrpf32`/`gbrapf32`, LE/BE). Matched by
/// id because the shared descriptor table is missing the FLOAT flag on the
/// big-endian entries.
#[inline]
pub fn is_planar_rgb_f32(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_GBRPF32LE
            | AV_PIX_FMT_GBRPF32BE
            | AV_PIX_FMT_GBRAPF32LE
            | AV_PIX_FMT_GBRAPF32BE
    )
}

/// Planar RGB(A) half-float formats (`gbrpf16`/`gbrapf16`, LE/BE). FFmpeg
/// 9.1 has no swscale output writer for these (input only).
#[inline]
pub fn is_planar_rgb_f16(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_GBRPF16LE
            | AV_PIX_FMT_GBRPF16BE
            | AV_PIX_FMT_GBRAPF16LE
            | AV_PIX_FMT_GBRAPF16BE
    )
}

/// Formats whose unused ("X") byte carries alpha when converting from an alpha
/// source: the `0rgb`/`rgb0`/`0bgr`/`bgr0` family behaves like
/// ARGB/RGBA/ABGR/BGRA in FFmpeg 9.1's conversion graph.
#[inline]
pub fn carries_alpha(fmt: i32) -> bool {
    is_alpha(fmt)
        || matches!(
            fmt,
            AV_PIX_FMT_0RGB | AV_PIX_FMT_RGB0 | AV_PIX_FMT_0BGR | AV_PIX_FMT_BGR0
        )
}

/// `isPackedRGB` (swscale_internal.h).
#[inline]
pub fn is_packed_rgb(fmt: i32) -> bool {
    let desc = d(fmt);
    desc.flags & (AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB) == AV_PIX_FMT_FLAG_RGB
}

/// `usePal` (swscale_internal.h).
#[inline]
pub fn use_pal(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_PAL8 | AV_PIX_FMT_BGR4_BYTE | AV_PIX_FMT_BGR8 | AV_PIX_FMT_GRAY8
            | AV_PIX_FMT_RGB4_BYTE | AV_PIX_FMT_RGB8
    )
}

/// `isByteRGB` (swscale_unscaled.c).
#[inline]
pub fn is_byte_rgb(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_RGB32
            | AV_PIX_FMT_RGB32_1
            | AV_PIX_FMT_RGB24
            | AV_PIX_FMT_BGR32
            | AV_PIX_FMT_BGR32_1
            | AV_PIX_FMT_BGR24
    )
}

/// Packed 16-bit RGB(A) formats handled by `Rgb16ToPlanarRgb16Wrapper`:
/// rgb48/bgr48/rgba64/bgra64, both endiannesses.
#[inline]
pub fn is_rgb16_packed(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_RGB48LE
            | AV_PIX_FMT_RGB48BE
            | AV_PIX_FMT_BGR48LE
            | AV_PIX_FMT_BGR48BE
            | AV_PIX_FMT_RGBA64LE
            | AV_PIX_FMT_RGBA64BE
            | AV_PIX_FMT_BGRA64LE
            | AV_PIX_FMT_BGRA64BE
    )
}

/// Planar 16-bit RGB(A) formats handled by the 16-bit planar wrappers:
/// gbrp9/10/12/14/16 and gbrap10/12/14/16, both endiannesses.
#[inline]
pub fn is_planar_rgb16(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_GBRP9LE
            | AV_PIX_FMT_GBRP9BE
            | AV_PIX_FMT_GBRP10LE
            | AV_PIX_FMT_GBRP10BE
            | AV_PIX_FMT_GBRP12LE
            | AV_PIX_FMT_GBRP12BE
            | AV_PIX_FMT_GBRP14LE
            | AV_PIX_FMT_GBRP14BE
            | AV_PIX_FMT_GBRP16LE
            | AV_PIX_FMT_GBRP16BE
            | AV_PIX_FMT_GBRAP10LE
            | AV_PIX_FMT_GBRAP10BE
            | AV_PIX_FMT_GBRAP12LE
            | AV_PIX_FMT_GBRAP12BE
            | AV_PIX_FMT_GBRAP14LE
            | AV_PIX_FMT_GBRAP14BE
            | AV_PIX_FMT_GBRAP16LE
            | AV_PIX_FMT_GBRAP16BE
    )
}

/// The `planarRgbToplanarRgbWrapper` format pairs: same depth and endianness,
/// one side GBRP (3 components) and the other GBRAP (4 components).
#[inline]
pub fn is_gbrp_gbrap_pair(src: i32, dst: i32) -> bool {
    let (a, b) = match (desc(src), desc(dst)) {
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    if !is_planar_rgb(src) || !is_planar_rgb(dst) {
        return false;
    }
    if a.comp[0].depth != b.comp[0].depth || is_be(src) != is_be(dst) {
        return false;
    }
    if a.nb_components + b.nb_components != 7 {
        return false;
    }
    // Both must be the GBRP family, and the RGB components must agree.
    (0..3).all(|i| a.comp[i].plane == b.comp[i].plane)
}

/// `av_pix_fmt_get_chroma_sub_sample`.
#[inline]
pub fn chroma_sub_sample(fmt: i32) -> (i32, i32) {
    let desc = d(fmt);
    (desc.log2_chroma_w, desc.log2_chroma_h)
}

/// `IS_DIFFERENT_ENDIANESS` pairs selecting `bswap_16bpc`
/// (swscale_unscaled.c, `ff_get_unscaled_swscale`): (big-endian, little-endian).
/// The ids are the upstream `AVPixelFormat` values.
pub const BSWAP16_PAIRS: &[(i32, i32)] = &[
    (144, 143), // bayer_bggr16
    (146, 145), // bayer_rggb16
    (148, 147), // bayer_gbrg16
    (150, 149), // bayer_grbg16
    (55, 54),   // bgr444
    (57, 58),   // bgr48
    (42, 43),   // bgr555
    (40, 41),   // bgr565
    (106, 107), // bgra64
    (172, 173), // gray9
    (167, 168), // gray10
    (165, 166), // gray12
    (180, 181), // gray14
    (29, 30),   // gray16
    (109, 110), // ya16
    (156, 155), // ayuv64
    (72, 73),   // gbrp9
    (74, 75),   // gbrp10
    (134, 135), // gbrp12
    (136, 137), // gbrp14
    (76, 77),   // gbrp16
    (262, 263), // gbrp10msb
    (264, 265), // gbrp12msb
    (162, 163), // gbrap10
    (160, 161), // gbrap12
    (225, 226), // gbrap14
    (112, 113), // gbrap16
    (53, 52),   // rgb444
    (34, 35),   // rgb48
    (38, 39),   // rgb555
    (36, 37),   // rgb565
    (104, 105), // rgba64
    (215, 216), // xv36
    (241, 242), // xv48
    (100, 99),  // xyz12
    (59, 60),   // yuv420p9
    (61, 62),   // yuv420p10
    (122, 123), // yuv420p12
    (124, 125), // yuv420p14
    (46, 45),   // yuv420p16
    (69, 70),   // yuv422p9
    (63, 64),   // yuv422p10
    (126, 127), // yuv422p12
    (128, 129), // yuv422p14
    (48, 47),   // yuv422p16
    (152, 151), // yuv440p10
    (154, 153), // yuv440p12
    (65, 66),   // yuv444p9
    (67, 68),   // yuv444p10
    (130, 131), // yuv444p12
    (132, 133), // yuv444p14
    (50, 49),   // yuv444p16
    (258, 259), // yuv444p10msb
    (260, 261), // yuv444p12msb
];

/// `IS_DIFFERENT_ENDIANESS` pairs selecting `bswap_32bpc`.
pub const BSWAP32_PAIRS: &[(i32, i32)] = &[
    (174, 175), // gbrpf32
    (176, 177), // gbrapf32
];

/// `IS_DIFFERENT_ENDIANESS(src, dst, fmt)` over a pair table.
#[inline]
pub fn is_endian_swap(pairs: &[(i32, i32)], src: i32, dst: i32) -> bool {
    pairs
        .iter()
        .any(|&(be, le)| (src == be && dst == le) || (src == le && dst == be))
}

/// `av_get_bits_per_pixel` (pixdesc.c).
pub fn bits_per_pixel(fmt: i32) -> i32 {
    // The shared descriptor table has incomplete component entries for the
    // big-endian 15/16/12-bit packed RGB formats (the last component depth is
    // 0), while upstream reports the full packed size.
    match fmt {
        AV_PIX_FMT_RGB565BE | AV_PIX_FMT_BGR565BE => return 16,
        AV_PIX_FMT_RGB555BE | AV_PIX_FMT_BGR555BE => return 15,
        AV_PIX_FMT_RGB444BE | AV_PIX_FMT_BGR444BE => return 12,
        // Descriptors sum only the three named components, but these formats
        // store 4 bytes per pixel (the X component is at a 4-byte step).
        AV_PIX_FMT_0RGB | AV_PIX_FMT_RGB0 | AV_PIX_FMT_0BGR | AV_PIX_FMT_BGR0 => return 32,
        _ => {}
    }
    let desc = d(fmt);
    let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
    let mut bits = 0;
    for c in 0..desc.nb_components as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += desc.comp[c].depth << s;
    }
    bits >> log2_pixels
}

/// `AV_PIX_FMT_NE`: choose the big- or little-endian variant (host is LE).
#[inline]
pub fn ne(_be: i32, le: i32) -> i32 {
    le
}

/// The 4 entries `{crv, cbu, cgu, cgv}` for a `SWS_CS_*` index
/// (`ff_yuv2rgb_coeffs` in yuv2rgb.c).
pub const SWS_CS_ITU709: i32 = 1;
pub const SWS_CS_FCC: i32 = 4;
pub const SWS_CS_ITU601: i32 = 5;
pub const SWS_CS_SMPTE240M: i32 = 7;
pub const SWS_CS_DEFAULT: i32 = 5;
pub const SWS_CS_BT2020: i32 = 9;

pub const YUV2RGB_COEFFS: [[i32; 4]; 11] = [
    [104597, 132201, 25675, 53279], // no sequence_display_extension
    [117489, 138438, 13975, 34925], // ITU-R Rec. 709 (1990)
    [104597, 132201, 25675, 53279], // unspecified
    [104597, 132201, 25675, 53279], // reserved
    [104448, 132798, 24759, 53109], // FCC
    [104597, 132201, 25675, 53279], // ITU-R Rec. 624-4 System B, G
    [104597, 132201, 25675, 53279], // SMPTE 170M
    [117579, 136230, 16907, 35559], // SMPTE 240M (1987)
    [0, 0, 0, 0],                  // YCgCo
    [110013, 140363, 12277, 42626], // Bt-2020-NCL
    [110013, 140363, 12277, 42626], // Bt-2020-CL
];

/// `sws_getCoefficients`.
pub fn get_coefficients(colorspace: i32) -> [i32; 4] {
    let mut cs = colorspace;
    if cs > 10 || cs < 0 || cs == 8 {
        cs = SWS_CS_DEFAULT;
    }
    YUV2RGB_COEFFS[cs as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn be_packed_rgb_bits_per_pixel() {
        // The shared descriptors leave the last component's depth at 0 for
        // these formats; upstream still reports the full packed size.
        assert_eq!(bits_per_pixel(AV_PIX_FMT_RGB565BE), 16);
        assert_eq!(bits_per_pixel(AV_PIX_FMT_BGR565BE), 16);
        assert_eq!(bits_per_pixel(AV_PIX_FMT_RGB555BE), 15);
        assert_eq!(bits_per_pixel(AV_PIX_FMT_BGR555BE), 15);
        assert_eq!(bits_per_pixel(AV_PIX_FMT_RGB444BE), 12);
        assert_eq!(bits_per_pixel(AV_PIX_FMT_BGR444BE), 12);
        assert_eq!(bits_per_pixel(AV_PIX_FMT_RGB565LE), 16);
    }

    #[test]
    fn planar_float_format_predicates() {
        assert!(is_planar_rgb_f32(AV_PIX_FMT_GBRPF32LE));
        assert!(is_planar_rgb_f32(AV_PIX_FMT_GBRAPF32BE));
        assert!(!is_planar_rgb_f32(AV_PIX_FMT_GBRPF16LE));
        assert!(is_planar_rgb_f16(AV_PIX_FMT_GBRAPF16BE));
        assert!(!is_planar_rgb_f16(AV_PIX_FMT_GBRAP32LE));
    }
}
