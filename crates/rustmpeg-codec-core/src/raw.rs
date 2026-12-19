//! `libavcodec/raw.c`, `raw.h` and `raw_pix_fmt_tags.h` - literal port of
//! FFmpeg release/9.1.
//!
//! # Coverage
//!
//! * [`PixelFormatTag`] and the [`PIX_FMT_LIST_RAW`] / [`PIX_FMT_LIST_AVI`] /
//!   [`PIX_FMT_LIST_MOV`] selector values (`raw.h`).
//! * `avcodec_pix_fmt_to_codec_tag()`, `avpriv_pix_fmt_find()` and the static
//!   tables `raw_pix_fmt_tags[]` (`raw_pix_fmt_tags.h`), `pix_fmt_bps_avi[]`
//!   and `pix_fmt_bps_mov[]` (`raw.c`).
//!
//! # Documented limits
//!
//! * `avpriv_pix_fmt_find()` switches on the `PixelFormatTagLists` enum
//!   without a `default:` branch: an out-of-range list is undefined
//!   behaviour in C. The safe port returns [`AV_PIX_FMT_NONE`] for it.
//! * `MKTAG` is defined locally: `rustmpeg_util::error::mktag` returns the
//!   signed `i32` error-tag form, while the pixel-format tags are `u32`
//!   (`libavutil/macros.h` casts the last byte to `unsigned`).
//! * The platform `AV_PIX_FMT_*` enum values are repeated in [`pix`] because
//!   `rustmpeg-util` exports only the formats other crates use; every value
//!   is cross-checked against `rustmpeg_util::av_pix_fmt_desc_get()` by the
//!   oracle test.
//!
//! # Traps
//!
//! * Both lookups are first-match: a pixel format with several tags returns
//!   the first fourcc (`yuv420p` and `yuvj420p` both map to `I420`), and a
//!   fourcc shared by several formats resolves to the first table entry.

use rustmpeg_util::AV_PIX_FMT_NONE;

/// `MKTAG()` (libavutil/macros.h): four characters packed little-endian.
#[must_use]
pub const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `AVPixelFormat` values referenced by the tag tables (libavutil/pixfmt.h).
pub mod pix {
    pub const AV_PIX_FMT_0BGR: i32 = 120;
    pub const AV_PIX_FMT_0RGB: i32 = 118;
    pub const AV_PIX_FMT_ABGR: i32 = 27;
    pub const AV_PIX_FMT_ARGB: i32 = 25;
    pub const AV_PIX_FMT_AYUV: i32 = 228;
    pub const AV_PIX_FMT_BAYER_BGGR16BE: i32 = 144;
    pub const AV_PIX_FMT_BAYER_BGGR16LE: i32 = 143;
    pub const AV_PIX_FMT_BAYER_BGGR8: i32 = 139;
    pub const AV_PIX_FMT_BAYER_GBRG16BE: i32 = 148;
    pub const AV_PIX_FMT_BAYER_GBRG16LE: i32 = 147;
    pub const AV_PIX_FMT_BAYER_GBRG8: i32 = 141;
    pub const AV_PIX_FMT_BAYER_GRBG16BE: i32 = 150;
    pub const AV_PIX_FMT_BAYER_GRBG16LE: i32 = 149;
    pub const AV_PIX_FMT_BAYER_GRBG8: i32 = 142;
    pub const AV_PIX_FMT_BAYER_RGGB16BE: i32 = 146;
    pub const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
    pub const AV_PIX_FMT_BAYER_RGGB8: i32 = 140;
    pub const AV_PIX_FMT_BGR0: i32 = 121;
    pub const AV_PIX_FMT_BGR24: i32 = 3;
    pub const AV_PIX_FMT_BGR4: i32 = 18;
    pub const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
    pub const AV_PIX_FMT_BGR444BE: i32 = 55;
    pub const AV_PIX_FMT_BGR444LE: i32 = 54;
    pub const AV_PIX_FMT_BGR48BE: i32 = 57;
    pub const AV_PIX_FMT_BGR48LE: i32 = 58;
    pub const AV_PIX_FMT_BGR555BE: i32 = 42;
    pub const AV_PIX_FMT_BGR555LE: i32 = 43;
    pub const AV_PIX_FMT_BGR565BE: i32 = 40;
    pub const AV_PIX_FMT_BGR565LE: i32 = 41;
    pub const AV_PIX_FMT_BGR8: i32 = 17;
    pub const AV_PIX_FMT_BGRA: i32 = 28;
    pub const AV_PIX_FMT_BGRA64BE: i32 = 106;
    pub const AV_PIX_FMT_BGRA64LE: i32 = 107;
    pub const AV_PIX_FMT_GBRAP: i32 = 111;
    pub const AV_PIX_FMT_GBRAP10BE: i32 = 162;
    pub const AV_PIX_FMT_GBRAP10LE: i32 = 163;
    pub const AV_PIX_FMT_GBRAP12BE: i32 = 160;
    pub const AV_PIX_FMT_GBRAP12LE: i32 = 161;
    pub const AV_PIX_FMT_GBRAP14BE: i32 = 225;
    pub const AV_PIX_FMT_GBRAP14LE: i32 = 226;
    pub const AV_PIX_FMT_GBRAP16BE: i32 = 112;
    pub const AV_PIX_FMT_GBRAP16LE: i32 = 113;
    pub const AV_PIX_FMT_GBRAPF16BE: i32 = 245;
    pub const AV_PIX_FMT_GBRAPF16LE: i32 = 246;
    pub const AV_PIX_FMT_GBRAPF32BE: i32 = 176;
    pub const AV_PIX_FMT_GBRAPF32LE: i32 = 177;
    pub const AV_PIX_FMT_GBRP: i32 = 71;
    pub const AV_PIX_FMT_GBRP10BE: i32 = 74;
    pub const AV_PIX_FMT_GBRP10LE: i32 = 75;
    pub const AV_PIX_FMT_GBRP12BE: i32 = 134;
    pub const AV_PIX_FMT_GBRP12LE: i32 = 135;
    pub const AV_PIX_FMT_GBRP14BE: i32 = 136;
    pub const AV_PIX_FMT_GBRP14LE: i32 = 137;
    pub const AV_PIX_FMT_GBRP16BE: i32 = 76;
    pub const AV_PIX_FMT_GBRP16LE: i32 = 77;
    pub const AV_PIX_FMT_GBRP9BE: i32 = 72;
    pub const AV_PIX_FMT_GBRP9LE: i32 = 73;
    pub const AV_PIX_FMT_GBRPF16BE: i32 = 243;
    pub const AV_PIX_FMT_GBRPF16LE: i32 = 244;
    pub const AV_PIX_FMT_GBRPF32BE: i32 = 174;
    pub const AV_PIX_FMT_GBRPF32LE: i32 = 175;
    pub const AV_PIX_FMT_GRAY10BE: i32 = 167;
    pub const AV_PIX_FMT_GRAY10LE: i32 = 168;
    pub const AV_PIX_FMT_GRAY12BE: i32 = 165;
    pub const AV_PIX_FMT_GRAY12LE: i32 = 166;
    pub const AV_PIX_FMT_GRAY14BE: i32 = 180;
    pub const AV_PIX_FMT_GRAY14LE: i32 = 181;
    pub const AV_PIX_FMT_GRAY16BE: i32 = 29;
    pub const AV_PIX_FMT_GRAY16LE: i32 = 30;
    pub const AV_PIX_FMT_GRAY8: i32 = 8;
    pub const AV_PIX_FMT_GRAY9BE: i32 = 172;
    pub const AV_PIX_FMT_GRAY9LE: i32 = 173;
    pub const AV_PIX_FMT_MONOBLACK: i32 = 10;
    pub const AV_PIX_FMT_MONOWHITE: i32 = 9;
    pub const AV_PIX_FMT_NV12: i32 = 23;
    pub const AV_PIX_FMT_NV21: i32 = 24;
    pub const AV_PIX_FMT_PAL8: i32 = 11;
    pub const AV_PIX_FMT_RGB0: i32 = 119;
    pub const AV_PIX_FMT_RGB24: i32 = 2;
    pub const AV_PIX_FMT_RGB4: i32 = 21;
    pub const AV_PIX_FMT_RGB4_BYTE: i32 = 22;
    pub const AV_PIX_FMT_RGB444BE: i32 = 53;
    pub const AV_PIX_FMT_RGB444LE: i32 = 52;
    pub const AV_PIX_FMT_RGB48BE: i32 = 34;
    pub const AV_PIX_FMT_RGB48LE: i32 = 35;
    pub const AV_PIX_FMT_RGB555BE: i32 = 38;
    pub const AV_PIX_FMT_RGB555LE: i32 = 39;
    pub const AV_PIX_FMT_RGB565BE: i32 = 36;
    pub const AV_PIX_FMT_RGB565LE: i32 = 37;
    pub const AV_PIX_FMT_RGB8: i32 = 20;
    pub const AV_PIX_FMT_RGBA: i32 = 26;
    pub const AV_PIX_FMT_RGBA64BE: i32 = 104;
    pub const AV_PIX_FMT_RGBA64LE: i32 = 105;
    pub const AV_PIX_FMT_UYVA: i32 = 229;
    pub const AV_PIX_FMT_UYVY422: i32 = 15;
    pub const AV_PIX_FMT_UYYVYY411: i32 = 16;
    pub const AV_PIX_FMT_V30XLE: i32 = 232;
    pub const AV_PIX_FMT_VUYA: i32 = 205;
    pub const AV_PIX_FMT_VYU444: i32 = 230;
    pub const AV_PIX_FMT_XV30LE: i32 = 214;
    pub const AV_PIX_FMT_XV48LE: i32 = 242;
    pub const AV_PIX_FMT_XYZ12BE: i32 = 100;
    pub const AV_PIX_FMT_XYZ12LE: i32 = 99;
    pub const AV_PIX_FMT_Y210LE: i32 = 192;
    pub const AV_PIX_FMT_Y216LE: i32 = 240;
    pub const AV_PIX_FMT_YA8: i32 = 56;
    pub const AV_PIX_FMT_YUV410P: i32 = 6;
    pub const AV_PIX_FMT_YUV411P: i32 = 7;
    pub const AV_PIX_FMT_YUV420P: i32 = 0;
    pub const AV_PIX_FMT_YUV420P10BE: i32 = 61;
    pub const AV_PIX_FMT_YUV420P10LE: i32 = 62;
    pub const AV_PIX_FMT_YUV420P12BE: i32 = 122;
    pub const AV_PIX_FMT_YUV420P12LE: i32 = 123;
    pub const AV_PIX_FMT_YUV420P14BE: i32 = 124;
    pub const AV_PIX_FMT_YUV420P14LE: i32 = 125;
    pub const AV_PIX_FMT_YUV420P16BE: i32 = 46;
    pub const AV_PIX_FMT_YUV420P16LE: i32 = 45;
    pub const AV_PIX_FMT_YUV420P9BE: i32 = 59;
    pub const AV_PIX_FMT_YUV420P9LE: i32 = 60;
    pub const AV_PIX_FMT_YUV422P: i32 = 4;
    pub const AV_PIX_FMT_YUV422P10BE: i32 = 63;
    pub const AV_PIX_FMT_YUV422P10LE: i32 = 64;
    pub const AV_PIX_FMT_YUV422P12BE: i32 = 126;
    pub const AV_PIX_FMT_YUV422P12LE: i32 = 127;
    pub const AV_PIX_FMT_YUV422P14BE: i32 = 128;
    pub const AV_PIX_FMT_YUV422P14LE: i32 = 129;
    pub const AV_PIX_FMT_YUV422P16BE: i32 = 48;
    pub const AV_PIX_FMT_YUV422P16LE: i32 = 47;
    pub const AV_PIX_FMT_YUV422P9BE: i32 = 69;
    pub const AV_PIX_FMT_YUV422P9LE: i32 = 70;
    pub const AV_PIX_FMT_YUV440P: i32 = 31;
    pub const AV_PIX_FMT_YUV444P: i32 = 5;
    pub const AV_PIX_FMT_YUV444P10BE: i32 = 67;
    pub const AV_PIX_FMT_YUV444P10LE: i32 = 68;
    pub const AV_PIX_FMT_YUV444P12BE: i32 = 130;
    pub const AV_PIX_FMT_YUV444P12LE: i32 = 131;
    pub const AV_PIX_FMT_YUV444P14BE: i32 = 132;
    pub const AV_PIX_FMT_YUV444P14LE: i32 = 133;
    pub const AV_PIX_FMT_YUV444P16BE: i32 = 50;
    pub const AV_PIX_FMT_YUV444P16LE: i32 = 49;
    pub const AV_PIX_FMT_YUV444P9BE: i32 = 65;
    pub const AV_PIX_FMT_YUV444P9LE: i32 = 66;
    pub const AV_PIX_FMT_YUVA420P: i32 = 33;
    pub const AV_PIX_FMT_YUVA420P10BE: i32 = 86;
    pub const AV_PIX_FMT_YUVA420P10LE: i32 = 87;
    pub const AV_PIX_FMT_YUVA420P16BE: i32 = 92;
    pub const AV_PIX_FMT_YUVA420P16LE: i32 = 93;
    pub const AV_PIX_FMT_YUVA420P9BE: i32 = 80;
    pub const AV_PIX_FMT_YUVA420P9LE: i32 = 81;
    pub const AV_PIX_FMT_YUVA422P: i32 = 78;
    pub const AV_PIX_FMT_YUVA422P10BE: i32 = 88;
    pub const AV_PIX_FMT_YUVA422P10LE: i32 = 89;
    pub const AV_PIX_FMT_YUVA422P12BE: i32 = 184;
    pub const AV_PIX_FMT_YUVA422P12LE: i32 = 185;
    pub const AV_PIX_FMT_YUVA422P16BE: i32 = 94;
    pub const AV_PIX_FMT_YUVA422P16LE: i32 = 95;
    pub const AV_PIX_FMT_YUVA422P9BE: i32 = 82;
    pub const AV_PIX_FMT_YUVA422P9LE: i32 = 83;
    pub const AV_PIX_FMT_YUVA444P: i32 = 79;
    pub const AV_PIX_FMT_YUVA444P10BE: i32 = 90;
    pub const AV_PIX_FMT_YUVA444P10LE: i32 = 91;
    pub const AV_PIX_FMT_YUVA444P12BE: i32 = 186;
    pub const AV_PIX_FMT_YUVA444P12LE: i32 = 187;
    pub const AV_PIX_FMT_YUVA444P16BE: i32 = 96;
    pub const AV_PIX_FMT_YUVA444P16LE: i32 = 97;
    pub const AV_PIX_FMT_YUVA444P9BE: i32 = 84;
    pub const AV_PIX_FMT_YUVA444P9LE: i32 = 85;
    pub const AV_PIX_FMT_YUVJ420P: i32 = 12;
    pub const AV_PIX_FMT_YUVJ422P: i32 = 13;
    pub const AV_PIX_FMT_YUVJ440P: i32 = 32;
    pub const AV_PIX_FMT_YUVJ444P: i32 = 14;
    pub const AV_PIX_FMT_YUYV422: i32 = 1;
    pub const AV_PIX_FMT_YVYU422: i32 = 108;
}

/// `PixelFormatTag` (`raw.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelFormatTag {
    pub pix_fmt: i32,
    pub fourcc: u32,
}

/// `PIX_FMT_LIST_RAW` (`raw.h`).
pub const PIX_FMT_LIST_RAW: i32 = 0;
/// `PIX_FMT_LIST_AVI`.
pub const PIX_FMT_LIST_AVI: i32 = 1;
/// `PIX_FMT_LIST_MOV`.
pub const PIX_FMT_LIST_MOV: i32 = 2;

/// `raw_pix_fmt_tags[]` (`raw_pix_fmt_tags.h`), terminated by
/// `{ AV_PIX_FMT_NONE, 0 }`.
#[rustfmt::skip]
pub static RAW_PIX_FMT_TAGS: &[PixelFormatTag] = &[
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P, fourcc: mktag(b'I', b'4', b'2', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P, fourcc: mktag(b'I', b'Y', b'U', b'V') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P, fourcc: mktag(b'y', b'v', b'1', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P, fourcc: mktag(b'Y', b'V', b'1', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV410P, fourcc: mktag(b'Y', b'U', b'V', b'9') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV410P, fourcc: mktag(b'Y', b'V', b'U', b'9') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV411P, fourcc: mktag(b'Y', b'4', b'1', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P, fourcc: mktag(b'Y', b'4', b'2', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P, fourcc: mktag(b'P', b'4', b'2', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P, fourcc: mktag(b'Y', b'V', b'1', b'6') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ420P, fourcc: mktag(b'I', b'4', b'2', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ420P, fourcc: mktag(b'I', b'Y', b'U', b'V') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ420P, fourcc: mktag(b'Y', b'V', b'1', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ422P, fourcc: mktag(b'Y', b'4', b'2', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ422P, fourcc: mktag(b'P', b'4', b'2', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY8, fourcc: mktag(b'Y', b'8', b'0', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY8, fourcc: mktag(b'Y', b'8', b' ', b' ') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'Y', b'U', b'Y', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'Y', b'4', b'2', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'V', b'4', b'2', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'V', b'Y', b'U', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'Y', b'U', b'N', b'V') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'Y', b'U', b'Y', b'V') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YVYU422, fourcc: mktag(b'Y', b'V', b'Y', b'U') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'U', b'Y', b'V', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'H', b'D', b'Y', b'C') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'U', b'Y', b'N', b'V') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'U', b'Y', b'N', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'u', b'y', b'v', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'2', b'V', b'u', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'A', b'V', b'R', b'n') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'A', b'V', b'1', b'x') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'A', b'V', b'u', b'p') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'V', b'D', b'T', b'Z') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'a', b'u', b'v', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'c', b'y', b'u', b'v') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYYVYY411, fourcc: mktag(b'Y', b'4', b'1', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY8, fourcc: mktag(b'G', b'R', b'E', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_NV12, fourcc: mktag(b'N', b'V', b'1', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_NV21, fourcc: mktag(b'N', b'V', b'2', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_VUYA, fourcc: mktag(b'A', b'Y', b'U', b'V') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_XV30LE, fourcc: mktag(b'Y', b'4', b'1', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_XV48LE, fourcc: mktag(b'Y', b'4', b'1', b'6') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_Y210LE, fourcc: mktag(b'Y', b'2', b'1', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_Y216LE, fourcc: mktag(b'Y', b'2', b'1', b'6') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB555LE, fourcc: mktag(b'R', b'G', b'B', 15) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR555LE, fourcc: mktag(b'B', b'G', b'R', 15) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB565LE, fourcc: mktag(b'R', b'G', b'B', 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR565LE, fourcc: mktag(b'B', b'G', b'R', 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB555BE, fourcc: mktag(15, b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR555BE, fourcc: mktag(15, b'R', b'G', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB565BE, fourcc: mktag(16, b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR565BE, fourcc: mktag(16, b'R', b'G', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB444LE, fourcc: mktag(b'R', b'G', b'B', 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR444LE, fourcc: mktag(b'B', b'G', b'R', 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB444BE, fourcc: mktag(12, b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR444BE, fourcc: mktag(12, b'R', b'G', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGBA64LE, fourcc: mktag(b'R', b'B', b'A', 64) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGRA64LE, fourcc: mktag(b'B', b'R', b'A', 64) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGBA64BE, fourcc: mktag(64, b'R', b'B', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGRA64BE, fourcc: mktag(64, b'B', b'R', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGBA, fourcc: mktag(b'R', b'G', b'B', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB0, fourcc: mktag(b'R', b'G', b'B', 0) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGRA, fourcc: mktag(b'B', b'G', b'R', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR0, fourcc: mktag(b'B', b'G', b'R', 0) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_ABGR, fourcc: mktag(b'A', b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_0BGR, fourcc: mktag(0, b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_ARGB, fourcc: mktag(b'A', b'R', b'G', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_0RGB, fourcc: mktag(0, b'R', b'G', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB24, fourcc: mktag(b'R', b'G', b'B', 24) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR24, fourcc: mktag(b'B', b'G', b'R', 24) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV411P, fourcc: mktag(b'4', b'1', b'1', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P, fourcc: mktag(b'4', b'2', b'2', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ422P, fourcc: mktag(b'4', b'2', b'2', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV440P, fourcc: mktag(b'4', b'4', b'0', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ440P, fourcc: mktag(b'4', b'4', b'0', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P, fourcc: mktag(b'4', b'4', b'4', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ444P, fourcc: mktag(b'4', b'4', b'4', b'P') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_MONOWHITE, fourcc: mktag(b'B', b'1', b'W', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_MONOBLACK, fourcc: mktag(b'B', b'0', b'W', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR8, fourcc: mktag(b'B', b'G', b'R', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB8, fourcc: mktag(b'R', b'G', b'B', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR4, fourcc: mktag(b'B', b'G', b'R', 4) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB4, fourcc: mktag(b'R', b'G', b'B', 4) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB4_BYTE, fourcc: mktag(b'B', b'4', b'B', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR4_BYTE, fourcc: mktag(b'R', b'4', b'B', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB48LE, fourcc: mktag(b'R', b'G', b'B', 48) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB48BE, fourcc: mktag(48, b'R', b'G', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR48LE, fourcc: mktag(b'B', b'G', b'R', 48) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR48BE, fourcc: mktag(48, b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY9LE, fourcc: mktag(b'Y', b'1', 0, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY9BE, fourcc: mktag(9, 0, b'1', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY10LE, fourcc: mktag(b'Y', b'1', 0, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY10BE, fourcc: mktag(10, 0, b'1', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY12LE, fourcc: mktag(b'Y', b'1', 0, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY12BE, fourcc: mktag(12, 0, b'1', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY14LE, fourcc: mktag(b'Y', b'1', 0, 14) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY14BE, fourcc: mktag(14, 0, b'1', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY16LE, fourcc: mktag(b'Y', b'1', 0, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY16BE, fourcc: mktag(16, 0, b'1', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P9LE, fourcc: mktag(b'Y', b'3', 11, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P9BE, fourcc: mktag(9, 11, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P9LE, fourcc: mktag(b'Y', b'3', 10, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P9BE, fourcc: mktag(9, 10, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P9LE, fourcc: mktag(b'Y', b'3', 0, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P9BE, fourcc: mktag(9, 0, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P10LE, fourcc: mktag(b'Y', b'3', 11, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P10BE, fourcc: mktag(10, 11, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P10LE, fourcc: mktag(b'Y', b'3', 10, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P10BE, fourcc: mktag(10, 10, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P10LE, fourcc: mktag(b'Y', b'3', 0, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P10BE, fourcc: mktag(10, 0, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P12LE, fourcc: mktag(b'Y', b'3', 11, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P12BE, fourcc: mktag(12, 11, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P12LE, fourcc: mktag(b'Y', b'3', 10, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P12BE, fourcc: mktag(12, 10, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P12LE, fourcc: mktag(b'Y', b'3', 0, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P12BE, fourcc: mktag(12, 0, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P14LE, fourcc: mktag(b'Y', b'3', 11, 14) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P14BE, fourcc: mktag(14, 11, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P14LE, fourcc: mktag(b'Y', b'3', 10, 14) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P14BE, fourcc: mktag(14, 10, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P14LE, fourcc: mktag(b'Y', b'3', 0, 14) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P14BE, fourcc: mktag(14, 0, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P16LE, fourcc: mktag(b'Y', b'3', 11, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P16BE, fourcc: mktag(16, 11, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P16LE, fourcc: mktag(b'Y', b'3', 10, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P16BE, fourcc: mktag(16, 10, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P16LE, fourcc: mktag(b'Y', b'3', 0, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P16BE, fourcc: mktag(16, 0, b'3', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P, fourcc: mktag(b'Y', b'4', 11, 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P, fourcc: mktag(b'Y', b'4', 10, 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P, fourcc: mktag(b'Y', b'4', 0, 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YA8, fourcc: mktag(b'Y', b'2', 0, 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_PAL8, fourcc: mktag(b'P', b'A', b'L', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P9LE, fourcc: mktag(b'Y', b'4', 11, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P9BE, fourcc: mktag(9, 11, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P9LE, fourcc: mktag(b'Y', b'4', 10, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P9BE, fourcc: mktag(9, 10, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P9LE, fourcc: mktag(b'Y', b'4', 0, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P9BE, fourcc: mktag(9, 0, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P10LE, fourcc: mktag(b'Y', b'4', 11, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P10BE, fourcc: mktag(10, 11, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P10LE, fourcc: mktag(b'Y', b'4', 10, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P10BE, fourcc: mktag(10, 10, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P10LE, fourcc: mktag(b'Y', b'4', 0, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P10BE, fourcc: mktag(10, 0, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P12LE, fourcc: mktag(b'Y', b'4', 10, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P12BE, fourcc: mktag(12, 10, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P12LE, fourcc: mktag(b'Y', b'4', 0, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P12BE, fourcc: mktag(12, 0, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P16LE, fourcc: mktag(b'Y', b'4', 11, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P16BE, fourcc: mktag(16, 11, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P16LE, fourcc: mktag(b'Y', b'4', 10, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P16BE, fourcc: mktag(16, 10, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P16LE, fourcc: mktag(b'Y', b'4', 0, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P16BE, fourcc: mktag(16, 0, b'4', b'Y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP, fourcc: mktag(b'G', b'3', 00, 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP9LE, fourcc: mktag(b'G', b'3', 00, 9) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP9BE, fourcc: mktag(9, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP10LE, fourcc: mktag(b'G', b'3', 00, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP10BE, fourcc: mktag(10, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP12LE, fourcc: mktag(b'G', b'3', 00, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP12BE, fourcc: mktag(12, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP14LE, fourcc: mktag(b'G', b'3', 00, 14) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP14BE, fourcc: mktag(14, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP16LE, fourcc: mktag(b'G', b'3', 00, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRP16BE, fourcc: mktag(16, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRPF16LE, fourcc: mktag(b'G', b'3', 00, 17) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRPF16BE, fourcc: mktag(17, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRPF32LE, fourcc: mktag(b'G', b'3', 00, 33) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRPF32BE, fourcc: mktag(33, 00, b'3', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP, fourcc: mktag(b'G', b'4', 00, 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP10LE, fourcc: mktag(b'G', b'4', 00, 10) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP10BE, fourcc: mktag(10, 00, b'4', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP12LE, fourcc: mktag(b'G', b'4', 00, 12) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP12BE, fourcc: mktag(12, 00, b'4', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP14LE, fourcc: mktag(b'G', b'4', 00, 14) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP14BE, fourcc: mktag(14, 00, b'4', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP16LE, fourcc: mktag(b'G', b'4', 00, 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAP16BE, fourcc: mktag(16, 00, b'4', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAPF16LE, fourcc: mktag(b'G', b'4', 00, 17) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAPF16BE, fourcc: mktag(17, 00, b'4', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAPF32LE, fourcc: mktag(b'G', b'4', 00, 33) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GBRAPF32BE, fourcc: mktag(33, 00, b'4', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_XYZ12LE, fourcc: mktag(b'X', b'Y', b'Z', 36) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_XYZ12BE, fourcc: mktag(36, b'Z', b'Y', b'X') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_BGGR8, fourcc: mktag(0xBA, b'B', b'G', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_BGGR16LE, fourcc: mktag(0xBA, b'B', b'G', 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_BGGR16BE, fourcc: mktag(16, b'G', b'B', 0xBA) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_RGGB8, fourcc: mktag(0xBA, b'R', b'G', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_RGGB16LE, fourcc: mktag(0xBA, b'R', b'G', 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_RGGB16BE, fourcc: mktag(16, b'G', b'R', 0xBA) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_GBRG8, fourcc: mktag(0xBA, b'G', b'B', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_GBRG16LE, fourcc: mktag(0xBA, b'G', b'B', 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_GBRG16BE, fourcc: mktag(16, b'B', b'G', 0xBA) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_GRBG8, fourcc: mktag(0xBA, b'G', b'R', 8) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_GRBG16LE, fourcc: mktag(0xBA, b'G', b'R', 16) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_GRBG16BE, fourcc: mktag(16, b'R', b'G', 0xBA) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P, fourcc: mktag(b'R', b'4', b'2', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV411P, fourcc: mktag(b'R', b'4', b'1', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'2', b'v', b'u', b'y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'2', b'V', b'u', b'y') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'A', b'V', b'U', b'I') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVY422, fourcc: mktag(b'b', b'x', b'y', b'v') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'y', b'u', b'v', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'y', b'u', b'v', b's') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUYV422, fourcc: mktag(b'D', b'V', b'O', b'O') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_VYU444, fourcc: mktag(b'v', b'3', b'0', b'8') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_UYVA, fourcc: mktag(b'v', b'4', b'0', b'8') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_V30XLE, fourcc: mktag(b'v', b'4', b'1', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_AYUV, fourcc: mktag(b'y', b'4', b'0', b'8') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB555LE, fourcc: mktag(b'L', b'5', b'5', b'5') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB565LE, fourcc: mktag(b'L', b'5', b'6', b'5') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB565BE, fourcc: mktag(b'B', b'5', b'6', b'5') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR24, fourcc: mktag(b'2', b'4', b'B', b'G') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR24, fourcc: mktag(b'b', b'x', b'b', b'g') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGRA, fourcc: mktag(b'B', b'G', b'R', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGBA, fourcc: mktag(b'R', b'G', b'B', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB24, fourcc: mktag(b'b', b'x', b'r', b'g') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_ABGR, fourcc: mktag(b'A', b'B', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_GRAY16BE, fourcc: mktag(b'b', b'1', b'6', b'g') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB48BE, fourcc: mktag(b'b', b'4', b'8', b'r') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGBA64BE, fourcc: mktag(b'b', b'6', b'4', b'a') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BAYER_RGGB16BE, fourcc: mktag(b'B', b'G', b'G', b'R') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV410P, fourcc: mktag(b'I', b'4', b'1', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV411P, fourcc: mktag(b'I', b'4', b'1', b'1') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P, fourcc: mktag(b'I', b'4', b'2', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV440P, fourcc: mktag(b'I', b'4', b'4', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P, fourcc: mktag(b'I', b'4', b'4', b'4') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ420P, fourcc: mktag(b'J', b'4', b'2', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ422P, fourcc: mktag(b'J', b'4', b'2', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ440P, fourcc: mktag(b'J', b'4', b'4', b'0') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVJ444P, fourcc: mktag(b'J', b'4', b'4', b'4') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA444P, fourcc: mktag(b'Y', b'U', b'V', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA420P, fourcc: mktag(b'I', b'4', b'0', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUVA422P, fourcc: mktag(b'I', b'4', b'2', b'A') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB8, fourcc: mktag(b'R', b'G', b'B', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB555LE, fourcc: mktag(b'R', b'V', b'1', b'5') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB565LE, fourcc: mktag(b'R', b'V', b'1', b'6') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR24, fourcc: mktag(b'R', b'V', b'2', b'4') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_BGR0, fourcc: mktag(b'R', b'V', b'3', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGBA, fourcc: mktag(b'A', b'V', b'3', b'2') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P9LE, fourcc: mktag(b'I', b'0', b'9', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P9BE, fourcc: mktag(b'I', b'0', b'9', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P9LE, fourcc: mktag(b'I', b'2', b'9', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P9BE, fourcc: mktag(b'I', b'2', b'9', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P9LE, fourcc: mktag(b'I', b'4', b'9', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P9BE, fourcc: mktag(b'I', b'4', b'9', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P10LE, fourcc: mktag(b'I', b'0', b'A', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P10BE, fourcc: mktag(b'I', b'0', b'A', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P10LE, fourcc: mktag(b'I', b'2', b'A', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P10BE, fourcc: mktag(b'I', b'2', b'A', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P10LE, fourcc: mktag(b'I', b'4', b'A', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P10BE, fourcc: mktag(b'I', b'4', b'A', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P12LE, fourcc: mktag(b'I', b'0', b'C', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P12BE, fourcc: mktag(b'I', b'0', b'C', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P12LE, fourcc: mktag(b'I', b'2', b'C', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV422P12BE, fourcc: mktag(b'I', b'2', b'C', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P12LE, fourcc: mktag(b'I', b'4', b'C', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P12BE, fourcc: mktag(b'I', b'4', b'C', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P16LE, fourcc: mktag(b'I', b'0', b'F', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV420P16BE, fourcc: mktag(b'I', b'0', b'F', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P16LE, fourcc: mktag(b'I', b'4', b'F', b'L') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P16BE, fourcc: mktag(b'I', b'4', b'F', b'B') },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_RGB565LE, fourcc: mktag(3, 0, 0, 0) },
    PixelFormatTag { pix_fmt: pix::AV_PIX_FMT_YUV444P, fourcc: mktag(b'Y', b'V', b'2', b'4') },
    PixelFormatTag {
        pix_fmt: AV_PIX_FMT_NONE,
        fourcc: 0,
    },
];

/// `pix_fmt_bps_avi[]` (`raw.c`).
pub static PIX_FMT_BPS_AVI: &[PixelFormatTag] = &[
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 1,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 2,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 4,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 8,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_RGB444LE,
        fourcc: 12,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_RGB555LE,
        fourcc: 15,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_RGB555LE,
        fourcc: 16,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_BGR24,
        fourcc: 24,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_BGRA,
        fourcc: 32,
    },
    PixelFormatTag {
        pix_fmt: AV_PIX_FMT_NONE,
        fourcc: 0,
    },
];

/// `pix_fmt_bps_mov[]` (`raw.c`).
pub static PIX_FMT_BPS_MOV: &[PixelFormatTag] = &[
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 1,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 2,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 4,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 8,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_RGB555BE,
        fourcc: 16,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_RGB24,
        fourcc: 24,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_ARGB,
        fourcc: 32,
    },
    PixelFormatTag {
        pix_fmt: pix::AV_PIX_FMT_PAL8,
        fourcc: 33,
    },
    PixelFormatTag {
        pix_fmt: AV_PIX_FMT_NONE,
        fourcc: 0,
    },
];

/// `avcodec_pix_fmt_to_codec_tag()`: the first fourcc of a pixel format, or 0.
#[must_use]
pub fn avcodec_pix_fmt_to_codec_tag(fmt: i32) -> u32 {
    for tag in RAW_PIX_FMT_TAGS {
        if tag.pix_fmt < 0 {
            break;
        }
        if tag.pix_fmt == fmt {
            return tag.fourcc;
        }
    }
    0
}

/// `find_pix_fmt()`: first pixel format with this fourcc, else
/// [`AV_PIX_FMT_NONE`].
fn find_pix_fmt(tags: &[PixelFormatTag], fourcc: u32) -> i32 {
    for tag in tags {
        if tag.pix_fmt == AV_PIX_FMT_NONE {
            break;
        }
        if tag.fourcc == fourcc {
            return tag.pix_fmt;
        }
    }
    AV_PIX_FMT_NONE
}

/// `avpriv_pix_fmt_find()`: look a fourcc up in one of the three tag lists.
#[must_use]
pub fn avpriv_pix_fmt_find(list: i32, fourcc: u32) -> i32 {
    let tags = match list {
        PIX_FMT_LIST_RAW => RAW_PIX_FMT_TAGS,
        PIX_FMT_LIST_AVI => PIX_FMT_BPS_AVI,
        PIX_FMT_LIST_MOV => PIX_FMT_BPS_MOV,
        // C has no default branch (undefined behaviour).
        _ => return AV_PIX_FMT_NONE,
    };
    find_pix_fmt(tags, fourcc)
}
