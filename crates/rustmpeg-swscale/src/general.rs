//! General scaler graph: the scalar C core of `libswscale/{swscale,slice,
//! hscale,vscale,input,output}.c` wired in the same order as upstream's
//! filter descriptors.
//!
//! Functional model of the C graph (single full-frame slice, no threading):
//! 1. input conversion (`lum_convert`/`chr_convert`) to 15/19-bit lines,
//! 2. horizontal scaling (`hScale*_c` / fast bilinear),
//! 3. vertical scaling fused with output conversion (`yuv2plane*`,
//!    `yuv2packed*`), applying range conversion where configured.

use crate::filter::{get_local_pos, init_filter, Filter};
use crate::fmt;
use crate::fmt::desc;
use crate::hscale;
use crate::scale::{SWS_BICUBIC, SWS_FAST_BILINEAR};
use crate::sws::{PlaneBufs, Sws, SwsError};
use crate::unscaled::{
    Rgb2YuvTable, BU_IDX, BV_IDX, GU_IDX, GV_IDX, RU_IDX, RV_IDX, RGB2YUV_SHIFT, RY_IDX, GY_IDX,
    BY_IDX,
};
use crate::yuv2rgb::{
    Yuv2RgbTables, DITHER_2X2_4, DITHER_2X2_8, DITHER_4X4_16, DITHER_8X8_32, DITHER_8X8_73,
    YUVRGB_TABLE_HEADROOM,
};
use rustmpeg_util::char::{av_clip_int16, av_clip_uint8};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::AVFrame;

/// `ff_dither_8x8_128` (swscale.c).
pub const DITHER_8X8_128: [[u8; 8]; 9] = [
    [36, 68, 60, 92, 34, 66, 58, 90],
    [100, 4, 124, 28, 98, 2, 122, 26],
    [52, 84, 44, 76, 50, 82, 42, 74],
    [116, 20, 108, 12, 114, 18, 106, 10],
    [32, 64, 56, 88, 38, 70, 62, 94],
    [96, 0, 120, 24, 102, 6, 126, 30],
    [48, 80, 40, 72, 54, 86, 46, 78],
    [112, 16, 104, 8, 118, 22, 110, 14],
    [36, 68, 60, 92, 34, 66, 58, 90],
];

/// `sws_pb_64` (neutral dither for 8-bit sources).
pub const PB_64: [u8; 8] = [64; 8];

/// `ff_dither_8x8_220` (output.c): ordered dither used by the `yuv2mono_*`
/// writers.
pub const DITHER_8X8_220: [[u8; 8]; 9] = [
    [117, 62, 158, 103, 113, 58, 155, 100],
    [34, 199, 21, 186, 31, 196, 17, 182],
    [144, 89, 131, 76, 141, 86, 127, 72],
    [0, 165, 41, 206, 10, 175, 52, 217],
    [110, 55, 151, 96, 120, 65, 162, 107],
    [28, 193, 14, 179, 38, 203, 24, 189],
    [138, 83, 124, 69, 148, 93, 134, 79],
    [7, 172, 48, 213, 3, 168, 45, 210],
    [117, 62, 158, 103, 113, 58, 155, 100],
];

/// Read the `i`-th pair of a line, clamping the second sample for odd widths
/// (upstream reads uninitialized padding there).
fn pair_at(line: &[i32], i: usize) -> (i32, i32) {
    let a = line[2 * i];
    let b = line.get(2 * i + 1).copied().unwrap_or(a);
    (a, b)
}

/// Read a possibly out-of-row sample, clamping to the last valid one (upstream's
/// padded rows make the out-of-range reads deterministic only inside FFmpeg).
fn line_at(line: &[i32], idx: usize) -> i32 {
    line.get(idx)
        .copied()
        .unwrap_or_else(|| line.last().copied().unwrap_or(0))
}

#[derive(Debug, Clone, Copy)]
pub struct RangeConv {
    pub coeff: u32,
    pub offset: i64,
}

/// `solve_range_convert` + `init_range_convert_constants`.
fn init_range_convert(src_range: bool, dst_range: bool, dst_bpc: i32) -> (RangeConv, RangeConv) {
    let _ = dst_range;
    let bit_depth = if dst_bpc != 0 { dst_bpc.min(16) } else { 8 };
    let src_bits = if bit_depth <= 14 { 15 } else { 19 };
    let src_shift = src_bits - bit_depth;
    let mult_shift = if bit_depth <= 14 { 14 } else { 18 };
    let mpeg_min = 16u16 << (bit_depth - 8);
    let mpeg_max_lum = 235u16 << (bit_depth - 8);
    let mpeg_max_chr = 240u16 << (bit_depth - 8);
    let jpeg_max = ((1u32 << bit_depth) - 1) as u16;
    let (src_min, src_max_lum, src_max_chr, dst_min, dst_max_lum, dst_max_chr);
    if src_range {
        src_min = 0;
        src_max_lum = jpeg_max;
        src_max_chr = jpeg_max;
        dst_min = mpeg_min;
        dst_max_lum = mpeg_max_lum;
        dst_max_chr = mpeg_max_chr;
    } else {
        src_min = mpeg_min;
        src_max_lum = mpeg_max_lum;
        src_max_chr = mpeg_max_chr;
        dst_min = 0;
        dst_max_lum = jpeg_max;
        dst_max_chr = jpeg_max;
    }
    let solve = |src_max: u16, dst_max: u16| -> RangeConv {
        let src_r = (src_max - src_min) as u16;
        let dst_r = (dst_max - dst_min) as u16;
        let total_shift = mult_shift + src_shift;
        let coeff = ((((dst_r as u64) << total_shift) / src_r as u64) + (1 << src_shift) - 1)
            >> src_shift;
        let offset = ((dst_max as i64) << total_shift)
            - ((src_max as i64) << src_shift) * coeff as i64
            + (1u32 << (mult_shift - 1)) as i64;
        RangeConv {
            coeff: coeff as u32,
            offset,
        }
    };
    (solve(src_max_lum, dst_max_lum), solve(src_max_chr, dst_max_chr))
}

/// Storage of planar RGB(A) source samples, selecting the `readLumPlanar` /
/// `readChrPlanar` / `readAlpPlanar` reader upstream installs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanarRgbIn {
    /// 8-bit unsigned samples (`planar_rgb_to_y/_uv/_a`).
    U8,
    /// 16-bit words holding `bpc` significant bits (`planar_rgb16_s16_to_*`);
    /// `rdpx_shift` is 16 for the plain formats and `bpc` for the MSB
    /// variants (`planar_rgb16_s10/s12_to_*`).
    U16 { bpc: i32, rdpx_shift: i32 },
    /// 32-bit float samples (`planar_rgbf32_to_*`).
    F32,
    /// Half-float samples (`planar_rgbf16_to_*`, converted with
    /// `half2float` before the same float rounding as F32).
    F16,
}

impl PlanarRgbIn {
    /// Depth handed to the 16-bit hscale kernels. Float samples are
    /// processed like uint16 ones (upstream's float override of the shift).
    #[inline]
    fn hscale_depth(self) -> i32 {
        match self {
            Self::U8 => 8,
            Self::U16 { bpc, .. } => bpc,
            Self::F32 | Self::F16 => 16,
        }
    }
}

/// `half2float` (libavutil/half2float.h) with the tables built by
/// `ff_init_half2float_tables` (libavutil/half2float.c), folded into the
/// equivalent bit operations. The tables encode IEEE 754 binary16 -> binary32
/// exactly, including subnormals and NaN payloads.
fn half_to_float(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // convertmantissa(): normalize the subnormal.
            let mut m = mant << 13;
            let mut e: i32 = 0;
            while m & 0x0080_0000 == 0 {
                e -= 0x0080_0000;
                m <<= 1;
            }
            m &= !0x0080_0000;
            e += 0x3880_0000;
            sign | (m | e as u32)
        }
    } else if exp == 31 {
        if mant == 0 {
            // mantissatable[2048] + exponenttable[31] = +inf.
            sign | 0x7f80_0000
        } else {
            // NaN: quiet bit set, payload in the high mantissa bits.
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Classify a planar RGB(A) source format, or `None` when there is no ported
/// reader for it (32-bit integer GBRP).
fn planar_rgb_in_kind(fmt: i32) -> Option<PlanarRgbIn> {
    // The shared descriptor table is missing the FLOAT flag on some F32/F16
    // entries, so the float formats are matched by id (upstream's
    // `readLumPlanar` switch).
    if matches!(
        fmt,
        fmt::AV_PIX_FMT_GBRPF32LE
            | fmt::AV_PIX_FMT_GBRPF32BE
            | fmt::AV_PIX_FMT_GBRAPF32LE
            | fmt::AV_PIX_FMT_GBRAPF32BE
    ) {
        return Some(PlanarRgbIn::F32);
    }
    if matches!(
        fmt,
        fmt::AV_PIX_FMT_GBRPF16LE
            | fmt::AV_PIX_FMT_GBRPF16BE
            | fmt::AV_PIX_FMT_GBRAPF16LE
            | fmt::AV_PIX_FMT_GBRAPF16BE
    ) {
        return Some(PlanarRgbIn::F16);
    }
    if fmt::depth(fmt) == 8 {
        return Some(PlanarRgbIn::U8);
    }
    // Integer 9-16-bit planar RGB(A), including the MSB variants.
    if fmt::is_planar_rgb16(fmt)
        || matches!(
            fmt,
            fmt::AV_PIX_FMT_GBRP10MSBLE
                | fmt::AV_PIX_FMT_GBRP10MSBBE
                | fmt::AV_PIX_FMT_GBRP12MSBLE
                | fmt::AV_PIX_FMT_GBRP12MSBBE
        )
    {
        let depth = fmt::depth(fmt);
        let rdpx_shift = if fmt::is_data_in_high_bits(fmt) {
            depth
        } else {
            16
        };
        Some(PlanarRgbIn::U16 {
            bpc: depth,
            rdpx_shift,
        })
    } else {
        None
    }
}

/// Raw line produced by an input conversion function that writes 8-bit or
/// 16-bit samples.
#[derive(Debug, Clone)]
enum InputLine {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// Packed YUV inputs of `input.c` (`read_ayuv_*`, `read_vuyx_*`,
/// `read_uyva_*`, `read_*v30*`, `read_xv36*`, `ayuv64_*`, `y21xle_wrapper`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedYuvIn {
    Ayuv,
    Vuya,
    Vuyx,
    Uyva,
    Y210Le,
    Y212Le,
    Y216Le,
    Xv30Le,
    V30xLe,
    Xv36Le,
    Xv36Be,
    Xv48Le,
    Xv48Be,
    Ayuv64Le,
    Ayuv64Be,
}

impl PackedYuvIn {
    pub fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            fmt::AV_PIX_FMT_AYUV => Some(Self::Ayuv),
            fmt::AV_PIX_FMT_VUYA => Some(Self::Vuya),
            fmt::AV_PIX_FMT_VUYX => Some(Self::Vuyx),
            fmt::AV_PIX_FMT_UYVA => Some(Self::Uyva),
            fmt::AV_PIX_FMT_Y210LE => Some(Self::Y210Le),
            fmt::AV_PIX_FMT_Y212LE => Some(Self::Y212Le),
            fmt::AV_PIX_FMT_Y216LE => Some(Self::Y216Le),
            fmt::AV_PIX_FMT_XV30LE => Some(Self::Xv30Le),
            fmt::AV_PIX_FMT_V30XLE => Some(Self::V30xLe),
            fmt::AV_PIX_FMT_XV36LE => Some(Self::Xv36Le),
            fmt::AV_PIX_FMT_XV36BE => Some(Self::Xv36Be),
            fmt::AV_PIX_FMT_XV48LE => Some(Self::Xv48Le),
            fmt::AV_PIX_FMT_XV48BE => Some(Self::Xv48Be),
            fmt::AV_PIX_FMT_AYUV64LE => Some(Self::Ayuv64Le),
            fmt::AV_PIX_FMT_AYUV64BE => Some(Self::Ayuv64Be),
            _ => None,
        }
    }

    /// Component bit depth (`comp[0].depth` upstream, also `srcBpc` since
    /// these are not RGB formats).
    fn depth(self) -> i32 {
        match self {
            Self::Ayuv | Self::Vuya | Self::Vuyx | Self::Uyva => 8,
            Self::Y210Le | Self::Xv30Le | Self::V30xLe => 10,
            Self::Y212Le | Self::Xv36Le | Self::Xv36Be => 12,
            Self::Y216Le | Self::Xv48Le | Self::Xv48Be | Self::Ayuv64Le | Self::Ayuv64Be => 16,
        }
    }

    /// `lumToYV12` of `ff_sws_init_input_funcs`.
    fn read_y(self, data: &[u8], width: i32) -> InputLine {
        let n = width as usize;
        match self {
            Self::Ayuv | Self::Uyva => InputLine::U8((0..n).map(|i| data[4 * i + 1]).collect()),
            Self::Vuya | Self::Vuyx => {
                InputLine::U8((0..n).map(|i| data[4 * i + 2]).collect())
            }
            Self::Ayuv64Le => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i + 1, false))
                    .collect(),
            ),
            Self::Ayuv64Be => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i + 1, true))
                    .collect(),
            ),
            Self::Xv48Le => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i + 1, false))
                    .collect(),
            ),
            Self::Xv48Be => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i + 1, true))
                    .collect(),
            ),
            Self::Xv36Le => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i + 1, false) >> 4)
                    .collect(),
            ),
            Self::Xv36Be => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i + 1, true) >> 4)
                    .collect(),
            ),
            Self::Xv30Le => InputLine::U16(
                (0..n)
                    .map(|i| ((read_u32_le_at(data, i) >> 10) & 0x3FF) as u16)
                    .collect(),
            ),
            Self::V30xLe => InputLine::U16(
                (0..n)
                    .map(|i| ((read_u32_le_at(data, i) >> 12) & 0x3FF) as u16)
                    .collect(),
            ),
            Self::Y210Le => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 2 * i, false) >> 6)
                    .collect(),
            ),
            Self::Y212Le => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 2 * i, false) >> 4)
                    .collect(),
            ),
            Self::Y216Le => InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 2 * i, false))
                    .collect(),
            ),
        }
    }

    /// `chrToYV12` of `ff_sws_init_input_funcs`.
    fn read_uv(self, data: &[u8], width: i32) -> (InputLine, InputLine) {
        let n = width as usize;
        match self {
            Self::Ayuv => (
                InputLine::U8((0..n).map(|i| data[4 * i + 2]).collect()),
                InputLine::U8((0..n).map(|i| data[4 * i + 3]).collect()),
            ),
            Self::Vuya | Self::Vuyx => (
                InputLine::U8((0..n).map(|i| data[4 * i + 1]).collect()),
                InputLine::U8((0..n).map(|i| data[4 * i]).collect()),
            ),
            Self::Uyva => (
                InputLine::U8((0..n).map(|i| data[4 * i]).collect()),
                InputLine::U8((0..n).map(|i| data[4 * i + 2]).collect()),
            ),
            Self::Ayuv64Le | Self::Xv48Le => {
                let (u_off, v_off) = if self == Self::Ayuv64Le {
                    (2, 3)
                } else {
                    (0, 2)
                };
                (
                    InputLine::U16(
                        (0..n)
                            .map(|i| read_u16_at(data, 4 * i + u_off, false))
                            .collect(),
                    ),
                    InputLine::U16(
                        (0..n)
                            .map(|i| read_u16_at(data, 4 * i + v_off, false))
                            .collect(),
                    ),
                )
            }
            Self::Ayuv64Be | Self::Xv48Be => {
                let (u_off, v_off) = if self == Self::Ayuv64Be {
                    (2, 3)
                } else {
                    (0, 2)
                };
                (
                    InputLine::U16(
                        (0..n)
                            .map(|i| read_u16_at(data, 4 * i + u_off, true))
                            .collect(),
                    ),
                    InputLine::U16(
                        (0..n)
                            .map(|i| read_u16_at(data, 4 * i + v_off, true))
                            .collect(),
                    ),
                )
            }
            Self::Xv36Le => (
                InputLine::U16(
                    (0..n)
                        .map(|i| read_u16_at(data, 4 * i, false) >> 4)
                        .collect(),
                ),
                InputLine::U16(
                    (0..n)
                        .map(|i| read_u16_at(data, 4 * i + 2, false) >> 4)
                        .collect(),
                ),
            ),
            Self::Xv36Be => (
                InputLine::U16(
                    (0..n)
                        .map(|i| read_u16_at(data, 4 * i, true) >> 4)
                        .collect(),
                ),
                InputLine::U16(
                    (0..n)
                        .map(|i| read_u16_at(data, 4 * i + 2, true) >> 4)
                        .collect(),
                ),
            ),
            Self::Xv30Le => {
                let uv: Vec<u32> = (0..n).map(|i| read_u32_le_at(data, i)).collect();
                (
                    InputLine::U16(uv.iter().map(|&v| (v & 0x3FF) as u16).collect()),
                    InputLine::U16(uv.iter().map(|&v| ((v >> 20) & 0x3FF) as u16).collect()),
                )
            }
            Self::V30xLe => {
                let uv: Vec<u32> = (0..n).map(|i| read_u32_le_at(data, i)).collect();
                (
                    InputLine::U16(uv.iter().map(|&v| ((v >> 2) & 0x3FF) as u16).collect()),
                    InputLine::U16(uv.iter().map(|&v| ((v >> 22) & 0x3FF) as u16).collect()),
                )
            }
            Self::Y210Le | Self::Y212Le | Self::Y216Le => {
                let shift = match self {
                    Self::Y210Le => 6,
                    Self::Y212Le => 4,
                    _ => 0,
                };
                (
                    InputLine::U16(
                        (0..n)
                            .map(|i| read_u16_at(data, 4 * i + 1, false) >> shift)
                            .collect(),
                    ),
                    InputLine::U16(
                        (0..n)
                            .map(|i| read_u16_at(data, 4 * i + 3, false) >> shift)
                            .collect(),
                    ),
                )
            }
        }
    }

    /// `alpToYV12` of `ff_sws_init_input_funcs`, when an alpha reader exists
    /// and the source carries alpha.
    fn read_alpha(self, data: &[u8], width: i32) -> Option<InputLine> {
        let n = width as usize;
        match self {
            Self::Ayuv => Some(InputLine::U8((0..n).map(|i| data[4 * i]).collect())),
            Self::Vuya | Self::Uyva => {
                Some(InputLine::U8((0..n).map(|i| data[4 * i + 3]).collect()))
            }
            Self::Ayuv64Le => Some(InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i, false))
                    .collect(),
            )),
            Self::Ayuv64Be => Some(InputLine::U16(
                (0..n)
                    .map(|i| read_u16_at(data, 4 * i, true))
                    .collect(),
            )),
            _ => None,
        }
    }
}

/// Packed float RGB inputs of `input.c` (`rgbf32*`, `rgbf16*`, `rgbaf16*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedRgbFloatIn {
    RgbF32 { be: bool },
    RgbF16 { be: bool },
    RgbaF16 { be: bool },
}

impl PackedRgbFloatIn {
    fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            fmt::AV_PIX_FMT_RGBF32BE => Some(Self::RgbF32 { be: true }),
            fmt::AV_PIX_FMT_RGBF32LE => Some(Self::RgbF32 { be: false }),
            fmt::AV_PIX_FMT_RGBF16BE => Some(Self::RgbF16 { be: true }),
            fmt::AV_PIX_FMT_RGBF16LE => Some(Self::RgbF16 { be: false }),
            fmt::AV_PIX_FMT_RGBAF16BE => Some(Self::RgbaF16 { be: true }),
            fmt::AV_PIX_FMT_RGBAF16LE => Some(Self::RgbaF16 { be: false }),
            _ => None,
        }
    }

    fn components(self) -> usize {
        if matches!(self, Self::RgbaF16 { .. }) {
            4
        } else {
            3
        }
    }
}

/// Luma/alpha input conversion functions.
#[derive(Debug, Clone, Copy)]
pub enum LumIn {
    /// Planar YUV or gray: read native-depth samples directly.
    Passthrough,
    Rgb24,
    Bgr24,
    Rgb32(Rgb32Params),
    /// Packed YUYV422: Y at even bytes of plane 0.
    Yuyv422,
    /// Packed UYVY422: Y at odd bytes of plane 0.
    Uyvy422,
    /// Packed VYU444: Y at bytes 1,4,7,...
    Vyu444,
    /// 16-bit packed RGB (`rgb48`/`bgr48`/`rgba64`/`bgra64`): components are
    /// read as u16 (`rgb48ToY_c` / `rgb64ToY_c` templates).
    Rgb64 {
        bgr: bool,
        components: usize,
        be: bool,
    },
    /// Packed YUV family (`AYUV`/`VUYA`/`VUYX`/`UYVA`, `Y210`/`Y212`/
    /// `Y216`, `XV30`/`V30X`, `XV36`, `XV48`, `AYUV64`).
    PackedYuv(PackedYuvIn),
    /// Packed float RGB (`RGBF32`/`RGBF16`/`RGBAF16`, LE/BE).
    PackedRgbFloat(PackedRgbFloatIn),
    /// Semi-planar 16-bit luma (P010/P016): `p010LEToY_c` / `p016LEToY_c`.
    P01x { shift: i32, be: bool },
    /// Planar RGB(A) luma: plane 0 is G, plane 1 B, plane 2 R.
    PlanarRgb { kind: PlanarRgbIn, be: bool },
}

/// Chroma input conversion functions.
#[derive(Debug, Clone, Copy)]
pub enum ChrIn {
    /// Planar YUV: read native-depth samples directly.
    Passthrough,
    Rgb24Half,
    Rgb24Full,
    Rgb32Half(Rgb32Params),
    Rgb32Full(Rgb32Params),
    /// No chroma source (gray): upstream's ring buffer stays filled with
    /// ones (`1 << 14`, or `1 << 18` for 19-bit intermediates).
    Ones,
    /// Packed YUYV422: U at bytes 1,5,..., V at bytes 3,7,...
    Yuyv422,
    /// Packed YVYU422: V at bytes 1,5,..., U at bytes 3,7,...
    Yvyu422,
    /// Packed VYU444: V at bytes 0,3,..., U at bytes 2,5,...
    Vyu444,
    /// Packed UYVY422: U at bytes 0,4,..., V at bytes 2,6,...
    Uyvy422,
    /// Packed YUV family: chroma samples are deinterleaved from plane 0.
    PackedYuv(PackedYuvIn),
    /// Packed float RGB chroma (`rgbf32*_to_uv[_half]_c`,
    /// `rgbf16*ToUV[_half]_c`, `rgbaf16*ToUV[_half]_c`).
    PackedRgbFloat {
        target: PackedRgbFloatIn,
        half: bool,
    },
    /// Semi-planar NV12: interleaved UV in plane 1.
    Nv12,
    /// Semi-planar NV21: interleaved VU in plane 1.
    Nv21,
    /// 16-bit packed RGB, full-resolution chroma (`rgb48ToUV_c` /
    /// `rgb64ToUV_c` templates).
    Rgb64Full {
        bgr: bool,
        components: usize,
        be: bool,
    },
    /// 16-bit packed RGB, half-resolution chroma (`rgb48ToUV_half_c` /
    /// `rgb64ToUV_half_c` templates): averages two source pixels.
    Rgb64Half {
        bgr: bool,
        components: usize,
        be: bool,
    },
    /// Semi-planar 16-bit chroma (P010/P016): interleaved U/V samples, each
    /// shifted into the intermediate range (`p010LEToUV_c` / `p016LEToUV_c`).
    P01x {
        shift: i32,
        be: bool,
    },
    /// Semi-planar 8-bit chroma at full resolution (NV24/NV42:
    /// `nv12ToUV_c` / `nv21ToUV_c`).
    Nv24 { swap: bool },
    /// Planar RGB(A) chroma: plane 0 is G, plane 1 B, plane 2 R.
    PlanarRgb { kind: PlanarRgbIn, be: bool },
    /// Planar RGB(A) chroma with horizontal subsampling
    /// (`gbr24pToUV_half_c`, 8-bit only): averages two horizontally adjacent
    /// samples.
    PlanarRgbHalf { kind: PlanarRgbIn, be: bool },
}

#[derive(Debug, Clone, Copy)]
pub struct Rgb32Params {
    pub shr: i32,
    pub shg: i32,
    pub shb: i32,
    pub shp: i32,
    pub maskr: i32,
    pub maskg: i32,
    pub maskb: i32,
    pub rsh: i32,
    pub gsh: i32,
    pub bsh: i32,
    pub s: i32,
    /// Bytes per packed pixel (4 for RGB32/X2RGB10, 2 for RGB565 & co).
    pub step: usize,
    /// Big-endian samples (only meaningful for `step == 2`).
    pub be: bool,
    /// `origin` is RGB565/BGR565: `rgb16_32ToUV_half` shifts green
    /// directly instead of masking.
    pub origin_565: bool,
}

/// Read one packed pixel of the `rgb16_32` input templates.
fn read_packed(data: &[u8], i: usize, p: Rgb32Params) -> u32 {    if p.step == 4 {
        u32::from_le_bytes([data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]])
    } else if p.be {
        u16::from_be_bytes([data[2 * i], data[2 * i + 1]]) as u32
    } else {
        u16::from_le_bytes([data[2 * i], data[2 * i + 1]]) as u32
    }
}

/// Read the `idx`-th 16-bit sample with the given byte order.
fn read_u16_at(data: &[u8], idx: usize, be: bool) -> u16 {
    if be {
        u16::from_be_bytes([data[2 * idx], data[2 * idx + 1]])
    } else {
        u16::from_le_bytes([data[2 * idx], data[2 * idx + 1]])
    }
}

/// Read the `idx`-th little-endian 32-bit sample.
fn read_u32_le_at(data: &[u8], idx: usize) -> u32 {
    u32::from_le_bytes([
        data[4 * idx],
        data[4 * idx + 1],
        data[4 * idx + 2],
        data[4 * idx + 3],
    ])
}

/// 15/16/12-bit packed RGB input parameters, for both endiannesses. The
/// component masks are endian-independent: `read_packed` reads the 16-bit
/// sample with the byte order of `Rgb32Params::be` first.
fn rgb16_params(fmt: i32) -> Option<Rgb32Params> {
    let (mut p, be) = match fmt {
        AV_PIX_FMT_RGB565LE => (RGB16_PARAMS_RGB565, false),
        crate::fmt::AV_PIX_FMT_RGB565BE => (RGB16_PARAMS_RGB565, true),
        AV_PIX_FMT_BGR565LE => (RGB16_PARAMS_BGR565, false),
        crate::fmt::AV_PIX_FMT_BGR565BE => (RGB16_PARAMS_BGR565, true),
        AV_PIX_FMT_RGB555LE => (RGB16_PARAMS_RGB555, false),
        crate::fmt::AV_PIX_FMT_RGB555BE => (RGB16_PARAMS_RGB555, true),
        AV_PIX_FMT_BGR555LE => (RGB16_PARAMS_BGR555, false),
        crate::fmt::AV_PIX_FMT_BGR555BE => (RGB16_PARAMS_BGR555, true),
        crate::fmt::AV_PIX_FMT_RGB444LE => (RGB16_PARAMS_RGB444, false),
        crate::fmt::AV_PIX_FMT_RGB444BE => (RGB16_PARAMS_RGB444, true),
        crate::fmt::AV_PIX_FMT_BGR444LE => (RGB16_PARAMS_BGR444, false),
        crate::fmt::AV_PIX_FMT_BGR444BE => (RGB16_PARAMS_BGR444, true),
        _ => return None,
    };
    p.be = be;
    Some(p)
}

// Parameter blocks for the 32-bit RGB input templates. Note the upstream
// naming: `rgb32ToY` is applied to AV_PIX_FMT_BGR32 (RGBA on LE) and
// `bgr32ToY` to AV_PIX_FMT_RGB32 (BGRA on LE).
const RGB32_PARAMS_RGBA: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 16,
    shp: 0,
    maskr: 0x00FF,
    maskg: 0xFF00,
    maskb: 0xFF0000,
    rsh: 8,
    gsh: 0,
    bsh: 8,
    s: 23,
    step: 4,
    be: false,
    origin_565: false,
};
const RGB32_PARAMS_BGRA: Rgb32Params = Rgb32Params {
    shr: 16,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0xFF0000,
    maskg: 0xFF00,
    maskb: 0x00FF,
    rsh: 8,
    gsh: 0,
    bsh: 8,
    s: 23,
    step: 4,
    be: false,
    origin_565: false,
};
// `rgb32`/`bgr32` (32-bit RGB with the first byte skipped by `shp = 8`):
// ARGB has alpha first, ABGR has alpha last.
const RGB32_PARAMS_ARGB: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 16,
    shp: 8,
    maskr: 0x00FF,
    maskg: 0xFF00,
    maskb: 0xFF0000,
    rsh: 8,
    gsh: 0,
    bsh: 8,
    s: 23,
    step: 4,
    be: false,
    origin_565: false,
};
const RGB32_PARAMS_ABGR: Rgb32Params = Rgb32Params {
    shr: 16,
    shg: 0,
    shb: 0,
    shp: 8,
    maskr: 0xFF0000,
    maskg: 0xFF00,
    maskb: 0x00FF,
    rsh: 8,
    gsh: 0,
    bsh: 8,
    s: 23,
    step: 4,
    be: false,
    origin_565: false,
};
// `rgb30le` / `bgr30le` (input.c RGB16_32FUNCS for X2RGB10/X2BGR10).
const RGB32_PARAMS_X2RGB10: Rgb32Params = Rgb32Params {
    shr: 16,
    shg: 6,
    shb: 0,
    shp: 0,
    maskr: 0x3FF00000,
    maskg: 0xFFC00,
    maskb: 0x3FF,
    rsh: 0,
    gsh: 0,
    bsh: 4,
    s: 21,
    step: 4,
    be: false,
    origin_565: false,
};
const RGB32_PARAMS_X2BGR10: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 6,
    shb: 16,
    shp: 0,
    maskr: 0x3FF,
    maskg: 0xFFC00,
    maskb: 0x3FF00000,
    rsh: 4,
    gsh: 0,
    bsh: 0,
    s: 21,
    step: 4,
    be: false,
    origin_565: false,
};
// 15/16/12-bit packed RGB (input.c RGB16_32FUNCS). Little-endian variants.
const RGB16_PARAMS_RGB565: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0xF800,
    maskg: 0x07E0,
    maskb: 0x001F,
    rsh: 0,
    gsh: 5,
    bsh: 11,
    s: 23,
    step: 2,
    be: false,
    origin_565: true,
};
const RGB16_PARAMS_BGR565: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x001F,
    maskg: 0x07E0,
    maskb: 0xF800,
    rsh: 11,
    gsh: 5,
    bsh: 0,
    s: 23,
    step: 2,
    be: false,
    origin_565: true,
};
const RGB16_PARAMS_RGB555: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x7C00,
    maskg: 0x03E0,
    maskb: 0x001F,
    rsh: 0,
    gsh: 5,
    bsh: 10,
    s: 22,
    step: 2,
    be: false,
    origin_565: false,
};
const RGB16_PARAMS_BGR555: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x001F,
    maskg: 0x03E0,
    maskb: 0x7C00,
    rsh: 10,
    gsh: 5,
    bsh: 0,
    s: 22,
    step: 2,
    be: false,
    origin_565: false,
};
const RGB16_PARAMS_RGB444: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x0F00,
    maskg: 0x00F0,
    maskb: 0x000F,
    rsh: 0,
    gsh: 4,
    bsh: 8,
    s: 19,
    step: 2,
    be: false,
    origin_565: false,
};
const RGB16_PARAMS_BGR444: Rgb32Params = Rgb32Params {
    shr: 0,
    shg: 0,
    shb: 0,
    shp: 0,
    maskr: 0x000F,
    maskg: 0x00F0,
    maskb: 0x0F00,
    rsh: 8,
    gsh: 4,
    bsh: 0,
    s: 19,
    step: 2,
    be: false,
    origin_565: false,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed8 {
    Rgb24,
    Bgr24,
    Rgba,
    Bgra,
    Argb,
    Abgr,
    X2Rgb10,
    X2Bgr10,
    Rgb565,
    Bgr565,
    Rgb555,
    Bgr555,
    Rgb444,
    Bgr444,
    Rgb565Be,
    Bgr565Be,
    Rgb555Be,
    Bgr555Be,
    Rgb444Be,
    Bgr444Be,
    Rgb8,
    Bgr8,
    Rgb4,
    Bgr4,
    Rgb4Byte,
    Bgr4Byte,
}

/// 16-bit packed RGB(A) targets of the `yuv2rgba64_*` writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed16 {
    Rgb48Le,
    Rgb48Be,
    Bgr48Le,
    Bgr48Be,
    Rgba64Le,
    Rgba64Be,
    Bgra64Le,
    Bgra64Be,
}

impl Packed16 {
    pub fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            AV_PIX_FMT_RGB48LE => Some(Self::Rgb48Le),
            AV_PIX_FMT_RGB48BE => Some(Self::Rgb48Be),
            fmt::AV_PIX_FMT_BGR48LE => Some(Self::Bgr48Le),
            fmt::AV_PIX_FMT_BGR48BE => Some(Self::Bgr48Be),
            fmt::AV_PIX_FMT_RGBA64LE => Some(Self::Rgba64Le),
            fmt::AV_PIX_FMT_RGBA64BE => Some(Self::Rgba64Be),
            fmt::AV_PIX_FMT_BGRA64LE => Some(Self::Bgra64Le),
            fmt::AV_PIX_FMT_BGRA64BE => Some(Self::Bgra64Be),
            _ => None,
        }
    }

    /// `eightbytes` of `YUV2PACKED16WRAPPER`: RGBA64/BGRA64 have four u16
    /// components, RGB48/BGR48 three.
    fn eight_bytes(self) -> bool {
        matches!(
            self,
            Self::Rgba64Le | Self::Rgba64Be | Self::Bgra64Le | Self::Bgra64Be
        )
    }

    fn is_be(self) -> bool {
        matches!(
            self,
            Self::Rgb48Be | Self::Bgr48Be | Self::Rgba64Be | Self::Bgra64Be
        )
    }

    fn rgb_order(self) -> bool {
        matches!(
            self,
            Self::Rgb48Le | Self::Rgb48Be | Self::Rgba64Le | Self::Rgba64Be
        )
    }

    fn step(self) -> usize {
        if self.eight_bytes() { 8 } else { 6 }
    }
}

/// Classify a 16-bit packed RGB format: `(bgr component order, components)`.
fn rgb64_kind(fmt: i32) -> Option<(bool, usize)> {
    match fmt {
        AV_PIX_FMT_RGB48LE | AV_PIX_FMT_RGB48BE => Some((false, 3)),
        fmt::AV_PIX_FMT_BGR48LE | fmt::AV_PIX_FMT_BGR48BE => Some((true, 3)),
        fmt::AV_PIX_FMT_RGBA64LE | fmt::AV_PIX_FMT_RGBA64BE => Some((false, 4)),
        fmt::AV_PIX_FMT_BGRA64LE | fmt::AV_PIX_FMT_BGRA64BE => Some((true, 4)),
        _ => None,
    }
}

impl Packed8 {
    pub fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            AV_PIX_FMT_RGB24 => Some(Self::Rgb24),
            AV_PIX_FMT_BGR24 => Some(Self::Bgr24),
            AV_PIX_FMT_RGBA => Some(Self::Rgba),
            AV_PIX_FMT_BGRA => Some(Self::Bgra),
            AV_PIX_FMT_ARGB => Some(Self::Argb),
            AV_PIX_FMT_ABGR => Some(Self::Abgr),
            crate::fmt::AV_PIX_FMT_RGB0 => Some(Self::Rgba),
            crate::fmt::AV_PIX_FMT_BGR0 => Some(Self::Bgra),
            crate::fmt::AV_PIX_FMT_0RGB => Some(Self::Argb),
            crate::fmt::AV_PIX_FMT_0BGR => Some(Self::Abgr),
            crate::fmt::AV_PIX_FMT_X2RGB10LE => Some(Self::X2Rgb10),
            crate::fmt::AV_PIX_FMT_X2BGR10LE => Some(Self::X2Bgr10),
            AV_PIX_FMT_RGB565LE => Some(Self::Rgb565),
            AV_PIX_FMT_BGR565LE => Some(Self::Bgr565),
            AV_PIX_FMT_RGB555LE => Some(Self::Rgb555),
            AV_PIX_FMT_BGR555LE => Some(Self::Bgr555),
            crate::fmt::AV_PIX_FMT_RGB444LE => Some(Self::Rgb444),
            crate::fmt::AV_PIX_FMT_BGR444LE => Some(Self::Bgr444),
            crate::fmt::AV_PIX_FMT_RGB565BE => Some(Self::Rgb565Be),
            crate::fmt::AV_PIX_FMT_BGR565BE => Some(Self::Bgr565Be),
            crate::fmt::AV_PIX_FMT_RGB555BE => Some(Self::Rgb555Be),
            crate::fmt::AV_PIX_FMT_BGR555BE => Some(Self::Bgr555Be),
            crate::fmt::AV_PIX_FMT_RGB444BE => Some(Self::Rgb444Be),
            crate::fmt::AV_PIX_FMT_BGR444BE => Some(Self::Bgr444Be),
            crate::fmt::AV_PIX_FMT_RGB8 => Some(Self::Rgb8),
            crate::fmt::AV_PIX_FMT_BGR8 => Some(Self::Bgr8),
            crate::fmt::AV_PIX_FMT_RGB4 => Some(Self::Rgb4),
            crate::fmt::AV_PIX_FMT_BGR4 => Some(Self::Bgr4),
            crate::fmt::AV_PIX_FMT_RGB4_BYTE => Some(Self::Rgb4Byte),
            crate::fmt::AV_PIX_FMT_BGR4_BYTE => Some(Self::Bgr4Byte),
            _ => None,
        }
    }
    pub fn step(self) -> usize {
        match self {
            Self::Rgb24 | Self::Bgr24 => 3,
            Self::Rgba | Self::Bgra | Self::Argb | Self::Abgr => 4,
            Self::X2Rgb10 | Self::X2Bgr10 => 4,
            Self::Rgb565 | Self::Bgr565 | Self::Rgb555 | Self::Bgr555 | Self::Rgb444
            | Self::Bgr444 | Self::Rgb565Be | Self::Bgr565Be | Self::Rgb555Be
            | Self::Bgr555Be | Self::Rgb444Be | Self::Bgr444Be => 2,
            Self::Rgb8 | Self::Bgr8 | Self::Rgb4 | Self::Bgr4 | Self::Rgb4Byte
            | Self::Bgr4Byte => 1,
        }
    }
    /// Whether upstream has a `SWS_FULL_CHR_H_INT` writer for this target.
    pub fn supports_full(self) -> bool {
        matches!(
            self,
            Self::Rgb24
                | Self::Bgr24
                | Self::Rgba
                | Self::Bgra
                | Self::Argb
                | Self::Abgr
                | Self::X2Rgb10
                | Self::X2Bgr10
                | Self::Rgb8
                | Self::Bgr8
                | Self::Rgb4Byte
                | Self::Bgr4Byte
        )
    }
    /// Packed-nibble targets write one byte per *pair* of pixels.
    fn is_packed4(self) -> bool {
        matches!(self, Self::Rgb4 | Self::Bgr4)
    }
}

/// Packed YUV targets of the `yuv2422_*_c_template` writers and of the
/// 16-bit packed YUV writers (`yuv2y2xx`, `yuv2y216le`, `yuv2v30`,
/// `yuv2xv36`, `yuv2ayuv64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedYuv {
    Yuyv422,
    Yvyu422,
    Uyvy422,
    Vyu444,
    /// `yuv2y2xx_wrapper`: Y210 (10 bit) / Y212 (12 bit), 4 bytes/pixel.
    Y2xx { bits: i32 },
    /// `yuv2y216le_X_c`: Y216, 4 bytes/pixel.
    Y216,
    /// `yuv2v30_X_c_template` with `shift` 0 (XV30LE) or 2 (V30XLE),
    /// 4 bytes/pixel.
    Xv30 { shift: i32 },
    /// `yuv2xv36_X_c`: XV36LE/BE, 8 bytes/pixel.
    Xv36 { be: bool },
    /// `yuv2ayuv64_X_c` for XV48LE/BE, 8 bytes/pixel.
    Xv48 { be: bool },
    /// `yuv2ayuv64_X_c` for AYUV64LE/BE, 8 bytes/pixel.
    Ayuv64 { be: bool },
    /// `yuv2ayuv_{1,2,X}_c` for AYUV.
    Ayuv,
    /// `yuv2vuyX_{1,2,X}_c` for VUYA.
    Vuya,
    /// `yuv2vuyX_{1,2,X}_c` for VUYX.
    Vuyx,
    /// `yuv2uyva_{1,2,X}_c` for UYVA.
    Uyva,
}

impl PackedYuv {
    pub fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
            AV_PIX_FMT_YUYV422 => Some(Self::Yuyv422),
            crate::fmt::AV_PIX_FMT_YVYU422 => Some(Self::Yvyu422),
            AV_PIX_FMT_UYVY422 => Some(Self::Uyvy422),
            crate::fmt::AV_PIX_FMT_VYU444 => Some(Self::Vyu444),
            crate::fmt::AV_PIX_FMT_Y210LE => Some(Self::Y2xx { bits: 10 }),
            crate::fmt::AV_PIX_FMT_Y212LE => Some(Self::Y2xx { bits: 12 }),
            crate::fmt::AV_PIX_FMT_Y216LE => Some(Self::Y216),
            crate::fmt::AV_PIX_FMT_XV30LE => Some(Self::Xv30 { shift: 0 }),
            crate::fmt::AV_PIX_FMT_V30XLE => Some(Self::Xv30 { shift: 2 }),
            crate::fmt::AV_PIX_FMT_XV36LE => Some(Self::Xv36 { be: false }),
            crate::fmt::AV_PIX_FMT_XV36BE => Some(Self::Xv36 { be: true }),
            crate::fmt::AV_PIX_FMT_XV48LE => Some(Self::Xv48 { be: false }),
            crate::fmt::AV_PIX_FMT_XV48BE => Some(Self::Xv48 { be: true }),
            crate::fmt::AV_PIX_FMT_AYUV64LE => Some(Self::Ayuv64 { be: false }),
            crate::fmt::AV_PIX_FMT_AYUV64BE => Some(Self::Ayuv64 { be: true }),
            crate::fmt::AV_PIX_FMT_AYUV => Some(Self::Ayuv),
            crate::fmt::AV_PIX_FMT_VUYA => Some(Self::Vuya),
            crate::fmt::AV_PIX_FMT_VUYX => Some(Self::Vuyx),
            crate::fmt::AV_PIX_FMT_UYVA => Some(Self::Uyva),
            _ => None,
        }
    }

    /// Bytes per output pixel.
    fn step(self) -> usize {
        match self {
            Self::Vyu444 => 3,
            Self::Yuyv422 | Self::Yvyu422 | Self::Uyvy422 => 2,
            Self::Y2xx { .. }
            | Self::Y216
            | Self::Xv30 { .. }
            | Self::Ayuv
            | Self::Vuya
            | Self::Vuyx
            | Self::Uyva => 4,
            Self::Xv36 { .. } | Self::Xv48 { .. } | Self::Ayuv64 { .. } => 8,
        }
    }

    /// The 8-bit packed AYUV family (`yuv2ayuv_*` / `yuv2vuyX_*` /
    /// `yuv2uyva_*`).
    fn is_ayuv(self) -> bool {
        matches!(self, Self::Ayuv | Self::Vuya | Self::Vuyx | Self::Uyva)
    }

    /// Targets whose only upstream writer is `yuv2packedX` (no 1/2-tap
    /// specialisations), so the general graph always takes the X path.
    fn x_only(self) -> bool {
        !matches!(
            self,
            Self::Yuyv422
                | Self::Yvyu422
                | Self::Uyvy422
                | Self::Vyu444
                | Self::Ayuv
                | Self::Vuya
                | Self::Vuyx
                | Self::Uyva
        )
    }
}

/// Packed gray+alpha destinations of the `yuv2ya*` writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YaTarget {
    /// `yuv2ya8_{1,2,X}_c`
    Ya8,
    /// `yuv2ya16{le,be}_{1,2,X}_c`
    Ya16 { be: bool },
}

#[derive(Debug, Clone, Copy)]
pub enum Out {
    /// Planar YUV / gray destination at the given bit depth (32 selects the
    /// float gray writers `yuv2plane{1,X}_float_c`).
    Planar { depth: i32 },
    /// Planar RGB(A) destination (`yuv2gbrp_full_X_c`, `yuv2gbrpmsb_full_X_c`,
    /// `yuv2gbrp16_full_X_c` and `yuv2gbrpf32_full_X_c`) at the given bit
    /// depth. `float` selects the 32-bit float writer.
    PlanarRgb {
        depth: i32,
        msb: bool,
        float: bool,
    },
    /// Packed 8-bit RGB destination.
    Packed8 { target: Packed8, full: bool },
    /// Packed 16-bit RGB(A) destination (`yuv2rgba64_*` writers).
    Packed16 { target: Packed16, full: bool },
    /// Packed YUV destination (`yuv2422` writers and the 16-bit packed
    /// writers; never "full").
    PackedYuv { target: PackedYuv },
    /// Packed gray+alpha destination (`yuv2ya8` / `yuv2ya16` writers).
    Ya { target: YaTarget },
    /// 1-bit monochrome destination (`yuv2mono{white,black}_{1,2,X}_c`).
    Mono { black: bool },
}

/// Output writer family for planar YUV destinations, as selected by
/// `ff_sws_init_output_funcs` (output.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanarWriter {
    /// `yuv2plane1/X_c` (8, 9-14 and 16 bit).
    Normal,
    /// `yuv2msbplane1/X_c` / `yuv2p01xl1/lX/cX_c`: clip to the component
    /// depth and shift the sample into place.
    Shifted { out_shift: i32 },
    /// `yuv2plane1_16_c` luma + `yuv2nv12cX_16_c` chroma (16-bit
    /// semi-planar).
    Semi16,
    /// `yuv2plane1/X_float_c`: 32-bit float samples (grayf32).
    Float { be: bool },
}

#[derive(Debug, Clone)]
pub struct GeneralCtx {
    pub src_w: i32,
    pub src_h: i32,
    pub dst_w: i32,
    pub dst_h: i32,
    pub src_fmt: i32,
    pub dst_fmt: i32,
    pub flags: i32,
    pub chr_src_h_sub: i32,
    pub chr_src_v_sub: i32,
    pub chr_dst_h_sub: i32,
    pub chr_dst_v_sub: i32,
    pub chr_src_w: i32,
    pub chr_src_h: i32,
    pub chr_dst_w: i32,
    pub chr_dst_h: i32,
    pub src_bpc: i32,
    pub dst_bpc: i32,
    pub full_chr_h_int: bool,
    pub h_lum: Filter,
    pub h_chr: Filter,
    pub v_lum: Filter,
    pub v_chr: Filter,
    pub h_lum_x_inc: i32,
    pub h_chr_x_inc: i32,
    pub lum_in: LumIn,
    pub chr_in: ChrIn,
    pub out: Out,
    pub yuv2rgb: Option<Yuv2RgbTables>,
    pub rgb2yuv: Rgb2YuvTable,
    pub lum_range: Option<RangeConv>,
    pub chr_range: Option<RangeConv>,
    pub src_depth: i32,
    pub src_is_rgb: bool,
    /// `needAlpha`: alpha source and alpha destination.
    pub has_alpha: bool,
    /// `SwsInternal::dither_error` rows used by the error-diffusion writers
    /// of the 8/4-bit packed RGB destinations (`dst_w + 2` entries plus the
    /// trailing carry written at index `dst_w`).
    pub dither_error: std::cell::RefCell<Vec<[i32; 3]>>,
}

impl GeneralCtx {
    pub fn init(sws: &Sws) -> Result<Self, SwsError> {
        let src_fmt = sws.src_fmt;
        let dst_fmt = sws.dst_fmt;
        desc(src_fmt).ok_or(SwsError(-22))?;
        desc(dst_fmt).ok_or(SwsError(-22))?;

        // ---- input functions -------------------------------------------
        let packed_yuv = PackedYuvIn::from_fmt(src_fmt);
        let packed_rgb_float = PackedRgbFloatIn::from_fmt(src_fmt);
        let lum_in = if let Some(p) = packed_yuv {
            LumIn::PackedYuv(p)
        } else if let Some(t) = packed_rgb_float {
            LumIn::PackedRgbFloat(t)
        } else if let Some((bgr, components)) = rgb64_kind(src_fmt) {
            LumIn::Rgb64 {
                bgr,
                components,
                be: fmt::is_be(src_fmt),
            }
        } else {
            match src_fmt {
                AV_PIX_FMT_RGB24 => LumIn::Rgb24,
                AV_PIX_FMT_BGR24 => LumIn::Bgr24,
                AV_PIX_FMT_RGBA => LumIn::Rgb32(RGB32_PARAMS_RGBA),
                AV_PIX_FMT_BGRA => LumIn::Rgb32(RGB32_PARAMS_BGRA),
                AV_PIX_FMT_ARGB => LumIn::Rgb32(RGB32_PARAMS_ARGB),
                AV_PIX_FMT_ABGR => LumIn::Rgb32(RGB32_PARAMS_ABGR),
                fmt::AV_PIX_FMT_X2RGB10LE => LumIn::Rgb32(RGB32_PARAMS_X2RGB10),
                fmt::AV_PIX_FMT_X2BGR10LE => LumIn::Rgb32(RGB32_PARAMS_X2BGR10),
                _ if rgb16_params(src_fmt).is_some() => {
                    LumIn::Rgb32(rgb16_params(src_fmt).expect("checked"))
                }
                AV_PIX_FMT_YUYV422 => LumIn::Yuyv422,
                fmt::AV_PIX_FMT_YVYU422 => LumIn::Yuyv422,
                AV_PIX_FMT_UYVY422 => LumIn::Uyvy422,
                fmt::AV_PIX_FMT_VYU444 => LumIn::Vyu444,
                fmt::AV_PIX_FMT_YA8 => LumIn::Yuyv422,
                AV_PIX_FMT_P010LE => LumIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P010BE => LumIn::P01x { shift: 6, be: true },
                fmt::AV_PIX_FMT_P012LE => LumIn::P01x { shift: 4, be: false },
                fmt::AV_PIX_FMT_P012BE => LumIn::P01x { shift: 4, be: true },
                fmt::AV_PIX_FMT_P016LE => LumIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_P016BE => LumIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_P210LE => LumIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P210BE => LumIn::P01x { shift: 6, be: true },
                fmt::AV_PIX_FMT_P212LE => LumIn::P01x { shift: 4, be: false },
                fmt::AV_PIX_FMT_P212BE => LumIn::P01x { shift: 4, be: true },
                fmt::AV_PIX_FMT_P216LE => LumIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_P216BE => LumIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_P410LE => LumIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P410BE => LumIn::P01x { shift: 6, be: true },
                fmt::AV_PIX_FMT_P412LE => LumIn::P01x { shift: 4, be: false },
                fmt::AV_PIX_FMT_P412BE => LumIn::P01x { shift: 4, be: true },
                fmt::AV_PIX_FMT_P416LE => LumIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_P416BE => LumIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_NV20LE => LumIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_NV20BE => LumIn::P01x { shift: 0, be: true },
                _ if fmt::is_planar_rgb(src_fmt) => {
                    let kind = planar_rgb_in_kind(src_fmt).ok_or(SwsError(-22))?;
                    LumIn::PlanarRgb {
                        kind,
                        be: fmt::is_be(src_fmt),
                    }
                }
                _ if fmt::is_yuv(src_fmt) || fmt::is_gray(src_fmt) => LumIn::Passthrough,
                _ => return Err(SwsError(-22)),
            }
        };
        let chr_in = if fmt::is_gray(src_fmt) {
            ChrIn::Ones
        } else if let Some(p) = packed_yuv {
            ChrIn::PackedYuv(p)
        } else if let Some(target) = packed_rgb_float {
            ChrIn::PackedRgbFloat {
                target,
                half: sws.chr_src_h_sub > 0,
            }
        } else if let Some((bgr, components)) = rgb64_kind(src_fmt) {
            let be = fmt::is_be(src_fmt);
            if sws.chr_src_h_sub > 0 {
                ChrIn::Rgb64Half {
                    bgr,
                    components,
                    be,
                }
            } else {
                ChrIn::Rgb64Full {
                    bgr,
                    components,
                    be,
                }
            }
        } else {
            match src_fmt {
                AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb24Half
                    } else {
                        ChrIn::Rgb24Full
                    }
                }
                AV_PIX_FMT_RGBA => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_RGBA)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_RGBA)
                    }
                }
                AV_PIX_FMT_BGRA => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_BGRA)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_BGRA)
                    }
                }
                AV_PIX_FMT_ARGB => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_ARGB)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_ARGB)
                    }
                }
                AV_PIX_FMT_ABGR => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_ABGR)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_ABGR)
                    }
                }
                fmt::AV_PIX_FMT_X2RGB10LE => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_X2RGB10)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_X2RGB10)
                    }
                }
                fmt::AV_PIX_FMT_X2BGR10LE => {
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(RGB32_PARAMS_X2BGR10)
                    } else {
                        ChrIn::Rgb32Full(RGB32_PARAMS_X2BGR10)
                    }
                }
                _ if rgb16_params(src_fmt).is_some() => {
                    let p = rgb16_params(src_fmt).expect("checked");
                    if sws.chr_src_h_sub > 0 {
                        ChrIn::Rgb32Half(p)
                    } else {
                        ChrIn::Rgb32Full(p)
                    }
                }
                AV_PIX_FMT_YUYV422 => ChrIn::Yuyv422,
                fmt::AV_PIX_FMT_YVYU422 => ChrIn::Yvyu422,
                AV_PIX_FMT_UYVY422 => ChrIn::Uyvy422,
                fmt::AV_PIX_FMT_VYU444 => ChrIn::Vyu444,
                AV_PIX_FMT_NV12 => ChrIn::Nv12,
                AV_PIX_FMT_NV21 => ChrIn::Nv21,
                fmt::AV_PIX_FMT_NV16 => ChrIn::Nv12,
                AV_PIX_FMT_P010LE => ChrIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P010BE => ChrIn::P01x { shift: 6, be: true },
                fmt::AV_PIX_FMT_P012LE => ChrIn::P01x { shift: 4, be: false },
                fmt::AV_PIX_FMT_P012BE => ChrIn::P01x { shift: 4, be: true },
                fmt::AV_PIX_FMT_P016LE => ChrIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_P016BE => ChrIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_P210LE => ChrIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P210BE => ChrIn::P01x { shift: 6, be: true },
                fmt::AV_PIX_FMT_P212LE => ChrIn::P01x { shift: 4, be: false },
                fmt::AV_PIX_FMT_P212BE => ChrIn::P01x { shift: 4, be: true },
                fmt::AV_PIX_FMT_P216LE => ChrIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_P216BE => ChrIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_P410LE => ChrIn::P01x { shift: 6, be: false },
                fmt::AV_PIX_FMT_P410BE => ChrIn::P01x { shift: 6, be: true },
                fmt::AV_PIX_FMT_P412LE => ChrIn::P01x { shift: 4, be: false },
                fmt::AV_PIX_FMT_P412BE => ChrIn::P01x { shift: 4, be: true },
                fmt::AV_PIX_FMT_P416LE => ChrIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_P416BE => ChrIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_NV20LE => ChrIn::P01x { shift: 0, be: false },
                fmt::AV_PIX_FMT_NV20BE => ChrIn::P01x { shift: 0, be: true },
                fmt::AV_PIX_FMT_NV24 => ChrIn::Nv24 { swap: false },
                fmt::AV_PIX_FMT_NV42 => ChrIn::Nv24 { swap: true },
                _ if fmt::is_planar_rgb(src_fmt) => {
                    let kind = planar_rgb_in_kind(src_fmt).ok_or(SwsError(-22))?;
                    // Only the 8-bit GBRP/GBRAP readers have a horizontally
                    // subsampled variant upstream (`gbr24pToUV_half_c`).
                    if sws.chr_src_h_sub > 0 && kind == PlanarRgbIn::U8 {
                        ChrIn::PlanarRgbHalf {
                            kind,
                            be: fmt::is_be(src_fmt),
                        }
                    } else {
                        ChrIn::PlanarRgb {
                            kind,
                            be: fmt::is_be(src_fmt),
                        }
                    }
                }
                _ if fmt::is_yuv(src_fmt) => ChrIn::Passthrough,
                _ => return Err(SwsError(-22)),
            }
        };

        // Packed and semi-planar YUV sources the chroma reader cannot
        // deinterleave are rejected instead of reading missing planes.
        if fmt::is_yuv(src_fmt)
            && !fmt::is_planar(src_fmt)
            && packed_yuv.is_none()
            && !matches!(
                src_fmt,
                AV_PIX_FMT_YUYV422
                    | AV_PIX_FMT_UYVY422
                    | fmt::AV_PIX_FMT_YVYU422
                    | fmt::AV_PIX_FMT_VYU444
                    | fmt::AV_PIX_FMT_YA8
            )
        {
            return Err(SwsError(-22));
        }
        if fmt::is_semi_planar_yuv(src_fmt)
            && !matches!(
                src_fmt,
                AV_PIX_FMT_NV12
                    | AV_PIX_FMT_NV21
                    | fmt::AV_PIX_FMT_NV16
                    | fmt::AV_PIX_FMT_NV24
                    | fmt::AV_PIX_FMT_NV42
                    | AV_PIX_FMT_P010LE
                    | fmt::AV_PIX_FMT_P010BE
                    | fmt::AV_PIX_FMT_P012LE
                    | fmt::AV_PIX_FMT_P012BE
                    | fmt::AV_PIX_FMT_P016LE
                    | fmt::AV_PIX_FMT_P016BE
                    | fmt::AV_PIX_FMT_P210LE
                    | fmt::AV_PIX_FMT_P210BE
                    | fmt::AV_PIX_FMT_P212LE
                    | fmt::AV_PIX_FMT_P212BE
                    | fmt::AV_PIX_FMT_P216LE
                    | fmt::AV_PIX_FMT_P216BE
                    | fmt::AV_PIX_FMT_P410LE
                    | fmt::AV_PIX_FMT_P410BE
                    | fmt::AV_PIX_FMT_P412LE
                    | fmt::AV_PIX_FMT_P412BE
                    | fmt::AV_PIX_FMT_P416LE
                    | fmt::AV_PIX_FMT_P416BE
                    | fmt::AV_PIX_FMT_NV20LE
                    | fmt::AV_PIX_FMT_NV20BE
            )
        {
            return Err(SwsError(-22));
        }

        // ---- output functions ------------------------------------------
        let out = if let Some(target) = PackedYuv::from_fmt(dst_fmt) {
            Out::PackedYuv { target }
        } else if dst_fmt == fmt::AV_PIX_FMT_YA8 {
            Out::Ya {
                target: YaTarget::Ya8,
            }
        } else if dst_fmt == AV_PIX_FMT_YA16LE {
            Out::Ya {
                target: YaTarget::Ya16 { be: false },
            }
        } else if dst_fmt == AV_PIX_FMT_YA16BE {
            Out::Ya {
                target: YaTarget::Ya16 { be: true },
            }
        } else if dst_fmt == AV_PIX_FMT_MONOWHITE || dst_fmt == AV_PIX_FMT_MONOBLACK {
            Out::Mono {
                black: dst_fmt == AV_PIX_FMT_MONOBLACK,
            }
        } else if fmt::is_planar_rgb(dst_fmt) {
            if fmt::is_planar_rgb_f32(dst_fmt) {
                Out::PlanarRgb {
                    depth: 32,
                    msb: false,
                    float: true,
                }
            } else if fmt::is_planar_rgb_f16(dst_fmt) {
                // Half-float planar RGB has no swscale output writer in 9.1.
                return Err(SwsError(-22));
            } else if (8..=16).contains(&fmt::depth(dst_fmt)) {
                Out::PlanarRgb {
                    depth: fmt::depth(dst_fmt),
                    msb: fmt::is_data_in_high_bits(dst_fmt),
                    float: false,
                }
            } else {
                // 32-bit integer planar RGB (GBRAP32LE/BE) has no upstream
                // swscale reader or writer.
                return Err(SwsError(-22));
            }
        } else if let Some(target) = Packed16::from_fmt(dst_fmt) {
            Out::Packed16 {
                target,
                full: sws.full_chr_h_int,
            }
        } else if fmt::is_any_rgb(dst_fmt) {
            let target = Packed8::from_fmt(dst_fmt).ok_or(SwsError(-22))?;
            Out::Packed8 {
                target,
                full: sws.full_chr_h_int,
            }
        } else {
            Out::Planar {
                depth: fmt::depth(dst_fmt),
            }
        };

        // ---- colour conversion tables ----------------------------------
        let yuv2rgb = match out {
            Out::Packed8 { .. } | Out::Packed16 { .. } | Out::PlanarRgb { .. } => {
                Some(crate::yuv2rgb::yuv2rgb_c_init_tables(
                    dst_fmt,
                    src_fmt,
                    fmt::get_coefficients(fmt::SWS_CS_DEFAULT),
                    sws.src_range,
                    0,
                    1 << 16,
                    1 << 16,
                ))
            }
            Out::Planar { .. } => None,
            Out::PackedYuv { .. } => None,
            Out::Ya { .. } => None,
            Out::Mono { .. } => None,
        };
        let rgb2yuv =
            crate::unscaled::fill_rgb2yuv_table(fmt::get_coefficients(fmt::SWS_CS_DEFAULT));

        // ---- range conversion ------------------------------------------
        // `ff_sws_init_range_convert`: skipped for 32-bit destinations
        // (grayf32), where the float writers do their own clipping.
        let (lum_range, chr_range) =
            if sws.src_range != sws.dst_range && !fmt::is_any_rgb(dst_fmt) && sws.dst_bpc < 32 {
                let (l, c) = init_range_convert(sws.src_range, sws.dst_range, sws.dst_bpc);
                (Some(l), Some(c))
            } else {
                (None, None)
            };

        // ---- filters ---------------------------------------------------
        let scaler = sws.flags & crate::scale::SWS_SCALER_MASK;
        // The public `SwsContext` carries only the legacy `SWS_*` bits, so the
        // new-style `scaler` enum is AUTO and the legacy bits decide.
        let lum_scaler = if scaler == 0 { SWS_BICUBIC } else { scaler };
        let chr_scaler = lum_scaler;
        let h_lum_x_inc = sws.lum_x_inc as i32;
        let h_chr_x_inc = sws.chr_x_inc as i32;

        let h_lum = init_filter(
            h_lum_x_inc,
            sws.src_w,
            sws.dst_w,
            1,
            1 << 14,
            lum_scaler,
            sws.flags,
            sws.param,
            get_local_pos(0, 0),
            get_local_pos(0, 0),
        )
        .map_err(|_| SwsError(-22))?;
        let h_chr = init_filter(
            h_chr_x_inc,
            sws.chr_src_w,
            sws.chr_dst_w,
            1,
            1 << 14,
            chr_scaler,
            sws.flags,
            sws.param,
            get_local_pos(sws.chr_src_h_sub, -1),
            get_local_pos(sws.chr_dst_h_sub, -1),
        )
        .map_err(|_| SwsError(-22))?;
        let v_lum = init_filter(
            sws.lum_y_inc as i32,
            sws.src_h,
            sws.dst_h,
            1,
            1 << 12,
            lum_scaler,
            sws.flags,
            sws.param,
            get_local_pos(0, -1),
            get_local_pos(0, -1),
        )
        .map_err(|_| SwsError(-22))?;
        let v_chr = init_filter(
            sws.chr_y_inc as i32,
            sws.chr_src_h,
            sws.chr_dst_h,
            1,
            1 << 12,
            chr_scaler,
            sws.flags,
            sws.param,
            get_local_pos(sws.chr_src_v_sub, -1),
            get_local_pos(sws.chr_dst_v_sub, -1),
        )
        .map_err(|_| SwsError(-22))?;

        Ok(Self {
            src_w: sws.src_w,
            src_h: sws.src_h,
            dst_w: sws.dst_w,
            dst_h: sws.dst_h,
            src_fmt,
            dst_fmt,
            flags: sws.flags,
            chr_src_h_sub: sws.chr_src_h_sub,
            chr_src_v_sub: sws.chr_src_v_sub,
            chr_dst_h_sub: sws.chr_dst_h_sub,
            chr_dst_v_sub: sws.chr_dst_v_sub,
            chr_src_w: sws.chr_src_w,
            chr_src_h: sws.chr_src_h,
            chr_dst_w: sws.chr_dst_w,
            chr_dst_h: sws.chr_dst_h,
            src_bpc: sws.src_bpc,
            dst_bpc: sws.dst_bpc,
            full_chr_h_int: sws.full_chr_h_int,
            h_lum,
            h_chr,
            v_lum,
            v_chr,
            h_lum_x_inc,
            h_chr_x_inc,
            lum_in,
            chr_in,
            out,
            yuv2rgb,
            rgb2yuv,
            lum_range,
            chr_range,
            src_depth: fmt::depth(src_fmt),
            src_is_rgb: fmt::is_any_rgb(src_fmt),
            has_alpha: sws.need_alpha,
            dither_error: std::cell::RefCell::new(vec![[0; 3]; sws.dst_w as usize + 3]),
        })
    }

    // ------------------------------------------------------------------
    // input conversion
    // ------------------------------------------------------------------

    fn src_row<'a>(&self, src: &'a AVFrame, plane: usize, row: i32) -> &'a [u8] {
        let stride = src.linesize[plane] as usize;
        &src.plane(plane)[row as usize * stride..]
    }

    fn read_u16(&self, data: &[u8], idx: usize) -> u16 {
        if fmt::is_be(self.src_fmt) {
            u16::from_be_bytes([data[2 * idx], data[2 * idx + 1]])
        } else {
            u16::from_le_bytes([data[2 * idx], data[2 * idx + 1]])
        }
    }

    /// `rgb24ToY_c` / `bgr24ToY_c`.
    fn rgb24_to_y(&self, data: &[u8], width: i32, bgr: bool) -> Vec<i16> {
        let mut dst = vec![0i16; width as usize];
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        for i in 0..width as usize {
            let (r, g, b) = if bgr {
                (data[i * 3 + 2] as i32, data[i * 3 + 1] as i32, data[i * 3] as i32)
            } else {
                (data[i * 3] as i32, data[i * 3 + 1] as i32, data[i * 3 + 2] as i32)
            };
            dst[i] = ((ry * r + gy * g + by * b
                + (32 << (RGB2YUV_SHIFT - 1))
                + (1 << (RGB2YUV_SHIFT - 7)))
                >> (RGB2YUV_SHIFT - 6)) as i16;
        }
        dst
    }

    /// `rgb16_32ToY_c_template` for 32-bit RGB sources.
    fn rgb32_to_y(&self, data: &[u8], width: i32, p: Rgb32Params) -> Vec<i16> {
        let mut dst = vec![0i16; width as usize];
        let ry = self.rgb2yuv[RY_IDX] << p.rsh;
        let gy = self.rgb2yuv[GY_IDX] << p.gsh;
        let by = self.rgb2yuv[BY_IDX] << p.bsh;
        let rnd: u32 = (32u32 << (p.s - 1)) + (1 << (p.s - 7));
        for i in 0..width as usize {
            let px = (read_packed(data, i, p) >> p.shp) as i32;
            let b = (px & p.maskb) >> p.shb;
            let g = (px & p.maskg) >> p.shg;
            let r = (px & p.maskr) >> p.shr;
            // C mixes int products with an unsigned `rnd`, so the addition and
            // shift are performed in unsigned arithmetic.
            let acc = (ry.wrapping_mul(r)
                .wrapping_add(gy.wrapping_mul(g))
                .wrapping_add(by.wrapping_mul(b)) as u32)
                .wrapping_add(rnd);
            dst[i] = (acc >> (p.s - 6)) as i16;
        }
        dst
    }

    /// `rgb24ToUV_c` / `rgb24ToUV_half_c`.
    fn rgb24_to_uv(&self, data: &[u8], width: i32, half: bool) -> (Vec<i16>, Vec<i16>) {
        let mut u = vec![0i16; width as usize];
        let mut v = vec![0i16; width as usize];
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        for i in 0..width as usize {
            let (r, g, b) = if half {
                (
                    data[6 * i] as i32 + data[6 * i + 3] as i32,
                    data[6 * i + 1] as i32 + data[6 * i + 4] as i32,
                    data[6 * i + 2] as i32 + data[6 * i + 5] as i32,
                )
            } else {
                (
                    data[3 * i] as i32,
                    data[3 * i + 1] as i32,
                    data[3 * i + 2] as i32,
                )
            };
            if half {
                u[i] = ((ru * r + gu * g + bu * b
                    + (256 << RGB2YUV_SHIFT)
                    + (1 << (RGB2YUV_SHIFT - 6)))
                    >> (RGB2YUV_SHIFT - 5)) as i16;
                v[i] = ((rv * r + gv * g + bv * b
                    + (256 << RGB2YUV_SHIFT)
                    + (1 << (RGB2YUV_SHIFT - 6)))
                    >> (RGB2YUV_SHIFT - 5)) as i16;
            } else {
                u[i] = ((ru * r + gu * g + bu * b
                    + (256 << (RGB2YUV_SHIFT - 1))
                    + (1 << (RGB2YUV_SHIFT - 7)))
                    >> (RGB2YUV_SHIFT - 6)) as i16;
                v[i] = ((rv * r + gv * g + bv * b
                    + (256 << (RGB2YUV_SHIFT - 1))
                    + (1 << (RGB2YUV_SHIFT - 7)))
                    >> (RGB2YUV_SHIFT - 6)) as i16;
            }
        }
        (u, v)
    }

    /// `rgb16_32ToUV_c_template` / `..._half_c_template`.
    fn rgb32_to_uv(
        &self,
        data: &[u8],
        width: i32,
        half: bool,
        p: Rgb32Params,
    ) -> (Vec<i16>, Vec<i16>) {
        let mut u = vec![0i16; width as usize];
        let mut v = vec![0i16; width as usize];
        let ru = self.rgb2yuv[RU_IDX] * (1 << p.rsh);
        let gu = self.rgb2yuv[GU_IDX] * (1 << p.gsh);
        let bu = self.rgb2yuv[BU_IDX] * (1 << p.bsh);
        let rv = self.rgb2yuv[RV_IDX] * (1 << p.rsh);
        let gv = self.rgb2yuv[GV_IDX] * (1 << p.gsh);
        let bv = self.rgb2yuv[BV_IDX] * (1 << p.bsh);
        let read = |i: usize| -> u32 { read_packed(data, i, p) };
        if !half {
            let rnd: u32 = (256u32 << (p.s - 1)) + (1 << (p.s - 7));
            for i in 0..width as usize {
                let px = (read(i) >> p.shp) as i32;
                let b = (px & p.maskb) >> p.shb;
                let g = (px & p.maskg) >> p.shg;
                let r = (px & p.maskr) >> p.shr;
                let acc_u = (ru.wrapping_mul(r)
                    .wrapping_add(gu.wrapping_mul(g))
                    .wrapping_add(bu.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6);
                let acc_v = (rv.wrapping_mul(r)
                    .wrapping_add(gv.wrapping_mul(g))
                    .wrapping_add(bv.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6);
                u[i] = acc_u as i16;
                v[i] = acc_v as i16;
            }
        } else {
            let rnd: u32 = (256u32 << p.s) + (1 << (p.s - 6));
            let maskgx = !(p.maskr | p.maskb);
            let maskr2 = p.maskr | (p.maskr << 1);
            let maskb2 = p.maskb | (p.maskb << 1);
            let maskg2 = p.maskg | (p.maskg << 1);
            for i in 0..width as usize {
                let px0 = (read(2 * i) >> p.shp) as i32;
                let px1 = (read(2 * i + 1) >> p.shp) as i32;
                let mut g = (px0 & maskgx).wrapping_add(px1 & maskgx);
                let rb = px0.wrapping_add(px1).wrapping_sub(g);
                let b = (rb & maskb2) >> p.shb;
                if p.shp != 0 || p.origin_565 {
                    g >>= p.shg;
                } else {
                    g = (g & maskg2) >> p.shg;
                }
                let r = (rb & maskr2) >> p.shr;
                let acc_u = (ru.wrapping_mul(r)
                    .wrapping_add(gu.wrapping_mul(g))
                    .wrapping_add(bu.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6 + 1);
                let acc_v = (rv.wrapping_mul(r)
                    .wrapping_add(gv.wrapping_mul(g))
                    .wrapping_add(bv.wrapping_mul(b)) as u32)
                    .wrapping_add(rnd)
                    >> (p.s - 6 + 1);
                u[i] = acc_u as i16;
                v[i] = acc_v as i16;
            }
        }
        (u, v)
    }

    /// Read one 16-bit component of a packed RGB pixel.
    fn rgb64_component(data: &[u8], idx: usize, be: bool) -> u32 {
        let off = 2 * idx;
        if be {
            u16::from_be_bytes([data[off], data[off + 1]]) as u32
        } else {
            u16::from_le_bytes([data[off], data[off + 1]]) as u32
        }
    }

    /// `rgb48ToY_c` / `rgb64ToY_c` (input.c).
    fn rgb64_to_y(
        &self,
        data: &[u8],
        width: i32,
        bgr: bool,
        components: usize,
        be: bool,
    ) -> Vec<u16> {
        let mut dst = vec![0u16; width as usize];
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        for i in 0..width as usize {
            let c0 = Self::rgb64_component(data, components * i, be) as i32;
            let g = Self::rgb64_component(data, components * i + 1, be) as i32;
            let c2 = Self::rgb64_component(data, components * i + 2, be) as i32;
            let (r, b) = if bgr { (c2, c0) } else { (c0, c2) };
            let v = ry
                .wrapping_mul(r)
                .wrapping_add(gy.wrapping_mul(g))
                .wrapping_add(by.wrapping_mul(b))
                .wrapping_add(0x2001 << (RGB2YUV_SHIFT - 1));
            dst[i] = (v >> RGB2YUV_SHIFT) as u16;
        }
        dst
    }

    /// `rgb48ToUV_c` / `rgb48ToUV_half_c` / `rgb64ToUV_c` /
    /// `rgb64ToUV_half_c` (input.c).
    #[allow(clippy::too_many_arguments)]
    fn rgb64_to_uv(
        &self,
        data: &[u8],
        width: i32,
        half: bool,
        bgr: bool,
        components: usize,
        be: bool,
    ) -> (Vec<u16>, Vec<u16>) {
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        for i in 0..width as usize {
            let (c0, g, c2) = if half {
                let b0 = components * 2 * i;
                let b1 = b0 + components;
                (
                    (Self::rgb64_component(data, b0, be)
                        + Self::rgb64_component(data, b1, be)
                        + 1)
                        >> 1,
                    (Self::rgb64_component(data, b0 + 1, be)
                        + Self::rgb64_component(data, b1 + 1, be)
                        + 1)
                        >> 1,
                    (Self::rgb64_component(data, b0 + 2, be)
                        + Self::rgb64_component(data, b1 + 2, be)
                        + 1)
                        >> 1,
                )
            } else {
                (
                    Self::rgb64_component(data, components * i, be),
                    Self::rgb64_component(data, components * i + 1, be),
                    Self::rgb64_component(data, components * i + 2, be),
                )
            };
            let (r, b) = if bgr { (c2, c0) } else { (c0, c2) };
            let acc_u = ru
                .wrapping_mul(r as i32)
                .wrapping_add(gu.wrapping_mul(g as i32))
                .wrapping_add(bu.wrapping_mul(b as i32))
                .wrapping_add(0x10001 << (RGB2YUV_SHIFT - 1));
            let acc_v = rv
                .wrapping_mul(r as i32)
                .wrapping_add(gv.wrapping_mul(g as i32))
                .wrapping_add(bv.wrapping_mul(b as i32))
                .wrapping_add(0x10001 << (RGB2YUV_SHIFT - 1));
            u[i] = (acc_u >> RGB2YUV_SHIFT) as u16;
            v[i] = (acc_v >> RGB2YUV_SHIFT) as u16;
        }
        (u, v)
    }

    /// `planar_rgb_to_y` (input.c): 8-bit planar RGB(A) luma. `g`/`b`/`r`
    /// are the G/B/R plane rows; the arithmetic is unsigned in C.
    fn planar_rgb_to_y(&self, g: &[u8], b: &[u8], r: &[u8], width: i32) -> Vec<u16> {
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        (0..width as usize)
            .map(|i| {
                let sum = (ry as u32)
                    .wrapping_mul(r[i] as u32)
                    .wrapping_add((gy as u32).wrapping_mul(g[i] as u32))
                    .wrapping_add((by as u32).wrapping_mul(b[i] as u32))
                    .wrapping_add(0x801 << (RGB2YUV_SHIFT - 7));
                ((sum as i32) >> (RGB2YUV_SHIFT - 6)) as u16
            })
            .collect()
    }

    /// `planar_rgb_to_uv` (input.c): 8-bit planar RGB(A) chroma.
    fn planar_rgb_to_uv(
        &self,
        g: &[u8],
        b: &[u8],
        r: &[u8],
        width: i32,
    ) -> (Vec<u16>, Vec<u16>) {
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        for i in 0..width as usize {
            let acc_u = (ru as u32)
                .wrapping_mul(r[i] as u32)
                .wrapping_add((gu as u32).wrapping_mul(g[i] as u32))
                .wrapping_add((bu as u32).wrapping_mul(b[i] as u32))
                .wrapping_add(0x4001 << (RGB2YUV_SHIFT - 7));
            let acc_v = (rv as u32)
                .wrapping_mul(r[i] as u32)
                .wrapping_add((gv as u32).wrapping_mul(g[i] as u32))
                .wrapping_add((bv as u32).wrapping_mul(b[i] as u32))
                .wrapping_add(0x4001 << (RGB2YUV_SHIFT - 7));
            u[i] = ((acc_u as i32) >> (RGB2YUV_SHIFT - 6)) as u16;
            v[i] = ((acc_v as i32) >> (RGB2YUV_SHIFT - 6)) as u16;
        }
        (u, v)
    }

    /// `gbr24pToUV_half_c` (input.c): 8-bit planar RGB(A) chroma with
    /// horizontal subsampling. Reads two adjacent samples per output.
    fn gbr24p_to_uv_half(
        &self,
        g: &[u8],
        b: &[u8],
        r: &[u8],
        width: i32,
    ) -> (Vec<u16>, Vec<u16>) {
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        for i in 0..width as usize {
            let g = g[2 * i] as u32 + g[2 * i + 1] as u32;
            let b = b[2 * i] as u32 + b[2 * i + 1] as u32;
            let r = r[2 * i] as u32 + r[2 * i + 1] as u32;
            let acc_u = (ru as u32)
                .wrapping_mul(r)
                .wrapping_add((gu as u32).wrapping_mul(g))
                .wrapping_add((bu as u32).wrapping_mul(b))
                .wrapping_add(0x4001 << (RGB2YUV_SHIFT - 6));
            let acc_v = (rv as u32)
                .wrapping_mul(r)
                .wrapping_add((gv as u32).wrapping_mul(g))
                .wrapping_add((bv as u32).wrapping_mul(b))
                .wrapping_add(0x4001 << (RGB2YUV_SHIFT - 6));
            u[i] = ((acc_u as i32) >> (RGB2YUV_SHIFT - 6 + 1)) as u16;
            v[i] = ((acc_v as i32) >> (RGB2YUV_SHIFT - 6 + 1)) as u16;
        }
        (u, v)
    }

    /// `planar_rgb16_s16/s10/s12_to_y` (input.c): 9-16-bit planar RGB(A)
    /// luma. `rdpx_shift` is 16 for the plain formats and `bpc` for the MSB
    /// variants.
    #[allow(clippy::too_many_arguments)]
    fn planar_rgb16_to_y(
        &self,
        g: &[u8],
        b: &[u8],
        r: &[u8],
        width: i32,
        bpc: i32,
        rdpx_shift: i32,
        be: bool,
    ) -> Vec<u16> {
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        let shift = if bpc < 16 { bpc } else { 14 };
        let rshift = 16 - rdpx_shift;
        let round = (16u32 << (RGB2YUV_SHIFT + bpc - 8))
            .wrapping_add(1u32 << (RGB2YUV_SHIFT + shift - 15));
        let out_shift = RGB2YUV_SHIFT + shift - 14;
        (0..width as usize)
            .map(|i| {
                let g = (read_u16_at(g, i, be) >> rshift) as u32;
                let b = (read_u16_at(b, i, be) >> rshift) as u32;
                let r = (read_u16_at(r, i, be) >> rshift) as u32;
                let acc = (ry as u32)
                    .wrapping_mul(r)
                    .wrapping_add((gy as u32).wrapping_mul(g))
                    .wrapping_add((by as u32).wrapping_mul(b))
                    .wrapping_add(round);
                ((acc as i32) >> out_shift) as u16
            })
            .collect()
    }

    /// `planar_rgb16_s16/s10/s12_to_uv` (input.c).
    #[allow(clippy::too_many_arguments)]
    fn planar_rgb16_to_uv(
        &self,
        g: &[u8],
        b: &[u8],
        r: &[u8],
        width: i32,
        bpc: i32,
        rdpx_shift: i32,
        be: bool,
    ) -> (Vec<u16>, Vec<u16>) {
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        let shift = if bpc < 16 { bpc } else { 14 };
        let rshift = 16 - rdpx_shift;
        let round = (128u32 << (RGB2YUV_SHIFT + bpc - 8))
            .wrapping_add(1u32 << (RGB2YUV_SHIFT + shift - 15));
        let out_shift = RGB2YUV_SHIFT + shift - 14;
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        for i in 0..width as usize {
            let g = (read_u16_at(g, i, be) >> rshift) as u32;
            let b = (read_u16_at(b, i, be) >> rshift) as u32;
            let r = (read_u16_at(r, i, be) >> rshift) as u32;
            let acc_u = (ru as u32)
                .wrapping_mul(r)
                .wrapping_add((gu as u32).wrapping_mul(g))
                .wrapping_add((bu as u32).wrapping_mul(b))
                .wrapping_add(round);
            let acc_v = (rv as u32)
                .wrapping_mul(r)
                .wrapping_add((gv as u32).wrapping_mul(g))
                .wrapping_add((bv as u32).wrapping_mul(b))
                .wrapping_add(round);
            u[i] = ((acc_u as i32) >> out_shift) as u16;
            v[i] = ((acc_v as i32) >> out_shift) as u16;
        }
        (u, v)
    }

    /// `planar_rgb16_s16_to_a` (input.c): alpha expanded to the 14-bit
    /// intermediate (`<< (14 - min(bpc, 14))` for the plain formats).
    fn planar_rgb16_to_a(&self, a: &[u8], width: i32, bpc: i32, be: bool) -> Vec<u16> {
        let lshift = 14 - bpc.min(14);
        (0..width as usize)
            .map(|i| read_u16_at(a, i, be) << lshift)
            .collect()
    }

    /// Read one 32-bit float sample from a planar row.
    fn read_f32_at(&self, data: &[u8], idx: usize, be: bool) -> f32 {
        let bits = if be {
            u32::from_be_bytes([
                data[4 * idx],
                data[4 * idx + 1],
                data[4 * idx + 2],
                data[4 * idx + 3],
            ])
        } else {
            u32::from_le_bytes([
                data[4 * idx],
                data[4 * idx + 1],
                data[4 * idx + 2],
                data[4 * idx + 3],
            ])
        };
        f32::from_bits(bits)
    }

    /// `lrintf(av_clipf(65535.0f * x, 0.0f, 65535.0f))`: round to nearest,
    /// ties to even; NaN maps to the lower bound like `FFMAX`/`FFMIN`.
    fn float_to_u16(x: f32) -> i32 {
        let v = 65535.0f32 * x;
        v.max(0.0).min(65535.0).round_ties_even() as i32
    }

    /// `planar_rgbf32_to_y` (input.c).
    fn planar_rgbf32_to_y(&self, g: &[u8], b: &[u8], r: &[u8], width: i32, be: bool) -> Vec<u16> {
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        let round = 0x2001u32 << (RGB2YUV_SHIFT - 1);
        (0..width as usize)
            .map(|i| {
                let g = Self::float_to_u16(self.read_f32_at(g, i, be)) as u32;
                let b = Self::float_to_u16(self.read_f32_at(b, i, be)) as u32;
                let r = Self::float_to_u16(self.read_f32_at(r, i, be)) as u32;
                let acc = (ry as u32)
                    .wrapping_mul(r)
                    .wrapping_add((gy as u32).wrapping_mul(g))
                    .wrapping_add((by as u32).wrapping_mul(b))
                    .wrapping_add(round);
                ((acc as i32) >> RGB2YUV_SHIFT) as u16
            })
            .collect()
    }

    /// `planar_rgbf32_to_uv` (input.c).
    fn planar_rgbf32_to_uv(
        &self,
        g: &[u8],
        b: &[u8],
        r: &[u8],
        width: i32,
        be: bool,
    ) -> (Vec<u16>, Vec<u16>) {
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        let round = 0x10001u32 << (RGB2YUV_SHIFT - 1);
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        for i in 0..width as usize {
            let g = Self::float_to_u16(self.read_f32_at(g, i, be)) as u32;
            let b = Self::float_to_u16(self.read_f32_at(b, i, be)) as u32;
            let r = Self::float_to_u16(self.read_f32_at(r, i, be)) as u32;
            let acc_u = (ru as u32)
                .wrapping_mul(r)
                .wrapping_add((gu as u32).wrapping_mul(g))
                .wrapping_add((bu as u32).wrapping_mul(b))
                .wrapping_add(round);
            let acc_v = (rv as u32)
                .wrapping_mul(r)
                .wrapping_add((gv as u32).wrapping_mul(g))
                .wrapping_add((bv as u32).wrapping_mul(b))
                .wrapping_add(round);
            u[i] = ((acc_u as i32) >> RGB2YUV_SHIFT) as u16;
            v[i] = ((acc_v as i32) >> RGB2YUV_SHIFT) as u16;
        }
        (u, v)
    }

    /// `planar_rgbf32_to_a` (input.c).
    fn planar_rgbf32_to_a(&self, a: &[u8], width: i32, be: bool) -> Vec<u16> {
        (0..width as usize)
            .map(|i| Self::float_to_u16(self.read_f32_at(a, i, be)) as u16)
            .collect()
    }

    /// Read one half-float sample from a planar row (`rdpx2` of input.c's
    /// half-float readers).
    fn read_f16_at(&self, data: &[u8], idx: usize, be: bool) -> f32 {
        half_to_float(read_u16_at(data, idx, be))
    }

    /// `planar_rgbf16_to_y` (input.c).
    fn planar_rgbf16_to_y(&self, g: &[u8], b: &[u8], r: &[u8], width: i32, be: bool) -> Vec<u16> {
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        let round = 0x2001u32 << (RGB2YUV_SHIFT - 1);
        (0..width as usize)
            .map(|i| {
                let g = Self::float_to_u16(self.read_f16_at(g, i, be)) as u32;
                let b = Self::float_to_u16(self.read_f16_at(b, i, be)) as u32;
                let r = Self::float_to_u16(self.read_f16_at(r, i, be)) as u32;
                let acc = (ry as u32)
                    .wrapping_mul(r)
                    .wrapping_add((gy as u32).wrapping_mul(g))
                    .wrapping_add((by as u32).wrapping_mul(b))
                    .wrapping_add(round);
                ((acc as i32) >> RGB2YUV_SHIFT) as u16
            })
            .collect()
    }

    /// `planar_rgbf16_to_uv` (input.c).
    fn planar_rgbf16_to_uv(
        &self,
        g: &[u8],
        b: &[u8],
        r: &[u8],
        width: i32,
        be: bool,
    ) -> (Vec<u16>, Vec<u16>) {
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        let round = 0x10001u32 << (RGB2YUV_SHIFT - 1);
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        for i in 0..width as usize {
            let g = Self::float_to_u16(self.read_f16_at(g, i, be)) as u32;
            let b = Self::float_to_u16(self.read_f16_at(b, i, be)) as u32;
            let r = Self::float_to_u16(self.read_f16_at(r, i, be)) as u32;
            let acc_u = (ru as u32)
                .wrapping_mul(r)
                .wrapping_add((gu as u32).wrapping_mul(g))
                .wrapping_add((bu as u32).wrapping_mul(b))
                .wrapping_add(round);
            let acc_v = (rv as u32)
                .wrapping_mul(r)
                .wrapping_add((gv as u32).wrapping_mul(g))
                .wrapping_add((bv as u32).wrapping_mul(b))
                .wrapping_add(round);
            u[i] = ((acc_u as i32) >> RGB2YUV_SHIFT) as u16;
            v[i] = ((acc_v as i32) >> RGB2YUV_SHIFT) as u16;
        }
        (u, v)
    }

    /// `planar_rgbf16_to_a` (input.c).
    fn planar_rgbf16_to_a(&self, a: &[u8], width: i32, be: bool) -> Vec<u16> {
        (0..width as usize)
            .map(|i| Self::float_to_u16(self.read_f16_at(a, i, be)) as u16)
            .collect()
    }

    /// One sample of a packed float RGB input, clamped and rounded to 16 bits
    /// (`lrintf(av_clipf(65535.0f * x, 0.0f, 65535.0f))`).
    fn packed_rgb_float_component(
        &self,
        data: &[u8],
        idx: usize,
        target: PackedRgbFloatIn,
    ) -> u16 {
        let value = match target {
            PackedRgbFloatIn::RgbF32 { be } => self.read_f32_at(data, idx, be),
            PackedRgbFloatIn::RgbF16 { be } | PackedRgbFloatIn::RgbaF16 { be } => {
                self.read_f16_at(data, idx, be)
            }
        };
        Self::float_to_u16(value) as u16
    }

    /// `rgbf32*_to_y_c`, `rgbf16*ToY_c`, `rgbaf16*ToY_c` (input.c).
    fn packed_rgb_float_to_y(
        &self,
        data: &[u8],
        width: i32,
        target: PackedRgbFloatIn,
    ) -> Vec<u16> {
        let (ry, gy, by) = (
            self.rgb2yuv[RY_IDX],
            self.rgb2yuv[GY_IDX],
            self.rgb2yuv[BY_IDX],
        );
        let comps = target.components();
        let round = 0x2001u32 << (RGB2YUV_SHIFT - 1);
        (0..width as usize)
            .map(|i| {
                let base = comps * i;
                let r = self.packed_rgb_float_component(data, base, target) as u32;
                let g = self.packed_rgb_float_component(data, base + 1, target) as u32;
                let b = self.packed_rgb_float_component(data, base + 2, target) as u32;
                let acc = (ry as u32)
                    .wrapping_mul(r)
                    .wrapping_add((gy as u32).wrapping_mul(g))
                    .wrapping_add((by as u32).wrapping_mul(b))
                    .wrapping_add(round);
                ((acc as i32) >> RGB2YUV_SHIFT) as u16
            })
            .collect()
    }

    /// `rgbf32*_to_uv[_half]_c`, `rgbf16*ToUV[_half]_c`,
    /// `rgbaf16*ToUV[_half]_c` (input.c).
    fn packed_rgb_float_to_uv(
        &self,
        data: &[u8],
        width: i32,
        target: PackedRgbFloatIn,
        half: bool,
    ) -> (Vec<u16>, Vec<u16>) {
        let (ru, gu, bu) = (
            self.rgb2yuv[RU_IDX],
            self.rgb2yuv[GU_IDX],
            self.rgb2yuv[BU_IDX],
        );
        let (rv, gv, bv) = (
            self.rgb2yuv[RV_IDX],
            self.rgb2yuv[GV_IDX],
            self.rgb2yuv[BV_IDX],
        );
        let comps = target.components();
        let round = 0x10001u32 << (RGB2YUV_SHIFT - 1);
        let mut u = vec![0u16; width as usize];
        let mut v = vec![0u16; width as usize];
        for i in 0..width as usize {
            let (r, g, b) = if half {
                let base0 = 2 * comps * i;
                let base1 = base0 + comps;
                let r0 = self.packed_rgb_float_component(data, base0, target) as i32;
                let r1 = self.packed_rgb_float_component(data, base1, target) as i32;
                let g0 = self.packed_rgb_float_component(data, base0 + 1, target) as i32;
                let g1 = self.packed_rgb_float_component(data, base1 + 1, target) as i32;
                let b0 = self.packed_rgb_float_component(data, base0 + 2, target) as i32;
                let b1 = self.packed_rgb_float_component(data, base1 + 2, target) as i32;
                ((r0 + r1) >> 1, (g0 + g1) >> 1, (b0 + b1) >> 1)
            } else {
                let base = comps * i;
                (
                    self.packed_rgb_float_component(data, base, target) as i32,
                    self.packed_rgb_float_component(data, base + 1, target) as i32,
                    self.packed_rgb_float_component(data, base + 2, target) as i32,
                )
            };
            let r = r as u32;
            let g = g as u32;
            let b = b as u32;
            let acc_u = (ru as u32)
                .wrapping_mul(r)
                .wrapping_add((gu as u32).wrapping_mul(g))
                .wrapping_add((bu as u32).wrapping_mul(b))
                .wrapping_add(round);
            let acc_v = (rv as u32)
                .wrapping_mul(r)
                .wrapping_add((gv as u32).wrapping_mul(g))
                .wrapping_add((bv as u32).wrapping_mul(b))
                .wrapping_add(round);
            u[i] = ((acc_u as i32) >> RGB2YUV_SHIFT) as u16;
            v[i] = ((acc_v as i32) >> RGB2YUV_SHIFT) as u16;
        }
        (u, v)
    }

    /// `rgbaf16*ToA_c` (input.c).
    fn packed_rgbaf16_to_alpha(
        &self,
        data: &[u8],
        width: i32,
        be: bool,
    ) -> Vec<u16> {
        (0..width as usize)
            .map(|i| Self::float_to_u16(self.read_f16_at(data, 4 * i + 3, be)) as u16)
            .collect()
    }

    /// Convert a native-depth planar row into `u16` samples.
    fn planar_u16_row(&self, src: &AVFrame, plane: usize, row: i32, width: i32) -> Vec<u16> {
        let data = self.src_row(src, plane, row);
        if self.src_depth <= 8 {
            data[..width as usize].iter().map(|&b| b as u16).collect()
        } else {
            (0..width as usize).map(|i| self.read_u16(data, i)).collect()
        }
    }

    // ------------------------------------------------------------------
    // horizontal scaling
    // ------------------------------------------------------------------

    fn hscale_from_i16(&self, out: &mut [i32], src: &[i16]) {
        let u16s: Vec<u16> = src.iter().map(|&v| v as u16).collect();
        if self.dst_bpc <= 14 {
            hscale::hscale16to15(out, &u16s, &self.h_lum, 8, true);
        } else {
            hscale::hscale16to19(out, &u16s, &self.h_lum, 8, true);
        }
    }

    /// Horizontal scaling of unsigned 16-bit samples produced by an input
    /// conversion function. `depth` is the pixel format's component depth
    /// (the C hScale16To15/19 look it up from the source descriptor).
    fn hscale_from_u16(&self, out: &mut [i32], src: &[u16], depth: i32) {
        if self.dst_bpc <= 14 {
            hscale::hscale16to15(out, src, &self.h_lum, depth, true);
        } else {
            hscale::hscale16to19(out, src, &self.h_lum, depth, true);
        }
    }

    fn hscale_luma_line(&self, src: &AVFrame, y: i32) -> Vec<i32> {
        let mut out = vec![0i32; self.dst_w as usize];
        match self.lum_in {
            LumIn::Passthrough => {
                let data = self.src_row(src, 0, y);
                if self.src_depth <= 8 {
                    if self.dst_bpc <= 14 {
                        if self.flags & SWS_FAST_BILINEAR != 0 {
                            hscale::hyscale_fast(&mut out, data, self.src_w, self.h_lum_x_inc);
                        } else {
                            hscale::hscale8to15(&mut out, data, &self.h_lum);
                        }
                    } else {
                        hscale::hscale8to19(&mut out, data, &self.h_lum);
                    }
                } else {
                    let u16s = self.planar_u16_row(src, 0, y, self.src_w);
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(
                            &mut out,
                            &u16s,
                            &self.h_lum,
                            self.src_depth,
                            self.src_is_rgb,
                        );
                    } else {
                        hscale::hscale16to19(
                            &mut out,
                            &u16s,
                            &self.h_lum,
                            self.src_depth,
                            self.src_is_rgb,
                        );
                    }
                }
            }
            LumIn::Rgb24 => {
                let data = self.src_row(src, 0, y);
                let conv = self.rgb24_to_y(data, self.src_w, false);
                self.hscale_from_i16(&mut out, &conv);
            }
            LumIn::Bgr24 => {
                let data = self.src_row(src, 0, y);
                let conv = self.rgb24_to_y(data, self.src_w, true);
                self.hscale_from_i16(&mut out, &conv);
            }
            LumIn::Rgb32(p) => {
                let data = self.src_row(src, 0, y);
                let conv = self.rgb32_to_y(data, self.src_w, p);
                self.hscale_from_i16(&mut out, &conv);
            }
            LumIn::Yuyv422 | LumIn::Uyvy422 => {
                // `yuy2ToY_c` / `uyvyToY_c`: pick the luma byte of each
                // packed pair, then the configured hscale kernel.
                let data = self.src_row(src, 0, y);
                let phase = if matches!(self.lum_in, LumIn::Yuyv422) { 0 } else { 1 };
                let mut line: Vec<u8> = (0..self.src_w as usize)
                    .map(|i| data[2 * i + phase])
                    .collect();
                if self.dst_bpc <= 14 {
                    if self.flags & SWS_FAST_BILINEAR != 0 {
                        // hyscale_fast reads src[xx + 1]; upstream's buffer has
                        // padding, ours needs an explicit tail sample.
                        line.push(*line.last().unwrap());
                        hscale::hyscale_fast(&mut out, &line, self.src_w, self.h_lum_x_inc);
                    } else {
                        hscale::hscale8to15(&mut out, &line, &self.h_lum);
                    }
                } else {
                    hscale::hscale8to19(&mut out, &line, &self.h_lum);
                }
            }
            LumIn::Vyu444 => {
                // `vyuToY_c`: luma is byte 1 of each V,Y,U triple.
                let data = self.src_row(src, 0, y);
                let mut line: Vec<u8> = (0..self.src_w as usize)
                    .map(|i| data[3 * i + 1])
                    .collect();
                if self.dst_bpc <= 14 {
                    if self.flags & SWS_FAST_BILINEAR != 0 {
                        line.push(*line.last().unwrap());
                        hscale::hyscale_fast(&mut out, &line, self.src_w, self.h_lum_x_inc);
                    } else {
                        hscale::hscale8to15(&mut out, &line, &self.h_lum);
                    }
                } else {
                    hscale::hscale8to19(&mut out, &line, &self.h_lum);
                }
            }
            LumIn::Rgb64 {
                bgr,
                components,
                be,
            } => {
                // `rgb48ToY_c` / `rgb64ToY_c` produce u16 samples.
                let data = self.src_row(src, 0, y);
                let conv = self.rgb64_to_y(data, self.src_w, bgr, components, be);
                if self.dst_bpc <= 14 {
                    hscale::hscale16to15(&mut out, &conv, &self.h_lum, 16, true);
                } else {
                    hscale::hscale16to19(&mut out, &conv, &self.h_lum, 16, true);
                }
            }
            LumIn::PackedYuv(p) => {
                let data = self.src_row(src, 0, y);
                match p.read_y(data, self.src_w) {
                    InputLine::U8(mut line) => {
                        if self.dst_bpc <= 14 {
                            if self.flags & SWS_FAST_BILINEAR != 0 {
                                line.push(*line.last().unwrap());
                                hscale::hyscale_fast(
                                    &mut out,
                                    &line,
                                    self.src_w,
                                    self.h_lum_x_inc,
                                );
                            } else {
                                hscale::hscale8to15(&mut out, &line, &self.h_lum);
                            }
                        } else {
                            hscale::hscale8to19(&mut out, &line, &self.h_lum);
                        }
                    }
                    InputLine::U16(line) => {
                        let depth = p.depth();
                        if self.dst_bpc <= 14 {
                            hscale::hscale16to15(
                                &mut out,
                                &line,
                                &self.h_lum,
                                depth,
                                false,
                            );
                        } else {
                            hscale::hscale16to19(
                                &mut out,
                                &line,
                                &self.h_lum,
                                depth,
                                false,
                            );
                        }
                    }
                }
            }
            LumIn::PackedRgbFloat(target) => {
                let data = self.src_row(src, 0, y);
                let conv = self.packed_rgb_float_to_y(data, self.src_w, target);
                self.hscale_from_u16(&mut out, &conv, 16);
            }
            LumIn::P01x { shift, be } => {
                // `p010LEToY_c` / `p016LEToY_c`: value >> shift, then the
                // 16-bit hscale with the source depth.
                let data = self.src_row(src, 0, y);
                let n = self.src_w as usize;
                let conv: Vec<u16> =
                    (0..n).map(|i| read_u16_at(data, i, be) >> shift).collect();
                if self.dst_bpc <= 14 {
                    hscale::hscale16to15(&mut out, &conv, &self.h_lum, self.src_depth, false);
                } else {
                    hscale::hscale16to19(&mut out, &conv, &self.h_lum, self.src_depth, false);
                }
            }
            LumIn::PlanarRgb { kind, be } => {
                // `readLumPlanar`: G/B/R are planes 0/1/2.
                let g = self.src_row(src, 0, y);
                let b = self.src_row(src, 1, y);
                let r = self.src_row(src, 2, y);
                let conv = match kind {
                    PlanarRgbIn::U8 => self.planar_rgb_to_y(g, b, r, self.src_w),
                    PlanarRgbIn::U16 { bpc, rdpx_shift } => {
                        self.planar_rgb16_to_y(g, b, r, self.src_w, bpc, rdpx_shift, be)
                    }
                    PlanarRgbIn::F32 => self.planar_rgbf32_to_y(g, b, r, self.src_w, be),
                    PlanarRgbIn::F16 => self.planar_rgbf16_to_y(g, b, r, self.src_w, be),
                };
                self.hscale_from_u16(&mut out, &conv, kind.hscale_depth());
            }
        }
        if let Some(rc) = &self.lum_range {
            if self.dst_bpc <= 14 {
                for v in out.iter_mut() {
                    let y = ((*v as i64 * rc.coeff as i64) + rc.offset) >> 14;
                    *v = (y as i32).min((1 << 15) - 1);
                }
            } else {
                // `lumRangeToJpeg16_c` / `lumRangeFromJpeg16_c`
                for v in out.iter_mut() {
                    let y = ((*v as i64 * rc.coeff as i64) + rc.offset) >> 18;
                    *v = (y as i32).min((1 << 19) - 1);
                }
            }
        }
        out
    }

    /// Horizontally scaled alpha lines: plane 3 goes through the luma
    /// filter (`hLumFilter`) exactly like plane 0.
    fn hscale_alpha_line(&self, src: &AVFrame, y: i32) -> Vec<i32> {
        let mut out = vec![0i32; self.dst_w as usize];
        if self.src_fmt == crate::fmt::AV_PIX_FMT_YA8 {
            // `alpToYV12 = uyvyToY_c` for YA8: alpha is the odd byte of the
            // interleaved Y/A plane.
            let data = self.src_row(src, 0, y);
            let line: Vec<u8> = (0..self.src_w as usize).map(|i| data[2 * i + 1]).collect();
            if self.dst_bpc <= 14 {
                hscale::hscale8to15(&mut out, &line, &self.h_lum);
            } else {
                hscale::hscale8to19(&mut out, &line, &self.h_lum);
            }
            return out;
        }
        if matches!(
            self.src_fmt,
            AV_PIX_FMT_RGBA | AV_PIX_FMT_BGRA | AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR
        ) {
            // `rgbaToA_c` (alpha at byte 3) / `abgrToA_c` (alpha at byte 0):
            // expand the 8-bit alpha to 15 bits, then the 16-bit hscale
            // (packed RGB sources have srcBpc = 16).
            let data = self.src_row(src, 0, y);
            let alpha_first = matches!(self.src_fmt, AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR);
            let a: Vec<u16> = (0..self.src_w as usize)
                .map(|i| {
                    let v = data[4 * i + if alpha_first { 0 } else { 3 }] as u16;
                    (v << 6) | (v >> 2)
                })
                .collect();
            if self.dst_bpc <= 14 {
                hscale::hscale16to15(&mut out, &a, &self.h_lum, 8, true);
            } else {
                hscale::hscale16to19(&mut out, &a, &self.h_lum, 8, true);
            }
            return out;
        }
        if matches!(
            self.src_fmt,
            crate::fmt::AV_PIX_FMT_RGBA64LE
                | crate::fmt::AV_PIX_FMT_RGBA64BE
                | crate::fmt::AV_PIX_FMT_BGRA64LE
                | crate::fmt::AV_PIX_FMT_BGRA64BE
        ) {
            // `rgba64leToA_c` / `rgba64beToA_c`: the raw 16-bit alpha sample.
            let data = self.src_row(src, 0, y);
            let be = fmt::is_be(self.src_fmt);
            let a: Vec<u16> = (0..self.src_w as usize)
                .map(|i| read_u16_at(data, 4 * i + 3, be))
                .collect();
            if self.dst_bpc <= 14 {
                hscale::hscale16to15(&mut out, &a, &self.h_lum, 16, true);
            } else {
                hscale::hscale16to19(&mut out, &a, &self.h_lum, 16, true);
            }
            return out;
        }
        if let LumIn::PackedYuv(p) = self.lum_in {
            let data = self.src_row(src, 0, y);
            match p.read_alpha(data, self.src_w) {
                Some(InputLine::U8(line)) => {
                    if self.dst_bpc <= 14 {
                        hscale::hscale8to15(&mut out, &line, &self.h_lum);
                    } else {
                        hscale::hscale8to19(&mut out, &line, &self.h_lum);
                    }
                }
                Some(InputLine::U16(line)) => {
                    let depth = p.depth();
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut out, &line, &self.h_lum, depth, false);
                    } else {
                        hscale::hscale16to19(&mut out, &line, &self.h_lum, depth, false);
                    }
                }
                None => {}
            }
            return out;
        }
        if let LumIn::PackedRgbFloat(target) = self.lum_in {
            if let PackedRgbFloatIn::RgbaF16 { be } = target {
                let data = self.src_row(src, 0, y);
                let line = self.packed_rgbaf16_to_alpha(data, self.src_w, be);
                self.hscale_from_u16(&mut out, &line, 16);
            }
            return out;
        }
        if let LumIn::PlanarRgb { kind, be } = self.lum_in {
            // `readAlpPlanar`: alpha is plane 3, expanded to the 14-bit
            // intermediate, then the 16-bit hscale (planar RGB sources have
            // srcBpc = 16).
            let data = self.src_row(src, 3, y);
            let a: Vec<u16> = match kind {
                PlanarRgbIn::U8 => data[..self.src_w as usize]
                    .iter()
                    .map(|&v| (v as u16) << 6)
                    .collect(),
                PlanarRgbIn::U16 { bpc, .. } => self.planar_rgb16_to_a(data, self.src_w, bpc, be),
                PlanarRgbIn::F32 => self.planar_rgbf32_to_a(data, self.src_w, be),
                PlanarRgbIn::F16 => self.planar_rgbf16_to_a(data, self.src_w, be),
            };
            let depth = kind.hscale_depth();
            if self.dst_bpc <= 14 {
                hscale::hscale16to15(&mut out, &a, &self.h_lum, depth, true);
            } else {
                hscale::hscale16to19(&mut out, &a, &self.h_lum, depth, true);
            }
            return out;
        }
        let data = self.src_row(src, 3, y);
        if self.src_depth <= 8 {
            if self.dst_bpc <= 14 {
                hscale::hscale8to15(&mut out, data, &self.h_lum);
            } else {
                hscale::hscale8to19(&mut out, data, &self.h_lum);
            }
        } else {
            let u16s = self.planar_u16_row(src, 3, y, self.src_w);
            if self.dst_bpc <= 14 {
                hscale::hscale16to15(&mut out, &u16s, &self.h_lum, self.src_depth, self.src_is_rgb);
            } else {
                hscale::hscale16to19(&mut out, &u16s, &self.h_lum, self.src_depth, self.src_is_rgb);
            }
        }
        out
    }

    /// Horizontally scaled chroma lines indexed by source chroma row.
    fn hscale_chroma_lines(&self, src: &AVFrame) -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
        let n = self.chr_src_h as usize;
        if matches!(self.chr_in, ChrIn::Ones) {
            let ones = if self.dst_bpc <= 14 { 1 << 14 } else { 1 << 18 };
            let line = vec![ones; self.chr_dst_w as usize];
            return (vec![line.clone(); n], vec![line; n]);
        }
        let mut us = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        for row in 0..self.chr_src_h {
            let mut u = vec![0i32; self.chr_dst_w as usize];
            let mut v = vec![0i32; self.chr_dst_w as usize];
            match self.chr_in {
                ChrIn::Passthrough => {
                    if self.src_depth <= 8 {
                        if self.dst_bpc <= 14 {
                            if self.flags & SWS_FAST_BILINEAR != 0 {
                                hscale::hcscale_fast(
                                    &mut u,
                                    &mut v,
                                    self.src_row(src, 1, row),
                                    self.src_row(src, 2, row),
                                    self.chr_src_w,
                                    self.h_chr_x_inc,
                                );
                            } else {
                                hscale::hscale8to15(
                                    &mut u,
                                    self.src_row(src, 1, row),
                                    &self.h_chr,
                                );
                                hscale::hscale8to15(
                                    &mut v,
                                    self.src_row(src, 2, row),
                                    &self.h_chr,
                                );
                            }
                        } else {
                            hscale::hscale8to19(&mut u, self.src_row(src, 1, row), &self.h_chr);
                            hscale::hscale8to19(&mut v, self.src_row(src, 2, row), &self.h_chr);
                        }
                    } else {
                        let uu = self.planar_u16_row(src, 1, row, self.chr_src_w);
                        let vv = self.planar_u16_row(src, 2, row, self.chr_src_w);
                        if self.dst_bpc <= 14 {
                            hscale::hscale16to15(
                                &mut u, &uu, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                            hscale::hscale16to15(
                                &mut v, &vv, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                        } else {
                            hscale::hscale16to19(
                                &mut u, &uu, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                            hscale::hscale16to19(
                                &mut v, &vv, &self.h_chr, self.src_depth, self.src_is_rgb,
                            );
                        }
                    }
                }
                ChrIn::Rgb24Half | ChrIn::Rgb24Full => {
                    let data = self.src_row(src, 0, row);
                    let half = matches!(self.chr_in, ChrIn::Rgb24Half);
                    let (cu, cv) = self.rgb24_to_uv(data, self.chr_src_w, half);
                    let cu: Vec<u16> = cu.iter().map(|&x| x as u16).collect();
                    let cv: Vec<u16> = cv.iter().map(|&x| x as u16).collect();
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 8, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 8, true);
                    }
                }
                ChrIn::Rgb32Half(p) | ChrIn::Rgb32Full(p) => {
                    let data = self.src_row(src, 0, row);
                    let half = matches!(self.chr_in, ChrIn::Rgb32Half(_));
                    let (cu, cv) = self.rgb32_to_uv(data, self.chr_src_w, half, p);
                    let cu: Vec<u16> = cu.iter().map(|&x| x as u16).collect();
                    let cv: Vec<u16> = cv.iter().map(|&x| x as u16).collect();
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 8, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 8, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 8, true);
                    }
                }
                ChrIn::Ones => {
                    // handled above
                }
                ChrIn::PlanarRgb { kind, be } | ChrIn::PlanarRgbHalf { kind, be } => {
                    // `chr_convert`: the G plane follows the luma row
                    // (`sp0 = (sliceY - (plane0.sliceY >> vsub)) << vsub`),
                    // while B/R follow the chroma row (`sp1`). With horizontal
                    // subsampling `gbr24pToUV_half_c` replaces
                    // `planar_rgb_to_uv` and reads two samples per output.
                    let g_row = row << self.chr_src_v_sub;
                    let g = self.src_row(src, 0, g_row);
                    let b = self.src_row(src, 1, row);
                    let r = self.src_row(src, 2, row);
                    let (cu, cv) = match kind {
                        PlanarRgbIn::U8 => {
                            if matches!(self.chr_in, ChrIn::PlanarRgbHalf { .. }) {
                                self.gbr24p_to_uv_half(g, b, r, self.chr_src_w)
                            } else {
                                self.planar_rgb_to_uv(g, b, r, self.chr_src_w)
                            }
                        }
                        PlanarRgbIn::U16 { bpc, rdpx_shift } => self
                            .planar_rgb16_to_uv(g, b, r, self.chr_src_w, bpc, rdpx_shift, be),
                        PlanarRgbIn::F32 => self.planar_rgbf32_to_uv(g, b, r, self.chr_src_w, be),
                        PlanarRgbIn::F16 => self.planar_rgbf16_to_uv(g, b, r, self.chr_src_w, be),
                    };
                    let depth = kind.hscale_depth();
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, depth, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, depth, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, depth, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, depth, true);
                    }
                }
                ChrIn::PackedYuv(p) => {
                    let data = self.src_row(src, 0, row);
                    match p.read_uv(data, self.chr_src_w) {
                        (InputLine::U8(mut cu), InputLine::U8(mut cv)) => {
                            if self.dst_bpc <= 14 {
                                if self.flags & SWS_FAST_BILINEAR != 0 {
                                    cu.push(*cu.last().unwrap());
                                    cv.push(*cv.last().unwrap());
                                    hscale::hcscale_fast(
                                        &mut u,
                                        &mut v,
                                        &cu,
                                        &cv,
                                        self.chr_src_w,
                                        self.h_chr_x_inc,
                                    );
                                } else {
                                    hscale::hscale8to15(&mut u, &cu, &self.h_chr);
                                    hscale::hscale8to15(&mut v, &cv, &self.h_chr);
                                }
                            } else {
                                hscale::hscale8to19(&mut u, &cu, &self.h_chr);
                                hscale::hscale8to19(&mut v, &cv, &self.h_chr);
                            }
                        }
                        (InputLine::U16(cu), InputLine::U16(cv)) => {
                            let depth = p.depth();
                            if self.dst_bpc <= 14 {
                                hscale::hscale16to15(
                                    &mut u,
                                    &cu,
                                    &self.h_chr,
                                    depth,
                                    false,
                                );
                                hscale::hscale16to15(
                                    &mut v,
                                    &cv,
                                    &self.h_chr,
                                    depth,
                                    false,
                                );
                            } else {
                                hscale::hscale16to19(
                                    &mut u,
                                    &cu,
                                    &self.h_chr,
                                    depth,
                                    false,
                                );
                                hscale::hscale16to19(
                                    &mut v,
                                    &cv,
                                    &self.h_chr,
                                    depth,
                                    false,
                                );
                            }
                        }
                        _ => unreachable!("mixed 8-bit/16-bit packed YUV lines"),
                    }
                }
                ChrIn::PackedRgbFloat { target, half } => {
                    let data = self.src_row(src, 0, row);
                    let (cu, cv) =
                        self.packed_rgb_float_to_uv(data, self.chr_src_w, target, half);
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 16, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 16, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 16, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 16, true);
                    }
                }
                ChrIn::Yuyv422 | ChrIn::Uyvy422 | ChrIn::Yvyu422 | ChrIn::Vyu444 | ChrIn::Nv12 | ChrIn::Nv21 | ChrIn::Nv24 { .. } => {
                    // `yuy2ToUV_c` / `uyvyToUV_c` / `nv12ToUV_c` /
                    // `nv21ToUV_c` (NV24/NV42 reuse the semi-planar reader).
                    let data = match self.chr_in {
                        ChrIn::Nv12 | ChrIn::Nv21 | ChrIn::Nv24 { .. } => self.src_row(src, 1, row),
                        _ => self.src_row(src, 0, row),
                    };
                    let mut cu = vec![0u8; self.chr_src_w as usize];
                    let mut cv = vec![0u8; self.chr_src_w as usize];
                    match self.chr_in {
                        ChrIn::Yuyv422 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[4 * i + 1];
                                cv[i] = data[4 * i + 3];
                            }
                        }
                        ChrIn::Uyvy422 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[4 * i];
                                cv[i] = data[4 * i + 2];
                            }
                        }
                        ChrIn::Yvyu422 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[4 * i + 3];
                                cv[i] = data[4 * i + 1];
                            }
                        }
                        ChrIn::Vyu444 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[3 * i + 2];
                                cv[i] = data[3 * i];
                            }
                        }
                        ChrIn::Nv12 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[2 * i];
                                cv[i] = data[2 * i + 1];
                            }
                        }
                        ChrIn::Nv21 => {
                            for i in 0..self.chr_src_w as usize {
                                cu[i] = data[2 * i + 1];
                                cv[i] = data[2 * i];
                            }
                        }
                        ChrIn::Nv24 { swap } => {
                            for i in 0..self.chr_src_w as usize {
                                if swap {
                                    cu[i] = data[2 * i + 1];
                                    cv[i] = data[2 * i];
                                } else {
                                    cu[i] = data[2 * i];
                                    cv[i] = data[2 * i + 1];
                                }
                            }
                        }
                        _ => {}
                    }
                    if self.dst_bpc <= 14 {
                        if self.flags & SWS_FAST_BILINEAR != 0 {
                            // hcscale_fast reads src[xx + 1]; add the tail sample.
                            cu.push(*cu.last().unwrap());
                            cv.push(*cv.last().unwrap());
                            hscale::hcscale_fast(
                                &mut u,
                                &mut v,
                                &cu,
                                &cv,
                                self.chr_src_w,
                                self.h_chr_x_inc,
                            );
                        } else {
                            hscale::hscale8to15(&mut u, &cu, &self.h_chr);
                            hscale::hscale8to15(&mut v, &cv, &self.h_chr);
                        }
                    } else {
                        hscale::hscale8to19(&mut u, &cu, &self.h_chr);
                        hscale::hscale8to19(&mut v, &cv, &self.h_chr);
                    }
                }
                ChrIn::Rgb64Half {
                    bgr,
                    components,
                    be,
                }
                | ChrIn::Rgb64Full {
                    bgr,
                    components,
                    be,
                } => {
                    // `rgb48ToUV_c` / `rgb48ToUV_half_c` / `rgb64ToUV_c` /
                    // `rgb64ToUV_half_c`.
                    let data = self.src_row(src, 0, row);
                    let half = matches!(self.chr_in, ChrIn::Rgb64Half { .. });
                    let (cu, cv) =
                        self.rgb64_to_uv(data, self.chr_src_w, half, bgr, components, be);
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, 16, true);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, 16, true);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, 16, true);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, 16, true);
                    }
                }
                ChrIn::P01x { shift, be } => {
                    // `p010LEToUV_c` / `p016LEToUV_c`: the interleaved UV
                    // plane, each sample shifted into the intermediate range.
                    let data = self.src_row(src, 1, row);
                    let n = self.chr_src_w as usize;
                    let mut cu = vec![0u16; n];
                    let mut cv = vec![0u16; n];
                    for i in 0..n {
                        cu[i] = read_u16_at(data, 2 * i, be) >> shift;
                        cv[i] = read_u16_at(data, 2 * i + 1, be) >> shift;
                    }
                    if self.dst_bpc <= 14 {
                        hscale::hscale16to15(&mut u, &cu, &self.h_chr, self.src_depth, false);
                        hscale::hscale16to15(&mut v, &cv, &self.h_chr, self.src_depth, false);
                    } else {
                        hscale::hscale16to19(&mut u, &cu, &self.h_chr, self.src_depth, false);
                        hscale::hscale16to19(&mut v, &cv, &self.h_chr, self.src_depth, false);
                    }
                }
            }
            if let Some(rc) = &self.chr_range {
                if self.dst_bpc <= 14 {
                    for buf in [&mut u, &mut v] {
                        for x in buf.iter_mut() {
                            let y = ((*x as i64 * rc.coeff as i64) + rc.offset) >> 14;
                            *x = (y as i32).min((1 << 15) - 1);
                        }
                    }
                } else {
                    // `chrRangeToJpeg16_c` / `chrRangeFromJpeg16_c`
                    for buf in [&mut u, &mut v] {
                        for x in buf.iter_mut() {
                            let y = ((*x as i64 * rc.coeff as i64) + rc.offset) >> 18;
                            *x = (y as i32).min((1 << 19) - 1);
                        }
                    }
                }
            }
            us.push(u);
            vs.push(v);
        }
        (us, vs)
    }

    // ------------------------------------------------------------------
    // output
    // ------------------------------------------------------------------

    fn dither_row(&self, y: i32) -> &'static [u8; 8] {
        // `should_dither = isNBPS(src) || is16BPS(src)`: float sources
        // (depth 32) use the neutral dither, exactly like 8-bit ones.
        if (9..=16).contains(&self.src_depth) {
            &DITHER_8X8_128[(y & 7) as usize]
        } else {
            &PB_64
        }
    }

    pub fn run(&self, src: &AVFrame, dst: &mut PlaneBufs) -> Result<(), SwsError> {
        let mut lum_lines: Vec<Vec<i32>> = Vec::with_capacity(self.src_h as usize);
        for y in 0..self.src_h {
            lum_lines.push(self.hscale_luma_line(src, y));
        }
        let (chr_u, chr_v) = self.hscale_chroma_lines(src);
        let alpha_lines: Vec<Vec<i32>> = if self.has_alpha {
            (0..self.src_h).map(|y| self.hscale_alpha_line(src, y)).collect()
        } else {
            Vec::new()
        };

        match self.out {
            Out::Planar { depth } => {
                self.run_planar(&lum_lines, &chr_u, &chr_v, &alpha_lines, dst, depth)
            }
            Out::PlanarRgb { depth, msb, float } => self.run_planar_rgb(
                &lum_lines,
                &chr_u,
                &chr_v,
                &alpha_lines,
                dst,
                depth,
                msb,
                float,
            ),
            Out::Packed8 { target, full } => {
                self.run_packed(&lum_lines, &chr_u, &chr_v, &alpha_lines, dst, target, full)
            }
            Out::Packed16 { target, full } => {
                self.run_packed16(&lum_lines, &chr_u, &chr_v, &alpha_lines, dst, target, full)
            }
            Out::PackedYuv { target } => {
                self.run_packed_yuv(&lum_lines, &chr_u, &chr_v, &alpha_lines, dst, target)
            }
            Out::Ya { target } => self.run_ya(&lum_lines, &alpha_lines, dst, target),
            Out::Mono { black } => self.run_mono(&lum_lines, dst, black),
        }
    }

    fn run_planar(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        depth: i32,
    ) -> Result<(), SwsError> {
        if !((8..=14).contains(&depth) || depth == 16 || depth == 32) {
            return Err(SwsError(-22));
        }
        let semi = fmt::is_semi_planar_yuv(self.dst_fmt);
        let high = fmt::is_data_in_high_bits(self.dst_fmt);
        let planar_yuv = fmt::is_planar_yuv(self.dst_fmt);
        // Writer selection of `ff_sws_init_output_funcs`:
        // - semi-planar 10/12-bit in the high bits -> `yuv2p01xl1/lX/cX`
        //   (P010/P012/P210/P410/...), 16-bit -> `yuv2plane1_16` +
        //   `yuv2nv12cX_16`, 10-bit in the low bits -> the same P01x writers
        //   with a zero output shift (NV20);
        // - planar MSB YUV (yuv444p10msb/12msb) -> `yuv2msbplane1/X`;
        // - grayf32 -> `yuv2plane1/X_float`;
        // - everything else planar/gray -> `yuv2plane1/X`.
        let writer = if semi {
            if depth <= 8 {
                PlanarWriter::Normal
            } else if depth == 16 {
                PlanarWriter::Semi16
            } else if high && (depth == 10 || depth == 12) {
                PlanarWriter::Shifted {
                    out_shift: 16 - depth,
                }
            } else if !high && depth == 10 {
                PlanarWriter::Shifted { out_shift: 0 }
            } else {
                return Err(SwsError(-22));
            }
        } else if planar_yuv && high {
            if depth == 10 || depth == 12 {
                PlanarWriter::Shifted {
                    out_shift: 16 - depth,
                }
            } else {
                return Err(SwsError(-22));
            }
        } else if depth == 32 {
            // `yuv2plane1_float_c` / `yuv2planeX_float_c` (grayf32 only).
            if fmt::is_float(self.dst_fmt) && fmt::is_gray(self.dst_fmt) {
                PlanarWriter::Float {
                    be: fmt::is_be(self.dst_fmt),
                }
            } else {
                return Err(SwsError(-22));
            }
        } else if planar_yuv || (fmt::is_gray(self.dst_fmt) && !fmt::is_alpha(self.dst_fmt)) {
            PlanarWriter::Normal
        } else {
            // Packed YUV / palette destinations have no ported
            // general-graph writer.
            return Err(SwsError(-22));
        };
        if !self.has_alpha && !dst.data[3].is_empty() {
            // `ff_swscale`: an alpha destination without an alpha source is
            // filled with the maximum value.
            if depth > 8 {
                let val: u16 = (0xFFFFu32 >> (16 - depth)) as u16;
                let bytes = if fmt::is_be(self.dst_fmt) {
                    val.to_be_bytes()
                } else {
                    val.to_le_bytes()
                };
                for c in dst.data[3].chunks_exact_mut(2) {
                    c.copy_from_slice(&bytes);
                }
            } else {
                dst.data[3].fill(255);
            }
        }
        let be = fmt::is_be(self.dst_fmt);
        for y in 0..self.dst_h {
            let first = self.v_lum.pos[y as usize] as usize;
            let fsize = self.v_lum.size as usize;
            let filter = &self.v_lum.coeff[y as usize * fsize..(y as usize + 1) * fsize];
            let dither = self.dither_row(y);
            let row_stride = dst.stride[0] as usize;
            let bytes_per_sample = if depth > 16 { 4 } else if depth > 8 { 2 } else { 1 };
            let row_len = self.dst_w as usize * bytes_per_sample;
            {
                let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
                match writer {
                    PlanarWriter::Shifted { out_shift } => {
                        if fsize == 1 {
                            write_plane1_shifted(
                                &lum_lines[first], dest, depth, out_shift, be,
                            );
                        } else {
                            let lines: Vec<&[i32]> =
                                (0..fsize).map(|j| lum_lines[first + j].as_slice()).collect();
                            write_plane_x_shifted(filter, &lines, dest, depth, out_shift, be);
                        }
                    }
                    PlanarWriter::Float { be: float_be } => {
                        if fsize == 1 {
                            write_plane1_float(&lum_lines[first], dest, float_be);
                        } else {
                            let lines: Vec<&[i32]> =
                                (0..fsize).map(|j| lum_lines[first + j].as_slice()).collect();
                            write_plane_x_float(filter, &lines, dest, float_be);
                        }
                    }
                    PlanarWriter::Normal | PlanarWriter::Semi16 => {
                        if fsize == 1 {
                            write_plane1(&lum_lines[first], dest, depth, dither, 0, be);
                        } else {
                            let lines: Vec<&[i32]> =
                                (0..fsize).map(|j| lum_lines[first + j].as_slice()).collect();
                            write_plane_x(filter, &lines, dest, depth, dither, 0, be);
                        }
                    }
                }
            }
            if self.has_alpha && !dst.data[3].is_empty() {
                // `lum_planar_vscale` alpha block: same vLum filter and
                // luma dither, written to plane 3.
                let row_stride = dst.stride[3] as usize;
                let dest = &mut dst.data[3][y as usize * row_stride..][..row_len];
                if fsize == 1 {
                    write_plane1(&alpha_lines[first], dest, depth, dither, 0, be);
                } else {
                    let lines: Vec<&[i32]> =
                        (0..fsize).map(|j| alpha_lines[first + j].as_slice()).collect();
                    write_plane_x(filter, &lines, dest, depth, dither, 0, be);
                }
            }

            if y & ((1 << self.chr_dst_v_sub) - 1) != 0 {
                continue;
            }
            if dst.data[1].is_empty() {
                // gray destination: upstream creates no chroma vscale descriptor
                continue;
            }
            let cy = y >> self.chr_dst_v_sub;
            let first = self.v_chr.pos[cy as usize] as usize;
            let fsize = self.v_chr.size as usize;
            let filter = &self.v_chr.coeff[cy as usize * fsize..(cy as usize + 1) * fsize];
            let dither = self.dither_row(cy);
            if semi {
                match writer {
                    PlanarWriter::Normal => {
                        // `yuv2nv12cX_c`: interleave U/V into plane 1 with
                        // the chroma dither (U at i&7, V at (i+3)&7).
                        let swapped = fmt::is_swapped_chroma(self.dst_fmt);
                        let row_stride = dst.stride[1] as usize;
                        let row_len = 2 * self.chr_dst_w as usize;
                        let dest = &mut dst.data[1][cy as usize * row_stride..][..row_len];
                        for i in 0..self.chr_dst_w as usize {
                            let mut u: i32 = (dither[i & 7] as i32) << 12;
                            let mut v: i32 = (dither[(i + 3) & 7] as i32) << 12;
                            for j in 0..fsize {
                                u = u.wrapping_add(
                                    chr_u[first + j][i].wrapping_mul(filter[j] as i32),
                                );
                                v = v.wrapping_add(
                                    chr_v[first + j][i].wrapping_mul(filter[j] as i32),
                                );
                            }
                            let (ub, vb) = (av_clip_uint8(u >> 19), av_clip_uint8(v >> 19));
                            if swapped {
                                dest[2 * i] = vb;
                                dest[2 * i + 1] = ub;
                            } else {
                                dest[2 * i] = ub;
                                dest[2 * i + 1] = vb;
                            }
                        }
                    }
                    PlanarWriter::Semi16 => {
                        let row_stride = dst.stride[1] as usize;
                        let row_len = 4 * self.chr_dst_w as usize;
                        let dest = &mut dst.data[1][cy as usize * row_stride..][..row_len];
                        let us: Vec<&[i32]> =
                            (0..fsize).map(|j| chr_u[first + j].as_slice()).collect();
                        let vs: Vec<&[i32]> =
                            (0..fsize).map(|j| chr_v[first + j].as_slice()).collect();
                        write_chroma16(filter, &us, &vs, dest, be);
                    }
                    PlanarWriter::Shifted { out_shift } => {
                        // `yuv2p01xcX_c`: U at 2*i, V at 2*i+1, no dither.
                        let row_stride = dst.stride[1] as usize;
                        let row_len = 4 * self.chr_dst_w as usize;
                        let dest = &mut dst.data[1][cy as usize * row_stride..][..row_len];
                        let us: Vec<&[i32]> =
                            (0..fsize).map(|j| chr_u[first + j].as_slice()).collect();
                        let vs: Vec<&[i32]> =
                            (0..fsize).map(|j| chr_v[first + j].as_slice()).collect();
                        write_chroma_x_shifted(filter, &us, &vs, dest, depth, out_shift, be);
                    }
                    PlanarWriter::Float { .. } => {}
                }
                continue;
            }
            for (plane, lines) in [(1usize, chr_u), (2usize, chr_v)] {
                let off = if plane == 1 { 0 } else { 3 };
                let row_stride = dst.stride[plane] as usize;
                let row_len = self.chr_dst_w as usize * bytes_per_sample;
                let dest = &mut dst.data[plane][cy as usize * row_stride..][..row_len];
                match writer {
                    PlanarWriter::Shifted { out_shift } => {
                        if fsize == 1 {
                            write_plane1_shifted(&lines[first], dest, depth, out_shift, be);
                        } else {
                            let ls: Vec<&[i32]> =
                                (0..fsize).map(|j| lines[first + j].as_slice()).collect();
                            write_plane_x_shifted(filter, &ls, dest, depth, out_shift, be);
                        }
                    }
                    PlanarWriter::Normal | PlanarWriter::Semi16 => {
                        if fsize == 1 {
                            write_plane1(&lines[first], dest, depth, dither, off, be);
                        } else {
                            let ls: Vec<&[i32]> =
                                (0..fsize).map(|j| lines[first + j].as_slice()).collect();
                            write_plane_x(filter, &ls, dest, depth, dither, off, be);
                        }
                    }
                    PlanarWriter::Float { .. } => {}
                }
            }
        }
        Ok(())
    }

    /// `yuv2gbrp_full_X_c` (+ `yuv2gbrpmsb_full_X_c`) and
    /// `yuv2gbrp16_full_X_c`: the planar RGB(A) output stage.
    #[allow(clippy::too_many_arguments)]
    fn run_planar_rgb(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        depth: i32,
        msb: bool,
        float: bool,
    ) -> Result<(), SwsError> {
        if !self.has_alpha && !dst.data[3].is_empty() {
            // `ff_swscale`: an alpha destination without an alpha source is
            // filled with the maximum value (`fillPlane16/32(..., alpha = 1)`).
            if float && depth == 32 {
                let bytes = if fmt::is_be(self.dst_fmt) {
                    1.0f32.to_be_bytes()
                } else {
                    1.0f32.to_le_bytes()
                };
                for c in dst.data[3].chunks_exact_mut(4) {
                    c.copy_from_slice(&bytes);
                }
            } else if depth > 8 {
                let val: u16 = (0xFFFFu32 >> (16 - depth)) as u16;
                let bytes = if fmt::is_be(self.dst_fmt) {
                    val.to_be_bytes()
                } else {
                    val.to_le_bytes()
                };
                for c in dst.data[3].chunks_exact_mut(2) {
                    c.copy_from_slice(&bytes);
                }
            } else {
                dst.data[3].fill(255);
            }
        }
        let stride = dst.stride;
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfirst = self.v_chr.pos[cy] as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let u_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_u[cfirst + j].as_slice()).collect();
            let v_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_v[cfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            if float && depth == 32 {
                self.gbrpf32_x(
                    dst, y, stride, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src,
                );
            } else if depth == 16 {
                self.gbrp16_x(
                    dst, y, stride, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src,
                );
            } else {
                self.gbrp_x(
                    dst, y, stride, depth, msb, &lum_src, lfilter, &u_src, &v_src, cfilter,
                    &a_src,
                );
            }
        }
        Ok(())
    }

    /// One pixel of `yuv2gbrp_full_X_c`'s YUV -> RGB stage, shared by the
    /// planar-RGB writers: returns `(R, G, B, A)` at the writer's precision.
    #[allow(clippy::too_many_arguments)]
    fn gbrp_pixel(
        &self,
        i: usize,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
        sh: i32,
    ) -> (i32, i32, i32, i32) {
        let t = self.yuv2rgb.as_ref().expect("tables");
        let mut yy: i32 = 1 << 9;
        let mut uu: i32 = (1 << 9) - (128 << 19);
        let mut vv: i32 = (1 << 9) - (128 << 19);
        for j in 0..lum.len() {
            yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
        }
        for j in 0..u.len() {
            uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
            vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
        }
        yy >>= 10;
        uu >>= 10;
        vv >>= 10;
        let mut aa = 0i32;
        if self.has_alpha {
            aa = 1 << 18;
            for j in 0..alpha.len() {
                aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            if aa & 0xF800_0000u32 as i32 != 0 {
                aa = clip_uintp2(aa, 27);
            }
        }
        yy = yy.wrapping_sub(t.yuv2rgb_y_offset);
        yy = yy.wrapping_mul(t.yuv2rgb_y_coeff);
        yy = yy.wrapping_add(1 << (sh - 1));
        let mut r = (yy as u32)
            .wrapping_add((vv as u32).wrapping_mul(t.yuv2rgb_v2r_coeff as u32)) as i32;
        let mut g = (yy as u32)
            .wrapping_add((vv as u32).wrapping_mul(t.yuv2rgb_v2g_coeff as u32))
            .wrapping_add((uu as u32).wrapping_mul(t.yuv2rgb_u2g_coeff as u32)) as i32;
        let mut b = (yy as u32)
            .wrapping_add((uu as u32).wrapping_mul(t.yuv2rgb_u2b_coeff as u32)) as i32;
        if ((r | g | b) as u32) & 0xC000_0000 != 0 {
            r = clip_uintp2(r, 30);
            g = clip_uintp2(g, 30);
            b = clip_uintp2(b, 30);
        }
        (r, g, b, aa)
    }

    /// `yuv2gbrp_full_X_c` for 8..14-bit planar RGB(A) destinations, plus the
    /// `yuv2gbrpmsb_full_X_c` left-shift post-pass.
    #[allow(clippy::too_many_arguments)]
    fn gbrp_x(
        &self,
        dst: &mut PlaneBufs,
        y: i32,
        stride: [i32; 4],
        depth: i32,
        msb: bool,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        let sh = 22 + 8 - depth;
        let be = fmt::is_be(self.dst_fmt);
        let has_alpha = self.has_alpha;
        let y = y as usize;
        for i in 0..self.dst_w as usize {
            let (r, g, b, aa) = self.gbrp_pixel(i, lum, lum_filter, u, v, chr_filter, alpha, sh);
            if sh != 22 {
                let gv = (g >> sh) as u16;
                let bv = (b >> sh) as u16;
                let rv = (r >> sh) as u16;
                let write = |data: &mut [u8], off: usize, val: u16| {
                    let bytes = if be { val.to_be_bytes() } else { val.to_le_bytes() };
                    data[off..off + 2].copy_from_slice(&bytes);
                };
                write(&mut dst.data[0], y * stride[0] as usize + 2 * i, gv);
                write(&mut dst.data[1], y * stride[1] as usize + 2 * i, bv);
                write(&mut dst.data[2], y * stride[2] as usize + 2 * i, rv);
                if has_alpha {
                    write(
                        &mut dst.data[3],
                        y * stride[3] as usize + 2 * i,
                        (aa >> (sh - 3)) as u16,
                    );
                }
            } else {
                dst.data[0][y * stride[0] as usize + i] = (g >> 22) as u8;
                dst.data[1][y * stride[1] as usize + i] = (b >> 22) as u8;
                dst.data[2][y * stride[2] as usize + i] = (r >> 22) as u8;
                if has_alpha {
                    dst.data[3][y * stride[3] as usize + i] = (aa >> 19) as u8;
                }
            }
        }
        if msb && depth > 8 {
            let shift = 16 - depth;
            let planes = if has_alpha { 4 } else { 3 };
            for p in 0..planes {
                let s = stride[p] as usize;
                for i in 0..self.dst_w as usize {
                    let off = y * s + 2 * i;
                    let val = if be {
                        u16::from_be_bytes([dst.data[p][off], dst.data[p][off + 1]])
                    } else {
                        u16::from_le_bytes([dst.data[p][off], dst.data[p][off + 1]])
                    };
                    let out = val << shift;
                    let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
                    dst.data[p][off..off + 2].copy_from_slice(&bytes);
                }
            }
        }
    }

    /// One pixel of the shared 16-bit planar RGB(A) colour math used by
    /// `yuv2gbrp16_full_X_c` and `yuv2gbrpf32_full_X_c`. Returns
    /// `(R, G, B, A)` as 16-bit values.
    #[allow(clippy::too_many_arguments)]
    fn gbrp16_pixel(
        &self,
        i: usize,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) -> (u16, u16, u16, u16) {
        let t = self.yuv2rgb.as_ref().expect("tables");
        let mut yy: i32 = -0x4000_0000;
        let mut uu: i32 = -(128 << 23);
        let mut vv: i32 = -(128 << 23);
        for j in 0..lum.len() {
            yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
        }
        for j in 0..u.len() {
            uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
            vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
        }
        yy >>= 14;
        yy = yy.wrapping_add(0x10000);
        uu >>= 14;
        vv >>= 14;
        let mut aa = 0i32;
        if self.has_alpha {
            aa = -0x4000_0000;
            for j in 0..alpha.len() {
                aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            aa >>= 1;
            aa = aa.wrapping_add(0x2000_2000);
        }
        yy = yy.wrapping_sub(t.yuv2rgb_y_offset);
        yy = yy.wrapping_mul(t.yuv2rgb_y_coeff);
        yy = yy.wrapping_add((1 << 13) - (1 << 29));
        let r = (vv as u32).wrapping_mul(t.yuv2rgb_v2r_coeff as u32) as i32;
        let g = (vv as u32)
            .wrapping_mul(t.yuv2rgb_v2g_coeff as u32)
            .wrapping_add((uu as u32).wrapping_mul(t.yuv2rgb_u2g_coeff as u32))
            as i32;
        let b = (uu as u32).wrapping_mul(t.yuv2rgb_u2b_coeff as u32) as i32;
        let clip16 = |val: i64| -> u16 { clip_uintp2(((val >> 14) as i32) + (1 << 15), 16) as u16 };
        let rv = clip16(yy as i64 + r as i64);
        let gv = clip16(yy as i64 + g as i64);
        let bv = clip16(yy as i64 + b as i64);
        let av = (clip_uintp2(aa, 30) >> 14) as u16;
        (rv, gv, bv, av)
    }

    /// `yuv2gbrp16_full_X_c`: 16-bit planar RGB(A) destinations.
    #[allow(clippy::too_many_arguments)]
    fn gbrp16_x(
        &self,
        dst: &mut PlaneBufs,
        y: i32,
        stride: [i32; 4],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        let be = fmt::is_be(self.dst_fmt);
        let has_alpha = self.has_alpha;
        let y = y as usize;
        for i in 0..self.dst_w as usize {
            let (rv, gv, bv, av) =
                self.gbrp16_pixel(i, lum, lum_filter, u, v, chr_filter, alpha);
            let write = |data: &mut [u8], off: usize, val: u16| {
                let bytes = if be { val.to_be_bytes() } else { val.to_le_bytes() };
                data[off..off + 2].copy_from_slice(&bytes);
            };
            write(&mut dst.data[0], y * stride[0] as usize + 2 * i, gv);
            write(&mut dst.data[1], y * stride[1] as usize + 2 * i, bv);
            write(&mut dst.data[2], y * stride[2] as usize + 2 * i, rv);
            if has_alpha {
                write(&mut dst.data[3], y * stride[3] as usize + 2 * i, av);
            }
        }
    }

    /// `yuv2gbrpf32_full_X_c`: 32-bit float planar RGB(A) destinations.
    #[allow(clippy::too_many_arguments)]
    fn gbrpf32_x(
        &self,
        dst: &mut PlaneBufs,
        y: i32,
        stride: [i32; 4],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        let be = fmt::is_be(self.dst_fmt);
        let has_alpha = self.has_alpha;
        let float_mult = 1.0f32 / 65535.0f32;
        let y = y as usize;
        for i in 0..self.dst_w as usize {
            let (rv, gv, bv, av) =
                self.gbrp16_pixel(i, lum, lum_filter, u, v, chr_filter, alpha);
            let write = |data: &mut [u8], off: usize, val: u16| {
                let fv = float_mult * f32::from(val);
                let bytes = if be {
                    fv.to_bits().to_be_bytes()
                } else {
                    fv.to_bits().to_le_bytes()
                };
                data[off..off + 4].copy_from_slice(&bytes);
            };
            write(&mut dst.data[0], y * stride[0] as usize + 4 * i, gv);
            write(&mut dst.data[1], y * stride[1] as usize + 4 * i, bv);
            write(&mut dst.data[2], y * stride[2] as usize + 4 * i, rv);
            if has_alpha {
                write(&mut dst.data[3], y * stride[3] as usize + 4 * i, av);
            }
        }
    }

    fn run_packed(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        target: Packed8,
        full: bool,
    ) -> Result<(), SwsError> {
        let step = target.step();
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfirst = self.v_chr.pos[cy] as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = if target.is_packed4() {
                ((self.dst_w as usize) + 1) >> 1
            } else {
                self.dst_w as usize * step
            };
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let u_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_u[cfirst + j].as_slice()).collect();
            let v_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_v[cfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            if full && target.supports_full() {
                let mut dither_error = self.dither_error.borrow_mut();
                self.packed_full(
                    dest,
                    target,
                    &lum_src,
                    lfilter,
                    &u_src,
                    &v_src,
                    cfilter,
                    &a_src,
                    y,
                    &mut dither_error,
                );
            } else if lfsize == 1 && cfsize == 1 {
                self.packed1(
                    dest,
                    target,
                    &lum_src[0],
                    &u_src[0],
                    &v_src[0],
                    None,
                    None,
                    0,
                    a_src.first().map(|s| *s),
                    y,
                );
            } else if lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                let uvalpha = cfilter[1] as i32;
                self.packed1(
                    dest,
                    target,
                    &lum_src[0],
                    &u_src[0],
                    &v_src[0],
                    Some(&u_src[1]),
                    Some(&v_src[1]),
                    uvalpha,
                    a_src.first().map(|s| *s),
                    y,
                );
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                let yalpha = lfilter[1] as i32;
                let uvalpha = cfilter[1] as i32;
                self.packed2(
                    dest,
                    target,
                    &lum_src[0],
                    &lum_src[1],
                    &u_src[0],
                    &u_src[1],
                    &v_src[0],
                    &v_src[1],
                    yalpha,
                    uvalpha,
                    a_src.first().map(|s| *s),
                    a_src.get(1).map(|s| *s),
                    y,
                );
            } else {
                self.packed_x(dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src, y);
            }
        }
        Ok(())
    }

    /// 16-bit packed RGB(A) output: the `yuv2rgba64_*` family
    /// (`ff_sws_init_output_funcs`).
    fn run_packed16(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        target: Packed16,
        full: bool,
    ) -> Result<(), SwsError> {
        let step = target.step();
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfirst = self.v_chr.pos[cy] as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = self.dst_w as usize * step;
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let u_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_u[cfirst + j].as_slice()).collect();
            let v_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_v[cfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            if full {
                self.packed16_full(
                    dest,
                    target,
                    &lum_src,
                    lfilter,
                    &u_src,
                    &v_src,
                    cfilter,
                    &a_src,
                );
            } else if lfsize == 1 && cfsize == 1 {
                self.packed16_1(
                    dest,
                    target,
                    lum_src[0],
                    u_src[0],
                    v_src[0],
                    None,
                    None,
                    0,
                    a_src.first().copied(),
                );
            } else if lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.packed16_1(
                    dest,
                    target,
                    lum_src[0],
                    u_src[0],
                    v_src[0],
                    Some(u_src[1]),
                    Some(v_src[1]),
                    cfilter[1] as i32,
                    a_src.first().copied(),
                );
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.packed16_2(
                    dest,
                    target,
                    lum_src[0],
                    lum_src[1],
                    u_src[0],
                    u_src[1],
                    v_src[0],
                    v_src[1],
                    lfilter[1] as i32,
                    cfilter[1] as i32,
                    a_src.first().copied(),
                    a_src.get(1).copied(),
                );
            } else {
                self.packed16_x(
                    dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src,
                );
            }
        }
        Ok(())
    }

    /// Shared YUV -> RGB channel math of the 16-bit packed writers. The
    /// inputs are the post-filter values at the 19-bit scale used by
    /// `yuv2rgba64_*`; returns clipped 16-bit R/G/B.
    fn rgba64_channels(&self, y: i32, u: i32, v: i32) -> [i32; 3] {
        let t = self.yuv2rgb.as_ref().expect("tables");
        let mut yy = y;
        yy = yy.wrapping_sub(t.yuv2rgb_y_offset);
        yy = yy.wrapping_mul(t.yuv2rgb_y_coeff);
        yy = yy.wrapping_add((1 << 13) - (1 << 29));
        let r = (v as u32).wrapping_mul(t.yuv2rgb_v2r_coeff as u32) as i32;
        let g = (v as u32)
            .wrapping_mul(t.yuv2rgb_v2g_coeff as u32)
            .wrapping_add((u as u32).wrapping_mul(t.yuv2rgb_u2g_coeff as u32))
            as i32;
        let b = (u as u32).wrapping_mul(t.yuv2rgb_u2b_coeff as u32) as i32;
        let clip = |ch: i32| clip_uintp2(((ch.wrapping_add(yy)) >> 14).wrapping_add(1 << 15), 16);
        [clip(r), clip(g), clip(b)]
    }

    /// Store one pixel of a 16-bit packed RGB(A) row.
    fn store_rgba64_pixel(
        &self,
        dest: &mut [u8],
        target: Packed16,
        channels: [i32; 3],
        alpha: i32,
    ) {
        let (c0, c1, c2) = if target.rgb_order() {
            (channels[0], channels[1], channels[2])
        } else {
            (channels[2], channels[1], channels[0])
        };
        let be = target.is_be();
        let mut put = |idx: usize, val: i32| {
            let v = val as u16;
            let bytes = if be { v.to_be_bytes() } else { v.to_le_bytes() };
            dest[2 * idx..2 * idx + 2].copy_from_slice(&bytes);
        };
        put(0, c0);
        put(1, c1);
        put(2, c2);
        if target.eight_bytes() {
            put(3, clip_uintp2(alpha, 30) >> 14);
        }
    }

    /// The `yuv2rgba64_*_full_*` writers.
    #[allow(clippy::too_many_arguments)]
    fn packed16_full(
        &self,
        dest: &mut [u8],
        target: Packed16,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        let width = self.dst_w as usize;
        let step = target.step();
        let has_alpha = self.has_alpha;
        let exact2 = |f: &[i16]| f.len() == 2 && f[1] + f[0] == 4096 && f[1] <= 4096;
        if lum.len() == 1 && (u.len() == 1 || (u.len() == 2 && exact2(chr_filter))) {
            let uvalpha = if u.len() == 2 { chr_filter[1] as i32 } else { 0 };
            let uvalpha1 = 4096 - uvalpha;
            for i in 0..width {
                let yy = lum[0][i] >> 2;
                let (uu, vv) = if uvalpha == 0 {
                    (
                        (u[0][i].wrapping_sub(128 << 11)) >> 2,
                        (v[0][i].wrapping_sub(128 << 11)) >> 2,
                    )
                } else {
                    // `yuv2rgba64_full_1_c_template`: unlike the other
                    // templates, the expression is unsigned (SUINT) and is
                    // shifted with a logical >>14 (no `(int)` cast), which
                    // differs from an arithmetic shift when U/V < 128.
                    let uu = ((u[0][i]
                        .wrapping_mul(uvalpha1)
                        .wrapping_add(u[1][i].wrapping_mul(uvalpha))
                        .wrapping_sub(128 << 23)) as u32)
                        >> 14;
                    let vv = ((v[0][i]
                        .wrapping_mul(uvalpha1)
                        .wrapping_add(v[1][i].wrapping_mul(uvalpha))
                        .wrapping_sub(128 << 23)) as u32)
                        >> 14;
                    (uu as i32, vv as i32)
                };
                let a = if has_alpha {
                    alpha[0][i].wrapping_mul(1 << 11).wrapping_add(1 << 13)
                } else {
                    0xffff << 14
                };
                let ch = self.rgba64_channels(yy, uu, vv);
                self.store_rgba64_pixel(&mut dest[i * step..], target, ch, a);
            }
        } else if lum.len() == 2 && u.len() == 2 && exact2(lum_filter) && exact2(chr_filter) {
            let yalpha = lum_filter[1] as i32;
            let yalpha1 = 4096 - yalpha;
            let uvalpha = chr_filter[1] as i32;
            let uvalpha1 = 4096 - uvalpha;
            for i in 0..width {
                let yy = (lum[0][i]
                    .wrapping_mul(yalpha1)
                    .wrapping_add(lum[1][i].wrapping_mul(yalpha)))
                    >> 14;
                let uu = (u[0][i]
                    .wrapping_mul(uvalpha1)
                    .wrapping_add(u[1][i].wrapping_mul(uvalpha))
                    .wrapping_sub(128 << 23))
                    >> 14;
                let vv = (v[0][i]
                    .wrapping_mul(uvalpha1)
                    .wrapping_add(v[1][i].wrapping_mul(uvalpha))
                    .wrapping_sub(128 << 23))
                    >> 14;
                let a = if has_alpha {
                    (alpha[0][i]
                        .wrapping_mul(yalpha1)
                        .wrapping_add(alpha[1][i].wrapping_mul(yalpha))
                        >> 1)
                        .wrapping_add(1 << 13)
                } else {
                    0xffff << 14
                };
                let ch = self.rgba64_channels(yy, uu, vv);
                self.store_rgba64_pixel(&mut dest[i * step..], target, ch, a);
            }
        } else {
            for i in 0..width {
                let mut yy: i32 = -0x4000_0000;
                let mut uu: i32 = -(128 << 23);
                let mut vv: i32 = -(128 << 23);
                for j in 0..lum.len() {
                    yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
                }
                for j in 0..u.len() {
                    uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                    vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
                }
                let a = if has_alpha {
                    let mut aa: i32 = -0x4000_0000;
                    for j in 0..alpha.len() {
                        aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                    }
                    (aa >> 1).wrapping_add(0x2000_2000)
                } else {
                    0xffff << 14
                };
                yy = (yy >> 14).wrapping_add(0x10000);
                uu >>= 14;
                vv >>= 14;
                let ch = self.rgba64_channels(yy, uu, vv);
                self.store_rgba64_pixel(&mut dest[i * step..], target, ch, a);
            }
        }
    }

    /// `yuv2rgba64_1_c_template` (non-full).
    #[allow(clippy::too_many_arguments)]
    fn packed16_1(
        &self,
        dest: &mut [u8],
        target: Packed16,
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        let has_alpha = self.has_alpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..pairs {
            let l1 = line_at(lum0, 2 * i);
            let l2 = line_at(lum0, 2 * i + 1);
            let (uu, vv) = if uvalpha == 0 {
                (
                    (u0[i].wrapping_sub(128 << 11)) >> 2,
                    (v0[i].wrapping_sub(128 << 11)) >> 2,
                )
            } else {
                let uu1 = u1.expect("second chroma line");
                let vv1 = v1.expect("second chroma line");
                (
                    (u0[i]
                        .wrapping_mul(uvalpha1)
                        .wrapping_add(uu1[i].wrapping_mul(uvalpha))
                        .wrapping_sub(128 << 23))
                        >> 14,
                    (v0[i]
                        .wrapping_mul(uvalpha1)
                        .wrapping_add(vv1[i].wrapping_mul(uvalpha))
                        .wrapping_sub(128 << 23))
                        >> 14,
                )
            };
            let (a1, a2) = if has_alpha {
                let al = alpha0.expect("alpha line");
                (
                    line_at(al, 2 * i)
                        .wrapping_mul(1 << 11)
                        .wrapping_add(1 << 13),
                    line_at(al, 2 * i + 1)
                        .wrapping_mul(1 << 11)
                        .wrapping_add(1 << 13),
                )
            } else {
                (0xffff << 14, 0xffff << 14)
            };
            let ch1 = self.rgba64_channels(l1 >> 2, uu, vv);
            let ch2 = self.rgba64_channels(l2 >> 2, uu, vv);
            let base = 2 * i * step;
            self.store_rgba64_pixel(&mut dest[base..], target, ch1, a1);
            self.store_rgba64_pixel(&mut dest[base + step..], target, ch2, a2);
        }
    }

    /// `yuv2rgba64_2_c_template` (non-full).
    #[allow(clippy::too_many_arguments)]
    fn packed16_2(
        &self,
        dest: &mut [u8],
        target: Packed16,
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
        alpha1: Option<&[i32]>,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        let has_alpha = self.has_alpha;
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..pairs {
            let y1 = (line_at(lum0, 2 * i)
                .wrapping_mul(yalpha1)
                .wrapping_add(line_at(lum1, 2 * i).wrapping_mul(yalpha)))
                >> 14;
            let y2 = (line_at(lum0, 2 * i + 1)
                .wrapping_mul(yalpha1)
                .wrapping_add(line_at(lum1, 2 * i + 1).wrapping_mul(yalpha)))
                >> 14;
            let uu = (u0[i]
                .wrapping_mul(uvalpha1)
                .wrapping_add(u1[i].wrapping_mul(uvalpha))
                .wrapping_sub(128 << 23))
                >> 14;
            let vv = (v0[i]
                .wrapping_mul(uvalpha1)
                .wrapping_add(v1[i].wrapping_mul(uvalpha))
                .wrapping_sub(128 << 23))
                >> 14;
            let (a1, a2) = if has_alpha {
                let a0 = alpha0.expect("alpha line");
                let a1l = alpha1.expect("second alpha line");
                (
                    ((line_at(a0, 2 * i)
                        .wrapping_mul(yalpha1)
                        .wrapping_add(line_at(a1l, 2 * i).wrapping_mul(yalpha)))
                        >> 1)
                        .wrapping_add(1 << 13),
                    ((line_at(a0, 2 * i + 1)
                        .wrapping_mul(yalpha1)
                        .wrapping_add(line_at(a1l, 2 * i + 1).wrapping_mul(yalpha)))
                        >> 1)
                        .wrapping_add(1 << 13),
                )
            } else {
                (0xffff << 14, 0xffff << 14)
            };
            let ch1 = self.rgba64_channels(y1, uu, vv);
            let ch2 = self.rgba64_channels(y2, uu, vv);
            let base = 2 * i * step;
            self.store_rgba64_pixel(&mut dest[base..], target, ch1, a1);
            self.store_rgba64_pixel(&mut dest[base + step..], target, ch2, a2);
        }
    }

    /// `yuv2rgba64_X_c_template` (non-full).
    #[allow(clippy::too_many_arguments)]
    fn packed16_x(
        &self,
        dest: &mut [u8],
        target: Packed16,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        let has_alpha = self.has_alpha;
        for i in 0..pairs {
            let mut y1: i32 = -0x4000_0000;
            let mut y2: i32 = -0x4000_0000;
            let mut uu: i32 = -(128 << 23);
            let mut vv: i32 = -(128 << 23);
            for j in 0..lum.len() {
                let f = lum_filter[j] as i32;
                y1 = y1.wrapping_add(line_at(lum[j], 2 * i).wrapping_mul(f));
                y2 = y2.wrapping_add(line_at(lum[j], 2 * i + 1).wrapping_mul(f));
            }
            for j in 0..u.len() {
                let f = chr_filter[j] as i32;
                uu = uu.wrapping_add(u[j][i].wrapping_mul(f));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(f));
            }
            let (a1, a2) = if has_alpha {
                let mut a1: i32 = -0x4000_0000;
                let mut a2: i32 = -0x4000_0000;
                for j in 0..alpha.len() {
                    let f = lum_filter[j] as i32;
                    a1 = a1.wrapping_add(line_at(alpha[j], 2 * i).wrapping_mul(f));
                    a2 = a2.wrapping_add(line_at(alpha[j], 2 * i + 1).wrapping_mul(f));
                }
                (
                    (a1 >> 1).wrapping_add(0x2000_2000),
                    (a2 >> 1).wrapping_add(0x2000_2000),
                )
            } else {
                (0xffff << 14, 0xffff << 14)
            };
            let y1s = (y1 >> 14).wrapping_add(0x10000);
            let y2s = (y2 >> 14).wrapping_add(0x10000);
            let us = uu >> 14;
            let vs = vv >> 14;
            let ch1 = self.rgba64_channels(y1s, us, vs);
            let ch2 = self.rgba64_channels(y2s, us, vs);
            let base = 2 * i * step;
            self.store_rgba64_pixel(&mut dest[base..], target, ch1, a1);
            self.store_rgba64_pixel(&mut dest[base + step..], target, ch2, a2);
        }
    }

    /// `yuv2vyu444_1_c`: one luma line, up to two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn vyu444_1(
        &self,
        dest: &mut [u8],
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
    ) {
        for i in 0..self.dst_w as usize {
            let mut y = (lum0[i] + 64) >> 7;
            let (mut u, mut v) = if uvalpha < 2048 {
                ((u0[i] + 64) >> 7, (v0[i] + 64) >> 7)
            } else {
                let uu1 = u1.expect("second chroma line");
                let vv1 = v1.expect("second chroma line");
                ((u0[i] + uu1[i] + 128) >> 8, (v0[i] + vv1[i] + 128) >> 8)
            };
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if u & 0x100 != 0 {
                u = av_clip_uint8(u) as i32;
            }
            if v & 0x100 != 0 {
                v = av_clip_uint8(v) as i32;
            }
            dest[3 * i] = v as u8;
            dest[3 * i + 1] = y as u8;
            dest[3 * i + 2] = u as u8;
        }
    }

    /// `yuv2vyu444_2_c`.
    #[allow(clippy::too_many_arguments)]
    fn vyu444_2(
        &self,
        dest: &mut [u8],
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
    ) {
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..self.dst_w as usize {
            let mut y = (lum0[i].wrapping_mul(yalpha1).wrapping_add(lum1[i].wrapping_mul(yalpha))) >> 19;
            let mut u = (u0[i].wrapping_mul(uvalpha1).wrapping_add(u1[i].wrapping_mul(uvalpha))) >> 19;
            let mut v = (v0[i].wrapping_mul(uvalpha1).wrapping_add(v1[i].wrapping_mul(uvalpha))) >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if u & 0x100 != 0 {
                u = av_clip_uint8(u) as i32;
            }
            if v & 0x100 != 0 {
                v = av_clip_uint8(v) as i32;
            }
            dest[3 * i] = v as u8;
            dest[3 * i + 1] = y as u8;
            dest[3 * i + 2] = u as u8;
        }
    }

    /// `yuv2vyu444_X_c`.
    fn vyu444_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
    ) {
        for i in 0..self.dst_w as usize {
            let mut y: i32 = 1 << 18;
            let mut uu: i32 = 1 << 18;
            let mut vv: i32 = 1 << 18;
            for j in 0..lum.len() {
                y = y.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let mut y = y >> 19;
            let mut uu = uu >> 19;
            let mut vv = vv >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if uu & 0x100 != 0 {
                uu = av_clip_uint8(uu) as i32;
            }
            if vv & 0x100 != 0 {
                vv = av_clip_uint8(vv) as i32;
            }
            dest[3 * i] = vv as u8;
            dest[3 * i + 1] = y as u8;
            dest[3 * i + 2] = uu as u8;
        }
    }

    // ---- packed gray+alpha output (yuv2ya8 / yuv2ya16) ----------------

    /// `yuv2ya8_{1,2,X}_c` / `yuv2ya16{le,be}_{1,2,X}_c`: packed gray+alpha
    /// output. Chroma is ignored; the 1/2/X dispatch follows `packed_vscale`
    /// (which still looks at the chroma filter size).
    fn run_ya(
        &self,
        lum_lines: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        target: YaTarget,
    ) -> Result<(), SwsError> {
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = self.dst_w as usize
                * match target {
                    YaTarget::Ya8 => 2,
                    YaTarget::Ya16 { .. } => 4,
                };
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            let one_tap = lfsize == 1 && cfsize == 1;
            let bilin_chr = lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096;
            let bilin_both = lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096;
            match target {
                YaTarget::Ya8 => {
                    if one_tap || bilin_chr {
                        self.ya8_1(dest, lum_src[0], a_src.first().copied());
                    } else if bilin_both {
                        self.ya8_2(
                            dest,
                            lum_src[0],
                            lum_src[1],
                            a_src.first().copied(),
                            a_src.get(1).copied(),
                            lfilter[1] as i32,
                        );
                    } else {
                        self.ya8_x(dest, &lum_src, lfilter, &a_src);
                    }
                }
                YaTarget::Ya16 { be } => {
                    if one_tap || bilin_chr {
                        self.ya16_1(dest, lum_src[0], a_src.first().copied(), be);
                    } else if bilin_both {
                        self.ya16_2(
                            dest,
                            lum_src[0],
                            lum_src[1],
                            a_src.first().copied(),
                            a_src.get(1).copied(),
                            lfilter[1] as i32,
                            be,
                        );
                    } else {
                        self.ya16_x(dest, &lum_src, lfilter, &a_src, be);
                    }
                }
            }
        }
        Ok(())
    }

    fn ya8_1(&self, dest: &mut [u8], buf0: &[i32], abuf0: Option<&[i32]>) {
        for i in 0..self.dst_w as usize {
            let y = av_clip_uint8((buf0[i] + 64) >> 7);
            let a = match abuf0 {
                Some(ab) => {
                    let a = (ab[i] + 64) >> 7;
                    if a & 0x100 != 0 {
                        av_clip_uint8(a)
                    } else {
                        a as u8
                    }
                }
                None => 255,
            };
            dest[2 * i] = y;
            dest[2 * i + 1] = a;
        }
    }

    fn ya8_2(
        &self,
        dest: &mut [u8],
        buf0: &[i32],
        buf1: &[i32],
        abuf0: Option<&[i32]>,
        abuf1: Option<&[i32]>,
        yalpha: i32,
    ) {
        let yalpha1 = 4096 - yalpha;
        for i in 0..self.dst_w as usize {
            let y = av_clip_uint8((buf0[i] * yalpha1 + buf1[i] * yalpha) >> 19);
            let a = match (abuf0, abuf1) {
                (Some(a0), Some(a1)) => av_clip_uint8((a0[i] * yalpha1 + a1[i] * yalpha) >> 19),
                _ => 255,
            };
            dest[2 * i] = y;
            dest[2 * i + 1] = a;
        }
    }

    fn ya8_x(&self, dest: &mut [u8], lum: &[&[i32]], lum_filter: &[i16], alpha: &[&[i32]]) {
        for i in 0..self.dst_w as usize {
            let mut yy: i32 = 1 << 18;
            let mut aa: i32 = 1 << 18;
            for j in 0..lum.len() {
                yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
                if j < alpha.len() {
                    aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                }
            }
            let mut y = yy >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            let a = if alpha.is_empty() {
                255
            } else {
                let mut a = aa >> 19;
                if a & 0x100 != 0 {
                    a = av_clip_uint8(a) as i32;
                }
                a as u8
            };
            dest[2 * i] = y as u8;
            dest[2 * i + 1] = a;
        }
    }

    /// `yuv2ya16_1_c_template`: 16-bit gray+alpha, one luma line.
    fn ya16_1(&self, dest: &mut [u8], buf0: &[i32], abuf0: Option<&[i32]>, be: bool) {
        for i in 0..self.dst_w as usize {
            let y = clip_uintp2(buf0[i] >> 3, 16) as u16;
            let a = match abuf0 {
                Some(ab) => {
                    let a = ab[i] >> 3;
                    if a & 0x100 != 0 {
                        clip_uintp2(a, 16) as u16
                    } else {
                        a as u16
                    }
                }
                None => 65535,
            };
            write_u16_pair(dest, i, y, a, be);
        }
    }

    /// `yuv2ya16_2_c_template`: 16-bit gray+alpha, two luma lines.
    #[allow(clippy::too_many_arguments)]
    fn ya16_2(
        &self,
        dest: &mut [u8],
        buf0: &[i32],
        buf1: &[i32],
        abuf0: Option<&[i32]>,
        abuf1: Option<&[i32]>,
        yalpha: i32,
        be: bool,
    ) {
        let yalpha1 = 4096 - yalpha;
        for i in 0..self.dst_w as usize {
            let yv = (buf0[i]
                .wrapping_mul(yalpha1)
                .wrapping_add(buf1[i].wrapping_mul(yalpha)))
                >> 15;
            let y = clip_uintp2(yv, 16) as u16;
            let a = match (abuf0, abuf1) {
                (Some(a0), Some(a1)) => {
                    let av = (a0[i]
                        .wrapping_mul(yalpha1)
                        .wrapping_add(a1[i].wrapping_mul(yalpha)))
                        >> 15;
                    clip_uintp2(av, 16) as u16
                }
                _ => 65535,
            };
            write_u16_pair(dest, i, y, a, be);
        }
    }

    /// `yuv2ya16_X_c_template`: 16-bit gray+alpha, arbitrary filters.
    fn ya16_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        alpha: &[&[i32]],
        be: bool,
    ) {
        for i in 0..self.dst_w as usize {
            let mut yy: i32 = -0x4000_0000;
            for j in 0..lum.len() {
                yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            let mut yv = yy >> 15;
            yv += (1 << 3) + 0x8000;
            let y = clip_uintp2(yv, 16) as u16;
            let a = if alpha.is_empty() {
                65535
            } else {
                let mut aa: i32 = -0x4000_0000 + (1 << 14);
                for j in 0..alpha.len() {
                    aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                }
                let mut av = aa >> 15;
                av += 0x8000;
                clip_uintp2(av, 16) as u16
            };
            write_u16_pair(dest, i, y, a, be);
        }
    }

    // ---- 1-bit monochrome output (yuv2mono white/black) ----------------

    /// `yuv2mono_*_c_template` for the 1-tap case. The default dither
    /// (`SWS_DITHER_AUTO`) selects the ordered-dither branch; the
    /// error-diffusion branch is unreachable because the public context has
    /// no dither option (`Sws::dither` is always `Auto`).
    fn mono_1(&self, dest: &mut [u8], buf0: &[i32], y: usize, black: bool) {
        let d128 = &DITHER_8X8_220[y & 7];
        let width = self.dst_w as usize;
        let mut i = 0usize;
        while i < width {
            let mut acc = 0u32;
            for k in 0..8 {
                let v = ((mono_sample_at(buf0, i + k) + 64) >> 7) + d128[k] as i32;
                acc = accumulate_mono_bit(acc, v);
            }
            if i / 8 < dest.len() {
                dest[i / 8] = mono_output_byte(acc, black);
            }
            i += 8;
        }
    }

    /// `yuv2mono_2_c_template` for the two-tap bilinear case.
    fn mono_2(
        &self,
        dest: &mut [u8],
        buf0: &[i32],
        buf1: &[i32],
        yalpha: i32,
        y: usize,
        black: bool,
    ) {
        let d128 = &DITHER_8X8_220[y & 7];
        let width = self.dst_w as usize;
        let yalpha1 = 4096 - yalpha;
        let mut i = 0usize;
        while i < width {
            let mut acc = 0u32;
            for k in 0..8 {
                let v = (mono_sample_at(buf0, i + k)
                    .wrapping_mul(yalpha1)
                    .wrapping_add(mono_sample_at(buf1, i + k).wrapping_mul(yalpha)))
                    >> 19;
                acc = accumulate_mono_bit(acc, v + d128[k] as i32);
            }
            if i / 8 < dest.len() {
                dest[i / 8] = mono_output_byte(acc, black);
            }
            i += 8;
        }
    }

    /// `yuv2mono_X_c_template`: arbitrary filters, two pixels per iteration.
    fn mono_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        y: usize,
        black: bool,
    ) {
        let d128 = &DITHER_8X8_220[y & 7];
        let width = self.dst_w as usize;
        let mut acc = 0u32;
        let mut out_idx = 0usize;
        let mut i = 0usize;
        while i < width {
            let mut y1: i32 = 1 << 18;
            let mut y2: i32 = 1 << 18;
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i / 2);
                y1 = y1.wrapping_add(l1.wrapping_mul(lum_filter[j] as i32));
                y2 = y2.wrapping_add(l2.wrapping_mul(lum_filter[j] as i32));
            }
            y1 >>= 19;
            y2 >>= 19;
            if (y1 | y2) & 0x100 != 0 {
                y1 = av_clip_uint8(y1) as i32;
                y2 = av_clip_uint8(y2) as i32;
            }
            acc = accumulate_mono_bit(acc, y1 + d128[i & 7] as i32);
            acc = accumulate_mono_bit(acc, y2 + d128[(i + 1) & 7] as i32);
            if i & 7 == 6 {
                if out_idx < dest.len() {
                    dest[out_idx] = mono_output_byte(acc, black);
                }
                out_idx += 1;
            }
            i += 2;
        }
        if i & 6 != 0 && out_idx < dest.len() {
            dest[out_idx] = mono_output_byte(acc, black);
        }
    }

    fn run_mono(
        &self,
        lum_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        black: bool,
    ) -> Result<(), SwsError> {
        let row_len = ((self.dst_w + 7) >> 3) as usize;
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];
            let row_stride = dst.stride[0] as usize;
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            if lfsize == 1
                && (cfsize == 1
                    || (cfsize == 2 && cfilter[1] + cfilter[0] == 4096 && cfilter[1] <= 4096))
            {
                self.mono_1(dest, lum_src[0], ly, black);
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.mono_2(dest, lum_src[0], lum_src[1], lfilter[1] as i32, ly, black);
            } else {
                self.mono_x(dest, &lum_src, lfilter, ly, black);
            }
        }
        Ok(())
    }

    /// `packed_vscale` for the `yuv2422` writers: the same 1/2/X dispatch as
    /// RGB packed output, but with no "full" variant (upstream has none for
    /// packed YUV).
    fn run_packed_yuv(
        &self,
        lum_lines: &[Vec<i32>],
        chr_u: &[Vec<i32>],
        chr_v: &[Vec<i32>],
        alpha_lines: &[Vec<i32>],
        dst: &mut PlaneBufs,
        target: PackedYuv,
    ) -> Result<(), SwsError> {
        for y in 0..self.dst_h {
            let ly = y as usize;
            let lfsize = self.v_lum.size as usize;
            let lfirst = self.v_lum.pos[ly] as usize;
            let lfilter = &self.v_lum.coeff[ly * lfsize..(ly + 1) * lfsize];
            let cy = (y >> self.chr_dst_v_sub) as usize;
            let cfsize = self.v_chr.size as usize;
            let cfirst = self.v_chr.pos[cy] as usize;
            let cfilter = &self.v_chr.coeff[cy * cfsize..(cy + 1) * cfsize];

            let row_stride = dst.stride[0] as usize;
            let row_len = self.dst_w as usize * target.step();
            let dest = &mut dst.data[0][y as usize * row_stride..][..row_len];
            let lum_src: Vec<&[i32]> =
                (0..lfsize).map(|j| lum_lines[lfirst + j].as_slice()).collect();
            let u_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_u[cfirst + j].as_slice()).collect();
            let v_src: Vec<&[i32]> = (0..cfsize).map(|j| chr_v[cfirst + j].as_slice()).collect();
            let a_src: Vec<&[i32]> = if self.has_alpha {
                (0..lfsize).map(|j| alpha_lines[lfirst + j].as_slice()).collect()
            } else {
                Vec::new()
            };

            if target.x_only() {
                // Only `yuv2packedX` exists for these targets upstream
                // (`yuv2packed1/2` stay NULL), so `packed_vscale` always takes
                // the X path.
                self.packed_yuv_x_only(
                    dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src,
                );
                continue;
            }

            if target.is_ayuv() {
                // `yuv2ayuv_{1,2,X}_c` / `yuv2vuyX_{1,2,X}_c` /
                // `yuv2uyva_{1,2,X}_c`: one 4-byte pixel per output pixel.
                let alpha0 = a_src.first().copied();
                if lfsize == 1 && cfsize == 1 {
                    self.ayuv1(dest, target, lum_src[0], u_src[0], v_src[0], None, None, 0, alpha0);
                } else if lfsize == 1
                    && cfsize == 2
                    && cfilter[1] + cfilter[0] == 4096
                    && cfilter[1] <= 4096
                {
                    self.ayuv1(
                        dest,
                        target,
                        lum_src[0],
                        u_src[0],
                        v_src[0],
                        Some(u_src[1]),
                        Some(v_src[1]),
                        cfilter[1] as i32,
                        alpha0,
                    );
                } else if lfsize == 2
                    && cfsize == 2
                    && lfilter[1] + lfilter[0] == 4096
                    && lfilter[1] <= 4096
                    && cfilter[1] + cfilter[0] == 4096
                    && cfilter[1] <= 4096
                {
                    self.ayuv2(
                        dest,
                        target,
                        lum_src[0],
                        lum_src[1],
                        u_src[0],
                        u_src[1],
                        v_src[0],
                        v_src[1],
                        lfilter[1] as i32,
                        cfilter[1] as i32,
                        alpha0,
                        a_src.get(1).copied(),
                    );
                } else {
                    self.ayuv_x(dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter, &a_src);
                }
                continue;
            }

            if target == PackedYuv::Vyu444 {
                // `yuv2vyu444_{1,2,X}_c`: one triple per output pixel.
                if lfsize == 1 && cfsize == 1 {
                    self.vyu444_1(dest, lum_src[0], u_src[0], v_src[0], None, None, 0);
                } else if lfsize == 1
                    && cfsize == 2
                    && cfilter[1] + cfilter[0] == 4096
                    && cfilter[1] <= 4096
                {
                    self.vyu444_1(
                        dest,
                        lum_src[0],
                        u_src[0],
                        v_src[0],
                        Some(u_src[1]),
                        Some(v_src[1]),
                        cfilter[1] as i32,
                    );
                } else if lfsize == 2
                    && cfsize == 2
                    && lfilter[1] + lfilter[0] == 4096
                    && lfilter[1] <= 4096
                    && cfilter[1] + cfilter[0] == 4096
                    && cfilter[1] <= 4096
                {
                    self.vyu444_2(
                        dest,
                        lum_src[0],
                        lum_src[1],
                        u_src[0],
                        u_src[1],
                        v_src[0],
                        v_src[1],
                        lfilter[1] as i32,
                        cfilter[1] as i32,
                    );
                } else {
                    self.vyu444_x(dest, &lum_src, lfilter, &u_src, &v_src, cfilter);
                }
                continue;
            }

            if lfsize == 1 && cfsize == 1 {
                self.packed_yuv1(dest, target, lum_src[0], u_src[0], v_src[0], None, None, 0);
            } else if lfsize == 1
                && cfsize == 2
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                let uvalpha = cfilter[1] as i32;
                self.packed_yuv1(
                    dest,
                    target,
                    lum_src[0],
                    u_src[0],
                    v_src[0],
                    Some(u_src[1]),
                    Some(v_src[1]),
                    uvalpha,
                );
            } else if lfsize == 2
                && cfsize == 2
                && lfilter[1] + lfilter[0] == 4096
                && lfilter[1] <= 4096
                && cfilter[1] + cfilter[0] == 4096
                && cfilter[1] <= 4096
            {
                self.packed_yuv2(
                    dest,
                    target,
                    lum_src[0],
                    lum_src[1],
                    u_src[0],
                    u_src[1],
                    v_src[0],
                    v_src[1],
                    lfilter[1] as i32,
                    cfilter[1] as i32,
                );
            } else {
                self.packed_yuv_x(dest, target, &lum_src, lfilter, &u_src, &v_src, cfilter);
            }
        }
        Ok(())
    }

    /// The `yuv2packedX`-only packed YUV writers (16-bit luma/chroma targets).
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv_x_only(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        match target {
            PackedYuv::Y2xx { bits } => {
                self.y2xx_x(dest, bits, lum, lum_filter, u, v, chr_filter)
            }
            PackedYuv::Y216 => self.y216_x(dest, lum, lum_filter, u, v, chr_filter),
            PackedYuv::Xv30 { shift } => {
                self.v30_x(dest, lum, lum_filter, u, v, chr_filter, shift)
            }
            PackedYuv::Xv36 { be } => self.xv36_x(dest, lum, lum_filter, u, v, chr_filter, be),
            PackedYuv::Ayuv64 { be } => self.ayuv64_x(
                dest, lum, lum_filter, u, v, chr_filter, alpha, 0, 2, 4, 6, be,
            ),
            PackedYuv::Xv48 { be } => self.ayuv64_x(
                dest, lum, lum_filter, u, v, chr_filter, alpha, 6, 2, 0, 4, be,
            ),
            // The 8-bit 422 targets and the AYUV family have their own 1/2/X
            // dispatch.
            PackedYuv::Yuyv422
            | PackedYuv::Yvyu422
            | PackedYuv::Uyvy422
            | PackedYuv::Vyu444
            | PackedYuv::Ayuv
            | PackedYuv::Vuya
            | PackedYuv::Vuyx
            | PackedYuv::Uyva => {}
        }
    }

    /// `yuv2y2xx_wrapper` (Y210/Y212): one 8-byte group per pixel pair.
    #[allow(clippy::too_many_arguments)]
    fn y2xx_x(
        &self,
        dest: &mut [u8],
        bits: i32,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
    ) {
        let shift = 11 + 16 - bits;
        let output_shift = 16 - bits;
        for i in 0..((self.dst_w + 1) >> 1) as usize {
            let mut y1: i32 = 1 << (shift - 1);
            let mut y2: i32 = 1 << (shift - 1);
            let mut uu: i32 = 1 << (shift - 1);
            let mut vv: i32 = 1 << (shift - 1);
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i);
                y1 = y1.wrapping_add(l1.wrapping_mul(lum_filter[j] as i32));
                y2 = y2.wrapping_add(l2.wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let pos = 8 * i;
            write16_clipped(dest, pos, y1, shift, bits, output_shift, false);
            write16_clipped(dest, pos + 2, uu, shift, bits, output_shift, false);
            write16_clipped(dest, pos + 4, y2, shift, bits, output_shift, false);
            write16_clipped(dest, pos + 6, vv, shift, bits, output_shift, false);
        }
    }

    /// `yuv2y216le_X_c`.
    #[allow(clippy::too_many_arguments)]
    fn y216_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
    ) {
        let shift = 15;
        for i in 0..((self.dst_w + 1) >> 1) as usize {
            let mut y1: i32 = (1 << (shift - 1)) - 0x4000_0000;
            let mut y2: i32 = (1 << (shift - 1)) - 0x4000_0000;
            let mut uu: i32 = (1 << (shift - 1)) - 0x4000_0000;
            let mut vv: i32 = (1 << (shift - 1)) - 0x4000_0000;
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i);
                y1 = y1.wrapping_add(l1.wrapping_mul(lum_filter[j] as i32));
                y2 = y2.wrapping_add(l2.wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let pos = 8 * i;
            let w = |val: i32| (0x8000i32.wrapping_add(av_clip_int16(val >> shift) as i32)) as u16;
            write_u16_at(dest, pos, w(y1), false);
            write_u16_at(dest, pos + 2, w(uu), false);
            write_u16_at(dest, pos + 4, w(y2), false);
            write_u16_at(dest, pos + 6, w(vv), false);
        }
    }

    /// `yuv2v30_X_c_template` (XV30LE: `shift = 0`; V30XLE: `shift = 2`).
    #[allow(clippy::too_many_arguments)]
    fn v30_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        shift: i32,
    ) {
        for i in 0..self.dst_w as usize {
            let mut y: i32 = 1 << 16;
            let mut uu: i32 = 1 << 16;
            let mut vv: i32 = 1 << 16;
            let a: i32 = 0x3;
            for j in 0..lum.len() {
                y = y.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let y = clip_uintp2(y >> 17, 10) as u32;
            let uu = clip_uintp2(uu >> 17, 10) as u32;
            let vv = clip_uintp2(vv >> 17, 10) as u32;
            let val = (uu << shift)
                | (y << (shift + 10))
                | (vv << (shift + 20))
                | ((a as u32) << if shift != 0 { 0 } else { 30 });
            dest[4 * i..4 * i + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    /// `yuv2xv36_X_c`.
    #[allow(clippy::too_many_arguments)]
    fn xv36_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        be: bool,
    ) {
        for i in 0..self.dst_w as usize {
            let mut y: i32 = 1 << 14;
            let mut uu: i32 = 1 << 14;
            let mut vv: i32 = 1 << 14;
            let a: i32 = 65535;
            for j in 0..lum.len() {
                y = y.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let pos = 8 * i;
            write16_clipped(dest, pos + 2, y, 15, 12, 4, be);
            write16_clipped(dest, pos, uu, 15, 12, 4, be);
            write16_clipped(dest, pos + 4, vv, 15, 12, 4, be);
            write16_clipped(dest, pos + 6, a, 0, 12, 4, be);
        }
    }

    /// `yuv2ayuv64_X_c` (AYUV64 and XV48 share the writer; the byte offsets
    /// differ).
    #[allow(clippy::too_many_arguments)]
    fn ayuv64_x(
        &self,
        dest: &mut [u8],
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
        a_off: usize,
        y_off: usize,
        u_off: usize,
        v_off: usize,
        be: bool,
    ) {
        let has_alpha = self.has_alpha;
        for i in 0..self.dst_w as usize {
            let mut y: i32 = (1 << 14) - 0x4000_0000;
            let mut uu: i32 = (1 << 14) - 0x4000_0000;
            let mut vv: i32 = (1 << 14) - 0x4000_0000;
            let mut a: i32 = (1 << 14) - 0x4000_0000;
            for j in 0..lum.len() {
                y = y.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            if has_alpha {
                for j in 0..alpha.len() {
                    a = a.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                }
            }
            let y = 0x8000i32.wrapping_add(av_clip_int16(y >> 15) as i32) as u16;
            let uu = 0x8000i32.wrapping_add(av_clip_int16(uu >> 15) as i32) as u16;
            let vv = 0x8000i32.wrapping_add(av_clip_int16(vv >> 15) as i32) as u16;
            let a = if has_alpha {
                0x8000i32.wrapping_add(av_clip_int16(a >> 15) as i32) as u16
            } else {
                65535
            };
            let pos = 8 * i;
            write_u16_at(dest, pos + a_off, a, be);
            write_u16_at(dest, pos + y_off, y, be);
            write_u16_at(dest, pos + u_off, uu, be);
            write_u16_at(dest, pos + v_off, vv, be);
        }
    }

    /// `yuv2ayuv_1_c_template`: one luma line, up to two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn ayuv1(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
    ) {
        for i in 0..self.dst_w as usize {
            let mut y = (lum0[i] + 64) >> 7;
            let (mut u, mut v) = if uvalpha < 2048 {
                ((u0[i] + 64) >> 7, (v0[i] + 64) >> 7)
            } else {
                let uu1 = u1.expect("second chroma line");
                let vv1 = v1.expect("second chroma line");
                ((u0[i] + uu1[i] + 128) >> 8, (v0[i] + vv1[i] + 128) >> 8)
            };
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if u & 0x100 != 0 {
                u = av_clip_uint8(u) as i32;
            }
            if v & 0x100 != 0 {
                v = av_clip_uint8(v) as i32;
            }
            let mut a = 255;
            if let Some(al) = alpha0 {
                a = (al[i] + 64) >> 7;
                if a & 0x100 != 0 {
                    a = av_clip_uint8(a) as i32;
                }
            }
            write_ayuv(dest, 4 * i, target, a, y, u, v);
        }
    }

    /// `yuv2ayuv_2_c_template`: two luma and two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn ayuv2(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
        alpha1: Option<&[i32]>,
    ) {
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        let alpha = match (alpha0, alpha1) {
            (Some(a0), Some(a1)) => Some((a0, a1)),
            _ => None,
        };
        for i in 0..self.dst_w as usize {
            let mut y = (lum0[i]
                .wrapping_mul(yalpha1)
                .wrapping_add(lum1[i].wrapping_mul(yalpha)))
                >> 19;
            let mut u = (u0[i]
                .wrapping_mul(uvalpha1)
                .wrapping_add(u1[i].wrapping_mul(uvalpha)))
                >> 19;
            let mut v = (v0[i]
                .wrapping_mul(uvalpha1)
                .wrapping_add(v1[i].wrapping_mul(uvalpha)))
                >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if u & 0x100 != 0 {
                u = av_clip_uint8(u) as i32;
            }
            if v & 0x100 != 0 {
                v = av_clip_uint8(v) as i32;
            }
            let a = match alpha {
                Some((a0, a1)) => {
                    let a = (a0[i]
                        .wrapping_mul(yalpha1)
                        .wrapping_add(a1[i].wrapping_mul(yalpha)))
                        >> 19;
                    av_clip_uint8(a) as i32
                }
                None => 255,
            };
            write_ayuv(dest, 4 * i, target, a, y, u, v);
        }
    }

    /// `yuv2ayuv_X_c_template`: arbitrary filters.
    #[allow(clippy::too_many_arguments)]
    fn ayuv_x(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
    ) {
        for i in 0..self.dst_w as usize {
            let mut y: i32 = 1 << 18;
            let mut uu: i32 = 1 << 18;
            let mut vv: i32 = 1 << 18;
            for j in 0..lum.len() {
                y = y.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let mut y = y >> 19;
            let mut uu = uu >> 19;
            let mut vv = vv >> 19;
            if y & 0x100 != 0 {
                y = av_clip_uint8(y) as i32;
            }
            if uu & 0x100 != 0 {
                uu = av_clip_uint8(uu) as i32;
            }
            if vv & 0x100 != 0 {
                vv = av_clip_uint8(vv) as i32;
            }
            let a = if alpha.is_empty() {
                255
            } else {
                let mut a: i32 = 1 << 18;
                for j in 0..alpha.len() {
                    a = a.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                }
                let mut a = a >> 19;
                if a & 0x100 != 0 {
                    a = av_clip_uint8(a) as i32;
                }
                a
            };
            write_ayuv(dest, 4 * i, target, a, y, uu, vv);
        }
    }

    /// `yuv2422_1_c_template`: one luma line, up to two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv1(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        if uvalpha < 2048 {
            for i in 0..pairs {
                let (l1, l2) = pair_at(lum0, i);
                let y1 = (l1 + 64) >> 7;
                let y2 = (l2 + 64) >> 7;
                let u = (u0[i] + 64) >> 7;
                let v = (v0[i] + 64) >> 7;
                let (y1, y2, u, v) = clip_yuv4(y1, y2, u, v);
                write_yuv422(dest, 4 * i, target, y1, u, y2, v);
            }
        } else {
            let uu1 = u1.expect("second chroma line");
            let vv1 = v1.expect("second chroma line");
            for i in 0..pairs {
                let (l1, l2) = pair_at(lum0, i);
                let y1 = (l1 + 64) >> 7;
                let y2 = (l2 + 64) >> 7;
                let u = (u0[i] + uu1[i] + 128) >> 8;
                let v = (v0[i] + vv1[i] + 128) >> 8;
                let (y1, y2, u, v) = clip_yuv4(y1, y2, u, v);
                write_yuv422(dest, 4 * i, target, y1, u, y2, v);
            }
        }
    }

    /// `yuv2422_2_c_template`: two luma and two chroma lines.
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv2(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..pairs {
            let (a1l, a2l) = pair_at(lum0, i);
            let (b1l, b2l) = pair_at(lum1, i);
            let y1 = (a1l.wrapping_mul(yalpha1).wrapping_add(b1l.wrapping_mul(yalpha))) >> 19;
            let y2 = (a2l.wrapping_mul(yalpha1).wrapping_add(b2l.wrapping_mul(yalpha))) >> 19;
            let u = (u0[i].wrapping_mul(uvalpha1).wrapping_add(u1[i].wrapping_mul(uvalpha))) >> 19;
            let v = (v0[i].wrapping_mul(uvalpha1).wrapping_add(v1[i].wrapping_mul(uvalpha))) >> 19;
            let (y1, y2, u, v) = clip_yuv4(y1, y2, u, v);
            write_yuv422(dest, 4 * i, target, y1, u, y2, v);
        }
    }

    /// `yuv2422_X_c_template`: general filter sizes.
    #[allow(clippy::too_many_arguments)]
    fn packed_yuv_x(
        &self,
        dest: &mut [u8],
        target: PackedYuv,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        for i in 0..pairs {
            let mut y1: i32 = 1 << 18;
            let mut y2: i32 = 1 << 18;
            let mut uu: i32 = 1 << 18;
            let mut vv: i32 = 1 << 18;
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i);
                y1 = y1.wrapping_add(l1.wrapping_mul(lum_filter[j] as i32));
                y2 = y2.wrapping_add(l2.wrapping_mul(lum_filter[j] as i32));
            }
            for j in 0..u.len() {
                uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
            }
            let y1 = y1 >> 19;
            let y2 = y2 >> 19;
            let uu = uu >> 19;
            let vv = vv >> 19;
            let (y1, y2, uu, vv) = clip_yuv4(y1, y2, uu, vv);
            write_yuv422(dest, 4 * i, target, y1, uu, y2, vv);
        }
    }

    // ---- packed output helpers ----------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn pair_rgb(
        &self,
        target: Packed8,
        pair: usize,
        y1: i32,
        y2: i32,
        u: i32,
        v: i32,
        a1: i32,
        a2: i32,
        dest: &mut [u8],
        y: i32,
    ) {
        let t = self.yuv2rgb.as_ref().expect("yuv2rgb tables");
        let (r_off, g_off, b_off) = (
            t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize],
            t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
                + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize],
            t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize],
        );
        let get = |off: i32, y: i32| t.y_table[(off + y) as usize];
        let px = 2 * pair;
        match target {
            Packed8::Rgb24 | Packed8::Bgr24 => {
                let (r1, g1, b1) = (
                    get(r_off, y1) as u8,
                    get(g_off, y1) as u8,
                    get(b_off, y1) as u8,
                );
                let (r2, g2, b2) = (
                    get(r_off, y2) as u8,
                    get(g_off, y2) as u8,
                    get(b_off, y2) as u8,
                );
                if target == Packed8::Rgb24 {
                    dest[0] = r1;
                    dest[1] = g1;
                    dest[2] = b1;
                    dest[3] = r2;
                    dest[4] = g2;
                    dest[5] = b2;
                } else {
                    dest[0] = b1;
                    dest[1] = g1;
                    dest[2] = r1;
                    dest[3] = b2;
                    dest[4] = g2;
                    dest[5] = r2;
                }
            }
            Packed8::Rgba | Packed8::Bgra | Packed8::Argb | Packed8::Abgr => {
                let mut p1 =
                    get(r_off, y1).wrapping_add(get(g_off, y1)).wrapping_add(get(b_off, y1));
                let mut p2 =
                    get(r_off, y2).wrapping_add(get(g_off, y2)).wrapping_add(get(b_off, y2));
                if self.has_alpha {
                    // `PUTRGBA`: alpha at bit 24 for RGB32/BGR32, bit 0 for
                    // the `_1` variants (ABGR/ARGB on little endian).
                    let shift = if matches!(target, Packed8::Argb | Packed8::Abgr) {
                        0
                    } else {
                        24
                    };
                    p1 = p1.wrapping_add((a1 as u32) << shift);
                    p2 = p2.wrapping_add((a2 as u32) << shift);
                }
                dest[0..4].copy_from_slice(&p1.to_le_bytes());
                dest[4..8].copy_from_slice(&p2.to_le_bytes());
            }
            Packed8::X2Rgb10 | Packed8::X2Bgr10 => {
                // `yuv2rgb_write` X2RGB10/X2BGR10: no dither, both pixels.
                let p1 =
                    get(r_off, y1).wrapping_add(get(g_off, y1)).wrapping_add(get(b_off, y1));
                dest[0..4].copy_from_slice(&p1.to_le_bytes());
                if dest.len() >= 8 {
                    let p2 = get(r_off, y2)
                        .wrapping_add(get(g_off, y2))
                        .wrapping_add(get(b_off, y2));
                    dest[4..8].copy_from_slice(&p2.to_le_bytes());
                }
            }
            Packed8::Rgb565
            | Packed8::Bgr565
            | Packed8::Rgb555
            | Packed8::Bgr555
            | Packed8::Rgb444
            | Packed8::Bgr444
            | Packed8::Rgb565Be
            | Packed8::Bgr565Be
            | Packed8::Rgb555Be
            | Packed8::Bgr555Be
            | Packed8::Rgb444Be
            | Packed8::Bgr444Be => {
                // `yuv2rgb_write` 15/16/12-bit branch with the 2x2 / 4x4
                // ordered dithers. The BE table entries were byte-swapped by
                // `yuv2rgb_c_init_tables`; writing the native u16 reproduces
                // the big-endian destination bytes.
                let (dr1, dg1, db1, dr2, dg2, db2): (i32, i32, i32, i32, i32, i32) = match target {
                    Packed8::Rgb565 | Packed8::Bgr565 | Packed8::Rgb565Be | Packed8::Bgr565Be => (
                        DITHER_2X2_8[(y & 1) as usize][0] as i32,
                        DITHER_2X2_4[(y & 1) as usize][0] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][0] as i32,
                        DITHER_2X2_8[(y & 1) as usize][1] as i32,
                        DITHER_2X2_4[(y & 1) as usize][1] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][1] as i32,
                    ),
                    Packed8::Rgb555 | Packed8::Bgr555 | Packed8::Rgb555Be | Packed8::Bgr555Be => (
                        DITHER_2X2_8[(y & 1) as usize][0] as i32,
                        DITHER_2X2_8[(y & 1) as usize][1] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][0] as i32,
                        DITHER_2X2_8[(y & 1) as usize][1] as i32,
                        DITHER_2X2_8[(y & 1) as usize][0] as i32,
                        DITHER_2X2_8[((y & 1) ^ 1) as usize][1] as i32,
                    ),
                    _ => (
                        DITHER_4X4_16[(y & 3) as usize][0] as i32,
                        DITHER_4X4_16[(y & 3) as usize][1] as i32,
                        DITHER_4X4_16[((y & 3) ^ 3) as usize][0] as i32,
                        DITHER_4X4_16[(y & 3) as usize][1] as i32,
                        DITHER_4X4_16[(y & 3) as usize][0] as i32,
                        DITHER_4X4_16[((y & 3) ^ 3) as usize][1] as i32,
                    ),
                };
                let p1 = (get(r_off, y1 + dr1) as u16)
                    .wrapping_add(get(g_off, y1 + dg1) as u16)
                    .wrapping_add(get(b_off, y1 + db1) as u16);
                dest[0..2].copy_from_slice(&p1.to_le_bytes());
                if dest.len() >= 4 {
                    let p2 = (get(r_off, y2 + dr2) as u16)
                        .wrapping_add(get(g_off, y2 + dg2) as u16)
                        .wrapping_add(get(b_off, y2 + db2) as u16);
                    dest[2..4].copy_from_slice(&p2.to_le_bytes());
                }
            }
            Packed8::Rgb8 | Packed8::Bgr8 => {
                let d32 = &DITHER_8X8_32[(y & 7) as usize];
                let d64 = &DITHER_8X8_73[(y & 7) as usize];
                let p1 = (get(r_off, y1 + d32[px & 7] as i32) as u8)
                    .wrapping_add(get(g_off, y1 + d32[px & 7] as i32) as u8)
                    .wrapping_add(get(b_off, y1 + d64[px & 7] as i32) as u8);
                let p2 = (get(r_off, y2 + d32[(px + 1) & 7] as i32) as u8)
                    .wrapping_add(get(g_off, y2 + d32[(px + 1) & 7] as i32) as u8)
                    .wrapping_add(get(b_off, y2 + d64[(px + 1) & 7] as i32) as u8);
                dest[0] = p1;
                dest[1] = p2;
            }
            Packed8::Rgb4 | Packed8::Bgr4 | Packed8::Rgb4Byte | Packed8::Bgr4Byte => {
                let d64 = &DITHER_8X8_73[(y & 7) as usize];
                let d128 = &DITHER_8X8_220[(y & 7) as usize];
                let p1 = (get(r_off, y1 + d128[px & 7] as i32) as u8)
                    .wrapping_add(get(g_off, y1 + d64[px & 7] as i32) as u8)
                    .wrapping_add(get(b_off, y1 + d128[px & 7] as i32) as u8);
                let p2 = (get(r_off, y2 + d128[(px + 1) & 7] as i32) as u8)
                    .wrapping_add(get(g_off, y2 + d64[(px + 1) & 7] as i32) as u8)
                    .wrapping_add(get(b_off, y2 + d128[(px + 1) & 7] as i32) as u8);
                if target.is_packed4() {
                    dest[0] = p1 + (p2 << 4);
                } else {
                    dest[0] = p1;
                    dest[1] = p2;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed1(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum0: &[i32],
        u0: &[i32],
        v0: &[i32],
        u1: Option<&[i32]>,
        v1: Option<&[i32]>,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
        y: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        for i in 0..pairs {
            let (l1, l2) = pair_at(lum0, i);
            let y1 = (l1 + 64) >> 7;
            let y2 = (l2 + 64) >> 7;
            let (u, v) = if uvalpha == 0 {
                ((u0[i] + 64) >> 7, (v0[i] + 64) >> 7)
            } else {
                let uvalpha1 = 4096 - uvalpha;
                let uu1 = u1.expect("second chroma line");
                let vv1 = v1.expect("second chroma line");
                (
                    (u0[i] * uvalpha1 + uu1[i] * uvalpha + (128 << 11)) >> 19,
                    (v0[i] * uvalpha1 + vv1[i] * uvalpha + (128 << 11)) >> 19,
                )
            };
            let (a1, a2) = match alpha0 {
                Some(al) if uvalpha == 0 => {
                    let (x1, x2) = pair_at(al, i);
                    (
                        av_clip_uint8((x1 * 255 + 16384) >> 15) as i32,
                        av_clip_uint8((x2 * 255 + 16384) >> 15) as i32,
                    )
                }
                Some(al) => {
                    let (x1, x2) = pair_at(al, i);
                    (
                        av_clip_uint8((x1 + 64) >> 7) as i32,
                        av_clip_uint8((x2 + 64) >> 7) as i32,
                    )
                }
                None => (0, 0),
            };
            let off = if target.is_packed4() { i } else { i * 2 * step };
            self.pair_rgb(target, i, y1, y2, u, v, a1, a2, &mut dest[off..], y);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed2(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum0: &[i32],
        lum1: &[i32],
        u0: &[i32],
        u1: &[i32],
        v0: &[i32],
        v1: &[i32],
        yalpha: i32,
        uvalpha: i32,
        alpha0: Option<&[i32]>,
        alpha1: Option<&[i32]>,
        y: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        let yalpha1 = 4096 - yalpha;
        let uvalpha1 = 4096 - uvalpha;
        for i in 0..pairs {
            let (a1l, a2l) = pair_at(lum0, i);
            let (b1l, b2l) = pair_at(lum1, i);
            let y1 = (a1l * yalpha1 + b1l * yalpha) >> 19;
            let y2 = (a2l * yalpha1 + b2l * yalpha) >> 19;
            let u = (u0[i] * uvalpha1 + u1[i] * uvalpha) >> 19;
            let v = (v0[i] * uvalpha1 + v1[i] * uvalpha) >> 19;
            let (a1, a2) = match (alpha0, alpha1) {
                (Some(a0), Some(a1)) => {
                    let (x1, x2) = pair_at(a0, i);
                    let (z1, z2) = pair_at(a1, i);
                    (
                        av_clip_uint8((x1 * yalpha1 + z1 * yalpha) >> 19) as i32,
                        av_clip_uint8((x2 * yalpha1 + z2 * yalpha) >> 19) as i32,
                    )
                }
                _ => (0, 0),
            };
            let off = if target.is_packed4() { i } else { i * 2 * step };
            self.pair_rgb(target, i, y1, y2, u, v, a1, a2, &mut dest[off..], y);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_x(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
        y: i32,
    ) {
        let pairs = ((self.dst_w + 1) >> 1) as usize;
        let step = target.step();
        for i in 0..pairs {
            let mut yy1 = 1 << 18;
            let mut yy2 = 1 << 18;
            let mut uu = 1 << 18;
            let mut vv = 1 << 18;
            let mut aa1 = 1 << 18;
            let mut aa2 = 1 << 18;
            for j in 0..lum.len() {
                let (l1, l2) = pair_at(lum[j], i);
                yy1 += l1 * lum_filter[j] as i32;
                yy2 += l2 * lum_filter[j] as i32;
            }
            for j in 0..u.len() {
                uu += u[j][i] * chr_filter[j] as i32;
                vv += v[j][i] * chr_filter[j] as i32;
            }
            for j in 0..alpha.len() {
                let (x1, x2) = pair_at(alpha[j], i);
                aa1 += x1 * lum_filter[j] as i32;
                aa2 += x2 * lum_filter[j] as i32;
            }
            let (mut a1, mut a2) = (aa1 >> 19, aa2 >> 19);
            if (a1 | a2) & 0x100 != 0 {
                a1 = av_clip_uint8(a1) as i32;
                a2 = av_clip_uint8(a2) as i32;
            }
            let off = if target.is_packed4() { i } else { i * 2 * step };
            self.pair_rgb(
                target,
                i,
                yy1 >> 19,
                yy2 >> 19,
                uu >> 19,
                vv >> 19,
                a1,
                a2,
                &mut dest[off..],
                y,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_full(
        &self,
        dest: &mut [u8],
        target: Packed8,
        lum: &[&[i32]],
        lum_filter: &[i16],
        u: &[&[i32]],
        v: &[&[i32]],
        chr_filter: &[i16],
        alpha: &[&[i32]],
        row: i32,
        dither_error: &mut [[i32; 3]],
    ) {
        let width = self.dst_w as usize;
        let step = target.step();
        let has_alpha = self.has_alpha;
        let mut err = [0i32; 3];
        let exact2 = |f: &[i16]| f.len() == 2 && f[1] + f[0] == 4096 && f[1] <= 4096;
        if lum.len() == 1 && (u.len() == 1 || (u.len() == 2 && exact2(chr_filter))) {
            // yuv2rgb_full_1_c_template
            let uvalpha = if u.len() == 2 { chr_filter[1] as i32 } else { 0 };
            let uvalpha1 = 4096 - uvalpha;
            for i in 0..width {
                let yy = lum[0][i].wrapping_mul(4);
                let (uu, vv) = if u.len() == 1 {
                    (
                        u[0][i].wrapping_sub(128 << 7).wrapping_mul(4),
                        v[0][i].wrapping_sub(128 << 7).wrapping_mul(4),
                    )
                } else {
                    (
                        u[0][i]
                            .wrapping_mul(uvalpha1)
                            .wrapping_add(u[1][i].wrapping_mul(uvalpha))
                            .wrapping_sub(128 << 19)
                            >> 10,
                        v[0][i]
                            .wrapping_mul(uvalpha1)
                            .wrapping_add(v[1][i].wrapping_mul(uvalpha))
                            .wrapping_sub(128 << 19)
                            >> 10,
                    )
                };
                let a = if has_alpha {
                    let mut a = (alpha[0][i] + 64) >> 7;
                    if a & 0x100 != 0 {
                        a = av_clip_uint8(a) as i32;
                    }
                    a
                } else {
                    0
                };
                self.write_full(
                    target,
                    yy,
                    uu,
                    vv,
                    a,
                    &mut dest[i * step..],
                    row,
                    i,
                    dither_error,
                    &mut err,
                );
            }
        } else if lum.len() == 2
            && u.len() == 2
            && exact2(lum_filter)
            && exact2(chr_filter)
        {
            // yuv2rgb_full_2_c_template
            let yalpha = lum_filter[1] as i32;
            let yalpha1 = 4096 - yalpha;
            let uvalpha = chr_filter[1] as i32;
            let uvalpha1 = 4096 - uvalpha;
            for i in 0..width {
                let yy = (lum[0][i]
                    .wrapping_mul(yalpha1)
                    .wrapping_add(lum[1][i].wrapping_mul(yalpha)))
                    >> 10;
                let uu = (u[0][i]
                    .wrapping_mul(uvalpha1)
                    .wrapping_add(u[1][i].wrapping_mul(uvalpha))
                    .wrapping_sub(128 << 19))
                    >> 10;
                let vv = (v[0][i]
                    .wrapping_mul(uvalpha1)
                    .wrapping_add(v[1][i].wrapping_mul(uvalpha))
                    .wrapping_sub(128 << 19))
                    >> 10;
                let a = if has_alpha {
                    let mut a = (alpha[0][i]
                        .wrapping_mul(yalpha1)
                        .wrapping_add(alpha[1][i].wrapping_mul(yalpha))
                        .wrapping_add(1 << 18))
                        >> 19;
                    if a & 0x100 != 0 {
                        a = av_clip_uint8(a) as i32;
                    }
                    a
                } else {
                    0
                };
                self.write_full(
                    target,
                    yy,
                    uu,
                    vv,
                    a,
                    &mut dest[i * step..],
                    row,
                    i,
                    dither_error,
                    &mut err,
                );
            }
        } else {
            // yuv2rgb_full_X_c_template
            for i in 0..width {
                let mut yy: i32 = 1 << 9;
                let mut uu: i32 = (1 << 9) - (128 << 19);
                let mut vv: i32 = (1 << 9) - (128 << 19);
                let mut aa: i32 = 1 << 18;
                for j in 0..lum.len() {
                    yy = yy.wrapping_add(lum[j][i].wrapping_mul(lum_filter[j] as i32));
                }
                for j in 0..u.len() {
                    uu = uu.wrapping_add(u[j][i].wrapping_mul(chr_filter[j] as i32));
                    vv = vv.wrapping_add(v[j][i].wrapping_mul(chr_filter[j] as i32));
                }
                for j in 0..alpha.len() {
                    aa = aa.wrapping_add(alpha[j][i].wrapping_mul(lum_filter[j] as i32));
                }
                let mut a = aa >> 19;
                if a & 0x100 != 0 {
                    a = av_clip_uint8(a) as i32;
                }
                self.write_full(
                    target,
                    yy >> 10,
                    uu >> 10,
                    vv >> 10,
                    a,
                    &mut dest[i * step..],
                    row,
                    i,
                    dither_error,
                    &mut err,
                );
            }
        }
        if matches!(
            target,
            Packed8::Rgb8 | Packed8::Bgr8 | Packed8::Rgb4Byte | Packed8::Bgr4Byte
        ) {
            dither_error[width] = err;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_full(
        &self,
        target: Packed8,
        y_in: i32,
        u: i32,
        v: i32,
        a: i32,
        dest: &mut [u8],
        _row: i32,
        pixel: usize,
        dither_error: &mut [[i32; 3]],
        err: &mut [i32; 3],
    ) {
        let t = self.yuv2rgb.as_ref().expect("tables");
        let mut y = y_in.wrapping_sub(t.yuv2rgb_y_offset);
        y = y.wrapping_mul(t.yuv2rgb_y_coeff);
        y = y.wrapping_add(1 << 21);
        let mut r = (y as u32)
            .wrapping_add((v as u32).wrapping_mul(t.yuv2rgb_v2r_coeff as u32)) as i32;
        let mut g = (y as u32)
            .wrapping_add((v as u32).wrapping_mul(t.yuv2rgb_v2g_coeff as u32))
            .wrapping_add((u as u32).wrapping_mul(t.yuv2rgb_u2g_coeff as u32)) as i32;
        let mut b = (y as u32)
            .wrapping_add((u as u32).wrapping_mul(t.yuv2rgb_u2b_coeff as u32)) as i32;
        if ((r | g | b) as u32) & 0xC000_0000 != 0 {
            r = clip_uintp2(r, 30);
            g = clip_uintp2(g, 30);
            b = clip_uintp2(b, 30);
        }
        match target {
            Packed8::Rgb24 => {
                dest[0] = (r >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (b >> 22) as u8;
            }
            Packed8::Bgr24 => {
                dest[0] = (b >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (r >> 22) as u8;
            }
            Packed8::Rgba => {
                dest[0] = (r >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (b >> 22) as u8;
                dest[3] = if self.has_alpha { a as u8 } else { 255 };
            }
            Packed8::Bgra => {
                dest[0] = (b >> 22) as u8;
                dest[1] = (g >> 22) as u8;
                dest[2] = (r >> 22) as u8;
                dest[3] = if self.has_alpha { a as u8 } else { 255 };
            }
            Packed8::Argb => {
                dest[0] = if self.has_alpha { a as u8 } else { 255 };
                dest[1] = (r >> 22) as u8;
                dest[2] = (g >> 22) as u8;
                dest[3] = (b >> 22) as u8;
            }
            Packed8::Abgr => {
                dest[0] = if self.has_alpha { a as u8 } else { 255 };
                dest[1] = (b >> 22) as u8;
                dest[2] = (g >> 22) as u8;
                dest[3] = (r >> 22) as u8;
            }
            Packed8::X2Rgb10 => {
                // `yuv2rgb_write_full` X2RGB10LE.
                let r = (r >> 20) as u32;
                let g = (g >> 20) as u32;
                let b = (b >> 20) as u32;
                let v = (3u32 << 30) + (r << 20) + (g << 10) + b;
                dest[0..4].copy_from_slice(&v.to_le_bytes());
            }
            Packed8::X2Bgr10 => {
                // `yuv2rgb_write_full` X2BGR10LE.
                let r = (r >> 20) as u32;
                let g = (g >> 20) as u32;
                let b = (b >> 20) as u32;
                let v = (3u32 << 30) + (b << 20) + (g << 10) + r;
                dest[0..4].copy_from_slice(&v.to_le_bytes());
            }
            Packed8::Rgb8 | Packed8::Bgr8 | Packed8::Rgb4Byte | Packed8::Bgr4Byte => {
                // `yuv2rgb_write_full` with SWS_DITHER_ED (the AUTO dither
                // selection for these formats when full chroma is active).
                let is_rgb8 = matches!(target, Packed8::Rgb8 | Packed8::Bgr8);
                let mut rr = r >> 22;
                let mut gg = g >> 22;
                let mut bb = b >> 22;
                rr = rr.wrapping_add(
                    (7 * err[0]
                        + dither_error[pixel][0]
                        + 5 * dither_error[pixel + 1][0]
                        + 3 * dither_error[pixel + 2][0])
                        >> 4,
                );
                gg = gg.wrapping_add(
                    (7 * err[1]
                        + dither_error[pixel][1]
                        + 5 * dither_error[pixel + 1][1]
                        + 3 * dither_error[pixel + 2][1])
                        >> 4,
                );
                bb = bb.wrapping_add(
                    (7 * err[2]
                        + dither_error[pixel][2]
                        + 5 * dither_error[pixel + 1][2]
                        + 3 * dither_error[pixel + 2][2])
                        >> 4,
                );
                dither_error[pixel][0] = err[0];
                dither_error[pixel][1] = err[1];
                dither_error[pixel][2] = err[2];
                if is_rgb8 {
                    let rv = (rr >> 5).clamp(0, 7);
                    let gv = (gg >> 5).clamp(0, 7);
                    let bv = (bb >> 6).clamp(0, 3);
                    err[0] = rr - rv * 36;
                    err[1] = gg - gv * 36;
                    err[2] = bb - bv * 85;
                    dest[0] = match target {
                        Packed8::Bgr8 => (rv + 8 * gv + 64 * bv) as u8,
                        _ => (bv + 4 * gv + 32 * rv) as u8,
                    };
                } else {
                    let rv = (rr >> 7).clamp(0, 1);
                    let gv = (gg >> 6).clamp(0, 3);
                    let bv = (bb >> 7).clamp(0, 1);
                    err[0] = rr - rv * 255;
                    err[1] = gg - gv * 85;
                    err[2] = bb - bv * 255;
                    dest[0] = match target {
                        Packed8::Bgr4Byte => (rv + 2 * gv + 8 * bv) as u8,
                        _ => (bv + 2 * gv + 8 * rv) as u8,
                    };
                }
            }
            Packed8::Rgb565
            | Packed8::Bgr565
            | Packed8::Rgb555
            | Packed8::Bgr555
            | Packed8::Rgb444
            | Packed8::Bgr444
            | Packed8::Rgb565Be
            | Packed8::Bgr565Be
            | Packed8::Rgb555Be
            | Packed8::Bgr555Be
            | Packed8::Rgb444Be
            | Packed8::Bgr444Be
            | Packed8::Rgb4
            | Packed8::Bgr4 => {
                // Upstream has no full-chroma writer for these targets;
                // run_packed never selects this path for them.
                debug_assert!(false, "no full-chroma writer for this RGB output");
            }
        }
    }
}

fn clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// The shared `if ((Y1 | Y2 | U | V) & 0x100)` clip of the packed writers.
fn clip_yuv4(y1: i32, y2: i32, u: i32, v: i32) -> (i32, i32, i32, i32) {
    if (y1 | y2 | u | v) & 0x100 != 0 {
        (
            av_clip_uint8(y1) as i32,
            av_clip_uint8(y2) as i32,
            av_clip_uint8(u) as i32,
            av_clip_uint8(v) as i32,
        )
    } else {
        (y1, y2, u, v)
    }
}

/// `accumulate_bit` of `yuv2mono_*_c_template`.
fn accumulate_mono_bit(acc: u32, val: i32) -> u32 {
    (acc << 1) | u32::from(val >= 234)
}

/// `output_pixel` of `yuv2mono_*_c_template`: MONOBLACK stores the bit mask
/// directly, MONOWHITE inverts it.
fn mono_output_byte(acc: u32, black: bool) -> u8 {
    if black {
        acc as u8
    } else {
        (!acc) as u8
    }
}

/// Clamped read of a mono sample (upstream's padded lines make the out-of-row
/// reads of widths that are not a multiple of 8 deterministic only in FFmpeg's
/// buffer; clamping keeps our reader in bounds).
fn mono_sample_at(line: &[i32], idx: usize) -> i32 {
    line.get(idx)
        .copied()
        .unwrap_or_else(|| line.last().copied().unwrap_or(0))
}

/// `output_pixels` of `yuv2422_*_c_template`. Writes past the row end (odd
/// width) are dropped: upstream's last pair reads padding that is not part
/// of the visible frame.
fn write_yuv422(dest: &mut [u8], pos: usize, target: PackedYuv, y1: i32, u: i32, y2: i32, v: i32) {
    let vals = match target {
        PackedYuv::Yuyv422 => [y1, u, y2, v],
        PackedYuv::Yvyu422 => [y1, v, y2, u],
        PackedYuv::Uyvy422 => [u, y1, v, y2],
        // VYU444, the AYUV family and the X-only packed targets have their
        // own writers.
        _ => return,
    };
    for (k, val) in vals.into_iter().enumerate() {
        if pos + k < dest.len() {
            dest[pos + k] = val as u8;
        }
    }
}

/// `output_pixels` of the 8-bit AYUV family (`yuv2ayuv_*` / `yuv2vuyX_*` /
/// `yuv2uyva_*`).
fn write_ayuv(dest: &mut [u8], pos: usize, target: PackedYuv, a: i32, y: i32, u: i32, v: i32) {
    let vals = match target {
        PackedYuv::Ayuv => [a, y, u, v],
        PackedYuv::Uyva => [u, y, v, a],
        // AV_PIX_FMT_VUYA || AV_PIX_FMT_VUYX
        _ => [v, u, y, a],
    };
    for (k, val) in vals.into_iter().enumerate() {
        if pos + k < dest.len() {
            dest[pos + k] = val as u8;
        }
    }
}

/// `output_pixel` of the MSB / semi-planar writers: clip the shifted value to
/// `depth` bits, then move the sample to its final position (`out_shift` is
/// `16 - depth` for the MSB and P01x formats, 0 for NV20).
fn write16_shifted(dest: &mut [u8], idx: usize, val: i32, depth: i32, out_shift: i32, be: bool) {
    let out = (clip_uintp2(val, depth) << out_shift) as u16;
    let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
    dest[2 * idx..2 * idx + 2].copy_from_slice(&bytes);
}

/// Native-order write of one 16-bit sample at a byte offset. Writes past the
/// visible row are dropped (odd widths: upstream writes into the row padding).
fn write_u16_at(dest: &mut [u8], pos: usize, val: u16, be: bool) {
    if pos + 2 > dest.len() {
        return;
    }
    let bytes = if be { val.to_be_bytes() } else { val.to_le_bytes() };
    dest[pos..pos + 2].copy_from_slice(&bytes);
}

/// `yuv2ya16_*`: the Y/A pair of one pixel (4 bytes per pixel).
fn write_u16_pair(dest: &mut [u8], i: usize, y: u16, a: u16, be: bool) {
    write_u16_at(dest, 4 * i, y, be);
    write_u16_at(dest, 4 * i + 2, a, be);
}

/// `output_pixel` of the Y2xx / XV36 writers: clip the shifted value to
/// `bits`, then move it into place (`output_shift`).
fn write16_clipped(
    dest: &mut [u8],
    pos: usize,
    val: i32,
    shift: i32,
    bits: i32,
    output_shift: i32,
    be: bool,
) {
    if pos + 2 > dest.len() {
        // Odd widths: upstream writes into the row padding.
        return;
    }
    let out = (clip_uintp2(val >> shift, bits) << output_shift) as u16;
    let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
    dest[pos..pos + 2].copy_from_slice(&bytes);
}

/// `yuv2plane1_float_c`: the 16-bit intermediate scaled to [0, 1] as f32.
pub fn write_plane1_float(src: &[i32], dest: &mut [u8], be: bool) {
    let mult = 1.0f32 / 65535.0f32;
    for i in 0..dest.len() / 4 {
        let val = (src[i] + (1 << 2)) >> 3;
        let v = clip_uintp2(val, 16) as u16;
        let f = mult * (v as f32);
        let bytes = if be {
            f.to_bits().to_be_bytes()
        } else {
            f.to_bits().to_le_bytes()
        };
        dest[4 * i..4 * i + 4].copy_from_slice(&bytes);
    }
}

/// `yuv2planeX_float_c`.
pub fn write_plane_x_float(filter: &[i16], src: &[&[i32]], dest: &mut [u8], be: bool) {
    let mult = 1.0f32 / 65535.0f32;
    for i in 0..dest.len() / 4 {
        let mut val: i32 = (1 << 14) - 0x4000_0000;
        for (j, line) in src.iter().enumerate() {
            val = val.wrapping_add(line[i].wrapping_mul(filter[j] as i32));
        }
        let v = (0x8000i32.wrapping_add(av_clip_int16(val >> 15) as i32)) as u16;
        let f = mult * (v as f32);
        let bytes = if be {
            f.to_bits().to_be_bytes()
        } else {
            f.to_bits().to_le_bytes()
        };
        dest[4 * i..4 * i + 4].copy_from_slice(&bytes);
    }
}


/// `yuv2msbplane1_10_c_template` / `yuv2p01xl1_c`: one sample per pixel,
/// clipped to `depth` bits and left-shifted by `out_shift`.
pub fn write_plane1_shifted(
    src: &[i32],
    dest: &mut [u8],
    depth: i32,
    out_shift: i32,
    be: bool,
) {
    let shift = 15 - depth;
    for i in 0..dest.len() / 2 {
        let val = (src[i] as i16 as i32) + (1 << (shift - 1));
        write16_shifted(dest, i, val >> shift, depth, out_shift, be);
    }
}

/// `yuv2msbplaneX_10_c_template` / `yuv2p01xlX_c`: filtered sample, clipped
/// to `depth` bits and left-shifted by `out_shift`.
pub fn write_plane_x_shifted(
    filter: &[i16],
    src: &[&[i32]],
    dest: &mut [u8],
    depth: i32,
    out_shift: i32,
    be: bool,
) {
    let shift = 11 + 16 - depth;
    for i in 0..dest.len() / 2 {
        let mut val: i32 = 1 << (shift - 1);
        for (j, line) in src.iter().enumerate() {
            val = val.wrapping_add((line[i] as i16 as i32).wrapping_mul(filter[j] as i32));
        }
        write16_shifted(dest, i, val >> shift, depth, out_shift, be);
    }
}

/// `yuv2p01xcX_c`: interleaved U/V chroma of a semi-planar destination
/// (P010/P012/NV20). The chroma dither is ignored upstream.
pub fn write_chroma_x_shifted(
    filter: &[i16],
    u: &[&[i32]],
    v: &[&[i32]],
    dest: &mut [u8],
    depth: i32,
    out_shift: i32,
    be: bool,
) {
    let shift = 11 + 16 - depth;
    for i in 0..dest.len() / 4 {
        let mut uu: i32 = 1 << (shift - 1);
        let mut vv: i32 = 1 << (shift - 1);
        for (j, line) in u.iter().enumerate() {
            uu = uu.wrapping_add((line[i] as i16 as i32).wrapping_mul(filter[j] as i32));
        }
        for (j, line) in v.iter().enumerate() {
            vv = vv.wrapping_add((line[i] as i16 as i32).wrapping_mul(filter[j] as i32));
        }
        write16_shifted(dest, 2 * i, uu >> shift, depth, out_shift, be);
        write16_shifted(dest, 2 * i + 1, vv >> shift, depth, out_shift, be);
    }
}

/// `yuv2nv12cX_16_c_template`: 16-bit interleaved U/V chroma of a
/// semi-planar destination (P016/P216/P416).
pub fn write_chroma16(filter: &[i16], u: &[&[i32]], v: &[&[i32]], dest: &mut [u8], be: bool) {
    for i in 0..dest.len() / 4 {
        let mut uu: i32 = (1 << 14) - 0x4000_0000;
        let mut vv: i32 = uu;
        for (j, line) in u.iter().enumerate() {
            uu = uu.wrapping_add(line[i].wrapping_mul(filter[j] as i32));
        }
        for (j, line) in v.iter().enumerate() {
            vv = vv.wrapping_add(line[i].wrapping_mul(filter[j] as i32));
        }
        let out_u = (0x8000i32.wrapping_add(av_clip_int16(uu >> 15) as i32)) as u16;
        let out_v = (0x8000i32.wrapping_add(av_clip_int16(vv >> 15) as i32)) as u16;
        let (bu, bv) = if be {
            (out_u.to_be_bytes(), out_v.to_be_bytes())
        } else {
            (out_u.to_le_bytes(), out_v.to_le_bytes())
        };
        dest[4 * i..4 * i + 2].copy_from_slice(&bu);
        dest[4 * i + 2..4 * i + 4].copy_from_slice(&bv);
    }
}

/// `yuv2plane1_8_c` / `yuv2plane1_10_c` (9-14 bit) / `yuv2plane1_16_c`.
pub fn write_plane1(
    src: &[i32],
    dest: &mut [u8],
    depth: i32,
    dither: &[u8; 8],
    offset: usize,
    be: bool,
) {
    if depth <= 8 {
        for i in 0..dest.len() {
            let val = (src[i] + dither[(i + offset) & 7] as i32) >> 7;
            dest[i] = val.clamp(0, 255) as u8;
        }
    } else if depth == 16 {
        for i in 0..dest.len() / 2 {
            let val = src[i] + (1 << 2);
            let out = (val >> 3) as u16;
            let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
            dest[2 * i..2 * i + 2].copy_from_slice(&bytes);
        }
    } else if (9..=14).contains(&depth) {
        // `yuv2plane1_10_c_template`: the 15-bit intermediate is read back
        // as int16_t, rounded and clipped to `depth` bits.
        let shift = 15 - depth;
        for i in 0..dest.len() / 2 {
            let val = (src[i] as i16 as i32) + (1 << (shift - 1));
            let out = clip_uintp2(val >> shift, depth) as u16;
            let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
            dest[2 * i..2 * i + 2].copy_from_slice(&bytes);
        }
    } else {
        panic!("unsupported planar output depth {depth}");
    }
}

/// `yuv2planeX_8_c` / `yuv2planeX_10_c` (9-14 bit) / `yuv2planeX_16_c`.
pub fn write_plane_x(
    filter: &[i16],
    src: &[&[i32]],
    dest: &mut [u8],
    depth: i32,
    dither: &[u8; 8],
    offset: usize,
    be: bool,
) {
    if depth <= 8 {
        for i in 0..dest.len() {
            let mut val = (dither[(i + offset) & 7] as i32) << 12;
            for (j, line) in src.iter().enumerate() {
                val = val.wrapping_add(line[i].wrapping_mul(filter[j] as i32) as u32 as i32);
            }
            dest[i] = (val >> 19).clamp(0, 255) as u8;
        }
    } else if depth == 16 {
        for i in 0..dest.len() / 2 {
            let mut val: i32 = (1 << 14) - 0x4000_0000;
            for (j, line) in src.iter().enumerate() {
                val = val.wrapping_add(line[i].wrapping_mul(filter[j] as i32));
            }
            let out = (0x8000i32.wrapping_add(av_clip_int16(val >> 15) as i32)) as u16;
            let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
            dest[2 * i..2 * i + 2].copy_from_slice(&bytes);
        }
    } else if (9..=14).contains(&depth) {
        // `yuv2planeX_10_c_template`: int16_t source samples, unsigned
        // clipping to `depth` bits, no bias.
        let shift = 11 + 16 - depth;
        for i in 0..dest.len() / 2 {
            let mut val: i32 = 1 << (shift - 1);
            for (j, line) in src.iter().enumerate() {
                val = val.wrapping_add((line[i] as i16 as i32).wrapping_mul(filter[j] as i32));
            }
            let out = clip_uintp2(val >> shift, depth) as u16;
            let bytes = if be { out.to_be_bytes() } else { out.to_le_bytes() };
            dest[2 * i..2 * i + 2].copy_from_slice(&bytes);
        }
    } else {
        panic!("unsupported planar output depth {depth}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_output_targets() {
        assert_eq!(Packed8::from_fmt(AV_PIX_FMT_ARGB), Some(Packed8::Argb));
        assert_eq!(Packed8::from_fmt(AV_PIX_FMT_ABGR), Some(Packed8::Abgr));
        assert_eq!(
            Packed8::from_fmt(fmt::AV_PIX_FMT_RGB565BE),
            Some(Packed8::Rgb565Be)
        );
        assert_eq!(
            Packed8::from_fmt(fmt::AV_PIX_FMT_RGB4_BYTE),
            Some(Packed8::Rgb4Byte)
        );
        assert_eq!(Packed8::Rgb8.step(), 1);
        assert_eq!(Packed8::Argb.step(), 4);
        assert!(Packed8::Rgb8.supports_full());
        assert!(Packed8::Rgb4Byte.supports_full());
        assert!(!Packed8::Rgb4.supports_full());
        assert!(Packed8::Rgb4.is_packed4());
        assert_eq!(Packed16::from_fmt(AV_PIX_FMT_RGB48LE), Some(Packed16::Rgb48Le));
        assert_eq!(
            Packed16::from_fmt(fmt::AV_PIX_FMT_RGBA64BE),
            Some(Packed16::Rgba64Be)
        );
        assert_eq!(Packed16::Bgra64Le.step(), 8);
        assert_eq!(Packed16::Bgr48Be.step(), 6);
        assert!(Packed16::Rgba64Be.is_be());
        assert!(Packed16::Rgb48Le.rgb_order());
        assert!(!Packed16::Bgr48Le.rgb_order());
    }

    #[test]
    fn planar_rgb_input_kinds() {
        assert_eq!(planar_rgb_in_kind(AV_PIX_FMT_GBRP), Some(PlanarRgbIn::U8));
        assert_eq!(
            planar_rgb_in_kind(fmt::AV_PIX_FMT_GBRAP12BE),
            Some(PlanarRgbIn::U16 {
                bpc: 12,
                rdpx_shift: 16
            })
        );
        assert_eq!(
            planar_rgb_in_kind(fmt::AV_PIX_FMT_GBRP10MSBLE),
            Some(PlanarRgbIn::U16 {
                bpc: 10,
                rdpx_shift: 10
            })
        );
        assert_eq!(
            planar_rgb_in_kind(fmt::AV_PIX_FMT_GBRPF32LE),
            Some(PlanarRgbIn::F32)
        );
        for fmt in [
            fmt::AV_PIX_FMT_GBRPF16BE,
            fmt::AV_PIX_FMT_GBRPF16LE,
            fmt::AV_PIX_FMT_GBRAPF16BE,
            fmt::AV_PIX_FMT_GBRAPF16LE,
        ] {
            assert_eq!(planar_rgb_in_kind(fmt), Some(PlanarRgbIn::F16));
        }
        assert_eq!(planar_rgb_in_kind(fmt::AV_PIX_FMT_GBRAP32BE), None);
    }

    #[test]
    fn half_to_float_bit_exact() {
        assert_eq!(half_to_float(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(half_to_float(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(half_to_float(0x3c00).to_bits(), 0x3f80_0000); // 1.0
        assert_eq!(half_to_float(0xbc00).to_bits(), 0xbf80_0000); // -1.0
        assert_eq!(half_to_float(0x0001).to_bits(), 0x3380_0000); // min subnormal
        assert_eq!(half_to_float(0x03ff).to_bits(), 0x387f_c000); // max subnormal
        assert_eq!(half_to_float(0x7bff).to_bits(), 0x477f_e000); // max finite
        assert_eq!(half_to_float(0x7c00).to_bits(), 0x7f80_0000); // +inf
        assert_eq!(half_to_float(0xfc00).to_bits(), 0xff80_0000); // -inf
        assert_eq!(half_to_float(0x7c01).to_bits(), 0x7fc0_2000); // NaN
        assert_eq!(half_to_float(0xffff).to_bits(), 0xffff_e000); // -NaN
        assert_eq!(half_to_float(0x3555).to_bits(), 0x3eaa_a000); // ~0.333
    }

    #[test]
    fn plane1_10bit_rounding() {
        // yuv2plane1_10: int16 src, (src + 16) >> 5 clipped to 10 bits.
        let src = [0i32, 15, 16, 31, 32, -32, 32767];
        let mut dst = [0u8; 14];
        write_plane1(&src, &mut dst, 10, &PB_64, 0, false);
        let vals: Vec<u16> = (0..7)
            .map(|i| u16::from_le_bytes([dst[2 * i], dst[2 * i + 1]]))
            .collect();
        assert_eq!(vals, [0, 0, 1, 1, 1, 0, 1023]);
    }

    #[test]
    fn plane1_10bit_big_endian() {
        let src = [32767i32];
        let mut dst = [0u8; 2];
        write_plane1(&src, &mut dst, 10, &PB_64, 0, true);
        assert_eq!(dst, [0x03, 0xFF]);
    }

    #[test]
    fn plane_x_10bit() {
        // yuv2planeX_10: shift = 27 - depth, round, unsigned clip.
        let line = [100i32, -100];
        let lines: Vec<&[i32]> = vec![&line];
        let mut dst = [0u8; 4];
        write_plane_x(&[16384], &lines, &mut dst, 10, &PB_64, 0, false);
        let vals: Vec<u16> = (0..2)
            .map(|i| u16::from_le_bytes([dst[2 * i], dst[2 * i + 1]]))
            .collect();
        assert_eq!(vals, [13, 0]);
    }

    #[test]
    fn range_convert_8bit_limited_to_full() {
        let (lum, chr) = init_range_convert(false, true, 8);
        // solve_range_convert(src 16..235 -> 0..255)
        assert_eq!(lum.coeff, 19078);
        assert_eq!(lum.offset, -39084288);
        // chroma 16..240 -> 0..255
        assert_eq!(chr.coeff, 18652);
        assert_eq!(chr.offset, -38207488);
    }

    #[test]
    fn range_convert_8bit_full_to_limited() {
        let (lum, chr) = init_range_convert(true, false, 8);
        // 0..255 -> 16..235
        assert_eq!(lum.coeff, 14071);
        assert_eq!(lum.offset, 33561472);
        // 0..255 -> 16..240
        assert_eq!(chr.coeff, 14393);
        assert_eq!(chr.offset, 33537152);
    }

    #[test]
    fn dither_table_matches_upstream() {
        assert_eq!(DITHER_8X8_128[0], [36, 68, 60, 92, 34, 66, 58, 90]);
        assert_eq!(DITHER_8X8_128[1], [100, 4, 124, 28, 98, 2, 122, 26]);
        assert_eq!(DITHER_8X8_128[7], [112, 16, 104, 8, 118, 22, 110, 14]);
        assert_eq!(DITHER_8X8_128[8], DITHER_8X8_128[0]);
        assert_eq!(PB_64, [64; 8]);
    }

    #[test]
    fn plane1_rounding() {
        let src = [0i32, 63, 64, 127, 128, 16383, 16384];
        let mut dst = [0u8; 7];
        write_plane1(&src, &mut dst, 8, &PB_64, 0, false);
        assert_eq!(dst, [0, 0, 1, 1, 1, 128, 128]);
    }

    #[test]
    fn plane1_16bit_rounding() {
        // yuv2plane1_16: (src + 4) >> 3
        let src = [0i32, 4, 8, 12, 131068, 131072];
        let mut dst = [0u8; 12];
        write_plane1(&src, &mut dst, 16, &PB_64, 0, false);
        let vals: Vec<u16> = (0..6)
            .map(|i| u16::from_le_bytes([dst[2 * i], dst[2 * i + 1]]))
            .collect();
        assert_eq!(vals, [0, 1, 1, 2, 16384, 16384]);
    }

    #[test]
    fn float_plane1_layout_and_clip() {
        // yuv2plane1_float: val = (src + 4) >> 3 clipped to uint16, then
        // scaled by 1/65535 as f32.
        let mult = 1.0f32 / 65535.0f32;
        let src = [-100i32, 0, 4, 8, 524_288];
        let mut le = [0u8; 20];
        write_plane1_float(&src, &mut le, false);
        let vals: Vec<f32> = (0..5)
            .map(|i| f32::from_le_bytes([le[4 * i], le[4 * i + 1], le[4 * i + 2], le[4 * i + 3]]))
            .collect();
        assert_eq!(vals[0], 0.0);
        assert_eq!(vals[1], 0.0);
        assert_eq!(vals[2], mult * 1.0);
        assert_eq!(vals[3], mult * 1.0);
        // 524288 + 4 >> 3 = 65536 -> clipped to 65535.
        assert_eq!(vals[4], mult * 65535.0);

        let mut be = [0u8; 4];
        write_plane1_float(&[8], &mut be, true);
        let mut le1 = [0u8; 4];
        write_plane1_float(&[8], &mut le1, false);
        assert_eq!(be, [le1[3], le1[2], le1[1], le1[0]]);
    }

    #[test]
    fn ya16_pair_layout() {
        let mut dst = [0u8; 8];
        write_u16_pair(&mut dst, 0, 0x1234, 0xABCD, false);
        write_u16_pair(&mut dst, 1, 0x5678, 0xEF01, true);
        assert_eq!(dst[0..4], [0x34, 0x12, 0xCD, 0xAB]);
        assert_eq!(dst[4..8], [0x56, 0x78, 0xEF, 0x01]);
    }
}
