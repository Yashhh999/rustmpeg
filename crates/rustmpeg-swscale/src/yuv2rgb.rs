//! `libswscale/yuv2rgb.c` (+ the `YUV420FUNC`/`YUV422FUNC` converters it
//! registers): YUV -> packed RGB lookup tables and the byte-exact direct
//! converters used when no scaling is required.
//!
//! The table construction is a literal port of `ff_yuv2rgb_c_init_tables`
//! for the packed depths this crate targets (12, 15, 16, 24, 30 and 32
//! bits). Pointer-based C tables are modelled as element offsets into a
//! flat `y_table`, keeping the exact integer arithmetic of the original.

use crate::fmt;
use rustmpeg_util::char::av_clip_uint8;
use rustmpeg_util::pixfmt::*;

pub const YUVRGB_TABLE_HEADROOM: i32 = 512;
pub const YUVRGB_TABLE_LUMA_HEADROOM: i32 = 512;

const TABLE_SIZE: usize = (256 + 2 * YUVRGB_TABLE_HEADROOM as usize) as usize;

/// Lookup tables equivalent to `SwsInternal::{table_rV, table_gU,
/// table_bU, table_gV}` plus the flat luma table(s) they point into.
#[derive(Debug, Clone, Default)]
pub struct Yuv2RgbTables {
    /// Flat table storage (8/16/32-bit entries widened to u32).
    pub y_table: Vec<u32>,
    pub table_rv: Vec<i32>,
    pub table_gu: Vec<i32>,
    pub table_bu: Vec<i32>,
    pub table_gv: Vec<i32>,
    pub yuv2rgb_y_offset: i32,
    pub yuv2rgb_y_coeff: i32,
    pub yuv2rgb_v2r_coeff: i32,
    pub yuv2rgb_v2g_coeff: i32,
    pub yuv2rgb_u2g_coeff: i32,
    pub yuv2rgb_u2b_coeff: i32,
}

#[inline]
fn clip8(v: i32) -> i32 {
    av_clip_uint8(v) as i32
}

fn round_to_int16(f: i64) -> i32 {
    let r = ((f + (1 << 15)) >> 16) as i32;
    if r < -0x7FFF {
        0x8000
    } else if r > 0x7FFF {
        0x7FFF
    } else {
        r
    }
}

/// `fill_table`: table[i] = base + (clip8(i-headroom)*inc >> 16) - (inc >> 9).
fn fill_table(table: &mut [i32], inc: i64) {
    for i in 0..TABLE_SIZE {
        let cb = clip8(i as i32 - YUVRGB_TABLE_HEADROOM) as i64 * inc;
        table[i] = ((cb >> 16) as i32) - ((inc >> 9) as i32);
    }
}

/// `fill_gv_table`: table[i] = -(inc >> 9) + (clip8(i-headroom)*inc >> 16).
fn fill_gv_table(table: &mut [i32], inc: i64) {
    let off = -((inc >> 9) as i32);
    for i in 0..TABLE_SIZE {
        let cb = clip8(i as i32 - YUVRGB_TABLE_HEADROOM) as i64 * inc;
        table[i] = off + ((cb >> 16) as i32);
    }
}

/// `isRgb` predicate of `ff_yuv2rgb_c_init_tables`, restricted to the
/// packed formats this crate supports.
fn is_rgb(dst_format: i32) -> bool {
    dst_format == fmt::AV_PIX_FMT_RGB32
        || dst_format == fmt::AV_PIX_FMT_RGB32_1
        || dst_format == AV_PIX_FMT_BGR24
        || dst_format == fmt::AV_PIX_FMT_X2RGB10LE
        || dst_format == fmt::AV_PIX_FMT_RGB565BE
        || dst_format == AV_PIX_FMT_RGB565LE
        || dst_format == fmt::AV_PIX_FMT_RGB555BE
        || dst_format == AV_PIX_FMT_RGB555LE
        || dst_format == fmt::AV_PIX_FMT_RGB444BE
        || dst_format == fmt::AV_PIX_FMT_RGB444LE
        || dst_format == fmt::AV_PIX_FMT_RGB8
        || dst_format == fmt::AV_PIX_FMT_RGB4
        || dst_format == fmt::AV_PIX_FMT_RGB4_BYTE
        || dst_format == AV_PIX_FMT_MONOBLACK
}

/// `AV_PIX_FMT_NE(be, le)` on this little-endian host resolves to the second
/// argument. Upstream calls it as `AV_PIX_FMT_NE(RGB565LE, RGB565BE)` (the
/// native id first), so `isNotNe` is true for the *big-endian* variants.
fn is_not_ne(dst_format: i32) -> bool {
    matches!(
        dst_format,
        fmt::AV_PIX_FMT_X2RGB10BE
            | fmt::AV_PIX_FMT_X2BGR10BE
            | fmt::AV_PIX_FMT_RGB565BE
            | fmt::AV_PIX_FMT_BGR565BE
            | fmt::AV_PIX_FMT_RGB555BE
            | fmt::AV_PIX_FMT_BGR555BE
            | fmt::AV_PIX_FMT_RGB444BE
            | fmt::AV_PIX_FMT_BGR444BE
    )
}

/// `av_clip_uintp2_c`.
fn clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// Literal port of `ff_yuv2rgb_c_init_tables` for a packed RGB destination.
///
/// `inv_table` is the `{crv, cbu, cgu, cgv}` coefficient set, `full_range`
/// is the *source* range flag (`srcRange` in `sws_setColorspaceDetails`).
pub fn yuv2rgb_c_init_tables(
    dst_format: i32,
    src_format: i32,
    inv_table: [i32; 4],
    full_range: bool,
    brightness: i32,
    contrast: i32,
    saturation: i32,
) -> Yuv2RgbTables {
    // `0rgb`/`rgb0`/`0bgr`/`bgr0` use the same packed layouts as
    // ARGB/RGBA/ABGR/BGRA (the unused byte carries alpha/max when present).
    let dst_format = match dst_format {
        fmt::AV_PIX_FMT_0RGB => AV_PIX_FMT_ARGB,
        fmt::AV_PIX_FMT_RGB0 => AV_PIX_FMT_RGBA,
        fmt::AV_PIX_FMT_0BGR => AV_PIX_FMT_ABGR,
        fmt::AV_PIX_FMT_BGR0 => AV_PIX_FMT_BGRA,
        other => other,
    };
    let is_rgb = is_rgb(dst_format);

    let yoffs = (if full_range { 384 } else { 326 }) + YUVRGB_TABLE_LUMA_HEADROOM;
    let table_plane_size = 1024 + 2 * YUVRGB_TABLE_LUMA_HEADROOM;

    let mut crv = inv_table[0] as i64;
    let mut cbu = inv_table[1] as i64;
    let mut cgu = -(inv_table[2] as i64);
    let mut cgv = -(inv_table[3] as i64);
    let mut cy: i64 = 1 << 16;
    let mut oy: i64 = 0;

    if !full_range {
        cy = (cy * 255) / 219;
        oy = 16 << 16;
    } else {
        crv = (crv * 224) / 255;
        cbu = (cbu * 224) / 255;
        cgu = (cgu * 224) / 255;
        cgv = (cgv * 224) / 255;
    }

    let (contrast64, saturation64) = (contrast as i64, saturation as i64);
    cy = (cy * contrast64) >> 16;
    crv = (crv * contrast64 * saturation64) >> 32;
    cbu = (cbu * contrast64 * saturation64) >> 32;
    cgu = (cgu * contrast64 * saturation64) >> 32;
    cgv = (cgv * contrast64 * saturation64) >> 32;
    oy -= 256 * brightness as i64;

    let mut out = Yuv2RgbTables {
        y_table: Vec::new(),
        table_rv: vec![0; TABLE_SIZE],
        table_gu: vec![0; TABLE_SIZE],
        table_bu: vec![0; TABLE_SIZE],
        table_gv: vec![0; TABLE_SIZE],
        yuv2rgb_y_coeff: round_to_int16(cy * (1 << 13)),
        yuv2rgb_y_offset: round_to_int16(oy * (1 << 9)) as i16 as i32,
        yuv2rgb_v2r_coeff: round_to_int16(crv * (1 << 13)),
        yuv2rgb_v2g_coeff: round_to_int16(cgv * (1 << 13)),
        yuv2rgb_u2g_coeff: round_to_int16(cgu * (1 << 13)),
        yuv2rgb_u2b_coeff: round_to_int16(cbu * (1 << 13)),
    };

    // scale coefficients by cy
    crv = ((crv * (1 << 16)) + 0x8000) / cy.max(1);
    cbu = ((cbu * (1 << 16)) + 0x8000) / cy.max(1);
    cgu = ((cgu * (1 << 16)) + 0x8000) / cy.max(1);
    cgv = ((cgv * (1 << 16)) + 0x8000) / cy.max(1);

    let plane = table_plane_size as usize;
    let yoffs = yoffs as usize;

    match fmt::bits_per_pixel(dst_format) {
        1 => {
            // `yuv2rgb_c_1_ordered_dither` (MONOBLACK): 1-bit luma table.
            let mut y_table = vec![0u32; plane];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane - 110 {
                y_table[i + 110] =
                    (av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32) >> 7;
                yb += cy;
            }
            fill_table(&mut out.table_gu, cgu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_gu[i] += yoffs as i32;
            }
            out.y_table = y_table;
        }
        24 | 48 => {
            let mut y_table = vec![0u32; plane];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane {
                y_table[i] = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                yb += cy;
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32;
                out.table_bu[i] += yoffs as i32;
            }
            out.y_table = y_table;
        }
        4 => {
            let rbase = if is_rgb { 3 } else { 0 };
            let gbase = 1i32;
            let bbase = if is_rgb { 0 } else { 3 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane - 110 {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i + 110] = (yval >> 7) << rbase;
                y_table[i + 37 + plane] = ((yval + 43) / 85) << gbase;
                y_table[i + 110 + 2 * plane] = (yval >> 7) << bbase;
                yb += cy;
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        8 => {
            let rbase = if is_rgb { 5 } else { 0 };
            let gbase = if is_rgb { 2 } else { 3 };
            let bbase = if is_rgb { 0 } else { 6 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane - 38 {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i + 16] = ((yval + 18) / 36) << rbase;
                y_table[i + 16 + plane] = ((yval + 18) / 36) << gbase;
                y_table[i + 37 + 2 * plane] = ((yval + 43) / 85) << bbase;
                yb += cy;
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        12 => {
            let rbase = if is_rgb { 8 } else { 0 };
            let gbase = 4;
            let bbase = if is_rgb { 0 } else { 8 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - (YUVRGB_TABLE_LUMA_HEADROOM as i64) * cy - oy;
            for i in 0..plane {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i] = (yval >> 4) << rbase;
                y_table[i + plane] = (yval >> 4) << gbase;
                y_table[i + 2 * plane] = (yval >> 4) << bbase;
                yb += cy;
            }
            if is_not_ne(dst_format) {
                for v in y_table.iter_mut() {
                    *v = (*v as u16).swap_bytes() as u32;
                }
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        15 | 16 => {
            let bpp = fmt::bits_per_pixel(dst_format);
            let rbase = if is_rgb { bpp - 5 } else { 0 };
            let gbase = 5;
            let bbase = if is_rgb { 0 } else { bpp - 5 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - (YUVRGB_TABLE_LUMA_HEADROOM as i64) * cy - oy;
            for i in 0..plane {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i] = (yval >> 3) << rbase;
                y_table[i + plane] = (yval >> (18 - bpp)) << gbase;
                y_table[i + 2 * plane] = (yval >> 3) << bbase;
                yb += cy;
            }
            if is_not_ne(dst_format) {
                for v in y_table.iter_mut() {
                    *v = (*v as u16).swap_bytes() as u32;
                }
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        30 => {
            let rbase = if is_rgb { 20 } else { 0 };
            let gbase = 10;
            let bbase = if is_rgb { 0 } else { 20 };
            let need_alpha = fmt::is_alpha(src_format);
            let abase = if need_alpha { 0 } else { 30 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - (YUVRGB_TABLE_LUMA_HEADROOM as i64) * cy - oy;
            for i in 0..plane {
                let yval = clip_uintp2(((yb + 0x8000) >> 14) as i32, 10) as u32;
                y_table[i] = (yval << rbase)
                    + if need_alpha { 0 } else { 255u32 << abase };
                y_table[i + plane] = yval << gbase;
                y_table[i + 2 * plane] = yval << bbase;
                yb += cy;
            }
            if is_not_ne(dst_format) {
                for v in y_table.iter_mut() {
                    *v = v.swap_bytes();
                }
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        32 | 64 => {
            let base = if dst_format == fmt::AV_PIX_FMT_RGB32_1
                || dst_format == fmt::AV_PIX_FMT_BGR32_1
            {
                8
            } else {
                0
            };
            let rbase = base + if is_rgb { 16 } else { 0 };
            let gbase = base + 8;
            let bbase = base + if is_rgb { 0 } else { 16 };
            let need_alpha = fmt::is_alpha(src_format);
            let abase = if need_alpha { 0 } else { (base + 24) & 31 };
            let mut y_table = vec![0u32; plane * 3];
            let mut yb = -(384 << 16) - YUVRGB_TABLE_LUMA_HEADROOM as i64 * cy - oy;
            for i in 0..plane {
                let yval = av_clip_uint8(((yb + 0x8000) >> 16) as i32) as u32;
                y_table[i] = (yval << rbase) + if need_alpha { 0 } else { 255u32 << abase };
                y_table[i + plane] = yval << gbase;
                y_table[i + 2 * plane] = yval << bbase;
                yb += cy;
            }
            fill_table(&mut out.table_rv, crv);
            fill_table(&mut out.table_gu, cgu);
            fill_table(&mut out.table_bu, cbu);
            fill_gv_table(&mut out.table_gv, cgv);
            for i in 0..TABLE_SIZE {
                out.table_rv[i] += yoffs as i32;
                out.table_gu[i] += yoffs as i32 + plane as i32;
                out.table_bu[i] += yoffs as i32 + 2 * plane as i32;
            }
            out.y_table = y_table;
        }
        bpp => {
            // `ff_yuv2rgb_c_init_tables` returns AVERROR(EINVAL) here, which
            // the caller ignores. The planar RGB writers only use the
            // coefficient fields, so an empty luma table is fine.
            if !(fmt::is_planar(dst_format) && bpp > 24) {
                panic!("yuv2rgb table depth not ported: {bpp} bpp");
            }
        }
    }
    out
}

/// `ff_dither_2x2_4` (output.c).
pub const DITHER_2X2_4: [[u8; 8]; 3] = [
    [1, 3, 1, 3, 1, 3, 1, 3],
    [2, 0, 2, 0, 2, 0, 2, 0],
    [1, 3, 1, 3, 1, 3, 1, 3],
];

/// `ff_dither_2x2_8` (output.c).
pub const DITHER_2X2_8: [[u8; 8]; 3] = [
    [6, 2, 6, 2, 6, 2, 6, 2],
    [0, 4, 0, 4, 0, 4, 0, 4],
    [6, 2, 6, 2, 6, 2, 6, 2],
];

/// `ff_dither_4x4_16` (output.c).
pub const DITHER_4X4_16: [[u8; 8]; 5] = [
    [8, 4, 11, 7, 8, 4, 11, 7],
    [2, 14, 1, 13, 2, 14, 1, 13],
    [10, 6, 9, 5, 10, 6, 9, 5],
    [0, 12, 3, 15, 0, 12, 3, 15],
    [8, 4, 11, 7, 8, 4, 11, 7],
];

/// `ff_dither_8x8_32` (output.c), used by the 8-bit RGB dither converter.
pub const DITHER_8X8_32: [[u8; 8]; 9] = [
    [17, 9, 23, 15, 16, 8, 22, 14],
    [5, 29, 3, 27, 4, 28, 2, 26],
    [21, 13, 19, 11, 20, 12, 18, 10],
    [0, 24, 6, 30, 1, 25, 7, 31],
    [16, 8, 22, 14, 17, 9, 23, 15],
    [4, 28, 2, 26, 5, 29, 3, 27],
    [20, 12, 18, 10, 21, 13, 19, 11],
    [1, 25, 7, 31, 0, 24, 6, 30],
    [17, 9, 23, 15, 16, 8, 22, 14],
];

/// `ff_dither_8x8_73` (output.c), the green / 4-bit dither.
pub const DITHER_8X8_73: [[u8; 8]; 9] = [
    [0, 55, 14, 68, 3, 58, 17, 72],
    [37, 18, 50, 32, 40, 22, 54, 35],
    [9, 64, 5, 59, 13, 67, 8, 63],
    [46, 27, 41, 23, 49, 31, 44, 26],
    [2, 57, 16, 71, 1, 56, 15, 70],
    [39, 21, 52, 34, 38, 19, 51, 33],
    [11, 66, 7, 62, 10, 65, 6, 60],
    [48, 30, 43, 25, 47, 29, 42, 24],
    [0, 55, 14, 68, 3, 58, 17, 72],
];

/// `ff_dither_8x8_220` (output.c), the red/blue / 4-bit dither.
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

/// One `AVPixFmtDescriptor`-driven dither row read: C indexes a row pointer as
/// `row[idx]`, which for `idx >= 8` continues into the next row of the flat
/// array.
#[inline]
fn dither_at(table: &[[u8; 8]], row: usize, idx: usize) -> i32 {
    let flat = row * 8 + idx;
    table[flat / 8][flat % 8] as i32
}

/// Packed RGB targets of the direct dither converters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DitherTarget {
    Rgb565,
    Rgb555,
    Rgb444,
    /// 8-bit pseudo-RGB (`yuv2rgb_c_8_ordered_dither`; the table encodes
    /// whether the destination is RGB8 or BGR8).
    Rgb8,
    /// 4-bit packed nibbles, two pixels per byte (`yuv2rgb_c_4_ordered_dither`).
    Rgb4,
    /// 4 bits expanded to one byte per pixel (`yuv2rgb_c_4b_ordered_dither`).
    Rgb4Byte,
    /// 1-bit ordered dither (`yuv2rgb_c_1_ordered_dither`, MONOBLACK).
    Mono,
}

/// Write one pixel pair of the ordered-dither converters at `pair`-th pair of
/// the row starting at `dst[base..]`.
#[allow(clippy::too_many_arguments)]
fn put_dither_pair(
    t: &Yuv2RgbTables,
    target: DitherTarget,
    dst: &mut [u8],
    base: usize,
    lum: &[u8],
    lum_off: usize,
    u: i32,
    v: i32,
    o: usize,
    yrow: usize,
) {
    let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
        + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
    let y1 = lum[lum_off] as i32;
    let y2 = lum[lum_off + 1] as i32;
    let get = |off: i32, yy: i32, d: usize| -> u8 { t.y_table[(off + yy + d as i32) as usize] as u8 };
    match target {
        // Handled by yuv2rgb_direct_mono.
        DitherTarget::Mono => {}
        DitherTarget::Rgb565 | DitherTarget::Rgb555 | DitherTarget::Rgb444 => {
            let (p1, p2) = match target {
                DitherTarget::Rgb565 => {
                    let dr1 = dither_at(&DITHER_2X2_8, yrow & 1, o);
                    let dg1 = dither_at(&DITHER_2X2_4, yrow & 1, o);
                    let db1 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
                    let dr2 = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
                    let dg2 = dither_at(&DITHER_2X2_4, yrow & 1, o + 1);
                    let db2 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o + 1);
                    (
                        (t.y_table[(r_off + y1 + dr1) as usize] as u16)
                            .wrapping_add(t.y_table[(g_off + y1 + dg1) as usize] as u16)
                            .wrapping_add(t.y_table[(b_off + y1 + db1) as usize] as u16),
                        (t.y_table[(r_off + y2 + dr2) as usize] as u16)
                            .wrapping_add(t.y_table[(g_off + y2 + dg2) as usize] as u16)
                            .wrapping_add(t.y_table[(b_off + y2 + db2) as usize] as u16),
                    )
                }
                DitherTarget::Rgb555 => {
                    let dr1 = dither_at(&DITHER_2X2_8, yrow & 1, o);
                    let dg1 = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
                    let db1 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
                    let dr2 = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
                    let dg2 = dither_at(&DITHER_2X2_8, yrow & 1, o);
                    let db2 = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o + 1);
                    (
                        (t.y_table[(r_off + y1 + dr1) as usize] as u16)
                            .wrapping_add(t.y_table[(g_off + y1 + dg1) as usize] as u16)
                            .wrapping_add(t.y_table[(b_off + y1 + db1) as usize] as u16),
                        (t.y_table[(r_off + y2 + dr2) as usize] as u16)
                            .wrapping_add(t.y_table[(g_off + y2 + dg2) as usize] as u16)
                            .wrapping_add(t.y_table[(b_off + y2 + db2) as usize] as u16),
                    )
                }
                _ => {
                    let dr1 = dither_at(&DITHER_4X4_16, yrow & 3, o);
                    let dr2 = dither_at(&DITHER_4X4_16, yrow & 3, o + 1);
                    (
                        (t.y_table[(r_off + y1 + dr1) as usize] as u16)
                            .wrapping_add(t.y_table[(g_off + y1 + dr1) as usize] as u16)
                            .wrapping_add(t.y_table[(b_off + y1 + dr1) as usize] as u16),
                        (t.y_table[(r_off + y2 + dr2) as usize] as u16)
                            .wrapping_add(t.y_table[(g_off + y2 + dr2) as usize] as u16)
                            .wrapping_add(t.y_table[(b_off + y2 + dr2) as usize] as u16),
                    )
                }
            };
            let off = base + 2 * lum_off;
            if off + 2 <= dst.len() {
                dst[off..off + 2].copy_from_slice(&p1.to_le_bytes());
            }
            if off + 4 <= dst.len() {
                dst[off + 2..off + 4].copy_from_slice(&p2.to_le_bytes());
            }
        }
        DitherTarget::Rgb8 => {
            let d32 = |k: usize| dither_at(&DITHER_8X8_32, yrow & 7, k) as usize;
            let d64 = |k: usize| dither_at(&DITHER_8X8_73, yrow & 7, k) as usize;
            let p1 = get(r_off, y1, d32(o))
                .wrapping_add(get(g_off, y1, d32(o)))
                .wrapping_add(get(b_off, y1, d64(o)));
            let p2 = get(r_off, y2, d32(o + 1))
                .wrapping_add(get(g_off, y2, d32(o + 1)))
                .wrapping_add(get(b_off, y2, d64(o + 1)));
            let off = base + lum_off;
            if off < dst.len() {
                dst[off] = p1;
            }
            if off + 1 < dst.len() {
                dst[off + 1] = p2;
            }
        }
        DitherTarget::Rgb4 => {
            let d64 = |k: usize| dither_at(&DITHER_8X8_73, yrow & 7, k) as usize;
            let d128 = |k: usize| dither_at(&DITHER_8X8_220, yrow & 7, k) as usize;
            let p1 = get(r_off, y1, d128(o))
                .wrapping_add(get(g_off, y1, d64(o)))
                .wrapping_add(get(b_off, y1, d128(o)));
            let p2 = get(r_off, y2, d128(o + 1))
                .wrapping_add(get(g_off, y2, d64(o + 1)))
                .wrapping_add(get(b_off, y2, d128(o + 1)));
            let off = base + lum_off / 2;
            if off < dst.len() {
                dst[off] = p1 | (p2 << 4);
            }
        }
        DitherTarget::Rgb4Byte => {
            let d64 = |k: usize| dither_at(&DITHER_8X8_73, yrow & 7, k) as usize;
            let d128 = |k: usize| dither_at(&DITHER_8X8_220, yrow & 7, k) as usize;
            let p1 = get(r_off, y1, d128(o))
                .wrapping_add(get(g_off, y1, d64(o)))
                .wrapping_add(get(b_off, y1, d128(o)));
            let p2 = get(r_off, y2, d128(o + 1))
                .wrapping_add(get(g_off, y2, d64(o + 1)))
                .wrapping_add(get(b_off, y2, d128(o + 1)));
            let off = base + lum_off;
            if off < dst.len() {
                dst[off] = p1;
            }
            if off + 1 < dst.len() {
                dst[off + 1] = p2;
            }
        }
    }
}

/// One source plane with an arbitrary stride.
#[derive(Clone, Copy)]
pub struct PlaneRow<'a> {
    pub data: &'a [u8],
    pub stride: i64,
}

/// Direct YUV -> 15/16/12-bit packed RGB converters
/// (`YUV420FUNC_DITHER` / `YUV422FUNC_DITHER` bodies): the ordered-dither
/// kernels with their 8-pixel unrolled groups and partial-width tails.
#[allow(clippy::too_many_arguments)]
pub fn yuv2rgb_direct_dither(
    t: &Yuv2RgbTables,
    src: [PlaneRow<'_>; 3],
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: i32,
    dst_h: i32,
    yuv420: bool,
    target: DitherTarget,
) {
    if target == DitherTarget::Mono {
        yuv2rgb_direct_mono(t, src, dst, dst_stride, dst_w, dst_h);
        return;
    }
    let w = dst_w as usize;
    let h = dst_h as usize;
    let s0 = src[0].stride as usize;
    let s1 = src[1].stride as usize;
    let s2 = src[2].stride as usize;
    let mut y = 0usize;
    while y < h {
        // Upstream assumes an even height here (the wrapper requires it);
        // clamp so odd heights cannot read past the frame.
        let y2row = (y + 1).min(h - 1);
        let row_y1 = src[0].data;
        let row_y2 = src[0].data;
        let cy = if yuv420 { y / 2 } else { y };
        let row_u1 = src[1].data;
        let row_v1 = src[2].data;
        let (row_u2, row_v2) = if yuv420 {
            (row_u1, row_v1)
        } else {
            (row_u1, row_v1)
        };
        let y1base = y * s0;
        let y2base = y2row * s0;
        let c1base = cy * s1;
        let c2base = if yuv420 { c1base } else { (cy + 1) * s1 };
        let cv2base = if yuv420 { cy * s2 } else { (cy + 1) * s2 };

        let out1 = y * dst_stride;
        let out2 = y2row * dst_stride;
        let mut py1 = 0usize;
        let mut py2 = 0usize;
        let mut ci1 = 0usize;
        let mut ci2 = 0usize;

        let groups = w >> 3;
        for _ in 0..groups {
            for i in 0..4 {
                let o = 2 * i;
                put_dither_pair(
                    t, target, dst, out1, &row_y1[y1base..], py1 + 2 * i,
                    row_u1[c1base + ci1 + i] as i32, row_v1[c1base + ci1 + i] as i32,
                    o, y,
                );
                put_dither_pair(
                    t, target, dst, out2, &row_y2[y2base..], py2 + 2 * i,
                    row_u2[c2base + ci2 + i] as i32, row_v2[cv2base + ci2 + i] as i32,
                    o + 8, y,
                );
            }
            py1 += 8;
            py2 += 8;
            ci1 += 4;
            ci2 += 4;
        }
        // The three partial tails of ENDYUV2RGBLINE: 4, 2 and 1 pixels.
        if w & 4 != 0 {
            put_dither_pair(
                t, target, dst, out1, &row_y1[y1base..], py1,
                row_u1[c1base + ci1] as i32, row_v1[c1base + ci1] as i32, 0, y,
            );
            put_dither_pair(
                t, target, dst, out2, &row_y2[y2base..], py2,
                row_u2[c2base + ci2] as i32, row_v2[cv2base + ci2] as i32, 8, y,
            );
            py1 += 4;
            py2 += 4;
            ci1 += 2;
            ci2 += 2;
        }
        if w & 2 != 0 {
            put_dither_pair(
                t, target, dst, out1, &row_y1[y1base..], py1,
                row_u1[c1base + ci1] as i32, row_v1[c1base + ci1] as i32, 0, y,
            );
            put_dither_pair(
                t, target, dst, out2, &row_y2[y2base..], py2,
                row_u2[c2base + ci2] as i32, row_v2[cv2base + ci2] as i32, 8, y,
            );
            py1 += 2;
            py2 += 2;
            ci1 += 1;
            ci2 += 1;
        }
        if w & 1 != 0 {
            let o = (dst_w & 6) as usize;
            put_dither_single(
                t, target, dst, out1, &row_y1[y1base..], py1,
                row_u1[c1base + ci1] as i32, row_v1[c1base + ci1] as i32, o, y,
            );
            put_dither_single(
                t, target, dst, out2, &row_y2[y2base..], py2,
                row_u2[c2base + ci2] as i32, row_v2[cv2base + ci2] as i32, o + 8, y,
            );
        }
        y += 2;
    }
}

/// `yuv2rgb_c_1_ordered_dither` (`YUV2RGBFUNC` with dst_type `uint8_t`): one
/// output byte per 8 pixels, two luma rows per iteration, neutral chroma
/// offset. MONOBLACK's direct converter selected by `ff_yuv2rgb_get_func_ptr`.
#[allow(clippy::too_many_arguments)]
fn yuv2rgb_direct_mono(
    t: &Yuv2RgbTables,
    src: [PlaneRow<'_>; 3],
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: i32,
    dst_h: i32,
) {
    let w = dst_w as usize;
    let h = dst_h as usize;
    let s0 = src[0].stride as usize;
    let g_off = t.table_gu[(128 + YUVRGB_TABLE_HEADROOM) as usize]
        + t.table_gv[(128 + YUVRGB_TABLE_HEADROOM) as usize];
    let bit_at = |yy: u8, d: u8| -> u8 {
        t.y_table[(g_off + yy as i32 + d as i32) as usize] as u8 & 1
    };
    let mut y = 0usize;
    while y < h {
        let y2 = (y + 1).min(h - 1);
        let d1 = &DITHER_8X8_220[y & 7];
        let d2 = &DITHER_8X8_220[y2 & 7];
        let py1 = y * s0;
        let py2 = y2 * s0;
        let groups = w >> 3;
        let out1_base = y * dst_stride;
        let out2_base = y2 * dst_stride;
        for g in 0..groups {
            let mut out1 = 0u8;
            let mut out2 = 0u8;
            for k in 0..8 {
                let yy = src[0].data[py1 + 8 * g + k];
                out1 = (out1 << 1) | bit_at(yy, d1[k]);
                let yy2 = src[0].data[py2 + 8 * g + k];
                out2 = (out2 << 1) | bit_at(yy2, d2[k]);
            }
            if out1_base + g < dst.len() {
                dst[out1_base + g] = out1;
            }
            if out2_base + g < dst.len() {
                dst[out2_base + g] = out2;
            }
        }
        if w & 7 != 0 {
            // The tail of yuv2rgb_c_1_ordered_dither: PUTRGB1_OR00 pairs
            // interleaved between the two rows. Reads beyond the visible row
            // are clamped (upstream reads padded lines).
            let mut pixels_left = w & 7;
            let mut out1 = 0u8;
            let mut out2 = 0u8;
            for (row, i, o) in [
                (0usize, 0usize, 0usize),
                (1, 0, 8),
                (1, 1, 10),
                (0, 1, 2),
                (0, 2, 4),
                (1, 2, 12),
                (1, 3, 14),
                (0, 3, 6),
            ] {
                if pixels_left > 0 {
                    let base = if row == 0 { py1 } else { py2 };
                    let drow = if row == 0 { d1 } else { d2 };
                    let idx0 = (base + 2 * i).min(base + w.saturating_sub(1));
                    let idx1 = (base + 2 * i + 1).min(base + w.saturating_sub(1));
                    let yy0 = src[0].data[idx0];
                    let yy1 = src[0].data[idx1];
                    let out = if row == 0 { &mut out1 } else { &mut out2 };
                    *out = (*out << 1) | bit_at(yy0, drow[o]);
                    *out = (*out << 1) | bit_at(yy1, drow[o + 1]);
                    pixels_left -= 1;
                } else if row == 0 {
                    out1 <<= 2;
                } else {
                    out2 <<= 2;
                }
            }
            let col = groups;
            if out1_base + col < dst.len() {
                dst[out1_base + col] = out1;
            }
            if out2_base + col < dst.len() {
                dst[out2_base + col] = out2;
            }
        }
        y += 2;
    }
}

/// `PUTFUNC##_ODD`: one pixel of the ordered-dither converters.
#[allow(clippy::too_many_arguments)]
fn put_dither_single(
    t: &Yuv2RgbTables,
    target: DitherTarget,
    dst: &mut [u8],
    base: usize,
    lum: &[u8],
    lum_off: usize,
    u: i32,
    v: i32,
    o: usize,
    yrow: usize,
) {
    let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
        + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
    let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
    let yy = lum[lum_off] as i32;
    let get = |off: i32, d: usize| -> u8 { t.y_table[(off + yy + d as i32) as usize] as u8 };
    match target {
        // Handled by yuv2rgb_direct_mono.
        DitherTarget::Mono => {}
        DitherTarget::Rgb565 | DitherTarget::Rgb555 | DitherTarget::Rgb444 => {
            let p = match target {
                DitherTarget::Rgb565 => {
                    let dr = dither_at(&DITHER_2X2_8, yrow & 1, o);
                    let dg = dither_at(&DITHER_2X2_4, yrow & 1, o);
                    let db = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
                    (t.y_table[(r_off + yy + dr) as usize] as u16)
                        .wrapping_add(t.y_table[(g_off + yy + dg) as usize] as u16)
                        .wrapping_add(t.y_table[(b_off + yy + db) as usize] as u16)
                }
                DitherTarget::Rgb555 => {
                    let dr = dither_at(&DITHER_2X2_8, yrow & 1, o);
                    let dg = dither_at(&DITHER_2X2_8, yrow & 1, o + 1);
                    let db = dither_at(&DITHER_2X2_8, (yrow & 1) ^ 1, o);
                    (t.y_table[(r_off + yy + dr) as usize] as u16)
                        .wrapping_add(t.y_table[(g_off + yy + dg) as usize] as u16)
                        .wrapping_add(t.y_table[(b_off + yy + db) as usize] as u16)
                }
                _ => {
                    let dd = dither_at(&DITHER_4X4_16, yrow & 3, o);
                    (t.y_table[(r_off + yy + dd) as usize] as u16)
                        .wrapping_add(t.y_table[(g_off + yy + dd) as usize] as u16)
                        .wrapping_add(t.y_table[(b_off + yy + dd) as usize] as u16)
                }
            };
            let off = base + 2 * lum_off;
            if off + 2 <= dst.len() {
                dst[off..off + 2].copy_from_slice(&p.to_le_bytes());
            }
        }
        DitherTarget::Rgb8 => {
            let d32 = |k: usize| dither_at(&DITHER_8X8_32, yrow & 7, k) as usize;
            let d64 = |k: usize| dither_at(&DITHER_8X8_73, yrow & 7, k) as usize;
            let p = get(r_off, d32(o))
                .wrapping_add(get(g_off, d32(o)))
                .wrapping_add(get(b_off, d64(o)));
            let off = base + lum_off;
            if off < dst.len() {
                dst[off] = p;
            }
        }
        DitherTarget::Rgb4 => {
            let d64 = |k: usize| dither_at(&DITHER_8X8_73, yrow & 7, k) as usize;
            let d128 = |k: usize| dither_at(&DITHER_8X8_220, yrow & 7, k) as usize;
            let p = get(r_off, d128(o))
                .wrapping_add(get(g_off, d64(o)))
                .wrapping_add(get(b_off, d128(o)));
            let off = base + lum_off / 2;
            if off < dst.len() {
                dst[off] = p << 4;
            }
        }
        DitherTarget::Rgb4Byte => {
            let d64 = |k: usize| dither_at(&DITHER_8X8_73, yrow & 7, k) as usize;
            let d128 = |k: usize| dither_at(&DITHER_8X8_220, yrow & 7, k) as usize;
            let p = get(r_off, d128(o))
                .wrapping_add(get(g_off, d64(o)))
                .wrapping_add(get(b_off, d128(o)));
            let off = base + lum_off;
            if off < dst.len() {
                dst[off] = p;
            }
        }
    }
}

impl PlaneRow<'_> {
    #[inline]
    pub fn byte(&self, i: i64) -> u8 {
        self.data[i as usize]
    }
}

#[inline]
fn table_get(t: &Yuv2RgbTables, off: i32, y: i32) -> u32 {
    t.y_table[(off + y) as usize]
}

/// Direct YUV -> packed RGB converter (`YUV420FUNC`/`YUV422FUNC` bodies) for
/// 24/32-bit packed destinations.
///
/// `yuv420` selects the 2x2 chroma sharing of the 420 macros; otherwise the
/// 422 macros (chroma shared by two horizontal pixels on each line).
#[allow(clippy::too_many_arguments)]
pub fn yuv2rgb_direct(
    t: &Yuv2RgbTables,
    src: [PlaneRow<'_>; 3],
    alpha: Option<PlaneRow<'_>>,
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: i32,
    dst_h: i32,
    yuv420: bool,
    target: i32,
) {
    let bpp = fmt::bits_per_pixel(target) / 8;
    let pairs = (dst_w + 1) >> 1;
    for y in 0..dst_h {
        let py = y as i64;
        let cy = if yuv420 { (y >> 1) as i64 } else { y as i64 };
        let row = &mut dst[y as usize * dst_stride..];
        for i in 0..pairs {
            let x1 = 2 * i;
            let x2 = 2 * i + 1;
            let y1 = src[0].byte(py * src[0].stride + x1 as i64) as i32;
            let y2 = if x2 < dst_w {
                src[0].byte(py * src[0].stride + x2 as i64) as i32
            } else {
                0
            };
            let u = src[1].byte(cy * src[1].stride + i as i64) as i32;
            let v = src[2].byte(cy * src[2].stride + i as i64) as i32;
            let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
            let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
                + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
            let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
            if bpp == 3 {
                let base = i as usize * 6;
                let (r1, g1, b1) = (
                    table_get(t, r_off, y1) as u8,
                    table_get(t, g_off, y1) as u8,
                    table_get(t, b_off, y1) as u8,
                );
                if target == AV_PIX_FMT_RGB24 {
                    row[base] = r1;
                    row[base + 1] = g1;
                    row[base + 2] = b1;
                } else {
                    row[base] = b1;
                    row[base + 1] = g1;
                    row[base + 2] = r1;
                }
                if x2 < dst_w {
                    let (r2, g2, b2) = (
                        table_get(t, r_off, y2) as u8,
                        table_get(t, g_off, y2) as u8,
                        table_get(t, b_off, y2) as u8,
                    );
                    if target == AV_PIX_FMT_RGB24 {
                        row[base + 3] = r2;
                        row[base + 4] = g2;
                        row[base + 5] = b2;
                    } else {
                        row[base + 3] = b2;
                        row[base + 4] = g2;
                        row[base + 5] = r2;
                    }
                }
            } else if bpp == 6 {
                // `PUTRGB48` / `PUTBGR48` (`yuv2rgb_c_48` / `yuv2rgb_c_bgr48`
                // and the 422 variants): each 8-bit component is duplicated
                // into both bytes of the 16-bit sample, so the byte order of
                // the destination does not matter.
                let rgb = target == AV_PIX_FMT_RGB48LE || target == AV_PIX_FMT_RGB48BE;
                let base = i as usize * 12;
                let mut put = |at: usize, yy: i32| {
                    let (r, g, b) = (
                        table_get(t, r_off, yy) as u8,
                        table_get(t, g_off, yy) as u8,
                        table_get(t, b_off, yy) as u8,
                    );
                    let comps = if rgb { [r, g, b] } else { [b, g, r] };
                    for (k, val) in comps.iter().enumerate() {
                        row[at + 2 * k] = *val;
                        row[at + 2 * k + 1] = *val;
                    }
                };
                put(base, y1);
                if x2 < dst_w {
                    put(base + 6, y2);
                }
            } else {
                let base = i as usize * 8;
                let alpha_shift = if matches!(
                    target,
                    AV_PIX_FMT_ARGB
                        | AV_PIX_FMT_ABGR
                        | fmt::AV_PIX_FMT_0RGB
                        | fmt::AV_PIX_FMT_0BGR
                ) {
                    0
                } else {
                    24
                };
                let mut p1 =
                    table_get(t, r_off, y1) + table_get(t, g_off, y1) + table_get(t, b_off, y1);
                if let Some(a) = &alpha {
                    // `PUTRGBA`: alpha sits at bit 24 for RGB32/BGR32 and bit 0
                    // for the `_1` variants (ARGB/ABGR on little endian).
                    p1 += (a.byte(py * a.stride + x1 as i64) as u32) << alpha_shift;
                }
                row[base..base + 4].copy_from_slice(&p1.to_le_bytes());
                if x2 < dst_w {
                    let mut p2 = table_get(t, r_off, y2)
                        + table_get(t, g_off, y2)
                        + table_get(t, b_off, y2);
                    if let Some(a) = &alpha {
                        p2 += (a.byte(py * a.stride + x2 as i64) as u32) << alpha_shift;
                    }
                    row[base + 4..base + 8].copy_from_slice(&p2.to_le_bytes());
                }
            }
        }
    }
}

/// `AV_PIX_FMT_RGB32` etc. are endian aliases; the test set only uses the
/// 24/32-bit packed formats, so only their LE identities matter here.
pub use crate::fmt::{AV_PIX_FMT_BGR32, AV_PIX_FMT_BGR32_1, AV_PIX_FMT_RGB32, AV_PIX_FMT_RGB32_1};

/// Direct YUV -> planar GBRP converter (`yuv420p_gbrp_c` / `yuv422p_gbrp_c`,
/// i.e. `YUV420FUNC`/`YUV422FUNC` with the `PUTGBRP` macro). Plane order is
/// G, B, R; the 16-bit/alpha variants are not part of this converter family.
#[allow(clippy::too_many_arguments)]
pub fn yuv2rgb_direct_gbrp(
    t: &Yuv2RgbTables,
    src: [PlaneRow<'_>; 3],
    dst: [&mut [u8]; 3],
    dst_stride: [usize; 3],
    dst_w: i32,
    dst_h: i32,
    yuv420: bool,
) {
    let pairs = (dst_w + 1) >> 1;
    for y in 0..dst_h {
        let py = y as i64;
        let cy = if yuv420 { (y >> 1) as i64 } else { y as i64 };
        for i in 0..pairs {
            let x1 = 2 * i;
            let x2 = 2 * i + 1;
            let y1 = src[0].byte(py * src[0].stride + x1 as i64) as i32;
            let y2 = if x2 < dst_w {
                src[0].byte(py * src[0].stride + x2 as i64) as i32
            } else {
                0
            };
            let u = src[1].byte(cy * src[1].stride + i as i64) as i32;
            let v = src[2].byte(cy * src[2].stride + i as i64) as i32;
            let r_off = t.table_rv[(v + YUVRGB_TABLE_HEADROOM) as usize];
            let g_off = t.table_gu[(u + YUVRGB_TABLE_HEADROOM) as usize]
                + t.table_gv[(v + YUVRGB_TABLE_HEADROOM) as usize];
            let b_off = t.table_bu[(u + YUVRGB_TABLE_HEADROOM) as usize];
            let n = if x2 < dst_w { 2usize } else { 1 };
            for k in 0..n {
                let yy = if k == 0 { y1 } else { y2 };
                let x = 2 * i as usize + k;
                dst[0][y as usize * dst_stride[0] + x] = table_get(t, g_off, yy) as u8;
                dst[1][y as usize * dst_stride[1] + x] = table_get(t, b_off, yy) as u8;
                dst[2][y as usize * dst_stride[2] + x] = table_get(t, r_off, yy) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bt601_limited_coefficients() {
        let t = yuv2rgb_c_init_tables(
            AV_PIX_FMT_RGB24,
            AV_PIX_FMT_YUV420P,
            crate::fmt::get_coefficients(crate::fmt::SWS_CS_DEFAULT),
            false,
            0,
            1 << 16,
            1 << 16,
        );
        assert_eq!(t.yuv2rgb_y_coeff, 9539);
        assert_eq!(t.yuv2rgb_y_offset, 8192);
        assert_eq!(t.yuv2rgb_v2r_coeff, 13075);
        assert_eq!(t.yuv2rgb_v2g_coeff, -6660);
        assert_eq!(t.yuv2rgb_u2g_coeff, -3209);
        assert_eq!(t.yuv2rgb_u2b_coeff, 16525);
        assert_eq!(t.y_table.len(), 2048);
        // table_rV[512 + 0] points before the luma table headroom
        assert_eq!(t.table_rv[512], 838 - (89830 >> 9));
        // Y=74, U=221, V=166 (the first testsrc2 pixel) -> R=126
        let r_off = t.table_rv[(166 + YUVRGB_TABLE_HEADROOM) as usize];
        assert_eq!(t.y_table[(r_off + 74) as usize], 126);
    }

    #[test]
    fn rgba_table_layout() {
        // RGBA on LE is BGR32: R at byte 0, G at 8, B at 16, A at 24.
        let t = yuv2rgb_c_init_tables(
            AV_PIX_FMT_RGBA,
            AV_PIX_FMT_YUV420P,
            crate::fmt::get_coefficients(crate::fmt::SWS_CS_DEFAULT),
            false,
            0,
            1 << 16,
            1 << 16,
        );
        let g_off = t.table_gu[(128 + YUVRGB_TABLE_HEADROOM) as usize]
            + t.table_gv[(128 + YUVRGB_TABLE_HEADROOM) as usize];
        let r_off = t.table_rv[(128 + YUVRGB_TABLE_HEADROOM) as usize];
        let b_off = t.table_bu[(128 + YUVRGB_TABLE_HEADROOM) as usize];
        let y = 128;
        let rv = t.y_table[(r_off + y) as usize];
        let gv = t.y_table[(g_off + y) as usize];
        let bv = t.y_table[(b_off + y) as usize];
        // RGBA bytes: R at 0, G at 8, B at 16, A at 24
        assert_eq!(rv & 0xFF, gv >> 8);
        assert_eq!(rv & 0xFF, bv >> 16);
        assert_eq!(rv >> 24, 255);
        assert_eq!(gv & 0xFF, 0);
        assert_eq!(bv & 0xFF00, 0);
    }
}

