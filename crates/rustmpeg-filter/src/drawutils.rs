//! `libavfilter/drawutils.c` — misc drawing utilities (FFmpeg `release/9.1`).
//!
//! Literal port of the whole file:
//!
//! * [`ff_fill_rgba_map`] / [`ff_fill_ayuv_map`] — component-index maps for
//!   packed/planar RGB and YUV formats (`fill_map`);
//! * [`ff_draw_init2`] / [`ff_draw_init`] / [`ff_draw_init_from_link`] —
//!   the `FFDrawContext` constructor with the upstream validation ladder
//!   (big-endian, unsupported flags, colours-space luma coefficients,
//!   range defaults, per-component depth/shift/step checks);
//! * [`ff_draw_color`] — RGBA8 -> pixel-format colour conversion through
//!   the `rgb2yuv` matrix (`ff_fill_rgb2yuv_table` from
//!   [`crate::colorspace`]);
//! * [`ff_copy_rectangle2`], [`ff_fill_rectangle`], [`ff_blend_rectangle`],
//!   [`ff_blend_mask`] — the rectangle copy/fill/blend engines, including
//!   the 8/16-bit blend lines and the alpha-mask (1/2/4/8 bpp) path;
//! * [`ff_draw_round_to_sub`] and [`ff_draw_supported_pixel_formats`].
//!
//! # Fidelity notes
//!
//! * All integer arithmetic is the C type width with `-fwrapv` semantics:
//!   `wrapping_*` wherever C wraps (the blend engines rely on unsigned
//!   32-bit modular arithmetic — see the `0x1010101`/`0x10001` tricks in
//!   `blend_line`/`blend_pixel`).  Shifts use `wrapping_shr`/`wrapping_shl`
//!   to match x86 masking for out-of-range counts (C UB, x86 defined).
//! * `av_assert0` (always-on) maps to `panic!`, the crate-wide convention
//!   (`avfilter.rs`).  `fill_map` therefore panics for formats whose
//!   component map violates the upstream invariants — exactly the formats
//!   where the C `av_assert0` aborts (captured as `*_abort` oracle cases).
//! * `ff_matrix_mul_3x3_vec` / `ff_fill_rgb2yuv_table` are reused from
//!   [`crate::colorspace`] (same `f64` expression order, NaN-exact
//!   helpers).  `ff_draw_color`'s own arithmetic is plain `f64`: its
//!   inputs (`u8 / 255.0`, finite matrix entries) can never be NaN, so
//!   IEEE left-to-right evaluation is bit-identical to the C.
//! * `FFDrawColor::comp` models the C `union { u32[4]; u16[8]; u8[16]; }`
//!   as 16 raw bytes per plane.  The `u16`/`u32` views are **native
//!   endian** (the C union is native); `blend_line16`/`blend_pixel16`
//!   read/write with `av_rl16`/`av_wl16` (explicitly little-endian, as in
//!   the C).  On the x86-64 oracle host the two coincide.  The
//!   `HAVE_BIGENDIAN` byte-swap branch of `ff_fill_rectangle` is kept
//!   (`cfg!(target_endian = "big")`), dead on LE.
//! * The C `uint8_t *dst[]` / `int dst_linesize[]` plane arrays become
//!   `&mut [&mut [u8]]` / `&[i32]`.  Negative linesizes cannot be
//!   expressed with slices (the crate forbids `unsafe`); the crate's
//!   frames are top-down, so linesizes are required non-negative
//!   (documented on each function).  Out-of-range indices panic, the
//!   safe equivalent of the C out-of-bounds access.
//! * `ff_draw_init2` returns `Result<FFDrawContext, i32>` instead of
//!   writing through an out-pointer: the C `memset(draw, 0, ...)` happens
//!   after validation, so a failed init leaves the C struct untouched —
//!   the Rust constructor simply returns `Err` without producing a value.
//! * `ff_draw_supported_pixel_formats` returns `Vec<i32>`: the C
//!   `AVFilterFormats *` / `ff_add_format` pair only fails on `ENOMEM`
//!   (the Rust `Vec` is infallible), and the refcounted list is not
//!   modelled here.
//!
//! # Descriptor compatibility patch (IMPORTANT)
//!
//! The crate's `rustmpeg-util::pixdesc_data` table is derived from
//! `libavutil/pixdesc.c @ 6f15ff6`, which deviates from `release/9.1`
//! for 30 pixel formats:
//!
//! * 24 formats have wrong `flags` — the `gbrap` family lost
//!   `AV_PIX_FMT_FLAG_ALPHA`, and several float formats lost
//!   `RGB`/`ALPHA`/`FLOAT`.  Only `flags` differs; component arrays match
//!   9.1.  This changes `fill_map`'s alpha assertion, the
//!   `nb_comp`/`nb_planes`/`blended_color` alpha handling in the blend
//!   engines, and the RGB/YUV dispatch of the map functions.
//! * 6 big-endian packed formats (`rgb565be`, `rgb555be`, `bgr565be`,
//!   `bgr555be`, `rgb444be`, `bgr444be`) have a truncated component
//!   array (the negative-offset first component is missing).  They are
//!   rejected by `ff_draw_init2` (`AV_PIX_FMT_FLAG_BE`) before any
//!   component is read, and upstream `fill_map` aborts on them via
//!   `av_assert0` anyway, so the deviation is not observable here (the
//!   port panics with a division-by-zero instead of the assert abort —
//!   both are process-aborting invariant failures).
//!
//! To keep the literal port bit-exact with 9.1, [`draw_desc_get`] serves
//! the 24 flag-only formats with their release/9.1 flags (idempotent: if
//! the util table is fixed the values already match).  The oracle
//! (`tests/oracle_filter_drawutils`) was generated against the verbatim
//! 9.1 C and covers all 270 descriptors.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::missing_panics_doc,
    clippy::doc_markdown
)]

use std::sync::OnceLock;

use rustmpeg_util::csp::{
    av_csp_luma_coeffs_from_avcsp, AVCOL_SPC_RGB, AVCOL_SPC_SMPTE170M, AVCOL_SPC_UNSPECIFIED,
};
use rustmpeg_util::error::averror;
use rustmpeg_util::imgutils::av_pix_fmt_count_planes;
use rustmpeg_util::intreadwrite::{av_rl16, av_wl16};
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_BAYER, AV_PIX_FMT_FLAG_BE, AV_PIX_FMT_FLAG_BITSTREAM,
    AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_FLAG_RGB,
    AV_PIX_FMT_FLAG_XYZ, AV_PIX_FMT_YUVJ420P, AV_PIX_FMT_YUVJ444P,
};
use rustmpeg_util::{AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_UNSPECIFIED};

use crate::colorspace::{ff_fill_rgb2yuv_table, ff_matrix_mul_3x3_vec};

/// `MAX_PLANES` (drawutils.h).
pub const MAX_PLANES: usize = 4;

/// `FF_DRAW_PROCESS_ALPHA` (drawutils.h): process the alpha component.
pub const FF_DRAW_PROCESS_ALPHA: u32 = 1;

/// `AVCOL_RANGE_UNSPECIFIED` (libavutil/frame.h).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
/// `AVCOL_RANGE_MPEG` — limited / TV range.
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG` — full range.
pub const AVCOL_RANGE_JPEG: i32 = 2;

// `AV_PIX_FMT_*` values missing from the util's exported subset (pixfmt.h).
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_YUVJ411P: i32 = 138;
const AV_PIX_FMT_YUVJ440P: i32 = 32;

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
const ENOSYS: i32 = averror(38);

/// `enum { RED = 0, GREEN, BLUE, ALPHA };` (drawutils.c).
const RED: usize = 0;
const GREEN: usize = 1;
const BLUE: usize = 2;
const ALPHA: usize = 3;

/// `av_pix_fmt_desc_get()` with the release/9.1 compatibility patch.
///
/// See the module documentation ("Descriptor compatibility patch").
fn draw_desc_get(format: i32) -> Option<&'static PixDesc> {
    /// (fmt, release/9.1 `flags`) for the 24 formats whose `flags` differ
    /// in the crate's `pixdesc_data` table.  Component arrays match 9.1.
    const FLAGS_PATCH: &[(i32, u64)] = &[
        (111, 176),  // gbrap: PLANAR | RGB | ALPHA
        (112, 177),  // gbrap16be: BE | PLANAR | RGB | ALPHA
        (113, 176),  // gbrap16le
        (160, 177),  // gbrap12be
        (161, 176),  // gbrap12le
        (162, 177),  // gbrap10be
        (163, 176),  // gbrap10le
        (174, 561),  // gbrpf32be: BE | PLANAR | RGB | FLOAT
        (176, 689),  // gbrapf32be: BE | PLANAR | RGB | ALPHA | FLOAT
        (177, 688),  // gbrapf32le: PLANAR | RGB | ALPHA | FLOAT
        (206, 673),  // rgbaf16be: BE | RGB | ALPHA | FLOAT
        (207, 672),  // rgbaf16le: RGB | ALPHA | FLOAT
        (217, 545),  // rgbf32be: BE | RGB | FLOAT
        (219, 673),  // rgbaf32be: BE | RGB | ALPHA | FLOAT
        (220, 672),  // rgbaf32le: RGB | ALPHA | FLOAT
        (225, 177),  // gbrap14be
        (226, 176),  // gbrap14le
        (233, 545),  // rgbf16be: BE | RGB | FLOAT
        (235, 161),  // rgba128be: BE | RGB | ALPHA
        (243, 561),  // gbrpf16be: BE | PLANAR | RGB | FLOAT
        (245, 689),  // gbrapf16be: BE | PLANAR | RGB | ALPHA | FLOAT
        (246, 688),  // gbrapf16le: PLANAR | RGB | ALPHA | FLOAT
        (256, 177),  // gbrap32be
        (257, 176),  // gbrap32le
    ];

    let desc = av_pix_fmt_desc_get(format)?;
    if !FLAGS_PATCH.iter().any(|&(f, _)| f == format) {
        return Some(desc);
    }
    static PATCHED: OnceLock<Vec<PixDesc>> = OnceLock::new();
    let patched = PATCHED.get_or_init(|| {
        FLAGS_PATCH
            .iter()
            .map(|&(f, flags)| {
                let mut d = *av_pix_fmt_desc_get(f).expect("drawutils flags patch format");
                d.flags = flags;
                d
            })
            .collect()
    });
    patched.iter().find(|d| d.fmt == format)
}

/// `static int fill_map(const AVPixFmtDescriptor *desc, uint8_t *map)`.
///
/// Panics (like the C `av_assert0`) when the component map violates the
/// upstream invariants.
fn fill_map(desc: &PixDesc, map: &mut [u8; 4]) -> i32 {
    if desc.flags
        & (AV_PIX_FMT_FLAG_BITSTREAM
            | AV_PIX_FMT_FLAG_HWACCEL
            | AV_PIX_FMT_FLAG_BAYER
            | AV_PIX_FMT_FLAG_XYZ
            | AV_PIX_FMT_FLAG_PALETTE)
        != 0
    {
        return EINVAL;
    }
    assert!(
        desc.nb_components == 3 + i32::from(desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0),
        "fill_map: nb_components != 3 + alpha"
    );
    if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        if desc.nb_components != av_pix_fmt_count_planes(desc.fmt).unwrap_or(i32::MIN) {
            return EINVAL;
        }
        map[RED] = desc.comp[0].plane as u8;
        map[GREEN] = desc.comp[1].plane as u8;
        map[BLUE] = desc.comp[2].plane as u8;
        map[ALPHA] = if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            desc.comp[3].plane as u8
        } else {
            3
        };
    } else {
        let mut had0 = 0i32;
        let mut depthb = 0u32;
        for i in 0..desc.nb_components.max(0) as usize {
            // all components must have same depth in bytes
            let db = ((desc.comp[i].depth + 7) / 8) as u32;
            let pos = (desc.comp[i].offset as u32) / db;
            if depthb != 0 && depthb != db {
                return ENOSYS;
            }
            if desc.comp[i].offset as u32 % db != 0 {
                return ENOSYS;
            }
            had0 |= i32::from(pos == 0);
            map[i] = pos as u8;
            depthb = db;
        }
        if desc.nb_components == 3 {
            map[ALPHA] = if had0 != 0 { 3 } else { 0 };
        }
    }

    assert!(map[RED] != map[GREEN], "fill_map: RED == GREEN");
    assert!(map[GREEN] != map[BLUE], "fill_map: GREEN == BLUE");
    assert!(map[BLUE] != map[RED], "fill_map: BLUE == RED");
    assert!(map[RED] != map[ALPHA], "fill_map: RED == ALPHA");
    assert!(map[GREEN] != map[ALPHA], "fill_map: GREEN == ALPHA");
    assert!(map[BLUE] != map[ALPHA], "fill_map: BLUE == ALPHA");

    0
}

/// `int ff_fill_rgba_map(uint8_t *rgba_map, enum AVPixelFormat pix_fmt)`.
///
/// Panics for an unknown `pix_fmt` (the C dereferences the descriptor
/// without a NULL check) and for formats whose map violates the upstream
/// invariants (C `av_assert0` abort).
pub fn ff_fill_rgba_map(rgba_map: &mut [u8; 4], pix_fmt: i32) -> i32 {
    let desc = draw_desc_get(pix_fmt).expect("ff_fill_rgba_map: invalid pixel format");
    if desc.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return EINVAL;
    }
    fill_map(desc, rgba_map)
}

/// `int ff_fill_ayuv_map(uint8_t *ayuv_map, enum AVPixelFormat pix_fmt)`.
///
/// Panics like [`ff_fill_rgba_map`].
pub fn ff_fill_ayuv_map(ayuv_map: &mut [u8; 4], pix_fmt: i32) -> i32 {
    let desc = draw_desc_get(pix_fmt).expect("ff_fill_ayuv_map: invalid pixel format");
    if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
        return EINVAL;
    }
    fill_map(desc, ayuv_map)
}

/// `FFDrawContext` (drawutils.h).  Field order and types match the C
/// struct (`desc` is the resolved descriptor pointer).
#[derive(Clone, Copy, Debug)]
pub struct FFDrawContext {
    /// `const struct AVPixFmtDescriptor *desc`.
    pub desc: &'static PixDesc,
    /// `enum AVPixelFormat format`.
    pub format: i32,
    /// `unsigned nb_planes`.
    pub nb_planes: u32,
    /// `int pixelstep[MAX_PLANES]`.
    pub pixelstep: [i32; MAX_PLANES],
    /// `uint8_t hsub[MAX_PLANES]`.
    pub hsub: [u8; MAX_PLANES],
    /// `uint8_t vsub[MAX_PLANES]`.
    pub vsub: [u8; MAX_PLANES],
    /// `uint8_t hsub_max`.
    pub hsub_max: u8,
    /// `uint8_t vsub_max`.
    pub vsub_max: u8,
    /// `enum AVColorRange range`.
    pub range: i32,
    /// `unsigned flags`.
    pub flags: u32,
    /// `enum AVColorSpace csp`.
    pub csp: i32,
    /// `enum AVAlphaMode alpha`.
    pub alpha: i32,
    /// `double rgb2yuv[3][3]`.
    pub rgb2yuv: [[f64; 3]; 3],
}

/// One plane of [`FFDrawColor::comp`]: the C
/// `union { uint32_t u32[4]; uint16_t u16[8]; uint8_t u8[16]; }`.
///
/// The 16 bytes are the raw union storage.  The `u16`/`u32` views are
/// **native endian**, matching the C union on the host (little-endian on
/// the x86-64 oracle); `blend_line16`/`blend_pixel16` use the explicit
/// `av_rl16`/`av_wl16` little-endian helpers, as in the C.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FFDrawColorComp {
    /// The 16 raw bytes of the union.
    pub bytes: [u8; 16],
}

impl FFDrawColorComp {
    /// `u8[i]`.
    #[must_use]
    pub fn u8(&self, i: usize) -> u8 {
        self.bytes[i]
    }

    /// `u8[i] = v`.
    pub fn set_u8(&mut self, i: usize, v: u8) {
        self.bytes[i] = v;
    }

    /// `u16[i]` (native endian).
    #[must_use]
    pub fn u16(&self, i: usize) -> u16 {
        u16::from_ne_bytes([self.bytes[2 * i], self.bytes[2 * i + 1]])
    }

    /// `u16[i] = v` (native endian).
    pub fn set_u16(&mut self, i: usize, v: u16) {
        let b = v.to_ne_bytes();
        self.bytes[2 * i] = b[0];
        self.bytes[2 * i + 1] = b[1];
    }

    /// `u32[i]` (native endian).
    #[must_use]
    pub fn u32(&self, i: usize) -> u32 {
        u32::from_ne_bytes([
            self.bytes[4 * i],
            self.bytes[4 * i + 1],
            self.bytes[4 * i + 2],
            self.bytes[4 * i + 3],
        ])
    }

    /// `u32[i] = v` (native endian).
    pub fn set_u32(&mut self, i: usize, v: u32) {
        let b = v.to_ne_bytes();
        self.bytes[4 * i..4 * i + 4].copy_from_slice(&b);
    }
}

/// `FFDrawColor` (drawutils.h): `rgba[4]` plus the per-plane pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FFDrawColor {
    /// `uint8_t rgba[4]`.
    pub rgba: [u8; 4],
    /// `comp[MAX_PLANES]`.
    pub comp: [FFDrawColorComp; MAX_PLANES],
}

/// `int ff_draw_init2(FFDrawContext *draw, enum AVPixelFormat format,
/// enum AVColorSpace csp, enum AVColorRange range, enum AVAlphaMode alpha,
/// unsigned flags)`.
///
/// Rust idiom: a constructor returning `Result` (the C out-parameter is
/// the return value; on error the C struct is left untouched, the Rust
/// side returns `Err` without constructing).
pub fn ff_draw_init2(
    format: i32,
    csp_arg: i32,
    range_arg: i32,
    alpha: i32,
    flags: u32,
) -> Result<FFDrawContext, i32> {
    let desc = draw_desc_get(format).ok_or(EINVAL)?;
    // C also checks `!desc->name`; the crate's descriptors always have a
    // non-empty name, so `av_pix_fmt_desc_get` returning `Some` subsumes it.
    if desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(ENOSYS);
    }
    if desc.flags & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA) != 0 {
        return Err(ENOSYS);
    }
    let mut csp = csp_arg;
    if csp == AVCOL_SPC_UNSPECIFIED {
        csp = if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            AVCOL_SPC_RGB
        } else {
            AVCOL_SPC_SMPTE170M
        };
    }
    let mut luma: Option<&'static rustmpeg_util::csp::AVLumaCoefficients> = None;
    if desc.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        luma = av_csp_luma_coeffs_from_avcsp(csp);
        if luma.is_none() {
            return Err(EINVAL);
        }
    }
    let mut range = range_arg;
    if range == AVCOL_RANGE_UNSPECIFIED {
        range = if format == AV_PIX_FMT_YUVJ420P
            || format == AV_PIX_FMT_YUVJ422P
            || format == AV_PIX_FMT_YUVJ444P
            || format == AV_PIX_FMT_YUVJ411P
            || format == AV_PIX_FMT_YUVJ440P
            || csp == AVCOL_SPC_RGB
        {
            AVCOL_RANGE_JPEG
        } else {
            AVCOL_RANGE_MPEG
        };
    }
    if range != AVCOL_RANGE_JPEG && range != AVCOL_RANGE_MPEG {
        return Err(EINVAL);
    }
    let mut nb_planes = 0u32;
    let mut pixelstep = [0i32; MAX_PLANES];
    let mut depthb = 0i32;
    for i in 0..desc.nb_components.max(0) as usize {
        let c = &desc.comp[i];
        // for now, only 8-16 bits formats
        if c.depth < 8 || c.depth > 16 {
            return Err(ENOSYS);
        }
        if c.plane >= MAX_PLANES as i32 {
            return Err(ENOSYS);
        }
        // data must either be in the high or low bits, never middle
        if c.shift != 0 && ((c.shift + c.depth) & 0x7) != 0 {
            return Err(ENOSYS);
        }
        // mixed >8 and <=8 depth
        let db = (c.depth + 7) / 8;
        if depthb != 0 && depthb != db {
            return Err(ENOSYS);
        }
        depthb = db;
        if db * (c.offset + 1) > 16 {
            return Err(ENOSYS);
        }
        if c.offset % db != 0 {
            return Err(ENOSYS);
        }
        // strange interleaving
        if pixelstep[c.plane as usize] != 0 && pixelstep[c.plane as usize] != c.step {
            return Err(ENOSYS);
        }
        pixelstep[c.plane as usize] = c.step;
        if pixelstep[c.plane as usize] >= 8 {
            return Err(ENOSYS);
        }
        nb_planes = nb_planes.max(c.plane as u32 + 1);
    }
    let mut rgb2yuv = [[0.0f64; 3]; 3];
    if let Some(luma) = luma {
        ff_fill_rgb2yuv_table(luma, &mut rgb2yuv);
    }
    let mut hsub = [0u8; MAX_PLANES];
    let mut vsub = [0u8; MAX_PLANES];
    hsub[1] = desc.log2_chroma_w as u8;
    hsub[2] = desc.log2_chroma_w as u8;
    vsub[1] = desc.log2_chroma_h as u8;
    vsub[2] = desc.log2_chroma_h as u8;
    Ok(FFDrawContext {
        desc,
        format,
        nb_planes,
        pixelstep,
        hsub,
        vsub,
        hsub_max: desc.log2_chroma_w as u8,
        vsub_max: desc.log2_chroma_h as u8,
        range,
        flags,
        csp,
        alpha,
        rgb2yuv,
    })
}

/// `int ff_draw_init_from_link(FFDrawContext *draw, const AVFilterLink *link, unsigned flags)`.
///
/// The C reads `link->format`, `link->colorspace`, `link->color_range`
/// and `link->alpha_mode`.  The crate's link types do not carry the
/// colour fields yet, so the Rust port takes the four values explicitly
/// (the function body is just `ff_draw_init2` with them).
pub fn ff_draw_init_from_link(
    format: i32,
    colorspace: i32,
    color_range: i32,
    alpha_mode: i32,
    flags: u32,
) -> Result<FFDrawContext, i32> {
    ff_draw_init2(format, colorspace, color_range, alpha_mode, flags)
}

/// `int ff_draw_init(FFDrawContext *draw, enum AVPixelFormat format, unsigned flags)`.
pub fn ff_draw_init(format: i32, flags: u32) -> Result<FFDrawContext, i32> {
    ff_draw_init2(
        format,
        AVCOL_SPC_UNSPECIFIED,
        AVCOL_RANGE_UNSPECIFIED,
        AVALPHA_MODE_UNSPECIFIED,
        flags,
    )
}

/// `void ff_draw_color(FFDrawContext *draw, FFDrawColor *color, const uint8_t rgba[4])`.
///
/// The C `if (rgba != color->rgba) memcpy(...)` pointer comparison is
/// dropped: copying `rgba` into `color->rgba` is idempotent.
pub fn ff_draw_color(draw: &FFDrawContext, color: &mut FFDrawColor, rgba: &[u8; 4]) {
    let desc = draw.desc;

    color.rgba = *rgba;
    color.comp = [FFDrawColorComp::default(); MAX_PLANES];

    let mut rgbad = [0f64; 4];
    for i in 0..4 {
        rgbad[i] = f64::from(color.rgba[i]) / 255.0;
    }

    if draw.alpha == AVALPHA_MODE_PREMULTIPLIED {
        for i in 0..3 {
            rgbad[i] *= rgbad[3];
        }
    }

    let mut yuvad = [0f64; 4];
    if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
        yuvad[..3].copy_from_slice(&rgbad[..3]);
    } else {
        let rgbad3: [f64; 3] = rgbad[..3].try_into().expect("3");
        let mut yuv3 = [0f64; 3];
        ff_matrix_mul_3x3_vec(&mut yuv3, &rgbad3, &draw.rgb2yuv);
        yuvad[..3].copy_from_slice(&yuv3);
    }
    yuvad[3] = rgbad[3];

    for i in 0..3 {
        let chroma = desc.flags & AV_PIX_FMT_FLAG_RGB == 0 && i > 0;
        if draw.range == AVCOL_RANGE_MPEG {
            yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
            yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
        } else if chroma {
            yuvad[i] += 0.5;
        }
    }

    // Ensure we place the alpha appropriately for gray formats
    if desc.nb_components <= 2 {
        yuvad[1] = yuvad[3];
    }

    for i in 0..desc.nb_components.max(0) as usize {
        let c = &desc.comp[i];
        // C: `unsigned val = yuvad[i] * ((1 << (depth + shift)) - 1) + 0.5;`
        // (double -> unsigned truncation; saturating `as u32` matches for
        // the in-range values every valid format produces).
        let scale = 1i32
            .wrapping_shl((c.depth + c.shift) as u32)
            .wrapping_sub(1);
        let val = (yuvad[i] * f64::from(scale) + 0.5) as u32;
        if c.depth > 8 {
            color.comp[c.plane as usize].set_u16((c.offset / 2) as usize, val as u16);
        } else {
            color.comp[c.plane as usize].set_u8(c.offset as usize, val as u8);
        }
    }
}

/// `static uint8_t *pointer_at(FFDrawContext *draw, uint8_t *data[],
/// int linesize[], int plane, int x, int y)` — the byte offset of
/// `(x, y)` within plane `plane`'s slice.
///
/// The C `int` arithmetic is reproduced with wrapping ops; a negative
/// result panics (C would form an out-of-bounds pointer).
fn pointer_at(draw: &FFDrawContext, linesize: &[i32], plane: usize, x: i32, y: i32) -> usize {
    let off = (y.wrapping_shr(u32::from(draw.vsub[plane])))
        .wrapping_mul(linesize[plane])
        .wrapping_add(
            x.wrapping_shr(u32::from(draw.hsub[plane]))
                .wrapping_mul(draw.pixelstep[plane]),
        );
    usize::try_from(off).expect("pointer_at: negative plane offset")
}

/// `AV_CEIL_RSHIFT(a, b)` for runtime `b`: `-(-(a) >> b)` (arithmetic
/// shift, gcc).  Equivalent to the constant-`b` variant used elsewhere in
/// the crate.
fn ceil_rshift(a: i32, b: u8) -> i32 {
    let na = a.wrapping_neg();
    na.wrapping_shr(u32::from(b)).wrapping_neg()
}

/// `void ff_copy_rectangle2(FFDrawContext *draw, uint8_t *dst[],
/// int dst_linesize[], uint8_t *src[], int src_linesize[], int dst_x,
/// int dst_y, int src_x, int src_y, int w, int h)`.
///
/// Linesizes must be non-negative (top-down frames); `w`/`h` non-negative;
/// the plane slices must be large enough (out-of-range indices panic, the
/// safe equivalent of the C out-of-bounds access).
pub fn ff_copy_rectangle2(
    draw: &FFDrawContext,
    dst: &mut [&mut [u8]],
    dst_linesize: &[i32],
    src: &[&[u8]],
    src_linesize: &[i32],
    dst_x: i32,
    dst_y: i32,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    for plane in 0..draw.nb_planes as usize {
        let src_off = pointer_at(draw, src_linesize, plane, src_x, src_y);
        let dst_off = pointer_at(draw, dst_linesize, plane, dst_x, dst_y);
        let wp = ceil_rshift(w, draw.hsub[plane]).wrapping_mul(draw.pixelstep[plane]);
        let hp = ceil_rshift(h, draw.vsub[plane]);
        let sls = src_linesize[plane] as usize;
        let dls = dst_linesize[plane] as usize;
        let wp = usize::try_from(wp).expect("ff_copy_rectangle2: negative wp");
        let hp = usize::try_from(hp).expect("ff_copy_rectangle2: negative hp");
        let s = src[plane];
        let d = &mut dst[plane][..];
        for y in 0..hp {
            let so = src_off + y * sls;
            let do_ = dst_off + y * dls;
            d[do_..do_ + wp].copy_from_slice(&s[so..so + wp]);
        }
    }
}

/// `void ff_fill_rectangle(FFDrawContext *draw, FFDrawColor *color,
/// uint8_t *dst[], int dst_linesize[], int dst_x, int dst_y, int w,
/// int h)`.
///
/// Linesizes non-negative, `w`/`h` non-negative, plane slices large
/// enough (panics otherwise, as above).
pub fn ff_fill_rectangle(
    draw: &FFDrawContext,
    color: &FFDrawColor,
    dst: &mut [&mut [u8]],
    dst_linesize: &[i32],
    dst_x: i32,
    dst_y: i32,
    w: i32,
    h: i32,
) {
    let mut color_tmp = *color;

    for plane in 0..draw.nb_planes as usize {
        let p0 = pointer_at(draw, dst_linesize, plane, dst_x, dst_y);
        let mut wp = ceil_rshift(w, draw.hsub[plane]);
        let hp = ceil_rshift(h, draw.vsub[plane]);
        if hp == 0 {
            return;
        }
        let ps = draw.pixelstep[plane];
        let d = &mut dst[plane][..];
        let dls = dst_linesize[plane] as usize;

        if cfg!(target_endian = "big") && draw.desc.comp[0].depth > 8 {
            let mut x = 0usize;
            while 2 * x < ps as usize {
                let v = color_tmp.comp[plane].u16(x);
                color_tmp.comp[plane].set_u16(x, v.swap_bytes());
                x += 1;
            }
        }

        // copy first line from color
        let ps = usize::try_from(ps).expect("ff_fill_rectangle: negative pixelstep");
        let mut p = p0;
        for _ in 0..wp {
            d[p..p + ps].copy_from_slice(&color_tmp.comp[plane].bytes[..ps]);
            p += ps;
        }
        wp = wp.wrapping_mul(draw.pixelstep[plane]);
        let wp = usize::try_from(wp).expect("ff_fill_rectangle: negative wp");
        // copy next lines from first line (copy_within == memmove; the
        // rows never overlap for a valid linesize >= wp)
        let mut p = p0 + dls;
        for _ in 1..hp {
            d.copy_within(p0..p0 + wp, p);
            p += dls;
        }
    }
}

/// `static void clip_interval(int wmax, int *x, int *w, int *dx)`.
///
/// `dx` is the C `int *dx` (NULL when absent).
fn clip_interval(wmax: i32, x: &mut i32, w: &mut i32, mut dx: Option<&mut i32>) {
    if let Some(d) = dx.as_mut() {
        **d = 0;
    }
    if *x < 0 {
        if let Some(d) = dx.as_mut() {
            **d = -*x;
        }
        *w = w.wrapping_add(*x);
        *x = 0;
    }
    if x.wrapping_add(*w) > wmax {
        *w = wmax.wrapping_sub(*x);
    }
}

/// `static void subsampling_bounds(int sub, int *x, int *w, int *start, int *end)`.
fn subsampling_bounds(sub: i32, x: &mut i32, w: &mut i32, start: &mut i32, end: &mut i32) {
    let mask = 1i32.wrapping_shl(sub as u32).wrapping_sub(1);

    *start = x.wrapping_neg() & mask;
    *x = x.wrapping_add(*start);
    *start = (*start).min(*w);
    *w = w.wrapping_sub(*start);
    *end = *w & mask;
    *w = w.wrapping_shr(sub as u32);
}

/// `(*dst * (0x1010101 - alpha) + src * alpha) >> 24` in wrapping u32.
#[inline]
fn blend_byte(dst: u8, src: u32, alpha: u32) -> u8 {
    let tau = 0x1010101u32.wrapping_sub(alpha);
    (u32::from(dst)
        .wrapping_mul(tau)
        .wrapping_add(src.wrapping_mul(alpha))
        >> 24) as u8
}

/// `static void blend_line(uint8_t *dst, unsigned src, unsigned alpha, int dx, int w, unsigned hsub, int left, int right)`.
///
/// `p` is the byte offset of the first pixel; `dx` is the pixel step
/// (non-negative).
fn blend_line(
    dst: &mut [u8],
    mut p: usize,
    src: u32,
    alpha: u32,
    dx: i32,
    w: i32,
    hsub: u32,
    left: i32,
    right: i32,
) {
    if left != 0 {
        let suba = (left as u32).wrapping_mul(alpha).wrapping_shr(hsub);
        dst[p] = blend_byte(dst[p], src, suba);
        p += dx as usize;
    }
    for _ in 0..w {
        dst[p] = blend_byte(dst[p], src, alpha);
        p += dx as usize;
    }
    if right != 0 {
        let suba = (right as u32).wrapping_mul(alpha).wrapping_shr(hsub);
        dst[p] = blend_byte(dst[p], src, suba);
    }
}

/// `static void blend_line16(...)` — the 16-bit (`AV_RL16`/`AV_WL16`) variant.
fn blend_line16(
    dst: &mut [u8],
    mut p: usize,
    src: u32,
    alpha: u32,
    dx: i32,
    w: i32,
    hsub: u32,
    left: i32,
    right: i32,
) {
    if left != 0 {
        let suba = (left as u32).wrapping_mul(alpha).wrapping_shr(hsub);
        let value = av_rl16(&dst[p..]);
        let tau = 0x10001u32.wrapping_sub(suba);
        av_wl16(
            &mut dst[p..],
            (u32::from(value)
                .wrapping_mul(tau)
                .wrapping_add(src.wrapping_mul(suba))
                >> 16) as u16,
        );
        p += dx as usize;
    }
    for _ in 0..w {
        let value = av_rl16(&dst[p..]);
        let tau = 0x10001u32.wrapping_sub(alpha);
        av_wl16(
            &mut dst[p..],
            (u32::from(value)
                .wrapping_mul(tau)
                .wrapping_add(src.wrapping_mul(alpha))
                >> 16) as u16,
        );
        p += dx as usize;
    }
    if right != 0 {
        let suba = (right as u32).wrapping_mul(alpha).wrapping_shr(hsub);
        let value = av_rl16(&dst[p..]);
        let tau = 0x10001u32.wrapping_sub(suba);
        av_wl16(
            &mut dst[p..],
            (u32::from(value)
                .wrapping_mul(tau)
                .wrapping_add(src.wrapping_mul(suba))
                >> 16) as u16,
        );
    }
}

/// `static FFDrawColor blended_color(FFDrawContext *draw, const FFDrawColor *color)`.
fn blended_color(draw: &FFDrawContext, color: &FFDrawColor) -> FFDrawColor {
    let desc = draw.desc;
    let mut over = *color;

    if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 && draw.flags & FF_DRAW_PROCESS_ALPHA != 0 {
        let alpha = &desc.comp[desc.nb_components.max(1) as usize - 1];
        if alpha.depth <= 8 {
            over.comp[alpha.plane as usize].set_u8(alpha.offset as usize, 0xFF);
        } else {
            let v = 1i32
                .wrapping_shl(alpha.depth as u32)
                .wrapping_sub(1);
            over.comp[alpha.plane as usize].set_u16((alpha.offset / 2) as usize, v as u16);
        }
    }
    over
}

/// `void ff_blend_rectangle(FFDrawContext *draw, FFDrawColor *color,
/// uint8_t *dst[], int dst_linesize[], int dst_w, int dst_h, int x0,
/// int y0, int w, int h)`.
///
/// Linesizes non-negative, plane slices large enough (panics otherwise).
pub fn ff_blend_rectangle(
    draw: &FFDrawContext,
    color: &FFDrawColor,
    dst: &mut [&mut [u8]],
    dst_linesize: &[i32],
    dst_w: i32,
    dst_h: i32,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
) {
    let over = blended_color(draw, color);
    let desc = draw.desc;
    let alpha_flag = desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
    let process_alpha = draw.flags & FF_DRAW_PROCESS_ALPHA != 0;
    let nb_comp = desc.nb_components - i32::from(alpha_flag && !process_alpha);

    /* TODO optimize if alpha = 0xFF */
    let mut x0 = x0;
    let mut w = w;
    let mut y0 = y0;
    let mut h = h;
    clip_interval(dst_w, &mut x0, &mut w, None);
    clip_interval(dst_h, &mut y0, &mut h, None);
    if w <= 0 || h <= 0 || color.rgba[3] == 0 {
        return;
    }
    let alpha = if desc.comp[0].depth <= 8 {
        // 0x10203 * alpha + 2 is in the [ 2 ; 0x1010101 - 2 ] range
        0x10203u32
            .wrapping_mul(u32::from(color.rgba[3]))
            .wrapping_add(0x2)
    } else {
        // 0x101 * alpha is in the [ 2 ; 0x1001] range
        0x101u32
            .wrapping_mul(u32::from(color.rgba[3]))
            .wrapping_add(0x2)
    };
    let mut nb_planes = draw.nb_planes - u32::from(alpha_flag && !process_alpha);
    nb_planes += u32::from(nb_planes == 0);
    for plane in 0..nb_planes as usize {
        let p0 = pointer_at(draw, dst_linesize, plane, x0, y0);
        let mut w_sub = w;
        let mut h_sub = h;
        let mut x_sub = x0;
        let mut y_sub = y0;
        let mut left = 0i32;
        let mut right = 0i32;
        let mut top = 0i32;
        let mut bottom = 0i32;
        subsampling_bounds(
            i32::from(draw.hsub[plane]),
            &mut x_sub,
            &mut w_sub,
            &mut left,
            &mut right,
        );
        subsampling_bounds(
            i32::from(draw.vsub[plane]),
            &mut y_sub,
            &mut h_sub,
            &mut top,
            &mut bottom,
        );
        let d = &mut dst[plane][..];
        let dls = dst_linesize[plane];
        let ps = draw.pixelstep[plane];
        let hsub = u32::from(draw.hsub[plane]);
        for comp in 0..nb_comp.max(0) as usize {
            let depth = desc.comp[comp].depth;
            let offset = desc.comp[comp].offset;
            let index = offset / ((depth + 7) / 8);

            if desc.comp[comp].plane != plane as i32 {
                continue;
            }
            let mut p = p0 + offset as usize;
            if top != 0 {
                if depth <= 8 {
                    blend_line(
                        d, p, u32::from(over.comp[plane].u8(index as usize)),
                        alpha >> 1, ps, w_sub, hsub, left, right,
                    );
                } else {
                    blend_line16(
                        d, p, u32::from(over.comp[plane].u16(index as usize)),
                        alpha >> 1, ps, w_sub, hsub, left, right,
                    );
                }
                p += dls as usize;
            }
            if depth <= 8 {
                for _ in 0..h_sub {
                    blend_line(
                        d, p, u32::from(over.comp[plane].u8(index as usize)),
                        alpha, ps, w_sub, hsub, left, right,
                    );
                    p += dls as usize;
                }
            } else {
                for _ in 0..h_sub {
                    blend_line16(
                        d, p, u32::from(over.comp[plane].u16(index as usize)),
                        alpha, ps, w_sub, hsub, left, right,
                    );
                    p += dls as usize;
                }
            }
            if bottom != 0 {
                if depth <= 8 {
                    blend_line(
                        d, p, u32::from(over.comp[plane].u8(index as usize)),
                        alpha >> 1, ps, w_sub, hsub, left, right,
                    );
                } else {
                    blend_line16(
                        d, p, u32::from(over.comp[plane].u16(index as usize)),
                        alpha >> 1, ps, w_sub, hsub, left, right,
                    );
                }
            }
        }
    }
}

/// `static void blend_pixel(uint8_t *dst, unsigned src, unsigned alpha, const uint8_t *mask, int mask_linesize, int l2depth, unsigned w, unsigned h, unsigned shift, unsigned xm0)`.
///
/// `m` is the byte offset of the mask block's first row; `mask_linesize`
/// non-negative.
fn blend_pixel(
    dst: &mut [u8],
    p: usize,
    src: u32,
    alpha: u32,
    mask: &[u8],
    mut m: usize,
    mask_linesize: i32,
    l2depth: i32,
    w: u32,
    h: u32,
    shift: u32,
    xm0: u32,
) {
    let mut t = 0u32;
    let xmshf = 3u32.wrapping_sub(l2depth as u32);
    let xmmod = 7u32.wrapping_shr(l2depth as u32);
    let mbits = 1u32
        .wrapping_shl(1u32.wrapping_shl(l2depth as u32))
        .wrapping_sub(1);
    let mmult = 255u32 / mbits;

    for _ in 0..h {
        let mut xm = xm0;
        for _ in 0..w {
            t = t.wrapping_add(
                ((u32::from(mask[m + xm.wrapping_shr(xmshf) as usize])
                    .wrapping_shr((!xm & xmmod).wrapping_shl(l2depth as u32)))
                    & mbits)
                    .wrapping_mul(mmult),
            );
            xm = xm.wrapping_add(1);
        }
        m += mask_linesize as usize;
    }
    let alpha = t.wrapping_shr(shift).wrapping_mul(alpha);
    dst[p] = (0x1010101u32
        .wrapping_sub(alpha)
        .wrapping_mul(u32::from(dst[p]))
        .wrapping_add(alpha.wrapping_mul(src))
        >> 24) as u8;
}

/// `static void blend_pixel16(...)` — the 16-bit variant.
fn blend_pixel16(
    dst: &mut [u8],
    p: usize,
    src: u32,
    alpha: u32,
    mask: &[u8],
    mut m: usize,
    mask_linesize: i32,
    l2depth: i32,
    w: u32,
    h: u32,
    shift: u32,
    xm0: u32,
) {
    let mut t = 0u32;
    let xmshf = 3u32.wrapping_sub(l2depth as u32);
    let xmmod = 7u32.wrapping_shr(l2depth as u32);
    let mbits = 1u32
        .wrapping_shl(1u32.wrapping_shl(l2depth as u32))
        .wrapping_sub(1);
    let mmult = 255u32 / mbits;

    for _ in 0..h {
        let mut xm = xm0;
        for _ in 0..w {
            t = t.wrapping_add(
                ((u32::from(mask[m + xm.wrapping_shr(xmshf) as usize])
                    .wrapping_shr((!xm & xmmod).wrapping_shl(l2depth as u32)))
                    & mbits)
                    .wrapping_mul(mmult),
            );
            xm = xm.wrapping_add(1);
        }
        m += mask_linesize as usize;
    }
    let alpha = t.wrapping_shr(shift).wrapping_mul(alpha);
    let value = av_rl16(&dst[p..]);
    av_wl16(
        &mut dst[p..],
        (0x10001u32
            .wrapping_sub(alpha)
            .wrapping_mul(u32::from(value))
            .wrapping_add(alpha.wrapping_mul(src))
            >> 16) as u16,
    );
}

/// `static void blend_line_hv(uint8_t *dst, int dst_delta, unsigned src, unsigned alpha, const uint8_t *mask, int mask_linesize, int l2depth, int w, unsigned hsub, unsigned vsub, int xm, int left, int right, int hband)`.
#[allow(clippy::too_many_arguments)]
fn blend_line_hv(
    dst: &mut [u8],
    mut p: usize,
    dst_delta: i32,
    src: u32,
    alpha: u32,
    mask: &[u8],
    m: usize,
    mask_linesize: i32,
    l2depth: i32,
    w: i32,
    hsub: u32,
    vsub: u32,
    mut xm: u32,
    left: i32,
    right: i32,
    hband: u32,
) {
    if left != 0 {
        blend_pixel(
            dst, p, src, alpha, mask, m, mask_linesize, l2depth,
            left as u32, hband, hsub.wrapping_add(vsub), xm,
        );
        p += dst_delta as usize;
        xm = xm.wrapping_add(left as u32);
    }
    for _ in 0..w {
        blend_pixel(
            dst, p, src, alpha, mask, m, mask_linesize, l2depth,
            1u32.wrapping_shl(hsub), hband, hsub.wrapping_add(vsub), xm,
        );
        p += dst_delta as usize;
        xm = xm.wrapping_add(1u32.wrapping_shl(hsub));
    }
    if right != 0 {
        blend_pixel(
            dst, p, src, alpha, mask, m, mask_linesize, l2depth,
            right as u32, hband, hsub.wrapping_add(vsub), xm,
        );
    }
}

/// `static void blend_line_hv16(...)` — the 16-bit variant.
#[allow(clippy::too_many_arguments)]
fn blend_line_hv16(
    dst: &mut [u8],
    mut p: usize,
    dst_delta: i32,
    src: u32,
    alpha: u32,
    mask: &[u8],
    m: usize,
    mask_linesize: i32,
    l2depth: i32,
    w: i32,
    hsub: u32,
    vsub: u32,
    mut xm: u32,
    left: i32,
    right: i32,
    hband: u32,
) {
    if left != 0 {
        blend_pixel16(
            dst, p, src, alpha, mask, m, mask_linesize, l2depth,
            left as u32, hband, hsub.wrapping_add(vsub), xm,
        );
        p += dst_delta as usize;
        xm = xm.wrapping_add(left as u32);
    }
    for _ in 0..w {
        blend_pixel16(
            dst, p, src, alpha, mask, m, mask_linesize, l2depth,
            1u32.wrapping_shl(hsub), hband, hsub.wrapping_add(vsub), xm,
        );
        p += dst_delta as usize;
        xm = xm.wrapping_add(1u32.wrapping_shl(hsub));
    }
    if right != 0 {
        blend_pixel16(
            dst, p, src, alpha, mask, m, mask_linesize, l2depth,
            right as u32, hband, hsub.wrapping_add(vsub), xm,
        );
    }
}

/// `void ff_blend_mask(FFDrawContext *draw, FFDrawColor *color, uint8_t *dst[], int dst_linesize[], int dst_w, int dst_h, const uint8_t *mask, int mask_linesize, int mask_w, int mask_h, int l2depth, unsigned endianness, int x0, int y0)`.
///
/// `endianness` is accepted for signature parity but **ignored**, exactly
/// as upstream (the parameter is unused in the C body; the mask is always
/// read MSB-first).  Linesizes non-negative, plane/mask slices large
/// enough (panics otherwise).
pub fn ff_blend_mask(
    draw: &FFDrawContext,
    color: &FFDrawColor,
    dst: &mut [&mut [u8]],
    dst_linesize: &[i32],
    dst_w: i32,
    dst_h: i32,
    mask: &[u8],
    mask_linesize: i32,
    mask_w: i32,
    mask_h: i32,
    l2depth: i32,
    _endianness: u32,
    x0: i32,
    y0: i32,
) {
    let over = blended_color(draw, color);
    let desc = draw.desc;
    let alpha_flag = desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
    let process_alpha = draw.flags & FF_DRAW_PROCESS_ALPHA != 0;
    let nb_comp = desc.nb_components - i32::from(alpha_flag && !process_alpha);

    let mut x0 = x0;
    let mut mask_w = mask_w;
    let mut xm0 = 0i32;
    let mut y0 = y0;
    let mut mask_h = mask_h;
    let mut ym0 = 0i32;
    clip_interval(dst_w, &mut x0, &mut mask_w, Some(&mut xm0));
    clip_interval(dst_h, &mut y0, &mut mask_h, Some(&mut ym0));
    let m_base = ym0 as usize * mask_linesize as usize;
    if mask_w <= 0 || mask_h <= 0 || color.rgba[3] == 0 {
        return;
    }
    let alpha = if desc.comp[0].depth <= 8 {
        // alpha is in the [ 0 ; 0x10203 ] range,
        // alpha * mask is in the [ 0 ; 0x1010101 - 4 ] range
        (0x10307u32
            .wrapping_mul(u32::from(color.rgba[3]))
            .wrapping_add(0x3))
            >> 8
    } else {
        (0x101u32
            .wrapping_mul(u32::from(color.rgba[3]))
            .wrapping_add(0x2))
            >> 8
    };
    let mut nb_planes = draw.nb_planes - u32::from(alpha_flag && !process_alpha);
    nb_planes += u32::from(nb_planes == 0);
    for plane in 0..nb_planes as usize {
        let p0 = pointer_at(draw, dst_linesize, plane, x0, y0);
        let mut w_sub = mask_w;
        let mut h_sub = mask_h;
        let mut x_sub = x0;
        let mut y_sub = y0;
        let mut left = 0i32;
        let mut right = 0i32;
        let mut top = 0i32;
        let mut bottom = 0i32;
        subsampling_bounds(
            i32::from(draw.hsub[plane]),
            &mut x_sub,
            &mut w_sub,
            &mut left,
            &mut right,
        );
        subsampling_bounds(
            i32::from(draw.vsub[plane]),
            &mut y_sub,
            &mut h_sub,
            &mut top,
            &mut bottom,
        );
        let d = &mut dst[plane][..];
        let dls = dst_linesize[plane];
        let ps = draw.pixelstep[plane];
        let hsub = u32::from(draw.hsub[plane]);
        let vsub = u32::from(draw.vsub[plane]);
        for comp in 0..nb_comp.max(0) as usize {
            let depth = desc.comp[comp].depth;
            let offset = desc.comp[comp].offset;
            let index = offset / ((depth + 7) / 8);

            if desc.comp[comp].plane != plane as i32 {
                continue;
            }
            let mut p = p0 + offset as usize;
            let mut m = m_base;
            if top != 0 {
                if depth <= 8 {
                    blend_line_hv(
                        d, p, ps, u32::from(over.comp[plane].u8(index as usize)), alpha,
                        mask, m, mask_linesize, l2depth, w_sub,
                        hsub, vsub, xm0 as u32, left, right, top as u32,
                    );
                } else {
                    blend_line_hv16(
                        d, p, ps, u32::from(over.comp[plane].u16(index as usize)), alpha,
                        mask, m, mask_linesize, l2depth, w_sub,
                        hsub, vsub, xm0 as u32, left, right, top as u32,
                    );
                }
                p += dls as usize;
                m += top as usize * mask_linesize as usize;
            }
            if depth <= 8 {
                for _ in 0..h_sub {
                    blend_line_hv(
                        d, p, ps, u32::from(over.comp[plane].u8(index as usize)), alpha,
                        mask, m, mask_linesize, l2depth, w_sub,
                        hsub, vsub, xm0 as u32, left, right, 1u32.wrapping_shl(vsub),
                    );
                    p += dls as usize;
                    m += mask_linesize.wrapping_shl(vsub) as usize;
                }
            } else {
                for _ in 0..h_sub {
                    blend_line_hv16(
                        d, p, ps, u32::from(over.comp[plane].u16(index as usize)), alpha,
                        mask, m, mask_linesize, l2depth, w_sub,
                        hsub, vsub, xm0 as u32, left, right, 1u32.wrapping_shl(vsub),
                    );
                    p += dls as usize;
                    m += mask_linesize.wrapping_shl(vsub) as usize;
                }
            }
            if bottom != 0 {
                if depth <= 8 {
                    blend_line_hv(
                        d, p, ps, u32::from(over.comp[plane].u8(index as usize)), alpha,
                        mask, m, mask_linesize, l2depth, w_sub,
                        hsub, vsub, xm0 as u32, left, right, bottom as u32,
                    );
                } else {
                    blend_line_hv16(
                        d, p, ps, u32::from(over.comp[plane].u16(index as usize)), alpha,
                        mask, m, mask_linesize, l2depth, w_sub,
                        hsub, vsub, xm0 as u32, left, right, bottom as u32,
                    );
                }
            }
        }
    }
}

/// `int ff_draw_round_to_sub(FFDrawContext *draw, int sub_dir, int round_dir, int value)`.
pub fn ff_draw_round_to_sub(draw: &FFDrawContext, sub_dir: i32, round_dir: i32, value: i32) -> i32 {
    let shift = if sub_dir != 0 { draw.vsub_max } else { draw.hsub_max };

    if shift == 0 {
        return value;
    }
    let mut value = value;
    if round_dir >= 0 {
        value = value.wrapping_add(if round_dir != 0 {
            1i32.wrapping_shl(u32::from(shift)).wrapping_sub(1)
        } else {
            1i32.wrapping_shl(u32::from(shift) - 1)
        });
    }
    value.wrapping_shr(u32::from(shift)).wrapping_shl(u32::from(shift))
}

/// `AVFilterFormats *ff_draw_supported_pixel_formats(unsigned flags)`.
///
/// Returns the pixel formats [`ff_draw_init`] accepts, in descriptor
/// order.  The C returns NULL only on `ENOMEM` (the Rust `Vec` is
/// infallible).
pub fn ff_draw_supported_pixel_formats(flags: u32) -> Vec<i32> {
    let mut fmts = Vec::new();
    let mut i = 0;
    while draw_desc_get(i).is_some() {
        if ff_draw_init(i, flags).is_ok() {
            fmts.push(i);
        }
        i += 1;
    }
    fmts
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::csp::AVCOL_SPC_BT709;
    use rustmpeg_util::pixfmt::{
        AV_PIX_FMT_GBRP, AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24,
        AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUVA420P,
    };

    // `AV_PIX_FMT_*` values missing from the util's exported subset.
    const AV_PIX_FMT_YUV422P: i32 = 4;
    const AV_PIX_FMT_YUV444P: i32 = 5;
    const AV_PIX_FMT_YUV410P: i32 = 6;
    const AV_PIX_FMT_RGBA: i32 = 26;

    fn draw(fmt: i32) -> FFDrawContext {
        ff_draw_init(fmt, 0).expect("init")
    }

    #[test]
    fn rgba_map_known_formats() {
        let mut m = [0u8; 4];
        assert_eq!(ff_fill_rgba_map(&mut m, AV_PIX_FMT_RGB24), 0);
        assert_eq!(m, [0, 1, 2, 3]);
        assert_eq!(ff_fill_rgba_map(&mut m, 25 /* argb */), 0);
        assert_eq!(m, [1, 2, 3, 0]);
        assert_eq!(ff_fill_rgba_map(&mut m, AV_PIX_FMT_GBRP), 0);
        assert_eq!(m, [2, 0, 1, 3]);
        // non-RGB format -> EINVAL
        assert_eq!(ff_fill_rgba_map(&mut m, AV_PIX_FMT_YUV420P), EINVAL);
        // RGB format through the YUV entry point -> EINVAL
        assert_eq!(ff_fill_ayuv_map(&mut m, AV_PIX_FMT_RGB24), EINVAL);
        assert_eq!(ff_fill_ayuv_map(&mut m, AV_PIX_FMT_YUV420P), 0);
        assert_eq!(m, [0, 1, 2, 3]);
        assert_eq!(ff_fill_ayuv_map(&mut m, AV_PIX_FMT_YUV422P), 0);
        assert_eq!(m, [0, 1, 2, 3]);
        // nv12: nb_components (3) != plane count (2) -> EINVAL
        assert_eq!(ff_fill_ayuv_map(&mut m, AV_PIX_FMT_NV12), EINVAL);
        // pal8: AV_PIX_FMT_FLAG_PALETTE -> EINVAL
        assert_eq!(ff_fill_ayuv_map(&mut m, 11 /* pal8 */), EINVAL);
    }

    #[test]
    fn fill_map_aborts_like_assert() {
        // yuyv422 (1): GREEN/BLUE share a plane -> av_assert0 abort upstream.
        let r = std::panic::catch_unwind(|| {
            let mut m = [0u8; 4];
            ff_fill_ayuv_map(&mut m, 1);
        });
        assert!(r.is_err());
        // rgb565le (37): GREEN==BLUE index -> abort upstream.
        let r = std::panic::catch_unwind(|| {
            let mut m = [0u8; 4];
            ff_fill_rgba_map(&mut m, 37);
        });
        assert!(r.is_err());
        // gray16le (30): nb_components (1) != 3 -> abort upstream.
        let r = std::panic::catch_unwind(|| {
            let mut m = [0u8; 4];
            ff_fill_ayuv_map(&mut m, 30);
        });
        assert!(r.is_err());
    }

    #[test]
    fn init_validation() {
        let d = draw(AV_PIX_FMT_YUV420P);
        assert_eq!(d.nb_planes, 3);
        assert_eq!(d.pixelstep, [1, 1, 1, 0]);
        assert_eq!(d.hsub, [0, 1, 1, 0]);
        assert_eq!(d.vsub, [0, 1, 1, 0]);
        assert_eq!(d.hsub_max, 1);
        assert_eq!(d.vsub_max, 1);
        assert_eq!(d.range, AVCOL_RANGE_MPEG);
        assert_eq!(d.csp, AVCOL_SPC_SMPTE170M);
        assert_eq!(d.alpha, AVALPHA_MODE_UNSPECIFIED);
        assert_eq!(d.flags, 0);
        // rgb24 defaults to RGB csp + JPEG range
        let d = draw(AV_PIX_FMT_RGB24);
        assert_eq!(d.csp, AVCOL_SPC_RGB);
        assert_eq!(d.range, AVCOL_RANGE_JPEG);
        assert_eq!(d.nb_planes, 1);
        assert_eq!(d.pixelstep, [3, 0, 0, 0]);
        // yuvj420p defaults to JPEG range
        assert_eq!(draw(12 /* yuvj420p */).range, AVCOL_RANGE_JPEG);
        // BE / hwaccel / bitstream / palette / xyz -> ENOSYS
        assert_eq!(ff_draw_init(29 /* gray16be */, 0).unwrap_err(), ENOSYS);
        assert_eq!(ff_draw_init(44 /* vaapi */, 0).unwrap_err(), ENOSYS);
        assert_eq!(ff_draw_init(9 /* monow */, 0).unwrap_err(), ENOSYS);
        assert_eq!(ff_draw_init(11 /* pal8 */, 0).unwrap_err(), ENOSYS);
        assert_eq!(ff_draw_init(99 /* xyz12le */, 0).unwrap_err(), ENOSYS);
        // depth > 16 -> ENOSYS (gbrpf32be, float)
        assert_eq!(ff_draw_init(174, 0).unwrap_err(), ENOSYS);
        // unknown format -> EINVAL
        assert_eq!(ff_draw_init(-1, 0).unwrap_err(), EINVAL);
        // explicit csp/range
        let d = ff_draw_init2(AV_PIX_FMT_YUV420P, AVCOL_SPC_RGB, AVCOL_RANGE_JPEG, 1, 0).unwrap();
        assert_eq!(d.csp, AVCOL_SPC_RGB);
        assert_eq!(d.range, AVCOL_RANGE_JPEG);
        // invalid range -> EINVAL
        assert_eq!(
            ff_draw_init2(AV_PIX_FMT_YUV420P, AVCOL_SPC_UNSPECIFIED, 3, 0, 0).unwrap_err(),
            EINVAL
        );
        // luma-less csp -> EINVAL
        assert_eq!(
            ff_draw_init2(AV_PIX_FMT_YUV420P, 14 /* ICTCP */, 0, 0, 0).unwrap_err(),
            EINVAL
        );
    }

    #[test]
    fn init_from_link() {
        let d = ff_draw_init_from_link(
            AV_PIX_FMT_YUV420P,
            AVCOL_SPC_BT709,
            AVCOL_RANGE_JPEG,
            AVALPHA_MODE_PREMULTIPLIED,
            0,
        )
        .unwrap();
        assert_eq!(d.csp, AVCOL_SPC_BT709);
        assert_eq!(d.range, AVCOL_RANGE_JPEG);
        assert_eq!(d.alpha, AVALPHA_MODE_PREMULTIPLIED);
    }

    #[test]
    fn color_yuv420p() {
        let d = draw(AV_PIX_FMT_YUV420P);
        let mut c = FFDrawColor::default();
        ff_draw_color(&d, &mut c, &[0, 0, 0, 0]);
        assert_eq!(c.rgba, [0, 0, 0, 0]);
        assert_eq!(c.comp[0].u8(0), 16); // Y = 16 (MPEG black)
        assert_eq!(c.comp[1].u8(0), 128); // U
        assert_eq!(c.comp[2].u8(0), 128); // V
        ff_draw_color(&d, &mut c, &[255, 255, 255, 255]);
        assert_eq!(c.comp[0].u8(0), 235); // Y = 235 (MPEG white)
        assert_eq!(c.comp[1].u8(0), 128);
        assert_eq!(c.comp[2].u8(0), 128);
        // rgb24: full-range RGB passthrough (all components on plane 0)
        let d = draw(AV_PIX_FMT_RGB24);
        ff_draw_color(&d, &mut c, &[1, 2, 3, 4]);
        assert_eq!(c.comp[0].u8(0), 1);
        assert_eq!(c.comp[0].u8(1), 2);
        assert_eq!(c.comp[0].u8(2), 3);
        // ya8: alpha lands in component 1 (nb_components <= 2); the
        // gray-format replacement happens *after* range scaling, so the
        // alpha is stored unscaled while luma gets the MPEG black offset.
        let d = draw(56 /* ya8 */);
        ff_draw_color(&d, &mut c, &[0, 0, 0, 200]);
        assert_eq!(c.comp[0].u8(0), 16); // luma = MPEG black
        assert_eq!(c.comp[0].u8(1), 200); // alpha, unscaled
    }

    #[test]
    fn color_premultiplied() {
        let d = ff_draw_init2(AV_PIX_FMT_RGBA, AVCOL_SPC_RGB, AVCOL_RANGE_JPEG,
                              AVALPHA_MODE_PREMULTIPLIED, 0).unwrap();
        let mut c = FFDrawColor::default();
        ff_draw_color(&d, &mut c, &[255, 0, 0, 128]);
        // premultiplied: R = 255 * 128/255 = 128 (all components on plane 0)
        assert_eq!(c.comp[0].u8(0), 128);
        assert_eq!(c.comp[0].u8(1), 0);
        assert_eq!(c.comp[0].u8(2), 0);
        assert_eq!(c.comp[0].u8(3), 128);
    }

    #[test]
    fn copy_fill_blend_smoke() {
        // 4x4 yuv420p: Y plane 4x4, U/V 2x2.
        let d = draw(AV_PIX_FMT_YUV420P);
        let mut dst = vec![vec![0xAAu8; 4 * 4], vec![0xAAu8; 2 * 2], vec![0xAAu8; 2 * 2]];
        let mut src = vec![vec![0u8; 4 * 4], vec![0u8; 2 * 2], vec![0u8; 2 * 2]];
        for (i, b) in src[0].iter_mut().enumerate() {
            *b = i as u8;
        }
        let ls = [4, 2, 2];
        {
            let mut dp: Vec<&mut [u8]> = dst.iter_mut().map(|p| p.as_mut_slice()).collect();
            let sp: Vec<&[u8]> = src.iter().map(|p| p.as_slice()).collect();
            ff_copy_rectangle2(&d, &mut dp, &ls, &sp, &ls, 0, 0, 0, 0, 4, 4);
        }
        assert_eq!(dst[0], src[0]);
        assert_eq!(dst[1], src[1]);
        // fill a 2x2 red rectangle at (0,0) into a fresh buffer
        let mut c = FFDrawColor::default();
        ff_draw_color(&d, &mut c, &[255, 0, 0, 255]);
        let mut dst2 = vec![vec![0xAAu8; 4 * 4], vec![0xAAu8; 2 * 2], vec![0xAAu8; 2 * 2]];
        {
            let mut dp: Vec<&mut [u8]> = dst2.iter_mut().map(|p| p.as_mut_slice()).collect();
            ff_fill_rectangle(&d, &c, &mut dp, &ls, 0, 0, 2, 2);
        }
        // the 2x2 Y rectangle is uniform and differs from the background;
        // U/V (2x2 subsampled) are single uniform pixels; exact values are
        // oracle-checked.
        let y = dst2[0][0];
        assert!(y != 0xAA);
        assert_eq!(dst2[0][1], y);
        assert_eq!(dst2[0][4], y);
        assert_eq!(dst2[0][5], y);
        assert_eq!(dst2[0][3], 0xAA); // outside the rectangle
        assert!(dst2[1][0] != 0xAA);
        assert!(dst2[2][0] != 0xAA);
        // blend a full-frame semi-transparent white
        let mut dst3 = vec![vec![0u8; 4 * 4], vec![0u8; 2 * 2], vec![0u8; 2 * 2]];
        {
            let mut dp: Vec<&mut [u8]> = dst3.iter_mut().map(|p| p.as_mut_slice()).collect();
            ff_blend_rectangle(&d, &c, &mut dp, &ls, 4, 4, 0, 0, 4, 4);
        }
        assert!(dst3[0].iter().any(|&b| b != 0));
        // blend_mask with an 8bpp mask
        let mut dst4 = vec![vec![0u8; 4 * 4], vec![0u8; 2 * 2], vec![0u8; 2 * 2]];
        let mask = vec![128u8; 4 * 4];
        {
            let mut dp: Vec<&mut [u8]> = dst4.iter_mut().map(|p| p.as_mut_slice()).collect();
            ff_blend_mask(&d, &c, &mut dp, &ls, 4, 4, &mask, 4, 4, 4, 3, 0, 0, 0);
        }
        assert!(dst4[0].iter().any(|&b| b != 0));
    }

    #[test]
    fn blend_alpha_processing() {
        // yuva420p with FF_DRAW_PROCESS_ALPHA: the alpha plane is blended
        // fully (blended_color sets it to 255), without the flag it is skipped.
        // The alpha plane is full resolution (hsub[3] = vsub[3] = 0).
        let d = draw(AV_PIX_FMT_YUVA420P);
        let mut c = FFDrawColor::default();
        ff_draw_color(&d, &mut c, &[10, 20, 30, 64]);
        let mut dst = vec![vec![0u8; 4 * 4], vec![0u8; 2 * 2], vec![0u8; 2 * 2], vec![7u8; 4 * 4]];
        let ls = [4, 2, 2, 4];
        {
            let mut dp: Vec<&mut [u8]> = dst.iter_mut().map(|p| p.as_mut_slice()).collect();
            ff_blend_rectangle(&d, &c, &mut dp, &ls, 4, 4, 0, 0, 4, 4);
        }
        // alpha plane untouched without FF_DRAW_PROCESS_ALPHA
        assert!(dst[3].iter().all(|&b| b == 7));
        let d = ff_draw_init(AV_PIX_FMT_YUVA420P, FF_DRAW_PROCESS_ALPHA).unwrap();
        let mut dst2 = vec![vec![0u8; 4 * 4], vec![0u8; 2 * 2], vec![0u8; 2 * 2], vec![7u8; 4 * 4]];
        {
            let mut dp: Vec<&mut [u8]> = dst2.iter_mut().map(|p| p.as_mut_slice()).collect();
            ff_blend_rectangle(&d, &c, &mut dp, &ls, 4, 4, 0, 0, 4, 4);
        }
        // alpha plane blended towards 255 (over.comp alpha = 255)
        assert!(dst2[3].iter().any(|&b| b != 7));
    }

    #[test]
    fn round_to_sub_known() {
        let d = draw(AV_PIX_FMT_YUV420P); // hsub_max = vsub_max = 1
        assert_eq!(ff_draw_round_to_sub(&d, 0, -1, 5), 4);
        assert_eq!(ff_draw_round_to_sub(&d, 0, 0, 5), 6);
        assert_eq!(ff_draw_round_to_sub(&d, 0, 1, 5), 6);
        assert_eq!(ff_draw_round_to_sub(&d, 1, -1, 5), 4);
        let d = draw(AV_PIX_FMT_YUV410P); // hsub_max = vsub_max = 2
        assert_eq!(ff_draw_round_to_sub(&d, 0, -1, 5), 4);
        assert_eq!(ff_draw_round_to_sub(&d, 0, 0, 5), 4);
        assert_eq!(ff_draw_round_to_sub(&d, 0, 1, 5), 8);
        let d = draw(AV_PIX_FMT_YUV444P); // no subsampling
        assert_eq!(ff_draw_round_to_sub(&d, 0, 0, 5), 5);
        assert_eq!(ff_draw_round_to_sub(&d, 1, 1, -3), -3);
    }

    #[test]
    fn supported_formats() {
        let f = ff_draw_supported_pixel_formats(0);
        assert_eq!(f.len(), 97);
        assert!(f.contains(&AV_PIX_FMT_YUV420P));
        assert!(f.contains(&AV_PIX_FMT_RGB24));
        assert!(f.contains(&AV_PIX_FMT_GBRP));
        assert!(f.contains(&AV_PIX_FMT_YUVA420P));
        assert!(f.contains(&AV_PIX_FMT_GRAY16LE));
        assert!(!f.contains(&11)); // pal8
        assert!(!f.contains(&9)); // monow
        assert!(!f.contains(&29)); // gray16be
        // flags are passed through to ff_draw_init (no effect today)
        assert_eq!(ff_draw_supported_pixel_formats(1), f);
    }

    #[test]
    fn gbrap_descriptor_patch() {
        // The util table lost AV_PIX_FMT_FLAG_ALPHA on gbrap; the patch
        // restores it so fill_map/blend see the 9.1 descriptor.
        let d = draw(111);
        assert_ne!(d.desc.flags & AV_PIX_FMT_FLAG_ALPHA, 0);
        let mut m = [0u8; 4];
        assert_eq!(ff_fill_rgba_map(&mut m, 111), 0);
        assert_eq!(m, [2, 0, 1, 3]);
    }
}
