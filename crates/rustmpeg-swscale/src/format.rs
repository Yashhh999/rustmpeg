//! Port of `libswscale/format.c` (FFmpeg release/9.1), default build
//! (`CONFIG_UNSTABLE == 0`).
//!
//! This file implements the `SwsFormat` / `SwsColor` description objects, the
//! legacy pixel-format support tables (`sws_isSupportedInput` /
//! `sws_isSupportedOutput` / `sws_isSupportedEndiannessConversion`), format
//! sanitization/inference (`ff_fmt_from_frame`, `ff_fmt_from_pixfmt`,
//! `ff_infer_colors`, `ff_infer_chroma_loc`, `ff_sws_chroma_pos`) and the
//! backend test predicates (`ff_test_fmt`, `sws_test_format`,
//! `sws_test_frame`, `sws_is_noop`).
//!
//! The upstream file also contains the ops-based format analysis
//! (`fmt_analyze`, `fmt_decode`, `fmt_encode`, `ff_sws_op_list_generate`,
//! ...) behind `#if CONFIG_UNSTABLE`.  FFmpeg release/9.1 does not compile
//! that code in the default configuration (the `ops*.o` objects are only
//! built with `CONFIG_UNSTABLE`), so the default-build port below mirrors the
//! upstream `#else` branch: `test_format_ops()` returns 0 and the ops-based
//! helpers are absent.  See `.rustmpeg/PROGRESS.json` for the tracking entry.
//!
//! Safe-Rust adaptations (the crate is `#![forbid(unsafe_code)]`):
//! * `SwsFrame` stores its plane views as `Rc<RefCell<Vec<u8>>>` instead of
//!   raw `uint8_t *data[4]`; `ff_sws_frame_from_avframe` copies the plane
//!   bytes (upstream aliases the `AVFrame` buffers).
//! * `ff_fmt_from_frame` panics on an unknown pixel format, matching the
//!   upstream `av_assert0(desc)`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;

use rustmpeg_util::csp::{
    av_csp_luma_coeffs_from_avcsp, av_csp_primaries_desc_from_id, av_csp_itu_eotf,
    av_csp_itu_eotf_inv, AVPrimaryCoefficients, AVCOL_PRI_BT470BG, AVCOL_PRI_BT470M,
    AVCOL_PRI_BT709, AVCOL_PRI_EXT_BASE, AVCOL_PRI_EXT_NB, AVCOL_PRI_NB, AVCOL_PRI_RESERVED,
    AVCOL_PRI_RESERVED0, AVCOL_PRI_SMPTE170M, AVCOL_PRI_SMPTE240M, AVCOL_PRI_UNSPECIFIED,
    AVCOL_SPC_BT2020_NCL, AVCOL_SPC_BT470BG, AVCOL_SPC_BT709, AVCOL_SPC_FCC,
    AVCOL_SPC_SMPTE170M, AVCOL_SPC_SMPTE240M, AVCOL_SPC_RGB,
    AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_ARIB_STD_B67, AVCOL_TRC_BT709,
    AVCOL_TRC_SMPTE2084, AVCOL_TRC_SMPTE428, AVCOL_TRC_UNSPECIFIED,
};
use rustmpeg_util::frame::frame_flag::INTERLACED as AV_FRAME_FLAG_INTERLACED;
use rustmpeg_util::frame::frame_side_data::{
    DYNAMIC_HDR_PLUS as AV_FRAME_DATA_DYNAMIC_HDR_PLUS,
    MASTERING_DISPLAY_METADATA as AV_FRAME_DATA_MASTERING_DISPLAY_METADATA,
};
use rustmpeg_util::hdr_dynamic_metadata::AVDynamicHDRPlus;
use rustmpeg_util::mastering_display_metadata::AVMasteringDisplayMetadata;
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::{av_pix_fmt_from_name, AV_PIX_FMT_FLAG_BAYER, AV_PIX_FMT_FLAG_FLOAT,
    AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_FLAG_RGB, AV_PIX_FMT_FLAG_XYZ, AV_PIX_FMT_NONE};
use rustmpeg_util::rational::{av_cmp_q, AVRational};
use rustmpeg_util::{AVFrame, AVFrameSideData};

/// `AVCOL_RANGE_*` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
pub const AVCOL_RANGE_MPEG: i32 = 1;
pub const AVCOL_RANGE_JPEG: i32 = 2;
pub const AVCOL_RANGE_NB: i32 = 3;

/// `AVCHROMA_LOC_*` (libavutil/pixfmt.h).
pub const AVCHROMA_LOC_UNSPECIFIED: i32 = 0;
pub const AVCHROMA_LOC_LEFT: i32 = 1;
pub const AVCHROMA_LOC_CENTER: i32 = 2;
pub const AVCHROMA_LOC_TOPLEFT: i32 = 3;
pub const AVCHROMA_LOC_TOP: i32 = 4;
pub const AVCHROMA_LOC_BOTTOMLEFT: i32 = 5;
pub const AVCHROMA_LOC_BOTTOM: i32 = 6;
pub const AVCHROMA_LOC_NB: i32 = 7;

/// `enum SwsBackend` (swscale.h).
pub const SWS_BACKEND_LEGACY: u32 = 1 << 0;
pub const SWS_BACKEND_STABLE: u32 = SWS_BACKEND_LEGACY;
pub const SWS_BACKEND_C: u32 = 1 << 1;
pub const SWS_BACKEND_MEMCPY: u32 = 1 << 2;
pub const SWS_BACKEND_X86: u32 = 1 << 3;
pub const SWS_BACKEND_AARCH64: u32 = 1 << 4;
pub const SWS_BACKEND_SPIRV: u32 = 1 << 5;
pub const SWS_BACKEND_UNSTABLE: u32 = SWS_BACKEND_C
    | SWS_BACKEND_MEMCPY
    | SWS_BACKEND_X86
    | SWS_BACKEND_AARCH64
    | SWS_BACKEND_SPIRV;
pub const SWS_BACKEND_ALL: u32 = SWS_BACKEND_STABLE | SWS_BACKEND_UNSTABLE;

/// `FIELD_TOP` / `FIELD_BOTTOM` (format.h).
pub const FIELD_TOP: i32 = 0;
pub const FIELD_BOTTOM: i32 = 1;

/// `ff_q_isnan` (format.h): a rational with `num == 0 && den == 0`.
#[inline]
#[must_use]
pub const fn ff_q_isnan(a: AVRational) -> bool {
    a.num == 0 && a.den == 0
}

/// `ff_q_equal` (format.h): like `av_cmp_q` but considers NaN == NaN.
#[inline]
#[must_use]
pub fn ff_q_equal(a: AVRational, b: AVRational) -> bool {
    (ff_q_isnan(a) && ff_q_isnan(b)) || av_cmp_q(a, b) == 0
}

/// `ff_cie_xy_equal` (format.h).
#[inline]
#[must_use]
pub fn ff_cie_xy_equal(a: rustmpeg_util::csp::AVCIExy, b: rustmpeg_util::csp::AVCIExy) -> bool {
    ff_q_equal(a.x, b.x) && ff_q_equal(a.y, b.y)
}

/// `ff_prim_equal` (format.h).
#[inline]
#[must_use]
pub fn ff_prim_equal(a: &AVPrimaryCoefficients, b: &AVPrimaryCoefficients) -> bool {
    ff_cie_xy_equal(a.r, b.r) && ff_cie_xy_equal(a.g, b.g) && ff_cie_xy_equal(a.b, b.b)
}

/// `SwsColor` (format.h): colour description of an `SwsFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SwsColor {
    pub prim: i32,
    pub trc: i32,
    /// mastering display gamut
    pub gamut: AVPrimaryCoefficients,
    /// minimum luminance in nits
    pub min_luma: AVRational,
    /// maximum luminance in nits
    pub max_luma: AVRational,
    /// per-frame/scene peak luminance, or 0
    pub frame_peak: AVRational,
    /// per-frame/scene average luminance, or 0
    pub frame_avg: AVRational,
}

/// `ff_color_update_dynamic` (format.h): copy the per-frame HDR metadata.
#[inline]
pub fn ff_color_update_dynamic(dst: &mut SwsColor, src: &SwsColor) {
    dst.frame_peak = src.frame_peak;
    dst.frame_avg = src.frame_avg;
}

/// `SwsFormat` (format.h): subset of `AVFrame` parameters that uniquely
/// determine the pixel representation.
///
/// `PartialEq`/`Eq` are implemented manually (the upstream struct is compared
/// through `ff_fmt_equal`, which ignores the convenience `desc` pointer); the
/// derived implementations would require `PixDesc: Eq`, which the shared
/// descriptor table does not provide.
#[derive(Debug, Clone, Copy)]
pub struct SwsFormat {
    pub width: i32,
    pub height: i32,
    pub interlaced: bool,
    pub field: i32,
    pub format: i32,
    pub hw_format: i32,
    pub range: i32,
    pub csp: i32,
    pub loc: i32,
    /// convenience descriptor
    pub desc: Option<&'static PixDesc>,
    pub color: SwsColor,
}

impl Default for SwsFormat {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            interlaced: false,
            field: 0,
            format: AV_PIX_FMT_NONE,
            hw_format: AV_PIX_FMT_NONE,
            range: AVCOL_RANGE_UNSPECIFIED,
            csp: AVCOL_SPC_UNSPECIFIED,
            loc: AVCHROMA_LOC_UNSPECIFIED,
            desc: None,
            color: SwsColor {
                prim: AVCOL_PRI_UNSPECIFIED,
                trc: AVCOL_TRC_UNSPECIFIED,
                ..Default::default()
            },
        }
    }
}

impl PartialEq for SwsFormat {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.interlaced == other.interlaced
            && self.field == other.field
            && self.format == other.format
            && self.hw_format == other.hw_format
            && self.range == other.range
            && self.csp == other.csp
            && self.loc == other.loc
            && self.desc.map(|d| d as *const PixDesc) == other.desc.map(|d| d as *const PixDesc)
            && self.color == other.color
    }
}

impl Eq for SwsFormat {}

/// `ff_fmt_clear` (format.h).
#[inline]
pub fn ff_fmt_clear(fmt: &mut SwsFormat) {
    *fmt = SwsFormat::default();
}

/// `ff_color_equal` (format.h).
#[inline]
#[must_use]
pub fn ff_color_equal(c1: &SwsColor, c2: &SwsColor) -> bool {
    c1.prim == c2.prim
        && c1.trc == c2.trc
        && ff_q_equal(c1.min_luma, c2.min_luma)
        && ff_q_equal(c1.max_luma, c2.max_luma)
        && ff_prim_equal(&c1.gamut, &c2.gamut)
}

/// `ff_fmt_equal` (format.h): tests only the static components of a
/// colorspace, ignoring per-frame data.
#[inline]
#[must_use]
pub fn ff_fmt_equal(fmt1: &SwsFormat, fmt2: &SwsFormat) -> bool {
    fmt1.width == fmt2.width
        && fmt1.height == fmt2.height
        && fmt1.interlaced == fmt2.interlaced
        && fmt1.field == fmt2.field
        && fmt1.format == fmt2.format
        && fmt1.range == fmt2.range
        && fmt1.csp == fmt2.csp
        && fmt1.loc == fmt2.loc
        && ff_color_equal(&fmt1.color, &fmt2.color)
}

/// `ff_fmt_align` (format.h).
#[inline]
#[must_use]
pub fn ff_fmt_align(fmt: i32) -> i32 {
    let desc = av_pix_fmt_desc_get(fmt).expect("av_pix_fmt_desc_get");
    if desc.flags & AV_PIX_FMT_FLAG_BAYER != 0 {
        2
    } else {
        1 << desc.log2_chroma_h
    }
}

/// `av_chroma_location_enum_to_pos` (libavutil/pixdesc.c).
fn av_chroma_location_enum_to_pos(xpos: &mut i32, ypos: &mut i32, pos: i32) -> i32 {
    if pos <= AVCHROMA_LOC_UNSPECIFIED || pos >= AVCHROMA_LOC_NB {
        return -22; // AVERROR(EINVAL)
    }
    let pos = pos - 1;
    *xpos = (pos & 1) * 128;
    *ypos = ((pos >> 1) ^ (pos < 4) as i32) * 128;
    0
}

/// `sanitize_fmt` (format.c): strip irrelevant fields for certain formats.
fn sanitize_fmt(fmt: &mut SwsFormat, desc: &PixDesc) {
    if desc.flags
        & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_BAYER)
        != 0
    {
        // RGB-like family
        fmt.csp = AVCOL_SPC_RGB;
        fmt.range = AVCOL_RANGE_JPEG;
    } else if desc.flags & AV_PIX_FMT_FLAG_XYZ != 0 {
        fmt.csp = AVCOL_SPC_UNSPECIFIED;
        fmt.color = SwsColor {
            // swscale currently hard-codes this XYZ matrix
            prim: AVCOL_PRI_BT709,
            trc: AVCOL_TRC_SMPTE428,
            ..Default::default()
        };
    } else if desc.nb_components < 3 {
        // Grayscale formats
        fmt.color.prim = AVCOL_PRI_UNSPECIFIED;
        fmt.csp = AVCOL_SPC_UNSPECIFIED;
        if desc.flags & AV_PIX_FMT_FLAG_FLOAT != 0 {
            fmt.range = AVCOL_RANGE_UNSPECIFIED;
        } else {
            // FIXME: this restriction should be lifted
            fmt.range = AVCOL_RANGE_JPEG;
        }
    }

    // Upstream switches on the AV_PIX_FMT_YUVJ* enum ids (12/138/13/14/32 in
    // release/9.1); matching the descriptor names is equivalent and avoids
    // depending on the shared crate's partial constant set.
    match desc.name {
        "yuvj420p" | "yuvj411p" | "yuvj422p" | "yuvj444p" | "yuvj440p" => {
            fmt.range = AVCOL_RANGE_JPEG;
        }
        _ => {}
    }

    if desc.log2_chroma_w == 0 && desc.log2_chroma_h == 0 {
        fmt.loc = AVCHROMA_LOC_UNSPECIFIED;
    }
}

/// `ff_fmt_from_frame` (format.c): build an `SwsFormat` from an `AVFrame`,
/// sanitizing and stripping irrelevant fields.
pub fn ff_fmt_from_frame(frame: &AVFrame, field: i32) -> SwsFormat {
    let format = frame.format;
    let hw_format = AV_PIX_FMT_NONE;

    let desc = av_pix_fmt_desc_get(format).expect("av_pix_fmt_desc_get");

    let mut fmt = SwsFormat {
        width: frame.width,
        height: frame.height,
        format,
        hw_format,
        range: frame.color_range,
        csp: frame.colorspace,
        loc: frame.chroma_location,
        desc: Some(desc),
        color: SwsColor {
            prim: frame.color_primaries,
            trc: frame.color_trc,
            ..Default::default()
        },
        ..Default::default()
    };

    assert!(fmt.width > 0, "av_assert1(fmt.width > 0)");
    assert!(fmt.height > 0, "av_assert1(fmt.height > 0)");
    assert!(fmt.format != AV_PIX_FMT_NONE, "av_assert1(fmt.format != AV_PIX_FMT_NONE)");
    sanitize_fmt(&mut fmt, desc);

    if frame.flags & AV_FRAME_FLAG_INTERLACED != 0 {
        fmt.height = (fmt.height + (field == FIELD_TOP) as i32) >> 1;
        fmt.interlaced = true;
        fmt.field = field;
    }

    // Set luminance and gamut information
    fmt.color.min_luma = AVRational::new(0, 1);
    fmt.color.max_luma = match fmt.color.trc {
        AVCOL_TRC_SMPTE2084 => AVRational::new(10000, 1),
        AVCOL_TRC_ARIB_STD_B67 => AVRational::new(1000, 1), // HLG reference display
        _ => AVRational::new(203, 1),                      // SDR reference brightness
    };

    if let Some(primaries) = av_csp_primaries_desc_from_id(fmt.color.prim) {
        fmt.color.gamut = primaries.prim;
    }

    if let Some(sd) = av_frame_get_side_data(frame, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA) {
        if let Some(mdm) = AVMasteringDisplayMetadata::from_bytes(sd.data()) {
            if mdm.has_luminance != 0 {
                fmt.color.min_luma = mdm.min_luminance;
                fmt.color.max_luma = mdm.max_luminance;
            }

            if mdm.has_primaries != 0 {
                // Ignore mastering display white point as it has no bearing on
                // the underlying content
                fmt.color.gamut.r.x = mdm.display_primaries[0][0];
                fmt.color.gamut.r.y = mdm.display_primaries[0][1];
                fmt.color.gamut.g.x = mdm.display_primaries[1][0];
                fmt.color.gamut.g.y = mdm.display_primaries[1][1];
                fmt.color.gamut.b.x = mdm.display_primaries[2][0];
                fmt.color.gamut.b.y = mdm.display_primaries[2][1];
            }
        }
    }

    if let Some(sd) = av_frame_get_side_data(frame, AV_FRAME_DATA_DYNAMIC_HDR_PLUS) {
        if let Some(dhp) = AVDynamicHDRPlus::from_bytes(sd.data()) {
            hdr10_plus(&mut fmt, &dhp);
        }
    }

    // PQ is always scaled down to absolute zero, so ignore mastering metadata
    if fmt.color.trc == AVCOL_TRC_SMPTE2084 {
        fmt.color.min_luma = AVRational::new(0, 1);
    }

    fmt
}

/// The `AV_FRAME_DATA_DYNAMIC_HDR_PLUS` block of `ff_fmt_from_frame`.
fn hdr10_plus(fmt: &mut SwsFormat, dhp: &AVDynamicHDRPlus) {
    let pars = &dhp.params[0];
    let nits = AVRational::new(10000, 1);
    let mut maxrgb = pars.maxscl[0];

    if dhp.num_windows == 0 || dhp.application_version > 1 {
        return;
    }

    // Maximum of MaxSCL components
    if av_cmp_q(pars.maxscl[1], maxrgb) > 0 {
        maxrgb = pars.maxscl[1];
    }
    if av_cmp_q(pars.maxscl[2], maxrgb) > 0 {
        maxrgb = pars.maxscl[2];
    }

    if maxrgb.num > 0 {
        // Estimate true luminance from MaxSCL
        let Some(luma) = av_csp_luma_coeffs_from_avcsp(fmt.csp) else {
            return;
        };
        fmt.color.frame_peak = rustmpeg_util::rational::av_add_q(
            rustmpeg_util::rational::av_mul_q(luma.cr, pars.maxscl[0]),
            rustmpeg_util::rational::av_add_q(
                rustmpeg_util::rational::av_mul_q(luma.cg, pars.maxscl[1]),
                rustmpeg_util::rational::av_mul_q(luma.cb, pars.maxscl[2]),
            ),
        );
        // Scale the scene average brightness by the ratio between the
        // maximum luminance and the MaxRGB values
        fmt.color.frame_avg = rustmpeg_util::rational::av_mul_q(
            pars.average_maxrgb,
            rustmpeg_util::rational::av_div_q(fmt.color.frame_peak, maxrgb),
        );
    } else {
        // Calculate largest value from histogram to use as fallback for
        // clips with missing MaxSCL information. Note that this may end
        // up picking the "reserved" value at the 5% percentile, which in
        // practice appears to track the brightest pixel in the scene.
        for i in 0..pars.num_distribution_maxrgb_percentiles as usize {
            let pct = pars.distribution_maxrgb[i].percentile;
            if av_cmp_q(pct, maxrgb) > 0 {
                maxrgb = pct;
            }
            fmt.color.frame_peak = maxrgb;
            fmt.color.frame_avg = pars.average_maxrgb;
        }
    }

    // Rescale to nits
    fmt.color.frame_peak = rustmpeg_util::rational::av_mul_q(nits, fmt.color.frame_peak);
    fmt.color.frame_avg = rustmpeg_util::rational::av_mul_q(nits, fmt.color.frame_avg);
}

/// `ff_fmt_from_pixfmt` (format.c): subset of `ff_fmt_from_frame` that sets
/// default metadata for the format.
pub fn ff_fmt_from_pixfmt(pixfmt: i32, fmt: &mut SwsFormat) {
    ff_fmt_clear(fmt);
    fmt.format = pixfmt;
    fmt.desc = av_pix_fmt_desc_get(pixfmt);
    if let Some(desc) = fmt.desc {
        sanitize_fmt(fmt, desc);
    }
}

/// `infer_prim_ref` (format.c).
fn infer_prim_ref(csp: &mut SwsColor, reference: &SwsColor) -> bool {
    if csp.prim != AVCOL_PRI_UNSPECIFIED {
        return false;
    }

    // Reuse the reference gamut only for "safe", similar primaries
    match reference.prim {
        AVCOL_PRI_BT709 | AVCOL_PRI_BT470M | AVCOL_PRI_BT470BG | AVCOL_PRI_SMPTE170M
        | AVCOL_PRI_SMPTE240M => {
            csp.prim = reference.prim;
            csp.gamut = reference.gamut;
        }
        _ => {
            csp.prim = AVCOL_PRI_BT709;
            csp.gamut = av_csp_primaries_desc_from_id(csp.prim)
                .expect("av_csp_primaries_desc_from_id")
                .prim;
        }
    }

    true
}

/// `infer_trc_ref` (format.c).
fn infer_trc_ref(csp: &mut SwsColor, reference: &SwsColor) -> bool {
    if csp.trc != AVCOL_TRC_UNSPECIFIED {
        return false;
    }

    // Pick a suitable SDR transfer function, to try and minimize conversions
    match reference.trc {
        AVCOL_TRC_UNSPECIFIED | AVCOL_TRC_SMPTE2084 | AVCOL_TRC_ARIB_STD_B67 => {
            // HDR curves, never default to these
            csp.trc = AVCOL_TRC_BT709;
            csp.min_luma = AVRational::new(0, 1);
            csp.max_luma = AVRational::new(203, 1);
        }
        _ => {
            csp.trc = reference.trc;
            csp.min_luma = reference.min_luma;
            csp.max_luma = reference.max_luma;
        }
    }

    true
}

/// `ff_infer_colors` (format.c): returns true if a color was inferred.
pub fn ff_infer_colors(src: &mut SwsColor, dst: &mut SwsColor) -> bool {
    let mut incomplete = false;

    incomplete |= infer_prim_ref(dst, src);
    incomplete |= infer_prim_ref(src, dst);
    assert_ne!(src.prim, AVCOL_PRI_UNSPECIFIED, "av_assert0(src->prim != AVCOL_PRI_UNSPECIFIED)");
    assert_ne!(dst.prim, AVCOL_PRI_UNSPECIFIED, "av_assert0(dst->prim != AVCOL_PRI_UNSPECIFIED)");

    incomplete |= infer_trc_ref(dst, src);
    incomplete |= infer_trc_ref(src, dst);
    assert_ne!(src.trc, AVCOL_TRC_UNSPECIFIED, "av_assert0(src->trc != AVCOL_TRC_UNSPECIFIED)");
    assert_ne!(dst.trc, AVCOL_TRC_UNSPECIFIED, "av_assert0(dst->trc != AVCOL_TRC_UNSPECIFIED)");

    incomplete
}

/// `infer_loc_ref` (format.c).
fn infer_loc_ref(fmt: &mut SwsFormat, reference: &SwsFormat) -> bool {
    let desc = fmt.desc.expect("av_pix_fmt_desc_get");
    if fmt.loc != AVCHROMA_LOC_UNSPECIFIED
        || reference.loc == AVCHROMA_LOC_UNSPECIFIED
        || (desc.log2_chroma_w == 0 && desc.log2_chroma_h == 0)
    {
        return false;
    }

    fmt.loc = reference.loc;
    true
}

/// `ff_infer_chroma_loc` (format.c): infers an unspecified chroma location of
/// a subsampled format from the other format.
pub fn ff_infer_chroma_loc(src: &mut SwsFormat, dst: &mut SwsFormat) -> bool {
    let mut incomplete = false;

    incomplete |= infer_loc_ref(dst, src);
    incomplete |= infer_loc_ref(src, dst);

    incomplete
}

/// `ff_sws_chroma_pos` (format.c): wrapper around
/// `av_chroma_location_enum_to_pos()` that accounts for the per-field offset
/// introduced by interlacing.
pub fn ff_sws_chroma_pos(
    fmt: &SwsFormat,
    incomplete: &mut bool,
    out_x_pos: &mut i32,
    out_y_pos: &mut i32,
) {
    let mut chroma_loc = fmt.loc;
    let desc = fmt.desc.expect("av_pix_fmt_desc_get");
    let sub_x = desc.log2_chroma_w;
    let sub_y = desc.log2_chroma_h;
    let mut x_pos = 0;
    let mut y_pos = 0;

    // Explicitly default to center siting for compatibility with swscale
    if chroma_loc == AVCHROMA_LOC_UNSPECIFIED {
        chroma_loc = AVCHROMA_LOC_CENTER;
        *incomplete |= sub_x != 0 || sub_y != 0;
    }

    // av_chroma_location_enum_to_pos() always gives us values in the range
    // from 0 to 256, but we need to adjust this to the true value range of
    // the subsampling grid, which may be larger for h/v_sub > 1
    av_chroma_location_enum_to_pos(&mut x_pos, &mut y_pos, chroma_loc);
    x_pos *= (1 << sub_x) - 1;
    y_pos *= (1 << sub_y) - 1;

    // Fix vertical chroma position for interlaced frames
    if sub_y != 0 && fmt.interlaced {
        // When vertically subsampling, chroma samples are effectively only
        // placed next to even rows. To access them from the odd field, we
        // need to account for this shift by offsetting the distance of one
        // luma row.
        //
        // For 4x vertical subsampling (v_sub == 2), they are only placed
        // next to every *other* even row, so we need to shift by three luma
        // rows to get to the chroma sample.
        if fmt.field == FIELD_BOTTOM {
            y_pos += (256 << sub_y) - 256;
        }

        // Luma row distance is doubled for fields, so halve offsets
        y_pos >>= 1;
    }

    *out_x_pos = x_pos;
    *out_y_pos = y_pos;
}

/// `test_format_legacy` (format.c).
fn test_format_legacy(format: i32, output: bool) -> bool {
    if output {
        sws_is_supported_output(format)
    } else {
        sws_is_supported_input(format)
    }
}

/// `test_format_ops` (format.c): the ops-based backend is only compiled with
/// `CONFIG_UNSTABLE`; the default build's `#else` branch returns 0.
fn test_format_ops(_format: i32, _output: bool) -> bool {
    false
}

/// `ff_sws_test_pixfmt_backend` (format.c): statically test if a given format
/// is supported by the given set of backends.
pub fn ff_sws_test_pixfmt_backend(backends: u32, format: i32, output: bool) -> bool {
    // The only non-ops backend is the legacy backend
    let backends_ops = SWS_BACKEND_ALL ^ SWS_BACKEND_LEGACY;
    ((backends & SWS_BACKEND_LEGACY != 0) && test_format_legacy(format, output))
        || ((backends & backends_ops != 0) && test_format_ops(format, output))
}

/// `sws_test_format` (format.c).
#[inline]
#[must_use]
pub fn sws_test_format(format: i32, output: bool) -> bool {
    ff_sws_test_pixfmt_backend(SWS_BACKEND_STABLE, format, output)
}

/// `sws_test_hw_format` (format.c).
#[inline]
#[must_use]
pub fn sws_test_hw_format(format: i32) -> bool {
    format == AV_PIX_FMT_NONE
}

/// `sws_test_colorspace` (format.c).
#[inline]
#[must_use]
pub fn sws_test_colorspace(csp: i32, _output: bool) -> bool {
    matches!(
        csp,
        AVCOL_SPC_UNSPECIFIED
            | AVCOL_SPC_RGB
            | AVCOL_SPC_BT709
            | AVCOL_SPC_BT470BG
            | AVCOL_SPC_SMPTE170M
            | AVCOL_SPC_FCC
            | AVCOL_SPC_SMPTE240M
            | AVCOL_SPC_BT2020_NCL
    )
}

/// `sws_test_primaries` (format.c).
#[inline]
#[must_use]
pub fn sws_test_primaries(prim: i32, _output: bool) -> bool {
    ((prim > AVCOL_PRI_RESERVED0 && prim < AVCOL_PRI_NB)
        || (prim >= AVCOL_PRI_EXT_BASE && prim < AVCOL_PRI_EXT_NB))
        && prim != AVCOL_PRI_RESERVED
}

/// `sws_test_transfer` (format.c).
#[inline]
#[must_use]
pub fn sws_test_transfer(trc: i32, output: bool) -> bool {
    let eotf = if output {
        av_csp_itu_eotf_inv(trc)
    } else {
        av_csp_itu_eotf(trc)
    };
    trc == AVCOL_TRC_UNSPECIFIED || eotf.is_some()
}

/// `test_range` (format.c).
fn test_range(range: i32) -> bool {
    (range as u32) < AVCOL_RANGE_NB as u32
}

/// `test_loc` (format.c).
fn test_loc(loc: i32) -> bool {
    (loc as u32) < AVCHROMA_LOC_NB as u32
}

/// `ff_test_fmt` (format.c).
#[must_use]
pub fn ff_test_fmt(backends: u32, fmt: &SwsFormat, output: bool) -> bool {
    fmt.width > 0
        && fmt.height > 0
        && ff_sws_test_pixfmt_backend(backends, fmt.format, output)
        && sws_test_colorspace(fmt.csp, output)
        && sws_test_primaries(fmt.color.prim, output)
        && sws_test_transfer(fmt.color.trc, output)
        && sws_test_hw_format(fmt.hw_format)
        && test_range(fmt.range)
        && test_loc(fmt.loc)
}

/// `sws_test_frame` (format.c).
pub fn sws_test_frame(frame: &AVFrame, output: bool) -> bool {
    for field in 0..2 {
        let fmt = ff_fmt_from_frame(frame, field);
        if !ff_test_fmt(SWS_BACKEND_STABLE, &fmt, output) {
            return false;
        }
        if !fmt.interlaced {
            break;
        }
    }

    true
}

/// `sws_is_noop` (format.c).
pub fn sws_is_noop(dst: &AVFrame, src: &AVFrame) -> bool {
    for field in 0..2 {
        let mut dst_fmt = ff_fmt_from_frame(dst, field);
        let mut src_fmt = ff_fmt_from_frame(src, field);
        ff_infer_chroma_loc(&mut src_fmt, &mut dst_fmt);
        if !ff_fmt_equal(&dst_fmt, &src_fmt) {
            return false;
        }
        if !dst_fmt.interlaced {
            break;
        }
    }

    true
}

/// `SwsFrame` (format.h): a view into a single field of frame data.
///
/// Unlike `AVFrame`, this struct does NOT own any data references. All
/// buffers referenced by a `SwsFrame` are managed externally. This merely
/// represents a view into data.
///
/// Safe-Rust adaptation: the plane views are `Rc<RefCell<Vec<u8>>>` (shared,
/// interior-mutable byte buffers) instead of raw `uint8_t *data[4]`.
#[derive(Debug, Clone, Default)]
pub struct SwsFrame {
    pub data: [Option<Rc<RefCell<Vec<u8>>>>; 4],
    pub linesize: [i32; 4],
    pub width: i32,
    pub height: i32,
    pub format: i32,
    /// Number of bytes after the last pixel of each line that may be read
    /// (input frames) or written (output frames).
    pub padding: [i32; 4],
    /// Pointer to the original `AVFrame`, if there is a 1:1 correspondence.
    pub avframe: Option<AVFrame>,
}

impl SwsFrame {
    /// Borrow plane `i` immutably.
    #[must_use]
    pub fn plane(&self, i: usize) -> Option<std::cell::Ref<'_, Vec<u8>>> {
        self.data[i].as_ref().map(|p| p.borrow())
    }

    /// Borrow plane `i` mutably.
    #[must_use]
    pub fn plane_mut(&mut self, i: usize) -> Option<std::cell::RefMut<'_, Vec<u8>>> {
        self.data[i].as_ref().map(|p| p.borrow_mut())
    }
}

/// `ff_sws_frame_from_avframe` (format.c): initialize a `SwsFrame` from an
/// `AVFrame`. The plane bytes are copied into shared buffers (upstream
/// aliases the `AVFrame` data pointers).
pub fn ff_sws_frame_from_avframe(dst: &mut SwsFrame, src: &AVFrame) {
    dst.format = src.format;
    dst.width = src.width;
    dst.height = src.height;
    dst.avframe = Some(src.clone());
    for i in 0..4 {
        dst.data[i] = src
            .buf
            .get(i)
            .and_then(|b| b.as_ref())
            .map(|b| Rc::new(RefCell::new(b.as_slice().to_vec())));
        dst.linesize[i] = src.linesize[i];
        dst.padding[i] = 0;
    }
}

/// `av_frame_get_side_data` re-export (the C function is `av_frame_get_side_data`).
#[inline]
fn av_frame_get_side_data(frame: &AVFrame, type_: i32) -> Option<&AVFrameSideData> {
    rustmpeg_util::av_frame_get_side_data(frame, type_)
}

// ---------------------------------------------------------------------------
// Legacy format support table (format.c `legacy_format_entries`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct LegacyFormatEntry {
    is_supported_in: bool,
    is_supported_out: bool,
    is_supported_endianness: bool,
}

const IN_OUT: LegacyFormatEntry = LegacyFormatEntry {
    is_supported_in: true,
    is_supported_out: true,
    is_supported_endianness: false,
};
const IN_ONLY: LegacyFormatEntry = LegacyFormatEntry {
    is_supported_in: true,
    is_supported_out: false,
    is_supported_endianness: false,
};
const OUT_ONLY: LegacyFormatEntry = LegacyFormatEntry {
    is_supported_in: false,
    is_supported_out: true,
    is_supported_endianness: false,
};
const IN_OUT_ENDIAN: LegacyFormatEntry = LegacyFormatEntry {
    is_supported_in: true,
    is_supported_out: true,
    is_supported_endianness: true,
};

/// The upstream `legacy_format_entries[]` designated-initializer table,
/// keyed by the upstream descriptor name (the numeric enum values are
/// resolved through `av_pix_fmt_from_name` at first use).
const LEGACY_FORMAT_TABLE: &[(&str, LegacyFormatEntry)] = &[
    ("yuv420p", IN_OUT),
    ("yuyv422", IN_OUT),
    ("rgb24", IN_OUT),
    ("bgr24", IN_OUT),
    ("yuv422p", IN_OUT),
    ("yuv444p", IN_OUT),
    ("yuv410p", IN_OUT),
    ("yuv411p", IN_OUT),
    ("gray", IN_OUT),
    ("monow", IN_OUT),
    ("monob", IN_OUT),
    ("pal8", IN_ONLY),
    ("yuvj420p", IN_OUT),
    ("yuvj411p", IN_OUT),
    ("yuvj422p", IN_OUT),
    ("yuvj444p", IN_OUT),
    ("yvyu422", IN_OUT),
    ("uyvy422", IN_OUT),
    ("uyyvyy411", IN_ONLY),
    ("bgr8", IN_OUT),
    ("bgr4", OUT_ONLY),
    ("bgr4_byte", IN_OUT),
    ("rgb8", IN_OUT),
    ("rgb4", OUT_ONLY),
    ("rgb4_byte", IN_OUT),
    ("nv12", IN_OUT),
    ("nv21", IN_OUT),
    ("argb", IN_OUT),
    ("rgba", IN_OUT),
    ("abgr", IN_OUT),
    ("bgra", IN_OUT),
    ("0rgb", IN_OUT),
    ("rgb0", IN_OUT),
    ("0bgr", IN_OUT),
    ("bgr0", IN_OUT),
    ("gray9be", IN_OUT),
    ("gray9le", IN_OUT),
    ("gray10be", IN_OUT),
    ("gray10le", IN_OUT),
    ("gray12be", IN_OUT),
    ("gray12le", IN_OUT),
    ("gray14be", IN_OUT),
    ("gray14le", IN_OUT),
    ("gray16be", IN_OUT),
    ("gray16le", IN_OUT),
    ("yuv440p", IN_OUT),
    ("yuvj440p", IN_OUT),
    ("yuv440p10le", IN_OUT),
    ("yuv440p10be", IN_OUT),
    ("yuv440p12le", IN_OUT),
    ("yuv440p12be", IN_OUT),
    ("yuva420p", IN_OUT),
    ("yuva422p", IN_OUT),
    ("yuva444p", IN_OUT),
    ("yuva420p9be", IN_OUT),
    ("yuva420p9le", IN_OUT),
    ("yuva422p9be", IN_OUT),
    ("yuva422p9le", IN_OUT),
    ("yuva444p9be", IN_OUT),
    ("yuva444p9le", IN_OUT),
    ("yuva420p10be", IN_OUT),
    ("yuva420p10le", IN_OUT),
    ("yuva422p10be", IN_OUT),
    ("yuva422p10le", IN_OUT),
    ("yuva444p10be", IN_OUT),
    ("yuva444p10le", IN_OUT),
    ("yuva420p16be", IN_OUT),
    ("yuva420p16le", IN_OUT),
    ("yuva422p16be", IN_OUT),
    ("yuva422p16le", IN_OUT),
    ("yuva444p16be", IN_OUT),
    ("yuva444p16le", IN_OUT),
    ("rgb48be", IN_OUT),
    ("rgb48le", IN_OUT),
    ("rgba64be", IN_OUT_ENDIAN),
    ("rgba64le", IN_OUT_ENDIAN),
    ("rgb565be", IN_OUT),
    ("rgb565le", IN_OUT),
    ("rgb555be", IN_OUT),
    ("rgb555le", IN_OUT),
    ("bgr565be", IN_OUT),
    ("bgr565le", IN_OUT),
    ("bgr555be", IN_OUT),
    ("bgr555le", IN_OUT),
    ("yuv420p16le", IN_OUT),
    ("yuv420p16be", IN_OUT),
    ("yuv422p16le", IN_OUT),
    ("yuv422p16be", IN_OUT),
    ("yuv444p16le", IN_OUT),
    ("yuv444p16be", IN_OUT),
    ("rgb444le", IN_OUT),
    ("rgb444be", IN_OUT),
    ("bgr444le", IN_OUT),
    ("bgr444be", IN_OUT),
    ("ya8", IN_OUT),
    ("ya16be", IN_OUT),
    ("ya16le", IN_OUT),
    ("bgr48be", IN_OUT),
    ("bgr48le", IN_OUT),
    ("bgra64be", IN_OUT_ENDIAN),
    ("bgra64le", IN_OUT_ENDIAN),
    ("yuv420p9be", IN_OUT),
    ("yuv420p9le", IN_OUT),
    ("yuv420p10be", IN_OUT),
    ("yuv420p10le", IN_OUT),
    ("yuv420p12be", IN_OUT),
    ("yuv420p12le", IN_OUT),
    ("yuv420p14be", IN_OUT),
    ("yuv420p14le", IN_OUT),
    ("yuv422p9be", IN_OUT),
    ("yuv422p9le", IN_OUT),
    ("yuv422p10be", IN_OUT),
    ("yuv422p10le", IN_OUT),
    ("yuv422p12be", IN_OUT),
    ("yuv422p12le", IN_OUT),
    ("yuv422p14be", IN_OUT),
    ("yuv422p14le", IN_OUT),
    ("yuv444p9be", IN_OUT),
    ("yuv444p9le", IN_OUT),
    ("yuv444p10be", IN_OUT),
    ("yuv444p10le", IN_OUT),
    ("yuv444p12be", IN_OUT),
    ("yuv444p12le", IN_OUT),
    ("yuv444p14be", IN_OUT),
    ("yuv444p14le", IN_OUT),
    ("yuv444p10msbbe", IN_OUT),
    ("yuv444p10msble", IN_OUT),
    ("yuv444p12msbbe", IN_OUT),
    ("yuv444p12msble", IN_OUT),
    ("gbrp", IN_OUT),
    ("gbrp9le", IN_OUT),
    ("gbrp9be", IN_OUT),
    ("gbrp10le", IN_OUT),
    ("gbrp10be", IN_OUT),
    ("gbrap10le", IN_OUT),
    ("gbrap10be", IN_OUT),
    ("gbrp10msble", IN_OUT),
    ("gbrp10msbbe", IN_OUT),
    ("gbrp12le", IN_OUT),
    ("gbrp12be", IN_OUT),
    ("gbrp12msble", IN_OUT),
    ("gbrp12msbbe", IN_OUT),
    ("gbrap12le", IN_OUT),
    ("gbrap12be", IN_OUT),
    ("gbrp14le", IN_OUT),
    ("gbrp14be", IN_OUT),
    ("gbrap14le", IN_OUT),
    ("gbrap14be", IN_OUT),
    ("gbrp16le", IN_OUT),
    ("gbrp16be", IN_OUT),
    ("gbrpf32le", IN_OUT),
    ("gbrpf32be", IN_OUT),
    ("gbrapf32le", IN_OUT),
    ("gbrapf32be", IN_OUT),
    ("gbrpf16le", IN_ONLY),
    ("gbrpf16be", IN_ONLY),
    ("gbrapf16le", IN_ONLY),
    ("gbrapf16be", IN_ONLY),
    ("gbrap", IN_OUT),
    ("gbrap16le", IN_OUT),
    ("gbrap16be", IN_OUT),
    ("bayer_bggr8", IN_ONLY),
    ("bayer_rggb8", IN_ONLY),
    ("bayer_gbrg8", IN_ONLY),
    ("bayer_grbg8", IN_ONLY),
    ("bayer_bggr16le", IN_ONLY),
    ("bayer_bggr16be", IN_ONLY),
    ("bayer_rggb16le", IN_ONLY),
    ("bayer_rggb16be", IN_ONLY),
    ("bayer_gbrg16le", IN_ONLY),
    ("bayer_gbrg16be", IN_ONLY),
    ("bayer_grbg16le", IN_ONLY),
    ("bayer_grbg16be", IN_ONLY),
    ("xyz12be", IN_OUT_ENDIAN),
    ("xyz12le", IN_OUT_ENDIAN),
    ("ayuv64le", IN_OUT),
    ("ayuv64be", IN_OUT),
    ("p010le", IN_OUT),
    ("p010be", IN_OUT),
    ("p012le", IN_OUT),
    ("p012be", IN_OUT),
    ("p016le", IN_OUT),
    ("p016be", IN_OUT),
    ("grayf32le", IN_OUT),
    ("grayf32be", IN_OUT),
    ("grayf16le", IN_ONLY),
    ("grayf16be", IN_ONLY),
    ("yaf32le", IN_ONLY),
    ("yaf32be", IN_ONLY),
    ("yaf16le", IN_ONLY),
    ("yaf16be", IN_ONLY),
    ("yuva422p12be", IN_OUT),
    ("yuva422p12le", IN_OUT),
    ("yuva444p12be", IN_OUT),
    ("yuva444p12le", IN_OUT),
    ("nv24", IN_OUT),
    ("nv42", IN_OUT),
    ("y210le", IN_OUT),
    ("y212le", IN_OUT),
    ("y216le", IN_OUT),
    ("x2rgb10le", IN_OUT),
    ("x2bgr10le", IN_OUT),
    ("nv20be", IN_OUT),
    ("nv20le", IN_OUT),
    ("p210be", IN_OUT),
    ("p210le", IN_OUT),
    ("p212be", IN_OUT),
    ("p212le", IN_OUT),
    ("p410be", IN_OUT),
    ("p410le", IN_OUT),
    ("p412be", IN_OUT),
    ("p412le", IN_OUT),
    ("p216be", IN_OUT),
    ("p216le", IN_OUT),
    ("p416be", IN_OUT),
    ("p416le", IN_OUT),
    ("nv16", IN_OUT),
    ("vuya", IN_OUT),
    ("vuyx", IN_OUT),
    ("rgbaf16be", IN_ONLY),
    ("rgbaf16le", IN_ONLY),
    ("rgbf16be", IN_ONLY),
    ("rgbf16le", IN_ONLY),
    ("rgbf32be", IN_ONLY),
    ("rgbf32le", IN_ONLY),
    ("xv30le", IN_OUT),
    ("xv36le", IN_OUT),
    ("xv36be", IN_OUT),
    ("xv48le", IN_OUT),
    ("xv48be", IN_OUT),
    ("ayuv", IN_OUT),
    ("uyva", IN_OUT),
    ("vyu444", IN_OUT),
    ("v30xle", IN_OUT),
];

static LEGACY_FORMATS: LazyLock<HashMap<i32, LegacyFormatEntry>> = LazyLock::new(|| {
    let mut map = HashMap::new();
    for (name, entry) in LEGACY_FORMAT_TABLE {
        let fmt = av_pix_fmt_from_name(name)
            .unwrap_or_else(|| panic!("legacy format table: unknown pixel format {name}"));
        map.insert(fmt, *entry);
    }
    map
});

/// `sws_isSupportedInput` (format.c).
#[inline]
#[must_use]
pub fn sws_is_supported_input(pix_fmt: i32) -> bool {
    LEGACY_FORMATS
        .get(&pix_fmt)
        .map(|e| e.is_supported_in)
        .unwrap_or(false)
}

/// `sws_isSupportedOutput` (format.c).
#[inline]
#[must_use]
pub fn sws_is_supported_output(pix_fmt: i32) -> bool {
    LEGACY_FORMATS
        .get(&pix_fmt)
        .map(|e| e.is_supported_out)
        .unwrap_or(false)
}

/// `sws_isSupportedEndiannessConversion` (format.c).
#[inline]
#[must_use]
pub fn sws_is_supported_endianness_conversion(pix_fmt: i32) -> bool {
    LEGACY_FORMATS
        .get(&pix_fmt)
        .map(|e| e.is_supported_endianness)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fmt::AV_PIX_FMT_BAYER_BGGR8;
    use rustmpeg_util::csp::{
        av_csp_primaries_desc_from_id, AVCOL_PRI_BT709, AVCOL_PRI_SMPTE170M,
        AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_BT709, AVCOL_SPC_NB, AVCOL_SPC_RGB,
        AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_BT709, AVCOL_TRC_NB, AVCOL_TRC_SMPTE2084,
        AVCOL_TRC_UNSPECIFIED,
    };
    use rustmpeg_util::pixfmt::{
        av_pix_fmt_from_name, AV_PIX_FMT_GRAY8, AV_PIX_FMT_MONOBLACK, AV_PIX_FMT_MONOWHITE,
        AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUVJ420P,
        AV_PIX_FMT_YUVA420P,
    };

    #[test]
    fn q_helpers() {
        let a = AVRational::new(1, 2);
        let b = AVRational::new(2, 4);
        let nan = AVRational::new(0, 0);
        assert!(ff_q_equal(a, b));
        assert!(ff_q_equal(nan, nan));
        assert!(!ff_q_equal(a, nan));
        assert!(ff_q_isnan(nan));
        assert!(!ff_q_isnan(a));
    }

    #[test]
    fn legacy_support_table_spot_checks() {
        // Upstream table values (format.c lines 51-284).
        assert!(sws_is_supported_input(AV_PIX_FMT_YUV420P));
        assert!(sws_is_supported_output(AV_PIX_FMT_YUV420P));
        assert!(sws_is_supported_input(AV_PIX_FMT_PAL8));
        assert!(!sws_is_supported_output(AV_PIX_FMT_PAL8));
        assert!(sws_is_supported_input(AV_PIX_FMT_RGB24));
        assert!(sws_is_supported_output(AV_PIX_FMT_RGB24));
        assert!(sws_is_supported_input(AV_PIX_FMT_BAYER_BGGR8));
        assert!(!sws_is_supported_output(AV_PIX_FMT_BAYER_BGGR8));
        assert!(sws_is_supported_input(AV_PIX_FMT_MONOWHITE));
        assert!(sws_is_supported_output(AV_PIX_FMT_MONOWHITE));
        assert!(sws_is_supported_input(AV_PIX_FMT_MONOBLACK));
        assert!(sws_is_supported_output(AV_PIX_FMT_MONOBLACK));
        assert!(sws_is_supported_input(AV_PIX_FMT_YUVJ420P));
        assert!(sws_is_supported_output(AV_PIX_FMT_YUVJ420P));
        // Unknown / negative formats are unsupported.
        assert!(!sws_is_supported_input(AV_PIX_FMT_NONE));
        assert!(!sws_is_supported_output(AV_PIX_FMT_NONE));
        assert!(!sws_is_supported_input(-1));
        // Endianness conversion is only advertised for the 64-bit RGB and
        // XYZ12 families.
        assert!(sws_is_supported_endianness_conversion(
            av_pix_fmt_from_name("rgba64le").unwrap()
        ));
        assert!(sws_is_supported_endianness_conversion(
            av_pix_fmt_from_name("xyz12be").unwrap()
        ));
        assert!(!sws_is_supported_endianness_conversion(AV_PIX_FMT_YUV420P));
        // The table resolves every entry.
        assert_eq!(LEGACY_FORMATS.len(), LEGACY_FORMAT_TABLE.len());
    }

    #[test]
    fn sanitize_fmt_rgb_gray_xyz() {
        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_RGB24, &mut fmt);
        assert_eq!(fmt.csp, AVCOL_SPC_RGB);
        assert_eq!(fmt.range, AVCOL_RANGE_JPEG);
        assert_eq!(fmt.loc, AVCHROMA_LOC_UNSPECIFIED);

        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_GRAY8, &mut fmt);
        assert_eq!(fmt.csp, AVCOL_SPC_UNSPECIFIED);
        assert_eq!(fmt.range, AVCOL_RANGE_JPEG);
        assert_eq!(fmt.color.prim, AVCOL_PRI_UNSPECIFIED);

        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(av_pix_fmt_from_name("grayf32le").unwrap(), &mut fmt);
        assert_eq!(fmt.range, AVCOL_RANGE_UNSPECIFIED);

        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(av_pix_fmt_from_name("xyz12le").unwrap(), &mut fmt);
        assert_eq!(fmt.csp, AVCOL_SPC_UNSPECIFIED);
        assert_eq!(fmt.color.prim, AVCOL_PRI_BT709);
        assert_eq!(fmt.color.trc, rustmpeg_util::csp::AVCOL_TRC_SMPTE428);

        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUVJ420P, &mut fmt);
        assert_eq!(fmt.range, AVCOL_RANGE_JPEG);
    }

    #[test]
    fn fmt_from_pixfmt_defaults() {
        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut fmt);
        assert_eq!(fmt.format, AV_PIX_FMT_YUV420P);
        assert_eq!(fmt.width, 0);
        assert_eq!(fmt.height, 0);
        assert!(fmt.desc.is_some());
        assert_eq!(fmt.color.prim, AVCOL_PRI_UNSPECIFIED);
        assert_eq!(fmt.color.trc, AVCOL_TRC_UNSPECIFIED);
        // Plain YUV is not sanitized: the range stays unspecified.
        assert_eq!(fmt.range, AVCOL_RANGE_UNSPECIFIED);
        assert_eq!(fmt.csp, AVCOL_SPC_UNSPECIFIED);
        assert_eq!(fmt.loc, AVCHROMA_LOC_UNSPECIFIED);
    }

    #[test]
    fn fmt_equal_and_align() {
        let mut a = SwsFormat::default();
        let mut b = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut a);
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut b);
        assert!(ff_fmt_equal(&a, &b));
        b.width = 1;
        assert!(!ff_fmt_equal(&a, &b));

        assert_eq!(ff_fmt_align(AV_PIX_FMT_YUV420P), 2);
        assert_eq!(ff_fmt_align(AV_PIX_FMT_RGB24), 1);
        assert_eq!(ff_fmt_align(AV_PIX_FMT_BAYER_BGGR8), 2);
    }

    #[test]
    fn color_helpers() {
        let gamut = av_csp_primaries_desc_from_id(AVCOL_PRI_BT709)
            .unwrap()
            .prim;
        let c = SwsColor {
            prim: AVCOL_PRI_BT709,
            trc: AVCOL_TRC_BT709,
            gamut,
            min_luma: AVRational::new(0, 1),
            max_luma: AVRational::new(203, 1),
            ..Default::default()
        };
        let mut d = c;
        assert!(ff_color_equal(&c, &d));
        d.frame_peak = AVRational::new(1, 1);
        assert!(ff_color_equal(&c, &d)); // per-frame data ignored
        d.prim = AVCOL_PRI_SMPTE170M;
        assert!(!ff_color_equal(&c, &d));

        let mut src = SwsColor {
            prim: AVCOL_PRI_UNSPECIFIED,
            trc: AVCOL_TRC_UNSPECIFIED,
            ..Default::default()
        };
        let mut dst = c;
        assert!(ff_infer_colors(&mut src, &mut dst));
        assert_eq!(src.prim, AVCOL_PRI_BT709);
        assert_eq!(src.trc, AVCOL_TRC_BT709);
        assert!(!ff_infer_colors(&mut src, &mut dst));
    }

    #[test]
    fn chroma_loc_inference() {
        let mut src = SwsFormat::default();
        let mut dst = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut src);
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut dst);
        dst.loc = AVCHROMA_LOC_CENTER;
        assert!(ff_infer_chroma_loc(&mut src, &mut dst));
        assert_eq!(src.loc, AVCHROMA_LOC_CENTER);
        assert!(!ff_infer_chroma_loc(&mut src, &mut dst));

        // Unspecified location on a non-subsampled format is not inferred.
        let mut src = SwsFormat::default();
        let mut dst = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_RGB24, &mut src);
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut dst);
        dst.loc = AVCHROMA_LOC_CENTER;
        assert!(!ff_infer_chroma_loc(&mut src, &mut dst));
    }

    #[test]
    fn chroma_pos_values() {
        let mut incomplete = false;
        let mut x = -1;
        let mut y = -1;
        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut fmt);
        ff_sws_chroma_pos(&fmt, &mut incomplete, &mut x, &mut y);
        assert!(incomplete);
        assert_eq!((x, y), (128, 128));

        // Left-sited 4:2:0.
        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut fmt);
        fmt.loc = AVCHROMA_LOC_LEFT;
        let mut incomplete = false;
        ff_sws_chroma_pos(&fmt, &mut incomplete, &mut x, &mut y);
        assert!(!incomplete);
        assert_eq!((x, y), (0, 128));

        // Interlaced bottom field: y offset shifts by (256 << 1) - 256 = 256,
        // then halves to (128 + 256) >> 1 = 192.
        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut fmt);
        fmt.interlaced = true;
        fmt.field = FIELD_BOTTOM;
        let mut incomplete = false;
        ff_sws_chroma_pos(&fmt, &mut incomplete, &mut x, &mut y);
        assert_eq!((x, y), (128, 192));
    }

    #[test]
    fn test_fmt_predicates() {
        let mut fmt = SwsFormat::default();
        ff_fmt_from_pixfmt(AV_PIX_FMT_YUV420P, &mut fmt);
        fmt.width = 4;
        fmt.height = 4;
        assert!(ff_test_fmt(SWS_BACKEND_STABLE, &fmt, false));
        assert!(ff_test_fmt(SWS_BACKEND_STABLE, &fmt, true));
        assert!(sws_test_format(AV_PIX_FMT_YUV420P, false));
        assert!(sws_test_format(AV_PIX_FMT_YUV420P, true));
        assert!(!sws_test_format(AV_PIX_FMT_NONE, false));
        assert!(sws_test_hw_format(AV_PIX_FMT_NONE));
        assert!(!sws_test_hw_format(AV_PIX_FMT_YUV420P));
        assert!(sws_test_colorspace(AVCOL_SPC_BT709, false));
        assert!(!sws_test_colorspace(AVCOL_SPC_NB, false));
        assert!(sws_test_primaries(AVCOL_PRI_BT709, false));
        assert!(!sws_test_primaries(AVCOL_PRI_RESERVED, false));
        assert!(sws_test_transfer(AVCOL_TRC_UNSPECIFIED, false));
        assert!(sws_test_transfer(AVCOL_TRC_BT709, false));
        // PQ has both EOTF and inverse EOTF functions.
        assert!(sws_test_transfer(AVCOL_TRC_SMPTE2084, false));
        assert!(sws_test_transfer(AVCOL_TRC_SMPTE2084, true));
        assert!(!sws_test_transfer(AVCOL_TRC_NB, false));
    }

    #[test]
    fn frame_from_avframe_and_noop() {
        let mut src = AVFrame::new();
        src.width = 4;
        src.height = 4;
        src.format = AV_PIX_FMT_YUV420P;
        src.color_range = AVCOL_RANGE_JPEG;
        src.colorspace = AVCOL_SPC_BT709;
        src.color_primaries = AVCOL_PRI_BT709;
        src.color_trc = AVCOL_TRC_BT709;
        let frame = ff_sws_frame_from_avframe_default(&src);
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 4);
        assert_eq!(frame.format, AV_PIX_FMT_YUV420P);
        assert!(frame.avframe.is_some());

        let mut dst = src.clone();
        assert!(sws_is_noop(&dst, &src));
        dst.width = 8;
        assert!(!sws_is_noop(&dst, &src));

        // Interlaced frames are compared field by field.
        let mut src2 = src.clone();
        src2.flags |= AV_FRAME_FLAG_INTERLACED;
        let mut dst2 = src2.clone();
        assert!(sws_is_noop(&dst2, &src2));
        dst2.height = 2;
        assert!(!sws_is_noop(&dst2, &src2));
    }

    fn ff_sws_frame_from_avframe_default(src: &AVFrame) -> SwsFrame {
        let mut f = SwsFrame::default();
        ff_sws_frame_from_avframe(&mut f, src);
        f
    }

    #[test]
    fn sws_test_frame_interlaced() {
        let mut src = AVFrame::new();
        src.width = 4;
        src.height = 4;
        src.format = AV_PIX_FMT_YUV420P;
        assert!(sws_test_frame(&src, false));
        assert!(sws_test_frame(&src, true));
        // A format with a descriptor but no legacy support is rejected.
        src.format = crate::fmt::AV_PIX_FMT_GBRAP32LE;
        assert!(!sws_test_frame(&src, false));
    }

    #[test]
    fn fmt_from_frame_metadata() {
        let mut src = AVFrame::new();
        src.width = 4;
        src.height = 4;
        src.format = AV_PIX_FMT_YUVA420P;
        src.color_primaries = AVCOL_PRI_BT709;
        src.color_trc = AVCOL_TRC_SMPTE2084;
        let fmt = ff_fmt_from_frame(&src, FIELD_TOP);
        assert_eq!(fmt.color.max_luma, AVRational::new(10000, 1));
        assert_eq!(fmt.color.min_luma, AVRational::new(0, 1));
        assert_eq!(fmt.color.prim, AVCOL_PRI_BT709);
        assert_eq!(fmt.color.gamut, av_csp_primaries_desc_from_id(AVCOL_PRI_BT709).unwrap().prim);

        // Interlaced: height halves (top field) and the flag is set.
        let mut src = AVFrame::new();
        src.width = 4;
        src.height = 8;
        src.format = AV_PIX_FMT_YUV420P;
        src.flags |= AV_FRAME_FLAG_INTERLACED;
        let top = ff_fmt_from_frame(&src, FIELD_TOP);
        let bot = ff_fmt_from_frame(&src, FIELD_BOTTOM);
        assert!(top.interlaced);
        assert_eq!(top.height, 4);
        assert_eq!(top.field, FIELD_TOP);
        assert_eq!(bot.height, 4);
        assert_eq!(bot.field, FIELD_BOTTOM);
    }
}