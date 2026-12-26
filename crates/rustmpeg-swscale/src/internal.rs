//! Port of the internal type definitions of `libswscale/swscale_internal.h`
//! and the public `SwsContext` layout of `libswscale/swscale.h`
//! (FFmpeg release/9.1).
//!
//! Only the parts needed by the graph backend (`graph.rs`) and the format
//! description (`format.rs`) are ported: the `SwsContext` option struct, the
//! `SwsInternal` state subset, the `Range`/`RangeList` slice-range helpers,
//! the `SwsColorMap`/`SwsLut3D` gamut-mapping types and the
//! `ff_sws_color_map_noop` / `ff_prim_superset` predicates.
//!
//! Safe-Rust adaptations:
//! * Function-pointer fields of `SwsInternal` (convert_unscaled, the yuv2*
//!   writers, the hscale/vscale kernels, ...) are not ported; the graph
//!   backend drives the crate's existing `Sws` conversion engine instead.
//! * `SwsInternal.parent` / `slice_ctx` / `cascaded_context` are omitted: the
//!   graph runs single-threaded (`num_threads == 1`), so no slice or cascaded
//!   sub-contexts are ever created.
//! * `SwsLut3D` keeps the map/dynamic metadata but not the LUT arrays; the
//!   gamut/tone-mapping LUT generation (`cms.c`/`lut3d.c`) is not ported and
//!   non-trivial color maps return `AVERROR(ENOTSUP)`.

use rustmpeg_util::csp::{AVCIExy, AVPrimaryCoefficients};
use rustmpeg_util::rational::{av_mul_q, av_sub_q, AVRational};

use crate::format::{ff_prim_equal, SwsColor, SWS_BACKEND_STABLE};

/// Literal `av_cmp_q` (libavutil/rational.c).
///
/// `rustmpeg-util`'s port deviates from upstream for the NaN case: for
/// `(0,0)` vs `(0,0)` upstream returns 0 (the `a.num==0 && b.num==0`
/// branch) while the shared port returns `i32::MIN`.  The gamut-mapping
/// no-op predicate compares `min_luma`/`max_luma` rationals that are
/// `(0,0)` (NaN) for pixfmt-derived formats, so the exact C semantics are
/// required here.
#[inline]
fn av_cmp_q_c(a: AVRational, b: AVRational) -> i32 {
    let tmp: i64 = a.num as i64 * b.den as i64 - b.num as i64 * a.den as i64;
    if tmp != 0 {
        (((tmp ^ a.den as i64 ^ b.den as i64) >> 63) | 1) as i32
    } else if b.den != 0 && a.den != 0 {
        0
    } else if a.num == 0 && b.num == 0 {
        0
    } else if a.num != 0 {
        1
    } else {
        -1
    }
}

/// `SWS_NUM_SCALER_PARAMS` (swscale.h).
pub const SWS_NUM_SCALER_PARAMS: usize = 2;

/// `SWS_MAX_THREADS` (swscale_internal.h): sanity clamp.
pub const SWS_MAX_THREADS: i32 = 8192;

/// `SwsDither` (swscale.h).
pub const SWS_DITHER_NONE: i32 = 0;
pub const SWS_DITHER_AUTO: i32 = 1;
pub const SWS_DITHER_BAYER: i32 = 2;
pub const SWS_DITHER_ED: i32 = 3;
pub const SWS_DITHER_A_DITHER: i32 = 4;
pub const SWS_DITHER_X_DITHER: i32 = 5;
pub const SWS_DITHER_NB: i32 = 6;

/// `SwsAlphaBlend` (swscale.h).
pub const SWS_ALPHA_BLEND_NONE: i32 = 0;
pub const SWS_ALPHA_BLEND_UNIFORM: i32 = 1;
pub const SWS_ALPHA_BLEND_CHECKERBOARD: i32 = 2;
pub const SWS_ALPHA_BLEND_NB: i32 = 3;

/// `SwsIntent` (swscale.h).
pub const SWS_INTENT_PERCEPTUAL: i32 = 0;
pub const SWS_INTENT_RELATIVE_COLORIMETRIC: i32 = 1;
pub const SWS_INTENT_SATURATION: i32 = 2;
pub const SWS_INTENT_ABSOLUTE_COLORIMETRIC: i32 = 3;
pub const SWS_INTENT_NB: i32 = 4;

/// `SwsScaler` (swscale.h).
pub const SWS_SCALE_AUTO: i32 = 0;
pub const SWS_SCALE_BILINEAR: i32 = 1;
pub const SWS_SCALE_BICUBIC: i32 = 2;
pub const SWS_SCALE_POINT: i32 = 3;
pub const SWS_SCALE_AREA: i32 = 4;
pub const SWS_SCALE_GAUSSIAN: i32 = 5;
pub const SWS_SCALE_SINC: i32 = 6;
pub const SWS_SCALE_LANCZOS: i32 = 7;
pub const SWS_SCALE_SPLINE: i32 = 8;
pub const SWS_SCALE_NB: i32 = 9;

/// `SwsContext` (swscale.h): the main external API structure. New fields can
/// be added to the end with minor version bumps.
///
/// `PartialEq`/`Eq` are implemented manually: `scaler_params` is `[f64; 2]`,
/// which does not implement `Eq`.
#[derive(Debug, Clone, Copy)]
pub struct SwsContext {
    /// Bitmask of `SWS_*`. See `SwsFlags` for details.
    pub flags: u32,
    /// Extra parameters for fine-tuning certain scalers.
    pub scaler_params: [f64; SWS_NUM_SCALER_PARAMS],
    /// How many threads to use for processing, or 0 for automatic selection.
    pub threads: i32,
    /// Dither mode.
    pub dither: i32,
    /// Alpha blending mode.
    pub alpha_blend: i32,
    /// Use gamma correct scaling.
    pub gamma_flag: i32,
    /// Deprecated frame property overrides, for the legacy API only.
    pub src_w: i32,
    pub src_h: i32,
    pub dst_w: i32,
    pub dst_h: i32,
    pub src_format: i32,
    pub dst_format: i32,
    /// Source is full range.
    pub src_range: i32,
    /// Destination is full range.
    pub dst_range: i32,
    /// Source vertical chroma position in luma grid / 256.
    pub src_v_chr_pos: i32,
    /// Source horizontal chroma position.
    pub src_h_chr_pos: i32,
    /// Destination vertical chroma position.
    pub dst_v_chr_pos: i32,
    /// Destination horizontal chroma position.
    pub dst_h_chr_pos: i32,
    /// Desired ICC intent for color space conversions.
    pub intent: i32,
    /// Scaling filter. Overrides the filter implied by `flags`.
    pub scaler: i32,
    /// Scaler used specifically for up/downsampling subsampled (chroma) planes.
    pub scaler_sub: i32,
    /// Bitmask of `SWS_BACKEND_*`. If non-zero, restricts the available
    /// backends to the specified set.
    pub backends: u32,
}

impl Default for SwsContext {
    fn default() -> Self {
        Self {
            flags: 0,
            scaler_params: [0.0; SWS_NUM_SCALER_PARAMS],
            threads: 0,
            dither: SWS_DITHER_AUTO,
            alpha_blend: SWS_ALPHA_BLEND_NONE,
            gamma_flag: 0,
            src_w: 0,
            src_h: 0,
            dst_w: 0,
            dst_h: 0,
            src_format: -1,
            dst_format: -1,
            src_range: 0,
            dst_range: 0,
            src_v_chr_pos: -513,
            src_h_chr_pos: -513,
            dst_v_chr_pos: -513,
            dst_h_chr_pos: -513,
            intent: SWS_INTENT_PERCEPTUAL,
            scaler: SWS_SCALE_AUTO,
            scaler_sub: SWS_SCALE_AUTO,
            backends: 0,
        }
    }
}

impl PartialEq for SwsContext {
    fn eq(&self, other: &Self) -> bool {
        self.flags == other.flags
            && self.scaler_params == other.scaler_params
            && self.threads == other.threads
            && self.dither == other.dither
            && self.alpha_blend == other.alpha_blend
            && self.gamma_flag == other.gamma_flag
            && self.src_w == other.src_w
            && self.src_h == other.src_h
            && self.dst_w == other.dst_w
            && self.dst_h == other.dst_h
            && self.src_format == other.src_format
            && self.dst_format == other.dst_format
            && self.src_range == other.src_range
            && self.dst_range == other.dst_range
            && self.src_v_chr_pos == other.src_v_chr_pos
            && self.src_h_chr_pos == other.src_h_chr_pos
            && self.dst_v_chr_pos == other.dst_v_chr_pos
            && self.dst_h_chr_pos == other.dst_h_chr_pos
            && self.intent == other.intent
            && self.scaler == other.scaler
            && self.scaler_sub == other.scaler_sub
            && self.backends == other.backends
    }
}

impl Eq for SwsContext {}

/// `ff_sws_enabled_backends` (swscale_internal.h / utils.c): the backends
/// enabled for `ctx`. A zero `backends` field selects the default set
/// (`SWS_BACKEND_STABLE` without `SWS_UNSTABLE`).
#[inline]
#[must_use]
pub fn ff_sws_enabled_backends(ctx: &SwsContext) -> u32 {
    if ctx.backends != 0 {
        ctx.backends
    } else if ctx.flags & (crate::scale::SWS_UNSTABLE as u32) != 0 {
        crate::format::SWS_BACKEND_ALL
    } else {
        SWS_BACKEND_STABLE
    }
}

/// `Range` (swscale_internal.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Range {
    pub start: u32,
    pub len: u32,
}

/// `RangeList` (swscale_internal.h).
#[derive(Debug, Clone, Default)]
pub struct RangeList {
    pub ranges: Vec<Range>,
    pub nb_ranges: u32,
    pub ranges_allocated: i32,
}

/// `ff_range_add` (utils.c): add a range to a `RangeList`, merging adjacent
/// ranges. Returns 0 or a negative error code.
pub fn ff_range_add(rl: &mut RangeList, start: u32, len: u32) -> i32 {
    // find the first existing range after the new one
    let mut idx = 0usize;
    while idx < rl.nb_ranges as usize {
        if rl.ranges[idx].start > start {
            break;
        }
        idx += 1;
    }

    // check for overlap
    if idx > 0 {
        let prev = rl.ranges[idx - 1];
        if prev.start.wrapping_add(prev.len) > start {
            return -22; // AVERROR(EINVAL)
        }
    }
    if idx < rl.nb_ranges as usize {
        let next = rl.ranges[idx];
        if start.wrapping_add(len) > next.start {
            return -22; // AVERROR(EINVAL)
        }
    }

    rl.ranges.insert(idx, Range { start, len });
    rl.nb_ranges += 1;
    rl.ranges_allocated = rl.nb_ranges as i32;

    // merge ranges
    let mut idx = idx as u32;
    if idx > 0 {
        let prev = rl.ranges[idx as usize - 1];
        let cur = rl.ranges[idx as usize];
        if prev.start.wrapping_add(prev.len) == cur.start {
            rl.ranges[idx as usize - 1].len = prev.len.wrapping_add(cur.len);
            rl.ranges.remove(idx as usize);
            rl.nb_ranges -= 1;
            idx -= 1;
        }
    }
    if idx < rl.nb_ranges - 1 {
        let cur = rl.ranges[idx as usize];
        let next = rl.ranges[idx as usize + 1];
        if cur.start.wrapping_add(cur.len) == next.start {
            rl.ranges[idx as usize].len = cur.len.wrapping_add(next.len);
            rl.ranges.remove(idx as usize + 1);
            rl.nb_ranges -= 1;
        }
    }

    0
}

/// `SwsInternal` (swscale_internal.h): the internal scaling context.
///
/// This port keeps the state the graph backend reads/writes; the function
/// pointer fields are replaced by the crate's `Sws` engine.
#[derive(Debug, Clone)]
pub struct SwsInternal {
    /// Currently active user-facing options (also contains the AVClass).
    pub opts: SwsContext,
    /// The crate's conversion engine (the legacy `ff_swscale` /
    /// `convert_unscaled` replacement).
    pub engine: Option<crate::sws::Sws>,
    /// `dst_slice_align`.
    pub dst_slice_align: u32,
    /// `src0Alpha`.
    pub src0_alpha: bool,
    /// `dst0Alpha`.
    pub dst0_alpha: bool,
    /// `srcXYZ`.
    pub src_xyz: bool,
    /// `dstXYZ`.
    pub dst_xyz: bool,
    /// Whether `convert_unscaled` is set.
    pub convert_unscaled: bool,
    /// `srcColorspaceTable`.
    pub src_colorspace_table: [i32; 4],
    /// `dstColorspaceTable`.
    pub dst_colorspace_table: [i32; 4],
    /// `dither_error` (error-diffusion state, per plane).
    pub dither_error: [Vec<i32>; 4],
    /// `pal_yuv`.
    pub pal_yuv: [u32; 256],
    /// `pal_rgb`.
    pub pal_rgb: [u32; 256],
    /// `is_legacy_init`.
    pub is_legacy_init: bool,
}

impl Default for SwsInternal {
    fn default() -> Self {
        Self {
            opts: SwsContext::default(),
            engine: None,
            dst_slice_align: 1,
            src0_alpha: false,
            dst0_alpha: false,
            src_xyz: false,
            dst_xyz: false,
            convert_unscaled: false,
            src_colorspace_table: [0; 4],
            dst_colorspace_table: [0; 4],
            dither_error: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            pal_yuv: [0; 256],
            pal_rgb: [0; 256],
            is_legacy_init: true,
        }
    }
}

/// `SwsColorMap` (cms.h): a color mapping operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SwsColorMap {
    pub src: SwsColor,
    pub dst: SwsColor,
    pub intent: i32,
}

/// `SwsLut3D` (lut3d.h): the gamut-mapping 3DLUT state.
///
/// Only the map/dynamic metadata is kept; the LUT arrays are not ported
/// (gamut/tone mapping returns `AVERROR(ENOTSUP)`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwsLut3D {
    pub map: SwsColorMap,
    pub dynamic: bool,
}

/// `INPUT_LUT_BITS` / `INPUT_LUT_SIZE` (lut3d.h).
pub const INPUT_LUT_BITS: u32 = 6;
pub const INPUT_LUT_SIZE: usize = (1 << INPUT_LUT_BITS) + 1;
/// `TONE_LUT_BITS` / `TONE_LUT_SIZE` (lut3d.h).
pub const TONE_LUT_BITS: u32 = 8;
pub const TONE_LUT_SIZE: usize = (1 << TONE_LUT_BITS) + 1;
/// `OUTPUT_LUT_BITS_I` / `OUTPUT_LUT_BITS_PT` (lut3d.h).
pub const OUTPUT_LUT_BITS_I: u32 = 6;
pub const OUTPUT_LUT_BITS_PT: u32 = 7;
pub const OUTPUT_LUT_SIZE_I: usize = (1 << OUTPUT_LUT_BITS_I) + 1;
pub const OUTPUT_LUT_SIZE_PT: usize = (1 << OUTPUT_LUT_BITS_PT) + 1;

/// `test_point_line` (csputils.c): test the sign of `p` relative to the line
/// `ab` (barycentric coordinates).
fn test_point_line(p: AVCIExy, a: AVCIExy, b: AVCIExy) -> i32 {
    av_cmp_q_c(
        av_mul_q(av_sub_q(p.x, b.x), av_sub_q(a.y, b.y)),
        av_mul_q(av_sub_q(a.x, b.x), av_sub_q(p.y, b.y)),
    )
}

/// `test_point_gamut` (csputils.c): test if a point is entirely inside a
/// gamut.
fn test_point_gamut(point: AVCIExy, prim: &AVPrimaryCoefficients) -> bool {
    let d1 = test_point_line(point, prim.r, prim.g);
    let d2 = test_point_line(point, prim.g, prim.b);
    let d3 = test_point_line(point, prim.b, prim.r);

    let has_neg = d1 < 0 || d2 < 0 || d3 < 0;
    let has_pos = d1 > 0 || d2 > 0 || d3 > 0;

    !(has_neg && has_pos)
}

/// `ff_prim_superset` (csputils.c): true if gamut `a` is a superset of `b`.
#[must_use]
pub fn ff_prim_superset(a: &AVPrimaryCoefficients, b: &AVPrimaryCoefficients) -> bool {
    test_point_gamut(b.r, a) && test_point_gamut(b.g, a) && test_point_gamut(b.b, a)
}

/// `ff_sws_color_map_noop` (cms.c): true if the given color map is a semantic
/// no-op — the overall RGB end-to-end transform would be an identity mapping.
pub fn ff_sws_color_map_noop(map: &SwsColorMap) -> bool {
    // If the encoding space is different, we must go through a conversion
    if map.src.prim != map.dst.prim || map.src.trc != map.dst.trc {
        return false;
    }

    // If the black point changes, we have to perform black point compensation
    if av_cmp_q_c(map.src.min_luma, map.dst.min_luma) != 0 {
        return false;
    }

    match map.intent {
        SWS_INTENT_ABSOLUTE_COLORIMETRIC | SWS_INTENT_RELATIVE_COLORIMETRIC => {
            ff_prim_superset(&map.dst.gamut, &map.src.gamut)
                && av_cmp_q_c(map.src.max_luma, map.dst.max_luma) <= 0
        }
        SWS_INTENT_PERCEPTUAL | SWS_INTENT_SATURATION => {
            ff_prim_equal(&map.dst.gamut, &map.src.gamut)
                && av_cmp_q_c(map.src.max_luma, map.dst.max_luma) == 0
        }
        _ => {
            debug_assert!(false, "Invalid gamut mapping intent?");
            true
        }
    }
}

/// `ff_sws_lut3d_alloc` (lut3d.c): allocate a `SwsLut3D`.
#[must_use]
pub fn ff_sws_lut3d_alloc() -> SwsLut3D {
    SwsLut3D::default()
}

/// `ff_sws_lut3d_generate` (lut3d.c): the LUT generation is not ported.
///
/// Returns `AVERROR(ENOTSUP)` (-95) for every map; the graph backend only
/// calls this for non-trivial gamut/tone mappings.
pub fn ff_sws_lut3d_generate(_lut3d: &mut SwsLut3D, _map: &SwsColorMap) -> i32 {
    -95 // AVERROR(ENOTSUP)
}

/// `ff_sws_lut3d_update` (lut3d.c): update the tone mapping state. The LUT
/// generation is not ported, so this is a no-op.
pub fn ff_sws_lut3d_update(_lut3d: &mut SwsLut3D, _new_src: &SwsColor) {}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::csp::{
        av_csp_primaries_desc_from_id, AVCOL_PRI_BT709, AVCOL_PRI_SMPTE170M,
        AVCOL_TRC_BT709, AVCOL_TRC_SMPTE2084,
    };
    use rustmpeg_util::rational::AVRational;

    use crate::format::SWS_BACKEND_LEGACY;

    #[test]
    fn range_add_merges() {
        let mut rl = RangeList::default();
        assert_eq!(ff_range_add(&mut rl, 0, 10), 0);
        assert_eq!(rl.nb_ranges, 1);
        assert_eq!(ff_range_add(&mut rl, 10, 10), 0);
        assert_eq!(rl.nb_ranges, 1);
        assert_eq!(rl.ranges[0], Range { start: 0, len: 20 });
        // Overlap is rejected.
        assert_eq!(ff_range_add(&mut rl, 5, 5), -22);
        // Disjoint range is kept sorted.
        assert_eq!(ff_range_add(&mut rl, 30, 5), 0);
        assert_eq!(rl.nb_ranges, 2);
        assert_eq!(rl.ranges[1], Range { start: 30, len: 5 });
        // Merge with the next range.
        assert_eq!(ff_range_add(&mut rl, 20, 10), 0);
        assert_eq!(rl.nb_ranges, 1);
        assert_eq!(rl.ranges[0], Range { start: 0, len: 35 });
    }

    #[test]
    fn color_map_noop() {
        let gamut = av_csp_primaries_desc_from_id(AVCOL_PRI_BT709).unwrap().prim;
        let color = SwsColor {
            prim: AVCOL_PRI_BT709,
            trc: AVCOL_TRC_BT709,
            gamut,
            min_luma: AVRational::new(0, 1),
            max_luma: AVRational::new(203, 1),
            ..Default::default()
        };
        let map = SwsColorMap {
            src: color,
            dst: color,
            intent: SWS_INTENT_PERCEPTUAL,
        };
        assert!(ff_sws_color_map_noop(&map));

        let mut dst = color;
        dst.trc = AVCOL_TRC_SMPTE2084;
        let map = SwsColorMap { src: color, dst, intent: SWS_INTENT_PERCEPTUAL };
        assert!(!ff_sws_color_map_noop(&map));

        let mut dst = color;
        dst.min_luma = AVRational::new(1, 1);
        let map = SwsColorMap { src: color, dst, intent: SWS_INTENT_PERCEPTUAL };
        assert!(!ff_sws_color_map_noop(&map));

        // A different primaries set is not a no-op for any intent.
        let other = SwsColor {
            prim: AVCOL_PRI_SMPTE170M,
            ..color
        };
        for intent in [SWS_INTENT_PERCEPTUAL, SWS_INTENT_SATURATION,
                       SWS_INTENT_RELATIVE_COLORIMETRIC, SWS_INTENT_ABSOLUTE_COLORIMETRIC] {
            let map = SwsColorMap { src: color, dst: other, intent };
            assert!(!ff_sws_color_map_noop(&map));
        }
    }

    #[test]
    fn enabled_backends() {
        let ctx = SwsContext::default();
        assert_eq!(ff_sws_enabled_backends(&ctx), SWS_BACKEND_STABLE);
        let mut ctx = SwsContext::default();
        ctx.backends = SWS_BACKEND_LEGACY;
        assert_eq!(ff_sws_enabled_backends(&ctx), SWS_BACKEND_LEGACY);
        let mut ctx = SwsContext::default();
        ctx.flags = crate::scale::SWS_UNSTABLE as u32;
        assert_eq!(ff_sws_enabled_backends(&ctx), crate::format::SWS_BACKEND_ALL);
    }
}